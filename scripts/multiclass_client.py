"""Local subprocess bridge keeping GPU dependencies outside the robot venv."""
import json
import os
from pathlib import Path
import selectors
import subprocess
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]


class VisionClient:
    def __init__(self,*,persistent=True):
        self.process=None;self.log=None;self.persistent=persistent;self.worker=None
        self.cpu_worker=None

    def _resident_request(self,request,timeout,cancel):
        try:
            return self.worker.request(request,timeout_s=timeout,cancel=cancel)
        except RuntimeError as error:
            if '服务使用其他环境/命令' not in str(error):raise
            # A deliberately replaced endpoint stays owned by its current
            # task. Surface this as a service response, so an installed CPU
            # reservation adapter can handle it without replacing that host.
            return {'ok':False,'error':'视觉服务暂由其他任务接管，继续让出显存；'+str(error)}

    def _request(self,request,timeout,cancel=lambda:None):
        started=time.monotonic()
        response=self._resident_request(request,timeout,cancel)
        # A shared-GPU reservation may deliberately replace the CUDA service
        # with a pause responder. Keep that reservation intact and use an
        # independent CPU-only worker on the same captured frame and models.
        if not response.get('ok') and '让出显存' in str(response.get('error','')):
            from persistent_worker_client import PersistentJsonWorker
            if self.cpu_worker is None:
                self.cpu_worker=PersistentJsonWorker('vision_cpu',
                    ['/usr/bin/env','CUDA_VISIBLE_DEVICES=',str(ROOT/'.vision-venv/bin/python'),
                     str(ROOT/'scripts/multiclass_vision_worker.py')],timeout_s=timeout)
            response=self.cpu_worker.request(request,timeout_s=max(0.,timeout-time.monotonic()+started),cancel=cancel)
            if response.get('ok'):
                response['result']['execution_backend']='cpu_fallback'
                response['result']['gpu_reservation_preserved']=True
        return response
    def close(self):
        if self.persistent:return
        if self.process:
            self.process.terminate()
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            self.process=None
        if self.log:self.log.close();self.log=None
    def analyze_bottle(self,frame_path,output,cancel=lambda:None,timeout=180):
        return self.analyze(frame_path,output,cancel,timeout,target_type='bottle')

    def analyze_bottle_near(self,frame_path,output,cancel=lambda:None,timeout=180):
        return self.analyze(frame_path,output,cancel,timeout,target_type='bottle_near')

    def analyze_bag(self,frame_path,output,cancel=lambda:None,timeout=180):
        return self.analyze(frame_path,output,cancel,timeout,target_type='takeout_bag')

    def analyze_bag_handles(self,frame_path,output,cancel=lambda:None,timeout=180):
        return self.analyze(frame_path,output,cancel,timeout,target_type='bag_handle')

    def analyze(self,frame_path,output,cancel=lambda:None,timeout=180,*,target_type=None):
        if target_type not in (None,'bottle','bottle_near','takeout_bag','bag_handle'):
            raise ValueError('未知视觉检测目标类型')
        if self.persistent:
            from persistent_worker_client import PersistentJsonWorker
            if self.worker is None:
                self.worker=PersistentJsonWorker('vision',
                    [str(ROOT/'.vision-venv/bin/python'),
                     str(ROOT/'scripts/multiclass_vision_worker.py')],timeout_s=timeout)
            request={'id':uuid.uuid4().hex,'frame':str(frame_path),'output':str(output)}
            if target_type is not None:request['target_type']=target_type
            response=self._request(request,timeout,cancel)
            if not response.get('ok'):raise RuntimeError(response['error'])
            if response.get('id')!=request['id']:raise RuntimeError('视觉推理响应编号不一致')
            response['result']['worker']=response.get('_worker')
            cancel()
            return response['result']
        if self.process is None or self.process.poll() is not None:
            self.close()
            python=ROOT/'.vision-venv/bin/python'
            if not python.exists() or not (ROOT/'assets/vision_models/manifest.json').exists():
                raise RuntimeError('三类识别模型未安装完成，请运行 scripts/setup_multiclass.sh')
            (ROOT/'runtime/grasp').mkdir(parents=True,exist_ok=True)
            self.log=(ROOT/'runtime/grasp/vision_worker.log').open('a')
            self.process=subprocess.Popen([str(python),'-u',str(ROOT/'scripts/multiclass_vision_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,
                                          env={**os.environ,'PYTHONNOUSERSITE':'1'})
        ident=uuid.uuid4().hex;request={'id':ident,'frame':str(frame_path),'output':str(output)}
        if target_type is not None:request['target_type']=target_type
        self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
        selector=selectors.DefaultSelector();selector.register(self.process.stdout,selectors.EVENT_READ)
        end=time.monotonic()+timeout
        try:
            while time.monotonic()<end:
                cancel()
                if selector.select(.1):
                    line=self.process.stdout.readline()
                    if not line:raise RuntimeError('视觉推理进程退出，请查看 vision_worker.log')
                    result=json.loads(line)
                    if result.get('id')!=ident:raise RuntimeError('视觉推理响应编号不一致')
                    if not result['ok']:raise RuntimeError(result['error'])
                    return result['result']
            raise RuntimeError('视觉网络超时，已停止本次推理')
        except Exception:
            self.close();raise
        finally:selector.close()
