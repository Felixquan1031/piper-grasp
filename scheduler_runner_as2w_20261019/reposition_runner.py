"""Additive arm-side placement planning and one fixed dog-right request."""
import argparse
import asyncio
import copy
import hashlib
import hmac
import json
import os
from pathlib import Path
import ssl
import sys
import time

from aiohttp import web, WSMsgType

try:
    from .gpu_queue_runner import GpuQueueRunner
    from . import queue_runner as queue
    from . import runner as legacy
    from . import adjusted_placement as adjusted
except ImportError:
    from gpu_queue_runner import GpuQueueRunner
    import queue_runner as queue
    import runner as legacy
    import adjusted_placement as adjusted
from right_step_contract import check_request,checked_pose,checked_proof,shift_request
from eye_in_hand_toolkit.planning_limits import PlannedJ5LimitError


class RepositionRunner(GpuQueueRunner):
    def __init__(self,*args,planner=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.plan_placement=planner or self.worker_plan
        self.alignment_file=self.store/'dog-reposition.json'
        self.alignments=json.loads(self.alignment_file.read_text()) if self.alignment_file.exists() else {}
        self.alignment_owner=None

    def hello(self,request,host):
        result=super().hello(request,host)
        result.update(supports_dog_reposition=True,placement_planning_websocket_path='/ws/placement-replan',
                      dog_reposition=dict(direction='body_right',distance_m=.2,max_attempts=1))
        return result

    def save_alignments(self):
        legacy.atomic_json(self.alignment_file,self.alignments)

    def waiting_for_dog(self,request):
        if request['action']=='place_only_home':
            if self.active is not None:raise ValueError('机械臂正在执行动作，不能通知机械狗侧移')
        else:
            job=next((v for v in self.jobs.values() if v.get('request_id')==request['request_id']),None)
            if (not job or job['job_id']!=self.active or not job.get('deferred_placement') or
                    not queue.waiting_for_placement(job)):
                raise ValueError('机械臂尚未停在放置确认边界，不能规划机械狗侧移')
            recipient=job['deferred_placement'];pose=request['pose']
            if (job['action']!=request['action'] or recipient['profile_id']!=request['profile_id'] or
                    recipient['ticket_id']!=request['ticket_id'] or recipient['recipient_device_id']!=pose['device_id'] or
                    any(recipient[k]!=pose[k] for k in ('boot_id','agent_instance_id'))):
                raise ValueError('侧移规划与当前已抓物品的接收机械狗不一致')
        if self.alignment_owner not in (None,request['request_id']):
            raise ValueError('已有另一单正在协调机械狗放置位置')

    async def placement_plan(self,message):
        fields={'version','type','request_id','ticket_id','action','profile_id','pose','attempt','right_step_proof'}
        if (not isinstance(message,dict) or set(message)!=fields or message['version']!=1 or
                message['type']!='plan_placement' or message['action'] not in ('grasp_bottle','grasp_bag','place_only_home') or
                type(message['attempt']) is not int or message['attempt'] not in (0,1)):
            raise ValueError('放置重规划请求无效')
        checked_pose(message['pose'])
        if message['profile_id']!=legacy.placement_reference()['profile_id']:
            raise ValueError('放置重规划标定版本不一致')
        key=message['request_id'];attempt=str(message['attempt'])
        digest=hashlib.sha256(json.dumps(message,sort_keys=True).encode()).hexdigest()
        async with self.lock:
            self.waiting_for_dog(message)
            record=self.alignments.setdefault(key,dict(attempts={}))
            previous=record['attempts'].get(attempt)
            if previous:
                if previous['fingerprint']!=digest:raise ValueError('同一次放置重规划不能更换参数')
                response=previous['response']
                try:
                    if response['type']=='placement_plan_ready':
                        adjusted.validate_payload(response['plan']['payload'],message['action'])
                except PlannedJ5LimitError:
                    pass  # Replan a response stored under the previous joint range.
                else:
                    return copy.deepcopy(response)
            if message['attempt']==0:
                if message['right_step_proof'] is not None:raise ValueError('首次规划不能附带侧移回执')
            else:
                previous=record['attempts'].get('0') or {}
                request=previous.get('response') or {}
                check_request(request);checked_proof(message['right_step_proof'])
                if message['right_step_proof']['request']!=request:raise ValueError('侧移回执不属于本次机械臂请求')
            self.alignment_owner=key
        try:
            result=await self.plan_placement(message)
            async with self.lock:
                if self.alignment_owner!=key:raise ValueError('本次放置规划已取消')
                self.waiting_for_dog(message)
                if result['type']=='placement_plan_ready':
                    adjusted.validate_payload(result['plan']['payload'],message['action'])
                    response=dict(version=1,type='placement_plan_ready',request_id=key,
                                  ticket_id=message['ticket_id'],plan=result['plan'])
                elif result['type']=='placement_unreachable' and message['attempt']==0:
                    response=shift_request(key,message['ticket_id'],message['profile_id'],message['pose'])
                else:
                    raise ValueError(result.get('message') or '右移后仍无法规划本次放置点')
                record['attempts'][attempt]=dict(fingerprint=digest,response=copy.deepcopy(response))
                self.save_alignments()
                return response
        except BaseException:
            if self.alignment_owner==key:self.alignment_owner=None
            raise

    async def run(self,message):
        if self.alignment_owner not in (None,message.get('request_id')):
            raise ValueError('机械臂正在等待另一单机械狗完成侧移')
        result=await super().run(message)
        if self.alignment_owner==message.get('request_id'):self.alignment_owner=None
        return result

    async def cancel_alignment(self,message):
        if set(message)!={'version','type','request_id'} or message['version']!=1:
            raise ValueError('取消放置规划字段无效')
        if self.alignment_owner==message['request_id']:self.alignment_owner=None
        return dict(version=1,type='placement_plan_cancelled',request_id=message['request_id'])

    async def execute(self,job,argv):
        argv=list(argv)
        if job.get('deferred_placement') and job['action'] in ('grasp_bottle','grasp_bag'):
            if Path(argv[1])!=Path(__file__).with_name('deferred_grasp.py'):
                raise ValueError('预抓入口不一致')
            argv[1:2]=[str(Path(__file__).with_name('adjustment_worker.py')),'gpu']
            job.update(execution_backend='graspgenx_curobo',
                       gpu_entry='bottle_pick.py' if job['action']=='grasp_bottle' else 'bag_graspgenx_pick.py')
            self.persist()
        elif job['action']=='place_only_home' and job.get('placement',{}).get('right_step_proof'):
            if Path(argv[1])!=Path(__file__).with_name('placement_only.py'):
                raise ValueError('放置点回零入口不一致')
            argv[1:2]=[str(Path(__file__).with_name('adjustment_worker.py')),'place_only']
        await queue.QueueRunner.execute(self,job,argv)

    async def emit(self,event):
        if event.get('state') in legacy.TERMINAL and self.alignment_owner==event.get('request_id'):
            self.alignment_owner=None
        await super().emit(event)


def create_app(runner):
    app=queue.create_app(runner)
    async def socket(request):
        if not hmac.compare_digest(request.headers.get('Authorization',''),'Bearer '+runner.token):
            raise web.HTTPUnauthorized()
        ws=web.WebSocketResponse(heartbeat=5,max_msg_size=65536);await ws.prepare(request)
        hello=False;planning=None

        async def respond(message):
            try:
                reply=await runner.placement_plan(message)
            except (ValueError,KeyError,TypeError,OSError,RuntimeError,asyncio.TimeoutError) as exc:
                reply=dict(version=1,type='error',request_id=message.get('request_id'),
                           error=dict(code='PLACEMENT_REPLAN_FAILED',message=str(exc) or '机械臂放置规划计算超时'))
            if not ws.closed:
                try:await ws.send_json(reply)
                except ConnectionError:pass

        try:
            async for incoming in ws:
                if incoming.type!=WSMsgType.TEXT:continue
                message={}
                try:
                    message=json.loads(incoming.data)
                    if not isinstance(message,dict) or message.get('version')!=1:raise ValueError('需要协议 version 1')
                    if message.get('type')=='hello':
                        hello=True;reply=runner.hello(message,request.transport.get_extra_info('sockname')[0])
                    elif not hello:raise ValueError('先完成机械臂握手')
                    elif message.get('type')=='cancel_placement_plan':reply=await runner.cancel_alignment(message)
                    else:
                        if planning is not None and not planning.done():raise ValueError('本连接的放置规划仍在计算')
                        # Leave this receive loop free to process PING/PONG while
                        # the pure IK subprocess computes its answer.
                        planning=asyncio.create_task(respond(message));continue
                    await ws.send_json(reply)
                except (ValueError,KeyError,TypeError,OSError) as exc:
                    if ws.closed:break
                    await ws.send_json(dict(version=1,type='error',request_id=message.get('request_id') if isinstance(message,dict) else None,
                                           error=dict(code='PLACEMENT_REPLAN_FAILED',message=str(exc))))
        finally:
            if planning is not None:
                if not planning.done():planning.cancel()
                await asyncio.gather(planning,return_exceptions=True)
        return ws
    app.router.add_get('/ws/placement-replan',socket)
    return app


def install_validation():
    adjusted.install()
    legacy.validate_payload=adjusted.validate_payload;legacy.build_config=adjusted.build_config
    queue.validate_payload=adjusted.validate_payload;queue.build_config=adjusted.build_config


def main():
    parser=argparse.ArgumentParser()
    for name in ('project','store','cert','key'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--host',default='0.0.0.0');parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    import fcntl
    args.store.mkdir(parents=True,exist_ok=True)
    lock=open(args.store/'instance.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    install_validation()
    runner=RepositionRunner(args.project,args.store,os.environ.get('PIPER_RUNNER_TOKEN',''));runner.process_lock=lock
    tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.minimum_version=ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(args.cert,args.key)
    web.run_app(create_app(runner),host=args.host,port=args.port,ssl_context=tls,access_log=None)


if __name__=='__main__':main()
