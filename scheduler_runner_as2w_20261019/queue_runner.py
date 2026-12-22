"""Additive pre-grasp protocol; imports, rather than replaces, the live runner."""
import argparse
import asyncio
import contextlib
import copy
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import ssl
import uuid
from aiohttp import web,WSMsgType

if __package__:
    from . import runner as legacy
    from .deferred_placement import validate_payload,build_config
    from .recipient_departure import verify_departure
else:
    import runner as legacy
    from deferred_placement import validate_payload,build_config
    from recipient_departure import verify_departure
from eye_in_hand_toolkit.grasp_tasks import waiting_for_placement

GRASPS=('grasp_bottle','grasp_bag')
RECIPIENTS=('as2','go2','as2w','go2_new','go2_third')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


class QueueRunner(legacy.Runner):
    def preflight(self,action=None):
        result=super().preflight(action)
        if self.hardware_check:
            # The separate GPU experiment is another controller, never ours to stop.
            for path in Path('/proc').glob('[0-9]*/cmdline'):
                try:
                    args=path.read_bytes().decode(errors='replace').rstrip('\0').split('\0')
                    if any(Path(a).name in ('bag_graspgenx_pick.py','bottle_graspgenx_pick.py') for a in args[1:]):
                        result['conflicts'].append('独立 GPU 抓取任务正在执行 PID '+path.parent.name)
                except OSError:pass
        if result['conflicts']:
            result['checks']['controller_free']=False;result['ready']=False
        return result

    def hello(self,request,host):
        return {**super().hello(request,host),'supports_deferred_placement':True,
                'supports_bag_placement_after_lift':True,
                'supports_recipient_clearance':True,
                'supports_multirobot_grasp':True,'deferred_websocket_path':'/ws/pregrasp'}

    async def run(self,message):
        if not isinstance(message.get('params'),dict) or 'deferred_placement' not in message['params']:
            return await super().run(message)
        if set(message)!={'version','type','request_id','action','params'}:
            raise legacy.RequestError('UNKNOWN_FIELDS','预抓请求包含未知字段')
        request_id=message['request_id'];action=message['action']
        try:assert str(uuid.UUID(request_id))==request_id
        except (AssertionError,TypeError,ValueError,AttributeError):
            raise legacy.RequestError('INVALID_REQUEST_ID','request_id 须为 UUID')
        if action not in GRASPS:raise legacy.RequestError('INVALID_ACTION','仅瓶子和袋子支持预抓')
        params=copy.deepcopy(message['params']);deferred=params.pop('deferred_placement')
        fields={'ticket_id','recipient_device_id','profile_id','boot_id','agent_instance_id'}
        if (not isinstance(deferred,dict) or set(deferred)!=fields or
                deferred.get('recipient_device_id') not in RECIPIENTS or
                any(not isinstance(deferred.get(k),str) or not deferred[k] for k in fields) or
                deferred['profile_id']!=legacy.placement_reference()['profile_id'] or 'placement' in params):
            raise legacy.RequestError('INVALID_RECIPIENT','预抓订单、接收狗或标定版本无效')
        argv=legacy.action_argv(self.project,action,params,deferred=True)
        signature=fingerprint({'action':action,'params':message['params']})
        async with self.lock:
            previous=self.requests.get(request_id)
            if previous:
                job=self.jobs[previous]
                if job['fingerprint']!=signature:raise legacy.RequestError('ID_CONFLICT','同一预抓编号不能更换订单或机械狗')
                return dict(version=1,type='accepted',request_id=request_id,job_id=previous,state=job['state'],duplicate=True)
            if self.active is not None:raise legacy.RequestError('BUSY','机械臂已有任务')
            health=self.preflight(action)
            if not health['ready']:raise legacy.RequestError('PREFLIGHT_FAILED','机械臂尚未空闲：'+json.dumps(health,ensure_ascii=False))
            if len(self.jobs)>=10000:raise legacy.RequestError('JOURNAL_FULL','任务日志已满')
            job_id=str(uuid.uuid4())
            control=self.store/'placement'/job_id/'recipient.json'
            control.parent.mkdir(parents=True,mode=0o700)
            job=dict(job_id=job_id,request_id=request_id,fingerprint=signature,action=action,
                state='queued',phase='preflight',started_at=legacy.time.time(),run_dir=None,
                cancel_requested=False,result_status=None,exit_code=None,artifacts={},
                deferred_placement=deferred,grasp_verified=False,recipient_released=False)
            argv[1]=str(Path(__file__).with_name('deferred_grasp.py'))
            argv.extend(['--control',str(control)])
            self.jobs[job_id]=job;self.requests[request_id]=job_id;self.active=job_id;self.persist()
            self.task=asyncio.create_task(self.execute(job,argv))
            return dict(version=1,type='accepted',request_id=request_id,job_id=job_id,state='queued')

    async def emit(self,event):
        job=self.jobs.get(event.get('job_id'))
        if job and job.get('placement') and job.get('run_dir'):
            if not job.get('departure_verification') and (Path(job['run_dir'])/'recipient_clear.json').is_file():
                try:
                    proof=verify_departure(job['run_dir'],job['placement'],job['action'])
                    proof.update(job_id=job['job_id'],request_id=job['request_id'],
                                 recipient_device_id=job['placement']['robot_pose']['device_id'])
                    if job.get('deferred_placement'):proof['ticket_id']=job['deferred_placement']['ticket_id']
                    job['departure_verification']=proof;self.persist()
                except (OSError,ValueError,TypeError,KeyError):pass
            if job.get('departure_verification'):
                event={**event,'request_id':job['request_id'],
                       'departure_verification':copy.deepcopy(job['departure_verification'])}
        if job and job.get('deferred_placement'):
            wait_phase='waiting_for_placement' if job['action']=='grasp_bag' else 'waiting_for_recipient'
            if event.get('phase')==wait_phase and not job.get('grasp_verified'):
                job['grasp_verified']=True;self.persist()
            if event.get('type')=='completed' and event.get('state')=='succeeded':
                proof=job.get('placement_verification') or {}
                if not job.get('recipient_released') or not proof.get('verified'):
                    job.update(state='failed',phase='failed',error={'code':'RECIPIENT_NOT_VERIFIED',
                        'message':'未核验本单接收狗和放置回执'})
                else:
                    try:
                        home=json.loads((Path(job['run_dir'])/'home_result.json').read_text(encoding='utf8'))
                        actual=home.get('actual_deg')
                        if (home.get('status')!='zero_reached' or not isinstance(actual,list) or len(actual)!=6 or
                                any(type(q) not in (int,float) or not math.isfinite(q) or abs(q)>.35 for q in actual)):
                            raise ValueError('本单机械臂回零反馈未通过')
                        proof.update(recipient_device_id=job['deferred_placement']['recipient_device_id'],
                            ticket_id=job['deferred_placement']['ticket_id'],home_verified=True,actual_home_deg=actual)
                        if 'station_reference' in job['placement']:
                            proof['station_reference']=copy.deepcopy(job['placement']['station_reference'])
                    except (OSError,ValueError,TypeError) as exc:
                        job.update(state='failed',phase='failed',error={'code':'HOME_NOT_VERIFIED','message':str(exc)})
                self.persist();event={**event,**job}
        await super().emit(event)

    def recipient_job(self,message):
        state=self.status({'request_id':message['request_id']});job=self.jobs[state['job_id']]
        expected=job.get('deferred_placement')
        if not expected or message['ticket_id']!=expected['ticket_id']:
            raise legacy.RequestError('WRONG_RECIPIENT','接收订单与本单不一致')
        placement=message['placement'];pose=placement['robot_pose']
        if (pose['device_id']!=expected['recipient_device_id'] or placement['profile_id']!=expected['profile_id'] or
                any(pose[k]!=expected[k] for k in ('boot_id','agent_instance_id'))):
            raise legacy.RequestError('WRONG_RECIPIENT','放置目标与本单机械狗或会话不一致')
        if not job.get('recipient_released') and (self.active!=job['job_id'] or not waiting_for_placement(job)):
            raise legacy.RequestError('NOT_WAITING','本单尚未进入放置确认阶段或已停止')
        return job

    async def recipient_ready(self,message):
        if set(message)!={'version','type','request_id','ticket_id','placement'}:
            raise legacy.RequestError('UNKNOWN_FIELDS','放置确认字段无效')
        signature=fingerprint(message['placement'])
        async with self.lock:
            job=self.recipient_job(message)
            if job.get('recipient_released'):
                if signature!=job.get('placement_fingerprint'):
                    raise legacy.RequestError('ID_CONFLICT','本单已确认放置，不能更换目标')
                return dict(version=1,type='recipient_ready_ack',job_id=job['job_id'],request_id=job['request_id'],duplicate=True)
        value,replan=await self.prepare_placement(message['placement'],job['action'],validate=validate_payload)
        async with self.lock:
            job=self.recipient_job(message)
            if job.get('recipient_released'):
                if signature!=job.get('placement_fingerprint'):
                    raise legacy.RequestError('ID_CONFLICT','本单已确认放置，不能更换目标')
                return dict(version=1,type='recipient_ready_ack',job_id=job['job_id'],request_id=job['request_id'],duplicate=True)
            path=build_config(self.project,self.store,job['job_id'],job['action'],value)
            before=job.copy()
            if replan:job['placement_replan']=replan
            job.update(placement=value,placement_config_file=str(path),placement_fingerprint=signature,recipient_released=True)
            try:
                self.persist()
                legacy.atomic_json(path.parent/'recipient.json',dict(config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    recipient_device_id=value['robot_pose']['device_id'],request_id=job['request_id'],ticket_id=message['ticket_id']))
            except OSError:
                job.clear();job.update(before)
                path.unlink(missing_ok=True)
                self.persist()
                raise
            return dict(version=1,type='recipient_ready_ack',job_id=job['job_id'],request_id=job['request_id'],duplicate=False)


def create_app(runner):
    app=legacy.create_app(runner)
    async def deferred_socket(request):
        if not hmac.compare_digest(request.headers.get('Authorization',''),'Bearer '+runner.token):
            raise web.HTTPUnauthorized()
        ws=web.WebSocketResponse(heartbeat=5,max_msg_size=16384);await ws.prepare(request)
        runner.clients.add(ws);hello=False
        try:
            async for incoming in ws:
                if incoming.type!=WSMsgType.TEXT:continue
                message={}
                try:
                    message=json.loads(incoming.data)
                    if not isinstance(message,dict) or message.get('version')!=1:raise ValueError('需要协议 version 1')
                    kind=message.get('type')
                    if kind=='hello':
                        hello=True;reply=runner.hello(message,request.transport.get_extra_info('sockname')[0])
                    elif not hello:raise ValueError('先完成握手')
                    elif kind=='run':reply=await runner.run(message)
                    elif kind=='recipient_ready':reply=await runner.recipient_ready(message)
                    elif kind=='status':reply=runner.status(message)
                    elif kind=='cancel':reply=await runner.cancel(message)
                    else:raise ValueError('不支持的预抓消息')
                    await ws.send_json(reply)
                except (ValueError,TypeError,KeyError,OSError) as exc:
                    await ws.send_json(dict(version=1,type='error',request_id=message.get('request_id') if isinstance(message,dict) else None,
                        error=dict(code=getattr(exc,'code','INVALID_REQUEST'),message=str(exc))))
        finally:runner.clients.discard(ws)
        return ws
    app.router.add_get('/ws/pregrasp',deferred_socket)
    return app


def main():
    p=argparse.ArgumentParser()
    for name in ('project','store','cert','key'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--host',default='0.0.0.0');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    import fcntl
    a.store.mkdir(parents=True,exist_ok=True)
    lock=open(a.store/'instance.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runner=QueueRunner(a.project,a.store,os.environ.get('PIPER_RUNNER_TOKEN',''));runner.process_lock=lock
    tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.minimum_version=ssl.TLSVersion.TLSv1_2;tls.load_cert_chain(a.cert,a.key)
    web.run_app(create_app(runner),host=a.host,port=a.port,ssl_context=tls,access_log=None)


if __name__=='__main__':main()
