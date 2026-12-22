"""Authenticated PiPER job runner. Importing it never opens CAN or a camera."""
import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import ssl
import subprocess
import time
import uuid

from aiohttp import web, WSMsgType
try:
    from .calibrated_placement import reference as placement_reference, validate_payload, build_config, verify_release, verify_placement_home
    from . import calibrated_placement as placement_module
except ImportError:
    from calibrated_placement import reference as placement_reference, validate_payload, build_config, verify_release, verify_placement_home
    import calibrated_placement as placement_module
from eye_in_hand_toolkit.planning_limits import PlannedJ5LimitError

# Read-only kinematics sources the PC needs for offline IK checks of a new placement profile.
KINEMATICS_SOURCES = {'joint_model.py':'src/eye_in_hand_toolkit/joint_model.py','bottle_planning.py':'scripts/bottle_planning.py',
                      'jog_control.py':'src/eye_in_hand_toolkit/jog_control.py','eye_in_hand.yaml':'results/eye_in_hand.yaml',
                      'config.json':'examples/piper_samples/config.json'}
SUCCESS = {'grasp_bottle':'bottle_pick_transfer_release_verified',
           'grasp_bag':'bag_pick_transfer_release_verified','home':'zero_reached',
           'place_only_home':'calibrated_placement_visit_then_zero_verified'}
TERMINAL = {'succeeded','failed','holding_at_transition','cancelled_needs_operator_recovery','interrupted_needs_operator_recovery'}


class RequestError(ValueError):
    def __init__(self, code, message):
        super().__init__(message); self.code=code


def action_argv(project, action, params, *, deferred=False):
    if action not in SUCCESS:raise RequestError('INVALID_ACTION','机械臂动作无效')
    if not isinstance(params,dict):raise RequestError('INVALID_PARAMS','params 必须是对象')
    allowed={'headless','speed_percent','planning_timeout_s'}
    if action=='home':allowed|={'empty_gripper_confirmed','workspace_clear_confirmed'}
    else:allowed.add('placement')
    if set(params)-allowed:raise RequestError('INVALID_PARAMS','禁止自定义命令、路径或环境变量')
    if params.get('headless') is not True or type(params.get('speed_percent')) is not int or params['speed_percent']!=18:
        raise RequestError('INVALID_PARAMS','第一版固定无界面、速度 18%')
    if type(params.get('planning_timeout_s')) is not int or params['planning_timeout_s']!=120:
        raise RequestError('INVALID_PARAMS','第一版规划预算固定 120 秒')
    if 'placement' in params:
        try:validate_payload(params['placement'],action)
        except (ValueError,TypeError,KeyError,OSError) as exc:raise RequestError('INVALID_PLACEMENT',str(exc)) from exc
    if action=='place_only_home':
        if 'placement' not in params:raise RequestError('INVALID_PLACEMENT','必须提供本次新标定放置点')
        return [str(project/'.venv/bin/python'),str(Path(__file__).with_name('placement_only.py')),
                '--project',str(project),'--execute','--speed','18']
    if action=='home':
        if not (params.get('empty_gripper_confirmed') is True and params.get('workspace_clear_confirmed') is True):
            raise RequestError('HOME_CONFIRMATION_REQUIRED','回零前须确认空夹爪和运动区域清空')
        return ['bash',str(project/'examples/piper_samples/0'),'--execute','--auto-enable','--speed','18']
    if action=='grasp_bottle' and not deferred and 'placement' not in params:
        # The ordinary Tool call must execute the operator's actual entry and
        # approved arguments. cwd is set to project by execute().
        return ['./graspgenx-pick','--execute','--auto-observe',
                '--planning-timeout','120','--speed','18',
                '--approach-speed-factor','1.0','--gripper-close-mode','fast','--no-view']
    if action=='grasp_bag' and not deferred and 'placement' not in params:
        return ['./graspgenx-bag-pick','--execute','--auto-observe',
                '--candidate-source','geometry',
                '--planning-timeout','120','--speed','18',
                '--observe-duration','2','--approach-duration','7',
                '--approach-speed-factor','1.0','--gripper-close-mode','fast','--no-view']
    script='bottle_pick.py' if action=='grasp_bottle' else 'bag_pick.py'
    argv=[str(project/'.venv/bin/python'),str(Path(__file__).with_name('grasp_with_startup.py')),
            '--project',str(project),'--script',str(project/'examples/piper_samples'/script),
            '--execute','--auto-observe','--speed','18','--motion','smooth','--planning-timeout','120','--no-view']
    if action=='grasp_bottle':
        # Recipient-specific jobs have a separate placement/wait adapter.
        argv.extend(['--grasp-generator','graspgenx','--motion-planner','curobo',
                     '--approach-speed-factor','1.0','--gripper-close-mode','fast'])
    return argv


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,path)


def is_action_process(project,args,cwd=None):
    """Resolve argv paths against /proc/PID/cwd, without opening hardware."""
    names={'bottle_pick.py','bag_pick.py','bag_graspgenx_pick.py','go_zero.py','0',
           'placement_only.py','grasp_with_startup.py','graspgenx-pick','graspgenx-bag-pick','jog_step.py'}
    folder=(Path(project)/'examples/piper_samples').resolve()
    for arg in args[1:]:
        script=Path(arg)
        if script.name not in names:continue
        if not script.is_absolute():
            if cwd is None:continue
            script=Path(cwd)/script
        if script.resolve().parent==folder or script.resolve() in (
                Path(__file__).with_name('placement_only.py').resolve(),
                Path(__file__).with_name('grasp_with_startup.py').resolve(),
                (Path(project)/'graspgenx-pick').resolve(),
                (Path(project)/'graspgenx-bag-pick').resolve(),
                Path(__file__).with_name('jog_step.py').resolve()):return True
    return False


class Runner:
    def __init__(self,project,store,token,*,executor=None,hardware_check=True):
        if not token:raise ValueError('A runner token is required')
        self.project=Path(project).resolve();self.store=Path(store);self.store.mkdir(parents=True,exist_ok=True)
        self.token=token;self.executor=executor;self.hardware_check=hardware_check
        self.jobs={};self.requests={};self.active=None;self.task=None;self.process=None
        self.clients=set();self.events=[];self.lock=asyncio.Lock();self.instance=str(uuid.uuid4())
        self.index=self.store/'jobs.json';self.process_lock=None;self.manual=asyncio.Lock()
        if self.index.exists():
            for job in json.loads(self.index.read_text()).get('jobs',[]):
                if job['state'] not in TERMINAL:
                    job.update(state='interrupted_needs_operator_recovery',phase='failed',
                               error={'code':'RUNNER_RESTARTED','message':'runner 重启，未自动恢复动作'})
                self.jobs[job['job_id']]=job;self.requests[job['request_id']]=job['job_id']
        self.persist()

    def persist(self):atomic_json(self.index,{'jobs':list(self.jobs.values())})

    def preflight(self,action=None):
        files=[self.project/'.venv/bin/python',*[self.project/'examples/piper_samples'/n for n in ('bottle_pick.py','bag_pick.py','0')]]
        checks={'project':self.project.is_dir(),'action_files':all(p.is_file() for p in files)}
        if action in (None,'grasp_bottle'):
            entry=self.project/'graspgenx-pick'
            checks['action_files']=checks['action_files'] and entry.is_file() and os.access(entry,os.X_OK)
        if action in (None,'grasp_bag'):
            entry=self.project/'graspgenx-bag-pick'
            checks['action_files']=(checks['action_files'] and entry.is_file() and os.access(entry,os.X_OK)
                                    and (self.project/'examples/piper_samples/bag_graspgenx_pick.py').is_file())
        if action in (None,'grasp_bottle','grasp_bag'):
            checks['action_files']=checks['action_files'] and all(Path(__file__).with_name(name).is_file()
                for name in ('grasp_with_startup.py','can_startup.py'))
        if action=='place_only_home':
            checks['action_files']=all(p.is_file() for p in (self.project/'.venv/bin/python',
                self.project/'examples/piper_samples/common.py',self.project/'examples/piper_samples/go_zero.py',
                Path(__file__).with_name('placement_only.py')))
        conflicts=[]
        status=self.project/'runtime/grasp/status.json'
        try:
            s=json.loads(status.read_text());pid=int(s.get('pid') or 0)
            if pid>0 and 0<=time.time()-s.get('heartbeat',0)<3:
                os.kill(pid,0);conflicts.append('PiPER 视觉抓取窗口正在运行')
        except (OSError,ValueError,TypeError):pass
        if self.hardware_check:
            try:checks['can0_up']=bool(int(Path('/sys/class/net/can0/flags').read_text(),16)&1)
            except OSError:checks['can0_up']=False
            if action not in ('place_only_home','home'):checks['camera_present']=any(Path('/dev').glob('video*'))
            for path in Path('/proc').glob('[0-9]*/cmdline'):
                try:
                    pid=int(path.parent.name)
                    if pid==os.getpid() or (self.process is not None and pid==self.process.pid):continue
                    args=path.read_bytes().decode(errors='replace').rstrip('\0').split('\0')
                    try:cwd=(path.parent/'cwd').resolve(strict=True)
                    except OSError:cwd=None
                    if is_action_process(self.project,args,cwd):
                        conflicts.append('检测到已有抓取/回零进程 PID '+str(pid))
                except OSError:pass
        checks['controller_free']=not conflicts
        return {'ready':all(checks.values()) and self.active is None and not self.manual.locked(),'checks':checks,'conflicts':conflicts,
                'execution_mode':'real' if self.executor is None else 'mock','active_job_id':self.active}

    def hello(self,request,host):
        def git(args):
            try:return subprocess.check_output(['git','-C',str(self.project),*args],stderr=subprocess.DEVNULL,text=True,timeout=2).strip()
            except (OSError,subprocess.SubprocessError):return None
        return {'version':1,'type':'hello_ack','request_id':request.get('request_id'),
                'server':'piper-grasp-runner','host':host,'hostname':socket.gethostname(),
                'instance_id':self.instance,'capabilities':list(SUCCESS),'max_concurrency':1,
                'git_head':git(['rev-parse','--short','HEAD']),'working_tree_dirty':bool(git(['status','--porcelain'])),
                'supports_status_by_request_id':True,'supports_calibrated_placement':placement_reference().get('calibration_valid') is not False,
                'supports_station_reference_placement':True,
                'supports_calibration_feedback':Path(__file__).with_name('arm_feedback.py').is_file(),
                'supports_calibration_jog':Path(__file__).with_name('jog_step.py').is_file(),
                'supports_kinematics_sources':True,'supports_profile_install':True,
                'calibrated_placement_profile_id':placement_reference()['profile_id'],'health':self.preflight(),
                'action_health':{'home':self.preflight('home'),
                                 'place_only_home':self.preflight('place_only_home')}}

    async def emit(self,event):
        event={'version':1,**event,'server_time_unix_s':time.time()};self.events.append(event)
        with (self.store/'audit.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
        for ws in tuple(self.clients):
            try:await asyncio.wait_for(ws.send_json(event),2)
            except (OSError,RuntimeError,asyncio.TimeoutError):self.clients.discard(ws)

    def status(self,message):
        job_id=message.get('job_id') or self.requests.get(message.get('request_id'))
        if job_id not in self.jobs:raise RequestError('NOT_FOUND','未找到该任务；不会因此重新执行')
        return {'version':1,'type':'status',**self.jobs[job_id]}

    async def worker_plan(self,request):
        worker=Path(__file__).with_name('placement_planner_worker.py')
        process=await asyncio.create_subprocess_exec(str(self.project/'.venv/bin/python'),str(worker),
            '--bundle',str(Path(__file__).with_name('reposition_math')),
            stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
        try:out,err=await asyncio.wait_for(process.communicate(json.dumps(request).encode()),120)
        except BaseException:
            if process.returncode is None:process.kill()
            await process.wait();raise
        if process.returncode:raise ValueError('机械臂放置规划进程失败：'+err.decode(errors='replace')[-1000:])
        return json.loads(out)

    async def prepare_placement(self,placement,action,*,validate=None):
        validate=validate or validate_payload
        try:
            return validate(placement,action),None
        except PlannedJ5LimitError as error:
            if action!='grasp_bag':raise
            reason=str(error)
        request=dict(action=action,profile_id=placement['profile_id'],pose=placement['robot_pose'],
                     right_step_proof=placement.get('right_step_proof'))
        try:
            result=await self.worker_plan(request)
        except (asyncio.TimeoutError,OSError,ValueError) as error:
            detail=str(error) or '放置规划计算超时'
            raise RequestError('PLACEMENT_REPLAN_FAILED',reason+'；重规划失败：'+detail) from error
        if result['type']!='placement_plan_ready':
            raise RequestError('PLACEMENT_REPLAN_FAILED',reason+'；重规划失败：'+result['message'])
        value=validate(result['plan']['payload'],action)
        if any(value.get(k)!=placement.get(k) for k in ('profile_id','robot_pose','right_step_proof','station_reference')):
            raise RequestError('PLACEMENT_REPLAN_FAILED','重规划后的放置参考或接收位姿与本单不一致')
        return value,{'reason':reason,'original_j5_deg':placement['release_joint_deg'][4],
                      'replanned_j5_deg':value['release_joint_deg'][4]}

    async def run(self,message):
        if set(message)-{'version','type','request_id','action','params'}:raise RequestError('UNKNOWN_FIELDS','请求包含未知字段')
        request_id=message.get('request_id')
        try:assert str(uuid.UUID(request_id))==request_id
        except (AssertionError,ValueError,TypeError,AttributeError):raise RequestError('INVALID_REQUEST_ID','request_id 须为 UUID')
        action=message.get('action');params=message.get('params')
        fingerprint=hashlib.sha256(json.dumps({'action':action,'params':params},sort_keys=True).encode()).hexdigest()
        replan=None
        try:
            argv=action_argv(self.project,action,params)
        except RequestError as error:
            if action!='grasp_bag' or not isinstance(error.__cause__,PlannedJ5LimitError):raise
            placement,replan=await self.prepare_placement(params['placement'],action)
            params={**params,'placement':placement}
            argv=action_argv(self.project,action,params)
        async with self.lock:
            previous=self.requests.get(request_id)
            if previous:
                job=self.jobs[previous]
                if job['fingerprint']!=fingerprint:raise RequestError('ID_CONFLICT','同一 request_id 的动作参数不同')
                return {'version':1,'type':'accepted','request_id':request_id,'job_id':previous,'state':job['state'],'duplicate':True}
            if self.active is not None or self.manual.locked():raise RequestError('BUSY','机械臂已有任务，不排队、不抢占')
            health=self.preflight(message['action'])
            if not health['ready']:raise RequestError('PREFLIGHT_FAILED','机械臂路径、CAN、相机或占用检查未通过：'+json.dumps(health,ensure_ascii=False))
            if len(self.jobs)>=10000:raise RequestError('JOURNAL_FULL','任务日志已满，请先归档；未执行动作')
            job_id=str(uuid.uuid4());job={'job_id':job_id,'request_id':request_id,'fingerprint':fingerprint,
                'action':message['action'],'state':'queued','phase':'preflight','started_at':time.time(),
                'run_dir':None,'cancel_requested':False,'result_status':None,'exit_code':None,'artifacts':{}}
            if 'placement' in params:job['placement']=validate_payload(params['placement'],action)
            if replan:job['placement_replan']=replan
            self.jobs[job_id]=job;self.requests[request_id]=job_id;self.active=job_id;self.persist()
            self.task=asyncio.create_task(self.execute(job,argv))
            return {'version':1,'type':'accepted','request_id':request_id,'job_id':job_id,'state':'queued'}

    def bind_directory(self,job,path,before):
        root=(self.project/'results/user_samples').resolve();candidate=Path(path)
        if candidate.is_symlink():raise RequestError('INVALID_RUN_DIR','任务目录不可为符号链接')
        directory=candidate.resolve()
        if directory.parent!=root or str(directory) in before or not directory.is_dir():
            raise RequestError('INVALID_RUN_DIR','任务目录必须是本次新建的 user_samples 子目录')
        job['run_dir']=str(directory);job['artifacts']={k:str(directory/n) for k,n in
            (('result','result.json'),('events','events.jsonl'),('error','ERROR.json'))};self.persist()

    async def read_output(self,job,process,before):
        with (self.store/(job['job_id']+'.log')).open('wb') as log:
            while True:
                line=await process.stdout.readline()
                if not line:break
                log.write(line);log.flush();text=line.decode(errors='replace').strip()
                if text.startswith('GBAG3_EVENT '):
                    event=json.loads(text[len('GBAG3_EVENT '):])
                    if event.get('event')=='run_directory':self.bind_directory(job,event['path'],before)
                    else:
                        job['phase']=event.get('phase') or event.get('event') or job['phase']
                await self.emit({'type':'progress','job_id':job['job_id'],'state':job['state'],
                    'phase':job['phase'],'message':text[:1600],'run_dir':job['run_dir']})

    async def execute(self,job,argv):
        reader=None
        try:
            if job.get('placement'):
                config=build_config(self.project,self.store,job['job_id'],job['action'],job['placement'])
                argv=[*argv,'--config',str(config)];job['placement_config_file']=str(config)
            phase='placing_only' if job['action']=='place_only_home' else 'observing'
            job.update(state='running',phase=phase,execution_argv=list(argv),
                       execution_cwd=str(self.project));self.persist()
            await self.emit({'type':'progress','job_id':job['job_id'],'state':'running','phase':phase,
                            'message':'仅前往放置点并回零，不运行抓取' if phase=='placing_only' else '正在运行已配置的抓取流程'})
            if job['cancel_requested']:
                job['exit_code']=-int(signal.SIGINT)
            elif self.executor:
                await self.executor(self,job,argv)
            else:
                root=self.project/'results/user_samples';root.mkdir(parents=True,exist_ok=True)
                before={str(p.resolve()) for p in root.iterdir()}
                env={**os.environ,'PYTHONUNBUFFERED':'1'};env.pop('PIPER_RUNNER_TOKEN',None)
                extra={'pass_fds':(self.process_lock.fileno(),)} if self.process_lock is not None else {}
                self.process=await asyncio.create_subprocess_exec(*argv,cwd=str(self.project),env=env,
                    stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT,start_new_session=True,
                    limit=1024*1024,**extra)
                job['pid']=self.process.pid;self.persist()
                if job['cancel_requested']:self.interrupt_process()
                reader=asyncio.create_task(self.read_output(job,self.process,before))
                job['exit_code']=await self.process.wait();await reader
            if job['cancel_requested']:
                job.update(state='cancelled_needs_operator_recovery',phase='cancelled',
                           error={'code':'CANCELLED','message':'已请求停止；未自动回零或松爪，需要现场确认'})
            else:
                result={};error={}
                if job.get('run_dir'):
                    directory=Path(job['run_dir'])
                    if (directory/'result.json').is_file():result=json.loads((directory/'result.json').read_text())
                    if (directory/'ERROR.json').is_file():error=json.loads((directory/'ERROR.json').read_text())
                job['result_status']=result.get('status')
                if (job['exit_code']==0 and not error and job['action']=='grasp_bottle'
                        and job['result_status']=='bottle_held_at_transition'
                        and result.get('automatic_release') is False and result.get('automatic_home') is False):
                    job.update(state='holding_at_transition',phase='holding_at_transition',grasp_verified=True)
                elif job['exit_code']==0 and job['result_status']==SUCCESS[job['action']] and not error:
                    if job.get('placement'):
                        verify=verify_placement_home if job['action']=='place_only_home' else verify_release
                        job['placement_verification']=verify(job['run_dir'],job['placement'])
                    if result.get('warnings'):
                        job['warnings']=result['warnings']
                    job.update(state='succeeded',phase='succeeded')
                else:
                    job.update(state='failed',phase='failed',error={'code':'ACTION_NOT_VERIFIED',
                        'message':str(error.get('error') or error.get('message') or '进程退出码或 result.json 的精确状态未通过'),
                        'details':error})
        except Exception as exc:
            if self.process is not None and self.process.returncode is None:
                self.interrupt_process()
                with contextlib.suppress(asyncio.TimeoutError):await asyncio.wait_for(asyncio.shield(self.process.wait()),15)
            job.update(state='failed',phase='failed',error={'code':getattr(exc,'code','RUNNER_ERROR'),'message':str(exc)})
        finally:
            if self.process is not None and self.process.returncode is None:
                # Never free the concurrency slot while its process might move.
                job['state']='cancelled_needs_operator_recovery';job['process_still_running']=True;self.persist()
                await self.emit({'type':'progress',**job,'message':'进程尚未退出，需要现场恢复；不发送 SIGKILL'})
                await self.process.wait()
            if reader and not reader.done():reader.cancel()
            self.process=None;self.active=None;job['finished_at']=time.time();self.persist()
            await self.emit({'type':'completed',**job})

    async def manual_process(self,argv,timeout):
        """Short calibration helper process; holds the single arm slot while it runs."""
        if self.active is not None or self.manual.locked():raise RequestError('BUSY','机械臂已有任务，不排队、不抢占')
        async with self.manual:
            if self.active is not None:raise RequestError('BUSY','机械臂已有任务，不排队、不抢占')
            env={**os.environ,'PYTHONUNBUFFERED':'1'};env.pop('PIPER_RUNNER_TOKEN',None)
            extra={'pass_fds':(self.process_lock.fileno(),)} if self.process_lock is not None else {}
            process=await asyncio.create_subprocess_exec(*argv,cwd=str(self.project),env=env,
                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE,start_new_session=True,**extra)
            try:out,err=await asyncio.wait_for(process.communicate(),timeout)
            except asyncio.TimeoutError:
                if os.name=='posix':os.killpg(process.pid,signal.SIGINT)
                with contextlib.suppress(asyncio.TimeoutError):await asyncio.wait_for(process.wait(),10)
                raise RequestError('TIMEOUT','机械臂辅助程序超时，已请求停止')
            return process.returncode,out.decode(errors='replace'),err.decode(errors='replace')

    async def feedback(self,message):
        if set(message)-{'version','type','request_id','duration_s','strict'}:raise RequestError('UNKNOWN_FIELDS','请求包含未知字段')
        duration=message.get('duration_s',.4);strict=message.get('strict') is True
        if type(duration) not in (int,float) or not .2<=duration<=5:raise RequestError('INVALID_PARAMS','读取时长须为 0.2–5 秒')
        argv=[str(self.project/'.venv/bin/python'),str(Path(__file__).with_name('arm_feedback.py')),'--project',str(self.project),
              '--duration',str(duration),'--min-samples',str(30 if strict else 3),*(['--strict'] if strict else [])]
        code,out,err=await self.manual_process(argv,duration+12)
        lines=[l for l in out.splitlines() if l.startswith('{')]
        if code!=0:
            try:detail=json.loads(err.strip().splitlines()[-1])['error']
            except (ValueError,KeyError,IndexError,TypeError):detail=(err.strip().splitlines() or ['未知错误'])[-1][:400]
            raise RequestError('FEEDBACK_FAILED','读取机械臂反馈失败：'+detail)
        return {'version':1,'type':'feedback','request_id':message.get('request_id'),'arm':json.loads(lines[-1])}

    async def jog(self,message):
        allowed={'version','type','request_id','mode','joint','axis','delta','workspace_clear_confirmed'}
        if set(message)-allowed:raise RequestError('UNKNOWN_FIELDS','请求包含未知字段')
        if message.get('workspace_clear_confirmed') is not True:raise RequestError('CONFIRMATION_REQUIRED','点动前须确认运动区域已清空')
        try:
            from .jog_step import validate
        except ImportError:
            from jog_step import validate
        mode,joint,axis,delta=message.get('mode'),message.get('joint'),message.get('axis'),message.get('delta')
        if type(delta) not in (int,float) or (joint is not None and type(joint) is not int):raise RequestError('INVALID_PARAMS','点动参数类型无效')
        try:validate(mode,joint,axis,float(delta))
        except ValueError as exc:raise RequestError('INVALID_PARAMS',str(exc)) from exc
        health=self.preflight('home')
        if not health['ready']:raise RequestError('PREFLIGHT_FAILED','机械臂 CAN 或占用检查未通过：'+json.dumps(health,ensure_ascii=False))
        argv=[str(self.project/'.venv/bin/python'),str(Path(__file__).with_name('jog_step.py')),'--project',str(self.project),
              '--mode',mode,'--delta',str(float(delta)),'--execute',*(['--joint',str(joint)] if mode=='joint' else ['--axis',axis])]
        await self.emit({'type':'progress','job_id':None,'state':'running','phase':'calibration_jog','message':json.dumps(
            {k:message.get(k) for k in ('mode','joint','axis','delta')},ensure_ascii=False)})
        code,out,err=await self.manual_process(argv,25)
        result=next((json.loads(l[len('JOG_RESULT '):]) for l in out.splitlines() if l.startswith('JOG_RESULT ')),None)
        if code!=0 or not result or result.get('status')!='jog_step_reached':
            tail=(err.strip() or out.strip()).splitlines()
            raise RequestError('JOG_FAILED','点动未完成：'+(tail[-1][:400] if tail else '退出码 '+str(code)))
        return {'version':1,'type':'jog_result','request_id':message.get('request_id'),'result':result}

    def kinematics_sources(self,message):
        if set(message)-{'version','type','request_id'}:raise RequestError('UNKNOWN_FIELDS','请求包含未知字段')
        import base64
        files={}
        for name,relative in KINEMATICS_SOURCES.items():
            try:data=(self.project/relative).read_bytes()
            except OSError as exc:raise RequestError('SOURCE_MISSING','机械臂运动学文件缺失：'+relative) from exc
            files[name]={'path':relative,'sha256':hashlib.sha256(data).hexdigest(),'base64':base64.b64encode(data).decode()}
        return {'version':1,'type':'kinematics_sources','request_id':message.get('request_id'),'files':files}

    # ---------- placement profile install (calibration page) ----------
    def profile_path(self):return Path(placement_module.__file__).with_name('placement_reference.json')

    def profile_idle(self):
        if self.active is not None or self.manual.locked():raise RequestError('BUSY','机械臂有任务在执行，不能更换放置标定')

    def profile_stage(self,message):
        """Validate a new profile against every checked target on THIS arm; builds configs, never runs them."""
        if set(message)-{'version','type','request_id','reference','cases','expected_current_profile_id'}:raise RequestError('UNKNOWN_FIELDS','请求包含未知字段')
        self.profile_idle()
        ref=message.get('reference');cases=message.get('cases')
        if not isinstance(ref,dict) or not isinstance(cases,list) or not 1<=len(cases)<=200:raise RequestError('INVALID_PARAMS','标定文件或检查目标无效')
        current=json.loads(self.profile_path().read_text(encoding='utf-8'))
        if current['profile_id']!=message.get('expected_current_profile_id'):raise RequestError('PROFILE_CHANGED','机械臂上的在用标定与电脑端不一致，请刷新后重试')
        body={k:v for k,v in ref.items() if k not in ('profile_id','active_profile_id')}
        digest=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if ref.get('profile_id')!=digest or ref.get('active_profile_id')!=digest:raise RequestError('INVALID_PROFILE','标定文件编号校验失败')
        if current['profile_id'] not in ref.get('revoked_profile_ids',[]):raise RequestError('INVALID_PROFILE','新标定未作废当前编号')
        model=ref['model']
        for name,key in (('results/eye_in_hand.yaml','arm_calibration_sha256'),('src/eye_in_hand_toolkit/joint_model.py','arm_model_source_sha256')):
            if hashlib.sha256((self.project/name).read_bytes()).hexdigest()!=model[key]:raise RequestError('ARM_CHANGED','机械臂标定/运动学文件与示教时不同：'+name)
        protected=['examples/piper_samples/config.json','examples/piper_samples/bag_config.json','results/eye_in_hand.yaml','src/eye_in_hand_toolkit/joint_model.py']
        before={n:hashlib.sha256((self.project/n).read_bytes()).hexdigest() for n in protected}
        try:tx=Path('/sys/class/net/can0/statistics/tx_packets');tx_before=int(tx.read_text())
        except OSError:tx=None;tx_before=None
        stage=self.store/'profile-stage'/ref['profile_id'];stage.mkdir(parents=True,exist_ok=True)
        if (stage/'configs').exists():shutil.rmtree(stage/'configs')
        original=placement_module.reference;placement_module.reference=lambda:ref  # synchronous section; runner idle
        validated=rejected=0
        try:
            for i,case in enumerate(cases):
                action,payload=case.get('action'),case.get('payload')
                try:
                    validate_payload(payload,action,ref)
                    if action in ('grasp_bottle','grasp_bag'):
                        path=build_config(self.project,stage/'configs','case-%03d'%i,action,payload)
                        config=json.loads(path.read_text())
                        if config['as2w_calibrated_placement']['profile_id']!=ref['profile_id']:raise ValueError('任务配置未使用新编号')
                except (ValueError,KeyError,TypeError,OSError) as exc:
                    raise RequestError('STAGE_FAILED','第 %d 个目标在机械臂端校验失败：%s'%(i+1,exc)) from exc
                validated+=1
                old=json.loads(json.dumps(payload));old['profile_id']=current['profile_id']
                try:validate_payload(old,action,ref)
                except ValueError:rejected+=1
                else:raise RequestError('STAGE_FAILED','旧编号的目标仍被新标定接受')
        finally:placement_module.reference=original
        if {n:hashlib.sha256((self.project/n).read_bytes()).hexdigest() for n in protected}!=before:raise RequestError('STAGE_FAILED','校验期间原抓取配置发生变化')
        delta=None if tx is None else int(tx.read_text())-tx_before
        if delta not in (None,0):raise RequestError('STAGE_FAILED','校验期间 CAN 有发送帧')
        report=dict(passed=True,profile_id=ref['profile_id'],targets_validated=validated,old_profile_rejected=rejected,
                    can_tx_delta=delta,original_configs_unchanged=True,hardware_opened=False,staged_at=time.time())
        atomic_json(stage/'reference.json',ref);atomic_json(stage/'report.json',report)
        return {'version':1,'type':'profile_staged','request_id':message.get('request_id'),'report':report}

    def profile_apply(self,message):
        """Atomically switch placement_reference.json to a staged profile or a backup (rollback)."""
        if set(message)-{'version','type','request_id','profile_id','expected_current_profile_id','source'}:raise RequestError('UNKNOWN_FIELDS','请求包含未知字段')
        self.profile_idle()
        target_id=message.get('profile_id');source=message.get('source')
        if not isinstance(target_id,str) or len(target_id)!=64 or not all(c in '0123456789abcdef' for c in target_id):raise RequestError('INVALID_PARAMS','标定编号无效')
        current_bytes=self.profile_path().read_bytes();current=json.loads(current_bytes)
        if current['profile_id']!=message.get('expected_current_profile_id'):raise RequestError('PROFILE_CHANGED','机械臂上的在用标定已变化，请刷新后重试')
        if source=='staged':
            stage=self.store/'profile-stage'/target_id
            try:report=json.loads((stage/'report.json').read_text())
            except OSError:raise RequestError('NOT_STAGED','该标定尚未在机械臂端完成校验') from None
            if report.get('passed') is not True:raise RequestError('NOT_STAGED','该标定在机械臂端校验未通过')
            new_bytes=(stage/'reference.json').read_bytes()
        elif source=='backup':
            try:new_bytes=(self.store/'profile-backups'/(target_id+'.json')).read_bytes()
            except OSError:raise RequestError('NO_BACKUP','机械臂上没有该编号的备份') from None
        else:raise RequestError('INVALID_PARAMS','来源只能是 staged 或 backup')
        if json.loads(new_bytes)['profile_id']!=target_id:raise RequestError('INVALID_PROFILE','标定文件编号不符')
        backups=self.store/'profile-backups';backups.mkdir(parents=True,exist_ok=True)
        backup=backups/(current['profile_id']+'.json')
        if not backup.exists():backup.write_bytes(current_bytes)
        temp=self.profile_path().with_suffix('.install.tmp');temp.write_bytes(new_bytes);os.replace(temp,self.profile_path())
        loaded=json.loads(self.profile_path().read_text(encoding='utf-8'))['profile_id']
        if loaded!=target_id:raise RequestError('APPLY_FAILED','替换后读取到的编号不一致')
        with (self.store/'audit.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'type':'profile_apply','from':current['profile_id'],'to':target_id,'source':source,'at':time.time()})+'\n')
        return {'version':1,'type':'profile_applied','request_id':message.get('request_id'),
                'previous_profile_id':current['profile_id'],'profile_id':loaded,'runner_restarted':False}

    def interrupt_process(self):
        if self.process is not None and self.process.returncode is None:
            if os.name=='posix':os.killpg(self.process.pid,signal.SIGINT)
            else:self.process.send_signal(signal.SIGINT)

    async def cancel(self,message):
        reply=self.status(message);job=self.jobs[reply['job_id']]
        if job['state'] not in TERMINAL and not job['cancel_requested']:
            job['cancel_requested']=True;job['phase']='cancelling';self.persist();self.interrupt_process()
        return {'version':1,'type':'cancel_ack','job_id':job['job_id'],'state':job['state'],'cancel_requested':job['cancel_requested']}


def create_app(runner):
    app=web.Application(client_max_size=16384);app['runner']=runner
    async def socket_handler(request):
        supplied=request.headers.get('Authorization','')
        if not hmac.compare_digest(supplied,'Bearer '+runner.token):raise web.HTTPUnauthorized()
        # 4 MB: profile_stage carries the new profile plus its checked targets (authenticated only).
        ws=web.WebSocketResponse(heartbeat=5,max_msg_size=4*1024*1024);await ws.prepare(request)
        hello_done=False;runner.clients.add(ws)
        try:
            async for incoming in ws:
                if incoming.type!=WSMsgType.TEXT:continue
                msg={}
                try:
                    msg=json.loads(incoming.data)
                    if not isinstance(msg,dict) or msg.get('version')!=1:raise RequestError('INVALID_PROTOCOL','需要协议 version 1')
                    kind=msg.get('type')
                    if kind=='hello':
                        hello_done=True;reply=runner.hello(msg,request.transport.get_extra_info('sockname')[0])
                    else:
                        if not hello_done:raise RequestError('HELLO_REQUIRED','先完成握手')
                        if kind=='run':reply=await runner.run(msg)
                        elif kind=='status':reply=runner.status(msg)
                        elif kind=='cancel':reply=await runner.cancel(msg)
                        elif kind=='feedback':reply=await runner.feedback(msg)
                        elif kind=='jog':reply=await runner.jog(msg)
                        elif kind=='kinematics_sources':reply=runner.kinematics_sources(msg)
                        elif kind=='profile_stage':reply=runner.profile_stage(msg)
                        elif kind=='profile_apply':reply=runner.profile_apply(msg)
                        else:raise RequestError('INVALID_MESSAGE','不支持的消息类型')
                    await ws.send_json(reply)
                except (ValueError,TypeError,KeyError) as exc:
                    await ws.send_json({'version':1,'type':'error','request_id':msg.get('request_id') if isinstance(msg,dict) else None,
                        'error':{'code':getattr(exc,'code','INVALID_JSON'),'message':str(exc)}})
        finally:runner.clients.discard(ws)
        return ws
    async def close(_):
        if runner.active:
            await runner.cancel({'job_id':runner.active})
            if runner.task:
                with contextlib.suppress(asyncio.TimeoutError):await asyncio.wait_for(asyncio.shield(runner.task),20)
    app.router.add_get('/ws',socket_handler);app.on_shutdown.append(close);return app


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--store',type=Path,required=True)
    p.add_argument('--host',default='0.0.0.0');p.add_argument('--port',type=int,default=8765)
    p.add_argument('--cert',type=Path,required=True);p.add_argument('--key',type=Path,required=True);a=p.parse_args()
    import fcntl
    a.store.mkdir(parents=True,exist_ok=True)
    instance_lock=open(a.store/'instance.lock','a');fcntl.flock(instance_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runner=Runner(a.project,a.store,os.environ.get('PIPER_RUNNER_TOKEN',''));runner.process_lock=instance_lock
    tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.minimum_version=ssl.TLSVersion.TLSv1_2;tls.load_cert_chain(a.cert,a.key)
    web.run_app(create_app(runner),host=a.host,port=a.port,ssl_context=tls,access_log=None)
