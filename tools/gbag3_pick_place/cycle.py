#!/usr/bin/env python3
"""One-command PiPER takeout-bag pick, table return, and homing cycle."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:  # The real robot runtime is Linux/POSIX only.
    fcntl=None


TOOL_DIR=Path(__file__).resolve().parent
PROJECT_ROOT=TOOL_DIR.parents[1]
DEFAULT_CONFIG=TOOL_DIR/'tool_config.json'
VENV_PYTHON=PROJECT_ROOT/'.venv/bin/python'
RUN_DIRECTORY_PATTERN=re.compile(r'^日志目录:\s*(.+?)\s*$')
ANSI_PATTERN=re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
EVENT_PREFIX='GBAG3_EVENT '
RELEASE_STATUS='gbag_table_return_release_completed'
HOME_STATUS='zero_reached'


@dataclass(frozen=True)
class Stage:
    name:str
    description:str
    command:tuple[str,...]
    cwd:Path


def read_config(path:Path):
    path=path.resolve()
    data=json.loads(path.read_text())
    if type(data.get('schema_version')) is not int or data['schema_version']!=1:
        raise ValueError('工具配置 schema_version 必须为 1')
    timeout=data.get('planning_timeout_s')
    if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not 1<=timeout<=300:
        raise ValueError('planning_timeout_s 必须在 1–300 秒内')
    if type(data.get('headless')) is not bool:
        raise ValueError('headless 必须为布尔值')
    for key in ('no_planning_timeout','experimental_handle_base_contact','auto_enable_arm'):
        if type(data.get(key,False)) is not bool:
            raise ValueError(f'{key} 必须为布尔值')
    home_speed=data.get('home_speed_percent',9)
    if isinstance(home_speed,bool) or not isinstance(home_speed,int) or not 1<=home_speed<=30:
        raise ValueError('home_speed_percent 必须是 1–30 的整数')
    task=Path(data.get('task_config',''))
    if not task.is_absolute():task=(path.parent/task).resolve()
    if not task.is_file():raise ValueError('找不到 gbag3 任务配置：'+str(task))
    try:task.relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise ValueError('task_config 必须位于当前项目内') from error
    return {**data,'planning_timeout_s':float(timeout),'home_speed_percent':home_speed,
            'task_config_path':task}


def require_runtime():
    if os.name!='posix' or fcntl is None:
        raise RuntimeError('当前机械臂工具仅支持 Linux/POSIX 运行环境')
    required=(VENV_PYTHON,PROJECT_ROOT/'examples/piper_samples/gbag3.py',
              PROJECT_ROOT/'examples/piper_samples/go_zero.py')
    missing=[str(path) for path in required if not path.is_file()]
    if missing:raise RuntimeError('工具运行入口缺失：'+', '.join(missing))
    not_executable=[str(VENV_PYTHON)] if not os.access(VENV_PYTHON,os.X_OK) else []
    if not_executable:raise RuntimeError('工具运行入口不可执行：'+', '.join(not_executable))


def build_stages(config):
    sample=PROJECT_ROOT/'examples/piper_samples'
    python=str(VENV_PYTHON)
    home=(python,str(sample/'go_zero.py'),'--direct','--close-gripper-after-zero',
          '--speed',str(config['home_speed_percent']))
    if config.get('auto_enable_arm'):
        home=(*home,'--auto-enable')
    home=(*home,'--execute')
    pick=[python,str(sample/'gbag3.py'),'--execute','--auto-observe',
          '--planning-timeout',f"{config['planning_timeout_s']:g}",
          '--config',str(config['task_config_path'])]
    if config['headless']:pick.append('--no-view')
    if config.get('no_planning_timeout'):pick.append('--no-planning-timeout')
    if config.get('experimental_handle_base_contact'):
        pick.append('--experimental-handle-base-contact')
    return [
        Stage('initial_home','回归六轴零位并闭合空夹爪',home,sample),
        Stage('pick_place','后方观察、提手识别、夹取抬升并放回桌面',tuple(pick),PROJECT_ROOT),
        Stage('final_home','释放成功后回归六轴零位并闭合空夹爪',home,sample),
    ]


def atomic_json(path:Path,value):
    temporary=path.with_name(path.name+'.tmp')
    payload=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
    with temporary.open('w',encoding='utf-8') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    flags=os.O_RDONLY|getattr(os,'O_DIRECTORY',0)
    directory=os.open(path.parent,flags)
    try:os.fsync(directory)
    finally:os.close(directory)


def time_fields(prefix,epoch=None):
    epoch=time.time() if epoch is None else float(epoch)
    local=datetime.fromtimestamp(epoch).astimezone()
    utc=datetime.fromtimestamp(epoch,timezone.utc)
    return {f'{prefix}_at':epoch,
            f'{prefix}_at_local':local.isoformat(timespec='milliseconds'),
            f'{prefix}_at_utc':utc.isoformat(timespec='milliseconds')}


def error_fields(error):
    return {'error_type':type(error).__name__,'error_message':str(error)}


def parse_run_directory(line):
    clean=ANSI_PATTERN.sub('',line).strip()
    if clean.startswith(EVENT_PREFIX):
        try:event=json.loads(clean[len(EVENT_PREFIX):])
        except json.JSONDecodeError:return None
        if (isinstance(event,dict) and event.get('event')=='run_directory'
                and isinstance(event.get('path'),str) and event['path'].strip()):
            return event['path'].strip()
        return None
    match=RUN_DIRECTORY_PATTERN.match(clean)
    return match.group(1) if match else None


def git_revision():
    try:
        return subprocess.check_output(
            ['git','rev-parse','HEAD'],cwd=PROJECT_ROOT,text=True,
            stderr=subprocess.DEVNULL,timeout=3).strip()
    except (OSError,subprocess.SubprocessError):return None


def run_stage(stage:Stage,run_dir:Path,environment):
    log_path=run_dir/(stage.name+'.log')
    generated=[]
    started=time.time()
    print(f"\n[{stage.name}] {stage.description}",flush=True)
    print('命令：'+' '.join(stage.command),flush=True)
    process=None
    with log_path.open('w') as log:
        try:
            process=subprocess.Popen(stage.command,cwd=stage.cwd,env=environment,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                bufsize=1,start_new_session=True)
            assert process.stdout is not None
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
                directory=parse_run_directory(line)
                if directory and (not generated or generated[-1]!=directory):generated.append(directory)
            code=process.wait()
        except BaseException as error:
            if process is not None and process.poll() is None:
                first_signal=signal.SIGINT if isinstance(error,KeyboardInterrupt) else signal.SIGTERM
                try:os.killpg(process.pid,first_signal)
                except ProcessLookupError:pass
                try:process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    try:os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        process.wait()
            raise
        finally:
            log.flush();os.fsync(log.fileno())
    return {'name':stage.name,'description':stage.description,
        'command':list(stage.command),'cwd':str(stage.cwd),**time_fields('started',started),
        **time_fields('finished'),'exit_code':code,'outcome':'completed','log':str(log_path),
        'generated_run_directories':generated,
        'latest_generated_run_directory':generated[-1] if generated else None}


def stage_record(stage,run_dir,started):
    return {'name':stage.name,'description':stage.description,
            'command':list(stage.command),'cwd':str(stage.cwd),
            **time_fields('started',started),'log':str(run_dir/(stage.name+'.log'))}


def verify_pick_release(result):
    directory=result.get('latest_generated_run_directory')
    if not directory:
        rows=result.get('generated_run_directories') or []
        directory=rows[-1] if rows else None
    if not directory:raise RuntimeError('抓取放置阶段未报告结构化运行目录')
    run_dir=Path(directory).resolve();allowed=(PROJECT_ROOT/'results/user_samples').resolve()
    try:run_dir.relative_to(allowed)
    except ValueError as error:
        raise RuntimeError('抓取放置阶段报告了项目外运行目录') from error
    result_path=run_dir/'result.json'
    try:payload=json.loads(result_path.read_text())
    except (OSError,json.JSONDecodeError) as error:
        raise RuntimeError('抓取放置阶段未生成可读的 result.json，不执行最终回零') from error
    if payload.get('status')!=RELEASE_STATUS or payload.get('released') is not True:
        raise RuntimeError('子任务未明确确认桌面释放成功，不执行最终回零')
    return {'confirmed':True,'confirmation_scope':'gripper release command and feedback',
            'physical_release_visually_verified':payload.get('physical_release_visually_verified') is True,
            'child_status':payload['status'],'result_file':str(result_path),
            'released_opening_feedback_mm':payload.get('released_opening_feedback_mm')}


def verify_final_home(result):
    directory=result.get('latest_generated_run_directory')
    if not directory:
        rows=result.get('generated_run_directories') or []
        directory=rows[-1] if rows else None
    if not directory:raise RuntimeError('最终回零阶段未报告结构化运行目录')
    run_dir=Path(directory).resolve();allowed=(PROJECT_ROOT/'results/user_samples').resolve()
    try:run_dir.relative_to(allowed)
    except ValueError as error:
        raise RuntimeError('最终回零阶段报告了项目外运行目录') from error
    result_path=run_dir/'result.json'
    try:payload=json.loads(result_path.read_text())
    except (OSError,json.JSONDecodeError) as error:
        raise RuntimeError('最终回零阶段未生成可读的 result.json') from error
    state=payload.get('state') or {};joints=state.get('joints_mdeg')
    if (payload.get('status')!=HOME_STATUS or payload.get('mode')!='direct_zero'
            or not isinstance(joints,list) or len(joints)!=6
            or any(isinstance(x,bool) or not isinstance(x,(int,float))
                   or not math.isfinite(x) or abs(x)>=200 for x in joints)
            or state.get('arm_status')!=0 or state.get('motion_status')!=0
            or state.get('error_code')!=0):
        raise RuntimeError('最终回零结果未明确确认六轴零位、停稳且无故障')
    motors=state.get('motors')
    if (not isinstance(motors,list) or len(motors)!=6
            or any(motor.get('enabled') is not True or motor.get('fault') is not False
                   for motor in motors if isinstance(motor,dict))
            or any(not isinstance(motor,dict) for motor in motors)):
        raise RuntimeError('最终回零结果未明确确认六轴驱动全部使能且无故障')
    gripper=payload.get('gripper_home') or {}
    target=gripper.get('target_feedback_mm');actual=gripper.get('actual_feedback_mm')
    numeric=(target,actual,gripper.get('logical_position_mm'))
    if (gripper.get('zero_definition')!='full_close'
            or gripper.get('encoder_zero_changed') is not False
            or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x)
                   for x in numeric)
            or abs(actual-target)>1.):
        raise RuntimeError('最终回零结果未明确确认夹爪在六轴到位后稳定闭合')
    return {'confirmed':True,
            'confirmation_scope':'six-axis zero/stopped/healthy and stable full-close feedback',
            'child_status':payload['status'],'result_file':str(result_path),
            'joints_mdeg':joints,'closed_target_feedback_mm':target,
            'closed_actual_feedback_mm':actual}


def execute_cycle(config,run_dir:Path,runner=run_stage,release_verifier=verify_pick_release,
                  home_verifier=verify_final_home):
    environment=os.environ.copy()
    environment.update(PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    report={'schema_version':2,'status':'running',**time_fields('started'),
        'git_revision':git_revision(),'tool_config':{
            key:(str(value) if isinstance(value,Path) else value)
            for key,value in config.items()},'stages':[],
        'stages_completed':[],'release_confirmation':None,'final_home_confirmation':None,
        'final_home_stage_started':False,'final_home_stage_completed':False,
        'failure_policy':'中间失败立即停止；未确认释放成功时绝不自动执行最终回零；最终零位及闭爪证据不完整时不报告循环完成'}
    atomic_json(run_dir/'cycle.json',report)
    for stage in build_stages(config):
        started=time.time();current=stage_record(stage,run_dir,started)
        report['current_stage']=current
        if stage.name=='final_home':report['final_home_stage_started']=True
        atomic_json(run_dir/'cycle.json',report)
        try:
            result=runner(stage,run_dir,environment)
            if not isinstance(result,dict) or type(result.get('exit_code')) is not int:
                raise RuntimeError('阶段运行器未返回有效整数退出码')
        except KeyboardInterrupt as error:
            partial={**current,**time_fields('finished'),'exit_code':None,
                     'outcome':'interrupted',**error_fields(error)}
            report['stages'].append(partial);report.pop('current_stage',None)
            report.update(status='interrupted',failed_stage=stage.name,
                          **time_fields('finished'),
                          note='已向当前阶段发送停止信号；未自动执行后续阶段或最终回零')
            atomic_json(run_dir/'cycle.json',report);raise
        except Exception as error:
            partial={**current,**time_fields('finished'),'exit_code':None,
                     'outcome':'error',**error_fields(error)}
            report['stages'].append(partial);report.pop('current_stage',None)
            report.update(status='error',failed_stage=stage.name,
                          **time_fields('finished'),**error_fields(error))
            atomic_json(run_dir/'cycle.json',report);raise
        report['stages'].append(result);report.pop('current_stage',None)
        if result['exit_code']==0:report['stages_completed'].append(stage.name)
        if result['exit_code']!=0:
            report.update(status='failed',failed_stage=stage.name,
                          **time_fields('finished'))
            atomic_json(run_dir/'cycle.json',report)
            return int(result['exit_code']) or 1
        if stage.name=='pick_place':
            try:report['release_confirmation']=release_verifier(result)
            except Exception as error:
                result['release_confirmation_error']=error_fields(error)
                report.update(status='failed',failed_stage=stage.name,
                              **time_fields('finished'),**error_fields(error))
                atomic_json(run_dir/'cycle.json',report);return 1
        if stage.name=='final_home':
            try:report['final_home_confirmation']=home_verifier(result)
            except Exception as error:
                result['final_home_confirmation_error']=error_fields(error)
                report.update(status='failed',failed_stage=stage.name,
                              **time_fields('finished'),**error_fields(error))
                atomic_json(run_dir/'cycle.json',report);return 1
            report['final_home_stage_completed']=True
        atomic_json(run_dir/'cycle.json',report)
    report.update(status='complete',**time_fields('finished'))
    atomic_json(run_dir/'cycle.json',report)
    return 0


def offline_check(config):
    require_runtime()
    command=[str(VENV_PYTHON),str(PROJECT_ROOT/'examples/piper_samples/gbag3.py'),'--check-waypoints',
             '--config',str(config['task_config_path'])]
    if config.get('experimental_handle_base_contact'):
        command.append('--experimental-handle-base-contact')
    try:
        completed=subprocess.run(command,cwd=PROJECT_ROOT,text=True,
            capture_output=True,timeout=60)
    except subprocess.TimeoutExpired:
        raise RuntimeError('gbag3 固定端点离线检查超过 60 秒') from None
    if completed.returncode:
        sys.stderr.write(completed.stdout+completed.stderr)
        raise RuntimeError('gbag3 固定端点离线检查失败')
    waypoints=json.loads(completed.stdout)
    if waypoints.get('status')!='endpoints_clear':
        raise RuntimeError('gbag3 固定端点不是 endpoints_clear')
    task_config=json.loads(config['task_config_path'].read_text())
    return {'status':'toolkit_ready','motion_commanded':False,
        'project_root':str(PROJECT_ROOT),'task_config':str(config['task_config_path']),
        'planning_timeout_s':config['planning_timeout_s'],
        'no_planning_timeout':config.get('no_planning_timeout',False),
        'experimental_handle_base_contact':config.get('experimental_handle_base_contact',False),
        'auto_enable_arm':config.get('auto_enable_arm',False),
        'adaptive_second_view':task_config.get('adaptive_second_view',False),
        'visual_lift_verification':task_config.get('visual_lift_verification',True),
        'motion_speeds_percent':{
            'home':config['home_speed_percent'],
            **{stage:task_config.get(stage+'_speed_percent') for stage in
               ('observe','approach','lift','transfer','release','retreat')},
        },
        'final_home_policy':'direct six-axis zero, then stable full-close gripper feedback',
        'stage_order':[stage.name for stage in build_stages(config)],
        'waypoint_check':waypoints}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='离线检查；不连接相机/CAN，不运动')
    mode.add_argument('--execute',action='store_true',help='执行完整真实机械臂循环')
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--no-planning-timeout',action='store_true',
                        help='按有限候选搜完结束，不设规划总时限')
    parser.add_argument('--experimental-handle-base-contact',action='store_true',
                        help='试验：允许已夹持提手与夹爪基座接触')
    args=parser.parse_args();config=read_config(args.config)
    config.update(
        no_planning_timeout=(config.get('no_planning_timeout',False)
                             or args.no_planning_timeout),
        experimental_handle_base_contact=(config.get('experimental_handle_base_contact',False)
                                          or args.experimental_handle_base_contact))
    if args.check:
        try:result=offline_check(config)
        except RuntimeError as error:
            print('离线检查失败：'+str(error),file=sys.stderr);return 2
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    require_runtime()
    result_root=PROJECT_ROOT/'results/tool_cycles';result_root.mkdir(parents=True,exist_ok=True)
    lock_path=result_root/'.gbag3_pick_place.lock'
    with lock_path.open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('另一个外卖袋完整循环工具正在运行')
        lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
        run_dir=result_root/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_gbag3_cycle')
        run_dir.mkdir()
        print('完整循环日志目录:',run_dir,flush=True)
        try:return execute_cycle(config,run_dir)
        except KeyboardInterrupt:return 130
        except Exception as error:
            report_path=run_dir/'cycle.json'
            try:report=json.loads(report_path.read_text()) if report_path.exists() else {}
            except (OSError,json.JSONDecodeError):report={}
            if report.get('status')=='running':
                report.update(status='error',**time_fields('finished'),**error_fields(error))
                atomic_json(report_path,report)
            raise


if __name__=='__main__':raise SystemExit(main())
