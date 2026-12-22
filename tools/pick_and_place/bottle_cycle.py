#!/usr/bin/env python3
"""Check the initial position and run the configured bottle hold or delivery."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


TOOL_DIR=Path(__file__).resolve().parent
PROJECT_ROOT=TOOL_DIR.parents[1]
PYTHON=PROJECT_ROOT/'.venv/bin/python'
SAMPLES=PROJECT_ROOT/'examples/piper_samples'


def load_config(path):
    path=path.resolve();value=json.loads(path.read_text())
    if value.get('schema_version')!=1:raise ValueError('饮料瓶循环配置版本必须为 1')
    task=Path(value.get('task_config',''))
    if not task.is_absolute():task=(path.parent/task).resolve()
    try:task.relative_to(PROJECT_ROOT)
    except ValueError as error:raise ValueError('饮料瓶任务配置必须位于项目内') from error
    if not task.is_file():raise ValueError('找不到饮料瓶任务配置')
    timeout=value.get('planning_timeout_s',120)
    if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not 1<=timeout<=120:
        raise ValueError('饮料瓶规划时间必须在 1–120 秒')
    if type(value.get('auto_enable_arm',False)) is not bool:
        raise ValueError('auto_enable_arm 必须为布尔值')
    if type(value.get('record_act_approach',False)) is not bool:
        raise ValueError('record_act_approach 必须为布尔值')
    return {**value,'task_config_path':task,'planning_timeout_s':float(timeout)}


def run(command):
    process=subprocess.Popen(command,cwd=PROJECT_ROOT,text=True,stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             env={**os.environ,'PYTHONUNBUFFERED':'1'})
    assert process.stdout is not None
    for line in process.stdout:print(line,end='',flush=True)
    return process.wait()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--execute',action='store_true')
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args(argv);config=load_config(args.config)
    if args.check and config.get('record_act_approach',False):
        parser.error('ACT 采集仅可执行正常抓瓶流程，不能与 --check 一起使用')
    bottle=[str(PYTHON),str(SAMPLES/'bottle_pick.py'),'--config',
            str(config['task_config_path'])]
    if args.check:
        return run([*bottle,'--check-waypoints'])
    task_config=json.loads(config['task_config_path'].read_text())
    reviewed=task_config.get('grasp_table_contact_reviewed',True)
    if type(reviewed) is not bool:
        raise ValueError('夹爪碰桌复核标记必须为布尔值；禁止自动回零')
    if not reviewed:
        raise RuntimeError('上次水瓶抓取报告夹爪碰桌，工具/桌面净空尚未实机复核；'
                           '禁止自动回零或重试抓取。请先排除实际接触并更新水瓶专用安全标记。')
    home=[str(PYTHON),str(SAMPLES/'go_zero.py'),'--execute','--direct','--speed','18',
          '--close-gripper-after-zero']
    if config.get('auto_enable_arm'):home.append('--auto-enable')
    pick=[*bottle,'--execute','--auto-observe','--motion','smooth','--speed','18',
          '--planning-timeout',f"{config['planning_timeout_s']:g}"]
    if config.get('headless',True):pick.append('--no-view')
    if config.get('record_act_approach',False):pick.append('--record-act-approach')
    integrated_home=task_config.get('bottle_transfer',{}).get('profile') in ('low_v2','fixed_waypoints')
    if integrated_home:
        if task_config['bottle_transfer'].get('return_home_after_release') is not True:
            raise ValueError('水瓶完整循环必须配置释放后回零')
        # The pick process owns all motion after the initial position check.
        initial=[str(PYTHON),str(SAMPLES/'bottle_resume_release.py'),'--home-only',
                 '--execute','--speed','18','--config',str(config['task_config_path'])]
        label=('pick_and_hold' if task_config['bottle_transfer'].get('stop_at_observation_transition')
               else 'pick_place_and_home')
        stages=(('initial_home',initial),(label,pick))
    else:
        stages=(('initial_home',home),('pick_place',pick),('final_home',home))
    for label,command in stages:
        print(f'\n[{label}]',flush=True)
        code=run(command)
        if code:return code
    return 0


if __name__=='__main__':raise SystemExit(main())
