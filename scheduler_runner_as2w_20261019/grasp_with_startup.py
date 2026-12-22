"""Run an unchanged bottle/bag script with CAN startup preparation.

Default invocation only describes the selected script. Hardware-dependent
imports and the original main are reached exclusively with --execute.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys

if __package__:
    from .can_startup import install_startup,prepare_can_movej
else:
    from can_startup import install_startup,prepare_can_movej


def selected_script(project,script):
    project=Path(project).resolve();script=Path(script).resolve()
    allowed=[project/'examples/piper_samples'/name for name in ('bottle_pick.py','bag_pick.py')]
    if script not in allowed or not script.is_file():raise ValueError('抓取启动器仅支持原有瓶子和袋子脚本')
    return project,script


def install_project_startup(project):
    project=Path(project).resolve()
    sys.path[:0]=[str(project/'examples/piper_samples'),str(project/'scripts'),str(project/'src')]
    import common
    import bottle_controller
    from eye_in_hand_toolkit.jog_control import read_state,check_state
    from piper_tx_audit import audit_transmit

    def prepare(arm):
        def record(item):
            with (Path(arm.run)/'can_transmit.jsonl').open('a') as stream:
                stream.write(json.dumps(item)+'\n')
        # Engine's readiness hook runs before ObservationTilt installs its normal
        # audit context, so explicitly audit these startup writes as well.
        with audit_transmit(arm.robot,record):
            return prepare_can_movej(arm,read_state,check_state)

    install_startup((common.Controller,bottle_controller.BottleController),prepare)


def main(argv=None):
    parser=argparse.ArgumentParser(description='原抓取流程的 CAN / MOVEJ 启动准备')
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--script',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args,original_args=parser.parse_known_args(argv)
    project,script=selected_script(args.project,args.script)
    if not args.execute:
        print(json.dumps(dict(script=str(script),startup='healthy standby -> CAN/MOVEJ -> original readiness -> grasp',
                              hardware_opened=False,commands_sent=False)))
        return
    install_project_startup(project)
    sys.argv=[str(script),'--execute',*original_args]
    runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':main()
