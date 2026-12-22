"""Call the live GPU grasp implementation with the existing recipient wait.

Default invocation only inspects source/arguments; no project hardware imports.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys

if __package__:
    from .gpu_pickup_contract import describe,GPU_FLAGS
    from .deferred_grasp import install_boundary
else:
    from gpu_pickup_contract import describe,GPU_FLAGS
    from deferred_grasp import install_boundary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True);p.add_argument('--script',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True);p.add_argument('--execute',action='store_true')
    args,remaining=p.parse_known_args(argv)
    if __package__:from . import grasp_with_startup as startup
    else:import grasp_with_startup as startup
    project,script=startup.selected_script(args.project,args.script)
    action='grasp_bottle' if script.stem=='bottle_pick' else 'grasp_bag'
    entry=describe(project,action)
    if not args.execute:
        print(json.dumps({**entry,'deferred_release':True,'hardware_opened':False,'commands_sent':False}))
        return
    config_path=Path(remaining[remaining.index('--config')+1]) if '--config' in remaining else (
        script.parent/('config.json' if action=='grasp_bottle' else 'bag_config.json'))
    config=json.loads(config_path.read_text(encoding='utf8'))
    key='bottle_transfer' if action=='grasp_bottle' else 'bag_transfer'
    if config.get(key,{}).get('profile')!='fixed_waypoints':
        raise ValueError('当前转运衔接接口已变化，未连接硬件')
    startup.install_project_startup(project)
    original=importlib.import_module(script.stem)
    # The GPU entry uses the canonical bag module's post-close transfer hook.
    install_boundary(action,original,args.control)
    target=original if action=='grasp_bottle' else importlib.import_module('bag_graspgenx_pick')
    command=['--execute','--config',str(config_path),*remaining,*GPU_FLAGS[action]]
    previous=sys.argv
    try:
        sys.argv=[entry['entry'],*command]
        return target.main() if action=='grasp_bottle' else target.main(command)
    finally:sys.argv=previous


if __name__=='__main__':main()
