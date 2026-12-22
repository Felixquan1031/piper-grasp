"""Wait for order-bound placement after grasp and lift, before transfer.

The original grasp, startup, motion and release functions are loaded at runtime.
Without --execute this module never imports hardware-dependent project modules.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

if __package__:
    from .recipient_departure import observe_departure
else:
    from recipient_departure import observe_departure


def wait_for_recipient(arm,width,config,control,*,phase='waiting_for_recipient'):
    control=Path(control)
    print('GBAG3_EVENT '+json.dumps({'event':phase,'phase':phase}),flush=True)
    while not control.is_file():
        arm.cancel_check()
        arm.state(holding=width)
        time.sleep(.1)
    arm.cancel_check()
    release=json.loads(control.read_text(encoding='utf8'))
    path=control.parent/'config.json'
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=release['config_sha256']:
        raise ValueError('本单放置配置不一致，未继续释放')
    updated=json.loads(data)
    # Only the per-task release point changes. Grasp/transfer settings stay current.
    config['placement']=updated['placement']
    config['as2w_calibrated_placement']=updated['as2w_calibrated_placement']
    print('GBAG3_EVENT '+json.dumps({'event':'recipient_ready','phase':'transferring',
        'recipient_device_id':release['recipient_device_id']}),flush=True)


def install_boundary(action,module,control):
    if action=='grasp_bottle':
        release=importlib.import_module('bottle_resume_release')
        original=release.fixed_transfer_and_release
        def transfer(arm,width,config,*args,**kwargs):
            if config['bottle_transfer'].get('stop_at_observation_transition',False):
                return original(arm,width,config,*args,**kwargs)
            wait_for_recipient(arm,width,config,control)
            config['bottle_transfer']={**config['bottle_transfer'],'return_via_placement_trace':True}
            with observe_departure(arm,config,action):
                return original(arm,width,config,*args,**kwargs)
        release.fixed_transfer_and_release=transfer
    else:
        original=module.finish_fixed_waypoints
        def transfer(arm,width,config,lift_evidence,*,lift_scene,lift_target=None,
                     lift_path=None,lift_time_s=None,attachment):
            evidence=module.complete_lift_for_placement(arm,width,config,lift_evidence,
                lift_target=lift_target,lift_path=lift_path,lift_time_s=lift_time_s,
                lift_scene=lift_scene,attachment=attachment)
            hold=module.prepare_transfer_hold(arm,width,config)
            wait_for_recipient(arm,width,config,control,phase='waiting_for_placement')
            with observe_departure(arm,config,action):
                return original(arm,width,config,evidence,lift_scene=lift_scene,attachment=attachment,
                                transfer_hold=hold)
        module.finish_fixed_waypoints=transfer


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True);p.add_argument('--script',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True);p.add_argument('--execute',action='store_true')
    args,remaining=p.parse_known_args(argv)
    if __package__:from . import grasp_with_startup as startup
    else:import grasp_with_startup as startup
    project,script=startup.selected_script(args.project,args.script)
    if not args.execute:
        print(json.dumps(dict(script=str(script),deferred_release=True,hardware_opened=False,commands_sent=False)))
        return
    config_path=Path(remaining[remaining.index('--config')+1]) if '--config' in remaining else (
        script.parent/('config.json' if script.stem=='bottle_pick' else 'bag_config.json'))
    settings=json.loads(config_path.read_text(encoding='utf8'))
    transfer_key='bottle_transfer' if script.stem=='bottle_pick' else 'bag_transfer'
    if settings.get(transfer_key,{}).get('profile')!='fixed_waypoints':
        raise ValueError('当前抓取入口的转运衔接点已变化，未连接硬件')
    startup.install_project_startup(project)
    # Import by its canonical name so the boundary patch affects its own globals.
    module=importlib.import_module(script.stem)
    action='grasp_bottle' if script.stem=='bottle_pick' else 'grasp_bag'
    install_boundary(action,module,args.control)
    sys.argv=[str(script),'--execute',*remaining]
    module.main()


if __name__=='__main__':main()
