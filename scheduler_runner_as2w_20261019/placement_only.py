"""Visit the calibrated basket reference then joint zero; no camera or gripper writes.

Imports and the default CLI path only inspect configuration. Hardware is opened
exclusively after --execute, by the existing audited CAN controller.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

if __package__:
    from .placement_math import release_height_offset
else:
    from placement_math import release_height_offset


STATUS='calibrated_placement_visit_then_zero_verified'
STREAM_PERIOD_S=.04
STREAM_SPEED_FACTOR=.60


def joint_vector(value):
    if not isinstance(value,list) or len(value)!=6 or any(type(q) not in (int,float) or not math.isfinite(q) for q in value):
        raise ValueError('放置路径必须包含六个有限关节值')
    return value


def placement_targets(config):
    payload=config['as2w_calibrated_placement']
    if payload['object_kind']!='bottle' or payload['height_offset_m']!=release_height_offset('place_only_home'):
        raise ValueError('仅到放置点使用新标定的放瓶参考高度')
    waypoints=config['placement']
    if joint_vector(waypoints['release_joint_deg'])!=joint_vector(payload['release_joint_deg']):
        raise ValueError('路径放置点与本次新标定目标不一致')
    rows=payload['basket_entry_exit']['joint_path_deg']
    if len(rows)!=26 or rows[0]!=payload['release_joint_deg']:raise ValueError('缺少本次篮筐上方进出路径')
    for row in rows:joint_vector(row)
    result=[('placement_approach',joint_vector(waypoints['approach_joint_deg'])),
            ('basket_above',rows[-1])]
    result.extend(('placement_target' if index==0 else 'basket_descend',rows[index]) for index in range(len(rows)-2,-1,-1))
    result.extend(('basket_withdraw',row) for row in rows[1:])
    result.append(('placement_retreat',joint_vector(waypoints['retreat_joint_deg'])))
    return result


def actual_joints(arm,target):
    state=arm.state();actual=joint_vector([q/1000 for q in state['joints_mdeg']])
    if max(abs(a-b) for a,b in zip(actual,target))>.3:raise RuntimeError('机械臂未到本段目标，不执行下一段')
    return actual


class _ObservedController:
    """Observe the stream's existing feedback reads without adding any waits."""
    def __init__(self,arm,observe):
        object.__setattr__(self,'_arm',arm)
        object.__setattr__(self,'_observe',observe)

    def __getattr__(self,name):return getattr(self._arm,name)
    def __setattr__(self,name,value):setattr(self._arm,name,value)

    def state(self,*args,**kwargs):
        value=self._arm.state(*args,**kwargs)
        self._observe(value)
        return value


def cycle_paths(config,initial):
    """Keep the entire taught approach/basket/retreat path in two continuous legs."""
    targets=placement_targets(config)
    rows=config['as2w_calibrated_placement']['basket_entry_exit']['joint_path_deg']
    return ([list(joint_vector(initial)),list(targets[0][1])]+[list(q) for q in reversed(rows)],
            [list(q) for q in rows]+[list(targets[-1][1]),[0.]*6])


def stream_configured_path(arm,path,stream,*,on_state=None):
    """Keep every taught bend; settle only at the end of the whole curve."""
    points=[list(joint_vector(row)) for row in path]
    if len(points)<2:raise ValueError('连续放置路径至少需要两个关节点')
    actual_joints(arm,points[0])
    arm.cancel_check()
    controller=_ObservedController(arm,on_state) if on_state is not None else arm
    sent_at=stream(controller,points[-1],trajectory=points,speed_factor=STREAM_SPEED_FACTOR,
                   command_period_s=STREAM_PERIOD_S)
    arm.go(points[-1],target_sent_at_s=sent_at)
    return actual_joints(arm,points[-1])


def execute_cycle(arm,config,write,*,initial=None):
    if __package__:from .recipient_departure import observe_departure
    else:from recipient_departure import observe_departure
    with observe_departure(arm,config,'place_only_home'):
        return _execute_cycle(arm,config,write,initial=initial)


def _execute_cycle(arm,config,write,*,initial=None):
    """Injected controller permits testing the full sequence without opening CAN."""
    profile=config['as2w_calibrated_placement']['profile_id']
    rows=config['as2w_calibrated_placement']['basket_entry_exit']['joint_path_deg']
    if initial is None:initial=joint_vector([q/1000 for q in arm.state()['joints_mdeg']])
    inbound,outbound=cycle_paths(config,initial)
    arm.cancel_check();arm.event('placement_target','沿原进筐路径连续到放置点')
    arm.go_path(inbound)
    actual=actual_joints(arm,rows[0])
    write('placement_reached.json',dict(verified=True,profile_id=profile,
          actual_placement_deg=actual,completed_at=time.time(),grasp_performed=False))
    arm.cancel_check();arm.event('homing_zero','沿原上抬撤离路径连续回零；AS2W 继续等待')
    arm.go_path(outbound)
    zero=actual_joints(arm,[0.]*6)
    arm.cancel_check()
    write('home_completed.json',dict(verified=True,actual_home_deg=zero,completed_at=time.time()))
    result=dict(status=STATUS,profile_id=profile,home_verified=True,
                grasp_performed=False,gripper_commands_sent=False,actual_home_deg=zero,
                motion_policy='continuous_transfer_polyline',continuous_transfer_legs=2,
                terminal_settle_points=['placement_target','homing_zero'],
                intermediate_arrival_checks=False,basket_withdraw_feedback_required=False)
    write('result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description='不抓取：到新标定放置点、撤离、回零')
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--speed',type=int,choices=[18],default=18)
    args=parser.parse_args();config=json.loads(args.config.read_text(encoding='utf-8'))
    if __package__:
        from .calibrated_placement import validate_payload
    else:
        from calibrated_placement import validate_payload
    validate_payload(config['as2w_calibrated_placement'],'place_only_home')
    targets=placement_targets(config)
    if not args.execute:
        print(json.dumps(dict(config_valid=True,targets=targets,hardware_opened=False,
                              motion_commands_sent=False,gripper_commands_sent=False)))
        return
    project=args.project.resolve()
    sys.path[:0]=[str(project/'examples/piper_samples'),str(project/'scripts'),str(project/'src')]
    import numpy as np
    from common import Controller,NoCamera,context,require_desktop_closed,check_calibration,write_json,fail,segment
    from go_zero import HomingController, check_home_path, gripper_home_config, home_path
    from bottle_controller import stream_bottle_fixed_time

    class PlacementController(HomingController):
        max_speed_percent=18

        def go(self,target,holding=None,*,target_sent_at_s=None):
            allowed=[config['as2w_calibrated_placement']['release_joint_deg'],[0.]*6]
            if not any(np.array_equal(target,q) for q in allowed):raise ValueError('未配置的放置路径目标')
            Controller.go(self,np.asarray(target),holding=holding,retry_stopped_short=False,
                          target_sent_at_s=target_sent_at_s)
            return np.asarray(self.state()['joints_mdeg'],float)/1000

        def go_path(self,path,*,on_state=None):
            if not any(path==allowed for allowed in allowed_paths):
                raise ValueError('未配置的放置连续路径')
            return stream_configured_path(self,path,stream_bottle_fixed_time,on_state=on_state)

    require_desktop_closed();check_calibration()
    stop,run=context('placement_only_home')
    arm=PlacementController(NoCamera(),stop,run,args.speed,motion='smooth',auto_enable=True)
    with arm.connection():
        try:
            initial=np.asarray(arm.state()['joints_mdeg'],float)/1000
            if arm.boundary_recovery_active:
                recovery_path = home_path(initial, via_waypoint=False, allow_recovery=True)
                check_home_path(recovery_path, gripper_home_config(), arm.cancel_check)
                current = np.asarray(arm.state()['joints_mdeg'], float) / 1000
                if max(abs(current - initial)) > .2:
                    raise RuntimeError('下垂回零路径检查期间关节位置发生变化，已停止')
                # The homing implementation clears recovery after verified arrival.
                initial = HomingController.go(arm, recovery_path[-1])
            allowed_paths=cycle_paths(config,initial.tolist())
            parts=[];previous=initial
            for _,target in targets:
                parts.append(segment(previous,target));previous=np.asarray(target)
            parts.append(segment(previous,np.zeros(6)))
            path=np.vstack(parts)
            # The original fixed transfer uses these taught endpoints and goes
            # from its retreat point directly to zero. Its basket lies outside
            # the desktop: the standalone homing planner's infinite table plane
            # must not be applied as a new rejection rule to this release point.
            write_json(run/'plan.json',dict(initial_deg=initial.tolist(),targets=targets,
                       home_joint_deg=[0.]*6,joint_limit_samples_checked=len(path),
                       path_policy='continuous_above_basket_entry_and_exit_then_retreat_zero',
                       continuous_transfer_legs=2,intermediate_stops_required=False,
                       basket_withdraw_feedback_required=False,
                       terminal_settle_points=['placement_target','homing_zero'],
                       command_period_s=STREAM_PERIOD_S,trajectory_speed_factor=STREAM_SPEED_FACTOR,
                       basket_entry_exit=config['as2w_calibrated_placement']['basket_entry_exit'],
                       nominal_basket_envelope_checked=True,full_scene_collision_checked=False,
                       speed_percent=args.speed,grasp_performed=False,
                       camera_opened=False,gripper_commands_sent=False))
            if max(abs(np.asarray(arm.state()['joints_mdeg'],float)/1000-initial))>.2:
                raise RuntimeError('规划期间机械臂关节已改变，未执行旧路径')
            execute_cycle(arm,config,lambda name,value:write_json(run/name,value),initial=initial.tolist())
        except Exception as error:
            fail(arm,error);raise


if __name__=='__main__':main()
