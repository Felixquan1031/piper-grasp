"""Read existing arm feedback to publish recipient clearance; never send commands."""
from piper_gripper.release import confirmed_empty
import contextlib
import copy
import hashlib
import json
import math
from pathlib import Path
import time

if __package__:
    from .calibrated_placement import forward, reference, vector
else:
    from calibrated_placement import forward, reference, vector


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def tcp(joints, ref):
    model=ref['model'];pose=forward(vector(joints,6),model['arm_kinematic_model'])
    tool=model['bottle_tcp_offset_in_flange_m']
    return [pose[i][3]+sum(pose[i][j]*tool[j] for j in range(3)) for i in range(3)]


def clearance_height(placement, ref):
    # Same calibrated basket rim and clearance used by validate_basket_path.
    # Even an already-high bag release must first rise another 3 cm.
    return max(placement['bottle_center_tcp_m'][2]+ref['model'].get('basket_height_m',.175)+.03,
               placement['release_tcp_m'][2]+.03)


def source_receipt(directory, placement, action):
    name='placement_reached.json' if action=='place_only_home' else 'release_completed.json'
    result=json.loads((Path(directory)/name).read_text(encoding='utf8'))
    key='actual_placement_deg' if action=='place_only_home' else 'actual_release_deg'
    actual=vector(result.get(key),6)
    if max(abs(a-b) for a,b in zip(actual,placement['release_joint_deg']))>.35:
        raise ValueError('本次放置反馈与本单目标不一致')
    if action=='place_only_home':
        if result.get('verified') is not True or result.get('profile_id')!=placement['profile_id']:
            raise ValueError('放置点到位回执尚未确认')
    elif not math.isfinite(result.get('released_opening_feedback_mm',float('nan'))):
        raise ValueError('本次松爪反馈尚未确认')
    return name


def verify_departure(directory, placement, action, ref=None):
    """Recompute the saved feedback proof; a progress message alone is insufficient."""
    ref=ref or reference();directory=Path(directory)
    result=json.loads((directory/'recipient_clear.json').read_text(encoding='utf8'))
    expected=clearance_height(placement,ref)
    if (result.get('version')!=1 or result.get('verified') is not True or
            result.get('action')!=action or result.get('profile_id')!=placement['profile_id'] or
            result.get('placement_sha256')!=fingerprint(placement) or
            result.get('source_receipt')!=source_receipt(directory,placement,action)):
        raise ValueError('抬离回执与本单放置记录不一致')
    actual=tcp(result.get('actual_joint_deg'),ref)
    if (actual[2]<expected or math.dist(actual,vector(result.get('actual_tcp_m'),3))>.001 or
            result.get('feedback_after_release') is not True or result.get('return_path_clear') is not True or
            (action!='place_only_home' and result.get('empty_gripper_confirmed') is not True)):
        raise ValueError('本单尚未确认夹爪已抬离篮筐')
    return copy.deepcopy(result)


class DepartureMonitor:
    def __init__(self, arm, config, action, ref=None):
        self.arm=arm;self.placement=config['as2w_calibrated_placement'];self.action=action
        self.ref=ref or reference();self.returning=False;self.sent=False;self.path=None;self.config=config
        self.height=clearance_height(self.placement,self.ref)

    def event(self, phase):
        if phase in ('returning','homing_zero'):self.returning=True

    def remaining_path_clear(self, actual):
        if self.path is None:
            if self.action=='place_only_home':
                rows=self.placement['basket_entry_exit']['joint_path_deg']
            else:
                plan=json.loads((Path(self.arm.run)/'placement_return_plan.json').read_text(encoding='utf8'))
                rows=plan.get('clearance_joint_path_deg',plan['joint_path_deg'])
            self.path=[(vector(q,6),tcp(q,self.ref)[2]) for q in rows]
        index=min(range(len(self.path)),key=lambda i:sum((a-b)**2 for a,b in zip(actual,self.path[i][0])))
        # Do not let a transient upward excursion release a dog before a later dip.
        return all(z>=self.height-.002 for _,z in self.path[index:])

    def observe(self, state):
        if not self.returning or self.sent:return
        try:
            joints=[v/1000 for v in state['joints_mdeg']]
            actual=tcp(joints,self.ref)
            if actual[2]<self.height:return
            name=source_receipt(self.arm.run,self.placement,self.action)
            if self.action!='place_only_home':
                monitor=getattr(self.arm,'release_opening_monitor',None)
                if monitor is not None and monitor.status!='clear':return
                if not confirmed_empty(self.arm, monitor, self.config):return
            if not self.remaining_path_clear(joints):return
            proof=dict(version=1,verified=True,action=self.action,profile_id=self.placement['profile_id'],
                placement_sha256=fingerprint(self.placement),source_receipt=name,
                actual_joint_deg=joints,actual_tcp_m=actual,clearance_tcp_z_m=self.height,
                feedback_after_release=True,return_path_clear=True,confirmed_at=time.time(),
                empty_gripper_confirmed=self.action!='place_only_home',
                robot_pose=copy.deepcopy(self.placement['robot_pose']))
            path=Path(self.arm.run)/'recipient_clear.json';temporary=path.with_suffix('.tmp')
            temporary.write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf8');temporary.replace(path)
            self.sent=True
            print('GBAG3_EVENT '+json.dumps(dict(event='recipient_clear',phase='recipient_clear',
                  message='夹爪已放置并抬离篮筐，接收狗可配送；机械臂继续回零')),flush=True)
        except (OSError,ValueError,KeyError,TypeError,IndexError):
            # Missing clearance evidence falls back to the original home-complete
            # boundary. Never change or interrupt the canonical arm trajectory.
            return


@contextlib.contextmanager
def observe_departure(arm, config, action):
    payload=config.get('as2w_calibrated_placement') or {}
    if not (hasattr(arm,'run') and hasattr(arm,'event') and
            {'release_tcp_m','bottle_center_tcp_m','robot_pose'}<=set(payload)):
        yield
        return
    monitor=DepartureMonitor(arm,config,action)
    state,event=arm.state,arm.event
    def observed_state(*args,**kwargs):
        value=state(*args,**kwargs);monitor.observe(value);return value
    def observed_event(phase,*args,**kwargs):
        result=event(phase,*args,**kwargs);monitor.event(phase);return result
    arm.state,arm.event=observed_state,observed_event
    try:yield
    finally:arm.state,arm.event=state,event
