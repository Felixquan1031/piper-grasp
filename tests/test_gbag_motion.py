import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag_motion as motion


@pytest.mark.parametrize('speed',[3,17,20])
def test_timed_stream_keeps_asynchronous_axes_on_path_and_never_waits_for_arrival(monkeypatch,tmp_path,speed):
    clock=[0.];monkeypatch.setattr(motion.time,'monotonic',lambda:clock[0])
    start=np.array([0.,10.,-20.,0.,-10.,0.]);target=np.array([-5.,13.,-30.,4.,-8.,-6.])
    class Arm:
        run=tmp_path;speed=3;active_segment=None;touched_arm=False
        def __init__(self):self.q=start.copy();self.command=start.copy();self.robot=self;self.commands=[]
        def state(self,**kw):
            assert np.max(abs(self.q-self.command))<=.0011
            return {'joints_mdeg':np.rint(self.q*1000).astype(int).tolist(),'timestamps':[clock[0]]*3}
        def cancel_check(self):pass
        def MotionCtrl_2(self,*a):pass
        def JointCtrl(self,*q):self.command=np.array(q)/1000;self.commands.append(self.command.copy())
        def event(self,*a,**kw):
            if a[0]=='streaming':
                assert kw['intermediate_arrival_checks'] is False
                assert kw['intermediate_tracking_guard'] is True
        def wait(self,dt):
            clock[0]+=dt
            # Real MOVEJ axes have independent equal speed caps. Small streamed
            # targets keep those axes in phase, unlike a single distant goal.
            self.q+=np.clip(self.command-self.q,-1.7*self.speed*dt,1.7*self.speed*dt)
    arm=Arm();arm.speed=speed;motion.stream_to_landmark(arm,target)
    commands=np.array(arm.commands)
    assert len(commands)>100 and np.allclose(commands[-1],target)
    assert np.max(abs(np.diff(commands,axis=0)))<=.75*speed*.02+.001
    delta=target-start;progress=(commands-start)@delta/(delta@delta)
    assert np.max(abs(commands-(start+progress[:,None]*delta)))<.001
    assert arm.touched_arm


def test_fault_stops_before_any_joint_command(monkeypatch,tmp_path):
    class Arm:
        def state(self,**kw):raise RuntimeError('stale CAN')
    with pytest.raises(RuntimeError,match='stale CAN'):
        motion.stream_to_landmark(Arm(),np.zeros(6))


def test_low_speed_ramp_does_not_count_deadband_as_a_stall(monkeypatch,tmp_path):
    clock=[0.];monkeypatch.setattr(motion.time,'monotonic',lambda:clock[0])
    class Arm:
        run=tmp_path;speed=1;active_segment=None;touched_arm=False
        def __init__(self):self.q=np.zeros(6);self.command=self.q.copy();self.robot=self
        def state(self,**kw):return {'joints_mdeg':np.rint(self.q*1000).astype(int).tolist()}
        def cancel_check(self):pass
        def MotionCtrl_2(self,*a):pass
        def JointCtrl(self,*q):self.command=np.array(q)/1000
        def event(self,*a,**kw):pass
        def wait(self,dt):
            clock[0]+=dt
            if max(abs(self.command-self.q))>.25:self.q=self.command.copy()
    arm=Arm();motion.stream_to_landmark(arm,np.array([-80.,0,0,0,0,0]))
    assert max(abs(arm.q-arm.command))<=.25


def test_transient_tracking_sample_does_not_pause_interpolation(monkeypatch,tmp_path):
    clock=[0.];monkeypatch.setattr(motion.time,'monotonic',lambda:clock[0])
    events=[]
    class Arm:
        run=tmp_path;speed=5;active_segment=None;touched_arm=False
        def __init__(self):
            self.q=np.zeros(6);self.command=self.q.copy();self.robot=self
            self.state_calls=0
        def state(self,**kw):
            self.state_calls+=1
            reported=self.q.copy()
            # One encoder sample is 0.31 degrees behind, then the next fresh
            # sample catches up.  It must not create a visible stop/restart.
            if self.state_calls==4 and np.any(self.command):
                reported[0]-=.31
            return {'joints_mdeg':np.rint(reported*1000).astype(int).tolist()}
        def cancel_check(self):pass
        def MotionCtrl_2(self,*args):pass
        def JointCtrl(self,*q):self.command=np.asarray(q)/1000
        def event(self,phase,*args,**kwargs):events.append(phase)
        def wait(self,dt):
            clock[0]+=dt;self.q=self.command.copy()
    motion.stream_to_landmark(Arm(),np.array([-8.,0,0,0,0,0]))
    assert 'tracking_wait' not in events


def test_stream_stops_before_static_joint_tracking_error_runs_away(monkeypatch,tmp_path):
    clock=[0.];monkeypatch.setattr(motion.time,'monotonic',lambda:clock[0])
    class Arm:
        run=tmp_path;speed=20;active_segment=None;touched_arm=False
        def __init__(self):self.robot=self;self.commands=[]
        def state(self,**kw):return {'joints_mdeg':[0]*6}
        def cancel_check(self):pass
        def MotionCtrl_2(self,*a):pass
        def JointCtrl(self,*q):self.commands.append(q)
        def event(self,*a,**kw):pass
        def wait(self,dt):clock[0]+=dt
    arm=Arm();target=np.array([-20.,10.,-15.,5.,-8.,12.])
    with pytest.raises(RuntimeError,match='跟随停滞'):
        motion.stream_to_landmark(arm,target)
    commands=np.asarray(arm.commands)/1000
    assert np.max(abs(commands))<2.
    report=__import__('json').loads((tmp_path/'joint_stream_tracking_failure.json').read_text())
    assert max(report['tracking_error_deg'])<=motion.TRACKING_PAUSE_DEG+.1


def test_boundary_feedback_tolerates_encoder_noise_but_rejects_real_overrun():
    motion.check_boundary_feedback([0,-1,0,0,0,0])
    motion.check_boundary_feedback([0,0,1,0,0,0])
    motion.check_boundary_feedback([-150299,0,0,0,0,0])
    with pytest.raises(ValueError,match='关节 2'):
        motion.check_boundary_feedback([0,-301,0,0,0,0])
    with pytest.raises(ValueError,match='关节 3'):
        motion.check_boundary_feedback([0,0,301,0,0,0])


@pytest.mark.parametrize('pause,resume',[(.2,.2),(.2,.3),(2.01,.1),(.2,.049)])
def test_custom_stream_tracking_window_must_be_bounded(pause,resume):
    with pytest.raises(ValueError,match='跟随阈值'):
        motion.stream_to_landmark(None,np.zeros(6),tracking_pause_deg=pause,
                                  tracking_resume_deg=resume)


@pytest.mark.parametrize('factor',[.249,.751,1.,float('nan')])
def test_trajectory_speed_factor_is_bounded(factor):
    with pytest.raises(ValueError,match='速度系数'):
        motion.stream_to_landmark(None,np.zeros(6),trajectory_speed_factor=factor)


@pytest.mark.parametrize('frozen',[False,True])
def test_bottle_wrist_deadband_and_real_stall_remain_bounded(monkeypatch,tmp_path,frozen):
    clock=[0.];monkeypatch.setattr(motion.time,'monotonic',lambda:clock[0])
    start=np.array([-149.269,51.983,-55.950,0.,41.387,0.])
    target=np.array([-149.3,114.305,-112.758,1.547,22.976,0.])
    class Arm:
        run=tmp_path;speed=5;active_segment=None;touched_arm=False
        def __init__(self):self.q=start.copy();self.robot=self;self.commands=[]
        def state(self,**kw):return {'joints_mdeg':np.rint(self.q*1000).astype(int).tolist()}
        def cancel_check(self):pass
        def MotionCtrl_2(self,*a):pass
        def JointCtrl(self,*q):
            command=np.asarray(q)/1000
            assert max(abs(command-self.q))<=.480001
            self.commands.append(command.copy())
            self.q[[0,1,2,4,5]]=command[[0,1,2,4,5]]
            # Recorded wrist feedback stayed at zero until commands exceeded
            # 0.30 degrees; some stationary samples had 0.341-degree steps.
            if not frozen and abs(command[3]-self.q[3])>.30:
                self.q[3]=round(command[3]/.341)*.341
        def event(self,*a,**kw):pass
        def wait(self,dt):clock[0]+=.06
    arm=Arm()
    settings=dict(tracking_pause_deg=.25,tracking_resume_deg=.10,
                  wrist_tracking_allowance_deg=.15,command_error_budget_deg=.48)
    if frozen:
        with pytest.raises(RuntimeError,match='关节 4 跟随停滞'):
            motion.stream_to_landmark(arm,target,**settings)
        assert max(q[3] for q in arm.commands)<.481
    else:
        motion.stream_to_landmark(arm,target,**settings)
        assert np.allclose(arm.commands[-1],target)
        assert max(abs(arm.q-target))<.3


@pytest.mark.parametrize('allowance,budget',[(.151,.48),(-.1,.48),(float('nan'),.48),
                                            (.15,None),(.15,.4),(.15,.501)])
def test_wrist_allowance_requires_bounded_command_budget(allowance,budget):
    with pytest.raises(ValueError):
        motion.stream_to_landmark(None,np.zeros(6),tracking_pause_deg=.25,
            tracking_resume_deg=.10,wrist_tracking_allowance_deg=allowance,
            command_error_budget_deg=budget)
