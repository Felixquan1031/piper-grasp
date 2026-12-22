"""Real local IPC lifecycle tests with a CPU-only inference worker."""
import concurrent.futures
import json
from pathlib import Path
import sys
import tempfile
import time

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import persistent_worker_client as ipc


def test_fast_lab_has_its_own_persistent_service(tmp_path):
    from curobo_bridge import CuroboClient
    assert CuroboClient(tmp_path,'/home/user/piper-curobo-fast-ab').service_name=='curobo_fast'
    assert CuroboClient(tmp_path,'/home/user/piper-curobo-lab').service_name=='curobo'

ECHO='''import json,os,sys,time
count=0
for line in sys.stdin:
    value=json.loads(line)
    if value.get('crash'):sys.exit(3)
    time.sleep(value.get('delay',0))
    count+=1
    print(json.dumps({'ok':True,'result':{'pid':os.getpid(),'count':count,'input':value}}),flush=True)
'''


@pytest.fixture
def worker_factory(monkeypatch):
    # Linux Unix-socket addresses have a 108-byte limit.
    with tempfile.TemporaryDirectory(prefix='resident-') as folder:
        path=Path(folder);monkeypatch.setattr(ipc,'PERSISTENT_ROOT',path)
        command=[sys.executable,'-u','-c',ECHO]
        yield lambda name='echo',cmd=None:ipc.PersistentJsonWorker(name,cmd or command,timeout_s=5.)
        for socket_path in path.glob('*.sock'):
            try:ipc.socket_request(socket_path,{'_worker_control':'shutdown'},timeout_s=2.)
            except (OSError,RuntimeError,TimeoutError):pass
        end=time.monotonic()+4
        while list(path.glob('*.sock')) and time.monotonic()<end:time.sleep(.01)


def test_separate_clients_reuse_process_without_caching_task_inputs(worker_factory):
    first=worker_factory();a=first.request({'object':'bottle A'})
    first.close()
    second=worker_factory();b=second.request({'object':'bottle B'})
    assert a['result']['pid']==b['result']['pid']
    assert b['result']['count']==2
    assert b['result']['input']['object']=='bottle B'
    assert a['_worker']['host_pid']==b['_worker']['host_pid']


def test_parallel_startup_creates_one_model_process(worker_factory):
    def request(i):return worker_factory().request({'i':i})
    with concurrent.futures.ThreadPoolExecutor(2) as pool:rows=list(pool.map(request,range(2)))
    assert len({row['result']['pid'] for row in rows})==1
    assert {row['result']['count'] for row in rows}=={1,2}


def test_cancellation_returns_promptly_and_does_not_mix_next_reply(worker_factory):
    client=worker_factory();initial=client.request({'initial':True})
    started=time.monotonic()
    def cancel():
        if time.monotonic()-started>.10:raise RuntimeError('fixture stop')
    with pytest.raises(RuntimeError,match='fixture stop'):
        client.request({'discard':True,'delay':.5},cancel=cancel)
    assert time.monotonic()-started<.4
    result=worker_factory().request({'next':True})
    assert result['result']['input']=={'next':True}
    assert result['result']['pid']==initial['result']['pid']


def test_request_timeout_is_preserved_without_a_90_second_minimum(worker_factory):
    client=worker_factory();client.request({})
    started=time.monotonic()
    with pytest.raises(TimeoutError):client.request({'delay':.5},timeout_s=.12)
    assert time.monotonic()-started<.4
    assert worker_factory().request({'new':True})['result']['input']=={'new':True}


def test_worker_crash_is_reported_then_a_new_client_can_restart(worker_factory):
    client=worker_factory();first=client.request({})
    result=client.request({'crash':True})
    assert not result['ok'] and 'stdout' in result['error']
    end=time.monotonic()+3
    while client.socket_path.exists() and time.monotonic()<end:time.sleep(.01)
    second=worker_factory().request({'fresh':True})
    assert second['result']['pid']!=first['result']['pid']


def test_an_existing_environment_is_not_silently_replaced(worker_factory):
    a=worker_factory();a.request({})
    with pytest.raises(RuntimeError,match='其他环境'):
        worker_factory(cmd=[sys.executable,'-c','pass']).request({})
    assert a.request({})['result']['count']==2


def test_shutdown_releases_host_socket_and_allows_restart(worker_factory):
    a=worker_factory();initial=a.request({})
    assert ipc.socket_request(a.socket_path,{'_worker_control':'shutdown'})['ok']
    end=time.monotonic()+3
    while a.socket_path.exists() and time.monotonic()<end:time.sleep(.01)
    assert not a.socket_path.exists()
    assert worker_factory().request({})['result']['pid']!=initial['result']['pid']


def test_persistent_scene_updates_pose_and_invalidates_mesh_shape(monkeypatch,tmp_path):
    from types import SimpleNamespace as NS
    import numpy as np
    from curobo_worker import Planner
    import curobo_model
    planners=[]
    class MotionPlanner:
        def __init__(self,cfg):
            self.joint_names=[f'j{i}' for i in range(6)]
            self.worlds=[];self.clears=0;self.destroyed=False;planners.append(self)
        def warmup(self,**kw):pass
        def clear_scene_cache(self):self.clears+=1
        def update_world(self,world):self.worlds.append(world)
        def destroy(self):self.destroyed=True
    class Cylinder:
        def __init__(self,**kw):self.__dict__.update(kw)
        def get_mesh(self):return self
    monkeypatch.setitem(sys.modules,'torch',NS(float32=np.float32,
        as_tensor=lambda x,**kw:np.asarray(x)))
    monkeypatch.setitem(sys.modules,'curobo.motion_planner',NS(MotionPlanner=MotionPlanner,
        MotionPlannerCfg=NS(create=lambda **kw:kw)))
    monkeypatch.setitem(sys.modules,'curobo.types',NS(JointState=NS(
        from_position=lambda value,**kw:NS(position=value)),GoalToolPose=object))
    monkeypatch.setitem(sys.modules,'curobo._src.geom.types',NS(SceneCfg=NS,Cuboid=NS,Cylinder=Cylinder))
    monkeypatch.setattr(curobo_model,'make_robot_description',lambda cal,*a:{'signature':cal['signature']})
    monkeypatch.setattr(curobo_model,'fit_robot_spheres',lambda *a:{})
    monkeypatch.setattr(curobo_model,'robot_config',lambda *a:{'robot_cfg':{'kinematics':{
        'collision_link_names':[],'extra_collision_spheres':{},
        'self_collision_buffer':{},'self_collision_ignore':{}}}})
    request={'calibration':{'signature':'original'},'config':{},'joint_deg':[0.]*6,
        'poses':[np.eye(4).tolist()],
        'geometry':{'axis':[0,0,1],'bottom_center_m':[.3,0,.02],'radius_m':.03,'height_m':.17}}
    runtime=Planner()
    warm=runtime.warmup(request)
    assert warm['model_signature']=='original'
    first=runtime.planner
    runtime.prepare(request)
    assert runtime.planner is first and runtime.initialization_seconds==0.
    request['geometry']['bottom_center_m'][0]=.4
    runtime.prepare(request)
    assert runtime.planner is first and first.clears==0
    assert first.worlds[-1].mesh[0].pose[0]==.4
    request['geometry']['radius_m']=.04
    runtime.prepare(request)
    assert runtime.planner is first and first.clears==1
    assert first.worlds[-1].mesh[0].radius==pytest.approx(.044)
    request['calibration']['signature']='new hand-eye calibration'
    runtime.prepare(request)
    assert first.destroyed and runtime.planner is not first


def test_filter_records_grasp_before_solver_reuses_its_buffers(monkeypatch):
    from types import SimpleNamespace as NS
    import numpy as np
    from curobo_worker import Planner

    class Tensor(np.ndarray):
        def cpu(self): return self
        def clone(self): return self.copy()
        def repeat(self,*shape): return np.tile(np.asarray(self),shape).view(Tensor)
        def any(self,dim=None): return np.asarray(np.asarray(self).any(axis=dim)).view(Tensor)

    def tensor(shape, dtype=float):
        return np.zeros(shape,dtype=dtype).view(Tensor)

    result=NS(solution=tensor((40,1,6)),success=tensor((40,1),bool),
              position_error=tensor((40,1)),rotation_error=tensor((40,1)))
    kinematics=NS(disable_link_spheres=lambda link:None,enable_link_spheres=lambda link:None)

    def solve(poses,**kwargs):
        pregrasp=poses[0,2,3]<0
        result.solution[:]=.2 if pregrasp else .1
        result.success[:]=pregrasp
        result.position_error[:]=.002 if pregrasp else .001
        result.rotation_error[:]=.02 if pregrasp else .01
        return result

    monkeypatch.setitem(sys.modules,'torch',NS(rad2deg=np.rad2deg))
    monkeypatch.setitem(sys.modules,'curobo.inverse_kinematics',
                        NS(InverseKinematics=object,InverseKinematicsCfg=object))
    monkeypatch.setitem(sys.modules,'curobo.types',NS(
        JointState=NS(from_position=lambda position,**kw:NS(position=position))))
    planner=Planner()
    planner.filter_solver=NS(kinematics=NS(config=NS(kinematics_config=kinematics)),
                             solve_pose=solve,reset_seed=lambda:None)
    planner.goals=lambda poses,**kw:poses
    planner.prepare=lambda request:(NS(reset_seed=lambda:None,joint_names=[]),
        np.eye(4)[None],NS(position=tensor((1,6))))
    row=planner.filter({'geometry':{},'config':{'pregrasp_distance_m':.06}})['candidates'][0]
    assert row['grasp_reachable'] is False and row['pregrasp_reachable'] is True
    assert row['grasp_deg']==pytest.approx([np.degrees(.1)]*6)
    assert row['pregrasp_deg']==pytest.approx([np.degrees(.2)]*6)
    assert row['grasp_position_error_mm']==pytest.approx(1.)
    assert row['grasp_orientation_error_deg']==pytest.approx(np.degrees(.01))
