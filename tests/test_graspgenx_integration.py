"""Frame conversion and optional-generator routing; no device connections."""
import contextlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import bottle_pick as pick
import graspgenx_bridge as bridge
import graspgenx_worker as worker


def test_piper_urdf_finger_origins_match_after_frame_conversion():
    grasp=np.eye(4)
    grasp[:3,:3]=Rotation.from_euler('xyz',[24.,-31.,78.],degrees=True).as_matrix()
    grasp[:3,3]=[.4,-.3,.2]
    flange=bridge.model_to_flange(grasp)
    # Independent URDF chains: upstream world_joint is Z=65 mm, Rz=90 deg,
    # then finger origins Z=70.8 mm. Local finger origins are Z=135.8 mm.
    upstream_rotation=Rotation.from_euler('z',90,degrees=True).as_matrix()
    for jaw in (-.035,.035):
        local=np.array([0.,jaw,.1358])
        upstream=upstream_rotation@np.array([0.,jaw,.0708])+[0.,0.,.065]
        expected=grasp[:3,:3]@upstream+grasp[:3,3]
        installed=flange[:3,:3]@(local+[0.,.0027,0.])+flange[:3,3]
        np.testing.assert_allclose(installed,expected,atol=1e-12)


def test_symmetric_roll_keeps_tcp_and_swaps_the_jaws():
    grasp=np.eye(4)
    grasp[:3,:3]=Rotation.from_euler('xyz',[12.,43.,-20.],degrees=True).as_matrix()
    grasp[:3,3]=[.4,-.2,.3]
    config=pick.load_config(pick.CONFIG)
    rows=bridge.candidates_from_predictions([grasp],[.8],['diff'],config)
    tcp=np.asarray(config['tcp_m'])
    centers=[row['T_base_flange'][:3,:3]@tcp+row['T_base_flange'][:3,3] for row in rows]
    np.testing.assert_allclose(centers[0],centers[1],atol=1e-12)
    a,b=[row['T_base_flange'][:3,:3] for row in rows]
    np.testing.assert_allclose(a[:,1],-b[:,1],atol=1e-12)
    np.testing.assert_allclose(a[:,2],b[:,2],atol=1e-12)


def test_scores_order_proposals_without_adding_a_confidence_gate():
    poses=np.repeat(np.eye(4)[None],3,axis=0)
    rows=bridge.candidates_from_predictions(poses,[.1,.99,.01],['diff','obb','diff'],
                                           pick.load_config(pick.CONFIG),symmetric=False)
    assert [row['proposal']['score'] for row in rows]==[.99,.1,.01]
    assert [row['proposal']['branch'] for row in rows]==['obb','diff','diff']


@pytest.mark.parametrize('planner,topk',[('graspmoe',50),('diffusion',50)])
def test_worker_preserves_upstream_planner_selection_and_full_sample_count(monkeypatch,tmp_path,planner,topk):
    calls=[]
    monkeypatch.setenv('GRASPGENX_CHECKPOINT_DIR','fixture')
    monkeypatch.setenv('GRASPGENX_GRIPPER_CFG_DIR','fixture')
    monkeypatch.setattr(sys,'path',list(sys.path))
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(inference_mode=contextlib.nullcontext))
    monkeypatch.setitem(sys.modules,'graspgenx.grasp_server',SimpleNamespace(
        GraspGenXSampler=lambda *args,**kwargs:object()))
    def run(points,sampler,**kwargs):
        calls.append(kwargs)
        return np.eye(4)[None],np.array([.9]),['diff'],None
    monkeypatch.setitem(sys.modules,'graspgenx.samplers',SimpleNamespace(run_planner_on_object=run))
    monkeypatch.setitem(sys.modules,'graspgenx.utils.checkpoint_io',SimpleNamespace(load_model_cfg=lambda *a:object()))
    worker.infer(np.zeros((100,3),np.float32),tmp_path,planner=planner,num_grasps=200)
    assert calls==[{'planner':planner,'num_grasps':200,'grasp_threshold':.7,
                   'topk_num_grasps':topk,'moe_obb_density':'dense-topandside'}]


def test_gpu_pool_keeps_low_ranked_candidates_and_model_scores_the_bottle_prior(monkeypatch,tmp_path):
    calls=[];prior=np.repeat(np.eye(4)[None],2,axis=0);prior[1,0,3]=.42
    points=np.zeros((100,3),np.float32)
    fake_tensor=SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:points))
    torch=SimpleNamespace(inference_mode=contextlib.nullcontext,float32=np.float32,
        as_tensor=lambda *a,**kw:fake_tensor,
        from_numpy=lambda array:SimpleNamespace(to=lambda device:array))
    sampler=SimpleNamespace(model=SimpleNamespace(parameters=lambda:iter([SimpleNamespace(device='cuda')])))
    monkeypatch.setattr(sys,'path',list(sys.path))
    monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'graspgenx.grasp_server',SimpleNamespace(GraspGenXSampler=lambda *a,**kw:sampler))
    def run(*args,**kwargs):
        calls.append(kwargs)
        return np.eye(4)[None],np.array([.9]),['diff'],None
    def score(poses,centered,center,model):
        np.testing.assert_array_equal(poses,prior)
        assert model is sampler
        return np.array([.6,.8])
    monkeypatch.setitem(sys.modules,'graspgenx.samplers',SimpleNamespace(run_planner_on_object=run))
    monkeypatch.setitem(sys.modules,'graspgenx.samplers.graspmoe',SimpleNamespace(_score_grasps_with_discriminator=score))
    monkeypatch.setitem(sys.modules,'graspgenx.utils.point_cloud',SimpleNamespace(point_cloud_outlier_removal=lambda *a,**kw:(fake_tensor,None)))
    monkeypatch.setitem(sys.modules,'graspgenx.utils.checkpoint_io',SimpleNamespace(load_model_cfg=lambda *a:object()))
    poses,scores,tags,report=worker.infer(points,tmp_path,prior_grasps=prior,defer_topk=True,topk=1)
    assert calls[0]['topk_num_grasps']==0  # Do not truncate before robot reachability.
    np.testing.assert_array_equal(poses[1],prior[1])
    np.testing.assert_array_equal(scores,[.9,.8])
    assert list(tags)==['diff','bottle_prior']
    assert report['bottle_prior_scored']==2 and report['bottle_prior_above_threshold']==1


@pytest.mark.parametrize('generator',[None,'graspgenx','gpu','inference_failure','no_candidates'])
def test_bottle_entry_routes_only_opted_in_proposals_without_changing_execution_policy(monkeypatch,tmp_path,generator):
    q=np.zeros(6);frame={'color':np.zeros((8,8,3),np.uint8)}
    calls=[];arms=[];proposals=[{'proposal':{'generator':'graspgenx'}}]
    config=pick.load_config(pick.CONFIG)
    class Camera:
        def __init__(self):self.quit=threading.Event();self.thread=None
        def start(self):pass
        def health(self):pass
    class Arm:
        def __init__(self,*args,**kwargs):self.run=tmp_path;arms.append(self)
        @contextlib.contextmanager
        def connection(self):yield
        def capture(self):return frame,q.copy()
        def cancel_check(self):pass
    monkeypatch.setattr(pick,'CameraSource',Camera)
    monkeypatch.setattr(pick,'Controller',Arm)
    monkeypatch.setattr(pick,'VisionClient',lambda:SimpleNamespace(close=lambda:None))
    monkeypatch.setattr(pick,'Viewer',lambda *a:SimpleNamespace(start=lambda:None,finish=lambda:None))
    monkeypatch.setattr(pick,'context',lambda *a:(threading.Event(),tmp_path))
    for name in ('require_desktop_closed','check_calibration','save_frame','publish','fail'):
        monkeypatch.setattr(pick,name,lambda *a,**kw:None)
    monkeypatch.setattr(pick,'recognize_with_view_retry',lambda *a,**kw:({},frame,q.copy()))
    def generate(*args,**kwargs):
        calls.append('inference')
        assert args[0] is frame
        if generator=='inference_failure':raise RuntimeError('fixture model failure')
        if generator=='no_candidates':raise bridge.NoGraspCandidates('fixture no candidates')
        return proposals,{'generator':'graspgenx'}
    monkeypatch.setattr(bridge,'generate_candidates',generate)
    def plan(*args,**kwargs):
        calls.append('plan')
        if generator is None:assert 'candidate_provider' not in kwargs
        else:assert kwargs['candidate_provider']({},None) is proposals
        return {'approach_route':{'waypoints':[]}}
    monkeypatch.setattr(pick,'plan_pick',plan)
    import curobo_bridge
    def gpu_plan(q,g,c,rows,run,**kwargs):
        assert rows is proposals
        calls.append('gpu_plan')
        return {'approach_route':{'waypoints':[]}}
    monkeypatch.setattr(curobo_bridge,'plan_pick_gpu',gpu_plan)
    args=['bottle_pick.py','--no-view']
    if generator is not None:args+=['--grasp-generator','graspgenx']
    if generator=='gpu':args+=['--motion-planner','curobo']
    monkeypatch.setattr(sys,'argv',args)
    if generator=='no_candidates':
        with pytest.raises(pick.PlanningFailure,match='fixture no candidates') as caught:pick.main()
        assert caught.value.planning_report['status']=='no_body_candidates'
        assert calls==['inference']
    elif generator=='inference_failure':
        with pytest.raises(RuntimeError,match='fixture model failure'):pick.main()
        assert calls==['inference']
    else:
        pick.main()
        assert calls==(['plan'] if generator is None else
                       ['inference','gpu_plan'] if generator=='gpu' else ['inference','plan'])
        saved=json.loads((tmp_path/'plan.json').read_text())
        assert ('grasp_generator' in saved)==(generator in ('graspgenx','gpu'))
    assert arms[0].bottle_motion_profile==config['bottle_motion_profile']
    assert arms[0].bottle_motion_checks==config['bottle_motion_checks']
    assert arms[0].bottle_runtime_clearance_tolerance_m==config['bottle_runtime_clearance_tolerance_m']


def test_loaded_graspgenx_runtime_serves_new_clouds_without_reloading_weights(monkeypatch,tmp_path):
    loads=[];clouds=[]
    monkeypatch.setattr(sys,'path',list(sys.path))
    monkeypatch.setenv('GRASPGENX_CHECKPOINT_DIR','fixture')
    monkeypatch.setenv('GRASPGENX_GRIPPER_CFG_DIR','fixture')
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(inference_mode=contextlib.nullcontext))
    def sampler(*args,**kwargs):loads.append(True);return object()
    def run(points,*args,**kwargs):
        clouds.append(points.copy())
        pose=np.eye(4)[None];pose[0,0,3]=points[0,0]
        return pose,np.array([.9]),['diff'],None
    monkeypatch.setitem(sys.modules,'graspgenx.grasp_server',SimpleNamespace(GraspGenXSampler=sampler))
    monkeypatch.setitem(sys.modules,'graspgenx.samplers',SimpleNamespace(run_planner_on_object=run))
    monkeypatch.setitem(sys.modules,'graspgenx.utils.checkpoint_io',SimpleNamespace(load_model_cfg=lambda *a:object()))
    runtime=worker.GraspGenXRuntime(tmp_path)
    a=worker.infer(np.zeros((20,3)),tmp_path,runtime=runtime)
    b=worker.infer(np.ones((20,3)),tmp_path,runtime=runtime)
    assert len(loads)==1 and len(clouds)==2
    assert a[0][0,0,3]==0 and b[0][0,0,3]==1
    assert not a[3]['worker_reused'] and b[3]['worker_reused']
    assert b[3]['model_load_seconds']==0.
