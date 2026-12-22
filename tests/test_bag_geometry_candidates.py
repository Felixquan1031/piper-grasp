"""Native handle candidates keep the accelerated planner; no device access."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import bag_pick as bag
import bag_graspgenx_pick as optimized
import bag_graspgenx_bridge as bridge
import persistent_worker_client


def fail_network(*args,**kwargs):
    pytest.fail('native candidate generation must not request a learned model')


def test_native_candidates_preserve_flange_frames_and_order_without_model_or_symmetry(monkeypatch,tmp_path):
    poses=[np.eye(4) for _ in range(3)]
    for index,pose in enumerate(poses):pose[:3,3]=[.4+index*.01,0.,.2]
    monkeypatch.setattr(bridge,'handle_geometry_poses',lambda *args:poses)
    def associate(rows,*args):
        return [{**row,'handle_candidate':{'pixel':[index,0]}} for index,row in enumerate(rows)],[]
    monkeypatch.setattr(bridge,'associate_handle_candidates',associate)
    monkeypatch.setattr(persistent_worker_client.PersistentJsonWorker,'request',fail_network)
    rows,report=bridge.generate_bag_geometry_candidates({},bag.load_config(bag.CONFIG),
        np.zeros(6),tmp_path,object())
    assert len(rows)==report['measured_pose_count']==report['candidate_count']==3
    assert not report['learned_model_used'] and not report['dense_obb_sampling']
    for index,row in enumerate(rows):
        np.testing.assert_array_equal(row['T_base_flange'],poses[index])
        assert row['proposal']=={'generator':'handle_geometry','branch':'measured_handle','geometric_index':index}
        assert 'score' not in row['proposal']
    assert not (tmp_path/'graspgenx').exists()
    assert json.loads((tmp_path/'handle_geometry/report.json').read_text())==report
    with np.load(tmp_path/'handle_geometry/candidates.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['T_base_flange'],poses)


def test_geometry_poses_keep_gpu_contact_ik_and_existing_template_order(monkeypatch):
    item={'contact_surface_m':[.4,0.,.2],'T_base_contact':np.eye(4).tolist()}
    config=bag.load_config(bag.CONFIG);calls=[]
    config['planning_max_grasp_candidates']=1
    second={**item,'contact_surface_m':[.4,0.,.19]}
    contact=np.eye(4);contact[0,3]=.4
    template=np.eye(4);template[0,3]=.42
    def request(action,g,c,**kw):
        calls.append(action)
        assert kw['candidates']==[item,second]
        return {'candidates':[{'success':True,'T_base_flange':contact.tolist()},
                              {'success':False,'T_base_flange':np.eye(4).tolist()}]}
    variants=[(item,'relative',15.,0.,False,'local',None,0.,.006,'nominal',None,None)]
    monkeypatch.setattr(bag,'ordered_grasp_variants',lambda *args:variants)
    monkeypatch.setattr(bag,'handle_approach_pose',lambda *args:template.copy())
    monkeypatch.setattr(bag,'position_grasp_flange',lambda pose,*args:pose)
    monkeypatch.setattr(bag,'require_diagonal_handle_opening',lambda *args:None)
    monkeypatch.setattr(bag,'require_detected_contact_on_pad',lambda *args:None)
    poses=bridge.handle_geometry_poses({'grasp_candidates':[item,second]},config,np.zeros(6),
                                      SimpleNamespace(request=request))
    assert calls==['bag_contact_ik']
    np.testing.assert_array_equal(poses,[contact,template])


def test_optional_model_priors_retain_the_original_frame_conversion(monkeypatch):
    pose=np.eye(4);pose[:3,3]=[.4,.02,.2]
    monkeypatch.setattr(bridge,'handle_geometry_poses',lambda *args:[pose])
    config=bag.load_config(bag.CONFIG)
    priors=bridge.handle_priors({},config,np.zeros(6),object())
    expected=np.asarray([pose@np.linalg.inv(bridge.model_to_flange(np.eye(4),[0.,config['tcp_m'][1],0.]))],np.float32)
    np.testing.assert_array_equal(priors,expected)


def test_native_candidates_still_require_original_pad_acceptance(monkeypatch,tmp_path):
    monkeypatch.setattr(bridge,'handle_geometry_poses',lambda *args:[np.eye(4)])
    def reject(*args):raise RuntimeError('outside pad')
    monkeypatch.setattr(bag,'require_detected_contact_on_pad',reject)
    monkeypatch.setattr(persistent_worker_client.PersistentJsonWorker,'request',fail_network)
    with pytest.raises(bag.BagPlanningFailure,match='夹持垫或开口检查') as failure:
        bridge.generate_bag_geometry_candidates({'grasp_candidates':[{'pixel':[1,1]}]},
            bag.load_config(bag.CONFIG),np.zeros(6),tmp_path,object())
    assert failure.value.planning_report['stage']=='candidate_generation'
    report=json.loads((tmp_path/'handle_geometry/report.json').read_text())
    assert report['candidate_count']==0 and len(report['pad_rejections'])==1


@pytest.mark.parametrize('source',['geometry','graspgenx'])
def test_entry_changes_candidate_source_only_and_keeps_gpu_planning(monkeypatch,tmp_path,source):
    options=optimized.parser().parse_args(['--candidate-source',source])
    worker=optimized.OptimizedGeometryWorker(options,lambda:None)
    worker.run=tmp_path;worker.backend=object()
    config=optimized.configure(bag.load_config(bag.CONFIG),options)
    candidate={'T_base_flange':np.eye(4),'proposal':{'generator':source}}
    report={'generator':source,'candidate_count':1}
    def generate(*args,**kw):return [candidate],report
    monkeypatch.setattr(optimized,'generate_bag_geometry_candidates',generate if source=='geometry' else fail_network)
    monkeypatch.setattr(optimized,'generate_bag_candidates',generate if source=='graspgenx' else fail_network)
    def plan(q,g,c,rows,run,backend,**kw):
        assert rows==[candidate] and backend is worker.backend
        assert kw=={'timeout_s':120.,'topk':50,'progress':None,'gpu_collision':True}
        assert c['bag_approach_duration_s']==7. and c['bag_observe_duration_s']==2.
        assert c['close_effort_mNm']==150 and c['bag_transfer']['hold_effort_mNm']==250
        return {'motion_planner':'curobo','grasp_generator':candidate['proposal']}
    monkeypatch.setattr(optimized,'plan_bag_gpu',plan)
    result=worker.plan(np.zeros(6),{},config,120.)
    assert result['motion_planner']=='curobo' and result['candidate_generation_report']==report
    assert ('graspgenx_report' in result)==(source=='graspgenx')


def test_native_generation_failure_does_not_enable_a_learned_fallback(monkeypatch,tmp_path):
    options=optimized.parser().parse_args([])
    worker=optimized.OptimizedGeometryWorker(options,lambda:None)
    worker.run=tmp_path;worker.backend=object()
    def reject(*args):raise RuntimeError('no feasible geometry candidates')
    monkeypatch.setattr(optimized,'generate_bag_geometry_candidates',reject)
    monkeypatch.setattr(optimized,'generate_bag_candidates',fail_network)
    monkeypatch.setattr(optimized,'plan_bag_gpu',fail_network)
    with pytest.raises(RuntimeError,match='no feasible geometry'):
        worker.plan(np.zeros(6),{},optimized.configure(bag.load_config(bag.CONFIG),options),120.)
