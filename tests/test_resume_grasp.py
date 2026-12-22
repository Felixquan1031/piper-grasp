"""Resume preflight never skips a failed physical or visual check."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import resume_grasp as resume


def source(tmp_path):
    (tmp_path/'ERROR.json').write_text(json.dumps({'error':'路径碰撞检查未通过：can:link8'}))
    (tmp_path/'grasp_visual_progress.json').write_text(json.dumps({'steps':[{'index':7,'vision':{'passed':True}}]}))
    (tmp_path/'geometry.json').write_text(json.dumps({'radius_m':.028}))
    np.savez(tmp_path/'grasp_view_007.npz',joint_deg=np.zeros(6))
    return tmp_path


@pytest.mark.parametrize('artifact',['gripper_close.jsonl','contact.json','lift_progress.json','result.json'])
def test_closed_or_lifted_run_is_not_eligible(tmp_path,artifact):
    source(tmp_path);(tmp_path/artifact).write_text('{}')
    with pytest.raises(RuntimeError,match='已开始闭爪或提起'):resume.resume_source(tmp_path)


def test_source_requires_successful_visual_segment(tmp_path):
    source(tmp_path)
    (tmp_path/'grasp_visual_progress.json').write_text(json.dumps({'steps':[{'index':7,'vision':{'passed':False}}]}))
    with pytest.raises(RuntimeError,match='未验证通过'):resume.resume_source(tmp_path)


@pytest.mark.parametrize('legacy_initial',[False,True])
@pytest.mark.parametrize('bad_arrival',[False,True])
def test_completed_approach_uses_observation_when_zero_pose_image_was_skipped(tmp_path,legacy_initial,bad_arrival):
    (tmp_path/'geometry.json').write_text(json.dumps({'radius_m':.028}))
    (tmp_path/'plan.json').write_text(json.dumps({'grasp_deg':[0.]*6}))
    (tmp_path/'grasp_motion.json').write_text(json.dumps({'direct_pose_execution':True,
        'target_deg':[0.]*6,'actual_deg':[.31 if bad_arrival else .1]*6}))
    np.savez(tmp_path/'observed.npz',joint_deg=np.zeros(6),marker=20)
    if legacy_initial:np.savez(tmp_path/'initial.npz',joint_deg=np.zeros(6),marker=10)
    if bad_arrival:
        with pytest.raises(RuntimeError,match='未证明已到达'):resume.resume_source(tmp_path)
    else:
        reference,_=resume.resume_source(tmp_path)
        assert int(reference['marker'])==(10 if legacy_initial else 20)
        assert reference['_resume_mode']=='completed_approach'
        np.testing.assert_allclose(reference['_expected_grasp_deg'],.1)


@pytest.mark.parametrize('failure',[None,'shift','vision','collision','closure','lift'])
def test_resume_independently_validates_actual_pose_without_commands(tmp_path,monkeypatch,failure):
    source(tmp_path);q=np.zeros(6);calls=[]
    if failure=='shift':q[0]=.21
    arm=SimpleNamespace(run=tmp_path,capture=lambda:({},q),cancel_check=lambda:None,event=lambda *a:None)
    monkeypatch.setattr(resume,'save_frame',lambda *a:None)
    monkeypatch.setattr(resume.pick,'observation_gripper',lambda *a:{'opening_mm':84.5})
    monkeypatch.setattr(resume.pick,'upper_object_mask',lambda *a:None)
    def check(name):
        calls.append(name)
        if failure==name:raise RuntimeError(name)
        return []
    monkeypatch.setattr(resume.pick,'verify_object',lambda *a,**kw:check('vision'))
    monkeypatch.setattr(resume,'robot_collision',lambda *a,**kw:check('lift' if kw.get('attached') is not None else 'collision'))
    monkeypatch.setattr(resume.pick,'check_closure_geometry',lambda *a:check('closure'))
    monkeypatch.setattr(resume.pick,'model_pose',lambda *a:np.eye(4))
    monkeypatch.setattr(resume.pick,'solve_ik',lambda *a:np.zeros(6))
    monkeypatch.setattr(resume.pick,'object_transform',lambda *a:np.eye(4))
    if failure:
        with pytest.raises(RuntimeError):resume.prepare_resume(arm,tmp_path,resume.pick.load_config(resume.pick.CONFIG))
        assert not (tmp_path/'resume_plan.json').exists()
    else:
        resume.prepare_resume(arm,tmp_path,resume.pick.load_config(resume.pick.CONFIG))
        assert calls==['vision','collision','closure','lift']
        assert json.loads((tmp_path/'resume_plan.json').read_text())['motion_commanded'] is False
