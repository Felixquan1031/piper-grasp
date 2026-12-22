"""File-only checks for near-view radius fitting and stationary remeasurement."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_high_table_start as ht
from bottle_high_table_geometry import read_frame


def test_far_radius_disagreement_uses_available_near_groups(tmp_path):
    roots=[ROOT/'results/go2_gpu_link/jetson/192742',ROOT/'results/user_samples/20261214_192742_bottle']
    d=next((p for p in roots if (p/'secondary/observed.npz').is_file()),None)
    if d is None:pytest.skip('12 月 14 日 19:27:42 记录未安装')
    read=lambda name:json.loads((d/name).read_text())
    g=read('measured.json')['geometry']
    ref=read_frame(d/'observed.npz')
    mask=read_frame(d/'network/masks.npz')['object_1']
    ref.update(minimum_depth_m=.05,can_mask=cv2.erode(mask.astype('uint8')*255,np.ones((5,5),np.uint8)))
    frames=[read_frame(d/'secondary'/(stem+'.npz')) for stem in ('near_1','near_2','near_3','observed')]
    # The historical sensor fixture exercises the optional multi-group checks.
    c=ht.ht.config_for_resume(ht.bp.load_config(ht.bp.CONFIG))
    c.update(bottle_fit_quality_check_enabled=True,bottle_body_coverage_check_enabled=True)
    c.update(prepared_opening=read('prepared_opening.json'),gpu_high_table_socket='offline')
    q=np.array(read('primary/plan.json')['pregrasp_deg'])
    assert abs(g['depth_only_radius_m']-g['radius_m'])>.0015
    result,dims=ht.relocate(tmp_path,g,ref,frames,q,c)
    fit=json.loads((tmp_path/'radius_fit.json').read_text())
    assert fit['far_difference_mm']==pytest.approx(1.52724,abs=.001)
    assert len(fit['near_groups_mm'])==3
    assert np.ptp(fit['near_groups_mm'])<.1
    assert result['radius_m']==g['depth_only_radius_m']
    assert result['radius_m']>=max(g['radius_m'],np.median(fit['near_groups_mm'])/1000)
    assert (tmp_path/'cap.json').is_file() and np.isfinite(dims).all()


@pytest.mark.parametrize('case',['success','twice','collision','cancel','center','device'])
def test_only_radius_can_retake_once(monkeypatch,tmp_path,case):
    events=[]
    samples=[]
    fits=[]
    folder=tmp_path/'secondary'
    folder.mkdir()
    def check():
        if case=='cancel' and fits:raise RuntimeError('cancelled')
    arm=SimpleNamespace(cancel_check=check,event=lambda name,*a:events.append(name))
    def capture(_arm,source,where,group_motion):
        assert group_motion
        if case=='device':raise RuntimeError('CAN fault')
        i=len(samples)+1
        (where/'stamp').write_text(str(i))
        samples.append([dict(batch=i,_depth_series=[1]) for _ in range(4)])
        return samples[-1]
    def fit(_out,_g,_ref,frames,*args,**kwargs):
        fits.append(frames[0]['batch'])
        if case in ('collision','center'):raise RuntimeError(case)
        if case=='twice' or len(fits)==1:raise ht.NearRadiusMismatch('radius')
        return {'fit':fits[-1]},[.018,.16,.175]
    monkeypatch.setattr(ht.ht,'capture',capture)
    monkeypatch.setattr(ht,'relocate',fit)
    def run():return ht.localize_near(arm,{},folder,{},None,np.zeros(6),dict(bottle_fit_quality_check_enabled=True))
    if case=='success':
        frames,g,dims=run()
        assert g['fit']==2 and frames is samples[1]
    else:
        message={'device':'CAN fault','cancel':'cancelled','twice':'radius'}.get(case,case)
        with pytest.raises(RuntimeError,match=message):run()
    retried=case in ('twice','success')
    assert fits==([1,2] if retried else [] if case=='device' else [1])
    assert events==(['table_radius_retry'] if retried else [])
    if retried:
        assert (tmp_path/'secondary_radius_first/stamp').read_text()=='1'
        assert (folder/'stamp').read_text()=='2'
    assert all('_depth_series' not in fr for group in samples for fr in group)


def test_fresh_pick_uses_one_depth_supported_view_per_stage(tmp_path,monkeypatch):
    roots=[ROOT/'results/go2_gpu_link/jetson/192742',ROOT/'results/user_samples/20261214_192742_bottle']
    d=next((p for p in roots if (p/'secondary/observed.npz').is_file()),None)
    if d is None:pytest.skip('需要历史 RGB-D 样本')
    (tmp_path/'network').symlink_to((d/'network').resolve())
    c=ht.configuration(ht.bp.load_config(ht.bp.CONFIG),9,return_speed=9)
    c.update(prepared_opening=json.loads((d/'prepared_opening.json').read_text()),
             gpu_high_table_socket='offline')
    def unexpected(*args,**kwargs):
        pytest.fail('fresh pick ran optional stability, depth patch or cap checks')
    for name in ('check_capture_motion','check_surface','consensus','resolve_components','fit_cap','label_geometry'):
        monkeypatch.setattr(ht,name,unexpected)
    frames=iter([read_frame(d/'observed.npz'),read_frame(d/'secondary/observed.npz')])
    def capture():
        frame=next(frames)
        return frame,frame['joint_deg']
    arm=SimpleNamespace(run=tmp_path,capture=capture)
    views=ht.capture_scene(arm,c,{})
    g,rows=ht.localize(tmp_path,views,c)
    assert len(rows)==len(views)==1
    near=tmp_path/'secondary'
    near.mkdir()
    close=ht.capture_scene(arm,c,{},near)
    # A previous, stricter run must not reintroduce an unrelated obstacle.
    g.update(surface_components=[dict(vertices=[])],reviewed_low_patches=['legacy'])
    refined,dims=ht.relocate(near,g,views[0],close,close[0]['joint_deg'],c)
    assert dims is None and not refined['surface_components']
    assert not refined['camera_target_collision_check_enabled']
    assert not refined['scene_obstacles_enabled']
    assert refined['radius_m']>=max(g['radius_m'],g['depth_only_radius_m'])
    np.testing.assert_allclose(ht.bp.planned_lift_displacement(refined,c),
                               np.array(refined['table']['normal'])*.040)
    assert (near/'secondary.json').is_file() and not (near/'cap.json').exists()
