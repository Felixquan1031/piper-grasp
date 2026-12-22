"""Offline regression tests for group-wise RGB-D registration."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_high_table_geometry as geo
import bottle_high_table_start as ht


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize('index,change,field',[
    (1,'rotate','relative_rotation_deg'),
    (2,'translate','target_error_mm'),
    (3,'translate','target_error_mm'),
])
def test_coherent_disagreement_is_not_downweighted_away(tmp_path,index,change,field):
    a=np.random.default_rng(3).uniform(-.06,.06,(36,3))
    a-=a.mean(axis=0)
    b=Rotation.from_euler('z',3.6,degrees=True).apply(a) if change=='rotate' else a+[0.,.005,0.]
    pairs=[(a,a)]*4
    pairs[index]=(a,b)
    with pytest.raises(RuntimeError,match='三组近景配准结果不一致'):
        ht.near_registration(tmp_path,pairs,np.zeros(3))
    report=read(tmp_path/'registration.json')
    assert not report['accepted']
    group=report['groups'][index]
    assert not group['accepted'] and group[field]>report['limits'][field]==2.


def test_aggregate_is_only_a_cross_check(tmp_path):
    a=np.random.default_rng(9).uniform(-.03,.03,(20,3))
    bias=np.array([.002,-.003,.001])
    b=a+bias+[0.,.008,.007]
    b[0]+=[.009,0.,.011]
    pairs=[(a,b)]*3+[(a,b+[.001,0.,0.])]
    r,t,rows=ht.near_registration(tmp_path,pairs,np.zeros(3),bias)
    assert np.linalg.norm(t-bias-[0.,.008,.007])<.0001
    assert rows[3]['target_error_mm']==pytest.approx(1.,abs=.001)
    assert all(row['matched_points']==20 for row in rows)
    assert rows[0]['max_before_refinement_mm']>10
    assert np.allclose(r,geo.registration(a,b-bias,jitter_groups=1)[0],atol=1e-6)


def sample(tag):
    paths=[ROOT/'results/go2_gpu_link/jetson'/tag,ROOT/f'results/user_samples/20261214_{tag}_bottle']
    for p in paths:
        if (p/'secondary/observed.npz').is_file():
            return p
    pytest.skip(f'缺少 {tag} 记录')


def test_stable_rgb_with_depth_noise_at_cap_rim(tmp_path):
    src=sample('174123')
    folder=sample('180445')/'secondary'
    g=read(src/'measured.json')['geometry']
    ref=geo.read_frame(src/'observed.npz')
    mask=geo.read_frame(src/'network/masks.npz')['object_1']
    ref.update(minimum_depth_m=.05,can_mask=cv2.erode(mask.astype('uint8')*255,np.ones((5,5),np.uint8)))
    frames=[geo.read_frame(folder/(stem+'.npz')) for stem in ('near_1','near_2','near_3','observed')]
    # The historical sensor fixture exercises the optional multi-group checks.
    c=ht.ht.config_for_resume(ht.bp.load_config(ht.bp.CONFIG))
    c.update(bottle_fit_quality_check_enabled=True,bottle_body_coverage_check_enabled=True)
    bias=ht.check_stop_registration(read(folder/'stop_registration.json'),refit=True)
    assert read(folder/'single_bottle_review.json')['operator_confirmed'] is True
    reviewed=set(read(folder/'reviewed_edges.json')['point_hashes'])
    q=frames[-1]['joint_deg']
    result,_=ht.relocate(tmp_path,g,ref,frames,q,c,single=True,reviewed=reviewed,stop_bias=bias)
    assert not read(tmp_path/'capture_motion.json')['middle_jitter']
    report=read(tmp_path/'registration.json')
    assert report['accepted'] and len(report['groups'])==4
    assert max(row['relative_rotation_deg'] for row in report['groups'])<2.
    assert all(row['matched_points']>=12 for row in report['groups'])
    assert all(row['p90_mm']<5. for row in read(tmp_path/'secondary.json')['groups'])
    assert result['radius_m']*2000==pytest.approx(56.75,abs=.2)
    # A successful fit cannot authorize a path through unresolved geometry.
    with pytest.raises(geo.ArmPatchClearanceError,match='link7'):
        geo.Check(result,c,geo.near_table_rows(result)).pose(q,'pregrasp',geo.LOW)
