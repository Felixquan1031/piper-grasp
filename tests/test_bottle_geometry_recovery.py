"""Offline depth-fragment recovery and typed failures; never connect hardware."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import bottle_perception as bp
import bottle_pick


def recording(name='20260922_180650_bottle'):
    run=ROOT/'results/user_samples'/name
    if not (run/'observed.npz').exists():pytest.skip('recorded RGB-D fixture unavailable')
    with np.load(run/'observed.npz') as archive:frame={key:archive[key] for key in archive.files}
    objects=json.loads((run/'network/network.json').read_text())['objects']
    obj=next(item for item in objects if item['category']=='bottle')
    with np.load(run/'network/masks.npz') as archive:mask=archive[obj['mask_key']].copy()
    return frame,bottle_pick.guard.camera(frame['joint_deg']),obj,mask


def target_cloud(frame,transform,mask):
    points,uv=bp.cloud_from_frame(frame,transform)
    table=bp.fit_table(points);height=points@table['normal']+table['offset'];px=uv.astype(int)
    keep=((height>.012)&(height<.36)&(points[:,0]>.12)&(points[:,0]<.65)
          &(abs(points[:,1])<.35)&mask[px[:,1],px[:,0]])
    if 'depth_consensus_m' in frame:keep &= frame['depth_consensus_m'][px[:,1],px[:,0]]>.05
    points=points[keep]
    _,labels=connected_components(cKDTree(points).sparse_distance_matrix(cKDTree(points),.009,
                                 output_type='coo_matrix'),directed=False)
    return points,labels,table


def test_latest_failure_recovers_only_same_mask_consistent_fragments():
    frame,t,obj,mask=recording()
    result=bp.measure_scene(frame,t,[{'bbox':obj['bbox'],'confidence':obj['score']}],object_mask=mask)
    assert len(result['objects'])==1,result['rejected']
    geometry=result['objects'][0];recovery=geometry['geometry_recovery']
    assert result['point_count']==793
    assert recovery['component_sizes']==[616,1,131,44,1]
    assert recovery['method']=='same_mask_disconnected_wall_consensus'
    assert len(recovery['fragment_support'])==3
    assert all(item['local_inlier_fraction']>=.75 and item['local_rms_mm']<=1.5
               and item['common_cylinder_inlier_fraction']>=.75 for item in recovery['fragment_support'])
    assert geometry['body_rms_mm']<=1.5 and max(geometry['size_std_mm'])<.2
    assert geometry['silhouette_rms_mm']<1.5
    assert .055<geometry['radius_m']*2<.059
    assert geometry['grip_band_evidence']
    failure=result['rejected'][0]
    # The component now passes the relaxed fit limits; its incomplete RGB
    # cross sections still trigger recovery of the full same-object cloud.
    assert failure['reason_code']=='silhouette_coverage_insufficient' and failure['retryable']


def sparse_fragment_fixture():
    with np.load(ROOT/'tests/fixtures/bottle_sparse_fragment_20261012.npz') as archive:
        saved={key:archive[key].copy() for key in archive.files}
    mask=saved['mask']
    # Replay the recorded metric cloud and RGB mask; color pixels are not used.
    frame={'color':np.zeros((*mask.shape,3),np.uint8),'depth':np.zeros(mask.shape),
           'camera_matrix':saved['camera_matrix'],'distortion':saved['distortion'],
           'timestamp_s':float(saved['timestamp_s'])}
    table={'normal':saved['table_normal'].tolist(),'offset':float(saved['table_offset'])}
    return frame,saved['transform'],saved['bbox'].tolist(),mask,saved['points'],saved['labels'],table,saved['uv']


def test_recorded_twelve_point_fragment_requires_strong_rgb_and_refined_wall_crosscheck():
    frame,t,bbox,mask,points,labels,table,_=sparse_fragment_fixture()
    # Exercise fragment recovery directly: with the new 1mm fit uncertainty
    # limit, this recording may succeed without merging its small fragments.
    geometry=bp._fit_mask_fragments(points,labels,table,mask)
    geometry,_=bp.refine_silhouette(frame,t,points,geometry,bbox,mask,points,
                                   verified_height_bounds_m=[.160,.180])
    recovery=geometry['geometry_recovery']
    assert recovery['component_sizes']==[939,9,5,5,12]
    assert max(geometry['size_std_mm'])<.8 and geometry['body_rms_mm']<1.5
    assert geometry['silhouette_diagnostics']['strong_depth_crosscheck']
    assert geometry['silhouette_rms_mm']<1.5
    assert geometry['radius_m']*2==pytest.approx(.05568,abs=.0002)
    assert geometry['grip_band_evidence']
    minor=next(row for row in recovery['fragment_support'] if row['component']==4)
    assert minor['body_points']==12 and minor['independent_center_difference_mm']>3
    assert minor['validation_mode']=='minor_fragment_rgb_depth_crosschecked'
    assert minor['refined_cylinder_inlier_fraction']>=.90
    assert minor['refined_cylinder_rms_mm']<=1.5
    assert recovery['minor_fragment_crosscheck_completed'] is True


@pytest.mark.parametrize('weakening',[{'strong_depth_crosscheck':False},
                                     {'uses_target_mask':False},{'silhouette_rms_mm':1.51}])
def test_minor_fragment_cannot_skip_strong_silhouette_crosscheck(monkeypatch,weakening):
    frame,t,bbox,mask,points,labels,table,_=sparse_fragment_fixture()
    geometry=bp._fit_mask_fragments(points,labels,table,mask)
    original=bp._refine_silhouette_once
    def weak(*a,**kw):
        geometry,foreground=original(*a,**kw)
        geometry['silhouette_diagnostics']={**geometry['silhouette_diagnostics'],**weakening}
        return geometry,foreground
    monkeypatch.setattr(bp,'_refine_silhouette_once',weak)
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp.refine_silhouette(frame,t,points,geometry,bbox,mask,points,
                             verified_height_bounds_m=[.160,.180])
    assert failure.value.reason_code=='minor_fragment_crosscheck_insufficient'


def test_larger_disagreeing_fragment_still_requires_independent_cylinder(monkeypatch):
    _,_,_,mask,points,labels,table,_=sparse_fragment_fixture()
    geometry=bp.fit_bottle(points,table)
    monkeypatch.setattr(bp,'fit_bottle',lambda *a:geometry)
    points=np.r_[points,np.tile(points[labels==4],(2,1))]
    labels=np.r_[labels,np.full(24,4)]
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._fit_mask_fragments(points,labels,table,mask)
    assert failure.value.reason_code=='fragment_cylinder_inconsistent'


def test_small_but_high_fraction_fragment_cannot_use_minor_recovery(monkeypatch):
    _,_,_,mask,points,labels,table,_=sparse_fragment_fixture()
    geometry=bp.fit_bottle(points,table)
    bottom=np.asarray(geometry['bottom_center_m']);axis=np.asarray(geometry['axis'])
    delta=points-bottom
    errors=abs(np.linalg.norm(delta-np.outer(delta@axis,axis),axis=1)-geometry['radius_m'])
    supported=np.flatnonzero((labels==0)&(errors<.003))
    selected=np.r_[supported[np.linspace(0,len(supported)-1,350).astype(int)],
                   np.flatnonzero(labels!=0)]
    monkeypatch.setattr(bp,'fit_bottle',lambda *a:geometry)
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._fit_mask_fragments(points[selected],labels[selected],table,mask)
    assert failure.value.reason_code=='fragment_cylinder_inconsistent'
    assert failure.value.diagnostics['fragment_support'][-1]['component']==4


def test_many_individually_small_fragments_cannot_exceed_total_budget(monkeypatch):
    _,_,_,mask,points,labels,table,_=sparse_fragment_fixture()
    geometry=bp.fit_bottle(points,table)
    bottom=np.asarray(geometry['bottom_center_m']);axis=np.asarray(geometry['axis'])
    sample=points[labels==4]-bottom;along=np.outer(sample@axis,axis);radial=sample-along
    extra=[]
    for angle in np.radians([45.,90.,135.,180.]):
        rotated=radial*np.cos(angle)+np.cross(axis,radial)*np.sin(angle)
        extra.append(bottom+along+rotated)
    points=np.r_[points,np.concatenate(extra)]
    labels=np.r_[labels,np.repeat([5,6,7,8],12)]
    monkeypatch.setattr(bp,'fit_bottle',lambda *a:geometry)
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._fit_mask_fragments(points,labels,table,mask)
    assert failure.value.reason_code=='fragment_support_insufficient'
    assert failure.value.diagnostics['minor_fragment_points']>.05*len(points)


@pytest.mark.parametrize('offset',[.010,float('nan')])
def test_provisional_minor_fragment_must_match_refined_surface(offset):
    frame,t,bbox,mask,points,labels,table,_=sparse_fragment_fixture()
    geometry=bp._fit_mask_fragments(points,labels,table,mask)
    refined,_=bp.refine_silhouette(frame,t,points,geometry,bbox,mask,points,
                                  verified_height_bounds_m=[.160,.180])
    minor=next(row for row in refined['geometry_recovery']['fragment_support'] if row['component']==4)
    minor['validation_mode']='minor_fragment_pending_crosscheck'
    inconsistent=points.copy();inconsistent[labels==4]+=[offset,0.,0.]
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._verify_minor_fragment_crosscheck(inconsistent,refined)
    assert failure.value.reason_code=='fragment_cylinder_inconsistent'
    json.dumps(bp.geometry_failure_record(failure.value),allow_nan=False)


def test_132950_borderline_silhouette_is_accepted_only_with_strong_depth_crosscheck():
    run=ROOT/'results/user_samples/20260923_132950_bottle'
    if not (run/'observed.npz').exists():pytest.skip('recorded borderline fixture unavailable')
    with np.load(run/'observed.npz') as archive:
        frame={key:archive[key] for key in archive.files}
    network=json.loads((run/'network/network.json').read_text())
    target=next(item for item in network['objects'] if item['category']=='bottle')
    with np.load(run/'network/masks.npz') as archive:
        mask=archive[target['mask_key']].copy()
    result=bp.measure_scene(frame,bottle_pick.guard.camera(frame['joint_deg']),
        [{'bbox':target['bbox'],'confidence':target['score']}],object_mask=mask)
    assert len(result['objects'])==1,result['rejected']
    geometry=result['objects'][0];diagnostics=geometry['silhouette_diagnostics']
    assert 1.5<geometry['silhouette_rms_mm']<1.8
    assert diagnostics['depth_agreement_fraction']>.98
    assert diagnostics['refined_depth_rms_mm']<1.5
    assert diagnostics['visible_cross_sections']>=8
    assert diagnostics['body_points']>=200
    assert diagnostics['diameter_difference_mm']<4
    assert diagnostics['strong_depth_crosscheck']
    assert diagnostics['acceptance_mode']=='strong_depth_borderline_silhouette'


@pytest.mark.parametrize('values',[
    (1.81,.99,1.2,10,294,3.5), (1.58,.94,1.2,10,294,3.5),
    (1.58,.99,1.51,10,294,3.5), (1.58,.99,1.2,7,294,3.5),
    (1.58,.99,1.2,10,199,3.5), (1.58,.99,1.2,10,294,4.01),
])
def test_borderline_silhouette_still_rejects_each_weak_depth_condition(values):
    strong,accepted=bp._silhouette_borderline_policy(*values)
    assert not accepted
    if values[0]<=1.8:assert not strong


@pytest.mark.parametrize('name',['20260922_151340_bottle','20260922_151951_bottle',
                                 '20260922_152149_bottle','20260912_134409_bottle'])
def test_old_success_keeps_original_component_path(name,monkeypatch):
    frame,t,obj,mask=recording(name)
    monkeypatch.setattr(bp,'_fit_mask_fragments',lambda *a:pytest.fail('successful component must remain preferred'))
    result=bp.measure_scene(frame,t,[{'bbox':obj['bbox'],'confidence':obj['score']}],object_mask=mask)
    assert len(result['objects'])==1,result['rejected']
    assert 'geometry_recovery' not in result['objects'][0]


def test_old_unmasked_calls_never_join_components(monkeypatch):
    frame,t,obj,_=recording()
    monkeypatch.setattr(bp,'_fit_mask_fragments',lambda *a:pytest.fail('no semantic mask: never merge'))
    bp.measure_scene(frame,t,[{'bbox':obj['bbox'],'confidence':obj['score']}])


def fragmented_cylinder():
    rng=np.random.default_rng(831)
    angle=rng.uniform(-1.3,1.3,800);height=np.r_[rng.uniform(.020,.065,400),rng.uniform(.083,.17,400)]
    points=np.c_[.4+.028*np.cos(angle),.02+.028*np.sin(angle),height]
    points+=rng.normal(0,.0001,points.shape)
    labels=np.repeat([0,1],400)
    mask=np.zeros((300,300),np.uint8);mask[20:280,110:190]=1
    return points,labels,{'normal':[0,0,1],'offset':0.},mask


def test_synthetic_fragments_require_independent_wall_agreement():
    points,labels,table,mask=fragmented_cylinder()
    geometry=bp._fit_mask_fragments(points,labels,table,mask)
    assert geometry['radius_m']==pytest.approx(.028,abs=.0005)
    assert len(geometry['geometry_recovery']['fragment_support'])==2


@pytest.mark.parametrize('offset',[[.18,0,0],[.018,.025,0]])
def test_background_or_second_bottle_fragment_not_merged(offset):
    points,labels,table,mask=fragmented_cylinder()
    points[labels==1]+=np.asarray(offset)
    with pytest.raises(bp.BottleGeometryError):
        bp._fit_mask_fragments(points,labels,table,mask)


def test_separate_rgb_objects_not_merged_even_with_matching_cylinder():
    points,labels,table,mask=fragmented_cylinder()
    mask[145:160]=0
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._fit_mask_fragments(points,labels,table,mask)
    assert failure.value.reason_code=='target_mask_not_single_object'
    assert not failure.value.retryable


def test_a_remote_single_pixel_cannot_hide_in_robust_fit_outliers():
    points,labels,table,mask=fragmented_cylinder()
    points=np.r_[points,[[.385,.085,.1]]];labels=np.r_[labels,2]
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._fit_mask_fragments(points,labels,table,mask)
    assert failure.value.reason_code=='fragments_spatially_inconsistent'


def test_empty_local_consensus_keeps_failure_diagnostics_json_serializable(monkeypatch):
    points,labels,table,mask=fragmented_cylinder();geometry=bp.fit_bottle(points,table)
    monkeypatch.setattr(bp,'fit_bottle',lambda *a:geometry)
    monkeypatch.setattr(bp,'least_squares',lambda *a,**kw:SimpleNamespace(x=np.array([0.,0.,.05])))
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._fit_mask_fragments(points,labels,table,mask)
    record=bp.geometry_failure_record(failure.value)
    assert record['diagnostics']['fragment_support'][0]['local_rms_mm'] is None
    assert 'Infinity' not in json.dumps(record,allow_nan=False)


def test_camera_plane_above_real_top_does_not_reject_finite_bounds():
    frame,t,obj,mask=recording();points,labels,table=target_cloud(frame,t,mask)
    geometry=bp._fit_mask_fragments(points,labels,table,mask)
    geometry,_=bp._refine_silhouette_once(frame,t,points,geometry,obj['bbox'],42,mask)
    envelope=bp._silhouette_height_envelope(frame,t,mask,geometry)
    assert envelope['projection_diagnostics']['rejected_projection_levels']>0
    assert .15<envelope['height_lower_bound_m']<.17
    assert .23<envelope['height_upper_bound_m']<.25
    assert envelope['height_upper_bound_m']-envelope['height_lower_bound_m']<=.080


def test_wide_height_bounds_accept_only_crosschecked_same_bottle_prior():
    frame,t,obj,mask=recording('20260930_144500_bottle')
    points,labels,table=target_cloud(frame,t,mask)
    selected=labels==np.argmax(np.bincount(labels))
    geometry=bp.fit_bottle(points[selected],table)
    geometry,_=bp._refine_silhouette_once(frame,t,points[selected],geometry,obj['bbox'],42,mask)
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._silhouette_height_envelope(frame,t,mask,geometry)
    assert failure.value.reason_code=='height_envelope_uncertain'
    bounds=bp._silhouette_height_envelope(frame,t,mask,geometry,
                                        verified_height_bounds_m=[.160,.180])
    assert bounds['height_lower_bound_m']==pytest.approx(.158)
    assert bounds['height_upper_bound_m']==pytest.approx(.254)
    assert bounds['verified_height_crosscheck']['verified_height_bounds_m']==[.160,.180]
    for incompatible in ([.120,.140],[.270,.290]):
        with pytest.raises(bp.BottleGeometryError) as failure:
            bp._silhouette_height_envelope(frame,t,mask,geometry,
                                          verified_height_bounds_m=incompatible)
        assert failure.value.reason_code=='verified_height_inconsistent'
    with pytest.raises(ValueError):
        bp._silhouette_height_envelope(frame,t,mask,geometry,
                                      verified_height_bounds_m=[.120,.300])


def test_latest_frame_height_fix_does_not_bypass_opening_gate(tmp_path):
    frame,t,obj,mask=recording('20260930_144500_bottle')
    measured=bp.measure_scene(frame,t,[{'bbox':obj['bbox'],'confidence':obj['score']}],
        object_mask=mask,verified_height_bounds_m=[.160,.180])
    assert len(measured['objects'])==1,measured['rejected']
    geometry=measured['objects'][0]
    assert .160<=geometry['height_m']<=.180
    config=bottle_pick.load_config(bottle_pick.CONFIG)
    config={**config,'bottle_opening_policy':'diameter_plus_margin'}
    with pytest.raises(RuntimeError,match='超过实际夹爪开口'):
        bottle_pick.finish_bottle_recognition(frame,geometry,tmp_path,config,obj,mask,measured)
    policy=measured['opening_policy']
    assert policy['status']=='insufficient_opening_margin'
    assert policy['required_opening_m']==pytest.approx(2*geometry['radius_m']+.012)
    assert policy['nominal_centered_gap_per_side_m']<policy['required_gap_per_side_m']
    assert policy['full_path_and_closure_checks_still_required'] is True


def test_no_top_crossing_is_not_replaced_with_last_valid_projection():
    frame={'depth':np.ones((1200,800)),'camera_matrix':np.array([[500.,0,400],[0,500.,600],[0,0,1.]]),
           'distortion':np.zeros(8)}
    t=np.eye(4);t[:3,:3]=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    t[:3,3]=[.1,0,.35]
    mask=np.zeros((1200,800),bool);mask[100:1000,350:450]=True
    geometry={'bottom_center_m':[.4,0,0],'axis':[0,0,1.],'radius_m':.028}
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._silhouette_height_envelope(frame,t,mask,geometry)
    assert failure.value.reason_code=='height_envelope_unbounded'
    assert not failure.value.diagnostics['upper_crossing_found']


def test_no_lower_crossing_is_not_reported_as_known_minimum_height():
    frame={'depth':np.ones((1200,800)),'camera_matrix':np.array([[500.,0,400],[0,500.,600],[0,0,1.]]),
           'distortion':np.zeros(8)}
    t=np.eye(4);t[:3,:3]=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    t[:3,3]=[.1,0,.35]
    mask=np.zeros((1200,800),bool);mask[1150:1190,350:450]=True
    geometry={'bottom_center_m':[.4,0,0],'axis':[0,0,1.],'radius_m':.028}
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp._silhouette_height_envelope(frame,t,mask,geometry)
    assert failure.value.reason_code=='height_envelope_unbounded'


def test_typed_depth_failure_and_unknown_error_retry_policy():
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp.fit_bottle(np.zeros((20,3)),{'normal':[0,0,1],'offset':0})
    record=bp.geometry_failure_record(failure.value)
    assert record['reason_code']=='body_depth_insufficient' and record['retryable']
    assert record['diagnostics']['points']==20
    assert bp.geometry_failure_record(RuntimeError('unexpected'))=={
        'reason':'unexpected','reason_code':'geometry_unclassified','retryable':False,'diagnostics':{}}


@pytest.mark.parametrize('require_coverage',[True,False])
def test_truly_out_of_range_height_is_not_observation_retryable(require_coverage):
    points,_,table,_=fragmented_cylinder();points[:,2]+=.4
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp.fit_bottle(points,table,require_body_coverage=require_coverage)
    assert failure.value.reason_code=='body_height_out_of_range' and not failure.value.retryable


def fit_quality_cloud(arc=150.,slope=0.,noise=.0024):
    rng=np.random.default_rng(63);axis=np.array([slope,slope,1.]);axis/=np.linalg.norm(axis)
    e1=np.cross(axis,[0.,1.,0.]);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    angle=rng.uniform(-np.radians(arc)/2,np.radians(arc)/2,4000)
    heights=rng.uniform(.02,.17,4000)
    # Two measured radial layers retain the 3mm inlier support while their
    # cylinder RMS exceeds 2mm. No optimizer result is substituted.
    radius=.028+rng.choice([-noise,noise],4000)
    return (np.array([.4,.02,0.])+heights[:,None]*axis
            +radius[:,None]*(np.cos(angle)[:,None]*e1+np.sin(angle)[:,None]*e2))


@pytest.mark.parametrize('arc,slope,noise,violated,retryable',[
    (30.,0.,0.,'arc_coverage',True),
    (150.,.16,0.,'axis_tilt',False),
    (150.,0.,.0024,'body_rms',True),
])
@pytest.mark.parametrize('require_coverage',[True,False])
def test_fit_quality_limits_have_precise_individual_diagnostics(arc,slope,noise,violated,retryable,
                                                               require_coverage):
    points=fit_quality_cloud(arc,slope,noise)
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp.fit_bottle(points,{'normal':[0,0,1],'offset':0.},require_body_coverage=require_coverage)
    assert failure.value.diagnostics['violated_checks']==[violated]
    assert failure.value.retryable is retryable
    assert failure.value.diagnostics['maximum_body_rms_mm']==2.
    assert failure.value.diagnostics['maximum_size_std_mm']==1.


@pytest.mark.parametrize('failed_metric',['body_rms','size_std'])
def test_disabled_fit_quality_retains_measurements_without_rejecting(failed_metric):
    if failed_metric=='body_rms':
        points=fit_quality_cloud()
    else:
        rng=np.random.default_rng(0);count=150
        angle=rng.uniform(-np.radians(72)/2,np.radians(72)/2,count)
        height=rng.uniform(.02,.17,count)
        radius=.028+rng.uniform(-.002,.002,count)
        points=np.c_[.4+radius*np.cos(angle),.02+radius*np.sin(angle),height]
    table={'normal':[0,0,1],'offset':0.}
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp.fit_bottle(points,table,require_body_coverage=False)
    assert failure.value.diagnostics['violated_checks']==[failed_metric]
    geometry=bp.fit_bottle(points,table,require_body_coverage=False,require_fit_quality=False)
    check=geometry['fit_quality_check']
    assert check['enabled'] is False and check['exceeded_limits']==[failed_metric]
    assert geometry['body_rms_mm']==pytest.approx(failure.value.diagnostics['body_rms_mm'])
    np.testing.assert_allclose(geometry['size_std_mm'],failure.value.diagnostics['size_std_mm'])
    json.dumps(geometry,allow_nan=False)


@pytest.mark.parametrize('arc,slope,reason',[
    (30.,0.,'arc_coverage'),(150.,.16,'axis_tilt')])
def test_disabling_fit_quality_keeps_arc_and_axis_checks(arc,slope,reason):
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp.fit_bottle(fit_quality_cloud(arc,slope,0.),{'normal':[0,0,1],'offset':0.},
                      require_body_coverage=False,require_fit_quality=False)
    assert failure.value.diagnostics['violated_checks']==[reason]
    assert failure.value.diagnostics['fit_quality_check']['enabled'] is False


def test_normal_bottle_measurement_uses_disabled_quality_policy(tmp_path):
    frame,_,obj,mask=recording('20261103_161539_bottle')
    config=bottle_pick.load_config(bottle_pick.CONFIG)
    geometry=bottle_pick.measure_bottle_target(frame,tmp_path,config,obj,mask,[frame],lambda:None,{})
    assert geometry['fit_quality_check']['enabled'] is False
    assert geometry['body_rms_mm']>0 and max(geometry['size_std_mm'])>0
    measurement=json.loads((tmp_path/'measurement.json').read_text())
    assert measurement['objects'][0]['fit_quality_check']['enabled'] is False


def test_borderline_recording_passes_new_fit_limits_without_extra_view():
    frame,t,obj,mask=recording('20261103_161539_bottle')
    result=bp.measure_scene(frame,t,[{'bbox':obj['bbox'],'confidence':obj['score']}],
                            object_mask=mask,require_body_coverage=False,
                            verified_height_bounds_m=[.160,.180])
    assert len(result['objects'])==1,result['rejected']
    geometry=result['objects'][0]
    assert 1.5<geometry['body_rms_mm']<=2.
    assert .8<max(geometry['size_std_mm'])<=1.
    assert geometry['grip_band_evidence']


def coverage_limited_cylinder(angles=13,body_span=.030):
    angle,z=np.meshgrid(np.linspace(-1.3,1.3,angles),np.linspace(.070,.070+body_span,4))
    body=np.c_[.4+.028*np.cos(angle.ravel()),.02+.028*np.sin(angle.ravel()),z.ravel()]
    angle,z=np.meshgrid(np.linspace(-1.3,1.3,50),np.linspace(.14,.17,4))
    top=np.c_[.4+.028*np.cos(angle.ravel()),.02+.028*np.sin(angle.ravel()),z.ravel()]
    return np.r_[body,top],{'normal':[0,0,1],'offset':0.}


@pytest.mark.parametrize('angles,span',[(13,.030),(40,.010)])
def test_disabled_coverage_allows_measured_width_below_old_point_or_height_floor(angles,span):
    points,table=coverage_limited_cylinder(angles,span)
    with pytest.raises(bp.BottleGeometryError) as original:
        bp.fit_bottle(points,table)
    assert original.value.reason_code=='body_coverage_insufficient'
    geometry=bp.fit_bottle(points,table,require_body_coverage=False)
    assert geometry['radius_m']==pytest.approx(.028,abs=1e-6)
    assert geometry['body_rms_mm']<1e-3 and max(geometry['size_std_mm'])<.8
    assert geometry['body_coverage_check']['enabled'] is False
    if angles==13:assert geometry['body_points']==52
    else:assert geometry['body_coverage_check']['body_span_m']<.025


@pytest.mark.parametrize('require_fit_quality',[True,False])
def test_disabled_coverage_applies_to_same_mask_fragment_recovery(require_fit_quality):
    points,table=coverage_limited_cylinder()
    labels=np.arange(len(points))%2
    geometry=bp._fit_mask_fragments(points,labels,table,np.ones((20,20),bool),
                                    require_body_coverage=False,require_fit_quality=require_fit_quality)
    assert geometry['body_points']==52
    assert geometry['body_coverage_check']['enabled'] is False
    assert geometry['geometry_recovery']['method']=='same_mask_disconnected_wall_consensus'
    assert geometry['fit_quality_check']['enabled'] is require_fit_quality


def test_disabled_coverage_does_not_invent_width_for_an_empty_body_band():
    points,table=coverage_limited_cylinder()
    with pytest.raises(bp.BottleGeometryError) as failure:
        bp.fit_bottle(points[points[:,2]>.13],table,require_body_coverage=False)
    assert failure.value.reason_code=='body_depth_insufficient'
    assert failure.value.diagnostics['body_points']==0
    assert failure.value.diagnostics['body_coverage_check']['enabled'] is False


def test_live_bottle_config_disables_body_coverage_heuristic():
    assert bottle_pick.load_config(bottle_pick.CONFIG)['bottle_body_coverage_check_enabled'] is False


@pytest.mark.parametrize('value',[0,'false',None])
def test_body_coverage_config_requires_explicit_boolean(tmp_path,value):
    config=json.loads(bottle_pick.CONFIG.read_text())
    config['bottle_body_coverage_check_enabled']=value
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='瓶身可见覆盖检查开关必须为布尔值'):
        bottle_pick.load_config(path)
