"""Evidence and planning adapter for an interrupted, open-jaw high-table pick.

All commands belong to bottle_pick, its normal controller and existing exit
and fixed-transfer implementations. This adapter only reads and validates.
"""
from piper_gripper.channel import telemetry
from piper_gripper.resume import hold_still, checked_preopen
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

import bottle_pick as bottle
from high_table_task import stage, read_task, stopped_at
import bottle_resume_after_approach_collision as rejoin
from bottle_resume_release import fixed_transfer_route
from bottle_high_table_geometry import (Check, LOW, VIEW, label_geometry, check_observation_finish,
        local_scene, read_frame, require, tool, verify_cap)

CLAIM='high_table_resume_claim.json'


def config_for_resume(config):
    c=dict(config)
    transfer=dict(c['bottle_transfer'])
    require(transfer.get('profile')=='fixed_waypoints' and
            transfer.get('stop_at_observation_transition') is True and
            transfer.get('via_observation_before_path1') is True and
            np.allclose(c['observe_joint_deg'],VIEW,atol=.001) and
            c['grasp_table_contact_reviewed'] is True and c['lift_m']==.040 and
            c['actual_max_opening_m']==.070 and c['open_feedback_mm']==85.4 and
            c['closed_feedback_mm']==-.6,'原项目观察位、夹爪配置或持瓶任务不符')
    transfer['speed_percent']=5
    c.update(bottle_transfer=transfer, lift_speed_percent=5,
             bottle_motion_profile='synchronized',bottle_motion_checks='continuous',
             smooth_motion_transitions=False,bottle_parallel_open=False,
             bottle_scene_obstacles=True,bottle_camera_clearance_check_enabled=True,
             bottle_close_motion='incremental',align_grasp_to_bottle_axis=True,
             preferred_grasp_pitch_deg=0,preferred_grasp_height_m=c['grasp_height_range_m'][1])
    require(c['planning_object_margin_m']>=.003 and c['planning_camera_clearance_m']>=.0075,
            '与项目已标定的相机或物体余量不符')
    c['bottle_capture']=dict(c['bottle_capture'],stability_gate_enabled=True)
    return c


def evidence(path):
    root=bottle.ROOT
    src=Path(path).resolve()
    require(src.parent==(root/'results/user_samples').resolve(),'记录不在当前项目 user_samples')
    if (src/'lift_progress.json').exists() or ((src/'lift_plan.json').exists()
                                              and (src/'contact.json').exists()):
        return held_evidence(src)
    if (src/'rejoin_plan.json').exists():
        return after_withdrawal(src,root)
    if (src/'gripper_open_result.json').exists():
        return after_open_evidence(src,root)
    return initial_evidence(src,root)


def initial_evidence(src,root,*,successor=None):
    ev=root/'results/high_table'/src.name
    require(Path((ev/'run_path').read_text().strip()).name==src.name,'相机记录与停机记录不配套')
    def load(folder,name):
        return json.loads((folder/(name+'.json')).read_text())
    err=load(src,'ERROR')
    halt=load(ev,'halt')
    require(halt['phase']=='grasp' and halt['joints_commanded'] and not halt['jaw_commanded']
            and halt['reason']==err['error'] and err['error'].startswith('机身姿态或反馈异常') and
            load(src,'stop_hold')['arm_hold_sent'] is True,'停机原因或原位保持证据不符')
    if successor is not None:
        claim=json.loads((src/CLAIM).read_text())
        require(claim.get('restore_opening') is True and Path(claim['run']).name==successor.name
                and err['time']<claim['time']<load(successor,'ERROR')['time'],
                '第二次停机不是原任务已记录的张爪步骤')
    else:
        require(not (src/CLAIM).exists(),'此对中停机记录已经续跑')
    require((src/'grasp_step_1_motion.json').is_file() and (ev/'checkpoint_check.json').is_file()
            and (src/'error_frame.npz').is_file() and not any((src/name).exists() for name in
             [rejoin.CLAIM,'grasp_motion.json','contact.json','grasp_check.json','gripper_close.jsonl',
              'gripper_close_commands.jsonl','lift_progress.json','result.json']),'不属于空爪对中后的首次续跑')
    rows=[json.loads(s) for s in (src/'can_transmit.jsonl').read_text().splitlines()]
    require(not any(row.get('can_id')=='0x159' for row in rows),'来源记录含夹爪命令')
    q=hold_joints(rows,err)
    latest=read_frame(ev/'stopped.npz')
    require(max(abs(np.array(q)-latest['joint_deg']))<.30,'停机后采集的视觉参考与保持位置不符')
    return dict(source=src,evidence=ev,anchor_deg=q,prior=load(ev,'secondary')['geometry'],
                opening_mm=84.4,reference=latest)


def hold_joints(rows,err):
    q=[];stamps=[]
    for key in ('0x155','0x156','0x157'):
        row=next((row for row in reversed(rows) if row.get('can_id')==key),None)
        require(row and row['sdk_result'].startswith('SEND_MESSAGE_SUCCESS') and
                abs(row['time']-err['time'])<.5,'无法核对六轴停位保持')
        data=bytes.fromhex(row['data'])
        require(len(data)==8,'停机位置数据无效')
        q.extend(int.from_bytes(data[i:i+4],'big',signed=True)/1000 for i in (0,4))
        stamps.append(row['time'])
    require(np.ptp(stamps)<.05,'停机时六轴保持时间不一致')
    return q


def gpu_proof(plan,receipt,*,near=True):
    require(receipt['near'] is near and receipt['origin']=='workstation' and
            plan['motion_planner']['backend']=='curobo' and plan['grasp_proposal']['generator']=='graspgenx'
            and receipt['host_audit']['proposal']==plan['grasp_proposal'],'GPU 规划与记录不一致')


def held_evidence(src):
    """Validate a completed lift and a stopped, unstarted transfer."""
    import bottle_resume_release as transfer
    require(not any((src/name).exists() for name in (CLAIM,transfer.CLAIM,'STOP','transfer_plan.json',
            'transfer_progress.json','release.json','result.json')),'已经开始转运，拒绝重放')
    def load(name):
        return json.loads((src/(name+'.json')).read_text())
    contact=load('contact')
    hold,err=load('stop_hold'),load('ERROR')
    lift=load('lift_plan')
    reviewed_return=None
    aligned_run=src
    handoff=(src/'resume_validation.json').is_file() and (src/'lift_progress.json').is_file() and not (src/'high_table_audit.json').is_file()
    if handoff:
        previous=load('resume_validation')
        aligned_run=Path(previous['source_run']).resolve()
        require(aligned_run.parent==src.parent and aligned_run!=src and previous['operator_confirmed_held']
                and previous['lift_step']['interrupted'] and (aligned_run/'aligned_review.json').is_file(),
                '缺少持瓶续抬升记录')
        release=json.loads((aligned_run/transfer.CLAIM).read_text())
        require(Path(release['run']).resolve()==src.resolve() and release['operator_confirmed_held']
                and json.loads((aligned_run/'contact.json').read_text())==contact
                and json.loads((aligned_run/'lift_plan.json').read_text())['lift_deg']==lift['lift_deg'],
                '持瓶续抬升任务不匹配')
    aligned=(aligned_run/'aligned_review.json').is_file()
    if aligned:
        from bottle_high_table_geometry import reviewed_return_index
        review=json.loads((aligned_run/'aligned_review.json').read_text())
        plan=json.loads((aligned_run/'plan.json').read_text())
        prior=(src.parent/review['source']).resolve()
        require(prior.parent==src.parent and prior!=src,'持瓶停点记录来源不符')
        original=lambda name:json.loads((prior/(name+'.json')).read_text())
        proof=original('gpu_receipt')
        gpu_proof(plan,proof)
        require(original('aligned_claim')['run']==aligned_run.name and review['operator_confirmed']
                and proof['sha256']==review['receipt'] and review['proposal']==plan['grasp_proposal']
                and load('geometry')==original('geometry') and 0<=time.time()-err['time']<1800,
                '夹持与 GPU 规划记录不对应')
        reviewed_return=reviewed_return_index(load('geometry'),review['patch'])
        audit=original('high_table_audit')
        single=original('secondary/single_bottle_review')
    else:
        audit=load('high_table_audit')
        single=(load('secondary/single_bottle_review')
                if (src/'secondary/single_bottle_review.json').is_file() else {})
    gpu=aligned or (src/'gpu_receipt.json').is_file()
    if gpu and not aligned:
        # A normal GPU run may reach the end of the lift directly. Its
        # planner identity must not depend on having needed a patch exception.
        gpu_proof(load('plan'),load('gpu_receipt'))
    task=read_task(src)
    if task is None:
        # Compatibility for records that predate the phase journal.
        patch_stop=err['error'].startswith('lift 实测凸起余量不足')
        lost=err['error']=='反馈未更新或已过期，请检查 CAN' or (
              handoff and err['error']=='夹爪反馈过期，请检查 CAN')
        legacy=err['error'].startswith('机身状态变化、低电量或反馈过期') and (
               src/'lift_progress.json').is_file() and (src/'held_return_check.json').is_file()
    else:
        patch_stop=stopped_at(src,'lift') and task.get('reason')=='clearance'
        lost=stopped_at(src,'return_review') and task.get('reason')=='stale'
        legacy=False
    partial=(not (src/'lift_progress.json').exists() and patch_stop
             and single.get('operator_confirmed') is True
             and load('geometry').get('lift_along_table_normal') is True)
    stale=(lost and (src/'lift_progress.json').exists()
           and load('held_return_check')['phase']=='return'
           and load('held_return_check')['min_bottle_to_table_mm']>=20
           and load('geometry').get('surface_groups_verified')==3)
    require((legacy or stale or partial) and audit['target']=='hold_at_observation_1',
            '非提起后转运前停点')
    require(bottle.grasp_contact_confirmed(contact) and hold['arm_hold_sent'] and
            hold['gripper_hold_sent'] and hold['gripper_hold_mode']=='preserve_bounded_bottle_hold'
            and hold['gripper_hold_command']['target_feedback_mm']==contact['target_feedback_mm']
            and hold['gripper_hold_command']['effort_mNm']==contact['hold_effort_mNm'],
            '旧夹持保持记录异常')
    q=np.asarray(hold_joints([json.loads(x) for x in (src/'can_transmit.jsonl').read_text().splitlines()],err))
    g=load('geometry')
    expected=bottle.planned_lift_displacement(g,dict(lift_m=.040))*1000
    if partial:
        waypoint,=lift['waypoints']
        command=json.loads((src/'joint_stream.jsonl').read_text().splitlines()[-1])
        end=np.asarray(lift['lift_deg'])
        start=tool(lift['start_deg'])
        delta=(tool(q)[:3,3]-start[:3,3])*1000
        progress=float(delta@expected/40)
        require(waypoint['name']=='synchronized_lift' and np.allclose(waypoint['joint_deg'],end)
                and max(abs(np.asarray(command['final_target_mdeg'])/1000-end))<.002
                and np.linalg.norm((tool(end)[:3,3]-start[:3,3])*1000-expected)<.4
                and 12<progress<30 and np.linalg.norm(delta-progress*expected/40)<2
                and max(abs(q-np.array(command['actual_mdeg'])/1000))<.55,
                '提起中断位置与原定路径不符')
        step=dict(interrupted=True,progress_mm=progress,model_displacement_mm=delta.tolist())
    else:
        step=load('lift_progress')['steps'][-1]
        error=np.asarray(step['model_displacement_mm'])-expected
        require(step['continuous_direct_lift'] and step['target_lift_mm']==40 and
                abs(error[2])<=2 and np.linalg.norm(error[:2])<1.5 and
                max(abs(q-lift['lift_deg']))<.30,'实际关节反馈未确认 40 mm 抬升')
    attached=np.linalg.inv(tool(lift['start_deg']))@bottle.object_transform(g)
    require(np.allclose(lift['T_flange_object'],attached,atol=1e-6),'持瓶变换和记录不符')
    return dict(held=True,gpu=gpu,refresh_can=stale,source=src,contact=contact,geometry=g,
                reviewed_return_patch=reviewed_return,
                remaining_lift=lift if partial else None,hold_command=hold['gripper_hold_command'],
                attached=attached,joint_deg=q,reference=read_frame(src/'error_frame.npz'),
                result={'gripper':contact['trigger_sample']},lift_step=step)


def verify_remaining_lift(scene,source,q,c,cancel):
    """Check the unfinished part of this confirmed single-bottle lift."""
    g=source['geometry']
    normal=np.asarray(g['table']['normal'])
    candidates=[]
    for i,part in enumerate(g['surface_components']):
        p=np.asarray(part['points'])
        rel=p-g['bottom_center_m']
        height=rel@normal
        radial=np.linalg.norm(np.cross(rel,g['axis']),axis=1)-g['radius_m']
        if (len(p)<=24 and np.max(np.ptp(p,axis=0))<.012 and
                height.min()>.012 and height.max()<.035 and
                radial.min()>0 and radial.max()<.020):
            candidates.append(i)
    # Older confirmed single-bottle records had only a small speck marker.
    # With no unique match keep the full clearance for every component.
    if source.get('reviewed_return_patch') is None and not scene.reviewed_low and len(candidates)==1:
        scene.legacy_lift_index=candidates[0]
    lift=deepcopy(source['remaining_lift'])
    target=np.asarray(lift['lift_deg'])
    attach=source['attached']
    audit=scene.segment('lift',q,target,attach,cancel=cancel)
    require(audit['min_bottle_to_table_mm']>10 and audit['min_padded_bottle_to_patch_mm']>=4,
            '停点至提起终点路径未能验证')
    # Keep the raised object in the scene, and check the real remainder
    # against the stationary table independently of the original full lift.
    path=bottle.segment(q,target,spacing=.25)
    bottle.robot_collision(path,g,opening=2*g['radius_m'],attached=attach,cancel=cancel)
    lift['waypoints'][0]['minimum_support_clearance_m']=audit['min_bottle_to_table_mm']/1000-.001
    audit.update(reviewed_low_patches=sorted(scene.reviewed_low),stop_deg=q.tolist())
    return lift,audit


def held_state(arm,source,name):
    from bottle_resume_release import verify_held
    from bottle_high_table_geometry import cap_box
    frame,q,grip=stationary_snapshot(arm)
    width=verify_held(source,q,grip)
    ref=cap_box(source['reference']).reshape(2,2)
    current=cap_box(frame).reshape(2,2)
    ratio=np.diff(current,axis=0)/np.diff(ref,axis=0)
    shift=np.linalg.norm(current.mean(0)-ref.mean(0))
    require(shift<15 and np.max(abs(ratio-1))<.08,'持瓶后瓶盖相对夹爪位置改变')
    bottle.save_frame(arm.run,name,frame)
    bottle.write_json(arm.run/(name+'.json'),dict(opening_mm=width,joint_deg=q.tolist(),
            cap_center_shift_px=shift,cap_box=current.tolist(),scale=ratio.tolist()))
    return q,width


def stationary_window(arm,stage,read):
    """Retry a read-only window from scratch, never a command or a trajectory."""
    from bottle_controller import stale_feedback
    from feedback_confirmation import MAXIMUM_EVIDENCE_GAP_S
    started=time.monotonic()
    for attempt in range(3):
        begin=time.monotonic()
        try:
            return read()
        except (ValueError,RuntimeError) as error:
            if not stale_feedback(error):
                raise
            # One fresh capture, or at most two separated interruptions while
            # checking a stationary hold. Repeated immediate failures stop.
            now=time.monotonic()
            if attempt and (stage!='hold' or attempt>=2 or now-started>=3.
                            or now-begin<MAXIMUM_EVIDENCE_GAP_S):
                raise
            arm.cancel_check()
            if hasattr(arm,'event'):
                arm.event('stationary_feedback_retry','原位丢弃不连续的采样，等待新反馈',
                          window=stage,reason=str(error),retry=attempt+1,motion_commanded=False)
            arm.wait(.05)


def stationary_snapshot(arm):
    # Capture and jaw feedback are one observation. A stale read invalidates both.
    return stationary_window(arm,'capture',lambda:(*arm.capture(),telemetry(arm)))


def fresh_hold(arm,width,anchor,source=None):
    """Observe a full second of updating feedback after a compute pause."""
    return stationary_window(arm,'hold',lambda:hold_window(arm,width,anchor,source))


def hold_window(arm,width,anchor,source):
    from bottle_controller import CAN_STALE
    from bottle_resume_release import verify_held
    from feedback_confirmation import MAXIMUM_EVIDENCE_GAP_S
    # Only the initial read is after a compute pause. Per-sample refreshes
    # could retry across a dropout and write a startup report at every poll.
    state=bottle.fresh_bottle_state(arm,holding=width)
    samples=[]
    start=last=time.monotonic()
    while True:
        q=np.array(state['joints_mdeg'])/1000
        grip=telemetry(arm)
        # The stopped run and the beginning of this window are two distinct
        # anchors. The original resume validator already checks load and enable.
        if source is not None:
            verify_held(source,q,grip)
        hold_still(grip, width, validated=source is not None)
        require(np.max(abs(q-anchor))<=.4+1e-9,'转运前夹持反馈变化')
        now=time.monotonic()
        stamps=[*state['timestamps'],grip['timestamp_s']]
        require(len(stamps)==4 and np.isfinite(stamps).all(),'转运前 CAN 时间戳无效')
        if samples:
            delta=np.subtract(stamps,samples[-1])
            require(np.min(delta)>=0,'转运前 CAN 时间戳倒退')
            if max(now-last,np.max(delta))>=MAXIMUM_EVIDENCE_GAP_S:
                raise RuntimeError(CAN_STALE)
        samples.append(stamps)
        if now-start>=1.:break
        last=now
        arm.wait(.05)
        state=arm.state(holding=width)
    # Count distinct device reports, not multiple reads of the same frame.
    updates=np.count_nonzero(np.diff(samples,axis=0)>0,axis=0)
    require(np.min(updates)>=5 and np.min(np.ptp(samples,axis=0))>.6,'转运前 CAN 反馈不连续')
    bottle.write_json(arm.run/'held_can_check.json',dict(samples=samples))
    return arm.state(holding=width)


def after_open_evidence(src,root,*,successor=None):
    """Validate the separate opening-only interruption. Never replay its jaw target."""
    if successor is not None:
        claim=json.loads((src/CLAIM).read_text())
        require(Path(claim['run']).name==successor.name and claim['restore_opening'] is False,
                '退让记录与张爪记录不符')
    else:
        require(not (src/CLAIM).exists(),'该张爪记录已续跑')
    require(not any((src/name).exists() for name in
            (rejoin.CLAIM,'joint_motion.jsonl','joint_stream.jsonl','contact.json',
             'gripper_close_commands.jsonl','gripper_close.jsonl','lift_progress.json','result.json')),
            '该记录已续跑，或已发生关节运动或闭爪')
    def load(name):
        return json.loads((src/(name+'.json')).read_text())
    parent=src.parent/'20261213_185042_prone_bottle'
    s=initial_evidence(parent,root,successor=src)
    err,hold,opened=load('ERROR'),load('stop_hold'),load('gripper_open_result')
    require(err['error'].startswith('瓶身与实测最小张爪宽度不兼容') and
            hold['arm_hold_sent'] is False and hold['gripper_hold_sent'] is True and
            opened['target_feedback_mm']==85.4 and opened['release'] is False and
            opened['transmissions']==1 and opened['peak_abs_effort_nm']<=.22 and
            (src/'before_open/opening_sweep.json').is_file(),
            '仅接受完成空爪张开后未运动的原停点')
    packets=[json.loads(x) for x in (src/'can_transmit.jsonl').read_text().splitlines()]
    require([v['can_id'] for v in packets]==['0x477','0x159','0x159'] and
            all(row['sdk_result'].startswith('SEND_MESSAGE_SUCCESS') for row in packets) and
            [row['data'] for row in packets]==['0400000003000000','00014d9800c80100','00014a1400640100']
            and abs(packets[-1]['time']-err['time'])<.5,'停机命令序列与空爪记录不符')
    recent=read_frame(src/'observed.npz')
    require(max(abs(recent['joint_deg']-s['anchor_deg']))<.30 and
            packets[1]['time']<float(recent['timestamp_s'])<err['time'],'张爪后定帧与停点不符')
    s.update(source=src,reference=recent,already_open=True)
    return s


def after_withdrawal(src,root):
    """A settled outward segment with no jaw commands is a new measured start."""
    require(not any((src/name).exists() for name in (CLAIM,rejoin.CLAIM,'approach_rejoin_completed.json',
            'pregrasp_motion.json','contact.json','gripper_close.jsonl','lift_progress.json','result.json')),
            '退让后已续跑或已有后续动作')
    def load(name):
        return json.loads((src/(name+'.json')).read_text())
    def rows(name):
        return [json.loads(x) for x in (src/(name+'.jsonl')).read_text().splitlines()]
    err,hold,leg,report=map(load,('ERROR','stop_hold','rejoin_plan','high_table_audit'))
    require(err['error']=='实际预抓取位尚未恢复完整瓶体余量' and
            hold['arm_hold_sent'] is True and not hold['gripper_hold_sent'] and
            report['target']=='hold_at_observation_1',
            '没有确认空爪退让后的停机保持')
    previous=src.parent/Path(report['source']).name
    s=after_open_evidence(previous,root,successor=src)
    packets=rows('can_transmit')
    require(not any(r['can_id']=='0x159' for r in packets),'退让期间发生夹爪动作')
    q=hold_joints(packets,err)
    motion=rows('joint_motion')
    intended=np.rint(np.array(leg['target_deg'])*1000).astype(int).tolist()
    require(len(motion)>=3 and all(r['settling_required'] and r['target_mdeg']==intended
            for r in motion) and all(r['state']['motion_status']==0 and
            max(abs(np.array(r['actual_mdeg'])/1000-q))<.30 for r in motion[-3:])
            and max(abs(np.array(leg['start_deg'])-s['anchor_deg']))<.30
            and max(abs(np.array(leg['target_deg'])-q))<.30,'退让轨迹或到位反馈与保持位置不符')
    recent=read_frame(src/'error_frame.npz')
    require(abs(float(recent['timestamp_s'])-err['time'])<.5,'停位画面时间不符')
    recent.update(joint_deg=np.asarray(q),minimum_depth_m=.05)
    s.update(source=src,anchor_deg=q,reference=recent,
             outward_done=True,baseline=load('geometry'),
             before_exit=dict(read_frame(src/'observed.npz'),minimum_depth_m=.05))
    return s


from piper_gripper.limits import MIN_OPEN_FEEDBACK_MM, open_ready_mm, use_settled_opening


def verify(source,q,grip):
    # The shared stop validator owns device health, load, opening range and
    # drift. Keep only the tighter pose and physical-width assumptions here.
    rejoin.verify_live(source,q,grip,minimum_mm=source.get('feedback_floor',MIN_OPEN_FEEDBACK_MM))
    require(np.max(abs(np.asarray(q)-source['anchor_deg']))<.30,'停位偏差超过限值')





def opening_sweep(arm,source,frames,c):
    """Screen a stationary, strictly outward jaw sweep. No joint recovery here."""
    folder=arm.run/'before_open'
    folder.mkdir(exist_ok=True)
    q=frames[-1]['joint_deg']
    # At fixed joints this is an outward-only sweep. Check whether the
    # bottle can fit at the target. No arm motion uses the requested width.
    g,dims=local_scene(folder,frames,source['prior'],source['evidence'],c,c['actual_max_opening_m'])
    scene=Check(g,c,[source['prior'],g])
    scene.camera_requirement=c['planning_camera_clearance_m']
    expanded,measured=rejoin.exit_scenes(g,c)
    from bottle_high_table_geometry import Table
    for s in (expanded,measured):
        s.table_geometry=Table([source['prior'],g])
    rows=[]
    for width in np.linspace(LOW,c['actual_max_opening_m'],11):
        arm.cancel_check()
        expanded.opening=measured.opening=width
        physical=measured.check(q)
        gap=physical['closest_arm_can_m']
        require(not physical['problems'] and gap>=.004 and
                (not rows or gap>rows[-1]['clearance_m']) and
                expanded.check(q)['problems'] in ([],['can:link7']),
                '张爪无法持续增加净空，保持原位')
        scene.pose(q,'close',width)
        rows.append(dict(opening_m=width,clearance_m=gap))
    source.update(geometry=g,cap_dims=dims)
    bottle.write_json(folder/'opening_sweep.json',rows)
    _,fresh,grip=verify_stationary(arm,source,'start',source['anchor_deg'])
    checked_preopen(grip,c['open_feedback_mm'])
    require(max(abs(fresh-q))<.15,
            '张爪前位姿或反馈已改变')
    print('原位张爪扫掠通过，模型净空 %.3f → %.3f mm'%(
        rows[0]['clearance_m']*1000,rows[-1]['clearance_m']*1000),flush=True)
    return fresh,grip


def verify_stationary(arm,source,phase,target):
    frame,q,grip=stationary_snapshot(arm)
    verify(dict(source,anchor_deg=target),q,grip)
    bottle.save_frame(arm.run,'verify_'+phase,frame)
    g=source['geometry']
    initial=source.get('cap_reference') if phase=='grasp' else None
    check=dict(cap=verify_cap(frame,q,g,source['cap_dims'],initial))
    if phase!='grasp':
        check['label']=label_geometry(frame,q,g)
    if phase=='start':
        check['image']=bottle.guard.vision_check(dict(source['reference'],minimum_depth_m=.05),
                                                 frame,q,[360,390,585,527])
        require(check['image']['passed'] and check['image']['median_error_mm']<2 and
                check['image']['p90_error_mm']<5 and np.linalg.norm(check['label']['offset_mm'])<2,
                '临执行前目标位置已变化')
    bottle.write_json(arm.run/('verify_'+phase+'.json'),check)
    return frame,q,grip


def finish_aligned(arm,c,source,q,plan,scene,execute,*,src=None):
    """Both entry points audit the controller's one freshly solved loaded route."""
    stage(arm,'grasp_review')
    g=source['geometry']
    require(scene.g is g and scene.c is c,'高桌场景与当前抓取参数不一致')

    def confirm(checks):
        bottle.write_json(arm.run/'high_table_grasp_check.json',checks)
        if source.get('cap_dims') is None and src is None:
            return None  # Continuous lift consumes no new visual baseline.
        before,fresh,_=verify_stationary(arm,source,'grasp',q)
        require(max(abs(fresh-q))<.15,'闭爪前关节位置变化')
        return before

    if not execute:
        _,checks=scene.loaded(q,arm.cancel_check)
        confirm(checks)
        return

    def review(closure,lift):
        checks=scene.check_loaded_route(q,closure,lift,arm.cancel_check)
        before=confirm(checks)
        if src is not None:
            with (src/'aligned_claim.json').open('x') as claim:
                json.dump(dict(run=arm.run.name),claim)
        arm.high_table_scene=scene
        attachment=np.asarray(lift['T_flange_object'])
        arm.additional_scene_check=(None if bottle.endpoint_checks_only(arm) else
            lambda actual:scene.pose(actual,'lift',2*g['radius_m'],attachment))
        return before

    result=bottle.execute_grasp(arm,None,q,g,c,True,True,plan['placement'],review_before_close=review)
    require(result['status']=='bottle_held_at_transition','未到达 1 号观察位持瓶终点')
    stage(arm,'held_at_view_1')
    bottle.save_frame(arm.run,'held_at_view_1',arm.camera_source.frame())
    return result


def checked_start(arm,source,plan,c,previous=None):
    frame,q,grip=verify_stationary(arm,source,'start',source['anchor_deg'])
    if source.get('outward_done'):
        exit_plan=None
        source['start_frame']=frame
        route=plan['approach_route']
        audit_outward(source,q,plan['pregrasp_deg'],c,arm.cancel_check)
    elif previous is not None and np.array_equal(q,previous['start_deg']):
        exit_plan,route=previous,plan['approach_route']
    else:
        exit_plan=rejoin.plan_exit(q,source,c,arm.cancel_check,high_table=True)
        target=np.asarray(exit_plan['target_deg'])
        width=source.get('opening_m',LOW)
        source['original'].segment('withdraw',q,target,cancel=arm.cancel_check,empty_opening=width)
        route=bottle.plan_approach_waypoints(target,plan['pregrasp_deg'],plan['grasp_deg'],
                                            source['geometry'],c,arm.cancel_check)
        # Only the first segment has a new start. The subsequent targets and
        # entire loaded path were already audited in prepare().
        for w in (width,c['actual_max_opening_m']):
            source['guard'].segment('pregrasp',target,plan['pregrasp_deg'],cancel=arm.cancel_check,
                                    empty_opening=w)
    require([wp['name'] for wp in route['waypoints']]==['pregrasp','grasp'],
            '新反馈需要不同的接近路径')
    if exit_plan is not None:bottle.write_json(arm.run/'rejoin_plan.json',exit_plan)
    fresh=np.asarray(bottle.fresh_bottle_state(arm)['joints_mdeg'])/1000
    verify(source,fresh,telemetry(arm))
    require(max(abs(fresh-q))<.15,'临执行前停点变化')
    return exit_plan,route,grip


def capture(arm,source,folder=None,*,validate=verify,group_motion=False):
    return stationary_window(arm,'capture',lambda:_capture_once(arm,source,folder,validate,group_motion))


def _capture_once(arm,source,folder,validate,group_motion):
    from grasp_engine import joint_window_stable
    # Use the same stationary gate as the rest of the project before the
    # three batches, so that camera startup/exposure transients are excluded.
    # RGB can settle before stereo depth. Warm up before counting any of
    # the 33 frames, polling the encoder and gripper for the whole interval.
    deadline=time.monotonic()+2.
    while time.monotonic()<deadline:
        arm.cancel_check()
        state=arm.state()
        validate(source,np.asarray(state['joints_mdeg'])/1000,telemetry(arm))
        arm.wait(.06)
    # Main localization compares the three groups directly. Legacy callers
    # that do not run localization retain the original endpoint check.
    if not group_motion:
        first,q=arm.capture()
        validate(source,q,telemetry(arm))
    start=time.time()
    frames=[];samples=[]
    discarded=0
    while len(samples)<33:
        arm.cancel_check()
        require(time.time()-start<18,'33 帧重新定位超时')
        fr=arm.camera_source.frame()
        if fr['timestamp_s']<start or (samples and fr['timestamp_s']<=samples[-1]['timestamp_s']):
            arm.wait(.025)
            continue
        q=np.array(arm.state()['joints_mdeg'])/1000
        validate(source,q,telemetry(arm))
        fr=dict(fr,joint_deg=q)
        samples.append(fr)
        # Wait for 33 consecutive valid frames. No motor command or
        # timeout restart is allowed when a transient spoils a window.
        if len(samples)==33 and not joint_window_stable(np.rint([v['joint_deg']*1000 for v in samples])):
            samples.pop(0)
            discarded+=1
    for i in range(0,33,11):
        block=samples[i:i+11]
        frames.append(dict(block[-1],depth=np.median([v['depth'] for v in block],axis=0),
                           joint_deg=np.median([v['joint_deg'] for v in block],axis=0)))
    if discarded:
        print('采集阶段自动丢弃 %d 帧，已取得连续 33 帧静止画面'%discarded,flush=True)
    positions=np.rint([s['joint_deg']*1000 for s in samples])
    if not group_motion:
        flow=bottle.stationary_image_check(first['color'],samples[-1]['color'])
        require(flow['median_px']<=.5 and flow['p90_px']<=.9,'拍摄期间图像未停稳')
    frames.append(dict(samples[-1],depth=np.median([v['depth'] for v in samples],axis=0),
                       joint_deg=np.median(positions,axis=0)/1000,joint_span_mdeg=np.ptp(positions,axis=0)))
    for index,fr in enumerate(frames):
        bottle.save_frame(folder or arm.run,'observed' if index==3 else 'near_'+str(index+1),fr)
    if source.get('review_depth_series'):
        # Keep references only for the upcoming edge review. Do not serialize
        # a second copy of 33 images or change the geometric fitting inputs.
        for i,fr in enumerate(frames[:3]):
            fr['_depth_series']=[s['depth'] for s in samples[i*11:i*11+11]]
    return frames


def exit_target(source,start):
    require(source.get('high_table_verified') and
            max(abs(np.asarray(source['anchor_deg'])-start))<.30,'尚未核对高桌停点')
    # Back away from the cap along the tool axis while centering. The native
    # exit planner checks that the actual initial gap is never reduced.
    pose=tool(start)
    pose[:3,3]+=pose[:3,:3]@[0.,-.00085,-.012]
    goal=bottle.solve_ik(pose,start,bottle.guard.CAL)
    require(max(abs(goal-start))<4,'退出逆解超出短程范围')
    return goal


def prepare_exit_scenes(source,q,expanded,measured):
    from bottle_high_table_geometry import Table
    require(source.get('high_table_verified'),'高桌视觉核对未通过')
    for s in (expanded,measured):
        s.opening=source.get('opening_m',LOW)
        s.table_geometry=Table([source['geometry'],source['prior']])
    actual=measured.check(q)
    problems=expanded.check(q)['problems']
    gap=actual['closest_arm_can_m']
    require(not actual['problems'] and gap>=source['geometry']['planning_object_margin_m'] and
            problems==['can:link7'],f'停止位不满足单侧退让条件，瓶身净空 {gap*1000:.3f} mm，'
                                   f'实测模型 {actual["problems"]}，扩大模型 {problems}')
    return 'link7'


def register_withdrawal(source,frames,run):
    """Translate the previous scene from depth matches, preserving the measured diameter."""
    from bottle_high_table_geometry import fit_cap
    pre=read_frame(source['evidence']/'observation.npz')
    dims=fit_cap(pre,pre['joint_deg'],source['prior'])
    before=source['before_exit']
    geometry=deepcopy(source['baseline'])
    shifts=[];reports=[]
    for f in frames:
        q=f['joint_deg']
        stable=bottle.guard.vision_check(source['reference'],f,q,[365,370,570,527])
        cross=bottle.guard.vision_check(before,f,q,[365,370,570,527])
        require(stable['passed'] and stable['median_error_mm']<2 and stable['p90_error_mm']<4
                and cross['passed'] and cross['median_error_mm']<3 and cross['centered_p90_mm']<2,
                '退让后瓶身匹配发生变化')
        shifts.append(cross['median_bias_xyz_mm'])
        reports.append(dict(stationary=stable,from_previous=cross))
    require(np.max(np.ptp(shifts,axis=0))<1.,'退让后多帧定位不一致')
    delta=np.median(shifts,axis=0)/1000
    for key in ('bottom_center_m','top_center_m','grip_center_m','grip_centers_m','raised_patch_vertices'):
        geometry[key]=(np.array(geometry[key])+delta).tolist()
    table=geometry['table']
    table['offset']-=float(delta@table['normal'])
    table['edge']['guard_y_m']+=max(0.,float(delta[1]))
    for row,f in zip(reports,frames):
        row['cap']=verify_cap(f,f['joint_deg'],geometry,dims)
        row['label']=label_geometry(f,f['joint_deg'],geometry)
        require(np.linalg.norm(row['label']['offset_mm'])<2 and
                abs(row['label']['offset_mm'][0])<1,'退让后标签与瓶轴不一致')
    bottle.write_json(run/'current_scene.json',dict(geometry=geometry,evidence=reports,shift_m=delta.tolist()))
    return geometry,dims


def audit_outward(source,q,target,c,cancel):
    # Verify that both the pre- and post-registration models clear the
    # same escape segment. No exception carries beyond the first waypoint.
    return dict(phase='outward_pregrasp',**{k:outward_gaps(source[k],q,target,c,cancel)
                for k in ('baseline','geometry')})


def outward_gaps(g,q,target,c,cancel):
    expanded,measured=rejoin.exit_scenes(g,c)
    expanded.opening=measured.opening=LOW
    prev=c['planning_object_margin_m'];initial=None
    for v in bottle.segment(q,target,spacing=.25):
        cancel()
        prev,_=rejoin.exit_check(v,expanded,measured,g,prev,margin_link='link7')
        if initial is None:initial=prev
    require(not expanded.check(target)['problems'] and prev>initial,
            '预抓取位尚未退出原瓶身余量区')
    return dict(start_gap_m=initial,end_gap_m=prev)


def prepare(source,frames,run,c,cancel=lambda:None,timeout=120):
    for frame in frames:
        require(max(abs(np.asarray(source['anchor_deg'])-frame['joint_deg']))<.30,'观察已离开原停点')
    now=frames[-1]
    q=now['joint_deg']
    last=dict(source['reference'],minimum_depth_m=.05)
    image=bottle.guard.vision_check(last,now,q,[360,390,585,527])
    require(image['passed'] and image['median_error_mm']<2 and image['p90_error_mm']<5,
            '相对停机后复核图，瓶身位置有变化')
    minimum=source.get('opening_m',LOW)
    if source.get('outward_done'):
        g,dims=register_withdrawal(source,frames,run)
    else:
        g,dims=local_scene(run,frames,source['prior'],source['evidence'],c,minimum,
                           recent=source['reference'])
    source.update(geometry=g,high_table_verified=True,cap_dims=dims)
    print('项目近景复核，瓶径 %.3f mm，相对桌面倾角 %.2f°'%(2000*g['radius_m'],
                                                    g['relative_tilt_deg']),flush=True)
    exit_plan=None
    target=q
    if not source.get('outward_done'):
        exit_plan=rejoin.plan_exit(q,source,c,cancel,high_table=True)
        target=np.asarray(exit_plan['target_deg'])
        print('项目退让规划通过',exit_plan,flush=True)
    guard=Check(g,c,[g])
    guard.outward_pregrasp=bool(source.get('outward_done'))
    original=Check(source['prior'],c,[source['prior'],g])
    source['original']=original
    audits=[] if exit_plan is None else [
        original.segment('withdraw',q,target,cancel=cancel,empty_opening=minimum)]
    def audit(route,qlift,check):
        # Reject one bad candidate inside the planner, not the whole run.
        previous=target
        evaluated=[]
        if source.get('outward_done'):
            evaluated.append(audit_outward(source,q,route['waypoints'][0]['joint_deg'],c,check))
        for wp in route['waypoints']:
            for width in (minimum,c['actual_max_opening_m']):
                evaluated.append(guard.segment(wp['name'],previous,wp['joint_deg'],
                                               cancel=check,empty_opening=width))
            previous=np.asarray(wp['joint_deg'])
        lift,loaded=guard.loaded(previous,check)
        require(np.allclose(lift['lift_deg'],qlift,atol=.001),'提起解与复核不一致')
        audits.extend(evaluated+loaded)
    plan=bottle.plan_pick(target,g,c,cancel=cancel,timeout_s=timeout,reference=now,
                          route_validator=audit)
    route=plan['approach_route']['waypoints']
    require([r['name'] for r in route]==['pregrasp','grasp'],'项目规划包含未核对的动作')
    check_observation_finish(plan,fixed_transfer_route(plan['lift_deg'],c))
    source['guard']=guard
    bottle.write_json(run/'geometry.json',g)
    bottle.write_json(run/'plan.json',plan)
    bottle.write_json(run/'high_table_audit.json',dict(source=str(source['source']),image=image,
        exit=exit_plan,checks=audits,target='hold_at_observation_1'))
    print('项目接近、双指和持瓶返回规划通过',audits[-1],flush=True)
    return exit_plan,plan
