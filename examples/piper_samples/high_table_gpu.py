"""Go2 client for the project's GraspGenX/cuRobo planner.

The per-run Unix socket is forwarded over SSH. The Jetson owns motion,
feedback, measured starts and loaded path sampling. The workstation checks
the nominal sweeps and evaluates the measured samples on the same meshes.
"""
from piper_gripper.channel import telemetry
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import socket
import stat
import struct
import time
from typing import NamedTuple

import numpy as np

import bottle_pick as bp
from piper_gripper import resume as jaw
from bottle_controller import BOTTLE_HOLDING_OPENING_TOLERANCE_MM, StationaryOpening
from bottle_high_table_geometry import Check, approach_widths, VIEW, require, check_observation_finish, near_table_rows
from bottle_resume_release import fixed_placement, fixed_transfer_route
from grasp_ipc import write_json
from high_table_task import boot_id, stage, read_task, stopped_at, PlanRejected

LIMIT = 12 * 1024 * 1024
SAMPLE = Path(__file__).resolve().parent
ROOT = SAMPLE.parents[1]


def signature():
    from plan_bottle_approach import asset_signature
    paths = [bp.CONFIG, ROOT/'results/eye_in_hand.yaml', Path(__file__),
             ROOT/'assets/vision_models/manifest.json',
             ROOT/'scripts/bottle_active_surface.py', ROOT/'scripts/multiclass_client.py',
             ROOT/'scripts/grasp_engine.py', ROOT/'scripts/feedback_confirmation.py', ROOT/'scripts/gemini305g_geometry.py',
             ROOT/'scripts/plan_bottle_approach.py', ROOT/'scripts/curobo_model.py',
             ROOT/'scripts/curobo_geometry.py', ROOT/'scripts/gpu_mesh_collision.py']
    paths.extend(SAMPLE / (x + '.py') for x in (
        'bottle_pick', 'bottle_high_table_start', 'bottle_high_table_geometry',
        'bottle_high_table', 'high_table_distances', 'bottle_controller', 'gbag_motion',
        'bottle_base_state', 'high_table_task', 'bottle_resume_release', 'go_zero', 'common'))
    paths.extend(Path(p) for p, *_ in asset_signature())
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class LinkClosed(RuntimeError):
    pass


def recv_exact(sock, n, check):
    require(0 < n <= LIMIT, 'GPU 数据大小异常')
    buf = bytearray()
    while len(buf) < n:
        check()
        try:
            chunk = sock.recv(min(65536, n-len(buf)))
        except socket.timeout:
            continue
        if not chunk:
            raise LinkClosed('工作站连接已中断')
        buf.extend(chunk)
    return bytes(buf)


def receive(sock, check):
    return recv_exact(sock, struct.unpack('!I', recv_exact(sock, 4, check))[0], check)


def transmit(sock, data):
    require(0 < len(data) <= LIMIT, 'GPU 数据过大')
    sock.sendall(struct.pack('!I', len(data)) + data)


def encode(f, g, rows, c, near, prior, nonce):
    fields = ('joint_deg', 'color', 'depth', 'camera_matrix', 'distortion', 'timestamp_s')
    arr = {k: np.asarray(f[k]) for k in fields}
    meta = dict(nonce=nonce, signature=signature(), geometry=g, near=near, rows=rows,
                speed=c['gpu_approach_speed'], return_speed=c['bottle_transfer']['speed_percent'])
    if c.get('prepare_empty_gripper'):
        meta['look_lift_speed']=c['lift_speed_percent']
    if near:
        require(prior is not None and prior.get('id'), '没有本轮观察记录')
        meta.update(pair=prior['id'], rotation=prior['rotation'])
        if 'fused_points_base_m' in f:
            arr['fused_points_base_m']=np.asarray(f['fused_points_base_m'],np.float32)
        if prior.get('resume_sha256'):
            meta['resume_sha256']=prior['resume_sha256']
    else:
        arr['bottle_target_mask'] = np.asarray(f['bottle_target_mask'], bool)
        arr['can_mask'] = np.asarray(f['can_mask'], np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, meta=np.array(json.dumps(meta, allow_nan=False)), **arr)
    return buf.getvalue()


def request(path, raw, check):
    path = Path(path)
    parent = path.parent.stat()
    require(path.is_absolute() and stat.S_ISSOCK(path.lstat().st_mode)
            and parent.st_uid == os.getuid() and parent.st_mode & 0o077 == 0,
            '需要当前账户的专用 GPU 通道')
    check()
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(3.)
        sock.connect(str(path))
        transmit(sock, raw)
        sock.settimeout(.08)
        response = json.loads(receive(sock, check))
    check()
    require(response.get('sha256') == hashlib.sha256(raw).hexdigest(), '工作站响应与本次观测不符')
    if response.get('ok') is not True:
        raise PlanRejected('工作站规划未通过 ' + str(response.get('error', '')))
    return response


class WorkstationVision:
    """Same bottle detectors, one RGB request per actual capture. Depth stays local."""
    def __init__(self,path):
        self.path=path

    def analyze_bottle(self,frame_path,output,cancel):
        return self._analyze(frame_path,output,cancel,'bottle')

    def analyze_bottle_near(self,frame_path,output,cancel):
        return self._analyze(frame_path,output,cancel,'bottle_near')

    def _analyze(self,frame_path,output,cancel,target):
        cancel()
        started=time.monotonic()
        def check():
            cancel()
            if time.monotonic()-started>180:
                raise TimeoutError('工作站视觉超时')
        meta=dict(stage='vision',nonce=secrets.token_hex(16),target=target,signature=signature())
        with np.load(frame_path,allow_pickle=False) as frame:
            color=frame['color']
        buf=io.BytesIO()
        np.savez(buf,meta=np.array(json.dumps(meta)),color=color)
        reply=request(self.path,buf.getvalue(),check)
        result=reply['audit']
        require(reply['stage']=='vision' and reply['id']==meta['nonce']
                and result['target_type']==target,'工作站识别阶段不符')
        raw=base64.b64decode(reply['masks'],validate=True)
        require(hashlib.sha256(raw).hexdigest()==result['mask_sha256'],'视觉掩膜校验失败')
        with np.load(io.BytesIO(raw),allow_pickle=False) as masks:
            for obj in result['objects']:
                mask=masks[obj['mask_key']]
                require(mask.shape==color.shape[:2] and mask.dtype==bool,'工作站掩膜与图像不符')
        check()
        output.mkdir(exist_ok=True,parents=True)
        (output/'masks.npz').write_bytes(raw)
        result.update(masks_path=str(output/'masks.npz'),origin='workstation',
                      request_id=meta['nonce'],request_s=time.monotonic()-started)
        write_json(output/'network.json',result)
        print('工作站识别 %s，含传输 %.2f 秒'%(target,result['request_s']),flush=True)
        return result


def checked_curve(wp, previous, q, near):
    path = np.asarray(wp['trajectory_deg'], float)
    require(path.ndim == 2 and path.shape[1:] == (6,) and 2 <= len(path) <= 512
            and np.isfinite(path).all() and np.max(abs(path[0]-previous)) < .001
            and np.max(abs(path[-1]-wp['joint_deg'])) < .001, 'cuRobo 轨迹不连续')
    _check_stream_shape(path)
    return path


def _check_stream_shape(path):
    # Curved cuRobo paths are executed as polylines, not a chord.
    require(np.max(np.abs(np.diff(path,axis=0)))<5.,'cuRobo 轨迹采样不连续')


class _Approval(NamedTuple):
    trajectory: np.ndarray
    target: np.ndarray
    start: np.ndarray
    pieces: list


def _scope(scene):
    # Approvals live only on one validated Jetson scene. The native closure
    # adds its contact prediction after the approach, so seal the scene last.
    geometry=json.dumps(scene.g,sort_keys=True,allow_nan=False,separators=(',',':'))
    return (hashlib.sha256(geometry.encode()).digest(),scene.observation_only,scene.outward_pregrasp,
            scene.camera_requirement,scene.c['planning_object_margin_m'],scene.c['actual_max_opening_m'],
            scene.table.front,scene.table.n.tobytes(),scene.table.d.tobytes())


def _approach_checks(scene, phase, path, cancel, approved=None, *, geometry=None, tails=None):
    """Only the first edge depends on the latest encoder position."""
    summaries=[]
    pieces=[]
    widths=approach_widths(scene.g if geometry is None else geometry,scene.c)
    if tails is not None:
        require(len(tails)==len(widths),'工作站未覆盖所有空爪开度')
    for index,width in enumerate(widths):
        cancel()
        cached=approved.pieces[index] if approved is not None else None
        same_start=cached is not None and np.array_equal(approved.start,path[0])
        head=cached[0] if same_start else scene.segment(
            phase,path[0],path[1],cancel=cancel,empty_opening=width,omit_shared_end=len(path)>2)
        tail=None
        if len(path)>2:
            if tails is not None:
                tail=tails[index]
                require(tail['phase']==phase and tail['samples']>0,'工作站路径分段不符')
                # Check the local model at the destination as well as the
                # mutable first edge. The full interior was swept on the host.
                scene.segment(phase,path[-1],path[-1],cancel=cancel,empty_opening=width)
            else:
                tail=cached[1] if cached else scene.segment(
                    phase,path[1],path[-1],via=path[2:-1],cancel=cancel,empty_opening=width)
        pieces.append((head,tail))
        stats=dict(head,opening_m=width)
        if tail is not None:
            stats['samples']+=tail['samples']
            for key,value in tail.items():
                if key.startswith('min_') and value is not None:
                    stats[key]=value if stats.get(key) is None else min(stats[key],value)
        stats['reused_samples']=(stats['samples'] if same_start else
                                 tail['samples'] if (cached or tails is not None) and tail else 0)
        summaries.append(stats)
    return pieces,summaries


def recheck(scene,wp,start,cancel):
    """Consume one bound approval, refreshing the measured start if needed."""
    cancel()
    phase=wp['name']
    approved=getattr(scene,'approved_approaches',{}).pop(phase,None)
    require(approved is not None and scene.approved_scope==_scope(scene),
            '接近场景已改变或该段已执行，请重新规划')
    require(np.array_equal(wp['trajectory_deg'],approved.trajectory)
            and np.array_equal(wp['joint_deg'],approved.target),
            '接近路径与本机复核轨迹不一致')
    path=np.round(approved.trajectory,3)
    start=np.asarray(start,float)
    require(start.shape==(6,) and np.max(abs(path[0]-start))<.30,'实测起点离开 GPU 路径')
    path[0]=start
    if not np.array_equal(approved.start,start):
        _check_stream_shape(path)
    _,checks=_approach_checks(scene,phase,path,cancel,approved)
    return path,checks


def review_digest(nonce, plan, g, rows, near, checks, tails):
    """Bind results to one request on the private SSH link, not a disk cache."""
    # The nominal contact prediction is produced during validation. It is
    # included in checks and is replaced at the real grasp position.
    geometry={k:v for k,v in g.items() if k!='grasp_contact_geometry'}
    payload=[nonce,near,plan,geometry,None if near else rows,checks,tails]
    raw=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def validate(plan, f, g, rows, c, near, check, *, checks=None, for_execution=False,
             export_tails=None, workstation=None, nonce=None):
    """Run a full audit, or consume its bound results only within this live request."""
    require(plan['motion_planner']['backend']=='curobo'
            and plan['grasp_proposal']['generator']=='graspgenx'
            and plan['approach_route']['profile']=='curobo','拒绝非 GPU 方案或额外动作')
    check_observation_finish(plan,fixed_transfer_route(plan['lift_deg'],c))
    q=np.asarray(f['joint_deg'],float)
    require(q.shape==(6,) and np.max(abs(q-plan['initial_deg']))<.001,'起点反馈不一致')
    if workstation is not None:
        require(for_execution and nonce and export_tails is None and
                workstation.get('proposal')==plan['grasp_proposal'] and
                workstation.get('review_sha256')==review_digest(
                    nonce,plan,g,rows,near,workstation['checks'],workstation['tails']),
                '工作站验收与本轮轨迹或场景不一致')
    wps=plan['approach_route']['waypoints']
    require([wp['name'] for wp in wps]==['pregrasp','grasp'],'未知接近路径')
    if near:
        rows=near_table_rows(g)
    scene=Check(g,c,rows)
    scene.observation_only=not near
    previous=q
    if checks is None:
        checks=[]
    approvals={}
    for wp in wps:
        phase=wp['name']
        require(np.max(abs(np.asarray(plan[phase+'_deg'])-wp['joint_deg']))<.001,
                'GPU 目标与轨迹不符')
        path=checked_curve(wp,previous,q,near)
        # The stream uses millidegrees. Never validate a chord in place of
        # a curved path, and never use a far plan to insert the fingers.
        quantized=np.round(path,3)
        require(np.max(abs(quantized[-1]-wp['joint_deg']))<.001,'量化轨迹终点偏离目标')
        quantized[0]=previous
        tails=workstation['tails'][phase] if workstation is not None else None
        pieces,report=_approach_checks(scene,phase,quantized,check,geometry=g,tails=tails)
        if export_tails is not None:
            export_tails[phase]=[tail for _,tail in pieces]
        checks.extend(report)
        if for_execution:
            approvals[phase]=_Approval(path.copy(), np.array(wp['joint_deg']), previous.copy(), pieces)
        previous=path[-1]
        if not near:
            break
    if workstation is not None:
        expected=workstation['checks']
        require(len(expected)==len(checks)+(3 if near else 0) and
                all((a['phase'],a['opening_m'],a['samples'])==(b['phase'],b['opening_m'],b['samples'])
                    for a,b in zip(checks,expected)),'接近路径验收范围不一致')
    if near:
        if workstation is None:
            lift,loaded=scene.loaded(previous,check)
        else:
            # Prediction only. execute_grasp solves again at the measured
            # grasp and finish_aligned checks that route before closing.
            lift=plan['lift_route']
            loaded=expected[-3:]
            require([s['phase'] for s in loaded]==['close','lift','return'] and
                    all(s['samples']>0 for s in loaded) and
                    np.array_equal(lift['start_deg'],previous),'持瓶路径验收范围不一致')
        require(np.allclose(lift['lift_deg'],plan['lift_deg'],atol=.001,rtol=0),'抬升复核不一致')
        checks.extend(loaded)
        plan['lift_route']=lift
    if for_execution:
        scene.approved_scope=_scope(scene)
        scene.approved_approaches=approvals
        plan['placement']=fixed_placement(c)
    return scene,checks


def sweep_settings(scene):
    # All remaining mesh inputs are in the request geometry or signed files.
    return dict(opening=scene.c['actual_max_opening_m'],margin=scene.c['planning_object_margin_m'],
                camera=scene.camera_requirement,patches=scene.c.get('bottle_scene_obstacles',True),
                check_camera=scene.c.get('bottle_camera_clearance_check_enabled',True),
                planes=scene.table.n.tolist(),offsets=scene.table.d.tolist(),edge=scene.table.front,
                reviewed=sorted(scene.reviewed_low),legacy=scene.legacy_lift_index)


def measured_sweep(scene,phase,samples,attachment,cancel):
    """Only transmit geometry and samples. No commands or pose targets come back."""
    cancel()
    start=time.monotonic()
    nonce=secrets.token_hex(16)
    meta=dict(nonce=nonce,stage='sweep',phase=phase,geometry=scene.g,
              settings=sweep_settings(scene),signature=signature())
    q,widths=zip(*samples)
    data=io.BytesIO()
    np.savez(data,meta=np.array(json.dumps(meta,allow_nan=False)),joint_deg=q,widths=widths,
             attachment=[] if attachment is None else attachment)
    def check():
        cancel()
        if time.monotonic()-start>12:
            raise LinkClosed('工作站扫掠计算超时')
    try:
        result=request(scene.c['gpu_high_table_socket'],data.getvalue(),check)
    except (OSError,LinkClosed) as exc:
        # Lost transport only. Never retry a collision rejection or bad receipt.
        cancel()
        scene.measured_sweep=None
        print('工作站连接不可用，改由 Jetson 检查全部采样点',exc,flush=True)
        return None
    report=result['audit']
    require(result['stage']=='sweep' and result['id']==nonce and report['phase']==phase
            and report['samples']==len(samples),'工作站返回的带瓶检查与本轮不符')
    report.update(evaluator='workstation',duration_s=time.monotonic()-start)
    print('工作站检查 %s，%d 个采样点，%.2f 秒'%(phase,len(samples),report['duration_s']),flush=True)
    return report


def plan_pick(f, g, rows, c, folder, cancel, timeout, *, near=False):
    started = time.monotonic()
    nonce = secrets.token_hex(16)
    def check():
        cancel()
        if time.monotonic() - started > timeout:
            raise TimeoutError('GPU 计算或本机复核超时，未采纳轨迹')
    prior = None
    if near:
        receipt = c.get('gpu_resume_receipt') or json.loads((folder/'primary/gpu_receipt.json').read_text())
        reg = json.loads((folder/'secondary/secondary.json').read_text())
        require(np.allclose(reg['query'], f['joint_deg'], atol=.001, rtol=0)
                and np.allclose(reg['geometry']['bottom_center_m'], g['bottom_center_m']),
                '配准帧与近景不一致')
        prior = dict(id=receipt['id'], rotation=reg['rotation'])
        if c.get('gpu_resume_receipt'):
            prior['resume_sha256']=receipt['sha256']
    label='近景配准后重新评分' if near else '本轮 RGB-D 生成抓姿'
    if near and 'fused_points_base_m' in f:label='双视角融合点云重新生成抓姿'
    print(label, '→ 工作站 GraspGenX + cuRobo', flush=True)
    raw = encode(f, g, rows, c, near, prior, nonce)
    sent = time.monotonic()
    result = request(c['gpu_high_table_socket'], raw, check)
    received = time.monotonic()
    require(result['id'] == nonce and result['near'] is near, 'GPU 规划阶段不一致')
    plan = result['plan']
    print('工作站已检查整条路径，Jetson 核对本轮数据和接近段起终点', flush=True)
    scene, checks = validate(plan, f, g, rows, c, near, check, for_execution=True,
                             workstation=result['audit'],nonce=nonce)
    if near:
        scene.measured_sweep=measured_sweep
    check()
    local_s=time.monotonic()-received
    write_json(folder/'geometry.json', g)
    write_json(folder/'plan.json', plan)
    write_json(folder/'high_table_audit.json', dict(checks=checks, target=(
        'hold_at_observation_1' if near else 'pregrasp_only')))
    write_json(folder/'gpu_receipt.json', dict(id=nonce, sha256=result['sha256'], near=near,
        encode_s=sent-started, request_s=received-sent, jetson_check_s=local_s,
        duration_s=time.monotonic()-started, origin='workstation', host_audit=result['audit']))
    print('工作站往返 %.2f 秒，Jetson 核对 %.2f 秒' % (received-sent,local_s),flush=True)
    return plan, scene


def view_assessment(path, q, cancel):
    nonce = secrets.token_hex(16)
    meta = dict(nonce=nonce, signature=signature(), stage='view')
    require(np.asarray(q).shape == (6,) and np.max(abs(np.asarray(q))) < .30,
            '本次固定观察路径需要从零位出发')
    buf = io.BytesIO()
    np.savez_compressed(buf, meta=np.array(json.dumps(meta)), joint_deg=q)
    result = request(path, buf.getvalue(), cancel)
    require(result['stage']=='view' and result['id']==nonce, '观察路径响应错误')
    report = result['audit']
    require(report['clearance_mm'] >= 20. and np.allclose(report['gpu']['start_deg'], q)
            and np.allclose(report['gpu']['target_deg'], VIEW)
            and 'warp' in report['gpu']['collision_backend'], '没有可用的 GPU 观察路径检查')
    return report


from piper_gripper.opening import read_view_grip


def read_closed(arm,reference=None):
    return read_view_grip(arm,reference,closed=True)


def prepare_view_start(arm,c,execute):
    """One supervised near-home prefix, before the normal zero-to-view checks."""
    import bottle_high_table_start as ht
    import go_zero as home
    arm_only=getattr(arm,'arm_only_observation',False)
    require(1<=arm.speed<=bp.zero_view_speed_limit(arm_only) and np.allclose(bp.configured_observation(c),VIEW)
            and getattr(arm,'additional_scene_check',None) is None,'仅适用于 1 号位准备')
    q=np.asarray(bp.fresh_bottle_state(arm)['joints_mdeg'],float)/1000
    require(np.max(abs(q))<=4.,'关节偏离近零准备范围')
    if arm_only:
        start=q
    else:
        require(np.max(abs(q[:2]))<=.05 and abs(q[3])<=.2 and abs(q[4])<=3.5 and abs(q[5])<=1.5,
                '关节偏离现场确认的近零范围')
        start=ht.stationary_start(arm,q)
    zero=np.zeros(6)
    volume=object.__new__(ht.ViewVolume)
    volume.front,volume.nearest=-.39,np.inf
    scene=home.make_home_scene(c['actual_max_opening_m'],volume)
    def clear(point):
        arm.cancel_check()
        require(not scene.check(point)['problems'],'近零准备全开口扫掠未通过')
    # The full-opening scene includes the floor, robot and table edge.
    path=bp.segment(start,zero,spacing=.25)
    for point in path:
        clear(point)
    closed=not c.get('prepare_open_view')
    grip=None if arm_only else read_view_grip(arm,closed=closed)
    opening=None if arm_only else grip['opening_mm']
    audit=dict(start_deg=start.tolist(),target_deg=zero.tolist(),samples=len(path),
               clearance_mm=volume.nearest*1000,speed=arm.speed,arm_only=arm_only)
    if not arm_only:
        audit['opening_mm']=opening
    write_json(arm.run/('arm_start_plan.json' if arm_only else 'closed_start_plan.json'),audit)
    if not execute or np.max(abs(start))<=.05:
        return
    if not arm_only:
        jaw.require_enabled(grip,'近零准备要求夹爪已使能')
    try:
        def live(point):
            clear(point)
            read_view_grip(arm,grip,closed=closed)
        arm.additional_scene_check=clear if arm_only else live
        if not arm_only:ht.stationary_start(arm,start,opening)
        arm.event('closed_home','沿已检查短路径到零位')
        bp.go_bottle_observation(arm,zero,holding=opening)
    finally:
        arm.additional_scene_check=None


# Kept for callers of the original closed-jaw preparation.
prepare_closed_view = prepare_view_start


def observe_from_zero(arm, c, execute):
    """Check the full swept volume independently of the live jaw position."""
    import bottle_high_table_start as ht
    from go_zero import make_home_scene
    arm_only = getattr(arm,'arm_only_observation',False)
    require(arm.speed <= bp.zero_view_speed_limit(arm_only) and np.allclose(bp.configured_observation(c), VIEW),
            '观察路径设置变化')
    q = np.zeros(6)
    measured = (np.asarray(bp.fresh_bottle_state(arm)['joints_mdeg'],float)/1000
                if arm_only else ht.stationary_start(arm,q))
    require(np.max(abs(measured)) <= .05, '实测关节不在标定零位窗口')
    bp.common.check_boundary_feedback(np.rint(measured*1000), tolerance_mdeg=1)
    closed = not c.get('prepare_open_view')
    grip = read_view_grip(arm,closed=True) if not arm_only and closed else None
    started = time.monotonic()

    def check():
        arm.cancel_check()
        if time.monotonic() - started > 30:
            raise TimeoutError('观察路径检查超时')

    report = view_assessment(c['gpu_high_table_socket'], q, check)
    require(report['xmin_y'] == -.39, '桌沿范围不同')
    # Zero cannot see the side workspace. Use the previously surveyed
    # front edge here. ViewVolume will measure it again from the wrist.
    volume = object.__new__(ht.ViewVolume)
    volume.front, volume.nearest = -.39, np.inf
    scene = make_home_scene(c['actual_max_opening_m'], volume)

    def review(point):
        # The feedback and command gates are distinct in the project.
        # Segment vertices and every actual command use strict check_targets.
        bp.common.check_boundary_feedback(np.rint(point*1000))
        require(not scene.check(point)['problems'], '零位至 1 号位全开口扫掠未通过')

    def live(point):
        review(point)
        read_view_grip(arm,grip,closed=closed)

    if not np.array_equal(measured,q):
        for point in np.linspace(measured, q, 5,endpoint=False):
            review(point)
    report.update(measured_start_deg=measured.tolist(), command_start_deg=q.tolist(), arm_only=arm_only)
    path = bp.segment(q, VIEW, spacing=.25)
    for point in path:
        check()
        review(point)
    report.update(onboard_samples=len(path), onboard_clearance_mm=volume.nearest*1000)
    write_json(arm.run/'observe_plan.json', report)
    print('零位至 1 号位检查', report, flush=True)
    if not execute:
        return
    if not arm_only and not closed:
        prepare_empty(arm,c,q,review,at_zero=True)
        grip = ht.empty_window(arm,'view_open')['samples'][-1]
    arm.additional_scene_check = review if arm_only else live
    try:
        # The controller checks the latest sample at dispatch (checked_zero_start).
        if not arm_only:ht.stationary_start(arm,q)
        arm.event('observing', 'GPU 和机载检查已通过，按项目标定路径前往 1 号位')
        bp.go_bottle_observation(arm, VIEW, checked_zero_start=True)
        frame, q = arm.capture()
        actual = q if arm_only else ht.stationary_start(arm, VIEW)
        bp.save_frame(arm.run, 'view1', frame)
        write_json(arm.run/'view_arrival.json', dict(boot_id=boot_id(), actual_deg=actual.tolist(), capture_deg=q.tolist()))
        stage(arm,'view_ready')
        print('到达 1 号位', actual, flush=True)
    finally:
        arm.additional_scene_check = None


def prepare_empty(arm, c, q, verify, *, at_zero=False, required_gap_m=0.):
    """Reuse the project's jaw-only startup in a freshly checked view."""
    from piper_gripper import Open, channel
    where = '零位' if at_zero else '1 号位'
    if required_gap_m:
        from bottle_high_table_start import LOOK
        require(not at_zero and c.get('prepare_empty_gripper') and c.get('gpu_high_table_socket')
                and not c.get('stationary_look_reference') and np.max(abs(q-LOOK)) < .30,
                '按瓶径补张仅限已确认的空爪补拍位')
        where = '补拍位'
    elif at_zero:
        require(c.get('prepare_open_view') and c.get('gpu_high_table_socket')
                and 1<=arm.speed<=5 and np.max(abs(q))<=.05, '观察前张爪仅限已确认空爪的零位')
    else:
        require(c.get('prepare_empty_gripper') and c.get('gpu_high_table_socket')
                and np.max(abs(q-VIEW)) < .30, '空爪启动仅限 1 号位')
    def check_view():
        state=bp.fresh_bottle_state(arm)
        actual=np.asarray(state['joints_mdeg'],float)/1000
        require(not state.get("motion_status", 0) and
                np.max(abs(actual-q))<bp.common.Controller.arrival_tolerance_mdeg/1000,
                '张爪起点已离开已检查位置或尚未停稳')
    previous=getattr(arm, 'additional_scene_check', None)
    arm.additional_scene_check = verify
    try:
        from bottle_high_table import stationary_window
        return channel(arm).publish(Open(c, check_view, where, required_gap_m,
            read_window=lambda read: stationary_window(arm, "empty", read)))
    finally:
        arm.additional_scene_check = previous


def confirm_view_reference(arm,c,path):
    """Optional prior frame for a view/LOOK restart. No external sensor snapshot."""
    import bottle_high_table_start as ht
    origin=path.parent
    if c.get('prepare_empty_gripper'):
        prior=ht.read_frame(origin/'view1.npz')
        arrival=json.loads((origin/'view_arrival.json').read_text())
        boot=arrival.get('boot_id') or json.loads(path.read_text()).get('boot_id')
        require(boot==boot_id() and np.max(abs(prior['joint_deg']-VIEW))<.30 and
                np.max(abs(prior['joint_deg']-arrival['capture_deg']))<.001, '观察位记录与本次启动不符')
        # The normal observation step checks the new sweep once. Only obtain
        # the reference rim here, without replaying the old motion path.
        c['view_edge_reference']=ht.ViewVolume(prior).edge['near_y_m']
    else:
        task=read_task(origin)
        if task is not None:
            allowed=stopped_at(origin,'localize')
        else:
            error=json.loads((origin/'ERROR.json').read_text())['error']
            allowed=error in ('桌面初始支持不足','实测桌面、草地或趴卧姿态超出本次复核范围')
        require(allowed and not (origin/'primary/plan.json').exists() and
                not (origin/'pregrasp_motion.json').exists(), '仅支持补拍位定位停点')
        prior=ht.read_frame(origin/'observed.npz')
        require(np.max(abs(prior['joint_deg']-ht.LOOK))<.30,'起点不在补拍位')
        if c.get('restore_empty_look'):
            hold=json.loads((origin/'stop_hold.json').read_text())
            require(hold['arm_hold_sent'] and hold['gripper_hold_sent'] and
                    not (origin/'look_claim.json').exists() and origin.resolve().parent==arm.run.resolve().parent,
                    '没有可用的观察停点')
        else:
            c['stationary_look_reference']=str(origin)
    require(0 <= time.time()-float(prior['timestamp_s']) < 900, '起点记录超时')
    write_json(arm.run/'view_reference.json',dict(boot_id=boot_id(),view=str(origin)))


def look_goal(q):
    from bottle_high_table_start import LOOK
    q = np.asarray(q,float)
    require(q.shape==(6,) and np.isfinite(q).all() and np.max(abs(q[:5]-LOOK[:5]))<.15
            and abs(q[5]-LOOK[5])<=.5, '腕部不在补拍位原位微调范围')
    goal = q.copy()
    goal[5] = LOOK[5]
    return goal


def check_open_stop(actual,grip):
    jaw.check_open_stop(actual, grip)
    look_goal(actual)


def check_look_frame(frame,c,cancel):
    import bottle_high_table_start as ht
    q = frame['joint_deg']
    goal = look_goal(q)
    if abs(goal[5]-q[5]) < .15:
        return ht.view_plan(frame,c,cancel)
    return ht.view_plan(frame,c,cancel,recovery=goal)


def restore_look(arm,c,source,execute):
    """One empty-jaw correction and at most one wrist correction at LOOK."""
    import bottle_high_table_start as ht
    require(c['restore_empty_look'] and c['gpu_high_table_socket'] and
            not c['prepare_empty_gripper'], '入口不符')
    folder = arm.run/'look_recheck'
    folder.mkdir()
    checks = lambda _,q,g: check_open_stop(q,g)
    frames = ht.ht.capture(arm,{},folder,validate=checks)
    frame = frames[-1]
    q = frame['joint_deg']
    # Use the same 33-frame window for optical flow, raw spans, drift and
    # group medians. A single J6 sample before the window is not a pose.
    centers = np.array([fr['joint_deg'] for fr in frames[:3]])
    flow = bp.stationary_image_check(frames[0]['color'],frames[2]['color'])
    write_json(folder/'window.json',dict(flow=flow,centers=centers.tolist(),
               median=q.tolist(),span_mdeg=frame['joint_span_mdeg'].tolist()))
    require(np.max(np.ptp(centers,axis=0)) < .15 and np.max(abs(centers-q)) < .15
            and flow['median_px'] <= .5 and flow['p90_px'] <= .9, '补拍位三组反馈或画面不稳定')
    verify,goal,audit = check_look_frame(frame,c,arm.cancel_check)
    old = ht.read_frame(source/'observed.npz')
    original = dict(edge=ht.ViewVolume(old).edge)
    require(abs(audit['edge']['near_y_m']-original['edge']['near_y_m'])<.005,'补拍桌沿变化')
    write_json(folder/'sweep.json',dict(initial=original,current=audit))
    print('补拍位原位调整复核',audit,flush=True)
    if not execute:
        return

    def live(actual):
        verify(actual)
        jaw.check_wrist(arm, actual, ht.ht.MIN_OPEN_FEEDBACK_MM,'调整腕部时空爪开度变化')

    speed = arm.speed
    arm.additional_scene_check = StationaryOpening(q,verify)
    try:
        ht.stationary_start(arm,q)
        check_open_stop(q,telemetry(arm))
        with (source/'look_claim.json').open('x') as claim:
            json.dump(dict(run=arm.run.name),claim)
        jaw.legacy_open(arm, c, 84.4)
        samples = ht.empty_window(arm,'look_restored')
        ht.ht.use_settled_opening({},c,samples['samples'])
        if abs(goal[5]-q[5]) >= .15:
            actual = ht.stationary_start(arm,q,samples['opening_mm'])
            arm.additional_scene_check = live
            live(actual)
            arm.speed = min(speed,5)
            bp.go_bottle_observation(arm,goal,holding=samples['opening_mm'])
            ht.stationary_start(arm,goal,samples['opening_mm'])
    finally:
        arm.speed = speed
        arm.additional_scene_check = None

