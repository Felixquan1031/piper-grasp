"""Private one-session workstation planner. No CAN, camera SDK or robot commands."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import time
import traceback
import zipfile

import numpy as np

import go2_offline_compare as replay
import bottle_active_surface as active
from go2_offline_compare import bp, ht, cu, gx, require, write_json
from high_table_gpu import receive, transmit, signature, validate, review_digest, sweep_settings
from go_zero import make_home_scene
from bottle_high_table_geometry import ArmPatchClearanceError, Check, near_table_rows

class ViewPreference(cu.CuroboClient):
    """Order GPU IK results for the calibrated wrist view without dropping poses."""
    observation = None
    ranked_views = ()

    def filter(self, q, g, c, candidates, calibration, cancel, deadline):
        result = super().filter(q, g, c, candidates, calibration, cancel, deadline)

        def priority(row):
            candidate = candidates[row['index']]
            angle = abs(candidate['pitch_deg'] - c['preferred_grasp_pitch_deg'])
            location = candidate.get('grasp_location', {})
            # Same 5 mm bands as the project's grasp_preference. Preserve
            # GraspGenX confidence order within one pitch and height band.
            offset = location.get('distance_from_middle_mm', 0.)
            return round(angle, 3), int(round(offset, 3) // 5)

        rows = sorted(result['candidates'], key=priority)
        if self.observation is not None:
            rows, self.ranked_views = active.rank_views(
                self.observation, g, candidates, rows, bp.guard.camera)
            write_json(self.run/'view_scores.json', self.ranked_views)
        return {**result, 'candidates': rows}

    def plan(self, q, g, c, candidates, calibration, cancel, deadline, *, selection_policy='legacy'):
        # A cuRobo goal set is unordered. Try the best remaining view first,
        # after the original endpoint collision filter. Keep the full set on failure.
        if self.ranked_views and len(candidates)>1:
            preferred = super().plan(q,g,c,candidates[:1],calibration,cancel,deadline,
                                     selection_policy=selection_policy)
            if preferred['success']:
                return preferred
            cancel()
        return super().plan(q,g,c,candidates,calibration,cancel,deadline,
                            selection_policy=selection_policy)


def evaluate_view(q, c, out):
    require(np.max(np.abs(q)) < .30, '不是零位')
    client = cu.CuroboClient(out)
    try:
        gpu = cu.GpuGeometryBackend(client, bp.guard.CAL, c, mesh_collision=True)
        check = bp.plan_configured_observation(q, c, geometry_backend=gpu)
    finally:
        client.close()
    volume = object.__new__(ht.ViewVolume)
    volume.front, volume.nearest = -.39, np.inf
    scene = make_home_scene(c['actual_max_opening_m'], volume)
    path = bp.segment(q, ht.VIEW, spacing=.25)
    for point in path:
        require(not scene.check(point)['problems'], '零位至观察位全开度检查失败')
    return dict(gpu=check, samples=len(path), xmin_y=volume.front, clearance_mm=volume.nearest*1000)

def restore_primary(meta,out):
    # Bind a new near-view request to the exact original RGB-D payload.
    # Only the measured cloud is reconstructed. No old plan or commands.
    from multiclass_grasp import masked_cloud
    nonce=meta['pair']
    require(re.fullmatch('[0-9a-f]{32}',nonce) and meta['near'] is True,'观察凭据格式错误')
    sources=list(out.parents[1].glob('*/'+nonce+'/request.npz'))
    require(len(sources)==1 and (sources[0].parent/'success.json').is_file(),'未找到唯一的观察位记录')
    raw=sources[0].read_bytes()
    require(hashlib.sha256(raw).hexdigest()==meta['resume_sha256'],'观察位数据校验失败')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        old=json.loads(str(z['meta']))
        source={k:z[k] for k in z.files if k!='meta'}
    require(old['near'] is False and old['nonce']==nonce and
            all(old['signature'][k]==meta['signature'][k] for k in (bp.CONFIG.name,'eye_in_hand.yaml')),
            '观察凭据与本次标定不符')
    points,_,_=masked_cloud(source,source['bottle_target_mask'],bp.guard.camera(source['joint_deg']))
    cloud=out/'primary_cloud.npz'
    np.savez_compressed(cloud,points_base_m=points.astype(np.float32))
    return dict(id=nonce,g=old['geometry'],cloud=cloud)


def solve(f, meta, out, prior, deadline):
    near = meta['near']
    c = ht.configuration(bp.load_config(bp.CONFIG), meta['speed'], return_speed=meta['return_speed'],
                         look_lift_speed=meta.get('look_lift_speed'))
    g = meta['geometry']
    rows = meta['rows']
    require(f['joint_deg'].shape == (6,) and np.isfinite(f['joint_deg']).all(), '关节反馈异常')
    require(f['depth'].shape == (530,848) and f['color'].shape == (530,848,3), 'RGB-D 尺寸变化')
    require(np.allclose(f['camera_matrix'], bp.guard.K) and
            np.allclose(f['distortion'].ravel(), bp.guard.D.ravel()), '相机内参变化')
    if near:
        if meta.get('resume_sha256'):
            prior=restore_primary(meta,out)
        require(prior is not None and meta['pair'] == prior['id'], '观察与近景不属于同一轮')
        r = np.array(meta['rotation'])
        old = prior['g']
        require(r.shape == (3,3) and np.allclose(r.T@r, np.eye(3)) and np.linalg.det(r) > .9999
                and np.allclose(r@old['axis'], g['axis']), '瓶身配准与方向不符')
        T = np.eye(4)
        T[:3,:3] = r
        T[:3,3] = np.asarray(g['bottom_center_m']) - r @ old['bottom_center_m']
        fused = f.get('fused_points_base_m')
        if fused is not None:
            require(active.enabled(c) and fused.ndim==2 and fused.shape[1]==3 and len(fused)
                    and np.isfinite(fused).all() and active.inside(fused,g).all(),
                    '融合点云与当前瓶身模型不一致')
        proposals, seconds = replay.rescore_cloud(prior['id'], T, g, c, out, prior['cloud'], fused=fused)
    else:
        require(np.max(abs(f['joint_deg']-ht.LOOK)) < .30, '采图位不符')
        count = int(f['bottle_target_mask'].sum())
        require(count > 0, '未取得目标点云')
        proposals, report = gx.generate_candidates(f, c, out, geometry=g, defer_topk=True)
        seconds = report['total_seconds']
    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('GPU 计算超时')
    attempts = []
    for i in range(5):
        check()
        trial = out / f'trial_{i+1}'
        trial.mkdir()
        client = ViewPreference(trial)
        if not near and active.enabled(c):
            client.observation = f
        try:
            backend = replay.ReplayGeometry(client, bp.guard.CAL, c, mesh_collision=True)
            plan = cu.plan_pick_gpu(f['joint_deg'], g, c, proposals, trial, reference=f, cancel=check,
                     client=client, geometry_backend=backend, timeout_s=max(1., deadline-time.monotonic()))
        finally:
            client.close()
        write_json(trial/'candidate.json', plan)
        choice = plan['grasp_proposal']
        checks, tails = [], {}
        try:
            validate(plan, f, g, rows, c, near, check, checks=checks, export_tails=tails)
        except (ValueError, RuntimeError) as exc:
            attempts.append(dict(proposal=choice, reason=str(exc)))
            write_json(out/'rejected.json', attempts)
            # All near plans begin at the same measured joints, with the
            # same empty gripper. A different grasp cannot clear that pose.
            if (near and isinstance(exc, ArmPatchClearanceError) and exc.phase == 'pregrasp'
                    and np.array_equal(exc.q, f['joint_deg'])):
                raise RuntimeError('近景实测起点受阻，'+str(exc)) from exc
            remaining = [p for p in proposals if p['proposal'] != choice]
            require(len(remaining) < len(proposals), '无法识别被拒绝的候选')
            proposals = remaining
            if not proposals: break
            continue
        check()
        audit = dict(proposal=choice, model_s=seconds, checks=checks, rejected=attempts,
                     tails=tails, review_sha256=review_digest(meta['nonce'],plan,g,rows,near,checks,tails))
        if near:
            audit['cloud_source']='fused' if fused is not None else 'registered_far'
            if fused is not None:audit['fused_points']=len(fused)
        elif client.ranked_views:
            audit['view_selection']=dict(
                reachable=len(client.ranked_views),
                selected=next(row for row in client.ranked_views if row['proposal']==choice),
                planned_eye_m=bp.guard.camera(plan['pregrasp_deg'])[:3,3].tolist())
        write_json(out/'audit.json', audit)
        return plan, audit
    raise RuntimeError('GPU 候选均未通过高桌检查 '+str(attempts[-1]['reason']))

def evaluate_vision(f,meta,out):
    """Run the resident Eye in hand DINO + SAM worker on this request's RGB."""
    from multiclass_client import VisionClient
    image=f['color']
    target=meta['target']
    require(target in ('bottle','bottle_near') and image.dtype==np.uint8 and
            image.shape==(530,848,3),'高桌识别输入不符')
    result=VisionClient().analyze(out/'request.npz',out/'network',target_type=target)
    manifest=json.loads((replay.ROOT/'assets/vision_models/manifest.json').read_text())
    revisions={k:v['revision'] for k,v in manifest['models'].items()}
    require(result['target_type']==target and result['model_revisions']==revisions,
            '视觉服务的模型版本或阶段不符')
    raw=(out/'network/masks.npz').read_bytes()
    result.pop('worker',None)
    result['mask_sha256']=hashlib.sha256(raw).hexdigest()
    return dict(ok=True,id=meta['nonce'],stage='vision',audit=result,
                masks=base64.b64encode(raw).decode('ascii'))


def evaluate_sweep(f,meta):
    """Evaluate fresh Jetson samples without re-planning or substituting poses."""
    phase=meta['phase']
    q,widths,attachment=f['joint_deg'],f['widths'],f['attachment']
    require(phase in ('close','lift','return') and q.shape==(len(widths),6)
            and widths.shape==(len(q),) and len(q)>0 and np.isfinite(q).all()
            and np.isfinite(widths).all() and np.isfinite(attachment).all()
            and attachment.shape==((0,) if phase=='close' else (4,4)), '带瓶采样格式错误')
    g=meta['geometry']
    scene=Check(g,bp.load_config(bp.CONFIG),near_table_rows(g))
    require(meta['settings']==sweep_settings(scene),'工作站与实测场景配置不同')
    return scene.check_samples(phase,list(zip(q,widths)),None if phase=='close' else attachment,
                               lambda:None)


def serve(path, root, idle):
    path = Path(path)
    require(path.parent.stat().st_uid == os.getuid() and path.parent.stat().st_mode & 0o077 == 0,
            '使用私有目录')
    bp.check_calibration()
    seen = set()
    prior = None
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        listener.listen(1)
        listener.settimeout(idle)
        print('ready', path, flush=True)
        try:
            while True:
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    return
                with conn:
                    conn.settimeout(.5)
                    start = time.monotonic()
                    def check():
                        if time.monotonic()-start > 10:
                            raise TimeoutError('接收超时')
                    sha = None
                    try:
                        raw = receive(conn, check)
                        sha = hashlib.sha256(raw).hexdigest()
                        with zipfile.ZipFile(io.BytesIO(raw)) as z:
                            require(sum(item.file_size for item in z.infolist()) < 16*1024**2, '帧过大')
                        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                            meta = json.loads(str(z['meta']))
                            f = {k:z[k] for k in z.files if k != 'meta'}
                        nonce = meta['nonce']
                        require(re.fullmatch('[0-9a-f]{32}', nonce) and nonce not in seen, '重复的请求')
                        seen.add(nonce)
                        require(meta['signature'] == signature(), '配置、标定或项目版本不同')
                        out = root / nonce
                        out.mkdir()
                        (out/'request.npz').write_bytes(raw)
                        if meta.get('stage') == 'view':
                            p = evaluate_view(f['joint_deg'], bp.load_config(bp.CONFIG), out)
                            reply = dict(ok=True, id=nonce, stage='view', audit=p)
                        elif meta.get('stage') == 'vision':
                            reply=evaluate_vision(f,meta,out)
                        elif meta.get('stage') == 'sweep':
                            reply = dict(ok=True,id=nonce,stage='sweep',audit=evaluate_sweep(f,meta))
                        else:
                            current, prior = prior, None
                            plan, audit = solve(f, meta, out, current, start+118)
                            if not meta['near']:
                                prior = dict(id=nonce, g=meta['geometry'],
                                             cloud=out/'graspgenx/object_cloud.npz')
                            reply = dict(ok=True, id=nonce, near=meta['near'], plan=plan, audit=audit)
                        write_json(out/'success.json', reply['audit'])
                        print(nonce, 'OK', round(time.monotonic()-start,2),flush=True)
                    except Exception as exc:
                        traceback.print_exc()
                        reply = dict(ok=False, error=str(exc)[:600])
                    try:
                        conn.settimeout(5.)
                        transmit(conn, json.dumps(dict(reply,sha256=sha), ensure_ascii=False,
                                                   allow_nan=False).encode())
                    except (OSError, ValueError, RuntimeError):
                        traceback.print_exc()
        finally:
            path.unlink(missing_ok=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('socket', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--idle', type=int, default=600)
    args = parser.parse_args()
    os.umask(0o077)
    args.root.mkdir(exist_ok=False, parents=True)
    serve(args.socket, args.root.resolve(), args.idle)

