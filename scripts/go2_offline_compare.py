"""File-only PiPER replay. Uses in-process geometry and local inference workers.
No controller, camera, CAN, network robot client or motion entry point is used.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ('examples/piper_samples', 'scripts', 'src')]
import bottle_pick as bp
import bottle_high_table_start as ht
import curobo_bridge as cu
import graspgenx_bridge as gx
from grasp_ipc import write_json
import high_table_gpu
from bottle_high_table_geometry import require, read_frame

SOURCE = ROOT / 'results/user_samples'
# Actual historical frame pairs. Never chain different hypothetical robot states.
PAIRS = {'200148': '195511', '202424': '201211'}
FAR = ('195511', '201211', '203542')
CASES = (*FAR, *PAIRS)


def read(path):
    return json.loads(path.read_text())


def source(tag):
    return SOURCE / f'20261213_{tag}_bottle'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs(tag):
    near = tag in PAIRS
    src = source(tag)
    scene = src if near else src / 'primary'
    frame = (src / 'secondary' if near else src) / 'observed.npz'
    f = read_frame(frame)
    g = read(scene / 'geometry.json')
    ref = read(scene / 'plan.json')
    require(np.allclose(f['joint_deg'], ref['initial_deg'], atol=1e-5, rtol=0), '拍摄关节不匹配')
    if near:
        rows = [g]  # Both planning paths rebuild the verified planes from g.
    else:
        rows = read(src / 'measured.json')['frames']
        bottles = [x for x in read(src / 'network/network.json')['objects'] if x['category'] == 'bottle']
        require(len(bottles) == 1, '必须只有一瓶')
        mask = read_frame(src / 'network/masks.npz')[bottles[0]['mask_key']]
        f['bottle_target_mask'] = mask
        f['can_mask'] = cv2.erode(mask.astype('uint8') * 255, np.ones((5, 5), np.uint8))
        f['minimum_depth_m'] = .05
    meta = dict(tag=tag, stage='near' if near else 'far', motion_commanded=False,
                frame=str(frame.relative_to(ROOT)), frame_sha256=digest(frame),
                geometry_sha256=digest(scene / 'geometry.json'),
                config_sha256=digest(bp.CONFIG), calibration_sha256=digest(ROOT / 'results/eye_in_hand.yaml'),
                original_seconds=ref['planning_seconds'], target='hold_at_observation_1' if near else 'pregrasp_only')
    c = ht.configuration(bp.load_config(bp.CONFIG), 18, return_speed=28)
    return f, g, c, rows, meta


def native(tag, out):
    f, g, c, rows, meta = inputs(tag)
    out.mkdir(parents=True, exist_ok=False)
    t = time.monotonic()
    try:
        plan, _ = ht.plan_pick(f, g, rows, c, out, lambda: None, 120, near=tag in PAIRS)
        meta.update(status='passed', pitch=plan['grasp_pitch_deg'])
    except (bp.PlanningFailure, RuntimeError) as e:
        meta.update(status='rejected', error=str(e))
        if hasattr(e, 'planning_report'):
            write_json(out / 'failure.json', e.planning_report)
    meta.update(mode='native', seconds=time.monotonic() - t)
    write_json(out / 'summary.json', meta)
    print(tag, meta['status'], round(meta['seconds'], 3), flush=True)
    return meta


def near_mask(f, g):
    """Crop actual measured points only for the partial-cloud diagnostic."""
    cloud, uv = ht.perception.cloud_from_frame(f, bp.guard.camera(f['joint_deg']), stride=1)
    delta = cloud - g['bottom_center_m']
    axis = np.asarray(g['axis'])
    z = delta @ axis
    r = np.linalg.norm(delta - z[:, None] * axis, axis=1)
    inside = (z >= 0) & (z <= g['height_m'] + .004) & (r <= g['radius_m'] + .004)
    pixels = uv[inside].astype(int)
    # Dense near crops have ~75k points. Limit the model's pairwise KNN working set.
    pixels = pixels[(pixels % 3 == 0).all(axis=1)]
    mask = np.zeros(f['depth'].shape, dtype=bool)
    mask[pixels[:, 1], pixels[:, 0]] = True
    return mask


def registration(tag, g, f):
    prev = PAIRS[tag]
    require(read(source(prev) / 'near_claim.json')['run'] == source(tag).name, '近景来源不一致')
    before = read(source(prev) / 'primary/geometry.json')
    after = read(source(tag) / 'secondary/secondary.json')
    require(np.allclose(after['query'], f['joint_deg']), '近景姿态与配准结果不符')
    r = np.array(after['rotation'])
    require(np.allclose(r.T @ r, np.eye(3)) and np.linalg.det(r) > .9999, '旋转矩阵无效')
    require(np.allclose(r @ before['axis'], g['axis']), '配准后瓶轴不符')
    require(np.allclose(after['geometry']['bottom_center_m'], g['bottom_center_m']), '瓶底坐标不符')
    transform = np.eye(4)
    transform[:3, :3] = r
    # Account for the final observed table support and fitted center correction too.
    transform[:3, 3] = np.array(g['bottom_center_m']) - r @ before['bottom_center_m']
    return transform


def transfer_candidates(predictions, transform, c):
    data = read_frame(predictions)
    rows = gx.candidates_from_predictions(transform @ data['grasps_base'], data['scores'],
                                         data['branches'], c, symmetric=True)
    require(len(rows) == read(predictions.with_name('report.json'))['candidate_count'],
            '模型对称配置不匹配')
    return rows


def rescore(tag, f, g, c, out, pred):
    """Re-score real points from the full view using the measured close-up alignment."""
    return rescore_cloud(PAIRS[tag], registration(tag, g, f), g, c, out,
                         pred.with_name('object_cloud.npz'))


def rescore_cloud(source_id, transform, g, c, out, src, *, fused=None):
    from persistent_worker_client import PersistentJsonWorker
    start = time.monotonic()
    if fused is None:
        cloud = read_frame(src)['points_base_m']
        cloud = cloud[::4] @ transform[:3, :3].T + transform[:3, 3]
    else:
        # Jetson already registered and voxelized this cloud in the near base.
        # Neither repeat the transform nor subsample it in raster order.
        cloud = fused
    priors = bp.grasp_candidates(g, bp.guard.CAL, pitches=c['grasp_pitch_candidates_deg'],
                                 align_to_object_axis=c['align_grasp_to_bottle_axis'])
    offset = gx.model_to_flange(np.eye(4), [0., c['tcp_m'][1], 0.])
    models = [p['T_base_flange'] @ np.linalg.inv(offset) for p in priors]
    folder = out / 'graspgenx'
    folder.mkdir()
    dest = folder / 'predictions.npz'
    inp = folder / 'object_cloud.npz'
    np.savez_compressed(inp, points_base_m=cloud.astype(np.float32),
                        prior_grasps_base=np.asarray(models, np.float32))
    worker = PersistentJsonWorker('graspgenx', [str(gx.DEFAULT_LAB / '.venv/bin/python'),
        str(ROOT / 'scripts/graspgenx_worker.py'), '--serve', '--lab', str(gx.DEFAULT_LAB)])
    reply = worker.request(dict(input=str(inp), output=str(dest), planner='graspmoe',
                           num_grasps=200, topk=50, threshold=.7, defer_topk=True), timeout_s=180.)
    require(reply['ok'], reply.get('error', '推理失败'))
    data = read_frame(dest)
    candidates = gx.candidates_from_predictions(data['grasps_base'], data['scores'],
                                                data['branches'], c, symmetric=True)
    write_json(folder / 'report.json', dict(**reply['result'], candidate_count=len(candidates),
               cloud_source='fused' if fused is not None else 'registered_far',
               from_tag=source_id, transform=transform.tolist(), source_sha256=digest(src)))
    return candidates, time.monotonic() - start


class LocalClient(cu.CuroboClient):
    """For the rescored branch only, apply the original near-stage travel gates before ranking."""
    def filter(self, q, g, c, candidates, calibration, cancel, deadline):
        result = super().filter(q, g, c, candidates, calibration, cancel, deadline)
        write_json(self.run / 'curobo/before_local_filter.json', result)
        local = [r for r in result['candidates'] if r['grasp_reachable'] and r['pregrasp_reachable']
                 and max(abs(q - r['pregrasp_deg'])) < 10 and max(abs(q - r['grasp_deg'])) < 18]
        return {**result, 'candidates': local, 'local_only': True}

class ReplayGeometry(cu.GpuGeometryBackend):
    """Keep the recorded lift direction. Stock GPU IK only translates in base Z."""
    def lift_ik(self, q, g, cancel=lambda: None):
        cancel()
        start = bp.model_pose(q, self.calibration['robot_model'])
        target = start.copy()
        target[:3, 3] += bp.planned_lift_displacement(g, self.config)
        lift = bp.solve_ik(target, q, self.calibration)
        attached = np.linalg.inv(start) @ bp.object_transform(g)
        return dict(backend='offline_project_ik', lift_deg=lift.tolist(),
                    T_flange_object=attached.tolist(),
                    initial_support_clearance_m=float(bp.attached_bottle_table_clearance(q, attached, g)))


def audit(plan, f, g, c, rows, near, checks, *, cancel=lambda:None):
    high_table_gpu.validate(plan,f,g,rows,c,near,cancel,checks=checks)


def gpu(tag, out, mode, pred=None, *, exclude=()):
    f, g, c, rows, meta = inputs(tag)
    out.mkdir(parents=True, exist_ok=False)
    meta.update(mode=mode, status='rejected')
    start = time.monotonic()
    phase = 'inference'
    checks = []
    try:
        if mode == 'rescore' and exclude:
            proposals = [p for p in transfer_candidates(pred, np.eye(4), c)
                         if (p['proposal']['model_index'], p['proposal']['symmetric_roll']) not in exclude]
            meta.update(model_s=0., rejected_earlier=list(exclude))
        elif mode == 'rescore':
            proposals, meta['model_s'] = rescore(tag, f, g, c, out, pred)
        elif mode == 'registered':
            transform = registration(tag, g, f)
            proposals = transfer_candidates(pred, transform, c)
            write_json(out / 'registration.json', dict(from_tag=PAIRS[tag], transform=transform.tolist(),
                       sha256=digest(pred), rescored=False))
            meta['model_s'] = 0.
        else:
            if mode == 'partial':
                f['bottle_target_mask'] = near_mask(f, g)
            proposals, report = gx.generate_candidates(f, c, out, geometry=g, defer_topk=True)
            meta['model_s'] = report['total_seconds']
        meta['proposals'] = len(proposals)
        phase = 'curobo'
        t = time.monotonic()
        client = (LocalClient if mode == 'rescore' else cu.CuroboClient)(out)
        backend = ReplayGeometry(client, bp.guard.CAL, c, mesh_collision=True)
        try:
            plan = cu.plan_pick_gpu(f['joint_deg'], g, c, proposals, out, reference=f,
                                    client=client, geometry_backend=backend, timeout_s=120)
        finally:
            client.close()
            meta['plan_s'] = time.monotonic() - t
        meta.update(pitch=plan['grasp_pitch_deg'], branch=plan['grasp_proposal']['branch'])
        # These are untrusted offline candidates, never controller input.
        write_json(out / 'candidate.json', plan)
        phase = 'high_table_audit'
        t = time.monotonic()
        try:
            audit(plan, f, g, c, rows, tag in PAIRS, checks)
        finally:
            meta['audit_s'] = time.monotonic() - t
        meta['status'] = 'passed'
    except (bp.PlanningFailure, RuntimeError, ValueError, TimeoutError) as exc:
        meta.update(error=str(exc), stopped_at=phase)
        if hasattr(exc, 'planning_report'):
            write_json(out / 'failure.json', exc.planning_report)
    meta['seconds'] = time.monotonic() - start
    sel = out / 'curobo/candidate_selection.json'
    if sel.exists():
        meta.update({k: v for k, v in read(sel).items() if k.endswith('_candidates')})
    write_json(out / 'high_table_audit.json', dict(target=meta['target'], status=meta['status'], checks=checks))
    write_json(out / 'summary.json', meta)
    print(tag, mode, meta['status'], round(meta['seconds'], 2), meta.get('error', ''), flush=True)
    return meta


def retry(tag, case, first):
    """On high-table rejection, try other scored grasps once each. Keep the entire trail."""
    record = first
    excluded = []
    previous = case / 'rescore'
    for n in range(2, 6):
        if record.get('stopped_at') != 'high_table_audit':
            break
        choice = read(previous / 'candidate.json')['grasp_proposal']
        excluded.append((choice['model_index'], choice['symmetric_roll']))
        previous = case / f'rescore_{n}'
        record = gpu(tag, previous, 'rescore', case / 'rescore/graspgenx/predictions.npz',
                     exclude=excluded)
        yield record


def main():
    parser = argparse.ArgumentParser(description='回放本地 Go2 高桌记录，不连接机器人。')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/go2_offline_ab' / time.strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bp.check_calibration()
    records = []
    for tag in CASES:
        records.append(native(tag, out / tag / 'native'))
        if tag in FAR:
            records.append(gpu(tag, out / tag / 'gpu', 'gpu'))
        else:
            records.append(gpu(tag, out / tag / 'partial', 'partial'))
            pred = out / PAIRS[tag] / 'gpu/graspgenx/predictions.npz'
            if pred.is_file():
                records.append(gpu(tag, out / tag / 'registered', 'registered', pred))
                records.append(gpu(tag, out / tag / 'rescore', 'rescore', pred))
                records.extend(retry(tag, out / tag, records[-1]))
            else:
                raise RuntimeError(f'观察位模型没有生成 {pred}')
        write_json(out / 'summary.json', records)
    print(out / 'summary.json')


if __name__ == '__main__':
    main()

