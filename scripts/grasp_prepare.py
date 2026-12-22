"""Move a visible, empty-gripper setup into the validated observation region.

Separate from grasping: no contact is allowed; the entire corridor is checked
with a conservative open-gripper envelope and at least 20 mm clearance.
"""
from piper_gripper.channel import telemetry
from piper_gripper.can import prepare
import time
import uuid
import json
from pathlib import Path
import numpy as np
import cv2
from grasp_engine import Engine, check_profile
from grasp_ipc import ROOT, write_json
from plan_bottle_approach import Scene
from observe_can_servo import observe, track
import guarded_can_approach as guard
from eye_in_hand_toolkit.jog_control import read_state, check_state, check_targets


TARGET = np.array([1.85, 52., -31.2, .2, -22.8, -3.228])


def corridor_check(q, start, target=TARGET):
    q, start = np.asarray(q), np.asarray(start)
    check_targets(np.rint(q * 1000).astype(int).tolist())
    delta = target - start
    t = np.clip(np.dot(q-start, delta) / max(np.dot(delta, delta), 1e-12), 0, 1)
    if np.max(np.abs(q - (start + t * delta))) > .6:
        raise RuntimeError('准备阶段反馈离开已检查的关节路径')


def make_scene(geometry):
    axis = np.array(geometry['axis'])
    center = np.array(geometry['top_center_m']) - .072 * axis
    return Scene(guard.CAL, [*center[:2], geometry['radius_m'] + .004], opening=.079,
                 can_center_z=center[2], can_axis=axis, gripper_offset_m=geometry['gripper_offset_m'])


def check_path(path, geometry):
    scene = make_scene(geometry)
    rows = []
    for q in path:
        check = scene.check(q)
        if check['problems'] or min(check['camera_can_clearance_m'], check['closest_arm_can_m']) < .020:
            raise RuntimeError('观察位准备路径未满足 20 mm 净空：' + str(check))
        t = guard.camera(q)
        pc = (np.array(geometry['top_center_m']) - t[:3, 3]) @ t[:3, :3]
        uv = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), guard.K, guard.D)[0].ravel()
        if pc[2] < .08 or not 100 < uv[0] < 748 or not 50 < uv[1] < 420:
            raise RuntimeError('准备路径可能使罐盖离开可跟踪区域')
        rows.append(check)
    return rows


class Preparation(Engine):
    def check_pose(self, q):
        corridor_check(q, self.start)

    def tracked_observation(self, after, measured, geometry, before):
        previous_good = None
        for attempt in range(4):
            self.cancel_check()
            check = guard.vision_check(before, after, measured, geometry['reference_roi'])
            if check['median_error_mm'] > 2.5 or check['p90_error_mm'] > 8:
                raise RuntimeError('观察位准备的局部运动预测未通过：' + str(check))
            try:
                # This non-contact phase has >=20 mm clearance plus an 8 mm
                # inflated target. Its distant RGB-D noise budget is 2/4 mm;
                # the original 1/2.5 mm near-grasp criteria remain unchanged.
                updated = track(after, measured, geometry, limits_mm=(2., 4.))
                if attempt == 0:
                    return after, measured, updated, check
                if previous_good is not None and np.linalg.norm(np.array(updated['top_center_m']) - previous_good) < .001:
                    self.event('preparing', '原地连续两组深度跟踪通过，继续当前准备路径')
                    return after, measured, updated, check
                previous_good = np.array(updated['top_center_m'])
            except RuntimeError as error:
                if str(error) not in ('Tracked object features are not rigidly consistent',
                                      'Fewer than 12 can features with usable depth',
                                      'Insufficient visual features'):
                    raise
                previous_good = None
                np.savez_compressed(self.run / f'depth_retry_{time.time_ns()}.npz', **after)
                self.event('checking_depth', '当前深度跟踪不稳定，原地等待新图像核验；不发送运动', reason=str(error))
            if attempt < 3:
                after, measured = self.capture()
        raise RuntimeError('原地复测未取得连续两组可靠跟踪，停止准备')

    def prepare(self, cap, reference_dir=None):
        self.run = ROOT / 'results/desktop_grasp' / ('prepare_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
        self.run.mkdir(parents=True)
        with self.connection():
            try:
                s = read_state(self.robot)
                check_state(s); check_targets(s['joints_mdeg'])
                self.start = np.array(s['joints_mdeg']) / 1000
                # Permit a validated, collision-checked corridor from the
                # controller's documented zero pose to the observation pose.
                # The old 45° gate rejected the normal zero-start workflow.
                if np.max(abs(TARGET - self.start)) > 70:
                    raise RuntimeError('当前位置离观察区过远，需要另行规划')
                self.state()
                from piper_gripper.resume import require_enabled
                gripper = require_enabled(telemetry(self),'夹爪未使能，无法安全准备观察位')
                self.event('preparing', '重新测量目标并检查返回观察位的非接触路径')
                before, q = self.capture()
                if reference_dir:
                    source = Path(reference_dir).resolve()
                    if not source.is_relative_to(ROOT / 'results/desktop_grasp'):
                        raise RuntimeError('准备阶段仅接受本程序保存的图像和几何记录')
                    known = json.loads((source / 'initial.json').read_text())
                    # A continuously verified rigid-shape track is current at
                    # its last observation, while original shape time remains
                    # separately recorded for provenance.
                    age = time.time() - known['timestamp_s']
                    if not 0 <= age < 600:
                        raise RuntimeError('原始形状观测已过期，需要重新测量')
                    known['tracking_anchor_npz'] = str(source / 'initial.npz')
                    known['tracking_anchor_geometry'] = str(source / 'initial.json')
                    with np.load(source / 'initial.npz') as z:
                        reference = {k:z[k].copy() for k in z.files}
                    before, q, geometry, _ = self.tracked_observation(before, q, known, reference)
                else:
                    geometry = observe(before, q, self.seed(before, q, cap))
                geometry['lock_axis'] = True
                check_profile(TARGET, geometry)
                root_top = np.array(geometry['top_center_m'])
                path = np.linspace(q, TARGET, 1 + int(np.ceil(np.max(abs(TARGET-q)) / .15)))
                checks = check_path(path, geometry)
                geometry = self.anchor('initial', before, geometry)
                write_json(self.run / 'plan.json', {'initial_deg': q.tolist(), 'target_deg': TARGET.tolist(),
                           'path_count': len(path), 'minimum_arm_clearance_mm': min(x['closest_arm_can_m'] for x in checks)*1000,
                           'minimum_camera_clearance_mm': min(x['camera_can_clearance_m'] for x in checks)*1000})
                prepare(self, gripper, read_state)
                self.event('preparing', '空夹爪已恢复观察开口，以 1% 速度返回观察区')
                # Reacquire after opening adjustment; nothing should have moved.
                fresh, qf = self.capture()
                check = guard.vision_check(before, fresh, qf, geometry['reference_roi'])
                if check['median_error_mm'] > 2.5 or check['p90_error_mm'] > 8:
                    raise RuntimeError('开始准备运动前物体发生变化')
                before = fresh
                for index in range(1, len(path), 8):
                    segment = path[index-1:min(index+8, len(path))]
                    # Recheck the next short path using the latest local target.
                    check_path(segment, geometry)
                    self.move(segment, open_required=True)
                    self.wait(1.5)
                    after, measured = self.capture()
                    check = guard.vision_check(before, after, measured, geometry['reference_roi'])
                    if check['median_error_mm'] > 2.5 or check['p90_error_mm'] > 8:
                        raise RuntimeError('返回观察区的局部视觉检查未通过：' + str(check))
                    # Keep the already measured rigid shape during this
                    # non-contact stage; require the existing strict RGB-D
                    # correspondence checks instead of refitting a shiny lid.
                    after, measured, geometry, check = self.tracked_observation(after, measured, geometry, before)
                    geometry['lock_axis'] = True
                    if np.linalg.norm(np.array(geometry['top_center_m']) - root_top) > .008:
                        raise RuntimeError('观察区准备阶段的目标累计位置修正超过 8 mm')
                    geometry = self.anchor(f'step_{index:03d}', after, geometry)
                    self.event('preparing', '返回观察位的小步已验证', remaining_deg=float(max(abs(TARGET-measured))), vision=check)
                    before = after
                final = self.state(open_required=True)
                check_profile(np.array(final['joints_mdeg']) / 1000, geometry)
                result = {'status': 'observation_pose_ready', 'state': final, 'gripper': telemetry(self),
                          'geometry': geometry, 'run': str(self.run)}
                write_json(self.run / 'result.json', result)
                self.event('ready', '观察位准备完成，可重新识别后抓取', result=result)
                return result
            except Exception as e:
                self.hold_after_stop()
                write_json(self.run / 'STOP.json', {'time': time.time(), 'reason': str(e)})
                self.event('stopped', str(e), run=str(self.run))
                raise
