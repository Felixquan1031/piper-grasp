from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from .board import BoardSpec, detect_charuco, draw_board, draw_detection
from .calibration import calibrate_session, validate_session
from .hardware import HardwareUnavailable, OrbbecCamera, PiperRobot
from .picker import depth_pixel_to_camera, execute_pick_place, point_camera_to_base


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def board_spec(config: dict) -> BoardSpec:
    return BoardSpec(**config["board"])


def cmd_diagnose(args) -> int:
    print(f"Python: {sys.version.split()[0]} | OS: {platform.platform()}")
    for command in (["lsusb"], ["ip", "-details", "link", "show", args.can]):
        try:
            result = subprocess.run(command, text=True, capture_output=True, timeout=4)
            print(f"\n$ {' '.join(command)}\n{result.stdout or result.stderr}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"无法执行 {' '.join(command)}: {exc}")
    print("\nPython modules:")
    for module in ("cv2", "numpy", "scipy", "yaml", "can", "piper_sdk", "pyorbbecsdk"):
        try:
            imported = __import__(module)
            print(f"  [OK] {module} {getattr(imported, '__version__', '')}")
        except Exception as exc:
            print(f"  [--] {module}: {exc}")
    try:
        robot = PiperRobot(can_interface=args.can, feedback_samples=3)
        pose = robot.read_pose()
        print("\n[OK] PiPER feedback:", np.round(pose["pose_xyz_deg"], 4).tolist())
        print(f"     stability: {pose['position_spread_mm']:.3f} mm, "
              f"{pose['angle_spread_deg']:.3f} deg")
    except Exception as exc:
        print(f"\n[--] PiPER SDK check: {exc}")
    try:
        with OrbbecCamera(timeout_ms=1000) as camera:
            frame = camera.read()
            print(f"[OK] Orbbec {camera.device_info}: color={frame.color_bgr.shape}, "
                  f"depth={None if frame.depth_m is None else frame.depth_m.shape}")
            print(f"     distortion policy: {camera.distortion_policy}")
    except Exception as exc:
        print(f"[--] Orbbec SDK check: {exc}")
        if "uvc_open" in str(exc) or "busy" in str(exc).lower():
            print("     相机可能被 OrbbecViewer/ROS 2 独占；关闭占用进程后再用 SDK 直连。")
    return 0


def cmd_board(args) -> int:
    config = load_config(args.config)
    size = draw_board(board_spec(config), args.output, args.dpi)
    spec = board_spec(config)
    print(f"已生成 {args.output} ({size[0]}x{size[1]} px @ {args.dpi} DPI)")
    print(f"物理黑白区域: {spec.squares_x * spec.square_length_m * 1000:.1f} x "
          f"{spec.squares_y * spec.square_length_m * 1000:.1f} mm；打印必须选择 100%/实际大小。")
    return 0


def cmd_check_board(args) -> int:
    config = load_config(args.config)
    spec = board_spec(config)
    best = None
    best_frame = None
    with OrbbecCamera(timeout_ms=config["camera"]["frame_timeout_ms"]) as camera:
        for _ in range(args.frames):
            frame = camera.read()
            detection = detect_charuco(
                frame.color_bgr, spec, frame.camera_matrix, frame.distortion
            )
            if detection is not None and (
                best is None or detection["corner_count"] > best["corner_count"]
            ):
                best, best_frame = detection, frame
        print(f"distortion policy: {camera.distortion_policy}")
    if best is None:
        raise ValueError("未检测到满足最小角点数的 ChArUco 板")
    maximum = (spec.squares_x - 1) * (spec.squares_y - 1)
    print(f"角点: {best['corner_count']} / {maximum}")
    print(f"重投影误差: {best['reprojection_rms_px']:.3f} px")
    print(f"板距离: {best['T_camera_target'][2, 3]:.3f} m")
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save), draw_detection(best_frame.color_bgr, best))
        print(f"检测叠加图: {args.save}")
    return 0


def cmd_capture(args) -> int:
    config = load_config(args.config)
    spec = board_spec(config)
    session = args.session
    images = session / "images"
    images.mkdir(parents=True, exist_ok=True)
    robot_cfg = config["robot"]
    robot = PiperRobot(
        can_interface=robot_cfg["can_interface"],
        dh_is_offset=robot_cfg["dh_is_offset"],
        feedback_samples=robot_cfg["feedback_samples"],
        feedback_interval_s=robot_cfg["feedback_interval_s"],
    )
    samples_file = session / "samples.jsonl"
    count = sum(1 for line in samples_file.open() if line.strip()) if samples_file.exists() else 0
    with OrbbecCamera(timeout_ms=config["camera"]["frame_timeout_ms"]) as camera:
        metadata = {
            "schema_version": 1,
            "created_at_unix_s": time.time(),
            "camera_matrix": camera.camera_matrix.tolist(),
            "distortion": camera.distortion.tolist(),
            "factory_distortion": camera.factory_distortion.tolist(),
            "distortion_policy": camera.distortion_policy,
            "board": config["board"],
            "calibration": config["calibration"],
            "robot": config["robot"],
        }
        meta_path = session / "session.yaml"
        if not meta_path.exists():
            meta_path.write_text(yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True))
        # Catch a stale socket before presenting an apparently usable window.
        robot.read_pose()
        print("空格=保存当前静止姿态；Q/ESC=结束。固定板不能移动；建议 20–25 个姿态，绕不同轴充分旋转。")
        while True:
            frame = camera.read()
            detection = detect_charuco(
                frame.color_bgr, spec, frame.camera_matrix, frame.distortion
            )
            shown = draw_detection(frame.color_bgr, detection)
            status = "NO BOARD" if detection is None else (
                f"corners={detection['corner_count']} reproj={detection['reprojection_rms_px']:.2f}px"
            )
            cv2.putText(shown, f"saved={count} {status}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Eye-in-Hand capture", shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key == 32:
                if detection is None:
                    print("拒绝保存：ChArUco 角点不足")
                    continue
                max_reprojection = config["calibration"]["max_reprojection_error_px"]
                if detection["reprojection_rms_px"] > max_reprojection:
                    print(f"拒绝保存：重投影误差 {detection['reprojection_rms_px']:.2f} px "
                          f"> {max_reprojection:.2f} px")
                    continue
                pose = robot.read_pose()
                if pose["position_spread_mm"] > 0.5 or pose["angle_spread_deg"] > 0.3:
                    print("拒绝保存：机械臂尚未静止")
                    continue
                count += 1
                name = f"images/{count:04d}.png"
                cv2.imwrite(str(session / name), frame.color_bgr)
                row = {
                    "index": count,
                    "image": name,
                    "capture_timestamp_s": frame.timestamp_s,
                    "robot_feedback_timestamp_s": pose["feedback_timestamp_s"],
                    "joint_feedback_timestamp_s": pose["joint_feedback_timestamp_s"],
                    "feedback_timestamp_span_s": pose["feedback_timestamp_span_s"],
                    "feedback_age_s": pose["feedback_age_s"],
                    "pose_xyz_deg": pose["pose_xyz_deg"].tolist(),
                    "T_base_gripper": pose["T_base_gripper"].tolist(),
                    "joint_deg": pose["joint_deg"].tolist(),
                    "fk_pose_xyz_deg": pose["fk_pose_xyz_deg"].tolist(),
                    "T_base_gripper_fk": pose["T_base_gripper_fk"].tolist(),
                    "capture_reprojection_rms_px": detection["reprojection_rms_px"],
                    "corner_count": detection["corner_count"],
                }
                with samples_file.open("a") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"保存样本 {count}: {name}")
    cv2.destroyAllWindows()
    return 0


def cmd_calibrate(args) -> int:
    report = calibrate_session(args.session, args.output)
    best = report["methods"][0]
    print(f"完成：{report['sample_count']} 个样本，算法 {report['selected_method']}")
    print(f"平均重投影误差: {report['mean_reprojection_rms_px']:.3f} px")
    if report["intrinsic_calibration"] is not None:
        intrinsic = report["intrinsic_calibration"]
        print(f"彩色内参重估: {intrinsic['image_count']} 张, "
              f"RMS {intrinsic['rms_px']:.3f} px")
    print("固定板在基座中的一致性: "
          f"{best['board_in_base_translation_rms_mm']:.3f} mm RMS, "
          f"{best['board_in_base_rotation_rms_deg']:.3f} deg RMS")
    rigid = report["quality"]["rigid_motion_consistency"]
    print("机器人/视觉刚体旋转不变量: "
          f"{rigid['rotation_angle_difference_rms_deg']:.3f} deg RMS, "
          f"{rigid['rotation_angle_difference_median_deg']:.3f} deg median")
    if not report["accepted"]:
        print("质量门槛: FAIL（结果已标记 accepted: false，禁止用于抓取）")
        for failure in report["quality"]["failures"]:
            print(f"  - {failure['check']}: {failure['value']:.3f} "
                  f"> {failure['limit']:.3f} {failure['unit']}")
        print(f"诊断结果: {args.output}")
        return 2
    print("质量门槛: PASS")
    print(f"结果: {args.output}")
    return 0


def cmd_validate(args) -> int:
    report = validate_session(args.session, args.calibration)
    print(f"独立验证样本: {report['sample_count']}")
    print(f"平均重投影误差: {report['mean_reprojection_rms_px']:.3f} px")
    print("固定板在基座中的一致性: "
          f"{report['board_in_base_translation_rms_mm']:.3f} mm RMS / "
          f"{report['board_in_base_translation_max_mm']:.3f} mm max, "
          f"{report['board_in_base_rotation_rms_deg']:.3f} deg RMS")
    if "reference_translation_rms_mm" in report:
        print("相对原标定基准: "
              f"{report['reference_translation_rms_mm']:.3f} mm RMS, "
              f"{report['reference_rotation_rms_deg']:.3f} deg RMS")
    if "accepted" in report:
        print("独立验证: " + ("PASS" if report["accepted"] else "FAIL"))
        return 0 if report["accepted"] else 2
    return 0


def cmd_pick(args) -> int:
    config = load_config(args.config)
    result = yaml.safe_load(args.calibration.read_text())
    if result.get("accepted") is not True:
        raise ValueError("标定结果未通过质量门槛（accepted != true），拒绝定位或运动")
    if args.execute and result.get("robot_model") is not None:
        raise ValueError("软件运动学修正目前仅用于定位；控制器原始笛卡尔模型不同，拒绝自动抓放")
    T_gripper_camera = np.asarray(result["T_gripper_camera"], dtype=float)
    calibrated_K = np.asarray(result["camera_matrix"], dtype=float)
    calibrated_distortion = np.asarray(result["distortion"], dtype=float)
    robot_cfg = config["robot"]
    robot = PiperRobot(
        can_interface=robot_cfg["can_interface"],
        dh_is_offset=robot_cfg["dh_is_offset"],
        feedback_samples=robot_cfg["feedback_samples"],
        feedback_interval_s=robot_cfg["feedback_interval_s"],
    )
    selected = {"uv": None}

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected["uv"] = (x, y)

    with OrbbecCamera(
        timeout_ms=config["camera"]["frame_timeout_ms"], align_depth=True
    ) as camera:
        cv2.namedWindow("Click object")
        cv2.setMouseCallback("Click object", on_mouse)
        frame = None
        print("左键点击目标；Q/ESC 退出。默认只计算，不运动。")
        while selected["uv"] is None:
            frame = camera.read()
            cv2.imshow("Click object", frame.color_bgr)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                return 0
        u, v = selected["uv"]
        point_camera = depth_pixel_to_camera(
            u, v, frame.depth_m, calibrated_K,
            config["camera"]["depth_median_window_px"],
            calibrated_distortion,
        )
        robot_pose = robot.read_pose()
        if robot_pose["position_spread_mm"] > 0.5 or robot_pose["angle_spread_deg"] > 0.3:
            raise ValueError("点击时机械臂尚未静止，拒绝使用该图像")
        base_gripper = robot_pose["T_base_gripper"]
        if result.get("robot_model") is not None:
            from .joint_model import model_pose
            base_gripper = model_pose(robot_pose["joint_deg"], result["robot_model"])
        point_base = point_camera_to_base(point_camera, base_gripper, T_gripper_camera)
        print("camera 点 (m):", np.round(point_camera, 5).tolist())
        print("base 点 (m):  ", np.round(point_base, 5).tolist())
    cv2.destroyAllWindows()
    if not args.execute:
        if result.get("robot_model") is not None:
            print("仅计算定位结果，未发送运动指令；当前软件修正模型禁用自动抓放。")
        else:
            print("DRY RUN：未发送任何运动指令。真机执行需同时添加 --execute --confirm-risk。")
        return 0
    if not args.confirm_risk:
        raise ValueError("真机执行必须同时提供 --confirm-risk")
    execute_pick_place(robot, point_base, config)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eih-tool", description="PiPER Eye-in-Hand 工具箱")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("diagnose", help="检查 CAN、SDK 和相机")
    p.add_argument("--can", default="can0")
    p.set_defaults(func=cmd_diagnose)
    p = sub.add_parser("board", help="生成 ChArUco 标定板 PNG")
    p.add_argument("--config", type=Path, default=Path("configs/example.yaml"))
    p.add_argument("--output", type=Path, default=Path("assets/charuco_12x9_reference.png"))
    p.add_argument("--dpi", type=int, default=300)
    p.set_defaults(func=cmd_board)
    p = sub.add_parser("check-board", help="真机检查标定板检测质量（不移动机械臂）")
    p.add_argument("--config", type=Path, default=Path("configs/example.yaml"))
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--save", type=Path)
    p.set_defaults(func=cmd_check_board)
    p = sub.add_parser("capture", help="同步采集相机图像与机械臂位姿")
    p.add_argument("--config", type=Path, default=Path("configs/example.yaml"))
    p.add_argument("--session", type=Path, required=True)
    p.set_defaults(func=cmd_capture)
    p = sub.add_parser("calibrate", help="计算并评估 Eye-in-Hand 变换")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_calibrate)
    p = sub.add_parser("validate", help="用独立采集集验证标定结果")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.set_defaults(func=cmd_validate)
    p = sub.add_parser("pick", help="点击 RGB-D 目标并 dry-run/执行抓放")
    p.add_argument("--config", type=Path, default=Path("configs/example.yaml"))
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--confirm-risk", action="store_true")
    p.set_defaults(func=cmd_pick)
    return parser


def main() -> None:
    try:
        args = build_parser().parse_args()
        raise SystemExit(args.func(args))
    except (HardwareUnavailable, ValueError, OSError, RuntimeError, TimeoutError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
