"""Display aligned RGB-D and a fixed measurement ROI. Never connects to CAN."""
from pathlib import Path
import argparse
import json
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eye_in_hand_toolkit.hardware import OrbbecCamera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roi", type=int, nargs=4, default=[360, 300, 395, 380])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    title = "RGB-D distance | fixed ROI | Q to close | no robot control"
    x0, y0, x1, y1 = args.roi
    last_save = 0
    last_rgbd_save = 0
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 1272, 398)
    try:
        with OrbbecCamera(align_depth=True) as camera:
            while True:
                if (args.output / "STOP_RGBD").exists():
                    break
                frame = camera.read()
                if frame.depth_m is None:
                    raise RuntimeError("Aligned depth stream is missing")
                depth = frame.depth_m
                if time.monotonic()-last_rgbd_save > .2:
                    np.savez(args.output / 'latest_rgbd.tmp.npz',
                             color=frame.color_bgr, depth=depth,
                             timestamp_s=np.array(frame.timestamp_s),
                             camera_matrix=frame.camera_matrix,
                             distortion=frame.distortion)
                    (args.output / 'latest_rgbd.tmp.npz').replace(args.output / 'latest_rgbd.npz')
                    last_rgbd_save = time.monotonic()
                if not (0 <= x0 < x1 <= depth.shape[1] and 0 <= y0 < y1 <= depth.shape[0]):
                    raise ValueError("ROI outside the image")
                roi = depth[y0:y1, x0:x1]
                valid = np.isfinite(roi) & (roi > 0)
                z = float(np.median(roi[valid])) if valid.any() else None
                label = f"ROI depth Z: {z*100:.1f} cm" if z is not None else "ROI depth INVALID"
                color = frame.color_bgr.copy()
                cv2.rectangle(color, (x0, y0), (x1, y1), (0, 255, 255), 2)
                cv2.rectangle(color, (0, 0), (848, 84), (25, 25, 25), -1)
                cv2.putText(color, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 255, 255), 2)
                cv2.putText(color, f"Valid {valid.mean()*100:.0f}% | fixed ROI, no tracking | Q close", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 1)
                viz = cv2.applyColorMap(np.uint8(np.clip((depth-.1)/.7, 0, 1)*255), cv2.COLORMAP_TURBO)
                viz[~np.isfinite(depth) | (depth <= 0)] = 0
                cv2.putText(viz, "Depth color scale: 10-80 cm | black: invalid", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                combined = np.hstack([color, viz])
                cv2.imshow(title, combined)
                if cv2.waitKey(1) & 0xff in (27, ord('q'), ord('Q')):
                    break
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if time.monotonic()-last_save > 2:
                    cv2.imwrite(str(args.output / "live.tmp.png"), combined)
                    (args.output / "live.tmp.png").replace(args.output / "live.png")
                    info = {"time": time.time(), "depth_z_m": z, "valid_fraction": float(valid.mean()), "roi_xyxy": args.roi, "robot_control": False, "fixed_roi_not_object_tracking": True,
                            "camera_matrix": frame.camera_matrix.tolist(), "distortion": frame.distortion.tolist(),
                            "distortion_policy": camera.distortion_policy, "device": camera.device_info}
                    (args.output / "live.tmp.json").write_text(json.dumps(info, indent=2))
                    (args.output / "live.tmp.json").replace(args.output / "live.json")
                    last_save = time.monotonic()
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
