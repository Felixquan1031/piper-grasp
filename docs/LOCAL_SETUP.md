# 当前电脑部署记录

检查日期：2026-09-11。项目目录：`/home/user/Eye in hand`。

采集窗口的启动、关闭、会话选择和上位机分工见[采集操作说明](采集操作说明.md)。

## 已完成

- 从原始压缩包部署源码、配置、数据和文档；在当前电脑重新创建 `.venv`。
- 已单独创建 Conda `piper_sdk_ui` 环境并安装官方 GUI 依赖。源码：`/home/user/Piper_sdk_ui`；启动：`bash scripts/piper_ui.sh`。主界面启动已验证，关节运动逻辑仍需核对，详见采集操作说明。
- Ubuntu 22.04.5，Python 3.10.12；5 项离线测试通过，`pip check` 通过。
- 依赖版本保存在 `requirements-local.lock.txt`；PiPER SDK 0.6.2，Orbbec Python SDK 2.0.18，OpenCV 4.14.0。
- `can0` 已启动，1 Mbps，ERROR-ACTIVE；能持续读取末端和关节反馈。3 秒被动读取收到 9121 帧，期间接口新增丢帧和错误均为 0。
- 已安装限定 Gemini 305g（USB 2bc5:0842）的 udev 规则：`/etc/udev/rules.d/99-eye-in-hand-gemini305g.rules`。
- Gemini 305g 固件 1.0.70，USB3.2；连续 30 帧均获得 848×530 彩色和对齐深度图。
- 当前静止位姿下，`dh_is_offset: 0` 正运动学与控制器末端位置相差约 0.002 mm；这是接口一致性检查，不代表实际定位精度。
- 标定板检测 26/30 帧成功，最佳 39/88 角点、0.161 px 重投影误差，距离约 0.311 m；板面可见反光。

本机配置：`configs/my_setup.yaml`。TCP 和抓放姿态尚未实测配置。
归档的两个标定结果仍为 `accepted: false`。当前电脑尚未完成新的多姿态标定及独立验证。

## 使用

在终端执行：

```bash
cd '/home/user/Eye in hand'
./scripts/eih.sh diagnose --can can0
```

重启电脑或重新插拔 CAN 后，如果 `can0` 未启动：

```bash
sudo bash '/home/user/Eye in hand/scripts/setup_host.sh'
```

该脚本只设置相机访问权限和 CAN 接口，不使能或移动机械臂。

板检测：

```bash
./scripts/eih.sh check-board --config configs/my_setup.yaml --frames 20 --save results/board_current.png
```

确认底座、相机和标定板固定后，采集新的独立会话：

```bash
./scripts/eih.sh capture --config configs/my_setup.yaml --session data/calib_20260911
```

采集程序只读反馈。通过已验证的控制方式调整机械臂姿态，完全静止后按空格保存，Q/Esc 结束。
建议 20–25 个具有多轴旋转的有效姿态。采集期间保持标定板固定，不要重新激活或重置 CAN。

```bash
./scripts/eih.sh calibrate --session data/calib_20260911 --output results/eye_in_hand_20260911.yaml
```

仅在结果通过后另外采集独立验证集；旧数据不作为本次安装的有效外参。

## 诊断文件

- `results/host_20260911/diagnose.txt`：设备及依赖检查。
- `results/host_20260911/preflight.json`：连续反馈、正运动学、RGB-D 和板检测指标。
- `results/host_20260911/board_preflight.png`：当前标定板检测图。
- `results/host_20260911/color.png`：原始彩色图。
- `results/host_20260911/aligned_depth_m.npy`：以米为单位的对齐深度。
- `results/host_20260911/can_passive.json`：被动 CAN 读取统计。

重复运行预检：`.venv/bin/python scripts/preflight.py`。会更新上述预检文件。
