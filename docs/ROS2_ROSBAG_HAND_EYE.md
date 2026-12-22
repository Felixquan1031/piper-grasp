# PiPER + Gemini 305g ROSbag 手眼标定流程

## 结论

ROSbag 可以作为手眼标定的标准采集载体，但 ROSbag 本身不计算外参。完整流程是：

```text
PiPER/相机 ROS 驱动
  -> 录制带时间戳的图像、CameraInfo、末端位姿、关节反馈
  -> 自动寻找静止片段并配对
  -> ChArUco 检测
  -> 五种 OpenCV 手眼算法
  -> 刚体一致性和固定板一致性验收
  -> 独立数据验证
```

当前电脑已部署：

- ROS 2 Humble 和 rosbag2；
- `/home/user/piper_ros_ws` 中的 AgileX `piper_ros`、`piper_msgs`；
- AgileX `handeye_calibration_ros`；
- Orbbec ROS Wrapper 2.8.6，已识别 Gemini 305g、固件 1.0.70、USB3.2；
- `aruco_ros` 和 `tf_transformations`。

## 为什么记录压缩彩色图像

本机测试中：

- `/camera/color/image_raw/compressed`：约 30.06 Hz；
- 终端直接订阅 `/camera/color/image_raw`：约 7 Hz。

录包脚本记录压缩彩色图像，并同时记录 CameraInfo。手眼标定不需要深度图；这样可以显著降低磁盘带宽和丢帧风险。

## 开始录制

关闭旧采集窗口，保留“PiPER 标定小步控制”窗口。运行：

```bash
bash "/home/user/Eye in hand/scripts/ros2_handeye_record.sh"
```

脚本会自动启动：

- Gemini 305g ROS 节点；
- PiPER ROS 反馈节点，固定使用 `auto_enable:=false`；
- rosbag2 录制器。

记录的话题：

- `/camera/color/image_raw/compressed`；
- `/camera/color/camera_info`；
- `/camera/color/metadata`；
- `/end_pose`；
- `/end_pose_stamped`；
- `/joint_states_feedback`；
- `/arm_status`。

采集时使用标定小步控制调整姿态。每个姿态完全静止至少 2 秒，建议 20–25 个具有多轴旋转的姿态。完成后在录包终端按 `Ctrl+C`。

录制脚本会持续检查彩色图像、末端位姿、关节反馈和机械臂状态的发布者。任一必要话题连续 3 秒没有发布者时，脚本会自动结束，并在本次日志目录写入 `stream_failure.txt`。这种 bag 会明确标记为不可用于标定，需排除节点退出原因后重新录制。

数据默认保存到：

```text
/home/user/Eye in hand/data/rosbags/handeye_年月日_时分秒
```

## 从 ROSbag 提取静止姿态

```bash
bash "/home/user/Eye in hand/scripts/import_handeye_rosbag.sh" \
  --bag "/home/user/Eye in hand/data/rosbags/handeye_年月日_时分秒" \
  --output "/home/user/Eye in hand/data/calib_from_rosbag_01"
```

导入器会：

1. 检查四个必要话题；
2. 根据关节反馈的时间窗口寻找静止片段；
3. 忽略每个片段开始时的稳定等待时间；
4. 使用整块 12×9 ChArUco 板选择角点最多、重投影误差最低的图像；
5. 将图像与最近的带时间戳末端位姿、关节反馈配对；
6. 去除重复姿态；
7. 生成与现有工具兼容的 `session.yaml`、`samples.jsonl` 和图像目录。

## 计算与验收

```bash
cd "/home/user/Eye in hand"
./scripts/eih.sh calibrate \
  --session data/calib_from_rosbag_01 \
  --output results/eye_in_hand_from_rosbag_01.yaml
```

只有输出中的 `accepted: true` 才能进入独立验证。ROSbag 能改善数据留存、同步审计和重复计算，但不能补偿编码器未测到的末端弹性挠曲，也不能把负载下垂自动变成正确的机器人位姿。

## AgileX 官方手眼程序的定位

官方程序可以作为交叉验证，但它默认读取单个 Original ArUco Marker 和未加时间戳的 `/end_pose`。当前实物板是 `DICT_4X4_100` ChArUco 板，两者不能直接按默认配置混用。正式结果继续使用整板检测和现有质量验收；官方程序的结果仅用于比较。
