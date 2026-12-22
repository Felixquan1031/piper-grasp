# Eye-in-Hand 坐标系、单位与方程

## 命名规则

`T_A_B` 表示把 B 坐标系中的点变换到 A 坐标系：

```text
p_A = T_A_B · p_B
```

本项目使用四个坐标系：

- `base`：PiPER 基座；
- `gripper`：PiPER SDK 反馈的 J6/末端坐标系；
- `camera`：安装在末端的 Gemini 彩色相机光学坐标系；
- `target`：固定在工作台上的 ChArUco 板坐标系。

## 标定方程

相机与末端刚性连接、标定板相对 base 固定时，每个姿态 `i` 满足：

```text
T_base_gripper(i) · T_gripper_camera · T_camera_target(i)
    = T_base_target
```

已知：

- PiPER 反馈：`T_base_gripper(i)`；
- ChArUco + PnP：`T_camera_target(i)`。

要求：

- `T_gripper_camera`，即把相机点变换到 J6/末端坐标系。

`T_base_target` 也是未知量，但在所有姿态中保持固定。OpenCV 的 `calibrateHandEye` 原生 Eye-in-Hand 接口正好接收 `T_base_gripper` 与 `T_camera_target`，输出 `T_gripper_camera`；机器人位姿 **不需要反转**。

## 结果闭环验证

用标定结果逐帧计算：

```text
T_base_target(i)
  = T_base_gripper(i) · T_gripper_camera · T_camera_target(i)
```

固定板在 base 中不应移动，所以这些矩阵越一致，标定越可靠。工具报告：

- `board_in_base_translation_rms_mm`；
- `board_in_base_rotation_rms_deg`；
- 对应的最大误差；
- 平均 `T_base_target_mean`。

## 抓取时的动态相机位姿

Eye-in-Hand 相机跟随机械臂运动，因此不能把 `T_base_camera` 当成常量。每次 RGB-D 定位都必须同时读取该图像时刻的机器人位姿：

```text
T_base_camera(i) = T_base_gripper(i) · T_gripper_camera
p_base = T_base_camera(i) · p_camera
```

当前工具要求点击时机械臂静止，并立即读取多帧稳定机器人反馈。若以后边运动边定位，应改为按硬件时间戳插值机器人位姿，而不是使用“最新一帧”。

## 单位与欧拉角

内部统一使用米和旋转矩阵：

- PiPER `X/Y/Z` 原始单位 `0.001 mm`，除以 `1,000,000` 得米；
- PiPER `RX/RY/RZ` 原始单位 `0.001°`，除以 `1000` 得度；
- PiPER 官方 TCP 示例使用 `R = Rz · Ry · Rx`；
- Orbbec `uint16 depth × depth_scale` 得毫米，本项目再除以 1000；
- 标定板尺寸以米构造，因此 PnP 平移也是米。

## Color 与 Depth

ChArUco 在 Color 图像中检测并使用 Color 内参。抓取时必须先把 Depth 对齐到 Color，才能把 Color 像素 `(u,v)` 与同位置深度组合。不可把原始 Depth 内参直接用于 Color 像素。

