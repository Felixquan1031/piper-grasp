# 文档索引

> 项目总览：[根目录 README](../README.md) · 当前状态：[STATUS.md](STATUS.md) · 结果数据：[results/README.md](../results/README.md)

## 开始使用

- [项目状态与结果](STATUS.md) — 已验证的实机/离线结果、边界与后续验收
- [详细操作手册](OPERATIONS.md) — 安装、手眼标定、桌面程序、双相机录制与常见问题
- [本地环境配置](LOCAL_SETUP.md)
- [硬件检查报告](HARDWARE_REVIEW.md)
- [坐标系约定](COORDINATES.md)
- [采集操作说明](采集操作说明.md)
- [视觉抓取桌面程序使用说明](视觉抓取桌面程序使用说明.md)
- [aobi 使用说明](aobi使用说明.md)
- [Gripper 说明](gripper.md)

## 技术方案

- [技术报告](piper_grasping_technical_report.md) — 系统架构、抓取路线、规划加速与离线验证
- [技术路线](piper_grasping_technical_route.md)
- [ROS 2 / ROS bag 手眼标定](ROS2_ROSBAG_HAND_EYE.md)
- [GraspGenX / cuRobo 集成](graspgenx_curobo_20261020.md)
- [GraspGenX 接入记录](graspgenx_integration_20261020.md)
- [连续动作衔接](motion_transitions_20261103.md)
- [调度器 WebSocket 交接](scheduler_websocket_handoff.md)
- [外卖袋提手抓取记录](bag_graspgenx_20261023.md)

## 物体与实验

- [三类物体抓放需求与方案](三类物体抓放需求与方案.md)
- [三类物体实机验证步骤](三类物体实机验证步骤.md)
- [视觉抓取优化与开源方案调研](视觉抓取优化与开源方案调研.md)
- [水瓶 ACT](bottle_act.md)
- [双相机 ACT 离线试验](dual_camera_act_trial.md)
- [Joy-Con 遥操作](joycon_piper_teleop.md)

## Go2 相关

- [Go2 主动观察](go2_active_surface.md)
- [Go2 抓瓶检查](go2_bottle_checks.md)
- [Go2 抓瓶重构评审](go2_bottle_refactor_20261213/README.md)

## 历史记录

`docs/` 下以日期、`audit` 或“本轮/本次”命名的文档为开发过程中的实验与审计记录，保留用于追溯；部分引用仍指向本地环境或历史产物。[GBAG_GIT_回溯说明.md](GBAG_GIT_回溯说明.md) 记录的是本地 Git 操作，公开仓库不包含其中的旧标签。
