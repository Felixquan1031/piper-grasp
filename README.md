# PiPER 具身抓取系统

**PiPER 六轴机械臂 + 末端 RGB-D 相机**的 Eye-in-Hand 抓取系统，覆盖手眼标定、视觉感知、抓取候选生成、GPU 加速轨迹规划与实机执行。

当前在固定工位完成外卖袋、饮料瓶的抓取—转运—放置—回零；同时包含 Go2 高桌单瓶、ACT 数据采集与 Isaac Sim / sim2real 相关工具。

> **公开版说明**：本仓库已脱敏，本机用户名、内网 IP、主机名和设备序列号均已替换为占位符；`results/` 中保留了部分脱敏后的实机图像、点云、标定与离线结果。

## 演示

以下为 Go2 + 机械臂在 Isaac Sim 仿真和实机环境中的任务示例；固定工位 PiPER 抓袋/抓瓶的结果见下方结果摘要和 [结果索引](results/README.md)。

| 仿真：Go2 + 机械臂导航与抓取 | 实机：Go2 + 机械臂桌面抓取与转运 |
| --- | --- |
| [![仿真演示](docs/assets/demo_sim.gif)](docs/assets/demo_sim.mp4) | [![实机演示](docs/assets/demo_real.gif)](docs/assets/demo_real.mp4) |

点击动图可查看完整视频。

## 结果摘要

| 项目 | 结果 | 说明 |
| --- | --- | --- |
| 手眼标定 | 8 张独立图像：平移 RMS 0.834 mm，旋转 RMS 0.156° | 标定一致性，不是抓取绝对精度 |
| 固定工位抓袋 | 2026-12-06 两次成功；候选生成后规划 + 验收 0.73 s / 0.87 s | 不含完整采图、识别和动作执行 |
| 固定工位抓瓶 | 同日两次成功；3.21 s / 1.18 s | 同上 |
| 离线回放 | 抓袋 30/30（两批）；抓瓶 30/30（另有 12 条未计分） | 只验证流程逻辑 |
| Go2 高桌单瓶 | 抬升 39.78 mm 后因 CAN 反馈过期停机；人工复核续接并持瓶返回 1 号位 | 未释放、未回零，仍在验收 |

这些是成功样本 / 离线回放结果，**不是现场成功率统计**。逐条证据和原始结果见 [results/README.md](results/README.md) 与 [docs/STATUS.md](docs/STATUS.md)。

## 系统架构

```mermaid
flowchart LR
    A["RGB-D 图像 + 六轴反馈"] --> B["Grounding DINO 检测 / SAM 分割"]
    B --> C["点云 + 手眼标定 → 基座坐标系"]
    C --> D["抓取候选：提手几何 / GraspGenX"]
    D --> E["GPU 批量逆解 / 碰撞筛选"]
    E --> F["cuRoboV2 Fast 接近-夹持-抬升规划"]
    F --> G["PiPER 执行：抓取 → 转运 → 放置 → 回零"]
```

## 主要能力

- **手眼标定与验证**：ChArUco 采集、五种手眼算法、独立验证集、ROS 2 / ROS bag 导入。
- **视觉感知**：Grounding DINO + SAM，RGB-D 点云、手眼变换、提手几何估计、瓶身轴线与可夹持区域拟合。
- **抓取规划**：提手几何候选、GraspGenX 候选评分、GPU 批量 IK/碰撞筛选、cuRoboV2 Fast 轨迹规划。
- **运动与执行**：五次曲线衔接、路径复用、CAN/夹爪反馈保护、放置与回零。
- **数据与仿真**：双相机数据采集、ACT 数据、Go2 高桌单瓶、Isaac Sim / sim2real 工具。
- **界面与集成**：PyQt 桌面程序、相机预览、ROS 2、WebSocket 调度交接与 HTTP API。

## 技术栈

Python 3.10+ · OpenCV · NumPy / SciPy · PyTorch（Grounding DINO / SAM）· GraspGenX · cuRoboV2 Fast · ROS 2 · CAN / PiPER SDK · Orbbec SDK · RealSense SDK · Isaac Sim / sim2real · PyQt5

## 仓库结构

```text
src/                 核心库：eye_in_hand_toolkit、piper_gripper
scripts/             标定、感知、规划、Go2、sim2real 等脚本
examples/            PiPER 抓袋 / 抓瓶任务入口与实验
scheduler_runner_as2w_20261019/  调度队列、WebSocket 交接与标定放置
tools/               搬运工具、API 集成
ui/                  桌面界面与相机预览
docs/                技术报告、安装、硬件与实验记录（入口 docs/README.md）
results/             标定、离线回放与实机样本（入口 results/README.md）
tests/               离线测试
assets/ configs/     标定板、参考几何、模型元数据与配置
deploy/ vendor/      systemd 示例、第三方 NanoDet
根目录脚本            aobi / gbag* / graspgenx-* / realsense-view 等常用入口
```

## 快速开始

离线测试不需要连接硬件：

```bash
git clone https://github.com/Felixquan1031/piper-grasp.git
cd piper-grasp
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.lock.txt
PYTHON=.venv/bin/python bash offline_check.sh
```

`offline_check.sh` 覆盖 8 个离线测试模块，交付快照中 116 项通过。

真机运行还需要 PiPER 机械臂、Orbbec Gemini 305g、CAN 适配器和对应的视觉/规划环境；完整安装、标定和操作步骤见 [docs/OPERATIONS.md](docs/OPERATIONS.md) 与 [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md)。DINO/SAM 模型权重、完整采集数据和虚拟环境未纳入仓库，模型版本见 [assets/vision_models/manifest.json](assets/vision_models/manifest.json)。

## 文档

- [文档索引](docs/README.md)
- [项目状态与结果](docs/STATUS.md)
- [详细操作手册](docs/OPERATIONS.md)（安装、手眼标定、桌面程序、双相机录制、常见问题）
- [技术报告](docs/piper_grasping_technical_report.md)（系统架构、抓取路线、规划加速与离线验证）
- [技术路线](docs/piper_grasping_technical_route.md)
- [本地环境配置](docs/LOCAL_SETUP.md)
- [硬件检查报告](docs/HARDWARE_REVIEW.md) / [坐标系约定](docs/COORDINATES.md)
- [结果索引](results/README.md)

历史实验与审计记录保留在 `docs/` 下，入口和分类见文档索引。

## 当前状态与边界

固定工位抓袋/抓瓶流程已经跑通；Go2 高桌单瓶已完成分段持瓶返回，连续自主运行仍需验收。完整状态、样本边界和下一步见 [docs/STATUS.md](docs/STATUS.md) 与 [技术报告](docs/piper_grasping_technical_report.md)。

## 致谢

项目使用了 AgileX PiPER SDK、Orbbec SDK、cuRobo、GraspGenX、Grounding DINO、SAM、OpenCV 等开源组件，感谢相关作者；第三方组件遵循其各自许可证。
