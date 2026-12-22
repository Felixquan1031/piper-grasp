# PiPER 机械臂抓取项目总结

2026-12-22 · 工作区快照（公开版，已脱敏）

**固定工位已跑通外卖袋和饮料瓶的抓取、转运、释放与回零。Go2 高桌单瓶已验证分段持瓶返回，连续自主运行仍需验收。** 现有成功样本可以证明流程可行，尚不足以估算现场成功率。

## 实机与离线结果

| 场景 | 核验结果 | 证据及边界 |
| --- | --- | --- |
| 手眼标定 | 8 张独立图像中，标定板在基座系下的平移 RMS 为 0.834 mm，旋转 RMS 为 0.156° | [验证记录](results/validate_factory8_20260911.yaml)。反映标定一致性，不能当作末端抓取精度 |
| 固定工位抓袋 | 12 月 6 日两次成功样本均完成释放与回零，候选生成后规划与验收用时 0.73、0.87 秒 | [18:34](results/user_samples/20261206_183430_bag_graspgenx/result.json) 和 [18:39](results/user_samples/20261206_183916_bag_graspgenx/result.json)，同目录有 home_result.json |
| 固定工位抓瓶 | 同日两次成功样本均完成释放与回零，候选生成后规划与验收用时 3.21、1.18 秒 | [18:35](results/user_samples/20261206_183536_bottle/result.json) 和 [18:38](results/user_samples/20261206_183815_bottle/result.json)。上述耗时均不含完整采图、识别和动作执行 |
| Go2 趴卧、高圆桌单瓶 | 12 月 13 日一轮按关节反馈折算抬升 39.78 mm。CAN 反馈过期后停机，现场复核并续接，持瓶返回 1 号位。未释放、未回零 | [现场复核与照片](results/user_samples/20261213_200525_bottle/抓瓶复核.md)。12 月 15 日工作站另有 [融合点云规划记录](results/go2_gpu_link/20261215_222256_0zUP2b7v/b9b03569159a9a4d4979808d8f62186e/audit.json)，只能确认规划阶段 |
| 离线回放 | 抓袋用同一批 30 组数据重复两次，均 30/30。抓瓶计分 30/30，另有 12 条未计分 | [抓袋第一批](results/bag_smooth_full_offline/20261206_175516/summary.json)、[第二批](results/bag_smooth_full_offline/20261206_183102/summary.json)、[抓瓶](results/bottle_offline_replay_30_20261205_205207/summary.json)。回放无法验证真实滑落、传感器波动和现场干扰 |

## 技术路线与源码入口

1. **感知与标定**。PiPER 六轴机械臂末端安装 Orbbec Gemini 305g RGB-D 相机。Python、OpenCV、NumPy 和 SciPy 处理标定与三维几何。Grounding DINO 检测，SAM 分割，深度反投影后结合手眼矩阵和正运动学得到基座系坐标。见 src/eye_in_hand_toolkit 和 scripts/multiclass_vision_worker.py。
2. **外卖袋**。从实测提手深度估计方向、宽度和接触点，优先搜索上半部，首轮无解再扩大范围。GPU 批量筛选逆解与碰撞，cuRoboV2 Fast 规划接近、夹持和抬升。高位转运后下降释放，按记录路径撤离。入口为 graspgenx-bag-pick，核心在 examples/piper_samples/bag_pick.py。
3. **饮料瓶**。拟合瓶轴、半径及夹持高度，GraspGenX 生成和评分抓姿，GPU 筛选可达性与碰撞，cuRobo 规划。入口为 graspgenx-pick 和 examples/piper_samples/bottle_pick.py。Go2 由 Jetson 负责现场采集与控制，工作站做 GPU 规划，新增预抓取位补拍、配准与表面融合。见 [主动观察](docs/go2_active_surface.md) 和 [分段检查](docs/go2_bottle_checks.md)。
4. **执行与调度**。PiPER SDK、python-can 和 CAN 驱动关节与夹爪，依据开度、力矩、关节到位与反馈时效判断阶段结果。五次曲线平滑动作。scheduler_runner_as2w_20261019 提供队列、WebSocket 交接和标定放置。双相机 ACT 目前为[离线试验](docs/dual_camera_act_trial.md)。
5. **下一步验收**。优先解决近景配准和 CAN 反馈过期，按一次完整任务合并停机与续接记录。固定工位分别统计抓袋、抓瓶的连续成功率、掉落次数和全周期中位数及 P95。Go2 单独统计无人工介入持瓶返回的比例。详见[技术报告](docs/piper_grasping_technical_report.md)和[重构评审](docs/go2_bottle_refactor_20261213/README.md)。

## 代码包使用

解压后进入 piper_grasp。以下命令用于复现本次选取的 8 个离线测试模块，覆盖坐标变换、提手候选、返程、轨迹过渡、主动感知、高桌配准、反馈策略和任务状态。交付时 116 项通过，未运行全部测试，未连接设备。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.lock.txt
PYTHON=.venv/bin/python bash offline_check.sh
```

- 包含当前源码、配置、UI、调度、文档、测试、部分标定和回放样本。gbag 软链接改为等效启动脚本，方便 ZIP 解压。历史文档中的绝对路径和外部数据引用需按环境调整。
- 本包不含虚拟环境、完整采集数据、历史备份、Isaac Sim 外部资产、DINO/SAM 大权重和独立 GPU 环境。视觉模型版本和校验值见 [manifest](assets/vision_models/manifest.json)。实机还需按 [本机配置](docs/LOCAL_SETUP.md) 与 [GPU 集成说明](docs/graspgenx_curobo_20261020.md) 核对相机、CAN、视觉环境、CUDA、~/piper-graspgenx-lab、~/piper-curobo-lab 和抓袋 Fast 环境。
- 标定与轨迹对应原设备和工位。换机后须重新核对标定、关节零位、夹爪、桌面和碰撞边界。实机运行前确认控制权、净空和急停。请勿直接执行历史续接脚本。
