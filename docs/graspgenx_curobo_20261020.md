# GraspGenX 候选收敛与 cuRobo 规划

`graspgenx-pick` 现在默认调用 GraspGenX 生成/评分、cuRobo 多目标规划，以及原始网格的 CUDA 碰撞/距离查询和闭爪扫掠。普通 `examples/piper_samples/抓瓶子.sh` 仍默认使用原生候选和原规划器。

## 2026-10-23 恢复提起后固定转运和回零的原执行方式

按用户要求，提起完成后的“图一 → 图二释放 → 图一 → 回零”恢复到 `51dc22d` 的原固定终点执行器：每段向控制器发送一个完整关节终点，使用配置中的转运/回零 18% 速度，由控制器插补。已移除这四段新增的主机 25 Hz 流式轨迹、接近阶段计时曲线、邻瓶路径采样、绕行、运动前/到位后的邻瓶检查，以及抓取前对整段转运/回零的预规划。原夹持反馈和终点停稳流程随原代码一并恢复。

最近瓶选择、邻瓶独立建模、GraspGenX/cuRobo 抓取候选，以及接近、张闭爪、带瓶提起的邻瓶检查继续使用。`plan.json.planning_scope=approach_grasp_40mm_lift_only`，固定放置记录 `post_lift_path_planned=false`；转运与回零报告 `geometry_checked=false`，不再生成 `placement.neighbour_cycle`。上一版保存的绕行字段不会改变恢复后的固定执行方式。

202 项相关回归通过，包含多瓶及单瓶、正常入口及续抓入口、旧版已保存绕行字段、原四次终点指令与释放/回零顺序。保存双瓶画面的真实 GPU 抓取回放通过，仍含 `bottle_1` 障碍，且提起后 GPU 规划调用数为零，记录在 `results/bottle_restore_fast_transfer/`。验证使用模拟关节反馈和保存图像，没有执行机械臂运动。

沿用原抓瓶命令即可，下次启动脚本生效，不需要重启相机或 GPU 常驻服务：

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --speed 18 --approach-speed-factor 1.0 --gripper-close-mode fast
```

慢版 `3213a4c` 已额外保存标签 `before-restore-fast-bottle-transfer-20261023-203540`。当时完整跟踪/未跟踪源码、工作区补丁、SHA256 清单和可验证 Git bundle 保存在 `/home/user/Eye_in_hand_backups/before-restore-fast-bottle-transfer-20261023-203540/`；原快版标签 `before-bottle-obstacles-20261023-195321` 继续保留。配置、标点及其他抓袋/调度器的工作区修改保持原样。

## 2026-10-25 暂时关闭邻瓶碰撞

按用户要求，当前 `bottle_scene_obstacles` 默认关闭。原命令直接运行时只建模目标瓶，不拟合邻瓶或把邻瓶加入 cuRobo、CUDA/FCL 端点、接近、闭爪与抬升检查；续跑旧记录同样采用当前设置。目标瓶、桌面、相机与目标瓶净空及机械臂自碰撞仍按原规则检查。多瓶识别与由近到远选择可行目标保留。显式 `--scene-obstacles` 可恢复历史邻瓶功能。

## 2026-10-23 邻瓶独立障碍与密集场景路径（3213a4c 历史记录）

该历史版本默认启用 `--scene-obstacles`。每轮选择离观察相机最近的一瓶；同一观察帧中其余每个瓶子分别用自己的 SAM 掩膜与实测 RGB-D 建模，转换到机器人基座坐标。邻瓶共享本轮实测桌面，不再受“可作为抓取目标”的 X/Y 工作区裁剪，避免把工作区边缘但仍会挡路的瓶子删掉。选中瓶子的几何拟合、尺寸与路径验收沿用原流程。

邻瓶优先使用原瓶身拟合得到的轴线、半径、底部位置和碰撞高度；遮挡导致完整拟合失败时，使用该实例实际深度点的圆柱包络，记录 `model_source=observed_depth_cylinder_envelope` 和完整拟合失败原因。不能用目标瓶子的尺寸替代别的瓶子；完全没有有效实测深度的邻瓶会明确报告无法建模。单视角中完全不可见或没有被检测的瓶子仍无法据此重建，因此这些改动不代表已经验证任意堆叠和完全遮挡场景。

每个邻瓶同时进入 cuRobo 候选可达性、目标集合规划及原始网格的 CUDA/FCL 精确验收。夹指接触豁免仅对选中的目标成立，对其他瓶子没有豁免；机器人连杆、两侧夹指、相机盒体、闭爪扫掠和提起时被夹住瓶子的外形均检查邻瓶。沿用原径向/高度余量、连杆距离 2 mm、相机距离 3 mm 和已有的 7.5 mm 规划相机净空条件，没有新增物理验收门限。途中张爪的预抓取段使用原固定观察路径同款全行程夹指凸包，只用于邻瓶检查；最终下降仍在原张爪到位后开始。

该历史版本曾在抓取前一并检查“提起 → 图一 → 图二释放 → 图一 → 回零”的邻瓶碰撞，并在受阻时求绕行。多瓶时这四段统一改为主机 25 Hz 流式轨迹，复用了接近抓取位的缓起缓停时间曲线；SDK 18% 设置虽保留，实际执行速度仍显著降低。用户 `20261023_202913_bottle` 实机日志中四段均未绕行，合计却约 43.00 s，之前 `20261023_195100_bottle` 约 15.66 s；两轮第一段抓取后的起始姿态不同，后三段固定标点相同。这部分扩展现已撤销，当前执行方式见上方恢复说明。

沿用原命令即可：

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --speed 18 --approach-speed-factor 1.0 --gripper-close-mode fast
```

`scene_obstacles.json` 保存逐瓶 ID、掩膜、坐标、尺寸、模型来源和建模时间；`geometry.json.scene_obstacles` 保存同样的障碍几何。cuRobo 报告记录 `scene_obstacle_ids`，抓取搜索记录 `contact_policy=target_only`。该历史版本的 `plan.json.placement.neighbour_cycle` 曾记录转运/回零逐段轨迹、直线被拒绝原因和是否绕行；恢复后不再生成此字段。常驻进程世界模型随每轮瓶子增减更新，障碍容量够用时复用原模型；只有容量不足才扩容重建规划器。

保存的双瓶现场 `20261023_193635_bottle` 已离线验证：继续选择目标 2，目标 1 建为独立障碍；邻瓶建模约 0.036 s，热服务下包含候选收敛、抓取、提起、固定转运和回零检查的完整规划约 1.82 s。这个规划数值使用缓存的 GraspGenX 候选，不包含相机采集、识别、瓶身测量和本轮生成模型推理；冷启动约 7.16 s。人为设置阻挡原转运路径的圆柱后，直线路径被拒绝，GPU 求出的绕行路径通过 298 个原精确检查采样，固定放置终点不变。120 组实际姿态的邻瓶 GPU/FCL 问题列表完全一致（含 15 组碰撞），覆盖张爪扫掠；增加一个堵住起点的障碍后规划失败，移除该障碍后同一服务恢复成功，验证世界缓存不会遗留旧瓶子。

876 项相关流程回归通过、2 项跳过，另 20 项实际 CUDA 内核测试通过；覆盖原单瓶路径/碰撞规则、邻瓶夹指接触、相机与带瓶碰撞、移动中张爪、固定终点绕行、释放/回零顺序、异常清理和常驻复用。完整识别入口还用原双瓶画面复测，最近目标及独立障碍 ID 与保存几何一致，邻瓶建模约 37 ms，新增耗时写入 `perception_timing.json.scene_obstacle_build_seconds`。

相关记录在 `results/bottle_scene_obstacles/`，其中 `resident_validation/` 保存热服务完整规划和对照报告，`route_validation/` 保存实际 GPU 绕行验证，`recognition_pipeline/` 保存完整识别入口回放。已更新并预热 cuRobo 服务，worker PID `1941723`；已有相机、视觉、GraspGenX 服务继续运行。本次没有连接相机或 CAN，也没有执行机械臂运动；实际密集摆放仍需用户试运行验证。

修改前标签 `before-bottle-obstacles-20261023-195321` 指向 `51dc22d`，完整跟踪/未跟踪源码、工作区补丁、SHA256 清单及可验证 Git bundle 保存在 `/home/user/Eye_in_hand_backups/before_bottle_obstacles_20261023-195321/`。最快回到“最近瓶选择、其他瓶不建模”的上一版行为：在原命令末尾加 `--no-scene-obstacles`。需要恢复修改前运行源码时：

```bash
git restore --source=before-bottle-obstacles-20261023-195321 -- \
  examples/piper_samples/bottle_pick.py examples/piper_samples/bottle_resume_release.py \
  examples/piper_samples/common.py scripts/bottle_perception.py scripts/curobo_bridge.py \
  scripts/curobo_geometry.py scripts/curobo_worker.py scripts/gpu_collision_results.py \
  scripts/gpu_mesh_collision.py scripts/plan_bottle_approach.py
.venv/bin/python scripts/stop_persistent_workers.py --name curobo
```

这组命令只恢复上述运行文件；配置、抓袋、调度器和标点文件不在恢复列表中。新增邻瓶模块在旧入口中不会被导入。

## 2026-10-23 多瓶时选择离观察相机最近的一瓶

抓瓶入口默认 `--bottle-target nearest`。每次命令重新采集观察帧，逐瓶读取本帧 SAM 实例掩膜内的实测深度，按原相机标定去畸变并反投影为相机坐标，取各瓶可见表面三维欧氏距离的中位数排序，选择距离最小的一瓶。深度有效范围沿用原 0.05–1.2 m；掩膜外的桌面、深度孔洞和无效值不参与排序。没有有效深度的检测记录为未能排序，结果明确写入日志。

选定后只把该瓶掩膜和检测框送入原三帧几何共识、瓶身拟合、GraspGenX 和 cuRobo，原分割质量、几何、夹持与路径验收条件保持原值。选中近瓶未通过原验收时，沿用原失败处理；不会为了通过规划而自动改选更远的瓶子。`--pixel X Y` 仍可明确选择指定瓶子。每次命令处理一瓶，下一次命令重新取景和排序。

原视觉 worker 会在按置信度排列后截断到 8 个检测，可能提前删掉距离最近但置信度较低的瓶子；本次仅对专用抓瓶检测取消这个截断，混合类别和抓袋检测沿用原行为。已更新并用保存帧预热常驻视觉 worker，PID `1916208`；相机、GraspGenX 和 cuRobo 服务继续复用。

沿用原命令即可：

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --speed 18 --approach-speed-factor 1.0 --gripper-close-mode fast
```

`target_selection.json` 记录各实例 ID、检测框、检测/分割分数、有效深度像素数、距相机的距离、排序和最终选中 ID；`geometry.json.target_selection` 保留相同记录，`preview.png` 标出最终选中的瓶子。

对刚才因多瓶退出的 `20261023_193635_bottle` 离线重放：目标 1 距相机 354.90 mm、检测分数 0.584；目标 2 距相机 287.95 mm、检测分数 0.322，正确选择目标 2。原瓶身测量通过，直径 53.90 mm；真实 GraspGenX 推理 0.66 s、cuRobo 完整规划与原验收 1.48 s。记录在 `results/nearest_bottle_selection/replay_193635/`；重新启动后的真实视觉服务也在同一保存帧中检出两瓶并选中目标 2，记录在 `fresh_resident_vision/`。验证期间没有连接相机或 CAN、没有驱动机械臂。

444 项相关回归通过，包含距离与置信度排序相反、三维距离与光轴深度排序相反、无效深度、手动选择、单瓶回退、近瓶几何失败时保持原失败处理、三帧掩膜一致性，以及检测第 10 瓶为最近目标、混合类别仍保留原 8 目标截断。原 GraspGenX/cuRobo、途中张爪、续抓、ACT、常驻复用和抓袋接线测试一并通过。

此阶段的修改范围是目标选择和专用检测候选的完整性，当时尚未建模邻瓶；后续独立障碍接入见上方“邻瓶独立障碍与密集场景路径”。

修改前标签 `before-nearest-bottle-20261023-194032` 指向 `9882d96`。完整跟踪源码、未跟踪文件、原工作区补丁、各文件 SHA256 清单及可验证 Git bundle 在 `/home/user/Eye_in_hand_backups/before_nearest_bottle_20261023-194032/`；用户已有的抓袋、调度器、标点和配置修改均保留。

最快恢复旧“只允许单瓶”行为：在原命令末尾加 `--bottle-target single`。恢复本次修改前的运行代码：

```bash
git restore --source=before-nearest-bottle-20261023-194032 -- \
  examples/piper_samples/bottle_pick.py scripts/multiclass_vision_worker.py
.venv/bin/python scripts/stop_persistent_workers.py --name vision
```

下次任务会加载恢复后的视觉代码；新增选择模块在旧入口中不被导入。上述恢复不覆盖用户配置或其他流程修改。

## 2026-10-23 途中张爪

抓瓶入口默认启用 `--parallel-open`：规划完成并通过原夹爪量程/反馈检查后，发出原 200 mNm 张爪目标，随即开始前往预抓取位。张爪反馈轮询和六轴轨迹在同一个控制线程交替推进，机械臂与夹爪同时运动。原 25 Hz 关节轨迹、速度、路径和碰撞验收参数保持原值。

2026-11-09 更新：并行张爪只需一次新鲜的开度到位反馈（目标 85.4 mm，允许低 1 mm），不再等五帧稳定窗口。机械臂在张爪期间前往预抓取位；连续接近路线也先运动，到第一段允许接触瓶身的区段前才汇合检查开口。如果路程短于张爪动作，仅等待开度到位。到位后沿用 2 mm 开口保持检查。顺序张爪和释放仍使用原稳定反馈判据。

异常/取消时直接结束张爪协程，再进入原停止处理，不存在继续发指令的张爪后台线程。原位续抓、释放和其他物体的张爪流程仍顺序执行。开启 ACT 采集时，在张爪实际通过验收后开始记录剩余接近段，闭爪前停止，标签规则保持原值。

沿用原命令即可，默认并行；例如：

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --speed 18 --approach-speed-factor 1.0 --gripper-close-mode fast
```

在原命令末尾加 `--no-parallel-open` 即恢复“先张爪到位，再前往”。本次任务的 `parallel_opening.json` 记录张爪开始/完成/汇合时间与预抓取位等待时间；原 `gripper_open.jsonl`、`joint_stream.jsonl` 和 `events.jsonl` 可核对两种动作是否重叠。

140 项并行/串行张爪、完整抓瓶接线、ACT 和原动作验收测试通过，覆盖命令重叠、关节时间曲线保持、短路径等待、张爪卡住、CAN/夹爪故障、取消及错误重读。扩展流程回归 1180 项通过、2 项跳过；另 5 项抓袋/放置测试因现有标定值和错误文案断言失败，用修改前 `c1e6e46` 的三个控制源文件复验仍为同样 5 项失败，记录在 `results/parallel_gripper_open/baseline_regression.txt`。本次没有连接 CAN、执行机械臂动作或重启已有相机/模型服务。

修改前标签为 `before-parallel-gripper-open-20261023-183714`，提交 `c1e6e46`；可验证 Git bundle、完整跟踪源码和原有工作区补丁保存在 `/home/user/Eye_in_hand_backups/before_parallel_gripper_open_20261023-183714/`。恢复本次修改前的抓瓶控制代码可运行以下命令，不覆盖配置和其他抓袋/调度器修改：

```bash
git restore --source=before-parallel-gripper-open-20261023-183714 -- \
  examples/piper_samples/common.py examples/piper_samples/bottle_controller.py \
  examples/piper_samples/bottle_pick.py
```

## 2026-10-23 相机常驻与观察位启动优化

抓瓶入口默认启用常驻 RGB-D 相机。第一次请求打开 Gemini 305g，此后关闭抓瓶任务或其窗口只断开客户端，USB 设备继续由 `camera_worker.py` 采集。后续任务复用同一进程并读取新帧；现有分辨率、相机标定、序列号和 0.8 s 帧新鲜度条件保持原值。普通 `CameraSource()` 客户端也会共享已经运行的服务；显式 `persistent=False` 保留直接连接行为。CAN 仍按任务连接。

自动前往固定观察位时，初始姿态来自新鲜关节反馈，记录在 `initial_state.json`，不再在零位等待五帧 RGB-D 或保存 `initial.npz/png`。到观察位后照常采集新的稳定画面，原五帧图像/关节静止条件和三组观察图的几何一致性流程保持原值；已在观察位时也会采集新图。预览、不使用固定观察位及原位续抓流程沿用各自原来的采集方式。旧独立接近续抓入口在没有 `initial.npz` 时读取本轮 `observed.npz`，原位置、图像和夹持验收不变。

`plan_configured_observation` 默认复用 cuRobo 常驻进程检查同一条 106 点路径。GPU 几何保留 `go_zero.make_home_scene` 的全开闭夹指凸包、原始其他连杆网格、SRDF 自碰撞忽略对、15 mm 桌面条件和相机盒体。凸包包含也按实体碰撞计算，原 `check_can=False` 语义不变。凸包及 BVH 仅首次按原模型预处理，逐姿态 FK、平面净空和碰撞查询在 CUDA 上批量执行；没有增加机器人验收条件或保护。

两种最大开度（70/40 mm）、712 个姿态的 GPU/FCL 碰撞问题列表完全一致，包含 176 个有碰撞的样本。热运行时，106 点观察路径约 6 ms，含 IPC 约 7.5 ms；原 CPU 单独复测约 0.82 s。正式常驻入口在并行回归测试期间测得含 IPC 约 22 ms，并将 FCL 查询替换为抛错探针，确认该入口没有回退 CPU 碰撞查询。首次编译/建模耗时另计，可用模型预热命令移到任务前。记录在 `results/resident_camera_gpu_observe/observation_equivalence.json` 与 `resident_ready/observation_ready.json`。439 项相关 CPU/流程回归与 17 项实际 CUDA 内核测试通过；模拟相机测试包括跨任务 PID 复用、新帧更新、关闭服务释放资源及原生 SDK 日志不干扰 IPC。

用户在 `20261023_181215_bottle` 中已启动真实相机服务，PID `1846423`。随后仅对已有服务做两次只读就绪请求，确认同一 PID 返回了更新帧，没有重新连接设备；记录在 `camera_reuse_readonly.json`。旧 cuRobo 服务出现的 `Unknown cuRobo action: observation_path` 已通过升级并预热服务处理，新 worker PID 为 `1854011`。保存数据的完整离线抓取规划复验通过：GraspGenX 0.44 s、规划 2.21 s、初始化 0 s，记录在 `full_resident_replay/plan.json`。本次没有执行机械臂运动。

相机也可提前单独启动，此命令不连接 CAN 或发送机器人运动：

```bash
cd "/home/user/Eye in hand"
.venv/bin/python scripts/start_persistent_camera.py
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --speed 18 --approach-speed-factor 1.0 --gripper-close-mode fast
```

后续不需要重复预启动，相同抓瓶命令会自动复用。`camera_service.json` 记录相机 PID、`worker_reused`、首次建流耗时和本次就绪耗时；`startup_timing.json` 分别记录相机、显示窗口、CAN、初始姿态及观察路径检查时间；`observe_plan.json.collision_backend=warp_home_sweep_float64` 表示使用 GPU。这些是计时/诊断字段，不参与运动验收。

释放相机给 ROS 或 OrbbecViewer 等需要独占设备的软件：

```bash
.venv/bin/python scripts/stop_persistent_workers.py --name camera
```

分别回退可用 `--no-observe-from-joint-feedback` 恢复零位采图、`--no-gpu-observation` 恢复该路径的 CPU/FCL 检查。恢复相机原独立连接方式时，先执行上面的停止相机命令，再加 `--no-persistent-camera`；`--no-persistent-workers` 仍只控制原模型服务。

修改前标签 `before-resident-camera-gpu-observe-20261023-180421` 指向 `df7e0d8`；Git bundle、源码及原工作区补丁位于 `/home/user/Eye_in_hand_backups/before_resident_camera_gpu_observe_20261023-180421/`。

## 2026-10-23 接近段等比例提速

当前固定时间接近流程默认将 `--approach-speed-factor` 从原来的 0.60 提到 1.0。控制器仍发送 `MotionCtrl_2(1,1,18,0)`（默认 `--speed 18`）；在原六轴路径上统一压缩时间轴到 60%，各轴的速度同比乘 1.6667，运动方向、路径坐标、速度比例和每段终点不变。原短段的 2 s 基准时长也按同一比例缩放，避免短段保留额外等待。

这里区分控制器的 **18% 速度档位**和软件轨迹的 **角速度**：沿用现有计时约定，速度系数 1.0、档位 18 时，轨迹峰值最大关节角速度上界为 18 °/s；这不是把 18 °/s 等同于固件额定速度的 18%，也不能保证所有关节实测同时达到各自的 18% 上限。各轴按原轨迹比例同步推进，实际跟随和到位时间仍取决于固件与负载。

使用现场 `20261023_174151_bottle` 的同一条 cuRobo 路径离线重定时：

| 接近段计划时间 | 原系数 0.60 | 新系数 1.0 |
| --- | ---: | ---: |
| 观察位到预抓取位 | 13.265 s | 7.959 s |
| 预抓取位到夹持位 | 2.393 s | 1.436 s |
| 两段合计 | 15.658 s | 9.395 s |

预计计划曲线减少 6.263 s（40%）；不含终点反馈确认耗时。六轴指令轨迹及速度比例已离线核对，数据在 `results/approach_speed18_20261023/last_run_retiming.json`。331 项接近运动、路径、cuRobo 接入、闭爪、ACT、保持转运和续接相关回归测试通过，未连接相机或 CAN。日志 `trajectory_time_scale` 表示相对旧时间轴的比例，`planned_peak_path_speed_deg_s` 单独记录软件轨迹角速度。25 Hz 指令周期、原规划/终点验收、夹爪力矩、停止与驱动反馈规则保持原值，没有增加保护或中途暂停条件。旧反馈暂停型接近流程保留原 0.60 系数。

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --speed 18 --approach-speed-factor 1.0 --gripper-close-mode fast
```

将 `--approach-speed-factor 1.0` 改成 `--approach-speed-factor 0.6` 即恢复本次修改前的接近节拍，仍可保留快速闭爪。没有修改用户配置、固定标点、观察/提起/转运速度或模型。修改前标签为 `before-approach-speed18-20261023-174925`，指向 `3930bc3`；Git bundle、源码和原工作区补丁位于 `/home/user/Eye_in_hand_backups/before_approach_speed18_20261023-174925/`。

## 2026-10-23 快速闭爪试验

**2026-11-09 当前配置更新：** 上次实机记录 `20261109_183824_bottle` 实际仍走 `incremental`，47 次逐步命令到接触耗时 7.081 s。当前 `config.json` 已改为默认 `fast`，其闭爪目标按 40 反馈 mm/s 连续推进；快速模式 2 s 内没有收到有效的 >0.5 N·m 接触反馈就报失败并进入原停止保持流程，不会把超时认作抓取成功。显式 `--gripper-close-mode incremental` 仍可使用原逐步方式及 45 s 超时。2 s 是控制时限，实物接触耗时需要下一轮实机日志确认。

现场 `20261023_172634_bottle` 从闭爪到力矩确认用了 7.367 s。旧模式每次仅推进 0.5 mm 反馈开度，跟随目标时至少间隔 80 ms，尚未达到成功力矩且开口不能继续跟随时每 0.5 s 才再加一个增量。同一轮回零后的空夹爪从 84.6 mm 到闭合零位约 0.86 s，说明上述软件节拍占用了明显时间；空爪记录不能直接证明带瓶闭合时间。

新增 `--gripper-close-mode fast`，保留第一个 0.5 mm 增量，随后按实际经过时间以 **40 mm/s 反馈开度**连续推进目标。循环沿用 20 ms 反馈周期，取消逐个目标的跟随等待和 0.5 s 加压等待。SDK 的反馈毫米与实际指间开度不同；这里设置的是目标推进速率，电机实际速度仍由固件和负载决定。PiPER `GripperCtrl` 的公开接口没有独立速度参数：https://github.com/agilexrobotics/piper_sdk/blob/master/asserts/V2/INTERFACE_V2.MD#gripperctrl 。

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120 --gripper-close-mode fast
```

闭爪驱动力矩仍为 620 mNm；有效反馈力矩绝对值严格大于 0.5 N·m 即成功，随后立即发送原局部 0.75 mm 预载目标和 500 mNm 保持命令。原 5 mm 反馈目标下限、0.75 N·m 瞬时上限、反馈有效性、驱动/关节健康及停止检查全部沿用，没有新增验收条件。**2 s 是实机试验目标，不是新的强制超时，也不会到 2 s 自动宣布成功。** 原 45 s 闭爪超时不变。

`contact.json` 保留实测 `elapsed_s`，新增 `close_motion` 与 `target_rate_feedback_mm_s`；闭爪反馈、命令和失败记录也标注所用模式。离线模拟覆盖连续时间推进、夹爪负载、2 s 后仍继续等待原成功判据、原下限，以及停止/故障/过载规则。闭爪、抓取流程、ACT 接入、保持转运、续接、最大开口与关节终点运动共 230 项回归测试通过。模拟验证不能替代带瓶实机时间与夹持效果验证。

原逐步模式保持为默认值，不修改用户当前配置文件。去掉 `--gripper-close-mode fast`，或显式加 `--gripper-close-mode incremental` 即恢复原闭爪方式；也可在自定义配置中设置 `bottle_close_motion: fast`。关节接近、提起、转运速度和 GPU 规划保持不变。

修改前标签：`before-fast-gripper-close-20261023-173752`，指向 `dc5effe`。源码、Git bundle 和修改前工作区补丁保存在 `/home/user/Eye_in_hand_backups/before_fast_gripper_close_20261023-173752/`。

## 运行命令

本机依赖已经安装，CUDA 内核已完成首次编译，可以直接试跑：

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120
```

默认启用常驻 worker。建议在首次抓取前，先用保存数据预热一次，把模型加载移到到达观测位之前：

```bash
.venv/bin/python scripts/warmup_grasp_workers.py \
  --replay-run results/user_samples/20261022_191046_bottle
```

预热只读取存档并做推理、可达性及几何计算，不连接相机或 CAN、不执行运动。它首次启动视觉、GraspGenX、cuRobo 三个独立环境的后台进程；以后每次抓取脚本通过本机 Unix socket 复用它们。首次加载仍需时间，已预热的后续调用不再重复加载。

恢复原来每次任务独立进程的方式：

```bash
./graspgenx-pick --execute --auto-observe --planning-timeout 120 --no-persistent-workers
```

常驻进程会保留显存。需要释放给其他任务时显式停止选定服务；默认停止命令只处理 GraspGenX 和 cuRobo：

```bash
.venv/bin/python scripts/stop_persistent_workers.py
# 视觉服务也由自己使用时，可另行停止：
.venv/bin/python scripts/stop_persistent_workers.py --name vision
```

服务日志在 `runtime/grasp/persistent/{vision,graspgenx,curobo}.worker.log`，`.json` 文件记录进程和环境命令；各次 `graspgenx/report.json`、`curobo/reachability.json` 及规划报告也记录实际 worker PID。更新服务代码、切换模型环境后应显式停止再预热。请求仍沿用原取消检查和时间预算；取消请求不执行后续运动，已开始的纯计算结果会被丢弃。

## 2026-10-23：闭爪扫掠与精确网格查询迁移到 CUDA

默认启用 `--gpu-collision`。正常 GraspGenX + cuRobo 抓瓶流程的候选端点、整段接近、闭爪预测与扫掠、带瓶提起，以及已有的实测到位/提起碰撞回调，均使用同一常驻 worker 中的 CUDA 查询。

`scripts/gpu_mesh_collision.py` 使用原始 STL 三角形、原 SRDF 自碰撞排除关系、解析瓶体圆柱和相机盒体；窄相位采用 float64 的凸体距离与三角形分离轴计算。没有以碰撞球或凸包替换原网格。宽相位的向外舍入仅扩展待检查三角形集合，最终距离与相交判定使用原几何。

沿用原有 1 mm 闭爪采样、双指接触条件、物体与相机净空、桌面要求、力矩阈值、运动速度和回调触发位置。规划时、实际到位时原本存在的不同半径余量分别保持原值。原 FCL 实现保留为显式回退。

固定同一份现场的 1026 个模型候选，预热后交错运行两次 FCL、两次 CUDA，选中同一个抓取姿态：

| 完整规划，含可达性、轨迹、闭爪与带瓶提起验收 | 两次中位耗时 |
| --- | ---: |
| 上一版 GPU FK + FCL 网格查询 | 4.55 s |
| GPU FK + CUDA 网格/距离/闭爪查询 | 1.42 s |

减少约 3.13 s（69%）；单次 GPU 闭爪扫掠约 0.02–0.03 s。CUDA 两轮将主进程 `fcl.distance` / `fcl.collide` 替换为立即抛错的探针，完整规划仍通过，确认没有退回 FCL 查询。记录：`results/gpu_collision_migration/fixed_candidate_comparison/comparison.json`。

验证包括三份历史现场、596 次 FCL/CUDA 碰撞判定（含 24 次自碰撞样本）、六组完整闭爪扫掠，所有通过/拒绝结果一致。距离数值存在求解器精度差异，本组与 FCL 比较的最大距离差约 0.0153 mm。相机盒体与圆柱的 34 组独立凸优化参考验证误差小于 `7e-13 m`；实际 CUDA 测试覆盖 2/3/7.5 mm 原阈值两侧、接触、微小 STL 面片和共面三角形。354 项相关回归、5 项实际 CUDA 内核测试通过。全部是离线计算，没有连接相机或 CAN。

升级服务后可按原命令执行：

```bash
cd "/home/user/Eye in hand"
.venv/bin/python scripts/stop_persistent_workers.py --name curobo
.venv/bin/python scripts/warmup_grasp_workers.py \
  --replay-run results/user_samples/20261023_152537_bottle
./graspgenx-pick --execute --auto-observe --planning-timeout 120
```

本次已完成服务升级和预热，随后用正式离线入口重新推理：GraspGenX 0.40 s、完整规划 1.52 s、模型初始化 0 s。几何/网格/闭爪和轨迹规划复用 worker PID `1794613`，记录在 `results/gpu_collision_migration/full_resident_ready/plan.json`。

快速恢复上一版的 FCL 碰撞与闭爪检查，保留 GPU 提起逆解、FK 和距离投影计算：

```bash
./graspgenx-pick --execute --auto-observe --planning-timeout 120 --no-gpu-collision
```

`--no-gpu-geometry` 继续关闭该 GPU 几何后端。`plan.json.gpu_geometry.exact_mesh_contacts`、`lift_route.mesh_collision_backend` 为 `warp_mesh_float64` 时使用 CUDA 原网格查询，FCL 回退时为 `FCL`。每轮 `curobo/gpu_geometry_report.json` 追加闭爪调用和耗时。

修改前标签 `before-gpu-collision-20261023-162600` 指向 `b38cd04`；Git bundle、源码与原有工作区补丁在 `/home/user/Eye_in_hand_backups/before_gpu_collision_20261023-162600/`。用户配置、放置标点、调度器和 CPU 视觉后备保持原样。

## 2026-10-23 常驻复用验证

原实机记录 `20261022_191046_bottle` 中，`recognition_total_seconds=5.65` 是采集后的识别调用时间，之前约 4.20 秒的稳定帧采集不在这 5.65 秒内。网络内部报时 0.82 秒、几何阶段 0.49 秒；其余约 4.33 秒包含冷启动、加载和读写，旧日志不能精确拆分。现已增加网络往返、模型加载、图像绘制、掩膜读取、三帧保存和纯几何拟合计时。

用同一保存帧沿用分割结果、仅测文件读写及几何，合计约 0.53 秒，其中三帧拟合约 0.26 秒。此数不含神经网络推理，记录位于 `results/perception_profile/cached_segmentation_20261023_113818/profile.json`。

实际 GPU 服务验证：

| 项目 | 首次/原记录 | 常驻后一次测量 |
| --- | ---: | ---: |
| 视觉请求往返，含启动和加载 | 5.23 s | 0.22 s，同一模型 PID |
| GraspGenX 生成调用，含启动/加载 | 6.17 s | 0.39 s，模型加载时间为 0 |
| cuRobo 模型初始化及预热 | 3.12 s | 0 s |
| 同一 10 月 22 日存档的生成＋完整规划验收 | 原记录 17.82 s | 6.15 s |

最后一行不包含视觉识别、稳定帧采集、张爪或机械臂运动；完整规划继续包含原网格、闭爪、桌面净空和 40 mm 提起验收。另一份不同位置、不同瓶径的存档生成＋规划约 7.30 秒，也通过原验收。通过记录：`results/graspgenx_replay/persistent_full_20261023_a/plan.json`、`persistent_full_20261023_b/plan.json`。两次使用同一生成器 PID `1518867` 和规划器 PID `1519086`，规划器初始化耗时均为 0；这确认复用了实例，并为不同场景更新了碰撞几何。

`warmup_grasp_workers.py` 的第二次调用约 0.80 秒只代表预热请求和前 40 个姿态的可达性计算，不能当作完整抓取规划时间。预热原始记录在 `results/worker_warmup/persistent_cold_20261023/warmup.json`、`persistent_warm_20261023/warmup.json`。

常驻只缓存模型与规划器：每次使用本轮图像、点云、关节状态和目标；目标半径/高度变化时清理 cuRobo 同名网格缓存，标定/机器人描述变化时重建规划器。任务关闭不会杀掉服务，两个客户端并发启动只创建一个服务。没有改动碰撞余量、闭爪判据、运动速度和到位验收。

本次 248 项相关回归全部通过，覆盖跨客户端复用、并发启动、取消/超时后的响应隔离、进程退出重启、场景更新和原有抓取执行行为。额外验证了现场已有 CPU 视觉后备在两种显存暂停响应下仍能工作。

另一个任务的视觉显存暂停及 CPU 后备安排继续保留。GPU 空闲期间完成上述验证后，本次创建的 GraspGenX/cuRobo 服务已用停止命令释放；再次使用时在显存可用后执行预热。

只识别和规划，不执行运动或夹爪命令：

```bash
./graspgenx-pick --planning-timeout 120
```

参数可用于调整候选搜索量：

```bash
# 默认：扩散采样 200，判别器门限 0.7，可达性和原端点检查后保留 Top 50。
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --graspgenx-num-grasps 200 --graspgenx-topk 50 --graspgenx-threshold 0.7

# 显式使用 CPU 规划；仍使用收敛后的候选。
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --motion-planner native
```

`--graspgenx-threshold -1` 可关闭模型分数门限。GPU 模式中 Top-K 用于已经通过可达性和原端点碰撞检查的姿态，默认最多 50 个目标进入轨迹规划。`--graspgenx-topk 0` 可关闭该数量上限。CPU 模式仍按模型分数预先保留 50 个原始姿态，对称展开后最多 100 个。

## 本次失败原因和修复

`20261020_121637_bottle` 和 `20261020_121713_bottle` 两次均在 cuRobo 的目标 IK 阶段返回 `Goalset planning returned None.`，没有进入原有 CPU 抓取验收。旧提示“没有找到通过现有验收的抓取路径”未区分这两个阶段。

旧流程先截取模型 Top 50，再检查 PiPER 的工作空间和关节限位。瓶身侧面水平抓取在模型中分数较高，但当前瓶子的位置需要更合适的俯角和夹持高度。这两次留下的候选都没有有效的 GPU 抓取逆解。仅取消 Top-K、增加候选仍然失败。

现在把可达性筛选放到 Top-K 前，并在瓶子任务的 GraspMoE 候选池中增加 `bottle_prior` 分支：沿用当前已验证的实测瓶身高度、俯角和朝向生成姿态，转换到 GraspGenX 夹爪根坐标后，由同一预训练判别器重新评分，同样执行 0.7 分数门限。最终选中来源明确记录为 `grasp_proposal.branch=bottle_prior`、`diff` 或 `obb`。

此外，多目标搜索失败后不会直接丢弃整批已证实可达的姿态，而会尝试 cuRobo 单目标规划及其图搜索重试。原来的总时间预算仍然有效。

## 处理流程

1. 现有 RGB-D 识别、分割和瓶身拟合。
2. GraspGenX 扩散、OBB 和实测瓶身姿态统一评分，应用原有分数门限；此时保留完整候选池。
3. 沿用现有瓶身高度范围，用独立的 cuRobo 批量 IK 同时检查每个目标的抓取位和预抓取位。每批 40 个独立问题；尾批补齐到固定尺寸，避免当前上游版本未补齐 `JointState.jerk` 的问题。仅返回实际输入条目。
4. 对可达目标按原规则执行 CUDA 精确网格端点碰撞检查（回退模式为 FCL），然后按模型分数保留 Top-K，组成每批最多 40 个目标的 goalset。调用 cuRobo `MotionPlanner.plan_grasp()`，使用 GPU IK、碰撞查询和轨迹优化生成接近与夹取曲线。已选抓取失败时保留同批其他目标；整个 goalset 失败时逐一重试已知可达目标。
5. 对 GPU 选中的路径执行原有碰撞、20 mm 桌面净空、闭爪几何及带瓶提起验收；不再对几千个候选逐一运行 SciPy 预抓取/抓取 IK。
6. 按现有 25 Hz、18% 默认速度的固定时间下发方式跟随 GPU 曲线，到位验收保持原流程。没有把 GPU 曲线丢弃后改走起终点直线。

GPU 轨迹规划范围是接近和夹取。40 mm 提起的运动方式和路径规则沿用原流程，提起逆解及轨迹 FK/离桌距离计算现在默认使用下述 CUDA 实现。闭爪、固定转运/释放标点及回零沿用原代码。没有新增运动保护、暂停恢复、净空余量或夹持阈值，没有放宽验收条件。本次没有修改用户的瓶子配置及放置标点。

## 2026-10-23 第一阶段：提起逆解与批量几何计算迁移到 CUDA

第一阶段 `b38cd04` 默认启用 `--gpu-geometry`，保留 FCL 查询；当前可用 `--no-gpu-collision` 恢复该组合。提起逆解、候选端点和接近/提起轨迹各点的正运动学、机器人网格最低高度、双指离桌距离、带瓶倾斜圆柱最低点都在已有 cuRobo worker 内使用 PyTorch CUDA 计算，没有增加常驻进程。

该部分使用现有标定的 SDK modified-DH 和原 FCL Scene 的 URDF 坐标约定，采用 float64。提起 IK 使用当前抓取关节角作为初值的阻尼 Newton 求解，保留原有 0.5 mm / 0.5° 收敛验收。它不依赖 cuRobo 的碰撞球近似替换原精确网格；FCL 的网格/圆柱/相机盒体碰撞和距离查询继续执行，直接消费 GPU 已计算的变换及桌面距离，避免再次逐点做 CPU FK 和顶点变换。闭爪扫掠、实时反馈检查、运动速度、轨迹下发方式和全部原有阈值保持原规则。

规划阶段和开始闭爪前都使用新的 GPU 提起求解，后者仍从现场实测抓取关节角重新计算。去掉了 GPU 模式下随即被覆盖的重复 CPU 提起 IK。提起路径仍按原来的 endpoint/synchronized/staged 模式及 0.25° 采样间距验收。

相同的 1026 个存档抓取候选，在预热后交错运行两次 CPU 几何、两次 GPU 几何，选中抓取姿态完全相同：

| 完整规划阶段，不含视觉、GraspGenX 推理和实际运动 | 两次中位耗时 |
| --- | ---: |
| 原 CPU 几何计算 | 6.99 s |
| GPU 几何计算 | 4.69 s |

该组记录中减少约 2.29 s（33%）。GPU 数值计算累计约 0.02–0.03 s，含请求传输和返回解析约 0.06–0.08 s，其余仍包含 cuRobo 筛选/轨迹规划和精确网格验收。结果在 `results/gpu_lift_migration/fixed_candidate_benchmark_idle/comparison.json`；这是离线完整规划耗时，不是实机观察位到抓取成功耗时。

三份历史抓取记录、250 组姿态/开口组合的 500 次精确碰撞判定全部一致，同时覆盖通过和拒绝。FK/离桌距离误差在 `1e-12` 内，12 个提起逆解与原 CPU 结果的最大关节角差小于 `0.000001°`。另核对了包含 180° 旋转的 196 个旋转向量案例。349 项相关回归通过。本次没有连接相机或 CAN，也没有驱动机械臂。

升级后需重新启动一次旧 cuRobo worker，以加载新增的请求接口；GraspGenX 和视觉服务可以继续复用：

```bash
cd "/home/user/Eye in hand"
.venv/bin/python scripts/stop_persistent_workers.py --name curobo
.venv/bin/python scripts/warmup_grasp_workers.py \
  --replay-run results/user_samples/20261023_152537_bottle
./graspgenx-pick --execute --auto-observe --planning-timeout 120
```

本次升级期间已完成上述重启和预热。随后通过正式离线入口重新运行 GraspGenX 和完整 GPU 规划，推理 0.41 s、规划 5.01 s，模型初始化为 0；运动规划和新增几何计算复用同一 worker PID `1739008`。记录在 `results/gpu_lift_migration/full_resident_replay/plan.json`，该次重新推理生成 1006 个候选，独立于上面固定 1026 个候选的耗时对比。

快速恢复这次迁移前的 CPU 几何计算，保留 GraspGenX、cuRobo 轨迹规划及常驻复用：

```bash
./graspgenx-pick --execute --auto-observe --planning-timeout 120 --no-gpu-geometry
```

`plan.json` 的 `gpu_geometry` 和 `lift_route.gpu_lift_ik` 记录 GPU 计算耗时、姿态数和提起逆解误差；完整执行的累计调用记录在 `curobo/gpu_geometry_report.json`。离线重放脚本也支持 `--no-gpu-geometry` 对比。

迁移前标签为 `before-gpu-lift-20261023-155228`（`1c394f4`），Git bundle、HEAD 源码、原有工作区补丁和所涉及文件副本在 `/home/user/Eye_in_hand_backups/before_gpu_lift_20261023-155228/`。用户当时未提交的配置、标点、调度器和视觉 CPU 后备均保留原样。

## PiPER 模型与独立环境

- cuRobo 环境：`/home/user/piper-curobo-lab/.venv`。
- 源码：`https://github.com/NVlabs/curobo`，固定修订 `78fd485fa82d9b9a063fb4985e371814587e666a`。
- 保持机器人 `.venv`、视觉 `.vision-venv` 和 GraspGenX `.venv` 不变；规划环境通过 `.pth` 读取已有 PyTorch 依赖，其新增包单独安装。
- 使用现有标定的 modified-DH 参数与关节零偏生成 URDF，反馈角直接作为规划器关节角，不写电机零点。
- 碰撞球由 cuRobo 对现有机器人网格拟合，腕部相机使用原有外壳尺寸和手眼外参。GPU 球模型用于上游规划；候选及选中路径另按原规则经过 CUDA 原网格查询，显式回退时使用 FCL。
- 模型缓存位于 `runtime/grasp/curobo/`，安装版本清单位于 `/home/user/piper-curobo-lab/installation.json` 和 `requirements-verified.txt`。
- 如需重建该独立环境，运行 `./scripts/setup_curobo.sh`；脚本不会升级原有运行环境。

GPU 进程默认跨多次抓取命令复用；关闭常驻选项时仍在本次规划的多个目标集合之间复用。首次编译在本机测得约 24 秒；后续冷进程初始化及预热约 3 秒，常驻同一模型时为 0。模型生成、规划初始化、GPU 求解和 CPU 验收应分别看日志，不能将单次 GPU 求解时间当作整个抓取流程耗时。

## 离线验证

- 生成 URDF 与现有标定模型的 32 个姿态核对通过；实际 GPU FK 与现有模型的最大矩阵元素误差约 `3.94e-7`。
- 将一份此前通过的抓取目标送入真实 GPU，单次接近/夹取规划约 `0.28` 秒，随后通过现有 CPU 验收。完整记录：`results/curobo_acceptance_smoke/20261020_114858/plan.json`。
- 本次对刚才两份失败现场重新执行真实 GraspGenX 推理、真实 GPU 筛选和规划，并通过原有 CPU 完整验收：

| 保存现场 | 模型评分后的姿态数 | 瓶身范围内 | 抓取和预抓取均可达 | 原端点检查后 | 规划阶段 | 推理加规划 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261020_121713_bottle` | 692 | 388 | 15 | 10 | 9.76 s | 15.58 s |
| `20261020_121637_bottle` | 976 | 616 | 34 | 21 | 12.88 s | 18.91 s |

两次实际 GPU 轨迹求解累计分别为 0.48 s、0.71 s；GPU 初始化、可达性筛选和 CPU 原有验收计入表中规划时间。通过记录分别为 `results/graspgenx_replay/curobo_fix_121713/plan.json`、`results/graspgenx_replay/curobo_fix_121637/plan.json`。这两份选中来源均为 `bottle_prior`，判别器分数分别约 0.718、0.745。实际接近路径最小指尖桌面净空分别约 91.3 mm、91.6 mm，相机瓶体净空分别约 11.9 mm、8.1 mm。

- 新增回归覆盖“先可达后 Top-K”、原网格端点剔除、已知可达目标的单目标重试、失败阶段提示，以及瓶身分支必须经过真实模型评分和同一门限；原有 GPU 曲线下发、桌面净空和原生入口测试继续保留。
- 本次针对候选收敛、规划预算、原运动模式、双指夹持、开口、桌面碰撞、ACT 兼容性、视野和高度策略运行的 202 项回归全部通过。
- 没有连接相机或 CAN、没有实际驱动机械臂。实机效果由本次试跑确认。

离线重放命令：

```bash
cd "/home/user/Eye in hand"
.venv/bin/python scripts/graspgenx_bridge.py \
  --replay-run results/user_samples/20261020_121713_bottle
```

每次任务的 `graspgenx/report.json` 记录候选池及各分支数量与推理时间；`curobo/reachability.json` 记录每个目标的抓取/预抓取逆解、误差和关节角；`curobo/candidate_selection.json` 记录筛选数量及原端点碰撞拒绝原因；`curobo/planning_report.json` 记录 GPU 目标集合、失败阶段与完整验收拒绝原因。`curobo/worker.log` 记录 GPU 启动和错误。选中路径保存在原有 `plan.json` 的 `approach_route` 中。

## 回溯

常驻改造前的固定标签为 `persistent-workers-before-20261022-194328`；独立 Git bundle、源码和原有工作区补丁在 `/home/user/Eye_in_hand_backups/before_persistent_workers_20261022-194328/`。继续工作前又在 `/home/user/Eye_in_hand_backups/persistent_in_progress_20261023-113053/` 保存了当时已有修改，包括其他任务添加的 CPU 视觉后备及用户标点代码。最快的运行方式回退是使用 `--no-persistent-workers`，无需恢复或覆盖用户配置文件。

本次修复前固定标签为 `curobo-before-fix-20261020-122029`。独立备份 `/home/user/Eye_in_hand_backups/before_curobo_fix_20261020-122029/` 包含可验证 Git bundle、修改前工作目录中所有已跟踪源码、原有未提交补丁以及规划模型缓存。`working_source.tar.gz` 保留了用户当时尚未提交的瓶子配置、放置标点和抓袋修改。

要恢复修复前的集成代码，同时保留用户配置和抓袋修改，可运行：

```bash
cd "/home/user/Eye in hand"
git restore --source=curobo-before-fix-20261020-122029 -- \
  scripts/curobo_bridge.py scripts/curobo_worker.py \
  scripts/graspgenx_bridge.py scripts/graspgenx_worker.py \
  examples/piper_samples/bottle_pick.py \
  tests/test_curobo_planning.py tests/test_graspgenx_integration.py \
  docs/graspgenx_curobo_20261020.md
```

此前的 CPU 版固定标签为：

```bash
git switch --detach graspgenx-cpu-before-curobo-20261020-113712
```

不含 GraspGenX 的原始稳定抓瓶版本仍为：

```bash
git switch --detach bottle-robust-before-graspgenx-20261020-110422
```

独立备份在 `/home/user/Eye_in_hand_backups/before_curobo_20261020-113712/`，含 Git bundle、源码、工作区补丁及修改前已有文件的副本。本次开始时工作区已有抓袋配置、文档、测试的修改，未纳入本次 GPU 提交；切换版本时应保留这些修改，不使用 `reset --hard` 或 `clean`。
