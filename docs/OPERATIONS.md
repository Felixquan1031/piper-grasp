# PiPER + Orbbec Gemini 305g Eye-in-Hand 标定与抓放工具箱

> 本文件是详细操作手册（由原 README 迁入），覆盖设备安装、手眼标定、桌面程序、双相机录制与常见问题。项目概览见根目录 [README.md](../README.md)，当前状态见 [STATUS.md](STATUS.md)。

> **公开版说明**：本仓库已脱敏，本机用户名、内网 IP、主机名和设备序列号均已替换为占位符；`results/` 中保留了部分脱敏后的实机图像、点云、标定与离线结果。

> **桌面抓取程序已安装：PiPER 视觉抓取。** 双击桌面图标即可打开实时画面和抓取控制。当前支持已验证安装下的贴纸圆柱罐，操作步骤、助手接口及测试范围见 [桌面程序使用说明](视觉抓取桌面程序使用说明.md)。
>
> **独立相机小窗口：aobi。** 运行 `./aobi`，支持实时预览、置顶和截图，详见 [aobi 使用说明](aobi使用说明.md)。

> **2026-09-11 优化更新**：加入碰撞模型缓存、自适应稳定等待、饮料瓶尺寸/抓放路径预览和固定放置点保存；69 项离线测试通过。新瓶型与 place 尚未实机验收，当前不执行其预览路径。详见 [优化记录与开源方案比较](视觉抓取优化与开源方案调研.md)。

> **三类版本已接入桌面程序**：外卖袋提手、水瓶、包装袋的网络识别/分割、三维候选与非接触小步验证；放置位置可变，姿态单独指定。新三类闭爪/搬放尚未启用，先按 [三类物体实机验证步骤](三类物体实机验证步骤.md) 验收。完整目标见 [三类物体抓放方案](三类物体抓放需求与方案.md)。


本项目用于 **相机刚性安装在 PiPER 机械臂末端** 的 Eye-in-Hand（眼在手上）场景，覆盖：设备诊断 → 生成标定板 → 同步采集图像与机械臂位姿 → 多算法手眼标定 → 独立验证 → RGB-D 点击抓放。

水瓶 ACT 的第一阶段已提供接近段采集与本地训练入口。执行原抓瓶命令时加 `--record-act-approach` 可采集成功轨迹，操作和训练命令见 [水瓶 ACT 说明](bottle_act.md)。当前仍使用原控制流程，模型训练后不会自动接管机械臂。

> **本机实测（2026-09-09）**：PiPER CAN 适配器 `1d50:606f` 已识别，`can0` 为 1 Mbps 并持续收到反馈；Gemini 305g 已识别为 `2bc5:0842`、USB3.2、固件 `1.0.70`。安装官方 udev 规则后，Orbbec SDK 可同步读取 `848×530` Color 与 Depth。虚拟环境和 SDK 已安装完成。

## 1. 正确的安装结构

```text
PiPER base ──> gripper/J6 ──刚性连接──> Gemini 305g
                                           │
                                           └──观察──> 固定在工作台上的 ChArUco 板

标定结果：T_gripper_camera（把 camera 坐标变换到 gripper/J6 坐标）
```

标定期间必须满足：

- 305g 与 J6 的安装绝不能松动；
- PiPER 黑色底板必须用螺栓或刚性夹具锁紧在工作台，不能仅靠自重放置；
- ChArUco 板固定在桌面/工装上，绝不能跟随机械臂移动；
- 每次采样时机械臂必须完全静止；
- 相机、夹爪或转接板一旦重新安装，就必须重新标定。

## 2. 305g 接入

这台 305g 已实测可经辅助 USB-C/USB3.2 在当前 x86 电脑输出同步 RGB-D。新机器第一次使用时安装 udev 规则：

```bash
sudo sh .venv/lib/python3.10/site-packages/pyorbbecsdk/shared/install_udev_rules.sh
# 若仍是旧权限，拔插相机后重试
```

305g 也支持 GMSL2 部署。官方典型链路为 305g（FAKRA）→ GMSL2 解串器 → Jetson CSI → `/dev/video*` → Orbbec SDK。若以后切换到 Jetson/GMSL2，应按[奥比中光 G300 驱动指南](https://github.com/orbbec/MIPI_Camera_Platform_Driver/blob/main/doc/Orbbec_G300_Series_GMSL_Camera_Driver_Quick_Start_Guide.md)安装与 JetPack、内核和解串器匹配的驱动，并重新验证内参与手眼外参。

### RealSense D435i 独立实时预览

2026-10-25 已在本机验证 D435i（序列号 `YOUR_REALSENSE_SERIAL`、USB 3.2、固件 `5.17.3.10`）可同时输出 `640×480 @ 30 FPS` 彩色与深度。
使用[官方 Python SDK](https://github.com/realsenseai/librealsense/tree/master/wrappers/python)，不替换原有 Gemini 305g 配置或标定，不连接 CAN，也不移动机械臂：

```bash
.venv/bin/python -m pip install pyrealsense2==2.59.1.11053
.venv/bin/python scripts/realsense_live_view.py --serial YOUR_REALSENSE_SERIAL --port 8766
```

打开 <http://127.0.0.1:8766> 查看实时彩色和深度伪彩；帧率、帧计数、数据新鲜度与连接状态自动更新。
页面仅监听本机，不上传或录制图像；断流时隐藏旧画面，设备重连后自动恢复。深度为原始视角，**未与 RGB 对齐，不能直接套用原 Orbbec 的内参或手眼标定**。
点击“停止相机”或在启动终端按 `Ctrl+C` 即可退出并释放设备。

### RealSense + Orbbec 双相机小窗口

运行 `./realsense-view` 会打开同一个桌面小窗口，启动或复用 RealSense D435i 与奥比中光 Gemini 305g；运行 `./realsense-view --camera orbbec` 可优先显示奥比画面。
“当前画面”下拉框可随时调取任意一台相机；每台相机都有独立的“关闭相机 / 开启相机”按钮。切换画面不会关闭另一台，两台可同时采集。
两台均支持彩色 / 深度伪彩 / 并排（快捷键 `1` / `2` / `3`），窗口支持拖动、缩放、置顶；截图按钮或 `Ctrl+S` 会保存当前选定相机与模式到 `results/realsense/` 或 `results/orbbec/`。

- RealSense 开关只控制本机 RealSense 采集服务及其共享网页画面，不影响奥比相机。
- 奥比开关复用本项目 `camera` 常驻 RGB-D worker，不另开 USB 连接；关闭会退出此 worker 并等待设备释放，不影响 RealSense。
- **奥比采集与抓取程序共用，抓取期间不要关闭。** 窗口在关闭奥比前会提示确认；不会接管或强杀其他程序、ROS、OrbbecViewer 占用的相机。
- 原始帧的时间戳用于检查新鲜度，断流或关闭后不显示残留旧图；两台的内参与手眼标定不会互相套用，不发送任何机械臂运动指令。

关闭小窗口或按 `Esc` 只退出预览读者，两台采集服务保持各自状态。彻底停止 RealSense 可用 `systemctl --user stop realsense-live-view`，停止奥比可用 `.venv/bin/python scripts/stop_persistent_workers.py --name camera`。

### 抓袋全流程双相机记录

先在 `./realsense-view` 中开启两台相机，原交接命令不变：

```bash
cd "/home/user/Eye in hand" &&
scheduler_runner_as2w_20261019/.venv/bin/python \
  scheduler_runner_as2w_20261019/handoff_waiting_bag.py
```

- 启动抓袋任务前，先确认头部 RealSense **独立彩色 RGB**、腕部 Orbbec RGB 和六轴/夹爪 CAN 反馈可配对并写盘；采集预检失败时不提交新抓取任务。采集复用两台常驻相机，不另开 USB 连接，不改变抓取参数。
- 默认目标频率 **10 Hz**，按主机时间戳做最近邻配对；保留各源时间戳及偏差，拒收过期超过 350 ms 或配对跨度超过 120 ms 的样本。这是**软件同步，不是硬件曝光同步**，不保证两台快门同时曝光。
- 交接确认后命令不会立即退出，继续记录转运、释放、退出和回零。仅当**本单**成功结束、结果为 `home.status=zero_reached`，且新鲜六轴反馈均在零位 ±0.3° 内，才正常结束采集；不会因开始时就在零位而提前停录。
- 袋子释放后不再只发送路径1终点：保持去程不变，记录本单路径1→释放点的六轴反馈，张爪后沿该折线反向跟随回到路径1，再执行原回零。没有额外抬高或另规划捷径；返回中保留通信、驱动、停止请求、跟随停滞和张爪反馈检查。相关轨迹保存在本单 `results/user_samples/<run>/placement_outbound_path.json`、`placement_return_plan.json` 和 `placement_return_result.json`。
- 路径1（去程和返程）不再以六轴目标误差 ±0.3° 判定通过，也不为修正该误差重发目标；仍等待新鲜反馈证明运动发生并停稳，不立即连发下一段。原路返回以本单实际离开路径1时的角度为终点，不补走名义路径1修正尾段。路径2释放、回零和安全检查不变。
- **J5 正向规划硬上限为 +50°，不是绝对值50°。**抓袋的观察/接近/夹持/抬升、放置目标和原路返回均检查；AS2W 放置 IK 的搜索边界同样收紧，保留原有各关节余量。超限旧计划拒绝交接，无可行解则停止，不直接把旧关节角截到50°。通用模型、原负向限位及停止保持策略不变；旧采集数据不改写，训练前应按新约束复核。
- 输出到 `results/dual_camera_episodes/<time>_bag_<id>/`：`images/head/` 和 `images/wrist/` 为原尺寸 JPEG；`samples.jsonl` 保存配对索引、时间戳、关节弧度和夹爪反馈；`can_frames.jsonl` 保存被动观察到的反馈/控制报文，`phase_events.jsonl` 保存任务阶段，`binding.json`/`episode.json` 保存本单绑定和质量结果。**本版记录 RGB，不保存原始深度。**
- 异常、Ctrl+C、超时、长于 0.5 秒的连续缺帧或接续已有任务都会保留文件并标记 `incomplete`，不当成完整成功示范。采集程序只收 CAN，不发运动/停止/回零命令；退出采集不等于取消已启动的机械臂任务，两台预览服务也不会关闭。
- `completed` 仅表示本单正常回零且采集质量通过，不代表视觉上已确认袋子落筐。`training_ready=false`；用于 ACT 前仍须人工审核、截取任务区间、统一采样并转换动作标签，不能直接把稀疏 CAN 目标当作逐帧动作。

只检查录制链路、不 SSH 到狗、不启动机械臂，可在原命令末尾加 `--record-check`，录约两秒后结束；自检文件标为 `incomplete`，不会混入成功示范。`--pose-only` 仍只读狗位姿，不启动采集。采集依赖项目根目录 `.venv` 的 OpenCV/NumPy/python-can；交接仍使用原 runner 虚拟环境。旧的头部预览服务需在无抓取任务时重启一次以加载 `/color.jpg` 接口。

### 抓瓶全流程双相机记录与原路返回

先在 `./realsense-view` 中开启头部 RealSense 和腕部 Orbbec，确认机械狗定位有效、筐及机械臂周围安全，再执行（**会实际抓取和运动**）：

```bash
cd "/home/user/Eye in hand" &&
scheduler_runner_as2w_20261019/.venv/bin/python \
  scheduler_runner_as2w_20261019/handoff_waiting_bottle.py
```

- 复用现有抓瓶、AS2W 定位交接及双相机采集链路；提交抓瓶前先通过 RGB/被动 CAN 录制预检。默认 10 Hz 软件时间戳配对，原始深度不录制；抓瓶和抓袋互斥，不能同时启动两单。
- 去程仍为原抓瓶流程。路径1→本单释放点的实际六轴反馈另存为 `placement_outbound_path.json`；**释放后保持张爪，反向跟随本次反馈轨迹返回路径1，再执行原回零**，不是只发送路径1终点。返程失败不会跳过路径1直接回零；轨迹不足、采样间断或 J5 超过 +50° 时不会释放。
- 抓瓶同样取消路径1去程/返程的 ±0.3° 角度精度门槛，只等运动完成并停稳；原路返回到本单实际出发点，不补名义路径1修正。释放点、六轴零位、夹爪与通信/驱动保护仍按原规则验收。
- 仅在本单最终抓瓶结果、反向返回成功、回零结果均确认，且新鲜六轴反馈在零位 ±0.3° 内后结束采集。读取的是最终 `transfer_release.homing`，不会把初始零位或中间释放结果误认为整单完成。
- 数据单独写入 `results/dual_camera_episodes/<time>_bottle_<id>/`，文件结构和质量规则同抓袋；绑定与元数据标记 `grasp_bottle`/`bottle`，不混用袋子任务。`completed` 不代表已视觉确认落筐，`training_ready=false`。
- 末尾加 `--record-check` 可只录约两秒自检，不读取狗位姿、不启动机械臂；加 `--pose-only` 只读定位、不采集。异常或 `Ctrl+C` 保留不完整数据，但**不等于停止机械臂**，也不会关闭两台相机服务。

新交接入口自动启用 `bottle_transfer.return_via_placement_trace=true`；原有独立抓瓶命令的默认返程策略保持不变。这是全流程原始数据采集，区别于下面 [水瓶 ACT 接近段采集](bottle_act.md)；旧接近段整理器不能直接处理这批双相机数据。

## 3. 安装与诊断

当前机器已经安装；其他机器运行：

```bash
cd "/home/user/Eye in  hand"
chmod +x scripts/setup.sh scripts/test.sh
./scripts/setup.sh
source .venv/bin/activate
```

SDK 包括：`piper-sdk`、`pyorbbecsdk2`、`opencv-contrib-python`、NumPy、SciPy 和 PyYAML。运行只读诊断（不会使能或移动机械臂）：

```bash
eih-tool diagnose --can can0
```

期望结果：

- `can0` 为 `UP`、`ERROR-ACTIVE`、bitrate `1000000`；
- PiPER 能读取稳定末端位姿；
- Orbbec 能同时读取 Color 和 Depth；
- 固件显示 `1.0.70`。

运行离线测试：

```bash
./scripts/test.sh
```

`eth-tool` 仍作为旧命令兼容别名；新说明统一使用 `eih-tool`。

## 4. 制作并固定 ChArUco 板

```bash
eih-tool board \
  --config configs/example.yaml \
  --output assets/charuco_12x9_reference.png
```

配置已按照片中的 calib.io 实物板设置为 **12×9 方格、Checker 15 mm、Marker 11 mm、ArUco 4×4**。照片中 54 个 marker（ID 0–53）和全部 88 个 ChArUco 内角点均已由 `DICT_4X4_100` 正确识别。`board` 命令生成的文件只作为匹配参考，你可以直接使用现有实物板。使用前：

1. 选择“实际大小/100%”，关闭“适合页面”；
2. 实测黑白区域应约为 **180 × 135 mm**；
3. 用卡尺测量多个方格并取平均。如果不是 15.00 mm，把实测边长写入 `board.square_length_m`，同时把 marker 实测值写入 `marker_length_m`；
4. 平整固定在铝板、亚克力板等刚性平面上；照片里的透明覆盖层反光较明显，优先去掉可移除的亮膜，或改用漫射照明并避开灯带反射；
5. 将板固定在工作台，不能拿在手里，也不能装在机械臂末端。

## 5. 配置和采集

```bash
cp configs/example.yaml configs/my_setup.yaml
eih-tool capture \
  --config configs/my_setup.yaml \
  --session data/calib_01
```

窗口操作：空格保存，`Q`/`Esc` 结束。采集程序只读机器人反馈，不使能、不驱动机械臂；请用示教器或已验证的低速程序摆姿态。

启动采集窗口前完成 CAN 激活。窗口打开后不要再点击 PiPER GUI 的 `Activate CAN Port`、`Reset` 或重新初始化 `can0`，否则已建立的 CAN socket 会失效。工具会检查末端与关节反馈时间戳是否持续更新，陈旧反馈将被拒绝。

建议采集 20–25 个有效姿态：

- 板分别出现在画面中央、四角、近处和远处；
- J6 围绕不同轴有充分旋转，建议各方向形成约 15–35° 的差异；
- 不要只平移，也不要所有旋转轴平行；
- 保证标定板清晰、完整可见，避免反光和运动模糊；
- 单帧重投影误差最好 `< 1.0 px`，工具会拒绝超过配置阈值 `1.5 px` 的样本；
- 相机线缆要留足余量，避免拉扯相机支架或进入关节/夹爪运动区。

每个样本会保存原图、时间、PiPER `T_base_gripper` 和检测质量。PiPER SDK 原始位置单位为 `0.001 mm`、角度为 `0.001°`，本工具在接口边界统一换算为米和度。新版还会同时保存六个关节反馈、SDK 正运动学位姿，供异常数据复核。当前实机控制器末端反馈与 `dh_is_offset: 0` 相符。

正式采集前可先做一轮不移动机械臂的检测检查：

```bash
eih-tool check-board \
  --config configs/my_setup.yaml \
  --frames 20 \
  --save results/board_preflight.png
```

当前实测姿态得到 73/88 个角点、重投影误差约 `0.165 px`、相机到板约 `0.242 m`，已经满足采集条件。

## 6. 计算 Eye-in-Hand 外参

```bash
mkdir -p results
eih-tool calibrate \
  --session data/calib_01 \
  --output results/eye_in_hand.yaml
```

工具比较 Tsai、Park、Horaud、Andreff、Daniilidis 五种算法，输出：

```text
p_gripper = T_gripper_camera · p_camera
```

同时输出逆变换 `T_camera_gripper`。程序根据“固定标定板在机械臂 base 中最稳定”选择结果：

```text
T_base_target(i)
  = T_base_gripper(i) · T_gripper_camera · T_camera_target(i)
```

2026-09-11 复核发现，本地适配器把厂家 8 个有理畸变系数截成了 5 个，遗漏 `k4/k5/k6`，导致先前的检测异常。现按 OpenCV 顺序完整保留 `[k1,k2,p1,p2,k3,k4,k5,k6]`；采集与 ROSbag 导入均使用完整厂家参数。当前配置固定厂家内参，`refine_color_intrinsics: false`，不再通过小范围手眼采样重估内参。新旧参数及相应手眼外参必须配套使用。详见[相机畸变修正与标定复核](相机畸变修正与标定复核.md)。

工具还会检查一个与未知外参无关的刚体不变量：任意两次采样中，机器人末端的相对旋转角必须等于相机所见标定板的相对旋转角。底座滑动、板移动、相机支架松动或严重不同步都会使该检查失败。结果只有在全部质量门槛通过时才写入 `accepted: true`；`validate` 和 `pick` 都会拒绝任何未通过结果。

建议验收标准：

- 平均重投影误差：理想 `< 1.0 px`，可接受 `< 1.5 px`；
- 固定板在 base 中的平移一致性：理想 `< 2 mm RMS`，初期可接受 `< 5 mm RMS`；
- 旋转一致性：理想 `< 0.5° RMS`，初期可接受 `< 1° RMS`；
- 五种算法若得到明显不同结果，通常表示姿态旋转不足、板尺寸错误、板/相机松动或机器人位姿约定错误。

完整坐标约定见[坐标系说明](COORDINATES.md)。
当前照片对应的机械安装、线缆和桌面整改清单见[硬件检查报告](HARDWARE_REVIEW.md)。

## 7. 独立验证

不要用原训练集作为最终验收。保持板和相机安装不变，另外采集 5–10 个新姿态：

```bash
eih-tool capture --config configs/my_setup.yaml --session data/verify_01
eih-tool validate \
  --session data/verify_01 \
  --calibration results/eye_in_hand.yaml
```

验证集 RMS 应接近标定集。若明显变差，不得进入自动抓取。

再进行物理验证：将相机停在一个安全观察位，点击桌面上 3–5 个已知点，仅运行 dry-run，对比程序输出的 base 坐标和实测坐标。误差稳定后，再让机械臂先到目标上方 80–100 mm，逐点确认方向和偏差。

## 8. Eye-in-Hand 下的 RGB-D 定位与抓放

点击 Color 像素 `(u,v)` 后，工具使用对齐到 Color 的深度并反投影到相机坐标。因为相机安装在机械臂上，`T_base_camera` 不是固定值，必须使用获取图像时的机器人位姿动态计算：

```text
T_base_camera = T_base_gripper · T_gripper_camera
p_base = T_base_camera · p_camera
```

第一次只运行 dry-run：

```bash
eih-tool pick \
  --config configs/my_setup.yaml \
  --calibration results/eye_in_hand.yaml
```

工具会读取点击时刻的 PiPER 位姿并打印相机点/base 点，不发送运动指令。如果机械臂仍在运动，程序会拒绝该次定位。

真机前必须修改 `configs/my_setup.yaml`：

1. 实测 `tool.translation_m` 和 `tool.rotation_xyz_deg`，再设 `tool.confirmed: true`；
2. 填写安全的 `pick_place.tcp_orientation_xyz_deg`；
3. 填写 `place_tcp_pose: [x,y,z,rx,ry,rz]`；
4. 收紧 `workspace_m`，确认 approach、pick、place 全部无碰撞；
5. 先抓泡棉/软物体，速度 10–20%，人员手持急停，清空工作区。

真机执行需要两个明确开关：

```bash
eih-tool pick \
  --config configs/my_setup.yaml \
  --calibration results/eye_in_hand.yaml \
  --execute --confirm-risk
```

程序执行：张开 → 抓取点上方 → 下降 → 闭合 → 抬升 → 放置点上方 → 下降 → 张开 → 抬升。任一点超出工作空间、TCP 未确认或抓取/放置姿态未填写时都会拒绝运动。

> 单个深度点只能提供位置，不能估计任意物体的最佳抓取角。本例用于固定 TCP 姿态的顶视抓取验证；正式系统还需要目标分割/姿态估计、碰撞检测、抓取宽度、遮挡处理和失败恢复。相机随手腕运动时，还要特别避免相机或线缆与桌面、工装和机械臂自身碰撞。

## 9. 常见问题

### SDK 报 `usbEnumerator openUsbDevice failed`

安装上述 udev 规则，重新插拔相机。再运行 `eih-tool diagnose`。

### SDK 报 `uvc_open failed: Return Code -6`

相机被其他进程独占。当前机器已经运行 `ros2 launch orbbec_camera gemini305_g.launch.py`，并正常发布约 30 FPS 的 `/camera/color/image_raw`。`eih-tool capture/pick` 使用 Orbbec SDK 直连，运行前需要先在原启动终端按 `Ctrl+C` 结束 ROS 相机节点；不要同时运行 OrbbecViewer、ROS 驱动和本工具箱直连采集。

### 标定结果不稳定

依次检查：PiPER 底板是否刚性锁紧 → 板是否真的固定 → 相机支架和线缆是否拉动相机 → 方格打印尺寸 → 图像是否模糊 → 姿态是否包含多轴旋转 → PiPER 的反馈是否为 J6 坐标。若重投影误差很小但刚体旋转不变量失败，优先检查前三项，不要通过更换手眼算法掩盖问题。

### 定位误差随机械臂姿态改变

优先怀疑 Eye-in-Hand 外参或相机支架刚度。若误差在所有姿态下近似固定，则优先检查 TCP 偏移、夹爪中心和深度表面偏置。

### 相机看见目标，但运动后目标离开视野

当前流程在运动前把目标转换并冻结在 base 坐标中，因此目标静止时可以继续抓取；若目标会移动，则必须在接近过程中重新观测、视觉伺服或使用外部固定相机。

## 10. 资料来源

- [AgileX PiPER SDK](https://github.com/agilexrobotics/piper_sdk)与[V2 接口文档](https://github.com/agilexrobotics/piper_sdk/blob/master/asserts/V2/INTERFACE_V2.MD)
- [Orbbec SDK v2](https://github.com/orbbec/OrbbecSDK_v2)、[Python SDK v2](https://github.com/orbbec/pyorbbecsdk)与[OpenCV 相机与畸变模型](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- [Orbbec G300 GMSL2 平台驱动](https://github.com/orbbec/MIPI_Camera_Platform_Driver)
- [OpenCV `calibrateHandEye` 官方文档](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html#gad1744a0c7b5f4ccdd5731d012b256c66)
