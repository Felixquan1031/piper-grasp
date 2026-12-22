# 抓瓶子防御性编程清单

本文是连续动作衔接改造前的审计快照，源码行号对应整理时版本。随后调整的中间点通过、终点反馈复用及新增曲线约束见 [连续动作衔接说明](</home/user/Eye in hand/docs/motion_transitions_20261103.md>)。

截至 2026-11-03，按本机当前源码与 `examples/piper_samples/config.json` 整理，共 **184 个相关规则组**。这里的“防御性编程”包含输入合法性、数据质量、候选过滤、运动验收、设备保护、有限重试、故障保持及资源清理；规则组不等于独立硬停数量。

当前正常入口为 `tools/pick_and_place/bottle_cycle.py` → `examples/piper_samples/bottle_pick.py`，默认原生候选/IK，接近采用25 Hz六轴共享固定时间曲线，几何检查采用 `endpoint_only`，提起后采用 `fixed_waypoints` 转运。显式CLI参数及其他任务配置可以改变分支；下文的“当前”以这套配置为准。

若由通用 `tools/pick_and_place/pick_and_place.py` 发起，还会先用 `locations.yaml` 覆盖基础配置的第一观察位及放置标点，并写入 `effective_task_config.json`；下游继续验证这份生效配置。当前YAML瓶子观察位与基础config并不相同，所以不能仅凭基础config的观察位数值推断某次通用入口实际去了哪里。

## 当前最容易混淆的状态

| 项目 | 当前真实状态 |
|---|---|
| 瓶身拟合质量 | 正常抓瓶已关闭RMS 2.0 mm、尺寸标准差最大值1.0 mm两项拒绝；继续记录测量值。RGB轮廓和独立碎片仍有各自1.5 mm规则。 |
| 稳定深度 | 掩膜内自适应80–150点；每个共识像素需5张原始帧中4张在3 mm内一致。 |
| 配置中的2帧 | 静止门关闭后，2组观测/几何共识当前不执行；使用1组观测，组内仍取5张原始深度帧。 |
| 桌面净空 | 接近整段规划20 mm；接近段末实测下限15 mm；通用模型还保留基座Z=15 mm名义桌面。 |
| 相机净空 | 用户已关闭相机与目标瓶体的3 mm包络拒绝及7.50 mm规划净空拒绝；相机与桌面、其他障碍物仍分别检查，原始距离继续记录。 |
| 关节限位 | 六轴名义范围还在；接近额外余量0°；补拍独立余量0.5°；旧1.5°及J5≤−45°当前不执行。 |
| 抓取位置 | 实测直筒接触带 + 桌面以上70–110 mm仍是硬过滤；85 mm与15°主要决定排序。 |
| 瓶高 | 170±10 mm人工先验仍配置并交叉验证；关闭可见高度覆盖不等于关闭全部高度判断。 |
| 途中检查 | 不运行当前接近的途中几何/路径恢复暂停；STOP、设备健康、相机健康、夹爪保持与关节边界仍被读取检查。 |
| 三次确认 | 大部分普通软件异常要求3个独立新样本；驱动错、断流、无效反馈等立即失败；提起段末几何回调也未统一包装成3次确认。 |
| 抓取成功 | 单个健康新样本绝对力矩 >0.5 N·m；没有新的视觉居中/独立左右力传感器成功验收。 |
| 固定转运/回零 | 有健康、目标、停稳、夹持/松爪验收；提起之后当前不做整段几何规划。路径1还明确放宽了目标角度误差验收。 |
| 当前已关闭 | 瓶身RMS/尺寸标准差拒绝、瓶身早期可见覆盖、采图静止门、补拍90%入画、补拍RGB-D扫掠可见性、邻瓶硬障碍。 |
| 已删除的对应负载门 | 观察前0.22、回零空爪闭合0.35 N·m已删除；释放后的持续0.22 N·m仍启用。 |
| 搜索停止方式 | 无native候选个数上限；首条完整可行即返回；仍有30 s直接CLI/120 s循环默认时间预算。 |

## 规则的后果

“配置验证”通常在启动时拒绝错误输入；“淘汰候选”只继续搜索下一候选；“按失败分支启用”可能触发受限补拍或目标切换；运行验收失败才结束后续动作并请求保持。“已关闭”表示当前配置跳过，代码和默认值可能仍保留；“已删除于对应入口”不表示同数值在专项续跑或其他阶段全部消失。

以下按执行环节列出规则。源码链接跳到规则所在函数；精确的每条分支条件、异常、等待、钳位和清理语句在末尾的源码索引中。

## 启动、权限与配置

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B001 执行开关和阶段 | 启用 | 默认预览；只有 --execute 才进入动作；--stage observe/approach 在相应阶段提前结束。 | 避免预览或仅观察操作继续张爪、闭爪。 | [main](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3057>)<br>[main](</home/user/Eye in hand/tools/pick_and_place/bottle_cycle.py:46>) |
| B002 控制器互斥 | 启用 | 桌面控制程序活跃时拒绝样例；.piper-ui.lock 非阻塞排他锁。 | 不允许另一控制程序同时写 CAN。 | [require_desktop_closed](</home/user/Eye in hand/examples/piper_samples/common.py:153>)<br>[Engine.connection](</home/user/Eye in hand/scripts/grasp_engine.py:155>) |
| B003 标定版本锁定 | 启用 | 当前手眼文件 SHA256 必须等于 assets/grasp/profile.json 的 calibration_sha256。 | 不使用与验收版本不同的相机外参。 | [check_calibration](</home/user/Eye in hand/scripts/grasp_engine.py:747>) |
| B004 碰桌复核标志 | 启用 | grasp_table_contact_reviewed 必须是布尔值且为 true；当前为 true。 | false 时完整抓取/循环入口拒绝执行；包装器也不自动回零。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>)<br>[main](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3057>)<br>[main](</home/user/Eye in hand/tools/pick_and_place/bottle_cycle.py:46>) |
| B005 任务配置边界 | 配置验证 | 循环 schema_version=1；task_config 必须在项目内且存在；auto_enable_arm、record_act_approach 等必须为布尔值。 | 拒绝错误版本、路径和字段类型。 | [load_config](</home/user/Eye in hand/tools/pick_and_place/bottle_cycle.py:19>) |
| B006 通用搬运入口的位置及物品配置 | 仅通用搬运入口 | 位置/物品YAML版本=1、字典与别名有效且不重复；来源≠目的；物品mode为正整数、适配器受支持，基础配置文件存在。 | 配置不能解析就不生成执行任务。 | [load_yaml](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:34>)<br>[aliases](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:45>)<br>[resolve_task](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:116>)<br>[resolve_path](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:85>) |
| B007 通用入口的瓶子专用标点 | 仅通用搬运入口 | 瓶子必须有来源observations.bottle、目的placements.bottle及六个有限数值角度，不能拿抓袋观察位兜底；覆盖配置必须为对象。 | 拒绝未标定位置；从YAML生成effective_task_config覆盖基础观察位和placement。 | [resolve_task](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:116>)<br>[joint_deg](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:71>)<br>[build_bottle_files](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:251>) |
| B008 通用入口检查/执行与ACT模式 | 仅通用搬运入口 | --check/--execute互斥且必选；ACT只准bottle执行；可选速度字典只接受已知齐全阶段、整数1–30%，瓶子pick≤18%。 | 离线检查不发机械臂动作；非法阶段或配置不继续下游循环。 | [main](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:309>)<br>[motion_speeds](</home/user/Eye in hand/tools/pick_and_place/pick_and_place.py:96>) |
| B009 模式名与开关类型 | 配置验证 | motion_profile 只接受 staged/synchronized/endpoint；motion_checks 只接受 continuous/endpoint_only；补拍、瓶身覆盖、候选粗筛、轴线对齐等开关要求布尔值。 | 拼写或类型错误在启动时失败，不默默更换策略。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>) |
| B010 关节向量格式与名义范围 | 启用 | 完整六轴有限角度；J1 ±150°、J2 0–180°、J3 −170–0°、J4 ±100°、J5 ±70°、J6 ±120°。 | 目标越界直接拒绝；不自动截断目标。 | [check_targets](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:7>)<br>[joint_vector](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:52>)<br>[segment](</home/user/Eye in hand/examples/piper_samples/common.py:173>) |
| B011 速度范围 | 配置验证 | 抓取/负载转运 1–18%；提起配置为 9%；空爪回零允许 1–36%，当前 36%；速度必须是整数。 | 拒绝非法速度；阶段结束恢复原速度。 | [Controller.__init__](</home/user/Eye in hand/examples/piper_samples/common.py:242>)<br>[configured_lift_speed](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:344>)<br>[configured_home_speed](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:551>) |
| B012 夹爪尺寸及反馈映射参数 | 配置验证 | 实际最大开口 20–70 mm，当前 70；张开反馈 >0 且 ≤100 mm，当前 85.4；总开口余量 10–25 mm，当前 12。 | 参数不在接受范围则不进入流程；反馈毫米与实体毫米分别使用。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>) |
| B013 旧低力命令参数仍验证 | 配置验证 | hold_effort_mNm ≤ close_effort_mNm，且都在 50–200 mNm；当前 100/200。 | 它们用于张爪/空爪等，不是阈值抓取的 620/500 mNm 参数。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>) |
| B014 阈值闭爪与保持命令范围 | 配置验证 | 闭爪 >500 且 ≤650 mNm，当前 620；保持为 ≥300 mNm 的整数且低于闭爪命令，当前 500。 | 拒绝超范围驱动或保持命令。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>)<br>[close_bottle_by_torque](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2423>) |
| B015 夹爪安装与 TCP 锁定 | 配置验证 | tcp_m 必须与 [0,0.0027,0.120] m 一致。 | 不允许当前实体夹爪模型套用其他工具安装。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>) |
| B016 接近与插入参数范围 | 配置验证 | 最大开口策略 standoff 0–40 mm，当前 8；最小指内深度 0–15 mm，当前 8；pregrasp 后退 10–80 mm，当前 60。 | 拒绝越界距离；具体接触仍在闭爪几何阶段验证。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>) |
| B017 提起和保持参数范围 | 配置验证 | lift 1–40 mm；固定标点流程必须恰为 40 mm；hold_seconds 3–10 s，当前 3。 | 启动时拒绝越界；正常连续模式不执行旧式 3 s 视觉保持验证。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>)<br>[fixed_waypoint_settings](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:60>)<br>[execute_grasp](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2925>) |
| B018 抓取高度与首选高度配置 | 配置验证 | 比例带在 0–1 内递增；绝对高度带在桌面以上 30–300 mm 内递增；首选必须位于带内。当前绝对带 70–110 mm、首选 85 mm。 | 错误配置失败；当前绝对高度带覆盖比例带的选择作用。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>)<br>[rank_middle_candidates](</home/user/Eye in hand/scripts/grasp_preference.py:5>) |
| B019 人工瓶高配置完整性 | 配置验证 | 瓶高和误差必须成对提供；高 55–360 mm、误差 2–20 mm、测量来源非空。当前 170±10 mm。 | 不把无来源或不完整的人工高度当实测。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>) |
| B020 姿态、净空及余量参数范围 | 配置验证 | 俯角列表非空、有限且 0–45°；相机净空 3–20 mm；物体径向余量 3–6 mm；配置关节限位余量 0.3–2°。当前 7.5 mm/3 mm/0.5°。 | 仅保证配置合法；是否实际使用见规划规则。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>) |
| B021 桌面像素区域与观察位绑定 | 按配置启用 | 配置 table ROI 时必须是 848×530 内整数矩形且有标定观察位；识别时实测关节必须在该观察位。当前无固定 ROI。 | 不在另一视点继续沿用旧像素区。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>)<br>[recognize](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:625>) |
| B022 采图配置即使关闭也验证 | 配置验证 | 共识组数 2–3，最大尝试数须覆盖组数且 ≤12；图像、关节和几何波动门限须为合法有限数。 | 关闭静止门后，这些字段仍不能填写非法值。 | [bottle_capture_settings](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:71>) |
| B023 固定标点流程完整性 | 启用 | 固定流程必须有路径1/释放位、40 mm 提起、释放后回路径1并回零；retreat 若给出必须等于路径1。 | 避免跳过释放后回程或使用不一致的标点。 | [fixed_waypoint_settings](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:60>)<br>[main](</home/user/Eye in hand/tools/pick_and_place/bottle_cycle.py:46>) |
| B024 运行净空容差和筛选步长 | 配置验证 | 运行净空容差须有限且0–15 mm，当前5 mm；路径粗筛采样步长须1–5°，当前2°；0<运行净空下限≤规划净空。 | 错误参数不允许进入路径执行。 | [load_config](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:361>)<br>[approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>) |
| B025 续跑参数相容性 | 仅续跑入口 | 各续跑方式互斥，要求 --execute 和相应 stage；人工确认不能与无关入口混用；ACT 只支持正常完整执行。 | 命令行不合法即拒绝，不猜测续跑阶段。 | [main](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3057>) |

## 通信、设备健康与反馈确认

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B026 CAN 三类反馈新鲜度 | 启用 | 关节、主状态、低速电机反馈时间戳必须 >0，距当前 0–0.3 s。 | 过期、未来或未更新立即终止当前动作流程。 | [check_feedback_health](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:49>) |
| B027 主控与电机故障 | 启用 | 主控 arm_status=0、error_code=0；六电机不得有欠压、过温、驱动过流/过温、碰撞、驱动错误或堵转标志。 | 立即传播设备异常，不等待三次软件确认。 | [read_state](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:25>)<br>[check_feedback_health](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:49>) |
| B028 控制模式与六轴使能 | 启用 | 正常动作须 CAN 控制、MOVEJ 模式，六电机均使能；仅特定预命令入口允许 Slave 待机。 | 状态不匹配时不继续发送动作。 | [check_state](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:69>)<br>[Engine.state](</home/user/Eye in hand/scripts/grasp_engine.py:228>) |
| B029 实测关节边界容差 | 启用 | 目标严格按名义范围；反馈可比名义边界多 0.3°，超出经连续新反馈确认；固定标点到位还直接复核边界。 | 容忍编码量化，不放宽指令目标；边界检查在固定时间接近流中仍有调用。 | [check_live_boundary_feedback](</home/user/Eye in hand/examples/piper_samples/common.py:39>)<br>[check_boundary_feedback](</home/user/Eye in hand/examples/piper_samples/gbag_motion.py:21>)<br>[_fixed_endpoint](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:962>)<br>[stream_bottle_fixed_time](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:181>) |
| B030 夹爪设备反馈有效性 | 启用 | 时间戳新鲜 <0.3 s；驱动状态低六位不得报错；相应操作要求使能；使用前检查开度/力矩为有限数。 | 失能、驱动故障、无效或过期立即失败。 | [BottleController.grip](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:379>)<br>[Engine.state](</home/user/Eye in hand/scripts/grasp_engine.py:228>)<br>[confirm_feedback](</home/user/Eye in hand/scripts/feedback_confirmation.py:124>) |
| B031 异常需三次独立新反馈 | 启用 | 普通软件门限默认连续 3 个递增设备时间戳；重复样本不计；恢复正常清零，间断/倒退不积累持续性。 | 首次异常通常进入 pending；达确认条件才停止。不是所有异常都走此层。 | [FeedbackConfirmation](</home/user/Eye in hand/scripts/feedback_confirmation.py:27>)<br>[feedback_trip](</home/user/Eye in hand/scripts/feedback_confirmation.py:96>) |
| B032 阶段切换前解决 pending | 启用 | 阶段开始/结束若仍有待确认异常，轮询 20 ms；确认预算 0.9 s，证据不能持续更新则失败。 | 不带着未解决的异常进入下一动作。 | [Engine.confirm_state_feedback](</home/user/Eye in hand/scripts/grasp_engine.py:203>)<br>[finish_geometry_confirmation](</home/user/Eye in hand/examples/piper_samples/common.py:118>) |
| B033 暂停/连接后的新反馈等待 | 启用 | 普通等待默认1.2 s、配置须0.3–2 s；连接等待使用10 s，startup最多允许15 s；仅特定陈旧反馈/启动未就绪错误可重试。 | 只恢复明确的“尚未新鲜”状态，不把驱动故障当暂时抖动重试。 | [BottleController.require_fresh_feedback_after_pause](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:394>)<br>[BottleController.wait_for_connection_feedback](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:389>) |
| B034 停止请求优先 | 启用 | 停止事件、STOP 文件、SIGINT/SIGTERM、界面关闭/Q/Esc 传来的请求在等待和循环内检查。 | 终止后续命令；不会将用户停止当作可补拍、换瓶重试的几何失败。 | [Controller.cancel_check](</home/user/Eye in hand/examples/piper_samples/common.py:265>)<br>[context](</home/user/Eye in hand/examples/piper_samples/common.py:141>)<br>[plan_bottle_targets](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:887>) |

## 相机、原始深度与语义选瓶

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B035 相机帧新鲜度及健康 | 启用 | 相机帧必须距当前 <0.8 s；初始等待有预算；状态轮询仍检查相机健康。 | 相机断流可中止机械臂后续流程，即使该阶段不重新识别瓶子。 | [validate_frame](</home/user/Eye in hand/scripts/grasp_camera.py:179>)<br>[CameraSource.health](</home/user/Eye in hand/scripts/grasp_camera.py:255>)<br>[Engine.state](</home/user/Eye in hand/scripts/grasp_engine.py:228>)<br>[main](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3057>) |
| B036 图像尺寸、内参与畸变锁定 | 启用 | BGR 530×848×3、深度 530×848；K 与验收值绝对误差 ≤1e−4；8项畸变参数与验收值误差 ≤1e−6，均为有限值。 | 不同分辨率或相机模型不能继续做空间反投影。 | [validate_frame](</home/user/Eye in hand/scripts/grasp_camera.py:179>) |
| B037 相机序列号锁定 | 启用 | 设备 serial 必须匹配 profile 中已标定的 Gemini 305g（YOUR_CAMERA_SERIAL）。 | 不能悄悄改用另一台相机。 | [validate_frame](</home/user/Eye in hand/scripts/grasp_camera.py:179>) |
| B038 每组采集五张新原始帧 | 启用 | 采图开始后取 5 个不同新时间戳；采集预算 3 s；使用最后实测关节角。 | 不用旧缓存充当新观测；未集齐则失败。 | [BottleController._capture_depth_only](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:453>) |
| B039 逐像素时间深度共识 | 启用 | 原始深度有效范围 0.05–1.2 m；5帧中至少4帧距中心深度 ≤3 mm 才写 depth_consensus_m，否则记为未知。 | 不以原始单帧/填洞值替代稳定深度。 | [depth_support](</home/user/Eye in hand/scripts/grasp_depth.py:5>)<br>[cloud_from_frame](</home/user/Eye in hand/scripts/bottle_perception.py:101>) |
| B040 DINO 模型阈值及类别 | 启用 | 专用 beverage-bottle 提示；检测阈值 0.25、文本阈值 0.20；非 bottle 类丢弃。 | 非目标不进入瓶子拟合。 | [Networks.detect](</home/user/Eye in hand/scripts/multiclass_vision_worker.py:48>)<br>[Networks.analyze](</home/user/Eye in hand/scripts/multiclass_vision_worker.py:55>) |
| B041 完整检测框及重复目标抑制 | 启用 | 检测框距图边至少5 px，宽高 >12 px；框 IoU >0.65 合并/消歧；同类掩膜 IoU >0.75 去重。瓶子专用流程无8目标上限。 | 裁切、小区域、重复或类别含混目标不作为独立可选瓶子。 | [Networks.analyze](</home/user/Eye in hand/scripts/multiclass_vision_worker.py:55>) |
| B042 SAM 分割质量 | 启用 | 选中目标 mask_score ≥0.7；掩膜尺寸与深度匹配。 | 不足时拒绝该目标；自动模式可尝试下一目标。 | [recognize](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:625>)<br>[select_bottle_target](</home/user/Eye in hand/scripts/bottle_target_selection.py:13>) |
| B043 单瓶/点击选择唯一性 | 按选择模式启用 | single 或 --pixel 模式必须唯一选中检测框；像素在本帧中使用；无目标报错。 | 不自动跳到另一瓶或把旧像素映射到补拍视点。 | [select_bottle_target](</home/user/Eye in hand/scripts/bottle_target_selection.py:13>)<br>[recognize_with_view_retry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1194>) |
| B044 最近瓶排序必须有实测距离 | 启用 | 多目标需要本帧深度、内参、畸变；按掩膜内有效表面点相机欧氏距离中位数排序。无有效距离的目标不能凭置信度代替。 | 没有可排序目标则失败。 | [select_bottle_target](</home/user/Eye in hand/scripts/bottle_target_selection.py:13>) |
| B045 同一帧目标搜索与缓存归属 | 启用 | 网络、掩膜、帧摘要和视点须匹配；换目标清理/归档旧 geometry、preview 等；补拍须采用新帧与新关节。 | 防止旧目标结果冒充下一目标，或使用错视点空间坐标。 | [BottleTargetSearch](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:258>)<br>[clear_bottle_target_outputs](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:881>)<br>[archive_bottle_target](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:870>)<br>[recover_bottle_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1028>) |
| B046 第一观测位起点限制 | 启用 | 自动前往标定观察位只接受六轴零位（最大误差≤0.3°）；已在观察位0.4°内可保持原位。 | 不从任意未知姿态套用零位到观察位路线。 | [plan_configured_observation](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:530>)<br>[at_configured_observation](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:510>) |
| B047 零位到第一观察位整段碰撞 | 启用 | 以最大开口模型对整段≤0.5°六轴插值查机器人/桌面；起点和终点均校验完整目标范围。 | 路线有问题在发观察位命令前拒绝；没有事先目标瓶模型。 | [plan_configured_observation](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:530>)<br>[make_home_scene](</home/user/Eye in hand/examples/piper_samples/go_zero.py:126>) |

## 桌面与瓶身深度拟合

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B048 桌面候选点边界 | 启用 | 默认取基座 Z 在 −40至60 mm 的有限点；可选 tilted_plane_envelope 放宽候选包络但不放宽最终平面验收。 | 桌面候选不足100点即失败。 | [fit_table](</home/user/Eye in hand/scripts/bottle_perception.py:109>) |
| B049 桌面 RANSAC 支持 | 启用 | 2000次确定种子RANSAC，距平面 <2.5 mm 的支持须 ≥100点且 ≥30%；精修后继续满足。 | 不能把零星深度或偶然窄片当桌面。 | [fit_table](</home/user/Eye in hand/scripts/bottle_perception.py:109>) |
| B050 桌面倾角、高度、残差与覆盖 | 启用 | 倾角 ≤12°、平面偏移绝对值 ≤60 mm、RMS ≤2 mm；局部两个有效跨度至少40/100 mm。 | 任一不足则拒绝本次几何。 | [fit_table](</home/user/Eye in hand/scripts/bottle_perception.py:109>) |
| B051 目标桌面上方高度范围 | 启用 | 保留相对实测桌面 12–360 mm 内的目标点；掩膜尺寸要求一致。 | 点全落在范围外时报告“没有可靠的桌面上方物体深度”。 | [measure_scene](</home/user/Eye in hand/scripts/bottle_perception.py:703>) |
| B052 旧固定XY采样工作区 | 仅无语义掩膜/显式要求 | 无目标掩膜搜索默认取基座X=0.12–0.65 m、\|Y\|<0.35 m；当前已知SAM目标默认不再受此XY裁切。 | 显式开启后点全在裁切区外会报专门原因，不将它说成机械臂不可达。 | [measure_scene](</home/user/Eye in hand/scripts/bottle_perception.py:703>) |
| B053 稳定目标点自适应下限 | 启用 | 有目标掩膜且有共识深度时 min(150,max(80,ceil(0.70×有效目标深度点数)))；无掩膜/共识仍为150点。 | 不是只要有一个抓取点即可，也不是固定总要150点。 | [target_depth_requirement](</home/user/Eye in hand/scripts/bottle_perception.py:33>)<br>[measure_scene](</home/user/Eye in hand/scripts/bottle_perception.py:703>)<br>[fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:175>) |
| B054 物体分离与目标对应 | 启用 | 9 mm邻接构建深度连通域；不足所需点数的单域跳过；点击域须距像素 <18 px；图像边缘3–4 px内的瓶体拒绝。 | 防止将不同深度物体拼成瓶子；失败可进入受约束碎片联合验证。 | [measure_scene](</home/user/Eye in hand/scripts/bottle_perception.py:703>) |
| B055 瓶高测量范围 | 启用 | 相对桌面点高第98百分位须严格位于55–360 mm。 | 高度过低作为可补拍缺证据；过高不按缺深度自动放行。 | [fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:175>) |
| B056 可解的直筒深度段 | 启用 | 从高于 max(20 mm,25%测量高度) 且低于72%高度的段取点；即使关闭可见覆盖检查，至少仍需6个瓶身点。 | 不足以解圆柱时仍拒绝。 | [fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:175>) |
| B057 圆柱求解参数边界 | 启用 | 半径求解限制12–50 mm；中心限制在观测均值附近80 mm；轴斜率分量限制±0.18；鲁棒最小二乘有最大迭代数。 | 避免不受约束的半径、中心或优化无限运行。 | [fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:175>) |
| B058 直筒内点比例 | 启用 | 瓶壁径向误差 <3 mm 的内点比例须 ≥75%。 | 不支持的瓶型/非直筒段拒绝，不把它作为一般缺深度自动恢复。 | [fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:175>) |
| B059 瓶身拟合残差和尺寸不确定度 | 已关闭（正常抓瓶） | bottle_fit_quality_check_enabled=false：精修RMS 2.0 mm及6次bootstrap中心XY/半径标准差最大值1.0 mm只作诊断参考。 | 正常抓瓶的单视角、同掩膜碎片和多视角均不因这两项超限拒绝；数值及exceeded_limits继续记录。库函数默认仍严格，可用配置true恢复。 | [fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:175>)<br>[measure_bottle_target](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:708>)<br>[recover_bottle_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1028>) |
| B060 可见圆弧与瓶轴方向 | 启用 | 横向圆弧覆盖 ≥70°；轴相对基座竖直倾角 ≤12°。 | 当前拟合不合格则拒绝；只有深度点数、覆盖跨度和拟合质量均充分支持的超限轴线才标为不可补拍。稀疏或短深度带的倾角判为测量不确定，可补拍核实。 | [fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:191>) |

## RGB轮廓、瓶高与深度碎片

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B061 轮廓行数与完整直筒截面 | 启用 | 每行宽 >12 px，至少35个轮廓行；有SAM掩膜时按完整目标掩膜取可见范围，截面须有完整双边缘、至少4个截面且跨度 ≥20 mm。 | 不用深度连通块包围框裁切完整RGB轮廓，也不把真实遮挡或不完整边缘向外推算。 | [_refine_silhouette_once](</home/user/Eye in hand/scripts/bottle_perception.py:319>) |
| B062 轮廓覆盖真实性 | 启用 | 可用行宽 ≥宽度P75的80%，行内前景占比 >90%；精修后所有边缘仍在已支持行内。 | 拟合跑到被遮挡区域仍拒绝。 | [_refine_silhouette_once](</home/user/Eye in hand/scripts/bottle_perception.py:296>) |
| B063 RGB/深度双重一致性 | 启用 | 通常轮廓 RMS ≤1.5 mm，深度径向3 mm内一致率 ≥75%；放宽到1.8 mm仅限深度一致≥95%、深度RMS≤1.5 mm、≥8截面、≥200瓶身点、直径差≤4 mm同时满足。 | 超过则轮廓/深度不一致；2 mm瓶身门限并未覆盖这条规则。 | [_silhouette_borderline_policy](</home/user/Eye in hand/scripts/bottle_perception.py:286>)<br>[_refine_silhouette_once](</home/user/Eye in hand/scripts/bottle_perception.py:296>) |
| B064 分割重复性 | 仅GrabCut回退 | 无SAM掩膜时用两种种子；半径差 ≤0.8 mm、中心差 ≤1.5 mm。SAM固定掩膜不伪称独立重复验证。 | GrabCut不稳定拒绝；SAM主流程不受两次种子差异门限约束。 | [refine_silhouette](</home/user/Eye in hand/scripts/bottle_perception.py:505>) |
| B065 平顶深度支持 | 按顶部模型启用 | 平顶候选 ≥20点、稳健散布 ≤3 mm；过低平片若与完整RGB高度包络冲突则改用包络。 | 避免把瓶肩当瓶盖；不满足则尝试圆顶/深度盖/高度包络。 | [refine_silhouette](</home/user/Eye in hand/scripts/bottle_perception.py:505>)<br>[estimate_depth_cap](</home/user/Eye in hand/scripts/bottle_top_geometry.py:12>) |
| B066 深度盖模型验收 | 回退分支 | 中心半径<瓶半径50%，高度>max(瓶身高+35 mm,100 mm)且<360 mm；候选≥20点，最高4 mm层≥15点，散布≤2.5 mm且极差≤6 mm；高于瓶身≥40 mm、二维跨度≥8 mm。 | 失败继续其他高度模型，不自动认定瓶体总高；碰撞高度还叠加不确定度。 | [estimate_depth_cap](</home/user/Eye in hand/scripts/bottle_top_geometry.py:12>) |
| B067 圆顶完整性与可观测性 | 回退分支 | 掩膜≥100 px且离图边≥3 px；顶部≥24个像素、横跨≥20 px、连续列间断≤3 px；光线沿瓶轴余弦<−0.12，相机需高于瓶顶至少20 mm。 | 观察角过平或轮廓不完整不允许套圆顶模型。 | [estimate_round_top](</home/user/Eye in hand/scripts/bottle_top_geometry.py:70>) |
| B068 圆顶尺寸和拟合质量 | 回退分支 | 拟合高约56–359 mm、顶半径5 mm至瓶半径1.05倍范围；2 mm内点≥80%、RMS≤1.5 mm；弧度≥70°、左右独立高度差≤2 mm、雅可比满秩、不确定度≤3 mm。 | 不满足就改试深度盖/轮廓高度包络。 | [estimate_round_top](</home/user/Eye in hand/scripts/bottle_top_geometry.py:70>) |
| B069 圆顶邻近实测深度复核 | 回退分支 | 半径<顶半径80%、高度±20 mm内≥30点，其中±3 mm内≥15点；中位高度差≤6 mm、上包络不高于顶6 mm；高于顶8 mm的突出点不能≥5。 | 不允许只凭RGB、系统性深度偏移或未建模突出物放行。 | [estimate_round_top](</home/user/Eye in hand/scripts/bottle_top_geometry.py:70>) |
| B070 有限完整瓶高包络 | 按高度模型启用 | 轮廓完整、投影不贴近相机平面、上下界有限；一般上下界宽度 ≤80 mm；有效人工区间须有限递增且宽度 ≤40 mm。 | 无法给出有限保守高度则拒绝。 | [_silhouette_height_envelope](</home/user/Eye in hand/scripts/bottle_perception.py:403>) |
| B071 瓶顶深度与轮廓交叉验证 | 启用 | 深度测得瓶高不得高出完整RGB上包络 >3 mm；不能把低于完整轮廓的局部平片认作总高。 | 高度冲突拒绝或改用保守高度包络。 | [refine_silhouette](</home/user/Eye in hand/scripts/bottle_perception.py:505>) |
| B072 人工170±10 mm并非自动高度 | 启用 | 真实顶部模型与人工高差 ≤误差+3 mm；包络模式必须与人工区间交叠，容许1 mm比较容差；碰撞高可取180 mm。 | 不满足则“人工瓶高不一致”；该先验不会自动变成新容器真实高度。 | [apply_verified_bottle_height](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:600>)<br>[_silhouette_height_envelope](</home/user/Eye in hand/scripts/bottle_perception.py:403>) |
| B073 真实20 mm可抓接触带 | 启用 | 以5 mm扫夹持中心，20 mm带分3片；各片 ≥6点、总 ≥40点；3 mm径向内点各片 ≥70%、总体 ≥80%。 | 没有任何受支持夹持带则拒绝；关闭瓶身可见高度检查也不关闭本项。 | [_supported_body_bands](</home/user/Eye in hand/scripts/bottle_perception.py:484>)<br>[refine_silhouette](</home/user/Eye in hand/scripts/bottle_perception.py:505>) |
| B074 碎片合并入口及单物体证据 | 按深度破碎分支启用 | 至少2个各≥12点的碎片；XY跨度 ≤110 mm；目标掩膜最大连通域占比 ≥98%。 | 不允许跨分离目标或背景联合拟合。 | [_fit_mask_fragments](</home/user/Eye in hand/scripts/bottle_perception.py:609>) |
| B075 碎片共同柱形包络 | 按深度破碎分支启用 | 径向超出共同圆柱最大 ≤20 mm；超出半径+3 mm点占比 ≤2%。 | 拒绝远离瓶壁的背景碎片，不能靠鲁棒优化隐藏。 | [_fit_mask_fragments](</home/user/Eye in hand/scripts/bottle_perception.py:609>) |
| B076 每块碎片独立瓶壁证据 | 按深度破碎分支启用 | 每块实质碎片有≥12个瓶身点；本地3 mm内点≥75%、RMS≤1.5 mm、共同瓶壁一致率≥75%、圆弧≥35°；中心/半径差通常各≤3 mm。 | 独立或共同瓶体不一致拒绝；这里的1.5 mm没有改成2 mm。 | [_fit_mask_fragments](</home/user/Eye in hand/scripts/bottle_perception.py:609>) |
| B077 少量小碎片的例外及复核 | 按深度破碎分支启用 | <30瓶身点且≤总点2%的碎片可走强一致分支，本地及共同瓶壁一致均≥90%；弱独立碎片总量≤5%；后验须强深度交叉证据、RGB RMS≤1.5 mm，碎片精修瓶壁一致≥90%且RMS≤1.5 mm。 | 小碎片不能无条件加入；后验证失败仍拒绝。 | [_fit_mask_fragments](</home/user/Eye in hand/scripts/bottle_perception.py:609>)<br>[_verify_minor_fragment_crosscheck](</home/user/Eye in hand/scripts/bottle_perception.py:575>) |
| B078 最大张爪实体容纳性 | 启用 | 当前 maximum_opening_checked_sweep 要求瓶径严格 <70 mm；不是瓶径+12 mm必须≤70 mm的旧策略。 | 不能容纳则拒绝接近/闭爪；最大开口策略必须继续完整实体闭爪扫掠。 | [finish_bottle_recognition](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:811>)<br>[check_closure_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2330>) |

## 补拍规划与多视角关联

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B079 补拍仅用于明确的可恢复几何失败 | 按失败分支启用 | 执行模式、允许移动、无点击锁定、active.enabled=true且 typed geometry error.retryable 才补拍；可选碎片联合拟合的空间一致性失败不覆盖已允许补拍的主路径。 | 主路径不可恢复、身份含混和未分类异常继续阻断；硬件/停止/关联失败不会改试下一侧。所有失败原因均保留在帧级报告。 | [recognize_with_view_retry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1197>)<br>[geometry_observation_retryable](</home/user/Eye in hand/scripts/bottle_perception.py:69>) |
| B080 补拍预算与次数 | 按失败分支启用 | 总预算60 s、最多2个额外视角；配置第二观测位时只尝试该位。当前补拍速度9%。 | 超时/耗尽则失败，不能不断累加新视角。 | [recover_bottle_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1028>)<br>[validate_settings](</home/user/Eye in hand/scripts/bottle_active_view.py:67>) |
| B081 补拍前及发命令前起点复核 | 按失败分支启用 | 当前关节与采图关节最大差 ≤0.35°；补拍采图时关节距目标 ≤0.35°。 | 场景起点或终点不匹配则不沿用旧证据。 | [recover_bottle_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1028>) |
| B082 补拍空爪状态 | 按失败分支启用 | 先取得稳定夹爪窗口；开度须 ≤2 mm 或 ≥open_feedback−1.5 mm（当前83.9 mm）。 | 中间开度不能认定空爪，不移动补拍；没有0.22 N·m观测前负载门限。 | [observation_gripper](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:960>)<br>[recover_bottle_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1028>) |
| B083 补拍稳定深度与目标支持 | 按失败分支启用 | 必须有 depth_consensus_m、有效K和六轴角；唯一掩膜及其稳定目标点各至少30；独立拟合掩膜外桌面。 | 即使关闭入画/扫掠检查，这些前提仍保留。 | [_DepthFreeSpace.__init__](</home/user/Eye in hand/scripts/bottle_active_view.py:155>)<br>[make_view_guard](</home/user/Eye in hand/scripts/bottle_active_view.py:338>) |
| B084 第二观测位整段模型验证 | 按失败分支启用 | 六轴共同进度每≤0.5°采样，先验终点再检查整段；离当前≤0.35°则不当新视角；名义边界保留0.5°余量。 | 目的位重复、关节边界或模型碰撞则拒绝补拍路线。 | [plan_observation_view](</home/user/Eye in hand/scripts/bottle_active_view.py:348>)<br>[_ViewGuard._check](</home/user/Eye in hand/scripts/bottle_active_view.py:267>) |
| B085 补拍桌面、自碰撞及相机臂距 | 按失败分支启用 | 实测桌面模型、URDF及夹爪碰撞；相机距其他臂连杆≥3 mm，仅安装重叠 gripper_base 豁免。 | 关闭扫掠可见性不等于关闭这些实体模型碰撞。 | [_ViewGuard._check](</home/user/Eye in hand/scripts/bottle_active_view.py:267>) |
| B086 自动横移的额外边界 | 仅未配置第二位分支 | 自动左右横移累计≤10°、相机位移≤60 mm、不下探（0.5 mm容差）；IK必须收敛。当前示教第二位免除此三项。 | 只约束自动局部移动；不能误认为当前第二观测位必须≤60 mm。 | [_ViewGuard._check](</home/user/Eye in hand/scripts/bottle_active_view.py:267>)<br>[plan_lateral_view](</home/user/Eye in hand/scripts/bottle_active_view.py:411>) |
| B087 多视图证据格式与独立支持 | 按补拍关联启用 | 图像/深度/掩膜/内参/时间戳/关节有效且相机是刚体变换；掩膜至少100 px且离边缘3 px；每视角≥80个1.5 mm独立体素。 | 缺证据不能做跨视点关联或融合。 | [make_evidence](</home/user/Eye in hand/scripts/bottle_multiview.py:44>)<br>[_balanced_unique_points](</home/user/Eye in hand/scripts/bottle_multiview.py:254>) |
| B088 同标定、真新帧与观察基线 | 按补拍关联启用 | 标定摘要相同、时间严格递增、帧摘要不同；相机基线≥5 mm，一般≤150 mm，示教位按预期基线+10 mm扩展上限。 | 重复图像、标定变化或不合理基线拒绝。 | [associate_views](</home/user/Eye in hand/scripts/bottle_multiview.py:182>)<br>[recover_bottle_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1028>) |
| B089 两视图桌面一致性 | 按补拍关联启用 | 平面法向差 ≤2°，在目标附近的平面高度差 ≤3 mm。 | 超出直接拒绝融合不同坐标系/场景；与已关闭的入画检查无关。 | [associate_views](</home/user/Eye in hand/scripts/bottle_multiview.py:182>) |
| B090 双向掩膜、深度与表面重叠 | 按补拍关联启用 | 双向重投影掩膜占比≥90%、有效重叠点≥40、深度一致≥75%；两方向表面8 mm内邻近比例均≥60%。 | 目标掺背景、遮挡/移动或重合证据不足拒绝。 | [associate_views](</home/user/Eye in hand/scripts/bottle_multiview.py:182>)<br>[_projection_agreement](</home/user/Eye in hand/scripts/bottle_multiview.py:108>) |
| B091 目标纹理不移动证据 | 按补拍关联启用 | 互相匹配SIFT至少8点、特征有稳定深度、空间覆盖≥3 mm，世界坐标误差中位数≤2.5 mm、P90≤8 mm。 | 不通过则不能确认仍是静止的原瓶。 | [_feature_agreement](</home/user/Eye in hand/scripts/bottle_multiview.py:147>) |
| B092 跨视角必须唯一关联原瓶 | 按补拍关联启用 | 补拍候选分割质量≥0.7；通过关联的物理目标必须恰好1个。 | 0个或多个都拒绝；不按新视点最近瓶自动替换原瓶。 | [select_associated_bottle](</home/user/Eye in hand/scripts/bottle_multiview.py:227>) |
| B093 融合几何和独立轮廓验收 | 按融合分支启用 | 仅2–3新视角；去重后每视角≥80点；当前共同瓶壁RMS/尺寸标准差只记录；每视角≥35轮廓行、≥4截面且跨度≥20 mm、≥40瓶身点，联合轮廓RMS≤1.5 mm且深度一致≥75%。 | 不通过则继续有预算的新视角或结束；关闭瓶身拟合质量不关闭独立轮廓验收。 | [fuse_views](</home/user/Eye in hand/scripts/bottle_multiview.py:353>)<br>[_joint_silhouette_refine](</home/user/Eye in hand/scripts/bottle_multiview.py:274>) |
| B094 融合后的高度与接触带 | 按融合分支启用 | 各视点高度包络须相容，冲突比较有3 mm容差；融合后仍须真实深度支持的20 mm夹持带。 | 多视角不豁免高度/夹持带判断。 | [fuse_views](</home/user/Eye in hand/scripts/bottle_multiview.py:353>) |

## 抓取候选、IK与整段路径

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B095 规划总预算 | 启用 | 直接 bottle_pick 默认30 s；完整 bottle_cycle 默认120 s；合法范围1–120 s；多个目标共享总预算，剩余<1 s拒绝继续。 | 超时写 planning_failure.json，未发送抓取运动；不是候选个数上限。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>)<br>[plan_bottle_targets](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:887>)<br>[load_config](</home/user/Eye in hand/tools/pick_and_place/bottle_cycle.py:19>) |
| B096 候选只来自可夹持实体 | 启用 | 物体需 fits_gripper；有效瓶轴；夹指轴线构造退化时跳过；yaw按0/±15°，当前pitch优先15°并保留其他角。 | 无有效候选则失败；排序本身不是概率抽样。 | [grasp_candidates](</home/user/Eye in hand/scripts/bottle_planning.py:78>)<br>[plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>) |
| B097 硬抓取高度带 | 启用 | 经standoff修正的实际TCP沿瓶轴高度必须在桌面以上70–110 mm；还须来自实测直筒接触带。 | 带外候选直接删除，不退回更高/低位置。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>)<br>[rank_middle_candidates](</home/user/Eye in hand/scripts/grasp_preference.py:5>) |
| B098 视野与85 mm/15°优先项 | 仅排序/诊断 | 视野预测、距离85 mm的5 mm高度分组、优先15°俯角用于排序；保留其余允许候选。 | 它们不等于独立硬停门；首条完整通过路径即返回，无连续四个可行候选比较。 | [rank_candidates](</home/user/Eye in hand/scripts/grasp_visibility.py:58>)<br>[rank_middle_candidates](</home/user/Eye in hand/scripts/grasp_preference.py:5>)<br>[plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>) |
| B099 IK误差及有界求解 | 启用 | 原生IK每次最多160次函数求值；位置误差≤0.5 mm、旋转误差≤0.5°；求解在六轴名义范围内。 | 不满足则候选淘汰，尝试下一个。 | [solve_ik](</home/user/Eye in hand/scripts/bottle_planning.py:64>) |
| B100 接近名义限位检查 | 启用 | qpre/qgrasp检查使用 margin=0.0：不能到达或越过上下名义边界；额外1.5°余量已无。其他非固定转运分支可使用配置0.5°。 | 拒绝边界解；不能把配置0.5°说成当前接近额外余量。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>) |
| B101 端点实体碰撞 | 启用 | 候选qpre/qgrasp先做完整模型检查，任一不通过即淘汰；GPU候选也仍有原有端点检查。 | 不把不可碰撞端点留作暂定最优。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>)<br>[Scene.check](</home/user/Eye in hand/scripts/plan_bottle_approach.py:132>) |
| B102 机器人与瓶体模型距离 | 启用 | 机器人连杆距膨胀目标瓶 <2 mm算问题；除明确允许双指接触的阶段外不豁免；URDF忽略碰撞对外均查自碰撞。 | 路径/端点存在模型碰撞则拒绝。 | [robot_collision](</home/user/Eye in hand/examples/piper_samples/common.py:188>)<br>[Scene.check](</home/user/Eye in hand/scripts/plan_bottle_approach.py:132>) |
| B103 桌面模型包含基座名义平面 | 启用 | 通用Scene按基座Z=15 mm平面检查机械臂/相机；夹指净空同时对实测桌面及该名义平面取较小值。补拍Scene另用实测平面。 | 实测桌面通过不自动消除名义桌面限制。 | [Scene.__init__](</home/user/Eye in hand/scripts/plan_bottle_approach.py:57>)<br>[Scene.check](</home/user/Eye in hand/scripts/plan_bottle_approach.py:132>)<br>[finger_table_clearance](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1667>) |
| B104 目标瓶径向和竖向膨胀 | 启用 | 当前config径向3 mm，robot_collision与闭爪扫掠使用该值；plan_approach_waypoints的Scene至少径向4 mm，接近实测验收Scene默认4 mm；常见瓶高再加4 mm。 | 相同瓶子在不同阶段的实体包络并不完全一样。 | [bottle_approach_scene](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1681>)<br>[robot_collision](</home/user/Eye in hand/examples/piper_samples/common.py:188>)<br>[approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>)<br>[check_closure_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2330>) |
| B105 附着瓶底中心穿桌限制 | 启用 | 通用robot_collision在附着模型分支检查瓶底中心相对实测桌面不能低于−2 mm；提起专用规划另检查倾斜底缘。 | 即使连杆本身没有碰撞，带瓶底中心穿桌仍拒绝。 | [robot_collision](</home/user/Eye in hand/examples/piper_samples/common.py:188>)<br>[attached_bottle_table_clearance](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2664>) |
| B106 相机实体模型及双层净空 | 目标瓶体已关闭 | bottle_camera_clearance_check_enabled=false；目标瓶体的camera:can与7.50 mm停位余量均不拦截。相机盒仍为48×48×46 mm、相对光学帧Z=−18 mm。 | 允许相机模型与目标瓶体保护包络重叠；距离仍记录。相机与桌面/邻物检查独立。 | [Scene.__init__](</home/user/Eye in hand/scripts/plan_bottle_approach.py:57>)<br>[Scene._check_camera](</home/user/Eye in hand/scripts/plan_bottle_approach.py:220>)<br>[plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>) |
| B107 完整接近路径检查 | 启用 | 从当前→pregrasp→grasp及选定多轴路线完整采样；仅最终grasp允许 link7/link8 接触目标；其他阶段不允许。 | 端点都可行仍可能整段失败。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>)<br>[plan_approach_waypoints](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1699>)<br>[approach_allowed_contacts](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1694>) |
| B108 规划20 mm指尖桌面净空 | 启用 | 接近规划全段夹指对实测/名义桌面最小距离≥20 mm。 | 低于就淘汰候选，不等运动中才发现。 | [plan_approach_waypoints](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1699>)<br>[finger_table_clearance](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1667>) |
| B109 2°粗采样后0.5°完整检查 | 启用 | planning_approach_screening=true，先2°快速找已知碰撞，粗查通过仍做≤0.5°完整检查；重复姿态缓存。 | 粗查只提前淘汰，不替代细查；这是当前仍有的路径粗筛，不是已删除的 j2_lead 廉价端点预筛。 | [plan_approach_waypoints](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1699>) |
| B110 指尖插入15 mm | 启用 | 瓶轴在双指共有纵向跨度内，距指尖至少15 mm，且不能深入到指根禁区；grasp_standoff_m=0。 | 拒绝本次约9.2 mm的浅抓姿态；使用未舍入距离比较。 | [check_bottle_pad_insertion](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2274>) |
| B111 双指实体接触可达性 | 启用 | 用未膨胀瓶体预测双指在最大到最小开口中的共同接触；开口采样≤1 mm；必须找到双指接触。 | 无可预测双侧接触不允许闭爪。 | [predict_two_pad_contact_opening](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2297>) |
| B112 完整闭爪扫掠 | 启用 | 从70 mm到预测最小开口，每≤1 mm查实体；首个最大开口不能已碰撞；后续只准双指与目标接触，末端必须双指都接触。 | 其他连杆、桌面、邻物或单指接触候选拒绝；相机与目标瓶体按当前关闭开关豁免；执行闭爪前再查一次。 | [check_closure_geometry](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2330>)<br>[execute_grasp](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2925>) |
| B113 提起路径提前验证 | 启用 | 闭爪前先求40 mm lift；附着瓶底初始不能穿桌 >3 mm；每≤0.25°采样，瓶底不能比起点下探>0.5 mm且相邻采样不能下降>0.01 mm；全段带瓶碰撞检查。 | 提起不可行时仍在规划期拒绝候选。 | [plan_guarded_lift](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2674>)<br>[plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>) |
| B114 只在可行性失败时换目标 | 启用 | 仅 no_feasible_path/no_body_candidates/no_feasible_gpu_path 等明确结果允许自动换瓶；STOP、超时、worker及设备错误传播。 | 不会把设备失败掩饰成另一瓶路径可行。 | [plan_bottle_targets](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:887>) |

## 接近运动与到位验收

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B115 每个下发目标均严格校验 | 启用 | 端点及25 Hz轨迹指令先检查六轴完整和名义范围，取整到mdeg；不自动钳位越界关节。 | 非法目标不会被发送。 | [stream_bottle_fixed_time](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:181>)<br>[Controller._go_endpoint](</home/user/Eye in hand/examples/piper_samples/common.py:326>) |
| B116 固定时间流参数及节拍 | 启用 | 命令周期10–100 ms，当前40 ms；速度因子0.25–1；指定时长需正有限；六轴共享五次曲线，迟到跳过漏掉节拍。 | 不突发补发积压命令；这些是参数/时序防御，不是途中几何检测。 | [bottle_approach_duration](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:167>)<br>[stream_bottle_fixed_time](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:181>) |
| B117 运动总超时与无进展看门狗 | 启用 | 端点预算 min(300 s,8+最大关节距离×5/速度)；8 s无足够进展即失败。 | 避免关节停住后无限等待。 | [Controller._go_endpoint](</home/user/Eye in hand/examples/piper_samples/common.py:326>)<br>[move_bottle_approach](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2027>) |
| B118 到位关节误差 | 启用 | 一般目标最大角误差 <0.3°；观察位需命令后新反馈但取消稳定停顿；最终夹持位/释放位需停稳。 | 未到位不能进入闭爪或释放。 | [Controller._go_endpoint](</home/user/Eye in hand/examples/piper_samples/common.py:326>)<br>[move_bottle_approach](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2027>)<br>[go_bottle_observation](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:156>) |
| B119 普通端点停稳窗口 | 启用 | 10次新反馈跨≥0.4 s；关节跨度阈值J1/J2/J3/J5为0.1°、J4/J6为0.4°；前后半均值漂移0.1°/腕轴0.25°；目标中位误差<0.3°。 | 最终夹持、释放等端点仍可能等待稳定；不适用于已取消停稳的观察位。 | [grasp_joint_window_stable](</home/user/Eye in hand/examples/piper_samples/common.py:79>)<br>[Controller._go_endpoint](</home/user/Eye in hand/examples/piper_samples/common.py:326>) |
| B120 相同终点有限重发 | 仅允许重发的调用 | 通用控制器发现停稳但未到点时允许≥0.75 s间隔重发相同终点，最多4次；关键夹持、提起、转运调用显式禁用该重试。 | 不会加偏置追点或无限重发；普通go和这些显式禁用调用应区分。 | [Controller._go_endpoint](</home/user/Eye in hand/examples/piper_samples/common.py:326>)<br>[approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>)<br>[lift_bottle_direct](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2787>)<br>[_fixed_endpoint](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:962>) |
| B121 实际起点到目标的路径再验 | 启用 | 每个接近段执行前以当前反馈关节重新生成/覆盖轨迹起点并做robot_collision；不只信原规划起点。 | 实测起点变化可能令已选路径在开动前被拒绝。 | [approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>) |
| B122 段末15 mm桌面净空 | 启用（段末） | 当前 endpoint_only：到段末检查夹爪模型；实测净空下限20−5=15 mm；异常通常连续3个新关节反馈确认。 | 持续低净空停止后续接近/闭爪；没有当前途中桌面几何回调。 | [approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>) |
| B123 段末模型碰撞确认 | 启用（段末） | 段末Scene查实际关节；最终grasp仅双指目标接触可豁免；异常连续新反馈确认，0.9 s不能解决也失败。 | 拒绝后续动作；段末验收不表示检测过先前实际运动轨迹。 | [approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>) |
| B124 持爪开度持续性 | 启用 | holding参考开度偏差 >2 mm 经3次新反馈确认；正在主动张爪时故意变化不套旧参考，完成后恢复固定参考。 | 失能立即失败，开度持续异常停止。 | [Engine.state](</home/user/Eye in hand/scripts/grasp_engine.py:228>)<br>[BottleController.state](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:314>) |
| B125 当前途中仍保留的反馈检查 | 启用 | 固定时间接近仍读 STOP、CAN/驱动、相机健康、夹爪反馈/保持开度及关节边界；不运行途中几何/路径恢复调速。 | “只在最后检测”不是完全不读设备状态。 | [stream_bottle_fixed_time](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:181>)<br>[Engine.state](</home/user/Eye in hand/scripts/grasp_engine.py:228>)<br>[check_live_boundary_feedback](</home/user/Eye in hand/examples/piper_samples/common.py:39>) |

## 张爪、闭爪及抓取确认

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B126 观察前夹爪开度窗口 | 启用 | 开度允许约−1至86 mm；10次递增反馈跨≥0.4 s、开度跨度≤0.2 mm；观察前采样预算2 s。力矩只记录。 | 开度无效或不稳仍可阻止规划；原0.22 N·m负载门已删除。 | [observation_gripper](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:960>)<br>[fresh_grip_window](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2365>) |
| B127 张爪范围与初值 | 启用 | 张爪先查询/使用新鲜开口范围；目标在有效范围内；驱动使能且反馈有效；初始开度不可比目标大>1 mm（需确认）。 | 无效范围/明显错误初值不张爪。 | [Controller.open_empty_steps](</home/user/Eye in hand/examples/piper_samples/common.py:451>) |
| B128 张爪超时及稳定终点 | 启用 | 张爪预算25 s，至多200 ms重复同开爪目标；5次新开度跨≥0.18 s、跨度≤0.5 mm；普通误差≤1 mm，释放允许10 mm。 | 不到/不稳不进入需张爪完成的接触段。 | [Controller.open_empty_steps](</home/user/Eye in hand/examples/piper_samples/common.py:451>)<br>[opening_settled](</home/user/Eye in hand/examples/piper_samples/common.py:29>) |
| B129 普通张爪最终范围 | 启用 | 正常空爪张开后require_opening按profile检查84–86 mm；释放用放宽的释放监视器而非此窄范围。 | 普通张爪越界经新反馈确认后拒绝。 | [Engine.require_opening](</home/user/Eye in hand/scripts/grasp_engine.py:114>)<br>[Controller.open_empty_steps](</home/user/Eye in hand/examples/piper_samples/common.py:451>) |
| B130 平行张爪完成屏障 | 启用 | 张爪可与前段接近一起运行，但进入允许瓶体接触的段前必须 finish_approach_opening 成功。 | 张爪任务异常传播并取消，不能带未完成张爪进入最终接触。 | [ApproachOpening](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:22>)<br>[main](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3057>) |
| B131 闭爪反馈、超时与最低目标 | 启用 | 闭爪最多45 s；新鲜、有限、使能、无驱动错；反馈时间倒退拒绝、重复不作新证据；目标不小于5 mm反馈。 | 持续无接触不无限加压或无限闭合。 | [close_bottle_by_torque](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2423>) |
| B132 闭爪0.75 N·m上限 | 启用 | 力矩绝对值 >0.75 N·m 经3次独立新反馈确认。 | 确认过载则终止闭爪并写夹爪失败证据。 | [close_bottle_by_torque](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2423>) |
| B133 抓取成功判定 | 启用 | 一个健康新样本 \|力矩\|>0.5 N·m 即确认抓取；这是成功条件，不是多次停止条件；无新视觉居中/左右独立力传感器验收。 | 立即改发当前位置内缩0.75 mm的保持目标，保持命令500 mNm，再继续提升。 | [close_bottle_by_torque](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2423>)<br>[grasp_contact_confirmed](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2410>) |
| B134 闭爪推进限幅与节拍 | 启用 | 当前incremental：每步0.5 mm，至少80 ms并参考目标跟随，或0.5 s后推进；可选fast目标速率40反馈mm/s，最低仍5 mm。 | 限制目标推进；不是机械臂轨迹关节的25 Hz曲线。 | [close_bottle_by_torque](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2423>) |

## 提起、转运、释放与回零

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B135 执行前重查闭爪和提起 | 启用 | execute_grasp 用实际qgrasp重新验闭爪扫掠和提起路线；不能直接复用计划中的关节而不检查实际夹持位。 | 实际落点产生新碰撞/下探时可在闭爪前拒绝。 | [execute_grasp](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2925>) |
| B136 提起模型段末复核 | 启用（段末） | 40 mm提起时安装带瓶模型检查；当前endpoint_only将它放到段末；瓶底低于计划支持下界或模型碰撞直接抛异常。 | 该回调本身没有统一3次确认包装，应与接近段的3次确认区别。 | [lift_bottle_direct](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2787>)<br>[BottleController.go](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:486>) |
| B137 提起最终位移 | 启用 | 由关节反馈计算末端位移：竖直40 mm误差≤1.5 mm、横向位移范数≤1.5 mm。 | 不符则保持夹持，不自动松开。 | [lift_bottle_direct](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2787>) |
| B138 转运保留原有夹持证据 | 启用 | 阈值抓取证据有效；5≤保持目标<参考开度<84 mm，内缩>0且≤1 mm；保持力等于当前配置，开度偏差≤2 mm。 | 不重复居中/加压准备；记录不一致拒绝转运。 | [preserve_torque_grasp_hold](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:751>)<br>[transfer_hold_settings](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:737>) |
| B139 转运前停位及过载复核 | 启用 | 提起后motion_status不得持续非零；原保持力矩须≤0.65 N·m、开度偏差≤2 mm，经新反馈确认。 | 异常未解决不启动固定转运；无额外闭爪搜索。 | [preserve_torque_grasp_hold](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:751>) |
| B140 转运夹持监视器 | 启用（固定点段末） | 反馈健康立即验；开度偏差>2 mm或 \|力矩\|>0.75 N·m 以3次新样本确认；>0.65 N·m还需持续≥0.15 s。 | 固定标点端点调用；_fixed_endpoint未对该回调返回False所表示的待确认状态继续等待，不能说每标点都等到3次确认。普通state途中仍检查持爪开度。 | [TransferGripMonitor.check](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:925>)<br>[_fixed_endpoint](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:962>) |
| B141 释放位到位与边界 | 启用 | 路径2/释放位必须到达目标0.3°并停稳，再复核关节边界和夹持反馈才张爪。 | 未到点不释放瓶子。 | [_fixed_endpoint](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:962>)<br>[fixed_transfer_and_release](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1051>) |
| B142 路径1放宽角度验收 | 当前放宽 | image_1 和 return_image_1 不检查目标角度误差，但仍需观察到运动完成并停稳、健康反馈与边界验收。 | 不能把“到路径1”理解为同样严格0.3°角度验收。 | [_fixed_endpoint](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:962>)<br>[path1_motion_policy](</home/user/Eye in hand/examples/piper_samples/common.py:129>) |
| B143 释放后的开度持续性 | 启用 | 与85.4 mm目标偏差>10 mm，连续至少3次新反馈且持续≥0.15 s才拒绝；正常样本清除该窗口。 | 异常持续则禁止撤离/回零；瞬时偏差不直接停整个流程。 | [ReleaseOpeningMonitor.update](</home/user/Eye in hand/scripts/gripper_release_guard.py:35>)<br>[_empty_gripper_check](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:997>) |
| B144 释放后的负载持续性 | 启用 | 空爪 \|力矩\|>0.22 N·m，连续至少3次新反馈且持续≥0.30 s才拒绝；间断≥0.30 s不累计持续证据。 | 这条0.22仍在；它不同于已删除的观察前0.22负载保护。 | [ReleaseOpeningMonitor.update](</home/user/Eye in hand/scripts/gripper_release_guard.py:35>) |
| B145 释放后设备健康 | 启用 | 空爪失能、驱动故障、NaN/Inf、设备时间戳不在0–0.30 s内立即拒绝。 | 不对无效数据等待0.15/0.30 s确认。 | [ReleaseOpeningMonitor.update](</home/user/Eye in hand/scripts/gripper_release_guard.py:35>) |
| B146 空爪回零起点限制 | 启用（循环入口） | 起点须零位、标定观察位、路径1或释放位；标点匹配容差0.4°，陌生姿态不自动移动；已在观察位直接保留。 | 不从任意未知姿态自动回零重抓。 | [home_only](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1390>) |
| B147 回零前停稳与空爪检查 | 启用 | 需10次反馈跨≥0.4 s停稳；位置改变>0.4°经新反馈确认；回程前/端点运行释放开度监视器。 | 空爪或停位证据不通过则不回零。 | [home_only](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1390>)<br>[execute_fixed_home](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1019>) |
| B148 空爪回零后闭合 | 启用 | 闭合目标在−2至2反馈mm，力矩50–200 mNm；六轴零位最大误差≤0.3°（异常需确认）；25 s预算和5次开度停稳。 | 未回零/不到闭合位拒绝；当前无0.35 N·m空爪力矩硬停。 | [close_empty_at_home](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:609>) |
| B149 固定转运/回零未做整段几何规划 | 当前不执行 | 当前profile=fixed_waypoints：提起后按已配置完整六轴终点运动，不做IK/全段桌面、相机、瓶体几何搜索。 | 仍有目标合法性、健康、到位、夹持/松爪反馈验收；整条候选“可行”并不涵盖这段几何规划。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>)<br>[fixed_transfer_and_release](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1051>)<br>[execute_fixed_home](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1019>) |

## 异常处理、资源与证据

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B150 独立运行目录与诊断文件 | 启用 | 日志目录按独立运行创建；失败保存ERROR、相机图/npz、阶段进度和反馈证据；换目标先归档。 | 可定位失败阶段，避免旧输出被误认为新成功结果。 | [context](</home/user/Eye in hand/examples/piper_samples/common.py:141>)<br>[fail](</home/user/Eye in hand/examples/piper_samples/common.py:548>)<br>[archive_bottle_target](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:870>) |
| B151 停止后请求原位保持 | 启用 | 异常后有限度发送新鲜反馈对应的六轴保持；不会自动回零或重抓；停止请求与普通错误分开记录。 | 结束后续路径，尽力保留现场状态。 | [fail](</home/user/Eye in hand/examples/piper_samples/common.py:548>)<br>[Engine.hold_after_stop](</home/user/Eye in hand/scripts/grasp_engine.py:697>) |
| B152 持瓶停机不削弱原保持 | 启用 | 已记录带瓶保持时，不套共享空爪100 mNm停机目标；只有保持命令、反馈和原位保持证据有效才重发原 bounded hold。 | 校验不通过仅记录未确认并保留原命令，不另发更弱或更深闭合目标。 | [BottleController.hold_after_stop](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:328>) |
| B153 停机保持命令条件 | 启用 | 目标5–84 mm、保持300–650 mNm、原内缩0–1 mm、开度漂移≤2 mm、力矩≤0.75 N·m、设备新鲜/有效；关节保持需已确认。 | 不满足则不改发夹爪命令；这是异常后的命令验收，不是正常运动检测。 | [BottleController.hold_after_stop](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:328>) |
| B154 finally恢复控制状态及释放资源 | 启用 | 临时速度、pose/motion guards、观察者等在finally还原；取消张爪任务；断CAN前停数据采集；连接上下文断开并释放锁。 | 失败不把临时回调或后台读写留给下一动作。 | [BottleController.go](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:486>)<br>[approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>)<br>[main](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3057>)<br>[fixed_transfer_and_release](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1051>)<br>[Engine.connection](</home/user/Eye in hand/scripts/grasp_engine.py:155>) |
| B155 模型文件完整性 | 启用 | DINO/SAM使用本地文件、SHA256清单校验、safetensors；网络不在线拉模型。NanoDet旧支路另有源码和模型摘要。 | 不匹配模型拒绝加载；NanoDet校验不等于当前每次都运行NanoDet。 | [Networks.__init__](</home/user/Eye in hand/scripts/multiclass_vision_worker.py:30>)<br>[BottleDetector.__init__](</home/user/Eye in hand/scripts/bottle_perception.py:70>) |
| B156 视觉worker错误与请求归属 | 启用 | 唯一请求id必须匹配响应；worker退出/异常/超时（客户端默认180 s）传播；取消时检查STOP；非持久客户端异常关闭进程。 | 不拿别次响应或空结果继续抓取。 | [VisionClient.analyze](</home/user/Eye in hand/scripts/multiclass_client.py:56>) |
| B157 常驻worker的并发与命令一致性 | 启用 | 启动锁、服务命令及解释器路径一致性检查、连接及响应预算；不接收已退出或连接断开的worker。 | 不偷偷复用另一个命令的服务；此处没有校验所有依赖/环境的摘要。 | [PersistentJsonWorker](</home/user/Eye in hand/scripts/persistent_worker_client.py:54>)<br>[socket_request](</home/user/Eye in hand/scripts/persistent_worker_client.py:16>)<br>[serve](</home/user/Eye in hand/scripts/persistent_worker.py:18>) |
| B158 常驻相机服务帧归属与原子快照 | 启用 | 服务启动时间之前的旧帧丢弃；新帧先validate；npz快照先临时文件再替换；反序列化allow_pickle=False。 | 避免半写文件、旧服务缓存或pickle内容当本次观测。 | [CameraSource.resident_loop](</home/user/Eye in hand/scripts/grasp_camera.py:223>)<br>[CameraSource.publish](</home/user/Eye in hand/scripts/grasp_camera.py:265>)<br>[serve](</home/user/Eye in hand/scripts/camera_worker.py:50>) |
| B159 ACT可选数据采集验收 | 仅--record-act-approach | 10–30 Hz；相机/关节/夹爪延迟≤150 ms、反馈有限有效、张爪变化≤2 mm、848×530图、时间递增且无过大丢帧；仅完整成功流程保留训练集。 | 坏样本/失败轮次丢弃；不将诊断失败写成成功训练数据。 | [ApproachRecorder](</home/user/Eye in hand/src/eye_in_hand_toolkit/act_dataset.py:67>)<br>[start_act_approach_recording](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3006>)<br>[discard_act_approach_recording](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3047>) |

## 手动续跑与其他可选入口

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B160 续抓来源目录及阶段 | 仅续跑入口 | 来源必须项目results/user_samples；必要plan/geometry/错误/图像齐全；没有已经夹持、提起、释放或完成证据；历史目标与反馈须一致。 | 不重放不完整、错误阶段的记录。 | [load_resume_evidence](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1860>)<br>[load_approach_resume_evidence](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1884>) |
| B161 一次性续跑声明 | 仅续跑入口 | 完整续跑、误停续接或失败复位检查claim及输出；执行前以独占创建x写声明；已用来源拒绝。 | 同次物理动作不能反复重放。 | [validate_complete_resume_source](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1924>)<br>[load_source](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:132>)<br>[home_only](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1390>) |
| B162 原位续抓姿态和开度 | 仅续跑入口 | 相对来源关节变化≤0.35°，开度5–86 mm且相对来源变化≤1 mm；自动续抓另验图像/深度；人工确认仍验几何与20 mm净空。 | 人工确认不会豁免关节/开度/桌面条件。 | [verify_resume_state](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1964>)<br>[verify_resume_frame](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1994>)<br>[verify_operator_confirmed_resume](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1978>) |
| B163 旧J5边界接近续跑 | 仅专项续跑 | 仅接受特定J5名义范围中止记录、还未闭爪/提起、有pregrasp和完整转运；关节距原pregrasp≤0.5°、张爪80–86 mm、力矩≤0.22 N·m并验瓶体。 | 不是普通抓取的观察前负载门；仅这个旧失败续跑入口。 | [load_approach_resume_evidence](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1884>)<br>[verify_approach_resume_state](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1945>) |
| B164 旧闭爪力矩误停续抬升 | 仅专项续跑 | 错误签名正确、尚未提起、原力矩峰值在0.65–0.75 N·m；须旧双侧居中窗口/新鲜力保持；当前角距原位≤0.5°。 | 不允许硬过载/无夹持证据记录跳过闭爪。 | [checked_source](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_force.py:29>)<br>[verify_live](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_force.py:91>) |
| B165 转运误停续接 | 仅专项续跑 | 检查原停位保持CAN三包属于同组、距错误<0.5 s、目标/轨迹与误停段一致、已转向未释放、当前停位偏差≤0.4°、开度差≤0.8 mm及当前力矩范围。 | 只续明确已验证的转运停位；已释放来源不重放。 | [load_source](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_transfer_corridor.py:61>)<br>[verify_live](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_transfer_corridor.py:114>)<br>[main](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_transfer_force.py:20>) |
| B166 预抓取can:link8专项续接 | 仅专项续跑 | 仅匹配指定错误、空爪84–86 mm/≤0.22 N·m、停位偏差≤0.4°、新鲜完整保持包；真实瓶体净空≥2 mm且不减小；专项仍要求40 mm桌面净空。 | 旧专项40 mm没有跟普通规划20 mm一起全局改掉。 | [load_source](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_approach_collision.py:18>)<br>[verify_live](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_approach_collision.py:64>)<br>[plan_exit](</home/user/Eye in hand/examples/piper_samples/bottle_resume_after_approach_collision.py:100>) |
| B167 失败闭爪的空爪退出 | 仅显式复位 | 需操作者确认瓶子仍在桌面，尚未成功夹持/提升，当前位置与开度负载匹配；原位张爪扫掠及原路线逆向退出通过。 | 不能把未知持瓶状态当空爪直接回零；该旧退出路线仍含40 mm净空判断。 | [load_failed_close_reset](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1303>)<br>[verify_failed_close_reset_state](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1318>)<br>[plan_failed_close_reset](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1328>)<br>[home_only](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1390>) |
| B168 可选记录原路返回 | 当前未启用 | return_via_placement_trace 默认false；启用则记录3–30000六轴样本、间断≤350 ms、终点匹配0.3°、严格目标范围，并要求规划J5≤+50°。 | 原路证据不够则不允许释放后执行该返回；这些条件不约束当前普通固定回程。 | [PlacementTrace.reverse_plan](</home/user/Eye in hand/examples/piper_samples/bag_return_path.py:33>)<br>[execute_reverse_return](</home/user/Eye in hand/examples/piper_samples/bag_return_path.py:62>)<br>[require_planned_j5](</home/user/Eye in hand/src/eye_in_hand_toolkit/planning_limits.py:7>) |
| B169 GraspGenX/cuRobo 可选分支 | 当前非默认 | 默认native；显式选择外部候选/GPU才检查部署环境、协议、候选矩阵、GPU轨迹、物理开口/几何合同及worker状态，仍经过共享验收。 | 当前源码仍有这些入口，不能因曾要求删除就认定已不存在；默认本地流程不运行它们。 | [main](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:3057>)<br>[generate_candidates](</home/user/Eye in hand/scripts/graspgenx_bridge.py:59>)<br>[plan_pick_gpu](</home/user/Eye in hand/scripts/curobo_bridge.py:186>) |

## 已关闭、已删除和旧模式残留

| 编号及规则 | 当前状态 | 条件与门限 | 不满足时/作用 | 源码 |
|---|---|---|---|---|
| B170 瓶身可见覆盖早期门 | 已关闭 | bottle_body_coverage_check_enabled=false，跳过旧100点（稀疏自适应最少40）且可见跨度25 mm的提前拒绝。 | 总稳定点、至少6个可解瓶身点、圆柱、RGB、真实接触带仍启用。 | [fit_bottle](</home/user/Eye in hand/scripts/bottle_perception.py:175>)<br>[measure_bottle_target](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:708>) |
| B171 观察采图静止门及2组几何共识 | 已关闭 | stability_gate_enabled=false；J6跨度0.32°、图像中位0.5/P90 0.9 px、2组几何及半径1 mm/轴2°/底4 mm/高8 mm一致性不在当前主路径执行。 | 当前1组观测；每组5张原始深度共识仍启用，不能混称“只取一张原始图”。 | [capture_bottle_observation_set](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:123>)<br>[bottle_geometry_consensus](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:167>)<br>[BottleController.capture](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:447>) |
| B172 补拍90%预测入画门 | 已关闭 | target_visibility_check_enabled=false；不检查预测目标近距5 cm及边缘8 px内90%入画比例。 | 只关闭移动规划的预测可见性；事后跨视角90%掩膜重投影仍启用。 | [_ViewGuard._check](</home/user/Eye in hand/scripts/bottle_active_view.py:267>)<br>[associate_views](</home/user/Eye in hand/scripts/bottle_multiview.py:182>) |
| B173 补拍相机和臂的RGB-D扫掠证书 | 已关闭 | swept_visibility_check_enabled=false；跳过扫掠在后盲区/画外/无效深度/观测遮挡后的拒绝。 | 实体桌面、自碰撞、相机臂距及原瓶关联仍在。 | [_ViewGuard._check](</home/user/Eye in hand/scripts/bottle_active_view.py:267>)<br>[_DepthFreeSpace.check_cells](</home/user/Eye in hand/scripts/bottle_active_view.py:182>) |
| B174 邻瓶障碍及开爪扫掠 | 已关闭 | bottle_scene_obstacles=false；不从单相机给相邻瓶建立硬障碍。 | 只取消邻瓶模型；目标瓶、桌面、自碰撞、相机检查没有一起取消。 | [apply_scene_obstacle_policy](</home/user/Eye in hand/scripts/bottle_obstacles.py:7>)<br>[scene_obstacles](</home/user/Eye in hand/scripts/bottle_obstacles.py:16>)<br>[finish_bottle_recognition](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:811>) |
| B175 J5≤−45°和1.5°接近限位余量 | 已删除于当前接近策略 | 当前接近没有J5≤−45°门；approach_joint_margin=0.0。补拍独立0.5°及可选原路返回J5≤+50°是另两项。 | 不能把其他分支余量误当旧限制又恢复。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>)<br>[_ViewGuard._check](</home/user/Eye in hand/scripts/bottle_active_view.py:267>)<br>[require_planned_j5](</home/user/Eye in hand/src/eye_in_hand_toolkit/planning_limits.py:7>) |
| B176 旧j2_lead廉价终点预筛与异步角点包络 | 当前endpoint不执行 | endpoint/synchronized走六轴共同进度；staged旧分支才单独准备腕部/J2先行或检查异步单轴角点。 | 当前2°整段碰撞粗查仍在，但不是那条已去掉的预筛。 | [plan_approach_waypoints](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1699>)<br>[plan_guarded_lift](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2674>) |
| B177 候选个数上限及连续四次比较 | 当前不存在于native搜索 | 保留所有允许候选，按排序找首条完整可行；有时间预算，但无候选上限。 | 耗尽时间或候选才失败，不额外求四个可行候选。 | [plan_pick](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1307>) |
| B178 运动中路径偏差暂停/恢复与几何检测 | 当前endpoint_only不执行 | 旧PathRecoveryGuard的1°恢复触发、0.8°恢复、2°硬偏差、3 s恢复预算和反馈调时钟仅相应continuous/旧分支；当前接近固定时间流不装这些回调。 | 仍有段末验收和设备反馈，不能等同所有运动检查已删。 | [PathRecoveryGuard](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:79>)<br>[approach_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2122>)<br>[stream_bottle_fixed_time](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:181>) |
| B179 张爪时机械臂运动即停 | 已删除 | require_arm_stationary 参数被忽略；允许主动张爪与机械臂移动。 | 开度、范围、健康、完成屏障仍存在。 | [Controller.open_empty_steps](</home/user/Eye in hand/examples/piper_samples/common.py:451>)<br>[ApproachOpening](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:22>) |
| B180 张爪期间的独立力矩负载门 | 当前瓶子不执行 | 共享open_empty_steps默认保留0.22–0.65 N·m初始负载门及张开1 mm后的0.22门；瓶子普通张爪、释放和平行张爪都显式传 initial_effort_limit_nm=None。 | 瓶子张爪期间的实测力矩仅记录；释放完成后的持续0.22 N·m验收仍是另一项启用规则。 | [Controller.open_empty_steps](</home/user/Eye in hand/examples/piper_samples/common.py:451>)<br>[open_bottle_gripper](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:200>)<br>[ApproachOpening.__init__](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:28>) |
| B181 观察前0.22及空爪闭合0.35负载硬停 | 已删除于对应入口 | observation_gripper力矩只记录；close_empty_at_home无0.35 N·m负载判定。 | 释放后持续0.22、特殊续跑0.22及闭爪0.75保护仍然存在。 | [observation_gripper](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:960>)<br>[close_empty_at_home](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:609>)<br>[ReleaseOpeningMonitor](</home/user/Eye in hand/scripts/gripper_release_guard.py:17>) |
| B182 旧双侧居中、图像随动和保持验收 | 当前正常连续模式不执行 | 旧两侧居中/视觉随动、背景光流、采图后0.2°漂移、提起后3 s视觉保持只在旧诊断或专项恢复调用。 | 当前抓取成功靠单次>0.5 N·m，正常提起后不重新定位瓶子。 | [two_sided_seating_evidence](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2381>)<br>[lift_bottle](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2761>)<br>[execute_grasp](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2925>) |
| B183 旧低位转运规划 | 当前fixed_waypoints不执行 | low_v2/旧转运有顺时针J1跨度限制、内收搜索、瓶底10 mm、低位高度上限0.30–0.60 m、准备净空15–30 mm及50–100 mm撤离等检查。 | 它们仍在文件但不应计入当前固定转运的活动门限。 | [plan_transfer](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:466>)<br>[check_route_envelope](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:435>)<br>[plan_home](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:563>) |
| B184 通用小步及旧圆罐profile边界 | 当前瓶子路径不使用 | 通用jog每次≤2°、recovery_target离已知点≤30°；旧圆罐profile限定关节/目标XYZ、小步数、总行程等。BottleController覆盖了相关普通姿态检查。 | 不能把共享文件里的每个小步/圆罐限制都说成当前抓瓶硬条件。 | [jog_target](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:78>)<br>[recovery_target](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:15>)<br>[check_profile](</home/user/Eye in hand/scripts/grasp_engine.py:34>)<br>[BottleController.check_pose](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:360>) |

## 数值不是同一个物理量

开度反馈85.4 mm不等于夹爪实体开口85.4 mm；当前最大实体开口为70 mm。命令620/500 mNm、反馈0.5/0.65/0.75 N·m属于不同位置的命令限幅或反馈判断。桌面20/15 mm是几何净空，通用Scene的Z=15 mm是基座坐标中的桌面高度，不能合并成同一条阈值。各处分支的严格大于、小于和取整以源码为准，日志显示值的四舍五入不改变原始比较。

当前配置中的来源说明文字也有历史残留，例如“实时净空守卫”描述不能代替现有 `endpoint_only` 的实际调用方式；放置位的来源文字不代替当前六轴数值。生效范围以开关、函数调用和实际目标值为准。

## 完整源码索引与范围

- [规则分组JSON](</home/user/Eye in hand/results/code_audits/bottle_defensive_20261103/rules.json>)、[规则分组CSV](</home/user/Eye in hand/results/code_audits/bottle_defensive_20261103/rules.csv>)：与本文规则一一对应，可按编号、状态或环节过滤。
- [源码逐项JSON](</home/user/Eye in hand/results/code_audits/bottle_defensive_20261103/source_index.json>)、[源码逐项CSV](</home/user/Eye in hand/results/code_audits/bottle_defensive_20261103/source_index.csv>)：覆盖54个相关源码文件，记录每个判定的文件、行号、函数、包围条件、异常上下文和完整语句，并保存源码/配置SHA256。
- 索引共3839个语法候选，包括全部if条件、933条raise（含原异常重抛）、守卫调用、异常分支、finally、有限等待、提前跳过和数值钳位。**这些数字不是启用保护数量**；其中包含成功分支、重复调用和可选/旧模式。上表才标明当前用途。
- 范围包含抓瓶正常入口、通用控制器、相机/视觉worker、感知和规划、补拍与融合、固定转运/回零、各显式续跑入口、GraspGenX/cuRobo可选实现与ACT采集。共享 `gbag_motion.py` 仅索引瓶子引用的边界/五次曲线/可选返回流，`hardware.py` 仅索引OrbbecCamera。
- 第三方SDK/固件、PyTorch/OpenCV/FCL/优化器库内部检查及其他抓袋/调度程序不是本清单的审计范围。共享文件中的旧main、测试或其他物体辅助方法只在源码索引出现，不表示正常抓瓶调用了它们。

## 本轮拟合质量调整

配置 `bottle_fit_quality_check_enabled=false` 已用于正常抓瓶的单视角、同掩膜碎片及补拍融合。瓶身RMS和尺寸标准差继续计算并保存在 `fit_quality_check` 中，`exceeded_limits` 标明超过原参考门限的指标，不再据这两项拒绝目标。改回true可恢复原2 mm/1 mm拒绝条件。

本轮离线回归183项通过，覆盖实测/合成点云、单视角、碎片、多视角及补拍调用链；未连接或驱动机械臂。源码索引和行号已随本次修改更新；调整前的审计快照保存在 `results/code_audits/bottle_defensive_20261103/before_fit_quality_disabled/`。

## 2026-11-03 相机目标净空关闭与深入调整

用户明确要求关闭相机与目标瓶体的净空保护。新增布尔配置 `bottle_camera_clearance_check_enabled=false`，同时控制CPU/FCL、CUDA结果判定、候选端点、闭爪扫掠和路径复核。相机与目标瓶体的3 mm包络拒绝及7.50 mm规划停位余量均关闭，原始距离继续写入报告；相机与其他物体、桌面及机械臂其他碰撞规则按原配置执行。

为修正用户观察到的浅抓滑脱，将 `grasp_standoff_m` 从8 mm改为0，`minimum_pad_insertion_m` 从8 mm提高为15 mm。原命令无需新增参数。

使用 `20261103_183553_bottle` 的原始保存帧、几何与模型评分候选离线重放，完整GPU规划通过，选中姿态的指尖内深入量15.8248 mm、模型相机净空3.2044 mm；该净空低于旧7.50 mm门限，当前按用户要求允许。相关128项离线回归通过。原来的约9.2 mm滑脱姿态现被深入门限拒绝。本次没有执行实机抓取，不承诺每次抓取成功。

回放：`results/offline_checks/20261103_bottle_deeper_grasp/camera_target_guard_disabled/replay.json`。备份路径记录：`/tmp/bottle_camera_target_guard_backup_path.txt`。
