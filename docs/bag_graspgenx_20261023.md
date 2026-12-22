# 抓袋子同步 GraspGenX / cuRobo 优化

新版使用独立入口 `graspgenx-bag-pick`。原 `bag_pick.py` 命令仍执行原来的抓袋流程。

## 2026-11-03：直接提手试验已回退

按用户要求，默认配置已切回 `bag_perception=whole-bag`，恢复先识别整袋再寻找提手。普通抓袋、GPU抓袋及狗交接的新订单均读取此默认配置。若原命令显式带有 `--bag-perception handles`，请改为 `--bag-perception whole-bag`；命令行参数优先于配置文件。原多目标距离选择、同袋重复检测过滤以及已关闭的15 mm高度保护继续沿用。此次回退不发送机械臂运动或故障复位指令。

下节记录直接提手试验时的实现与离线验证；该模式保留供显式选择，当前默认流程已恢复为整袋识别。

## 2026-11-03：直接识别提手试验与回退

试验时配置为 `bag_perception=handles`：在完整观察画面上直接执行提手DINO检测，再对各提手框运行SAM；不执行整袋DINO、整袋SAM或袋子ROI提手搜索。只接受包含strap/handle名词的检测标签，避免把“vertical”等残缺短语对应的机械臂/背景框当作提手。沿用现有模型，无需下载或训练。

每个提手独立使用本帧标定RGB-D寻找有足够实测支持的近处连续带材，去掉孔洞后的离散背景；缺失深度只保留邻近实测前景标签，深度本身不补值。同一提手的环形框和腿部框按重叠实测材料去重。多个目标按提手点云到观察相机的欧氏距离中位数排序，低置信度近目标不会被固定数量截断。这里的“最近”指提手距离，已经不再按整袋掩膜距离选择。`--pixel`仍要求命中唯一提手实体。

选中提手继续使用原局部表面、25像素轮廓、横截面宽度、夹持垫、GraspGenX/几何候选和GPU规划。袋身无需语义识别，改从提手下方实测场景点中关联局部连通材料，建立粗略包络并按既有标定桌面策略延伸下界。该包络描述可见局部材料，不能视作完整袋型或隐藏袋身重建。局部深度不足时明确报告关联失败，不伪造固定袋子尺寸。原15 mm高度保护继续关闭。

当前抓袋命令可直接使用。需要明确使用GraspGenX模型候选时：

```bash
cd "/home/user/Eye in hand"
./graspgenx-bag-pick --execute --auto-observe --bag-perception handles \
  --candidate-source graspgenx --planning-timeout 120 --speed 18 \
  --observe-duration 2 --approach-duration 7 \
  --approach-speed-factor 1.0 --gripper-close-mode fast
```

回退时把同一条命令中的 `--bag-perception handles` 改成 `--bag-perception whole-bag`，恢复先识别整袋再找提手。两种模式共享当前运动、最近目标去重和已关闭15 mm保护的设置。普通 `bag_pick.py` 入口也接受该参数。配置文件 `examples/piper_samples/bag_config.json` 中的 `bag_perception` 决定未传参数时的默认行为；狗交接的新订单读取这份配置，若需要全局回退可将该字段改为 `whole-bag`。已有冻结订单按其自身配置运行。

`network/network.json` 记录 `target_type=bag_handle`、`whole_bag_detection_used=false`；`target_selection.json`记录每个提手距离、去重和深度拒绝依据。`network/depth_refined_masks.npz`保存实际采用的提手掩膜和 `local_depth_occupancy`，`network/local_body_occupancy.json`记录局部包络来源。`geometry.json.bag_perception`区分两种模式；直接模式的 `bag_id=direct_handle_*` 仅为当前目标引用，不代表检测到了整个袋子。原始SAM掩膜保留。

三份真实存档 `20261103_202231_bag_graspgenx`、`20261103_202244_bag_graspgenx`、`20261103_200404_bag_graspgenx` 经更新后的常驻视觉服务直接识别提手，分别保留36、34、28个几何候选。几何候选模式和GraspGenX模型模式各完成一次完整离线GPU接近/闭爪/提升规划。`whole-bag`模式也用同帧真实模型重测通过。新增18项离线测试，相关回归517项通过，继续排除已确认的两项历史基线失败。本次没有连接相机或CAN、没有执行实机抓取。

验证记录：`results/direct_handle_trial_20261103/validation_summary.json`；重放脚本：同目录 `validate_saved_frames.py`。视觉常驻服务已更新并用上述存档预热。修改前源码、配置及相关测试完整备份于 `/home/user/Eye_in_hand_backups/before_direct_handle_20261103-205029/`，包含本次改动前的全部用户修改。

## 2026-11-03：关闭抓取点相对袋身顶部的15 mm高度保护

按用户要求，移除“抓取点距袋身顶部不足15 mm，提手与袋身尚未可靠分离”的报错停止条件，并同时移除相同高度条件对 `grasp_candidates` 的过滤。通过现有提手测量的候选不再因相对袋身顶部的高度被剔除。修改覆盖 `bag_pick.py`（普通抓袋、GraspGenX/几何GPU抓袋、狗交接共用）和旧版 `gbag.py`；原命令无需增加参数，下一次运行即生效。

高度差只作为诊断值保存：`geometry.json.handle_body_separation.contact_above_body_m` 为接触点Z减袋身顶部Z，`contact_height_check_enabled=false` 明确记录该项已关闭。

新增12项无硬件测试覆盖低于袋身顶部、零间距、14/15/20 mm间距，以及高/低候选混合时低候选仍被保留。相关回归499项通过；两项前一轮已确认的基线失败（历史释放角度断言、cuRobo缓存测试的旧机器人配置桩）继续排除。原 `20261103_202244_bag_graspgenx` 的历史目标2在修改前复现15 mm报错，修改后在同一实测高度差−50.39 mm下通过几何测量并保留24个候选。最近两次存档按当前默认目标选择分别保留36、56个候选。验证记录在 `results/bag_contact_height_disabled_20261103/validation_summary.json`；本次只做离线测量回放，未执行实机抓取或完整路径规划。

修改前源码备份：`/tmp/bag_height_gate_before_rdrzdn3w/`。

## 2026-11-03：过滤同一袋子的提手区域重复框

最近两次运行 `20261103_202231_bag_graspgenx`、`20261103_202244_bag_graspgenx` 都把同一只袋子的整袋检测记为目标1、提手上半部重复检测记为目标2。目标2距相机约0.420 m、0.415 m，比整袋约0.439 m更近，因而被原距离排序选中；它缺少独立袋身，随后分别触发“袋体点云前景分裂”和“抓取点距袋身顶部不足15 mm”。第一次独立袋身点云的最大连通部分只占56.98%，低于65%；第二次错误袋身顶部比接触点还高50.39 mm。两次均未进入抓取接近、闭爪和抬升阶段。

选择前现在补充过滤提手区域重复检测：较小掩膜不超过父实例60%，至少95%包含在父实例内；双方至少有一段提手分割的交并比达到80%；小实例在提手框下方缺少自己的袋身，而父实例有独立下方袋身。全部条件成立才合并，不能仅凭检测框重叠或距离接近合并两只袋子。原单段提手误标整袋的规则保留。过滤后继续在独立袋子之间按相机距离排序；该轮保留的15 mm高度条件随后按用户要求关闭，见上一节。

`target_selection.json.redundant_detection_details` 记录被过滤的实例、父实例、原因、掩膜包含比例和共享提手交并比。两次原始RGB-D与原始分割离线对照都复现原报错；修复后均选中目标1，分别得到36、56个几何候选并通过原几何验收。相关回归393项通过，沿用前一轮已确认的两项基线失败排除。原命令不变，新运行直接加载更新后的选择代码。本次没有连接相机或CAN，没有执行实际抓取，也未据此宣称完整路径规划成功。

可复查 `results/bag_duplicate_validation_20261103/validation_summary.json`，或在项目根目录执行 `.venv/bin/python results/bag_duplicate_validation_20261103/validate_replay.py` 重放。原运行目录及原始掩膜未改写；修改前源码在 `/tmp/bag_duplicate_before_uyhpw03l/`，对照用的原 `bag_pick.py` 另保存在验证目录的 `baseline_source/`。

## 2026-11-03：多袋按观察相机距离选择

观察画面检测到多只外卖袋时，默认选择距当前观察相机最近的袋子进入提手测量和规划。距离使用本帧相机内参与畸变参数，把各实例掩膜内 0.05–1.2 m 的有效深度反投影为相机坐标，取三维欧氏距离的中位数。每只袋子先独立沿用已有的袋身锚定深度清理，避免提手孔洞后的袋子或背景影响排序；原始深度与 SAM 掩膜不改写。

手动 `--pixel X Y` 仍锁定所选袋子的提手实体；重复识别为整袋的同一提手仍按原规则剔除。单袋、部分入画、提手宽度与净空、J5 上限、IK、碰撞和夹持验收条件保持原值。距离只用于选择本轮规划目标；最近袋子几何或路径不通过时沿用原有停止处理，不自动换成远袋。缺少有效深度的实例记录为无法排序，所有候选都无法排序时停止。

普通抓袋、GraspGenX/几何候选 GPU 抓袋及狗交接共用这个选择入口，原命令无需修改。抓袋使用专用整袋检测与提手分割请求，保留全部独立袋子检测，取消该请求原有的前四个置信度截断；瓶子和混合类别请求继续使用各自原有规则。复用本轮观察画面，不增加采图或观察位移动。

`target_selection.json` 记录每袋的有效深度点数、相机距离、距离名次和最终目标 ID；`geometry.json.target_selection` 保存相同选择依据。第二视角使用独立的 `observed_view2_target_selection.json`。识别或测量失败时也保留已经产生的排序记录。

新增24项离线测试通过，相关回归385项通过；另两项既有失败（历史释放角度断言、cuRobo缓存测试的旧机器人配置桩）已用修改前代码复现。`20261103_200404_bag_graspgenx` 的保存画面经更新后的真实模型重新检测出3个袋子候选，按当时距离规则选中约0.424 m的候选3；同帧候选1约0.429 m、候选2约0.832 m。该记录只证明距离排序，不能证明每个检测都是独立袋子；后续最近两次复查暴露的提手区域重复框处理见上一节。选中目标仍受原“袋体点云前景分裂”校验拦截，不能报告完整规划或实机抓取成功。空闲视觉常驻服务已更新并用存档预热，本次没有打开相机或CAN、没有发送运动命令。详细记录见 `results/bag_nearest_validation_20261103/validation_summary.json`。

## 2026-10-26：J5 正向规划上限 +50°

本流程把 +50° 设为不可放宽的 J5 规划上限，原负向限位不变。抓袋任务配置只接受40–50°的接近上限，缺省为50°；观察位、路径1/2、抓袋运动目标、放置原路返回的全部反馈折线点均检查。GPU 接触/抬升 IK 及 cuRobo 的 J5 搜索上界也不允许通过配置放宽至50°以上。

此前抓袋接近段已经限制50°，但 AS2W 订单放置使用独立的冻结运动学，仍按通用 +70° 上界求解，导致释放目标可出现57.423°。现在仅收紧该次规划进程的 IK 和目标选择器运行时边界，不修改标定、关节模型或冻结文件；原3°关节余量继续生效。规划输出和 `recipient_ready` 交接前再次验收，旧超限目标不会继续执行。求解器可按原策略在筐内允许范围内收或使用其它已标定朝向；仍无解时拒绝交接，不把57°直接截成50°，也不会自动移动狗。

对最近失败订单的原狗位姿做无硬件离线重算，J5 从57.423°变为44.334°，在原允许范围内收6 cm，其余标定和TCP验证保持通过。这不代表消除了J5受阻等硬件问题，也不代替筐沿净空的现场验收。原命令无需变更；常驻放置服务每次启动独立求解进程，下一单即可使用新限制。

## 2026-10-26：释放后沿本次放置轨迹反向返回

原 `handoff_waiting_bag.py`、GPU 抓袋及普通抓袋入口共用此返程逻辑，无需修改命令。保持路径1、订单对应的释放点、去程 MOVEJ、夹持力度和回零设置不变；只在路径1→释放点期间旁路记录六轴反馈，释放后把本单实测关节折线反向执行。返程按现有回零速度重新计时，以 20 ms 指令周期连续跟随，只在路径1终点验收到位，不逐点停顿；不复用去程夹爪闭合命令。记录起点与标准路径1在既有 ±0.3° 验收范围内的差值，会在反向轨迹末端接回标准路径1，然后执行原回零和空爪闭合。

本单运行目录保存 `placement_outbound_path.json`、`placement_return_plan.json`、`placement_return_result.json`，`joint_stream.jsonl` 中返程的 `path_profile=recorded_joint_polyline`。反馈轨迹不足、端点不符、采样中断超过350 ms或轨迹点超关节命令限位时，不允许释放；张爪后若机械臂离开记录轨迹起点超过0.3°，或返程期间发生通信/驱动/夹爪故障、取消、跟随停滞，则停止后续流程，不退化为直达路径1或直接回零。正常回零后双相机采集仍自动结束。

这是按实测关节反馈重建的反向折线，不是硬件级精确倒带，也不是新增的篮筐碰撞规划。期间机械狗和筐必须保持静止；张开夹爪与筐沿的净空仍须低速现场验证。原路几何不能证明张爪后一定无碰撞，不应将 `geometry_checked=false` 解释为安全验收。

## 2026-10-25：仅替换候选来源

当前默认 `--candidate-source geometry`：直接使用已识别提手的几何接触候选和原有朝向模板，不调用GraspGenX生成或评分，不添加密集OBB候选。先使用原CUDA提手接触IK，再按原模板顺序补充姿态，全部通过原夹持垫/开口关联后交给现有GPU规划器；不伪造模型分数，也不经过模型坐标转换和额外对称扩展。

GPU可达性筛选、cuRobo路径规划、原网格碰撞检查、提手绕行搜索、闭爪扫掠和提升验收继续使用原实现。观察位2秒、接近目标7秒、18%速度、闭爪/提升150 mNm、提升后转运250 mNm、路径1/2及释放回零顺序的配置文件均未更改。原运行命令继续有效，入口名称保留以兼容既有调用。

同一份 `20261023_204103_bag_graspgenx` 存档，新方式得到52个候选并完成GPU规划。旧存档原始候选6516个、提手关联后4774个；新方式直接得到52个可用提手候选。首次恢复服务后的冷启动生成2.06秒、规划5.88秒；预热重放生成0.64秒、规划0.54秒，两次新路径完全相同。198个接近、闭爪和提升采样全部通过原CPU/FCL复核。本轮99项相关回归通过，GraspGenX服务推理请求计数仍为0；以上为单份存档的离线结果，实机效果仍需试抓确认。

当前候选报告为 `candidate_generation.json` 和 `handle_geometry/report.json`，候选位姿保存在 `handle_geometry/candidates.npz`。`plan.json.grasp_generator.generator` 为 `handle_geometry`。验证记录位于 `results/bag_native_candidates_20261025/validation_summary.json`。

需要对照此前的模型候选时，在原命令中加 `--candidate-source graspgenx`；模型版生成和评分保留供显式选择。修改前备份位于 `/home/user/Eye_in_hand_backups/before_bag_native_candidates_20261025-121837/`。

## 提升后加强转运保持

针对路径1到路径2之间袋子脱落，闭爪及提升阶段继续使用150 mNm；完成提升后、前往路径1之前，明确下发 `bag_transfer.hold_effort_mNm=250` 的保持命令，持续到路径2张爪释放。此前该配置为150，固定标点流程也未实际使用这一字段，整个转运阶段沿用闭爪命令。

同时启用配置已有的 `hold_preload_feedback_mm=0.75`，将闭合目标向内推进至多0.75 mm反馈量，并限制命令不低于SDK零位。直接闭爪模式以原闭合目标和实际反馈中更小者作为基准；当前0.7 mm闭合目标得到0 mm保持目标。SDK的力矩参数是位置控制时的力矩限额，仅调高上限可能不会增加实际夹紧程度，因此需要这一步有限预压。这里的反馈量不等同于实际爪间距。

加强命令由原版与GPU版共用的抬升后入口发送，没有新增停稳等待、采图或位置复核。原关闭的转运力矩尖峰检测、闭爪保护值、7秒接近预算、标点和运动速度继续沿用。`transfer_hold.json` 记录加强命令，转运日志同时记录保持力矩配置和反馈；是否实际夹牢仍需实机试抓确认。

修改前备份：`/home/user/Eye_in_hand_backups/before_bag_transfer_hold_20261023-203205/`。

本项99项相关模拟测试通过，覆盖加强时机、提升失败时不加强、预压范围、CAN/驱动故障/取消、路径1/2期间保持250 mNm及释放回零顺序。完整袋子测试中的4项既有失败（旧路径2期望、3项旧J5报错文本）已在本项修改前的源码和配置中复现。记录位于 `results/bag_transfer_hold_20261023/validation_summary.json`。本次没有连接相机或CAN、没有执行实机运动。

## 观察位到夹取位以7秒为目标

`graspgenx-bag-pick` 默认启用 `--approach-duration 7`。预抓取和最后插入两段共用约6秒轨迹预算，另预留约1秒给原来的两次终点确认和路径复核。按原两段时长的比例统一压缩五次平滑时间曲线，保留全部绕行标点、六轴同步关系、25 Hz指令节拍和18%控制器速度档位。原来已经更短的接近动作不会被拉长。观察段仍为2秒，闭合、提升和路径1/2沿用原流程。

7秒是开始接近到夹取位的目标，不含识别、规划和闭爪；机械臂反馈滞后或现场检查额外耗时会延长实际时间，终点确认继续按原条件执行。`approach_motion.json` 记录两段原计时、新预算、实际耗时和成功/失败状态。`--approach-speed-factor 0.6` 继续放慢轨迹推进；`--approach-duration 0` 精确恢复本项修改前的接近计时。

本次对比的实机存档为20:07的 `20261023_200724_bag_graspgenx` 和19:51的 `20261023_195100_bottle`，两次目标与姿态不同，属于日志对照：

| 阶段 | 抓瓶子 | 抓袋子 |
| --- | ---: | ---: |
| 视觉模型推理 | 0.228秒 | 0.576秒 |
| 候选生成总耗时 | 0.505秒 | 1.230秒 |
| 其中GraspGenX模型推理 | 0.489秒 | 0.186秒 |
| 路径规划和验收 | 1.950秒 | 6.368秒 |

袋子先识别整袋、再在袋子ROI内识别提手，还需把模型姿态与本轮提手实体及夹持垫关联。候选保留2882个，其中1600个进入分批GPU筛选；瓶子保留1056个，瓶身区域预筛后556个进入GPU筛选。袋子这次因相机/提手及非夹持区域碰撞做了两次绕行搜索，分别2.006秒和0.581秒。模型已常驻，抓袋子的纯GraspGenX推理本次更快；主要差异来自候选适配、筛选及几何路径约束。

这次抓袋子实机接近段为11.041秒，其中两段轨迹8.786秒和1.200秒，其余约1.055秒为终点确认、状态刷新及几何复核。新预算将这两段轨迹合计缩为6秒，按同一存档的原有额外耗时估算约7.06秒；实际结果以下次实机 `approach_motion.json` 为准。修改前备份在 `/home/user/Eye_in_hand_backups/before_bag_approach_7s_20261023-201516/`。

同一存档路径的模拟反馈重放为6.96秒，两段轨迹分别5.279秒和0.721秒，SDK档位均为18%。模拟仅替代硬件反馈及几何RPC，检查所发指令沿原来的全部路径边推进；本轮139项相关回归通过，包含瓶子原计时兼容性、两段原终点确认、异常清理及非零起始时间的末帧计时边界。未执行实机运动。验证记录在 `results/bag_approach_7s_20261023/validation_summary.json`。

## 提手碰撞导致重复规划的修复

`20261023_194142_bag_graspgenx` 的50个候选全部在前往预抓取位的途中撞到提手。原cuRobo搜索世界只有袋身和桌面，路径提议缺少提手约束；精确网格验收虽然正确拒绝了碰撞，却只能不断更换候选。

现在每400个候选完成可达性和端点检查后立即规划，有完整可行路径就返回。若cuRobo接近路径与提手冲突，使用原GPU几何检查进行双向关节空间绕行搜索；起终点保持不变，每条边仍按0.5°采样，保留原网格、提手实体、袋身、相机、桌沿、自碰撞和J5不超过+50°的判据。绕行每次预算2秒，整轮累计预算4秒；搜索预算不足时只使用已经全部检查通过的路径。闭爪、插入和抬升仍通过原验收后才可执行。

夹持垫关联增加数组预筛，随后仍调用原来的精确接受函数。同一失败帧13898个原始对称候选的接受与拒绝结果完全一致（保留5046个），关联耗时从约2.78秒降至0.32秒。观察位起点的15个张爪扫掠采样共用一次，起点本身碰撞时直接报告原因。

同一存档、同一预热GPU进程对照：旧版18.77秒后失败；修复后3.70秒通过，只检查1600个候选、一次cuRobo路径提议及约0.46秒绕行搜索。新路径246个采样全部通过原CPU/FCL复核，另一个原有成功场景也通过。结果在 `results/bag_planning_repair_20261023/validation/summary.json`；以上为离线规划时间，尚未执行实机抓取。原运行命令、2秒观察节拍、18%接近档位、150 mNm闭合与保持力矩、路径1/2和释放回零顺序继续沿用。

修改前备份位于 `/home/user/Eye_in_hand_backups/before_bag_planning_repair_20261023-194903/`。`source.tar.gz` 和 `manifest.json` 保存本轮修改前的源码与校验值。

## 固定观察位运动压缩到2秒

`graspgenx-bag-pick` 默认使用 `--observe-duration 2`，为六轴零位到配置观察位的五次平滑轨迹请求 2 秒。规划器会按速度、加速度和加加速度约束延长轨迹。跟随保护等待、终点确认和稳定采图另计。

2026-12-06 恢复观察位原顺序后，一号位最大关节行程为 50.09°。默认请求下，控制器限速档位为 63%，平滑轨迹规划约需 2.03 秒。专用速度只用于零位到一号观察位，成功或异常退出都会恢复后续抓取速度。`observation_motion.json` 记录目标时长、控制器档位和含终点确认的实际耗时。

本项89项模拟回归通过，覆盖2秒轨迹、原路径不变、观察后速度恢复、停滞/CAN异常/取消保护，以及原袋子和瓶子同步轨迹兼容性；未执行实机运动。修改前源码归档在 `/home/user/Eye_in_hand_backups/before_bag_observe_2s_20261023-192926/`。

## 2026-10-23 再次同步抓瓶优化

本轮对齐抓瓶提交 `0371bf1` 的途中张爪，并补齐袋子入口尚未启用的相机常驻、关节反馈启动和观察路径 GPU 检查。下面的运行命令不需要改变，新开关默认启用。

- `--persistent-camera`：任务使用共享 RGB-D 采集服务，结束任务只断开客户端。记录 `camera_service.json` 中的服务 PID 和复用情况。`--no-persistent-camera` 恢复独立连接；已有相机服务运行时，应先执行 `.venv/bin/python scripts/stop_persistent_workers.py --name camera` 释放设备。
- `--observe-from-joint-feedback`：使用新鲜关节反馈规划从零位到观察位，不在零位等待稳定 RGB-D 采集、不保存 `initial.npz/png`。到观察位后仍按原规则采集稳定画面；已经处于观察位时也采集新画面。预览、不使用自动观察位，以及显式 `--no-observe-from-joint-feedback` 保留原采图方式。关节初始读数记录在 `initial_state.json`，启动计时记录在 `startup_timing.json`。
- `--gpu-observation`：零位到观察位、观察位终点及固定目标预检使用 `bag_curobo` 的 CUDA 原网格查询。保留袋子原有的桌沿、`BoundedTable(c)` 的平面、15 mm 净空、完整夹指扫掠、相机盒体及 SRDF 自碰撞规则；没有照搬瓶子的无限桌面。`observe_plan.json.collision_backend` 为 `warp_bag_home_sweep_float64`。`--no-gpu-observation` 恢复原 FCL 检查。
- `--parallel-open`：沿用袋子原本边走边张爪的节拍，在同一个关节控制线程中轮询反馈并按需续发150 mNm张爪目标。保留用户关闭的张爪到位等待，不复制瓶子“预抓取位等待张爪完成”的条件。记录 `parallel_opening.json`；其 `wait_before_grasp_s` 为0。开始闭爪前、异常或取消时先结束张爪操作，避免之后再次发送张爪目标；没有新增 CAN 写入线程。`--no-parallel-open` 恢复本轮修改前的袋子单次张爪命令，同样不等待到位。

观察位、路径1/2、提升高度、150 mNm闭合与保持力矩、关闭的抓前/提升后视觉复核，以及固定标点转运顺序保持原值。原 `bag_pick.py` 默认流程不启用这些新的运行时适配。

本轮相关回归262项通过，包含相机服务模拟、完整观察位启动接线、同步关节时间曲线、短路径不等待张爪、取消/故障清理，以及闭爪前停止续发张爪。两种开度（70/40 mm）共296个姿态的 GPU/FCL 问题列表完全一致，包含22个碰撞样本；已预热的102点观察路径检查含IPC约9.4 ms。完整存档抓袋重放通过，结果位于 `results/bag_latest_sync_20261023/`。原抓袋测试另有44项通过、4项既有失败（旧路径2期望值和3条J5错误文本），均在本轮修改前快照复现，记录在该目录的 `baseline_regression.txt`。本轮测试不连接相机或CAN，未发送实际机械臂或夹爪命令。

同步前快照：`bag-before-latest-sync-20261023-185138`。独立可校验备份位于 `/home/user/Eye_in_hand_backups/before_bag_latest_sync_20261023-185138/`，包含源码、标定、Git bundle及原工作区补丁。需要精确恢复到本轮修改前的袋子优化版本时，在保存后续修改并退出抓取程序后执行：

```bash
git restore --source=bag-before-latest-sync-20261023-185138 --worktree -- \
  examples/piper_samples/bag_pick.py \
  examples/piper_samples/bag_graspgenx_pick.py \
  scripts/bag_curobo_geometry.py scripts/bag_curobo_worker.py \
  scripts/bag_graspgenx_bridge.py
.venv/bin/python scripts/stop_persistent_workers.py --name bag_curobo
```

下次运行会按恢复后的代码重建袋子规划服务；继续使用 `graspgenx-bag-pick` 即可。

## 运行新版

```bash
cd "/home/user/Eye in hand"
./graspgenx-bag-pick --execute --auto-observe --planning-timeout 120 \
  --candidate-source geometry --speed 18 --motion smooth \
  --gripper-close-mode fast
```

当前使用几何提手候选，GraspGenX候选生成和评分可通过 `--candidate-source graspgenx` 显式恢复。Fast 在候选中用 IK 选定一个抓取姿态，并在同一次调用中规划接近、夹持和提起。TimeOpt 的三段时间戳接入连续执行路线；控制器限速和 C2 曲线会延长最终执行时间，实际时长写入 `approach_motion.json` 与 `transfer_plan.json`。保留原网格 CUDA 碰撞检查、闭爪扫掠、常驻服务复用与快速闭爪。Fast 模式下 `--approach-duration` 不再覆盖 TimeOpt 时间。

袋子规划默认使用 `/home/user/piper-curobo-fast-ab` 中的 cuRoboV2 Fast。常驻规划服务名为 `bag_curobo_fast`，与旧版 `bag_curobo` 和水瓶服务分开；提手候选仍由实测几何生成，入口名中的 `graspgenx` 不代表默认调用该模型。可用 `--curobo-lab` 显式指定其他环境。

接近段直接复用瓶子版的固定时间轨迹函数。软件角速度与控制器的百分比档位分别记录。`--approach-speed-factor 0.6` 可以降低接近节拍；`--gripper-close-mode legacy` 恢复原袋子闭合流程。这两个选项不改变关节标点。

袋子版继续使用当前观察位、路径1、路径2、40 mm 提升、150 mNm 闭合/提升保持力矩、J5 不超过 +50°的接近范围，以及当前瞬时/连续力矩保护参数；提升后转运保持命令现为250 mNm，见本页开头。流程仍为：抓住、提升、路径1、路径2、释放、返回路径1、回零。既有配置中关闭的抓取前图像复核、提升后图像复核和张爪到位等待保持关闭。

## 袋子适配

2026-10-25 加入同帧 RGB-D 提手关联：以选中袋子在提手检测框外的袋身为深度参照，在有效深度排序中按 30 mm 空隙分层，去掉参照层后方的背景。更靠近相机的提手保留，即使它与袋身因缺失深度而分属不同层。少量缺失深度像素只沿用邻近实测像素的前景/背景标签，不补造深度、不增加提手像素。没有可分离的后方深度层时沿用原掩膜。

深度清理同时作用于选中袋体和提手掩膜，避免后续袋身/提手残留分离时把背景重新加入提手点云。夹持点采样、提手宽度、朝向和碰撞点云都使用清理后的掩膜，预览也显示实际采用的结果。原始 `network/masks.npz` 保留；另存 `network/depth_refined_masks.npz` 与 `network/depth_segmentation.json`。该步骤不重复启动相机或调用 SAM，不新增复核、等待、运动停止条件或力矩参数。

本轮修改前源码备份：`/home/user/Eye_in_hand_backups/before_bag_depth_segmentation_20261025-123914/`。存档验证及掩膜对比位于 `results/bag_depth_segmentation_20261025/`；其中的 `validate_replay.py` 只读取存档并调用几何/GPU 规划，不连接相机或 CAN。

随后加入部分入画支持：`frame_complete` 只记录可见性，不再决定整只袋子是否能参与抓取；提手接触画面边缘也不再淘汰整段提手。沿用原方向估计的 25 像素轮廓半径，只从裁切边界内侧有完整局部轮廓的位置取夹持点，其余可见带材照常参与测量。完整入画的提手沿用原候选采样。独立袋身深度、已标定桌面、原提手测量、IK 和碰撞条件保持原值，不补造画面外轮廓，不新增拍照、观察位调整或等待。

“检测类别不明确”和“检测到多只外卖袋”现在分别报告实际原因，避免统一误报为“袋体及提手需完整入画”。修改同时用于原 `bag_pick.py` 和优化入口。原运行命令不变。修改前备份在 `/home/user/Eye_in_hand_backups/before_bag_partial_view_20261025-124530/`；真实裁切存档回放、完整画面候选一致性和测试结果在 `results/bag_partial_view_20261025/`。

模型输入只包含本轮识别的提手实体点云。原提手接触候选作为明确标注的 `bag_handle_prior` 分支交给同一判别器评分；模型位姿必须把实际检测到的提手放在末端夹持垫内。没有将袋身当瓶子处理，也没有复制瓶子的大力矩参数。

原模型的 0.7 分数门限在存档中筛掉了原先可行的提手姿态。袋子默认 `--graspgenx-threshold 0`，用分数排序，再由提手、夹持垫、开口、关节范围和碰撞规则验收。可以显式指定非零门限，但它尚未针对袋子标定。

几何模式按原接触IK/朝向模板顺序，模型模式按分数顺序，分批进行 GPU IK 和端点碰撞检查，每批立即尝试接近、闭爪和提升路径，有完整可行结果就返回。`--graspgenx-topk` 默认50，继续限制累计进入完整规划的端点候选数量。接近绕行只修复运动路径；抓取位姿仍来自所选候选生成方式。失败会记录原因并停止。

cuRobo 的碰撞球用于提议路径。最终验收使用原机器人 STL、自碰撞排除表、8 mm 提手体素、柔性悬挂袋身包络、相机盒体和有后沿的桌面；GPU 窄相位为 float64。闭爪保留15个开口采样，路径保留最大0.5°的关节采样。`--no-gpu-collision` 可显式改用原 FCL 最终验收，IK 和轨迹仍由 GPU 求解。

快速闭爪保留150 mNm，不通过提高力矩提速。只有最终闭合目标已发出、实际开度进入原夹持范围、连续新鲜反馈稳定后，才允许提升；发送闭合命令本身不算闭合完成。实际闭合速度仍由固件及负载决定。

## 常驻与离线重放

视觉和 GraspGenX 复用已有常驻服务。袋子的 cuRobo 状态使用独立 `bag_curobo` 服务，不覆盖瓶子的规划器。加 `--no-persistent-workers` 可以改用任务独立进程。

需要释放袋子规划器显存时，执行 `.venv/bin/python scripts/stop_persistent_workers.py --name bag_curobo`；不会停止瓶子的 cuRobo 服务。

用已有抓袋存档预热和离线验证：

```bash
cd "/home/user/Eye in hand"
./graspgenx-bag-pick \
  --replay-run results/user_samples/20261023_143017_bag \
  --planning-timeout 120 --approach-speed-factor 1.0 --gripper-close-mode fast
```

此命令读取存档的提手几何与当前手眼标定，不连接相机或 CAN。首次加载/编译不属于已预热时延。`--planning-timeout` 约束可达性、路径与几何验收阶段；模型加载和候选生成另行计时，与瓶子版约定一致。

实时日志位于 `results/user_samples/*_bag_graspgenx/`。离线日志位于 `results/bag_graspgenx_replay/`；其中 `graspgenx/report.json` 记录候选及模型耗时，`curobo/reachability.json`、`candidate_selection.json` 和 `gpu_geometry_report.json` 记录实际后端与筛选，`planning_failure.json` 记录拒绝原因。

## 原版与备份

随时改用原版：

```bash
cd "/home/user/Eye in hand"
.venv/bin/python examples/piper_samples/bag_pick.py \
  --execute --auto-observe --speed 18 --motion smooth --planning-timeout 120
```

修改前快照标签：`bag-before-graspgenx-20261023-180707`。快照包含当时已修改但未提交的受 Git 管理文件，未丢弃或重置工作区。

独立备份：`/home/user/Eye_in_hand_backups/before_bag_graspgenx_20261023-180707/`。包含 `snapshot.bundle`、当前源码 `source.tar.gz`、手眼标定 `calibration.tar.gz`、工作区补丁及 SHA-256 清单；Git bundle 已校验。

如需把原入口和配置精确恢复到修改前，先保存之后的新修改，再执行：

```bash
git restore --source=bag-before-graspgenx-20261023-180707 --worktree -- \
  examples/piper_samples/bag_pick.py examples/piper_samples/bag_config.json
```

恢复旧入口后使用上面的原版命令；新版需要新版 `bag_pick.py` 的运行时适配入口。整套源码也可从备份归档解压到另一个目录查看，不需要覆盖当前项目。

## 已完成验证

- 新后端及相关运动、几何进程、GraspGenX 回归56项通过，包含闭合阻塞/取消/过载时不得提升、150 mNm保持、J5中间路径限制、原入口默认行为等。
- 三个历史场景180个姿态，CPU FCL与CUDA的通过/拒绝一致，其中70个姿态被拒绝。
- `20261023_143017_bag` 的完整新版离线重放成功，模型原始候选适配后4780个，分批检查2400个，取得62个端点可行候选后保留前50个，首轮路径通过；本次已预热规划约4.92秒。这是单场景记录，不代表现场时间保证。
- 对上述最终选中路径用原FCL重新验收全部255个接近/进入/闭爪/提升采样，全部通过。结果在 `results/bag_graspgenx_validation/full_replay_batched/original_fcl_validation.json`。
- 扩展的原袋子/瓶子测试中有5项已有失败，均在修改前快照复现：旧路径2期望值、J5报错文本期望值（3项）及瓶子旧测试桩参数。记录在 `results/bag_graspgenx_validation/baseline_test_failures.txt`，未更改这些用户原有测试。
- 本次未连接相机或CAN，未执行实际机械臂或夹爪运动；尚需现场验证实际夹住提手的效果。
