# 2026-10-28 反馈中止条件审计

后续已按用户要求，将现用流程的其他软件反馈停止条件改为至少连续三次新反馈确认，当前规则及覆盖范围见 [多次确认说明](feedback_confirmation_20261028.md)。以下表格保留批量修改前的审计快照，不能再当作当前仍为单次触发的清单。

本次修改释放后的空爪判断，核查抓瓶、抓袋、GraspGenX/cuRobo 共用执行、回零、续跑、调度器、桌面工具和历史实验入口。没有连接或驱动机械臂，没有改动路径标点、速度、张闭爪命令及其他保护阈值。

后续按用户要求另外删除两项：回零后闭空爪单帧力矩超过 0.35 N·m 的中止，以及观察前默认 0.22 N·m 瞬时门槛和相关低力矩窗口验收。观察前力矩仅作记录，以有效、新鲜、使能且无驱动故障的反馈和稳定开度通过；旧闭合预载参数仅保留调用兼容性。闭空爪保留零位、反馈有效性/使能及开度到位检查。下表已移除这两项力矩保护；原始扫描清单保留最初审计时的快照。

## 本次修改

原来共享空爪检查一次读到力矩绝对值超过 0.22 N·m 就抛出异常，原路返回约每 20 ms 调用一次。当前采用同一个有状态监视器贯穿返回和回零：

| 输入 | 新判定 |
| --- | --- |
| 开度与原目标偏差不超过 10 mm，力矩短暂超过 0.22 N·m | 标记待确认；恢复即清除，不中止运动 |
| 力矩绝对值持续超过 0.22 N·m | 至少 300 ms 且至少三次新反馈后中止；开度、力矩分别记入原因，不据此断言实物仍被夹持 |
| 开度与原目标偏差超过原 10 mm 范围 | 至少 150 ms 且至少三次新反馈后中止；同时发生高力矩也适用此较短确认 |
| 重复时间戳 | 不新增样本，不推进持续时间证据 |
| 证据间隔达到 300 ms | 重新建立持续性证据，旧坏点不能跨暂停累积 |
| 失能、驱动故障、数值无效、反馈过期 | 仍立即中止；用户 STOP 仍由原控制器处理 |

运动循环只更新证据，不等待或修改轨迹时钟。起点和终点若有待确认异常，先在原地复核，恢复后才进入下一段；持续异常在发下一段运动之前中止。正常反馈不增加采样等待，不逐帧写额外正常日志。

实现：[持续反馈监视器](</home/user/Eye in hand/scripts/gripper_release_guard.py>)、[共享空爪入口](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:963>)、[原路返回调用](</home/user/Eye in hand/examples/piper_samples/bag_return_path.py>)。

`empty_gripper_guard.jsonl` 保存异常及恢复过程；`empty_gripper_failure.json` 与 `ERROR.json.release_gripper` 保存触发条件、实际开度、力矩、持续时间、不同时间戳的样本数和近期反馈。源控制器已保证时间戳；未提供时间戳的离线测试替身以主机时钟记录，并明确标注来源。

## 当前主流程里仍存在的单次反馈中止

下列条件只做审计，未统一放宽。表中“单次”指一次业务反馈即触发，并不等同于驱动硬件自身的保护，也不表示该条件必然有问题。

| 流程与位置 | 条件 | 当前调用情况 |
| --- | --- | --- |
| [共享运动状态](</home/user/Eye in hand/scripts/grasp_engine.py:184>)、[瓶子控制器](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:267>) | 保持期间开度偏离参考；共享默认 0.8 mm，瓶子覆盖为 2 mm | 带瓶运动中仍有效；直接抓袋由自己的范围规则替代 |
| [袋子控制器](</home/user/Eye in hand/examples/piper_samples/bag_pick.py:1935>) | 需张开时开度不在当前 83–86 mm；带袋时不在 `closed_feedback_mm-1` 到 `min(86,holding+1)` | 原生及 GraspGenX 抓袋共用；单次异常会中止 |
| [带瓶转运监视器](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:887>) | 开度偏离参考超过 2 mm；力矩超过 0.75 N·m | 单次中止；其中 0.65 N·m 是另一路持续 150 ms 的确认，不属于单次软阈值 |
| [转运前沿用保持](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:741>) | 转运前一帧力矩超过 0.65 N·m | 当前力矩阈值抓瓶流程可进入；尚未开始转运就拒绝 |
| [保持准备](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:773>) | 初始开度差大于 0.8 mm、初始力矩大于 0.65 N·m；准备中开度变化大于 0.5 mm、关节离开原停位 | 历史夹持记录或显式恢复保持流程；正常阈值抓瓶通常跳过此准备 |
| [回零后闭空爪](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:609>) | 闭合中关节离开零位超过 0.3°；反馈失效/失能 | 抓瓶、抓袋共用；力矩数值大小不再触发停止 |
| [观察前夹爪核验](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:907>) | 反馈失效、过期、失能、驱动故障或开度越界 | 力矩数值大小不再触发停止；仍要求形成开度停稳窗口 |
| [共享张爪](</home/user/Eye in hand/examples/piper_samples/common.py:353>) | 启用力矩检测时，一帧超过起始上限；开度增加后使用 0.22 N·m | 当前常用瓶子及袋子准备/释放显式传 `initial_effort_limit_nm=None`，这一力矩中止已关闭；其他实验调用可能仍开启 |
| [抓瓶闭合](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2361>)、[续抬升保持](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2476>) | 一帧力矩超过 0.75 N·m；续抬升时开度离开已验证瓶身范围 | 瞬时上限仍保留。另有一帧超过 0.5 N·m即确认抓取成功，这是单次成功判据，非停止保护，本次未改 |
| [袋子直接闭合](</home/user/Eye in hand/examples/piper_samples/bag_pick.py:1980>)、[GPU 抓袋快速闭合](</home/user/Eye in hand/examples/piper_samples/bag_graspgenx_pick.py:157>) | 一帧力矩超过当前 0.35 N·m；闭合时关节偏移超过 0.4° | 当前直接模式有效。0.265 N·m软阈值另需三次不同反馈且至少 40 ms，不是单次停止 |
| [袋子渐进闭合](</home/user/Eye in hand/examples/piper_samples/bag_pick.py:2092>) | 单帧超过 `force_limit_nm`，或保持时超过同一上限；闭爪时关节偏移大于 0.4° | 当前 `close_mode=direct` 不走这一路；切回渐进模式才启用 |
| [瓶子到位几何检查](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:2029>) | 当前反馈姿态推算桌面净空低于运行下限（默认 15 mm），或网格碰撞 | 当前 `endpoint_only` 只在到位后检查；旧 `continuous` 模式才在途中检查。它是几何模型判定，不是力矩判据 |
| [路径偏移恢复](</home/user/Eye in hand/examples/piper_samples/bottle_controller.py:79>) | 一次偏离超过 2°直接停止；较小偏离进入恢复，3 秒不恢复才停止 | 仅安装 `PathRecoveryGuard` 的模式/调用生效；当前瓶子固定时间接近不启用途中路径恢复 |
| [通用回零](</home/user/Eye in hand/examples/piper_samples/go_zero.py:426>) | 一次夹爪反馈失能、无效或超出 -5–86 mm；越界退出继续向外运动 | 通用回零有效；开度到位仍有多样本稳定确认和 25 秒超时，无单次低力矩中止 |
| [底层状态](</home/user/Eye in hand/src/eye_in_hand_toolkit/jog_control.py:49>)、[夹爪读取](</home/user/Eye in hand/scripts/grasp_engine.py:168>)、[相机健康](</home/user/Eye in hand/scripts/grasp_camera.py:255>) | CAN/夹爪反馈年龄超过 300 ms、驱动报码、未使能、硬关节边界；相机年龄超过 800 ms | 对故障状态/期限已超限立即拒绝；启动/计算后取新 CAN 有专门重试，与运动中故障处理不同 |

路径1/路径2、预抓取等终点还有基于一次最新姿态的目标误差核对；底层到位过程本身先收集停稳反馈。因此不能把这些终点误差核对直接当作“未经停稳就拿单帧决定到位”。当前路径1已按用户设置取消精确角度核对。

## 历史实验和显式续跑入口

这些入口仍保留自己的单次条件，常用抓瓶/抓袋启动不会自动调用全部入口。

| 位置 | 单次条件或行为 |
| --- | --- |
| [旧 gbag 控制器](</home/user/Eye in hand/examples/piper_samples/gbag.py>) | 与袋子主控制器类似的开度范围和渐进闭爪力矩条件；旧直接闭合也有持续样本与瞬时上限两路 |
| [续夹](</home/user/Eye in hand/examples/piper_samples/gbag3_regrip.py:28>) | 力矩超过 `min(0.22,force_limit_nm)`、关节偏离 0.4°、开度反向增长 0.8 mm |
| [试提](</home/user/Eye in hand/examples/piper_samples/gbag3_trial_lift.py:48>) | 开度离开限定范围，或单帧力矩不在 0.045–0.22 N·m |
| [续接放置](</home/user/Eye in hand/examples/piper_samples/gbag3_resume_place.py:32>) | 开度越界或单帧力矩超过默认 0.35 N·m；另有窗口验收 |
| [续接近](</home/user/Eye in hand/examples/piper_samples/bottle_pick.py:1852>)、[失败闭爪复位](</home/user/Eye in hand/examples/piper_samples/bottle_resume_release.py:1282>) | 进入动作前的一帧负载超过 0.22 N·m，或开度/姿态不符旧记录；尚未开始运动就拒绝 |
| [开爪单步工具](</home/user/Eye in hand/scripts/gripper_open_step.py:74>)、[旧观察准备](</home/user/Eye in hand/scripts/grasp_prepare.py:151>)、[纸罐闭爪](</home/user/Eye in hand/scripts/paper_can_close.py:33>) | 夹爪专用动作期间关节变化即中止；旧准备/纸罐门限约 0.25°。这与已删除的共享 `open_empty` 关节变化保护是不同入口 |
| [旧本地伺服](</home/user/Eye in hand/scripts/local_can_servo.py>)、[factory8 接近](</home/user/Eye in hand/scripts/execute_factory8_approach.py>)、[纸罐试提](</home/user/Eye in hand/scripts/paper_can_lift_test.py>) | 单帧张爪范围 84–86 mm、保持开度变化 0.8 mm、跟随误差约 0.9°等各自实验门限 |
| [单关节探测](</home/user/Eye in hand/scripts/joint_response_probe.py>)、[观察小步](</home/user/Eye in hand/scripts/observation_tilt.py>)、[板面运动实验](</home/user/Eye in hand/scripts/board_motion_check.py>) | 单帧反馈离开已限制路径/保持轴、或一次姿态模型碰撞；仅相应专用实验启用 |
| [调度器放置入口](</home/user/Eye in hand/scheduler_runner_as2w_20261019/placement_only.py:183>) | 规划后当前位置相对规划起点变化超过 0.2°，拒绝发送旧路径；当前没有另加低力矩单次保护 |

调度器目录还保留带日期的历史部署副本。这些副本含相同条件，但修改副本不会改变当前入口；静态清单保留其路径以便核对，未把它们当作新的独立保护数量。

## 不应混同为机械臂单次停止的检查

- 抓瓶观察已要求两组合格观测，每组内部五帧；几何共识、点云质量、IK 和候选碰撞属于感知/规划验收，不能按单个原始传感器坏点计数。
- 袋子轨迹跟随先要求超过偏差持续 80 ms 才暂停时钟，恢复后继续；最终执行超时才中止，见 [轨迹执行](</home/user/Eye in hand/examples/piper_samples/gbag_motion.py>)。
- [ACT 数据采集](</home/user/Eye in hand/src/eye_in_hand_toolkit/act_dataset.py:184>) 遇到单次同步、开度、图像质量异常会结束记录并排除训练数据，后台异常被记录器捕获，不直接向机械臂发送停止指令。
- 标点、量程、关节命令范围、标定指纹和历史记录防重放是输入/证据检查，不是“实测一帧有噪声就判负载”的条件。

## 静态清单与证据限制

[机器可读分支清单](</home/user/Eye in hand/docs/feedback_guard_inventory_20261028.json>) 扫描 `scripts`、`examples/piper_samples`、`src`、`ui`、`tools`、调度器源码与历史副本，排除依赖环境、测试和运行结果。AST 匹配的是条件/消息涉及反馈的异常分支，包含前置验收和规划拒绝；清单中的分支数量不等于单帧停止保护数量。上文对当前调用路径和计时窗口作了人工核对。

13:09 原失败记录没有保存触发那一帧的力矩，无法确认它一定由力矩尖峰引起。本次用该运行保存的返回关节轨迹，加上人为注入的短暂力矩尖峰做执行模拟，验证返回可以完成；持续异常、起点未张开和失能另用离线反馈验证。此结果不冒充原始力矩回放或实机验收。

本次优先处理释放后低负载判断，随后按用户要求删除闭空爪 0.35 N·m 和观察前负载门槛。其余可继续评估的噪声敏感项主要是保持开度单帧偏差和转运前 0.65 N·m 单帧负载；本次未修改这些条件。

验证：440 项相关回归通过。另一个既有测试 `test_observation_route_and_copied_placement` 仍期望旧释放位 `[103.591,112.712,-133.355,-5.707,31.718,0]`，与当前配置 `[88.449,116.163,-132.634,-0.592,19.054,18.258]` 不符，首次运行单独失败后在最终回归中排除；本次没有修改该测试或标点配置。

后续删除两项力矩保护的验证：267 项相关离线回归通过，仍排除上述旧标点配置测试。覆盖观察前持续/重复力矩升高和旧预载参数调用、回零后闭空爪 ±0.36 N·m 反馈，以及反馈失效、停稳、用户停止和共享释放监视器；未连接或驱动实机。
