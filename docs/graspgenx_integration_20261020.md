# GraspGenX 可选接入与版本回溯

> 本文记录首次 CPU 接入（提交 `5326106`）。当前启动命令已增加候选收敛与 GPU 规划，详见 [GPU 接入说明](graspgenx_curobo_20261020.md)。下文关于全量候选和 CPU 规划的描述对应历史版本。

本次只增加预训练 [NVlabs/GraspGenX](https://github.com/NVlabs/GraspGenX) 的候选生成和评分入口。普通抓瓶命令仍默认使用原来的候选生成方式。GraspGenX 的结果通过已有的 `candidate_provider` 接口交给原规划器，后面的逆运动学、路径规划、运动、闭爪、提起、转运、释放和回零沿用当前版本。

没有修改 `examples/piper_samples/config.json`、`bottle_controller.py`、`grasp_engine.py`、手眼标定、运动检查策略、速度、净空或夹持参数，也没有新增运动保护。`bottle_pick.py` 的修改仅位于命令行入口：增加选项、调用推理并传入候选、记录推理报告。

## 试跑

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --execute --auto-observe --planning-timeout 120
```

沿用当前配置中的观测位、18% 默认速度、夹持参数和篮内放置/回零流程。`--planning-timeout` 是原有的规划预算选项；GraspGenX 模型加载与推理单独计时。

只识别、推理和规划，不执行运动或夹爪命令：

```bash
cd "/home/user/Eye in hand"
./graspgenx-pick --planning-timeout 120
```

默认使用上游 `graspmoe`：扩散候选与 OBB 候选均由 GraspGenX 判别器评分。OBB 使用上游演示脚本的 `dense-topandside` 模式，覆盖顶部和四个侧面；深度偏移沿用上游规划函数默认值。只使用扩散模型的命令是：

```bash
./graspgenx-pick --execute --auto-observe --planning-timeout 120 \
  --graspgenx-planner diffusion --graspgenx-num-grasps 2000
```

可用 `--graspgenx-lab /path/to/lab` 指定现有模型安装。默认复用 `/home/user/piper-graspgenx-lab` 下的独立 `.venv`、源码、生成器/判别器权重和 `piper_hand` 夹爪描述；本次没有安装、升级依赖或修改该安装。

本次没有添加人工瓶身候选到模型输出中，也不会在推理失败后自动切换为原生候选。日志中的 `proposal.generator`、`proposal.branch` 和 `proposal.score` 可区分来源。候选的后续高度、视野排序和可达性处理仍按原规划器执行。

## 坐标适配

输入使用本次瓶子分割掩膜内的有效深度点，经现有手眼标定转换为基座坐标。上游 `piper_hand` 的闭合方向为 X，当前 PiPER 法兰的闭合方向为 Y；转换保留抓取位姿，补偿现有 2.7 mm 夹指安装偏移。上游夹指原点的 65 mm + 70.8 mm 与本地的 135.8 mm 一致，不额外增加 Z 偏移，也不把模型位姿强制改成原生瓶身中心。对称夹爪展开两个等价的绕接近轴姿态。

没有新加置信度门限。输出先按模型分数排序，再交给原有规划器。

## 回溯当前稳定版本

- 基线：本地快照
- 基线标签：`bottle-robust-before-graspgenx-20261020-110422`
- 基线分支：`main`，本次未向它提交变更。
- 试验分支：`codex/graspgenx-20261020-110422`

回到固定的基线标签：

```bash
cd "/home/user/Eye in hand"
git switch --detach bottle-robust-before-graspgenx-20261020-110422
```

回到 GraspGenX 试验版本：

```bash
git switch codex/graspgenx-20261020-110422
```

切换会保留各分支的提交。如果后续产生未提交修改，先提交到对应分支再切换；不要使用 `reset --hard` 或 `clean` 清理。未跟踪的原有 `dist/` 没有纳入本次提交，也没有修改。

独立备份位于 `/home/user/Eye_in_hand_backups/before_graspgenx_20261020-110422/`：

- `baseline.bundle`：已通过 `git bundle verify`，含基线与完整 Git 历史。
- `source.tar.gz`：基线全部受版本管理的源码及配置。
- `calibration.tar.gz`：未受版本管理的 `results/eye_in_hand.yaml`。
- `manifest.json`：基线标识与上述文件的 SHA-256。

如需在另一目录重建基线源码，可以执行：

```bash
git clone --branch main \
  /home/user/Eye_in_hand_backups/before_graspgenx_20261020-110422/baseline.bundle \
  /home/user/Eye_in_hand_backups/restored_baseline
tar -xzf /home/user/Eye_in_hand_backups/before_graspgenx_20261020-110422/calibration.tar.gz \
  -C /home/user/Eye_in_hand_backups/restored_baseline
```

该恢复命令用于重建源码和标定；运行仍需原有 Python 环境、模型和机器人描述资产。本次没有改动这些外部依赖。

## 验证结果

- 新增 8 项测试通过：坐标转换与夹指位置一致性、对称姿态、分数保留、两种上游规划器分发、默认原生入口及 GraspGenX 入口。
- 接入相关的规划、ACT 采集和现有运动策略回归测试共 62 项通过。
- 原有测试套件：1335 通过，2 跳过，1 失败。失败为 `test_sample_actuation.py::test_approach_uses_single_solved_pose_without_recapture[grasp]` 的旧测试桩没有接受 `retry_stopped_short` 参数；已在独立解包的修改前基线上复现相同失败。本次没有改动该执行函数或旧测试。
- RTX 4090 实际加载权重、推理成功。以 `results/user_samples/20261020_101401_bottle` 保存帧重放，默认 GraspMoE 得到 200 个扩散候选和 2808 个 OBB 候选，纯扩散模式验证了 2000 个候选。
- 上述存档场景没有找到通过原有规划器的可执行姿态，拒绝原因包含 IK 不可达、相机/夹指碰撞和浅抓。未调整原有条件，也没有实际驱动机械臂，不能据此声称实机抓取成功。

离线重放命令，不连接相机或 CAN：

```bash
cd "/home/user/Eye in hand"
.venv/bin/python scripts/graspgenx_bridge.py \
  --replay-run results/user_samples/20261020_101401_bottle
```

实时任务的模型日志位于本次 `results/user_samples/..._bottle/graspgenx/`；离线结果位于 `results/graspgenx_replay/`。其中 `object_cloud.npz` 保存模型输入，`predictions.npz` 保存原始输出与分数，`inference.log` 和 `report.json` 保存推理过程。规划失败的细节沿用 `planning_failure.json`。
