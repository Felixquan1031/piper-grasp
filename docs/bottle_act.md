# 水瓶 ACT：先采接近段，再训练

本版实现采集、筛选、整理和训练入口。没有已训练的本机模型，`bottle_pick.py` 当前仍由原有识别、几何规划及运动控制执行。采集模式会完整抓放一轮，但只记录**张爪完成 → 准备/接近 → 夹持位停稳**。闭爪、40 mm 提起、路径一、路径二释放、返回路径一、回零继续使用现有流程。

当前预抓取位到夹持位采用一次终点命令，不再生成 `grasp_step_*` 或肘部先行中间点，也不对这一段下发连续插补目标。腕部调整及到预抓取位的准备步骤仍保留。采集会记录这一整段真实运动，遇到实测碰撞、夹持反馈异常或未到位时仍停止后续动作。

## 0. 新增：AS2W 双相机全流程原始采集

如果需要同时记录**头部 RealSense + 腕部 Orbbec**，从抓瓶前一直录到放置、释放、原路返回及回零，使用独立入口：

```bash
cd "/home/user/Eye in hand" &&
scheduler_runner_as2w_20261019/.venv/bin/python \
  scheduler_runner_as2w_20261019/handoff_waiting_bottle.py
```

此命令会实际运动，需要先在 `./realsense-view` 开启两台相机，并确保机械狗定位及放置区域安全。相机/CAN 采集预检通过后才提交抓瓶任务；狗位姿用于原 AS2W 放置交接，抓瓶动作仍由现有流程执行。释放后沿**本次路径1→释放点的实测关节反馈折线反向返回路径1**，再执行原回零；轨迹不完整时不释放，返程失败时不跳转回零。

双 RGB 和被动 CAN 以目标 10 Hz 软件时间戳配对，原深度不记录。仅在本单最终抓瓶、反向返程、回零及新鲜实测零位全部确认后结束采集。数据位于 `results/dual_camera_episodes/<time>_bottle_<id>/`，含 `images/head/`、`images/wrist/`、`samples.jsonl`、`can_frames.jsonl`、任务阶段及质量元数据。末尾加 `--record-check` 可只读录制约两秒自检，不启动机械臂，也不读取狗位姿。

这批数据是全流程原始演示，`training_ready=false`，并非下面单腕部接近段数据集；**现有 `bottle_act_prepare.py` 不能直接转换它**。用于双相机 ACT 前仍需人工筛选落筐是否成功、截取训练区间、统一采样及构建动作标签。异常或 `Ctrl+C` 只保存不完整采集，不会取消已开始的机械臂任务；首次试运行仍需现场观察并准备急停。

三轮双相机记录的只读数据整理、小型 ACT 训练及离线视频对比另见 [双相机 ACT 三轮试跑](dual_camera_act_trial.md)。该入口只验证路径1到释放、退出的学习链路，不接管机械臂，也不将原采集改成已人工验收的成功示范。

## 1. 采集

在项目目录执行，每运行一次采集一轮：

```bash
cd "/home/user/Eye in hand"
./pick-and-place table basket bottle --execute --record-act-approach
```

这条命令会实际运动，与原有完整抓瓶命令相同。建议先做少量试采，检查数据，再逐渐改变瓶子位置、距离和可见姿态；起步可试采 30–50 轮，但这个数量不保证模型已经能稳定泛化。放回瓶子后重新执行命令。

日志目录 `results/user_samples/<时间>_bottle/act_approach/` 内包含：

- `episode.json`：标定指纹、任务配置、帧率、完成状态及原流程验收证据。
- `samples.jsonl`：实测六轴位置、开口反馈、各传感器时间戳。
- `images/`：20 Hz 采样的腕部相机图像，保持比例缩小为 512×320 JPEG。

相机使用当前程序的同一采集源，CAN 使用反馈读取接口。后台记录不会新增关节目标。原流程通过力矩夹持判定并完成抓取、转运、释放、回零后，这轮才标为 `verified`。该标记代表原控制流程通过，并非人工或独立视觉确认瓶子始终抓牢。实际失败但程序未识别的记录应手工从本次整理目录移出。

传感器反馈允许延迟最多 150 ms；重复图像不重复计数。连续丢帧超过 160 ms、夹爪开口偏移超过 2 mm、数据写入失败或有效帧不足一秒时，本轮不进入训练集。原流程停止、碰撞保护或抓取失败时，记录保留为 `rejected`。采集器在闭爪前停止，并在 CAN 断开前清理。

先用现有硬件环境检查，无需安装训练依赖：

```bash
.venv/bin/python scripts/bottle_act_prepare.py --report-only
```

## 2. 状态和动作含义

输入是腕部 RGB 图像和七维状态：六个关节位置（**弧度**），以及 SDK 夹爪开口反馈（**毫米**，不是两指真实物理间距）。动作是六维关节位置，单位同样是弧度，不包含闭爪命令。

整理器按传感器时间戳对齐，以 20 Hz 重采样。状态中的关节位置取当前时刻实测反馈，动作取 **50 ms 后的实测关节位置**；图像取最近的实际帧。末尾没有下一时刻反馈的样本丢弃，不把远处终点直接当成每一帧动作。这里采集的是现有控制器的执行轨迹，用于模仿已有接近行为；模型质量仍受原规划、采样同步误差和场景覆盖影响。

## 3. 独立训练环境和整理

训练工具使用固定的 [LeRobot 0.4.4](https://github.com/huggingface/lerobot/tree/v0.4.4) 数据集和 ACT 接口。训练依赖单独安装，采集继续使用原 `.venv`。

```bash
python3 -m venv --without-pip .venv-act
.venv/bin/python -m pip --python .venv-act install pip
.venv-act/bin/python -m pip install -r requirements-act.txt
.venv-act/bin/python scripts/bottle_act_prepare.py --output data/bottle_act/dataset_v1
```

依赖中的 TorchCodec 需要系统 FFmpeg 动态库（支持 FFmpeg 4–7），参见 [TorchCodec 安装说明](https://github.com/pytorch/torchcodec/tree/v0.3.0#installing-torchcodec)。本数据集用图片存储，不做视频编码。首次训练可能下载 ResNet 图像骨干权重；本脚本不上传采集数据或模型。

整理命令只读取有效的 `verified` 记录，检查时间戳、图像和单位；标定或帧率不同的记录不能混合。使用 `--runs <目录>` 可只整理指定批次。目标目录必须不存在；后续批次请换 `dataset_v2` 等新目录。源记录保持不变。

## 4. 训练

```bash
.venv-act/bin/python scripts/bottle_act_train.py \
  --dataset data/bottle_act/dataset_v1 \
  --output-dir results/bottle_act/train_v1
```

默认 ACT 动作块长度 50（20 Hz 下为 2.5 秒），批量 8，训练 100000 步，使用 CUDA。按完整轮次随机预留 20% 记录，不把同一轮的相邻帧分到两组。分组记录保存在 `train_v1_split.json`；预留轮次不参与训练步。本入口尚不执行验证集误差评估或实机模型执行。至少两轮才能分组；只有两轮是接口最低要求，并不足以说明模型效果。

只查看训练命令和分组，不加载模型或开始训练：

```bash
.venv/bin/python scripts/bottle_act_train.py \
  --dataset data/bottle_act/dataset_v1 \
  --output-dir results/bottle_act/train_v1 \
  --print-command
```

训练完成的模型位于 `results/bottle_act/train_v1/checkpoints/last/pretrained_model/`，包含模型、归一化处理器及本项目的单位/标定约定。训练完成不会自动接管机械臂。下一阶段应先检查预留轨迹和模型输出，再接入受限的接近段执行；夹持判定、提起和固定标点流程继续由现有控制器承担。
