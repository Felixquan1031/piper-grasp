# 双相机 ACT：三轮只读离线试跑

本入口只读取已有 RGB、六轴与夹爪反馈，不导入机械臂或相机控制接口。模型没有实机执行适配器，不能直接用于抓放。原始采集文件及其中的 `training_ready=false` 保持不变。

## 范围与数据

固定使用三轮已完整回零、确认原路返回、源反馈 J5 未超过 +50° 的记录：

| 原始采集 | 用途 |
| --- | --- |
| `20261026_201533_bag_7cbed3d2` | 训练：袋子 |
| `20261026_201646_bag_195aff33` | 整轮留出验证：袋子 |
| `20261026_204239_bottle_5e5bba2c` | 训练：瓶子 |

只截取 **路径1→释放点→张爪→沿本次轨迹反向回路径1**，在开始回零的命令前结束。不学习已经工作的抓取部分，不包含回零及空夹爪关闭。按事件日志与本单放置目标匹配边界，不按视频帧数猜测阶段。总计553帧，训练381帧、验证172帧，10 Hz。

两幅 RGB 保持长宽比，补黑边到192×128；模型状态包含六轴弧度、SDK夹爪毫米及袋子/瓶子两维 one-hot。动作标签是100 ms后的**实测**六轴与夹爪反馈，不是低层 SDK 目标，不含夹持力矩控制。SDK夹爪负向零偏保留，不截到零，不解释为两指物理间距。

输入不含时间、轮次编号、未来状态或未来动作。当前状态与双图像都只选时间戳不晚于当前时刻的最近真实观测，不用最近邻误取后帧，也不对当前状态用未来反馈插值；只有未来动作标签按反馈时间戳插值。允许观测最多滞后350 ms并保存各源实际时间戳，不生成中间图像。动作块不会跨轮次或越过回零边界，末尾使用填充掩码。归一化只来自训练轮次。源图像、任务结果与原路返回证据均保留来源和摘要。

## 环境与复现

硬件运行环境 `.venv` 不安装训练依赖；使用独立 `.venv-act`：

```bash
cd "/home/user/Eye in hand"
python3 -m venv --without-pip .venv-act
.venv/bin/python -m pip --python .venv-act install -r requirements-act-trial.txt
```

准备本地数据数组，输出目录必须不存在：

```bash
.venv/bin/python scripts/dual_camera_act_trial.py prepare \
  --output data/dual_camera_act/trial_20261027_v2
```

这是带来源、切分与单位约定的本地 NPZ 试验格式，**不是**旧版单腕部 `bottle_act_prepare.py` 的格式，也不是已导出的标准 LeRobotDataset。试跑直接调用 LeRobot 0.4.4 的 `ACTPolicy`，不是另写的 MLP 或轨迹查表。

```bash
HF_HUB_OFFLINE=1 WANDB_MODE=disabled \
.venv-act/bin/python scripts/dual_camera_act_trial.py train \
  --dataset data/dual_camera_act/trial_20261027_v2 \
  --output results/dual_camera_act/trial_20261027_v3 \
  --steps 1500 --batch-size 16 --chunk-size 10 \
  --device cuda --gpu-memory-mib 1024
```

首次运行需要已经缓存 torchvision 的 ImageNet ResNet18 权重；没有缓存时应先正常下载权重，再启用离线环境变量。只下载模型依赖，不上传源采集或模型。输出目录不可覆盖；复跑换成 `v2` 等新目录。显存不足时明确报错，不停止其他进程；可选择 `--device cpu`。

## 模型与显存

使用冻结的 ImageNet ResNet18 和小型 ACT：128维 Transformer、2层编码器、1层解码器、16维 VAE 潜变量；动作块10步（1秒），AdamW学习率0.0002，训练1500步。两台相机共用视觉骨干。

为避免抢占其他任务，只缓存冻结骨干的真实二维特征图；ACT的视觉投影、位置编码、Transformer、VAE与动作头正常训练。缓存阶段使用与推理相同的 ImageNet RGB归一化。结束时将缓存前向与恢复后的真实双图像前向比较，差异超过容差则拒绝报告成功。保存的 checkpoint 仍保留真实 ResNet 权重与标准 ACT 配置；额外状态归一化参数保存在旁边的 `normalization.json`，不是可直接执行的机器人策略包。

CUDA关闭TF32，以降低不同批量卷积引入的近似精度差异；一致性结果保存在 `cache_validation.json`。失败试跑保留日志但不会冒充通过的 checkpoint。

## 看结果

训练目录内：

- `index.html`：中文结果页，整轮留出验证优先显示，包含视频、七维曲线、指标和限制。
- `validation_01.mp4`：留出袋子轮次；头部/腕部真实录像与逐帧 ACT预测数字叠加。
- `train_00.mp4`、`train_02.mp4`：训练轮次重建，不是独立测试。
- `training.png`、`curves_*.png`：训练过程、真实下一时刻反馈与原始预测对比。
- `summary.json`、`training.jsonl`：误差、保持当前关节的基线、J5超限比例及来源。
- `pretrained_model/`、`normalization.json`：离线模型和训练集归一化约定；没有执行入口。

指标包括100 ms下一步和1秒动作块的关节MAE、夹爪SDK毫米误差，以及两个时间尺度上保持当前关节的基线。推理固定零潜变量，不向VAE提供未来真实动作；每帧使用录像中的真实观测与真实关节，因此属于 **teacher-forced离线评估**，不是预测状态滚动的闭环仿真，更不是实机测试。原始预测不截断J5，超限如实统计；夹爪预测超出源格式允许的 [-5,100] SDK mm 也如实记录，不用裁剪掩盖问题。这个范围只是本采集格式的校验范围，不是物理夹爪的安全行程定义。

仅一组瓶子，没有瓶子的独立验证；三组也未人工核验物品最终落筐。验证集不参与梯度更新，最终 checkpoint 固定取最后训练步，不按验证最佳挑选。没有视觉消融实验，不能据此确认模型确实依赖头部图像，或已具备新筐位泛化能力。下一阶段应补充独立任务与筐位数据，再做视觉消融、留出评估及独立安全执行适配。
