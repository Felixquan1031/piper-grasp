# 结果索引

这里存放脱敏后的样例数据，用于复现与核验。实机数据均为成功样本或明确标注的部分验证，**不能当作现场成功率**；结论与边界见 [docs/STATUS.md](../docs/STATUS.md)。

## 标定

- [eye_in_hand.yaml](eye_in_hand.yaml)：当前工作流使用的 Eye-in-Hand 外参。
- [validate_factory8_20260911.yaml](validate_factory8_20260911.yaml)：8 张独立图像验证，标定板在基座系下的平移 RMS 0.834 mm、旋转 RMS 0.156°。反映标定一致性，不能当作末端绝对抓取精度。

## 离线回放

- 抓袋同一批 30 组数据回放两轮，均为 30/30：
  - [第一批](bag_smooth_full_offline/20261206_175516/summary.json)
  - [第二批](bag_smooth_full_offline/20261206_183102/summary.json)
- [抓瓶离线回放](bottle_offline_replay_30_20261205_205207/summary.json)：计分 30/30，另有 12 条未计分。

离线回放只验证软件流程和轨迹逻辑，无法验证真实滑落、传感器波动和现场干扰。

## 实机样本

- [user_samples/](user_samples/)：2026-10-28 至 2026-12-13 的实机运行结果，包含 `result.json`、`home_result.json` 等。
- 2026-12-06 抓袋：[18:34](user_samples/20261206_183430_bag_graspgenx/result.json)、[18:39](user_samples/20261206_183916_bag_graspgenx/result.json)。
- 2026-12-06 抓瓶：[18:35](user_samples/20261206_183536_bottle/result.json)、[18:38](user_samples/20261206_183815_bottle/result.json)。
- 2026-12-13 高桌单瓶：[现场复核](user_samples/20261213_200525_bottle/抓瓶复核.md)；截图：[目标观察](user_samples/20261213_195511_bottle/observed.png)、[持瓶视角](user_samples/20261213_200525_bottle/held_at_view_1.png)。该轮抬升后因 CAN 反馈过期停机，人工复核续接并持瓶返回 1 号位，未释放、未回零。

## Go2 / GPU 规划记录

[go2_gpu_link/](go2_gpu_link/) 包含 Jetson 侧采集点云、二级观察和融合点云，以及工作站侧的 GPU 规划审计 JSON。该目录主要用于规划阶段复核，不包含完整实机执行结果。
