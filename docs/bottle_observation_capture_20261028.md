# 水瓶观察位取消停稳检查

水瓶观察位仍等待新鲜六轴反馈与目标角度的最大误差小于 0.3°，但取消十次反馈、至少 0.4 秒的停稳窗口。观察运动只下发一次目标，不再依赖“停稳但未到位”来重发命令。日志由“关节已到位并停稳”改为“关节已到位”。固定观察位和自动补充视角使用此规则；函数退出后恢复普通运动的停稳验收，因此抓取、转运、放置和回零的到位行为不变。

水瓶采图默认直接取得五张不同时间、采样开始后更新的 RGB-D 帧，不再等待 0.75 秒静止窗口，不做关节波动或图像光流判断。日志改为“RGB-D 采图完成”，并记录 `stability_checked: false`。保留五帧深度中位数、至少四帧深度支持计算；不把缺失深度填成有效点。返回关节角使用最后一帧采样时读取的反馈，不再使用静止窗口关节中位数。`bottle_capture_quality.json` 额外记录 `raw_frame_count: 5` 和 `capture_policy: depth_only`，其中 `single_frame` 指一组供识别使用的测量。

当前 `config.json` 的 `bottle_capture.stability_gate_enabled` 已为 `false`，本次未改配置。默认值也调整为 `false`。显式设置为 `true` 可以恢复水瓶采图静止检查和两组稳定共识采样；观察位的运动到位规则仍为角度确认。

取消停稳检查会缩短采样前等待，但不消除机械余振。如果实际到位后相机仍在抖动，测量仍可能受影响。驱动故障、停止请求、CAN 与相机数据新鲜度、后续瓶体几何和规划检查沿用现有流程。本次只运行离线模拟，未连接或驱动机械臂。

## 验证

- 第一组：237 项通过，覆盖新增观察位/采图行为、原采图可选共识、启动流程、共享控制器、抓瓶反馈与重试观察。
- 补充回归：339 项通过，6 项失败。6 项均在单独 Python 进程中加载修改前的 `common.py`、`bottle_controller.py` 和 `bottle_pick.py` 后复现，属于本次修改前已有的测试问题。
- 新增模拟验证包括：不用停稳窗口即可确认观察目标；未到位、重复时间戳、驱动故障和停止请求不能继续；五张深度图仍提供一致性支持；同一相机帧不能重复算作五帧；显式开启静止检查仍使用原采图流程。
- 修改过的 Python 文件语法解析通过，无新增行尾空白。

既有失败项目：

1. `test_bottle_reset_before_pick.py::test_failed_reset_opens_before_motion_and_claims_source_only_once`：模拟回零入口返回 1，原测试期待返回 0。
2. `test_bottle_single_endpoint.py::test_fixed_points_send_image_1_image_2_release_image_1_zero_once` 的四个参数组合：原断言期待四段速度均为 18，当前配置的回程为 36。
3. `test_bottle_endpoint_motion.py::test_runtime_clearance_tolerance_only_stops_clear_deviation[0.0234-True]`：旧测试期待单次异常姿态立即停止，与当前连续反馈确认不一致。

修改前文件备份：`/tmp/remove_bottle_observation_stability_20261028__8l757wp/`。未提交 Git，未修改路径点或速度配置。
