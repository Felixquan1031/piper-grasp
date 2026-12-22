# 外卖袋完整抓取工具包

此工具把已完成实机验证的 `gbag3` 流程固定为一个可回溯的完整循环：

1. 回归六轴零位，闭合空夹爪；
2. 旋转到后方篮子观察位；
3. 识别唯一外卖袋及提手，规划并夹取提手；
4. 闭爪后按已检查路径直接垂直抬升到 35 mm；
5. 经完整碰撞检查的动态避让路径转向桌面；
6. 在 bag2 原桌面取袋区域下降并张爪释放；
7. 只有释放流程成功后，才再次回归六轴零位并闭合夹爪。

抓取阶段默认只使用第一视角，不再移动到第二观察位、不再重复运行 DINO/SAM。双视角代码保留为可选调试能力，但当前 `gbag3_config.json` 中的 `adaptive_second_view` 为 `false`。

当前现场监督模式也将 `visual_lift_verification` 设为 `false`：直接闭爪后不再运行抬升前/后 DINO、SAM 和袋身特征匹配，而是沿完整检查过的路径一次抬升到 35 mm。代码仍要求末端实际位移到位，并持续检查夹爪使能/力矩硬保护、CAN 反馈、关节、机械臂、袋身包络和桌面碰撞。该模式不能自动区分“夹到提手”与“空夹”，依赖现场确认。
开放式抬升的结果只记录 `open_loop_lift_completed` 和末端位移，不再写入旧视觉复核的失败文本或 `actual_bag_pickup_verified` 字段。桌面放回阶段不再二次覆盖速度，而是保持进入该阶段时的原速度。

两次观测分别保存在 `observed.*` 与 `observed_view2.*`，融合证据位于 `multiview_evidence.json`，观察位选择过程位于 `adaptive_second_view_plan.json`。第二视角不会复用第一张图的像素或掩膜。

工具复用项目中的 `gbag3.py`、`gbag.py`、`gbag_table_return.py` 和 `go_zero.py`，不复制视觉或运动算法。后续提升识别命中率、路径规划速度时只需修改原任务代码，工具链会自动使用新版本。

## 使用方法

先做不连接相机和 CAN、不会运动的离线检查：

```bash
cd "/home/user/Eye in hand"
./gbag3-cycle --check
```

现场确认机械臂工作区、桌面放置区和篮子周围没有临时障碍，关闭其他上位机与相机程序，然后执行：

```bash
cd "/home/user/Eye in hand"
./gbag3-cycle --execute
```

### 提手接触试验模式

在机械臂已回零、空夹爪且准备开始新一轮时，可显式启用：

```bash
./gbag3-cycle --execute --experimental-handle-base-contact --no-planning-timeout
```

`--experimental-handle-base-contact` 允许柔性提手贴靠两根末端夹指，在进入夹持区和夹持后贴靠夹爪基座，以及夹持后贴靠腕部相机外壳；不取消袋身、其他连杆及桌面碰撞检查。筐子尚未建模，现场须确保其不在运动路径内。该模式不代表柔性接触已通过实机验证。当前完整工具配置默认启用该策略与无总规划超时的有限候选搜索。

`--no-planning-timeout` 取消规划总时长限制，仍执行有限候选搜索，每约 5 秒输出进度；停止请求、几何进程连续 150 秒无响应保护及运动/驱动保护仍保留。无可行候选时仍停止，不发送未经检查的轨迹。

运行目录中的 `effective_config.json` 记录生效配置，`plan.json` 中的 `soft_contact_evidence` 记录搜索期间被允许的接触样本（不一定全部属于最终选定路径）。这两个参数也支持 `./gbag3 --replay ... --no-view` 离线验证。

兼容原入口：

```bash
cd "/home/user/Eye in hand/examples/piper_samples"
bash 外卖袋抓取放置回零.sh
```

## 运行记录

每次完整循环生成：

```text
results/tool_cycles/YYYYMMDD_HHMMSS_gbag3_cycle/
├── cycle.json
├── initial_home.log
├── pick_place.log
└── final_home.log
```

`cycle.json` 使用报告 schema v2，记录代码提交、配置、阶段命令、退出状态以及各子任务产生的 `results/user_samples` 目录。报告每次写入都会对临时文件执行 `fsync` 后再原子替换，并同时保留 Unix 时间、本地 ISO8601 和 UTC ISO8601 时间。异常或 Ctrl-C 会把当前阶段、完整命令、日志路径和错误类型先写入报告。

子任务通过 `GBAG3_EVENT` JSON 行报告运行目录；中文 `日志目录:` 仅作旧版兼容。抓取阶段退出码为 0 还不够：工具必须在该目录的 `result.json` 中读到 `gbag_table_return_release_completed` 且 `released` 严格为布尔值 `true`，才会进入最终回零。最终回零同样不能只依赖进程退出码：必须再次确认六轴误差均小于 0.2°、机械臂停稳且无故障、六个驱动全部使能，以及六轴到位后夹爪稳定闭合，才把完整循环标记为成功。报告使用 `release_confirmation`、`final_home_confirmation`、`final_home_stage_started` 和 `final_home_stage_completed` 表达这些事实。

## 失败处理

任一阶段非零退出后，后续阶段都不会执行。尤其当抓取或转运失败时，工具不会自动张爪、重抓或回零；先查看终端指出的 `ERROR.json`、同目录图片及 `cycle.json`，根据现场真实状态选择专用续接或修复代码。

不要在失败后直接重复 `--execute`。机械臂可能已位于夹持、抬升或放置中间状态，完整入口会从回零开始，并不适合作为续接命令。

当前工具明确面向机械臂主机的 Linux/POSIX 环境，使用 `fcntl` 单实例锁和 POSIX 进程组停止。非 POSIX 平台会在自检阶段明确拒绝，不会假装兼容。所有 Python 阶段都由项目 `.venv/bin/python` 显式启动，不依赖 shebang 或 `PATH` 选择解释器。

## 配置

工具配置为 `tool_config.json`：

- `planning_timeout_s`：完整抓取规划预算，当前为 120 秒；显式传入 `--no-planning-timeout` 时不使用该总时长预算；
- `task_config`：实际使用的 gbag3 配置文件；
- `headless`：不打开预览窗口，当前为 `true`。
- `auto_enable_arm`：两次回零前在无故障的 Slave 待机/CAN 状态下自动使能六轴并选择 CAN/MOVEJ；不清除急停或驱动故障。

机械臂各阶段速度、夹爪力矩、观察位、桌面位置和碰撞余量仍由 `examples/piper_samples/gbag3_config.json` 管理并由任务加载器校验。不要在工具配置中绕过这些保护。
