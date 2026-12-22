# PiPER 抓取调度器 WebSocket 交接说明

生成时间：2026-10-19（Asia/Shanghai）

这份说明给调度器 Codex 使用。调度器主机作为 WebSocket 客户端，机械臂主机上的 runner 作为 WebSocket 服务端。runner 只允许调用下面三个固定动作，不接受任意 Shell 字符串。

## 1. 机械臂主机

| 项目 | 当前值 |
|---|---|
| 主机名 | `workstation` |
| 当前局域网 IP | `192.0.2.10` |
| 网卡 | `wlp131s0` |
| 网段 | `192.0.2.0/24` |
| 项目目录 | `/home/user/Eye in hand` |
| Python | `/home/user/Eye in hand/.venv/bin/python` |
| 当前 Git HEAD | `32d362a` |
| 工作树 | 有未提交修改；必须部署完整当前工作树，不能只按 HEAD 部署 |

`192.0.2.10` 是当前 DHCP 地址，不能当作永久固定地址。runner 启动时应把实际监听地址写入健康状态，并允许通过配置或环境变量覆盖。当前项目没有已经运行的 WebSocket 抓取服务；建议 runner 默认监听 `0.0.0.0:8765`，实际使用前必须通过握手确认端口可用。因此，在 runner 部署完成前，`ws://192.0.2.10:8765/ws` 只是约定地址，不代表当前已经可以连接。

## 2. 三个固定动作

runner 的工作目录必须是 `/home/user/Eye in hand`，环境变量至少设置 `PYTHONUNBUFFERED=1`。

### `grasp_bottle`

从六轴零位附近自动到瓶子观察位，识别并规划瓶子，抓取后提起 40 mm，执行路径一、路径二释放、返回路径一、六轴回零，并在回零后闭合空夹爪。

无图形界面时使用下面的 argv，不要通过字符串拼接 Shell 命令：

```json
[
  "/home/user/Eye in hand/.venv/bin/python",
  "/home/user/Eye in hand/examples/piper_samples/bottle_pick.py",
  "--execute",
  "--auto-observe",
  "--speed", "18",
  "--motion", "smooth",
  "--planning-timeout", "120",
  "--no-view"
]
```

成功必须同时满足：进程完成，并且运行目录的 `result.json` 中：

```text
status == "bottle_pick_transfer_release_verified"
```

### `grasp_bag`

从六轴零位附近自动到袋子观察位，识别提手并规划，抓取后提起 40 mm，执行路径一、路径二释放、返回路径一、六轴回零，并在回零后闭合空夹爪。

无图形界面时使用：

```json
[
  "/home/user/Eye in hand/.venv/bin/python",
  "/home/user/Eye in hand/examples/piper_samples/bag_pick.py",
  "--execute",
  "--auto-observe",
  "--speed", "18",
  "--motion", "smooth",
  "--planning-timeout", "120",
  "--no-view"
]
```

成功必须同时满足：进程完成，并且运行目录的 `result.json` 中：

```text
status == "bag_pick_transfer_release_verified"
```

### `home`

从当前位置直接回六轴零位，到位后闭合空夹爪。只有现场确认没有夹持物、运动区域已清空时才允许调用。

```json
[
  "bash",
  "/home/user/Eye in hand/examples/piper_samples/0",
  "--execute",
  "--auto-enable",
  "--speed", "18"
]
```

成功必须同时满足：进程完成，并且运行目录的 `result.json` 中：

```text
status == "zero_reached"
```

## 3. WebSocket 协议

建议服务端地址：

```text
ws://192.0.2.10:8765/ws
```

生产环境应改为 `wss://` 并启用 token 或 mTLS。机器人主机只能运行一个抓取/回零任务；相机和 CAN 不能被多个控制进程同时占用。

### 握手

调度器连接后发送：

```json
{
  "version": 1,
  "type": "hello",
  "client": "scheduler",
  "request_id": "hello-uuid"
}
```

runner 返回：

```json
{
  "version": 1,
  "type": "hello_ack",
  "server": "piper-grasp-runner",
  "host": "192.0.2.10",
  "capabilities": ["grasp_bottle", "grasp_bag", "home"],
  "max_concurrency": 1,
  "git_head": "32d362a",
  "working_tree_dirty": true
}
```

### 启动任务

```json
{
  "version": 1,
  "type": "run",
  "request_id": "2f0f4b7e-6e72-4b69-8df7-9b5f4e3e1a11",
  "action": "grasp_bottle",
  "params": {
    "headless": true,
    "speed_percent": 18,
    "planning_timeout_s": 120
  }
}
```

`action` 只能是 `grasp_bottle`、`grasp_bag`、`home`。第一版不要开放任意 `argv`、任意路径、任意环境变量或任意 Shell。

同一个 `request_id` 必须幂等：重连后重复发送时返回原来的 `job_id`，不能再次启动机械臂。

runner 立即返回：

```json
{
  "version": 1,
  "type": "accepted",
  "request_id": "2f0f4b7e-6e72-4b69-8df7-9b5f4e3e1a11",
  "job_id": "job-uuid",
  "state": "queued"
}
```

### 进度事件

runner 应把本地 stdout、`events.jsonl` 和阶段变化转换成结构化事件，不要求调度器解析中文终端文本：

```json
{
  "version": 1,
  "type": "progress",
  "job_id": "job-uuid",
  "state": "running",
  "phase": "planning",
  "message": "正在规划抓取路径",
  "run_dir": "/home/user/Eye in hand/results/user_samples/20261019_120000_bottle"
}
```

建议使用这些标准阶段：

```text
preflight
observing
perception
planning
opening_gripper
approaching
grasping
lifting
transfer_path_1
release_path_2
return_path_1
homing
closing_empty_gripper
succeeded
failed
cancelled
```

### 查询状态

```json
{
  "version": 1,
  "type": "status",
  "job_id": "job-uuid"
}
```

WebSocket 断线重连后，调度器必须先查询状态，不能直接重新发送 `run`。

### 取消任务

```json
{
  "version": 1,
  "type": "cancel",
  "job_id": "job-uuid"
}
```

runner 应先向进程组发送 `SIGINT`，给脚本执行清理和停止保护的机会。不要直接 `SIGKILL`。取消后机械臂可能停在当前姿态或仍夹持物体，应返回 `cancelled_needs_operator_recovery`，不能自动宣称成功，也不能在没有明确指令时自动回零或松爪。

### 完成或失败

成功示例：

```json
{
  "version": 1,
  "type": "completed",
  "job_id": "job-uuid",
  "state": "succeeded",
  "exit_code": 0,
  "result_status": "bottle_pick_transfer_release_verified",
  "run_dir": "/home/user/Eye in hand/results/user_samples/20261019_120000_bottle",
  "artifacts": {
    "result": "/home/user/Eye in hand/results/user_samples/20261019_120000_bottle/result.json",
    "events": "/home/user/Eye in hand/results/user_samples/20261019_120000_bottle/events.jsonl"
  }
}
```

失败示例：

```json
{
  "version": 1,
  "type": "completed",
  "job_id": "job-uuid",
  "state": "failed",
  "error": {
    "code": "GRIPPER_OVERLOAD",
    "message": "直接闭合力矩触发保护"
  },
  "run_dir": "/home/user/Eye in hand/results/user_samples/20261019_120000_bag",
  "artifacts": {
    "error": "/home/user/Eye in hand/results/user_samples/20261019_120000_bag/ERROR.json"
  }
}
```

## 4. 调度器必须遵守的现场约束

- 瓶子和袋子命令都要求机械臂在零位或零位附近；`--auto-observe` 不是任意姿态恢复功能。
- 开始新任务前关闭其他相机、PiPER GUI、CAN 控制程序和旧 runner。
- 同一时刻只允许一个任务；忙时返回 `BUSY`，不排队、不抢占。
- 不要因为视觉失败、规划失败、夹爪过载或运动停止而自动重试；这些情况需要现场确认。
- 不要仅根据进程退出码判断成功。必须检查 `result.json` 的精确 `status`；失败检查 `ERROR.json`。
- 任务目录在 `/home/user/Eye in hand/results/user_samples/`，应随完成事件返回。
- 规划预算 `120` 秒不是整条任务的总超时时间。整条任务还包括相机启动、运动、夹持、释放和回零；调度器应使用心跳和阶段事件管理任务超时。
- 当前 IP 是 DHCP 动态地址；runner 启动时应报告实际 IP。若 IP 变化，调度器不得继续使用旧地址。

## 5. 可直接复制给调度器 Codex 的 Prompt

```text
你要把另一台主机上的调度器接入 PiPER 机械臂主机。

机械臂主机当前信息：
- 当前局域网 IP：192.0.2.10
- 主机名：workstation
- 项目目录：/home/user/Eye in hand
- Python：/home/user/Eye in hand/.venv/bin/python
- 当前 Git HEAD：32d362a，但工作树有未提交修改；必须使用完整当前工作树，不能只按 HEAD 部署。

请实现一个机器人主机 runner，并让调度器通过 WebSocket 调用它。机器人主机作为 WebSocket 服务端，调度器作为客户端。默认监听 0.0.0.0:8765，路径 /ws；实际连接前必须做 hello/hello_ack 握手。当前仓库没有现成的抓取 WebSocket 服务，因此先实现并验证 runner，不要假设 ws://192.0.2.10:8765/ws 已经存在。

runner 只允许三个 action，禁止任意 shell、任意 argv、任意路径：

1. grasp_bottle：
   cwd=/home/user/Eye in hand
   argv=[
     "/home/user/Eye in hand/.venv/bin/python",
     "/home/user/Eye in hand/examples/piper_samples/bottle_pick.py",
     "--execute", "--auto-observe", "--speed", "18",
     "--motion", "smooth", "--planning-timeout", "120", "--no-view"
   ]
   成功条件：result.json.status == "bottle_pick_transfer_release_verified"

2. grasp_bag：
   cwd=/home/user/Eye in hand
   argv=[
     "/home/user/Eye in hand/.venv/bin/python",
     "/home/user/Eye in hand/examples/piper_samples/bag_pick.py",
     "--execute", "--auto-observe", "--speed", "18",
     "--motion", "smooth", "--planning-timeout", "120", "--no-view"
   ]
   成功条件：result.json.status == "bag_pick_transfer_release_verified"

3. home：
   cwd=/home/user/Eye in hand
   argv=[
     "bash",
     "/home/user/Eye in hand/examples/piper_samples/0",
     "--execute", "--auto-enable", "--speed", "18"
   ]
   成功条件：result.json.status == "zero_reached"

实现以下 WebSocket 消息：
- hello / hello_ack
- run / accepted
- progress
- status
- cancel
- completed

run 请求格式：
{
  "version": 1,
  "type": "run",
  "request_id": "唯一UUID",
  "action": "grasp_bottle|grasp_bag|home",
  "params": {"headless": true, "speed_percent": 18, "planning_timeout_s": 120}
}

要求：
- request_id 幂等；重复请求不能重复启动机械臂。
- 同时只允许一个任务，忙时返回 BUSY，不排队。
- 用 Popen argv 数组执行，不能拼接 shell 字符串。
- 使用 start_new_session/process group；取消时优先发送 SIGINT，不要直接 SIGKILL。
- WebSocket 断线重连后先 status 查询，不要自动重新 run。
- 不要仅根据退出码判断成功，必须读取 result.json；失败读取 ERROR.json。
- 返回 run_dir、result.json、ERROR.json、events.jsonl 等工件路径。
- 取消后如果机械臂可能仍夹持物体，状态必须是 cancelled_needs_operator_recovery，不能自动回零。
- 记录实际 IP、git HEAD 和 working_tree_dirty 状态。
- 增加认证、心跳、连接断开处理和日志审计。

先完成：
1. runner 的 hello/status 和离线 mock 测试；
2. 三个 action 的 argv 映射测试；
3. 幂等、BUSY、取消、断线重连测试；
4. 在真实执行前验证 runner 健康状态、can0、相机和项目路径。

不要修改 bottle_pick.py、bag_pick.py 的抓取算法，也不要自动调用历史 resume 脚本。
```
