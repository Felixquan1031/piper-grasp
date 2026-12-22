# Go2 高桌单瓶的主动观察与表面融合

入口仍为工作站的 `scripts/go2_bottle_once.py`，观察和抓取两段的参数不变。零位到 1 号位、张爪、闭爪、抬升和持瓶返回沿用原控制器。仅高桌 GraspGenX + cuRobo 抓取阶段使用新逻辑。

## 一轮如何选视角

1. 在 1 号位附近原有 LOOK 拍远景，识别单瓶和桌面。远景要求完整目标，GraspGenX 生成候选。
2. 工作站在 cuRobo 有逆解的预抓取姿态中选下一视角。根据实测相机外参、瓶轴、接触点邻域的法向和距离，优先补看缺失的一侧，同时考虑视角差异、相机位移、桌面朝向和预测画面覆盖。评分只改变搜索顺序。原端点碰撞检查通过后先试排在最前的方案，单目标规划失败时交回原候选集搜索。工作站对选中的路径逐点做碰撞检查。
3. 预抓取位兼作第二观察位。只走已验收的预抓取路径。第一版没有独立绕瓶运动、第三视角、侧推或滑移后自主重抓。
4. 到位后独立执行 DINO + SAM。近景专用请求允许瓶口出画，掩膜用于筛选瓶身匹配和拟合点。保留原来的 SIFT 配准以及特征不足或可恢复平移超限时的桌面与圆柱配准。未识别时沿用原始几何证据，多个目标不拼接。没有改圆柱、设备或碰撞限值。
5. Jetson 按每帧的实测关节、相机内参和畸变提取点和法向。仅把远景目标变换到已配准的近景坐标系。旋转取自配准，平移由两份最终瓶底中心推算，包含横向修正与桌面支撑修正。3 mm 体素内先按视角分别求均值，防止近景高密度像素淹没远景。法向互相抵消的体素不参与抓姿评分。
6. 未取得近景掩膜、无有效深度、最近距离中位数超过两个体素或无共享体素时，融合模块返回原因。此时只有原二次定位成功才会使用原本配准过的远景云。融合不会挪动桌面和其他障碍物。相机、手指、场景与轨迹仍走原项目的检查。
7. 工作站接收同一请求中的目标点云，在近景机械臂基座系中重新运行 GraspGenX 和 cuRobo，不对融合点重复施加位姿变换。Jetson 将检查结果与本次请求、场景、模型和轨迹核对，按实测起点检查接近段，再由原控制器执行。详见[实测路径检查和计时](go2_bottle_checks.md#实测路径检查和计时)。

## 核心代码与记录

| 文件 | 内容 |
| --- | --- |
| `scripts/bottle_active_surface.py` | 视角评分、深度反投影、法向、配准后的目标融合 |
| `scripts/go2_gpu_host.py` | 远景主动选视角和 GPU 通道接收 |
| `scripts/go2_offline_compare.py` | 工作站重算抓姿的共用函数 |
| `scripts/multiclass_client.py`、`scripts/multiclass_vision_worker.py` | 独立的 bottle_near 请求 |
| `examples/piper_samples/bottle_high_table_start.py`、`bottle_high_table_geometry.py` | 任务接入、拟合和 SIFT |
| `examples/piper_samples/high_table_gpu.py` | 两端版本核验和点云传输 |
| `primary/gpu_receipt.json` 的 `host_audit.view_selection` | 可达视角数、最终方案、两侧接触面可见情况、规划相机位置 |
| 工作站 `trial_*/view_scores.json` | IK 可达视角的评分，仍可能被后续碰撞检查排除 |
| `secondary/network/`、`secondary/secondary.json` | 近景掩膜和配准 |
| `secondary/fusion.json`、`secondary/surface.npz` | 融合来源、支持率、点、法向量和每个体素的相机数。只有融合成功才生成点云文件 |
| `gpu_receipt.json` 的 `host_audit.cloud_source` | 工作站实际使用的 fused 或 registered_far |

原项目 `examples/piper_samples/config.json` 的 `bottle_active_perception.enabled` 为 true 且 `max_extra_views` 大于零时启用。第一版只选择一次预抓取观察位。关闭此开关可恢复旧高桌观察方式，也会影响普通瓶子分支。配置由两端校验。Jetson 原有 DINO 后处理参数兼容写法须保留。

## 在 Jetson 上仅回放历史图片

以下命令只读取已存档的数据，在新目录写入近景分割、配准和融合记录。不连接相机、CAN 或运动规划通道，也不执行运动。

```bash
cd "/home/unitree/Eye in hand"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/replay_active_surface.py \
  results/user_samples/20261215_200846_bottle \
  "$HOME/eye-deploy/reports/surface-$(date +%Y%m%d-%H%M%S)"
```

更换视角后的真实画面只能在新任务中采集。旧近景回放始终绑定原远景，不作为新轨迹到位后的实际观测。
