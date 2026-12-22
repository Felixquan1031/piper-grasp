# gbag2 / gbag3 Git 回溯说明

仓库根目录为 `/home/user/Eye in hand`。运行结果、相机数据、模型权重和虚拟环境不进入 Git；程序、配置、说明和测试进入 Git。

## 查看当前状态和历史

```bash
cd "/home/user/Eye in hand"
git status --short
git log --oneline --decorate -10
git diff
```

当前稳定起点有两个标签：

- `gbag2-baseline-20260915`
- `gbag3-baseline-20260915`

## 从基线建立排查分支

不要在当前工作目录使用 `git reset --hard`。需要复现旧程序时，从标签新建分支：

```bash
git switch -c debug/gbag3-baseline gbag3-baseline-20260915
```

排查完成后可回到主分支：

```bash
git switch main
```

## 只恢复某个文件

先查看差异，再从指定提交恢复单个文件：

```bash
git diff gbag3-baseline-20260915 -- examples/piper_samples/gbag.py
git restore --source gbag3-baseline-20260915 -- examples/piper_samples/gbag.py
```

`gbag2` 和 `gbag3` 共用 `examples/piper_samples/gbag.py`、视觉工作进程及部分几何代码；定位问题时应同时查看共享文件的历史，而不是只比较两个入口脚本。

