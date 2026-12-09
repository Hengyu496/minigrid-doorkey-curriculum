# 中文仓库使用与维护说明

本项目比较：在相同 1M 环境交互预算下，直接训练 6×6 DoorKey，与先训练 200k 的 5×5、再训练 800k 的 6×6。两组各有三个训练种子。仓库同时保存了代码、原始数据、模型和复现说明。

## 从哪里看

| 你想查看的内容 | 位置 |
| --- | --- |
| 方法、评估协议和贡献说明 | [实验复现说明](reproduction.md)；课程报告和演示稿单独提交，不在公开仓库中 |
| 安装环境及运行命令 | [英文复现说明](reproduction.md) |
| 固定实验配置 | [scripts/config.json](../scripts/config.json) |
| 训练与评估实现 | [scripts/train_minigrid.py](../scripts/train_minigrid.py) |
| 每个种子的最终成绩 | [per_seed.csv](../artifacts/analysis/per_seed.csv) |
| 两种方法的配对差值 | [paired_deltas.csv](../artifacts/analysis/paired_deltas.csv) |
| 学习过程 | [学习曲线](../artifacts/analysis/learning_curves.png) |
| 模型和原始逐回合记录 | [artifacts/results/](../artifacts/results/) |
| 失败阶段与匹配回合 | [诊断目录](../artifacts/analysis/diagnostics/) |
| 两种策略面对相同地图的行为 | [40 秒配对视频](../videos/Matched_DoorKey_8x8.mp4) |
| 两次成功和两次失败的轨迹 | [40 秒四案例视频](../videos/DoorKey_demo.mp4) |

报告中原提交包的 `results/`、`analysis/` 路径，在仓库中对应 `artifacts/results/`、`artifacts/analysis/`；`demo/` 的轨迹记录在 `artifacts/demo/`，两个成品视频在 `videos/`。执行脚本与配置在 `scripts/`。报告和演示稿单独提交；维护分支不恢复公开仓库已经移除的文档副本。

## 先做无需安装实验环境的检查

在仓库根目录执行：

```powershell
python scripts/verify_results.py
python scripts/verify_package.py
```

第一条从原始回合 CSV 重新计算三个训练种子的成功率和配对提升；第二条核对文件哈希。两条都只需要 Python 标准库。它们没有重新运行模型，不能替代策略回放。

完整回放需使用复现说明中的 Windows x64、Python 3.10.10 环境。模型包含 cloudpickle 序列化对象，跨 Python 小版本加载可能失败。安装完成后，在同一 PowerShell 会话沿用[英文安装指南](reproduction.md#environment)设置的解释器，执行 `& $py scripts/check_final_policies.py`，重新核对原始 1,200 个最终测试回合，并评估补充列表的 1,200 回合。输出写入 `reproduced/`。

## 怎样理解结果

- 6×6 的平均配对提升为 4.0 个百分点，三个种子分别是 +6、+6、0。
- 8×8 的平均配对提升为 11.3 个百分点，分别是 −1、+7、+28，主要由 seed 2 推动。
- 表格中的标准差描述三个训练种子之间的变化，不是 95% 置信区间。
- 补充测试使用同一批冻结模型，只更换测试 reset seeds，没有增加独立训练次数。
- Warm-up 同时改变地图大小和原生超时长度，因此不能把提升全部归因于地图尺寸。

## 修改仓库时

新增或修改文件后，先检查并暂存要提交的文件，再更新校验清单：

```powershell
# 示例：只暂存实际修改的文件。
git add README.md docs/repository-guide.zh-CN.md
python scripts/update_manifest.py
git add artifacts/SHA256SUMS.txt
python scripts/update_manifest.py --check
python scripts/verify_package.py
python scripts/verify_results.py
```

`update_manifest.py` 根据 Git 暂存区中的文件内容生成清单。暂存生成的清单后，`--check` 会核对暂存的清单与暂存区中的文件。`verify_package.py` 读取工作目录里的清单和文件。如果清单中的文件还有未暂存的修改，文件哈希可能不符。实验代码如有变化，还应运行对应的实验核验。[完整维护流程](repository-maintenance.md)

复现输出、额外训练和临时文件放在 `reproduced/`，不要覆盖 `artifacts/` 中已报告的证据。不要把 Python 虚拟环境或个人凭据提交到仓库。
