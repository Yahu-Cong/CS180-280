# 实验结果索引

本目录保留双平面交线与三平面交点两套实验的最终结果，包含原数据集 8,652 条记录和新增 FLUX 220 条记录。整理只改变存储布局，不重新推理、调参、改分数或重算指标。

| 方法 | 中文报告 | English report | 指标与配置 | 全部逐图分数 |
|---|---|---|---|---|
| 双平面交线 | [REPORT_ZH.md](intersection_reproj/REPORT_ZH.md) | [REPORT_EN.md](intersection_reproj/REPORT_EN.md) | [experiment.json](intersection_reproj/experiment.json) | [scores.csv](intersection_reproj/scores.csv) |
| 三平面交点 Extension | [REPORT_ZH.md](vertex_reproj/REPORT_ZH.md) | [REPORT_EN.md](vertex_reproj/REPORT_EN.md) | [experiment.json](vertex_reproj/experiment.json) | [scores.csv](vertex_reproj/scores.csv) |

| 方法 | 原 test 可评分 | 原五生成器 pooled AUROC | FLUX 可评分 | FLUX AUROC |
|---|---:|---:|---:|---:|
| 双平面 | 1,325/1,326 | 0.491 | 219/220 | 0.503 |
| 三平面 | 492/1,326 | 0.414 | 80/220 | 0.387 |

FLUX 主指标与原 test 全部可评分实拍比较；另保留 220 个有生成实例范围的补充指标。完整置信区间、来源覆盖率、方法限制与探索性评估说明见两套报告。三平面四种 val 配置、选型依据、上一轮摘要和同图比较仍保留。

## 整理后的结构

```text
results/
├── README.md
├── cleanup_manifest.json         # 清理记录、重复项映射、验证与空间统计
├── intersection_reproj/
│   ├── REPORT_ZH.md / REPORT_EN.md
│   ├── experiment.json           # 全部配置、指标、来源与核验记录
│   ├── scores.csv                # 原划分 + FLUX，共 8,872 行
│   ├── artifacts.zip             # 详细记录、原 CSV、日志和诊断叠加图
│   ├── figures/                  # train / val / test 三张统计图
│   └── depth/                    # 两种方法共用的深度与内参
│       ├── train.zip
│       ├── val.zip
│       ├── test.zip
│       └── flux.zip
└── vertex_reproj/
    ├── REPORT_ZH.md / REPORT_EN.md
    ├── experiment.json
    ├── scores.csv                # 同样 8,872 行，未定义分数留空
    ├── artifacts.zip
    └── figures/                  # 方法对比、test / val 联系表
```

`experiment.json` 的 `summary.original_test`、`summary.flux`、`summary.coverage` 是常用结果入口。`documents` 按原 JSON 路径保留完整内容，包括参数、覆盖率、选型、验证、旧结果摘要；`aliases` 记录相同内容的重复路径。`source_files` 保存原始字节长度与 SHA-256。历史文档中的旧代码、旧报告哈希仍表示当时的运行状态，不能当作当前报告的哈希。

`scores.csv` 用 `cohort=original/flux` 区分原数据和 FLUX，`split` 保留 train/val/test。每个图像记录占一行，所有失败记录均保留，空分数未填补。

- 原 test：筛选 `cohort=original, split=test`，得到 1,326 行。
- FLUX 主评估：取原 test 的 221 条 real 记录，加 `cohort=flux` 的 220 行，共 441 行。
- FLUX 同实例范围：在主评估中排除实拍 `caption_group=c1409, instance=0`，得到 440 行。
- 原 441/440/220 行 FLUX CSV、原 test CSV 和各 split JSONL 仍在 `artifacts.zip` 内，可以恢复原始字节。

## 压缩、核验与恢复

深度缓存仅保留一份，供两种方法共用。四个 ZIP 合计保存 8,872 个 NPZ；内部深度数组及相机内参已经使用无损 DEFLATE 压缩，没有转为 float16、量化或重算。原 train/val/test ZIP 按原字节移动，FLUX 的 220 个 NPZ 统一打包。逐图 JSONL、候选、清单及日志使用 ZIP DEFLATE 压缩，重复副本以别名保存。

从 `CS180-280/` 运行，核对全部原始记录哈希、统一 CSV 及深度归档完整性：

```bash
python -m plane_reproj.result_archive verify
```

需要运行旧实验脚本时，恢复到单独的空目录；默认只展开配置、记录与图表，加 `--include-depth` 才展开深度数组：

```bash
python -m plane_reproj.result_archive restore --output results_expanded --include-depth
```

随后将原脚本的输入/输出路径指向 `results_expanded/`：

```bash
python -m plane_reproj.flux_experiment --stage score --method edge --edge results_expanded/intersection_reproj --vertex results_expanded/vertex_reproj
python -m plane_reproj.flux_experiment --stage score --method vertex --edge results_expanded/intersection_reproj --vertex results_expanded/vertex_reproj
```

分别使用报告中记录的原双平面/三平面评分环境。原三平面命令使用 `--primary results_expanded/intersection_reproj --output results_expanded/vertex_reproj`，原双平面命令使用 `--output results_expanded/intersection_reproj`。报告和 PPT 构建脚本已支持直接读归档，无需先解压。

也可使用 Python 直接读取任一原路径：

```python
from pathlib import Path
from plane_reproj.result_archive import read_json, read_text

metrics = read_json(Path('results/vertex_reproj/flux/metrics.json'))
records = read_text(Path('results/intersection_reproj/test/scores.jsonl'))
```

临时进度标记和重复副本已移除。原根目录协议、环境与日志已并入双平面的汇总或历史归档；过时的顶层报告不再恢复。清理明细见 [cleanup_manifest.json](cleanup_manifest.json)。

恢复时会依据已核验的候选、清单和分数重新生成旧三平面脚本需要的 `complete.json` 标记，并明确标注其为恢复生成；不会虚构原完成时间。整理后 53 项测试通过，两个统一 CSV 的全部 17,744 行已与归档逐项比对，原 test 与 FLUX AUROC 均保持一致。
