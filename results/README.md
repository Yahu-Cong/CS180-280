# 实验结果索引

本目录保存 2026-12-03 角结构全量实验产物，覆盖室内数据集 8,652 张图像。指标定义见根目录 `evaluation_protocol.md`；由于运行中查看过所有划分且没有记录 val 选型，test 结果标为探索性分析。见[全量实验报告](EXPERIMENT_REPORT_ZH.md)和[协议与指标说明](full/REPORT_ZH.md)。

根目录文件：

- `EXPERIMENT_REPORT_ZH.md`：方法、共享协议指标、结果限制。
- `protocol_snapshot.md`、`execution_provenance.json`：数据与方法设置、运行环境、模型/代码哈希及评估状态。
- `run_logs.zip`：全量运行、准备、GPU 检查、测试和验证日志。

`full/` 中的 `REPORT_ZH.md`、`split_metrics.json` 汇总覆盖率和按协议计算的指标；`completion.json`、`validation.json` 和 `dataset_audit.json` 记录运行完成、完整性核验与全数据集审计。

`full/train/`、`full/val/`、`full/test/` 各自保留：

- `manifest.jsonl`：图像清单；`candidates.jsonl` 和 `candidate_provenance.json`：深度推理前冻结的候选及来源记录。
- `scores.jsonl`：逐图分数、状态、拟合信息和拒绝原因。
- `metrics.json`、`settings.json`、`progress.json`：统计、参数和运行进度。
- `review_ids.json`、`scores_and_coverage.png`：诊断样本编号及统计图；`review_overlays/` 保存 24 张可直接查看的诊断图。
- `auxiliary_cache.zip`：该划分全部深度/内参 `.npz` 缓存，解压后恢复 `depth/` 目录。

解压深度缓存示例：

```bash
unzip CS180-280/results/full/train/auxiliary_cache.zip -d CS180-280/results/full/train
```

`full/protocol_evaluation/` 保存 test 逐图 CSV 和按共享协议计算的 JSON 指标；CSV 中空白 score 表示算法没有为该图定义数值。
