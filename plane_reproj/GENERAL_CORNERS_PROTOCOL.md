# 全量角结构实验：共享协议下的方法与历史运行说明

统一评估要求以仓库根目录 [`evaluation_protocol.md`](../../evaluation_protocol.md) 为准。本文件替代早先的探索性分析计划，记录 wall-corner reprojection 的方法、已有运行边界及当前指标产物。

## 方法

目标是家具、柜体、台面、门和室内表面上两个近似平面的可见交线。数据集没有真实角语义标注；轮廓、印刷线、曲面边界不自动视为物理交线。自动候选是计算提议，不是已验证的物理角。

- OpenCV LSD 从 RGB 提取线段，长度至少 32 像素；按长度最多取 12 条并抑制近重复。端点缩短 10%，两侧 6–18 像素区域各至少 80 个像素。坐标在任何深度评分前保存，候选不依赖来源标签、预测深度或最终误差。
- 使用 256 次 RANSAC、至少 60% 内点、残差阈值为中位深度的 0.015、法向夹角至少 8°，排除离候选线 5 像素内的样本。另拒绝 ±2 像素处相对深度跳变中位数超过 0.10 的候选。
- 图像分数为全部通过检查边缘归一化误差的中位数；较高分预测为生成图。无通过候选的图像没有定义分数，不做人为填补。
- 使用冻结的 Depth Anything V2 Metric Indoor Small 与 GeoCalib pinhole 权重；推理和缓存细节见 `../results/execution_provenance.json` 与各 split 的 `settings.json`。

## 共享评估口径

每个生成器的 AUROC 使用该 split 全部有分数实拍和该生成器全部有分数图像；pooled AUROC 为五个值的算术平均。95% percentile 区间通过 1,000 次 caption-group 有放回 bootstrap 得出，每次重算每项 AUROC 和 pooled 均值，随机种子 180。逐图 test CSV 保留每条数据记录，未定义的分数留空。

## 对这次运行的限制

原全量推理是在先前的探索性方案下完成的：train、val、test 都被计算和查看，也没有记录在 val 上比较方案并选择最终设置的过程。test 已暴露，同一数据上重复运行不能恢复其独立性。因此旧配对 AUC 已由新的统计口径覆盖，但新表只能称为事后探索性重算。

Test 中有 1,325/1,326 个数值分数。1 张 SD 2.1 图像质量检查拒绝，没有可定义分数；AUROC 只基于有分数样本并同时报告覆盖数。这仍不满足“每图一个数值分数”的严格要求。

此工作区仅有 wall-corner reprojection 的实现和结果；depth–normal consistency、collinearity across occluders、texture deformation 尚未完成。要取得确认性结果，需在 train 定型、val 选型后，对新的独立 test 数据运行。

当前汇总见 [`../results/intersection_reproj/REPORT_ZH.md`](../results/intersection_reproj/REPORT_ZH.md)，逐图分数及机器可读指标见 [`../results/intersection_reproj/protocol_evaluation/`](../results/intersection_reproj/protocol_evaluation/)。
