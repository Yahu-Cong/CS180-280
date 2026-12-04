# 全量室内图像角结构实验

全量推理处理 **8,652** 条图像记录：train 6,072 张、val 1,254 张、test 1,326 张。实验使用固定的 Depth Anything V2 Metric Indoor Small 与 GeoCalib 权重、RGB 自动候选和几何拟合；数据哈希、模型缓存及逐图分数聚合均通过完整性核验。

## Test 指标

按照根目录 [`evaluation_protocol.md`](../../evaluation_protocol.md)，每个生成器的 AUROC 比较该生成器所有可评分图像与 test 中全部可评分实拍图；pooled AUROC 为五项生成器 AUROC 的算术平均。95% percentile 区间使用 1,000 次 caption-group bootstrap，随机种子为 180。

| 生成器 | 可评分生成图 | AUROC [95% CI] |
|---|---:|---|
| SD 2.1 | 220 | 0.503 [0.442, 0.556] |
| SDXL | 221 | 0.476 [0.424, 0.529] |
| SD 3 | 221 | 0.436 [0.383, 0.492] |
| DALL·E 3 | 221 | 0.547 [0.493, 0.602] |
| Midjourney v6 | 221 | 0.492 [0.441, 0.544] |
| **五生成器等权均值** | — | **0.491 [0.450, 0.532]** |

Test 有 1,325/1,326 张图像得到数值分数。缺分数的是一张 SD 2.1 质量拒绝图；CSV 保留全部 1,326 行，并将该分数留空。AUROC 只使用有数值分数的图像，同时报告覆盖数量。

## 方法与结果边界

RGB 候选在深度评分前冻结，单图分数为通过几何和深度连续性检查的所有候选边缘误差中位数，分数越高越预测为生成图。没有按最终误差选边，也未反转分数方向。自动候选只表示计算可用性，不代表人工确认的真实物理角。

本次运行生成并查看了 train、val、test 的结果，没有记录在 val 上比较候选方案并据此选择最终配置。当前 test 指标根据保存的逐图分数按统一定义计算；由于 test 已被查看，该结果属于探索性分析，不能视为未使用的一次性确认评估。若要进行确认性评估，需要在 train 定型、val 选型后使用新的独立 test 数据。

全数据共有 13/8,652 张图像没有定义数值分数，因此严格的“每张图一个数”要求未完全满足；没有通过候选检查的图像无法从现有几何定义中得到合理分数，不作人为填补。工作区目前只实现 wall-corner reprojection；depth–normal consistency、collinearity across occluders、texture deformation 尚无实现或结果。

数据约 94% 来自浴室和厨房，生成器来自 2023–24 年，原始来源分辨率约 270–1,024 像素后统一为 256×256；部分生成图与 caption 不完全匹配。Test 有 221 张实拍，15 个 caption 与多个照片实例共享，6 组 Midjourney 内容跨 caption 重复并按 caption-group 规则处理。深度与相机估计器自身也会出错，几何分数不是场景几何真值。

详细覆盖率、运行参数、分数缺失状态和完整性记录见 [`full/REPORT_ZH.md`](full/REPORT_ZH.md)。逐图 test 分数位于 [`full/protocol_evaluation/test_scores.csv`](full/protocol_evaluation/test_scores.csv)，机器可读指标位于 [`full/protocol_evaluation/metrics.json`](full/protocol_evaluation/metrics.json)。
