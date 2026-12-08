# 双平面交线重投影实验

本报告依据根目录 [`evaluation_protocol.md`](../../../evaluation_protocol.md) 汇总全量图像分数：每个生成器与该划分全部有分数的实拍图比较，pooled 为五个生成器 AUROC 的算术平均，区间使用 1,000 次 caption-group bootstrap。

**Test 结果属于探索性分析，不能称为未使用的一次性确认评估。**运行记录显示 train、val、test 均已生成并查看结果，也没有记录在 val 上比较候选方案并据此选定最终方案。自动候选实验的参数记录已整合到 [experiment.json](experiment.json)；原协议快照作为历史记录保存在 `artifacts.zip` 中。

输入为 8,652 条固定数据记录，所有图像均保留在覆盖率统计中。可评分仅指数值几何检查通过，不等于发现真实相接的平面。分数越高越倾向生成图。

## 方法与运行设置

本报告整合原 `results/EXPERIMENT_REPORT_ZH.md` 与本目录报告，统一保留方法、全量覆盖率、共享协议指标和解释边界。处理全部 **8,652** 条记录，固定 Depth Anything V2 Metric Indoor Small 和 GeoCalib 权重。RGB 候选在深度评分前冻结，不按最终误差选边。

1. OpenCV LSD 检测长度至少 32 px 的线段，保留至多 12 条非重复候选；两端各裁去 10%，在两侧距线 6–18 px 的条带内分别采样。
2. 深度与内参将表面内部像素反投影为三维点。RANSAC 每面 256 次、最多 2,000 点、至少 80 点，内点比例至少 60%，距离阈值为 0.015 倍中位深度；使用 SVD 重拟合。
3. 求两平面交线，再投影到图像；最小平面夹角 8°，相对深度跳变不超过 0.10。
4. 分数为可见 RGB 边与投影交线间距离，除以图像对角线；图像分数取所有通过候选的中位数，固定越高越倾向生成。

全数据 8,639/8,652 条有分数，13 条缺失。输入、模型缓存和逐图分数聚合核验通过；本轮 FLUX 没有重新计算或改写旧 train/val/test 分数。推理参数、模型哈希与各划分配置已整合到 [experiment.json](experiment.json) 的 `documents` 中，其中 `_historical/execution_provenance.json` 保存原运行来源记录。

## train

共 6,072 张 / 999 个 caption 组，6,061 张有分数（99.82%）。RGB 候选共 70,402 条，基础几何检查通过 56,867 条，额外深度连续性检查后保留 47,947 条。

| 来源 | 全部图像 | 有 RGB 候选 | 可评分 | 计算覆盖率 |
|---|---:|---:|---:|---:|
| real | 1012 | 1012 | 1012 | 100.00% |
| sd21 | 1012 | 1010 | 1008 | 99.60% |
| sdxl | 1012 | 1012 | 1010 | 99.80% |
| sd3 | 1012 | 1012 | 1012 | 100.00% |
| dalle3 | 1012 | 1012 | 1011 | 99.90% |
| midjourney6 | 1012 | 1010 | 1008 | 99.60% |

候选边缘拒绝原因：`{"nearly_parallel_planes": 13090, "depth_discontinuity_possible_occlusion": 8920, "poor_plane_consensus": 442, "collinear_surface_samples": 3}`。

## val

共 1,254 张 / 207 个 caption 组，1,253 张有分数（99.92%）。RGB 候选共 14,535 条，基础几何检查通过 11,683 条，额外深度连续性检查后保留 9,874 条。

| 来源 | 全部图像 | 有 RGB 候选 | 可评分 | 计算覆盖率 |
|---|---:|---:|---:|---:|
| real | 209 | 209 | 209 | 100.00% |
| sd21 | 209 | 209 | 209 | 100.00% |
| sdxl | 209 | 209 | 209 | 100.00% |
| sd3 | 209 | 209 | 209 | 100.00% |
| dalle3 | 209 | 209 | 209 | 100.00% |
| midjourney6 | 209 | 209 | 208 | 99.52% |

候选边缘拒绝原因：`{"nearly_parallel_planes": 2759, "depth_discontinuity_possible_occlusion": 1809, "poor_plane_consensus": 93}`。

## test

共 1,326 张 / 218 个 caption 组，1,325 张有分数（99.92%）。RGB 候选共 15,484 条，基础几何检查通过 12,318 条，额外深度连续性检查后保留 10,391 条。

| 来源 | 全部图像 | 有 RGB 候选 | 可评分 | 计算覆盖率 |
|---|---:|---:|---:|---:|
| real | 221 | 221 | 221 | 100.00% |
| sd21 | 221 | 221 | 220 | 99.55% |
| sdxl | 221 | 221 | 221 | 100.00% |
| sd3 | 221 | 221 | 221 | 100.00% |
| dalle3 | 221 | 221 | 221 | 100.00% |
| midjourney6 | 221 | 221 | 221 | 100.00% |

候选边缘拒绝原因：`{"nearly_parallel_planes": 3055, "depth_discontinuity_possible_occlusion": 1927, "poor_plane_consensus": 110, "collinear_surface_samples": 1}`。

## Test AUROC（按共享协议计算）

Test 有分数 1,325/1,326 张；其余 1 张保留为空分数。每个生成器均与全部 221 张可评分 test 实拍比较。

| 生成器 | 生成图数 | AUROC [95% percentile CI] |
|---|---:|---|
| sd21 | 220 | 0.503 [0.442, 0.556] |
| sdxl | 221 | 0.476 [0.424, 0.529] |
| sd3 | 221 | 0.436 [0.383, 0.492] |
| dalle3 | 221 | 0.547 [0.493, 0.602] |
| midjourney6 | 221 | 0.492 [0.441, 0.544] |

**Pooled AUROC:** 0.491 [0.450, 0.532]，定义为五个生成器 AUROC 的算术平均。

## FLUX.1 [schnell] 未知生成器测试

新增数据包含 **220 张图像、217 个原 test caption 组**，均为 256×256 JPEG。原计划 221 张，`c1409_0` 在生成阶段失败；不计为检测器失败。图像于 2026-12-06 生成，原始分辨率 1024×1024，随后统一预处理；本轮不再缩放，不在 FLUX 上训练、调参或反转分数。生成记录见 [generators.md](../../../dataset/flux/generators.md)。

主指标沿用共享协议，将 FLUX 与原 test 的全部可评分实拍比较。另报告删除缺失生成实例所对应实拍后的 220 实例范围，便于与组员远程 FLUX 表比较；两项均为所有可评分实拍对所有可评分 FLUX 的 AUROC，而非配对准确率。原五生成器 pooled 指标保持独立，不加入 FLUX 后重算。没有分数的记录留空。

| 评估范围 | 可评分实拍/全部 | 可评分 FLUX/已提供 | AUROC [95% CI] |
|---|---:|---:|---|
| 原 test 全部实拍 | 221/221 | 219/220 | 0.503 [0.450, 0.557] |
| 有 FLUX 的 caption-instance 范围 | 220/220 | 219/220 | 0.504 [0.453, 0.557] |

FLUX 数值覆盖率为 **99.55%**。图像状态：`{"ok": 219, "quality_rejected": 1}`。候选拒绝原因：`{"nearly_parallel_planes": 492, "depth_discontinuity_possible_occlusion": 362, "poor_plane_consensus": 30}`。两项区间均按 caption 组 bootstrap 1,000 次、seed 180，全部重采样有效；重采样组数分别为 218 与 217，因此点估计相同时区间也可能不同。

两套方法共用本轮生成的深度/内参缓存，复用原有 Depth Anything V2 Metric Indoor Small 与 GeoCalib 本地权重，已核对权重、输入图像哈希和缓存指纹。双平面候选/评分使用 OpenCV 5.1.0、NumPy 2.5.5；三平面使用 OpenCV 5.0.0、NumPy 2.5.3，分别对应各自原评分环境。推理使用原 CUDA PyTorch 版本及 Transformers 4.57.3。原实拍分数文件未改动。

双平面结果仍接近随机水平。远程组员表另有 wall-corner FLUX 结果 0.5057（218 张生成图、220 张实拍）；本地本轮在同实例范围为 0.504 [0.453, 0.557]（219 张生成图、220 张实拍）。两次运行分别记录，远程缺少足以定位微小差异的中间产物，不混写结果。

产物已整合为 [experiment.json](experiment.json)、[scores.csv](scores.csv) 和 [artifacts.zip](artifacts.zip)，读取与恢复方式见产物说明。

## 协议复核与限制

- 协议指定路径为 `dataset/cocoai_indoor_train_val_test/`，工作区实际数据根为 `dataset/`；其 manifest、8,652 条记录、来源计数和 split 计数与协议一致。自动 RGB 候选不读取来源标签或预测深度。
- 没有记录由 test 结果调参的证据，但 val 选型过程未记录，且运行报告过所有划分；因此 test 指标只作探索性结果解释。
- Test 的 1,326 条图像记录中有 1,325 个数值分数；1 条质量拒绝记录没有定义分数。CSV 保留该行并将 score 留空，没有人为填值。
- 共享协议要求每图一个数值。本方法对没有通过候选的图像没有定义分数，故完整覆盖率这一项仍未达到协议。
- 本目录报告双平面交线方法；三平面扩展位于 `../vertex_reproj/`，组员其它方法见远程分支审阅记录。
- 叠加图只作诊断，不参与选择；自动可评分覆盖率不等于真实物理角覆盖率。

逐图 test 分数见 [scores.csv](scores.csv)（`cohort=original, split=test`）；共享协议指标见 [experiment.json](experiment.json) 的 `summary.original_test`。

## 解释边界

- 柜门缝、反光、物体轮廓、遮挡边界也可能通过检查；连续性阈值只是启发式过滤。
- 覆盖率增加同时涉及“结构范围变广”和“改用自动候选”，不能全部归因于真实角变多。
- 48 张训练样本已参与开发与目视复查；全量 train 包含它们，不能视为独立验证。
- 几何分数包含深度、相机估计、候选区域与拟合误差；不是场景几何真值误差。
- 所有失败图像仍保留在覆盖率分母中；AUROC 仅使用有数值分数的图像，未报告可选阈值工作点。
- 数据约 94% 是浴室和厨房场景，生成器来自 2023–24 年；部分生成图不完全匹配 caption。原始来源分辨率约 270–1,024 像素，之后统一到 256×256。
- Test 只有 221 张实拍；15 个 caption 与多个照片实例共享，6 组 Midjourney 内容跨 caption 重复，已按 caption-group 规则处理。
- 预训练深度与相机估计器本身会出错，高不一致分数也可能是估计误差，而非不可能的场景。
- 六组划分内相同 Midjourney 图像按原数据记录保留；没有跨划分字节相同图像。

## 复现与产物

- [experiment.json](experiment.json)：汇总指标、覆盖率、冻结参数、模型来源、验证记录及历史摘要；`documents` 保留原 JSON 文件名作为检索键。原运行中的代码和报告哈希属于历史记录。
- [scores.csv](scores.csv)：统一保存 8,872 行（原 train/val/test 共 8,652 行，加 FLUX 220 行）；`cohort` 区分 `original` 与 `flux`，`split` 保留原划分，未定义分数留空。
- [artifacts.zip](artifacts.zip)：无损归档逐图拟合详情、RGB 候选、图像清单、原评估 CSV、运行日志和诊断叠加图。重复文件通过 `experiment.json` 中的 `aliases` 共用一份内容。
- `figures/`：保留可直接查看的关键图表。三平面四种验证集配置及上一轮摘要均可通过汇总文件和归档复核。
- [共用深度缓存](../intersection_reproj/depth/)：`train.zip`、`val.zip`、`test.zip`、`flux.zip`。内部 NPZ 数组已无损压缩，精度、原始字节和全部分数保持不变。

FLUX 主评估从 `scores.csv` 取 `cohort=original, split=test, source=real` 加全部 `cohort=flux`；同实例范围再排除实拍 `caption_group=c1409, instance=0`。原来的 441/440/220 行 CSV 仍在归档内。

运行代码前可恢复原文件布局到单独目录（从 `CS180-280/` 执行）：

```bash
python -m plane_reproj.result_archive verify
python -m plane_reproj.result_archive restore --output results_expanded --include-depth
```

原实验命令须指向恢复目录：FLUX 使用 `--edge results_expanded/intersection_reproj --vertex results_expanded/vertex_reproj`；三平面命令使用 `--primary results_expanded/intersection_reproj --output results_expanded/vertex_reproj`；双平面命令使用 `--output results_expanded/intersection_reproj`。省略 `--include-depth` 只恢复记录和配置，可用于分数与指标复核。当前报告和 PPT 构建脚本直接读取归档，无需展开。

