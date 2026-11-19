# MS COCOAI 数据集简要梳理

依据：本目录提供的《A Comprehensive Dataset for Human vs. AI Generated Image Detection》（MS COCOAI.pdf，8 页），以及作者发布的 [Hugging Face 数据集](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset)。核对日期：2026-11-19。

## 主要特点

- **任务**：区分实拍与 AI 生成图像；对于生成图像，进一步识别其生成器。
- **来源**：实拍图像来自 MS COCO，五种生成器分别为 Stable Diffusion 2.1、SDXL、Stable Diffusion 3、DALL·E 3、Midjourney v6。
- **语义匹配**：生成器使用实拍图像的人写 caption 作为提示词。同一 caption 可以匹配不同来源，但不代表这些图像具有相同的构图、相机或三维场景，不能跨图直接比较棱边位置。
- **规模**：论文及发布页均给出 96,000 条图像记录；train 42,000、validation 9,000、test 45,000。实际下载包为 17 个 Parquet 分片，共 7,509,031,418 字节（约 7.51 GB / 6.99 GiB）。
- **字段**：实际发布字段为 `Image`、`Caption`、`Label_A`、`Label_B`，注意首字母大写。论文第 4 页使用的是小写字段名。

| Label_B | 来源 | Label_A |
|---|---|---|
| 0 | 实拍（MS COCO） | 0 |
| 1 | Stable Diffusion 2.1 | 1 |
| 2 | SDXL | 1 |
| 3 | Stable Diffusion 3 | 1 |
| 4 | DALL·E 3 | 1 |
| 5 | Midjourney v6 | 1 |

## 扰动与解读注意事项

论文第 3–4 页描述四种独立扰动：水平翻转、亮度乘 0.5、标准差为 0.05 的高斯噪声、JPEG 质量 50 压缩。它同时把 96,000 条记录表述为 16,000 个原始 caption 对应的六来源图像，未清楚解释扰动副本与该计数的关系。仓库已有 README 指出 test 包含扰动副本。因此，本项目下载全部划分，但几何实验先使用 train/validation，并在实际文件上审计 caption 重复、来源数量和图像尺寸；不把 96,000 条记录直接等同于 96,000 个独立场景。

同样，论文称图像具有相同原生分辨率，且引言提到时间戳等元信息，但公开 schema 仅列出上述四个字段。这些描述不作为实现假设。数据集不提供真实深度、相机内参、平面区域或棱边标注，需要另外估计或标注。

**实际样本核对**：已下载分片的前部样本显示，SD 2.1 为 768×768，SDXL/SD3 为 1024×1024，DALL·E 3 为 270×270，Midjourney 为 436×436，实拍图像有多种长宽。这里是抽样观察，不是逐图尺寸普查；但已足以否定“所有来源存储分辨率相同”的实现假设。本项目统一中心裁剪至 256×256 并用 JPEG 质量 95 编码，随后在该图上重新估计内参。统一预处理也不能保证彻底消除压缩与纹理差异，因此保留图像清晰度对照。

## 与本项目的关系

从 caption 筛选室内场景后，对每张图像独立选择真实相接的平面及棱边，用表面内部的预测深度拟合平面，将三维交线重投影回图像。来源标签只在标注完成后用于分析。按 caption 分组划分数据、比较来源并进行 bootstrap，避免相同描述或扰动副本造成泄漏；另行报告可用结构的覆盖率。

论文的频域 ResNet-50 基线给出二分类 0.80144、生成器识别 0.44913，但表格未明确写出指标定义，不能直接称为 AUROC 或与本项目 AUROC 横向比较。这里需要独立检验几何误差是否有效，尤其要考虑深度估计误差、样本筛选和低层图像差异等因素。

## 本地数据

下载位置：`data/MS_COCOAI/`；固定版本：`1c3b714c9691eb6dd11c2c1e92eab1ac29584fa0`。下载与 SHA-256 校验结果由项目脚本另行记录，原始数据和模型权重不纳入 Git 提交。

## 下载后的实际核对结果

全部 17 个分片已下载，并与发布端 SHA-256 逐一核对通过，共 96,000 条记录，二分类标签与来源标签无冲突。

| 划分 | 总记录数 | 每种来源的记录数 | 不同 caption 数（合并连续空白后） |
|---|---:|---:|---:|
| train | 42,000 | 7,000 | 6,944 |
| validation | 9,000 | 1,500 | 1,495 |
| test | 45,000 | 7,500 | 1,500 |

官方划分之间存在相同 caption：train/validation 重叠 26 个，train/test 重叠 33 个，validation/test 重叠 8 个。因此，后续训练或调参不能直接把官方划分视为 caption 完全独立的划分，应按 caption 重新分组。

本次代码使用明确的室内关键词集合（kitchen、bathroom、bedroom、living room、dining room、office、hallway），在 train/validation 中筛出 6,570 条记录。这是本次可复现筛选口径，不能与旧 README 中使用其他筛选规则的 8,652 条记录混用。完整统计见 `CS180-280/results/dataset_audit.json`。
