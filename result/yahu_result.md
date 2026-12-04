# Yahu: depth–normal consistency and baseline results

Written for: the project teammates. All numbers are on the **test** split of the fixed COCOAI indoor split and come from saved result files.

## 1. Setup in brief
- **Data:** MS COCOAI indoor images: a real MS COCO photograph and images from five generators (Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL·E 3, Midjourney v6) made from the same caption. Split by caption group with a fixed hash rule: train 999 / val 207 / test 218 caption groups (6,072 / 1,254 / 1,326 images; the test split has 221 real photographs and 1,105 generated images). Every image is center-cropped, resized to 256 × 256 and saved as JPEG quality 95.
- **Evaluation** (see [evaluation_protocol/EvaluationProtocol.md](../evaluation_protocol/EvaluationProtocol.md)): AUROC of generated versus real, per generator against all real images; pooled AUROC is the mean of the five generator values; 95% intervals come from 1,000 bootstrap resamples of caption groups. Train fits models, val makes every choice (epoch, regularization), test is evaluated once. The operating point is a threshold that flags 5% of val real images, applied to test.

## 2. My method: depth–normal consistency
In a real photograph, two independent estimates of each surface's orientation should agree: the orientation implied by predicted depth and camera, and the orientation predicted directly from the image. Three frozen pretrained models give the inputs:
- **Depth Anything V2 Metric (indoor)** predicts metric depth Z.
- **GeoCalib** predicts the camera intrinsics K.
- **Marigold Normals** predicts the surface normal N_P directly from the image.

Back-projecting the depth with K gives 3D points, and the cross product of their neighbor differences gives the depth-implied normal N_D. The disagreement is E = 1 − N_D·N_P at every valid pixel (0 means the same direction, 2 opposite). The three models use fixed random seeds, so runs are reproducible.

Methods built on E (higher means more likely generated, nothing fitted afterwards):
- **Mean of E** and **mean of E above the median**: one number per image from averaging E (the second averages only the pixels above the image's median). No training.
- **Small CNN on the maps**: four convolution blocks (16, 32, 64, 128 channels) with global average pooling, about 98k parameters, trained on our train split with a class-weighted loss; the epoch with the best val AUROC is kept. Three input versions: **E** (1 channel), **N_D − N_P** (3 channels, the difference vector, which keeps the direction of the mismatch), and **N_D and N_P** (6 channels, both normal fields).

## 3. Baselines
Rule for a fair comparison: any detector that needs training is trained on our train split only, with the same preprocessing; frozen pretrained parts are named. The four methods are re-implemented from the papers and the official code, not run from released checkpoints.

- **CNNSpot** (Wang et al., CVPR 2020). *Idea:* a standard ResNet-50 classifier on the RGB image, made robust by randomly blurring and JPEG-compressing training images so it does not rely on fragile fine details. *Here:* trained from scratch and also from ImageNet weights, on our train split, Adam, random crop and flip, blur and JPEG each with probability 0.5; tested on the full 256 × 256 image.
- **NPR** (Tan et al., CVPR 2024). *Idea:* generators build images with up-sampling layers, which leave local pixel relationships that real photographs lack. The network looks only at the image minus a half-size nearest-neighbor resample of itself, which keeps these local traces and removes the content. *Here:* a small ResNet (stride-2 stem and two bottleneck stages), trained from scratch with the official learning rate 1e-4. Differences from the original: class-weighted loss, epoch chosen by val AUROC.
- **UnivFD** (Ojha et al., CVPR 2023). *Idea:* features from a large frozen image model (CLIP) already separate real from generated images, so only a linear layer on top is trained. *Here:* frozen CLIP ViT-L/14 image features and a logistic-regression layer trained on our train split, regularization chosen on val. The CLIP backbone was pretrained on a very large image-text set, which is the same kind of component as our frozen depth and normal models.
- **AEROBLADE** (Ricker et al., CVPR 2024). *Idea:* training-free. Images made by latent-diffusion models are reconstructed more accurately by those models' autoencoders than real photographs are. *Here:* follows the official code with its three default autoencoders (Stable Diffusion 1, Stable Diffusion 2, Kandinsky 2.1). Each image is encoded and decoded (latents sampled with seed 1, reconstruction saved as 8-bit as in the official code), the error is the second-layer LPIPS distance averaged over the image, and the lowest error over the three autoencoders is used (lower error means more likely generated). Differences from the original: our images are 256 × 256 JPEGs, and the SD 2 autoencoder is loaded from a community mirror of `stabilityai/stable-diffusion-2-base` because the original repository is gated.

## 4. Results (test split)
AUROC of generated versus real; the last column gives the pooled value with its 95% bootstrap interval.

| Method | SD 2.1 | SDXL | SD3 | DALL·E 3 | Midjourney | Pooled [95% CI] |
|---|---|---|---|---|---|---|
| Mean of E (no training) | 0.483 | 0.473 | 0.393 | 0.675 | 0.581 | **0.521** [0.487, 0.554] |
| Mean of E above the median (no training) | 0.482 | 0.480 | 0.395 | 0.677 | 0.582 | **0.523** [0.490, 0.558] |
| CNN on E | 0.827 | 0.856 | 0.740 | 0.803 | 0.842 | **0.814** [0.786, 0.844] |
| CNN on N_D − N_P | 0.841 | 0.883 | 0.750 | 0.858 | 0.906 | **0.848** [0.818, 0.876] |
| CNN on N_D and N_P | 0.867 | 0.895 | 0.747 | 0.905 | 0.922 | **0.867** [0.842, 0.893] |
| CNNSpot, from scratch | 0.949 | 0.967 | 0.938 | 0.945 | 0.884 | **0.936** [0.920, 0.952] |
| CNNSpot, ImageNet-initialized | 0.995 | 0.998 | 0.994 | 0.999 | 0.996 | **0.996** [0.994, 0.998] |
| NPR | 0.976 | 0.983 | 0.960 | 0.977 | 0.988 | **0.977** [0.967, 0.985] |
| UnivFD (frozen CLIP + linear) | 0.997 | 0.999 | 0.993 | 0.999 | 0.999 | **0.997** [0.995, 0.999] |
| AEROBLADE (training-free) | 0.810 | 0.824 | 0.897 | 0.362 | 0.723 | **0.723** [0.696, 0.750] |

At the operating point (threshold set on val so that 5% of real images are flagged), on test: false-positive rate, and the share of generated images flagged per generator.

| Method | False-positive rate | SD 2.1 | SDXL | SD3 | DALL·E 3 | Midjourney |
|---|---|---|---|---|---|---|
| CNN on E | 5.9% | 43% | 48% | 31% | 33% | 43% |
| CNN on N_D − N_P | 5.0% | 39% | 49% | 23% | 40% | 57% |
| CNN on N_D and N_P | 5.4% | 55% | 62% | 30% | 59% | 72% |
| CNNSpot, from scratch | 8.1% | 78% | 87% | 79% | 77% | 59% |
| CNNSpot, ImageNet-initialized | 6.3% | 98% | 100% | 97% | 100% | 99% |
| NPR | 5.9% | 91% | 92% | 84% | 92% | 95% |
| UnivFD | 5.4% | 99% | 100% | 97% | 100% | 100% |
| AEROBLADE | 5.4% | 41% | 45% | 64% | 1% | 31% |

## 5. Findings
- **Averaged disagreement is not a detector.** Pooled AUROC is 0.52 for both averages, with the interval containing 0.5. DALL·E 3 (0.68) and Midjourney (0.58) go in the expected direction, higher disagreement for generated images, while SD3 (0.39) goes the opposite way, so the effects cancel.
- **The pattern of the disagreement carries signal that its average hides.** The CNN on E alone reaches 0.81 pooled, with every generator at 0.74 or higher. Giving it the direction of the mismatch (N_D − N_P) raises it to 0.85, and giving it both normal fields to 0.87; the intervals overlap, so the differences between versions are small. N_P is predicted from the image itself, so the last version may also use appearance, and I did not run a control for that.
- **The appearance-based baselines are stronger.** Trained on the same 6,072 images, UnivFD (0.997), ImageNet-initialized CNNSpot (0.996) and NPR (0.977) are well above our best 3D result, and CNNSpot from scratch reaches 0.936. On this split, the 3D cues do not beat appearance-based detectors.
- **AEROBLADE is the weakest baseline (0.72)** and falls below chance on DALL·E 3 (0.37), which fits a method built for latent-diffusion generators.

## 6. Caveats
- **Possible resize shortcut, not tested.** The sources have different native image sizes (about 270 to 1024 px) before the common resize to 256 × 256, which leaves different resampling traces. The low-level baselines may exploit this instead of generator-specific artifacts, and their very high scores should be read with that in mind. A check would downsample every image to a common low resolution first, or randomize the resize, and see whether the baselines drop.
- The test split has only 221 real photographs, so intervals are not narrow. Everything is a single run with one seed.
- The data are indoor scenes dominated by bathrooms and kitchens, from generators of 2023 to 2024. The pretrained depth, normal and camera models make their own errors, so a high disagreement can be an estimator error and not an impossible scene.
- The baselines were re-implemented and trained for 20 epochs without tuning beyond the epoch and regularization chosen on val; their settings may be below what their authors would reach.
