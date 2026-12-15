# Yahu: 3D-reconstruction embeddings for real vs generated detection

All numbers are on the **test** split of the fixed COCOAI indoor split and come from saved result files in `3d_reconstruction/recon3d/results/`.

## 1. Setup in brief
- **Data and evaluation:** the same split and protocol as the other methods ([evaluation_protocol/EvaluationProtocol.md](../evaluation_protocol/EvaluationProtocol.md)): train 6,072 / val 1,254 / test 1,326 images; AUROC of generated versus real per generator, pooled AUROC as the mean of the five, 95% bootstrap intervals over caption groups. Train fits the classifier, val chooses its regularization, and test is scored once.
- **Question:** does the embedding of a reconstructed 3D scene separate real from generated indoor images, and does it carry more than a plain 2D image embedding or a few scale statistics? The plan is in [3d_reconstruction/Recon3D_ResearchPlan_v2.md](../3d_reconstruction/Recon3D_ResearchPlan_v2.md).

## 2. Method
Everything except the last layer is a frozen pretrained model; nothing is hand-crafted.
1. **3D reconstruction.** **MoGe-2** (`microsoft/moge-2-vitl-normal`, formerly `Ruicheng/moge-2-vitl-normal`) turns each 256 × 256 image into a metric 3D point map: one 3D point per pixel, in metres, in the camera frame, with a mask of valid pixels and surface normals.
2. **Upright frame.** **GeoCalib** gives the direction of gravity, and each cloud is rotated so that gravity points along −z, the convention the 3D encoders were pretrained with. (GeoCalib's vector points up in the camera frame, despite its name; checked against floor normals.)
3. **Range cap.** Points farther than 20 m from the camera are dropped, the same for every image. MoGe-2 occasionally places points far away (windows, sky); one cloud was 1,460 m wide and crashed the encoder's grid.
4. **3D encoder.** The cloud (about 65,000 points) goes through a frozen Point Transformer V3 encoder from the `point-transformer-v3` package, which gives 1,232 features per point. The features are pooled over the points, as the mean and the maximum of each feature, giving **2,464 numbers per image**.
5. **Classifier.** A logistic regression on the embedding (class-weighted, regularization C chosen on val; chosen C: A 100, A_rgb 100, B 100, R 100, S 0.1, D 100). This is the only trained part; its weights are saved in `recon3d/results/r3d_<setting>_head.npz`.

| Setting | Encoder and input |
|---|---|
| **A** | Concerto (3D and 2D-image pretraining), point coordinates and MoGe-2 normals; colour passed as zeros |
| **A_rgb** | Same, with the image colours attached to the points |
| **B** | Sonata (3D-only pretraining), same input as A |
| **R** | Concerto architecture with random, untrained weights, same input as A |
| **S** | No encoder: six depth statistics of the cloud (median depth, 10th and 90th percentile, spread, fraction of valid pixels, mean distance from the centroid) |
| **D** | No 3D: DINOv2 ViT-L/14 embedding of the RGB image (1,024 numbers), same classifier |

## 3. Results (test split)
AUROC of generated versus real; the last column is the pooled value with its 95% bootstrap interval.

| Method | SD 2.1 | SDXL | SD3 | DALL·E 3 | Midjourney | Pooled [95% CI] |
|---|---|---|---|---|---|---|
| A: Concerto, geometry only | 0.880 | 0.920 | 0.836 | 0.931 | 0.873 | **0.888** [0.861, 0.912] |
| A_rgb: Concerto, geometry + image colours | 0.934 | 0.951 | 0.916 | 0.955 | 0.920 | **0.935** [0.915, 0.953] |
| B: Sonata, geometry only | 0.858 | 0.898 | 0.819 | 0.920 | 0.856 | **0.870** [0.845, 0.896] |
| R: Concerto architecture, random weights | 0.794 | 0.791 | 0.680 | 0.794 | 0.795 | **0.771** [0.737, 0.805] |
| S: six depth statistics | 0.618 | 0.660 | 0.525 | 0.710 | 0.578 | **0.618** [0.580, 0.658] |
| D: DINOv2 on the RGB image | 0.988 | 0.993 | 0.978 | 0.991 | 0.984 | **0.987** [0.977, 0.994] |

For reference, from the other result files:

| Method | SD 2.1 | SDXL | SD3 | DALL·E 3 | Midjourney | Pooled [95% CI] |
|---|---|---|---|---|---|---|
| Depth–normal CNN on N_D and N_P (earlier result) | 0.867 | 0.895 | 0.747 | 0.905 | 0.922 | **0.867** [0.842, 0.893] |
| UnivFD, frozen CLIP + linear (baseline) | 0.997 | 0.999 | 0.993 | 0.999 | 0.999 | **0.997** [0.995, 0.999] |
| CNNSpot, ImageNet-initialized (baseline) | 0.995 | 0.998 | 0.994 | 0.999 | 0.996 | **0.996** [0.994, 0.998] |

Operating point: threshold set on val so that 5% of val real images are flagged; the table gives the false-positive rate on test real images and the share of each generator's test images flagged.

| Setting | False-positive rate | SD 2.1 | SDXL | SD3 | DALL·E 3 | Midjourney |
|---|---|---|---|---|---|---|
| A | 4.1% | 43% | 50% | 28% | 63% | 36% |
| A_rgb | 8.1% | 76% | 85% | 67% | 84% | 73% |
| B | 6.8% | 48% | 59% | 38% | 68% | 49% |
| R | 5.0% | 29% | 31% | 22% | 33% | 31% |
| S | 7.7% | 10% | 10% | 4% | 23% | 10% |
| D | 2.3% | 91% | 95% | 81% | 94% | 86% |

## 4. Findings
- **The 3D embedding carries signal beyond scale and framing.** A (0.888) is far above the depth statistics S (0.618), with non-overlapping intervals, so scene size and depth range alone do not explain it.
- **Pretraining adds to it, but an untrained encoder is not at chance.** A is above R (0.771), with non-overlapping intervals, so the pretrained weights give about 0.12 of pooled AUROC over a random network of the same architecture. R itself is well above 0.5: a random Point Transformer still keeps point positions and local structure, so R is not a chance level.
- **A 2D embedding is stronger.** DINOv2 on the RGB image reaches 0.987, well above A, as UnivFD (0.997) already suggested. The 3D embedding does not beat appearance on this split.
- **Close to the earlier depth–normal CNN.** A (0.888) and that CNN (0.867) are close, and I did not test the difference; the pretrained 3D encoder on the point cloud adds little over a small CNN on depth and normal maps.
- **Concerto and Sonata are similar.** B (0.870) and A (0.888) have overlapping intervals, so this split does not show a benefit of the 2D-image pretraining in Concerto.
- **Colour helps.** A_rgb (0.935) is above A, so the image colours add information on top of the geometry.

## 5. Differences from the plan, and caveats
- **Not run:** experiments 4.2 (leave-one-generator-out) and 4.3 (re-run at a common low resolution) of the v2 plan.
- **Range cap.** 118 of 8,652 images (1.4%) have points beyond 20 m; 39 beyond 100 m and 2 beyond 1,000 m. Far outliers are somewhat more common in generated images (images with a point beyond 100 m, by source: real 4, sd21 4, sdxl 4, sd3 3, dalle3 10, midjourney 14).
- **9 images have no embedding.** For these the cloud has fewer than 1,000 points within 20 m (MoGe-2's metric scale failed), so A, A_rgb, B and R use a zero vector (no evidence); all are generated (dalle3 3, midjourney 3, sd21 2, sdxl 1), and they are listed in `zero_embedding_ids.csv` (Drive). They are 0.1% of the data.
- **Possible dataset confounds, not tested.** The resize ratio and the centre-crop of real photographs differ from the generators' images ([DATASET_CONFOUNDS.md](../DATASET_CONFOUNDS.md)), and MoGe-2 sees the same resized pixels, so part of A's signal may come from these and not from geometry. The common-low-resolution check (4.3) would address this.
- **The embedding is large for the data.** 2,464 numbers per image against 999 independent caption groups; regularization is chosen on val. I did not run a learning-curve or train-versus-val analysis.
- The test split has only 221 real photographs, so intervals are not narrow. Everything is a single run with one seed. The 9 zero-embedding images were not analysed further.
- The Concerto and Sonata weights are CC-BY-NC 4.0 (research use); the saved embeddings are derived from them.

## 6. Files
- Code and results: `3d_reconstruction/recon3d/` (README there); per-setting tables, test scores, operating points and trained classifier weights in `results/`.
- Large files (embeddings of all images, a 48-image sample of the point maps) are on the team Google Drive.
