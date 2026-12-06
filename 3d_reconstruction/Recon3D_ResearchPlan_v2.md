# 3D reconstruction embeddings for AI-generated image detection (research plan, v2)

Revision of [Recon3D_ResearchPlan.md](Recon3D_ResearchPlan.md); the original is kept unchanged. Section 0 lists what changed and why. Everything not mentioned there is carried over as written.

## 0. Changes from v1
| # | Change | Why |
|---|---|---|
| 1 | Encoder input features are specified: **geometry only** (coordinates plus MoGe-2 normals, no RGB) is the main run; RGB-included is a secondary row. | Sonata and Concerto take per-point `coord`, `color`, `normal` by default. With RGB attached, the classifier can use 2D appearance and the result no longer shows that the 3D shape carries the signal. |
| 2 | Each cloud is rotated to a gravity-aligned z-up frame using GeoCalib's gravity estimate, instead of testing the camera frame. | Both encoders were pretrained on z-up room scans (`CenterShift(apply_z=True)`). In the camera frame, "up" changes with camera tilt, which adds noise and could let the classifier learn tilt instead of scene structure. GeoCalib is already in the depth–normal pipeline. |
| 3 | The success criterion no longer requires beating DINOv2 on the in-distribution test split; two generalization tests are added (Section 4). | UnivFD, also a frozen embedding plus a linear layer, already reaches 0.997 pooled. DINOv2 will likely be near 0.99, so non-overlapping intervals above it are close to impossible even if 3D carries real signal. |
| 4 | Two cheap baselines added: depth statistics only, and a common-low-resolution rerun. | MoGe-2 output is metric, so scale or framing differences between generators could drive the result (as raw line count did in stage 4). The resize confound in [DATASET_CONFOUNDS.md](../DATASET_CONFOUNDS.md) may drive the 2D baselines. |
| 5 | Pooling level, feature dimension and compute budget are fixed during the smoke test and written into this file before the full run. | v1 leaves them open ("D about 512"). |
| 6 | Shared code (`dn/`, `baselines/`, `depth_normal/`) is pushed to the team repo before results are reported. | The plan reuses them, but they are not on `main`, so the results cannot be reproduced yet. |

## 1. Research idea
A real photograph is a projection of a physical 3D scene; a generated image only has to look right in 2D. We lift each image into 3D with a pretrained single-image reconstruction model, embed the reconstructed scene with a frozen pretrained 3D encoder, and train only a linear classifier on the embedding. No hand-crafted features are used at any stage.

**Questions.**
1. Does the embedding of a reconstructed 3D scene separate real from generated indoor images, using geometry alone?
2. Does it **generalize** better than a 2D image embedding: to a generator it was not trained on, and when the resize shortcut is weakened?

**Data and evaluation.** Our COCOAI indoor split only (`dataset/cocoai_indoor_train_val_test/`; train 6,072, val 1,254, test 1,326 images; real plus SD 2.1, SDXL, SD3, DALL·E 3, Midjourney v6). Evaluation exactly as `EvaluationProtocol.md`: per-generator and pooled AUROC, 95% bootstrap over caption groups; the classifier is fit on train, its regularization chosen on val, and test used once per experiment.

## 2. Pipeline and models
```
RGB image (256×256)
  │ Stage 1a: MoGe-2, 3D reconstruction ──────────────► point map, valid mask, normals
  │ Stage 1b: GeoCalib, gravity direction ────────────► rotation to z-up
  ▼
point cloud (valid pixels only, ~65k points, metres, gravity-aligned z-up)
  │ features per point: coord + normal          (main, geometry only)
  │                     coord + normal + color  (secondary)
  │ Stage 2: frozen 3D encoder (Concerto main, Sonata comparison)
  │          CenterShift → GridSample 0.02 m → encoder → per-point features
  │          pooled: mean over points ‖ max over points
  ▼
one embedding vector per image
  │ Stage 3: logistic regression, C chosen on val
  ▼
score (higher = more likely generated)
```

| Stage | Model | Trained by us? |
|---|---|---|
| 1a | **MoGe-2** (`Ruicheng/moge-2-vitl-normal`; code MIT, checkpoint license to confirm on the model card); point map, mask and normals | No |
| 1b | **GeoCalib** (same weights as the depth–normal pipeline); gravity vector only | No |
| 2, main | **Concerto** (`Pointcept/Concerto`, base): Point Transformer V3 pretrained on scene point clouds together with 2D images. Its README states the released weights accept input without color and normal (`--wo_color`, `--wo_normal`). | No |
| 2, comparison | **Sonata** (`facebook/sonata`): the same network pretrained on 3D scenes only. Its README does not document color-free input; if it needs color, the geometry-only run passes zeros and this is stated in the results. | No |
| control | **DINOv2 ViT-L/14** on the RGB image, with the same classifier | No |
| control | **Depth statistics** (Section 4) with the same classifier | No |
| 3 | Logistic regression, C chosen on val | Yes |

Both encoders use weights licensed CC-BY-NC 4.0 (research use; fine for this course, stated once in the write-up). Whether they install on a Modal A10G image is checked first; if Concerto fails we use Sonata alone.

**Gravity alignment.** GeoCalib gives the gravity direction g in the camera frame. A rotation R with R·g = (0, 0, −1) is applied to every point and normal, so z points up as in the encoders' training scans. The yaw around z is left as is (the encoders were trained with random z-rotation augmentation in the Pointcept pipelines; confirm in the smoke test).

## 3. Intermediate outputs
| Stage | Output | Shape | Meaning |
|---|---|---|---|
| 1a | `/data/emb_moge2/<image_id>.npz`: point map, valid mask, normal map | H × W × 3 floats (metres, camera frame); H × W bool; H × W × 3 floats | 3D position and surface orientation of each pixel |
| 1b | Gravity vector per image (reuse the depth–normal run's GeoCalib output if saved) | 3 floats | Direction of "down" in the camera frame |
| 2 | Per-point features (not saved) | N × D | One learned description per point |
| 2 | Scene embedding, one row per image in `emb_moge2/<encoder>_<features>_embed.npy` | 2·D numbers: mean over points joined with max over points | One fixed-length vector per image |
| — | Depth statistics, one row per image in `emb_moge2/depthstats.npy` | 6 numbers | Scale/framing control (Section 4) |
| 3 | Scores and metrics in `recon3d/results/` | one float per image; per-generator and pooled AUROC with intervals | Same table format as our other methods |

**Fixed in the smoke test (24 images), then written here before the full run:**
- which encoder level is pooled and the resulting D;
- whether color-free input runs on Sonata;
- that the gravity rotation gives upright clouds (check 3–4 visually);
- seconds per image for each stage on an A10G, giving the GPU-hour budget for 8,652 images.

## 4. Experiments (all on COCOAI)

### 4.1 Main table (in-distribution test split)
| ID | Input to classifier | Purpose |
|---|---|---|
| **A** | Concerto, geometry only | Main result |
| A-rgb | Concerto, with color | How much of A's signal is appearance |
| **B** | Sonata, geometry only | 3D-only pretraining vs. joint 2D–3D pretraining |
| R | Concerto with random (untrained) weights, geometry only | Do pretrained features mean anything on one-sided single-view clouds? |
| S | Depth statistics: median depth, 10th and 90th percentile depth, depth spread (90th − 10th), valid-pixel fraction, mean distance of points from their centroid | Is the result explained by scale and framing alone? |
| D | DINOv2 on the RGB image | Strong 2D reference |

Reported against the existing results (depth–normal CNN 0.867, UnivFD 0.997, CNNSpot 0.996 pooled AUROC).

### 4.2 Generalization to an unseen generator (leave-one-generator-out)
For each of the five generators: train on real images plus the other four generators, choose C on val (also without the held-out generator), and test on the held-out generator against the test real images. Run for A, B, S and D. Report the five held-out AUROCs and their mean.

### 4.3 Resize-shortcut check (common low resolution)
Every image is downsampled to 128 × 128 (area interpolation) and upsampled back to 256 × 256 (bicubic) before any model sees it, for training and test alike; then experiments A and D are rerun on the in-distribution split. Native resolutions before our resize range from about 270 to 1024 px, and the low-level baselines may rely on the resampling traces this leaves. This check weakens that shortcut but does not remove it, and is reported as such.

### 4.4 What counts as a result
| Outcome | Reading |
|---|---|
| A clearly above R (non-overlapping 95% intervals) | Pretrained 3D features carry signal on single-view clouds. Required for any positive claim. |
| A clearly above S | The signal is more than scale and framing. Required for any positive claim. |
| A drops less than D in 4.2 (mean held-out AUROC) or in 4.3 | **Main positive result:** the 3D embedding generalizes better than 2D features, even if D is higher in-distribution. |
| A clearly above D in 4.1 | Strong positive result (unlikely given the ceiling). |
| A ≈ A-rgb | Appearance adds nothing on top of geometry. |
| A not above R or S | Reported as a negative result: the 3D embedding adds nothing measurable here. |

## 5. Implementation
New folder `recon3d/` (config, `models.py`, `modal_app.py`, scripts, results). Reuse `dn/data.py: load_split`, `dn/evaluate.py`, `baselines/common.py: save_results`, `baselines/univfd.py` (frozen embedding + logistic regression) and the Modal extractor pattern in `depth_normal/modal_app.py`. **These are pushed to the team repo first**, so the team can rerun every number. New Modal app name and `/data/emb_*` directory so existing outputs are not touched.

Steps:
1. Push the shared code.
2. Smoke test (MoGe-2, GeoCalib rotation, Concerto, Sonata) on 24 images; fill in the items listed under Section 3.
3. Extract MoGe-2 outputs and gravity for all 8,652 images; compute depth statistics.
4. Extract embeddings: Concerto geometry-only, Concerto with color, Sonata geometry-only, Concerto random-weight.
5. Fit classifiers and evaluate 4.1.
6. Run 4.2 (classifier refits only; no new extraction).
7. Run 4.3 (re-extract for A and D on the low-resolution images).
8. Short results note in the team's results format.

Steps 5 and 6 reuse the saved embeddings, so the classifier experiments are cheap once step 4 is done. Split of work: Yahu owns steps 1–5 and 7. Arjun can own step 6, the depth-statistics baseline and the results note, using the saved embeddings.

## 6. Follow-up only if needed
Unchanged from v1. Scene completion is tried only if R shows the pretrained encoder has some signal but is held back by the partial input. Candidates: **LaRI** (arXiv 2504.18424; scene checkpoint may not be released; scale not metric; needs PyTorch3D), then **VolFill** (arXiv 2605.31466; generative completion of a MoGe-2 prediction into a 256³ volume; heavier).
