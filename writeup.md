# Can 3D geometry tell real photos from AI-generated ones?

Full record of the CS 180/280A final project (Fall 2026), written as the source document for a later blog post. Every number below comes from a saved result file in this repository or from the Colab runs of 7–8 December 2026; the file is named next to each table. Nothing here has been rounded in a way that changes a comparison.

**Team:** Yahu Cong, Alexander Tsai, Jiankang Chang, Arjun Nanduri.

---

## 0. The short version

- **Question.** A real photograph is a projection of a physical 3D scene. An image generator learns from flat 2D images, and nothing forces its output to correspond to one consistent 3D scene. Does that gap leave a measurable trace?
- **Hand-written geometric rules do not find it.** Five checks we designed ourselves (object heights, wall corners, lines behind occluders, texture rectification, depth–normal agreement) all score at chance, between 0.45 and 0.52 AUROC on the test split (0.59 for texture, on a smaller 450-image set).
- **A learned readout on a reconstructed 3D scene does.** Reconstruct the scene from the single image (MoGe-2 → gravity-aligned point cloud), pass it through a frozen 3D encoder pretrained on real-world 3D scans (Concerto), and train only a logistic-regression layer on top: **0.888 AUROC** [0.861, 0.912].
- **Controls say the signal is real 3D structure.** A randomly initialised copy of the same encoder gets 0.771; six depth statistics (scene scale, depth range) get 0.618. A 3D-only-pretrained encoder (Sonata, no images at all in its pretraining) gets 0.870.
- **It does not depend on one reconstruction model.** Swapping MoGe-2 for a different depth model (Depth Anything V2) gives **0.884** [0.858, 0.909].
- **It partly survives a generator it never saw.** On 220 FLUX.1 [schnell] images: 0.773 (MoGe-2) and 0.796 (Depth Anything V2). Every hand-written rule stays at chance on FLUX.
- **Probing:** the evidence sits on the shape of large surfaces, most per point on floors and most in total on walls. It does not sit on depth edges, and it does not come from differences in scene layout.
- **What it does not do:** beat strong appearance-based detectors. UnivFD (0.997), CNNSpot from ImageNet (0.996) and NPR (0.977) are far above it, in-distribution and on FLUX. It beats AEROBLADE in-distribution (0.723), the weakest baseline, and not on FLUX.
- **The finding:** generated indoor images reconstruct into 3D scenes whose surfaces are shaped differently from real rooms, and a model pretrained only on real 3D data can partly detect that without any 2D forensic cue. It is a signal, not yet a detector.

---

## 1. Motivation

A camera photograph obeys projective geometry by construction: parallel lines meet at consistent vanishing points, floor-standing objects of known size imply one camera height, walls meet along straight corners, and surface orientation agrees with depth. A diffusion model has no camera and no scene; it produces pixels that look like photographs. Earlier work showed that generators violate projective rules (Farid's perspective and lighting analyses of DALL·E 2; Sarkar et al., "Shadows Don't Lie and Lines Can't Bend", CVPR 2024, which trains classifiers on perspective fields, line segments and object–shadow relations).

Our question is narrower and uses 3D directly: **if we lift a single image into 3D with today's monocular reconstruction models, is the resulting 3D scene distinguishable from that of a real photograph?**

## 2. Data and evaluation protocol

### 2.1 Dataset
- **Source:** MS COCOAI, indoor subset. Each **caption group** is one real MS COCO photograph plus five images generated from its caption by Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL·E 3 and Midjourney v6.
- **Size:** 1,424 caption groups, 8,652 images (1,442 real). Scenes are about 94% bathrooms and kitchens.
- **Preprocessing:** every image is center-cropped to a square, resized to 256 × 256, and saved as JPEG quality 95.

### 2.2 Split
Split by caption group with a fixed hash, `int(sha1("split_v1|" + caption), 16) mod 100`: buckets 0–69 train, 70–84 val, 85–99 test. A real photo and its five generated twins always land in the same split. ([evaluation_protocol/EvaluationProtocol.md](evaluation_protocol/EvaluationProtocol.md))

| Split | Caption groups | Images | Real | Generated |
|---|---|---|---|---|
| train | 999 | 6,072 | 1,012 | 5,060 |
| val | 207 | 1,254 | 209 | 1,045 |
| test | 218 | 1,326 | 221 | 1,105 |

### 2.3 Rules
- **Train** fits every parameter. **Val** makes every choice (regularisation, epoch, threshold, sign of a hand-built score). **Test** is scored once, after all choices are frozen.
- **Metric:** AUROC, generated = positive. Per generator: that generator's test images against all 221 test real images. **Pooled AUROC** is the mean of the five per-generator values.
- **Confidence intervals:** 95% percentile bootstrap over caption groups (not images), 1,000 resamples, seed 0.
- **Operating point:** a threshold that flags 5% of val real images, applied to test.

### 2.4 Held-out generator: FLUX.1 [schnell]
220 images generated by FLUX.1 [schnell] from the test captions (caption instance `c1409_0` was missing from the archive). No method was trained or tuned on FLUX. Evaluated against the COCO test real photographs. ([result/abstractedit_flux_results.md](result/abstractedit_flux_results.md))

## 3. Stage 1: hand-written geometric rules

Each rule produces one number per image from a physical constraint, with no training. Choices (mask size, sign, percentile) were made on val.

| Rule | Owner | What it checks | Pooled test AUROC [95% CI] | FLUX AUROC |
|---|---|---|---|---|
| Object-height consistency | Arjun | Floor-standing objects (toilet, oven, fridge; YOLOv8-seg) each imply a camera height from their base, top and typical real height; score = spread (reduced χ²) of those heights | 0.448 [0.328, 0.571] | 0.444 |
| Wall-corner reprojection | Jiankang | Depth Anything V2 + GeoCalib → 3D points; fit a plane to each wall; distance between the predicted corner line and the visible corner, divided by the image diagonal | 0.49 [0.45, 0.53] | 0.506 |
| Collinearity across occluders | Arjun | Line segments on either side of an occluding object; residual from one straight line | 0.504 [0.463, 0.543] | 0.428 |
| Depth–normal agreement, mean | Yahu | Normals implied by depth (Depth Anything V2 + GeoCalib) vs normals predicted from the image (Marigold); E = 1 − N_D·N_P, averaged | 0.521 [0.487, 0.554] | 0.381 |
| Texture vs surface orientation | Alex | UniDepth V2 depth → plane fit → warp a tiled patch to a head-on view; autocorrelation of the grid; logistic regression | 0.49 raw → 0.59 rectified (450-image shared set, 75 real) | 0.519–0.545 |

Sources: [results/stage4_coco_matched_collinearity/RESULTS.md](results/stage4_coco_matched_collinearity/RESULTS.md), [results/stage5_coco_matched_metrology/RESULTS.md](results/stage5_coco_matched_metrology/RESULTS.md), [depth_normal/results/baseline_test.csv](depth_normal/results/baseline_test.csv), [presentation/CS180_280 Check-In 2.pptx](presentation/CS180_280%20Check-In%202.pptx).

Notes:
- **Object height** can score only images with at least two floor-standing reference objects: 15% of images, 23 real on test. Fixing two detector bugs moved its pooled AUROC from 0.393 to 0.400 on the earlier full-dataset analysis, so bugs were not the explanation ([stage5/DEVIATIONS.md](stage5/DEVIATIONS.md)).
- **Collinearity:** the raw number of detected lines, a non-geometric feature, reaches 0.622 pooled and 0.913 on DALL·E 3. The geometric residual stays at 0.504. A density feature separating the classes while the geometry does not is the first sign of the resize difference described in §8.
- **Depth–normal mean:** DALL·E 3 (0.675) and Midjourney (0.581) go in the expected direction, SD 3 (0.393) goes the opposite way, and the effects cancel.

**Conclusion of stage 1:** none of the five rules beats guessing in a useful way, in-distribution or on FLUX. Either the geometric signal is absent, or it is present and a single human-designed number does not capture it.

## 4. Stage 2: learn the readout instead of writing it

### 4.1 First step: a CNN on depth–normal maps (Yahu)
Same inputs as the depth–normal rule, but a small CNN (four conv blocks, 16–128 channels, about 98k parameters, class-weighted loss, epoch chosen on val) reads the whole map instead of its average.

| Input | SD 2.1 | SDXL | SD 3 | DALL·E 3 | Midjourney | Pooled [95% CI] | FLUX |
|---|---|---|---|---|---|---|---|
| Mean of E (no training) | 0.483 | 0.473 | 0.393 | 0.675 | 0.581 | 0.521 [0.487, 0.554] | 0.381 |
| CNN on E | 0.827 | 0.856 | 0.740 | 0.803 | 0.842 | 0.814 [0.786, 0.844] | 0.708 |
| CNN on N_D − N_P | 0.841 | 0.883 | 0.750 | 0.858 | 0.906 | 0.848 [0.818, 0.876] | 0.796 |
| CNN on N_D and N_P | 0.867 | 0.895 | 0.747 | 0.905 | 0.922 | 0.867 [0.842, 0.893] | 0.806 |

Source: [depth_normal/results/](depth_normal/results/), [result/yahu_result.md](result/yahu_result.md).

The same disagreement that averages to chance carries signal in its spatial pattern. Caveat: N_P is predicted from the RGB image, so the CNN may also use appearance; no control was run for that.

### 4.2 Main method: 3D scene reconstruction + pretrained 3D encoder (recon3d, Yahu)
All parts except the last layer are frozen pretrained models; nothing is hand-designed.

1. **Reconstruct.** MoGe-2 (`microsoft/moge-2-vitl-normal`, formerly `Ruicheng/moge-2-vitl-normal`) turns each 256 × 256 image into a metric point map (one 3D point per pixel, in metres), a validity mask, and surface normals.
2. **Make it upright.** GeoCalib estimates gravity; the cloud is rotated so gravity points along −z, the convention the 3D encoders were pretrained with. (GeoCalib's vector points up in the camera frame despite its name; checked against floor normals.)
3. **Cap the range.** Points farther than 20 m are dropped (MoGe-2 occasionally puts window or sky points kilometres away; one cloud was 1,460 m wide). Clouds with fewer than 1,000 remaining points get a zero embedding (9 of 8,652 images, all generated).
4. **Encode.** The cloud (about 65,000 points, voxel grid 2 cm) goes through a frozen Point Transformer V3 encoder (`point-transformer-v3` package), which returns 1,232 features per point. Colour is passed as zeros, so the encoder sees **geometry only**: point positions and normals.
5. **Pool.** Mean and max of each feature over all points → 2,464 numbers per image.
6. **Classify.** L2-normalised embedding → logistic regression, class-weighted, C chosen on val from {0.01, 0.1, 1, 10, 100}. This is the only trained part.

**What the encoders were pretrained on.** Concerto (setting A) is pretrained with joint 2D–3D self-supervision on real indoor 3D scans and their real camera images. Sonata (setting B) is pretrained self-supervised on real 3D point clouds only, with no images. **Neither encoder ever saw a generated image or a real-vs-fake label.** Only the final linear layer learns the task.

### 4.3 Results and controls (test split)

| Setting | Encoder and input | SD 2.1 | SDXL | SD 3 | DALL·E 3 | Midjourney | Pooled [95% CI] |
|---|---|---|---|---|---|---|---|
| **A** | Concerto, geometry only | 0.880 | 0.920 | 0.836 | 0.931 | 0.873 | **0.888** [0.861, 0.912] |
| B | Sonata (3D-only pretraining), geometry only | 0.858 | 0.898 | 0.819 | 0.920 | 0.856 | 0.870 [0.845, 0.896] |
| R | Concerto architecture, **random weights** | 0.794 | 0.791 | 0.680 | 0.794 | 0.795 | 0.771 [0.737, 0.805] |
| S | No encoder: six depth statistics | 0.618 | 0.660 | 0.525 | 0.710 | 0.578 | 0.618 [0.580, 0.658] |
| A_rgb | Concerto, geometry + image colours | 0.934 | 0.951 | 0.916 | 0.955 | 0.920 | 0.935 [0.915, 0.953] |
| D | No 3D: DINOv2 ViT-L/14 on the RGB image | 0.988 | 0.993 | 0.978 | 0.991 | 0.984 | 0.987 [0.977, 0.994] |

Source: [3d_reconstruction/recon3d/results/](3d_reconstruction/recon3d/results/), [result/yahu_recon3d_result.md](result/yahu_recon3d_result.md). S = median depth, 10th and 90th percentile depth, spread, fraction of valid pixels, mean distance from the centroid. Chosen C: 100 for every setting except S (0.1).

How to read the ladder:
- **A vs S (0.888 vs 0.618, intervals do not overlap):** scene scale and depth range alone do not explain the signal.
- **A vs R (0.888 vs 0.771, intervals do not overlap):** pretraining on real 3D data adds about 0.12. R is not a chance level: a random point transformer still encodes point positions and local structure, which is itself informative.
- **A vs B (0.888 vs 0.870, overlapping):** the encoder with no image pretraining at all does nearly as well, so the signal does not come from the 2D part of Concerto's pretraining.
- **A_rgb and D:** adding colour (0.935) or using a strong 2D image model (0.987) does better. The geometry-only number is deliberately the one we report, because it is the one that isolates 3D.

Operating point (5% of val reals flagged), share of each generator flagged on test, setting A: false-positive rate 4.1%; SD 2.1 43%, SDXL 50%, SD 3 28%, DALL·E 3 63%, Midjourney 36%. As a practical detector at a low false-alarm rate it misses most generated images.

### 4.4 Verification
- All six settings were recomputed from the saved per-image scores with an independent script; every pooled AUROC matched to 2.2 × 10⁻¹⁶ ([confound_check/verify_recon3d_scores.py](confound_check/verify_recon3d_scores.py)).
- The head and evaluation code were read for leakage: train/val/test separation by caption group holds, the bootstrap resamples caption groups, and C was selected on val. (Setting A picked C = 100, the edge of the grid.)
- Re-running the full MoGe-2 → Concerto pipeline from scratch on a Colab GPU reproduced the test result: **0.8886** pooled (per generator 0.881 / 0.922 / 0.835 / 0.932 / 0.873). Over all 1,326 test images, the rerun scores correlate with the saved ones at 0.998; the median absolute difference is 0.07 logits (95th percentile 0.29, maximum 1.26, against a score spread of 2.45). The differences come from floating-point and attention-kernel differences between GPUs (the voxel grid and point ordering are sensitive to them).

## 5. Robustness: a second, independent depth model

**Question:** is the 0.888 a property of generated scenes, or a quirk of how MoGe-2 reconstructs them?

**Setup (Colab notebook B, 8 Dec 2026):** replace MoGe-2 with Depth Anything V2 Metric Indoor Large (a different architecture, training set and team) for depth, GeoCalib for the camera intrinsics and gravity, back-project to 3D, compute normals from the points (sign convention checked against MoGe-2's normals: [1, 1, 1]). Everything downstream is identical: same frozen Concerto, same pooling, a new logistic head trained on train with C chosen on val, test scored once.

| 3D representation | SD 2.1 | SDXL | SD 3 | DALL·E 3 | Midjourney | Pooled test [95% CI] | FLUX [95% CI] |
|---|---|---|---|---|---|---|---|
| MoGe-2 point cloud + Concerto | 0.880 | 0.920 | 0.836 | 0.931 | 0.873 | 0.888 [0.861, 0.912] | 0.773 [0.728, 0.816] |
| **Depth Anything V2 point cloud + Concerto** | 0.884 | 0.902 | 0.824 | 0.916 | 0.895 | **0.884** [0.858, 0.909] | **0.796** [0.759, 0.834] |
| Depth + normal maps, small CNN | 0.867 | 0.895 | 0.747 | 0.905 | 0.922 | 0.867 [0.842, 0.893] | 0.806 |
| Six depth statistics | 0.618 | 0.660 | 0.525 | 0.710 | 0.578 | 0.618 [0.580, 0.658] | 0.512 |

Source: [colab/results/phase2/representation_table.csv](colab/results/phase2/representation_table.csv), [dav2_test.csv](colab/results/phase2/dav2_test.csv), per-image scores in [dav2_test_scores.csv](colab/results/phase2/dav2_test_scores.csv), head in `dav2_head.npz` (C = 100 chosen on val; val AUROC 0.871). FLUX intervals are bootstrap over caption groups; the CNN and depth-statistics FLUX numbers come from Alex's table, which has no interval.

**Result:** two unrelated reconstruction models give the same score, 0.888 vs 0.884, with the same per-generator pattern (SD 3 hardest, DALL·E 3 and SDXL easiest). The signal belongs to the scenes, not to one reconstruction tool. On FLUX, Depth Anything V2 is slightly higher (0.796 vs 0.773), but the intervals overlap, so this is "the same, possibly better", not an improvement.

## 6. Generalisation to an unseen generator (FLUX.1 [schnell])

| Method | Family | FLUX AUROC |
|---|---|---|
| GAPL, COCO-only LoRA reconstruction | appearance | 0.9998 |
| UnivFD (frozen CLIP + linear) | appearance | 0.994 |
| DINOv3 7B LoRA + MLP | appearance | 0.990 |
| NPR | appearance | 0.977 |
| CNNSpot, ImageNet init | appearance | 0.963 |
| DINOv2 RGB control (recon3d D) | appearance | 0.959 |
| PROBE | appearance | 0.950 |
| AEROBLADE | appearance | 0.910 |
| CNNSpot, random init | appearance | 0.894 |
| Recon3D Concerto, geometry + RGB | 3D + colour | 0.853 |
| Depth–normal CNN, both normal fields | learned 3D | 0.806 |
| **Depth Anything V2 + Concerto, geometry** | **learned 3D** | **0.796** |
| **MoGe-2 + Concerto, geometry** | **learned 3D** | **0.774** |
| Recon3D Sonata, geometry | learned 3D | 0.748 |
| Recon3D random encoder | learned 3D control | 0.685 |
| Texture classifiers | hand-written | 0.519–0.545 |
| Recon3D depth statistics | hand-written | 0.512 |
| Wall-corner reprojection | hand-written | 0.506 |
| Object-height consistency | hand-written | 0.444 |
| Collinearity across occluders | hand-written | 0.428 |
| Depth–normal mean disagreement | hand-written | 0.381 |

Source: [result/abstractedit_flux_results.csv](result/abstractedit_flux_results.csv); the Depth Anything V2 row is from notebook B (0.773 there for the MoGe-2 row, against 221 test reals; Alex's 0.774 is against 220 paired reals).

- Learned 3D readouts drop from about 0.88 to about 0.77–0.80 on FLUX and stay well above chance.
- Every hand-written rule stays at or below chance.
- **Every appearance detector beats every 3D method on FLUX**, including AEROBLADE (0.910), which the 3D method beats in-distribution. So the in-distribution win over AEROBLADE does not carry over.

**AbstractEdit (edited real images, not fully generated ones)** is a harder, different task. Every method tested there, appearance-based included, lands between 0.44 and 0.75. The recon3d settings were not run on it. We mention it for completeness; it is not part of our claim.

## 7. Probing: what does the 3D model look at?

**In one sentence:** we split each test image's score exactly across the 3D points of its reconstructed scene and grouped the points by surface type (floor, walls, tables, ceiling, object edges), then deleted parts of the scene one at a time and re-scored it to see which parts the decision depends on.

Colab notebook A, 7–8 Dec 2026, on the MoGe-2 + Concerto model (setting A, Yahu's saved head; nothing retrained). The Depth Anything V2 model was not probed.

### 7.1 Exact per-point attribution (all 1,326 test images)
The classifier's score is linear in the pooled embedding, so it can be split exactly over points:

score − intercept = c · e / ‖e‖, with e = [mean of point features, max of point features].

- The **mean** half is shared by all N points: point i gets c_mean · f_i / (N‖e‖).
- The **max** half goes to the point that achieved each feature's maximum (ties split equally).
- The per-point contributions sum exactly to the score (checked in [colab/test_colab_lib.py](colab/test_colab_lib.py)). The norm ‖e‖ is the image's own value, held fixed, so this is an exact split of that image's score, not a linear approximation such as a gradient.

Each point is labelled by surface type using only geometry: after gravity alignment, **floor** = up-facing and within 15 cm of the lowest 2% of heights; **ceiling** = down-facing near the highest 2%; **raised horizontal** = other up-facing surfaces (tables, counters, beds); **vertical** = |n_z| < 0.3 (walls, furniture fronts); **slanted/curved** = everything else. A **depth edge** is a pixel whose distance to the camera jumps by more than 5% relative to a neighbour (an occlusion boundary). No object detector is involved.

| Surface | Share of points, generated | Share, real | Per-point push toward "generated" (×10⁻⁴), generated | Same, real | Gap (generated − real) |
|---|---|---|---|---|---|
| Floor | 9.7% | 8.8% | −2.31 | −4.35 | **+2.04** |
| Slanted/curved | 13.1% | 13.4% | −1.93 | −3.15 | +1.22 |
| Vertical | 66.5% | 66.9% | −1.08 | −1.53 | +0.44 |
| Raised horizontal | 7.4% | 8.4% | −8.48 | −7.37 | −1.11 |
| Ceiling | 3.3% | 2.5% | +2.73 | +4.52 | −1.79 (96 real images have one) |
| Depth edge | 3.5% | 3.6% | −8.59 | −8.76 | +0.17 |
| Not an edge | 96.5% | 96.4% | −1.05 | −1.58 | +0.53 |

Source: [colab/results/phase3/attribution_summary.csv](colab/results/phase3/attribution_summary.csv) (per image and category: [attribution_long.csv](colab/results/phase3/attribution_long.csv); chart: [attribution_by_structure.png](colab/results/phase3/attribution_by_structure.png)). Absolute values are mostly negative because the intercept is excluded; the gap column is what separates the classes.

### 7.2 Removal test (30 most confidently classified images)
The 4 highest-scoring images of each generator and the 10 lowest-scoring real photos. Two kinds of removal, each followed by re-encoding the reduced cloud with Concerto and re-scoring it with the same head; the recorded value is base score − new score (positive = the removed part was pushing toward "generated"):

- **Patch by patch:** the 256 × 256 image is split into an 8 × 8 grid of 32 px cells; for each cell, the 3D points whose pixels fall in it are dropped. This gives a coarse map of where the decision depends on the scene.
- **Surface by surface:** every point of one surface type (as labelled in 7.1) is dropped at once.

| Removed | Mean score drop, generated | Mean score drop, real |
|---|---|---|
| Vertical surfaces | **+2.72** | **−3.67** |
| Ceiling | +1.30 | +0.00 |
| Floor | +0.74 | +0.10 |
| Depth edges | +0.56 | −1.27 |
| Slanted/curved | +0.10 | −0.77 |
| Raised horizontal | +0.04 | −0.95 |

Source: [colab/results/phase3/occlusion_summary.csv](colab/results/phase3/occlusion_summary.csv) (per image: [occlusion_regions.csv](colab/results/phase3/occlusion_regions.csv)); evidence maps for the top 5 + 5 images: [overview.png](colab/results/phase3/overview.png); all 30 per-image figures are in the team Drive under `cs180_colab/outputs/phase3/figs/`.

**Two worked examples (slide 6).** A fake SD 3 shower (`c0788_sd3_0`, score +5.97): the patch map is red over the back wall, and removing all vertical surfaces drops the score by 4.29. A real bathroom (`c0945_real_0`, score −5.30): the walls are blue, and removing vertical surfaces moves the score by −4.40, toward "generated", meaning the walls were what made it look real. Both were picked from the 30 for clarity and for having no hot spots at the image border; they are illustrations, and the tables above are the results.

### 7.3 What the probing shows
1. **Scene layout does not explain the score.** Real and generated images contain the same mix of surfaces (two thirds vertical in both). The model is not counting walls or floors; it reacts to how they are shaped.
2. **Depth edges are not where the evidence is.** Points on occlusion boundaries separate the classes less than other points (+0.17 vs +0.53). The obvious worry, that the model catches reconstruction artefacts at object boundaries, is not supported.
3. **Floors carry the most evidence per point; walls carry the most in total.** Floors have the largest per-point gap. Vertical surfaces are two thirds of all points, and removing them moves the score the most in both directions.
4. **The evidence is spread out.** The exact evidence maps are diffuse, with no single tell-tale spot; the coarser patch-removal maps show it concentrated on large surfaces such as walls.

Caveats: the removal test covers 30 images and changes the context of the remaining points, so it measures something related to but different from the attribution; the ceiling row rests on few real images; some per-patch maps show strong contributions at image borders and corners, which may be a reconstruction artefact and is not interpreted. The probing says **where** the evidence lies, not **what property** of those surfaces (flatness, curvature, scale, noise) is unlike real rooms.

## 8. The dataset caveat

Every image was resized to 256 × 256, but the sources start at different sizes: DALL·E 3 about 270 px (1.05× downsampling), Midjourney about 436 px (1.7×), real COCO about 640 × 480 center-cropped (1.9×), SD 2.1 768 px (3×), SDXL and SD 3 1024 px (4×). 97.6% of real photos are non-square and were cropped; all generated images are square. Simple density features pick this up: raw line count alone reaches 0.913 on DALL·E 3 ([DATASET_CONFOUNDS.md](DATASET_CONFOUNDS.md)).

Checks on the 3D model's own test scores ([confound_check/resize_crop_diagnostics.py](confound_check/resize_crop_diagnostics.py)):
- Setting A's score does not track the resize ratio (rank correlation +0.05).
- Midjourney, resized almost exactly like the real photos (1.7× vs 1.9×), is still detected at 0.873.
- SD 3 and SDXL share the same 4× resize yet get 0.836 and 0.920.
- Within real photos alone, the score does not correlate with resize ratio or aspect ratio. (The 2D DINOv2 control, by contrast, does correlate with aspect ratio: ρ = 0.175, p = 0.01.)

These are consistent with the 3D signal not being a resize artefact, but they are diagnostics, not a control: a full control would re-run everything at one common low resolution.

## 9. What we claim, and what we do not

**We claim:**
- Hand-written 3D consistency rules on single images score at chance on modern generators.
- A logistic layer on a frozen 3D encoder, applied to a monocular reconstruction, separates real from generated indoor images at about 0.88 AUROC, independent of which of two depth models built the reconstruction.
- Pretraining on real 3D data matters (+0.12 over random weights), and an encoder pretrained on 3D point clouds alone gets nearly the same result.
- The evidence sits in the shape of large surfaces (floors, walls), not in depth edges or scene layout.
- The signal partly transfers to an unseen generator (0.77–0.80 on FLUX).

**We do not claim:**
- A better detector. Appearance-based detectors are far stronger everywhere we tested.
- That we know what is wrong with generated geometry. We know where the evidence lies, not which property it is.
- That the reconstruction is accurate. MoGe-2 and Depth Anything V2 are trained on real images; on a generated image they produce their best interpretation of it, and part of the "implausible geometry" may be how these models respond to generated pixels. That two different models agree makes it a property of the images, but not necessarily of a "scene" in any physical sense.
- Generality beyond indoor scenes (94% bathrooms and kitchens) or beyond 2023–24 generators plus FLUX.

## 10. Related work (for the blog's context section)
- **Sarkar et al., "Shadows Don't Lie and Lines Can't Bend" (CVPR 2024):** projective-geometry cues; also finds that learned classifiers on geometric representations outperform hand-designed rules. Our stage 1 → stage 2 result agrees.
- **Farid (2022):** perspective and lighting inconsistencies in DALL·E 2 images, analysed by hand.
- **Appearance-based detectors used as baselines:** CNNSpot (Wang et al., CVPR 2020), UnivFD (Ojha et al., CVPR 2023), NPR (Tan et al., CVPR 2024), AEROBLADE (Ricker et al., CVPR 2024); Alex additionally ran GAPL, PROBE and a DINOv3 7B probe on FLUX.
- **3D tools:** MoGe-2 (monocular metric point maps), Depth Anything V2 (monocular depth), GeoCalib (single-image camera calibration), Marigold (normal estimation), Point Transformer V3 with Sonata and Concerto pretraining.
- What we have not seen elsewhere: using an encoder pretrained only on real 3D scans as the feature extractor for fake-image detection, via monocular reconstruction. The novelty is in the combination and the question, not in any single component.

## 11. Next steps for research
1. **Name the property.** Measure flatness, curvature and plane-fit residuals of reconstructed floors and walls, real vs generated. The probing says that is where to look.
2. **Complementarity.** Combine the 3D score with an appearance detector and test on generators where appearance detectors fail; a weak signal that fails in different places can still help.
3. **Resolution control.** Re-run at one common low resolution to close the resize question fully.
4. **More unseen generators and scene types.** FLUX is one data point.
5. **Probe the Depth Anything V2 model** to check that its evidence lies in the same surfaces.

## 12. Reproducibility
- Split for all 8,652 images: [depth_normal/results/scores_all.csv](depth_normal/results/scores_all.csv).
- recon3d code, heads and per-image scores: [3d_reconstruction/recon3d/](3d_reconstruction/recon3d/).
- Baselines: [baselines/](baselines/); depth–normal CNN: [depth_normal/](depth_normal/).
- Colab notebooks for the robustness and probing runs, the shared library and its CPU tests: [colab/](colab/) (`A_probe_what_3d_model_looks_at.ipynb`, `B_second_depth_model.ipynb`, `colab_lib.py`, `test_colab_lib.py`, `make_bundle.py`). Their small outputs are copied into [colab/results/](colab/results/); the large ones (per-chunk embeddings, per-image figures) are in the team Drive under `cs180_colab/outputs/`.
- Hardware: notebook A on an NVIDIA L4, notebook B on a T4 (the 3D encoder falls back from FlashAttention to PyTorch attention on the T4 automatically; Depth Anything V2 embedding of 8,870 images took about 2.5–3 hours).
- Licences: Concerto and Sonata weights are CC-BY-NC 4.0 (research use).

## Glossary
- **AUROC:** probability that a randomly chosen generated image scores higher than a randomly chosen real one. 0.5 = chance, 1.0 = perfect.
- **Pooled AUROC:** mean of the five per-generator AUROCs.
- **Caption group:** one real photo and the five images generated from its caption; the unit of splitting and bootstrapping.
- **Point cloud:** the set of 3D points recovered from an image, one per valid pixel.
- **Frozen encoder:** a pretrained network whose weights are not changed; only the final linear layer is trained.
- **Logit:** the classifier's raw score before it is turned into a probability; used for attribution because it is linear.
