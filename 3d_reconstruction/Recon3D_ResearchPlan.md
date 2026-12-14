# 3D reconstruction embeddings for AI-generated image detection (research plan)

## 1. Research idea
A real photograph is a projection of a physical 3D scene; a generated image only has to look right in 2D. We lift each image into 3D with a pretrained single-image reconstruction model, embed the reconstructed scene with a frozen pretrained 3D encoder, and train only a linear classifier on the embedding.

**Question.** Does the embedding of a reconstructed 3D scene separate real from generated indoor images better than a plain 2D image embedding does?

**Data and evaluation.** Our COCOAI indoor split only (`dataset/cocoai_indoor_train_val_test/`; train 6,072, val 1,254, test 1,326 images; real plus SD 2.1, SDXL, SD3, DALL·E 3, Midjourney v6). Evaluation exactly as `EvaluationProtocol.md`: per-generator and pooled AUROC, 95% bootstrap over caption groups; the classifier is fit on train, its regularization chosen on val, and test used once.

## 2. Pipeline and models
```
RGB image (256×256)
  │ Stage 1: MoGe-2, 3D reconstruction
  ▼
point cloud (one 3D point per valid pixel, about 65k, metres; MoGe-2's mask removes unreliable pixels at depth edges; the cloud is one-sided, with no hidden surfaces)
  │ Stage 2: frozen 3D encoder (Concerto or Sonata)
  ▼
one embedding vector per image
  │ Stage 3: logistic regression
  ▼
score (higher = more likely generated)
```
| Stage | Model | Trained by us? |
|---|---|---|
| 1 | **MoGe-2** (`Ruicheng/moge-2-vitl-normal`; code MIT, checkpoint license to confirm on the model card) | No |
| 2, main | **Concerto** (`Pointcept/Concerto`, base): Point Transformer V3 pretrained on scene point clouds together with 2D images | No |
| 2, comparison | **Sonata** (`facebook/sonata`): the same network pretrained on 3D scenes only | No |
| control | **DINOv2 ViT-L/14** on the RGB image, with the same classifier | No |
| 3 | Logistic regression, C chosen on val | Yes |

Concerto and Sonata come from the `point-transformer-v3` pip package (weights CC-BY-NC, research use). Whether they install on a Modal A10G image is checked first; if Concerto fails we use Sonata alone.

## 3. Intermediate outputs
| Stage | Output | Shape | Meaning |
|---|---|---|---|
| 1 | Point map and valid mask, saved as `/data/emb_moge2/<image_id>.npz` | H × W × 3 floats in metres (camera frame), H × W bool | 3D position of each pixel; the valid pixels are the point cloud |
| 2 | Per-point features (not saved) | N × D, D about 512 | One learned description per point |
| 2 | Scene embedding, one row per image in `emb_moge2/<name>_embed.npy` | 2·D numbers: mean over points joined with max over points | One fixed-length vector per image |
| 3 | Scores and metrics in `recon3d/results/` | one float per image; per-generator and pooled AUROC with intervals | Same table format as our other methods |

To confirm on 24 images first: whether Concerto needs a z-up frame (otherwise use the camera frame and test both), and the grid size (default 0.02 m).

## 4. Experiments (all on COCOAI)
1. **A:** Concerto embedding of the MoGe-2 point cloud → classifier.
2. **B:** Sonata embedding, same input → classifier.
3. **Control:** DINOv2 on the RGB image → classifier.
4. **Validity check for partial clouds:** the same Concerto network with random (untrained) weights → classifier. The encoders were pretrained on full-room scans, while a single-view cloud is a one-sided shell. If pretrained Concerto is not clearly above its random-weight copy, the pretrained features are not meaningful on these clouds and we report that.

Reported against the existing results (depth–normal CNN 0.867, UnivFD 0.997, CNNSpot 0.996 pooled AUROC). Positive result: A or B clearly above the DINOv2 control (non-overlapping 95% intervals). Otherwise the write-up says the 3D embedding adds nothing beyond 2D features here.

## 5. Implementation
New folder `recon3d/` (config, `models.py`, `modal_app.py`, scripts, results). Reuse `dn/data.py: load_split`, `dn/evaluate.py`, `baselines/common.py: save_results`, `baselines/univfd.py` (frozen embedding + logistic regression) and the Modal extractor pattern in `depth_normal/modal_app.py`. New Modal app name and `/data/emb_*` directory so existing outputs are not touched. Steps: (1) smoke test MoGe-2, Concerto and Sonata on 24 images; (2) extract all 8,652 images; (3) fit the classifiers and evaluate; (4) short results note.

## 6. Follow-up only if needed
Scene completion is not part of this plan. It is tried later only if the validity check shows the pretrained encoder has some signal but is held back by the partial input. Options found in the search (checked on model cards and papers, not run):
- **LaRI** (arXiv 2504.18424, BSD-3, repo `ruili3/lari`): predicts 5 layered point maps from one image, covering visible and hidden surfaces, trained on 3D-FRONT and ScanNet++. The scene checkpoint may not be released (the README says only the object model for now), the scale is not metric (we would fit it to MoGe-2's visible layer), and it needs PyTorch3D. Preferred if the scene weights exist.
- **VolFill** (arXiv 2605.31466, MIT, `TuanNgo/VolFill`): generative; completes a MoGe-2 prediction into a 256³ volume. Heavier; used only if LaRI's scene weights are missing.
