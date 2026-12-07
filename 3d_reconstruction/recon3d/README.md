# recon3d: 3D reconstruction embeddings for real vs AI-generated detection

Plan: `../3d_reconstruction/Recon3D_ResearchPlan_v2.md` (experiments 4.2 and 4.3 are not implemented).
Data and evaluation: the fixed COCOAI split and `../EvaluationProtocol.md`; code reused from `../depth_normal` (`dn/`) and `../baselines` (`save_results`).

## What it does
1. **Stage 1** (`scripts/01_extract_geometry.py`): MoGe-2 gives a metric point map, valid mask and normals; GeoCalib gives the gravity direction. Saved per image as `.npz`.
2. **Stage 2** (`scripts/02_embed.py`): the valid points are rotated so gravity points along -z and passed to a frozen encoder from the `point-transformer-v3` package; per-point features are pooled as mean joined with max.
3. **Stage 3** (`scripts/03_fit_eval.py`): logistic regression (C chosen on val) on each embedding; per-generator and pooled AUROC with 95% bootstrap intervals via `save_results`.

| Setting | Input to the classifier |
|---|---|
| A | Concerto embedding, geometry only |
| A_rgb | Concerto embedding, with the image colours |
| B | Sonata embedding, geometry only |
| R | Concerto architecture with random weights |
| D | DINOv2 ViT-L/14 on the RGB image |
| S | six depth statistics of the point map |

## Run (Modal)
```
modal volume put prelim-3d ../dataset/cocoai_indoor_train_val_test /split    # once, if not already there
modal run modal_app.py::extract --limit 4                                    # smoke test (writes *_smoke folders)
modal run modal_app.py::embed --setting A --limit 4
modal run modal_app.py::fit --limit 4 --settings "A B D"
```
Without `--limit` the commands process all 8,652 images. Outputs stay on the volume (`/emb_moge2`); result CSVs (`r3d_<setting>_test.csv`, ...) are written to `./results`.
Tests: `python tests/test_cloud.py`.

## Notes
- GeoCalib's `gravity` vector points up in the y-down camera frame (checked on floor normals), so the rotation uses its negative.
- Concerto and Sonata weights are CC-BY-NC 4.0 (research use). MoGe-2 is pinned to the last commit before MoGe-3.
