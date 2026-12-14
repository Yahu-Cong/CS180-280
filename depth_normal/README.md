# Depth–normal consistency: code to reproduce the experiment

**Idea.** In a real photograph two estimates of each surface's orientation should agree: the normal implied by predicted depth and camera, and the normal predicted directly from the image. We measure their disagreement `E = 1 − N_D·N_P` (0 = same direction, 2 = opposite) at every pixel and test whether it separates real from AI-generated images. Evaluation follows `evaluation_protocol/EvaluationProtocol.md`.

**No edge masking.** E is computed on every valid pixel (finite normal, depth > 0.1 m; the last row and column have no forward difference).

## Data
The fixed split `cocoai_indoor_train_val_test/` (MS COCOAI indoor images: train 999 / val 207 / test 218 caption groups, 8,652 images; see its `SPLITS.md`). Pass its folder as `--data-root`. The images are not in this repository.

## Quickstart (a CUDA GPU with about 8 GB is needed for step 1)
```bash
pip install -r requirements.txt
python tests/test_geometry.py                                              # sanity check of the maths, no GPU
python scripts/01_extract_maps.py   --data-root DATA --out MAPS            # 1. 3D maps for every image (~1.3 GPU-hours)
python scripts/02_score_baselines.py --data-root DATA --maps MAPS --out results   # 2. mean of E and mean of E above the median
python scripts/03_train_cnn.py      --data-root DATA --maps MAPS --out results    # 3. CNN on the 3D maps (three input versions)
```
Add `--limit 4` to any script for a smoke test on 4 caption groups per split. Step 1 is resumable. On Modal instead of a local GPU: see the top of `modal_app.py`.

## What each step does
| Step | Script | Output |
|---|---|---|
| 1 | `scripts/01_extract_maps.py` | `MAPS/<image_id>.npz` (depth, N_D, N_P, E, valid mask, intrinsics), `MAPS/summary.csv` |
| 2 | `scripts/02_score_baselines.py` | `results/scores_all.csv` (both scores per image), `results/baseline_test.csv` (both, on test) |
| 3 | `scripts/03_train_cnn.py` | for each input version `e`, `diff`, `both`: `results/cnn_<input>_test.csv`, `cnn_<input>_operating_point.csv`, `cnn_<input>_test_scores.csv` |

Models (all frozen, all settings in `config.yaml`): Depth Anything V2 Metric Indoor Large (depth), GeoCalib pinhole (camera intrinsics), Marigold Normals v1-1 (normals, 4 steps).

## How the splits are used
Train fits the CNN; val chooses the CNN epoch (best val AUROC); the mean of E and mean of E above the median involve no fitting or choice (higher E always means more likely generated), so they are just evaluated on test; the test split is evaluated once. Metrics: per-generator AUROC against the real images, pooled = mean of the five, 95% bootstrap over caption groups (1,000 resamples), and a threshold giving 5% false positives on val reals.

## Code map
- `dn/geometry.py` depth → 3D points → N_D, and E (tested in `tests/`)
- `dn/estimators.py` the three pretrained models
- `dn/scores.py` per-image summaries of E
- `dn/cnn.py` the small CNN (4 conv blocks, about 98k parameters) with three input versions: E (1 channel), N_D − N_P (3), N_D and N_P (6)
- `dn/evaluate.py` AUROC, bootstrap intervals, operating point
- `dn/data.py` reads the split's `metadata.csv`
