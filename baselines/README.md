# Baselines: appearance-based detectors on the COCOAI indoor split

Five detectors re-implemented from the papers and official code, evaluated with the same split and protocol as every other method (`../evaluation_protocol/EvaluationProtocol.md`). Descriptions, results tables and caveats are in `../result/yahu_result.md`.

| Method | File | Trained on our train split? |
|---|---|---|
| UnivFD (frozen CLIP + linear head) | `univfd.py` | linear head only |
| CNNSpot (ResNet-50, ImageNet-initialized or from scratch) | `cnnspot.py` | yes |
| NPR | `npr.py` | yes |
| AEROBLADE (official three-autoencoder recipe) | `aeroblade.py` | no (training-free) |

Settings are in `config.yaml`. The scripts read the split with `dn/` from `../depth_normal` (`common.py`), so keep both folders side by side.

## Run (Modal)
```
modal run modal_app.py::run --method npr --limit 4     # smoke test
modal run modal_app.py::run --method all               # all baselines on the full split
```
The split must be on the Modal volume first (see `../depth_normal/modal_app.py`). Result CSVs are written to `./results` (`<method>_test.csv`, `_operating_point.csv`, `_test_scores.csv`); `results/old_two_ae` is not included.

Note: the scripts do not save trained models, so the saved results cannot be used to score new images without retraining.
