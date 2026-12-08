# Colab: second depth model and probing of the 3D classifier

Two notebooks that run on a Colab GPU (L4 or T4; the 3D encoder switches from FlashAttention to PyTorch attention on a T4 by itself).

| Notebook | What it does | Time |
|---|---|---|
| `A_probe_what_3d_model_looks_at.ipynb` | Re-scores the test split with recon3d setting A (MoGe-2 + Concerto, Yahu's saved head), splits each score exactly over the points of the cloud, groups the contributions by surface type (floor, raised horizontal, ceiling, vertical, slanted/curved; depth edges), and runs removal tests on the 30 most confident images | about 1 h on an L4 |
| `B_second_depth_model.ipynb` | Builds point clouds with Depth Anything V2 Metric Indoor + GeoCalib instead of MoGe-2, embeds them with the same Concerto, fits a new logistic head (train fits, val chooses C, test once), and scores the test split and FLUX | about 3 h on a T4 |

## Setup
1. Build the bundle locally: `python colab/make_bundle.py --flux-dir <flux images> --out <folder>`. It writes `cs180_colab_bundle.zip` (images, split, recon3d code, reference results) and copies both notebooks.
2. Put the zip and the notebooks in `My Drive/cs180_colab/`, open a notebook in Colab, pick a GPU runtime, and choose Run all. Each notebook first checks that it reproduces 12 of Yahu's saved scores.
3. Progress is saved to Drive in chunks, so a disconnected run resumes where it stopped.

## Files
- `colab_lib.py`: back-projection, normals from points, surface labels, depth edges, exact attribution, AUROC with caption-group bootstrap, model wrappers.
- `test_colab_lib.py`: CPU tests (`python colab/test_colab_lib.py`), including that the per-point attributions sum to the classifier's score.
- `build_notebook.py`: generates both notebooks.
- `results/`: the small outputs of the runs of 7–8 December 2026 (tables, per-image scores, the Depth Anything V2 head, two figures). Per-chunk embeddings and the 30 per-image figures stay in the team Drive under `cs180_colab/outputs/`.

Results are summarised in [../writeup.md](../writeup.md), sections 4.4, 5 and 7.
