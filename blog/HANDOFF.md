# Blog handoff

Open [index.html](index.html) for the current article. The old review copy (`proposed.html`) has been deleted; its useful parts are in `index.html`.

## Story restructure (Claude, 2026-12-15)

`index.html` now follows the order the work happened: kicker "CS 180/280 Final Project" → Motivation (why detection matters, class inspiration, pointer to the paper) → Background (pixel, embedding and training-free detectors, then Farid and Sarkar) → Handcrafted tests (each tied to a lecture) → Dataset and evaluation → Initial results (rule table, moved from the appendix) → Learning from 3D reconstructions → Evaluation (full comparison table, moved from the appendix) and FLUX.1 → Additional experiments → Discussion.

Every new or rewritten sentence is wrapped in `<mark>` (yellow); new figures and tables carry `class="added"`. Text that was only moved is not highlighted. Three references are new (CNNSpot, NPR, AEROBLADE), and all citation numbers were renumbered by first appearance. To drop the highlighting, delete the `.added`, `table.added` and `mark` rules at the end of `style.css`.

## Yellow blocks in index.html (added by Claude, 2026-12-15)

Three figures from the review copy that were not yet in the article are now in `index.html`, highlighted yellow (`.added` in `style.css`):

- the per-surface attribution bar chart (`chart_attribution.png`) in the case study, which shows the floor result the text describes;
- the surface-removal bar charts (`probe_sd3_bars.png`, `probe_real_bars.png`) below the patch maps; each bar is the full score minus the score with that surface removed;
- the seven-source "green tile bathroom" strip (`c0247_*.jpg`) in the FLUX.1 section.

To keep them and drop the highlight, delete the `.added` rule at the end of `style.css`. To drop one, delete its `<figure class="... added">` block.

## Interactive figures

The five diagrams in `interactive.js` illustrate the geometric tests with adjustable examples. The point viewer reads the local `clouds.js` so the article also works offline. To rebuild it from the repository root with the MoGe-2 dependencies installed in the project environment, run

```sh
.venv/bin/python blog/scripts/moge_reconstruct.py \
  blog/figures/c0247_real.jpg .venv/real.npz \
  blog/figures/c0247_dalle3.jpg .venv/dalle.npz \
  blog/figures/c0247_flux.jpg .venv/flux.npz
.venv/bin/python blog/scripts/pack_clouds.py .venv/real.npz .venv/dalle.npz .venv/flux.npz
```

For display we sample up to 256 × 256 points, omit the farthest 1% of valid depths, center each cloud, and pack its coordinates and colors. The classifier uses the original evaluation pipeline.

## Earlier review notes

*Written by Claude (AI) for Arjun, as of 2026-12-15. The artifact is due today.*

## Earlier draft

The blog is ready to finish, but two decisions are needed first: which proposed edits to keep, and where to host it.

| File | What it is |
|---|---|
| `index.html` | Alex's draft. Unchanged except one number (0.913 → 0.912, see below). |
| `proposed.html` | A review copy of `index.html` with every proposed addition **highlighted yellow** and every removal **struck through in red**. A yellow banner at the top explains the markup. |
| `figures/` | All images. The original ones plus the new figures listed below. |
| `scripts/` | Code that regenerates the new figures. |
| `style.css` | Shared by both pages. `proposed.html` adds its own styles in a `<style>` block. |

Open `proposed.html` in a browser to review. Nothing in it is live anywhere: GitHub Pages is not enabled for the repo.

## What `proposed.html` adds

Each item is a self-contained yellow block, so it can be kept or dropped on its own.

| Section | Adds | Source of the numbers |
|---|---|---|
| Top | Links to the paper PDF and the repo; a five-sentence summary | Final report |
| Hand-crafted features | "How we chose the tests": three selection criteria, five rule diagrams, a table of what each test assumes | Rule diagrams from the presentation |
| Hand-crafted features | Three rhetorical questions rewritten as statements | — |
| Learning from 3D | "What the classifier sees": MoGe-2 point clouds for four images, each turned 50° and seen from above | Reconstructed locally for this blog |
| Learning from 3D | "How well it separates the two": ROC curves, and per-generator score histograms | `3d_reconstruction/recon3d/results/*_test_scores.csv`, `depth_normal/results/scores_all.csv` |
| New | "Where the evidence sits": surface attribution chart and two patch/surface removal examples (replaces Alex's one-paragraph summary) | `colab/results/phase3/` |
| New | "Where it succeeds and where it fails": 20-image gallery of the most confident predictions and the worst mistakes | Concerto-3D test scores |
| Generalization | The same caption from all seven sources, including FLUX.1 | `presentation/final_deck_source/img/` |
| New | "Every method, generator by generator": AUROC heatmap, 16 methods × 5 generators | Score files above; rule values from the report's Table (appendix) |
| New | "How this differs from earlier work": Farid 2022 (×2), Sarkar et al. CVPR 2024, Grab-3D, pixel detectors | Papers linked in the table |
| End | "What we take from this": a short conclusion | — |

## What was checked

- Every AUROC recomputed from the score files matches the final report to three decimals (Concerto-3D 0.888, Sonata 0.870, random 0.771, depth statistics 0.618, DAv2 0.884, 3D + RGB 0.935, DINOv2 0.987, UnivFD 0.997, NPR 0.977, AEROBLADE 0.723).
- The line-count number is 0.912 in the report and in `DATASET_CONFOUNDS.md`; `index.html` said 0.913 and is now fixed.
- The Farid and Sarkar descriptions were checked against their arXiv/CVPR pages. Grab-3D was **not** opened; its row repeats what the report says about it.
- New text was read for AI-sounding patterns and for claims beyond the data; four sentences were softened.

## Things a reviewer should know

- **Layout may be part of the signal.** In the gallery, three of the five most confident fakes are flat close-ups (knives, canisters, a framed picture), the worst false alarm is a real close-up of knives from the same caption, and two missed fakes are wide rooms. The blog says this cautiously. It weakens a purely "physical inconsistency" reading and is worth a team look.
- **Point-cloud renders skip gravity alignment.** They show MoGe-2's camera-frame output, not the GeoCalib-aligned cloud the classifier sees. The caption says so.
- **"None of the work above checks…"** in the related-work list is true for the five works in the table, not a full literature search.
- **The rule diagrams are schematic.** The camera heights in the object-height diagram (1.4 m, 2.2 m) are illustrative.

## Regenerating the new figures

From the repo root:

```bash
python blog/scripts/make_figures.py                     # heatmap_auroc.png, roc.png, score_hist.png
python blog/scripts/make_gallery.py <path>/coco_indoor_trainval/images   # gallery.png
```

Point clouds need MoGe-2 (PyTorch; runs on Apple-silicon MPS or CPU):

```bash
python blog/scripts/moge_reconstruct.py img1.jpg out1.npz img2.jpg out2.npz
cd blog/scripts && python pointcloud_figure.py ../figures/pointclouds.png out1.npz "Label 1" out2.npz "Label 2"
```

On macOS, install MoGe with `pip install --no-deps git+https://github.com/microsoft/MoGe.git git+https://github.com/EasternJournalist/utils3d.git` plus torch, torchvision, huggingface_hub, safetensors, opencv-python-headless, scipy and matplotlib; the normal install fails on `triton`. Pass `use_fp16=False` (already set in the script).

## Related fix in this commit

The MoGe-2 weights moved from `Ruicheng/moge-2-vitl-normal` (now empty) to `microsoft/moge-2-vitl-normal`, and their license is now CC BY-NC-SA 4.0. `3d_reconstruction/recon3d/config.yaml`, `writeup.md` and `result/yahu_recon3d_result.md` now point to the new location. Without this, rerunning the pipeline fails at the model download.
