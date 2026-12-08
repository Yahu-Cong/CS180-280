# Plane-intersection reprojection

Fit two planes to depth pixels inside adjoining surfaces, intersect the planes,
and project the intersection into the image. The median distance from the observed
edge to this predicted line, divided by the image diagonal, is the geometry score.
Larger scores were hypothesized to indicate generated images.

This implementation uses only the surface interiors for plane estimation. The
observed edge defines evaluation points and a five-pixel exclusion band. It never
optimizes a plane or camera to make that observed edge fit. Depth is optical-axis
z, not inverse depth or ray distance. Only use a compatible metric-depth model.

## Files

Completed results now use a compact layout: one `experiment.json`, one full
`scores.csv`, an `artifacts.zip`, and shared depth archives. Read the
[storage and restoration guide](../results/README.md). Before running the
historical commands below, restore into `results_expanded/` and substitute that
directory for `results/` in their input/output paths. Report and presentation
builders read the compact archives directly.

| Module | Purpose |
|---|---|
| `dataset.py` | Curated indoor CSV/JPEG audit, split-preserving export and caption-group sampling |
| `geometry.py` | Back-projection, robust plane fitting, intersections and scores |
| `infer.py` | Frozen Depth Anything V2 Metric Indoor Small + GeoCalib inference |
| `run.py` | Annotation-based batch scoring, rejection reasons and overlays |
| `evaluate.py` | Per-source coverage, matched-caption AUROC and bootstrap |
| `protocol_evaluate.py` | Shared-protocol per-image AUROCs, equal-weight pooled AUROC and caption-group bootstrap |
| `candidates.py` | RGB line candidates, local strips and depth-discontinuity rejection |
| `full_experiment.py` | Frozen proposals, resumable GPU inference and scoring on all splits |
| `report_full.py` | Full-result integrity checks, Chinese tables and fixed-sample overlays |
| `synthetic.py` | Controlled geometry/noise/position-error experiments |
| `annotate.html` | Local source-blind RGB annotation tool |
| `result_archive.py` | Read, verify and restore compact result archives without changing scores |
| `PROTOCOL.md` | Parameters and analysis choices fixed before real-data scoring |
| `GENERAL_CORNERS_PROTOCOL.md` | General planar corners and unverified automatic-candidate experiment |

The three-plane extension is implemented in `vertex_faces.py`: RGB Y-junctions
define three disjoint surface interiors, whose fitted planes predict a 3D vertex.
`report_vertex_faces.py` compares both methods on identical scored image IDs.
See the [vertex experiment report](../results/vertex_reproj/REPORT_ZH.md).
The earlier `vertex_reprojection.py` plane-assignment prototype is exploratory
and superseded by the three-surface implementation.

The coverage revision compares 16/32 px minimum line lengths and 8/16 px endpoint
tolerances on validation images. All four configurations reject segments that
cross more than 3 px behind the proposed outward ray. Surface sampling remains
at radius 32 px, with the original plane fitting and depth-continuity checks.
Selection maximizes the minimum scored count across the six sources, then the
total scored count; AUROC does not select the configuration. The selected RGB
settings are frozen before processing train and test. `val_comparison/` retains
the four validation runs; `selection.json` records the choice.

```bash
OPENBLAS_NUM_THREADS=1 python -m plane_reproj.vertex_faces --stage val --workers 6
OPENBLAS_NUM_THREADS=1 python -m plane_reproj.vertex_faces --stage remaining --workers 6
OPENBLAS_NUM_THREADS=1 python -m plane_reproj.report_vertex_faces
```

These commands reuse the archived caches in `results/intersection_reproj/`.
Missing vertex scores stay blank; the report includes coverage and a paired
caption-group bootstrap of the AUROC difference. The dataset's test split was
already exposed in earlier experiments, so the result remains exploratory.

## Run from the repository root

Python 3.11+ is required. Install the basic dependencies for data and geometry:

Set `DATASET_ROOT` to your local curated dataset directory before running these
commands. Dataset and model assets are supplied separately from this repository;
the examples use configurable paths instead of assuming a parent-directory layout.

```bash
python -m pip install -r plane_reproj/requirements.txt
python -m unittest discover -s tests -v
python -m plane_reproj.synthetic --output results/plane_reprojection_indoor_synthetic
: "${DATASET_ROOT:?Set DATASET_ROOT to your local curated dataset directory}"
python -m plane_reproj.dataset audit --root "$DATASET_ROOT" --output results/indoor_dataset_audit.json
python -m plane_reproj.dataset prepare --root "$DATASET_ROOT" --split train \
  --output results/plane_reprojection_indoor_train_sample --groups 8
```

The input directory must contain `metadata.csv` plus
`{train,val,test}/<caption_group>/<source>_<instance>.jpg`. The subset contains
8,652 indoor images in 1,424 caption groups: train 6,072 / 999 groups, val
1,254 / 207 groups, and test 1,326 / 218 groups. These are new caption-group
splits of the original MS COCOAI train/validation images; the original transformed
test set is excluded. The project overview in [`../README.md`](../README.md)
summarizes the dataset and fixed split counts.

The new CLI supports `audit` and `prepare`; the former Parquet download/verify
commands and keyword-based filtering are retired. No original Parquet files,
caption text, network access or PyArrow installation are needed. The supplied
`caption_group` becomes `caption_id`; `midjourney` maps to the existing internal
name `midjourney6`. Original shard/row references remain in the manifest.

`audit` decodes every image and checks metadata, complete source/instance groups,
256x256 RGB JPEG format, missing/unlisted files, and byte-identical images across
splits. It ignores macOS `.DS_Store` metadata. Six duplicate image sets exist
within splits (13 records, seven extra copies); none crosses splits. The audit
cannot recompute caption hashes or repeat semantic indoor filtering because the
CSV does not include caption text.

`prepare` preserves one existing split (default `train`) and all instances. It
copies the existing JPEG bytes without cropping, resizing or re-encoding, and
runs the full dataset audit before exporting. Omitting `--groups` exports every
group in the selected split. For example:

```bash
python -m plane_reproj.dataset prepare --root "$DATASET_ROOT" --split train \
  --no-contact-sheets --output results/plane_reprojection_indoor_train
python -m plane_reproj.dataset prepare --root "$DATASET_ROOT" --split val \
  --no-contact-sheets --output results/plane_reprojection_indoor_val
```

Use train for fitting and val for choices; select `--split test` only for the
final held-out workflow. Never repartition the hash buckets: duplicate-linked
groups have intentional overrides. `--instances first` explicitly selects only
instance 0 per source/group and records the omitted count; the default `all`
retains the additional images in 15 multi-instance groups. Eight sampled groups
therefore contain at least 48 images. Seeded group sampling is reproducible.
Output directories must be empty to protect previous annotations and caches.
Dataset and model files are not committed to Git.

`prepare` emits images, a labeled manifest, a source-blind annotation template,
and source-blind contact sheets. Do not inspect the labeled manifest while
annotating. Complete every image's annotation status before scoring. Images with
no suitable structure remain explicitly `ineligible`, with a reason.

Open `plane_reproj/annotate.html` in a browser, select the prepared `images`
folder, and export `annotations.json` into the sample directory. Existing JSON can
be imported to resume. The page stays local and does not upload images.

An eligible annotation has the following format (coordinates in the prepared image):

```json
{
  "id": "image_id",
  "status": "eligible",
  "reason": "wall-ceiling junction",
  "edges": [{
    "edge": [[100, 30], [100, 220]],
    "regions": [
      [[20, 40], [80, 40], [80, 200], [20, 200]],
      [[120, 40], [220, 40], [220, 200], [120, 200]]
    ]
  }]
}
```

Choose polygons entirely within the two physical planar surfaces. Avoid textured
patterns mistaken for folds, objects covering the face, silhouettes, curved
surfaces, tiny faces, and extremely short edges. Do not use depth predictions to
select polygons. These annotations require visual review; the model does not
infer physical adjacency automatically.

Install inference dependencies and obtain the pinned model assets:

Set `DEPTH_MODEL_DIR` to the local depth-model directory and `GEOCALIB_WEIGHTS`
to the local GeoCalib v1.0 weight file.

```bash
python -m pip install -r plane_reproj/requirements-inference.txt
: "${DEPTH_MODEL_DIR:?Set DEPTH_MODEL_DIR to your local depth-model directory}"
: "${GEOCALIB_WEIGHTS:?Set GEOCALIB_WEIGHTS to your local GeoCalib weight file}"
hf download depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf \
  --revision 8078d68a9c75a972131914f6afd0c1723be0da7f \
  --local-dir "$DEPTH_MODEL_DIR"
python -m plane_reproj.infer --sample results/plane_reprojection_indoor_train_sample \
  --depth-model "$DEPTH_MODEL_DIR" \
  --geocalib-weights "$GEOCALIB_WEIGHTS"
python -m plane_reproj.run --sample results/plane_reprojection_indoor_train_sample \
  --annotations results/plane_reprojection_indoor_train_sample/annotations.json \
  --output results/plane_reprojection_indoor_train_sample/primary
python -m plane_reproj.evaluate \
  --scores results/plane_reprojection_indoor_train_sample/primary/scores.jsonl \
  --output results/plane_reprojection_indoor_train_sample/primary
```

Inference is resumable and source-label independent. The optional `--intrinsics`
argument accepts calibrated K matrices keyed by image ID. `--nominal-focal` is an
explicit approximate fallback, never silently used in place of GeoCalib.

For focal sensitivity, rerun `run` with `--focal-scale 0.8` and `1.2` into separate
directories. Hold depth and annotations fixed. These are diagnostics, not parameters
to tune using detection labels.

## Interpretation

The retained results are the [full-dataset experiment](../results/intersection_reproj/REPORT_ZH.md)
and its [split-specific tables](../results/intersection_reproj/REPORT_ZH.md).

`scores.jsonl` retains all images, including records with no score. For the shared
course protocol, `protocol_evaluate.py` compares each generator with all scored
real images, averages the five AUROCs equally, and resamples caption groups 1,000
times. It exports every test row to CSV; an undefined score stays blank. Run it
with `python -m plane_reproj.protocol_evaluate --scores
results/intersection_reproj/test/scores.jsonl --output results/intersection_reproj/protocol_evaluation`.

The earlier matched-caption analysis in `evaluate.py` is retained for historical
pilot work only. The full-run report replaces those metrics. Because the original
run exposed all splits and did not document val-based selection, its corrected
test metrics are retrospective and cannot serve as an untouched confirmatory
test. A future confirmatory result requires a new independent test set.

The checkout initially contained only the project README and a collinearity spec;
the older depth–normal pipeline and its score files were absent. Consequently this
implementation does not claim a comparison/fusion with those unavailable scores
or held-out-generator improvement. Those require the independent score table and
caption-disjoint development/test data. Small-sample pilot AUROC is exploratory.

## General planar corners and full-dataset experiment

The 2026-12-03 extension includes intersections of cabinet, counter and other
furniture faces as well as room surfaces. It still scores a visible edge shared
by two planar faces; arbitrary curved corners and isolated two-dimensional
vertices are outside the method.

For the full dataset, `candidates.py` uses RGB line segments and two narrow
strips to propose edges without source-label or depth-based selection. Every
candidate is saved before inference. The old geometric checks are retained,
with an extra depth-discontinuity heuristic; image scores use the median of
all accepted edges. **Automatic candidates are not verified physical corners.**
Their computational coverage must not be described as corner-detection accuracy
or directly compared with manual coverage as a pure change in structure scope.

Run from the repository root with the inference dependencies installed:

```bash
python -m plane_reproj.full_experiment --root "$DATASET_ROOT" \
  --output results/intersection_reproj --prepare-only
OPENBLAS_NUM_THREADS=1 python -m plane_reproj.full_experiment \
  --root "$DATASET_ROOT" --output results/intersection_reproj --resume-prepared \
  --depth-model "$DEPTH_MODEL_DIR" \
  --geocalib-weights "$GEOCALIB_WEIGHTS" --device cuda --threads 4
python -m plane_reproj.report_full \
  --output results/intersection_reproj --root "$DATASET_ROOT" --verify-cache
```

The full runner references the original JPEGs without making another image
copy. It preserves every source/instance and split, records rejected images,
caches depth and intrinsics by image/model configuration, and resumes previously
saved scores. Use the same dependencies and parameters when resuming; frozen
candidate hashes and configuration are checked. `--limit` is for smoke testing
only; `completion.json` marks such runs as incomplete full-dataset experiments.
The inference environment and exact versions for the saved run are recorded in
[`results/intersection_reproj/experiment.json`](../results/intersection_reproj/experiment.json),
under `documents["_historical/execution_provenance.json"]`.

Each split stores `manifest.jsonl`, `candidates.jsonl`, `scores.jsonl`, `depth/`,
`metrics.json`, `settings.json` and diagnostic overlays. The report command
checks complete record coverage, image hashes, score aggregation, and optionally
all caches before writing `validation.json` and `REPORT_ZH.md`. The random
review IDs are fixed before looking at individual outcomes. Green overlays
show RGB candidate edges, cyan shows sampled strips, and red shows intersections
reprojected from fitted planes; green is not ground truth in this experiment.
Each overlay shows only the first accepted candidate in RGB-length order for
readability; all candidate coordinates and fitted lines remain in `scores.jsonl`.

See the [experiment overview](../results/intersection_reproj/REPORT_ZH.md)
and [protocol audit and full tables](../results/intersection_reproj/REPORT_ZH.md). The original
run reported all three splits and has no recorded val-based selection; test is
already exposed. Its replacement metrics are retrospective, not confirmatory.

## Reuse and sources

Project 4's `parta.py:compute_H` and `partb.py:RANSAC_homography` were reviewed.
The sample/consensus/refit pattern was adapted for 3D planes; a 2D homography solver
cannot directly replace a 3D plane fit. No unrelated panorama code was copied.

- MS COCOAI dataset
- Depth Anything V2 Metric Indoor Small model
- GeoCalib
