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

| Module | Purpose |
|---|---|
| `dataset.py` | Full download, SHA-256 verification, metadata audit, caption sampling |
| `geometry.py` | Back-projection, robust plane fitting, intersections and scores |
| `infer.py` | Frozen Depth Anything V2 Metric Indoor Small + GeoCalib inference |
| `run.py` | Annotation-based batch scoring, rejection reasons and overlays |
| `evaluate.py` | Per-source coverage, matched-caption AUROC and bootstrap |
| `synthetic.py` | Controlled geometry/noise/position-error experiments |
| `annotate.html` | Local source-blind RGB annotation tool |
| `PROTOCOL.md` | Parameters and analysis choices fixed before real-data scoring |

The three-plane intersection function is supplied and unit-tested as an extension;
the primary image experiment uses two-plane edges.

## Run from the repository root

Python 3.11+ is required. Install the basic dependencies for data and geometry:

```bash
python -m pip install -r plane_reprojection/requirements.txt
python -m unittest discover -s tests -v
python -m plane_reprojection.synthetic --output results/plane_reprojection_synthetic
python -m plane_reprojection.dataset download --root ../data/MS_COCOAI
python -m plane_reprojection.dataset audit --root ../data/MS_COCOAI --output results/dataset_audit.json
python -m plane_reprojection.dataset prepare --root ../data/MS_COCOAI --output results/plane_reprojection_pilot --groups 8
```

The downloader pins the dataset revision and checks every Parquet against the
publisher's SHA-256. An interrupted `.part` download can be resumed. The complete
17-shard download is 7,509,031,418 bytes; all splits are retained locally, while
only train/validation are sampled for the pilot. Dataset and model files are not
committed to Git.

`prepare` emits images, a labeled manifest, a source-blind annotation template,
and source-blind contact sheets. Do not inspect the labeled manifest while
annotating. Complete every image's annotation status before scoring. Images with
no suitable structure remain explicitly `ineligible`, with a reason.

Open `plane_reprojection/annotate.html` in a browser, select the prepared `images`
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

```bash
python -m pip install -r plane_reprojection/requirements-inference.txt
hf download depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf \
  --revision 8078d68a9c75a972131914f6afd0c1723be0da7f \
  --local-dir ../models/depth-anything-v2-metric-indoor-small
curl -L --fail https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar \
  -o ../models/geocalib-pinhole.tar
python -m plane_reprojection.infer --sample results/plane_reprojection_pilot \
  --depth-model ../models/depth-anything-v2-metric-indoor-small \
  --geocalib-weights ../models/geocalib-pinhole.tar
python -m plane_reprojection.run --sample results/plane_reprojection_pilot \
  --annotations results/plane_reprojection_pilot/annotations.json \
  --output results/plane_reprojection_pilot/primary
python -m plane_reprojection.evaluate \
  --scores results/plane_reprojection_pilot/primary/scores.jsonl \
  --output results/plane_reprojection_pilot/primary
```

Inference is resumable and source-label independent. The optional `--intrinsics`
argument accepts calibrated K matrices keyed by image ID. `--nominal-focal` is an
explicit approximate fallback, never silently used in place of GeoCalib.

For focal sensitivity, rerun `run` with `--focal-scale 0.8` and `1.2` into separate
directories. Hold depth and annotations fixed. These are diagnostics, not parameters
to tune using detection labels.

## Interpretation

The completed 48-image pilot produced 15 RGB-eligible images and 13 valid scores.
Only one real image passed the geometry checks, leaving one matched caption for
each of four generators and none for DALL-E 3. The resulting singleton AUROC
values are not evidence of detection performance. See
[`EXPERIMENT_REPORT_ZH.md`](../results/plane_reprojection_pilot/EXPERIMENT_REPORT_ZH.md)
for the outcome and limitations, and
[`primary/REPORT.md`](../results/plane_reprojection_pilot/primary/REPORT.md) for tables.

`scores.jsonl` retains all sampled images, including missing structures and quality
rejections. `metrics.json` and `REPORT.md` report each generator on matched captions
with both real and generated scores. The image-only sharpness baseline uses the
same pairs. Bootstrap resamples whole caption pairs; singleton groups have no CI.

The checkout initially contained only the project README and a collinearity spec;
the older depth–normal pipeline and its score files were absent. Consequently this
implementation does not claim a comparison/fusion with those unavailable scores
or held-out-generator improvement. Those require the independent score table and
caption-disjoint development/test data. Small-sample pilot AUROC is exploratory.

## Reuse and sources

Project 4's `parta.py:compute_H` and `partb.py:RANSAC_homography` were reviewed.
The sample/consensus/refit pattern was adapted for 3D planes; a 2D homography solver
cannot directly replace a 3D plane fit. No unrelated panorama code was copied.

- [MS COCOAI dataset](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset)
- [Depth model](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)
- [GeoCalib](https://github.com/cvg/GeoCalib)
