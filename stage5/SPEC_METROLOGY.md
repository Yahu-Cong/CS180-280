# Spec: Single-View-Metrology Object-Height Consistency

Candidate method #2/#3/#4 for 3D-cue AI-generated image detection on indoor MS COCOAI.
Status: draft spec, 2026-11-19.

---

## 1. Summary

**Claim.** In a real photo, every object standing on the floor, together with one horizon line and one vertical vanishing point, implies the same camera height (up to how much that object class varies in real height). A generator can draw each object at a locally plausible size without the set being consistent with one camera. So the implied camera heights should scatter more in generated images.

**Score.** For each image: detect floor-standing objects with known typical heights, compute the camera height each one implies, and measure the dispersion of those estimates relative to the dispersion expected from object-height priors and pixel noise. Higher dispersion means more likely generated.

**Why it fits this project.**
- Indoor scenes are full of standardized furniture and fixtures (dining tables, chairs, counters, toilets, refrigerators, doors, people).
- It reuses the cached GeoCalib output (K and gravity give the horizon and vertical VP for free) and the existing LSD/RANSAC vertical VP as a cross-check.
- It is a within-image relative test. Whatever camera quirks a real COCO photo has (crop, tilt, phone wide angle) apply to all objects in that image, which is the best structural defense against the reversed effect seen in Method 1 and the VP work.
- It uses a different modality (object recognition + scale priors) from Method 1 (dense learned depth/normals) and the VP work (line angles). It tests scale, which neither of those tests.

**Honest scope note.** "Near-universal coverage" is optimistic. The method needs at least two valid floor-standing objects with visible floor contact and visible top. Close-up COCO shots (a cat on a bed, a laptop on a desk) will not qualify. Measuring coverage per generator is the first milestone (section 9), and the method must abstain rather than guess when it does not apply.

---

## 2. Geometry

### 2.1 Horizon and vertical VP from cached calibration

GeoCalib gives intrinsics K and the gravity direction g (unit vector, camera frame). The floor is the plane perpendicular to g.

```latex
\mathbf{v}_z = K\,\mathbf{g} \qquad\qquad \mathbf{l}_h = K^{-\top}\,\mathbf{g}
```

`v_z` is the vertical vanishing point (homogeneous, may be at or near infinity). `l_h` is the horizon, the vanishing line of every plane perpendicular to gravity. The horizon is also the image of the horizontal plane at camera height, which is what makes camera height measurable.

Cross-check: the vertical VP from the LSD + RANSAC Manhattan fit. Record the angular disagreement between the two as a per-image quality feature.

### 2.2 Camera height from one object (Criminisi cross-ratio)

Take an object standing on the floor. Let `b` be its floor contact point and `t` its top, both on the same vertical line, which passes through `v_z`. Let `c` be where that vertical line meets the horizon. The four collinear image points correspond to 3D heights:

| image point | 3D height |
|---|---|
| b (base) | 0 |
| t (top) | h (object height) |
| c (on horizon) | H (camera height) |
| v_z (vertical VP) | infinity |

Cross-ratio is preserved under perspective, which gives (Criminisi, Reid, Zisserman 2000):

```latex
\frac{h}{H} = \frac{d(t,b)\; d(c,v_z)}{d(c,b)\; d(t,v_z)}
\qquad\Longrightarrow\qquad
H = h \cdot \frac{d(c,b)\; d(t,v_z)}{d(t,b)\; d(c,v_z)}
```

Use signed distances along the line so objects taller than the camera (top above the horizon, e.g. a refrigerator or door) are handled correctly. With zero camera tilt, `v_z` is at infinity, the last ratio is 1, and this reduces to the Hoiem, Efros, Hebert (2006) form `H = h (v_b - v_0) / (v_b - v_t)` with image rows measured downward.

This is exact under a pinhole model for any tilt and roll, and it does not depend on focal length or object depth. That independence matters: the score does not inherit GeoCalib's focal-length errors except through the horizon and `v_z` positions.

### 2.3 Numerically safe evaluation

`v_z` is often near infinity. Do not dehomogenize it. With finite points `p`, `q` and homogeneous `v = (v_x, v_y, v_w)`:

```latex
\frac{d(t,v_z)}{d(c,v_z)} = \frac{\lVert v_w\,t - (v_x, v_y) \rVert}{\lVert v_w\,c - (v_x, v_y) \rVert}
```

The `|v_w|` factor cancels, and the ratio goes to 1 as `v_w` goes to 0. Compute `c` as the intersection of the line `b x v_z` with `l_h` (homogeneous cross products).

### 2.4 Error model (log space)

Work with `log H` so multiplicative errors become additive and the class prior is a simple offset. For object `i` of class `k`:

```latex
\log H_i = \log \hat{h}_k + \log\!\frac{d(c,b)\,d(t,v_z)}{d(t,b)\,d(c,v_z)}
```

First-order variance:

```latex
\sigma_i^2 \approx \sigma_k^2 + \sigma_{px}^2\!\left(\frac{1}{d(c,b)^2} + \frac{1}{d(t,b)^2}\right) + \frac{\sigma_{hz}^2}{d(c,b)^2}
```

- `σ_k`: log-std of real heights within class k (prior spread).
- `σ_px`: pixel error of the contact and top points, about 2 to 4 px after resizing.
- `σ_hz`: horizon position error in px (from GeoCalib's uncertainty output if available, else from the GeoCalib vs LSD disagreement, else a constant).

Objects whose base sits close to the horizon (far away, `d(c,b)` small) get large variance and low weight automatically.

**Important sensitivity.** A horizon error does not shift all estimates equally: it moves `log H_i` by roughly `δ / d(c,b)`, which differs per object. So horizon error inflates dispersion in real images too. That is why `σ_hz` is in the model and why the GeoCalib vs LSD disagreement is a feature.

---

## 3. Pipeline

```
image
  │
  ├─► [0] normalize: common short side (e.g. 512), JPEG re-encode generated images at COCO-like quality
  │
  ├─► [1] camera: cached GeoCalib K, g ──► horizon l_h, vertical VP v_z
  │         └─ cached LSD/RANSAC vertical VP ──► disagreement feature
  │
  ├─► [2] instance segmentation (COCO classes; optional open-vocab for doors/counters)
  │
  ├─► [3] filter to floor-standing, untruncated, unoccluded-base instances of prior classes
  │
  ├─► [4] per instance: base point b, top point t on the line through b and v_z
  │
  ├─► [5] per instance: H_i via cross-ratio, σ_i via error model
  │
  └─► [6] per image: robust center, normalized dispersion, same-class dispersion, abstain flag
```

### Step 0. Normalize
Resize every image to a common short side and re-encode generated images as JPEG at quality similar to COCO (estimate COCO's quality from its quantization tables). Detection confidence and mask quality depend on both, and this removes the most obvious confound.

### Step 1. Camera
Load K and g from the Method 1 cache. Compute `l_h` and `v_z` (2.1). Load the LSD vertical VP if the VP pipeline found one; store the angle between `K^{-1} v_z` from both sources.

### Step 2. Instance segmentation
- **Default (COCO classes, cheap):** Mask R-CNN (Detectron2) or a YOLO segmentation model pretrained on COCO. Keep score >= 0.5.
- **Optional extension (open vocabulary):** Grounding DINO or OWLv2 boxes for "door", "kitchen counter", "cabinet", "bathroom vanity", then SAM masks. Doors are the single best reference object (very standardized height) but are not a COCO class.
- Cache results per image: class, score, bbox, mask (RLE).

### Step 3. Filter
Keep an instance only if all of these hold:
1. Class is in the prior table (section 4) and is floor-standing. Exclude wall-mounted or counter-top classes (tv, clock, microwave, sink) from the default set.
2. Mask does not touch the bottom or top image border (truncated objects give wrong `b` or `t`).
3. Base is not occluded: the band of pixels just below the mask's lowest row is not covered by another instance mask with a higher bottom row (e.g. a chair behind a table). Simple heuristic: reject if more than 30% of the 5 px band below the mask overlaps another mask.
4. Mask height >= 32 px after resizing.
5. Base is below the horizon by at least some margin (e.g. `d(c,b) >= 15 px`). Objects at or above the horizon cannot be standing on a floor below the camera.
6. For `person`: keep only standing people. Use a keypoint model if available (ankles below hips below shoulders, roughly vertical) or an aspect-ratio heuristic (height/width >= 2.0).

### Step 4. Base and top points
1. Take the mask's lowest pixels. Let `b` be the median x of the bottom-most 3 px rows of the mask at that row (approximate floor contact under the object's center).
2. Form the line `L = b x v_z`.
3. Let `t` be the mask pixel nearest to `L` that is farthest from `b` toward `v_z`'s side (i.e. the object's top along the true vertical, not the image vertical). In practice: rasterize `L`, intersect with the mask, take the extreme point.
4. For tables and counters, the "top" is the tabletop edge, which the mask top already gives. For chairs, it is the backrest top. Make sure the priors match these definitions.

### Step 5. Per-object camera height
Compute `H_i` with the cross-ratio formula (2.2, 2.3) and `σ_i` with the error model (2.4). Store everything per object.

### Step 6. Per-image features
See section 5.

### Pseudocode

```python
def image_features(img_id):
    K, g = geocalib_cache[img_id]
    vz = K @ g                       # homogeneous
    lh = np.linalg.inv(K).T @ g      # homogeneous line
    objs = []
    for inst in detections[img_id]:
        if not passes_filters(inst, lh, vz):
            continue
        b, t = base_and_top(inst.mask, vz)
        c = intersect(cross(h(b), vz), lh)       # point on horizon
        ratio = dist(c, b) / dist(t, b) * ratio_to_vp(t, c, vz)   # signed
        if ratio <= 0:
            continue
        logH = PRIOR_LOGMEAN[inst.cls] + np.log(ratio)
        var = PRIOR_LOGSTD[inst.cls]**2 \
              + SIG_PX**2 * (1/dist(c, b)**2 + 1/dist(t, b)**2) \
              + SIG_HZ**2 / dist(c, b)**2
        objs.append((inst.cls, logH, var))
    return score(objs)               # section 5
```

---

## 4. Reference objects and height priors

Heights are in meters, measured from floor to the top edge that the mask top will hit. The numbers below are approximate from common furniture and building conventions, not verified against a source. Treat them only as initialization; section 4.2 replaces them with priors fitted on real training images.

| Class | Source | Top edge measured | Mean h (m) | Rough spread | Notes |
|---|---|---|---|---|---|
| door | open-vocab | top of door leaf or frame | 2.03 | small | Best reference when present. Frame vs leaf ambiguity. |
| kitchen counter | open-vocab | countertop edge | 0.91 | small | Needs visible floor contact (toe kick). Often occluded. |
| dining table | COCO | tabletop | 0.75 | small | Legs often occluded by chairs; base filter matters. |
| refrigerator | COCO | top of unit | 1.75 | medium | Often truncated or recessed into cabinets. |
| oven | COCO | cooktop or backguard | 0.91 to 1.1 | medium | Backguard ambiguity; consider cooktop only. |
| toilet | COCO | tank lid | 0.75 | small to medium | Common in bathrooms; good reference. |
| person (standing) | COCO | head top | 1.70 | ~5% | Hoiem et al. used people as the main reference. |
| chair | COCO | backrest top | 0.90 | large | Many styles. Same-class pairs are more useful than the absolute value. |
| couch | COCO | back cushion top | 0.85 | large | |
| bed | COCO | headboard or mattress | 0.6 to 1.5 | very large | Default: exclude, or use only in same-class comparisons. |

### 4.1 Same-class pairs are the strongest signal
Matching chairs around a dining table, or two identical nightstands, are usually the same model. Their implied camera heights should agree to within pixel noise, with almost no prior spread. Give same-class pairs their own feature (section 5) with `σ_k` replaced by a small within-set spread (fitted, see 4.2).

### 4.2 Fitting priors from real images (recommended)
Hand priors bake in assumptions. Fit them instead, on the real-image training split only:

For each valid object `j` in real image `i`, define the measured log ratio:

```latex
r_{ij} = \log\!\frac{d(t,b)\,d(c,v_z)}{d(c,b)\,d(t,v_z)} = \log h_{k(j)} - \log H_i + \varepsilon_{ij}
```

Solve for per-class log heights `log h_k` and per-image log camera heights `log H_i` by alternating weighted least squares (or a robust Huber loss), fixing the gauge with `person = 1.70 m` or `door = 2.03 m`. This is the same idea as Hoiem et al.'s joint inference of camera height and object sizes. The per-class residual variance gives `σ_k`. Fit a separate within-image same-class variance `σ_k,same`.

Fit on real images only, then freeze. Generated images are scored against priors they never influenced.

---

## 5. Scoring

For an image with `N` valid objects, weights `w_i = 1 / σ_i²`:

1. **Center:** `μ = weighted median of log H_i`.
2. **Normalized dispersion (primary score):** reduced chi-square

```latex
\chi^2_\nu = \frac{1}{N-1}\sum_{i=1}^{N} \frac{(\log H_i - \mu)^2}{\sigma_i^2}
```

   Under the null (a real photo whose priors and error model are right), this is about 1. Higher means less consistent. Use a robust version too (median of squared normalized residuals) because one bad mask can dominate.
3. **Same-class dispersion:** the same statistic restricted to groups of 2+ objects of the same class, using `σ_k,same`. Likely the sharpest feature where present.
4. **Max pairwise discrepancy:** `max_ij |log H_i - log H_j| / sqrt(σ_i² + σ_j²)`.
5. **Absolute camera height `exp(μ)`:** secondary only. Generated images may cluster at a canonical eye level, but this is exactly the kind of absolute, prior-matching test that reversed for Method 1. Report it, do not rely on it.
6. **Quality features:** `N`, GeoCalib vs LSD vertical disagreement, mean detection score.
7. **Abstain** when `N < 2`. Report the score on the applicable subset and, separately, on the full set with an abstain indicator for fusion.

For final fusion with the other methods: logistic regression on all method scores plus missing-cue indicators, as already planned.

---

## 6. Implementation

### Components and reuse

| Piece | Tool | Reuse | Compute |
|---|---|---|---|
| K, gravity | GeoCalib | cached from Method 1 | ~0 |
| Vertical VP cross-check | OpenCV LSD + RANSAC | cached from VP work | ~0 |
| Instance masks (COCO) | Detectron2 Mask R-CNN R50-FPN, or a YOLO-seg model | new | one pass, free-tier GPU (Colab T4) or CPU overnight |
| Doors, counters (optional) | Grounding DINO or OWLv2 + SAM | new | heavier GPU pass; run on a subset first |
| Keypoints for standing people (optional) | Detectron2 keypoint R-CNN | new | small |
| Metrology, priors, scoring | numpy, scipy | new | CPU, seconds for the full set |

No new data. Expected cost per full run is well within the $1-2 pilot budget on a free or cheap GPU tier, and the metrology itself is CPU.

### Module layout

```
ohc/
  camera.py      # load K, g; horizon, v_z; LSD cross-check
  detect.py      # run segmentation; cache to parquet (img_id, cls, score, bbox, rle)
  geometry.py    # homogeneous helpers, signed distances, cross-ratio, safe VP ratio
  contact.py     # filters, base/top extraction
  priors.py      # hand table; ALS/Huber fit on real train split
  score.py       # per-image features
  eval.py        # AUC, per-generator, coverage, ablations
  viz.py         # overlay: per-object implied H, horizon, v_z direction
tests/
  test_geometry.py   # synthetic scenes with known H
```

### Per-object record

`img_id, generator, cls, det_score, b_x, b_y, t_x, t_y, d_cb, d_tb, ratio, logH, sigma, flags`

### Tests before touching real data
1. **Synthetic projection test.** Build random scenes in code: a pinhole camera at known height H with random tilt and roll, vertical sticks of known heights on the floor. Project to get `b`, `t`, `l_h`, `v_z`. The recovered `H` must match to floating-point precision. Then add pixel noise and check that the empirical spread matches the error model.
2. **Degenerate cases.** Zero tilt (`v_z` at infinity), object taller than the camera, base near the horizon.
3. **Real-image sanity.** On ~100 real images, overlay per-object `H` estimates. Most real indoor photos should give 1.0 to 1.8 m. Inspect outliers to tune filters.

---

## 7. Evaluation plan

### Splits
Split by caption ID, not by image, so a caption's real photo and its generated versions are never across train and test. Priors and any thresholds are fit on the real train split only.

### Metrics
- AUC on the applicable subset (`N >= 2`), overall and per generator (SD 2.1, SDXL, SD3, DALL·E 3, MJ v6).
- AUC on the full set with abstention (abstained images get the prior-mean score or are handled by the fusion model's indicator).
- Coverage: fraction of images with `N >= 2`, per generator and for real. If coverage differs a lot between real and a generator, that is a confound to report (and a weak signal in itself).
- TPR at 5% FPR.
- **Pre-register the direction** (generated = higher dispersion) and report the sign, given the reversal history.

### Confound controls
- **Object count:** `N` may differ by generator, and dispersion statistics depend on `N`. Stratify AUC by `N`, or subsample each image to a fixed `N`.
- **Class mix:** report AUC within the most common class combinations (e.g. chair + dining table).
- **Detection quality:** compare score distributions conditional on detection-score bins.
- **Resolution / JPEG:** handled in step 0; ablate with and without normalization to show it matters or not.

### Ablations
1. Horizon source: GeoCalib vs LSD vertical VP + K vs naive (horizontal line through principal point).
2. Priors: hand table vs fitted.
3. Feature: overall `χ²_ν` vs same-class only vs max pairwise.
4. With and without `person`.
5. With and without the open-vocab classes (doors, counters).

### Independence from the other methods
Spearman correlation of this score with Method 1's residual and the VP orthogonality score, on real and on generated separately. Report the AUC gain when this method is added to the fusion model.

### Reversal diagnostic
Apply camera-like perturbations to real images (random crops off-center, synthetic barrel distortion, slight rotation) and confirm the dispersion score barely moves. If it moves a lot, the method is sensitive to the same camera imperfections that likely drove the earlier reversals.

---

## 8. Risks and failure modes

| Risk | Effect | Mitigation |
|---|---|---|
| Prior spread dominates (chairs, couches vary a lot) | Real images also scatter; weak separation | Fitted `σ_k`; lean on same-class pairs and low-spread classes (doors, tables, counters, people) |
| Hidden floor contact (chair legs behind tables, rugs, clutter) | Wrong `b`, large errors | Occlusion filter; drop objects whose base band overlaps another mask |
| Objects not on the floor plane (platform beds, steps, objects on rugs or stools) | Systematic outliers | Robust statistics; inspect outliers early |
| Horizon error | Inflates dispersion in real images | `σ_hz` in the error model; GeoCalib vs LSD disagreement as a feature and a filter |
| Low coverage | Little statistical power, diluted headline AUC | Measure first (milestone 1); report on applicable subset; open-vocab classes to raise coverage |
| Lens distortion in real phone photos | Bent verticals near edges | Undistort if GeoCalib provides distortion; down-weight objects near image edges |
| Generators are actually good at relative scale | Null result | Still a valid finding; same-class consistency is the likeliest place a signal survives |
| Mask top includes clutter (items on a table, a lamp on a nightstand) | `t` too high | Use classes whose top is a clean edge; for tables, take the topmost long horizontal edge of the mask, optionally snapped to an LSD segment |

### Novelty statement (be careful in the write-up)
- **Established:** the geometry itself. Single view metrology (Criminisi et al. 2000) and joint camera-height and object-size estimation from detections (Hoiem et al. 2006/2008) are well known. Single view metrology has also been used forensically for measuring people's heights in surveillance footage.
- **Proposed:** using cross-object camera-height dispersion, normalized by fitted real-world priors, as an automated detector for AI-generated indoor images, with same-class consistency as a separate feature. I did not find this published, but the literature search behind this was shallow for this specific idea. Run a Google Scholar check ("camera height" OR "object height" OR "single view metrology" with "generated images" / "synthetic images" / "image forensics") before claiming novelty.
- **Prior AI-image geometry work does not test scale:** Sarkar et al. (CVPR 2024) use learned classifiers on perspective fields, line segments and shadows. Farid's paint-by-text studies check vanishing points, shadows and reflections manually.

---

## 9. Timeline (part-time, ~4 weeks)

| Week | Work | Exit criterion |
|---|---|---|
| 1 | `geometry.py` + synthetic tests; horizon and `v_z` from cache; run segmentation on all 16,452 images; coverage table per generator | Synthetic test exact; coverage known |
| 2 | Filters, base/top extraction, per-object `H`; fit priors on real train; per-image features; pilot on ~500 images with overlays | Real images give plausible `H` (mostly 1.0 to 1.8 m); filters tuned |
| 3 | Full run; AUC overall and per generator; confound controls; ablations; reversal diagnostic | Results table complete |
| 4 | Optional open-vocab doors and counters; fusion with other methods; figures; write-up | Final numbers and figures |

**Go / no-go after week 1:** if fewer than about 20% of images have `N >= 2` valid objects, add the open-vocab classes before continuing, or reconsider the method. Pick the threshold you consider worth it before seeing results.

---

## 10. References

- A. Criminisi, I. Reid, A. Zisserman. "Single View Metrology." IJCV 40(2), 2000. https://www.robots.ox.ac.uk/~vgg/publications/2000/Criminisi00/
- D. Hoiem, A. Efros, M. Hebert. "Putting Objects in Perspective." CVPR 2006; IJCV 80(1), 2008. https://dhoiem.cs.illinois.edu/publications/cvpr2006_hoiem.pdf
- R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed., 2004 (cross-ratio, vanishing lines).
- A. Veicht et al. "GeoCalib: Learning Single-image Calibration with Geometric Optimization." ECCV 2024. arXiv:2409.06704
- R. Grompone von Gioi et al. "LSD: A Fast Line Segment Detector with a False Detection Control." TPAMI 2010.
- K. He, G. Gkioxari, P. Dollár, R. Girshick. "Mask R-CNN." arXiv:1703.06870
- T.-Y. Lin et al. "Microsoft COCO: Common Objects in Context." arXiv:1405.0312
- S. Liu et al. "Grounding DINO." arXiv:2303.05499
- M. Minderer, A. Gritsenko, N. Houlsby. "Scaling Open-Vocabulary Object Detection" (OWLv2). arXiv:2306.09683
- A. Kirillov et al. "Segment Anything." arXiv:2304.02643
- A. Sarkar et al. "Shadows Don't Lie and Lines Can't Bend! Generative Models don't know Projective Geometry...for now." CVPR 2024. arXiv:2311.17138
- H. Farid. "Perspective (In)consistency of Paint by Text." arXiv:2206.14617
- H. Farid. "Lighting (In)consistency of Paint by Text." arXiv:2207.13744

Height priors in section 4 are approximate and unsourced; replace them with the fitted priors (4.2) or cite a furniture/building standard if you keep any hand values.
