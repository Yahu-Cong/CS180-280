"""Filters and base/top point extraction, Sec 3 Steps 3-4."""
import numpy as np

from .geometry import unit
from .priors import FLOOR_STANDING_CLASSES

WALL_MOUNTED_EXCLUDE = {"tv", "clock", "microwave", "sink"}


def _signed_eval(line, p):
    a, b, c = line
    return (a * p[0] + b * p[1] + c) / (np.hypot(a, b) + 1e-12)


def floor_side_sign(lh, image_shape):
    h, w = image_shape
    val = _signed_eval(lh, (w / 2.0, h - 1.0))
    return 1.0 if val >= 0 else -1.0


def base_and_top(mask, vz):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None, None
    y_max, y_min = int(ys.max()), int(ys.min())
    band = ys >= y_max - 2
    b = np.array([float(np.median(xs[band])), float(y_max)])

    vx, vy, vw = vz
    if abs(vw) < 1e-6:
        direction = unit(np.array([vx, vy]))
    else:
        direction = unit(np.array([vx / vw, vy / vw]) - b)
    if direction is None or abs(direction[1]) < 1e-9:
        top_xs = xs[ys == y_min]
        return b, np.array([float(np.median(top_xs)), float(y_min)])

    best = None
    for y in range(y_min, y_max + 1):
        row_xs = xs[ys == y]
        if len(row_xs) == 0:
            continue
        t = (y - b[1]) / direction[1]
        x_pred = b[0] + t * direction[0]
        idx = int(np.argmin(np.abs(row_xs - x_pred)))
        if abs(row_xs[idx] - x_pred) <= 5:
            best = (float(row_xs[idx]), float(y))
            break  # topmost feasible row along the true vertical
    if best is None:
        top_xs = xs[ys == y_min]
        best = (float(np.median(top_xs)), float(y_min))
    return b, np.array(best)


def base_occluded(mask, others_masks_and_bottom, band_px=5, overlap_frac_thresh=0.3):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return True
    h, w = mask.shape
    y_max = int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    band_y0, band_y1 = y_max + 1, min(h, y_max + 1 + band_px)
    if band_y0 >= band_y1:
        return False
    band = np.zeros((h, w), dtype=bool)
    band[band_y0:band_y1, x_min:x_max + 1] = True
    band_count = int(band.sum())
    if band_count == 0:
        return False
    overlapped = 0
    for other_mask, other_bottom in others_masks_and_bottom:
        if other_bottom <= y_max:
            continue
        overlapped += int(np.logical_and(band, other_mask).sum())
    return (overlapped / band_count) > overlap_frac_thresh


def is_standing_person(mask, bbox, min_aspect=2.0):
    x1, y1, x2, y2 = bbox
    w, h = (x2 - x1), (y2 - y1)
    if w <= 0:
        return False
    return (h / w) >= min_aspect


def _mask_iou(mask_a, mask_b):
    inter = np.logical_and(mask_a, mask_b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(mask_a, mask_b).sum()
    return inter / union


def _mask_iomin(mask_a, mask_b):
    """Intersection over the smaller mask's area. Catches the case plain
    IoU misses: the same physical object detected twice where one mask has
    leaked/over-segmented into the background, so it's ~2x the other's
    area and their *symmetric* IoU falls under the 0.5 dedup threshold even
    though the smaller mask sits almost entirely inside the larger one
    (confirmed on real data: iomin ~0.99-1.0 while IoU was 0.45-0.47).
    """
    inter = np.logical_and(mask_a, mask_b).sum()
    if inter == 0:
        return 0.0
    min_area = min(mask_a.sum(), mask_b.sum())
    return inter / min_area if min_area else 0.0


def deduplicate_same_class(detections, iou_thresh=0.5, iomin_thresh=0.8):
    """YOLO's NMS operates per-class but can still leave two overlapping
    boxes for the same physical object (confirmed on real data: a toilet
    detected twice at IoU ~0.5-0.7, not merged by the default NMS IoU
    threshold of 0.7). Two such "objects" trivially agree on implied camera
    height (they're the same object), which fakes a low-dispersion /
    "looks real" score. Collapse same-class, high-IoU-or-containment pairs
    to the higher-confidence detection before scoring. The iomin check is
    needed on top of plain IoU: when one of the two duplicate masks has
    leaked into the background (see DEVIATIONS.md item 10), its area is
    much larger than the other's, dropping symmetric IoU below 0.5 even
    though one mask nearly fully contains the other. Documented as a
    discovered bug fix in DEVIATIONS.md, not a result-driven tuning choice.
    """
    by_cls = {}
    for det in detections:
        by_cls.setdefault(det["cls"], []).append(det)
    kept = []
    for cls, dets in by_cls.items():
        dets = sorted(dets, key=lambda d: -d["score"])
        survivors = []
        for det in dets:
            if any(_mask_iou(det["mask"], s["mask"]) > iou_thresh
                   or _mask_iomin(det["mask"], s["mask"]) > iomin_thresh
                   for s in survivors):
                continue
            survivors.append(det)
        kept.extend(survivors)
    return kept


def filter_floor_standing(detections, lh, vz, image_shape,
                           min_mask_height_px=16, border_margin_px=2,
                           horizon_margin_px=15, min_person_aspect=2.0,
                           dedup_iou_thresh=0.5, max_mask_height_frac=0.8):
    """Returns list of (detection, b, t) for instances passing all Sec 3
    filters. `min_mask_height_px` halved from the spec's 32px because our
    images are 256x256 (half the spec's assumed working resolution) --
    documented in DEVIATIONS.md.

    `max_mask_height_frac` rejects a mask spanning more than 80% of the
    image's height. Found via qualitative inspection (DEVIATIONS.md item
    10): YOLOv8s-seg occasionally merges a floor-standing object's mask
    with an adjacent, similarly-colored background surface (a bathroom
    stall divider, a wall panel), producing one connected mask with no
    internal gap that spans nearly the whole frame. The resulting "top"
    point lands on the background, not the object, corrupting its implied
    height. A real single-object photo essentially never fills >80% of the
    frame's height this way; this threshold sits in the gap between the
    merge-failure cases (>=0.8) and the legitimate ones (<=0.72) observed
    on real data.
    """
    h, w = image_shape
    sign = floor_side_sign(lh, image_shape)
    detections = deduplicate_same_class(detections, dedup_iou_thresh)

    kept_meta = []
    for det in detections:
        if det["cls"] not in FLOOR_STANDING_CLASSES or det["cls"] in WALL_MOUNTED_EXCLUDE:
            continue
        mask = det["mask"]
        ys, xs = np.where(mask)
        if len(ys) == 0:
            continue
        y_min, y_max = int(ys.min()), int(ys.max())
        if y_min <= border_margin_px or y_max >= h - 1 - border_margin_px:
            continue
        if (y_max - y_min) < min_mask_height_px:
            continue
        if (y_max - y_min) > max_mask_height_frac * h:
            continue
        if det["cls"] == "person" and not is_standing_person(mask, det["bbox"], min_person_aspect):
            continue
        kept_meta.append((det, y_max))

    out = []
    for det, y_max in kept_meta:
        others = [(d["mask"], ym) for d, ym in kept_meta if d is not det]
        if base_occluded(det["mask"], others):
            continue
        b, t = base_and_top(det["mask"], vz)
        if b is None or t is None:
            continue
        if sign * _signed_eval(lh, b) < horizon_margin_px:
            continue
        out.append((det, b, t))
    return out
