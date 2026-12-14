"""Per-image scoring, Sec 5, plus the end-to-end per-object pipeline
(the `image_features` pseudocode in Sec 3/6).

Deviation (DEVIATIONS.md): Sec 4.2's ALS/Huber prior-fitting pass is
deferred to v2. `SAME_CLASS_LOGSTD` below is a fixed placeholder standing
in for the fitted same-class sigma, not a measured value.
"""
import numpy as np

from .geometry import unit, vertical_vp, horizon_line, horizon_point_on_line, \
    camera_height_ratio, log_height_and_variance
from .priors import prior_logmean_logstd
from .contact import filter_floor_standing

SIGMA_PX = 3.0
SAME_CLASS_LOGSTD = 0.05  # placeholder, see module docstring


def weighted_median(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum = np.cumsum(weights)
    cutoff = cum[-1] / 2.0
    idx = int(np.searchsorted(cum, cutoff))
    idx = min(idx, len(values) - 1)
    return float(values[idx])


def build_objects(detections, K, g, gravity_uncertainty_rad, sigma_px=SIGMA_PX):
    """Sec 2/3 pipeline for one image's detections -> list of per-object dicts."""
    vz = vertical_vp(K, g)
    lh = horizon_line(K, g)
    kept = filter_floor_standing(detections, lh, vz, image_shape=detections[0]["mask"].shape
                                  if detections else (0, 0))
    sigma_hz = gravity_uncertainty_rad * np.linalg.norm(K[:2, :2].diagonal())  # rad -> approx px
    objs = []
    for det, b, t in kept:
        c = horizon_point_on_line(b, vz, lh)
        if c is None:
            continue
        direction = unit(t - b)
        if direction is None:
            continue
        ratio = camera_height_ratio(b, t, c, vz, direction)
        if ratio is None:
            continue
        prior_logmean, prior_logstd = prior_logmean_logstd(det["cls"])
        log_h, var = log_height_and_variance(
            prior_logmean, prior_logstd, ratio, b, t, c, direction, sigma_px, sigma_hz)
        objs.append({
            "cls": det["cls"], "det_score": det["score"],
            "logH": log_h, "var": var, "b": b.tolist(), "t": t.tolist(), "c": c.tolist(),
        })
    return objs, vz, lh


def image_score(objs):
    n = len(objs)
    if n < 2:
        return {"N": n, "abstain": True}

    log_hs = np.array([o["logH"] for o in objs])
    variances = np.array([o["var"] for o in objs])
    weights = 1.0 / variances

    mu = weighted_median(log_hs, weights)
    chi2_nu = float(np.sum((log_hs - mu) ** 2 / variances) / (n - 1))
    robust_chi2 = float(np.median((log_hs - mu) ** 2 / variances))

    by_cls = {}
    for o in objs:
        by_cls.setdefault(o["cls"], []).append(o["logH"])
    same_class_terms = []
    for cls, vals in by_cls.items():
        if len(vals) < 2:
            continue
        vals = np.array(vals)
        m = np.median(vals)
        same_class_terms.extend(((vals - m) ** 2 / SAME_CLASS_LOGSTD ** 2).tolist())
    same_class_dispersion = float(np.mean(same_class_terms)) if same_class_terms else None

    max_pairwise = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(log_hs[i] - log_hs[j]) / np.sqrt(variances[i] + variances[j])
            max_pairwise = max(max_pairwise, float(d))

    return {
        "N": n,
        "abstain": False,
        "mu_logH": float(mu),
        "camera_height_m": float(np.exp(mu)),
        "chi2_nu": chi2_nu,
        "chi2_nu_robust": robust_chi2,
        "same_class_dispersion": same_class_dispersion,
        "max_pairwise_discrepancy": max_pairwise,
        "mean_det_score": float(np.mean([o["det_score"] for o in objs])),
        "classes": sorted(by_cls.keys()),
    }
