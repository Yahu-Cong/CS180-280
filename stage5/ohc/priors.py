"""Height priors, Sec 4. Hand table for v1 (initialization); the ALS fit
of Sec 4.2 is a documented v2 deferral, see DEVIATIONS.md.

Deviation: the spec's table gives `oven` and `bed` as ranges, not single
values (inconsistency flagged before implementation). `oven` is resolved
to the cooktop-only reading the row's own note prefers; `bed` keeps the
spec's own "default: exclude" guidance.
"""
import numpy as np

# class -> (mean height meters, log-std, top-edge note)
HEIGHT_PRIORS_M = {
    "toilet": (0.75, 0.12),
    "refrigerator": (1.75, 0.18),
    "oven": (0.91, 0.15),
    "person": (1.70, 0.05),
    "chair": (0.90, 0.30),
    "couch": (0.85, 0.30),
    "dining table": (0.75, 0.08),
    # "bed" intentionally excluded per spec Sec 4 note (very large spread)
    # "kitchen counter"/"door" need the open-vocab detector (Sec 3, optional
    # extension); not in this v1 pass, see DEVIATIONS.md.
}

FLOOR_STANDING_CLASSES = set(HEIGHT_PRIORS_M.keys())


def prior_logmean_logstd(cls):
    mean_m, logstd = HEIGHT_PRIORS_M[cls]
    return float(np.log(mean_m)), float(logstd)
