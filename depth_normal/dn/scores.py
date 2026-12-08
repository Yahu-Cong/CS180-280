"""Hand-built per-image scores from the disagreement map E (no training).

Two scores, both over every valid pixel (no edge mask): the mean of E, and the mean of the pixels whose E is
above the image's median (the top half).
Higher score = more likely generated (no sign is fitted).
"""
import numpy as np


def raw_scores(E, valid):
    """E: (H, W) disagreement, valid: (H, W) bool. Returns {"mean": ..., "mean_above_median": ...}."""
    e = E[valid].astype(np.float64)
    above = e[e > np.median(e)]
    return {"mean": float(e.mean()), "mean_above_median": float(above.mean() if len(above) else e.mean())}
