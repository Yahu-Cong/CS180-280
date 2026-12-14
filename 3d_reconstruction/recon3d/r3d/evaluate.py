"""Copy of depth_normal/dn/evaluate.py (kept identical so recon3d runs on its own).
Protocol metrics (EvaluationProtocol.md, section 4).

Input: a DataFrame with columns caption_group, source ("real" or a generator) and score (higher = more likely
generated). Everything is computed on the rows you pass in (the test split for reported numbers).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .split import GENERATORS


def auroc(y, s):
    """AUROC of score s for labels y (1 = generated), by the rank formula; ties get average ranks."""
    y = np.asarray(y)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_generator_auroc(df):
    """AUROC of each generator's images against all real images, and the pooled value (mean of the five)."""
    real = df[df.source == "real"]
    out = {}
    for g in GENERATORS:
        d = pd.concat([real, df[df.source == g]])
        out[g] = auroc((d.source != "real").astype(int), d.score)
    out["pooled"] = float(np.nanmean([out[g] for g in GENERATORS]))
    return out


def bootstrap_ci(df, n=1000, seed=0):
    """95% percentile interval for every metric, resampling caption groups (not images) with replacement."""
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in df.groupby("caption_group")}
    names = list(groups)
    draws = []
    for _ in range(n):
        pick = rng.choice(len(names), len(names))
        sample = pd.concat([groups[names[i]] for i in pick])
        draws.append(per_generator_auroc(sample))
    draws = pd.DataFrame(draws)
    return {k: (float(np.nanpercentile(draws[k], 2.5)), float(np.nanpercentile(draws[k], 97.5))) for k in draws}


def summarize(df, n_boot=1000, seed=0):
    """Table with one row per generator plus pooled: auroc, lo, hi."""
    point = per_generator_auroc(df)
    ci = bootstrap_ci(df, n_boot, seed)
    return pd.DataFrame([dict(generator=k, auroc=point[k], lo=ci[k][0], hi=ci[k][1]) for k in point])


def operating_point(val_df, test_df, target_fpr=0.05):
    """Threshold = (1 - target_fpr) quantile of val real scores; TPR per generator and FPR on test."""
    thr = float(np.quantile(val_df[val_df.source == "real"].score, 1 - target_fpr))
    real = test_df[test_df.source == "real"]
    row = {"threshold": thr, "fpr": float((real.score > thr).mean())}
    for g in GENERATORS:
        row[f"tpr_{g}"] = float((test_df[test_df.source == g].score > thr).mean())
    return row
