"""AUROC + caption-group-preserving bootstrap, self-contained reimplementation
of the same API shape stage4 used (that module lives on a different branch,
not importable from here; rewritten fresh rather than cross-branch imported).
"""
import numpy as np


def auroc(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def bootstrap_auc(labels, scores, replicates=2000, seed=180):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(labels)
    vals = []
    for _ in range(replicates):
        idx = rng.integers(0, n, size=n)
        a = auroc(labels[idx], scores[idx])
        if not np.isnan(a):
            vals.append(a)
    vals = np.array(vals)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def grouped_bootstrap_auc(records, score_key, group_key="caption_id",
                           label_key="is_generated", replicates=2000, seed=180):
    """Resample whole caption groups (real + its generated matches together)
    rather than individual rows, so matched-pair structure survives the
    bootstrap. Mirrors stage4/matched_metrics.py's approach."""
    groups = {}
    for r in records:
        groups.setdefault(r[group_key], []).append(r)
    group_ids = list(groups.keys())
    rng = np.random.default_rng(seed)
    n = len(group_ids)
    vals = []
    for _ in range(replicates):
        sampled_ids = rng.choice(group_ids, size=n, replace=True)
        rows = [r for gid in sampled_ids for r in groups[gid]]
        labels = [r[label_key] for r in rows]
        scores = [r[score_key] for r in rows]
        a = auroc(labels, scores)
        if not np.isnan(a):
            vals.append(a)
    point = auroc([r[label_key] for r in records], [r[score_key] for r in records])
    if len(vals) == 0:
        return point, float("nan"), float("nan")
    vals = np.array(vals)
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
