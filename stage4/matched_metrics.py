"""Caption-group-preserving evaluation for the COCO-matched pilot.

Not an import from stage2/matched_metrics.py: see detection_metrics.py's note
on why -- stage2 isn't in this repo. Dedupe once it lands.
"""
import numpy as np

from detection_metrics import auroc


def _bootstrap_grouped_auroc(records, score_key, replicates=2000, seed=180):
    groups = {}
    for r in records:
        groups.setdefault(r["caption_id"], []).append(r)
    group_ids = list(groups)

    def pooled_auroc(group_subset):
        labels, scores = [], []
        for gid in group_subset:
            for r in groups[gid]:
                labels.append(0 if r["generator"] == "real" else 1)
                scores.append(r[score_key])
        return auroc(labels, scores)

    point = pooled_auroc(group_ids)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(replicates):
        sample = rng.choice(group_ids, len(group_ids), replace=True)
        try:
            estimates.append(pooled_auroc(sample))
        except ValueError:
            continue
    ci = np.percentile(estimates, [2.5, 97.5]).tolist() if estimates else [float("nan"), float("nan")]
    return point, ci


def matched_summary(records, score_key="score"):
    """records: dicts with caption_id, generator ('real' or a generator name),
    and score_key. Caller filters out unscored images first and reports the
    excluded caption groups separately (spec Sec 6's missing-score handling)."""
    generators = sorted({r["generator"] for r in records if r["generator"] != "real"})

    pooled_point, pooled_ci = _bootstrap_grouped_auroc(records, score_key)

    per_generator = {}
    for g in generators:
        subset = [r for r in records if r["generator"] in ("real", g)]
        present = {}
        for r in subset:
            present.setdefault(r["caption_id"], set()).add(r["generator"])
        complete_ids = {cid for cid, gens in present.items() if {"real", g} <= gens}
        complete = [r for r in subset if r["caption_id"] in complete_ids]

        point, ci = _bootstrap_grouped_auroc(complete, score_key)

        by_caption = {}
        for r in complete:
            by_caption.setdefault(r["caption_id"], {})[r["generator"]] = r[score_key]
        diffs = [pair[g] - pair["real"] for pair in by_caption.values() if "real" in pair and g in pair]

        per_generator[g] = {
            "auroc": point,
            "auroc_ci95": ci,
            "n_caption_groups": len(complete_ids),
            "paired_mean_diff": float(np.mean(diffs)) if diffs else float("nan"),
            "paired_frac_generated_higher": float(np.mean(np.array(diffs) > 0)) if diffs else float("nan"),
        }

    return {
        "pooled_auroc": pooled_point,
        "pooled_auroc_ci95": pooled_ci,
        "per_generator": per_generator,
    }
