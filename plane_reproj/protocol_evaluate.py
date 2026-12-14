"""Evaluate per-image scores under the shared course protocol.

This is separate from ``evaluate.py``'s exploratory matched-caption analysis.
It compares each generator with every scored real image in a split and uses a
caption-cluster bootstrap so multi-instance groups do not become independent
bootstrap units.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import SOURCES
from .evaluate import auc


def _finite_score(row):
    value = row.get("score")
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _validate_rows(rows):
    if not rows:
        raise ValueError("empty_score_file")
    splits = {row.get("split") for row in rows}
    if len(splits) != 1 or None in splits:
        raise ValueError("evaluate_one_named_split_at_a_time")

    seen = set()
    grouped = defaultdict(lambda: defaultdict(list))
    missing = defaultdict(int)
    for row in rows:
        group = row.get("caption_group", row.get("caption_id"))
        source = row.get("source")
        instance = int(row.get("instance", 0))
        if not group or source not in SOURCES or instance < 0:
            raise ValueError("invalid_group_source_or_instance")
        expected_label = int(source != "real")
        if int(row.get("label", expected_label)) != expected_label:
            raise ValueError("label_source_mismatch")
        key = (group, source, instance)
        if key in seen:
            raise ValueError("duplicate_source_instance_within_caption")
        seen.add(key)
        grouped[group]
        value = _finite_score(row)
        if value is None:
            missing[source] += 1
        else:
            grouped[group][source].append(value)

    return next(iter(splits)), grouped, dict(missing), len(rows)


def _bootstrap_sample(grouped, groups, source, counts):
    real_parts, generated_parts = [], []
    for group, count in zip(groups, counts):
        if not count:
            continue
        values = grouped[group]
        if values.get("real"):
            real_parts.append(np.tile(values["real"], count))
        if values.get(source):
            generated_parts.append(np.tile(values[source], count))
    real = np.concatenate(real_parts) if real_parts else np.asarray([], dtype=float)
    generated = (
        np.concatenate(generated_parts)
        if generated_parts
        else np.asarray([], dtype=float)
    )
    return real, generated


def evaluate_protocol(rows, iterations=1000, seed=180):
    """Compute all-real-vs-generator AUROCs and caption-group percentile CIs."""
    if iterations < 1:
        raise ValueError("bootstrap_iterations_must_be_positive")
    split, grouped, missing, total_rows = _validate_rows(rows)
    groups = sorted(grouped)
    if not groups:
        raise ValueError("no_scored_caption_groups")

    values = {source: [] for source in SOURCES}
    for members in grouped.values():
        for source, scores in members.items():
            values[source].extend(scores)
    real = np.asarray(values["real"], dtype=float)
    if not len(real):
        raise ValueError("no_scored_real_images")

    by_generator = {}
    point_aucs = []
    for source in SOURCES[1:]:
        generated = np.asarray(values[source], dtype=float)
        point = auc(real, generated)
        if point is not None:
            point_aucs.append(point)
        by_generator[source] = {
            "auroc": point,
            "real_images": len(real),
            "generated_images": len(generated),
            "unscored_real_images": missing.get("real", 0),
            "unscored_generated_images": missing.get(source, 0),
        }

    rng = np.random.default_rng(seed)
    bootstrap_by_generator = {source: [] for source in SOURCES[1:]}
    bootstrap_pooled = []
    for _ in range(iterations):
        sampled = rng.integers(0, len(groups), size=len(groups))
        counts = np.bincount(sampled, minlength=len(groups))
        replicate_aucs = []
        for source in SOURCES[1:]:
            boot_real, boot_generated = _bootstrap_sample(
                grouped, groups, source, counts
            )
            value = auc(boot_real, boot_generated)
            if value is not None:
                bootstrap_by_generator[source].append(value)
                replicate_aucs.append(value)
        if len(replicate_aucs) == len(SOURCES) - 1:
            bootstrap_pooled.append(float(np.mean(replicate_aucs)))

    for source, samples in bootstrap_by_generator.items():
        by_generator[source]["ci95"] = (
            np.quantile(samples, [0.025, 0.975]).tolist() if samples else None
        )
        by_generator[source]["valid_bootstrap_resamples"] = len(samples)

    pooled = {
        # The shared pooled metric is defined only when all five generator
        # comparisons exist.  Sparse cues therefore report an explicit missing
        # pooled AUROC rather than averaging an incomplete subset.
        "auroc": float(np.mean(point_aucs)) if len(point_aucs) == len(SOURCES) - 1 else None,
        "definition": "arithmetic mean of the five per-generator AUROCs",
        "ci95": (
            np.quantile(bootstrap_pooled, [0.025, 0.975]).tolist()
            if bootstrap_pooled and len(point_aucs) == len(SOURCES) - 1
            else None
        ),
        "valid_bootstrap_resamples": len(bootstrap_pooled),
    }
    scored_rows = sum(len(scores) for members in grouped.values() for scores in members.values())
    return {
        "split": split,
        "total_images": total_rows,
        "scored_images": scored_rows,
        "unscored_images": total_rows - scored_rows,
        "score_coverage": scored_rows / total_rows,
        "caption_groups_in_split": len(groups),
        "caption_groups_with_scores": sum(bool(members) for members in grouped.values()),
        "unscored_by_source": {source: missing.get(source, 0) for source in SOURCES},
        "positive_class": "generated",
        "score_direction": "higher predicts generated",
        "comparison": "each generator against all scored real images in this split",
        "bootstrap_unit": "caption group; all scored image instances in a sampled group are retained",
        "bootstrap_iterations": iterations,
        "bootstrap_seed": seed,
        "per_generator": by_generator,
        "pooled": pooled,
    }


def export_score_csv(rows, path):
    """Write all image records; blank score cells mean that no score exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["caption_group", "source", "instance", "score"],
        )
        writer.writeheader()
        for row in rows:
            value = _finite_score(row)
            writer.writerow(
                {
                    "caption_group": row.get("caption_group", row.get("caption_id")),
                    "source": row["source"],
                    "instance": int(row.get("instance", 0)),
                    "score": "" if value is None else format(value, ".17g"),
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=180)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.scores.read_text().splitlines()]
    result = evaluate_protocol(rows, args.bootstrap, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    export_score_csv(rows, args.output / f"{result['split']}_scores.csv")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
