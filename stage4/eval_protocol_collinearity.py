"""Re-evaluate the already-scored collinearity-across-occluders results
against the team's shared evaluation_protocol/EvaluationProtocol.md: fixed
caption-hash train/val/test split, pooled AUROC = mean of the 5
per-generator AUROCs (not a concatenated pool), 1000-resample caption-group
bootstrap. Does not retune anything -- scores come straight from
results.jsonl, computed under the hyperparameters already frozen in
PROTOCOL_COLLINEARITY.md before this split existed. The results.jsonl's own
`split` field is the *original COCO* train/validation label, not the
protocol's split -- the protocol explicitly says not to use it, so it is
ignored here and the caption-hash split is recomputed from the manifest,
same as stage5/eval_protocol_metrology.py.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict

import numpy as np


def norm_caption(caption):
    return re.sub(r"\s+", " ", caption.strip().lower())


def bucket(caption):
    h = hashlib.sha1(("split_v1|" + norm_caption(caption)).encode()).hexdigest()
    return int(h, 16) % 100


def split_name(b):
    if b < 70:
        return "train"
    if b < 85:
        return "val"
    return "test"


def load_caption_groups(manifest_path):
    with open(manifest_path, newline="") as f:
        rows = list(csv.DictReader(f))
    cap_to_split = {}
    caption_id_to_cap = {}
    for r in rows:
        cap = norm_caption(r["caption"])
        caption_id_to_cap[r["caption_id"]] = cap
        if cap not in cap_to_split:
            cap_to_split[cap] = split_name(bucket(cap))
    return cap_to_split, caption_id_to_cap


def auroc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        return None
    diff = positive[:, None] - negative[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def per_generator_aurocs(records, score_key, generators):
    reals = [r[score_key] for r in records if r["generator"] == "real"]
    out = {}
    for g in generators:
        gens = [r[score_key] for r in records if r["generator"] == g]
        labels = [0] * len(reals) + [1] * len(gens)
        scores = reals + gens
        out[g] = auroc(labels, scores)
    return out


def pooled_from_per_gen(per_gen):
    vals = [v for v in per_gen.values() if v is not None]
    return float(np.mean(vals)) if vals else None


def bootstrap(records_by_group, group_ids, score_key, generators, replicates=1000, seed=180):
    rng = np.random.default_rng(seed)
    per_gen_samples = {g: [] for g in generators}
    pooled_samples = []
    for _ in range(replicates):
        sample_ids = rng.choice(group_ids, len(group_ids), replace=True)
        pool = []
        for gid in sample_ids:
            pool.extend(records_by_group[gid])
        per_gen = per_generator_aurocs(pool, score_key, generators)
        for g, v in per_gen.items():
            if v is not None:
                per_gen_samples[g].append(v)
        pooled = pooled_from_per_gen(per_gen)
        if pooled is not None:
            pooled_samples.append(pooled)

    def ci(vals):
        if not vals:
            return (float("nan"), float("nan"))
        return tuple(np.percentile(vals, [2.5, 97.5]).tolist())

    return {g: ci(v) for g, v in per_gen_samples.items()}, ci(pooled_samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--score-key", default="mean_score")
    args = parser.parse_args()

    cap_to_split, caption_id_to_cap = load_caption_groups(args.manifest)
    generators = ["dalle3", "midjourney", "sd21", "sd3", "sdxl"]

    records = [json.loads(l) for l in open(args.results)]
    for r in records:
        cap = caption_id_to_cap.get(r["caption_id"])
        r["_split"] = cap_to_split.get(cap, "unknown")
        r["_group"] = cap

    groups_per_split = defaultdict(set)
    for r in records:
        groups_per_split[r["_split"]].add(r["_group"])
    print("=== split sanity check (caption groups) ===")
    for s in ["train", "val", "test"]:
        print(f"  {s}: {len(groups_per_split[s])} groups (protocol: "
              f"{{'train': 999, 'val': 207, 'test': 218}}[{s!r}])")
    print()

    for split in ["val", "test"]:
        split_records = [r for r in records if r["_split"] == split]
        total = len(split_records)
        # unlike stage5, there's no "abstain" field -- rows missing the
        # score key are the 7 "insufficient_structure" statuses.
        scored = [r for r in split_records if args.score_key in r]
        print(f"=== {split} split: coverage ===")
        cov_by_gen = defaultdict(lambda: [0, 0])
        for r in split_records:
            cov_by_gen[r["generator"]][1] += 1
        for r in scored:
            cov_by_gen[r["generator"]][0] += 1
        for g in sorted(cov_by_gen):
            s, t = cov_by_gen[g]
            print(f"  {g:12s} scored {s:4d} / {t:4d} ({100.0*s/t:.1f}%)" if t else f"  {g:12s} 0/0")
        print(f"  TOTAL scored {len(scored)} / {total} "
              f"({100.0*len(scored)/total:.1f}%)" if total else "  TOTAL 0/0")

        per_gen = per_generator_aurocs(scored, args.score_key, generators)
        pooled = pooled_from_per_gen(per_gen)

        records_by_group = defaultdict(list)
        for r in scored:
            records_by_group[r["_group"]].append(r)
        group_ids = list({r["_group"] for r in scored})

        per_gen_ci, pooled_ci = bootstrap(records_by_group, group_ids, args.score_key, generators)

        print(f"\n=== {split} split: {args.score_key} AUROC "
              f"(pooled = mean of 5 per-generator AUROCs, per protocol) ===")
        print(f"  pooled: {pooled if pooled is not None else float('nan'):.3f} "
              f"(95% CI {pooled_ci[0]:.3f}-{pooled_ci[1]:.3f})")
        for g in generators:
            v = per_gen[g]
            lo, hi = per_gen_ci[g]
            n_g = sum(1 for r in scored if r["generator"] == g)
            n_real = sum(1 for r in scored if r["generator"] == "real")
            if v is None:
                print(f"    {g:12s} insufficient scored examples (n_real={n_real}, n_gen={n_g})")
            else:
                print(f"    {g:12s} {v:.3f} (CI {lo:.3f}-{hi:.3f})  n_real={n_real} n_gen={n_g}")
        print()

        # also report the confound (num_lines) on the same split/bootstrap,
        # since REPORT.md's confound numbers were pooled over the full
        # dataset, not this held-out split.
        per_gen_lines = per_generator_aurocs(scored, "num_lines", generators)
        pooled_lines = pooled_from_per_gen(per_gen_lines)
        per_gen_lines_ci, pooled_lines_ci = bootstrap(records_by_group, group_ids, "num_lines", generators)
        print(f"=== {split} split: num_lines AUROC (confound baseline, no geometry) ===")
        print(f"  pooled: {pooled_lines if pooled_lines is not None else float('nan'):.3f} "
              f"(95% CI {pooled_lines_ci[0]:.3f}-{pooled_lines_ci[1]:.3f})")
        for g in generators:
            v = per_gen_lines[g]
            lo, hi = per_gen_lines_ci[g]
            if v is not None:
                print(f"    {g:12s} {v:.3f} (CI {lo:.3f}-{hi:.3f})")
        print()


if __name__ == "__main__":
    main()
