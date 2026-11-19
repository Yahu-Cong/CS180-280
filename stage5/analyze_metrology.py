"""Coverage + AUROC analysis on results.jsonl. Mirrors stage4's
analyze_coco_matched.py pattern but for this method's score fields.
"""
import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from ohc.eval import grouped_bootstrap_auc


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def coverage_table(records):
    by_gen = {}
    for r in records:
        gen = r["generator"]
        by_gen.setdefault(gen, {"total": 0, "scored": 0, "error": 0})
        by_gen[gen]["total"] += 1
        if r.get("error"):
            by_gen[gen]["error"] += 1
        elif not r.get("abstain", True):
            by_gen[gen]["scored"] += 1
    return by_gen


def run_auroc(records, score_key):
    scored = [r for r in records if not r.get("abstain", True) and score_key in r]
    for r in scored:
        r["is_generated"] = 0 if r["generator"] == "real" else 1
    overall_pos = [r for r in scored if r["generator"] != "real"]
    reals = [r for r in scored if r["generator"] == "real"]

    print(f"\n=== {score_key} ===")
    print(f"scored (N>=2): {len(scored)} / {len(records)}")
    if len(reals) == 0 or len(overall_pos) == 0:
        print("  insufficient scored real or generated examples; skipping AUROC")
        return
    pooled = reals + overall_pos
    point, lo, hi = grouped_bootstrap_auc(pooled, score_key)
    print(f"pooled AUROC: {point:.3f} (95% CI {lo:.3f}-{hi:.3f})  n={len(pooled)}")

    for gen in sorted(set(r["generator"] for r in overall_pos)):
        subset = reals + [r for r in overall_pos if r["generator"] == gen]
        if len(subset) < 10:
            continue
        p, l, h = grouped_bootstrap_auc(subset, score_key)
        print(f"  {gen:12s} AUROC {p:.3f} (CI {l:.3f}-{h:.3f})  n={len(subset)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    records = load(args.results)

    print("=== coverage ===")
    cov = coverage_table(records)
    for gen, stats in sorted(cov.items()):
        pct = 100.0 * stats["scored"] / stats["total"] if stats["total"] else 0
        print(f"{gen:12s} scored {stats['scored']:5d} / {stats['total']:5d} ({pct:.1f}%)  errors={stats['error']}")
    total_scored = sum(s["scored"] for s in cov.values())
    total = sum(s["total"] for s in cov.values())
    print(f"{'TOTAL':12s} scored {total_scored:5d} / {total:5d} ({100.0*total_scored/total:.1f}%)")

    for key in ["chi2_nu", "chi2_nu_robust", "max_pairwise_discrepancy"]:
        run_auroc(records, key)

    # confound check: does N alone (object count, no geometry) predict label?
    print("\n=== confound check: raw object count N (all records, no abstain filter) ===")
    for r in records:
        r["is_generated"] = 0 if r["generator"] == "real" else 1
        r["N"] = r.get("N", 0)
    reals = [r for r in records if r["generator"] == "real" and "error" not in r]
    pos = [r for r in records if r["generator"] != "real" and "error" not in r]
    pooled = reals + pos
    point, lo, hi = grouped_bootstrap_auc(pooled, "N")
    print(f"pooled AUROC (N): {point:.3f} (95% CI {lo:.3f}-{hi:.3f})  n={len(pooled)}")
    for gen in sorted(set(r["generator"] for r in pos)):
        subset = reals + [r for r in pos if r["generator"] == gen]
        p, l, h = grouped_bootstrap_auc(subset, "N")
        print(f"  {gen:12s} AUROC {p:.3f} (CI {l:.3f}-{h:.3f})  n={len(subset)}")


if __name__ == "__main__":
    main()
