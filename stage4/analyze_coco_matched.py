"""Analysis for the COCO-matched collinearity pilot: AUROC + bootstrap CI
(pooled and per-generator), the mandatory confound check (spec Sec 6: report
AUROC for raw num_candidate_pairs/num_lines alongside the geometric residual),
and the missing-score fraction (spec Sec 5's coverage concern).
"""
import argparse
import json

from matched_metrics import matched_summary


def load_records(jsonl_path):
    with open(jsonl_path) as f:
        return [json.loads(line) for line in f]


def summarize(records, score_field, label, require_residual=True):
    if require_residual:
        scored = [r for r in records if "status" not in r]
        missing = [r for r in records if "status" in r]
    else:
        scored = [r for r in records if score_field in r]
        missing = [r for r in records if score_field not in r]
    for r in scored:
        r["score"] = r[score_field]

    print(f"\n=== {label} (score field: {score_field}) ===")
    print(f"scored: {len(scored)}  missing (insufficient_structure): {len(missing)} "
          f"({100 * len(missing) / len(records):.1f}%)")

    summary = matched_summary(scored)
    print(f"pooled AUROC: {summary['pooled_auroc']:.3f} "
          f"(95% CI {summary['pooled_auroc_ci95'][0]:.3f}-{summary['pooled_auroc_ci95'][1]:.3f})")
    for g, stats in summary["per_generator"].items():
        print(f"  {g:12s} AUROC {stats['auroc']:.3f} "
              f"(CI {stats['auroc_ci95'][0]:.3f}-{stats['auroc_ci95'][1]:.3f})  "
              f"n_groups={stats['n_caption_groups']}  "
              f"paired_mean_diff={stats['paired_mean_diff']:+.3f}  "
              f"frac_generated_higher={stats['paired_frac_generated_higher']:.2f}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    args = parser.parse_args()

    records = load_records(args.results)

    by_generator_missing = {}
    for r in records:
        if "status" in r:
            by_generator_missing.setdefault(r["generator"], 0)
            by_generator_missing[r["generator"]] += 1
    if by_generator_missing:
        print("insufficient_structure counts by source:", by_generator_missing)

    summarize(records, "mean_score", "primary: mean residual")
    summarize(records, "median_score", "secondary: median residual")
    summarize(records, "best_score", "secondary: best-pair residual")
    summarize(records, "num_pairs", "confound check: raw candidate-pair count", require_residual=False)
    summarize(records, "num_lines", "confound check: raw line count", require_residual=False)


if __name__ == "__main__":
    main()
