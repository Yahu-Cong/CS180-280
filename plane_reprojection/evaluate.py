"""Matched-caption AUROC, caption bootstrap, coverage, and image-only control."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .dataset import SOURCES


def auc(real, generated):
    # 分数越大越倾向生成图；AUROC 是生成分数高于实拍分数的两两比较比例。
    # 任意一类缺失时没有可计算的 AUROC，返回 None 而不是 0。
    real, generated = np.asarray(real), np.asarray(generated)
    if not len(real) or not len(generated):
        return None

    # 在排序的实拍分数中查找较小值及相等值的数量，与全组合比较完全等价。
    # 不构造 N×M 矩阵，使全量数据上的 2,000 次 bootstrap 保持可计算。
    ordered = np.sort(real)
    left = np.searchsorted(ordered, generated, side="left")
    right = np.searchsorted(ordered, generated, side="right")
    return float(np.mean((left + right) * 0.5 / len(real)))


def matched_metric(real, generated, iterations=2000, seed=180):
    """Resample caption pairs, preserving real/generated pairing within each draw."""
    real, generated = np.asarray(real), np.asarray(generated)
    if not len(real):
        return {"auroc": None, "ci95": None, "caption_groups": 0}

    rng = np.random.default_rng(seed)
    # real/generated 的相同下标来自同一 caption；重采样共享下标以保留配对关系。
    boot = [
        auc(real[idx], generated[idx])
        for idx in rng.integers(0, len(real), (iterations, len(real)))
    ]

    return {
        "auroc": auc(real, generated),
        # 只有一个 caption 时 bootstrap 无法反映组间变异，故不报告置信区间。
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist() if len(real) > 1 else None,
        "caption_groups": len(real),
        "median_real": float(np.median(real)),
        "median_generated": float(np.median(generated)),
        "median_paired_difference": float(np.median(generated - real)),
        "paired_win_fraction": float(
            np.mean((generated > real) + 0.5 * (generated == real))
        ),
    }


def summarize(rows, iterations=2000):
    # 每次只报告一个数据划分，避免把开发集与测试集混成一个指标。
    if len({r["split"] for r in rows if "split" in r}) > 1:
        raise ValueError("evaluate_one_split_at_a_time")
    # 覆盖率的分母包括所有抽取图像；不能先删掉失败样本再统计。
    coverage = {}
    for source in SOURCES:
        subset = [r for r in rows if r["source"] == source]
        usable = sum(r["status"] == "ok" for r in subset)
        coverage[source] = {
            "total": len(subset),
            "annotated_eligible": sum(
                r["annotation_status"] == "eligible" for r in subset
            ),
            "scored": usable,
            "coverage": usable / len(subset) if subset else None,
            "status_counts": dict(Counter(r["status"] for r in subset)),
        }

    instances = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in rows:
        # 同组同来源可以有不同实例，但同一实例只能计入一次；旧数据默认实例 0。
        key = (r["caption_id"], r["source"], r.get("instance", 0))
        if key in seen:
            raise ValueError("duplicate_source_instance_within_caption")
        seen.add(key)
        if r["status"] == "ok":
            instances[r["caption_id"]][r["source"]].append(r)

    # 先在 caption/来源内部取中位数，让多实例组不会在组间比较中获得额外权重。
    # 清晰度对照使用完全相同的可评分图像，避免由样本集合不同造成虚假优势。
    groups = {}
    for caption_id, sources in instances.items():
        groups[caption_id] = {
            source: {
                "caption_id": caption_id,
                **{key: float(np.median([r[key] for r in members]))
                   for key in ["score", "image_sharpness"]},
            }
            for source, members in sources.items()
        }

    comparisons = {}
    for source in SOURCES[1:]:
        # 每个生成器只与同 caption 下也有有效分数的实拍图比较；无配对就报空值。
        pairs = [
            (g["real"], g[source])
            for g in groups.values()
            if "real" in g
            and source in g
        ]
        comparisons[source] = {
            key: matched_metric(
                [r[key] for r, f in pairs], [f[key] for r, f in pairs], iterations
            )
            for key in ["score", "image_sharpness"]
        }
        comparisons[source]["caption_ids"] = [r["caption_id"] for r, f in pairs]

    return {
        "coverage": coverage,
        "matched_comparisons": comparisons,
        "bootstrap_iterations": iterations,
        "bootstrap_unit": "caption group",
        "within_caption_aggregation": "median of scored instances per source; coverage counts every image",
        "direction": "higher score predicts generated; never flipped",
        "image_baseline": "log(1+1000*mean(discrete_laplacian(gray)^2)); same scored pairs; no training",
    }


def plot_results(rows, result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

    rng = np.random.default_rng(180)
    for i, source in enumerate(SOURCES):
        scores = [
            r["score"] for r in rows if r["source"] == source and r["status"] == "ok"
        ]
        # 横向随机偏移只用于避免点重叠，不改变纵轴上的实际分数。
        axes[0].scatter(
            i + rng.uniform(-0.13, 0.13, len(scores)), scores, s=28, alpha=0.8
        )
        if scores:
            axes[0].plot(
                [i - 0.2, i + 0.2], [np.median(scores)] * 2, color="black", linewidth=2
            )

    axes[0].set(
        xticks=range(6),
        xticklabels=SOURCES,
        ylabel="Median edge distance / image diagonal",
        title="Individual scores and medians",
    )

    # 将 RGB 标注可用数与最终评分数并列，区分结构不足和几何质量检查的影响。
    eligible = [result["coverage"][s]["annotated_eligible"] for s in SOURCES]
    scored = [result["coverage"][s]["scored"] for s in SOURCES]
    x = np.arange(6)
    automatic = "annotation_semantics" in result
    axes[1].bar(x - 0.18, eligible, 0.36, label="RGB candidates" if automatic else "Annotated eligible")
    axes[1].bar(x + 0.18, scored, 0.36, label="Passed geometry checks")
    axes[1].set(
        xticks=x,
        xticklabels=SOURCES,
        ylabel="Number of images",
        title="Coverage (all sampled images retained)",
    )
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("MS COCOAI automatic edge candidates — exploratory" if automatic
                 else "MS COCOAI plane-intersection pilot — exploratory sample")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.scores.read_text().splitlines()]
    result = summarize(rows, args.bootstrap)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# Plane-intersection reprojection pilot",
        "",
        "Exploratory sample; higher error was declared to predict generated images before scoring.",
        "The image-only sharpness control is evaluated on exactly the same matched caption pairs.",
        "Confidence intervals resample captions, not individual images. Very small groups cannot establish detection performance.",
        "Multiple scored instances of a source within one caption are reduced to their median; coverage still counts all images.",
        "",
        "| Source | Sampled | Annotated eligible | Scored | Coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, c in result["coverage"].items():
        lines.append(
            f'| {s} | {c["total"]} | {c["annotated_eligible"]} | {c["scored"]} | {c["coverage"]:.1%} |'
        )

    lines += [
        "",
        "| Generator | Matched captions | Geometry AUROC [95% CI] | Sharpness AUROC | Median real / generated error |",
        "|---|---:|---|---:|---|",
    ]
    for s, c in result["matched_comparisons"].items():
        m, b = c["score"], c["image_sharpness"]
        if m["auroc"] is None:
            lines.append(f"| {s} | 0 | N/A | N/A | N/A |")
        else:
            ci = (
                "N/A"
                if m["ci95"] is None
                else f'{m["ci95"][0]:.3f}, {m["ci95"][1]:.3f}'
            )
            lines.append(
                f'| {s} | {m["caption_groups"]} | {m["auroc"]:.3f} [{ci}] | {b["auroc"]:.3f} | {m["median_real"]:.5f} / {m["median_generated"]:.5f} |'
            )

    lines += [
        "",
        "## Interpretation limits",
        "",
        "Eligibility was judged from RGB before inspecting depth or scores, with source labels omitted from contact sheets.",
        "This is agent-assisted visual annotation, not independently reviewed human ground truth. Image appearance can still reveal its source.",
        "Depth and calibration are frozen model estimates, not ground truth. The tested signal includes their errors.",
        "Ineligible and geometrically rejected images remain in scores.jsonl and coverage denominators.",
        "The image baseline is a simple artifact control, not a state-of-the-art detector.",
        "The checkout contains no existing depth–normal scores or implementation; a fusion/held-out-generator claim is not made by this pilot.",
        "No parameters or score direction were selected using these source labels.",
        "",
    ]

    (args.output / "REPORT.md").write_text("\n".join(lines))
    plot_results(rows, result, args.output / "scores_and_coverage.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
