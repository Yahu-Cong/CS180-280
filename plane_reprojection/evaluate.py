"""Matched-caption AUROC, caption bootstrap, coverage, and image-only control."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from .dataset import SOURCES


def auc(real, generated):
    real,generated=np.asarray(real),np.asarray(generated)
    if not len(real) or not len(generated): return None
    difference=generated[:,None]-real[None,:]
    return float(np.mean((difference>0)+.5*(difference==0)))


def matched_metric(real,generated,iterations=2000,seed=180):
    """Resample caption pairs, preserving real/generated pairing within each draw."""
    real,generated=np.asarray(real),np.asarray(generated)
    if not len(real): return {"auroc":None,"ci95":None,"caption_groups":0}
    rng=np.random.default_rng(seed)
    boot=[auc(real[idx],generated[idx]) for idx in rng.integers(0,len(real),(iterations,len(real)))]
    return {"auroc":auc(real,generated),"ci95":np.quantile(boot,[.025,.975]).tolist() if len(real)>1 else None,
            "caption_groups":len(real),"median_real":float(np.median(real)),
            "median_generated":float(np.median(generated)),
            "median_paired_difference":float(np.median(generated-real)),
            "paired_win_fraction":float(np.mean((generated>real)+.5*(generated==real)))}


def summarize(rows,iterations=2000):
    coverage={}
    for source in SOURCES:
        subset=[r for r in rows if r["source"]==source]
        usable=sum(r["status"]=="ok" for r in subset)
        coverage[source]={"total":len(subset),"annotated_eligible":sum(r["annotation_status"]=="eligible" for r in subset),
                          "scored":usable,"coverage":usable/len(subset) if subset else None,
                          "status_counts":dict(Counter(r["status"] for r in subset))}
    groups=defaultdict(dict)
    for r in rows:
        if r["source"] in groups[r["caption_id"]]: raise ValueError("duplicate_source_within_caption")
        groups[r["caption_id"]][r["source"]]=r
    comparisons={}
    for source in SOURCES[1:]:
        pairs=[(g["real"],g[source]) for g in groups.values() if "real" in g and source in g
               and g["real"]["status"]==g[source]["status"]=="ok"]
        comparisons[source]={key:matched_metric([r[key] for r,f in pairs],[f[key] for r,f in pairs],iterations)
                             for key in ["score","image_sharpness"]}
        comparisons[source]["caption_ids"]=[r["caption_id"] for r,f in pairs]
    return {"coverage":coverage,"matched_comparisons":comparisons,"bootstrap_iterations":iterations,
            "bootstrap_unit":"caption group","direction":"higher score predicts generated; never flipped",
            "image_baseline":"log(1+1000*mean(discrete_laplacian(gray)^2)); same scored pairs; no training"}


def plot_results(rows,result,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    rng=np.random.default_rng(180)
    for i,source in enumerate(SOURCES):
        scores=[r["score"] for r in rows if r["source"]==source and r["status"]=="ok"]
        axes[0].scatter(i+rng.uniform(-.13,.13,len(scores)),scores,s=28,alpha=.8)
        if scores: axes[0].plot([i-.2,i+.2],[np.median(scores)]*2,color="black",linewidth=2)
    axes[0].set(xticks=range(6),xticklabels=SOURCES,ylabel="Median edge distance / image diagonal",title="Individual scores and medians")
    eligible=[result["coverage"][s]["annotated_eligible"] for s in SOURCES]
    scored=[result["coverage"][s]["scored"] for s in SOURCES]
    x=np.arange(6)
    axes[1].bar(x-.18,eligible,.36,label="Annotated eligible")
    axes[1].bar(x+.18,scored,.36,label="Passed geometry checks")
    axes[1].set(xticks=x,xticklabels=SOURCES,ylabel="Number of images",title="Coverage (all sampled images retained)")
    axes[1].legend(fontsize=8)
    for ax in axes: ax.tick_params(axis="x",rotation=30)
    fig.suptitle("MS COCOAI plane-intersection pilot — exploratory sample")
    fig.savefig(path,dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bootstrap",type=int,default=2000)
    args=p.parse_args()
    rows=[json.loads(l) for l in args.scores.read_text().splitlines()]
    result=summarize(rows,args.bootstrap)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    lines=["# Plane-intersection reprojection pilot", "",
           "Exploratory sample; higher error was declared to predict generated images before scoring.",
           "The image-only sharpness control is evaluated on exactly the same matched caption pairs.",
           "Confidence intervals resample captions, not individual images. Very small groups cannot establish detection performance.","",
           "| Source | Sampled | Annotated eligible | Scored | Coverage |",
           "|---|---:|---:|---:|---:|"]
    for s,c in result["coverage"].items():
        lines.append(f'| {s} | {c["total"]} | {c["annotated_eligible"]} | {c["scored"]} | {c["coverage"]:.1%} |')
    lines += ["","| Generator | Matched captions | Geometry AUROC [95% CI] | Sharpness AUROC | Median real / generated error |",
              "|---|---:|---|---:|---|"]
    for s,c in result["matched_comparisons"].items():
        m,b=c["score"],c["image_sharpness"]
        if m["auroc"] is None:
            lines.append(f"| {s} | 0 | N/A | N/A | N/A |")
        else:
            ci="N/A" if m["ci95"] is None else f'{m["ci95"][0]:.3f}, {m["ci95"][1]:.3f}'
            lines.append(f'| {s} | {m["caption_groups"]} | {m["auroc"]:.3f} [{ci}] | {b["auroc"]:.3f} | {m["median_real"]:.5f} / {m["median_generated"]:.5f} |')
    lines += ["","## Interpretation limits","",
              "Eligibility was judged from RGB before inspecting depth or scores, with source labels omitted from contact sheets.",
              "This is agent-assisted visual annotation, not independently reviewed human ground truth. Image appearance can still reveal its source.",
              "Depth and calibration are frozen model estimates, not ground truth. The tested signal includes their errors.",
              "Ineligible and geometrically rejected images remain in scores.jsonl and coverage denominators.",
              "The image baseline is a simple artifact control, not a state-of-the-art detector.",
              "The checkout contains no existing depth–normal scores or implementation; a fusion/held-out-generator claim is not made by this pilot.",
              "No parameters or score direction were selected using these source labels.",""]
    (args.output/"REPORT.md").write_text("\n".join(lines))
    plot_results(rows,result,args.output/"scores_and_coverage.png")
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
