"""Write the two Colab notebooks (A: probing, B: second depth model):  python colab/build_notebook.py"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# recon3d: what the 3D model looks at (Phase 3) and a second depth model (Phase 2)

**GPU: A100** (Runtime > Change runtime type > A100 GPU; turn on High-RAM if offered). **L4** also works, about 2x
slower. **T4** also works (the 3D encoder falls back to slower standard code), but expect about 3-4x the times below.

**Before running:** your Google Drive must contain a folder `cs180_colab` with `cs180_colab_bundle.zip` inside.
Then Runtime > Run all. Everything is saved to `cs180_colab/outputs` on your Drive as it goes, so if Colab
disconnects, just Run all again and it picks up where it stopped.

| Step | What it does | Time on A100 |
|---|---|---|
| Setup | installs packages, loads models | ~5 min (+1 restart the first time if asked) |
| Check | reruns Yahu's pipeline on 12 test images, compares with his saved scores | ~1 min |
| Phase 3a | where the classifier's evidence sits, over all 1,326 test images | ~15 min |
| Phase 3b | removal tests + figures on 30 images | ~5 min |
| Phase 2 | Depth Anything V2 point clouds for all 8,652 images + 220 Flux, new classifier, results | ~60 min |
"""),
    md("## Setup"),
    code("""# 1. Which GPU did Colab give us?
import subprocess
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print("GPU:", gpu or "NONE")
if not gpu:
    raise RuntimeError("No GPU. Runtime > Change runtime type > A100 GPU, then Run all again.")
if "T4" in gpu:
    print("Note: T4 works but is slow (about 3-4x the A100 times). If an L4 or A100 frees up later, switching is worth it.")"""),
    code("""# 2. Google Drive and the data bundle
from google.colab import drive
drive.mount("/content/drive")
import os, zipfile
DRIVE = "/content/drive/MyDrive/cs180_colab"
OUT = os.path.join(DRIVE, "outputs")
os.makedirs(OUT, exist_ok=True)
WORK = "/content/cs180_colab"
if not os.path.exists(os.path.join(WORK, "data", "split.csv")):
    bundle = os.path.join(DRIVE, "cs180_colab_bundle.zip")
    if not os.path.exists(bundle):
        raise FileNotFoundError(f"{bundle} not found: put cs180_colab_bundle.zip in a Drive folder named cs180_colab")
    print("unzipping (about a minute)...")
    with zipfile.ZipFile(bundle) as z:
        z.extractall("/content")
print("data ready:", sorted(os.listdir(WORK)))"""),
    code("""# 3. Packages. The 3D encoder needs torch >= 2.10; if Colab's is older this cell upgrades it ONCE and asks
#    you to restart (Runtime > Restart session, then Run all again).
import importlib.metadata as md
from packaging.version import Version
tv = md.version("torch")
print("torch", tv)
if Version(tv.split("+")[0]) < Version("2.10"):
    !pip install -q "torch>=2.10" torchvision
    raise RuntimeError("torch upgraded. Now: Runtime > Restart session, then Runtime > Run all. (Only this once.)")
!pip install -q point-transformer-v3 "git+https://github.com/microsoft/MoGe.git@925b8ed835a7a9cdb7578ba15c658a0afc969030" "git+https://github.com/cvg/GeoCalib.git" transformers pyyaml scikit-learn
if md.version("torch") != tv:
    raise RuntimeError("an install changed torch. Runtime > Restart session, then Run all again.")
print("packages ready")"""),
    code("""# 4. Load code, data tables and models
import sys
sys.path.insert(0, os.path.join(WORK, "code"))
import numpy as np, pandas as pd, torch
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import colab_lib as L
from r3d.common import load_config
from r3d.heads import fit_head, head_scores
from r3d.evaluate import summarize

cfg = load_config()
DATA = os.path.join(WORK, "data")
split = pd.read_csv(os.path.join(DATA, "split.csv"))
path_of = dict(zip(split.image_id, split.path))
source_of = dict(zip(split.image_id, split.source))
REF = os.path.join(WORK, "code", "reference")
head_A = dict(np.load(os.path.join(REF, "r3d_A_head.npz")))
saved = pd.read_csv(os.path.join(REF, "r3d_A_test_scores.csv"))
saved["image_id"] = saved.caption_group + "_" + saved.source + "_" + saved.instance.astype(str)
saved_score = dict(zip(saved.image_id, saved.score))
print(torch.__version__, torch.cuda.get_device_name(0))
print(split.split.value_counts().to_dict())
models = L.Models(cfg, dav2=True)
print("models loaded")"""),
    md("""## Check: does this Colab setup reproduce Yahu's pipeline?
Reruns MoGe-2 + GeoCalib + Concerto + his trained classifier on 12 test images and compares with the scores he
saved. **PASS** = correlation above 0.98 and typical differences small next to the spread of scores (a different GPU
gives small differences; one or two images off by ~0.5 is normal). If it says FAIL, stop and send Arjun's assistant the printed output."""),
    code("""rng = np.random.default_rng(0)
check = [i for s in ["real", "sd21", "sdxl", "sd3", "dalle3", "midjourney"]
         for i in rng.choice(saved[saved.source == s].image_id.values, 2, replace=False)]
rows, sign_votes = [], []
for iid in check:
    cl = models.moge_cloud(os.path.join(DATA, path_of[iid]))
    rows.append(dict(image_id=iid, saved=saved_score[iid], here=models.score(cl, head_A)))
    s, M = L.normal_convention(cl["raw_normals"], cl["points"], cl["mask"])
    sign_votes.append(s)
chk = pd.DataFrame(rows)
chk["diff"] = chk.here - chk.saved
print(chk.round(3).to_string(index=False))
corr = np.corrcoef(chk.saved, chk.here)[0, 1]
spread = chk.saved.std()
ok = corr > 0.98 and chk["diff"].abs().median() < 0.1 * spread
print(f"\\ncorrelation {corr:.4f}; typical (median) difference {chk['diff'].abs().median():.3f}; "
      f"largest {chk['diff'].abs().max():.3f} (score spread {spread:.2f})")
print("CHECK:", "PASS" if ok else "FAIL - stop here and send this output")

# MoGe-2's normal convention, so the Depth Anything V2 normals in Phase 2 match it
votes = np.array(sign_votes)
models.dav2_sign = np.sign(votes.sum(0)).astype(np.float32)
print("normal axis signs:", models.dav2_sign, "(agreement", (votes == models.dav2_sign).mean().round(2), ")")
print("last image, MoGe-2 vs point-derived normals (rows MoGe axes x,y,z):\\n", np.round(M, 2))
pd.DataFrame(chk).to_csv(os.path.join(OUT, "setup_check.csv"), index=False)"""),
    md("""## Phase 3a: where does the classifier's evidence sit? (all 1,326 test images)
For every test image, the classifier's score is split exactly over the 3D points (the pieces add up to the
score). Points are grouped by surface type (floor, tables/counters, ceiling, walls/vertical, slanted/curved)
and by whether they sit on a depth edge (the outline where one object hides another). Output: which kinds of
3D structure push generated images toward "generated" more than the same structure in real photos."""),
    code("""P3 = os.path.join(OUT, "phase3")
os.makedirs(P3, exist_ok=True)
long_path, score_path = os.path.join(P3, "attribution_long.csv"), os.path.join(P3, "test_scores_colab.csv")
test_ids = list(split[split.split == "test"].image_id)
done = set(pd.read_csv(score_path).image_id) if os.path.exists(score_path) else set()
todo = [i for i in test_ids if i not in done]
timer = L.Timer(len(todo), "phase 3a")
buf_long, buf_score = [], []

def flush():
    for path, buf in ((long_path, buf_long), (score_path, buf_score)):
        if buf:
            pd.DataFrame(buf).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            buf.clear()

for iid in todo:
    cl = models.moge_cloud(os.path.join(DATA, path_of[iid]))
    if len(cl["coord"]) < cfg["encoder"]["min_points"]:
        buf_score.append(dict(image_id=iid, source=source_of[iid], score=float(head_A["intercept"]), n=len(cl["coord"])))
    else:
        feat = models.features(cl["coord"], cl["normal"])
        attr, e = L.attribution(feat, head_A)
        sc = float(head_scores(e[None], head_A)[0])
        lab = L.region_labels(cl["coord"], cl["label_normal"])
        edge = L.depth_edges(cl["points"], cl["mask"])[cl["idx"][:, 0], cl["idx"][:, 1]]
        for r in L.category_attribution(attr, lab, edge):
            buf_long.append(dict(image_id=iid, source=source_of[iid], n_total=len(attr), **r))
        buf_score.append(dict(image_id=iid, source=source_of[iid], score=sc, n=len(attr)))
    timer.step()
    if len(buf_score) >= 50:
        flush()
flush()

sc = pd.read_csv(score_path).merge(split[["image_id", "caption_group"]], on="image_id")
tab = summarize(sc, 1000, 0)
print("setting A recomputed on Colab, test AUROC (Yahu reported pooled 0.888):")
print(tab.round(3).to_string(index=False))
m = sc.assign(saved=sc.image_id.map(saved_score))
print("correlation with Yahu's saved scores, all test images:", round(np.corrcoef(m.saved, m.score)[0, 1], 4))

summary = L.summarize_attribution(pd.read_csv(long_path))
summary.to_csv(os.path.join(P3, "attribution_summary.csv"))
print("\\nper_point_gap > 0: this kind of 3D structure pushes generated images toward 'generated' more than the same"
      " structure in real photos (units: score per point x 1e4)")
print(summary.round(3).to_string())

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(summary))
ax.bar(x - 0.2, summary.per_point_x1e4_generated, 0.4, label="generated images", color="#c0392b")
ax.bar(x + 0.2, summary.per_point_x1e4_real, 0.4, label="real photos", color="#2c7fb8")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x, summary.index, rotation=20, ha="right")
ax.set_ylabel("push toward 'generated' per point (x1e-4)")
ax.set_title("Where the 3D classifier's evidence sits (all test images)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(P3, "attribution_by_structure.png"), dpi=200)
plt.show()"""),
    md("""## Phase 3b: removal tests and figures (30 images)
30 images the classifier is most sure about (4 per generator, 10 real). For each: (1) the evidence map from 3a,
(2) a removal map: delete one 32x32-pixel patch of the 3D scene at a time and see how much the score drops,
(3) delete each type of structure (floor, walls, ...) and see how much the score drops. Red = pushes toward
"generated", blue = toward "real". Figures go to `outputs/phase3/figs`."""),
    code("""FIG = os.path.join(P3, "figs")
os.makedirs(FIG, exist_ok=True)
picks = [i for g in ["sd21", "sdxl", "sd3", "dalle3", "midjourney"]
         for i in saved[saved.source == g].nlargest(4, "score").image_id]
picks += list(saved[saved.source == "real"].nsmallest(10, "score").image_id)
occ_path = os.path.join(P3, "occlusion_regions.csv")
occ_done = set(pd.read_csv(occ_path).image_id) if os.path.exists(occ_path) else set()

def overlay(ax, img, grid, title, cell):
    v = np.nanmax(np.abs(grid)) or 1.0
    ax.imshow(img)
    ax.imshow(np.kron(grid, np.ones((cell, cell))), cmap="coolwarm", vmin=-v, vmax=v, alpha=0.55)
    ax.set_title(title, fontsize=9)
    ax.axis("off")

overview = {}
timer = L.Timer(len(picks), "phase 3b")
for iid in picks:
    path = os.path.join(DATA, path_of[iid])
    img = np.asarray(Image.open(path).convert("RGB"))
    cl = models.moge_cloud(path)
    feat = models.features(cl["coord"], cl["normal"])
    attr, e = L.attribution(feat, head_A)
    base = float(head_scores(e[None], head_A)[0])
    blocks = L.block_sum(L.pixel_map(attr, cl["idx"]), 16)
    overview[iid] = (img, blocks, base)
    if iid not in occ_done:
        cell = 32
        r, c = cl["idx"][:, 0] // cell, cl["idx"][:, 1] // cell
        occ = np.full((8, 8), np.nan)
        for a in range(8):
            for b in range(8):
                keep = ~((r == a) & (c == b))
                if not keep.all():
                    occ[a, b] = base - models.score(cl, head_A, keep)
        lab = L.region_labels(cl["coord"], cl["label_normal"])
        edge = L.depth_edges(cl["points"], cl["mask"])[cl["idx"][:, 0], cl["idx"][:, 1]]
        reg = []
        for name, k in [(n, lab == n) for n in L.CATEGORIES] + [("depth edge", edge)]:
            if k.sum() >= 200 and (~k).sum() >= cfg["encoder"]["min_points"]:
                reg.append(dict(image_id=iid, source=source_of[iid], region=name, share=k.mean(),
                                score_drop=base - models.score(cl, head_A, ~k)))
        if reg:
            pd.DataFrame(reg).to_csv(occ_path, mode="a", header=not os.path.exists(occ_path), index=False)
        fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
        ax[0].imshow(img); ax[0].axis("off")
        ax[0].set_title(f"{source_of[iid]}   score {base:+.2f}", fontsize=10)
        overlay(ax[1], img, blocks, "evidence map (exact split of the score)", 16)
        overlay(ax[2], img, occ, "score drop when a 32x32 patch is removed", 32)
        rd = pd.DataFrame(reg)
        if len(rd):
            ax[3].barh(rd["region"], rd["score_drop"], color=np.where(rd["score_drop"] > 0, "#c0392b", "#2c7fb8"))
            ax[3].axvline(0, color="k", lw=0.8)
        ax[3].set_title("score drop when a structure type is removed", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"{iid}.png"), dpi=150)
        plt.close(fig)
    timer.step(every=5)

occ = pd.read_csv(occ_path)
occ["cls"] = np.where(occ.source == "real", "real", "generated")
osum = occ.groupby(["region", "cls"])["score_drop"].mean().unstack("cls")
osum.to_csv(os.path.join(P3, "occlusion_summary.csv"))
print("mean score drop when each structure type is removed (positive = it was pushing toward 'generated'):")
print(osum.round(3).to_string())

show = [i for g in ["sd21", "sdxl", "sd3", "dalle3", "midjourney"] for i in picks if source_of[i] == g][::4]
show += [i for i in picks if source_of[i] == "real"][:5]
fig, axes = plt.subplots(2, 5, figsize=(17, 7.5))
for ax, iid in zip(axes.ravel(), show):
    img, blocks, base = overview[iid]
    overlay(ax, img, blocks, f"{source_of[iid]}  score {base:+.1f}", 16)
fig.suptitle("Evidence maps: red pushes toward 'generated', blue toward 'real'")
fig.tight_layout()
fig.savefig(os.path.join(P3, "overview.png"), dpi=200)
plt.show()"""),
    md("""## Phase 2: point clouds from a second depth model (Depth Anything V2)
Same as Yahu's setting A, but the 3D points come from Depth Anything V2 (metric, indoor) plus GeoCalib's camera
instead of MoGe-2. Normals are computed from the points. Same frozen Concerto encoder, same kind of classifier:
fit on train, regularization chosen on val, test scored once. Also scores the 220 Flux images, and the MoGe-2
version on Flux, so both rows are measured the same way. Saves progress every 250 images."""),
    code("""P2 = os.path.join(OUT, "phase2")
os.makedirs(P2, exist_ok=True)

def embed_all(ids, kind, prefix, chunk=250):
    n = (len(ids) + chunk - 1) // chunk
    timer = L.Timer(len(ids), prefix)
    for k in range(n):
        part = ids[k * chunk:(k + 1) * chunk]
        if os.path.exists(os.path.join(P2, f"{prefix}_{k:03d}.npz")):
            timer.step(len(part), every=1)
            continue
        X = []
        for iid in part:
            p = os.path.join(DATA, path_of[iid])
            cl = models.dav2_cloud(p) if kind == "dav2" else models.moge_cloud(p)
            X.append(models.embedding(cl))
        L.save_chunk(P2, f"{prefix}_{k:03d}", part, np.stack(X))
        timer.step(len(part), every=1)

flux_ids = list(split[split.split == "flux"].image_id)
embed_all(flux_ids, "moge", "moge_flux")                       # MoGe-2 on Flux (about 2 min)
embed_all(list(split.image_id), "dav2", "dav2")               # everything (about an hour)
print("embeddings done")"""),
    code("""ids, X = L.load_chunks(P2, "dav2")
row = {i: k for k, i in enumerate(ids)}
print("zero embeddings (too few points):", int((np.abs(X).sum(1) == 0).sum()))
meta = split[split.split.isin(["train", "val", "test"])].reset_index(drop=True)
score, head = fit_head(X[[row[i] for i in meta.image_id]], meta, cfg["heads"]["C_grid"], "l2")
np.savez(os.path.join(P2, "dav2_head.npz"), **head)
meta["score"] = score
test = meta[meta.split == "test"]
tab = summarize(test, 1000, 0)
tab.insert(0, "method", "dav2_concerto")
tab.to_csv(os.path.join(P2, "dav2_test.csv"), index=False)
test[["caption_group", "source", "instance", "score"]].to_csv(os.path.join(P2, "dav2_test_scores.csv"), index=False)
print("Depth Anything V2 point cloud + Concerto, test AUROC:")
print(tab.round(3).to_string(index=False))

# Flux: each classifier scores the 220 Flux images against the 221 real test photos
flux = split[split.split == "flux"].set_index("image_id")
fx_dav2 = flux.assign(score=head_scores(X[[row[i] for i in flux.index]], head))
real_dav2 = test[test.source == "real"]
f_ids, f_X = L.load_chunks(P2, "moge_flux")
fx_moge = flux.loc[f_ids].assign(score=head_scores(f_X, head_A))
score_path = os.path.join(OUT, "phase3", "test_scores_colab.csv")
if os.path.exists(score_path) and len(pd.read_csv(score_path)) == (split.split == "test").sum():
    mine = pd.read_csv(score_path).merge(split[["image_id", "caption_group"]], on="image_id")
    print("real photos for the MoGe-2 Flux number: scores recomputed in Phase 3a")
else:
    mine = saved
    print("real photos for the MoGe-2 Flux number: Yahu's saved scores (Phase 3a not finished)")
real_moge = mine[mine.source == "real"]
res = {}
for name, neg, pos in (("moge", real_moge, fx_moge), ("dav2", real_dav2, fx_dav2)):
    res[name] = L.auroc_with_ci(neg[["caption_group", "score"]], pos[["caption_group", "score"]])
    print(f"Flux AUROC, {name}: {res[name][0]:.3f} [{res[name][1]:.3f}, {res[name][2]:.3f}]")

ref = lambda f: pd.read_csv(os.path.join(REF, f)).set_index("generator").loc["pooled"]
alex = pd.read_csv(os.path.join(REF, "abstractedit_flux_results.csv"))
alex = alex[alex.dataset.str.contains("FLUX", case=False)].set_index("method").auroc
moge_in, cnn_in, s_in = ref("r3d_A_test.csv"), ref("cnn_both_test.csv"), ref("r3d_S_test.csv")
dav2_in = tab.set_index("generator").loc["pooled"]
fmt = lambda r: f"{r['auroc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
table = pd.DataFrame([
    ("Point cloud: MoGe-2 + Concerto (Yahu, setting A)", fmt(moge_in), "%.3f [%.3f, %.3f]" % res["moge"]),
    ("Point cloud: Depth Anything V2 + Concerto (new)", fmt(dav2_in), "%.3f [%.3f, %.3f]" % res["dav2"]),
    ("Depth + normal maps, small CNN (Yahu)", fmt(cnn_in), "%.3f (Alex, no interval)" % alex.filter(like="both normal").iloc[0]),
    ("Six depth statistics (Yahu, setting S)", fmt(s_in), "%.3f (Alex, no interval)" % alex.filter(like="depth statistics").iloc[0]),
], columns=["3D representation", "test AUROC, pooled [95% CI]", "Flux AUROC [95% CI]"])
table.to_csv(os.path.join(P2, "representation_table.csv"), index=False)
print()
print(table.to_string(index=False))
print("\\n(Alex's Flux number for MoGe-2 setting A, for comparison:", round(float(alex.filter(like="Concerto (geometry)").iloc[0]), 3), ")")"""),
    md("""## Done
Everything is in your Drive under `cs180_colab/outputs`:
- `setup_check.csv`: the 12-image check
- `phase3/attribution_summary.csv`, `phase3/attribution_by_structure.png`, `phase3/overview.png`,
  `phase3/occlusion_summary.csv`, `phase3/figs/*.png`
- `phase2/representation_table.csv`, `phase2/dav2_test.csv`, `phase2/dav2_head.npz`

Tell Claude it's finished; it can read the results from your Drive."""),
]

# ---- split into two self-contained notebooks that can run at the same time in two Colab sessions

(TITLE, SETUP_MD, GPU, DRIVE, INSTALL, LOAD, CHECK_MD, CHECK, P3A_MD, P3A, P3B_MD, P3B, P2_MD, P2_EMBED,
 P2_FIT, _DONE) = cells

# rough per-step times: (A100, L4, T4); every long cell also prints live progress with the time remaining
TIMES = {
    "gpu": ("seconds", "seconds", "seconds"),
    "drive": ("1-2 min", "1-2 min", "1-2 min"),
    "install": ("3-5 min", "3-5 min", "3-5 min"),
    "load": ("2-4 min (downloads the model weights)",) * 3,
    "check": ("about 1 min", "1-2 min", "2-4 min"),
    "p3a": ("about 12 min", "about 20 min", "45-60 min"),
    "p3b": ("about 3 min", "about 6 min", "15-20 min"),
    "p2_embed": ("about 40 min", "about 70 min", "2.5-3.5 hours"),
    "p2_fit": ("3-5 min", "3-5 min", "3-5 min"),
}


def eta(key, note=""):
    a, l4, t4 = TIMES[key]
    return md(f"⏱ **Expected time:** A100 {a} · L4 {l4} · T4 {t4}. {note}".strip())


HEADER = """**GPU:** Runtime > Change runtime type > **A100** (High-RAM on if offered). If Colab says the A100 isn't available,
pick **L4**; a **T4** also works, just slower (the 3D encoder falls back to standard code on it).

**Before running:** your Google Drive must contain a folder `cs180_colab` with `cs180_colab_bundle.zip` inside.
Then Runtime > Run all. Results are saved to `cs180_colab/outputs` as they are produced; if Colab disconnects, Run all
again and it continues where it stopped.

**Two notebooks, two sessions:** this notebook and its partner can run at the same time in two browser tabs; they
write to different folders. The times below are rough; the long cells print live progress with the time remaining.
"""


def notebook(name, title, intro, total, steps, dav2, done):
    load = LOAD.source.replace("models = L.Models(cfg, dav2=True)", f"models = L.Models(cfg, dav2={dav2})")
    check = CHECK.source.replace('"setup_check.csv"', f'"setup_check_{name}.csv"')
    body = [md(f"# {title}\n\n{intro}\n\n{HEADER}\n**Total:** {total}"), SETUP_MD,
            eta("gpu"), GPU, eta("drive"), DRIVE,
            eta("install", "The first time, it may ask you to restart once (Runtime > Restart session, then Run all)."),
            INSTALL, eta("load"), code(load), CHECK_MD, eta("check"), code(check)]
    for item in steps:
        body.append(item)
    body.append(md(done))
    nb = nbf.v4.new_notebook(cells=body, metadata={
        "accelerator": "GPU",
        "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    })
    out = os.path.join(HERE, f"{name}.ipynb")
    nbf.write(nb, out)
    print("wrote", out)


notebook(
    "A_probe_what_3d_model_looks_at",
    "Notebook A: what does the 3D model look at? (Phase 3)",
    "Splits Yahu's setting-A classifier score over the 3D points of every test image, groups the evidence by type "
    "of 3D structure, and makes removal tests and figures for 30 images. Uses Yahu's trained classifier unchanged.",
    "about 20 min on A100 · 35 min on L4 · 1-1.5 hours on T4",
    [P3A_MD, eta("p3a"), P3A, P3B_MD, eta("p3b"), P3B],
    False,
    """## Done
Results are in your Drive under `cs180_colab/outputs/phase3`: `attribution_summary.csv`,
`attribution_by_structure.png`, `overview.png`, `occlusion_summary.csv`, `test_scores_colab.csv`, and `figs/*.png`.
Tell Claude it's finished; it can read them from your Drive.""",
)

notebook(
    "B_second_depth_model",
    "Notebook B: a second depth model, Depth Anything V2 (Phase 2)",
    "Builds the point clouds with Depth Anything V2 instead of MoGe-2, embeds them with the same frozen Concerto "
    "encoder, fits a new classifier (train, regularization on val, test once), and scores the 220 Flux images.",
    "about 50 min on A100 · 1.5 hours on L4 · 3-4 hours on T4",
    [P2_MD, eta("p2_embed", "Saves every 250 images, so a disconnect loses at most a few minutes."), P2_EMBED,
     eta("p2_fit"), P2_FIT],
    True,
    """## Done
Results are in your Drive under `cs180_colab/outputs/phase2`: `representation_table.csv` (the main table),
`dav2_test.csv`, `dav2_test_scores.csv`, `dav2_head.npz`. Tell Claude it's finished; it can read them from your Drive.""",
)
