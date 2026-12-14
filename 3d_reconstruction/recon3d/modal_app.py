"""Run the 3D-reconstruction-embedding experiment on Modal GPUs (the split must already be on the volume at /split).

    modal run modal_app.py::extract --limit 4            # smoke test: 4 caption groups per split (-> *_smoke folders)
    modal run modal_app.py::extract                      # all 8,652 images: MoGe-2 + GeoCalib
    modal run modal_app.py::embed --setting A --limit 4  # one of A, A_rgb, B, R, D, S
    modal run modal_app.py::fit --settings A B D         # logistic-regression heads and protocol tables (CPU)
The split folder (metadata.csv and the train/val/test images) is not in the repository: pass `--data-root` to the
extract entrypoint if it is somewhere else. Two images: stage 1 (MoGe-2, GeoCalib) and stage 2 (point-transformer-v3 needs torch >= 2.10) never share a Python
environment; the stages only talk through the volume. Outputs stay on the volume (/data/emb_moge2*); only the small
result CSVs come back to ./results.
"""
import os
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("recon3d")
vol = modal.Volume.from_name("prelim-3d")
ENV = {"HF_HOME": "/data/hf", "TORCH_HOME": "/data/torch"}
MOGE_COMMIT = "925b8ed835a7a9cdb7578ba15c658a0afc969030"       # last MoGe commit before MoGe-3 (moge.model.v2 API)


def _with_code(image):
    return (image.env(ENV)
            .add_local_dir(HERE, "/root/recon3d", ignore=["results", "__pycache__"]))


image_recon = _with_code(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "numpy", "scipy", "pandas", "pillow", "pyyaml", "opencv-python-headless",
                 f"git+https://github.com/microsoft/MoGe.git@{MOGE_COMMIT}", "git+https://github.com/cvg/GeoCalib.git"))
image_enc = _with_code(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch>=2.10", "point-transformer-v3", "transformers", "numpy", "scipy", "pandas", "pillow",
                 "pyyaml", "scikit-learn"))
DATA = "/data/split"
DEFAULT_DATA_ROOT = os.path.join(HERE, "..", "dataset", "cocoai_indoor_train_val_test")   # local copy of the split (not in the repo)


def geom_dir(limit):
    return "/data/emb_moge2" + ("_smoke" if limit else "")


def script(name):
    """Import scripts/<name>.py (file names start with a digit, so a plain import is not possible)."""
    import importlib.util
    sys.path.insert(0, "/root/recon3d/scripts")
    sys.path.insert(0, "/root/recon3d")
    spec = importlib.util.spec_from_file_location(name, f"/root/recon3d/scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@app.cls(image=image_recon, gpu="A10G", volumes={"/data": vol}, timeout=3600, max_containers=10)
class Extractor:
    @modal.enter()
    def load(self):
        self.mod = script("01_extract_geometry")           # puts /root/recon3d on sys.path
        from r3d.common import load_config
        from r3d.reconstruct import Reconstructor
        self.cfg = load_config()
        self.rec = Reconstructor(self.cfg)

    @modal.method()
    def run(self, rows, out_dir):
        import pandas as pd
        out = self.mod.extract(pd.DataFrame(rows), DATA, out_dir, self.cfg, rec=self.rec)
        vol.commit()
        return out


def _do_embed(setting, limit, ids):
    import time

    import numpy as np
    mod = script("02_embed")
    from r3d.common import load_config, load_split, save_embedding
    cfg, meta = load_config(), load_split(DATA, limit)
    name = setting
    if ids:                                                   # a few chosen images, saved as <setting>_check
        meta = meta[meta.image_id.isin(ids)].reset_index(drop=True)
        name = setting + "_check"
    t0 = time.time()
    X = mod.embed(setting, meta, DATA, geom_dir(limit), cfg)
    save_embedding(meta, X, geom_dir(limit), name)
    empty = getattr(mod.embed, "empty", [])
    import pandas as pd
    pd.DataFrame({"image_id": empty}).to_csv(f"{geom_dir(limit)}/{name}_zero_embedding_ids.csv", index=False)
    vol.commit()
    out = dict(setting=name, shape=list(X.shape), seconds=round(time.time() - t0, 1), n=len(meta),
               zero_embedding=len(empty), has_nan=bool(np.isnan(X).any()))
    return out


@app.function(image=image_enc, gpu="A10G", volumes={"/data": vol}, timeout=21600, memory=24576)
def _embed(setting: str, limit: int, ids: list):
    return _do_embed(setting, limit, ids)


@app.function(image=image_enc, volumes={"/data": vol}, timeout=7200, memory=16384)
def _embed_cpu(setting: str, limit: int, ids: list):          # S reads point maps only: no GPU needed
    return _do_embed(setting, limit, ids)


@app.function(image=image_enc, volumes={"/data": vol}, timeout=3600, memory=16384)
def _fit(limit: int, settings, shuffle_check: bool):
    mod = script("03_fit_eval")
    from r3d.common import load_config
    mod.main(DATA, geom_dir(limit), "/tmp/results", load_config(), limit, settings or None, shuffle_check)
    return {f: open(f"/tmp/results/{f}", "rb").read() for f in os.listdir("/tmp/results")}


@app.function(image=image_enc, volumes={"/data": vol}, timeout=3600, memory=8192, max_containers=4)
def _range_chunk(ids, folder):
    """Per image: how far the reconstructed points reach (diagnostic for outliers)."""
    import numpy as np
    out = []
    for i in ids:
        z = np.load(f"{folder}/{i}.npz")
        pts, m = z["points"], z["mask"]
        d = np.linalg.norm(pts[m], axis=1)
        out.append(dict(image_id=i, n=int(m.sum()), max_dist=float(d.max()), p99_dist=float(np.percentile(d, 99)),
                        n_gt_20m=int((d > 20).sum()), n_gt_50m=int((d > 50).sum()), n_gt_100m=int((d > 100).sum())))
    return out


@app.local_entrypoint()
def ranges(limit: int = 0, chunk: int = 500, data_root: str = DEFAULT_DATA_ROOT):
    """How far do the MoGe-2 points reach? Writes results/point_ranges.csv."""
    import pandas as pd
    sys.path.insert(0, HERE)
    from r3d.common import load_split
    ids = list(load_split(data_root, limit).image_id)
    chunks = [ids[i:i + chunk] for i in range(0, len(ids), chunk)]
    rows = [r for part in _range_chunk.map(chunks, kwargs={"folder": geom_dir(limit)}) for r in part]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "point_ranges.csv"), index=False)
    print(len(rows), "images")


@app.local_entrypoint()
def extract(limit: int = 0, chunk: int = 50, data_root: str = DEFAULT_DATA_ROOT):
    import pandas as pd
    sys.path.insert(0, HERE)
    from r3d.common import load_split
    rows = load_split(data_root, limit)
    recs = rows.to_dict("records")
    chunks = [recs[i:i + chunk] for i in range(0, len(recs), chunk)]
    out_dir = geom_dir(limit)
    print(f"{len(recs)} images in {len(chunks)} chunks -> {out_dir}")
    summary = [r for part in Extractor().run.map(chunks, kwargs={"out_dir": out_dir}) for r in part]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    name = "geometry_summary_smoke.csv" if limit else "geometry_summary.csv"
    pd.DataFrame(summary).to_csv(os.path.join(HERE, "results", name), index=False)
    print(f"{len(summary)} new images")


@app.local_entrypoint()
def embed(setting: str, limit: int = 0, ids: str = ""):
    fn = _embed_cpu if setting == "S" else _embed
    print(fn.remote(setting, limit, ids.split() if ids else []))


@app.local_entrypoint()
def fit(limit: int = 0, settings: str = "", shuffle_check: bool = False):
    files = _fit.remote(limit, settings.split() if settings else [], shuffle_check)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for name, data in files.items():
        with open(os.path.join(HERE, "results", name), "wb") as f:
            f.write(data)
        print("wrote results/" + name)
