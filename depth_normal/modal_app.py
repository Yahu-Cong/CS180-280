"""Optional: run the three steps on Modal GPUs instead of a local machine (max 10 containers, A10G).

One-time upload of the split (about 230 MB):
    modal volume put prelim-3d ../dataset/cocoai_indoor_train_val_test /split
Then:
    modal run modal_app.py::extract --limit 4          # smoke test: 4 caption groups per split
    modal run modal_app.py::extract                    # all 8,652 images, about 1.3 GPU-hours in total
    modal run modal_app.py::scores                     # step 2 (CPU)
    modal run modal_app.py::cnn                        # step 3 (one GPU)
Maps stay on the volume (/maps_split); only the small result CSVs are written to ./results.
The scripts in scripts/ do all the work; this file only runs them in the cloud.
"""
import importlib.util
import os
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("depth-normal")
vol = modal.Volume.from_name("prelim-3d")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "transformers", "diffusers", "accelerate", "numpy", "scipy", "pandas",
                 "pillow", "pyyaml", "git+https://github.com/cvg/GeoCalib.git")
    .env({"HF_HOME": "/data/hf", "TORCH_HOME": "/data/torch"})
    .add_local_dir(HERE, "/root/depth_normal", ignore=["results", "__pycache__"])
)
DATA, MAPS = "/data/split", "/data/maps_split"


def script(name):
    """Import scripts/<name>.py (file names start with a digit, so a plain import is not possible)."""
    sys.path.insert(0, "/root/depth_normal/scripts")
    sys.path.insert(0, "/root/depth_normal")
    spec = importlib.util.spec_from_file_location(name, f"/root/depth_normal/scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@app.cls(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3600, max_containers=10)
class Extractor:
    @modal.enter()
    def load(self):
        mod = script("01_extract_maps")
        from dn.estimators import Estimators
        self.mod, self.est = mod, Estimators(mod.load_config())

    @modal.method()
    def run(self, rows):
        import pandas as pd
        out = self.mod.extract(pd.DataFrame(rows), DATA, MAPS, self.mod.load_config(), est=self.est)
        vol.commit()
        return out


@app.function(image=image, volumes={"/data": vol}, timeout=3600, memory=16384)
def _scores(limit: int):
    mod = script("02_score_baselines")
    mod.main(DATA, MAPS, "/tmp/results", mod.load_config(), limit)
    return {f: open(f"/tmp/results/{f}").read() for f in os.listdir("/tmp/results")}


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=7200, memory=16384)
def _cnn(limit: int):
    mod = script("03_train_cnn")
    mod.main(DATA, MAPS, "/tmp/results", mod.load_config(), limit)
    return {f: open(f"/tmp/results/{f}").read() for f in os.listdir("/tmp/results")}


def _save(files):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(HERE, "results", name), "w") as f:
            f.write(text)
        print("wrote results/" + name)


@app.local_entrypoint()
def extract(limit: int = 0, chunk: int = 50):
    import pandas as pd
    sys.path.insert(0, HERE)
    from dn.data import load_split
    rows = load_split(os.path.join(HERE, "..", "dataset", "cocoai_indoor_train_val_test"), limit)
    recs = rows.to_dict("records")
    chunks = [recs[i:i + chunk] for i in range(0, len(recs), chunk)]
    print(f"{len(recs)} images in {len(chunks)} chunks")
    summary = [r for part in Extractor().run.map(chunks) for r in part]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    pd.DataFrame(summary).to_csv(os.path.join(HERE, "results", "maps_summary.csv"), index=False)
    print(f"{len(summary)} new images")


@app.local_entrypoint()
def scores(limit: int = 0):
    _save(_scores.remote(limit))


@app.local_entrypoint()
def cnn(limit: int = 0):
    _save(_cnn.remote(limit))
