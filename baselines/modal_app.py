"""Run the baselines on Modal GPUs (the split must already be on the volume at /split, see depth_normal/modal_app.py).

    modal run modal_app.py::run --method npr --limit 4        # smoke test
    modal run modal_app.py::run --method all                  # all baselines on the full split
Methods: cnnspot_scratch, cnnspot_imagenet, npr, univfd, aeroblade, all. Result CSVs are written to ./results.
"""
import os
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
app = modal.App("baselines")
vol = modal.Volume.from_name("prelim-3d")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "transformers", "diffusers", "accelerate", "lpips", "numpy", "scipy",
                 "pandas", "pillow", "pyyaml", "scikit-learn")
    .env({"HF_HOME": "/data/hf", "TORCH_HOME": "/data/torch"})
    .add_local_dir(os.path.join(HERE, "..", "depth_normal"), "/root/depth_normal", ignore=["results", "__pycache__"])
    .add_local_dir(HERE, "/root/baselines", ignore=["results", "__pycache__"])
)
DATA = "/data/split"
METHODS = ["cnnspot_scratch", "cnnspot_imagenet", "npr", "univfd", "aeroblade"]


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=7200, memory=24576, max_containers=10)
def _run(method: str, limit: int):
    sys.path.insert(0, "/root/baselines")
    import importlib
    from common import load_config
    cfg, out = load_config(), "/tmp/results"
    if method.startswith("cnnspot"):
        importlib.import_module("cnnspot").main(DATA, out, cfg, limit, method.split("_")[1])
    else:
        importlib.import_module(method).main(DATA, out, cfg, limit)
    return {f: open(f"{out}/{f}").read() for f in os.listdir(out)}


@app.local_entrypoint()
def run(method: str = "all", limit: int = 0):
    methods = METHODS if method == "all" else [method]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for files in _run.starmap([(m, limit) for m in methods]):
        for name, text in files.items():
            with open(os.path.join(HERE, "results", name), "w") as f:
                f.write(text)
            print("wrote results/" + name)
