"""Build cs180_colab_bundle.zip for the Colab notebooks (images, split table, recon3d code, reference results).

    python colab/make_bundle.py --flux-dir ../unseen_generators_work/out/test --out ../colab_upload

Layout inside the zip (extracted to /content/cs180_colab):
    data/split.csv                     image_id, split, caption_group, source, instance, label, path
    data/images/<source>/<group>_<instance>.jpg   the 8,652 dataset images (256 x 256)
    data/flux/<group>_<instance>.jpg   the 220 Flux [schnell] images (split "flux")
    code/r3d/, code/config.yaml        recon3d's package and settings, unchanged
    code/colab_lib.py
    code/reference/                    Yahu's setting-A head and saved results, Alex's Flux table
"""
import argparse
import os
import shutil
import zipfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RECON = os.path.join(REPO, "3d_reconstruction", "recon3d")
ROOT = "cs180_colab"


def build_split(flux_dir):
    s = pd.read_csv(os.path.join(REPO, "depth_normal", "results", "scores_all.csv"))
    s = s[["image_id", "split", "caption_group", "source", "instance", "label"]].copy()
    s["path"] = "images/" + s.source + "/" + s.caption_group + "_" + s.instance.astype(str) + ".jpg"
    f = pd.read_csv(os.path.join(REPO, "unseen_generators", "test_captions.csv"))
    f["file"] = [os.path.join(flux_dir, g, f"flux_{i}.jpg") for g, i in zip(f.caption_group, f.instance)]
    f = f[f.file.map(os.path.exists)]
    flux = pd.DataFrame(dict(image_id=f.caption_group + "_flux_" + f.instance.astype(str), split="flux",
                             caption_group=f.caption_group, source="flux", instance=f.instance, label=1,
                             path="flux/" + f.caption_group + "_" + f.instance.astype(str) + ".jpg"))
    return pd.concat([s, flux], ignore_index=True), dict(zip(flux.path, f.file))


def main(flux_dir, out):
    os.makedirs(out, exist_ok=True)
    split, flux_files = build_split(flux_dir)
    images = os.path.join(REPO, "coco_indoor_trainval")
    reference = [os.path.join(RECON, "results", f) for f in
                 ("r3d_A_head.npz", "r3d_A_test_scores.csv", "r3d_A_test.csv", "r3d_S_test.csv")]
    reference += [os.path.join(REPO, "depth_normal", "results", "cnn_both_test.csv"),
                  os.path.join(REPO, "result", "abstractedit_flux_results.csv")]
    zpath = os.path.join(out, "cs180_colab_bundle.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        z.writestr(f"{ROOT}/data/split.csv", split.to_csv(index=False))
        for p in split.path:
            src = flux_files[p] if p.startswith("flux/") else os.path.join(images, p)
            z.write(src, f"{ROOT}/data/{p}")
        for d, _, files in os.walk(os.path.join(RECON, "r3d")):
            for f in files:
                if f.endswith(".py"):
                    z.write(os.path.join(d, f), f"{ROOT}/code/r3d/{f}")
        z.write(os.path.join(RECON, "config.yaml"), f"{ROOT}/code/config.yaml")
        z.write(os.path.join(HERE, "colab_lib.py"), f"{ROOT}/code/colab_lib.py")
        for f in reference:
            z.write(f, f"{ROOT}/code/reference/{os.path.basename(f)}")
    for nb in ("A_probe_what_3d_model_looks_at.ipynb", "B_second_depth_model.ipynb"):
        shutil.copy(os.path.join(HERE, nb), out)
    print(split.split.value_counts().to_dict())
    print(f"wrote {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB) and the notebook to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flux-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.flux_dir, a.out)
