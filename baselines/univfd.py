"""UnivFD (Ojha et al., CVPR 2023): frozen CLIP ViT-L/14 image features and a linear classifier.

    python univfd.py --data-root DATA --out results [--limit 4]

Only the linear layer is trained, on our train split; its regularization C is chosen by val AUROC.
The CLIP backbone is pretrained on a very large image-text set and is never updated.
"""
import argparse

import numpy as np
from common import auroc, load_config, load_images, load_split, save_results


def clip_features(imgs, model_id, batch=64):
    """(N, 768) CLIP image embeddings of (N, H, W, 3) uint8 images (resized to 224, CLIP normalization)."""
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    proc = CLIPImageProcessor.from_pretrained(model_id)
    model = CLIPVisionModelWithProjection.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            x = proc(images=list(imgs[i:i + batch]), return_tensors="pt")["pixel_values"].cuda().half()
            feats.append(model(pixel_values=x).image_embeds.float().cpu().numpy())
    return np.concatenate(feats)


def main(data_root, out, cfg, limit=0):
    from sklearn.linear_model import LogisticRegression
    meta = load_split(data_root, limit)
    X = clip_features(load_images(meta, data_root), cfg["univfd"]["clip"])
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    y, fold = meta.label.values, meta.split.values
    tr, va = fold == "train", fold == "val"
    best, clf = -1.0, None
    for C in cfg["univfd"]["C_grid"]:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X[tr], y[tr])
        a = auroc(y[va], m.decision_function(X[va]))
        print(f"C={C:g}  val AUROC {a:.3f}")
        if a > best:
            best, clf = a, m
    print(f"best validation AUROC {best:.3f}")
    return save_results(meta, clf.decision_function(X), out, "univfd", cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(a.data_root, a.out, load_config(), a.limit)
