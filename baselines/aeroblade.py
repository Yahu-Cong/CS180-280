"""AEROBLADE (Ricker et al., CVPR 2024): training-free detection by autoencoder reconstruction error.

    python aeroblade.py --data-root DATA --out results [--limit 4]

Each image is encoded and decoded by the autoencoder of a latent-diffusion model; images made by such models
tend to be reconstructed more accurately than real photographs. The error is an LPIPS distance computed at an
early VGG layer; the minimum over autoencoders is used and the score is its negative (lower error = more likely
generated). Nothing is trained or fitted.

Follows the official implementation (github.com/jonasricker/aeroblade, src/aeroblade/image.py and distances.py):
  * the three default autoencoders: Stable Diffusion 1 and 2 (KL autoencoders, run in float32) and Kandinsky 2.1
    (MoVQ autoencoder, float16, decoded with force_not_quantize=True);
  * KL latents are sampled with a seeded generator (seed 1); no latent scaling factor is applied;
  * the reconstruction is clamped to [0, 1] and saved as an 8-bit image before the error is measured
    (we reproduce torchvision's truncating float -> uint8 conversion);
  * distance lpips_vgg_2: the second LPIPS layer (index 1), spatial mean; score = -(max over autoencoders of -error).
Remaining differences: images are our 256 x 256 JPEGs (the official code works on any size), and where the official
repository has since been gated or removed we load the same autoencoder from a mirror (see config.yaml).
"""
import argparse

import numpy as np
from common import load_config, load_images, load_split, save_results


def load_autoencoder(kind, candidates):
    """Load the first available repository of `candidates`; returns (autoencoder, repo_used)."""
    import torch
    from diffusers import AutoencoderKL
    from diffusers.models import VQModel

    for repo, sub in candidates:
        try:
            if kind == "kl":
                return AutoencoderKL.from_pretrained(repo, subfolder=sub, torch_dtype=torch.float32), repo
            return VQModel.from_pretrained(repo, subfolder=sub, torch_dtype=torch.float16), repo
        except Exception as e:                       # gated or renamed repositories
            print(f"cannot load {repo}: {type(e).__name__}")
    raise RuntimeError(f"none of {candidates} could be loaded")


def reconstruct(ae, kind, x, generator):
    """x in [-1, 1] (B, 3, H, W) -> 8-bit-quantized reconstruction in [0, 1], as the official code saves PNGs."""
    import torch
    x = x.to(dtype=ae.dtype)
    if kind == "kl":
        z = ae.encode(x).latent_dist.sample(generator=generator)
        rec = ae.decode(z).sample
    else:
        z = ae.encode(x).latents
        rec = ae.decode(z, force_not_quantize=True).sample
    rec = (rec.float() / 2 + 0.5).clamp(0, 1)
    assert torch.isfinite(rec).all(), "non-finite reconstruction"
    return (rec * 255).to(torch.uint8).float() / 255        # torchvision to_pil_image truncates


def reconstruction_errors(imgs, cfg, batch=16):
    """(N, n_autoencoders) mean LPIPS distance between each image and its autoencoder reconstruction."""
    import lpips
    import torch

    layer = cfg["aeroblade"]["lpips_layer"]
    metric = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    cols = []
    for name, kind, candidates in cfg["aeroblade"]["autoencoders"]:
        ae, repo = load_autoencoder(kind, candidates)
        print(f"autoencoder {name}: {repo}")
        ae = ae.cuda().eval()
        generator = torch.Generator().manual_seed(cfg["aeroblade"]["seed"])
        errs = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch):
                x01 = torch.from_numpy(imgs[i:i + batch]).cuda().permute(0, 3, 1, 2).float() / 255.0
                rec = reconstruct(ae, kind, x01 * 2 - 1, generator)
                f0 = metric.net(metric.scaling_layer(x01 * 2 - 1))
                f1 = metric.net(metric.scaling_layer(rec * 2 - 1))
                d = (lpips.normalize_tensor(f0[layer]) - lpips.normalize_tensor(f1[layer])) ** 2
                errs.append(metric.lins[layer](d).mean((1, 2, 3)).float().cpu().numpy())
        cols.append(np.concatenate(errs))
        del ae
    assert len(cols) == len(cfg["aeroblade"]["autoencoders"])
    return np.stack(cols, 1)


def main(data_root, out, cfg, limit=0):
    meta = load_split(data_root, limit)
    err = reconstruction_errors(load_images(meta, data_root), cfg)
    return save_results(meta, -err.min(1), out, "aeroblade", cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(a.data_root, a.out, load_config(), a.limit)
