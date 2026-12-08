"""NPR (Tan et al., CVPR 2024): a small ResNet on neighboring-pixel relationships.

    python npr.py --data-root DATA --out results [--limit 4]

The network sees x - upsample(downsample(x, 0.5)) (nearest neighbor), which keeps only the local pixel
relationships left by up-sampling layers. Architecture as in the official repository: a 3x3 stride-2 stem,
max-pool, ResNet bottleneck stages 1 (3 blocks) and 2 (4 blocks), global average pool, one linear layer.
Re-implemented from the paper and the official code, trained from scratch on our train split only.
Checked against the official repository: Adam lr 1e-4, random crop 224 + flip, ImageNet normalization, no blur/JPEG
by default, evaluation on the uncropped image. Differences: class-weighted loss (our data are 5:1 fake:real),
epoch chosen by val AUROC, no learning-rate decay (the official 0.9 per 20 epochs does not apply in 20 epochs).
"""
import argparse

import numpy as np
from common import load_config, load_images, load_split, save_results
from train_utils import predict, random_crop_flip, train_classifier


def build_npr_net():
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models.resnet import Bottleneck

    class NPRNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.pool = nn.MaxPool2d(3, stride=2, padding=1)
            self.layer1 = self._stage(64, 64, 3, stride=1)
            self.layer2 = self._stage(256, 128, 4, stride=2)
            self.fc = nn.Linear(512, 1)

        @staticmethod
        def _stage(cin, planes, blocks, stride):
            down = nn.Sequential(nn.Conv2d(cin, planes * 4, 1, stride=stride, bias=False), nn.BatchNorm2d(planes * 4))
            layers = [Bottleneck(cin, planes, stride, down)]
            layers += [Bottleneck(planes * 4, planes) for _ in range(blocks - 1)]
            return nn.Sequential(*layers)

        def forward(self, x):                     # x: (N, 3, H, W) with even H and W
            half = F.interpolate(x, scale_factor=0.5, mode="nearest")
            npr = x - F.interpolate(half, scale_factor=2.0, mode="nearest")
            x = self.pool(F.relu(self.bn1(self.conv1(npr * 2.0 / 3.0))))
            x = self.layer2(self.layer1(x))
            return self.fc(x.mean((2, 3)))
    return NPRNet()


def main(data_root, out, cfg, limit=0):
    meta = load_split(data_root, limit)
    imgs = load_images(meta, data_root)
    crop = cfg["train"]["crop"]
    net, best = train_classifier(build_npr_net(), imgs, meta.label.values, meta.split.values,
                                 lambda img, rng: np.ascontiguousarray(random_crop_flip(img, crop, rng)),
                                 cfg["npr"]["lr"], cfg)
    score = predict(net, imgs, np.arange(len(meta)))
    print(f"best validation AUROC {best:.3f}")
    return save_results(meta, score, out, "npr", cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(a.data_root, a.out, load_config(), a.limit)
