"""Training loop shared by the two trained image classifiers (CNNSpot, NPR)."""
import numpy as np

from common import auroc

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(batch_uint8):
    """(N, H, W, 3) uint8 -> normalized float tensor (N, 3, H, W) on the GPU."""
    import torch
    x = torch.from_numpy(batch_uint8).cuda().float() / 255.0
    x = (x - torch.from_numpy(MEAN).cuda()) / torch.from_numpy(STD).cuda()
    return x.permute(0, 3, 1, 2).contiguous()


def random_crop_flip(img, crop, rng):
    """Random crop of size `crop` and random horizontal flip of one (H, W, 3) uint8 image."""
    h, w = img.shape[:2]
    y, x = rng.integers(0, h - crop + 1), rng.integers(0, w - crop + 1)
    out = img[y:y + crop, x:x + crop]
    return out[:, ::-1] if rng.random() < 0.5 else out


def predict(net, imgs, idx, batch=64):
    """Logits for imgs[idx] at full image size (no cropping)."""
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            out.append(net(to_tensor(imgs[idx[i:i + batch]])).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)


def train_classifier(net, imgs, y, fold, augment, lr, cfg, log=print):
    """Train on fold == "train"; keep the epoch with the best validation AUROC. Returns (net, best_val_auroc).

    augment(img_uint8_HWC, rng) -> img_uint8_HWC is applied to every training image on the fly.
    """
    import torch
    import torch.nn as nn

    c = cfg["train"]
    torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    net = net.cuda()
    opt = torch.optim.Adam(net.parameters(), lr)
    tr, va = np.where(fold == "train")[0], np.where(fold == "val")[0]
    pos_weight = (1 - y[tr]).sum() / max(y[tr].sum(), 1)            # fakes outnumber reals 5:1
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)).cuda())
    best, best_state = -1.0, None
    for ep in range(c["epochs"]):
        net.train()
        rng.shuffle(tr)
        for i in range(0, len(tr), c["batch_size"]):
            b = tr[i:i + c["batch_size"]]
            xb = to_tensor(np.stack([augment(imgs[j], rng) for j in b]))
            loss = lossf(net(xb).squeeze(1), torch.from_numpy(y[b].astype(np.float32)).cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = auroc(y[va], predict(net, imgs, va))
        log(f"epoch {ep + 1:2d}  val AUROC {a:.3f}")
        if a > best:
            best, best_state = a, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best
