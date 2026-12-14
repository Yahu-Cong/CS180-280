"""A small CNN that classifies real vs generated from per-pixel 3D maps. Three input versions:

  e     1 channel : the disagreement E = 1 - N_D.N_P
  diff  3 channels: the vector difference N_D - N_P (size and direction of the disagreement)
  both  6 channels: N_D and N_P stacked (the network sees both normal fields)

Invalid pixels are set to 0. Validation AUROC picks the best epoch; the caller uses the test split afterwards.
"""
import numpy as np

INPUTS = ("e", "diff", "both")


def load_maps(maps_dir, image_id):
    """One image's stored maps as (7, H, W) float16: E, N_D (3), N_P (3); invalid pixels set to 0."""
    z = np.load(f"{maps_dir}/{image_id}.npz")
    valid = z["valid"][None].astype(np.float32)
    parts = [np.nan_to_num(z["E"].astype(np.float32))[None],
             np.moveaxis(z["Nd"].astype(np.float32), -1, 0), np.moveaxis(z["Np"].astype(np.float32), -1, 0)]
    return (np.concatenate(parts, 0) * valid).astype(np.float16)


def make_input(X, kind):
    """Select / combine the stored channels for one input version. X: (N, 7, H, W) float16."""
    if kind == "e":
        return X[:, :1]
    if kind == "both":
        return X[:, 1:7]
    if kind == "diff":
        out = np.empty((len(X), 3) + X.shape[2:], dtype=np.float16)
        for i in range(0, len(X), 256):                      # in chunks, computed in float32
            out[i:i + 256] = (X[i:i + 256, 1:4].astype(np.float32) - X[i:i + 256, 4:7].astype(np.float32))
        return out
    raise ValueError(kind)


def build_net(in_channels, dropout):
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(in_channels, 16), block(16, 32), block(32, 64), block(64, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 1))


def train(X, y, fold, cfg, auroc, log=print):
    """Train on fold == "train", keep the epoch with the best validation AUROC. Returns the net on the GPU.

    X: (N, C, H, W) float16 array, y: (N,) 0/1, fold: (N,) array of "train" / "val" / "test".
    """
    import torch
    import torch.nn as nn

    c = cfg["cnn"]
    torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    net = build_net(X.shape[1], c["dropout"]).cuda()
    opt = torch.optim.Adam(net.parameters(), c["lr"], weight_decay=c["weight_decay"])
    tr, va = np.where(fold == "train")[0], np.where(fold == "val")[0]
    pos_weight = (1 - y[tr]).sum() / max(y[tr].sum(), 1)       # fakes outnumber reals 5:1
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)).cuda())
    shift = c["shift_pixels"]
    best, best_state = -1.0, None
    for ep in range(c["epochs"]):
        net.train()
        rng.shuffle(tr)
        for i in range(0, len(tr), c["batch_size"]):
            b = tr[i:i + c["batch_size"]]
            xb = torch.from_numpy(X[b].astype(np.float32)).cuda()
            dx, dy = rng.integers(0, shift + 1, 2)             # random crop, padded back to full size
            h = xb.shape[-1] - shift
            pad = shift // 2
            xb = torch.nn.functional.pad(xb[:, :, dy:dy + h, dx:dx + h], (pad, pad, pad, pad))
            loss = lossf(net(xb).squeeze(1), torch.from_numpy(y[b].astype(np.float32)).cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = auroc(y[va], predict(net, X, va))
        log(f"epoch {ep + 1:2d}  val AUROC {a:.3f}")
        if a > best:
            best, best_state = a, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best


def predict(net, X, idx, batch=128):
    """Logits for X[idx] (higher = more likely generated)."""
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            xb = torch.from_numpy(X[idx[i:i + batch]].astype(np.float32)).cuda()
            out.append(net(xb).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)
