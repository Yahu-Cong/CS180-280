"""Control D: frozen DINOv2 ViT-L/14 embedding of the RGB image (CLS token), same linear head as the 3D embeddings."""
import numpy as np


def dino_features(imgs, model_id, batch=64):
    """(N, 1024) CLS embeddings of (N, H, W, 3) uint8 images (resized to 224, ImageNet normalization)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(imgs), batch):
            x = proc(images=list(imgs[i:i + batch]), return_tensors="pt")["pixel_values"].cuda().half()
            feats.append(model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(feats)
