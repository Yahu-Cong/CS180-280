"""Instance segmentation wrapper. Spec's default choice (Sec 3 Step 2):
Mask R-CNN or a YOLO-seg model pretrained on COCO. Using YOLOv8s-seg
(ultralytics) here -- easy to install locally, CPU-feasible for ~8.6k
256x256 images, no Detectron2/CUDA dependency required.
"""
import numpy as np

_MODEL = None


def load_detector(model_name="yolov8s-seg.pt", device=None):
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        import torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else (
                "cuda" if torch.cuda.is_available() else "cpu")
        _MODEL = YOLO(model_name)
        _MODEL.to(device)
    return _MODEL


def segment_image(model, image_path, conf=0.25):
    """Returns list of dicts: cls (str), score (float), bbox (x1,y1,x2,y2),
    mask (HxW bool array at the image's native resolution)."""
    results = model.predict(image_path, verbose=False, conf=conf)[0]
    if results.boxes is None or results.masks is None:
        return []
    h, w = results.orig_shape
    masks = results.masks.data.cpu().numpy()  # (N, mh, mw), model's internal res
    out = []
    for i in range(len(results.boxes)):
        cls_idx = int(results.boxes.cls[i])
        cls_name = results.names[cls_idx]
        score = float(results.boxes.conf[i])
        bbox = results.boxes.xyxy[i].cpu().numpy()
        mask = masks[i]
        if mask.shape != (h, w):
            import cv2
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        out.append({
            "cls": cls_name,
            "score": score,
            "bbox": bbox,
            "mask": mask.astype(bool),
        })
    return out
