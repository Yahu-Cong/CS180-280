"""Cache frozen metric depth and camera intrinsics; no source labels enter inference."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .dataset import digest


def main():
    # 为每张实际输入图像缓存深度和 K；此阶段不使用真实性或生成器标签。
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--depth-model", type=Path, required=True)
    p.add_argument("--geocalib-weights", type=Path)
    p.add_argument(
        "--intrinsics", type=Path, help="Optional JSON mapping image ID to 3x3 K"
    )
    p.add_argument(
        "--nominal-focal",
        type=float,
        help="Explicit fallback: focal/max(width,height); not calibration",
    )
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    # 内参只能选一种来源：GeoCalib、外部标定值或显式指定的近似焦距。
    # 不允许失败后悄悄换成另一种来源，否则各图的几何假设会不一致。
    if (
        sum(
            x is not None
            for x in [args.geocalib_weights, args.intrinsics, args.nominal_focal]
        )
        != 1
    ):
        p.error("Choose exactly one calibration source")

    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    torch.set_num_threads(args.threads)
    torch.manual_seed(180)
    processor = AutoImageProcessor.from_pretrained(
        args.depth_model, local_files_only=True, use_fast=False
    )
    # eval 关闭训练时行为，后面的 inference_mode 关闭梯度记录；这里只做推理。
    model = AutoModelForDepthEstimation.from_pretrained(
        args.depth_model, local_files_only=True
    ).eval()

    calibrator = None
    supplied = json.loads(args.intrinsics.read_text()) if args.intrinsics else {}
    if args.geocalib_weights:
        from geocalib import GeoCalib

        calibrator = GeoCalib(weights=str(args.geocalib_weights)).eval()

    rows = [
        json.loads(l) for l in (args.sample / "manifest.jsonl").read_text().splitlines()
    ]
    cache = args.sample / "depth"
    cache.mkdir(exist_ok=True)

    provenance = {
        "depth_model": str(args.depth_model.resolve()),
        "depth_weights_sha256": digest(args.depth_model / "model.safetensors"),
        "model_config": json.loads((args.depth_model / "config.json").read_text()),
        "calibration": (
            "geocalib-pinhole"
            if calibrator
            else ("provided" if supplied else "nominal")
        ),
        "calibration_sha256": (
            digest(args.geocalib_weights or args.intrinsics)
            if args.geocalib_weights or args.intrinsics
            else None
        ),
        "nominal_focal": args.nominal_focal,
        "torch": torch.__version__,
        "depth_convention": "optical-axis z; metric indoor model",
        "device": "cpu",
        "threads": args.threads,
        "torch_seed_per_image": 180,
    }
    # 权重、配置和运行选项共同形成缓存指纹，防止复用不同设置生成的结果。
    fingerprint = hashlib.sha256(
        json.dumps(provenance, sort_keys=True).encode()
    ).hexdigest()

    for i, row in enumerate(rows):
        if digest(args.sample / row["image"]) != row["image_sha256"]:
            raise ValueError(f'image_changed_since_preparation: {row["id"]}')

        target = cache / f'{row["id"]}.npz'
        # 只有配置指纹与输入图像哈希都相同，才跳过该图，支持中断后继续。
        if target.exists():
            with np.load(target) as old:
                if (
                    str(old["fingerprint"]) == fingerprint
                    and str(old["image_sha256"]) == row["image_sha256"]
                ):
                    continue

        started = time.monotonic()
        # 每图重置随机种子，避免断点续跑时因跳过前面的图而改变随机初始化。
        torch.manual_seed(180)
        image = Image.open(args.sample / row["image"]).convert("RGB")
        w, h = image.size

        with torch.inference_mode():
            output = model(**processor(images=image, return_tensors="pt"))
            # 模型输出分辨率可能不同；还原到输入图尺寸，使深度与标注像素对齐。
            depth = torch.nn.functional.interpolate(
                output.predicted_depth[:, None],
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            )[0, 0].numpy()

        if calibrator:
            # GeoCalib 读取同一张 RGB 图像，张量从 HWC/0..255 转为 CHW/0..1。
            tensor = (
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
                / 255
            )
            result = calibrator.calibrate(tensor)
            camera = result["camera"]
            focal = camera.f[0].detach().cpu().numpy()
            center = camera.c[0].detach().cpu().numpy()
            # 提取针孔相机的 fx、fy、cx、cy；本实验不使用重力方向输出。
            K = np.array(
                [[focal[0], 0, center[0]], [0, focal[1], center[1]], [0, 0, 1.0]]
            )
        elif supplied:
            K = np.asarray(supplied[row["id"]], dtype=float)
        else:
            f = args.nominal_focal * max(w, h)
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

        if not np.isfinite(depth).all() or not (depth > 0).all():
            raise ValueError(f'invalid_depth_prediction: {row["id"]}')
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or K[0, 0] <= 0
            or K[1, 1] <= 0
        ):
            raise ValueError(f'invalid_camera_prediction: {row["id"]}')

        # 将输入哈希一起写入缓存，评分时再次核对，避免深度与图像错配。
        np.savez_compressed(
            target,
            depth=depth.astype("float32"),
            K=K,
            fingerprint=fingerprint,
            image_sha256=row["image_sha256"],
        )
        print(
            f'{i+1}/{len(rows)} {row["id"]}: {time.monotonic()-started:.1f}s',
            flush=True,
        )

    (args.sample / "inference.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
