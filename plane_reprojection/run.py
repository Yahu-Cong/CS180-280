"""Score annotated images and save inspectable RGB/depth overlays."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import Settings, score_edge
from .dataset import digest


def sharpness(image):
    # 灰度图的离散拉普拉斯能量作为清晰度对照；不使用深度、标注或来源标签。
    gray = np.asarray(image.convert("L"), dtype=float) / 255
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4 * gray[1:-1, 1:-1]
    )

    # 对数仅压缩数值范围；这是固定的图像特征，不是训练得到的检测器。
    return float(np.log1p(1000 * np.mean(lap**2)))


def draw_line(draw, line, size, fill):
    # 把 a*x+b*y+c=0 的无限直线延伸到画布边界，越界部分由绘图库裁剪。
    a, b, c = line
    w, h = size

    # 用绝对值较大的系数作分母，避免近竖直/水平直线出现除以极小数的问题。
    if abs(b) > abs(a):
        endpoints = [(0, -c / b), (w - 1, -(a * (w - 1) + c) / b)]
    else:
        endpoints = [(-c / a, 0), (-(b * (h - 1) + c) / a, h - 1)]

    draw.line(endpoints, fill=fill, width=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--focal-scale",
        type=float,
        default=1.0,
        help="Sensitivity analysis only; holds depth fixed",
    )
    p.add_argument("--gap", type=float, default=5.0)
    args = p.parse_args()

    settings = Settings(edge_gap_pixels=args.gap)
    rows = [
        json.loads(l) for l in (args.sample / "manifest.jsonl").read_text().splitlines()
    ]
    annotations = {a["id"]: a for a in json.loads(args.annotations.read_text())}
    # 必须先为全部样本明确填写可用或不可用状态，不能只提交容易评分的图像。
    if set(annotations) != {r["id"] for r in rows}:
        raise ValueError("annotation_ids_do_not_match_sample")
    if any(a["status"] not in ["eligible", "ineligible"] for a in annotations.values()):
        raise ValueError("annotation_incomplete")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "overlays").mkdir(exist_ok=True)

    results = []
    for row in rows:
        annotation = annotations[row["id"]]
        image = Image.open(args.sample / row["image"]).convert("RGB")
        if digest(args.sample / row["image"]) != row["image_sha256"]:
            raise ValueError(f'image_changed_since_preparation: {row["id"]}')

        # 不可用图像也保留在逐图结果中；缺失分数用 None，不用零分冒充低误差。
        result = {
            **row,
            "annotation_status": annotation["status"],
            "reason": annotation.get("reason", ""),
            "image_sharpness": sharpness(image),
            "status": "insufficient_structure",
            "score": None,
            "edges": [],
        }

        if annotation["status"] == "eligible":
            if not annotation["edges"]:
                raise ValueError("eligible_image_has_no_edges")

            # 读取与当前图像绑定的深度和内参，既核对哈希，也核对像素尺寸。
            with np.load(args.sample / "depth" / f'{row["id"]}.npz') as cache:
                depth, K = cache["depth"], cache["K"].copy()
                if str(cache["image_sha256"]) != row["image_sha256"]:
                    raise ValueError(f'stale_depth_cache: {row["id"]}')

            if depth.shape != (image.height, image.width):
                raise ValueError("depth_image_size_mismatch")

            # 焦距诊断只缩放 fx/fy；主点、深度和标注固定，且不改写原始缓存。
            K[0, 0] *= args.focal_scale
            K[1, 1] *= args.focal_scale
            result["K"] = K.tolist()
            result["depth_range"] = [float(np.nanmin(depth)), float(np.nanmax(depth))]
            result["status"] = "quality_rejected"

            canvas = image.copy()
            draw = ImageDraw.Draw(canvas)
            for ann in annotation["edges"]:
                for poly in ann["regions"]:
                    draw.polygon([tuple(p) for p in poly], outline="cyan", width=2)
                # 绿色是 RGB 目视标注的参考线段，青色是用于拟合的平面内部区域。
                draw.line([tuple(x) for x in ann["edge"]], fill="lime", width=3)

                try:
                    scored = {"status": "ok", **score_edge(depth, K, ann, settings)}
                    # 红色是由预测深度拟合两平面、求交后投影回来的直线。
                    draw_line(draw, scored["predicted_line"], image.size, "red")
                except ValueError as exc:
                    scored = {"status": "rejected", "reason": str(exc)}
                result["edges"].append(scored)

            # 一张图可标多条棱边；只对通过质量检查的棱边取中位数作为图像分数。
            # 若全部失败，保留 quality_rejected 和每条棱边的拒绝原因。
            scores = [e["score"] for e in result["edges"] if e["status"] == "ok"]
            if scores:
                result.update(status="ok", score=float(np.median(scores)))

            valid = depth[np.isfinite(depth) & (depth > 0)]
            # 百分位裁剪仅用于深度图显示，不改变用于拟合的深度值。
            lo, hi = np.percentile(valid, [2, 98])
            depth_image = Image.fromarray(
                np.uint8(np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1) * 255)
            ).convert("RGB")

            panel = Image.new("RGB", (image.width * 2, image.height + 24), "white")
            panel.paste(canvas, (0, 0))
            panel.paste(depth_image, (image.width, 0))
            ImageDraw.Draw(panel).text(
                (5, image.height + 5),
                f'{row["id"]} | {result["status"]} | score={result["score"]}',
                fill="black",
            )
            panel.save(args.output / "overlays" / f'{row["id"]}.jpg', quality=95)

        results.append(result)

    (args.output / "scores.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in results)
    )
    (args.output / "settings.json").write_text(
        json.dumps(
            {
                **asdict(settings),
                "focal_scale": args.focal_scale,
                # 将评分参数绑定到具体标注与样本清单，方便日后核对实验版本。
                "annotations_sha256": digest(args.annotations),
                "manifest_sha256": digest(args.sample / "manifest.jsonl"),
                "aggregate": "median of valid edges",
                "higher_score": "more likely generated",
            },
            indent=2,
        )
        + "\n"
    )
    print(f'Scored {sum(r["status"]=="ok" for r in results)}/{len(results)} images.')


if __name__ == "__main__":
    main()
