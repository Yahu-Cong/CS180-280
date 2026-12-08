"""Controlled tests of the measurement, not an AI-image detection benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import score_edge


def scene(offset=0.0, noise=0.0, outliers=0.0, seed=180):
    # 构造已知内参下的两个平面，以解析深度检验算法；不需要真实图像或深度模型。
    w, h, f = 320, 240, 260.0
    K = np.array([[f, 0, 160], [0, f, 120], [0, 0, 1.0]])
    v, u = np.mgrid[:h, :w]
    x = (u - 160) / f
    # x=X/Z 是归一化像素坐标；两平面方程为 Z-0.5X=4 和 Z+0.5X=4+offset。
    # offset=0 时交线投影到 u=160；偏移右侧平面后仍保留原参考线以测量不一致。
    depth = np.where(u < 160, 4 / (1 - 0.5 * x), (4 + offset) / (1 + 0.5 * x))

    rng = np.random.default_rng(seed)
    # 乘性噪声的幅度随深度变化；再对指定比例的点施加大扰动，模拟离群深度。
    depth *= 1 + rng.normal(0, noise, depth.shape)
    bad = rng.random(depth.shape) < outliers
    depth[bad] *= rng.uniform(0.4, 1.6, bad.sum())

    # 两块内部区域与参考线留出间隔，确保评分确实依靠表面内部拟合。
    annotation = {
        "edge": [[160, 30], [160, 210]],
        "regions": [
            [[25, 30], [135, 30], [135, 210], [25, 210]],
            [[185, 30], [295, 30], [295, 210], [185, 210]],
        ],
    }
    return depth, K, annotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    # 分别检查理想几何、普通噪声、离群点和已知错位对误差的影响。
    # 这些结果验证几何计算是否符合预期，不是实拍/生成图像的检测性能。
    cases = [
        ("consistent", 0, 0, 0),
        ("depth_noise", 0, 0.005, 0),
        ("outliers_20pct", 0, 0.003, 0.2),
        ("offset_0.2", 0.2, 0, 0),
        ("offset_0.5", 0.5, 0, 0),
    ]

    results = []
    panel = Image.new("RGB", (320 * len(cases), 270), "white")
    for j, (name, offset, noise, outliers) in enumerate(cases):
        depth, K, ann = scene(offset, noise, outliers)
        # 与真实数据调用同一个评分函数，避免合成实验使用另一套计算逻辑。
        score = score_edge(depth, K, ann)
        results.append(
            {
                "case": name,
                "offset": offset,
                "noise": noise,
                "outliers": outliers,
                **score,
            }
        )

        image = Image.fromarray(np.uint8(np.clip(depth / 6 * 255, 0, 255))).convert(
            "RGB"
        )
        draw = ImageDraw.Draw(image)
        draw.line([tuple(p) for p in ann["edge"]], fill="lime", width=3)
        a, b, c = score["predicted_line"]
        if abs(a) > 1e-8:
            draw.line([(-c / a, 0), (-(b * 239 + c) / a, 239)], fill="red", width=2)

        panel.paste(image, (320 * j, 0))
        ImageDraw.Draw(panel).text(
            (320 * j + 6, 243),
            f'{name}: {score["median_distance_px"]:.3f} px',
            fill="black",
        )

    (args.output / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    panel.save(args.output / "controlled_geometry.png")
    print(
        json.dumps(
            [
                {k: r[k] for k in ["case", "score", "median_distance_px"]}
                for r in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
