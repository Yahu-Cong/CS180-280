"""Audit the curated indoor CSV/JPEG dataset and prepare split-preserving samples."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

SOURCES = ["real", "sd21", "sdxl", "sd3", "dalle3", "midjourney6"]
# CSV 使用 midjourney；评分接口沿用 midjourney6，读取时统一名称。
SOURCE_NAMES = {s: s for s in SOURCES[:-1]} | {"midjourney": "midjourney6"}
SPLITS = ("train", "val", "test")
SIZE = 256
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "dataset"
COLUMNS = (
    "split", "caption_group", "source", "instance", "path",
    "source_shard", "source_row", "caption_bucket",
)


def digest(path):
    # 对文件原始字节计算指纹，用于确认输入、缓存和实验记录是否对应。
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def metadata(root):
    """Read trusted group assignments; the CSV does not contain caption text."""
    root = Path(root).resolve()
    rows, paths, origins = [], set(), set()
    groups = defaultdict(list)
    with (root / "metadata.csv").open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing_metadata_columns: {sorted(missing)}")
        for line, raw in enumerate(reader, 2):
            if any(raw.get(k) is None or not raw[k].strip() for k in COLUMNS):
                raise ValueError(f"empty_metadata_field: line {line}")
            split, group, source = raw["split"], raw["caption_group"], raw["source"]
            if split not in SPLITS or source not in SOURCE_NAMES:
                raise ValueError(f"invalid_split_or_source: line {line}")
            if not re.fullmatch(r"c\d+", group):
                raise ValueError(f"invalid_caption_group: line {line}")
            try:
                instance, row, bucket = (int(raw[k]) for k in ("instance", "source_row", "caption_bucket"))
            except ValueError as exc:
                raise ValueError(f"invalid_metadata_integer: line {line}") from exc
            if instance < 0 or row < 0 or not 0 <= bucket < 100:
                raise ValueError(f"invalid_metadata_integer: line {line}")
            # 路径必须与这一行的划分、组、来源和实例一一对应，避免读错图像。
            expected = f"{split}/{group}/{source}_{instance}.jpg"
            if raw["path"] != expected:
                raise ValueError(f"image_path_does_not_match_metadata: line {line}")
            if not re.fullmatch(r"data/(train|validation)-\d{5}-of-\d{5}\.parquet", raw["source_shard"]):
                raise ValueError(f"invalid_original_shard_or_original_test: line {line}")
            # 新目录名可以改变，但同一原始分片中的同一行不能被登记两次。
            origin = (raw["source_shard"], row)
            if expected in paths or origin in origins:
                raise ValueError(f"duplicate_path_or_original_record: line {line}")
            paths.add(expected)
            origins.add(origin)
            # CSV 没有 caption 原文；直接保留已有组编号，不能重新按文本筛选。
            record = {
                "split": split, "caption_group": group, "caption_id": group,
                "source": SOURCE_NAMES[source], "dataset_source": source,
                "label": int(source != "real"), "instance": instance,
                "path": expected, "source_shard": raw["source_shard"],
                "source_row": row, "caption_bucket": bucket,
            }
            rows.append(record)
            groups[group].append(record)
    if not rows:
        raise ValueError("empty_dataset")
    # 按组检查防止数据泄漏；同一 caption 的所有来源和实例必须在同一划分。
    for group, members in groups.items():
        if len({r["split"] for r in members}) != 1:
            raise ValueError(f"caption_group_crosses_splits: {group}")
        if len({r["caption_bucket"] for r in members}) != 1:
            raise ValueError(f"inconsistent_caption_bucket: {group}")
        instances = defaultdict(set)
        for r in members:
            instances[r["source"]].add(r["instance"])
        # 六种来源都应有完整的 0..N 实例；额外实例不是图像变换版本。
        expected = set(range(max(r["instance"] for r in members) + 1))
        if set(instances) != set(SOURCES) or any(v != expected for v in instances.values()):
            raise ValueError(f"incomplete_source_instances: {group}")
    # 固定读取顺序，使 CSV 行顺序的变化不会改变同一种子的抽样结果。
    return sorted(rows, key=lambda r: r["path"])


def _inspect(root, rows):
    """Decode every image and check byte duplicates across the existing splits."""
    root = Path(root)
    hashes, duplicates = {}, defaultdict(list)
    dimensions, formats, modes = Counter(), Counter(), Counter()
    errors, total_bytes = [], 0
    listed = {r["path"] for r in rows}
    present, ignored = set(), []
    for split in SPLITS:
        for directory, _, filenames in os.walk(root / split):
            for name in filenames:
                relative = (Path(directory) / name).relative_to(root).as_posix()
                if name == ".DS_Store":
                    ignored.append(relative)
                else:
                    present.add(relative)
    # 双向核对清单与磁盘：既找缺失文件，也找未登记文件。
    missing, unlisted = sorted(listed - present), sorted(present - listed)
    for r in rows:
        if r["path"] in missing:
            continue
        try:
            data = (root / r["path"]).read_bytes()
            total_bytes += len(data)
            sha = hashlib.sha256(data).hexdigest()
            hashes[r["path"]] = sha
            duplicates[sha].append(r)
            with Image.open(io.BytesIO(data)) as image:
                # Image.open 只读头部；load 强制解码，才能发现损坏的图像内容。
                image.load()
                dimensions[f"{image.width}x{image.height}"] += 1
                formats[image.format] += 1
                modes[image.mode] += 1
                if image.size != (SIZE, SIZE) or image.format != "JPEG" or image.mode != "RGB":
                    errors.append({"path": r["path"], "error": "expected_256x256_RGB_JPEG"})
        except (OSError, ValueError) as exc:
            errors.append({"path": r["path"], "error": str(exc)})
    repeated = [
        {"sha256": sha, "paths": [r["path"] for r in members],
         "splits": sorted({r["split"] for r in members}),
         "caption_groups": sorted({r["caption_id"] for r in members})}
        for sha, members in sorted(duplicates.items()) if len(members) > 1
    ]
    # 哈希只能发现字节相同的副本；同一划分内保留，跨划分则令审计失败。
    leaking = [r for r in repeated if len(r["splits"]) > 1]
    groups = defaultdict(list)
    for r in rows:
        groups[r["caption_id"]].append(r)
    # 重复图像关联的组可能被统一划分，因此只记录桶值例外，不据此重新切分。
    exceptions = []
    for group, members in sorted(groups.items()):
        r = members[0]
        bucket = r["caption_bucket"]
        expected = "train" if bucket < 70 else "val" if bucket < 85 else "test"
        if r["split"] != expected:
            exceptions.append({"caption_group": group, "caption_bucket": bucket,
                               "hash_split": expected, "actual_split": r["split"]})
    by_source = Counter((r["split"], r["source"]) for r in rows)
    report = {
        "dataset_format": "cocoai_indoor_split_v1",
        "metadata_sha256": digest(root / "metadata.csv"),
        "records": len(rows), "caption_groups": len(groups),
        "by_split": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
        "by_split_source": {f"{s}/{m}": n for (s, m), n in sorted(by_source.items())},
        "caption_groups_by_split": {s: sum(v[0]["split"] == s for v in groups.values()) for s in SPLITS},
        "caption_group_size_counts": dict(sorted(Counter(len(v) for v in groups.values()).items())),
        "instance_counts": dict(sorted(Counter(r["instance"] for r in rows).items())),
        "original_split_counts": dict(sorted(Counter(Path(r["source_shard"]).name.split("-")[0] for r in rows).items())),
        "caption_text_available": False,
        "hash_rule_verification": "bucket assignments checked; caption text absent, so SHA-1 and lexicographic exception choice cannot be recomputed",
        "hash_split_exceptions": exceptions,
        "image_dimensions": dict(dimensions), "image_formats": dict(formats), "image_modes": dict(modes),
        "image_bytes": total_bytes, "unique_image_sha256": len(duplicates),
        "duplicate_image_sets": repeated,
        "duplicate_image_records": sum(len(r["paths"]) for r in repeated),
        "extra_duplicate_copies": sum(len(r["paths"]) - 1 for r in repeated),
        "cross_split_duplicate_sets": leaking,
        "caption_group_overlap": {"train/val": 0, "train/test": 0, "val/test": 0},
        "missing_files": missing, "unlisted_files": unlisted, "image_errors": errors,
        "ignored_non_image_files": sorted(ignored),
        "valid": not (missing or unlisted or errors or leaking),
    }
    return report, hashes


def audit(root, output=None):
    # 先验证元数据结构，再检查实际文件；返回的 valid 供命令行决定退出状态。
    report, _ = _inspect(root, metadata(root))
    if output is not None:
        write_json(output, report)
    return report


def _contact_sheets(output, rows):
    # 每页 12 张，只显示匿名 ID，避免标注时直接看到来源标签。
    for start in range(0, len(rows), 12):
        sheet = Image.new("RGB", (SIZE * 4, (SIZE + 24) * 3), "white")
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(rows[start : start + 12]):
            x, y = (k % 4) * SIZE, (k // 4) * (SIZE + 24)
            with Image.open(output / r["image"]) as image:
                sheet.paste(image, (x, y))
            draw.text((x + 5, y + SIZE + 5), r["id"], fill="black")
        sheet.save(output / f"blind_contact_{start//12+1}.jpg", quality=95)


def prepare(root, output, groups=None, seed=180, split="train", instances="all", contact_sheets=True):
    """Preserve a single split and copy its existing JPEG bytes without resampling."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError("output_must_be_outside_dataset")
    # 重新抽样会改变图像集合，不能覆盖已经与旧集合绑定的标注或深度缓存。
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("output_must_be_empty_to_protect_annotations_and_caches")
    if split not in SPLITS or instances not in ("all", "first"):
        raise ValueError("invalid_split_or_instance_policy")
    if groups is not None and groups <= 0:
        raise ValueError("groups_must_be_positive")
    rows = metadata(root)
    available = sorted({r["caption_id"] for r in rows if r["split"] == split})
    if not available or (groups is not None and groups > len(available)):
        raise ValueError("not_enough_caption_groups_in_selected_split")
    # 抽样单位是完整 caption 组，不是单张图像；只在指定划分内无放回抽取。
    chosen = set(available if groups is None else np.random.default_rng(seed).choice(available, groups, replace=False))
    candidates = [r for r in rows if r["split"] == split and r["caption_id"] in chosen]
    selected = [dict(r) for r in candidates if instances == "all" or r["instance"] == 0]
    # 即使只导出 train，也审计全部划分，才能发现它与 val/test 的重复图像。
    report, hashes = _inspect(root, rows)
    if not report["valid"]:
        raise ValueError("dataset_audit_failed: run the audit command for details")
    # ID 隐去文件名中的来源信息；来源只保留在单独的 manifest 中供评估使用。
    for r in selected:
        r["id"] = hashlib.sha256(f'indoor_split_v1|{r["path"]}'.encode()).hexdigest()[:16]
        r["image"] = f'images/{r["id"]}.jpg'
        r["input_size"] = [SIZE, SIZE]
        r["image_sha256"] = hashes[r["path"]]
    if len({r["id"] for r in selected}) != len(selected):
        raise ValueError("image_id_collision")
    selected.sort(key=lambda r: r["id"])
    (output / "images").mkdir(parents=True, exist_ok=True)
    for r in selected:
        data = (root / r["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["image_sha256"]:
            raise ValueError(f'image_changed_during_preparation: {r["path"]}')
        # 复制已有 JPEG 字节，避免再次压缩引入纹理差异或改变标注坐标。
        (output / r["image"]).write_bytes(data)
    (output / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8"
    )
    # 标注模板不含来源、caption 或预测结果；pending 必须经目视检查后填写。
    write_json(output / "annotation_template.json", [
        {"id": r["id"], "status": "pending", "reason": "", "edges": []} for r in selected
    ])
    if contact_sheets:
        _contact_sheets(output, selected)
    write_json(output / "dataset_audit.json", report)
    write_json(output / "sampling.json", {
        "dataset_format": report["dataset_format"], "metadata_sha256": report["metadata_sha256"],
        "split": split, "seed": seed, "groups": len(chosen), "images": len(selected),
        "eligible_caption_groups": len(available), "instances": instances,
        "omitted_instance_records": len(candidates) - len(selected),
        "size": SIZE, "preprocessing": "byte-for-byte copy of existing 256x256 RGB JPEG; no crop, resize or re-encoding",
        "selection": "all groups" if groups is None else "uniform caption-group sampling without replacement",
        "source_mapping": SOURCE_NAMES, "caption_id": "existing caption_group; caption text is not supplied",
    })
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "prepare"])
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=SPLITS, default="train")
    p.add_argument("--groups", type=int, help="Sample this many caption groups; omit to keep all groups in the split")
    p.add_argument("--seed", type=int, default=180)
    p.add_argument("--instances", choices=["all", "first"], default="all")
    p.add_argument("--no-contact-sheets", action="store_true")
    args = p.parse_args()
    if args.action == "audit":
        result = audit(args.root, args.output)
        print(json.dumps(result, indent=2))
        if not result["valid"]:
            raise SystemExit(1)
    else:
        selected = prepare(args.root, args.output, args.groups, args.seed, args.split,
                           args.instances, not args.no_contact_sheets)
        print(f"Prepared {len(selected)} blinded images from {len({r['caption_id'] for r in selected})} {args.split} caption groups.")


if __name__ == "__main__":
    main()
