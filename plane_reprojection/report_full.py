"""Validate saved full-dataset results and regenerate the Chinese experiment tables."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .dataset import DEFAULT_ROOT, SPLITS, SOURCES, digest, write_json
from .full_experiment import overlay, read_rows, summarize_full


def resolve_image(folder, row, root=DEFAULT_ROOT):
    """Resolve a saved relative image pointer, falling back to its manifest path."""
    image = folder / row['image']
    if image.is_file():
        return image
    image = Path(root) / row['path']
    if image.is_file():
        return image
    raise FileNotFoundError(f'{row["id"]}: image_not_found_at_saved_or_manifest_path')


def validate_split(folder, verify_cache=False, root=DEFAULT_ROOT):
    """Check coverage against the frozen manifest, including every failed image."""
    manifest = read_rows(folder / 'manifest.jsonl')
    rows = read_rows(folder / 'scores.jsonl')
    frozen = json.loads((folder / 'candidate_provenance.json').read_text())
    settings = json.loads((folder / 'settings.json').read_text())
    metrics = json.loads((folder / 'metrics.json').read_text())
    # 防止残留 smoke test 汇总或重复行被误当作全量实验完成。
    expected = {r['id']: r for r in manifest}
    actual = {r['id']: r for r in rows}
    if len(expected) != len(manifest) or len(actual) != len(rows) or actual.keys() != expected.keys():
        raise ValueError(f'{folder.name}: incomplete_or_duplicate_records')
    for name in ['manifest', 'candidates']:
        if digest(folder / f'{name}.jsonl') != frozen[f'{name}_sha256']:
            raise ValueError(f'{folder.name}: frozen_{name}_changed')
    if sum(c['total'] for c in metrics['coverage'].values()) != len(rows):
        raise ValueError(f'{folder.name}: stale_metrics')
    cache_fingerprint = hashlib.sha256(json.dumps(settings['inference'], sort_keys=True).encode()).hexdigest()
    cache_archive = None
    if verify_cache and not (folder / 'depth').is_dir():
        cache_archive = ZipFile(folder / 'auxiliary_cache.zip')
    for row in rows:
        original = expected[row['id']]
        for key in ['image_sha256', 'image', 'caption_id', 'source', 'instance', 'split']:
            if row[key] != original[key]:
                raise ValueError(f'{row["id"]}: manifest_mismatch_{key}')
        # 单图分数必须来自全部通过检查候选的中位数，不能挑选误差最小的边。
        accepted = [e['score'] for e in row['edges'] if e['status'] == 'ok']
        if len(accepted) != row['accepted_edges'] or bool(accepted) != (row['status'] == 'ok'):
            raise ValueError(f'{row["id"]}: acceptance_mismatch')
        if accepted and (not np.isfinite(accepted).all() or row['score'] != float(np.median(accepted))):
            raise ValueError(f'{row["id"]}: score_mismatch')
        if not accepted and row['score'] is not None:
            raise ValueError(f'{row["id"]}: rejected_image_has_score')
        if row['status'] != 'inference_failed' and len(row['edges']) != row['candidate_count']:
            raise ValueError(f'{row["id"]}: missing_candidate_results')
        if verify_cache and row['status'] != 'inference_failed':
            if digest(resolve_image(folder, row, root)) != row['image_sha256']:
                raise ValueError(f'{row["id"]}: input_image_changed')
            cache_path = folder / 'depth' / f'{row["id"]}.npz'
            if cache_archive is not None:
                cache_data = BytesIO(cache_archive.read(f'depth/{row["id"]}.npz'))
            else:
                cache_data = cache_path
            with np.load(cache_data) as cache:
                if str(cache['fingerprint']) != cache_fingerprint or str(cache['image_sha256']) != row['image_sha256']:
                    raise ValueError(f'{row["id"]}: cache_provenance_mismatch')
                depth, K = cache['depth'], cache['K']
                if depth.shape != (256, 256) or not np.isfinite(depth).all() or not (depth > 0).all():
                    raise ValueError(f'{row["id"]}: invalid_depth_cache')
                if K.shape != (3, 3) or not np.isfinite(K).all() or not np.array_equal(K, row['K']):
                    raise ValueError(f'{row["id"]}: invalid_intrinsics_cache')
    if cache_archive is not None:
        cache_archive.close()
    for source in SOURCES:
        counts = metrics['coverage'][source]
        subset = [r for r in rows if r['source'] == source]
        if counts['total'] != len(subset) or counts['scored'] != sum(r['status'] == 'ok' for r in subset):
            raise ValueError(f'{folder.name}: stale_source_metrics')
    validation = {'images': len(rows), 'caption_groups': len({r['caption_id'] for r in rows}),
                  'statuses': dict(Counter(r['status'] for r in rows)),
                  'scores_sha256': digest(folder / 'scores.jsonl'), 'cache_verified': verify_cache,
                  'rgb_candidates': sum(r['candidate_count'] for r in rows),
                  'accepted_edges': sum(r['accepted_edges'] for r in rows),
                  'geometry_passed_edges': sum(r['geometry_passed_edges'] for r in rows)}
    return rows, metrics, validation


def metric_text(metric):
    if metric['auroc'] is None:
        return '无法计算'
    value = f"{metric['auroc']:.3f}"
    if metric['ci95'] is not None:
        value += f" [{metric['ci95'][0]:.3f}, {metric['ci95'][1]:.3f}]"
    return value


def report(output, verify_cache=False, root=DEFAULT_ROOT):
    """Build tables from saved metrics; never rerun or tune model inference here."""
    completion = json.loads((output / 'completion.json').read_text())
    if not completion['full_dataset']:
        raise ValueError('only_smoke_test_completed')
    lines = ['# 全量角结构实验：共享评估协议复核', '',
        '**本报告替换此前的同 caption 配对 AUROC 表。** 当前全量图像分数和冻结模型输出不变；'
        'AUROC 按根目录 [`evaluation_protocol.md`](../../../evaluation_protocol.md) 重新计算：'
        '每个生成器与该划分的全部有分数实拍图比较，pooled 是五个 AUROC 的算术平均，'
        '区间使用 1,000 次 caption-group bootstrap。', '',
        '**结果仍属事后探索性分析，不能称为严格遵守协议的独立 test 评估。**'
        '原运行在 train、val、test 上都生成并查看了结果，且没有记录在 val 上比较候选方案并据此选定最终方案；'
        '重算指标无法撤销此前 test 暴露。自动候选实验的参数记录见 `../protocol_snapshot.md`。', '',
        '输入为 8,652 条固定数据记录，所有图像均保留在覆盖率统计中。'
        '可评分仅指数值几何检查通过，不等于发现真实相接的平面。分数越高越倾向生成图。', '']
    checks = {}
    all_metrics = {}
    for split in SPLITS:
        folder = output / split
        rows = read_rows(folder / 'scores.jsonl')
        all_metrics[split] = summarize_full(folder, rows)
        rows, metrics, checks[split] = validate_split(folder, verify_cache, root)
        # 从固定 ID 列表重新生成诊断图，补齐续跑时已完成样本的可视化。
        selected = set(json.loads((folder / 'review_ids.json').read_text()))
        for previous in (folder / 'review_overlays').glob('*.jpg'):
            if previous.stem not in selected:
                previous.unlink()  # 清除 smoke test 的旧抽样图；均可由逐图结果重新生成。
        for row in rows:
            if row['id'] in selected:
                with Image.open(resolve_image(folder, row, root)) as image:
                    overlay(image.convert('RGB'), row, folder / 'review_overlays' / f'{row["id"]}.jpg')
        c = checks[split]
        ok = c['statuses'].get('ok', 0)
        lines += [f'## {split}', '',
            f"共 {c['images']:,} 张 / {c['caption_groups']:,} 个 caption 组，"
            f"{ok:,} 张有分数（{ok/c['images']:.2%}）。"
            f"RGB 候选共 {c['rgb_candidates']:,} 条，"
            f"基础几何检查通过 {c['geometry_passed_edges']:,} 条，"
            f"额外深度连续性检查后保留 {c['accepted_edges']:,} 条。", '',
            '| 来源 | 全部图像 | 有 RGB 候选 | 可评分 | 计算覆盖率 |',
            '|---|---:|---:|---:|---:|']
        for source, cov in metrics['coverage'].items():
            lines.append(f"| {source} | {cov['total']} | {cov['annotated_eligible']} | {cov['scored']} | {cov['coverage']:.2%} |")
        lines += ['', '候选边缘拒绝原因：`' + json.dumps(metrics['edge_rejection_reasons'], ensure_ascii=False) + '`。', '']
        print(f'{split}: validated {len(rows)} images', flush=True)
    test_metrics = all_metrics['test']['protocol_evaluation']
    lines += ['## Test AUROC（按共享协议计算）', '',
        f"Test 有分数 {test_metrics['scored_images']:,}/{test_metrics['total_images']:,} 张；"
        f"其余 {test_metrics['unscored_images']} 张保留为空分数。每个生成器均与全部 "
        f"{test_metrics['per_generator']['sd21']['real_images']} 张可评分 test 实拍比较。", '',
        '| 生成器 | 生成图数 | AUROC [95% percentile CI] |',
        '|---|---:|---|']
    for source, metric in test_metrics['per_generator'].items():
        lines.append(f"| {source} | {metric['generated_images']} | {metric_text(metric)} |")
    lines += ['',
        f"**Pooled AUROC:** {metric_text(test_metrics['pooled'])}，"
        '定义为五个生成器 AUROC 的算术平均。', '',
        '## 协议复核与限制', '',
        '- 协议指定路径为 `dataset/cocoai_indoor_train_val_test/`，工作区实际数据根为 `dataset/`；其 manifest、8,652 条记录、来源计数和 split 计数与协议一致。自动 RGB 候选不读取来源标签或预测深度。',
        '- 原实验没有证据显示参数是由 test 结果调出的；但未记录按协议在 val 上选择最终方案，且报告过所有划分。因此此处是按规定指标做的事后重算，不是首次 test 评估。',
        '- Test 的 1,326 条图像记录中有 1,325 个数值分数；1 条质量拒绝记录没有定义分数。CSV 保留该行并将 score 留空，没有人为填值。',
        '- 共享协议要求每图一个数值。本方法对没有通过候选的图像没有定义分数，故完整覆盖率这一项仍未达到协议。',
        '- 当前目录只包含 wall-corner reprojection 实验；depth–normal consistency、collinearity across occluders、texture deformation 尚无实现或结果。',
        '- 叠加图只作诊断，不参与选择；自动可评分覆盖率不等于真实物理角覆盖率。', '',
        '本次协议重算产物：`protocol_evaluation/test_scores.csv` 与 `protocol_evaluation/metrics.json`。', '']
    count = sum(c['images'] for c in checks.values())
    audit = json.loads((output / 'dataset_audit.json').read_text())
    if count != completion['image_count'] or count != audit['records']:
        raise ValueError('completion_count_mismatch')
    lines += ['## 解释边界', '',
        '- 柜门缝、反光、物体轮廓、遮挡边界也可能通过检查；连续性阈值只是启发式过滤。',
        '- 覆盖率增加同时涉及“结构范围变广”和“改用自动候选”，不能全部归因于真实角变多。',
        '- 48 张训练样本已参与开发与目视复查；全量 train 包含它们，不能视为独立验证。',
        '- 几何分数包含深度、相机估计、候选区域与拟合误差；不是场景几何真值误差。',
        '- 所有失败图像仍保留在覆盖率分母中；AUROC 仅使用有数值分数的图像，未报告可选阈值工作点。',
        '- 数据约 94% 是浴室和厨房场景，生成器来自 2023–24 年；部分生成图不完全匹配 caption。原始来源分辨率约 270–1,024 像素，之后统一到 256×256。',
        '- Test 只有 221 张实拍；15 个 caption 与多个照片实例共享，6 组 Midjourney 内容跨 caption 重复，已按 caption-group 规则处理。',
        '- 预训练深度与相机估计器本身会出错，高不一致分数也可能是估计误差，而非不可能的场景。',
        '- 六组划分内相同 Midjourney 图像按原数据记录保留；没有跨划分字节相同图像。', '']
    (output / 'REPORT_ZH.md').write_text('\n'.join(lines))
    write_json(output / 'split_metrics.json', all_metrics)
    write_json(output / 'validation.json', {'valid': True, 'full_image_count': count, 'splits': checks})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--verify-cache', action='store_true')
    args = parser.parse_args()
    report(args.output, args.verify_cache, args.root)
