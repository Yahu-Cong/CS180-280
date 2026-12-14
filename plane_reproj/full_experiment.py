"""Run RGB corner proposals and frozen geometry inference on all curated splits."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image, ImageDraw

from .candidates import configuration, propose, score_candidates
from .dataset import DEFAULT_ROOT, SOURCES, SPLITS, audit, digest, metadata, write_json
from .geometry import Settings
from .run import draw_line, sharpness
from .evaluate import plot_results
from .protocol_evaluate import evaluate_protocol


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare_full(root, output):
    """Freeze RGB proposals for every split before inspecting any depth scores."""
    output.mkdir(parents=True, exist_ok=True)
    rows = metadata(root)
    report = audit(root, output / 'dataset_audit.json')
    if not report['valid']:
        raise ValueError('dataset_audit_failed')
    settings = configuration()
    fingerprint = hashlib.sha256(json.dumps({'csv': report['metadata_sha256'], 'settings': settings}, sort_keys=True).encode()).hexdigest()
    for split in SPLITS:
        folder = output / split
        folder.mkdir(exist_ok=True)
        manifest = folder / 'manifest.jsonl'
        proposals = folder / 'candidates.jsonl'
        frozen = folder / 'candidate_provenance.json'
        if frozen.exists():
            previous = json.loads(frozen.read_text())
            if (previous['fingerprint'] != fingerprint or digest(manifest) != previous['manifest_sha256']
                    or digest(proposals) != previous['candidates_sha256']):
                raise ValueError('existing_candidates_changed')
            print(f'{split}: reuse frozen RGB proposals', flush=True)
            continue
        records = [dict(r) for r in rows if r['split'] == split]
        with manifest.open('w') as mf, proposals.open('w') as pf:
            for i, record in enumerate(records):
                record['id'] = hashlib.sha256(f'indoor_split_v1|{record["path"]}'.encode()).hexdigest()[:16]
                record['image'] = os.path.relpath(root / record['path'], folder)
                record['image_sha256'] = digest(root / record['path'])
                with Image.open(root / record['path']) as image:
                    edges = propose(image)
                mf.write(json.dumps(record) + '\n')
                pf.write(json.dumps({'id': record['id'], 'edges': edges}) + '\n')
                if (i+1) % 500 == 0:
                    print(f'{split}: RGB proposals {i+1}/{len(records)}', flush=True)
        write_json(frozen, {'fingerprint': fingerprint, 'settings': settings, 'images': len(records),
                           'manifest_sha256': digest(manifest), 'candidates_sha256': digest(proposals),
                           'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                           'semantic_verification': False, 'inputs': 'RGB only; no depth, source labels or scores'})
    return report


class Predictor:
    """One model load for all splits; cache the exact input/model configuration."""
    def __init__(self, depth_model, calib_weights, device, threads):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        from geocalib import GeoCalib
        self.torch = torch
        self.device = device
        torch.set_num_threads(threads)
        torch.manual_seed(180)
        self.processor = AutoImageProcessor.from_pretrained(depth_model, local_files_only=True, use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(depth_model, local_files_only=True).eval().to(device)
        self.calibrator = GeoCalib(weights=str(calib_weights)).eval().to(device)
        self.provenance = {
            'depth_weights_sha256': digest(depth_model / 'model.safetensors'),
            'calibration_sha256': digest(calib_weights), 'depth_model': str(depth_model),
            'model_config': json.loads((depth_model / 'config.json').read_text()),
            'device': device, 'device_name': torch.cuda.get_device_name(0) if device == 'cuda' else platform.processor(),
            'torch': torch.__version__, 'threads': threads, 'seed_per_image': 180,
            'depth_convention': 'optical-axis z; metric indoor model', 'dtype': 'float32',
        }
        self.fingerprint = hashlib.sha256(json.dumps(self.provenance, sort_keys=True).encode()).hexdigest()

    def predict(self, image, path, image_hash):
        """Reuse a matching cache or estimate metric z-depth and pinhole intrinsics."""
        if path.exists():
            with np.load(path) as old:
                if str(old['fingerprint']) == self.fingerprint and str(old['image_sha256']) == image_hash:
                    return old['depth'].copy(), old['K'].copy()
        torch = self.torch
        torch.manual_seed(180)
        with torch.inference_mode():
            inputs = self.processor(images=image, return_tensors='pt').to(self.device)
            result = self.model(**inputs)
            depth = torch.nn.functional.interpolate(result.predicted_depth[:, None],
                size=(image.height, image.width), mode='bicubic', align_corners=False)[0, 0].cpu().numpy()
            tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().to(self.device)/255
            camera = self.calibrator.calibrate(tensor)['camera']
            # GeoCalib 返回当前图像尺寸下的焦距与主点，直接组成同坐标系的 K。
            focal, center = camera.f[0].cpu().numpy(), camera.c[0].cpu().numpy()
            K = np.array([[focal[0], 0, center[0]], [0, focal[1], center[1]], [0, 0, 1.]], dtype=float)
        if not np.isfinite(depth).all() or not (depth > 0).all():
            raise ValueError('invalid_predicted_depth')
        if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('invalid_predicted_intrinsics')
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, depth=depth.astype('float32'), K=K,
                            image_sha256=image_hash, fingerprint=self.fingerprint)
        return depth, K


def overlay(image, result, destination):
    """Show the first accepted RGB-length-ranked candidate, never the lowest error."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for e in result['edges']:
        if e['status'] != 'ok':
            continue
        ann = e['annotation']
        draw.line([tuple(p) for p in ann['edge']], fill='lime', width=2)
        for polygon in ann['regions']:
            draw.polygon([tuple(p) for p in polygon], outline='cyan', width=1)
        draw_line(draw, e['predicted_line'], image.size, 'red')
        # 多条无限延长红线会遮住原图；这里只展示首条，全部候选仍保存在 JSONL。
        break
    panel = Image.new('RGB', (256, 280), 'white')
    panel.paste(canvas, (0, 0))
    label = f"{result['id']} first/{result['accepted_edges']}" if result['accepted_edges'] else f"{result['id']} no accepted edge"
    ImageDraw.Draw(panel).text((3, 258), label, fill='black')
    panel.save(destination, quality=95)


def process_split(folder, predictor, limit=None):
    records = read_rows(folder / 'manifest.jsonl')
    proposed = {r['id']: r['edges'] for r in read_rows(folder / 'candidates.jsonl')}
    if limit is not None:
        records = records[:limit]
    provenance = {'inference': predictor.provenance, 'candidates': configuration(),
                  'geometry': asdict(Settings()), 'aggregation': 'median of all accepted edges'}
    settings_path = folder / 'settings.json'
    if settings_path.exists() and json.loads(settings_path.read_text()) != provenance:
        raise ValueError('existing_run_settings_changed')
    write_json(settings_path, provenance)
    output = folder / 'scores.jsonl'
    prior = read_rows(output) if output.exists() else []
    done = {r['id']: r for r in prior}
    if len(done) != len(prior):
        raise ValueError('duplicate_output_records')
    for r in records:
        if r['id'] in done and done[r['id']]['image_sha256'] != r['image_sha256']:
            raise ValueError('existing_score_image_changed')
    # 固定抽取 24 张用于诊断查看；无论是否成功都保留，不能挑选最好看的叠加图。
    review_ids = set(np.random.default_rng(180).choice(sorted(r['id'] for r in records), min(24, len(records)), replace=False))
    (folder / 'review_overlays').mkdir(exist_ok=True)
    write_json(folder / 'review_ids.json', sorted(review_ids))
    started = time.monotonic()
    pending = deque()
    # GPU 串行推理与 CPU 平面拟合并行；固定随机种子使工作进程数不改变候选评分。
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context('spawn')) as pool, output.open('a') as stream:
        def finish_one():
            result, future = pending.popleft()
            if future is not None:
                result.update(future.result())
            stream.write(json.dumps(result, allow_nan=False) + '\n')
            stream.flush()
            done[result['id']] = result
            if result['id'] in review_ids:
                with Image.open(folder / result['image']) as im:
                    overlay(im.convert('RGB'), result, folder / 'review_overlays' / f"{result['id']}.jpg")
            if len(done) % 50 == 0 or len(done) == len(records):
                progress = {'split': folder.name, 'processed': len(done), 'expected': len(records),
                            'scored': sum(r['status']=='ok' for r in done.values()),
                            'inference_failed': sum(r['status']=='inference_failed' for r in done.values()),
                            'elapsed_seconds_this_session': time.monotonic()-started}
                write_json(folder / 'progress.json', progress)
                print(json.dumps(progress), flush=True)

        for row in records:
            if row['id'] in done:
                continue
            if digest(folder / row['image']) != row['image_sha256']:
                raise ValueError('image_changed_since_proposal')
            with Image.open(folder / row['image']) as input_image:
                image = input_image.convert('RGB')
            edges = proposed[row['id']]
            result = {**row, 'annotation_status': 'eligible' if edges else 'ineligible',
                      'annotation_method': 'RGB automatic candidates; not semantic annotations',
                      'image_sharpness': sharpness(image)}
            try:
                depth, K = predictor.predict(image, folder / 'depth' / f"{row['id']}.npz", row['image_sha256'])
            except (ValueError, RuntimeError) as exc:
                result.update(status='inference_failed', score=None, reason=f'{type(exc).__name__}: {exc}',
                              candidate_count=len(edges), accepted_edges=0, geometry_passed_edges=0, edges=[])
                future = None
            else:
                result['K'] = K.tolist()
                future = pool.submit(score_candidates, depth, K, edges)
            pending.append((result, future))
            if len(pending) >= 18:
                finish_one()
        while pending:
            finish_one()
    return [done[r['id']] for r in records]


def summarize_full(folder, rows):
    settings_path = Path(folder) / 'settings.json'
    saved_settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    candidate_settings = saved_settings.get('candidates') or configuration()
    coverage = {}
    for source in SOURCES:
        subset = [row for row in rows if row['source'] == source]
        scored = sum(row['status'] == 'ok' for row in subset)
        coverage[source] = {
            'total': len(subset),
            'annotated_eligible': sum(row['annotation_status'] == 'eligible' for row in subset),
            'scored': scored,
            'coverage': scored / len(subset) if subset else None,
            'status_counts': dict(Counter(row['status'] for row in subset)),
        }
    metrics = {
        'coverage': coverage,
    }
    if rows and rows[0]['split'] == 'test':
        metrics['protocol_evaluation'] = evaluate_protocol(rows, iterations=1000, seed=180)
    metrics['annotation_semantics'] = 'eligible means at least one automatic RGB candidate, not verified physical corner'
    metrics['candidate_settings'] = candidate_settings
    metrics['images_with_rgb_candidates'] = sum(r['candidate_count']>0 for r in rows)
    metrics['images_passing_geometry_before_continuity'] = sum(r['geometry_passed_edges']>0 for r in rows)
    metrics['edge_rejection_reasons'] = dict(Counter(e['reason'] for r in rows for e in r['edges'] if e['status']!='ok'))
    write_json(folder / 'metrics.json', metrics)
    plot_results(rows, metrics, folder / 'scores_and_coverage.png')
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--depth-model', type=Path)
    p.add_argument('--geocalib-weights', type=Path)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--resume-prepared', action='store_true')
    p.add_argument('--limit', type=int, help='Development smoke check only; omit for all images')
    args = p.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if not args.resume_prepared:
        prepare_full(root, output)
    if args.prepare_only:
        return
    if args.depth_model is None or args.geocalib_weights is None:
        p.error('Inference requires both model paths')
    for split in SPLITS:
        frozen = json.loads((output / split / 'candidate_provenance.json').read_text())
        assert digest(output / split / 'manifest.jsonl') == frozen['manifest_sha256']
        assert digest(output / split / 'candidates.jsonl') == frozen['candidates_sha256']
        assert frozen['settings'] == configuration()
    predictor = Predictor(args.depth_model.resolve(), args.geocalib_weights.resolve(), args.device, args.threads)
    all_metrics = {}
    for split in SPLITS:
        rows = process_split(output / split, predictor, args.limit)
        all_metrics[split] = summarize_full(output / split, rows)
    write_json(output / 'split_metrics.json', all_metrics)
    write_json(output / 'completion.json', {'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'full_dataset': args.limit is None, 'image_count': sum(sum(c['total'] for c in m['coverage'].values()) for m in all_metrics.values()),
        'split_scored': {s:sum(c['scored'] for c in m['coverage'].values()) for s,m in all_metrics.items()},
        'model_provenance': predictor.provenance})


if __name__ == '__main__':
    main()
