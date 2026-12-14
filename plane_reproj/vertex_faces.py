"""Three distinct surface interiors at RGB Y-junctions, using frozen depth/K."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from .candidates import depth_jump
from .dataset import SOURCES, digest, write_json
from .geometry import Settings, backproject, fit_plane, intersect_three_planes, intersection_line
from .protocol_evaluate import evaluate_protocol, export_score_csv


@dataclass(frozen=True)
class JunctionSettings:
    min_length: float = 16.0
    max_lines: int = 80
    endpoint_tolerance: float = 16.0
    line_tolerance: float = 3.0
    max_endpoint_overlap: float = 3.0
    min_sector_degrees: float = 35.0
    max_sector_degrees: float = 170.0
    nms_radius: float = 16.0
    max_vertices: int = 12
    inner_radius: float = 8.0
    max_depth_jump: float = 0.10
    max_condition: float = 1e5


def detector_variants():
    return {f'L{length}_E{gap}': replace(JunctionSettings(), min_length=length,
                                      endpoint_tolerance=gap)
            for length, gap in [(32, 8), (16, 8), (32, 16), (16, 16)]}


SELECTION_RULE = ('maximize minimum per-source scored count on val, then total scored count; '
                  'ties prefer smaller endpoint tolerance, then longer minimum line length; '
                  'AUROC is reported but is not used for selection')


def freeze_protocol(output):
    import cv2
    configuration = {'version': 2,
                     'junction_variants': {name: asdict(s) for name, s in detector_variants().items()},
                     'geometry': asdict(Settings()), 'radius': 32,
                     'opencv': cv2.__version__, 'numpy': np.__version__,
                     'python': platform.python_version(),
                     'candidate_input': 'RGB only; no labels, depth or fitted planes',
                     'selection_rule': SELECTION_RULE,
                     'direction': 'higher error predicts generated; never reversed',
                     'status': 'exploratory; previous test results already observed'}
    output.mkdir(parents=True, exist_ok=True)
    path = output/'protocol.json'
    if path.exists():
        saved = json.loads(path.read_text())
        saved.pop('registered_at_utc', None)
        assert saved == configuration, 'configuration changed; use an empty output directory'
    else:
        write_json(path, {**configuration, 'registered_at_utc': datetime.now(timezone.utc).isoformat()})
    return path


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def junctions_from_segments(segments, size, settings=JunctionSettings()):
    """Three endpoint-supported outward rays form three nonoverlapping faces.

    Unlike arbitrary infinite-line intersections, X/T crossings and distant
    vanishing points do not qualify. Only RGB geometry enters this function.
    """
    w, h = size
    candidates = []
    for segment in segments:
        a, b = sorted(np.asarray(segment, dtype=float).reshape(2, 2).tolist())
        edge = np.array([a, b])
        length = float(np.linalg.norm(edge[1] - edge[0]))
        if length >= settings.min_length:
            candidates.append((length, edge))
    candidates.sort(key=lambda item: (-item[0], *item[1].ravel()))
    lines = candidates[:settings.max_lines]
    if len(lines) < 3:
        return []
    edges = np.array([entry[1] for entry in lines])
    lengths = np.array([entry[0] for entry in lines])
    tangents = (edges[:, 1] - edges[:, 0]) / lengths[:, None]
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    offsets = -np.sum(normals * edges[:, 0], axis=1)
    # Endpoint neighborhoods prune the cubic combination search.
    triples = set()
    for anchor in edges.reshape(-1, 2):
        distances = np.linalg.norm(edges - anchor, axis=2).min(axis=1)
        nearby = np.flatnonzero(distances <= 2 * settings.endpoint_tolerance)
        triples.update(itertools.combinations(nearby.tolist(), 3))
    proposals = []
    for indices in sorted(triples):
        idx = np.array(indices)
        A, b = normals[idx], -offsets[idx]
        if np.linalg.cond(A) > 10:
            continue
        point = np.linalg.lstsq(A, b, rcond=None)[0]
        if not (0 <= point[0] <= w - 1 and 0 <= point[1] <= h - 1):
            continue
        if np.max(np.abs(A @ point - b)) > settings.line_tolerance:
            continue
        distances = np.linalg.norm(edges[idx] - point, axis=2)
        if np.max(distances.min(axis=1)) > settings.endpoint_tolerance:
            continue
        far = edges[idx, distances.argmax(axis=1)]
        vectors = far - point
        # A junction needs three one-sided rays. In particular, allowing shorter
        # segments must not turn a crossing through their middles into a corner.
        directions = vectors / np.linalg.norm(vectors, axis=1)[:, None]
        along = np.sum((edges[idx] - point) * directions[:, None, :], axis=2)
        if np.min(along) < -settings.max_endpoint_overlap:
            continue
        angles = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), 2 * np.pi)
        order = np.argsort(angles)
        angles, far = angles[order], far[order]
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        if np.min(np.rad2deg(gaps)) < settings.min_sector_degrees:
            continue
        if np.max(np.rad2deg(gaps)) > settings.max_sector_degrees:
            continue
        proposals.append({
            'vertex': point.tolist(), 'angles': angles.tolist(),
            'rays': [[point.tolist(), p.tolist()] for p in far],
            'line_indices': idx[order].tolist(),
            'rgb_length_sum': float(lengths[idx].sum()),
            'endpoint_residual_px': float(distances.min(axis=1).max()),
            'kind': 'unverified_RGB_Y_junction',
        })
    proposals.sort(key=lambda p: (-p['rgb_length_sum'], *p['vertex']))
    selected = []
    for proposal in proposals:
        if any(np.linalg.norm(np.array(proposal['vertex']) - p['vertex']) < settings.nms_radius
               for p in selected):
            continue
        selected.append(proposal)
        if len(selected) == settings.max_vertices:
            break
    return selected


def propose(image, settings=JunctionSettings()):
    import cv2
    cv2.setNumThreads(1)
    gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    return [] if segments is None else junctions_from_segments(segments, image.size, settings)


def sector_pixels(annotation, shape, radius, geometry=Settings(), junction=JunctionSettings()):
    """Disjoint annular sectors, excluding all three boundary lines by 5 px."""
    h, w = shape
    x, y = annotation['vertex']
    u, v = np.meshgrid(np.arange(max(0, int(x-radius)), min(w, int(x+radius)+1)),
                       np.arange(max(0, int(y-radius)), min(h, int(y+radius)+1)))
    dx, dy = u - x, v - y
    distance = np.hypot(dx, dy)
    angle = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    angles = np.array(annotation['angles'])
    interior = (distance >= junction.inner_radius) & (distance <= radius)
    for a in angles:
        interior &= np.abs(-np.sin(a) * dx + np.cos(a) * dy) >= geometry.edge_gap_pixels
    sectors = []
    for i in range(3):
        gap = (angles[(i+1) % 3] - angles[i]) % (2 * np.pi)
        mask = interior & (np.mod(angle - angles[i], 2*np.pi) < gap)
        sectors.append(np.column_stack([u[mask], v[mask]]))
    return sectors


def score_vertex(depth, K, annotation, radius, geometry=Settings(), junction=JunctionSettings()):
    planes, quality = [], []
    for i, uv in enumerate(sector_pixels(annotation, depth.shape, radius, geometry, junction)):
        values = depth[uv[:, 1], uv[:, 0]]
        valid = np.isfinite(values) & (values > 0)
        points = backproject(uv[valid], values[valid], K)
        plane, info = fit_plane(points, geometry, geometry.seed + i)
        planes.append(plane)
        quality.append(info)
    # Preserve the baseline's pairwise angle and depth-continuity checks.
    for a, b in itertools.combinations(planes, 2):
        intersection_line(a, b, geometry.min_angle_degrees)
    jumps = []
    for ray in annotation['rays']:
        a, b = np.asarray(ray, dtype=float)
        length = np.linalg.norm(b-a)
        direction = (b-a)/length
        segment = [a + junction.inner_radius * direction,
                   a + min(radius, length)*0.9*direction]
        jump = depth_jump(depth, segment)
        if not np.isfinite(jump) or jump > junction.max_depth_jump:
            raise ValueError('depth_discontinuity_possible_occlusion')
        jumps.append(float(jump))
    condition = float(np.linalg.cond(np.asarray(planes)[:, :3]))
    if condition > junction.max_condition:
        raise ValueError('degenerate_vertex')
    point = intersect_three_planes(planes)
    if not np.isfinite(point).all() or point[2] <= 0:
        raise ValueError('vertex_behind_camera')
    projected = K @ point
    projected = projected[:2]/projected[2]
    error = float(np.linalg.norm(projected-annotation['vertex']))
    if not np.isfinite(error):
        raise ValueError('degenerate_vertex_projection')
    return {'score': error / np.hypot(*depth.shape), 'distance_px': error,
            'planes': [p.tolist() for p in planes], 'plane_quality': quality,
            'condition_number': condition, 'relative_depth_jumps': jumps,
            'intersection_point': point.tolist(), 'projected_vertex': projected.tolist()}


def score_image(depth, K, proposals, radius):
    vertices = []
    for annotation in proposals:
        try:
            result = {'status': 'ok', **score_vertex(depth, K, annotation, radius)}
        except ValueError as exc:
            result = {'status': 'rejected', 'reason': str(exc)}
        vertices.append({'annotation': annotation, **result})
    scores = [v['score'] for v in vertices if v['status'] == 'ok']
    return {'status': 'ok' if scores else ('quality_rejected' if proposals else 'no_RGB_Y_junction'),
            'score': float(np.median(scores)) if scores else None,
            'candidate_count': len(proposals), 'accepted_vertices': len(scores), 'vertices': vertices}


def prepare(primary, root, output, splits, junction=JunctionSettings()):
    config_path = freeze_protocol(output)
    for split in splits:
        folder = output/split
        folder.mkdir(exist_ok=True)
        frozen = folder/'candidate_provenance.json'
        if frozen.exists():
            saved = json.loads(frozen.read_text())
            assert digest(folder/'candidates.jsonl') == saved['candidates_sha256']
            assert digest(primary/split/'manifest.jsonl') == saved['manifest_sha256']
            assert saved['junction'] == asdict(junction), 'candidate settings changed'
            assert saved['protocol_sha256'] == digest(config_path), 'candidate protocol changed'
            continue
        rows = read_rows(primary/split/'manifest.jsonl')
        with (folder/'candidates.jsonl').open('w') as stream:
            for i, row in enumerate(rows, 1):
                path = root/row['path']
                assert digest(path) == row['image_sha256'], 'image changed'
                with Image.open(path) as image:
                    proposals = propose(image, junction)
                stream.write(json.dumps({'id': row['id'], 'vertices': proposals})+'\n')
                if i % 500 == 0 or i == len(rows):
                    print(f'{split}: freeze RGB candidates {i}/{len(rows)}', flush=True)
        write_json(frozen, {'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                           'images': len(rows), 'manifest_sha256': digest(primary/split/'manifest.jsonl'),
                           'candidates_sha256': digest(folder/'candidates.jsonl'),
                           'protocol_sha256': digest(config_path),
                           'junction': asdict(junction)})


def _worker(task):
    primary, row, proposals, radii = task
    # Reuse the original compressed depth/K, verifying image and model hashes.
    if proposals:
        cache = Path(primary)/'depth'/f"{row['id']}.npz"
        if cache.exists():
            data = cache.read_bytes()
        else:
            with zipfile.ZipFile(Path(primary)/'auxiliary_cache.zip') as z:
                data = z.read(f"depth/{row['id']}.npz")
        with np.load(io.BytesIO(data)) as saved:
            assert str(saved['image_sha256']) == row['image_sha256']
            settings = json.loads((Path(primary)/'settings.json').read_text())
            expected = hashlib.sha256(json.dumps(settings['inference'], sort_keys=True).encode()).hexdigest()
            assert str(saved['fingerprint']) == expected, 'model/cache mismatch'
            depth, K = saved['depth'].copy(), saved['K'].copy()
        assert depth.shape == (256, 256) and np.isfinite(K).all()
    else:
        depth, K = None, None
    meta = {key: row[key] for key in ['id','split','caption_group','caption_id','source','label',
                                     'instance','path','image_sha256']}
    output = {}
    for radius in radii:
        result = score_image(depth, K, proposals, radius)
        output[radius] = {**meta, **result}
    return output


def process(primary, output, split, radii, workers):
    rows = read_rows(primary/split/'manifest.jsonl')
    proposals = {r['id']:r['vertices'] for r in read_rows(output/split/'candidates.jsonl')}
    paths = {r: output/split/f'radius_{r}' for r in radii}
    for path in paths.values():
        path.mkdir(exist_ok=True)
    if all((path/'complete.json').exists() for path in paths.values()):
        for path in paths.values():
            saved = json.loads((path/'complete.json').read_text())
            assert saved['candidates_sha256'] == digest(output/split/'candidates.jsonl')
            assert saved['scores_sha256'] == digest(path/'scores.jsonl')
            assert saved['source_manifest_sha256'] == digest(primary/split/'manifest.jsonl')
        return {r:read_rows(p/'scores.jsonl') for r,p in paths.items()}
    result = {r:[] for r in radii}
    tasks = ((str(primary/split), row, proposals[row['id']], radii) for row in rows)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, scores in enumerate(pool.map(_worker, tasks, chunksize=8), 1):
            for radius in radii:
                result[radius].append(scores[radius])
            if i % 200 == 0 or i == len(rows):
                print(f'{split}: three-face scoring {i}/{len(rows)}', flush=True)
    for radius, scores in result.items():
        folder = paths[radius]
        with (folder/'scores.jsonl').open('w') as stream:
            for row in scores:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
        export_score_csv(scores, folder/f'{split}_scores.csv')
        coverage = {s: {'total':sum(r['source']==s for r in scores),
                        'scored':sum(r['source']==s and r['score'] is not None for r in scores)} for s in SOURCES}
        write_json(folder/'coverage.json', {'sources': coverage,
                   'image_statuses':dict(Counter(r['status'] for r in scores)),
                   'vertex_rejections':dict(Counter(v['reason'] for r in scores for v in r['vertices'] if v['status']!='ok'))})
        write_json(folder/'complete.json', {'images':len(scores), 'radius':radius,
                  'scores_sha256':digest(folder/'scores.jsonl'),
                  'candidates_sha256':digest(output/split/'candidates.jsonl'),
                  'source_manifest_sha256':digest(primary/split/'manifest.jsonl'),
                  'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    return result


def coverage_rank(comparison):
    settings = comparison['junction']
    return (comparison['min_scored_per_source'], comparison['metrics']['scored_images'],
            -settings['endpoint_tolerance'], settings['min_length'])


def select(output):
    previous_selection_path = output/'selection.json'
    previous_selection = (json.loads(previous_selection_path.read_text())
                          if previous_selection_path.exists() else None)
    comparisons = {}
    for name, settings in detector_variants().items():
        folder = output/'val_comparison'/name/'val'/'radius_32'
        rows = read_rows(folder/'scores.jsonl')
        metric = evaluate_protocol(rows, iterations=1000, seed=180)
        write_json(folder/'metrics.json', metric)
        minimum = min(sum(r['source']==s and r['score'] is not None for r in rows) for s in SOURCES)
        variant_root = output/'val_comparison'/name
        variant_protocol = json.loads((variant_root/'protocol.json').read_text())
        root_protocol = json.loads((output/'protocol.json').read_text())
        variant_protocol.pop('registered_at_utc', None)
        root_protocol.pop('registered_at_utc', None)
        assert variant_protocol == root_protocol, 'validation variant protocol mismatch'
        comparisons[name] = {'metrics':metric, 'min_scored_per_source':minimum,
                             'junction':asdict(settings),
                             'images_with_candidates':sum(r['candidate_count']>0 for r in rows),
                             'protocol_sha256':digest(variant_root/'protocol.json'),
                             'scores_sha256':digest(folder/'scores.jsonl')}
    selected = max(comparisons, key=lambda name: coverage_rank(comparisons[name]))
    selected_at = datetime.now(timezone.utc).isoformat()
    if (previous_selection
            and previous_selection.get('selected_variant') == selected
            and previous_selection.get('selected_protocol_sha256') == comparisons[selected]['protocol_sha256']
            and all(previous_selection.get('comparisons', {}).get(name, {}).get('scores_sha256')
                    == item['scores_sha256'] for name,item in comparisons.items())):
        selected_at = previous_selection['selected_at_utc']
    result = {'selected_variant':selected, 'selected_junction':comparisons[selected]['junction'],
              'selected_radius':32, 'comparisons':comparisons, 'selection_rule':SELECTION_RULE,
              'protocol_sha256':digest(output/'protocol.json'),
              'selected_protocol_sha256':comparisons[selected]['protocol_sha256'],
              'selected_at_utc': selected_at,
              'test_used_for_selection':False, 'historical_test_already_exposed':True,
              'status':'exploratory: earlier sparse prototypes and baseline test were exposed'}
    write_json(output/'selection.json', result)
    shutil.copytree(output/'val_comparison'/selected/'val', output/'val', dirs_exist_ok=True)
    print(json.dumps({'selected_variant':selected, 'val':{
        name:{'scored':c['metrics']['scored_images'], 'minimum_source':c['min_scored_per_source'],
              'pooled':c['metrics']['pooled']} for name,c in comparisons.items()}},indent=2),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=Path, default=Path('results/intersection_reproj'))
    parser.add_argument('--root', type=Path, default=Path('../dataset'))
    parser.add_argument('--output', type=Path, default=Path('results/vertex_reproj'))
    parser.add_argument('--stage', choices=['val','remaining'], required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.stage == 'val':
        freeze_protocol(args.output)
        for name, settings in detector_variants().items():
            folder = args.output/'val_comparison'/name
            print(f'Val candidate configuration: {name}',flush=True)
            prepare(args.primary,args.root,folder,['val'],settings)
            process(args.primary,folder,'val',[32],args.workers)
        select(args.output)
    else:
        selection=json.loads((args.output/'selection.json').read_text())
        assert selection['protocol_sha256']==digest(args.output/'protocol.json')
        radius=selection['selected_radius']
        junction=JunctionSettings(**selection['selected_junction'])
        prepare(args.primary,args.root,args.output,['train','test'],junction)
        for split in ['train','test']:
            rows=process(args.primary,args.output,split,[radius],args.workers)[radius]
            if split=='test':
                metric=evaluate_protocol(rows,iterations=1000,seed=180)
                write_json(args.output/split/f'radius_{radius}'/'metrics.json',metric)
                print(json.dumps(metric,indent=2),flush=True)


if __name__ == '__main__':
    main()
