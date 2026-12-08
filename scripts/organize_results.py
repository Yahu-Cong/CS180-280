"""One-time, verified compaction of the completed plane reprojection results.

All scientific records are preserved byte-for-byte or as verified aliases.
Only redundant progress markers and replaced presentation documents are dropped.
"""
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from plane_reproj.result_archive import METHODS, sha256, file_sha256, verify_method

RESULTS = REPO / 'results'
STAGE = REPO / '.results_cleanup_staging'


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def serialization(data, raw):
    for ensure_ascii in (False, True):
        for final_newline in (True, False):
            text = json.dumps(data, indent=2, ensure_ascii=ensure_ascii)
            if (text + ('\n' if final_newline else '')).encode() == raw:
                return dict(ensure_ascii=ensure_ascii, final_newline=final_newline)
    raise ValueError('Unrecognized JSON serialization; original must not be deleted')


def summary(method, root):
    read = lambda name: json.loads((root / name).read_text())
    test = read('protocol_evaluation/metrics.json' if method == METHODS[0]
                else 'test/radius_32/metrics.json')
    flux = read('flux/metrics.json')
    return {'original_test': test, 'flux': flux,
            'score_direction': 'Higher predicts generated; no score changes during cleanup',
            'scores_table': 'scores.csv; cohort=original or flux; missing scores stay blank',
            'historical_metadata': 'documents retains original file names and run-time hashes; '
                                   'historical report/code hashes are not claims about current files'}


def pack_method(method, audit):
    source, target = RESULTS / method, STAGE / method
    target.mkdir(parents=True)
    bundle = {'format_version': 1, 'method': method, 'summary': summary(method, source),
              'documents': {}, 'document_serialization': {}, 'aliases': {},
              'external_files': {}, 'source_files': {}, 'depth_archives': {}}
    inputs = {}
    for path in sorted(source.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(source).as_posix()
        if rel in ('REPORT_ZH.md', 'REPORT_EN.md'):
            continue
        if path.name == 'auxiliary_cache.zip' or rel.startswith('flux/depth/'):
            continue
        if path.name in ('progress.json', 'complete.json'):
            audit['removed'].append({'path': f'{method}/{rel}', 'sha256': file_sha256(path),
                'reason': 'Temporary progress/completion marker; final completion and validation retained'})
            continue
        inputs[rel] = path.read_bytes()
    if method == METHODS[0]:
        inputs['_historical/execution_provenance.json'] = (RESULTS / 'execution_provenance.json').read_bytes()
        inputs['_historical/protocol_snapshot.md'] = (RESULTS / 'protocol_snapshot.md').read_bytes()
        with zipfile.ZipFile(RESULTS / 'run_logs.zip') as archive:
            for name in archive.namelist():
                inputs['_historical/run_logs/' + name] = archive.read(name)
    known = {}
    with zipfile.ZipFile(target / 'artifacts.zip', 'w', zipfile.ZIP_DEFLATED,
                         compresslevel=9, allowZip64=True) as archive:
        for name, raw in sorted(inputs.items()):
            digest = sha256(raw)
            bundle['source_files'][name] = {'sha256': digest, 'bytes': len(raw)}
            if digest in known:
                bundle['aliases'][name] = known[digest]
                audit['deduplicated'].append({'method': method, 'path': name, 'canonical': known[digest]})
                continue
            known[digest] = name
            if name.endswith('.json'):
                data = json.loads(raw)
                bundle['documents'][name] = data
                bundle['document_serialization'][name] = serialization(data, raw)
            elif name.endswith('.png') and 'review_overlays/' not in name:
                dest = 'figures/' + name.replace('/', '_')
                path = target / dest
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
                bundle['external_files'][name] = dest
            else:
                archive.writestr(name, raw)
    # One image table for all original splits plus FLUX, retaining failures.
    fields = ['cohort', 'split', 'id', 'caption_group', 'instance', 'source', 'label',
              'path', 'score', 'status', 'image_sha256']
    seen, counts = set(), {}
    with (target / 'scores.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split in ('train', 'val', 'test', 'flux'):
            name = f'{split}/scores.jsonl'
            if method == METHODS[1] and split != 'flux':
                name = f'{split}/radius_32/scores.jsonl'
            rows = [json.loads(line) for line in inputs[name].decode().splitlines()]
            for row in rows:
                key = ('flux' if split == 'flux' else 'original', row['split'], row['id'])
                assert key not in seen
                seen.add(key)
                result = {field: row[field] for field in fields if field != 'cohort'}
                result['cohort'] = key[0]
                writer.writerow(result)
            counts[split] = {'images': len(rows), 'scored': sum(row['score'] is not None for row in rows)}
    assert len(seen) == 8872
    bundle['summary']['coverage'] = counts
    bundle['scores_csv_sha256'] = file_sha256(target / 'scores.csv')
    # Original NPZ files already use DEFLATE internally. Preserve their exact bytes.
    if method == METHODS[0]:
        for split, n in [('train', 6072), ('val', 1254), ('test', 1326)]:
            path = source / split / 'auxiliary_cache.zip'
            with zipfile.ZipFile(path) as archive:
                assert len(archive.namelist()) == n and archive.testzip() is None
            bundle['depth_archives'][split] = {'path': f'depth/{split}.zip',
                'sha256': file_sha256(path), 'images': n,
                'compression': 'NPZ arrays use lossless DEFLATE; outer ZIP stores them without recompression'}
        depth = target / 'depth'
        depth.mkdir()
        with zipfile.ZipFile(depth / 'flux.zip', 'w', zipfile.ZIP_STORED) as archive:
            files = sorted((source / 'flux/depth').glob('*.npz'))
            assert len(files) == 220
            for path in files:
                archive.write(path, 'depth/' + path.name)
        with zipfile.ZipFile(depth / 'flux.zip') as archive:
            assert archive.testzip() is None
            for path in files:
                assert sha256(archive.read('depth/' + path.name)) == file_sha256(path)
        bundle['depth_archives']['flux'] = {'path': 'depth/flux.zip',
            'sha256': file_sha256(depth / 'flux.zip'), 'images': 220,
            'compression': 'NPZ arrays use lossless DEFLATE; original NPZ bytes are unchanged'}
    else:
        bundle['shared_depth'] = '../intersection_reproj/depth/'
    write_json(target / 'experiment.json', bundle)
    verify_method(target, include_depth=False)
    audit['methods'][method] = {'retained_source_files': len(bundle['source_files']),
                               'consolidated_json_documents': len(bundle['documents']),
                               'aliases': len(bundle['aliases']), 'coverage': counts}
    print(f'{method}: staged and verified {len(bundle["source_files"])} artifacts', flush=True)


def main():
    if '--apply' not in sys.argv:
        raise SystemExit('Run with --apply to compact the current completed results')
    if STAGE.exists() or any((RESULTS / m / 'experiment.json').exists() for m in METHODS):
        raise SystemExit('Staging/compact results already exist; inspect before retrying')
    original = [p for p in sorted(RESULTS.rglob('*')) if p.is_file()]
    audit = {'format_version': 1, 'date_utc': datetime.now(timezone.utc).isoformat(),
             'before': {'files': len(original), 'bytes': sum(p.stat().st_size for p in original)},
             'removed': [], 'deduplicated': [], 'methods': {},
             'note': 'No inference, scoring, metric selection or score-direction changes. '
                     'Archive source hashes preserve original records; report hashes in historical '
                     'validation documents describe the reports at the time of each experiment.'}
    STAGE.mkdir()
    for method in METHODS:
        pack_method(method, audit)
    # Both methods are fully staged and verified before any original is removed.
    for method in METHODS:
        source, target = STAGE / method, RESULTS / method
        for path in sorted(source.rglob('*')):
            if path.is_file():
                dest = target / path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.replace(dest)
    for split in ('train', 'val', 'test'):
        src = RESULTS / METHODS[0] / split / 'auxiliary_cache.zip'
        src.replace(RESULTS / METHODS[0] / 'depth' / f'{split}.zip')
    for method in METHODS:
        verify_method(RESULTS / method)
    for path in original:
        if path.name in ('README.md', 'REPORT_ZH.md', 'REPORT_EN.md'):
            continue
        path.unlink(missing_ok=True)
    for path in sorted(RESULTS.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    shutil.rmtree(STAGE)
    write_json(RESULTS / 'cleanup_manifest.json', audit)
    current = [p for p in RESULTS.rglob('*') if p.is_file()]
    print(json.dumps({'before': audit['before'], 'after_before_document_updates':
          {'files': len(current), 'bytes': sum(p.stat().st_size for p in current)}}, indent=2))


if __name__ == '__main__':
    main()
