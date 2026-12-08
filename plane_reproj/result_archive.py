"""Read, verify and restore the compact result layout without changing scores.

Only the standard library is needed. Historical source JSON is consolidated in
experiment.json; its serialization is recorded so original hashes still verify.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


METHODS = ('intersection_reproj', 'vertex_reproj')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def safe_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name:
        raise ValueError(f'Unsafe archive path: {name}')
    destination = Path(root).joinpath(*relative.parts)
    if not destination.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f'Archive path escapes destination: {name}')
    return destination


def document_bytes(bundle, name):
    spec = bundle['document_serialization'][name]
    return (json.dumps(bundle['documents'][name], indent=2,
                       ensure_ascii=spec['ensure_ascii'])
            + ('\n' if spec['final_newline'] else '')).encode('utf-8')


def read_bytes(path):
    """Accept both historical expanded paths and their compact equivalents."""
    path = Path(path)
    if path.is_file():
        return path.read_bytes()
    for root in path.parents:
        index = root / 'experiment.json'
        if not index.is_file():
            continue
        bundle = json.loads(index.read_text(encoding='utf-8'))
        name = path.relative_to(root).as_posix()
        visited = set()
        while name in bundle['aliases']:
            if name in visited:
                raise ValueError('Cyclic artifact alias')
            visited.add(name)
            name = bundle['aliases'][name]
        if name in bundle['documents']:
            return document_bytes(bundle, name)
        if name in bundle['external_files']:
            return safe_path(root, bundle['external_files'][name]).read_bytes()
        with zipfile.ZipFile(root / 'artifacts.zip') as archive:
            try:
                return archive.read(name)
            except KeyError:
                raise FileNotFoundError(path) from None
    raise FileNotFoundError(path)


def read_text(path):
    return read_bytes(path).decode('utf-8')


def read_json(path):
    return json.loads(read_text(path))


def verify_method(root, include_depth=True):
    root = Path(root)
    bundle = read_json(root / 'experiment.json')
    checked = 0
    with zipfile.ZipFile(root / 'artifacts.zip') as archive:
        for name, expected in bundle['source_files'].items():
            canonical = name
            while canonical in bundle['aliases']:
                canonical = bundle['aliases'][canonical]
            if canonical in bundle['documents']:
                data = document_bytes(bundle, canonical)
            elif canonical in bundle['external_files']:
                data = safe_path(root, bundle['external_files'][canonical]).read_bytes()
            else:
                data = archive.read(canonical)
            if sha256(data) != expected['sha256'] or len(data) != expected['bytes']:
                raise ValueError(f'Artifact hash mismatch: {root.name}/{name}')
            checked += 1
        if archive.testzip() is not None:
            raise ValueError(f'Corrupt artifact archive: {root}')
    if file_sha256(root / 'scores.csv') != bundle['scores_csv_sha256']:
        raise ValueError(f'Score table hash mismatch: {root}')
    depth_count = 0
    if include_depth:
        for spec in bundle['depth_archives'].values():
            path = safe_path(root, spec['path'])
            if file_sha256(path) != spec['sha256']:
                raise ValueError(f'Depth archive hash mismatch: {path}')
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None or len(archive.namelist()) != spec['images']:
                    raise ValueError(f'Corrupt/incomplete depth archive: {path}')
                depth_count += spec['images']
    return {'method': root.name, 'historical_files_verified': checked,
            'depth_images_verified': depth_count, 'scores_csv_verified': True}


def restore(results, output, include_depth=False):
    """Restore to an empty directory; never overwrite the current results."""
    results, output = Path(results).resolve(), Path(output).resolve()
    if output == results or output.is_relative_to(results):
        raise ValueError('Restore into a separate directory, outside the compact results')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Restore destination must be empty')
    # Verify every source before writing the destination.
    for method in METHODS:
        verify_method(results / method, include_depth=include_depth)
    output.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        source, target = results / method, output / method
        bundle = read_json(source / 'experiment.json')
        for name in bundle['source_files']:
            destination = safe_path(target, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(read_bytes(source / name))
        # Old vertex consumers require per-split completion markers. These are
        # derived from verified artifacts, without inventing the old timestamp.
        if method == 'vertex_reproj':
            for name in bundle['source_files']:
                if not name.endswith('/radius_32/scores.jsonl'):
                    continue
                scores_path = safe_path(target, name)
                folder = scores_path.parent
                marker = folder / 'complete.json'
                if marker.exists():
                    continue
                split = folder.parent.name
                manifest = output / 'intersection_reproj' / split / 'manifest.jsonl'
                data = {'images': len(scores_path.read_bytes().splitlines()), 'radius': 32,
                        'scores_sha256': file_sha256(scores_path),
                        'candidates_sha256': file_sha256(folder.parent / 'candidates.jsonl'),
                        'source_manifest_sha256': file_sha256(manifest),
                        'restored_from_verified_archive': True,
                        'note': 'Derived completion marker; original temporary timestamp discarded.'}
                marker.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        for report in ('REPORT_ZH.md', 'REPORT_EN.md'):
            shutil.copy2(source / report, target / report)
        if include_depth:
            for split, spec in bundle['depth_archives'].items():
                with zipfile.ZipFile(safe_path(source, spec['path'])) as archive:
                    for item in archive.infolist():
                        destination = safe_path(target / split, item.filename)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(item) as src, destination.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'restore'])
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--include-depth', action='store_true',
                        help='Also restore compressed depth arrays (verify always checks them)')
    args = parser.parse_args()
    if args.action == 'verify':
        print(json.dumps([verify_method(args.results / method) for method in METHODS], indent=2))
    else:
        if args.output is None:
            parser.error('restore requires --output')
        print(restore(args.results, args.output, args.include_depth))


if __name__ == '__main__':
    main()
