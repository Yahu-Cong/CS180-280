import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from plane_reproj.result_archive import (
    METHODS, file_sha256, read_bytes, restore, safe_path, sha256, verify_method,
)


class ResultArchiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.results = self.base / 'results'
        for method in METHODS:
            root = self.results / method
            root.mkdir(parents=True)
            document = {'note': '原始配置', 'threshold': 0.015}
            raw = json.dumps(document, indent=2, ensure_ascii=False).encode()
            record = b'{"id":"rejected","score":null}\n'
            csv = b'id,score\nrejected,\n'
            with zipfile.ZipFile(root / 'artifacts.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
                archive.writestr('test/scores.jsonl', record)
            (root / 'depth').mkdir()
            with zipfile.ZipFile(root / 'depth/test.zip', 'w') as archive:
                archive.writestr('depth/a.npz', b'unchanged compressed depth bytes')
            bundle = {'documents': {'protocol.json': document},
                'document_serialization': {'protocol.json': {'ensure_ascii': False, 'final_newline': False}},
                'aliases': {'trial/scores.jsonl': 'test/scores.jsonl'},
                'external_files': {}, 'depth_archives': {'test': {
                    'path': 'depth/test.zip', 'sha256': file_sha256(root / 'depth/test.zip'), 'images': 1}},
                'source_files': {name: {'sha256': sha256(data), 'bytes': len(data)}
                    for name, data in [('protocol.json', raw), ('test/scores.jsonl', record), ('trial/scores.jsonl', record)]},
                'scores_csv_sha256': sha256(csv)}
            (root / 'experiment.json').write_text(json.dumps(bundle))
            (root / 'scores.csv').write_bytes(csv)
            for report in ('REPORT_ZH.md', 'REPORT_EN.md'):
                (root / report).write_text('report')

    def tearDown(self):
        self.tmp.cleanup()

    def test_restore_preserves_bytes_null_scores_and_deduplicated_alias(self):
        output = restore(self.results, self.base / 'restored', include_depth=True)
        for method in METHODS:
            for name in ('protocol.json', 'test/scores.jsonl', 'trial/scores.jsonl'):
                self.assertEqual((output / method / name).read_bytes(), read_bytes(self.results / method / name))
            self.assertIsNone(json.loads((output / method / 'trial/scores.jsonl').read_text())['score'])
            self.assertEqual((output / method / 'test/depth/a.npz').read_bytes(), b'unchanged compressed depth bytes')

    def test_reject_overwrite_and_escaping_paths(self):
        with self.assertRaises(ValueError):
            restore(self.results, self.results)
        for name in ('../escape', '/absolute', 'dir/../../escape', 'dir\\escape'):
            with self.assertRaises(ValueError):
                safe_path(self.base, name)

    def test_tampered_scores_and_metadata_are_detected(self):
        root = self.results / METHODS[0]
        (root / 'scores.csv').write_text('id,score\nrejected,0\n')
        with self.assertRaisesRegex(ValueError, 'Score table hash'):
            verify_method(root)
        root = self.results / METHODS[1]
        bundle = json.loads((root / 'experiment.json').read_text())
        bundle['documents']['protocol.json']['threshold'] = 1
        (root / 'experiment.json').write_text(json.dumps(bundle))
        with self.assertRaisesRegex(ValueError, 'Artifact hash'):
            verify_method(root)


if __name__ == '__main__':
    unittest.main()
