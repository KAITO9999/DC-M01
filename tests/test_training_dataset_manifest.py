import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.train_sft import validate_dataset_manifest


class TrainingDatasetManifestTests(unittest.TestCase):
    def test_manifest_verification_checks_split_hashes_and_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / 'train.jsonl'
            valid = root / 'valid.jsonl'
            train.write_text('{"prompt":"a","completion":"b"}\n', encoding='utf-8')
            valid.write_text('{"prompt":"c","completion":"d"}\n', encoding='utf-8')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({
                'schema_version': 1,
                'sha256': {
                    'train.jsonl': hashlib.sha256(train.read_bytes()).hexdigest(),
                    'valid.jsonl': hashlib.sha256(valid.read_bytes()).hexdigest(),
                },
                'train': {'rows': 1},
                'valid': {'rows': 1},
            }), encoding='utf-8')
            result = validate_dataset_manifest(manifest, train, valid)
            self.assertEqual(result['status'], 'verified')
            self.assertEqual(result['train_rows'], 1)
            self.assertEqual(result['valid_rows'], 1)

    def test_manifest_verification_rejects_modified_split_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / 'train.jsonl'
            valid = root / 'valid.jsonl'
            train.write_text('{"prompt":"a","completion":"b"}\n', encoding='utf-8')
            valid.write_text('{"prompt":"c","completion":"d"}\n', encoding='utf-8')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({
                'schema_version': 1,
                'sha256': {'train.jsonl': '0' * 64, 'valid.jsonl': hashlib.sha256(valid.read_bytes()).hexdigest()},
                'train': {'rows': 1}, 'valid': {'rows': 1},
            }), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'train split hash mismatch'):
                validate_dataset_manifest(manifest, train, valid)

    def test_legacy_manifest_without_hashes_is_reported_not_misrepresented_as_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / 'train.jsonl'
            valid = root / 'valid.jsonl'
            train.write_text('{"prompt":"a","completion":"b"}\n', encoding='utf-8')
            valid.write_text('{"prompt":"c","completion":"d"}\n', encoding='utf-8')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'dataset': 'legacy'}), encoding='utf-8')
            result = validate_dataset_manifest(manifest, train, valid)
            self.assertEqual(result['status'], 'hashes_unavailable')


if __name__ == '__main__':
    unittest.main()
