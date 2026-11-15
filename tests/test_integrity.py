import hashlib
import tempfile
import unittest
from pathlib import Path

from src.foundations.integrity import sha256_file


class IntegrityHelpersTests(unittest.TestCase):
    def test_sha256_file_accepts_path_and_string_and_streams_large_files(self):
        payload = (b"DC-M01-integrity-check\x00" * 100_000) + b"tail"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            path.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(sha256_file(path), expected)
            self.assertEqual(sha256_file(str(path)), expected)

    def test_sha256_file_handles_empty_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.bin"
            path.write_bytes(b"")
            self.assertEqual(sha256_file(path), hashlib.sha256(b"").hexdigest())


if __name__ == "__main__":
    unittest.main()
