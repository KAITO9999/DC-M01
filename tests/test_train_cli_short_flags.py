import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TrainCliShortFlagTests(unittest.TestCase):
    def test_short_and_long_parser_aliases_accept_identical_arguments(self):
        long = subprocess.run(
            [sys.executable, "-m", "src.ai.native.train_sft", "--help"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
        for flag in ("-c, --config", "-e, --epochs", "-b, --batch-size",
                     "-l, --learning-rate", "-s, --seed", "-i, --init-checkpoint",
                     "-q, --qat-stage"):
            self.assertIn(flag, long)


if __name__ == "__main__":
    unittest.main()
