import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TrainCliShortFlagTests(unittest.TestCase):

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the DC-M CLI")
    def test_default_train_command_dispatches_to_persistent_candidate_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "python-args.json"
            python_proxy = root / "python-proxy"
            python_proxy.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "open(os.environ['DC_M_CAPTURE'], 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n"
                "print(json.dumps({'id':'train-test-id','state':'running','candidate_checkpoint':'candidate.pt'}))\n",
                encoding="utf-8",
            )
            python_proxy.chmod(0o755)
            env = os.environ.copy()
            env["DC_M_PYTHON"] = str(python_proxy)
            env["DC_M_CAPTURE"] = str(capture)
            result = subprocess.run(
                [shutil.which("node"), str(ROOT / "cli" / "dc-m.js"), "train",
                 "--epochs", "3", "--config", "configs/experiments/stage_a_code_smoke.json",
                 "--without-teachers"],
                check=False, cwd=ROOT, env=env, capture_output=True, text=True, timeout=20,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("train-test-id (running)", result.stdout)
            args = json.loads(capture.read_text(encoding="utf-8"))
            self.assertEqual(args[:4], ["-m", "src.runtime_cli", "learning-jobs", "start"])
            self.assertIn("--without-teachers", args)
            self.assertNotIn("--promote-best", args)
            self.assertNotIn("src.train_sft", args)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the DC-M CLI")
    def test_advanced_train_options_require_explicit_direct_mode(self):
        result = subprocess.run(
            [shutil.which("node"), str(ROOT / "cli" / "dc-m.js"), "train", "--batch-size", "2"],
            check=False, cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--direct", result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for the DC-M CLI")
    def test_tool_demo_training_option_requires_direct_mode_and_is_forwarded(self):
        blocked = subprocess.run(
            [shutil.which("node"), str(ROOT / "cli" / "dc-m.js"), "train", "--include-tool-demos"],
            check=False, cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(blocked.returncode, 2)
        self.assertIn("--direct", blocked.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "python-args.json"
            python_proxy = root / "python-proxy"
            python_proxy.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "open(os.environ['DC_M_CAPTURE'], 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n"
                "print('training invoked')\n",
                encoding="utf-8",
            )
            python_proxy.chmod(0o755)
            env = os.environ.copy()
            env["DC_M_PYTHON"] = str(python_proxy)
            env["DC_M_CAPTURE"] = str(capture)
            result = subprocess.run(
                [shutil.which("node"), str(ROOT / "cli" / "dc-m.js"), "train", "--direct",
                 "--include-tool-demos", "--tool-demo-dir", "data/curriculum/tool_demos_v3"],
                check=False, cwd=ROOT, env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = json.loads(capture.read_text(encoding="utf-8"))
            self.assertIn("--include-tool-demos", args)
            self.assertIn("--tool-demo-dir", args)
            self.assertIn("data/curriculum/tool_demos_v3", args)

    def test_short_and_long_parser_aliases_accept_identical_arguments(self):
        long = subprocess.run(
            [sys.executable, "-m", "src.ai.native.train_sft", "--help"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
        for flag in ("-c, --config", "-e, --epochs", "-b, --batch-size",
                     "-l, --learning-rate", "-s, --seed", "-i, --init-checkpoint",
                     "-q, --qat-stage", "--include-tool-demos", "--tool-demo-dir"):
            self.assertIn(flag, long)


if __name__ == "__main__":
    unittest.main()
