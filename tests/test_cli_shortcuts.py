import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliShortcutTests(unittest.TestCase):
    def normalize(self, *args):
        script = (
            "const { normalizeCommand } = require('./cli/dc-m'); "
            "process.stdout.write(JSON.stringify(normalizeCommand(JSON.parse(process.argv[1]))));"
        )
        result = subprocess.run(
            ["node", "-e", script, json.dumps(args)],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        return json.loads(result.stdout)

    def test_core_and_memory_shortcuts_preserve_existing_routes(self):
        self.assertEqual(self.normalize("-c", "status"), ["status"])
        self.assertEqual(self.normalize("-c", "start"), ["start"])
        self.assertEqual(self.normalize("-c", "providers", "list"), ["provider-registry", "list"])
        self.assertEqual(self.normalize("-m", "history", "list"), ["md-cache", "list"])
        self.assertEqual(self.normalize("-m", "compute", "benchmark"), ["memory-compute", "benchmark"])

    def test_settings_menu_hides_unavailable_npu_selection_and_keeps_other_controls(self):
        result = subprocess.run(
            ["node", "cli/dc-m.js", "settings"],
            cwd=ROOT, input="\n", capture_output=True, text=True, check=True,
        )
        self.assertIn("[1-6", result.stdout)
        self.assertNotIn("Set compute backend to NPU", result.stdout)
        self.assertIn('settings.configured_backend === "NPU"', (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8"))
        self.assertIn("DCメモリベース推論", result.stdout)
        self.assertIn("自省スイッチを切替", result.stdout)
        self.assertIn("メモリ演算実行者を設定", result.stdout)

    def test_help_mentions_html_dashboard_and_training_short_flags(self):
        source = (ROOT / "cli" / "dc-m.js").read_text(encoding="utf-8")
        self.assertIn("-html", source)
        self.assertIn("-c CONFIG / -e EPOCHS", source)
        self.assertIn('if (root === "-c")', source)
        self.assertIn('if (root === "-m")', source)
        help_result = subprocess.run(
            ["node", "cli/dc-m.js", "--help"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertIn("npx DC-M start", help_result.stdout)
        self.assertIn("npx DC-M -c start|status|stop|config", help_result.stdout)
        self.assertIn("npx DC-M -html", help_result.stdout)
        config_path = ROOT / "configs" / "runtime.json"
        original_config = config_path.read_bytes()
        try:
            english_help = subprocess.run(
                ["node", "cli/dc-m.js", "--lang=en", "--help"],
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
        finally:
            config_path.write_bytes(original_config)
        self.assertIn("Canonical runtime startup", english_help.stdout)
        self.assertIn("npx DC-M -html", english_help.stdout)


if __name__ == "__main__":
    unittest.main()
