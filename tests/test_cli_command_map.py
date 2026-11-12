import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliCommandMapTests(unittest.TestCase):
    def normalize(self, *args):
        script = (
            "const { normalizeCommand } = require('./cli/dc-m'); "
            "process.stdout.write(JSON.stringify(normalizeCommand(JSON.parse(process.argv[1]))));"
        )
        result = subprocess.run(
            ["node", "-e", script, json.dumps(args)],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(result.stdout)

    def test_core_lifecycle_routes_to_existing_service_entry(self):
        self.assertEqual(self.normalize("core", "start"), ["start"])
        self.assertEqual(self.normalize("core", "stop"), ["stop"])
        self.assertEqual(self.normalize("core", "status"), ["status"])
        self.assertEqual(self.normalize("core", "config"), ["settings"])
        self.assertEqual(self.normalize("core", "providers", "list"), ["provider-registry", "list"])
        self.assertEqual(self.normalize("core", "providers", "select", "smollm2-memory"), ["provider-registry", "select", "smollm2-memory"])

    def test_native_and_external_ai_paths_are_distinct(self):
        self.assertEqual(self.normalize("ai", "chat"), ["interact"])
        self.assertEqual(self.normalize("ai", "native", "train", "--epochs=8"), ["train", "--epochs=8"])
        self.assertEqual(self.normalize("ai", "external", "memory-test", "hello"), ["smol-memory", "hello"])
        self.assertEqual(self.normalize("ai", "external", "benchmark", "tasks.json"), ["external-memory-benchmark", "tasks.json"])

    def test_foundation_subcommands_preserve_remaining_arguments(self):
        self.assertEqual(self.normalize("foundation", "memory", "history", "list"), ["md-cache", "list"])
        self.assertEqual(self.normalize("foundation", "memory", "compute", "benchmark", "4"), ["memory-compute", "benchmark", "4"])
        self.assertEqual(self.normalize("foundation", "compute", "route", "status"), ["route", "status"])
        self.assertEqual(self.normalize("foundation", "execution", "action", "state.inspect"), ["agent-action", "state.inspect"])

    def test_experiment_interface_and_legacy_alias_paths(self):
        self.assertEqual(self.normalize("experiments", "external-memory", "hello"), ["smol-memory", "hello"])
        self.assertEqual(self.normalize("interface", "dashboard"), ["html"])
        self.assertEqual(self.normalize("start"), ["start"])

    def test_invalid_namespace_falls_back_to_help_without_side_effects(self):
        self.assertEqual(self.normalize("core", "not-a-command"), ["--help"])
        self.assertEqual(self.normalize("ai", "unavailable", "thing"), ["--help"])

    def test_capability_catalog_distinguishes_active_experimental_and_roadmap(self):
        script = "const {listCapabilities}=require('./cli/capabilities'); process.stdout.write(JSON.stringify(listCapabilities()));"
        result = subprocess.run(["node", "-e", script], cwd=ROOT, check=True, capture_output=True, text=True)
        entries = {entry["id"]: entry for entry in json.loads(result.stdout)}
        self.assertEqual(entries["ai.external.memory"]["status"], "experimental")
        self.assertEqual(entries["roadmap.distillation"]["status"], "planned")
        self.assertIsNone(entries["roadmap.distillation"]["command"])
        self.assertIn("src/core_runtime/supervisor.py", entries["core.lifecycle"]["integration"])
        self.assertIn("ProviderSupervisor owns resident service lifecycle", entries["core.providers"]["integration"])

    def test_missing_command_access_routes_are_exposed(self):
        self.assertEqual(self.normalize("ai", "native", "status"), ["status"])
        self.assertEqual(self.normalize("ai", "native", "teacher", "list"), ["teacher-data", "list"])
        self.assertEqual(self.normalize("foundation", "compute", "status"), ["status"])
        self.assertEqual(self.normalize("capabilities", "list"), ["capabilities", "list"])


if __name__ == "__main__":
    unittest.main()
