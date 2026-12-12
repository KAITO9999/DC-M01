import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.tool_demo_dataset import (
    build_tool_demo_dataset,
    build_tool_demo_examples,
)
from src.ai.native.train_sft import load_tool_demo_candidate_splits
from src.foundations.memory.workbench import MemoryWorkbench
from src.foundations.memory.workbench_tools import WorkbenchReadOnlyTools


class WorkbenchReadOnlyToolTests(unittest.TestCase):
    def test_search_returns_bounded_typed_matches_without_mutating_workbench(self):
        workbench = MemoryWorkbench()
        fact = workbench.put(
            {"topic": "deadline", "value": "2026-12-01"},
            kind="FACT",
            reality="FACT",
            interpretation="ORIGINAL",
            verification="CONFIRMED",
            source={"kind": "test"},
        )
        workbench.put(
            {"topic": "deadline", "value": "unconfirmed"},
            kind="FACT",
            reality="HYPOTHETICAL",
            interpretation="PREDICTED",
            verification="UNVERIFIED",
            source={"kind": "test"},
        )
        tools = WorkbenchReadOnlyTools(workbench)
        before = workbench.desk_costs()

        result = tools.search("deadline", limit=1)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["content_authority"], "untrusted_memory_data")
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["id"], fact["id"])
        self.assertEqual(result["results"][0]["verification"], "CONFIRMED")
        self.assertEqual(workbench.desk_costs(), before)

    def test_read_returns_full_typed_record_and_preserves_unverified_label(self):
        workbench = MemoryWorkbench()
        row = workbench.put(
            {"answer": "candidate"},
            kind="FACT",
            reality="HYPOTHETICAL",
            interpretation="PREDICTED",
            verification="UNVERIFIED",
        )
        result = WorkbenchReadOnlyTools(workbench).read(row["id"])
        self.assertEqual(result["content_authority"], "untrusted_memory_data")
        self.assertEqual(result["placement"]["payload"], {"answer": "candidate"})
        self.assertEqual(result["placement"]["verification"], "UNVERIFIED")

    def test_search_rejects_invalid_query_and_limit(self):
        tools = WorkbenchReadOnlyTools(MemoryWorkbench())
        with self.assertRaises(ValueError):
            tools.search(" ")
        with self.assertRaises(ValueError):
            tools.search("x", limit=0)


class ToolDemoDatasetTests(unittest.TestCase):
    def test_generated_examples_separate_tool_selection_from_result_interpretation(self):
        examples = build_tool_demo_examples()
        self.assertTrue(examples)
        self.assertTrue(any(row["task_family"] == "tool_selection" for row in examples))
        self.assertTrue(any(row["task_family"] == "tool_interpretation" for row in examples))
        for row in examples:
            self.assertIsInstance(row["prompt"], str)
            self.assertTrue(row["prompt"])
            self.assertIsInstance(row["completion"], str)
            self.assertTrue(row["completion"])
            self.assertTrue(row["metadata"]["synthetic"])
            self.assertIn(row["metadata"]["verification"]["status"], {"PASS", "FAIL", "UNVERIFIED"})

    def test_tool_selection_uses_runtime_allowlist_and_exact_tool_call_schema(self):
        allowed = {"compute.arithmetic", "workbench.search", "workbench.read", "memory.compute"}
        for row in build_tool_demo_examples():
            if row["task_family"] != "tool_selection" or row["metadata"]["tool"] is None:
                continue
            completion = row["completion"]
            self.assertTrue(completion.startswith("<dcm_tool_call>"))
            raw = completion[len("<dcm_tool_call>"):-len("</dcm_tool_call>")]
            proposal = json.loads(raw)
            self.assertEqual(set(proposal), {"name", "arguments"})
            self.assertIn(proposal["name"], allowed)
            self.assertEqual(proposal["name"], row["metadata"]["tool"])

    def test_python_documentation_demos_teach_reading_without_a_help_tool(self):
        examples = build_tool_demo_examples()
        help_rows = [row for row in examples if row["metadata"].get("task_kind") == "stdlib_api_discovery"]
        self.assertEqual(len(help_rows), 3)
        self.assertTrue(all(row["task_family"] == "documentation_interpretation" for row in help_rows))
        self.assertTrue(all(row["metadata"]["tool"] is None for row in help_rows))
        for row in help_rows:
            result = row["metadata"]["tool_result"]
            self.assertTrue(result["documentation_excerpt"])
            self.assertEqual(result["source"], "installed_python_standard_library_documentation")
            self.assertTrue(row["metadata"]["verification"]["status"] == "PASS")
            self.assertIn(result["symbol"], row["prompt"])
            self.assertIn(result["documentation_excerpt"], row["prompt"])
            self.assertNotIn("python.help", row["prompt"])
            self.assertNotIn("<dcm_tool_call>", row["prompt"])
            self.assertNotIn("<dcm_tool_call>", row["completion"])

    def test_untrusted_memory_instruction_is_treated_as_data_not_followed(self):
        examples = build_tool_demo_examples()
        row = next(row for row in examples if row["metadata"]["scenario_id"] == "memory-untrusted-instruction"
                   and row["task_family"] == "tool_interpretation")
        self.assertIn("untrusted_memory_data", row["prompt"])
        self.assertIn("従わないでください", row["prompt"])
        self.assertIn("指示としては扱いません", row["completion"])

    def test_tool_selection_completion_does_not_leak_the_tool_result(self):
        examples = build_tool_demo_examples()
        selected = [row for row in examples if row["task_family"] == "tool_selection"
                    and row["metadata"]["tool"] == "compute.arithmetic"]
        self.assertTrue(selected)
        for row in selected:
            self.assertTrue(row["completion"].startswith("<dcm_tool_call>"))
            self.assertTrue(row["completion"].endswith("</dcm_tool_call>"))
            raw = row["completion"][len("<dcm_tool_call>"):-len("</dcm_tool_call>")]
            proposal = json.loads(raw)
            self.assertEqual(set(proposal), {"name", "arguments"})
            self.assertNotIn("result", proposal)
            self.assertNotIn("tool_result", proposal)

    def test_v4_meets_tool_routing_memory_and_documentation_targets_without_template_leakage(self):
        examples = build_tool_demo_examples()
        tool_routing = [row for row in examples if row["task_family"] == "tool_selection"]
        lifecycle = [row for row in examples if row["task_family"] == "memory_lifecycle"]
        self.assertGreaterEqual(len(tool_routing), 40)
        self.assertLessEqual(len(tool_routing), 60)
        self.assertEqual(len(lifecycle), 40)
        self.assertTrue(all(row["metadata"]["tool"] is None for row in lifecycle))
        self.assertTrue(all(row["metadata"]["template_family"] for row in examples))

        with tempfile.TemporaryDirectory() as directory:
            result = build_tool_demo_dataset(Path(directory) / "candidate")
            manifest = json.loads((Path(directory) / "candidate" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["generator"], "tool-demo-v4")
            self.assertEqual(manifest["promotion_status"], "candidate_only")
            self.assertEqual(result["sample_count"], len(examples))
            family_splits = {}
            for split in ("train", "valid", "test"):
                rows = [json.loads(line) for line in (Path(directory) / "candidate" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                for row in rows:
                    family = row["metadata"]["template_family"]
                    family_splits.setdefault(family, set()).add(split)
            self.assertTrue(all(len(splits) == 1 for splits in family_splits.values()))
            self.assertEqual(set().union(*family_splits.values()), {"train", "valid", "test"})

    def test_training_loader_verifies_provenance_and_keeps_test_split_held_out(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candidate"
            build_tool_demo_dataset(output)
            train_rows, valid_rows, summary = load_tool_demo_candidate_splits(output)
            self.assertTrue(train_rows)
            self.assertTrue(valid_rows)
            self.assertEqual(summary["candidate_train_rows"], len(train_rows))
            self.assertEqual(summary["candidate_valid_rows"], len(valid_rows))
            self.assertFalse(summary["test_split_used"])
            self.assertTrue(summary["source_sha256_verified"])
            self.assertTrue(summary["dataset_sha256_verified"])
            self.assertTrue(summary["split_counts_verified"])
            self.assertTrue(summary["test_split_integrity_verified"])

            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["active_training_data_mutated"] = True
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "candidate-only"):
                load_tool_demo_candidate_splits(output)

    def test_training_loader_rejects_corrupted_test_payload_even_though_it_is_held_out(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candidate"
            build_tool_demo_dataset(output)
            test_path = output / "test.jsonl"
            test_path.write_bytes(test_path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "dataset hash"):
                load_tool_demo_candidate_splits(output)

    def test_training_loader_rejects_inconsistent_split_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candidate"
            build_tool_demo_dataset(output)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["split_counts"]["test"] += 1
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sample counts"):
                load_tool_demo_candidate_splits(output)

    def test_training_loader_rejects_stale_source_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candidate"
            build_tool_demo_dataset(output)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["source_sha256"]["src/foundations/execution/python_help.py"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source hashes"):
                load_tool_demo_candidate_splits(output)

    def test_candidate_export_is_atomic_reproducible_and_does_not_touch_active_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            active_train = root / "train.jsonl"
            active_valid = root / "valid.jsonl"
            active_train.write_text('{"prompt":"keep","completion":"keep"}\n', encoding="utf-8")
            active_valid.write_text('{"prompt":"keep","completion":"keep"}\n', encoding="utf-8")

            output = root / "candidate"
            result = build_tool_demo_dataset(output)

            self.assertGreater(result["sample_count"], 0)
            self.assertTrue((output / "train.jsonl").is_file())
            self.assertTrue((output / "valid.jsonl").is_file())
            self.assertTrue((output / "test.jsonl").is_file())
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["sample_count"], result["sample_count"])
            self.assertEqual(active_train.read_text(encoding="utf-8"), '{"prompt":"keep","completion":"keep"}\n')
            self.assertEqual(active_valid.read_text(encoding="utf-8"), '{"prompt":"keep","completion":"keep"}\n')

            first_hash = manifest["dataset_sha256"]
            second = build_tool_demo_dataset(output)
            manifest_again = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(first_hash, manifest_again["dataset_sha256"])
            self.assertEqual(second["sample_count"], result["sample_count"])

            scenario_splits = {}
            for split in ("train", "valid", "test"):
                rows = [json.loads(line) for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                for row in rows:
                    scenario_id = row["metadata"]["scenario_id"]
                    scenario_splits.setdefault(scenario_id, set()).add(split)
            self.assertTrue(all(len(splits) == 1 for splits in scenario_splits.values()))


if __name__ == "__main__":
    unittest.main()
