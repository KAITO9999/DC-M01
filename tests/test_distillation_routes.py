import tempfile
import unittest
from pathlib import Path

from src.ai.distillation.routes import list_routes, work_training_pairs
from src.ai.native.teacher_data import TeacherDataset


class DistillationRouteTests(unittest.TestCase):
    def test_routes_separate_work_from_experimental_conversion(self):
        routes = {row["id"]: row for row in list_routes()}
        self.assertEqual(routes["work-text-sft"]["state"], "available")
        self.assertEqual(routes["experiment-layerwise-hidden-state"]["state"], "blocked-public-api")
        self.assertEqual(routes["external-opaque-kv-state"]["state"], "verified-external-state-only")
        self.assertEqual(routes["experiment-gguf-quantization"]["state"], "not-a-tinychargru-conversion")

    def test_work_route_exports_approved_teacher_data_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            row = dataset.ingest(
                prompt="Compute 2+2", answer="4",
                teacher_id="teacher-a", model_version="v1",
                source="authorized", task_id="sum-2-2",
            )
            self.assertEqual(work_training_pairs(dataset)["count"], 0)
            dataset.promote(row["id"], validation={"status": "passed", "checks": ["verified"]})
            result = work_training_pairs(dataset)
            self.assertEqual(result["count"], 1)
            self.assertEqual(result["pairs"][0]["completion"], "4")
            self.assertFalse(result["automatic_approval"])


if __name__ == "__main__":
    unittest.main()
