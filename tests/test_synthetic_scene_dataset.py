from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from src.foundations.graphics.scene_graph import SceneGraph
from src.foundations.graphics.synthetic_dataset import (
    GENERATOR_VERSION,
    iter_synthetic_scenes,
    write_synthetic_dataset,
)


class SyntheticSceneDatasetTests(unittest.TestCase):
    def test_generation_is_deterministic_and_has_exact_semantic_labels(self):
        first = list(iter_synthetic_scenes(count=4, seed=73))
        second = list(iter_synthetic_scenes(count=4, seed=73))
        self.assertEqual(first, second)
        self.assertEqual(first[0]["generator_version"], GENERATOR_VERSION)
        for sample in first:
            scene = SceneGraph.from_dict(sample["scene"])
            self.assertEqual(scene.validate()["status"], "valid")
            labels = sample["labels"]
            self.assertEqual({row["region_id"] for row in labels["regions"]}, {"body", "eye_left", "eye_right"})
            self.assertEqual(labels["regions"][1]["contained_by"], "body")
            self.assertEqual(labels["regions"][1]["adjacent_to"], ["eye_right"])
            ET.fromstring(scene.export_svg())

    def test_different_seeds_change_scene_geometry(self):
        first = next(iter_synthetic_scenes(count=1, seed=1))
        second = next(iter_synthetic_scenes(count=1, seed=2))
        self.assertNotEqual(first["labels"], second["labels"])

    def test_dataset_writer_is_atomic_and_records_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenes.jsonl"
            summary = write_synthetic_dataset(path, count=3, seed=11)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            records = [json.loads(line) for line in lines]
            digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
            self.assertEqual(summary["record_count"], 3)
            self.assertEqual(summary["sha256"], digest)
            self.assertEqual(list(Path(directory).glob(".scenes.jsonl.*.tmp")), [])
            self.assertEqual([row["scene_index"] for row in records], [0, 1, 2])

    def test_invalid_count_and_seed_are_rejected(self):
        with self.assertRaises(ValueError):
            list(iter_synthetic_scenes(count=0, seed=1))
        with self.assertRaises(ValueError):
            list(iter_synthetic_scenes(count=1, seed=True))


if __name__ == "__main__":
    unittest.main()
