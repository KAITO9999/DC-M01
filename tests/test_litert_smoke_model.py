from __future__ import annotations

import unittest

from scripts.create_litert_smoke_model import build_smoke_model, validate_smoke_model


class LiteRTSmokeModelTests(unittest.TestCase):
    def test_generates_one_input_float32_add_model(self) -> None:
        metadata = validate_smoke_model(build_smoke_model())
        self.assertEqual(metadata["operator"], "ADD")
        self.assertEqual(metadata["input_shape"], [1, 2])
        self.assertEqual(metadata["output_shape"], [1, 2])
        self.assertEqual(metadata["input_elements"], 2)
        self.assertEqual(metadata["semantics"], "output = input + input")
        self.assertEqual(len(metadata["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
