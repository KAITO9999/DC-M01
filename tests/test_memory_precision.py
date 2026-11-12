import unittest

import torch

from src.memory_precision import (
    FORMAT_ID,
    fp8_runtime_supported,
    normalize_precision,
    pack_float_payload,
    select_memory_precision,
    unpack_float_payload,
)


class MemoryPrecisionTests(unittest.TestCase):
    def test_precision_selector_uses_model_entropy_thresholds(self):
        self.assertEqual(select_memory_precision(0.9)["precision"], "fp32")
        self.assertEqual(select_memory_precision(0.5)["precision"], "fp16")
        expected_low = "fp8" if fp8_runtime_supported() else "fp16"
        self.assertEqual(select_memory_precision(0.1)["precision"], expected_low)
        self.assertEqual(select_memory_precision(0.9)["selection_source"], "model_confidence_heuristic")

    def test_precision_selector_rejects_non_finite_and_out_of_range_values(self):
        for value in (float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_memory_precision(value)

    def test_supported_storage_formats_round_trip_to_float32(self):
        value = torch.linspace(-1.0, 1.0, 257).reshape(1, 257)
        available = ["fp32", "fp16"]
        if fp8_runtime_supported():
            available.append("fp8")
        for precision in available:
            with self.subTest(precision=precision):
                payload = pack_float_payload(value, precision)
                restored = unpack_float_payload(payload)
                self.assertEqual(payload["format_id"], FORMAT_ID)
                self.assertEqual(payload["precision"], precision)
                self.assertEqual(restored.dtype, torch.float32)
                self.assertEqual(tuple(restored.shape), tuple(value.shape))
                self.assertTrue(bool(torch.isfinite(restored).all().item()))
                self.assertEqual(payload["bytes_per_value"], {"fp32": 4, "fp16": 2, "fp8": 1}[precision])
                if precision == "fp32":
                    self.assertTrue(torch.equal(restored, value))
                else:
                    self.assertGreaterEqual(payload["relative_l2_error"], 0.0)

    def test_payload_metadata_corruption_is_rejected(self):
        payload = pack_float_payload(torch.tensor([0.25, -0.5]), "fp16")
        payload["n_values"] = 3
        with self.assertRaises(ValueError):
            unpack_float_payload(payload)

    def test_unknown_precision_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_precision("tq4")
        with self.assertRaises(TypeError):
            normalize_precision(None)


if __name__ == "__main__":
    unittest.main()
