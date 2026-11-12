import tempfile
import unittest
from array import array
from pathlib import Path

from src.compute_executor import CPUExecutor, RustCPUExecutor
from src.rust_core import RustControlCore


class RustCPUExecutorTests(unittest.TestCase):
    def test_native_rust_vector_kernel_matches_python_reference(self):
        executor = RustCPUExecutor()
        reference = CPUExecutor()
        for operation in ("add", "sub", "mul", "div", "min", "max"):
            with self.subTest(operation=operation):
                left = [2.0, -4.0, 9.5, 0.25]
                right = [3.0, 2.0, 1.25, 0.5]
                actual = executor.vector_binary(operation, left, right)
                expected = reference.vector_binary(operation, left, right)
                self.assertEqual(actual, expected)
        self.assertIn(executor.implementation, {"rust_native", "python_reference"})

    def test_missing_native_library_falls_back_to_python_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = RustControlCore(Path(tmp) / "missing.so")
            executor = RustCPUExecutor(core=core)
            self.assertEqual(executor.implementation, "python_reference")
            self.assertEqual(
                executor.vector_binary("add", [1.0, 2.0], [3.0, 4.0]),
                [4.0, 6.0],
            )

    def test_native_backend_rejects_invalid_vectors_and_division_by_zero(self):
        executor = RustCPUExecutor()
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            executor.vector_binary("add", [1.0], [])
        with self.assertRaises(ZeroDivisionError):
            executor.vector_binary("div", [1.0], [0.0])
        with self.assertRaises(ValueError):
            executor.vector_binary("add", [float("nan")], [1.0])

    def test_native_in_place_api_writes_to_caller_owned_f64_buffer(self):
        executor = RustCPUExecutor()
        self.assertTrue(executor.core.vector_available)
        left = array("d", [1.0, -2.5, 4.0])
        right = array("d", [3.0, 0.5, -1.0])
        output = array("d", [0.0, 0.0, 0.0])
        returned = executor.vector_binary_into("add", left, right, output)
        self.assertIs(returned, output)
        self.assertEqual(output.tolist(), [4.0, -2.0, 3.0])

    def test_native_in_place_api_supports_all_operations(self):
        executor = RustCPUExecutor()
        left = array("d", [6.0, 2.0, -4.0])
        right = array("d", [3.0, 4.0, 2.0])
        expected = {
            "add": [9.0, 6.0, -2.0],
            "sub": [3.0, -2.0, -6.0],
            "mul": [18.0, 8.0, -8.0],
            "div": [2.0, 0.5, -2.0],
            "min": [3.0, 2.0, -4.0],
            "max": [6.0, 4.0, 2.0],
        }
        for operation, values in expected.items():
            with self.subTest(operation=operation):
                output = array("d", [0.0] * len(left))
                executor.vector_binary_into(operation, left, right, output)
                self.assertEqual(output.tolist(), values)

    def test_native_in_place_api_rejects_overlapping_memory(self):
        executor = RustCPUExecutor()
        left = array("d", [1.0, 2.0, 3.0])
        right = array("d", [4.0, 5.0, 6.0])
        with self.assertRaisesRegex(ValueError, "overlap"):
            executor.vector_binary_into("add", left, right, left)

    def test_native_in_place_api_rejects_shape_and_value_errors(self):
        executor = RustCPUExecutor()
        left = array("d", [1.0, 2.0])
        right = array("d", [3.0, 4.0])
        output = array("d", [0.0])
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            executor.vector_binary_into("add", left, right, output)
        with self.assertRaises(ZeroDivisionError):
            executor.vector_binary_into("div", left, array("d", [1.0, 0.0]),
                                        array("d", [0.0, 0.0]))
        with self.assertRaises(ValueError):
            executor.vector_binary_into("add", array("d", [float("nan")]),
                                        array("d", [1.0]), array("d", [0.0]))

    def test_missing_native_in_place_symbol_uses_python_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = RustControlCore(Path(tmp) / "missing.so")
            executor = RustCPUExecutor(core=core)
            left = array("d", [1.0, 2.0])
            right = array("d", [3.0, 4.0])
            output = array("d", [0.0, 0.0])
            returned = executor.vector_binary_into("mul", left, right, output)
            self.assertIs(returned, output)
            self.assertEqual(output.tolist(), [3.0, 8.0])


if __name__ == "__main__":
    unittest.main()
