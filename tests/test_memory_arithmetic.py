import unittest

from src.compute_executor import CPUExecutor
from src.memory_compute import MemoryComputeSpace, MemoryProgramError, MemoryRegionSpec


def make_space():
    space = MemoryComputeSpace([
        MemoryRegionSpec("input", "read-only inputs", 8, frozenset({"value"}), False),
        MemoryRegionSpec("work", "mutable working cells", 8),
        MemoryRegionSpec("output", "results", 8),
    ])
    space.seed_cell("left", "input", (0, 0, 0), 12)
    space.seed_cell("right", "input", (1, 0, 0), 5)
    space.seed_cell("zero", "input", (2, 0, 0), 0)
    space.seed_cell("result", "output", (0, 0, 0), None)
    return space


class MemoryArithmeticTests(unittest.TestCase):
    def test_calculate_uses_injected_executor_and_commits_to_memory(self):
        class RecordingExecutor(CPUExecutor):
            name = "RECORDING_CPU"
            def __init__(self):
                self.operations = []
            def binary_op(self, operation, left, right):
                self.operations.append((operation, left, right))
                return super().binary_op(operation, left, right)

        executor = RecordingExecutor()
        space = make_space()
        result = space.execute([
            {"op": "calculate", "operator": "mul", "left": "left", "right": "right", "target": "result"},
            {"op": "read", "cell_id": "result", "as": "answer"},
            {"op": "emit", "register": "answer"},
        ], executor=executor)
        self.assertEqual(result["outputs"], [60.0])
        self.assertEqual(space.snapshot()["cells"]["result"]["value"], 60.0)
        self.assertEqual(executor.operations, [("mul", 12, 5)])
        self.assertEqual(result["trace"][0]["executor"], "RECORDING_CPU")

    def test_calculate_rejects_read_only_target_without_mutation(self):
        space = make_space()
        before = space.snapshot()
        with self.assertRaisesRegex(MemoryProgramError, "read-only"):
            space.execute([{"op": "calculate", "operator": "add", "left": "left",
                            "right": "right", "target": "left"}], executor=CPUExecutor())
        self.assertEqual(space.snapshot(), before)

    def test_calculate_failure_rolls_back_prior_memory_mutations(self):
        space = make_space()
        before = space.snapshot()
        with self.assertRaises(ZeroDivisionError):
            space.execute([
                {"op": "write", "cell_id": "result", "value": 99},
                {"op": "calculate", "operator": "div", "left": "left",
                 "right": "zero", "target": "result"},
            ], executor=CPUExecutor())
        self.assertEqual(space.snapshot(), before)

    def test_calculate_batch_uses_one_vector_dispatch_and_commits_all_results(self):
        space = make_space()
        space.seed_cell("left2", "input", (3, 0, 0), 8)
        space.seed_cell("right2", "input", (4, 0, 0), 2)
        space.seed_cell("result2", "output", (1, 0, 0), None)
        result = space.execute([{
            "op": "calculate_batch", "operator": "add",
            "left": ["left", "left2"], "right": ["right", "right2"],
            "target": ["result", "result2"],
        }], executor=CPUExecutor())
        self.assertEqual(space.snapshot()["cells"]["result"]["value"], 17.0)
        self.assertEqual(space.snapshot()["cells"]["result2"]["value"], 10.0)
        self.assertEqual(result["trace"][0]["count"], 2)

    def test_calculate_batch_rejects_duplicate_targets_without_mutation(self):
        space = make_space()
        before = space.snapshot()
        with self.assertRaisesRegex(MemoryProgramError, "unique"):
            space.execute([{"op": "calculate_batch", "operator": "add",
                            "left": ["left", "right"], "right": ["right", "left"],
                            "target": ["result", "result"]}], executor=CPUExecutor())
        self.assertEqual(space.snapshot(), before)

    def test_calculate_batch_rejects_length_mismatch_without_mutation(self):
        space = make_space()
        before = space.snapshot()
        with self.assertRaisesRegex(MemoryProgramError, "equal-length"):
            space.execute([{"op": "calculate_batch", "operator": "add",
                            "left": ["left"], "right": ["right", "left"],
                            "target": ["result"]}], executor=CPUExecutor())
        self.assertEqual(space.snapshot(), before)

    def test_calculate_rejects_non_numeric_operands(self):
        space = make_space()
        space.seed_cell("text", "input", (3, 0, 0), "not numeric")
        with self.assertRaisesRegex(MemoryProgramError, "numeric"):
            space.execute([{"op": "calculate", "operator": "add", "left": "left",
                            "right": "text", "target": "result"}], executor=CPUExecutor())


if __name__ == "__main__":
    unittest.main()
