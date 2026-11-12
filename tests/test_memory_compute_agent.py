import unittest

from src.memory_compute_agent import MemoryTaskGate, execute_proposal


class MemoryTaskGateTests(unittest.TestCase):
    def test_supported_copy_task_compiles_and_executes(self):
        result = MemoryTaskGate().execute({"task": "copy", "source": "input_a", "target": "result"})
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["outputs"], [73])

    def test_supported_follow_task_compiles_and_executes(self):
        result = MemoryTaskGate().execute({"task": "follow", "source": "input_a", "relation": "output"})
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["outputs"], [None])

    def test_supported_compare_task_compiles_and_executes(self):
        result = MemoryTaskGate().execute({"task": "compare", "left": "input_a", "right": "input_b"})
        self.assertEqual(result["outputs"], [True])

    def test_supported_neighbor_task_compiles_and_executes(self):
        result = MemoryTaskGate().execute({"task": "neighbor", "cell_id": "origin", "offset": [1, 0, 0]})
        self.assertEqual(result["outputs"], ["adjacent"])

    def test_unsupported_arithmetic_is_refused_before_execution(self):
        result = MemoryTaskGate().execute({"task": "arithmetic", "expression": "73 + 1"})
        self.assertEqual(result["status"], "refused")
        self.assertFalse(result["committed"])

    def test_arbitrary_code_task_is_refused(self):
        result = MemoryTaskGate().execute({"task": "execute_code", "code": "print(1)"})
        self.assertEqual(result["status"], "refused")

    def test_unknown_fields_are_rejected(self):
        result = MemoryTaskGate().execute({"task": "copy", "source": "input_a", "target": "result", "extra": "not allowed"})
        self.assertEqual(result["status"], "refused")

    def test_model_proposal_must_be_json_and_whitelisted(self):
        self.assertEqual(execute_proposal("not json")["status"], "refused")
        self.assertEqual(execute_proposal('{"task":"run_python","code":"print(1)"}')["status"], "refused")

if __name__ == "__main__": unittest.main()
