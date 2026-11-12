import tempfile
import unittest

from src.memory_store import MemoryStore
from src.self_memory import LayoutController, MemoryWorkspace, PromotionGate


class SelfMemoryTests(unittest.TestCase):
    def test_layout_changes_physical_slot_order_without_changing_value(self):
        workspace = MemoryWorkspace(capacity=8)
        workspace.write("prompt", "数値 7 に対して応答せよ。")
        workspace.write("answer", "7")
        before = workspace.read("answer")
        workspace.reconfigure("answer_first")
        self.assertEqual(workspace.read("answer"), before)
        self.assertEqual(workspace.layout_name, "answer_first")
        self.assertNotEqual(workspace.slot_order, list(range(8)))

    def test_scratch_reset_clears_values_but_preserves_layout_control(self):
        workspace = MemoryWorkspace(capacity=8)
        workspace.reconfigure("answer_first")
        workspace.write("answer", "9")
        workspace.reset_scratch()
        self.assertIsNone(workspace.read("answer"))
        self.assertEqual(workspace.layout_name, "answer_first")
        self.assertEqual(workspace.reset_count, 1)

    def test_candidate_requires_ten_consecutive_perfect_answers(self):
        gate = PromotionGate(required_consecutive=10)
        for _ in range(9):
            self.assertIsNone(gate.observe(True, current_layout="default"))
        candidate = gate.observe(True, current_layout="default")
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["candidate_layout"], "answer_first")

    def test_wrong_answer_resets_streak(self):
        gate = PromotionGate(required_consecutive=10)
        for _ in range(9):
            gate.observe(True, current_layout="default")
        gate.observe(False, current_layout="default")
        self.assertEqual(gate.consecutive_correct, 0)
        self.assertIsNone(gate.observe(True, current_layout="default"))

    def test_layout_controller_persists_audit_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp)
            controller = LayoutController(store)
            controller.record_candidate({"current_layout": "default", "candidate_layout": "answer_first", "reason": "10 consecutive exact matches"})
            saved = store.load_snapshot("self_memory_audit")
            self.assertEqual(saved["candidates"][0]["candidate_layout"], "answer_first")
            self.assertTrue(saved["memory_reset_removal_candidate"])


if __name__ == "__main__":
    unittest.main()
