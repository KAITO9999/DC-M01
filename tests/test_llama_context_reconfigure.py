import unittest
from unittest.mock import Mock

from src.ai.external.llama_server import LlamaServerRunner


class LlamaContextReconfigureTests(unittest.TestCase):
    def runner(self):
        runner = object.__new__(LlamaServerRunner)
        runner.context_size = 2048
        runner.close = Mock()
        runner._launch = Mock()
        return runner

    def test_context_change_restarts_runner_and_reports_context_bound_snapshots(self):
        runner = self.runner()
        report = runner.set_context_size(4096)
        self.assertEqual(runner.context_size, 4096)
        self.assertTrue(report["restarted"])
        self.assertTrue(report["saved_slot_snapshots_require_matching_context"])
        runner.close.assert_called_once_with()
        runner._launch.assert_called_once_with()

    def test_failed_context_start_rolls_back_to_previous_context(self):
        runner = self.runner()
        runner._launch.side_effect = [RuntimeError("no memory"), None]
        with self.assertRaisesRegex(RuntimeError, "previous context 2048 was restored"):
            runner.set_context_size(8192)
        self.assertEqual(runner.context_size, 2048)
        self.assertEqual(runner._launch.call_count, 2)
        self.assertEqual(runner.close.call_count, 2)

    def test_context_range_is_bounded_and_same_size_does_not_restart(self):
        runner = self.runner()
        with self.assertRaises(ValueError):
            runner.set_context_size(16384)
        unchanged = runner.set_context_size(2048)
        self.assertFalse(unchanged["changed"])
        runner.close.assert_not_called()
        runner._launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
