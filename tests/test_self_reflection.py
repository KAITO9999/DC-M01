import tempfile
import unittest
from pathlib import Path

from src.self_reflection import SelfReflectionController, safe_calculate


class SelfReflectionTests(unittest.TestCase):
    def test_calculator_tool_supports_basic_arithmetic_without_eval(self):
        self.assertEqual(safe_calculate('12 + 7'), 19)
        self.assertEqual(safe_calculate('(12 + 7) * 2'), 38)

    def test_calculator_rejects_code_and_unbounded_operations(self):
        with self.assertRaises(ValueError):
            safe_calculate('__import__("os").system("id")')
        with self.assertRaises(ValueError):
            safe_calculate('2 ** 100000')

    def test_wrong_answer_retries_with_tool_and_records_failure(self):
        agent = SelfReflectionController()
        result = agent.solve_numeric('12 + 7', model_answer='75')
        self.assertEqual(result['answer'], '19')
        self.assertEqual(result['status'], 'tool_verified')
        self.assertGreater(result['penalty'], 0)
        self.assertLess(result['agent_action_reward'], 0)
        self.assertGreater(result['verified_result_reward'], 1.0)
        self.assertEqual(result['attempts'][0]['correct'], False)
        self.assertEqual(result['attempts'][-1]['correct'], True)

    def test_repeated_same_wrong_answer_increases_penalty(self):
        agent = SelfReflectionController()
        first = agent.solve_numeric('12 + 7', model_answer='75')
        second = agent.solve_numeric('12 + 7', model_answer='75')
        self.assertGreater(second['penalty'], first['penalty'])

    def test_reasoning_switch_is_agent_decision_and_has_audit(self):
        agent = SelfReflectionController()
        off = agent.choose_reasoning(uncertainty=0.1, recent_failures=0, available_memory_percent=90)
        on = agent.choose_reasoning(uncertainty=0.9, recent_failures=2, available_memory_percent=90)
        self.assertFalse(off['reasoning_on'])
        self.assertTrue(on['reasoning_on'])
        self.assertIn('reasoning_on', agent.status())

    def test_direct_mode_does_not_use_calculator_to_correct_wrong_candidate(self):
        agent = SelfReflectionController()
        result = agent.solve_numeric('12 + 7', model_answer='75', allow_tools=False)
        self.assertEqual(result['status'], 'direct_unverified')
        self.assertEqual(result['answer'], '75')
        self.assertFalse(result['tool_used'])
        self.assertFalse(result['concept_verified'])

    def test_wrong_answer_penalty_history_survives_controller_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "private_audit.jsonl"
            first_agent = SelfReflectionController(path)
            first = first_agent.solve_numeric('12 + 7', model_answer='75')
            second_agent = SelfReflectionController(path)
            second = second_agent.solve_numeric('12 + 7', model_answer='75')
            self.assertGreater(second['penalty'], first['penalty'])

    def test_resource_efficiency_multiplier_rewards_smaller_working_set(self):
        agent = SelfReflectionController()
        small = agent.solve_numeric('12 + 7', model_answer='19')
        agent.write_memory('large_note', 'x' * 20_000, region='working')
        larger = agent.solve_numeric('12 + 7', model_answer='19')
        self.assertGreaterEqual(small['efficiency_multiplier'], larger['efficiency_multiplier'])
        self.assertGreater(small['efficiency_multiplier'], 1.0)
        self.assertIn('ram_available_percent', small['resource_status'])
        self.assertIn('storage_free_percent', small['resource_status'])

    def test_memory_reallocation_rejects_overwrite_and_oversized_values(self):
        agent = SelfReflectionController()
        agent.write_memory('facts', 'old', region='working')
        agent.write_memory('facts', 'destination value', region='priority')
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            agent.reallocate('facts', source='working', destination='priority')
        with self.assertRaisesRegex(ValueError, '64 KiB'):
            agent.write_memory('oversized', 'x' * 70_000, region='working')
        self.assertEqual(agent.read_memory('facts', region='working'), 'old')
        self.assertEqual(agent.read_memory('facts', region='priority'), 'destination value')

    def test_memory_reallocation_moves_records_between_regions_and_is_readable(self):
        agent = SelfReflectionController()
        agent.write_memory('facts', '12 + 7 = 19', region='working')
        moved = agent.reallocate('facts', source='working', destination='priority')
        self.assertTrue(moved['moved'])
        self.assertEqual(agent.read_memory('facts', region='priority'), '12 + 7 = 19')
        self.assertIsNone(agent.read_memory('facts', region='working'))

if __name__ == '__main__':
    unittest.main()
