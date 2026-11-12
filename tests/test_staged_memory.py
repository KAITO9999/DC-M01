import unittest

from src.adaptive_core import AdaptiveMemory


class StagedMemoryTests(unittest.TestCase):
    def test_initial_stage_discards_only_explicit_unaccessed_transient_records(self):
        memory = AdaptiveMemory(capacity=8)
        memory.write('throwaway', 'x', importance=0.0, reward=0.0, work_units=0,
                     timestamp=1.0, retention_class='transient')
        memory.write('normal', 'keep', importance=0.0, reward=0.0, timestamp=1.0)
        memory.write('core', 'never-drop', importance=0.0, reward=0.0,
                     timestamp=1.0, retention_class='core')
        result = memory.consolidate(stage='initial', now=2.0)
        self.assertEqual(result['discarded'], 1)
        self.assertIsNone(memory.read('throwaway'))
        self.assertEqual(memory.read('normal'), 'keep')
        self.assertEqual(memory.read('core'), 'never-drop')

    def test_middle_stage_archives_low_value_only_when_compression_saves_bytes(self):
        memory = AdaptiveMemory(capacity=8)
        memory.write('compressible', 'repeat-' * 200, importance=0.0, reward=0.0,
                     work_units=1, timestamp=1.0)
        result = memory.consolidate(stage='middle', now=10.0, min_savings_bytes=32)
        self.assertEqual(result['archived'], 1)
        self.assertIsNone(memory.read('compressible'))
        self.assertTrue(memory.restore('compressible'))

    def test_late_stage_has_a_more_aggressive_utility_cutoff_than_middle(self):
        middle = AdaptiveMemory(capacity=8)
        late = AdaptiveMemory(capacity=8)
        for memory in (middle, late):
            memory.write("record", "repeat-" * 200, importance=0.8, reward=0.0,
                         work_units=0, timestamp=1.0)
        middle_result = middle.consolidate(stage="middle", now=2.0, min_savings_bytes=16)
        late_result = late.consolidate(stage="late", now=2.0, min_savings_bytes=16)
        self.assertEqual(middle_result["archived"], 0)
        self.assertEqual(late_result["archived"], 1)
        self.assertIsNotNone(middle.read("record"))
        self.assertIsNone(late.read("record"))

    def test_core_record_is_not_archived_in_late_stage(self):
        memory = AdaptiveMemory(capacity=8)
        memory.write('core', 'repeat-' * 200, importance=0.0, reward=0.0,
                     timestamp=1.0, retention_class='core')
        result = memory.consolidate(stage='late', now=100000.0)
        self.assertEqual(result['archived'], 0)
        self.assertIsNotNone(memory.read('core'))

if __name__ == '__main__':
    unittest.main()
