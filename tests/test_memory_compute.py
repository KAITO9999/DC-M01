import unittest

from src.memory_compute import MemoryComputeSpace, MemoryProgramError, MemoryRegionSpec


def make_space(max_instructions=32):
    s = MemoryComputeSpace([
        MemoryRegionSpec("input", "trusted input", 8, frozenset({"value", "reference"}), False),
        MemoryRegionSpec("work", "mutable working layout", 16),
        MemoryRegionSpec("output", "result area", 8),
    ], max_instructions=max_instructions, max_cells_total=32)
    s.seed_cell("number", "input", (0, 0, 0), 73)
    s.seed_cell("result", "output", (0, 0, 0), None)
    s.seed_cell("neighbor", "work", (1, 0, 0), "right")
    return s


class MemoryComputeTests(unittest.TestCase):
    def test_copy_and_emit(self):
        s = make_space()
        result = s.execute([{"op": "copy", "source": "number", "target": "result"},
                            {"op": "read", "cell_id": "result", "as": "answer"},
                            {"op": "emit", "register": "answer"}])
        self.assertEqual(result["outputs"], [73])
        self.assertEqual(s.snapshot()["cells"]["result"]["value"], 73)

    def test_layout_adjacency(self):
        s = make_space()
        s.seed_cell("left", "work", (0, 0, 0), "L")
        result = s.execute([{"op": "neighbor", "cell_id": "left", "offset": [1, 0, 0], "as": "near"},
                            {"op": "read_ref", "ref": "near", "as": "value"}, {"op": "emit", "register": "value"}])
        self.assertEqual(result["outputs"], ["right"])

    def test_semantic_link_and_follow(self):
        s = make_space()
        result = s.execute([{"op": "link", "source": "number", "relation": "output", "target": "result"},
                            {"op": "follow", "cell_id": "number", "relation": "output", "as": "target"},
                            {"op": "read_ref", "ref": "target", "as": "value"}, {"op": "emit", "register": "value"}])
        self.assertEqual(result["outputs"], [None])
        self.assertEqual(s.snapshot()["links"][0]["target"], "result")

    def test_host_can_seed_a_whitelisted_relation(self):
        s = make_space()
        s.seed_link("number", "output", "result")
        result = s.execute([{"op": "follow", "cell_id": "number", "relation": "output", "as": "ref"},
                            {"op": "read_ref", "ref": "ref", "as": "v"}, {"op": "emit", "register": "v"}])
        self.assertEqual(result["outputs"], [None])

    def test_calculate_batch_uses_native_in_place_buffers_when_available(self):
        from src.rust_cpu_executor import RustCPUExecutor

        s = make_space()
        s.seed_cell("left_a", "input", (1, 0, 0), 2.0)
        s.seed_cell("left_b", "input", (2, 0, 0), 3.0)
        s.seed_cell("right_a", "input", (3, 0, 0), 4.0)
        s.seed_cell("right_b", "input", (4, 0, 0), 5.0)
        s.seed_cell("out_a", "output", (1, 0, 0), None)
        s.seed_cell("out_b", "output", (2, 0, 0), None)
        result = s.execute([{
            "op": "calculate_batch",
            "operator": "mul",
            "left": ["left_a", "left_b"],
            "right": ["right_a", "right_b"],
            "target": ["out_a", "out_b"],
        }])
        self.assertEqual(s.snapshot()["cells"]["out_a"]["value"], 8.0)
        self.assertEqual(s.snapshot()["cells"]["out_b"]["value"], 15.0)
        trace = result["trace"][0]
        expected_mode = (
            "rust_in_place" if RustCPUExecutor().implementation == "rust_native"
            else "python_in_place"
        )
        self.assertEqual(trace["buffer_mode"], expected_mode)
        self.assertEqual(trace["typed_buffer_conversion_bytes"], 32)
        self.assertEqual(trace["typed_buffer_output_bytes"], 16)
        self.assertEqual(trace["ffi_buffer_copy"], "none" if expected_mode == "rust_in_place" else "not_applicable")

    def test_compare(self):
        s = make_space()
        result = s.execute([{"op": "read", "cell_id": "number", "as": "a"},
                            {"op": "read", "cell_id": "number", "as": "b"},
                            {"op": "compare", "left": "a", "right": "b", "as": "same"},
                            {"op": "emit", "register": "same"}])
        self.assertEqual(result["outputs"], [True])

    def test_topk_selects_highest_scores_with_stable_ties_and_threshold(self):
        s = make_space()
        s.seed_cell("score_a", "work", (2, 0, 0), 0.8)
        s.seed_cell("score_b", "work", (3, 0, 0), 0.8)
        s.seed_cell("score_c", "work", (4, 0, 0), 0.2)
        result = s.execute([
            {"op": "topk", "cell_ids": ["score_a", "score_b", "score_c"],
             "limit": 2, "min_value": 0.3, "as": "selected"},
            {"op": "emit", "register": "selected"},
        ])
        self.assertEqual(result["outputs"], [["score_a", "score_b"]])
        self.assertEqual(result["trace"][0]["owner"], "memory_interpreter")

    def test_concat_composes_memory_cells_and_commits_output(self):
        s = make_space()
        s.seed_cell("first", "input", (1, 0, 0), "selected")
        s.seed_cell("second", "input", (2, 0, 0), "context")
        s.seed_cell("joined", "output", (1, 0, 0), None)
        result = s.execute([
            {"op": "concat", "cell_ids": ["first", "second"], "separator": " ",
             "target": "joined"},
            {"op": "read", "cell_id": "joined", "as": "prompt"},
            {"op": "emit", "register": "prompt"},
        ])
        self.assertEqual(result["outputs"], ["selected context"])
        self.assertEqual(s.snapshot()["cells"]["joined"]["value"], "selected context")

    def test_concat_enforces_string_limit_and_rolls_back(self):
        s = make_space()
        s.seed_cell("long", "input", (1, 0, 0), "x" * (16 * 1024))
        before = s.snapshot()
        with self.assertRaisesRegex(MemoryProgramError, "16 KiB"):
            s.execute([{"op": "concat", "cell_ids": ["long", "long"],
                       "separator": " ", "target": "result"}])
        self.assertEqual(s.snapshot(), before)

    def test_topk_rejects_duplicate_ids_and_invalid_limit(self):
        s = make_space()
        with self.assertRaisesRegex(MemoryProgramError, "unique"):
            s.execute([{"op": "topk", "cell_ids": ["number", "number"],
                        "limit": 1, "min_value": 0.0, "as": "selected"}])
        with self.assertRaisesRegex(MemoryProgramError, "limit"):
            s.execute([{"op": "topk", "cell_ids": ["number"],
                        "limit": 2, "min_value": 0.0, "as": "selected"}])

    def test_unknown_operation_rejected(self):
        s = make_space(); before = s.snapshot()
        with self.assertRaisesRegex(MemoryProgramError, "not whitelisted"):
            s.execute([{"op": "python", "code": "anything"}])
        self.assertEqual(s.snapshot(), before)

    def test_invalid_program_rolls_back(self):
        s = make_space(); before = s.snapshot()
        with self.assertRaises(MemoryProgramError):
            s.execute([{"op": "write", "cell_id": "result", "value": 99},
                       {"op": "link", "source": "number", "relation": "arbitrary", "target": "result"}])
        self.assertEqual(s.snapshot(), before)

    def test_read_only_input(self):
        s = make_space()
        with self.assertRaisesRegex(MemoryProgramError, "read-only"):
            s.execute([{"op": "write", "cell_id": "number", "value": 99}])
        self.assertEqual(s.snapshot()["cells"]["number"]["value"], 73)

    def test_refusal_discards_mutations(self):
        s = make_space(); before = s.snapshot()
        result = s.execute([{"op": "write", "cell_id": "result", "value": 99},
                            {"op": "refuse", "reason": "outside demonstrated capability"}])
        self.assertEqual(result["status"], "refused")
        self.assertFalse(result["committed"])
        self.assertEqual(s.snapshot(), before)

    def test_allocate_rejects_bad_kind_and_occupied_position(self):
        s = make_space()
        with self.assertRaisesRegex(MemoryProgramError, "kind"):
            s.execute([{"op": "allocate", "cell_id": "bad", "region": "work", "position": [2, 0, 0], "kind": "not-a-kind", "value": "x"}])
        with self.assertRaisesRegex(MemoryProgramError, "occupied"):
            s.execute([{"op": "allocate", "cell_id": "duplicate", "region": "work", "position": [1, 0, 0], "kind": "value", "value": "x"}])

    def test_instruction_budget_and_bad_neighbor(self):
        s = make_space(max_instructions=1)
        with self.assertRaisesRegex(MemoryProgramError, "budget"):
            s.execute([{"op": "read", "cell_id": "number", "as": "a"}, {"op": "emit", "register": "a"}])
        with self.assertRaisesRegex(MemoryProgramError, "orthogonal"):
            s.execute([{"op": "neighbor", "cell_id": "neighbor", "offset": [1, 1, 0], "as": "x"}])

    def test_unresolved_reference_cannot_be_emitted(self):
        s = make_space()
        with self.assertRaisesRegex(MemoryProgramError, "unresolved"):
            s.execute([{"op": "link", "source": "number", "relation": "output", "target": "result"},
                       {"op": "follow", "cell_id": "number", "relation": "output", "as": "ref"},
                       {"op": "emit", "register": "ref"}])


    def test_path_search_reads_by_spatial_order_and_respects_budget(self):
        import json
        s = MemoryComputeSpace([
            MemoryRegionSpec("facts", "ordered facts", 8, frozenset({"state"}), False),
        ], max_instructions=8, max_cells_total=8)
        facts = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "B", "relation": "parent_of", "object": "C"},
            {"subject": "C", "relation": "parent_of", "object": "D"},
            {"subject": "X", "relation": "parent_of", "object": "Y"},
        ]
        for index, fact in enumerate(facts):
            s.seed_cell(f"fact_{index}", "facts", (index, 0, 0),
                        json.dumps(fact, separators=(",", ":")), kind="state")
        result = s.execute([
            {"op": "path_search", "region": "facts", "read_limit": 3,
             "subject": "A", "relation": "parent_of", "target": "D", "as": "candidate"},
            {"op": "emit", "register": "candidate"},
        ])
        report = result["outputs"][0]
        self.assertTrue(report["found"])
        self.assertEqual(report["path_ids"], ["fact_0", "fact_1", "fact_2"])
        self.assertEqual(report["scanned_cell_ids"], ["fact_0", "fact_1", "fact_2"])
        self.assertFalse(report["scan_complete"])
        self.assertEqual(result["trace"][0]["owner"], "memory_interpreter")

    def test_verify_path_checks_continuity_and_relation_in_memory(self):
        import json
        s = MemoryComputeSpace([
            MemoryRegionSpec("facts", "proof facts", 3, frozenset({"state"}), False),
        ], max_instructions=4, max_cells_total=3)
        rows = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "C", "relation": "parent_of", "object": "D"},
            {"subject": "B", "relation": "parent_of", "object": "C"},
        ]
        for index, row in enumerate(rows):
            s.seed_cell(f"fact_{index}", "facts", (index, 0, 0),
                        json.dumps(row, separators=(",", ":")), kind="state")
        result = s.execute([
            {"op": "verify_path", "region": "facts", "path_ids": ["fact_0", "fact_2", "fact_1"],
             "subject": "A", "relation": "parent_of", "target": "D", "as": "valid"},
            {"op": "emit", "register": "valid"},
        ])
        self.assertTrue(result["outputs"][0]["valid"])
        invalid = s.execute([
            {"op": "verify_path", "region": "facts", "path_ids": ["fact_0", "fact_1"],
             "subject": "A", "relation": "parent_of", "target": "D", "as": "valid"},
            {"op": "emit", "register": "valid"},
        ])
        self.assertFalse(invalid["outputs"][0]["valid"])

    def test_path_search_rejects_invalid_stored_fact_shape(self):
        s = MemoryComputeSpace([
            MemoryRegionSpec("facts", "ordered facts", 1, frozenset({"state"}), False),
        ], max_instructions=2, max_cells_total=1)
        s.seed_cell("fact_0", "facts", (0, 0, 0), "not-json", kind="state")
        with self.assertRaisesRegex(MemoryProgramError, "JSON triple"):
            s.execute([{"op": "path_search", "region": "facts", "read_limit": 1,
                        "subject": "A", "relation": "parent_of", "target": "B", "as": "candidate"}])


    def test_repack_region_moves_existing_cells_atomically(self):
        s = MemoryComputeSpace([
            MemoryRegionSpec("facts", "mutable ordered facts", 3, frozenset({"state"}), True),
        ], max_instructions=2, max_cells_total=3)
        for index, value in enumerate(("A", "B", "C")):
            s.seed_cell(f"fact_{index}", "facts", (index, 0, 0), value, kind="state")
        result = s.execute([
            {"op": "repack_region", "region": "facts", "placements": [
                {"cell_id": "fact_2", "position": [0, 0, 0]},
                {"cell_id": "fact_0", "position": [1, 0, 0]},
                {"cell_id": "fact_1", "position": [2, 0, 0]},
            ], "as": "layout"},
            {"op": "emit", "register": "layout"},
        ])
        self.assertEqual(result["outputs"][0]["moved_count"], 3)
        snapshot = s.snapshot()["cells"]
        self.assertEqual(snapshot["fact_2"]["position"], [0, 0, 0])
        self.assertEqual(snapshot["fact_0"]["position"], [1, 0, 0])
        self.assertEqual(result["trace"][0]["owner"], "memory_interpreter")

    def test_repack_region_rejects_incomplete_and_duplicate_placements_without_mutation(self):
        s = MemoryComputeSpace([
            MemoryRegionSpec("facts", "mutable ordered facts", 2, frozenset({"state"}), True),
        ], max_instructions=2, max_cells_total=2)
        s.seed_cell("fact_0", "facts", (0, 0, 0), "A", kind="state")
        s.seed_cell("fact_1", "facts", (1, 0, 0), "B", kind="state")
        before = s.snapshot()
        with self.assertRaisesRegex(MemoryProgramError, "cover every"):
            s.execute([{"op": "repack_region", "region": "facts", "placements": [
                {"cell_id": "fact_0", "position": [1, 0, 0]},
            ], "as": "layout"}])
        with self.assertRaisesRegex(MemoryProgramError, "unique"):
            s.execute([{"op": "repack_region", "region": "facts", "placements": [
                {"cell_id": "fact_0", "position": [0, 0, 0]},
                {"cell_id": "fact_1", "position": [0, 0, 0]},
            ], "as": "layout"}])
        self.assertEqual(s.snapshot(), before)

    def test_repack_region_requires_writable_region(self):
        s = MemoryComputeSpace([
            MemoryRegionSpec("facts", "protected facts", 1, frozenset({"state"}), False),
        ], max_instructions=1, max_cells_total=1)
        s.seed_cell("fact_0", "facts", (0, 0, 0), "A", kind="state")
        with self.assertRaisesRegex(MemoryProgramError, "read-only"):
            s.execute([{"op": "repack_region", "region": "facts", "placements": [
                {"cell_id": "fact_0", "position": [0, 0, 0]},
            ], "as": "layout"}])

if __name__ == "__main__":
    unittest.main()
