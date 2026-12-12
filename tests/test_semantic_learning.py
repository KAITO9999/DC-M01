import unittest


class SemanticSpanAndVisibilityTests(unittest.TestCase):
    def test_builds_utf8_byte_spans_with_source_family_and_segmenter_lineage(self):
        from src.ai.native.semantic_learning import build_semantic_span_sidecar

        source = "猫が走る。"
        rows = build_semantic_span_sidecar(
            source_text=source,
            spans=[
                {"span_id": "w1", "unit_kind": "word", "start_byte": 0, "end_byte": 3},
                {"span_id": "w2", "unit_kind": "word", "start_byte": 3, "end_byte": 6},
                {"span_id": "s1", "unit_kind": "local_span", "start_byte": 0, "end_byte": 6,
                     "parent_span_id": None},
            ],
            segmenter_id="curated-ja",
            segmenter_version="1",
            language="ja",
            family_id="family-1",
            split="train",
        )
        self.assertEqual(rows["schema_version"], 1)
        self.assertEqual(rows["spans"][0]["text"], "猫")
        self.assertEqual(rows["spans"][1]["text"], "が")
        self.assertEqual(rows["source_sha256"], rows["spans"][0]["source_sha256"])
        self.assertEqual(rows["family_id"], "family-1")

    def test_rejects_utf8_mid_codepoint_and_overlapping_sibling_spans(self):
        from src.ai.native.semantic_learning import build_semantic_span_sidecar

        common = dict(segmenter_id="curated-ja", segmenter_version="1", language="ja",
                      family_id="family-1", split="train")
        with self.assertRaisesRegex(ValueError, "UTF-8 boundary"):
            build_semantic_span_sidecar(
                source_text="猫", spans=[{"span_id": "w1", "unit_kind": "word",
                                         "start_byte": 1, "end_byte": 3}], **common)
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_semantic_span_sidecar(
                source_text="abcdef", spans=[
                    {"span_id": "w1", "unit_kind": "word", "start_byte": 0, "end_byte": 4},
                    {"span_id": "w2", "unit_kind": "word", "start_byte": 3, "end_byte": 6},
                ], **common)

    def test_answer_visibility_is_smoothed_bounded_and_retains_prior_without_evidence(self):
        from src.ai.native.semantic_learning import answer_visible_probability

        previous = 0.37
        retained = answer_visible_probability(
            successes=0, trials=2, previous_probability=previous, min_evidence=5)
        self.assertEqual(retained["probability"], previous)
        self.assertFalse(retained["updated"])
        low_success = answer_visible_probability(successes=0, trials=20, min_evidence=5)
        high_success = answer_visible_probability(successes=20, trials=20, min_evidence=5)
        self.assertGreater(low_success["probability"], high_success["probability"])
        self.assertGreater(low_success["probability"], 0.0)
        self.assertLess(low_success["probability"], 1.0)
        self.assertGreater(high_success["probability"], 0.0)
        self.assertLess(high_success["probability"], 1.0)

    def test_visibility_sampling_is_deterministic_and_validates_evaluator_counts(self):
        from random import Random
        from src.ai.native.semantic_learning import sample_answer_visibility

        kwargs = dict(successes=8, trials=10, min_evidence=5, rng=Random(7))
        first = sample_answer_visibility(**kwargs)
        second = sample_answer_visibility(**{**kwargs, "rng": Random(7)})
        self.assertEqual(first, second)
        with self.assertRaisesRegex(ValueError, "successes"):
            sample_answer_visibility(successes=11, trials=10, min_evidence=5, rng=Random(1))

    def test_rejects_source_family_leakage_between_splits(self):
        from src.ai.native.semantic_learning import validate_semantic_family_splits

        base = {"source_sha256": "a" * 64, "family_id": "same-family", "split": "train"}
        with self.assertRaisesRegex(ValueError, "family leaks"):
            validate_semantic_family_splits([
                base,
                {"source_sha256": "b" * 64, "family_id": "same-family", "split": "test"},
            ])
        with self.assertRaisesRegex(ValueError, "identical source"):
            validate_semantic_family_splits([
                base,
                {"source_sha256": "a" * 64, "family_id": "other-family", "split": "valid"},
            ])

    def test_nested_local_spans_require_parent_lineage_and_cycles_are_rejected(self):
        from src.ai.native.semantic_learning import build_semantic_span_sidecar

        common = dict(segmenter_id="curated", segmenter_version="1", language="en",
                      family_id="nested-1", split="train")
        nested = build_semantic_span_sidecar(
            source_text="abcdef",
            spans=[
                {"span_id": "outer", "unit_kind": "local_span", "start_byte": 0,
                 "end_byte": 6, "parent_span_id": None},
                {"span_id": "inner", "unit_kind": "local_span", "start_byte": 1,
                 "end_byte": 5, "parent_span_id": "outer"},
            ],
            **common,
        )
        self.assertEqual(len(nested["spans"]), 2)
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_semantic_span_sidecar(
                source_text="abcdef",
                spans=[
                    {"span_id": "outer", "unit_kind": "local_span", "start_byte": 0,
                     "end_byte": 6, "parent_span_id": None},
                    {"span_id": "inner", "unit_kind": "local_span", "start_byte": 1,
                     "end_byte": 5, "parent_span_id": None},
                ],
                **common,
            )
        with self.assertRaisesRegex(ValueError, "cycle"):
            build_semantic_span_sidecar(
                source_text="abcdef",
                spans=[
                    {"span_id": "a", "unit_kind": "local_span", "start_byte": 0,
                     "end_byte": 6, "parent_span_id": "b"},
                    {"span_id": "b", "unit_kind": "local_span", "start_byte": 0,
                     "end_byte": 6, "parent_span_id": "a"},
                ],
                **common,
            )


if __name__ == "__main__":
    unittest.main()
