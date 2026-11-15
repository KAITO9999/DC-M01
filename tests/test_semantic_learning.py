import unittest

from src.ai.native.semantic_learning import make_semantic_learning_triplet

PREDICTION = {
    "summary": "The text may discuss CPU efficiency.",
    "claims": ["The CPU may consume substantial power."],
    "relations": ["Power use may be traded against performance."],
    "unknowns": ["The actual conclusion is not yet known."],
    "confidence": 0.55,
    "evidence": [],
}
OBSERVATION = {
    "summary": "The text explains reducing CPU power while preserving performance.",
    "claims": ["Voltage tuning can reduce power consumption."],
    "relations": ["Voltage tuning can preserve performance while reducing power."],
    "unknowns": [],
    "confidence": 1.0,
    "evidence": [{"claim_index": 0, "span": "voltage tuning can reduce power consumption"}],
}


class SemanticLearningTests(unittest.TestCase):
    def test_triplet_keeps_prediction_observation_and_revision_as_separate_tasks(self):
        rows = make_semantic_learning_triplet(
            prefix="This CPU uses a lot of power, but",
            complete_text="This CPU uses a lot of power, but voltage tuning can reduce power consumption.",
            prediction=PREDICTION,
            observation=OBSERVATION,
        )
        self.assertEqual([row["task_family"] for row in rows], [
            "whole_text_prediction", "observed_semantics", "prediction_revision"
        ])
        self.assertEqual([row["epistemic_status"] for row in rows], [
            "predicted", "observed", "revision_target"
        ])
        self.assertIn("This CPU uses a lot of power, but", rows[0]["prompt"])
        self.assertNotIn("voltage tuning", rows[0]["prompt"])
        self.assertIn("EARLIER PREDICTION", rows[2]["prompt"])
        self.assertIn("observed", rows[2]["completion"])

    def test_prediction_cannot_carry_observation_evidence(self):
        prediction = dict(PREDICTION)
        prediction["evidence"] = [{"claim_index": 0, "span": "power"}]
        with self.assertRaisesRegex(ValueError, "prediction evidence must be empty"):
            make_semantic_learning_triplet(
                prefix="A partial",
                complete_text="A partial statement ends here.",
                prediction=prediction,
                observation={
                    **OBSERVATION,
                    "evidence": [{"claim_index": 0, "span": "statement"}],
                },
            )

    def test_observed_claim_requires_verifiable_source_span(self):
        observation = dict(OBSERVATION)
        observation["evidence"] = [{"claim_index": 0, "span": "not in source"}]
        with self.assertRaisesRegex(ValueError, "not present in the source"):
            make_semantic_learning_triplet(
                prefix="A partial",
                complete_text="A partial statement ends here.",
                prediction=PREDICTION,
                observation=observation,
            )

    def test_prefix_must_be_a_strict_prefix_of_complete_text(self):
        with self.assertRaisesRegex(ValueError, "strict prefix"):
            make_semantic_learning_triplet(
                prefix="entire text",
                complete_text="entire text",
                prediction=PREDICTION,
                observation={
                    **OBSERVATION,
                    "evidence": [{"claim_index": 0, "span": "entire text"}],
                },
            )


if __name__ == "__main__":
    unittest.main()
