import unittest

from src.memory_codec_benchmark import (
    IQ4_NL_INSPIRED_FORMAT,
    run_memory_codec_benchmark,
)


class MemoryCodecBenchmarkTests(unittest.TestCase):
    def test_benchmark_measures_more_than_element_retention(self):
        report = run_memory_codec_benchmark(seed=17, records=32, dimensions=64, top_k=5)
        self.assertIn("tq4_proxy", report["formats"])
        self.assertIn("iq4_nl_inspired", report["formats"])
        self.assertIn("iq4_vectors_fp32_importance", report["formats"])
        hybrid = report["formats"]["iq4_vectors_fp32_importance"]
        self.assertEqual(hybrid["importance_spearman"], 1.0)
        self.assertEqual(hybrid["top_importance_recall"], 1.0)
        self.assertEqual(hybrid["retrieval_top_k_recall"], report["formats"]["iq4_nl_inspired"]["retrieval_top_k_recall"])
        self.assertLess(hybrid["serialized_bytes"], report["formats"]["tq4_proxy"]["serialized_bytes"])
        self.assertIn("transform_load_ms", hybrid)
        for result in report["formats"].values():
            for key in (
                "relative_l2_error", "cosine_similarity_mean",
                "importance_spearman", "retrieval_top_k_recall",
                "serialized_bytes", "serialized_bits_per_value",
                "sign_retention", "top_importance_recall",
            ):
                self.assertIn(key, result)

    def test_codec_candidate_is_explicitly_not_claimed_as_gguf_compatible(self):
        report = run_memory_codec_benchmark(seed=3, records=12, dimensions=32, top_k=3)
        candidate = report["formats"]["iq4_nl_inspired"]
        self.assertEqual(candidate["format_id"], IQ4_NL_INSPIRED_FORMAT)
        self.assertFalse(candidate["gguf_compatible"])

    def test_memory_codec_benchmark_is_reproducible(self):
        a = run_memory_codec_benchmark(seed=7, records=16, dimensions=32, top_k=4)
        b = run_memory_codec_benchmark(seed=7, records=16, dimensions=32, top_k=4)
        self.assertEqual(a["formats"]["tq4_proxy"]["retrieval_top_k_recall"],
                         b["formats"]["tq4_proxy"]["retrieval_top_k_recall"])


if __name__ == "__main__":
    unittest.main()
