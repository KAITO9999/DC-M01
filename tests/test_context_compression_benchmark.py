import unittest

from src.context_compression_benchmark import benchmark_context_compression


class ContextCompressionBenchmarkTests(unittest.TestCase):
    def test_archive_codecs_are_lossless_and_not_prompt_candidates(self):
        report = benchmark_context_compression()
        self.assertTrue(report["archive_lossless_all_pass"])
        self.assertTrue(report["archive_codecs_are_not_prompt_candidates"])
        eligible = report["eligible_full_retention_ranking"]
        self.assertIn("exact_paragraph_dedup", eligible)
        self.assertEqual(eligible[0], report["prompt_compression_ranking"][0])
        self.assertTrue(all(
            row["information_retention"] == 1.0
            for row in report["results"]
            if row["name"] in eligible
        ))
        archive = [row for row in report["results"] if row["domain"] == "archive_binary"]
        self.assertTrue(all(row["lossless_roundtrip"] for row in archive))

    def test_custom_small_text_keeps_all_required_facts_when_present(self):
        source = "ALPHA-731 512 MiB execution exclusivity web search"
        report = benchmark_context_compression(source, "ALPHA-731")
        raw = next(row for row in report["results"] if row["name"] == "raw_text")
        self.assertEqual(raw["information_retention"], 1.0)
        self.assertEqual(report["source_bytes"], len(source.encode("utf-8")))


if __name__ == "__main__":
    unittest.main()
