import tempfile
import unittest
from pathlib import Path

from src.ai.external.provider import ExternalProviderSession
from src.ai.native.lightweight_web_search import LightweightWebSearch, WebAccessFrozen
from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    HardFrozenFeatureError,
)

HTML = b'''<!doctype html><html><body>
<div class="result"><a class="result__a" href="https://example.org/one">First result</a>
<a class="result__snippet">A useful snippet with a fact.</a></div>
<div class="result"><a class="result__a" href="https://example.net/two">Second result</a>
<a class="result__snippet">Another result snippet.</a></div>
</body></html>'''
LITE_HTML = b'''<table><tr><td><a class='result-link' href='https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpage&amp;rut=abc'>Lite result</a></td></tr>
<tr><td class='result-snippet'>Lite snippet with <b>important</b> text.</td></tr></table>'''


class _Runner:
    def close(self):
        return None


class _Runtime:
    turn_count = 0

    def close(self):
        return None


class LightweightWebSearchTests(unittest.TestCase):
    def test_search_returns_bounded_results_and_coarse_preview_separately(self):
        search = LightweightWebSearch()
        result = search.parse_response("DC-M01 memory architecture", HTML, "text/html",
                                        wifi_capacity_bytes_per_second=100_000,
                                        elapsed_seconds=0.5, max_results=2)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["results"][0]["title"], "First result")
        self.assertEqual(result["preview"][0]["title"], "First result")
        self.assertIn("source", result["preview"][0])
        self.assertEqual(result["resource"]["bandwidth_limit_bytes_per_second"], 20_000)
        self.assertFalse(result["network_access_performed"])

    def test_lite_result_link_and_snippet_markup_are_parsed(self):
        result = LightweightWebSearch().parse_response(
            "query", LITE_HTML, "text/html", wifi_capacity_bytes_per_second=10_000,
            elapsed_seconds=0.1, max_results=1)
        self.assertEqual(result["results"][0]["url"], "https://example.org/page")
        self.assertEqual(result["results"][0]["snippet"], "Lite snippet with important text.")

    def test_bing_search_results_are_parsed_and_tracking_url_is_unwrapped_without_fetch(self):
        import base64
        destination = "https://developer.android.com/ndk/guides/neuralnetworks"
        token = "a1" + base64.urlsafe_b64encode(destination.encode()).decode().rstrip("=")
        fixture = (f"<ol><li class='b_algo'><h2><a href='https://www.bing.com/ck/a?u={token}'>"
                   "<strong>Android NPU API</strong> documentation</a></h2>"
                   "<div class='b_caption'><p class='b_lineclamp2'>NNAPI is deprecated.</p></div>"
                   "</li></ol>").encode()
        result = LightweightWebSearch().parse_response(
            "Termux NPU", fixture, "text/html", wifi_capacity_bytes_per_second=100_000,
            elapsed_seconds=0.1, max_results=1)
        self.assertEqual(result["results"][0]["url"], destination)
        self.assertEqual(result["results"][0]["title"], "Android NPU API documentation")
        self.assertEqual(result["results"][0]["snippet"], "NNAPI is deprecated.")
        self.assertFalse(result["network_access_performed"])

    def test_parser_rejects_non_web_schemes_and_fake_duckduckgo_hosts(self):
        html = b"""<a class='result__a' href='javascript:alert(1)'>script</a>
        <a class='result__a' href='https://notduckduckgo.com/l/?uddg=https%3A%2F%2Fevil.test'>fake</a>
        <a class='result__a' href='https://good.example/path'>valid</a>"""
        result = LightweightWebSearch().parse_response(
            "query", html, "text/html", wifi_capacity_bytes_per_second=1000,
            elapsed_seconds=0.1, max_results=3)
        self.assertEqual([row["title"] for row in result["results"]], ["fake", "valid"])
        self.assertEqual(result["results"][0]["url"],
                         "https://notduckduckgo.com/l/?uddg=https%3A%2F%2Fevil.test")
        self.assertEqual(result["results"][1]["url"], "https://good.example/path")

    def test_default_outbound_http_is_frozen(self):
        with tempfile.TemporaryDirectory() as root:
            freeze = FeatureFreezeController(Path(root) / "freeze.json")
            search = LightweightWebSearch(freeze_policy=freeze)
            with self.assertRaises(WebAccessFrozen):
                search.search("query", wifi_capacity_bytes_per_second=1000)

    def test_search_rejects_blank_query_and_invalid_result_bound(self):
        search = LightweightWebSearch()
        with self.assertRaises(ValueError):
            search.search("  ", wifi_capacity_bytes_per_second=1000)
        with self.assertRaises(ValueError):
            search.search("query", wifi_capacity_bytes_per_second=1000, max_results=20)

    def test_non_html_and_oversized_response_are_rejected(self):
        search = LightweightWebSearch()
        with self.assertRaises(RuntimeError):
            search.parse_response("query", b"{}", "application/json",
                                  wifi_capacity_bytes_per_second=1000, elapsed_seconds=0.1)
        with self.assertRaises(RuntimeError):
            search.parse_response("query", b"x" * (search.MAX_RESPONSE_BYTES + 1), "text/html",
                                  wifi_capacity_bytes_per_second=1000, elapsed_seconds=0.1)

    def test_provider_web_search_uses_its_injected_feature_freeze_policy(self):
        class DenyHTTPPolicy:
            def __init__(self):
                self.checked = []

            def require_enabled(self, feature):
                self.checked.append(feature)
                from src.foundations.runtime.feature_freeze import FeatureFrozenError
                raise FeatureFrozenError("injected HTTP freeze")

        policy = DenyHTTPPolicy()
        session = ExternalProviderSession(_Runner(), _Runtime(), "qwen35-memory", freeze_policy=policy)
        with self.assertRaisesRegex(WebAccessFrozen, "injected HTTP freeze"):
            session.handle({"action": "web_search", "query": "test", "wifi_capacity_bytes_per_second": 1000})
        self.assertEqual(policy.checked, ["web.search.readonly"])

    def test_external_provider_freezes_search_but_keeps_reward_diagnostics(self):
        with tempfile.TemporaryDirectory() as root:
            freeze = FeatureFreezeController(Path(root) / "freeze.json")
            session = ExternalProviderSession(_Runner(), _Runtime(), "qwen35-memory", freeze_policy=freeze)
            with self.assertRaises(WebAccessFrozen):
                session.handle({"action": "web_search", "query": "test"})
        reward = session.handle({"action": "web_search_score", "usefulness": 0.9,
                                 "work_product_units": 10, "elapsed_seconds": 2,
                                 "downloaded_bytes": 1000,
                                 "wifi_capacity_bytes_per_second": 100_000})
        self.assertGreater(reward["reward"], 0)


    def test_search_rejects_comments_and_non_search_surface(self):
        with self.assertRaises(PermissionError):
            LightweightWebSearch.validate_search_surface(operation="comment", input_surface="youtube_comment")
        with self.assertRaises(PermissionError):
            LightweightWebSearch.validate_search_surface(operation="search", input_surface="youtube_comment")
        with self.assertRaises(PermissionError):
            LightweightWebSearch.validate_search_surface(operation="reply", input_surface="comment_box")

    def test_readonly_search_uses_only_query_and_fixed_host_no_redirect_or_destination_fetch(self):
        with tempfile.TemporaryDirectory() as root:
            freeze = FeatureFreezeController(Path(root) / "freeze.json")
            freeze.set_frozen("web.search.readonly", False, reason="test only")
            calls = []
            def transport(query, limit):
                calls.append((query, limit))
                return {"body": HTML, "content_type": "text/html", "elapsed_seconds": 0.5,
                        "host": "html.duckduckgo.com", "method": "GET", "redirects_followed": 0,
                        "response_bytes": len(HTML), "address_family": "ipv4"}
            search = LightweightWebSearch(freeze_policy=freeze, transport=transport)
            result = search.search("DC-M01 checklist", wifi_capacity_bytes_per_second=100_000,
                                   max_results=2)
            self.assertEqual(calls[0][0], "DC-M01 checklist")
            self.assertGreater(calls[0][1], 0)
            self.assertEqual(result["network_access_performed"], True)
            self.assertEqual(result["automatic_destination_fetch"], False)
            self.assertEqual(result["transport"]["host"], "html.duckduckgo.com")
            self.assertEqual(result["transport"]["method"], "GET")
            self.assertEqual(result["transport"]["redirects_followed"], 0)
            self.assertEqual(len(result["results"]), 2)

    def test_generic_http_remains_hard_frozen_even_when_readonly_search_is_enabled(self):
        with tempfile.TemporaryDirectory() as root:
            freeze = FeatureFreezeController(Path(root) / "freeze.json")
            freeze.set_frozen("web.search.readonly", False, reason="test only")
            with self.assertRaises(HardFrozenFeatureError):
                freeze.set_frozen("web.http", False, reason="must remain hard frozen")
            with self.assertRaises(PermissionError):
                LightweightWebSearch.validate_search_surface(operation="submit", input_surface="youtube_comment")

    def test_provider_rejects_url_or_comment_action_fields_even_with_search_enabled(self):
        with tempfile.TemporaryDirectory() as root:
            freeze = FeatureFreezeController(Path(root) / "freeze.json")
            freeze.set_frozen("web.search.readonly", False, reason="test only")
            session = ExternalProviderSession(_Runner(), _Runtime(), "qwen35-memory", freeze_policy=freeze)
            with self.assertRaisesRegex(PermissionError, "non-query fields"):
                session.handle({"action": "web_search", "query": "safe", "url": "https://evil.test"})
            with self.assertRaisesRegex(PermissionError, "non-query fields"):
                session.handle({"action": "web_search", "query": "safe", "comment": "spam"})
            with self.assertRaisesRegex(PermissionError, "non-query fields"):
                session.handle({"action": "web_search", "query": "safe",
                                "wifi_capacity_bytes_per_second": 100_000})

    def test_fresh_policy_freezes_search_and_generic_http_remains_hard(self):
        with tempfile.TemporaryDirectory() as root:
            freeze = FeatureFreezeController(Path(root) / "freeze.json")
            self.assertTrue(freeze.is_frozen("web.search.readonly"))
            self.assertTrue(freeze.is_frozen("web.http"))


if __name__ == "__main__":
    unittest.main()
