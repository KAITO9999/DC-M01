"""Result parser and explicit test-transport seam; outbound HTTP is frozen.

The standard DC-M01 runtime cannot contact external web hosts through this module.
Injected transports are opt-in for isolated tests only and are never created by the
provider or dashboard defaults.
"""
from __future__ import annotations

import html
import urllib.parse
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any, ClassVar

from src.ai.native.web_search_policy import WebSearchPolicy
from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
)


class WebAccessFrozen(PermissionError):
    """Outbound HTTP search is intentionally disabled in this runtime."""


class _ResultsParser(HTMLParser):
    _VOID_TAGS: ClassVar[set[str]] = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._active: str | None = None
        self._active_tag: str | None = None
        self._href = ""
        self._parts: list[str] = []
        self._stack: list[str] = []
        self._candidate_href = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        attrs_map = dict(attrs)
        classes = set((attrs_map.get("class") or "").split())
        is_title_link = (
            tag == "a"
            and ("result__a" in classes or "result-link" in classes or
                 (bool(self._stack) and self._stack[-1] == "h2"))
        )
        is_snippet = (
            (tag == "p" and ("b_lineclamp2" in classes or "b_lineclamp3" in classes or "b_caption" in classes))
            or "result__snippet" in classes or "result-snippet" in classes
        )
        if tag == "a" and attrs_map.get("href"):
            self._candidate_href = attrs_map.get("href", "")
        if tag == "h2" and self._candidate_href and self._active != "title":
            self._active = "title"
            self._active_tag = "h2"
            self._href = self._candidate_href
            self._parts = []
        elif is_title_link:
            self._active = "title"
            self._active_tag = tag
            self._href = attrs_map.get("href", "")
            self._parts = []
        elif is_snippet and self._active != "title":
            self._active = "snippet"
            self._active_tag = tag
            self._href = ""
            self._parts = []
        if tag not in self._VOID_TAGS:
            self._stack.append(tag)

    def handle_data(self, data: str) -> None:
        if self._active:
            value = data.strip()
            if value:
                self._parts.append(value)

    @staticmethod
    def _unwrap_search_redirect(href: str) -> str:
        parsed = urllib.parse.urlsplit(href if not href.startswith("//") else "https:" + href)
        host = (parsed.hostname or "").lower().rstrip(".")
        if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
            destination = urllib.parse.parse_qs(parsed.query).get("uddg", [])
            if destination:
                href = destination[0]
        elif host == "bing.com" or host.endswith(".bing.com"):
            encoded = urllib.parse.parse_qs(parsed.query).get("u", [])
            if encoded and encoded[0].startswith("a1"):
                import base64
                token = encoded[0][2:]
                token += "=" * ((4 - len(token) % 4) % 4)
                try:
                    decoded = base64.urlsafe_b64decode(token.encode("ascii")).decode("utf-8", "strict")
                except (ValueError, UnicodeError):
                    decoded = ""
                if decoded.startswith(("http://", "https://")):
                    href = decoded
        return href

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._active and tag == self._active_tag:
            text = " ".join(self._parts).strip()
            if self._active == "title" and text and self._href:
                href = self._unwrap_search_redirect(self._href.strip())
                destination = urllib.parse.urlsplit(href)
                if (destination.scheme.lower() in {"http", "https"}
                        and destination.hostname
                        and destination.username is None
                        and destination.password is None):
                    self.results.append({"title": text, "url": href, "snippet": ""})
            elif self._active == "snippet" and text:
                for row in reversed(self.results):
                    if not row["snippet"]:
                        row["snippet"] = text
                        break
            self._active = None
            self._active_tag = None
            self._href = ""
            self._parts = []
        if tag == "a":
            self._candidate_href = ""
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index] == tag:
                del self._stack[index:]
                break


class LightweightWebSearch:
    MAX_RESPONSE_BYTES = 512 * 1024
    MAX_RESULTS = 8

    def __init__(
        self,
        *,
        policy: WebSearchPolicy | None = None,
        freeze_policy: FeatureFreezeController | None = None,
        transport: Callable[[str, float], dict[str, Any]] | None = None,
    ) -> None:
        self.policy = policy or WebSearchPolicy()
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        self._transport = transport

    @staticmethod
    def _source_label(url: str) -> str:
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "unknown source").lower()
        return host.removeprefix("www.")[:100]

    def parse_response(
        self,
        query: str,
        body: bytes,
        content_type: str,
        *,
        wifi_capacity_bytes_per_second: float,
        elapsed_seconds: float,
        max_results: int = 5,
    ) -> dict[str, Any]:
        """Parse an already-local HTML fixture/response; this method performs no I/O."""
        if not isinstance(query, str) or not query.strip() or len(query) > 1000:
            raise ValueError("query must be a non-empty string of at most 1000 characters")
        if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= self.MAX_RESULTS:
            raise ValueError(f"max_results must be an integer in [1, {self.MAX_RESULTS}]")
        bandwidth_limit = self.policy.bandwidth_limit_bytes_per_second(wifi_capacity_bytes_per_second)
        if isinstance(elapsed_seconds, bool) or not isinstance(elapsed_seconds, (int, float)) or elapsed_seconds <= 0:
            raise ValueError("elapsed_seconds must be a positive measured duration")
        if not isinstance(body, bytes) or len(body) > self.MAX_RESPONSE_BYTES:
            raise RuntimeError("web search response exceeds configured byte limit or is not bytes")
        if content_type not in {"text/html", "application/xhtml+xml"}:
            raise RuntimeError(f"unsupported web search content type: {content_type}")
        parser = _ResultsParser()
        parser.feed(body.decode("utf-8", "replace"))
        rows = parser.results[:max_results]
        if not rows:
            raise RuntimeError("web search returned no parseable results")
        for row in rows:
            row["title"] = html.unescape(row["title"])
            row["snippet"] = html.unescape(row["snippet"])
        throughput = len(body) / float(elapsed_seconds)
        return {
            "query": query.strip(),
            "preview": [
                {"title": row["title"][:120], "source": self._source_label(row["url"]),
                 "snippet": row["snippet"][:180]}
                for row in rows
            ],
            "results": rows,
            "resource": {
                "bandwidth_limit_bytes_per_second": bandwidth_limit,
                "downloaded_bytes": len(body),
                "elapsed_seconds": round(float(elapsed_seconds), 2),
                "observed_throughput_bytes_per_second": round(throughput),
                "wifi_bandwidth_share": round(throughput / float(wifi_capacity_bytes_per_second), 4),
                "measurement_source": "caller_supplied_response_metadata",
            },
            "automatic_destination_fetch": False,
            "network_access_performed": False,
        }

    @staticmethod
    def validate_search_surface(*, operation: str = "search", input_surface: str = "search_query") -> None:
        """Only the dedicated search-query field is accepted; page interactions do not exist."""
        if operation != "search" or input_surface != "search_query":
            raise PermissionError("only the dedicated search query input is accepted; comments, replies and form submits are blocked")

    def search(
        self,
        query: str,
        *,
        wifi_capacity_bytes_per_second: float,
        max_results: int = 5,
        operation: str = "search",
        input_surface: str = "search_query",
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip() or len(query) > 1000:
            raise ValueError("query must be a non-empty string of at most 1000 characters")
        if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= self.MAX_RESULTS:
            raise ValueError(f"max_results must be an integer in [1, {self.MAX_RESULTS}]")
        self.validate_search_surface(operation=operation, input_surface=input_surface)
        bandwidth_limit = self.policy.bandwidth_limit_bytes_per_second(wifi_capacity_bytes_per_second)
        try:
            # This narrower capability is separate from the hard-frozen generic web.http route.
            self.freeze_policy.require_enabled("web.search.readonly")
        except FeatureFrozenError as exc:
            raise WebAccessFrozen(str(exc)) from exc
        if self._transport is None:
            from src.ai.native.readonly_search_transport import fetch_search_html
            transport = lambda text, limit: fetch_search_html(text, bandwidth_limit_bytes_per_second=limit)
        else:
            transport = self._transport
        result = transport(query.strip(), bandwidth_limit)
        parsed = self.parse_response(
            query.strip(), result["body"], result["content_type"],
            wifi_capacity_bytes_per_second=wifi_capacity_bytes_per_second,
            elapsed_seconds=result["elapsed_seconds"], max_results=max_results,
        )
        parsed["network_access_performed"] = True
        parsed["transport"] = {key: value for key, value in result.items() if key != "body"}
        parsed["transport"]["method"] = "GET"
        parsed["transport"]["redirects_followed"] = 0
        parsed["automatic_destination_fetch"] = False
        return parsed
