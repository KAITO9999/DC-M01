"""A fixed-host HTTPS GET transport for untrusted search queries.

This is deliberately not a general HTTP client: one host, one path, no redirects,
no cookies, no credentials, and only HTML search-result responses are accepted.
"""
from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import time
import urllib.parse
from typing import Any

SEARCH_HOST = "www.bing.com"
SEARCH_PATH = "/search"
MAX_RESPONSE_BYTES = 512 * 1024
CONNECT_TIMEOUT_SECONDS = 8.0
READ_CHUNK_BYTES = 16 * 1024


class ReadonlySearchTransportError(RuntimeError):
    """The fixed read-only search transport rejected a response or route."""


def _public_addresses(host: str) -> list[tuple[int, str]]:
    if host != SEARCH_HOST:
        raise ReadonlySearchTransportError("search host is not allowlisted")
    try:
        records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ReadonlySearchTransportError(f"search DNS resolution failed: {type(exc).__name__}") from exc
    addresses: list[tuple[int, str]] = []
    for family, _socktype, _proto, _canonname, sockaddr in records:
        address = ipaddress.ip_address(sockaddr[0])
        if not address.is_global:
            raise ReadonlySearchTransportError("search DNS returned a non-global address")
        candidate = (family, str(address))
        if candidate not in addresses:
            addresses.append(candidate)
    if not addresses:
        raise ReadonlySearchTransportError("search DNS returned no usable addresses")
    return addresses


def fetch_search_html(query: str, *, bandwidth_limit_bytes_per_second: float) -> dict[str, Any]:
    """Fetch HTML from the fixed search endpoint with pinned public-IP connection."""
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise ValueError("query must be non-empty and at most 1000 characters")
    if (isinstance(bandwidth_limit_bytes_per_second, bool)
            or not isinstance(bandwidth_limit_bytes_per_second, (int, float))
            or bandwidth_limit_bytes_per_second <= 0):
        raise ValueError("bandwidth limit must be a positive measured number")
    addresses = _public_addresses(SEARCH_HOST)
    request_target = SEARCH_PATH + "?" + urllib.parse.urlencode({"q": query.strip()})
    started = time.perf_counter()
    tls_socket: ssl.SSLSocket | None = None
    last_error: OSError | None = None
    response = None
    for family, address in addresses:
        raw: socket.socket | None = None
        try:
            raw = socket.socket(family, socket.SOCK_STREAM)
            raw.settimeout(CONNECT_TIMEOUT_SECONDS)
            raw.connect((address, 443))
            context = ssl.create_default_context()
            tls_socket = context.wrap_socket(raw, server_hostname=SEARCH_HOST)
            request = (
                f"GET {request_target} HTTP/1.1\r\n"
                f"Host: {SEARCH_HOST}\r\n"
                "User-Agent: Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 Chrome/130.0 Mobile Safari/537.36 DC-M01-ReadonlySearch/1.0\r\n"
                "Accept: text/html,application/xhtml+xml\r\n"
                "Accept-Encoding: identity\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            tls_socket.sendall(request)
            response = http.client.HTTPResponse(tls_socket)
            response.begin()
            break
        except OSError as exc:
            last_error = exc
            if tls_socket is not None:
                tls_socket.close()
                tls_socket = None
            elif raw is not None:
                raw.close()
    else:
        raise ReadonlySearchTransportError(
            f"cannot connect to allowlisted search host: {type(last_error).__name__ if last_error else 'unknown'}"
        )
    try:
        if response is None:
            raise ReadonlySearchTransportError("search response did not initialize")
        if response.status != 200:
            raise ReadonlySearchTransportError(f"search endpoint returned HTTP {response.status}")
        content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type not in {"text/html", "application/xhtml+xml"}:
            raise ReadonlySearchTransportError(f"unsupported search content type: {content_type or 'missing'}")
        content_encoding = response.getheader("Content-Encoding", "identity").strip().lower()
        if content_encoding not in {"", "identity"}:
            raise ReadonlySearchTransportError("compressed HTTP responses are disabled")
        content_length = response.getheader("Content-Length")
        if content_length is not None:
            try:
                if int(content_length) > MAX_RESPONSE_BYTES:
                    raise ReadonlySearchTransportError("search response exceeds byte limit")
            except ValueError as exc:
                raise ReadonlySearchTransportError("invalid search Content-Length") from exc
        body = bytearray()
        while len(body) <= MAX_RESPONSE_BYTES:
            chunk = response.read(min(READ_CHUNK_BYTES, MAX_RESPONSE_BYTES + 1 - len(body)))
            if not chunk:
                break
            body.extend(chunk)
            elapsed = time.perf_counter() - started
            permitted_bytes = max(READ_CHUNK_BYTES, elapsed * float(bandwidth_limit_bytes_per_second))
            if len(body) > permitted_bytes:
                time.sleep(min(0.25, (len(body) - permitted_bytes) / float(bandwidth_limit_bytes_per_second)))
        if len(body) > MAX_RESPONSE_BYTES:
            raise ReadonlySearchTransportError("search response exceeds byte limit")
        return {
            "body": bytes(body), "content_type": content_type,
            "elapsed_seconds": max(0.000001, time.perf_counter() - started),
            "host": SEARCH_HOST, "method": "GET", "redirects_followed": 0,
            "response_bytes": len(body), "address_family": "ipv6" if tls_socket and ":" in tls_socket.getpeername()[0] else "ipv4",
        }
    finally:
        if response is not None:
            response.close()
        if tls_socket is not None:
            tls_socket.close()


__all__ = ["ReadonlySearchTransportError", "fetch_search_html"]
