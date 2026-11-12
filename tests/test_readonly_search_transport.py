import io
import socket
import unittest
from unittest.mock import patch

from src.ai.native.readonly_search_transport import (
    ReadonlySearchTransportError,
    _public_addresses,
    fetch_search_html,
)


class _FakeTLSSocket:
    def __init__(self, response: bytes, peer: str = "8.8.8.8"):
        self.response = response
        self.peer = peer
        self.sent = b""
        self.closed = False

    def sendall(self, value):
        self.sent += value

    def makefile(self, mode):
        return io.BytesIO(self.response)

    def getpeername(self):
        return (self.peer, 443)

    def close(self):
        self.closed = True


class _FakeRawSocket:
    def __init__(self, tls_socket):
        self.tls_socket = tls_socket
        self.closed = False
        self.connected = None
        self.timeout = None

    def settimeout(self, value):
        self.timeout = value

    def connect(self, address):
        self.connected = address

    def close(self):
        self.closed = True


class _FakeContext:
    def __init__(self, tls_socket):
        self.tls_socket = tls_socket
        self.server_name = None

    def wrap_socket(self, raw, server_hostname):
        self.server_name = server_hostname
        return self.tls_socket


class ReadonlySearchTransportTests(unittest.TestCase):
    def test_public_address_resolver_rejects_private_ranges(self):
        with patch("src.ai.native.readonly_search_transport.socket.getaddrinfo",
                   return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]):
            with self.assertRaisesRegex(ReadonlySearchTransportError, "non-global"):
                _public_addresses("www.bing.com")
        with self.assertRaisesRegex(ReadonlySearchTransportError, "not allowlisted"):
            _public_addresses("youtube.com")

    def test_transport_pins_dns_ip_and_uses_only_https_get(self):
        body = b"<html>search-result</html>"
        response = (f"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=UTF-8\r\n"
                    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body
        tls = _FakeTLSSocket(response)
        raw = _FakeRawSocket(tls)
        context = _FakeContext(tls)
        with (
            patch("src.ai.native.readonly_search_transport._public_addresses",
                  return_value=[(socket.AF_INET, "8.8.8.8")]),
            patch("src.ai.native.readonly_search_transport.socket.socket", return_value=raw),
            patch("src.ai.native.readonly_search_transport.ssl.create_default_context", return_value=context),
        ):
            result = fetch_search_html("DC-M01 safety checklist", bandwidth_limit_bytes_per_second=100_000)
        self.assertEqual(result["body"], body)
        self.assertEqual(result["host"], "www.bing.com")
        self.assertEqual(result["method"], "GET")
        self.assertEqual(result["redirects_followed"], 0)
        self.assertEqual(raw.connected, ("8.8.8.8", 443))
        self.assertEqual(context.server_name, "www.bing.com")
        self.assertIn(b"GET /search?q=DC-M01+safety+checklist HTTP/1.1", tls.sent)
        self.assertNotIn(b"Cookie:", tls.sent)
        self.assertTrue(tls.closed)

    def test_redirect_is_rejected_and_never_followed(self):
        response = (b"HTTP/1.1 302 Found\r\nLocation: https://www.youtube.com/watch?v=x\r\n"
                    b"Content-Length: 0\r\n\r\n")
        tls = _FakeTLSSocket(response)
        raw = _FakeRawSocket(tls)
        context = _FakeContext(tls)
        with (
            patch("src.ai.native.readonly_search_transport._public_addresses",
                  return_value=[(socket.AF_INET, "8.8.8.8")]),
            patch("src.ai.native.readonly_search_transport.socket.socket", return_value=raw),
            patch("src.ai.native.readonly_search_transport.ssl.create_default_context", return_value=context),
        ):
            with self.assertRaisesRegex(ReadonlySearchTransportError, "HTTP 302"):
                fetch_search_html("query", bandwidth_limit_bytes_per_second=100_000)
        self.assertTrue(tls.closed)

    def test_non_html_and_response_size_limits_are_rejected(self):
        for content_type, body in (("application/json", b"{}"), ("text/html", b"x" * (512 * 1024 + 1))):
            response = (f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n"
                        f"Content-Length: {len(body)}\r\n\r\n").encode() + body
            tls = _FakeTLSSocket(response)
            raw = _FakeRawSocket(tls)
            context = _FakeContext(tls)
            with (
                patch("src.ai.native.readonly_search_transport._public_addresses",
                      return_value=[(socket.AF_INET, "8.8.8.8")]),
                patch("src.ai.native.readonly_search_transport.socket.socket", return_value=raw),
                patch("src.ai.native.readonly_search_transport.ssl.create_default_context", return_value=context),
            ):
                with self.assertRaises(ReadonlySearchTransportError):
                    fetch_search_html("query", bandwidth_limit_bytes_per_second=100_000)


if __name__ == "__main__":
    unittest.main()
