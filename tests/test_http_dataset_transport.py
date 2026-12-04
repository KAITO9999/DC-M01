import socket
import unittest

from src.ai.native.http_dataset_transport import BoundedHttpsTransport, BoundedTransportError


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = {key.lower(): value for key, value in (headers or {}).items()}
        self.body = body
        self.offset = 0
        self.closed = False

    def getheader(self, name, default=None):
        return self.headers.get(name.lower(), default)

    def read(self, size=-1):
        if size < 0:
            size = len(self.body) - self.offset
        chunk = self.body[self.offset:self.offset + size]
        self.offset += len(chunk)
        return chunk

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, response):
        self.response = response
        self.sock = None
        self.requests = []
        self.closed = False

    def request(self, method, target, headers=None):
        self.requests.append((method, target, headers or {}))

    def getresponse(self):
        return self.response

    def close(self):
        self.closed = True


class BoundedHttpsTransportTests(unittest.TestCase):
    def source(self, **changes):
        value = {
            "id": "fixture",
            "allowed_hosts": ["datasets.example.org"],
            "allowed_path_prefixes": ["/files/"],
        }
        value.update(changes)
        return value

    def transport(self, responses, *, address="93.184.216.34"):
        available = list(responses)
        connections = []

        def resolver(host, port, type=None):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

        def factory(host, ip, timeout):
            if not available:
                raise AssertionError("unexpected additional connection")
            connection = FakeConnection(available.pop(0))
            connections.append((host, ip, timeout, connection))
            return connection

        instance = BoundedHttpsTransport(
            resolver=resolver,
            connection_factory=factory,
            timeout_seconds=1,
            total_timeout_seconds=3,
        )
        return instance, connections

    def test_gets_allowlisted_file_and_requests_identity_encoding(self):
        payload = b'{"prompt":"2+2","completion":"4"}\n'
        response = FakeResponse(
            headers={
                "Content-Type": "application/x-ndjson; charset=utf-8",
                "Content-Length": str(len(payload)),
            },
            body=payload,
        )
        transport, connections = self.transport([response])
        body, content_type = transport.fetch_jsonl(
            url="https://datasets.example.org/files/train.jsonl",
            source=self.source(),
            max_bytes=1024,
        )
        self.assertEqual(body, payload)
        self.assertEqual(content_type, "application/x-ndjson")
        host, ip, _, connection = connections[0]
        self.assertEqual(host, "datasets.example.org")
        self.assertEqual(ip, "93.184.216.34")
        method, target, headers = connection.requests[0]
        self.assertEqual(method, "GET")
        self.assertEqual(target, "/files/train.jsonl")
        self.assertEqual(headers["Accept-Encoding"], "identity")

    def test_rejects_unlisted_host_and_path_before_dns(self):
        calls = []

        def resolver(host, port, type=None):
            calls.append(host)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

        transport = BoundedHttpsTransport(resolver=resolver)
        with self.assertRaisesRegex(BoundedTransportError, "host"):
            transport.fetch_jsonl(
                url="https://evil.example.org/files/train.jsonl",
                source=self.source(),
                max_bytes=1024,
            )
        with self.assertRaisesRegex(BoundedTransportError, "path"):
            transport.fetch_jsonl(
                url="https://datasets.example.org/private/train.jsonl",
                source=self.source(),
                max_bytes=1024,
            )
        self.assertEqual(calls, [])

    def test_rejects_private_dns_answer_before_connect(self):
        transport, connections = self.transport(
            [FakeResponse(body=b'{"prompt":"x","completion":"y"}\n')],
            address="127.0.0.1",
        )
        with self.assertRaisesRegex(BoundedTransportError, "non-public"):
            transport.fetch_jsonl(
                url="https://datasets.example.org/files/train.jsonl",
                source=self.source(),
                max_bytes=1024,
            )
        self.assertEqual(connections, [])

    def test_rejects_redirect_unless_target_host_is_explicitly_allowlisted(self):
        first = FakeResponse(status=302, headers={"Location": "/files/other.jsonl"})
        transport, connections = self.transport([first])
        with self.assertRaisesRegex(BoundedTransportError, "redirect host"):
            transport.fetch_jsonl(
                url="https://datasets.example.org/files/train.jsonl",
                source=self.source(),
                max_bytes=1024,
            )
        self.assertEqual(len(connections), 1)

    def test_allows_only_explicit_redirect_host_and_path(self):
        payload = b'{"prompt":"x","completion":"y"}\n'
        first = FakeResponse(
            status=302,
            headers={"Location": "https://cdn.example.net/files/train.jsonl?sig=opaque"},
        )
        second = FakeResponse(
            headers={"Content-Type": "application/jsonl", "Content-Length": str(len(payload))},
            body=payload,
        )
        transport, connections = self.transport([first, second])
        body, _ = transport.fetch_jsonl(
            url="https://datasets.example.org/files/train.jsonl",
            source=self.source(
                allowed_redirect_hosts=["cdn.example.net"],
                allowed_redirect_path_prefixes=["/files/"],
            ),
            max_bytes=1024,
        )
        self.assertEqual(body, payload)
        self.assertEqual([item[0] for item in connections], [
            "datasets.example.org", "cdn.example.net"
        ])

    def test_rejects_oversized_content_length_and_body(self):
        too_large = FakeResponse(
            headers={"Content-Type": "application/jsonl", "Content-Length": "2048"},
            body=b"x",
        )
        transport, _ = self.transport([too_large])
        with self.assertRaisesRegex(BoundedTransportError, "Content-Length"):
            transport.fetch_jsonl(
                url="https://datasets.example.org/files/train.jsonl",
                source=self.source(),
                max_bytes=1024,
            )

        body = b"x" * 1025
        unknown_length = FakeResponse(
            headers={"Content-Type": "application/jsonl"},
            body=body,
        )
        transport, _ = self.transport([unknown_length])
        with self.assertRaisesRegex(BoundedTransportError, "byte limit"):
            transport.fetch_jsonl(
                url="https://datasets.example.org/files/train.jsonl",
                source=self.source(),
                max_bytes=1024,
            )

    def test_rejects_html_and_compressed_payloads(self):
        for headers, expected in [
            ({"Content-Type": "text/html"}, "content type"),
            ({"Content-Type": "application/jsonl", "Content-Encoding": "gzip"}, "compressed"),
        ]:
            with self.subTest(headers=headers):
                transport, _ = self.transport([FakeResponse(headers=headers, body=b"x")])
                with self.assertRaisesRegex(BoundedTransportError, expected):
                    transport.fetch_jsonl(
                        url="https://datasets.example.org/files/train.jsonl",
                        source=self.source(),
                        max_bytes=1024,
                    )

    def test_rejects_encoded_path_traversal_and_control_characters(self):
        for url in [
            "https://datasets.example.org/files/%2e%2e/private.jsonl",
            "https://datasets.example.org/files/%2525252525252525252e%2525252525252525252e/private.jsonl",
        ]:
            with self.subTest(url=url):
                transport, connections = self.transport([FakeResponse(body=b"x")])
                with self.assertRaises(BoundedTransportError):
                    transport.fetch_jsonl(url=url, source=self.source(), max_bytes=1024)
                self.assertEqual(connections, [])

        transport, connections = self.transport([FakeResponse(body=b"x")])
        with self.assertRaisesRegex(BoundedTransportError, "control characters"):
            transport.fetch_jsonl(
                url="https://datasets.example.org/files/train.jsonl\\r\\nX-Test: injected",
                source=self.source(),
                max_bytes=1024,
            )
        self.assertEqual(connections, [])


if __name__ == "__main__":
    unittest.main()
