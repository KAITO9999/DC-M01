"""Bounded, source-scoped HTTPS transport for future training-data acquisition.

This is not a general web client. It supports GET only, exact host/path
allowlists, public-IP DNS validation with IP pinning, verified TLS, opt-in
redirects, identity encoding, strict MIME types, and small byte/time budgets.
"""
from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
import time
import urllib.parse
from typing import Any, Callable


class BoundedTransportError(RuntimeError):
    """A source-scoped HTTPS request failed a transport or security check."""


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned to a validated IP while retaining TLS hostname checks."""

    def __init__(self, host: str, address: str, timeout: float) -> None:
        super().__init__(host=host, port=443, timeout=timeout, context=ssl.create_default_context())
        self._pinned_address = address

    def connect(self) -> None:
        raw_socket = socket.create_connection((self._pinned_address, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw_socket, server_hostname=self.host)
        except Exception:
            raw_socket.close()
            raise


class BoundedHttpsTransport:
    """Fetch one small JSON/JSONL file from a source-specific HTTPS allowlist."""

    MAX_BYTES = 5 * 1024 * 1024
    MAX_REDIRECTS = 2
    DEFAULT_TIMEOUT_SECONDS = 6.0
    DEFAULT_TOTAL_TIMEOUT_SECONDS = 35.0
    CHUNK_SIZE = 64 * 1024
    ACCEPTED_CONTENT_TYPES = {
        "application/json",
        "application/jsonl",
        "application/x-ndjson",
        "text/plain",
        "application/octet-stream",
    }
    REDIRECT_STATUSES = {301, 302, 303, 307, 308}

    def __init__(
        self,
        *,
        resolver: Callable[..., Any] | None = None,
        connection_factory: Callable[[str, str, float], http.client.HTTPSConnection] | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        total_timeout_seconds: float = DEFAULT_TOTAL_TIMEOUT_SECONDS,
    ) -> None:
        if timeout_seconds <= 0 or total_timeout_seconds <= 0:
            raise ValueError("timeouts must be positive")
        self._resolver = resolver or socket.getaddrinfo
        self._connection_factory = connection_factory or _PinnedHTTPSConnection
        self.timeout_seconds = float(timeout_seconds)
        self.total_timeout_seconds = float(total_timeout_seconds)

    @staticmethod
    def _normalize_host(value: Any) -> str:
        if not isinstance(value, str) or not value or value.strip() != value:
            raise BoundedTransportError("source host entry is invalid")
        try:
            normalized = value.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise BoundedTransportError("source host entry is invalid") from exc
        if not normalized or "*" in normalized or normalized.endswith("."):
            raise BoundedTransportError("wildcard or non-canonical source hosts are not accepted")
        try:
            ipaddress.ip_address(normalized)
        except ValueError:
            return normalized
        raise BoundedTransportError("IP-literal destinations are not accepted")

    @staticmethod
    def _path_is_allowed(path: str, prefixes: Any) -> bool:
        if not isinstance(prefixes, list) or not prefixes:
            return False
        for prefix in prefixes:
            if not isinstance(prefix, str) or not prefix.startswith("/") or "\\" in prefix:
                continue
            if prefix == "/" or path == prefix or path.startswith(prefix.rstrip("/") + "/"):
                return True
        return False

    def _validate_target(
        self,
        url: str,
        source: dict[str, Any],
        *,
        redirect: bool,
    ) -> urllib.parse.SplitResult:
        if not isinstance(url, str) or not url or len(url) > 4096:
            raise BoundedTransportError("request URL is invalid or too long")
        if any(ord(character) < 32 or ord(character) == 127 for character in url):
            raise BoundedTransportError("request URL contains control characters")
        try:
            parsed = urllib.parse.urlsplit(url)
            port = parsed.port
        except ValueError as exc:
            raise BoundedTransportError("request URL has an invalid port or authority") from exc

        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or port not in (None, 443)
            or parsed.fragment
        ):
            raise BoundedTransportError("only credential-free HTTPS URLs on port 443 are accepted")

        host = self._normalize_host(parsed.hostname)
        allowed_hosts = {
            self._normalize_host(item)
            for item in source.get("allowed_hosts", [])
            if isinstance(item, str)
        }
        allowed_redirect_hosts = {
            self._normalize_host(item)
            for item in source.get("allowed_redirect_hosts", [])
            if isinstance(item, str)
        }

        if redirect:
            same_host_redirect = (
                source.get("allow_same_host_redirects") is True and host in allowed_hosts
            )
            if host not in allowed_redirect_hosts and not same_host_redirect:
                raise BoundedTransportError("redirect host is not explicitly allowlisted")
            if host in allowed_redirect_hosts:
                prefixes = source.get("allowed_redirect_path_prefixes")
            else:
                prefixes = source.get("allowed_path_prefixes", ["/"])
        else:
            if host not in allowed_hosts:
                raise BoundedTransportError("request host is not in the source allowlist")
            prefixes = source.get("allowed_path_prefixes", ["/"])
            if parsed.query:
                raise BoundedTransportError("initial source URLs must not contain query strings")

        raw_path = parsed.path or "/"
        decoded_path = raw_path
        try:
            for _ in range(8):
                next_path = urllib.parse.unquote(decoded_path, errors="strict")
                if next_path == decoded_path:
                    break
                decoded_path = next_path
            else:
                raise BoundedTransportError("request path is excessively encoded")
        except UnicodeDecodeError as exc:
            raise BoundedTransportError("request path encoding is invalid") from exc
        if (
            "\x00" in decoded_path
            or "\\" in decoded_path
            or any(part in {".", ".."} for part in decoded_path.split("/"))
            or "%2f" in raw_path.lower()
            or "%5c" in raw_path.lower()
            or decoded_path.startswith("//")
        ):
            raise BoundedTransportError("request path contains traversal or ambiguous separators")
        if not self._path_is_allowed(decoded_path, prefixes):
            raise BoundedTransportError("request path is not in the source allowlist")
        return parsed

    def _resolve_public_addresses(self, host: str) -> list[str]:
        try:
            results = self._resolver(host, 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise BoundedTransportError("source hostname could not be resolved") from exc

        addresses: list[str] = []
        for result in results:
            try:
                address = str(result[4][0]).split("%", 1)[0]
                parsed_address = ipaddress.ip_address(address)
            except (IndexError, TypeError, ValueError) as exc:
                raise BoundedTransportError("DNS returned an invalid destination address") from exc
            if not parsed_address.is_global:
                raise BoundedTransportError("DNS resolved to a non-public destination")
            canonical = str(parsed_address)
            if canonical not in addresses:
                addresses.append(canonical)

        if not addresses:
            raise BoundedTransportError("source hostname resolved to no usable addresses")
        return addresses

    def fetch_jsonl(
        self,
        *,
        url: str,
        source: dict[str, Any],
        max_bytes: int,
    ) -> tuple[bytes, str]:
        """Return a bounded payload and MIME type; this method performs GET only."""
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 1 <= max_bytes <= self.MAX_BYTES:
            raise BoundedTransportError("source byte limit is outside the transport budget")

        started = time.monotonic()
        current_url = url

        for hop in range(self.MAX_REDIRECTS + 1):
            parsed = self._validate_target(current_url, source, redirect=hop > 0)
            host = self._normalize_host(parsed.hostname)
            addresses = self._resolve_public_addresses(host)
            connection = self._connection_factory(host, addresses[0], self.timeout_seconds)
            response = None
            try:
                request_target = parsed.path or "/"
                if parsed.query:
                    request_target += "?" + parsed.query
                connection.request(
                    "GET",
                    request_target,
                    headers={
                        "Host": host,
                        "Accept": "application/x-ndjson, application/jsonl, application/json, text/plain",
                        "Accept-Encoding": "identity",
                        "Connection": "close",
                        "User-Agent": "DC-M01-BoundedDatasetAcquisition/1.0",
                    },
                )
                response = connection.getresponse()

                if response.status in self.REDIRECT_STATUSES:
                    location = response.getheader("Location")
                    response.close()
                    response = None
                    if hop >= self.MAX_REDIRECTS or not location:
                        raise BoundedTransportError("redirect limit reached or redirect location is missing")
                    current_url = urllib.parse.urljoin(current_url, location)
                    self._validate_target(current_url, source, redirect=True)
                    if time.monotonic() - started > self.total_timeout_seconds:
                        raise BoundedTransportError("source request exceeded the total time budget")
                    continue

                if response.status != 200:
                    raise BoundedTransportError(f"source returned HTTP status {response.status}")

                content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
                if content_type not in self.ACCEPTED_CONTENT_TYPES:
                    raise BoundedTransportError(
                        f"unsupported source content type: {content_type or 'missing'}"
                    )

                content_encoding = response.getheader("Content-Encoding", "identity").strip().lower()
                if content_encoding not in {"", "identity"}:
                    raise BoundedTransportError("compressed HTTP content is not accepted")

                content_length = response.getheader("Content-Length")
                declared_length = None
                if content_length is not None:
                    try:
                        declared_length = int(content_length)
                    except ValueError as exc:
                        raise BoundedTransportError("source Content-Length is invalid") from exc
                    if declared_length < 0 or declared_length > max_bytes:
                        raise BoundedTransportError("source Content-Length exceeds the byte limit")

                body = bytearray()
                while True:
                    if time.monotonic() - started > self.total_timeout_seconds:
                        raise BoundedTransportError("source request exceeded the total time budget")
                    sock = getattr(connection, "sock", None)
                    if sock is not None:
                        sock.settimeout(self.timeout_seconds)
                    remaining = max_bytes + 1 - len(body)
                    if remaining <= 0:
                        raise BoundedTransportError("source payload exceeds the byte limit")
                    read_method = getattr(response, "read1", None)
                    if callable(read_method):
                        chunk = read_method(min(self.CHUNK_SIZE, remaining))
                    else:
                        chunk = response.read(min(self.CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    body.extend(chunk)
                    if len(body) > max_bytes:
                        raise BoundedTransportError("source payload exceeds the byte limit")

                if declared_length is not None and len(body) != declared_length:
                    raise BoundedTransportError("source payload length does not match Content-Length")
                if not body:
                    raise BoundedTransportError("source payload is empty")
                return bytes(body), content_type
            except BoundedTransportError:
                raise
            except (http.client.HTTPException, OSError, ssl.SSLError, TimeoutError) as exc:
                raise BoundedTransportError(
                    f"HTTPS request failed for {host}: {type(exc).__name__}"
                ) from exc
            finally:
                if response is not None:
                    response.close()
                connection.close()

        raise BoundedTransportError("source redirect limit exceeded")
