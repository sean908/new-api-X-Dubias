from __future__ import annotations

import http.client
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit


def _sse_text_event(value: Any) -> bool:
    if isinstance(value, dict):
        event_type = value.get("type")
        if event_type == "response.output_text.delta":
            return isinstance(value.get("delta"), str) and bool(value["delta"])
        if event_type == "content_block_start":
            block = value.get("content_block")
            return (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                and bool(block["text"])
            )
        if event_type == "content_block_delta":
            delta = value.get("delta")
            return (
                isinstance(delta, dict)
                and delta.get("type") == "text_delta"
                and isinstance(delta.get("text"), str)
                and bool(delta["text"])
            )
        choices = value.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if (
                    isinstance(delta, dict)
                    and isinstance(delta.get("content"), str)
                    and bool(delta["content"])
                ):
                    return True
        candidates = value.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                content = candidate.get("content") if isinstance(candidate, dict) else None
                parts = content.get("parts") if isinstance(content, dict) else None
                if isinstance(parts, list) and any(
                    isinstance(part, dict)
                    and isinstance(part.get("text"), str)
                    and bool(part["text"])
                    for part in parts
                ):
                    return True
        return any(_sse_text_event(item) for item in value.values())
    if isinstance(value, list):
        return any(_sse_text_event(item) for item in value)
    return False


class _TimingCollector:
    def __init__(self, channel_id: int) -> None:
        self.channel_id = channel_id
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []

    def append(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._records.append(record)

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(item)
                for item in sorted(
                    self._records,
                    key=lambda row: row["request_index"],
                )
            ]


class SseTimingProxy:
    """Observe a New API stream while forcing one channel through the key suffix."""

    def __init__(
        self,
        *,
        base_url: str,
        model_api_key: str,
        channel_id: int,
        timeout: float,
    ) -> None:
        upstream = urlsplit(base_url)
        if upstream.scheme not in {"http", "https"} or not upstream.hostname:
            raise ValueError("base_url must be an HTTP or HTTPS URL")
        self._upstream = upstream
        upstream_path = upstream.path.rstrip("/")
        self._upstream_path = upstream_path if upstream_path.endswith("/v1") else f"{upstream_path}/v1"
        self._model_api_key = model_api_key
        self._channel_id = channel_id
        self._timeout = timeout
        self._collector = _TimingCollector(channel_id)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> SseTimingProxy:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                proxy._handle(self)

            def do_GET(self) -> None:
                proxy._handle(self)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("proxy is not running")
        return (
            f"http://127.0.0.1:{self._server.server_port}"
            f"/channel/{self._channel_id}{self._upstream_path}"
        )

    def records(self) -> list[dict[str, Any]]:
        return self._collector.snapshot()

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        prefix = f"/channel/{self._channel_id}"
        route = urlsplit(handler.path)
        if route.path != prefix and not route.path.startswith(prefix + "/"):
            handler.send_error(404, "unknown channel route")
            return
        relative = route.path[len(prefix) :] or "/"
        if route.query:
            relative = f"{relative}?{route.query}"
        base_path = self._upstream_path
        relative_parts = urlsplit(relative)
        request_path = relative_parts.path
        if request_path == "/v1" or request_path.startswith("/v1/"):
            request_path = request_path[3:] or "/"
        target = f"{base_path}{request_path}"
        if relative_parts.query:
            target = f"{target}?{relative_parts.query}"
        body_length = int(handler.headers.get("Content-Length", "0") or "0")
        body = handler.rfile.read(body_length) if body_length else None
        headers = {
            key: value
            for key, value in handler.headers.items()
            if key.lower()
            not in {
                "authorization",
                "connection",
                "content-length",
                "host",
                "proxy-authorization",
            }
        }
        headers["Authorization"] = (
            f"Bearer {self._model_api_key}-{self._channel_id}"
        )
        if body is not None:
            headers["Content-Length"] = str(len(body))
        connection_type = (
            http.client.HTTPSConnection
            if self._upstream.scheme == "https"
            else http.client.HTTPConnection
        )
        port = self._upstream.port
        connection = connection_type(
            self._upstream.hostname or "",
            port,
            timeout=self._timeout,
        )
        started = time.monotonic()
        started_at_ms = time.time() * 1000
        request_path = urlsplit(target).path
        sample_request = handler.command.upper() == "POST" and (
            request_path.endswith("/responses")
            or request_path.endswith("/chat/completions")
            or request_path.endswith("/messages")
            or request_path.endswith(":generateContent")
            or request_path.endswith(":streamGenerateContent")
        )
        request_index = len(self.records()) + 1 if sample_request else None
        first_byte: float | None = None
        first_text: float | None = None
        buffer = ""
        status = 502
        error: str | None = None
        try:
            connection.request(handler.command, target, body=body, headers=headers)
            response = connection.getresponse()
            status = response.status
            handler.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() in {
                    "connection",
                    "content-length",
                    "keep-alive",
                    "proxy-authenticate",
                    "transfer-encoding",
                    "upgrade",
                }:
                    continue
                handler.send_header(key, value)
            handler.end_headers()
            while True:
                chunk = response.read1(4096)
                if not chunk:
                    break
                now = time.monotonic()
                if sample_request and first_byte is None:
                    first_byte = now
                handler.wfile.write(chunk)
                handler.wfile.flush()
                if sample_request and first_text is None:
                    buffer += chunk.decode("utf-8", errors="replace")
                    boundary = re.search(r"\r\n\r\n|\n\n|\r\r", buffer)
                    while boundary is not None:
                        frame = buffer[: boundary.start()]
                        buffer = buffer[boundary.end() :]
                        for line in frame.splitlines():
                            if not line.startswith("data:"):
                                continue
                            try:
                                event = json.loads(line[5:].strip())
                            except json.JSONDecodeError:
                                continue
                            if _sse_text_event(event):
                                first_text = time.monotonic()
                                break
                        boundary = re.search(r"\r\n\r\n|\n\n|\r\r", buffer)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if status == 502:
                try:
                    handler.send_error(502, "upstream request failed")
                except OSError:
                    pass
        finally:
            finished = time.monotonic()
            connection.close()
            first_byte_ms = (
                round((first_byte - started) * 1000, 3)
                if first_byte is not None
                else None
            )
            first_text_ms = (
                round((first_text - started) * 1000, 3)
                if first_text is not None
                else None
            )
            if sample_request:
                self._collector.append(
                {
                    "request_index": request_index,
                    "channel_id": self._channel_id,
                    "started_at_ms": started_at_ms,
                    "status": status,
                    "first_byte_ms": first_byte_ms,
                    "first_text_ms": first_text_ms,
                    "first_text_to_complete_ms": (
                        round((finished - first_text) * 1000, 3)
                        if first_text is not None
                        else None
                    ),
                    "total_ms": round((finished - started) * 1000, 3),
                    "error": error or (f"upstream returned HTTP {status}" if status >= 400 else None),
                }
                )
