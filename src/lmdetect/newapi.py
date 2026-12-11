from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from ._version import __version__


class Transport(Protocol):
    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, dict[str, str], bytes]: ...


class NewApiError(RuntimeError):
    """A New API request failed."""


class UrllibTransport:
    def __call__(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, dict[str, str], bytes]:
        request = urllib.request.Request(
            url,
            data=body,
            headers=headers,
            method=method,
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout) as response:
                return response.status, dict(response.headers.items()), response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers.items()), exc.read()


class HttpNewApi:
    def __init__(
        self,
        *,
        base_url: str,
        model_api_key: str,
        admin_access_token: str,
        timeout: float = 20,
        transport: Transport | None = None,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("BASE_URL must be a valid HTTP or HTTPS URL")
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            model_root = urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
            management_path = path[:-3].rstrip("/")
        else:
            model_root = f"{urlunsplit((parsed.scheme, parsed.netloc, path, '', ''))}/v1"
            management_path = path
        self._model_root = model_root.rstrip("/")
        self._management_root = urlunsplit(
            (parsed.scheme, parsed.netloc, management_path, "", "")
        ).rstrip("/")
        self._model_api_key = model_api_key
        self._admin_access_token = admin_access_token
        self._timeout = timeout
        self._transport = transport or UrllibTransport()

    def version(self) -> str:
        payload = self._request_json(
            "GET",
            f"{self._management_root}/api/status",
            admin=False,
        )
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("version"), str):
            return data["version"]
        if isinstance(payload.get("version"), str):
            return payload["version"]
        raise NewApiError("New API status did not include a version")

    def fixed_model_ids(self, channel_id: int) -> list[str]:
        payload = self._request_json(
            "GET",
            f"{self._model_root}/models",
            headers={
                "Authorization": f"Bearer {self._model_api_key}-{channel_id}",
            },
            admin=False,
        )
        data = payload.get("data")
        if not isinstance(data, list):
            raise NewApiError("model list response did not contain a data array")
        result: list[str] = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                result.append(item["id"])
            elif isinstance(item, str):
                result.append(item)
        return result

    def get_channel(self, channel_id: int) -> dict[str, Any]:
        payload = self._request_json(
            "GET",
            f"{self._management_root}/api/channel/{channel_id}",
        )
        data = payload.get("data")
        if not isinstance(data, dict):
            raise NewApiError("channel response did not contain an object")
        return data

    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        payload = self._request_json(
            "PUT",
            f"{self._management_root}/api/channel/",
            body=json.dumps(channel, ensure_ascii=False).encode("utf-8"),
        )
        data = payload.get("data")
        return data if isinstance(data, dict) else {}

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        admin: bool = True,
    ) -> dict[str, Any]:
        request_headers = {
            "Accept": "application/json",
            "User-Agent": f"lmdetect/{__version__}",
            **(headers or {}),
        }
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        if admin:
            request_headers["Authorization"] = (
                f"Bearer {self._admin_access_token}"
            )
        try:
            status, _, raw = self._transport(
                method,
                url,
                request_headers,
                body,
                self._timeout,
            )
        except Exception as exc:
            raise NewApiError(self._redact(f"{method} {url} failed: {exc}")) from exc
        text = raw.decode("utf-8", errors="replace")
        if status < 200 or status >= 300:
            raise NewApiError(
                self._redact(f"{method} {url} returned HTTP {status}: {text[:500]}")
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise NewApiError(
                self._redact(f"{method} {url} returned invalid JSON: {text[:500]}")
            ) from exc
        if not isinstance(payload, dict):
            raise NewApiError(f"{method} {url} returned a non-object response")
        if payload.get("success") is False:
            message = payload.get("message") or "New API rejected the request"
            raise NewApiError(self._redact(str(message)))
        return payload

    def _redact(self, value: str) -> str:
        result = value
        for secret in (self._model_api_key, self._admin_access_token):
            if secret:
                result = result.replace(secret, "[REDACTED]")
        return result
