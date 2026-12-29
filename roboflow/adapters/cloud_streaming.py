"""HTTP transport for workspace Cloud Streaming and scoped results feeds."""

from __future__ import annotations

import re
import uuid
from typing import Any
from urllib.parse import quote, urlsplit

from requests.exceptions import RequestException

from roboflow import config
from roboflow.adapters.rfapi import RoboflowError
from roboflow.util import http


class CloudStreamingError(RoboflowError):
    """Cloud Streaming request failed. Inspect status_code for an HTTP failure."""


def segment(value: str) -> str:
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError("Expected a single nonempty path segment")
    return quote(value, safe="")


def request_key(value: str | None) -> str:
    if value is None:
        return str(uuid.uuid4())
    if not re.fullmatch(r"[A-Za-z0-9._:-]{8,128}", value):
        raise ValueError("Invalid Cloud Streaming idempotency key")
    return value


def _request(
    method: str,
    url: str,
    token: str,
    *,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    try:
        response = http.request(
            method, url, headers=headers, params=params, json=body, timeout=(10, 60), allow_redirects=False
        )
    except RequestException:
        raise CloudStreamingError("Cloud Streaming request failed before receiving a response") from None

    # Camera credentials and grant URLs can appear in upstream errors. Do not echo them.
    if not 200 <= response.status_code < 300:
        raise CloudStreamingError(
            f"Cloud Streaming request failed (HTTP {response.status_code})", status_code=response.status_code
        )
    try:
        data = response.json()
    except ValueError:
        raise CloudStreamingError("Expected a Cloud Streaming JSON response") from None
    if not isinstance(data, dict):
        raise CloudStreamingError("Expected a Cloud Streaming JSON object")
    return data


def workspace_request(api_key: str, workspace: str, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    url = f"{config.API_URL.rstrip('/')}/{segment(workspace)}/{path}"
    return _request(method, url, api_key, **kwargs)


def poll_results(grant: dict[str, Any], cursor: int | None) -> tuple[int, list[dict[str, Any]]]:
    """Only the short-lived results token goes to the processor."""
    url = grant.get("pollUrl")
    token = grant.get("accessToken")
    if not isinstance(url, str) or urlsplit(url).scheme != "https" or not token:
        raise CloudStreamingError("Invalid Cloud Streaming results grant")
    page = _request("GET", url, token, params={"cursor": cursor} if cursor is not None else None)
    events, next_cursor = page.get("events"), page.get("cursor")
    if not isinstance(events, list) or type(next_cursor) is not int or next_cursor < len(events):
        raise CloudStreamingError("Invalid Cloud Streaming results page")
    return next_cursor, events
