"""HTTP transport for project synthetic batches."""

from __future__ import annotations

import re
from typing import Any

from requests.exceptions import RequestException

from roboflow import config
from roboflow.adapters.rfapi import RoboflowError
from roboflow.util import http


def _segment(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Expected a single workspace, project or task identifier")
    return value


def request(api_key: str, project_id: str, operation: str, *, body: dict[str, Any] | None = None) -> dict[str, Any]:
    workspace, _, project = project_id.partition("/")
    path = f"tasks/{_segment(operation)}" if body is None else _segment(operation)
    url = f"{config.API_URL.rstrip('/')}/{_segment(workspace)}/{_segment(project)}/synthetic-batches/{path}"
    try:
        response = http.request(
            "GET" if body is None else "POST",
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
            timeout=(10, 120),
            allow_redirects=False,
        )
    except RequestException:
        raise RoboflowError(
            "Synthetic batch request failed. Check the task or retry with the same request ID and inputs."
        ) from None

    try:
        data = response.json()
    except ValueError:
        data = None
    if not 200 <= response.status_code < 300:
        message = f"Synthetic batch request failed (HTTP {response.status_code})"
        # Only use a structured error message. Never include a request, raw body or signed URL.
        error = data.get("error") if isinstance(data, dict) else None
        detail = error.get("message") if isinstance(error, dict) else error
        if isinstance(detail, str) and detail and "://" not in detail:
            message += f". {detail.replace(api_key, '***')}"
        raise RoboflowError(message, status_code=response.status_code)
    if not isinstance(data, dict):
        raise RoboflowError("Expected a synthetic batch JSON object", status_code=response.status_code)
    return data
