"""Transport for workspace Custom Blocks."""

from __future__ import annotations

from typing import Any, Dict, Optional
from urllib.parse import quote
from uuid import UUID

from roboflow.adapters.rfapi import RoboflowError
from roboflow.config import API_URL
from roboflow.util import http


def request(
    api_key: str,
    workspace: str,
    *,
    block_id: Optional[str] = None,
    suffix: str = "",
    params: Optional[Dict[str, Any]] = None,
    body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Send a credential only to the configured platform host. Never retry Python executions."""
    if not workspace or workspace in {".", ".."} or "/" in workspace:
        raise ValueError("Use a Workspace URL slug.")
    url = f"{API_URL.rstrip('/')}/{quote(workspace, safe='')}/custom-blocks"
    if block_id is not None:
        url += "/" + str(UUID(block_id))
    query = {k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in (params or {}).items() if v is not None}
    response = http.request(
        "GET" if body is None else "POST",
        url + suffix,
        params=query or None,
        json=body,
        headers={"Authorization": f"Bearer {api_key}"},
        allow_redirects=False,
        timeout=60,
    )
    if response.status_code == 204:
        return {}
    try:
        result = response.json()
    except ValueError:
        result = None
    if not 200 <= response.status_code < 300:
        error = result.get("error") if isinstance(result, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        raise RoboflowError(message or "Custom Block request failed.", status_code=response.status_code)
    if not isinstance(result, dict):
        raise RoboflowError("Expected a JSON object from the Custom Block API.")
    return result
