"""Read JSON arguments, local files and standard input for REST request bodies."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Optional


def load_json(args: Any, value: Optional[str], flag: str = "--body") -> Any:
    """Parse a JSON option: inline JSON, ``@path``, an existing file path, or ``-`` for stdin."""
    from roboflow.cli._output import output_error

    if value is None:
        return None
    try:
        if value == "-":
            return json.load(sys.stdin)
        path = value[1:] if value.startswith("@") else value
        if value.startswith("@") or (not value.lstrip().startswith(("{", "[")) and os.path.isfile(path)):
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        return json.loads(value)
    except (OSError, ValueError) as exc:
        output_error(
            args,
            f"{flag} is not valid JSON: {exc}",
            hint=f"Pass inline JSON, @file.json, or - to read {flag} from stdin.",
        )
        return None


def load_object(args: Any, value: Optional[str], flag: str = "--body") -> Dict[str, Any]:
    from roboflow.cli._output import output_error

    data = load_json(args, value, flag)
    if data is None:
        return {}
    if not isinstance(data, dict):
        output_error(args, f"{flag} must be a JSON object.")
    return data
