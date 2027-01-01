"""Structured output helpers for the Roboflow CLI.

Every command should use ``output()`` for its result and ``output_error()``
for failures so that ``--json`` mode works uniformly.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from typing import Any, Iterator, Optional


def output(args: Any, data: Any, text: Optional[str] = None) -> None:
    """Print a command result in JSON or human-readable format.

    Parameters
    ----------
    args:
        The parsed argparse namespace (must have a ``json`` attribute).
    data:
        Structured data to emit when ``--json`` is active.  Also used as
        fallback when *text* is ``None``.
    text:
        Human-readable string printed in normal (non-JSON) mode.  When
        ``None``, *data* is pretty-printed as JSON regardless of mode.
    """
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2, default=str))
    elif text is not None:
        print(text)
    else:
        # Fallback: pretty-print data even in non-JSON mode
        print(json.dumps(data, indent=2, default=str))


_PLAN_HINT_PATTERNS: list[tuple[str, str]] = [
    ("require", "This feature requires a higher plan. Visit https://roboflow.com/pricing to upgrade."),
    ("Growth plan", "This feature requires a Growth plan or higher. Visit https://roboflow.com/pricing to upgrade."),
    ("Enterprise", "This feature requires an Enterprise plan. Contact sales@roboflow.com to upgrade."),
    ("folder billing", "This feature requires folder billing. Visit https://app.roboflow.com/settings to enable it."),
    ("Unauthorized", "Check your API key and workspace permissions. Some features require specific plan tiers."),
    ("over_quota", "Your workspace has exceeded its quota. Visit https://roboflow.com/pricing to upgrade."),
]

# Patterns to translate raw API hints into CLI-friendly hints
_API_HINT_REPLACEMENTS: list[tuple[str, str]] = [
    (
        "You can see your active workspace by issuing a GET request to / with your api_key",
        "Check available resources with 'roboflow project list' or 'roboflow workspace get'.",
    ),
    (
        "You can find the API docs at https://docs.roboflow.com",
        "Run the command with --help for usage information.",
    ),
    (
        "You can see your available workspaces by issuing a GET request to /workspaces",
        "List workspaces with 'roboflow workspace list'.",
    ),
]


def _detect_plan_hint(message: str) -> Optional[str]:
    """Detect plan/billing-related errors and return an appropriate upgrade hint."""
    lower = message.lower()
    for pattern, hint in _PLAN_HINT_PATTERNS:
        if pattern.lower() in lower:
            return hint
    return None


def _translate_api_hints(message: str) -> str:
    """Replace raw API hints with CLI-friendly equivalents."""
    for api_hint, cli_hint in _API_HINT_REPLACEMENTS:
        message = message.replace(api_hint, cli_hint)
    # Generic fallback: strip any remaining "issuing a GET/POST request" phrasing
    import re

    message = re.sub(
        r"You can [^.]*(?:GET|POST|PUT|DELETE) request[^.]*\.",
        "Run the command with --help for usage information.",
        message,
    )
    return message


def _sanitize_credentials(text: str) -> str:
    """Strip API keys from URLs and other sensitive patterns in error messages."""
    from roboflow.util.redact import redact_api_key

    return redact_api_key(text)


def _parse_error_message(raw: str) -> tuple[Optional[dict[str, Any]], str]:
    """Try to parse a raw error string that may contain embedded JSON.

    Returns ``(parsed_dict_or_None, human_readable_message)``.
    The *parsed_dict* is the deserialized JSON when the string is JSON,
    otherwise ``None``.  The *human_readable_message* drills into nested
    ``error.message`` structures so the text-mode output is clean.
    """
    text = _translate_api_hints(_sanitize_credentials(raw.strip()))
    # Strip status-code prefix like "404: {...}"
    colon_idx = text.find(": {")
    if 0 < colon_idx < 5:
        text = text[colon_idx + 2 :]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            err = parsed.get("error", parsed)
            if isinstance(err, dict):
                human = str(err.get("message") or err.get("hint") or err)
                # Translate API hints in the parsed dict too
                if "hint" in err and isinstance(err["hint"], str):
                    err["hint"] = _translate_api_hints(err["hint"])
            else:
                human = str(err)
            return parsed, _translate_api_hints(human)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return None, text  # Return sanitized text, not the original raw


def output_error(
    args: Any,
    message: str,
    hint: Optional[str] = None,
    exit_code: int = 1,
) -> None:
    """Print an error and exit.

    Parameters
    ----------
    args:
        The parsed argparse namespace.
    message:
        What went wrong.
    hint:
        Actionable suggestion for the user / agent.
    exit_code:
        Process exit code.  Convention: 1 = general, 2 = auth, 3 = not found.
    """
    parsed, human_message = _parse_error_message(message)

    # Auto-detect plan-gated errors and add upgrade hints when none provided
    if not hint:
        hint = _detect_plan_hint(human_message)

    if getattr(args, "json", False):
        # Normalise error to always be {"error": {"message": "..."}} so
        # consumers see a consistent schema regardless of error source.
        if parsed is not None and "error" in parsed:
            inner: Any = parsed["error"]
        elif parsed is not None:
            inner = parsed
        else:
            inner = None

        if isinstance(inner, dict):
            error_obj: dict[str, Any] = dict(inner)
            error_obj.setdefault("message", human_message)
        else:
            error_obj = {"message": human_message}

        if hint:
            error_obj.setdefault("hint", hint)
        payload: dict[str, Any] = {"error": error_obj}
        print(json.dumps(payload), file=sys.stderr)
    else:
        msg = f"Error: {human_message}"
        if hint:
            msg += f"\n  Hint: {hint}"
        print(msg, file=sys.stderr)
    sys.exit(exit_code)


def confirm_destructive(args: Any, prompt: str) -> bool:
    """Gate a destructive action on either ``--yes`` or an interactive TTY confirmation.

    Returns ``True`` if the action is approved (caller should proceed) or
    ``False`` if the user declined at the prompt (caller should bail
    cleanly via ``output(args, {"cancelled": True}, ...)``).

    Calls ``output_error`` and exits with code 1 when *no* TTY is available
    and ``--yes`` wasn't passed, rather than prompting on a closed stdin
    (which would either hang or — worse — silently default to a permissive
    behavior).

    The previous logic gated on ``--json`` ("if --json is set, skip the
    prompt") which conflated *output formatting* with *destructive intent*.
    Anyone piping ``roboflow project delete X --json`` into ``jq`` for
    parsing got their project nuked without any confirmation. Now ``--json``
    is purely a formatting flag; the kill-switch is ``--yes``/``-y``.
    """
    if getattr(args, "yes", False):
        return True

    # Either explicit `--yes` is required or we need an interactive TTY to
    # ask. typer.confirm() reads from stdin; if stdin is closed (CI, piped
    # input, agent) we'd hang — bail with a useful hint instead.
    if not sys.stdin.isatty():
        output_error(
            args,
            "This is a destructive action and requires confirmation.",
            hint=(
                "Re-run with --yes / -y to confirm, or run interactively. "
                "(--json is a formatting flag and does not bypass this.)"
            ),
            exit_code=1,
        )
        return False  # unreachable: output_error sys.exits

    import typer

    confirmed = typer.confirm(prompt, default=False)
    if not confirmed:
        # Caller renders the cancelled state.
        output(args, {"cancelled": True}, text="Cancelled.")
    return confirmed


def output_api_error(
    args: Any,
    exc: Exception,
    *,
    hint: Optional[str] = None,
    auth_hint: Optional[str] = None,
    not_found_hint: Optional[str] = None,
) -> None:
    """Render a server-side error and exit with the correct code.

    Maps an exception's HTTP status (carried as ``exc.status_code`` or
    ``exc.response.status_code`` for requests HTTP errors)
    to the per-CONTRIBUTING.md exit-code contract:

    * **401** → exit code 2 ("auth error"). ``auth_hint`` overrides ``hint``
      so we can surface a key-specific suggestion ("check ROBOFLOW_API_KEY"
      etc.) regardless of what the caller passes.
    * **404** → exit code 3 ("not found"). ``not_found_hint`` overrides
      ``hint`` similarly. Useful for resources that may legitimately be
      absent (deleted, mis-typed slug, etc.).
    * **anything else / no status_code attached** → exit code 1 ("error"),
      using ``hint`` verbatim.

    Without this helper every handler had to either string-match the message
    (brittle) or fall back to a single ``exit_code=3`` for both 401 and 404,
    which broke the ``$? == 2`` contract that scripts rely on to decide
    whether to retry vs. re-auth.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        output_error(
            args,
            str(exc),
            hint=auth_hint or hint or "Check that ROBOFLOW_API_KEY is set and not revoked.",
            exit_code=2,
        )
    elif status == 404:
        output_error(args, str(exc), hint=not_found_hint or hint, exit_code=3)
    else:
        output_error(args, str(exc), hint=hint, exit_code=1)


def stub(args: Any) -> None:
    """Placeholder handler for not-yet-implemented commands."""
    output_error(args, "This command is not yet implemented.", hint="Coming soon.", exit_code=1)


@contextlib.contextmanager
def suppress_sdk_output(args: Any = None) -> Iterator[None]:
    """Suppress SDK stdout noise (e.g. 'loading Roboflow workspace...').

    Always active — the SDK's "loading Roboflow workspace..." messages
    are not useful CLI output in any mode.  The CLI controls its own
    output via ``output()`` and ``output_error()``.
    """
    with open(os.devnull, "w", encoding="utf-8") as sink, contextlib.redirect_stdout(sink):
        yield


@contextlib.contextmanager
def sdk_output_to_stderr(args: Any) -> Iterator[None]:
    """Move SDK stdout output to stderr in ``--json`` mode.

    Some SDK calls print progress or status that is worth seeing,
    for example the status URL of a search export, so it is not
    suppressed. With ``--json`` it goes to stderr, so that stdout carries
    only the JSON document written by ``output()``.
    """
    if getattr(args, "json", False):
        with contextlib.redirect_stdout(sys.stderr):
            yield
    else:
        yield


@contextlib.contextmanager
def upload_progress(args: Any) -> Iterator[None]:
    """In JSON mode, replay progress on stderr only after the upload succeeds.

    An upload can fail after printing many per-image results. Keep those off
    the JSON error stream without holding the whole log in memory.
    """
    if not getattr(args, "json", False):
        yield
        return

    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as progress:
        with contextlib.redirect_stdout(progress), contextlib.redirect_stderr(progress):
            yield
        progress.seek(0)
        for line in progress:
            sys.stderr.write(_sanitize_credentials(line))
