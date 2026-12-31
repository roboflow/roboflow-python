"""Generate and review synthetic data for one project."""

from __future__ import annotations

import base64
import time
from os import PathLike
from typing import Any, Callable, Literal, Mapping, Sequence, TypedDict

from roboflow.adapters import synthetic_batches as api
from roboflow.adapters.rfapi import RoboflowError

PromptFile = str | PathLike[str] | bytes
_MAX_FILE_BYTES = 768 * 1024
_MAX_FILES = 4


class _SelectionOptions(TypedDict, total=False):
    renderer: dict[str, Any]
    libraryIds: list[str]
    references: list[dict[str, Any]]


class SyntheticSelection(_SelectionOptions):
    """Choose source images, optional numbered references and a renderer."""

    imageIds: list[str]


class _RecipeOptions(SyntheticSelection, total=False):
    controls: dict[str, Any]
    variants: list[dict[str, Any]]
    mixTitle: str
    label: str
    resultLabel: str
    object: dict[str, Any]
    objectEdits: list[dict[str, Any]]
    sceneInstruction: str
    sceneHints: dict[str, Any]
    explore: list[Literal["lighting", "viewpoint", "pose", "background"]]
    retryPercent: Literal[25, 50]


class SyntheticRecipe(_RecipeOptions):
    """Keep these fields and the prompt files unchanged when reconnecting to a task."""

    prompt: str
    count: int
    quoteId: str
    requestId: str


class _ChoiceOptions(TypedDict, total=False):
    round: int
    omit: Literal[True]
    labels: list[dict[str, Any]]


class SyntheticChoice(_ChoiceOptions):
    """Choose a version of a preview, optionally omitting it or changing its labels."""

    index: int
    corrected: bool


def _encode_file(file: PromptFile) -> str:
    if isinstance(file, bytes):
        data = file
    elif isinstance(file, (str, PathLike)):
        with open(file, "rb") as stream:
            data = stream.read(_MAX_FILE_BYTES + 1)
    else:
        raise TypeError("Each prompt file must be a local path or bytes")
    if not 0 < len(data) <= _MAX_FILE_BYTES:
        raise ValueError("Each prompt image must be nonempty and at most 768 KiB")
    return base64.b64encode(data).decode("ascii")


def _choice(index: int, corrected: bool, round: int) -> dict[str, Any]:
    if type(index) is not int or index < 0 or type(round) is not int or round < 1:
        raise ValueError("Use a zero-based image index and a positive correction round")
    if not isinstance(corrected, bool):
        raise ValueError("Specify whether to use a correction")
    # The first round is represented by an absent field.
    return {"index": index, "corrected": corrected, **({"round": round} if round > 1 else {})}


class SyntheticBatches:
    """Access synthetic data generation through `project.synthetic_batches`.

    Input dictionaries and responses use API field names. Supply a fresh UUID
    as requestId for each new recipe. Save it before rendering. After a lost
    response, reuse the same credential, inputs, files and correction round.
    The client never resubmits a generation request automatically.
    """

    def __init__(self, api_key: str, project_id: str) -> None:
        self._api_key = api_key
        self._project_id = project_id

    def _post(
        self, action: str, inputs: Mapping[str, Any], *, files: Sequence[PromptFile] | None = None, **options: Any
    ) -> dict[str, Any]:
        if "datasetId" in inputs or "fileHashes" in inputs or "action" in inputs:
            raise ValueError("Omit datasetId, fileHashes and action. The API derives them from the request.")
        body = {"input": inputs, **{key: value for key, value in options.items() if value is not None}}
        if isinstance(files, (str, bytes, PathLike)):
            raise TypeError("Pass a sequence of prompt files, e.g. files=[path]")
        if files:
            if len(files) > _MAX_FILES:
                raise ValueError("Pass at most four prompt images")
            body["files"] = [_encode_file(file) for file in files]
        return api.request(self._api_key, self._project_id, action, body=body)

    def estimate(self, selection: SyntheticSelection) -> dict[str, Any]:
        """Get a quote, available objects and annotation options before rendering."""
        return self._post("estimate", selection)

    def mask(self, selection: SyntheticSelection, *, quote_id: str, image_id: str, index: int) -> dict[str, Any]:
        """Request a mask for a zero-based box in an estimated scene. Returns a matte data URL."""
        return self._post("mask", {**selection, "quoteId": quote_id, "imageId": image_id, "index": index})

    def preview(
        self,
        recipe: SyntheticRecipe,
        *,
        files: Sequence[PromptFile] | None = None,
        propose_variants: bool = True,
    ) -> dict[str, Any]:
        """Request a billable preview. Check for taskId, proposed variants or a clarification."""
        return self._post("preview", recipe, files=files, proposeVariants=propose_variants)

    def correct(
        self,
        recipe: SyntheticRecipe,
        *,
        index: int,
        round: int = 1,
        instructions: str | None = None,
        inherited: str | None = None,
        focus: dict[str, Any] | None = None,
        adjustment: dict[str, Any] | None = None,
        files: Sequence[PromptFile] | None = None,
    ) -> dict[str, Any]:
        """Request one billable preview correction or missing batch image retry.

        Increment round only for an intentional new attempt. Feedback, focus
        and mask adjustments apply to previews only.
        """
        return self._post(
            "correct",
            recipe,
            choice=_choice(index, False, round),
            instructions=instructions,
            inherited=inherited,
            focus=focus,
            adjustment=adjustment,
            files=files,
        )

    def start(
        self,
        recipe: SyntheticRecipe,
        *,
        approved: bool,
        choices: Sequence[SyntheticChoice] | None = None,
        instructions: str | None = None,
        files: Sequence[PromptFile] | None = None,
    ) -> dict[str, Any]:
        """Save accepted previews and generate the remainder after explicit approval.

        Use choices to select corrections, override flagged previews, omit
        accepted images or relabel annotations. This operation can spend credits.
        """
        if approved is not True:
            raise ValueError("Review the previews and costs before calling start with approved=True")
        decisions = None
        if choices is not None:
            decisions = [dict(choice) for choice in choices]
            for decision in decisions:
                if decision.get("round") == 1 and type(decision["round"]) is int:
                    del decision["round"]
        return self._post("start", recipe, choices=decisions, instructions=instructions, files=files)

    def keep(
        self,
        recipe: SyntheticRecipe,
        *,
        index: int,
        corrected: bool,
        round: int = 1,
        files: Sequence[PromptFile] | None = None,
    ) -> dict[str, Any]:
        """Save a flagged image or correction from a non-preview batch slot."""
        if not corrected and round != 1:
            raise ValueError("Select a corrected image to specify a later round")
        return self._post("keep", recipe, choice=_choice(index, corrected, round), files=files)

    def status(self, task_id: str) -> dict[str, Any]:
        """Get task progress and, when finished, its result or error."""
        task = api.request(self._api_key, self._project_id, task_id)
        if task.get("taskId") != task_id or not isinstance(task.get("status"), str):
            raise RoboflowError("Expected a status for the requested synthetic batch task")
        return task

    def wait(
        self,
        task_id: str,
        *,
        interval: float = 4.0,
        timeout: float = 1800.0,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Poll one task and return its completed or failed status, including the final update.

        A timeout stops polling only. Use status or wait again to reconnect.
        A completed start task may still have pending generation work.
        """
        if interval <= 0 or timeout <= 0:
            raise ValueError("Polling interval and timeout must be positive")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            task = self.status(task_id)
            if on_update:
                on_update(task)
            if task["status"] in {"completed", "failed"}:
                return task
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(interval, remaining))
        raise TimeoutError(f"Timed out waiting for synthetic batch task {task_id}")

    def resume(self, request_id: str) -> dict[str, Any]:
        """Read batch totals, items, corrections and pending tasks after start completes."""
        return self._post("resume", {"requestId": request_id})
