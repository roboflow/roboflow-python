"""Python interface to reusable Workflow blocks, private drafts, tests and releases."""

from __future__ import annotations

from typing import Any, Dict, Optional

from requests.exceptions import RequestException, Timeout

from roboflow.adapters import customblocksapi as api
from roboflow.adapters.rfapi import RoboflowError


class CustomBlocks:
    """Use workspace.custom_blocks(). Write methods accept the REST JSON body unchanged.

    Get the current revision before editing. A workspace API key owns its own
    private drafts. Use the same credential throughout a draft's lifecycle.
    """

    def __init__(self, api_key: str, workspace_url: str):
        self._key = api_key
        self._workspace = workspace_url

    def list(self, *, published_only: bool = False, archived_only: bool = False) -> Dict[str, Any]:
        """List visible blocks. Optional published_only or archived_only boolean."""
        return api.request(
            self._key, self._workspace, params={"publishedOnly": published_only, "archivedOnly": archived_only}
        )

    def access(self, *, folder_id: Optional[str] = None) -> Dict[str, Any]:
        """Check this credential's permissions in the workspace library or a specific folder."""
        return api.request(self._key, self._workspace, suffix="/access", params={"folderId": folder_id})

    def sources(self) -> Dict[str, Any]:
        """List eligible Workflows and inline Python steps for promotion."""
        return api.request(self._key, self._workspace, suffix="/sources")

    def get(self, block_id: str, *, version: Optional[int] = None) -> Dict[str, Any]:
        """Read the current draft or latest release. Specify version for a pinned Workflow definition."""
        return api.request(self._key, self._workspace, block_id=block_id, params={"version": version})

    def usage(self, block_id: str) -> Dict[str, Any]:
        """List saved and deployed Workflow pins and local modifications."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/usage")

    def history(self, block_id: str, *, output_version: Optional[int] = None) -> Dict[str, Any]:
        """Read check reports. Set output_version to include saved outputs for a proposed or published version."""
        return api.request(
            self._key, self._workspace, block_id=block_id, suffix="/checks", params={"outputVersion": output_version}
        )

    def save_draft(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Create or update a private draft with definition, expectedVersion, expectedDraftId and
        optional folderId or sourceWorkflowId. Promotion inherits the source folder."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/draft", body=body)

    def discard_draft(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Delete a private draft with expectedVersion and expectedDraftId. Also deletes tests for
        a never-published block."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/discard", body=body)

    def publish(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Publish the reviewed draft with definition, expectedVersion, expectedDraftId, optional
        checkId, changeNote and acknowledged."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/publish", body=body)

    def move(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Move a published block with expectedVersion, expectedFolderId and folderId.

        Pass None for the workspace library. Releases and shared tests move together.
        Existing Workflow pins retain their embedded code.
        """
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/move", body=body)

    def archive(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Archive a published block at expectedVersion. Existing pins keep working."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/archive", body=body)

    def restore(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Restore the block with expectedVersion and expectedArchivedAt."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/restore", body=body)

    def list_tests(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Read tests and inputs visible at version and draftId. Includes saved media."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/tests/list", body=body)

    def create_tests(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Add one to five cases with version, draftId, shared and tests."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/tests", body=body)

    def save_test(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Save one test, including captured frames or approved baselines, with version, draftId,
        shared, expectedRevision and test."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/tests/save", body=body)

    def remove_test(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Remove a case with version, draftId, shared, testId and expectedRevision."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/tests/remove", body=body)

    def list_runs(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """List shared runs for a release or private draft runs. Set includeOutputs to read saved results."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/runs/list", body=body)

    def _run_suite(self, block_id: str, suffix: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Execute each single-use page once, preserving the caller's revision and case selection."""
        results = []
        payload = body
        for _ in range(50):  # At most 50 cases, with at least one case per page.
            try:
                page = api.request(self._key, self._workspace, block_id=block_id, suffix=suffix, body=payload)
            except (RoboflowError, RequestException) as error:
                if "continuation" not in payload:
                    if isinstance(error, Timeout):
                        raise RoboflowError(
                            "The test request timed out. Serverless may have run cases. "
                            "Check history before retrying. Repeating cases uses credits."
                        ) from error
                    raise
                reason = str(error) if isinstance(error, RoboflowError) else "No response from the test service."
                raise RoboflowError(
                    f"{reason} Earlier pages ran on Serverless. Only completed suites appear in history. "
                    "Restarting repeats those cases and uses credits.",
                    status_code=error.status_code if isinstance(error, RoboflowError) else None,
                ) from error
            if suffix == "/runs":
                results.extend(page.get("results", []))
            if "continuation" not in page:
                if suffix == "/runs":
                    page["results"] = results
                return page
            payload = {**body, "continuation": page["continuation"]}
        raise ValueError("Too many test pages. Restarting repeats earlier cases and uses Serverless credits.")

    def run_tests(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Run saved tests on Serverless with version, draftId and optional testIds.

        History saves eligible outputs automatically. Set includeOutputs to also return
        actual values in this response."""
        return self._run_suite(block_id, "/runs", body)

    def check(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Check all visible cases on Serverless for version and draftId before publishing.

        Review the returned checkId and cases. To see saved outputs before publication,
        call history with output_version set to the report’s version."""
        return self._run_suite(block_id, "/checks", body)

    def review_images(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Ask Agent to select or compare inline images with version 0, draftId, intent and
        preview. Requires Agent access."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/review-images", body=body)

    def plan_upgrade(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Build a candidate from a Workflow specification, fromVersion, toVersion and stepNames
        for Evals without changing the Workflow."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/plan-upgrade", body=body)

    def preview(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Run with direct or Workflow inputs and return outputs and test capture fields."""
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/preview", body=body)

    def preview_video(self, block_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Sample an accessible Asset Library video at 4 fps and run a saved revision on Serverless.

        Provide version, draftId, other inputs, and video with videoId, startMs, durationSeconds
        (1 to 5) and inputName. Supply source to run upstream Workflow steps before the block.
        """
        return api.request(self._key, self._workspace, block_id=block_id, suffix="/preview-video", body=body)
