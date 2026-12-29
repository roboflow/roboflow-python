"""Workspace Cloud Streaming API for camera sources, recordings and metered jobs."""

from __future__ import annotations

import time
from typing import Any, Iterator

from roboflow.adapters.cloud_streaming import (
    CloudStreamingError,
    poll_results,
    request_key,
    segment,
    workspace_request,
)


class CloudStreamingClient:
    """Access the public v1 API through workspace.cloud_streaming.

    Requests and responses use the HTTP API's field names. For operations accepting
    idempotency_key, the SDK generates one per call unless you supply it yourself.
    To safely retry a lost response, supply the same key and body on every attempt.
    """

    def __init__(self, api_key: str, workspace: str) -> None:
        self._api_key = api_key
        self.workspace = workspace

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        return workspace_request(self._api_key, self.workspace, method, path, **kwargs)

    def list_cloud_video_sources(self, *, include_temporary: bool | None = None) -> dict[str, Any]:
        """List Cloud Streaming sources."""
        return self._call(
            "GET",
            "video-sources/v1",
            params={"includeTemporary": str(include_temporary).lower()} if include_temporary is not None else None,
        )

    def get_cloud_workflow_interface(self, workflow_url: str) -> dict[str, Any]:
        """Inspect a Workflow interface."""
        return self._call("GET", "video-sources/v1/workflow-interface", params={"workflowUrl": workflow_url})

    def get_cloud_pull_capabilities(self) -> dict[str, Any]:
        """Check whether cameras can be added by URL."""
        return self._call("GET", "video-sources/v1/pull/capabilities")

    def create_cloud_pull_source(self, body: dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        """Add an internet-reachable camera by URL with name, url and acceptTerms."""
        return self._call("POST", "video-sources/v1/pull", body=body, idempotency_key=request_key(idempotency_key))

    def get_cloud_pull_source(self, source_id: str) -> dict[str, Any]:
        """Get a camera added by URL."""
        return self._call("GET", f"video-sources/v1/{segment(source_id)}/pull")

    def update_cloud_pull_source(self, source_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Edit or retest a camera added by URL."""
        return self._call("PATCH", f"video-sources/v1/{segment(source_id)}/pull", body=body)

    def create_cloud_temporary_source(
        self, body: dict[str, Any] | None = None, *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Allocate a WHIP publishing session. Keep its returned grant private."""
        return self._call(
            "POST",
            "video-sources/v1/temporary",
            body=body if body is not None else {},
            idempotency_key=request_key(idempotency_key),
        )

    def stop_cloud_temporary_source(self, source_id: str) -> dict[str, Any]:
        """End a temporary source session."""
        return self._call("POST", f"video-sources/v1/{segment(source_id)}/stop-session")

    def preview_cloud_video_source(self, source_id: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Preview raw source video."""
        return self._call(
            "POST", f"video-sources/v1/{segment(source_id)}/preview", body=body if body is not None else {}
        )

    def create_cloud_source_recording(self, source_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Record raw source video for durationSeconds (1 to 900) in the Asset Library."""
        return self._call("POST", f"video-sources/v1/{segment(source_id)}/recordings", body=body)

    def list_cloud_source_recordings(self, source_id: str) -> dict[str, Any]:
        """List source recordings."""
        return self._call("GET", f"video-sources/v1/{segment(source_id)}/recordings")

    def get_cloud_source_recording(self, source_id: str, recording_id: str) -> dict[str, Any]:
        """Get a source recording."""
        return self._call("GET", f"video-sources/v1/{segment(source_id)}/recordings/{segment(recording_id)}")

    def cancel_cloud_source_recording(self, source_id: str, recording_id: str) -> dict[str, Any]:
        """Cancel a source recording."""
        return self._call("POST", f"video-sources/v1/{segment(source_id)}/recordings/{segment(recording_id)}/cancel")

    def list_cloud_stream_groups(self) -> dict[str, Any]:
        """List stream groups."""
        return self._call("GET", "video-sources/v1/groups")

    def create_cloud_stream_group(self, body: dict[str, Any]) -> dict[str, Any]:
        """Create a stream group."""
        return self._call("POST", "video-sources/v1/groups", body=body)

    def get_cloud_stream_group(self, group_id: str) -> dict[str, Any]:
        """Get a stream group."""
        return self._call("GET", f"video-sources/v1/groups/{segment(group_id)}")

    def rename_cloud_stream_group(self, group_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Rename a stream group."""
        return self._call("PATCH", f"video-sources/v1/groups/{segment(group_id)}", body=body)

    def delete_cloud_stream_group(self, group_id: str) -> dict[str, Any]:
        """Delete a stream group."""
        return self._call("DELETE", f"video-sources/v1/groups/{segment(group_id)}")

    def add_cloud_stream_group_sources(self, group_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Add sources to a stream group."""
        return self._call("POST", f"video-sources/v1/groups/{segment(group_id)}/sources", body=body)

    def remove_cloud_stream_group_sources(self, group_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Remove sources from a stream group."""
        return self._call("POST", f"video-sources/v1/groups/{segment(group_id)}/sources/remove", body=body)

    def create_cloud_stream_group_job(
        self, group_id: str, body: dict[str, Any], *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Start a metered job across the cameras in a stream group."""
        return self._call(
            "POST",
            f"video-sources/v1/groups/{segment(group_id)}/jobs",
            body=body,
            idempotency_key=request_key(idempotency_key),
        )

    def create_cloud_video_job(
        self, source_id: str, body: dict[str, Any], *, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Start a metered job with a Workflow or model on a source."""
        return self._call(
            "POST",
            f"video-sources/v1/{segment(source_id)}/jobs",
            body=body,
            idempotency_key=request_key(idempotency_key),
        )

    def list_cloud_video_jobs(self, *, active_only: bool | None = None) -> dict[str, Any]:
        """List Workflow jobs."""
        return self._call(
            "GET", "video-jobs/v1", params={"activeOnly": str(active_only).lower()} if active_only is not None else None
        )

    def get_cloud_video_job(self, job_id: str) -> dict[str, Any]:
        """Get a Workflow job."""
        return self._call("GET", f"video-jobs/v1/{segment(job_id)}")

    def cancel_cloud_video_job(self, job_id: str) -> dict[str, Any]:
        """Stop a Workflow job."""
        return self._call("POST", f"video-jobs/v1/{segment(job_id)}/cancel")

    def set_cloud_video_job_schedule(self, job_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Set weekly processing windows or pass {"schedule": None} to clear them."""
        return self._call("PUT", f"video-jobs/v1/{segment(job_id)}/schedule", body=body)

    def hold_cloud_preview_job(self, job_id: str) -> dict[str, Any]:
        """Renew a temporary preview owner lease independently of the video watch lease."""
        return self._call("POST", f"video-jobs/v1/{segment(job_id)}/hold-preview")

    def watch_cloud_video_job(self, job_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Request a private playback grant for an image output. Renew every 30 seconds."""
        return self._call("POST", f"video-jobs/v1/{segment(job_id)}/watch", body=body)

    def subscribe_cloud_video_job_results(self, job_id: str) -> dict[str, Any]:
        """Get a live feed grant, retry delay or ended status. Keep the grant private."""
        return self._call("POST", f"video-jobs/v1/{segment(job_id)}/results/subscribe")

    def get_cloud_batch_results(self, job_id: str) -> dict[str, Any]:
        """Get signed URLs for completed file results."""
        return self._call("GET", f"video-jobs/v1/{segment(job_id)}/results")

    def iter_live_results(self, job_id: str, *, after: int | None = None) -> Iterator[dict[str, Any]]:
        """Read live result and gap envelopes until the job and its successors end.

        Start at the feed's recent tail or resume after the last received sequence
        number. Polling uses a short-lived token, refreshed on expiry. A restart
        resets sequence numbering. Stop iteration to disconnect. This never starts
        a new job, renews a preview lease or stops processing.
        """
        if after is not None and (type(after) is not int or after < 0):
            raise ValueError("after must be a nonnegative sequence number")
        cursor = None if after is None else after + 1
        generation = None
        failures = 0
        while True:
            grant = self.subscribe_cloud_video_job_results(job_id)
            if grant.get("ended"):
                successor = grant.get("successorJobId")
                if not successor:
                    return
                job_id = successor
                cursor = generation = None
                failures = 0
                time.sleep(1)
                continue
            if grant.get("retryAfterSeconds"):
                time.sleep(max(1, grant["retryAfterSeconds"]))
                continue
            if generation is not None and generation != grant.get("executionGeneration"):
                cursor = None
            generation = grant.get("executionGeneration")
            while True:
                try:
                    next_cursor, events = poll_results(grant, cursor)
                except CloudStreamingError as error:
                    # An ended job, expired token or new execution can invalidate a feed.
                    if error.status_code not in (401, 403, 404, 429, 502, 503, 504) or failures >= 5:
                        raise
                    time.sleep(max(5 if error.status_code == 429 else 1, 2**failures))
                    failures += 1
                    break
                failures = 0
                first = next_cursor - len(events)
                if cursor is not None and first > cursor:
                    yield {"type": "gap", "fromSeq": cursor, "toSeq": first - 1}
                for seq, event in enumerate(events, start=first):
                    yield {"type": "result", "seq": seq, "result": event}
                cursor = next_cursor
                time.sleep(1)
