"""Contract and live feed tests. No camera or hosted job is created."""

import json
import unittest
from unittest.mock import patch

import responses
from requests.exceptions import Timeout

from roboflow.adapters.cloud_streaming import CloudStreamingError
from roboflow.core.workspace import Workspace

API = "https://api.roboflow.eu"
ROOT = f"{API}/demo"
FEED = "https://processor.example.invalid/processor/events/poll?job=job"
GRANT = {"pollUrl": FEED, "accessToken": "results-only", "executionGeneration": 1, "ended": False}
SUBSCRIBE = f"{ROOT}/video-jobs/v1/job/results/subscribe"
BODY = {"workflowUrl": "demo", "autoSize": False}

# Public operation, HTTP method, workspace-relative URL and positional arguments.
OPERATIONS = [
    ("list_cloud_video_sources", "GET", "video-sources/v1", []),
    ("get_cloud_workflow_interface", "GET", "video-sources/v1/workflow-interface?workflowUrl=slug", ["slug"]),
    ("get_cloud_pull_capabilities", "GET", "video-sources/v1/pull/capabilities", []),
    (
        "create_cloud_pull_source",
        "POST",
        "video-sources/v1/pull",
        [{"name": "Dock", "url": "rtsp://camera.example.invalid", "acceptTerms": True}],
    ),
    ("get_cloud_pull_source", "GET", "video-sources/v1/source_id/pull", ["source_id"]),
    ("update_cloud_pull_source", "PATCH", "video-sources/v1/source_id/pull", ["source_id", {"retest": True}]),
    ("create_cloud_temporary_source", "POST", "video-sources/v1/temporary", [{"name": "Preview"}]),
    ("stop_cloud_temporary_source", "POST", "video-sources/v1/source_id/stop-session", ["source_id"]),
    ("preview_cloud_video_source", "POST", "video-sources/v1/source_id/preview", ["source_id", {}]),
    (
        "create_cloud_source_recording",
        "POST",
        "video-sources/v1/source_id/recordings",
        ["source_id", {"durationSeconds": 30}],
    ),
    ("list_cloud_source_recordings", "GET", "video-sources/v1/source_id/recordings", ["source_id"]),
    (
        "get_cloud_source_recording",
        "GET",
        "video-sources/v1/source_id/recordings/recording_id",
        ["source_id", "recording_id"],
    ),
    (
        "cancel_cloud_source_recording",
        "POST",
        "video-sources/v1/source_id/recordings/recording_id/cancel",
        ["source_id", "recording_id"],
    ),
    ("list_cloud_stream_groups", "GET", "video-sources/v1/groups", []),
    ("create_cloud_stream_group", "POST", "video-sources/v1/groups", [{"name": "Dock", "sourceIds": ["camera"]}]),
    ("get_cloud_stream_group", "GET", "video-sources/v1/groups/group_id", ["group_id"]),
    ("rename_cloud_stream_group", "PATCH", "video-sources/v1/groups/group_id", ["group_id", {"name": "Dock 2"}]),
    ("delete_cloud_stream_group", "DELETE", "video-sources/v1/groups/group_id", ["group_id"]),
    (
        "add_cloud_stream_group_sources",
        "POST",
        "video-sources/v1/groups/group_id/sources",
        ["group_id", {"sourceIds": ["camera"]}],
    ),
    (
        "remove_cloud_stream_group_sources",
        "POST",
        "video-sources/v1/groups/group_id/sources/remove",
        ["group_id", {"sourceIds": ["camera"]}],
    ),
    ("create_cloud_stream_group_job", "POST", "video-sources/v1/groups/group_id/jobs", ["group_id", BODY]),
    ("create_cloud_video_job", "POST", "video-sources/v1/source_id/jobs", ["source_id", BODY]),
    ("list_cloud_video_jobs", "GET", "video-jobs/v1", []),
    ("get_cloud_video_job", "GET", "video-jobs/v1/job_id", ["job_id"]),
    ("cancel_cloud_video_job", "POST", "video-jobs/v1/job_id/cancel", ["job_id"]),
    ("set_cloud_video_job_schedule", "PUT", "video-jobs/v1/job_id/schedule", ["job_id", {"schedule": None}]),
    ("hold_cloud_preview_job", "POST", "video-jobs/v1/job_id/hold-preview", ["job_id"]),
    ("watch_cloud_video_job", "POST", "video-jobs/v1/job_id/watch", ["job_id", {"output": "image"}]),
    ("subscribe_cloud_video_job_results", "POST", "video-jobs/v1/job_id/results/subscribe", ["job_id"]),
    ("get_cloud_batch_results", "GET", "video-jobs/v1/job_id/results", ["job_id"]),
]


class CloudStreamingTests(unittest.TestCase):
    def setUp(self):
        region = patch("roboflow.config.API_URL", API)
        region.start()
        self.addCleanup(region.stop)
        mock = responses.RequestsMock()
        mock.start()
        self.addCleanup(mock.stop)
        self.http = mock
        info = {"workspace": {"url": "demo", "projects": [], "name": "Demo"}}
        self.client = Workspace(info, "workspace-key", "demo", None).cloud_streaming

    def test_workspace_contract(self):
        self.assertEqual(len({name for name, *_ in OPERATIONS}), 30)
        for name, method, path, args in OPERATIONS:
            with self.subTest(name=name):
                self.http.add(method, f"{ROOT}/{path}", json={"extra": 7})
                self.assertEqual(getattr(self.client, name)(*args), {"extra": 7})
                request = self.http.calls[-1].request
                self.assertEqual(request.url, f"{ROOT}/{path}")
                self.assertEqual(request.headers["Authorization"], "Bearer workspace-key")
                self.assertIn("roboflow-python/", request.headers["User-Agent"])
                if args and isinstance(args[-1], dict):
                    self.assertEqual(json.loads(request.body), args[-1])
                self.assertEqual(
                    "Idempotency-Key" in request.headers,
                    name
                    in {
                        "create_cloud_pull_source",
                        "create_cloud_temporary_source",
                        "create_cloud_stream_group_job",
                        "create_cloud_video_job",
                    },
                )

    def test_query_and_id_encoding(self):
        self.http.add("GET", f"{ROOT}/video-jobs/v1?activeOnly=false", json={})
        self.http.add("GET", f"{ROOT}/video-sources/v1?includeTemporary=true", json={})
        self.http.add("GET", f"{ROOT}/video-jobs/v1/id%20%23%3F", json={})
        self.client.list_cloud_video_jobs(active_only=False)
        self.client.list_cloud_video_sources(include_temporary=True)
        self.client.get_cloud_video_job("id #?")
        for value in ("", ".", "..", "a/b", "a\\b"):
            with self.assertRaises(ValueError):
                self.client.cancel_cloud_video_job(value)

    def test_request_keys(self):
        self.http.add("POST", f"{ROOT}/video-sources/v1/camera/jobs", json={"job": {"id": "job"}}, status=201)
        for key in (None, None, "stable-key", "stable-key"):
            self.client.create_cloud_video_job("camera", BODY, idempotency_key=key)
        keys = [call.request.headers["Idempotency-Key"] for call in self.http.calls]
        self.assertNotEqual(keys[0], keys[1])
        self.assertEqual(keys[2:], ["stable-key"] * 2)
        with self.assertRaises(ValueError):
            self.client.create_cloud_video_job("camera", BODY, idempotency_key="")

    def test_failure_never_echoes_grant_or_camera_credentials(self):
        for status, body in [(403, "camera-secret"), (200, "invalid"), (200, "[]"), (500, Timeout("camera-secret"))]:
            self.http.add("GET", f"{ROOT}/video-sources/v1", status=status, body=body)
            with self.assertRaises(CloudStreamingError) as ctx:
                self.client.list_cloud_video_sources()
            self.assertNotIn("camera-secret", str(ctx.exception))
            if status == 403:
                self.assertEqual(ctx.exception.status_code, 403)

    @patch("roboflow.core.cloud_streaming.time.sleep")
    def test_live_feed(self, sleep):
        for grant in [{"retryAfterSeconds": 3}, GRANT, GRANT, dict(GRANT, executionGeneration=2), {"ended": True}]:
            self.http.add("POST", SUBSCRIBE, json=grant)
        self.http.add("GET", FEED + "&cursor=1", json={"cursor": 5, "events": [{"a": 4}]})
        self.http.add("GET", FEED + "&cursor=5", status=401)
        self.http.add("GET", FEED + "&cursor=5", json={"cursor": 6, "events": [{"a": 5}]})
        self.http.add("GET", FEED + "&cursor=6", status=404)
        self.http.add("GET", FEED, json={"cursor": 1, "events": [{"a": 0}]})
        self.http.add("GET", FEED + "&cursor=1", status=404)
        self.assertEqual(
            list(self.client.iter_live_results("job", after=0)),
            [
                {"type": "gap", "fromSeq": 1, "toSeq": 3},
                {"type": "result", "seq": 4, "result": {"a": 4}},
                {"type": "result", "seq": 5, "result": {"a": 5}},
                {"type": "result", "seq": 0, "result": {"a": 0}},
            ],
        )
        sleep.assert_any_call(3)
        for call in self.http.calls:
            token = "results-only" if call.request.method == "GET" else "workspace-key"
            self.assertEqual(call.request.headers["Authorization"], f"Bearer {token}")

    def test_feed_requires_https(self):
        self.http.add("POST", SUBSCRIBE, json=dict(GRANT, pollUrl="http://processor.example.invalid"))
        with self.assertRaises(CloudStreamingError):
            next(self.client.iter_live_results("job"))

    def test_reject_redirect(self):
        self.http.add("POST", SUBSCRIBE, status=307, headers={"Location": "https://other.example.invalid"})
        with self.assertRaises(CloudStreamingError) as ctx:
            self.client.subscribe_cloud_video_job_results("job")
        self.assertEqual(ctx.exception.status_code, 307)

    @patch("roboflow.core.cloud_streaming.time.sleep")
    def test_successor_resets_sequence(self, sleep):
        self.http.add("POST", SUBSCRIBE, json={"ended": True, "successorJobId": "new-job"})
        self.http.add("POST", f"{ROOT}/video-jobs/v1/new-job/results/subscribe", json=GRANT)
        self.http.add("GET", FEED, json={"cursor": 1, "events": [{"frame": 0}]})
        self.assertEqual(
            next(self.client.iter_live_results("job", after=200)), {"type": "result", "seq": 0, "result": {"frame": 0}}
        )
        self.assertEqual(self.http.calls[-1].request.url, FEED)
        sleep.assert_called_once_with(1)

    @patch("roboflow.core.cloud_streaming.time.sleep")
    def test_rate_limit_has_bounded_backoff(self, sleep):
        self.http.add("POST", SUBSCRIBE, json=GRANT)
        self.http.add("GET", FEED, status=429)
        with self.assertRaises(CloudStreamingError):
            next(self.client.iter_live_results("job"))
        self.assertEqual(sleep.call_count, 5)
        self.assertTrue(all(args[0][0] >= 5 for args in sleep.call_args_list))

    def test_invalid_results(self):
        with self.assertRaises(ValueError):
            next(self.client.iter_live_results("job", after=-1))
        self.http.add("POST", SUBSCRIBE, json=GRANT)
        self.http.add("GET", FEED, json={"cursor": 0, "events": [{"a": 1}]})
        with self.assertRaises(CloudStreamingError):
            next(self.client.iter_live_results("job"))
