"""Exercise the public SDK through the HTTP boundary without submitting paid jobs."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import responses
from requests.exceptions import Timeout

from roboflow.adapters.rfapi import RoboflowError
from roboflow.config import API_URL
from roboflow.core.synthetic_batches import SyntheticBatches
from roboflow.util.http import USER_AGENT
from tests import PROJECT_NAME, ROBOFLOW_API_KEY, WORKSPACE_NAME, RoboflowTest

URL = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/synthetic-batches"
REQUEST_ID = "00000000-0000-4000-8000-000000000001"
QUOTE_ID = "a" * 64
TASK_ID = "synthetic-" + "b" * 64
RECIPE = {
    "imageIds": ["photo"],
    "prompt": "Make the scene rainy",
    "quoteId": QUOTE_ID,
    "requestId": REQUEST_ID,
    "count": 9,
}


class TestSyntheticBatches(RoboflowTest):
    def setUp(self):
        super().setUp()
        self.batches = self.project.synthetic_batches

    def assert_post(self, action, **expected):
        request = responses.calls[-1].request
        self.assertEqual(request.url, f"{URL}/{action}")
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.headers["Authorization"], f"Bearer {ROBOFLOW_API_KEY}")
        self.assertEqual(request.headers["User-Agent"], USER_AGENT)
        self.assertEqual(json.loads(request.body), expected)

    def test_estimate_and_request_mask_from_a_scene(self):
        selection = {
            "imageIds": ["photo", "ref"],
            "libraryIds": ["ref"],
            "references": [{"imageId": "ref", "number": 1}],
        }
        quote = {"quoteId": QUOTE_ID, "creditsPerImage": 1, "scenes": [{"imageId": "photo", "boxes": [{}]}]}
        responses.post(f"{URL}/estimate", json=quote)
        responses.post(f"{URL}/mask", json={"matte": "data:image/png;base64,AA=="})
        result = self.batches.estimate(selection)
        self.assertEqual(result, quote)
        self.assert_post("estimate", input=selection)
        mask = self.batches.mask(selection, quote_id=result["quoteId"], image_id="photo", index=0)
        self.assertIn("matte", mask)
        self.assert_post("mask", input={**selection, "quoteId": QUOTE_ID, "imageId": "photo", "index": 0})
        self.assertNotIn("index", selection)

    def test_preview_leaves_clarifications_and_variant_decisions_to_the_caller(self):
        for reply in (
            {"clarification": "outcomes"},
            {"clarification": "references", "options": [{"name": "Front"}, {"name": "Back"}]},
            {"variants": [{"name": "Cloudy"}, {"name": "Sunny"}], "mixTitle": "Weather variations"},
        ):
            responses.post(f"{URL}/preview", json=reply)
        for expected in ("outcomes", "references", "variants"):
            result = self.batches.preview(RECIPE)
            self.assertEqual(result.get("clarification", "variants"), expected)
            self.assert_post("preview", input=RECIPE, proposeVariants=True)
        self.assertEqual(len(result["variants"]), 2)
        self.assertEqual(result["mixTitle"], "Weather variations")

    def test_same_files_and_recipe_on_preview_correction_approval_and_keep(self):
        recipe = {**RECIPE, "prompt": "Add rain as in @file1 and @file2", "explore": ["lighting"]}
        encoded = [base64.b64encode(raw).decode("ascii") for raw in (b"first", b"second")]
        for action in ("preview", "correct", "start", "keep"):
            responses.post(f"{URL}/{action}", json={"taskId": TASK_ID})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "first.jpg"
            path.write_bytes(b"first")
            files = [path, b"second"]
            preview = self.batches.preview(recipe, files=files, propose_variants=False)
            self.assertEqual(preview["taskId"], TASK_ID)
            self.assert_post("preview", input=recipe, files=encoded, proposeVariants=False)
            feedback = {
                "focus": {"subject": "target", "first": False},
                "instructions": "More rain",
                "inherited": "At dusk",
            }
            self.batches.correct(recipe, index=1, round=2, files=files, **feedback)
            self.assert_post(
                "correct", input=recipe, choice={"index": 1, "corrected": False, "round": 2}, files=encoded, **feedback
            )
            choices = [
                {"index": 0, "corrected": False, "omit": True},
                {"index": 1, "corrected": True, "round": 2, "labels": [{"subject": "target", "label": "car"}]},
            ]
            self.batches.start(recipe, approved=True, choices=choices, instructions="At dusk", files=files)
            self.assert_post("start", input=recipe, files=encoded, choices=choices, instructions="At dusk")
            self.batches.keep(recipe, index=5, corrected=True, round=2, files=files)
            self.assert_post("keep", input=recipe, files=encoded, choice={"index": 5, "corrected": True, "round": 2})
        self.assertNotIn("fileHashes", recipe)

    def test_first_correction_round_is_implicit(self):
        responses.post(f"{URL}/correct", json={"taskId": TASK_ID})
        adjustment = {"expansion": -2, "softness": 1.5}
        self.batches.correct(RECIPE, index=0, adjustment=adjustment)
        self.assert_post("correct", input=RECIPE, choice={"index": 0, "corrected": False}, adjustment=adjustment)
        self.batches.correct(RECIPE, index=7)
        self.assert_post("correct", input=RECIPE, choice={"index": 7, "corrected": False})
        responses.post(f"{URL}/keep", json={"taskId": TASK_ID})
        self.batches.keep(RECIPE, index=7, corrected=False)
        self.assert_post("keep", input=RECIPE, choice={"index": 7, "corrected": False})

    def test_start_omits_first_round_without_altering_caller_choices(self):
        responses.post(f"{URL}/start", json={"taskId": TASK_ID})
        choices = [{"index": 0, "corrected": True, "round": 1}]
        self.batches.start(RECIPE, approved=True, choices=choices)
        self.assert_post("start", input=RECIPE, choices=[{"index": 0, "corrected": True}])
        self.assertEqual(choices[0]["round"], 1)

    def test_approval_must_be_explicit(self):
        before = len(responses.calls)
        with self.assertRaises(TypeError):
            self.batches.start(RECIPE)
        for approval in (False, "true", 1, None):
            with self.assertRaisesRegex(ValueError, "approved=True"):
                self.batches.start(RECIPE, approved=approval)
        self.assertEqual(len(responses.calls), before)

    def test_uncertain_start_is_not_retried_until_caller_replays_exact_request(self):
        responses.post(f"{URL}/start", body=Timeout(ROBOFLOW_API_KEY))
        responses.post(f"{URL}/start", json={"taskId": TASK_ID})
        before = len(responses.calls)
        with self.assertRaises(RoboflowError) as raised:
            self.batches.start(RECIPE, approved=True)
        self.assertNotIn(ROBOFLOW_API_KEY, str(raised.exception))
        self.assertEqual(len(responses.calls), before + 1)
        self.assert_post("start", input=RECIPE)
        self.assertEqual(self.batches.start(RECIPE, approved=True), {"taskId": TASK_ID})
        self.assertEqual(responses.calls[-2].request.body, responses.calls[-1].request.body)

    @patch("roboflow.core.synthetic_batches.time.sleep")
    def test_poll_start_and_resume_pending_work(self, sleep):
        running = {"taskId": TASK_ID, "status": "running", "progress": {"current": 2, "total": 9}}
        complete = {"taskId": TASK_ID, "status": "completed", "result": {"batchId": "batch", "saved": 3}}
        for task in (running, complete):
            responses.get(f"{URL}/tasks/{TASK_ID}", json=task)
        updates = []
        self.assertEqual(self.batches.wait(TASK_ID, on_update=updates.append), complete)
        self.assertEqual(updates, [running, complete])
        sleep.assert_called_once()
        self.assertEqual(responses.calls[-1].request.headers["Authorization"], f"Bearer {ROBOFLOW_API_KEY}")
        state = {"batch": complete["result"], "items": {"0": {"status": "saved"}}, "pending": [{"taskId": "next"}]}
        responses.post(f"{URL}/resume", json=state)
        self.assertEqual(self.batches.resume(REQUEST_ID), state)
        self.assert_post("resume", input={"requestId": REQUEST_ID})

    def test_wait_returns_failure_and_timeout_leaves_task_available(self):
        responses.get(f"{URL}/tasks/{TASK_ID}", json={"taskId": TASK_ID, "status": "running"})
        failure = {"taskId": TASK_ID, "status": "failed", "error": "Could not generate"}
        responses.get(f"{URL}/tasks/{TASK_ID}", json=failure)
        with patch("roboflow.core.synthetic_batches.time") as clock:
            clock.monotonic.side_effect = [0, 0, 0, 1]
            with self.assertRaises(TimeoutError):
                self.batches.wait(TASK_ID, interval=4, timeout=1)
            clock.sleep.assert_called_once_with(1)
        self.assertEqual(self.batches.wait(TASK_ID), failure)

    def test_reject_path_injection_and_invalid_files_before_sending(self):
        before = len(responses.calls)
        for value in ("", "..", "foo/bar", "one?key=x", "%2e%2e", "foo#bar", "https://example.test"):
            with self.assertRaises(ValueError):
                self.batches.status(value)
            with self.assertRaises(ValueError):
                SyntheticBatches("secret", f"demo/{value}").estimate({"imageIds": []})
        for files in (b"bytes", "path", [b""], [b"x" * (768 * 1024 + 1)], [b"x"] * 5):
            with self.assertRaises((TypeError, ValueError)):
                self.batches.preview(RECIPE, files=files)
        for key in ("action", "datasetId", "fileHashes"):
            with self.assertRaises(ValueError):
                self.batches.preview({**RECIPE, key: "ignored"})
        self.assertEqual(len(responses.calls), before)

    def test_safe_http_errors_and_unexpected_responses(self):
        url = f"{URL}/preview"
        responses.post(url, json={"error": {"message": f"Stale quote {ROBOFLOW_API_KEY}"}}, status=409)
        with self.assertRaisesRegex(RoboflowError, "Stale quote") as raised:
            self.batches.preview(RECIPE)
        self.assertEqual(raised.exception.status_code, 409)
        self.assertNotIn(ROBOFLOW_API_KEY, str(raised.exception))
        responses.post(url, headers={"Location": "https://example.test"}, status=307)
        responses.post(url, body="private upstream HTML", status=500)
        responses.post(url, body="not JSON")
        responses.post(url, json=[])
        for status in (307, 500, 200, 200):
            with self.assertRaises(RoboflowError) as raised:
                self.batches.preview(RECIPE)
            self.assertEqual(raised.exception.status_code, status)
            self.assertNotIn("private upstream", str(raised.exception))
