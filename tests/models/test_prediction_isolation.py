import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from roboflow.models import classification, keypoint_detection
from roboflow.util.image_utils import open_local_prediction_image


def query(call):
    """Return all query values, including duplicate image parameters."""
    return parse_qs(urlsplit(call.args[0]).query)


class TestPredictionIsolation(unittest.TestCase):
    local = "tests/images/MM2A_46_R_T.png"
    hosted = "https://example.org/image.jpg?a=1&b=2"

    def setUp(self):
        self.response = Mock(status_code=200)
        self.response.json.side_effect = lambda: {"predictions": [], "top": "fish", "confidence": 0.88}

    def test_local_upload_does_not_pick_up_a_hosted_image(self):
        for module, model, first, second in (
            (classification, classification.ClassificationModel("test", "ws/model/1"), {}, {}),
            (
                keypoint_detection,
                keypoint_detection.KeypointDetectionModel("test", "ws/model/1"),
                {"confidence": 80},
                {"confidence": 20},
            ),
            (
                keypoint_detection,
                keypoint_detection.KeypointDetectionModel("test", "ws/model/1"),
                {},
                {"confidence": 20},
            ),
        ):
            ready, release = Event(), Event()

            def pause(path):
                ready.set()
                if not release.wait(10):
                    raise TimeoutError("Local upload not released")
                return open_local_prediction_image(path)

            with (
                self.subTest(model=type(model).__name__, override=first),
                patch.object(module, "open_local_prediction_image", side_effect=pause),
                patch.object(module, "check_image_url", return_value=True),
                patch.object(module.http, "post", return_value=self.response) as post,
                ThreadPoolExecutor(max_workers=1) as pool,
            ):
                upload = pool.submit(model.predict, self.local, **first)
                try:
                    self.assertTrue(ready.wait(10))
                    model.predict(self.hosted, hosted=True, **second)
                finally:
                    release.set()
                upload.result(timeout=10)
                hosted, local = post.call_args_list
                self.assertEqual(query(hosted)["image"], [self.hosted])
                self.assertNotIn("data", hosted.kwargs)
                self.assertNotIn("image", query(local))
                self.assertTrue(local.kwargs["data"])
                if module is keypoint_detection:
                    self.assertEqual(query(local)["confidence"], ["80" if first else "40"])
                    self.assertEqual(query(hosted)["confidence"], ["20"])
                    # An upload without an override must not restore its stale default.
                    model.predict(self.hosted, hosted=True)
                    self.assertEqual(query(post.call_args)["confidence"], ["80" if first else "20"])

    def test_pending_threshold_is_not_a_default_until_the_call_completes(self):
        model = keypoint_detection.KeypointDetectionModel("test", "ws/model/1", confidence=65)
        ready, release = Event(), Event()

        def validate(url):
            if url == self.hosted:
                ready.set()
                if not release.wait(10):
                    raise TimeoutError("Hosted request not released")
            return True

        other = "https://example.org/other.jpg"
        with (
            patch.object(keypoint_detection, "check_image_url", side_effect=validate),
            patch.object(keypoint_detection.http, "post", return_value=self.response) as post,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            pending = pool.submit(model.predict, self.hosted, hosted=True, confidence=0)
            try:
                self.assertTrue(ready.wait(10))
                model.predict(other, hosted=True)
            finally:
                release.set()
            pending.result(timeout=10)
            model.predict(other, hosted=True)
            queries = [query(call) for call in post.call_args_list]
            self.assertEqual([q["image"] for q in queries], [[other], [self.hosted], [other]])
            self.assertEqual([q["confidence"] for q in queries], [["65"], ["0"], ["0"]])

    def test_http_error_preserves_sequential_confidence_override(self):
        model = keypoint_detection.KeypointDetectionModel("test", "ws/model/1")
        with (
            patch.object(keypoint_detection, "check_image_url", return_value=True),
            patch.object(
                keypoint_detection.http, "post", side_effect=[Mock(status_code=503, text="busy"), self.response]
            ) as post,
        ):
            with self.assertRaisesRegex(Exception, "busy"):
                model.predict(self.hosted, hosted=True, confidence=15)
            model.predict(self.local)
            self.assertEqual(query(post.call_args)["confidence"], ["15"])
            self.assertNotIn("image", query(post.call_args))
            self.assertEqual(model.api_url, post.call_args.args[0])
