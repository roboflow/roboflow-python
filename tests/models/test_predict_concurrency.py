import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from roboflow.models import object_detection
from roboflow.models.object_detection import ObjectDetectionModel
from roboflow.util.prediction import PredictionGroup


class TestConcurrentPredict(unittest.TestCase):
    def setUp(self):
        self.model = ObjectDetectionModel("test", "workspace/model/1")
        self.url = "https://example.org/frame.jpg"
        self.response = Mock(content=b"jpeg")
        self.response.json.side_effect = lambda: {"predictions": []}

    def test_local_upload_keeps_its_options_while_hosted_call_finishes(self):
        import numpy as np

        ready, release = Event(), Event()

        def encode(*args, **kwargs):
            ready.set()
            if not release.wait(10):
                raise TimeoutError("Local upload not released")
            return True, np.array([1, 2, 3], dtype=np.uint8)

        with (
            patch("cv2.imencode", side_effect=encode),
            patch.object(object_detection.http, "post", return_value=self.response) as post,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            frame = np.zeros((2, 3, 3), dtype=np.uint8)
            first = pool.submit(self.model.predict, frame, confidence=80, classes="cat", format="json")
            try:
                self.assertTrue(ready.wait(10))
                second = self.model.predict(self.url, hosted=True, confidence=20, classes="dog", format="image")
            finally:
                release.set()
            group = first.result(timeout=10)

        self.assertEqual(second, b"jpeg")
        self.assertIsInstance(group, PredictionGroup)
        remote, local = post.call_args_list
        query = parse_qs(urlsplit(remote.args[0]).query)
        self.assertEqual(query["image"], [self.url])
        self.assertEqual(query["confidence"], ["20"])
        self.assertEqual(query["classes"], ["dog"])
        self.assertEqual(query["format"], ["image"])
        query = parse_qs(urlsplit(local.args[0]).query)
        self.assertNotIn("image", query)
        self.assertEqual(query["confidence"], ["80"])
        self.assertEqual(query["classes"], ["cat"])
        self.assertEqual(query["format"], ["json"])
        self.assertEqual(local.kwargs["data"], "AQID")

    def test_pending_hosted_call_does_not_change_another_calls_defaults(self):
        ready, release = Event(), Event()

        def wait_for_response(url):
            if not ready.is_set():
                ready.set()
                if not release.wait(10):
                    raise TimeoutError("Hosted response not released")
            return self.response

        with (
            patch.object(object_detection.http, "post", side_effect=wait_for_response) as post,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            first = pool.submit(self.model.predict, self.url, hosted=True, format="image", classes="cat")
            try:
                self.assertTrue(ready.wait(10))
                second = self.model.predict("https://example.org/other.jpg", hosted=True)
            finally:
                release.set()
            self.assertEqual(first.result(timeout=10), b"jpeg")
            self.assertIsInstance(second, PredictionGroup)
            query = parse_qs(urlsplit(post.call_args.args[0]).query)
            self.assertNotIn("classes", query)
            self.assertEqual(query["format"], ["json"])
            # Completed calls still set defaults for later predictions.
            self.assertEqual(self.model.predict(self.url, hosted=True), b"jpeg")
            self.assertEqual(parse_qs(urlsplit(post.call_args.args[0]).query)["classes"], ["cat"])

    def test_http_failure_keeps_sequential_options(self):
        from requests import HTTPError

        self.response.raise_for_status.side_effect = [HTTPError("failed"), None]
        with patch.object(object_detection.http, "post", return_value=self.response) as post:
            with self.assertRaises(HTTPError):
                self.model.predict(self.url, hosted=True, format="image", classes="car")
            self.assertEqual(self.model.predict(self.url, hosted=True), b"jpeg")
            self.assertEqual(post.call_count, 2)
            self.assertEqual(parse_qs(urlsplit(self.model.api_url).query)["classes"], ["car"])
