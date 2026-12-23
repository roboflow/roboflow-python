import concurrent.futures
import json
import os
import threading
import unittest
import urllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import mock_open, patch

import responses

from roboflow.adapters.rfapi import (
    RoboflowError,
    _save_annotation_url,
    create_training_v2,
    delete_version_training,
    get_project,
    get_train_recipe,
    get_training,
    list_trainings_for_version,
    resolve_version_training_id,
    restore_trash_item,
    save_annotation,
    upload_image,
)
from roboflow.config import API_URL, DEFAULT_BATCH_NAME


class TestUploadImage(unittest.TestCase):
    API_KEY = "test_api_key"
    PROJECT_URL = "test_project"
    SEQUENCE_NUMBER = 1
    SEQUENCE_SIZE = 10
    TAG_NAMES_LOCAL = ["lonely-tag"]
    TAG_NAMES_HOSTED = ["tag1", "tag2"]
    IMAGE_PATH_LOCAL = "test_image.jpg"
    IMAGE_PATH_HOSTED = "http://example.com/test_image.jpg"
    IMAGE_NAME_HOSTED = os.path.basename(IMAGE_PATH_HOSTED)

    @responses.activate
    @patch("roboflow.adapters.rfapi.open", new_callable=mock_open, read_data=b"image_data")
    def test_upload_image_local(self, _mock_file):
        scenarios = [
            {
                "desc": "with batch_name",
                "batch_name": "My personal batch",
                "expected_url": (
                    f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
                    f"api_key={self.API_KEY}&batch=My%20personal%20batch"
                    f"&sequence_number=1&sequence_size=10&tag=lonely-tag"
                ),
            },
            {
                "desc": "without batch_name",
                "expected_url": (
                    f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
                    f"api_key={self.API_KEY}&batch={urllib.parse.quote_plus(DEFAULT_BATCH_NAME)}"
                    f"&sequence_number=1&sequence_size=10&tag=lonely-tag"
                ),
            },
            {
                "desc": "without batch_name",
                "batch_name": None,
                "expected_url": (
                    f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
                    f"api_key={self.API_KEY}&batch={urllib.parse.quote_plus(DEFAULT_BATCH_NAME)}"
                    f"&sequence_number=1&sequence_size=10&tag=lonely-tag"
                ),
            },
        ]

        for scenario in scenarios:
            with self.subTest(scenario=scenario["desc"]):
                self._reset_responses()
                responses.add(responses.POST, scenario["expected_url"], json={"success": True}, status=200)

                upload_image_payload = {
                    "sequence_number": self.SEQUENCE_NUMBER,
                    "sequence_size": self.SEQUENCE_SIZE,
                    "tag_names": self.TAG_NAMES_LOCAL,
                }

                if "batch_name" in scenario:
                    upload_image_payload["batch_name"] = scenario["batch_name"]

                result = upload_image(self.API_KEY, self.PROJECT_URL, self.IMAGE_PATH_LOCAL, **upload_image_payload)
                self.assertTrue(result["success"], msg=f"Failed in scenario: {scenario['desc']}")

    @responses.activate
    def test_upload_image_hosted(self):
        scenarios = [
            {
                "desc": "with batch_name",
                "batch_name": "My batch",
                "expected_url": (
                    f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
                    f"api_key={self.API_KEY}&name={self.IMAGE_NAME_HOSTED}"
                    f"&split=train&image={urllib.parse.quote_plus(self.IMAGE_PATH_HOSTED)}"
                    f"&batch=My%20batch&tag=tag1&tag=tag2"
                ),
            },
            {
                "desc": "without batch_name",
                "expected_url": (
                    f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
                    f"api_key={self.API_KEY}&batch={urllib.parse.quote_plus(DEFAULT_BATCH_NAME)}"
                    f"&name={self.IMAGE_NAME_HOSTED}&split=train"
                    f"&image={urllib.parse.quote_plus(self.IMAGE_PATH_HOSTED)}&tag=tag1&tag=tag2"
                ),
            },
            {
                "desc": "without batch_name",
                "batch_name": None,
                "expected_url": (
                    f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
                    f"api_key={self.API_KEY}&name={self.IMAGE_NAME_HOSTED}"
                    f"&split=train&image={urllib.parse.quote_plus(self.IMAGE_PATH_HOSTED)}"
                    f"&batch={urllib.parse.quote_plus(DEFAULT_BATCH_NAME)}&tag=tag1&tag=tag2"
                ),
            },
        ]

        for scenario in scenarios:
            with self.subTest(scenario=scenario["desc"]):
                self._reset_responses()
                responses.add(responses.POST, scenario["expected_url"], json={"success": True}, status=200)

                upload_image_payload = {
                    "hosted_image": True,
                    "tag_names": self.TAG_NAMES_HOSTED,
                }

                if "batch_name" in scenario:
                    upload_image_payload["batch_name"] = scenario["batch_name"]

                result = upload_image(self.API_KEY, self.PROJECT_URL, self.IMAGE_PATH_HOSTED, **upload_image_payload)
                self.assertTrue(result["success"], msg=f"Failed in scenario: {scenario['desc']}")

    @responses.activate
    @patch("roboflow.adapters.rfapi.open", new_callable=mock_open, read_data=b"image_data")
    def test_upload_image_local_with_metadata(self, _mock_file):
        metadata = {"camera_id": "cam001", "location": "warehouse"}
        expected_url = (
            f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
            f"api_key={self.API_KEY}&batch={urllib.parse.quote_plus(DEFAULT_BATCH_NAME)}"
            f"&tag=lonely-tag"
        )
        responses.add(responses.POST, expected_url, json={"success": True}, status=200)

        result = upload_image(
            self.API_KEY,
            self.PROJECT_URL,
            self.IMAGE_PATH_LOCAL,
            tag_names=self.TAG_NAMES_LOCAL,
            metadata=metadata,
        )
        self.assertTrue(result["success"])

        # Verify metadata was sent as a multipart field
        request_body = responses.calls[0].request.body
        self.assertIn(b'"camera_id"', request_body)
        self.assertIn(b'"warehouse"', request_body)

    @responses.activate
    def test_upload_image_hosted_with_metadata(self):
        metadata = {"camera_id": "cam001", "location": "warehouse"}
        metadata_encoded = urllib.parse.quote_plus(json.dumps(metadata))
        expected_url = (
            f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
            f"api_key={self.API_KEY}&name={self.IMAGE_NAME_HOSTED}"
            f"&split=train&image={urllib.parse.quote_plus(self.IMAGE_PATH_HOSTED)}"
            f"&batch={urllib.parse.quote_plus(DEFAULT_BATCH_NAME)}"
            f"&tag=tag1&tag=tag2&metadata={metadata_encoded}"
        )
        responses.add(responses.POST, expected_url, json={"success": True}, status=200)

        result = upload_image(
            self.API_KEY,
            self.PROJECT_URL,
            self.IMAGE_PATH_HOSTED,
            hosted_image=True,
            tag_names=self.TAG_NAMES_HOSTED,
            metadata=metadata,
        )
        self.assertTrue(result["success"])

    @responses.activate
    def test_upload_image_local_uploads_original_bytes(self):
        """Server-side dedup relies on the SDK uploading the file bytes exactly as-is."""
        import tempfile

        raw_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes-not-decodable-as-jpeg"
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = tf.name

        try:
            expected_url = (
                f"{API_URL}/dataset/{self.PROJECT_URL}/upload?"
                f"api_key={self.API_KEY}&batch={urllib.parse.quote_plus(DEFAULT_BATCH_NAME)}"
            )
            responses.add(responses.POST, expected_url, json={"success": True}, status=200)

            result = upload_image(self.API_KEY, self.PROJECT_URL, tmp_path)
            self.assertTrue(result["success"])

            request_body = responses.calls[0].request.body
            self.assertIn(raw_bytes, request_body)
            self.assertIn(b"image/png", request_body)
        finally:
            os.unlink(tmp_path)

    def _reset_responses(self):
        responses.reset()


class TestUploadConnectionReuse(unittest.TestCase):
    """Image uploads and annotation saves over a real local server, counting TCP connections."""

    HOSTED_IMAGE = "https://example.com/rabbit.jpg"

    def setUp(self):
        self.connections = connections = []
        self.paths = paths = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def setup(self):
                super().setup()
                connections.append(self.client_address)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                paths.append(self.path)
                payload = json.dumps({"success": True, "id": "img-1"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        api_url = patch("roboflow.adapters.rfapi.API_URL", f"http://127.0.0.1:{server.server_port}")
        api_url.start()
        self.addCleanup(api_url.stop)

    @staticmethod
    def _run_in_new_thread(func):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(func).result()

    def test_uploads_and_annotations_reuse_one_connection_per_thread(self):
        def upload_two_annotated_images():
            upload_image("key", "project", "tests/images/rabbit.JPG")
            save_annotation("key", "project", "annotation.json", "{}", "img-1")
            upload_image("key", "project", self.HOSTED_IMAGE, hosted_image=True)
            save_annotation("key", "project", "annotation.json", "{}", "img-1")

        self._run_in_new_thread(upload_two_annotated_images)
        self._run_in_new_thread(upload_two_annotated_images)

        self.assertEqual(len(self.paths), 8)
        self.assertEqual(len(self.connections), 2)

    def test_forked_child_does_not_reuse_the_parent_connection(self):
        def upload_before_and_after_fork():
            upload_image("key", "project", self.HOSTED_IMAGE, hosted_image=True)
            with patch("roboflow.adapters.rfapi.os.getpid", return_value=os.getpid() + 1):
                upload_image("key", "project", self.HOSTED_IMAGE, hosted_image=True)

        self._run_in_new_thread(upload_before_and_after_fork)

        self.assertEqual(len(self.paths), 2)
        self.assertEqual(len(self.connections), 2)


class TestV2Trainings(unittest.TestCase):
    API_KEY = "test_api_key"
    WORKSPACE = "test-workspace"
    PROJECT = "test-project"
    VERSION = "3"
    BASE_URL = f"{API_URL}/{WORKSPACE}/{PROJECT}/{VERSION}/v2/trainings"

    RECIPE_RESPONSE = {
        "modelType": "rfdetr-medium",
        "family": "rf-detr",
        "taskType": "object-detection",
        "schema": {"hyperparameters": [{"key": "lr", "type": "float"}]},
        "template": {
            "schema_version": 1,
            "input": {},
            "online_preprocessing": [],
            "online_augmentation": {"splits": ["train"], "steps": []},
            "source_version": {},
            "hyperparameters": {},
        },
        "usage": "...",
    }

    def _request_query(self):
        return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(responses.calls[0].request.url).query))

    def _request_body(self):
        return json.loads(responses.calls[0].request.body)

    @responses.activate
    def test_get_train_recipe(self):
        responses.add(responses.GET, f"{self.BASE_URL}/recipe", json=self.RECIPE_RESPONSE, status=200)

        result = get_train_recipe(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, model_type="rfdetr-medium")

        self.assertEqual(result, self.RECIPE_RESPONSE)
        query = self._request_query()
        self.assertEqual(query["api_key"], self.API_KEY)
        self.assertEqual(query["modelType"], "rfdetr-medium")

    @responses.activate
    def test_get_train_recipe_raises_on_error(self):
        responses.add(responses.GET, f"{self.BASE_URL}/recipe", json={"error": "bad model type"}, status=400)

        with self.assertRaises(RoboflowError):
            get_train_recipe(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, model_type="nope")

    @responses.activate
    def test_create_training_v2_sends_only_provided_keys_in_camel_case(self):
        responses.add(
            responses.POST,
            self.BASE_URL,
            json={"trainingId": "abc123", "status": "queued", "jobId": "job-1"},
            status=200,
        )

        recipe = {"schema_version": 1, "hyperparameters": {"lr": 0.0002}}
        result = create_training_v2(
            self.API_KEY,
            self.WORKSPACE,
            self.PROJECT,
            self.VERSION,
            model_type="rfdetr-medium",
            speed="fast",
            checkpoint="ckpt",
            epochs=10,
            train_recipe=recipe,
        )

        self.assertEqual(result["trainingId"], "abc123")
        self.assertEqual(self._request_query()["api_key"], self.API_KEY)
        body = self._request_body()
        self.assertEqual(
            body,
            {
                "modelType": "rfdetr-medium",
                "speed": "fast",
                "checkpoint": "ckpt",
                "epochs": 10,
                "trainRecipe": recipe,
            },
        )

    @responses.activate
    def test_create_training_v2_omits_none_keys(self):
        responses.add(responses.POST, self.BASE_URL, json={"trainingId": "abc123"}, status=200)

        create_training_v2(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION)

        self.assertEqual(self._request_body(), {})

    @responses.activate
    def test_create_training_v2_raises_on_error(self):
        responses.add(responses.POST, self.BASE_URL, json={"error": "nope"}, status=500)

        with self.assertRaises(RoboflowError):
            create_training_v2(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, model_type="rfdetr-medium")

    @responses.activate
    def test_list_trainings_for_version_unwraps_trainings_key(self):
        payload = {"trainings": [{"id": "t-1"}, {"id": "t-2"}]}
        responses.add(responses.GET, self.BASE_URL, json=payload, status=200)

        result = list_trainings_for_version(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION)

        self.assertEqual(result, payload["trainings"])
        self.assertEqual(self._request_query(), {"api_key": self.API_KEY})

    @responses.activate
    def test_list_trainings_for_version_raises_on_error(self):
        responses.add(responses.GET, self.BASE_URL, json={"error": "nope"}, status=404)

        with self.assertRaises(RoboflowError):
            list_trainings_for_version(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION)

    @responses.activate
    def test_get_training_with_training_id(self):
        responses.add(responses.GET, f"{self.BASE_URL}/get", json={"trainingId": "t-1"}, status=200)

        result = get_training(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, training_id="t-1")

        self.assertEqual(result, {"trainingId": "t-1"})
        query = self._request_query()
        self.assertEqual(query["api_key"], self.API_KEY)
        self.assertEqual(query["trainingId"], "t-1")

    @responses.activate
    def test_get_training_without_training_id(self):
        responses.add(responses.GET, f"{self.BASE_URL}/get", json={"trainingId": "latest"}, status=200)

        result = get_training(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION)

        self.assertEqual(result, {"trainingId": "latest"})
        self.assertNotIn("trainingId", self._request_query())

    @responses.activate
    def test_get_training_raises_on_error(self):
        responses.add(responses.GET, f"{self.BASE_URL}/get", json={"error": "nope"}, status=404)

        with self.assertRaises(RoboflowError):
            get_training(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, training_id="missing")


class TestTrainingTrash(unittest.TestCase):
    API_KEY = "test_api_key"
    WORKSPACE = "test-ws"
    PROJECT = "test-project"
    VERSION = "3"

    @responses.activate
    def test_delete_version_training_deletes_the_training_resource(self):
        expected_url = (
            f"{API_URL}/{self.WORKSPACE}/{self.PROJECT}/{self.VERSION}/v2/trainings/t-1?api_key={self.API_KEY}"
        )
        payload = {
            "deleted": True,
            "type": "training",
            "workspace": self.WORKSPACE,
            "project": self.PROJECT,
            "projectId": "ds-1",
            "version": self.VERSION,
            "trainingId": "t-1",
            "trash": True,
        }
        responses.add(responses.DELETE, expected_url, json=payload, status=200)

        result = delete_version_training(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, training_id="t-1")

        self.assertEqual(result, payload)

    def test_delete_version_training_rejects_blank_training_id(self):
        for blank in ["", "   "]:
            with self.assertRaises(ValueError):
                delete_version_training(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, training_id=blank)

    def test_resolve_version_training_id_returns_supplied_id_without_listing(self):
        resolved = resolve_version_training_id(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, "t-9")
        self.assertEqual(resolved, "t-9")

    def test_resolve_version_training_id_rejects_blank_id(self):
        for blank in ["", "   "]:
            with self.assertRaises(ValueError):
                resolve_version_training_id(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION, blank)

    @responses.activate
    def test_resolve_version_training_id_resolves_the_sole_run(self):
        list_url = f"{API_URL}/{self.WORKSPACE}/{self.PROJECT}/{self.VERSION}/v2/trainings?api_key={self.API_KEY}"
        responses.add(responses.GET, list_url, json={"trainings": [{"id": "t-1"}]}, status=200)

        resolved = resolve_version_training_id(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION)

        self.assertEqual(resolved, "t-1")

    @responses.activate
    def test_resolve_version_training_id_raises_when_the_version_owns_several_runs(self):
        list_url = f"{API_URL}/{self.WORKSPACE}/{self.PROJECT}/{self.VERSION}/v2/trainings?api_key={self.API_KEY}"
        responses.add(
            responses.GET,
            list_url,
            json={"trainings": [{"id": "t-1"}, {"id": "t-2"}]},
            status=200,
        )

        with self.assertRaises(RoboflowError) as ctx:
            resolve_version_training_id(self.API_KEY, self.WORKSPACE, self.PROJECT, self.VERSION)
        self.assertIn("MULTIPLE_TRAININGS", str(ctx.exception))
        self.assertIn("t-2", str(ctx.exception))

    def test_restore_trash_item_rejects_blank_ids(self):
        for blank in ["", "   ", None]:
            with self.assertRaises(ValueError):
                restore_trash_item(self.API_KEY, self.WORKSPACE, "training", blank)

    @responses.activate
    def test_restore_trash_item_restores_a_training(self):
        expected_url = f"{API_URL}/{self.WORKSPACE}/trash/restore?api_key={self.API_KEY}"
        responses.add(responses.POST, expected_url, json={"restored": True}, status=200)

        result = restore_trash_item(self.API_KEY, self.WORKSPACE, "training", "t-1")

        self.assertEqual(json.loads(responses.calls[0].request.body), {"type": "training", "id": "t-1"})
        self.assertEqual(result, {"restored": True})


if __name__ == "__main__":
    unittest.main()


class TestSaveAnnotationUrl(unittest.TestCase):
    API_KEY = "test_api_key"
    PROJECT_URL = "test_project"
    IMAGE_ID = "test_image_id"
    ANNOTATION_NAME = "annotation.json"

    def _url(self, **kwargs):
        return _save_annotation_url(
            self.API_KEY,
            self.PROJECT_URL,
            self.ANNOTATION_NAME,
            self.IMAGE_ID,
            kwargs.pop("job_name", None),
            kwargs.pop("is_prediction", False),
            **kwargs,
        )

    def test_add_to_dataset_is_omitted_by_default(self):
        # Omitting the parameter leaves the choice to the API, which adds the image to the
        # Dataset. Sending it unasked would silently change what existing callers upload.
        self.assertNotIn("addToDataset", self._url())

    def test_add_to_dataset_false_opts_out(self):
        self.assertIn("addToDataset=false", self._url(add_to_dataset=False))

    def test_add_to_dataset_true_is_explicit(self):
        self.assertIn("addToDataset=true", self._url(add_to_dataset=True))

    def test_add_to_dataset_composes_with_the_other_parameters(self):
        url = self._url(
            job_name="my-job",
            is_prediction=True,
            overwrite=True,
            add_to_dataset=False,
        )

        self.assertIn("jobName=my-job", url)
        self.assertIn("prediction=true", url)
        self.assertIn("overwrite=true", url)
        self.assertIn("addToDataset=false", url)


class TestGetProject(unittest.TestCase):
    @responses.activate
    def test_error_carries_http_status_for_exit_code_mapping(self):
        responses.add(responses.GET, f"{API_URL}/ws/missing?api_key=key", json={"error": "not found"}, status=404)

        with self.assertRaises(RoboflowError) as ctx:
            get_project("key", "ws", "missing")

        self.assertEqual(ctx.exception.status_code, 404)


class TestSaveAnnotationUrlEncoding(unittest.TestCase):
    @responses.activate
    def test_save_annotation_encodes_hash_in_job_name_and_name(self):
        import re

        from roboflow.adapters import rfapi

        url_pattern = re.compile(rf"^{re.escape(API_URL)}/dataset/ws/proj/annotate/img1\?")
        responses.add(responses.POST, url_pattern, json={"success": True}, status=200)

        rfapi.save_annotation(
            api_key="test-key",
            project_url="ws/proj",
            annotation_name="frame#1.txt",
            annotation_string="0 0.5 0.5 0.2 0.2",
            image_id="img1",
            job_name="Review #2",
            is_prediction=True,
            add_to_dataset=False,
        )

        self.assertEqual(len(responses.calls), 1)
        params = responses.calls[0].request.params
        self.assertEqual(params["name"], "frame#1.txt")
        self.assertEqual(params["jobName"], "Review #2")
        self.assertEqual(params["prediction"], "true")
        self.assertEqual(params["addToDataset"], "false")
