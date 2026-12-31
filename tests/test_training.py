import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import requests
import responses
from urllib3.response import HTTPResponse

from roboflow.config import (
    CLASSIFICATION_MODEL,
    INSTANCE_SEGMENTATION_MODEL,
    KEYPOINT_DETECTION_MODEL,
    OBJECT_DETECTION_MODEL,
    SEMANTIC_SEGMENTATION_MODEL,
)
from roboflow.core.training import TrainedModel, Training
from roboflow.models.classification import ClassificationModel
from roboflow.models.instance_segmentation import InstanceSegmentationModel
from roboflow.models.keypoint_detection import KeypointDetectionModel
from roboflow.models.object_detection import ObjectDetectionModel
from roboflow.models.semantic_segmentation import SemanticSegmentationModel
from roboflow.util.prediction import PredictionGroup


class TestTrainedModelPredict(unittest.TestCase):
    @responses.activate
    def test_image_format_returns_server_jpeg(self):
        import numpy as np

        model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="yolov11")
        jpeg = Path("tests/images/predictions.jpg").read_bytes()
        endpoint = "https://serverless.roboflow.com/ws/model-slug"

        for source, content_type in (
            ("tests/images/rabbit.JPG", "image/jpeg"),
            (np.zeros((8, 12, 3), dtype=np.uint8), "Image/JPEG; charset=binary"),
        ):
            with self.subTest(content_type=content_type):
                responses.add(responses.POST, endpoint, body=jpeg, content_type=content_type)
                result = model.predict(source, format="image")

                self.assertEqual(result, jpeg)
                query = parse_qs(urlsplit(responses.calls[-1].request.url).query)
                self.assertEqual(query["format"], ["image"])

        self.assertEqual(len(responses.calls), 2)

    @responses.activate
    def test_hosted_image_format_handles_jpeg_and_json_dimensions(self):
        model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="yolov11")
        source = "https://example.com/input.jpg"
        endpoint = "https://serverless.roboflow.com/ws/model-slug"
        jpeg = Path("tests/images/predictions.jpg").read_bytes()
        responses.add(responses.HEAD, source)
        responses.add(responses.POST, endpoint, body=jpeg, content_type="image/jpeg")
        responses.add(responses.POST, endpoint, json={"predictions": [], "image": {"width": 640, "height": 480}})

        self.assertEqual(model.predict(source, hosted=True, format="image"), jpeg)
        group = model.predict(source, hosted=True, format="image")
        self.assertEqual(group.image_dims, {"width": "640", "height": "480"})

    @responses.activate
    def test_json_responses_still_return_prediction_groups(self):
        model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="yolov11")
        endpoint = "https://serverless.roboflow.com/ws/model-slug"
        responses.add(responses.POST, endpoint, json={"predictions": []})

        for options in ({}, {"format": "image"}):
            with self.subTest(options=options):
                result = model.predict("tests/images/rabbit.JPG", **options)

                self.assertIsInstance(result, PredictionGroup)
                self.assertEqual(result.json()["predictions"], [])

    @responses.activate
    def test_unrequested_jpeg_does_not_change_default_return_type(self):
        model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="yolov11")
        endpoint = "https://serverless.roboflow.com/ws/model-slug"
        jpeg = Path("tests/images/predictions.jpg").read_bytes()
        responses.add(responses.POST, endpoint, body=jpeg, content_type="image/jpeg")

        with self.assertRaises(ValueError):
            model.predict("tests/images/rabbit.JPG")

    @responses.activate
    def test_image_response_still_raises_for_http_errors(self):
        model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="yolov11")
        endpoint = "https://serverless.roboflow.com/ws/model-slug"
        responses.add(responses.POST, endpoint, status=503, content_type="image/jpeg")

        with self.assertRaises(requests.HTTPError) as error:
            model.predict("tests/images/rabbit.JPG", format="image")

        self.assertEqual(error.exception.response.status_code, 503)

    def test_predict_routes_through_shared_inference_model_with_task_prediction_type(self):
        cases = [
            ("yolov11", OBJECT_DETECTION_MODEL, "https://serverless.roboflow.com/ws/model-slug"),
            ("yolov11-cls", CLASSIFICATION_MODEL, "https://serverless.roboflow.com/ws/model-slug"),
            ("yolov11-seg", INSTANCE_SEGMENTATION_MODEL, "https://serverless.roboflow.com/ws/model-slug"),
            ("yolov11-pose", KEYPOINT_DETECTION_MODEL, "https://serverless.roboflow.com/ws/model-slug"),
            ("yolo26-sem", SEMANTIC_SEGMENTATION_MODEL, "https://segment.roboflow.com/ws/model-slug"),
        ]

        for model_type, prediction_type, api_url in cases:
            with self.subTest(model_type=model_type):
                model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type=model_type)
                with patch(
                    "roboflow.core.training.InferenceModel.predict",
                    autospec=True,
                    return_value="ok",
                ) as predict:
                    result = model.predict("image.jpg", confidence=17, overlap=9, format="json")

                inference_model = predict.call_args.args[0]
                self.assertEqual(result, "ok")
                self.assertEqual(inference_model.api_url, api_url)
                self.assertEqual(predict.call_args.kwargs["prediction_type"], prediction_type)
                self.assertEqual(predict.call_args.kwargs["confidence"], 17)
                self.assertEqual(predict.call_args.kwargs["overlap"], 9)
                self.assertEqual(predict.call_args.kwargs["format"], "json")

    def assert_uploaded_jpeg(self, source, mode, colors):
        import numpy as np
        from PIL import Image

        model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="yolov11")
        with patch("roboflow.models.inference.http.post") as post:
            post.return_value.json.return_value = {"predictions": []}
            group = model.predict(source)

        post.assert_called_once()
        name, content, media_type = post.call_args.kwargs["data"].fields["file"]
        self.assertEqual((name, media_type), ("imageToUpload", "image/jpeg"))
        with Image.open(BytesIO(content)) as uploaded:
            self.assertEqual((uploaded.format, uploaded.mode, uploaded.size), ("JPEG", mode, (32, 16)))
            for x, color in zip((3, 27), colors, strict=True):
                np.testing.assert_allclose(uploaded.getpixel((x, 8)), color, atol=2)
        self.assertEqual(group.image_dims, {"width": "32", "height": "16"})

    def test_predict_uploads_rgba_file_and_array(self):
        import numpy as np
        from PIL import Image

        left, right = (199, 45, 17), (21, 81, 219)
        rgba = Image.new("RGBA", (32, 16), (*left, 0))
        rgba.paste((*right, 128), (16, 0, 32, 16))
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "input.png"
            rgba.save(image_path)
            for source in (str(image_path), np.asarray(rgba)):
                with self.subTest(source=type(source).__name__):
                    self.assert_uploaded_jpeg(source, "RGB", (left, right))

    def test_predict_resolves_transparent_palette_and_grayscale_alpha(self):
        from PIL import Image

        palette = Image.new("P", (32, 16), 1)
        palette.putpalette([0, 0, 0, 19, 162, 231])
        palette.info["transparency"] = bytes([255, 0])
        cases = [(palette, (19, 162, 231)), (Image.new("LA", (32, 16), (71, 0)), (71, 71, 71))]
        with tempfile.TemporaryDirectory() as directory:
            for image, color in cases:
                with self.subTest(mode=image.mode):
                    image_path = Path(directory) / "input.png"
                    image.save(image_path)
                    self.assert_uploaded_jpeg(str(image_path), "RGB", (color, color))

    def test_predict_preserves_existing_jpeg_modes(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            for mode, color in (("L", 81), ("CMYK", (50, 80, 110, 130))):
                with self.subTest(mode=mode):
                    image_path = Path(directory) / "input.jpg"
                    Image.new(mode, (32, 16), color).save(image_path)
                    self.assert_uploaded_jpeg(str(image_path), mode, (color, color))


class TestTrainedModelVideo(unittest.TestCase):
    def test_predict_video_routes_through_task_appropriate_legacy_model(self):
        cases = [
            ("yolov11", ObjectDetectionModel),
            ("yolov11-cls", ClassificationModel),
            ("yolov11-seg", InstanceSegmentationModel),
            ("yolov11-pose", KeypointDetectionModel),
            ("yolo26-sem", SemanticSegmentationModel),
        ]

        for model_type, legacy_class in cases:
            with self.subTest(model_type=model_type):
                model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type=model_type)
                with patch.object(
                    legacy_class,
                    "predict_video",
                    autospec=True,
                    return_value=("job-1", "signed-url", None),
                ) as predict_video:
                    result = model.predict_video("video.mp4", fps=9)

                legacy_model = predict_video.call_args.args[0]
                self.assertIsInstance(legacy_model, legacy_class)
                self.assertEqual(legacy_model.id, "ws/proj/model-slug")
                self.assertEqual(result, ("job-1", "signed-url", None))
                self.assertEqual(predict_video.call_args.kwargs["fps"], 9)

    def test_poll_reuses_the_predict_video_legacy_model(self):
        model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="yolov11")

        with (
            patch.object(ObjectDetectionModel, "predict_video", autospec=True, return_value=("job-1", "url", None)),
            patch.object(
                ObjectDetectionModel, "poll_until_video_results", autospec=True, return_value={"frames": []}
            ) as poll,
        ):
            model.predict_video("video.mp4")
            result = model.poll_until_video_results("job-1")

        self.assertEqual(result, {"frames": []})
        self.assertIs(poll.call_args.args[0], model._video_model())


class TestTrainedModelDownload(unittest.TestCase):
    @patch("roboflow.core.training.rfapi.get_model_weights_url", return_value="https://example.com/model.onnx")
    @patch("roboflow.core.training.http.get")
    def test_incomplete_download_does_not_publish_partial_weights(self, get, _url):
        model = TrainedModel("key", "ws", "proj", "ws/model")
        cases = [
            (200, {"Content-Length": "16384"}, requests.exceptions.ChunkedEncodingError),
            (206, {"Content-Length": "8192", "Content-Range": "bytes 0-8191/16384"}, requests.HTTPError),
        ]
        for status, headers, error in cases:
            for existing in (True, False):
                with self.subTest(status=status, existing=existing), tempfile.TemporaryDirectory() as location:
                    target = Path(location, "weights.onnx")
                    if existing:
                        target.write_bytes(b"previous")

                    response = get.return_value = requests.Response()
                    response.status_code = status
                    response.headers.update(headers)
                    # Match urllib3 1.x, which does not enforce Content-Length by default.
                    response.raw = HTTPResponse(
                        body=BytesIO(b"x" * 8192), headers=headers, preload_content=False, enforce_content_length=False
                    )
                    with self.assertRaises(error):
                        model.download(location=location)

                    self.assertTrue(response.raw.closed)
                    self.assertEqual(list(Path(location).iterdir()), [target] if existing else [])
                    if existing:
                        self.assertEqual(target.read_bytes(), b"previous")

                    get.return_value = MagicMock()
                    get.return_value.iter_content.return_value = [b"new", b"", b" weights"]
                    self.assertEqual(model.download(location=location), str(target))
                    self.assertEqual(target.read_bytes(), b"new weights")
                    self.assertEqual(list(Path(location).iterdir()), [target])

    @unittest.skipUnless(os.name == "posix", "POSIX file permissions")
    @patch("roboflow.core.training.rfapi.get_model_weights_url", return_value="https://example.com/model.pt")
    @patch("roboflow.core.training.http.get")
    def test_download_preserves_file_permissions(self, get, _url):
        with tempfile.TemporaryDirectory() as location:
            target = Path(location, "weights.pt")
            target.write_bytes(b"previous")
            target.chmod(0o640)
            get.return_value.iter_content.return_value = [b"new"]
            TrainedModel("key", "ws", "proj", "ws/model").download(location=location)
            self.assertEqual(target.stat().st_mode & 0o777, 0o640)
            self.assertEqual(target.read_bytes(), b"new")

    @unittest.skipUnless(os.name == "posix", "POSIX symlinks and permissions")
    @patch("roboflow.core.training.rfapi.get_model_weights_url", return_value="https://example.com/model.pt")
    @patch("roboflow.core.training.http.get")
    def test_download_follows_symlink_and_respects_read_only_target(self, get, _url):
        model = TrainedModel("key", "ws", "proj", "ws/model")
        with tempfile.TemporaryDirectory() as location:
            target = Path(location, "shared.pt")
            target.write_bytes(b"previous")
            link = Path(location, "weights.pt")
            link.symlink_to(target.name)
            get.return_value.iter_content.return_value = [b"new"]
            target.chmod(0o444)
            if not os.access(target, os.W_OK):  # A privileged user can still write.
                with self.assertRaises(PermissionError):
                    model.download(location=location)
                self.assertEqual(target.read_bytes(), b"previous")
            target.chmod(0o640)
            self.assertEqual(model.download(location=location), str(link))
            self.assertTrue(link.is_symlink())
            self.assertEqual(target.read_bytes(), b"new")

    @patch("roboflow.core.training.rfapi.get_model_weights_url", return_value="https://example.com/model.pt")
    @patch("roboflow.core.training.http.get")
    def test_failed_replace_cleans_up_and_preserves_weights(self, get, _url):
        model = TrainedModel("key", "ws", "proj", "ws/model")
        with tempfile.TemporaryDirectory() as location:
            target = Path(location, "weights.pt")
            target.write_bytes(b"previous")
            get.return_value.iter_content.return_value = [b"new"]
            with (
                patch("roboflow.core.training.os.replace", side_effect=PermissionError),
                self.assertRaises(PermissionError),
            ):
                model.download(location=location)
            self.assertEqual(target.read_bytes(), b"previous")
            self.assertEqual(list(Path(location).iterdir()), [target])
            get.return_value.close.assert_called_once()

    @patch("roboflow.core.training.rfapi.get_model_weights_url", return_value="https://example.com/model.pt")
    @patch("roboflow.core.training.http.get")
    def test_empty_download_does_not_replace_weights(self, get, _url):
        with tempfile.TemporaryDirectory() as location:
            target = Path(location, "weights.pt")
            target.write_bytes(b"previous")
            get.return_value.iter_content.return_value = []
            with self.assertRaisesRegex(OSError, "empty"):
                TrainedModel("key", "ws", "proj", "ws/model").download(location=location)
            self.assertEqual(target.read_bytes(), b"previous")
            self.assertEqual(list(Path(location).iterdir()), [target])

    def test_download_keeps_the_extension_of_the_served_artifact(self):
        signed_query = "?X-Goog-Signature=abc.def"
        cases = [
            ("https://storage.googleapis.com/bucket/ws/models/doc/weights.pt", "weights.pt"),
            ("https://storage.googleapis.com/bucket/ws/proj/3/best.pt", "weights.pt"),
            ("https://storage.googleapis.com/bucket/ws/models/doc/weights.onnx", "weights.onnx"),
            ("https://storage.googleapis.com/bucket/ws/models/doc/model.safetensors", "weights.safetensors"),
            ("https://storage.googleapis.com/bucket/ws/models/doc/weights", "weights.pt"),
        ]

        for artifact_url, expected_filename in cases:
            with self.subTest(artifact_url=artifact_url), tempfile.TemporaryDirectory() as location:
                model = TrainedModel("key", "ws", "proj", "ws/model-slug", model_type="rfdetr-base")
                response = MagicMock()
                response.iter_content.return_value = [b"weights-bytes"]
                weights_url = artifact_url + signed_query

                with (
                    patch("roboflow.core.training.rfapi.get_model_weights_url", return_value=weights_url),
                    patch("roboflow.core.training.http.get", return_value=response),
                ):
                    out_path = model.download(location=location)

                self.assertEqual(Path(out_path), Path(location) / expected_filename)
                self.assertEqual(Path(out_path).read_bytes(), b"weights-bytes")


class TestTrainingModels(unittest.TestCase):
    def test_models_are_cached_until_refresh(self):
        training = Training("key", "ws", "proj", "1", {"trainingId": "training-1"})
        bundle = {
            "status": "finished",
            "modelType": "yolov11-cls",
            "modelGroup": "group-1",
            "modelIds": ["ws/model-slug"],
            "models": [{"modelId": "ws/model-slug"}],
        }

        with patch("roboflow.core.training.rfapi.get_training", return_value=bundle) as get_training:
            first = training.models
            second = training.models
            training.refresh()
            third = training.models

        self.assertIs(first, second)
        self.assertEqual(first[0].model_id, "ws/model-slug")
        self.assertEqual(first[0].model_type, "yolov11-cls")
        self.assertEqual(third[0].model_id, "ws/model-slug")
        self.assertEqual(third[0].model_type, "yolov11-cls")
        self.assertEqual(training.status, "finished")
        self.assertEqual(training.model_type, "yolov11-cls")
        self.assertEqual(training.model_group, "group-1")
        self.assertEqual(training.model_ids, ["ws/model-slug"])
        self.assertEqual(get_training.call_count, 3)


class TestTrainingTrash(unittest.TestCase):
    def test_delete_moves_run_to_trash(self):
        training = Training("key", "ws", "proj", "1", {"trainingId": "training-1"})

        with patch(
            "roboflow.core.training.rfapi.delete_version_training",
            return_value={"deleted": True, "type": "training", "trainingId": "training-1", "trash": True},
        ) as delete:
            result = training.delete()

        delete.assert_called_once_with("key", "ws", "proj", "1", training_id="training-1")
        self.assertTrue(result["trash"])

    def test_restore_rejects_a_blank_training_id(self):
        training = Training("key", "ws", "proj", "1", {"trainingId": "   "})

        with self.assertRaises(ValueError):
            training.restore()

    def test_restore_goes_through_the_shared_trash_route(self):
        training = Training("key", "ws", "proj", "1", {"trainingId": "training-1"})

        with patch(
            "roboflow.core.training.rfapi.restore_trash_item",
            return_value={"restored": True},
        ) as restore:
            result = training.restore()

        restore.assert_called_once_with("key", "ws", "training", "training-1")
        self.assertTrue(result["restored"])


if __name__ == "__main__":
    unittest.main()


class TestVideoModelVersionPreservation(unittest.TestCase):
    @responses.activate
    def test_classification_and_keypoint_video_infer_include_parsed_version(self):
        import json
        from urllib.parse import urljoin

        from roboflow.config import API_URL
        from roboflow.models.classification import ClassificationModel
        from roboflow.models.keypoint_detection import KeypointDetectionModel

        responses.add(
            responses.POST,
            urljoin(API_URL, "/videoinfer/"),
            json={"job_id": "job-123"},
            status=200,
        )

        cls_model = ClassificationModel("test-key", "ws/proj/7")
        kp_model = KeypointDetectionModel("test-key", "ws/proj/7")

        cls_model.predict_video("https://example.com/clip.mp4")
        kp_model.predict_video("https://example.com/clip.mp4")

        cls_payload = json.loads(responses.calls[0].request.body)
        kp_payload = json.loads(responses.calls[1].request.body)
        self.assertEqual(cls_payload["models"][0]["model_version"], "7")
        self.assertEqual(kp_payload["models"][0]["model_version"], "7")
