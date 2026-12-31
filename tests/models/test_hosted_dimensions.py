import unittest
from unittest.mock import patch

from PIL import Image

from roboflow.models.classification import ClassificationModel
from roboflow.models.keypoint_detection import KeypointDetectionModel
from roboflow.models.object_detection import ObjectDetectionModel


class TestHostedDimensions(unittest.TestCase):
    models = (ObjectDetectionModel, ClassificationModel, KeypointDetectionModel)
    url = "https://example.org/frame.jpg"

    @patch("roboflow.util.http.head")
    @patch("roboflow.util.http.post")
    def test_response_dimensions_and_independent_fallbacks(self, post, head):
        head.return_value.status_code = post.return_value.status_code = 200
        for cls in self.models:
            model = cls("test", "ws/project/1", version="1")
            for metadata, width, height in (
                ({"image": {"width": 2048, "height": 1371}}, "2048", "1371"),
                ({"image": {"height": "480"}}, "0", "480"),
                ({"image": {"width": 320, "height": None}}, "320", "0"),
                ({"image": {"width": 640.0, "height": -1}}, "640", "0"),
                ({"image": {"width": False, "height": []}}, "0", "0"),
                ({"image": None}, "0", "0"),
                ({"image": "not metadata"}, "0", "0"),
                ({}, "0", "0"),
            ):
                with self.subTest(model=cls.__name__, metadata=metadata):
                    post.return_value.json.reset_mock()
                    post.return_value.json.return_value = {"predictions": [], **metadata}
                    result = model.predict(self.url, hosted=True)
                    expected = {"width": width, "height": height}
                    self.assertEqual(result.image_dims, expected)
                    self.assertEqual(result.json()["image"], expected)
                    post.return_value.json.assert_called_once_with()

    @patch("roboflow.util.http.post")
    def test_local_dimensions_keep_their_existing_type_and_source(self, post):
        post.return_value.status_code = 200
        source = "tests/images/classify.jpg"
        with Image.open(source) as image:
            width, height = image.size
        for cls in self.models:
            with self.subTest(model=cls.__name__):
                post.return_value.json.return_value = {"predictions": [], "image": {"width": 1, "height": 2}}
                result = cls("test", "ws/project/1", version="1").predict(source)
                expected = (
                    {"width": str(width), "height": str(height)} if cls is ObjectDetectionModel else (width, height)
                )
                self.assertEqual(result.image_dims, expected)

    @patch("roboflow.util.http.post")
    def test_hosted_image_output_does_not_parse_json(self, post):
        post.return_value.content = b"jpeg"
        result = ObjectDetectionModel("test", "ws/project/1").predict(self.url, hosted=True, format="image")
        self.assertEqual(result, b"jpeg")
        post.return_value.json.assert_not_called()
