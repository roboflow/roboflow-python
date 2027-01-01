import base64
import unittest
from unittest.mock import patch

from roboflow.models.object_detection import ObjectDetectionModel


class TestFrameDimensions(unittest.TestCase):
    @patch("roboflow.models.object_detection.http.post")
    def test_metadata_matches_uploaded_jpeg_even_with_no_detections(self, post):
        import cv2
        import numpy as np

        model = ObjectDetectionModel("test", "workspace/project/1")
        post.return_value.json.return_value = {"predictions": []}
        image = cv2.imread("tests/images/rabbit.JPG")
        for frame in (image, image[::2, ::3], image[:, :, 0], image[:, :, :1], image[0, :, 0]):
            with self.subTest(shape=frame.shape):
                result = model.predict(frame)
                payload = base64.b64decode(post.call_args.kwargs["data"])
                sent = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
                height, width = sent.shape[:2]
                expected = {"width": str(width), "height": str(height)}
                self.assertEqual(result.image_dims, expected)
                self.assertEqual(result.json(), {"predictions": [], "image": expected})

    @patch("roboflow.models.object_detection.http.post")
    def test_frame_dimensions_do_not_trigger_stretch_rescaling(self, post):
        import numpy as np

        model = ObjectDetectionModel(
            "test", "workspace/project/1", preprocessing={"resize": {"format": "Stretch", "width": 32, "height": 32}}
        )
        box = {"x": 50.5, "y": 22.5, "width": 12, "height": 18}
        post.return_value.json.return_value = {"predictions": [dict(box)], "image": {"width": 32, "height": 32}}
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        result = model.predict(frame)
        self.assertEqual(result.json()["image"], {"width": "120", "height": "80"})
        self.assertEqual({key: result[0][key] for key in box}, box)
        self.assertIs(result[0].image_path, frame)
