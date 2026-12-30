import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from roboflow.models.classification import ClassificationModel
from roboflow.models.instance_segmentation import InstanceSegmentationModel
from roboflow.models.keypoint_detection import KeypointDetectionModel
from roboflow.models.object_detection import ObjectDetectionModel


class TestUint16Prediction(unittest.TestCase):
    def setUp(self):
        import numpy as np

        # Include values on either side of a high-byte boundary. Neither clipping
        # nor per-image contrast stretching should match the reference.
        self.pixels = np.tile(np.array([0, 255, 256, 16384, 40000], dtype=np.uint16).repeat(8), (16, 1))
        self.reference = np.tile(np.array([0, 0, 1, 64, 156], dtype=np.uint8).repeat(8), (16, 1))

    def upload(self, model, source):
        response = Mock(status_code=200)
        response.json.return_value = {"predictions": [], "top": "item", "confidence": 0.9}
        with patch("roboflow.util.http.post", return_value=response) as post:
            model.predict(source)
        post.assert_called_once()
        data = post.call_args.kwargs["data"]
        return base64.b64decode(data) if isinstance(data, str) else data.fields["file"][1]

    def test_grayscale_png_matches_8_bit_input_before_encoding_and_resize(self):
        resize = {"resize": {"format": "Stretch", "width": 20, "height": 8}}
        models = [
            InstanceSegmentationModel("test", "ws/project/1"),
            ObjectDetectionModel("test", "ws/project/1", preprocessing=resize),
            ClassificationModel("test", "ws/project/1"),
            KeypointDetectionModel("test", "ws/project/1"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "depth.png")
            control = str(Path(tmp) / "control.png")
            Image.fromarray(self.pixels).save(path)
            Image.fromarray(self.reference).save(control)
            for model in models:
                with self.subTest(model=type(model).__name__):
                    expected = self.upload(model, control)
                    self.assertEqual(self.upload(model, path), expected)

    def test_grayscale_array_matches_8_bit_input_in_either_byte_order(self):
        import numpy as np

        for cls in (InstanceSegmentationModel, ObjectDetectionModel):
            model = cls("test", "ws/project/1")
            expected = self.upload(model, self.reference)
            for dtype in ("<u2", ">u2"):
                with self.subTest(model=cls.__name__, dtype=dtype):
                    array = self.pixels.astype(dtype)
                    array.setflags(write=False)
                    self.assertEqual(self.upload(model, array), expected)
                    np.testing.assert_array_equal(array, self.pixels)
