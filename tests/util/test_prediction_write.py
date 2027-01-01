import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from roboflow.util.prediction import Prediction, PredictionGroup


class TestPredictionWrite(unittest.TestCase):
    def setUp(self):
        image = "tests/images/rabbit.JPG"
        box = {"x": 300, "y": 200, "width": 120, "height": 90, "class": "rabbit", "confidence": 0.91}
        prediction = Prediction(box, image)
        self.outputs = (prediction, PredictionGroup({"width": 1024, "height": 992}, image, prediction))

    def test_false_return_reports_the_destination(self):
        for output in self.outputs:
            with self.subTest(kind=type(output).__name__), patch("cv2.imwrite", return_value=False) as write:
                with self.assertRaises(OSError) as caught:
                    output.save("result.png")
                self.assertIn("result.png", str(caught.exception))
                write.assert_called_once()

    def test_preserves_opencv_exceptions(self):
        import cv2

        error = cv2.error("unsupported encoder")
        for output in self.outputs:
            with self.subTest(kind=type(output).__name__), patch("cv2.imwrite", side_effect=error):
                with self.assertRaises(cv2.error) as caught:
                    output.save("result.png")
                self.assertIs(caught.exception, error)

    def test_success_still_writes_a_readable_png_and_returns_none(self):
        import cv2

        for output in self.outputs:
            with self.subTest(kind=type(output).__name__), tempfile.TemporaryDirectory() as tmp:
                destination = str(Path(tmp, "result.png"))
                self.assertIsNone(output.save(destination))
                self.assertEqual(cv2.imread(destination).shape, (992, 1024, 3))
