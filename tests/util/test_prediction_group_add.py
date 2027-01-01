import tempfile
import unittest
import warnings
from pathlib import Path

from roboflow.config import CLASSIFICATION_MODEL, OBJECT_DETECTION_MODEL
from roboflow.util.prediction import Prediction, PredictionGroup

IMAGE = "tests/images/rabbit.JPG"
DIMS = {"width": 1024, "height": 992}
BOX = {"x": 300, "y": 200, "width": 120, "height": 90, "class": "rabbit", "confidence": 0.91}


class TestPredictionGroupAdd(unittest.TestCase):
    def test_first_add_renders_like_a_populated_group(self):
        import cv2
        import numpy as np

        group = PredictionGroup.create_prediction_group({"predictions": []}, IMAGE, OBJECT_DETECTION_MODEL, DIMS)
        group.add_prediction(Prediction(dict(BOX), IMAGE))
        populated = PredictionGroup.create_prediction_group(
            {"predictions": [dict(BOX)]}, IMAGE, OBJECT_DETECTION_MODEL, DIMS
        )

        with tempfile.TemporaryDirectory() as tmp:
            actual = str(Path(tmp, "added.png"))
            expected = str(Path(tmp, "populated.png"))
            group.save(actual)
            populated.save(expected)
            rendered = cv2.imread(actual)
            self.assertIsNotNone(rendered)
            self.assertFalse(np.array_equal(rendered, cv2.imread(IMAGE)))
            np.testing.assert_array_equal(rendered, cv2.imread(expected))

    def test_first_prediction_sets_type_and_later_predictions_do_not_replace_it(self):
        group = PredictionGroup(DIMS, "initial.jpg")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for _ in range(2):
                group.add_prediction(Prediction({"top": "rabbit"}, IMAGE, CLASSIFICATION_MODEL))
        self.assertEqual(group.base_image_path, IMAGE)
        with self.assertWarnsRegex(UserWarning, "different type"):
            group.add_prediction(Prediction(dict(BOX), IMAGE))
        self.assertEqual(group.base_prediction_type, CLASSIFICATION_MODEL)
        self.assertEqual(len(group), 3)
