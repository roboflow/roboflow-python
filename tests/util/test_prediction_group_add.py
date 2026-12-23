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

    def test_same_frame_keeps_both_predictions(self):
        import numpy as np

        frame = np.zeros((992, 1024, 3), dtype=np.uint8)
        group = PredictionGroup(DIMS, frame)
        first = Prediction(dict(BOX), frame)
        second = Prediction(dict(BOX, x=600), frame)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            group.add_prediction(first)
            group.add_prediction(second)
        self.assertIs(group.base_image_path, frame)
        self.assertIs(group[0], first)
        self.assertIs(group[1], second)

    def test_different_sources_warn_without_printing_pixels(self):
        import numpy as np

        frame = np.full((2, 2, 3), 123, dtype=np.uint8)
        for source, other in ((frame, frame.copy()), (frame, IMAGE), (IMAGE, frame), (IMAGE, "other.jpg")):
            with self.subTest(source=type(source), other=type(other)):
                group = PredictionGroup(DIMS, source, Prediction(dict(BOX), source))
                with self.assertWarnsRegex(UserWarning, "different image") as caught:
                    group.add_prediction(Prediction(dict(BOX), other))
                self.assertNotIn("123", str(caught.warning))
                self.assertIs(group.base_image_path, source)
                self.assertEqual(len(group), 2)

    def test_first_frame_sets_channel_order_for_save(self):
        import cv2
        import numpy as np

        frame = np.full((80, 120, 3), (10, 20, 200), dtype=np.uint8)
        frame.setflags(write=False)
        with tempfile.TemporaryDirectory() as tmp:
            for bgr, group_bgr in ((True, False), (False, False), (False, True)):
                for constructor in (True, False):
                    with self.subTest(bgr=bgr, group_bgr=group_bgr, constructor=constructor):
                        pred = Prediction(dict(BOX, x=30, y=40, width=10, height=12), frame, numpy_image_is_bgr=bgr)
                        args = (pred,) if constructor else ()
                        group = PredictionGroup({}, frame, *args, numpy_image_is_bgr=group_bgr)
                        if not constructor:
                            group.add_prediction(pred)
                        target = str(Path(tmp, "result.png"))
                        group.save(target)
                        expected = (10, 20, 200) if bgr or group_bgr else (200, 20, 10)
                        np.testing.assert_array_equal(cv2.imread(target)[-1, -1], expected)
