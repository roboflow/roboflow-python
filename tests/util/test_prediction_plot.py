import unittest
from unittest.mock import patch

from roboflow.config import OBJECT_DETECTION_MODEL
from roboflow.core.training import TrainedModel
from roboflow.models.object_detection import ObjectDetectionModel
from roboflow.util.prediction import PredictionGroup


class TestPredictionPlot(unittest.TestCase):
    def assert_plot(self, result, expected_pixels, expected_boxes):
        import matplotlib.pyplot as plt
        import numpy as np

        with patch.object(plt, "show") as show:
            result.plot(stroke=3)
        figure = plt.gcf()
        try:
            show.assert_called_once_with()
            (axes,) = figure.axes
            (image,) = axes.images
            np.testing.assert_array_equal(image.get_array(), expected_pixels)
            boxes = [(p.get_xy(), p.get_width(), p.get_height(), p.get_linewidth()) for p in axes.patches]
            self.assertEqual(boxes, expected_boxes)
        finally:
            plt.close(figure)

    def predict(self, model, frame):
        boxes = [
            {"class": "a", "x": 3, "y": 2, "width": 2, "height": 2},
            {"class": "b", "x": 5, "y": 4, "width": 4, "height": 2},
        ]
        with patch("roboflow.util.http.post") as post:
            post.return_value.json.return_value = {"predictions": boxes}
            group = model.predict(frame)
            post.assert_called_once()
        return group

    def test_shared_rgb_and_legacy_bgr_predictions(self):
        import numpy as np

        rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        rgb[:, :4] = [220, 35, 10]
        rgb[:, 4:] = [10, 70, 190]
        shared = TrainedModel("test", "workspace", "detector", "detector/1", "rfdetr-base")
        legacy = ObjectDetectionModel("test", "workspace/detector/1", version="1")
        boxes = [((2, 1), 2, 2, 3), ((3, 3), 4, 2, 3)]

        for model, frame in ((shared, rgb.copy()), (legacy, rgb[..., ::-1])):
            with self.subTest(model=type(model).__name__):
                original = frame.copy()
                group = self.predict(model, frame)
                self.assert_plot(group, rgb, boxes)
                self.assert_plot(group[1], rgb, boxes[1:])
                rebuilt = PredictionGroup({}, frame)
                for prediction in group:
                    rebuilt.add_prediction(prediction)
                self.assert_plot(rebuilt, rgb, boxes)
                np.testing.assert_array_equal(frame, original)
                self.assertIs(group.base_image_path, frame)
                self.assertIs(group[1].image_path, frame)

    def test_single_channel_opencv_frame(self):
        import numpy as np

        gray = np.arange(48, dtype=np.uint8).reshape(6, 8, 1)
        legacy = ObjectDetectionModel("test", "workspace/detector/1", version="1")
        group = self.predict(legacy, gray)
        self.assert_plot(group[0], np.repeat(gray, 3, axis=2), [((2, 1), 2, 2, 3)])

    def test_opencv_boolean_frame_uses_full_brightness(self):
        import numpy as np

        frame = np.zeros((6, 8, 3), dtype=bool)
        frame[..., 0] = True
        response = {"predictions": [{"class": "a", "x": 3, "y": 2, "width": 2, "height": 2}]}
        group = PredictionGroup.create_prediction_group(
            response, frame, OBJECT_DETECTION_MODEL, {"width": 8, "height": 6}, numpy_image_is_bgr=True
        )
        expected = frame[..., ::-1].astype(np.uint8) * 255
        for result in (group, group[0]):
            self.assert_plot(result, expected, [((2, 1), 2, 2, 3)])

    def test_predictions_without_channel_order_metadata(self):
        import numpy as np

        frame = np.full((6, 8, 3), [110, 30, 75], dtype=np.uint8)
        model = TrainedModel("test", "workspace", "detector", "detector/1", "rfdetr-base")
        group = self.predict(model, frame)
        # Instances serialized by older SDK versions lack channel-order metadata.
        for obj in (group, *group):
            vars(obj).pop("_numpy_image_is_bgr", None)
        self.assert_plot(group, frame, [((2, 1), 2, 2, 3), ((3, 3), 4, 2, 3)])
        self.assert_plot(group[0], frame, [((2, 1), 2, 2, 3)])
        empty = PredictionGroup({}, frame)
        del empty._numpy_image_is_bgr
        empty.add_prediction(group[0])
        self.assert_plot(empty, frame, [((2, 1), 2, 2, 3)])
