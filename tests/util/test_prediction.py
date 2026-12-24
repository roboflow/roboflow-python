import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from roboflow.config import (
    CLASSIFICATION_MODEL,
    INSTANCE_SEGMENTATION_MODEL,
    KEYPOINT_DETECTION_MODEL,
    OBJECT_DETECTION_MODEL,
    SEMANTIC_SEGMENTATION_MODEL,
    TYPE_KEYPOINT_DETECTION,
)
from roboflow.core.training import TrainedModel
from roboflow.models.object_detection import ObjectDetectionModel
from roboflow.util.prediction import Prediction, PredictionGroup
from tests.helpers import get_version

IMAGE_PATH = "tests/images/rabbit.JPG"
BOX = {"x": 300.5, "y": 200.5, "width": 120.0, "height": 90.0, "class": "rabbit", "confidence": 0.91}


class TestPredictionJson(unittest.TestCase):
    def test_in_memory_frame_has_no_json_path(self):
        import numpy as np

        frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        original = frame.copy()
        dims = {"width": "4", "height": "3"}
        group = PredictionGroup.create_prediction_group(
            {"predictions": [dict(BOX), dict(BOX, x=2)]}, frame, OBJECT_DETECTION_MODEL, dims
        )
        expected = [dict(BOX, x=x, image_path=None, prediction_type=OBJECT_DETECTION_MODEL) for x in (BOX["x"], 2)]

        self.assertEqual(json.loads(json.dumps(group.json())), {"predictions": expected, "image": dims})
        self.assertEqual(str(group), "".join(json.dumps(row, indent=2) + "\n\n" for row in expected))
        for prediction, row in zip(group, expected):
            self.assertEqual(json.loads(json.dumps(prediction.json())), row)
            self.assertEqual(json.loads(str(prediction)), row)
            self.assertEqual(json.loads(repr(prediction)), row)
            self.assertIs(prediction.image_path, frame)
            self.assertIs(prediction["image_path"], frame)
        self.assertIs(group.base_image_path, frame)
        np.testing.assert_array_equal(frame, original)

    def test_file_paths_and_urls_remain_strings(self):
        for source in (IMAGE_PATH, "https://example.com/image.jpg"):
            with self.subTest(source=source):
                prediction = Prediction(dict(BOX), source)
                self.assertEqual(json.loads(str(prediction))["image_path"], source)
                self.assertEqual(prediction.json()["image_path"], source)


class TestPredictionSave(unittest.TestCase):
    def _save(self, prediction):
        """Save the prediction as a PNG, so pixels aren't altered by compression, and read it back."""
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            output_path = os.path.join(tmp, "prediction.png")
            prediction.save(output_path)
            image = cv2.imread(output_path)
        self.assertIsNotNone(image)
        return image

    @mock.patch("roboflow.util.http.post")
    def test_save_one_prediction_from_numpy_matches_the_local_file(self, post):
        import cv2
        import numpy as np

        bgr = np.full((90, 160, 3), (21, 93, 218), dtype=np.uint8)
        trained = TrainedModel("key", "ws", "proj", "ws/model", model_type="yolov11")
        legacy = ObjectDetectionModel("key", "ws/proj/1", version="1")
        boxes = [dict(BOX, x=x, y=48, width=30, height=30) for x in (36, 120)]
        post.return_value.json.side_effect = lambda: {"predictions": [box.copy() for box in boxes]}

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "source.png")
            self.assertTrue(cv2.imwrite(path, bgr))
            for client, frame in ((trained, bgr[..., ::-1]), (legacy, bgr.copy())):
                with self.subTest(client=type(client).__name__):
                    original = frame.copy()
                    frame.setflags(write=False)
                    prediction = client.predict(frame)[1]
                    expected = self._save(client.predict(path)[1])
                    rendered = self._save(prediction)
                    np.testing.assert_array_equal(rendered, expected)
                    np.testing.assert_array_equal(rendered[48, 21], bgr[48, 21])  # first box not drawn
                    np.testing.assert_array_equal(rendered[48, 105], (255, 0, 0))
                    np.testing.assert_array_equal(frame, original)

    @mock.patch("roboflow.util.http.post")
    def test_single_channel_vector_uses_the_opencv_encoder_dimensions(self, post):
        import numpy as np

        client = ObjectDetectionModel("key", "ws/proj/1", version="1")
        post.return_value.json.return_value = {"predictions": [dict(BOX)]}
        group = client.predict(np.full(64, 84, np.uint8))
        rendered = self._save(group[0])
        dims = group.image_dims
        self.assertEqual(rendered.shape, (int(dims["height"]), int(dims["width"]), 3))
        self.assertTrue(np.all(rendered == 84))

    def test_object_detection_draws_the_label_on_its_background(self):
        import cv2
        import numpy as np

        image = self._save(Prediction(dict(BOX), IMAGE_PATH, prediction_type=OBJECT_DETECTION_MODEL))

        # The label background is filled with the stroke color, so white pixels in it can only be the label text.
        text_width, text_height = cv2.getTextSize("rabbit", cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
        left = int(BOX["x"] - BOX["width"] / 2)
        top = int(BOX["y"] - BOX["height"] / 2)
        label = image[top + 1 : top + int(1.5 * text_height), left : left + text_width + 1]
        self.assertTrue(np.all(label[0, -1] == (255, 0, 0)))
        self.assertTrue(np.any(np.all(label == 255, axis=-1)))

    @mock.patch("roboflow.util.http.post")
    def test_project_colors_are_applied_per_detection(self, post):
        colors = {"rabbit": "#eD412a", "fox": "#01ABCF"}
        post.return_value.json.return_value = {
            "predictions": [dict(BOX), {**BOX, "x": 500, "class": "fox"}, {**BOX, "x": 700, "class": "other"}]
        }
        version = get_version(colors=colors)
        bundle = {"models": [{"modelId": "workspace/detector", "modelType": "yolov11"}]}
        with (
            mock.patch("roboflow.adapters.rfapi.list_trainings_for_version", return_value=[{"trainingId": "run"}]),
            mock.patch("roboflow.adapters.rfapi.get_training", return_value=bundle),
        ):
            group = version.models()[0].predict(IMAGE_PATH)
        self.assertNotIn("colors", post.call_args.args[0])

        # Sample each left edge away from the label. OpenCV returns BGR.
        with self.subTest("group"):
            image = self._save(group)
            self.assertEqual(tuple(image[200, 240]), (42, 65, 237))
            self.assertEqual(tuple(image[200, 440]), (207, 171, 1))
            self.assertEqual(tuple(image[200, 640]), (255, 0, 0))
        with self.subTest("single"):
            self.assertEqual(tuple(self._save(group[0])[200, 240]), (42, 65, 237))
        self.assertEqual(colors["rabbit"], "#eD412a")

    @mock.patch("roboflow.util.http.post")
    def test_legacy_keypoint_model_keeps_project_colors(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"predictions": [dict(BOX, keypoints=[])]}
        version = get_version(type=TYPE_KEYPOINT_DETECTION, model={"id": "pose"}, colors={"rabbit": "#FF0000"})
        with self.assertWarns(DeprecationWarning):
            model = version.model
        self.assertEqual(tuple(self._save(model.predict(IMAGE_PATH))[200, 240]), (0, 0, 255))

    def test_polygon_and_keypoint_box_colors(self):
        points = [{"x": 240, "y": 155}, {"x": 360, "y": 155}, {"x": 240, "y": 245}]
        for kind in (INSTANCE_SEGMENTATION_MODEL, KEYPOINT_DETECTION_MODEL):
            prediction = Prediction(
                dict(BOX, points=points, keypoints=[]), IMAGE_PATH, kind, colors={"rabbit": "#FF0000"}
            )
            for result in (prediction, PredictionGroup({}, IMAGE_PATH, prediction)):
                with self.subTest(kind=kind, result=type(result)):
                    self.assertEqual(tuple(self._save(result)[200, 240]), (0, 0, 255))

    def test_unsupported_color_uses_default(self):
        prediction = Prediction(dict(BOX), IMAGE_PATH, colors={"rabbit": "#oops"})
        self.assertEqual(tuple(self._save(prediction)[200, 240]), (255, 0, 0))

    def test_numeric_colors_keep_opencv_order(self):
        prediction = Prediction(dict(BOX), IMAGE_PATH, colors={"rabbit": (10, 20, 30)})
        for result in (prediction, PredictionGroup({}, IMAGE_PATH, prediction)):
            with self.subTest(result=type(result)):
                self.assertEqual(tuple(self._save(result)[200, 240]), (10, 20, 30))

    def test_classification_text_colors(self):
        import numpy as np

        for colors in ({"rabbit": "#FF0000"}, {}):
            prediction = Prediction({"top": "rabbit", "confidence": 0.91}, IMAGE_PATH, CLASSIFICATION_MODEL, colors)
            group = PredictionGroup({}, IMAGE_PATH, prediction)
            for result, default in ((prediction, (255, 0, 0)), (group, (0, 0, 0))):
                with self.subTest(colors=colors, result=type(result)):
                    border = self._save(result)[:100]
                    expected = (0, 0, 255) if colors else default
                    self.assertTrue(np.any(np.all(border == expected, axis=-1)))

    def test_keypoint_detection(self):
        image = self._save(Prediction(dict(BOX, keypoints=[]), IMAGE_PATH, prediction_type=KEYPOINT_DETECTION_MODEL))
        self.assertEqual(image.shape, (992, 1024, 3))

    def test_classification(self):
        prediction = Prediction(
            {"top": "rabbit", "confidence": 0.91, "predictions": [{"class": "rabbit", "confidence": 0.91}]},
            IMAGE_PATH,
            prediction_type=CLASSIFICATION_MODEL,
        )
        image = self._save(prediction)
        # The label goes on a border around the image.
        self.assertEqual(image.shape, (992 + 200, 1024 + 200, 3))

    def test_semantic_segmentation(self):
        import base64

        import cv2
        import numpy as np

        mask = np.zeros((992, 1024), np.uint8)
        mask[100:300, 100:300] = 255
        encoded_mask = base64.b64encode(cv2.imencode(".png", mask)[1].tobytes()).decode()
        prediction = Prediction(
            {"segmentation_mask": encoded_mask, "class_map": {"1": "rabbit"}},
            IMAGE_PATH,
            prediction_type=SEMANTIC_SEGMENTATION_MODEL,
        )

        image = self._save(prediction)

        self.assertEqual(image.shape, (992, 1024, 3))

    @mock.patch("urllib.request.urlopen")
    def test_hosted_https_image(self, urlopen):
        urlopen.return_value.read.return_value = Path(IMAGE_PATH).read_bytes()

        image = self._save(Prediction(dict(BOX), "https://example.com/rabbit.jpg"))

        urlopen.assert_called_once()
        self.assertEqual(image.shape, (992, 1024, 3))


class TestPredictionGroupArraySave(unittest.TestCase):
    @mock.patch("roboflow.util.http.post")
    def test_predict_then_save_matches_the_same_file_for_rgb_and_opencv_inputs(self, post):
        import cv2
        import numpy as np

        rgb = np.empty((80, 96, 3), dtype=np.uint8)
        rgb[:, :48] = (212, 31, 57)
        rgb[:, 48:] = (14, 91, 203)
        expected_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        trained = TrainedModel("key", "ws", "proj", "ws/model", model_type="yolov11")
        legacy = ObjectDetectionModel("key", "ws/proj/1", version="1")
        box = dict(BOX, x=36, y=40, width=24, height=20)

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "source.png")
            self.assertTrue(cv2.imwrite(path, expected_bgr))
            for client, source in ((trained, rgb), (legacy, rgb[..., ::-1])):
                original = source.copy()
                source.setflags(write=False)
                for count in (0, 1):
                    with self.subTest(client=type(client).__name__, count=count):
                        post.return_value.json.side_effect = lambda: {"predictions": [box.copy() for _ in range(count)]}
                        reference = str(Path(directory) / "reference.png")
                        client.predict(path).save(reference)
                        group = client.predict(source)
                        self.assertIs(group.base_image_path, source)
                        for index in range(2):
                            target = str(Path(directory) / f"array-{index}.png")
                            group.save(target)
                            rendered = cv2.imread(target)
                            np.testing.assert_array_equal(rendered, cv2.imread(reference))
                            np.testing.assert_array_equal(rendered[-1], expected_bgr[-1])
                            if count:
                                self.assertTupleEqual(tuple(rendered[30, 24]), (255, 0, 0))
                        np.testing.assert_array_equal(source, original)

    def test_normalizes_supported_array_inputs_for_annotation(self):
        import cv2
        import numpy as np

        gray = np.full((8, 16), 84, np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            for source, is_bgr, expected in (
                (gray, False, (84, 84, 84)),
                (gray[..., None], True, (84, 84, 84)),
                (np.full((8, 16, 3), (True, True, False), np.bool_), True, (255, 255, 0)),
                (np.full((8, 16, 3), (-5.0, 52.6, 280.0), np.float32), True, (0, 53, 255)),
                (np.full((8, 16), 512, np.uint16), True, (255, 255, 255)),
                (np.full((8, 16, 4), (193, 48, 20, 0), np.uint8), False, (20, 48, 193)),
                (np.full((8, 16, 4), (20, 48, 193, 0), np.uint8), True, (20, 48, 193)),
            ):
                with self.subTest(shape=source.shape, dtype=source.dtype, is_bgr=is_bgr):
                    group = PredictionGroup({}, source, numpy_image_is_bgr=is_bgr)
                    target = str(Path(directory) / "array.png")
                    group.save(target)
                    image = cv2.imread(target, cv2.IMREAD_UNCHANGED)
                    self.assertEqual(image.shape, (8, 16, 3))
                    self.assertTrue(np.all(image == expected))


if __name__ == "__main__":
    unittest.main()
