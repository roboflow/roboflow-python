import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from roboflow.core.training import TrainedModel
from roboflow.util.prediction import Prediction


class TestOrientedPredictions(unittest.TestCase):
    # A 3:4:5 triangle gives integral corners without rounding the angle.
    corners = [(75, 50), (155, 110), (125, 150), (45, 90)]
    reverse_corners = [(245, 110), (325, 50), (355, 90), (275, 150)]

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = str(Path(directory.name, "source.png"))
        Image.new("RGB", (520, 200)).save(source)
        self.output = str(Path(directory.name, "annotated.png"))
        angle = math.atan2(3, 4)
        colors = {"forklift": "#eD412a", "lift": "#01ABCF"}
        model = TrainedModel("test", "ws", "project", "ws/model", "rfdetr-obb-example", colors=colors)
        with patch("roboflow.util.http.post") as post:
            post.return_value.json.return_value = {
                "task_type": "oriented-object-detection",
                "predictions": [
                    {"class": "forklift", "obb": [100, 100, 100, 50, angle], "heading": True},
                    {"class": "lift", "obb": [300, 100, 100, 50, -angle], "heading": False},
                ],
            }
            self.group = model.predict(source)
        # An optional null field on a regular box is not native OBB geometry.
        box = {"class": "box", "x": 460, "y": 100, "width": 60, "height": 80, "obb": None}
        self.group.add_prediction(Prediction(box, source))
        self.original = deepcopy(self.group.json())

    def test_plot(self):
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.colors import to_rgba

        for result in (self.group[0], self.group):
            with self.subTest(kind=type(result)), patch.object(plt, "show"):
                try:
                    result.plot(stroke=3)
                    axes = plt.gca()
                    first = axes.patches[0]
                    np.testing.assert_allclose(first.get_xy(), [*self.corners, self.corners[0]])
                    self.assertEqual(first.get_edgecolor(), to_rgba("#ed412a"))
                    self.assertEqual(first.get_linewidth(), 3)
                    (heading,) = axes.lines
                    np.testing.assert_allclose(heading.get_xydata(), [(100, 100), (140, 130)])
                    if result is self.group:
                        _, second, box = axes.patches
                        np.testing.assert_allclose(second.get_xy(), [*self.reverse_corners, self.reverse_corners[0]])
                        self.assertEqual(second.get_edgecolor(), to_rgba("#01abcf"))
                        self.assertEqual(box.get_xy(), (430, 60))
                finally:
                    plt.close()
                self.assertEqual(self.group.json(), self.original)

    def test_front_follows_short_width_without_expanding_image_limits(self):
        import matplotlib.pyplot as plt
        import numpy as np

        row = {"class": "forklift", "obb": [8, 20, 10, 40, -math.pi / 2], "heading": True}
        with patch.object(plt, "show"):
            try:
                Prediction(row, self.group.base_image_path).plot()
                axes = plt.gca()
                np.testing.assert_allclose(axes.lines[0].get_xydata(), [(8, 20), (8, 15)])
                self.assertEqual(axes.get_xlim(), (-0.5, 519.5))
            finally:
                plt.close()

    def test_save(self):
        for result in (self.group[0], self.group):
            with self.subTest(kind=type(result)):
                result.save(self.output)
                with Image.open(self.output) as image:
                    for point in [*self.corners, (60, 70), (120, 115)]:
                        self.assertEqual(image.getpixel(point), (237, 65, 42))
                    self.assertEqual(image.getpixel((80, 85)), (0, 0, 0))
                    if result is self.group:
                        for point in self.reverse_corners:
                            self.assertEqual(image.getpixel(point), (1, 171, 207))
                        self.assertEqual(image.getpixel((300, 100)), (0, 0, 0))
                        self.assertEqual(image.getpixel((430, 100)), (0, 0, 255))
                self.assertEqual(self.group.json(), self.original)
