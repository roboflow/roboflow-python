import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from roboflow.config import SEMANTIC_SEGMENTATION_MODEL
from roboflow.models.semantic_segmentation import SemanticSegmentationModel
from roboflow.util.prediction import PredictionGroup
from tests.models.test_semantic_segmentation import MOCK_RESPONSE

IMAGE = "tests/images/rabbit.JPG"


class TestSemanticOverlay(unittest.TestCase):
    @patch("roboflow.models.inference.http.post")
    def test_plot_preserves_image_coordinates_for_a_smaller_mask(self, post):
        import matplotlib.pyplot as plt

        post.return_value.json.return_value = dict(MOCK_RESPONSE)
        group = SemanticSegmentationModel("test", "workspace/project/1").predict(IMAGE)
        for result in (group[0], group):
            with self.subTest(kind=type(result).__name__), patch.object(plt, "show"):
                result.plot()
                figure = plt.gcf()
                try:
                    axes = figure.axes[0]
                    source, overlay = axes.images
                    self.assertEqual(source.get_array().shape[:2], (992, 1024))
                    self.assertEqual(overlay.get_array().shape[:2], (512, 512))
                    self.assertEqual(tuple(overlay.get_extent()), tuple(source.get_extent()))
                    self.assertEqual(axes.get_xlim(), tuple(source.get_extent()[:2]))
                    self.assertEqual(axes.get_ylim(), tuple(source.get_extent()[2:]))
                    self.assertEqual(overlay.get_interpolation(), "nearest")
                    self.assertEqual(overlay.get_alpha(), 0.6)
                finally:
                    plt.close(figure)

    def test_save_resizes_class_ids_without_mixing_neighbors(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            source = np.full((6, 12, 3), 200, dtype=np.uint8)
            path = str(Path(tmp, "source.png"))
            output = str(Path(tmp, "result.png"))
            self.assertTrue(cv2.imwrite(path, source))
            region = np.array([[0, 1, 0], [1, 0, 0]], dtype=np.uint8)
            full = region.repeat(3, axis=0).repeat(4, axis=1)
            expected = np.where(full[:, :, None] == 1, source, 80)
            # Reducing 3 rows to 2 samples the outer rows, not the middle one.
            larger = np.full((9, 12), 9, dtype=np.uint8)
            larger[::3] = full[::2]
            larger[2::3] = full[1::2]
            # Class 256 would disappear if the labels were cast directly to uint8.
            wide = region.astype(np.uint16) * 256
            wide_full = full.astype(np.uint16) * 256
            for mask in (region, region * 9, full, larger, wide, wide_full):
                encoded = base64.b64encode(cv2.imencode(".png", mask)[1]).decode()
                group = PredictionGroup.create_prediction_group(
                    {"segmentation_mask": encoded}, path, SEMANTIC_SEGMENTATION_MODEL, {"width": 12, "height": 6}
                )
                for result in (group[0], group):
                    with self.subTest(shape=mask.shape, label=mask.max(), kind=type(result).__name__):
                        Path(output).unlink(missing_ok=True)
                        result.save(output)
                        np.testing.assert_array_equal(cv2.imread(output), expected)
