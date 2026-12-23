import base64
import io
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, TiffImagePlugin, TiffTags

from roboflow.core.training import TrainedModel
from roboflow.models.classification import ClassificationModel
from roboflow.models.keypoint_detection import KeypointDetectionModel
from roboflow.models.object_detection import ObjectDetectionModel
from roboflow.util.prediction import plot_image


class TestLocalPredictionOrientation(unittest.TestCase):
    colors = [(222, 30, 30), (30, 222, 30), (30, 30, 222), (222, 222, 30)]
    # Indices of the source quadrants at top left, top right, bottom left and bottom right.
    orientations = {
        1: (0, 1, 2, 3),
        2: (1, 0, 3, 2),
        3: (3, 2, 1, 0),
        4: (2, 3, 0, 1),
        5: (0, 2, 1, 3),
        6: (2, 0, 3, 1),
        7: (3, 1, 2, 0),
        8: (1, 3, 0, 2),
    }

    def make_photo(self, path, orientation, wide_tag=False):
        photo = Image.new("RGB", (100, 60))
        for color, bounds in zip(self.colors, [(0, 0, 50, 30), (50, 0, 100, 30), (0, 30, 50, 60), (50, 30, 100, 60)]):
            photo.paste(color, bounds)
        if wide_tag:
            # Some JPEGs store Orientation as a four-byte integer. Pillow and
            # OpenCV can interpret the same tag differently.
            directory = TiffImagePlugin.ImageFileDirectory_v2(prefix=b"MM")
            directory[274] = orientation
            directory.tagtype[274] = TiffTags.LONG
            stream = io.BytesIO()
            directory.save(stream)
            exif = b"Exif\0\0" + stream.getvalue()
        else:
            exif = photo.getexif()
            exif[274] = orientation
        photo.save(path, quality=98, exif=exif)

    def assert_quadrants(self, image, orientation):
        import numpy as np

        pixels = np.asarray(image)
        h, w = pixels.shape[:2]
        self.assertEqual((w, h), (60, 100) if orientation >= 5 else (100, 60))
        samples = [pixels[y, x] for y in (h // 4, 3 * h // 4) for x in (w // 4, 3 * w // 4)]
        np.testing.assert_allclose(samples, [self.colors[i] for i in self.orientations[orientation]], atol=8)

    def test_local_images_use_one_coordinate_system_for_upload_plot_and_save(self):
        import cv2
        import matplotlib.pyplot as plt
        import numpy as np

        model = TrainedModel("test", "ws", "project", "ws/model", model_type="rfdetr-base")
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "prediction.png")
            cases = [(ext, o, False) for ext in ("jpg", "png", "webp") for o in self.orientations]
            cases.append(("jpg", 6, True))
            for ext, orientation, wide_tag in cases:
                with self.subTest(ext=ext, orientation=orientation, wide_tag=wide_tag):
                    photo = str(Path(tmp) / f"camera.{ext}")
                    self.make_photo(photo, orientation, wide_tag)
                    width, height = (60, 100) if orientation >= 5 else (100, 60)
                    box = {"x": 12, "y": height - 10, "width": 8, "height": 8, "confidence": 0.9, "class": "item"}
                    response = Mock(status_code=200)
                    response.json.return_value = {"predictions": [box]}
                    with patch("roboflow.util.http.post", return_value=response) as post:
                        result = model.predict(photo)
                    jpeg = post.call_args.kwargs["data"].fields["file"][1]
                    with Image.open(io.BytesIO(jpeg)) as uploaded:
                        self.assert_quadrants(uploaded, orientation)
                        self.assertIn(uploaded.getexif().get(274), (None, 1))
                    self.assertEqual(result.image_dims, {"width": str(width), "height": str(height)})
                    fig, axes = plot_image(photo)
                    try:
                        self.assert_quadrants(axes.images[0].get_array(), orientation)
                    finally:
                        plt.close(fig)
                    for prediction in (result, result[0]):
                        prediction.save(output)
                        saved = cv2.imread(output)
                        self.assert_quadrants(cv2.cvtColor(saved, cv2.COLOR_BGR2RGB), orientation)
                        # The top edge of the box, above its label.
                        np.testing.assert_array_equal(saved[height - 14, 12], (255, 0, 0))

    def test_legacy_local_uploads_use_the_display_orientation(self):
        models = [
            ObjectDetectionModel("test", "ws/project/1"),
            ClassificationModel("test", "ws/project/1"),
            KeypointDetectionModel("test", "ws/project/1"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for model, ext in product(models, ("jpg", "png", "webp")):
                with self.subTest(model=type(model).__name__, ext=ext):
                    photo = str(Path(tmp) / f"camera.{ext}")
                    self.make_photo(photo, 6)
                    response = Mock(status_code=200)
                    response.json.return_value = {"predictions": [], "top": "item", "confidence": 0.9}
                    with patch("roboflow.util.http.post", return_value=response) as post:
                        model.predict(photo)
                    payload = base64.b64decode(post.call_args.kwargs["data"])
                    with Image.open(io.BytesIO(payload)) as uploaded:
                        self.assert_quadrants(uploaded, 6)
                        self.assertIn(uploaded.getexif().get(274), (None, 1))

    def test_local_jpeg_ignores_xmp_only_orientation_and_unreadable_optional_exif(self):
        model = TrainedModel("test", "ws", "project", "ws/model", model_type="rfdetr-base")
        with tempfile.TemporaryDirectory() as tmp:
            photo = str(Path(tmp) / "camera.jpg")
            image = Image.new("RGB", (100, 60))
            for metadata in (
                {"xmp": b'<rdf:Description tiff:Orientation="6"/>'},
                {"exif": b"Exif\0\0unreadable"},
            ):
                with self.subTest(metadata=list(metadata)):
                    image.save(photo, **metadata)
                    response = Mock(status_code=200)
                    response.json.return_value = {"predictions": []}
                    with patch("roboflow.util.http.post", return_value=response) as post:
                        result = model.predict(photo)
                    with Image.open(io.BytesIO(post.call_args.kwargs["data"].fields["file"][1])) as encoded:
                        self.assertEqual(encoded.size, (100, 60))
                    self.assertEqual(result.image_dims, {"width": "100", "height": "60"})

    def test_stretch_maps_predictions_back_only_when_the_oriented_image_was_resized(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = str(Path(tmp) / "camera.jpg")
            self.make_photo(photo, 6)  # 60 wide, 100 high after orientation
            for target, upload_size in (((80, 120), (60, 100)), ((30, 50), (30, 50))):
                with self.subTest(target=target):
                    model = ObjectDetectionModel(
                        "test",
                        "ws/project/1",
                        preprocessing={"resize": {"format": "Stretch", "width": target[0], "height": target[1]}},
                    )
                    w, h = upload_size
                    box = {
                        "x": w // 2,
                        "y": h // 2,
                        "width": w // 5,
                        "height": h // 5,
                        "class": "item",
                        "confidence": 0.9,
                    }
                    response = Mock(status_code=200)
                    response.json.return_value = {"predictions": [box]}
                    with patch("roboflow.util.http.post", return_value=response) as post:
                        result = model.predict(photo)
                    with Image.open(io.BytesIO(base64.b64decode(post.call_args.kwargs["data"]))) as uploaded:
                        self.assertEqual(uploaded.size, upload_size)
                    self.assertEqual(tuple(result[0][k] for k in ("x", "y", "width", "height")), (30, 50, 12, 20))

    def test_two_stage_ocr_crops_the_pixels_seen_by_the_detector(self):
        from roboflow.core.workspace import Workspace

        with tempfile.TemporaryDirectory() as tmp:
            photo = str(Path(tmp) / "camera.jpg")
            self.make_photo(photo, 6)
            workspace = Workspace({"workspace": {"name": "ws", "projects": [], "url": "ws"}}, "test", "", "")
            project = Mock(type="object-detection")
            project.version.return_value.model = ObjectDetectionModel("test", "ws/project/1")
            response = Mock(status_code=200)
            box = {"x": 15, "y": 25, "width": 8, "height": 8, "class": "item", "confidence": 0.9}
            response.json.return_value = {"predictions": [box]}
            with (
                patch.object(workspace, "project", return_value=project),
                patch("roboflow.util.http.post", return_value=response) as post,
                patch("roboflow.util.two_stage_utils.ocr_infer", return_value={"results": []}) as ocr,
            ):
                workspace.two_stage_ocr(photo, "project", 1)
            with Image.open(io.BytesIO(base64.b64decode(post.call_args.kwargs["data"]))) as uploaded:
                self.assertEqual(ocr.call_args.args[0].getpixel((4, 4)), uploaded.getpixel((15, 25)))

    def test_png_orientation_after_pixel_data(self):
        from roboflow.util.image_utils import load_local_prediction_bgr, open_local_prediction_image

        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "late.png"
            for animated in (False, True):
                self.make_photo(photo, 6)
                if animated:
                    with Image.open(photo) as source:
                        frame = source.copy()
                    other = Image.new("RGB", frame.size)
                    frame.save(photo, save_all=True, append_images=[other], exif=frame.info["exif"])
                data = photo.read_bytes()
                # Move the intact eXIf chunk immediately before IEND.
                start = data.index(b"eXIf") - 4
                end = start + 12 + int.from_bytes(data[start : start + 4], "big")
                photo.write_bytes(data[:start] + data[end:-12] + data[start:end] + data[-12:])
                with open_local_prediction_image(str(photo)) as image:
                    self.assert_quadrants(image, 6)
                self.assert_quadrants(load_local_prediction_bgr(str(photo))[:, :, ::-1], 6)

    def test_saving_a_png_keeps_the_opencv_decoder(self):
        from roboflow.util.prediction import PredictionGroup

        with tempfile.TemporaryDirectory() as tmp:
            source = str(Path(tmp) / "image.png")
            output = str(Path(tmp) / "output.png")
            Image.new("RGB", (20, 30), (34, 100, 170)).save(source)
            group = PredictionGroup({"width": "20", "height": "30"}, source)
            with patch.object(Image, "open", side_effect=AssertionError("unexpected Pillow decode")):
                group.save(output)
            with Image.open(output) as saved:
                self.assertEqual(saved.getpixel((10, 15)), (34, 100, 170))
