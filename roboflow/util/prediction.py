import base64
import io
import json
import math
import os
import re
import urllib.parse
import urllib.request
import warnings

from PIL import Image

from roboflow.config import (
    CLASSIFICATION_MODEL,
    INSTANCE_SEGMENTATION_MODEL,
    KEYPOINT_DETECTION_MODEL,
    OBJECT_DETECTION_MODEL,
    PREDICTION_OBJECT,
    SEMANTIC_SEGMENTATION_MODEL,
)
from roboflow.util import http
from roboflow.util.image_utils import (
    load_local_prediction_bgr,
    mask_image,
    open_local_prediction_image,
    validate_image_path,
)


def plot_image(image_path, *, numpy_image_is_bgr=False):
    """Plot a local image, a hosted image, or a NumPy frame."""
    import matplotlib.pyplot as plt
    import numpy as np

    if isinstance(image_path, np.ndarray):
        frame = image_path
        if numpy_image_is_bgr:
            # The legacy OpenCV encoder sends an 8-bit JPEG and drops alpha.
            if frame.dtype == np.bool_:
                frame = frame.astype(np.uint8) * 255
            elif frame.dtype != np.uint8:
                frame = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
            if frame.ndim == 3:
                frame = frame[..., 0] if frame.shape[2] == 1 else frame[..., 2::-1]
        img = Image.fromarray(frame)
        if frame.ndim == 2:
            img = img.convert("RGB")
        figure, axes = plt.subplots()
        axes.imshow(img)  # type: ignore[attr-defined]
        return figure, axes

    validate_image_path(image_path)
    if urllib.parse.urlparse(os.fspath(image_path)).scheme in ("http", "https"):
        response = http.get(image_path)
        source = Image.open(io.BytesIO(response.content))
    else:
        source = open_local_prediction_image(image_path)
    with source as img:
        figure, axes = plt.subplots()
        axes.imshow(img)  # type: ignore[attr-defined]
    return figure, axes


def _is_oriented(prediction):
    """Identify native OBB rows in both raw dictionaries and Prediction objects."""
    row = prediction.json_prediction if isinstance(prediction, Prediction) else prediction
    return row["prediction_type"] == OBJECT_DETECTION_MODEL and row.get("obb") is not None and "heading" in row


def _obb_geometry(prediction):
    """Return the four corners and optional front segment in image coordinates."""
    # The angle is clockwise in radians in a y-down image. The front is
    # along the local +x axis, even when the width is the shorter side.
    cx, cy, width, height, angle = prediction["obb"]
    c, s = math.cos(angle), math.sin(angle)
    w, h = width / 2, height / 2
    corners = [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-w, -h), (w, -h), (w, h), (-w, h))]
    front = [(cx, cy), (cx + w * c, cy + w * s)] if prediction["heading"] else None
    return corners, front


def _draw_obb(image, prediction, stroke):
    """Draw native OBB geometry, rounding only for OpenCV rasterization."""
    import cv2
    import numpy as np

    color = prediction._save_color(prediction["class"])
    corners, front = _obb_geometry(prediction)
    cv2.polylines(image, [np.rint(corners).astype(np.int32)], isClosed=True, color=color, thickness=stroke)
    if front:
        cv2.polylines(image, [np.rint(front).astype(np.int32)], isClosed=False, color=color, thickness=stroke)


def plot_annotation(axes, prediction=None, stroke=1, transparency=60, colors=None):
    """
    Helper method to plot annotations

    :param axes: Matplotlib axes
    :param prediction: prediction dictionary from the Roboflow API
    :param stroke: line width to use when drawing rectangles and polygons
    :param transparency: alpha transparency of masks for semantic overlays
    :return:
    """
    from matplotlib import patches

    # Object Detection annotation

    colors = {} if colors is None else colors
    prediction = prediction or {}
    stroke_color = "r"

    if prediction["prediction_type"] in (OBJECT_DETECTION_MODEL, KEYPOINT_DETECTION_MODEL):
        if prediction["class"] in colors.keys():
            stroke_color = colors[prediction["class"]]

        if _is_oriented(prediction):
            corners, front = _obb_geometry(prediction)
            axes.add_patch(patches.Polygon(corners, linewidth=stroke, edgecolor=stroke_color, facecolor="none"))
            if front:
                axes.plot(*zip(*front), color=stroke_color, linewidth=stroke, scalex=False, scaley=False)
        else:
            height = prediction["height"]
            width = prediction["width"]
            x = prediction["x"]
            y = prediction["y"]
            rect = patches.Rectangle(
                (x - width / 2, y - height / 2),
                width,
                height,
                linewidth=stroke,
                edgecolor=stroke_color,
                facecolor="none",
            )
            # Plot Rectangle
            axes.add_patch(rect)
    elif prediction["prediction_type"] == CLASSIFICATION_MODEL:
        axes.set_title("Class: " + prediction["top"] + " | Confidence: " + str(prediction["confidence"]))
    elif prediction["prediction_type"] == INSTANCE_SEGMENTATION_MODEL:
        if prediction["class"] in colors.keys():
            stroke_color = colors[prediction["class"]]

        points = [[p["x"], p["y"]] for p in prediction["points"]]
        polygon = patches.Polygon(points, linewidth=stroke, edgecolor=stroke_color, facecolor="none")
        axes.add_patch(polygon)
    elif prediction["prediction_type"] == SEMANTIC_SEGMENTATION_MODEL:
        import matplotlib.image as mpimg

        encoded_mask = prediction["segmentation_mask"]
        mask_bytes = io.BytesIO(base64.b64decode(encoded_mask))
        mask = mpimg.imread(mask_bytes, format="JPG")
        alpha = transparency / 100
        # The model grid can differ from the displayed image in both dimensions.
        extent = axes.images[0].get_extent() if axes.images else None
        axes.imshow(mask, alpha=alpha, extent=extent, interpolation="nearest")


def _write_image(output_path, image):
    """Write an annotated image using OpenCV.

    Args:
        output_path: Destination filename.
        image: Annotated image array.

    Raises:
        OSError: If OpenCV returns False instead of writing the image.
    """
    import cv2

    if not cv2.imwrite(output_path, image):
        raise OSError(f"Failed to write prediction image to {output_path}")


class Prediction:
    _numpy_image_is_bgr = False

    def __init__(
        self,
        json_prediction,
        image_path,
        prediction_type=OBJECT_DETECTION_MODEL,
        colors=None,
        *,
        numpy_image_is_bgr=False,
    ):
        """
        Generalized Prediction for both Object Detection and Classification Models

        :param json_prediction:
        :param image_path:
        """
        # Set image path in JSON prediction
        json_prediction["image_path"] = image_path
        json_prediction["prediction_type"] = prediction_type
        self.image_path = image_path
        self._numpy_image_is_bgr = numpy_image_is_bgr
        self.json_prediction = json_prediction

        self.colors = {} if colors is None else colors

    def json(self):
        """Return the prediction as a dictionary. NumPy frames have no file path."""
        source = self.json_prediction.get("image_path")
        if source is not None and not isinstance(source, str):
            import numpy as np

            if isinstance(source, np.ndarray):
                return {**self.json_prediction, "image_path": None}
        return self.json_prediction

    def __load_image(self):
        import cv2
        import numpy as np

        if "http://" in self.image_path or "https://" in self.image_path:
            req = urllib.request.urlopen(
                urllib.request.Request(self.image_path, headers={"User-Agent": http.USER_AGENT})
            )
            arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
            image = cv2.imdecode(arr, -1)  # 'Load it as it is'

            return image

        return load_local_prediction_bgr(self.image_path)

    def plot(self, stroke=1):
        import matplotlib.pyplot as plt

        _, axes = plot_image(self["image_path"], numpy_image_is_bgr=self._numpy_image_is_bgr)

        plot_annotation(axes, self, stroke, colors=self.colors)
        plt.show()

    def _save_color(self, label, default=(255, 0, 0)):
        """Resolve a project color for OpenCV without changing the plotting palette.

        Args:
            label: Predicted class name.
            default: Drawing color for missing or unsupported project colors.

        Returns:
            The hex color converted to BGR, or an existing numeric OpenCV color.
        """
        color = self.colors.get(label)
        if isinstance(color, str):
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
                return default
            return tuple(reversed(bytes.fromhex(color[1:])))
        return default if color is None else color

    def save(self, output_path="predictions.jpg", stroke=2, transparency=60):
        """
        Annotate an image with predictions and save it

        :param output_path: filename to save the image as
        :param stroke: line width to use when drawing rectangles and polygons
        :param transparency: alpha transparency of masks for semantic overlays
        :raises OSError: if OpenCV reports that the image could not be written
        """
        import cv2
        import numpy as np

        image = self.__load_image()

        if _is_oriented(self):
            _draw_obb(image, self, stroke)
        elif self["prediction_type"] in (OBJECT_DETECTION_MODEL, KEYPOINT_DETECTION_MODEL):
            # Get different dimensions/coordinates
            x = self["x"]
            y = self["y"]
            width = self["width"]
            height = self["height"]
            class_name = self["class"]

            stroke_color = self._save_color(class_name)
            # Draw bounding boxes for object detection prediction
            cv2.rectangle(
                image,
                (int(x - width / 2), int(y + height / 2)),
                (int(x + width / 2), int(y - height / 2)),
                stroke_color,
                stroke,
            )
            # Get size of text
            text_size = cv2.getTextSize(class_name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            # Draw background rectangle for text
            cv2.rectangle(
                image,
                (int(x - width / 2), int(y - height / 2 + 1)),
                (
                    int(x - width / 2 + text_size[0] + 1),
                    int(y - height / 2 + int(1.5 * text_size[1])),
                ),
                stroke_color,
                -1,
            )
            # Write text onto image
            cv2.putText(
                image,
                class_name,
                (int(x - width / 2), int(y - height / 2 + text_size[1])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                thickness=1,
            )

        elif self["prediction_type"] == CLASSIFICATION_MODEL:
            stroke_color = self._save_color(self["top"])
            # Get image dimensions
            height, width = image.shape[:2]
            # Get bottom amount for image
            bottom = image[height - 2 : height, 0:width]
            # Get mean of bottom amount
            mean = cv2.mean(bottom)[0]
            border_size = 100
            # Apply Border
            image = cv2.copyMakeBorder(
                image,
                top=border_size,
                bottom=border_size,
                left=border_size,
                right=border_size,
                borderType=cv2.BORDER_CONSTANT,
                value=[mean, mean, mean],
            )
            # Add text and relax
            cv2.putText(
                image,
                (self["top"] + " | " + "Confidence: " + str(self["confidence"])),
                (int(width / 2), 5),
                cv2.FONT_HERSHEY_DUPLEX,
                0.5,
                stroke_color,
                1,
            )
        elif self["prediction_type"] == INSTANCE_SEGMENTATION_MODEL:
            points = [[int(p["x"]), int(p["y"])] for p in self["points"]]
            np_points = np.array(points, dtype=np.int32)
            stroke_color = self._save_color(self["class"])
            cv2.polylines(image, [np_points], isClosed=True, color=stroke_color, thickness=stroke)
        elif self["prediction_type"] == SEMANTIC_SEGMENTATION_MODEL:
            image = mask_image(image, self["segmentation_mask"], transparency)

        _write_image(output_path, image)

    def __str__(self) -> str:
        """
        :return: JSON formatted string of prediction
        """
        return json.dumps(self.json(), indent=2)

    def __getitem__(self, key):
        """

        :param key:
        :return:
        """
        # Allows the prediction to be accessed like a dictionary
        return self.json_prediction[key]

    # Make representation equal to string value
    __repr__ = __str__


class PredictionGroup:
    def __init__(self, image_dims, image_path, *args, numpy_image_is_bgr=False):
        """
        :param args: The prediction(s) to be added to the prediction group
        :param numpy_image_is_bgr: Use OpenCV channel order for array inputs. Defaults to RGB.
        """
        # List of predictions (core of the PredictionGroup)
        self.predictions = []
        # Base image path (path of image of first prediction in prediction group)
        self.base_image_path = image_path
        self._numpy_image_is_bgr = numpy_image_is_bgr
        # Base prediction type
        # (prediction type of image of first prediction in prediction group)
        self.base_prediction_type = ""

        self.image_dims = image_dims
        # Iterate through the arguments
        for index, prediction in enumerate(args):
            # Set base image path based on first prediction
            if index == 0:
                self.base_image_path = prediction["image_path"]
                self.base_prediction_type = prediction["prediction_type"]
            # If not a Prediction object then do not allow into the prediction group
            self.__exception_check(is_prediction_check=prediction)
            # Add prediction to prediction group otherwise
            self.predictions.append(prediction)

    def add_prediction(self, prediction=None):
        """

        :param prediction: Prediction to add to the prediction group
        """
        prediction = prediction or {}
        # If not a Prediction object then do not allow into the prediction group
        # Also checks if prediction types are the same
        # (i.e. object detection predictions in object detection groups)
        self.__exception_check(
            is_prediction_check=prediction,
            prediction_type_check=prediction["prediction_type"],
        )
        # If there is more than one prediction and the prediction image path is
        # not the group image path then warn user
        if self.__len__() > 0:
            self.__exception_check(image_path_check=prediction["image_path"])
        else:
            self.base_image_path = prediction["image_path"]
            self.base_prediction_type = prediction["prediction_type"]
        # Append prediction to group
        self.predictions.append(prediction)

    def plot(self, stroke=1):
        import matplotlib.pyplot as plt

        if len(self) > 0:
            use_bgr = getattr(self, "_numpy_image_is_bgr", False) or self[0]._numpy_image_is_bgr
            _, axes = plot_image(self.base_image_path, numpy_image_is_bgr=use_bgr)
            for single_prediction in self:
                plot_annotation(axes, single_prediction, stroke, colors=single_prediction.colors)
        # Show the plot to the user
        plt.show()

    def __load_image(self):
        import cv2
        import numpy as np

        if isinstance(self.base_image_path, np.ndarray):
            frame = self.base_image_path
            if self._numpy_image_is_bgr:
                # Legacy object detection encodes OpenCV frames as 8-bit JPEG.
                if frame.dtype == np.bool_:
                    frame = frame.astype(np.uint8) * 255
                elif frame.dtype != np.uint8:
                    frame = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
                if frame.ndim == 2 or frame.shape[2] == 1:
                    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                return frame[..., :3].copy()

            # The shared inference client interprets its arrays with Pillow.
            rgb = np.asarray(Image.fromarray(frame).convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Check if it is a hosted image and open image as needed
        if "http://" in self.base_image_path or "https://" in self.base_image_path:
            req = urllib.request.urlopen(
                urllib.request.Request(self.base_image_path, headers={"User-Agent": http.USER_AGENT})
            )
            arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
            image = cv2.imdecode(arr, -1)  # 'Load it as it is'
            # Return array with image info
            return image
        # Return array with image info of local image
        return load_local_prediction_bgr(self.base_image_path)

    def save(self, output_path="predictions.jpg", stroke=2):
        """Save annotations over the source image, leaving input NumPy frames intact.

        :raises OSError: if OpenCV reports that the image could not be written
        """
        import cv2
        import numpy as np

        # Load image based on image path as an array
        image = self.__load_image()

        # Iterate through predictions and add prediction to image
        for prediction in self.predictions:
            # Check what type of prediction it is
            if _is_oriented(prediction):
                _draw_obb(image, prediction, stroke)
            elif self.base_prediction_type in (OBJECT_DETECTION_MODEL, KEYPOINT_DETECTION_MODEL):
                # Get different dimensions/coordinates
                x = prediction["x"]
                y = prediction["y"]
                width = prediction["width"]
                height = prediction["height"]
                class_name = prediction["class"]
                stroke_color = prediction._save_color(class_name)
                # Draw bounding boxes for object detection prediction
                cv2.rectangle(
                    image,
                    (int(x - width / 2), int(y + height / 2)),
                    (int(x + width / 2), int(y - height / 2)),
                    stroke_color,
                    stroke,
                )
                # Get size of text
                text_size = cv2.getTextSize(class_name, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                # Draw background rectangle for text
                cv2.rectangle(
                    image,
                    (int(x - width / 2), int(y - height / 2 + 1)),
                    (
                        int(x - width / 2 + text_size[0] + 1),
                        int(y - height / 2 + int(1.5 * text_size[1])),
                    ),
                    stroke_color,
                    -1,
                )
                # Write text onto image
                cv2.putText(
                    image,
                    class_name,
                    (int(x - width / 2), int(y - height / 2 + text_size[1])),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    thickness=1,
                )
            # Plot for classification model
            elif self.base_prediction_type == CLASSIFICATION_MODEL:
                # Get image dimensions
                height, width = image.shape[:2]

                border_size = 100
                text = "Class: " + prediction["top"] + " | " + "Confidence: " + str(prediction["confidence"])
                text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_COMPLEX, 1, 1)[0]
                # Apply Border
                image = cv2.copyMakeBorder(
                    image,
                    top=border_size,
                    bottom=border_size,
                    left=border_size,
                    right=border_size,
                    borderType=cv2.BORDER_CONSTANT,
                    value=[255, 255, 255],
                )
                # get coords
                text_x = (image.shape[1] - text_size[0]) / 2
                # Add text and relax
                cv2.putText(
                    image,
                    text,
                    (int(text_x), int(border_size / 2)),
                    cv2.FONT_HERSHEY_COMPLEX,
                    1,
                    prediction._save_color(prediction["top"], default=(0, 0, 0)),
                    1,
                )
            elif self.base_prediction_type == INSTANCE_SEGMENTATION_MODEL:
                points = [[int(p["x"]), int(p["y"])] for p in prediction["points"]]
                np_points = np.array(points, dtype=np.int32)
                cv2.polylines(
                    image,
                    [np_points],
                    isClosed=True,
                    color=prediction._save_color(prediction["class"]),
                    thickness=stroke,
                )
            elif self.base_prediction_type == SEMANTIC_SEGMENTATION_MODEL:
                image = mask_image(image, prediction["segmentation_mask"])

        _write_image(output_path, image)

    def __str__(self):
        """

        :return:
        """
        # final string to be returned for the prediction group
        prediction_group_string = ""
        # Iterate through the predictions and convert
        # each prediction into a string format
        for prediction in self.predictions:
            prediction_group_string += str(prediction) + "\n\n"
        # return the prediction group string
        return prediction_group_string

    def __getitem__(self, index):
        # Allows prediction group to be accessed via an index
        return self.predictions[index]

    def __len__(self):
        # Length of prediction based off of number of predictions
        return len(self.predictions)

    def __exception_check(
        self,
        is_prediction_check=None,
        image_path_check=None,
        prediction_type_check=None,
    ):
        # Ensures only predictions can be added to a prediction group
        if is_prediction_check is not None:
            if type(is_prediction_check).__name__ is not PREDICTION_OBJECT:
                raise Exception("Cannot add type " + type(is_prediction_check).__name__ + " to PredictionGroup")

        # Warns user if predictions have different prediction types
        if prediction_type_check is not None:
            if self.__len__() > 0 and prediction_type_check != self.base_prediction_type:
                warnings.warn(
                    "This prediction is a different type ("
                    + prediction_type_check
                    + ") than the prediction group base type ("
                    + self.base_prediction_type
                    + ")"
                )

        # Gives user warning that base path is not equal to image path
        if image_path_check is not None:
            if self.base_image_path != image_path_check:
                warnings.warn(
                    "This prediction has a different image path ("
                    + image_path_check
                    + ") than the prediction group base image path ("
                    + self.base_image_path
                    + ")"
                )

    def json(self):
        prediction_group_json = {"predictions": []}
        for prediction in self.predictions:
            prediction_group_json["predictions"].append(prediction.json())

        prediction_group_json["image"] = self.image_dims
        return prediction_group_json

    @staticmethod
    def create_prediction_group(
        json_response, image_path, prediction_type, image_dims, colors=None, *, numpy_image_is_bgr=False
    ):
        """
        Method to create a prediction group based on the JSON Response

        :param prediction_type:
        :param json_response: Based on Roboflow JSON Response from Inference API
        :param model:
        :param image_path:
        :param image_dims:
        :param numpy_image_is_bgr: Whether the model encoded an array in OpenCV channel order.
        :return:
        """  # noqa: E501 // docs

        colors = {} if colors is None else colors
        if prediction_type in [OBJECT_DETECTION_MODEL, INSTANCE_SEGMENTATION_MODEL, KEYPOINT_DETECTION_MODEL]:
            rows = json_response["predictions"]
        elif prediction_type in [CLASSIFICATION_MODEL, SEMANTIC_SEGMENTATION_MODEL]:
            rows = [json_response]
        else:
            rows = []

        prediction_list = [
            Prediction(row, image_path, prediction_type, colors=colors, numpy_image_is_bgr=numpy_image_is_bgr)
            for row in rows
        ]

        # Seperate list and return as a prediction group
        return PredictionGroup(image_dims, image_path, *prediction_list, numpy_image_is_bgr=numpy_image_is_bgr)
