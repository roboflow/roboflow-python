# Standard library imports
import base64
import io
import os
import urllib
from collections.abc import Iterator
from contextlib import contextmanager

# Third-party imports
import pillow_avif  # type: ignore[import-untyped]
import requests
import yaml
from PIL import Image, ImageOps

from roboflow.util import http

# HEIC/HEIF decoding is optional: pip install "roboflow[heic]"
try:
    import pillow_heif

    pillow_heif.register_heif_opener(thumbnails=False)  # Register for HEIF/HEIC
except ImportError:
    pass
pillow_avif = pillow_avif  # Reference pillow_avif to not remove import by accident


def check_image_path(image_path):
    """
    Check whether a local OR hosted image path is valid
    :param image_path: local path or URL of image
    :returns: Boolean
    """
    return os.path.exists(image_path) or check_image_url(image_path)


def check_image_url(url):
    """
    Check whether a hosted image path is valid
    :param url: URL of image
    :returns: Boolean
    """
    if urllib.parse.urlparse(url).scheme not in ("http", "https"):
        return False

    r = http.head(url)
    return r.status_code == requests.codes.ok


def mask_image(image, encoded_mask, transparency=60):
    """
    Overlay a translucent mask on top of an image with CV2
    :param image: a CV2 image / numpy.ndarray matrix
    :param encoded_mask: a base64 encoded single channel image
    :param transparency: alpha transparency of masks for semantic overlays
    :returns: CV2 image / numpy.ndarray matrix
    """
    import cv2
    import numpy as np

    np_data = np.frombuffer(base64.b64decode(encoded_mask), np.uint8)
    mask = cv2.imdecode(np_data, cv2.IMREAD_UNCHANGED)

    # Resize discrete class IDs without blending foreground into background.
    image_size = image.shape[1::-1]
    mask_size = mask.shape[1::-1]
    if mask_size != image_size:
        mask = cv2.resize(mask, image_size, interpolation=cv2.INTER_NEAREST_EXACT)

    # Mask the original image
    masked = cv2.bitwise_and(image, image, mask=mask)

    # Overlay a translucent version of the original image
    # on top of the masked image to give it a translucent effect
    alpha = transparency / 100
    return cv2.addWeighted(masked, alpha, image, 1 - alpha, 0)


def validate_image_path(image_path):
    """
    Validate whether a local OR hosted image path is valid
    :param image_path: local path or URL of image
    :returns: None
    :raises Exception: Image path is not valid
    """
    if not check_image_path(image_path):
        raise Exception(f"Image does not exist at {image_path}!")


def _oriented_jpeg(image: Image.Image) -> Image.Image | None:
    if image.format != "JPEG" or not (raw_exif := image.info.get("exif")):
        return None
    # getexif() can synthesize orientation from XMP even without an EXIF orientation.
    exif = Image.Exif()
    try:
        exif.load(raw_exif)
        orientation = exif.get(274)
    except (OSError, SyntaxError, ValueError):
        return None
    return ImageOps.exif_transpose(image) if orientation in range(2, 9) else None


@contextmanager
def open_local_prediction_image(image_path: str) -> Iterator[Image.Image]:
    """Read local prediction pixels in their display orientation."""
    with Image.open(image_path) as image:
        oriented = _oriented_jpeg(image)
        if oriented is None:
            yield image
        else:
            with oriented:
                yield oriented


def _prediction_array(image):
    """Map unsigned 16-bit grayscale samples to their high byte for upload."""
    import numpy as np

    if image.ndim == 2 and image.dtype.type is np.uint16:
        return (image >> 8).astype(np.uint8)
    return image


@contextmanager
def _open_prediction_upload(image_path: str) -> Iterator[Image.Image]:
    """Scale 16-bit grayscale before RGB conversion or JPEG encoding."""
    with open_local_prediction_image(image_path) as image:
        # Older Pillow versions decode 16-bit grayscale PNGs as mode I.
        if image.mode in ("I;16", "I;16L", "I;16B", "I;16N") or (image.format == "PNG" and image.mode == "I"):
            import numpy as np

            with Image.fromarray(_prediction_array(np.asarray(image, dtype=np.uint16))) as scaled:
                yield scaled
        else:
            yield image


def load_local_prediction_bgr(image_path):
    """Use the upload decoder for EXIF-transformed pixels and the usual OpenCV path otherwise."""
    import cv2
    import numpy as np

    try:
        stream = open(image_path, "rb")
    except OSError:
        return cv2.imread(image_path)
    with stream:
        # Inspect only JPEGs; other OpenCV-supported formats need no Pillow decoder.
        if stream.read(3) == b"\xff\xd8\xff":
            with Image.open(stream) as source:
                oriented = _oriented_jpeg(source)
            if oriented is not None:
                with oriented:
                    return cv2.cvtColor(np.asarray(oriented.convert("RGB")), cv2.COLOR_RGB2BGR)
    return cv2.imread(image_path)


def file2jpeg(image_path):
    import cv2

    # OpenCV will handle standard formats efficiently
    img = cv2.imread(image_path)
    if img is not None:
        # Convert BGR to RGB for PIL
        image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pilImage = Image.fromarray(image)
    else:
        # If OpenCV fails, the format might be HEIC/AVIF which are handled by PIL
        pilImage = Image.open(image_path)
        if pilImage.mode != "RGB":
            pilImage = pilImage.convert("RGB")

    buffered = io.BytesIO()
    pilImage.save(buffered, quality=100, format="JPEG")
    return buffered.getvalue()


class AmbiguousLabelMapError(ValueError):
    """A YAML label map would silently overwrite a class assignment."""


class _LabelMapLoader(yaml.SafeLoader):
    """Retain explicit mapping keys while resolving YAML merges safely."""

    def __init__(self, stream):
        super().__init__(stream)
        self.original_pairs = {}

    def flatten_mapping(self, node):
        """Preserve explicit pairs before PyYAML merges inherited keys in place."""
        self.original_pairs.setdefault(node, list(node.value))
        super().flatten_mapping(node)

    def check_keys(self, node, filename, *, classes=False):
        """Check each mapping independently, allowing explicit merge overrides.

        Args:
            node: Root or class mapping after YAML construction.
            filename: Label map filename for diagnostics.
            classes: Check all class IDs instead of just the names key.

        Raises:
            AmbiguousLabelMapError: If a mapping contains duplicate explicit keys.
        """
        pending = [node]
        visited = set()
        while pending:
            source = pending.pop()
            if source in visited:
                continue
            visited.add(source)
            seen = set()
            for key, value in self.original_pairs[source]:
                if key.tag == "tag:yaml.org,2002:merge":
                    pending.extend(value.value if isinstance(value, yaml.SequenceNode) else [value])
                elif classes or self.construct_object(key) == "names":
                    field = self.construct_object(key)
                    if field in seen:
                        raise AmbiguousLabelMapError(f"{filename}: duplicate key {field!r} in label map")
                    seen.add(field)


def _load_yaml_labelmap(file):
    """Read the effective class mapping without silently dropping class IDs.

    Args:
        file: Open YAML label map.

    Returns:
        Class names indexed by integer ID.

    Raises:
        AmbiguousLabelMapError: If duplicate keys or ID conversion would lose a class.
    """
    loader = _LabelMapLoader(file)
    try:
        root = loader.get_single_node()
        if root is None:
            return {}
        data = loader.construct_document(root)
        names = data.get("names", [])
        # First establish that this is a usable label map. Folder discovery
        # also encounters unrelated YAML files with non-numeric keys.
        if isinstance(names, dict):
            labelmap = {int(k): v for k, v in names.items()}
        else:
            labelmap = dict(enumerate(names))
        loader.check_keys(root, file.name)
        if isinstance(names, dict):
            # Only inspect the effective names mapping after YAML merges.
            node = next(value for key, value in reversed(root.value) if loader.construct_object(key) == "names")
            loader.check_keys(node, file.name, classes=True)
            if len(labelmap) != len(names):
                raise AmbiguousLabelMapError(f"{file.name}: duplicate class ID in names after integer conversion")
        return labelmap
    finally:
        loader.dispose()


def load_labelmap(f):
    if f.lower().endswith(".yaml") or f.lower().endswith(".yml"):
        with open(f) as file:
            return _load_yaml_labelmap(file)
    else:
        with open(f) as file:
            lines = [line for line in file.readlines() if line.strip()]
        return {i: line.strip() for i, line in enumerate(lines)}
