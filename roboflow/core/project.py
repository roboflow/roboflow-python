import json
import mimetypes
import os
import sys
import time
import warnings
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import filetype

from roboflow.adapters import rfapi
from roboflow.adapters.rfapi import AnnotationSaveError, ImageUploadError
from roboflow.config import API_URL, DEMO_KEYS, TYPE_ORIENTED_OBJECT_DETECTION
from roboflow.core.version import Version
from roboflow.util import http
from roboflow.util.autolabel_utils import Ontology as _AutolabelOntology
from roboflow.util.autolabel_utils import image_payload as _autolabel_image_payload
from roboflow.util.autolabel_utils import ontology_payload as _autolabel_ontology_payload
from roboflow.util.autolabel_utils import resolve_model as _resolve_autolabel_model
from roboflow.util.autolabel_utils import resolve_workflow as _resolve_autolabel_workflow
from roboflow.util.general import Retry
from roboflow.util.image_utils import load_labelmap
from roboflow.util.search_utils import normalize_media_types

if TYPE_CHECKING:
    from roboflow.core.synthetic_batches import SyntheticBatches

ACCEPTED_IMAGE_FORMATS = {
    "image/bmp",
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/tiff",
    "image/avif",
    "image/heic",
}


def custom_formatwarning(msg, *args, **kwargs):
    # ignore everything except the message
    return str(msg) + "\n"


warnings.formatwarning = custom_formatwarning  # type: ignore[assignment]


class Project:
    """
    A Roboflow Project.
    """

    def __init__(self, api_key: str, a_project: dict, model_format: Optional[str] = None):
        """
        Create a Project object that represents a Project associated with a Workspace.

        Args:
            api_key (str): private roboflow api key
            a_project (dict): the project information dictionary
            model_format (str): the model format of the project

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")
        """

        if api_key:
            self.__api_key = api_key
            self.annotation = a_project["annotation"]
            self.classes = a_project["classes"]
            self.colors = a_project["colors"]
            self.created = datetime.fromtimestamp(a_project["created"])
            self.id = a_project["id"]
            self.images = a_project["images"]
            self.name = a_project["name"]
            self.public = a_project["public"]
            self.splits = a_project["splits"]
            self.type = a_project["type"]
            self.multilabel = a_project.get("multilabel", False)
            self.unannotated = a_project["unannotated"]
            self.updated = datetime.fromtimestamp(a_project["updated"])
            self.model_format = model_format

            temp = self.id.rsplit("/")
            self.__workspace = temp[0]
            self.__project_name = temp[1]

        elif DEMO_KEYS:
            self.__api_key = DEMO_KEYS[0]
            self.model_format = model_format

        else:
            raise ValueError("A valid API key must be provided.")

    @property
    def synthetic_batches(self) -> "SyntheticBatches":
        """Estimate, preview, review and start synthetic data batches for this project."""
        from roboflow.core.synthetic_batches import SyntheticBatches

        return SyntheticBatches(self.__api_key, self.id)

    def get_version_information(self):
        """
        Retrieve all versions of a project.

        Returns:
            A list of all versions of the project.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> version_info = project.get_version_information()
        """
        dataset_info = http.get(
            API_URL + "/" + self.__workspace + "/" + self.__project_name + "?api_key=" + self.__api_key
        )

        # Throw error if dataset isn't valid/user doesn't have permissions to access the dataset # noqa: E501 // docs
        if dataset_info.status_code != 200:
            raise RuntimeError(dataset_info.text)

        dataset_info = dataset_info.json()
        return dataset_info["versions"]

    def list_versions(self):
        """
        Print out versions for that specific project.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> project.list_versions()
        """
        version_info = self.get_version_information()
        print(version_info)

    def versions(self):
        """
        Return all versions in the project as Version objects.

        Returns:
            A list of Version objects.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> versions = project.versions()
        """
        version_info = self.get_version_information()
        version_array = []
        for a_version in version_info:
            version_object = Version(
                a_version,
                (self.type if "model" in a_version else None),
                self.__api_key,
                self.name,
                a_version["id"],
                self.model_format,
                local=None,
                workspace=self.__workspace,
                project=self.__project_name,
                public=self.public,
                colors=self.colors,
            )
            version_array.append(version_object)
        return version_array

    def generate_version(self, settings):
        """
        Generate a version of a dataset hosted on Roboflow.

        Args:
            settings: A Python dict with augmentation and preprocessing keys and specifications for generation. These settings mirror capabilities available via the Roboflow UI.
                    For example:
                        {
                            "augmentation": {
                                "bbblur": { "pixels": 1.5 },
                                "bbbrightness": { "brighten": true, "darken": false, "percent": 91 },
                                "bbcrop": { "min": 12, "max": 71 },
                                "bbexposure": { "percent": 30 },
                                "bbflip": { "horizontal": true, "vertical": false },
                                "bbnoise": { "percent": 50 },
                                "bbninety": { "clockwise": true, "counter-clockwise": false, "upside-down": false },
                                "bbrotate": { "degrees": 45 },
                                "bbshear": { "horizontal": 45, "vertical": 45 },
                                "blur": { "pixels": 1.5 },
                                "brightness": { "brighten": true, "darken": false, "percent": 91 },
                                "crop": { "min": 12, "max": 71 },
                                "cutout": { "count": 26, "percent": 71 },
                                "exposure": { "percent": 30 },
                                "flip": { "horizontal": true, "vertical": false },
                                "hue": { "degrees": 180 },
                                "image": { "versions": 32 },
                                "mosaic": true,
                                "ninety": { "clockwise": true, "counter-clockwise": false, "upside-down": false },
                                "noise": { "percent": 50 },
                                "rgrayscale": { "percent": 50 },
                                "rotate": { "degrees": 45 },
                                "saturation": { "percent": 50 },
                                "shear": { "horizontal": 45, "vertical": 45 }
                            },
                            "preprocessing": {
                                "auto-orient": true,
                                "contrast": { "type": "Contrast Stretching" },
                                "filter-null": { "percent": 50 },
                                "grayscale": true,
                                "isolate": true,
                                "remap": { "original_class_name": "new_class_name" },
                                "resize": { "width": 200, "height": 200, "format": "Stretch to" },
                                "static-crop": { "x_min": 10, "x_max": 90, "y_min": 10, "y_max": 90 },
                                "tile": { "rows": 2, "columns": 2 }
                            }
                        }

        Returns:
            int: The version number that is being generated.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> versions = project.generate_version(settings={...})
        """  # noqa: E501 // docs

        if not {"augmentation", "preprocessing"} <= settings.keys():
            raise (
                RuntimeError(
                    "augmentation and preprocessing keys are required to generate. If"
                    " none are desired specify empty dict associated with that key."
                )
            )

        r = http.post(
            f"{API_URL}/{self.__workspace}/{self.__project_name}/generate?api_key={self.__api_key}",
            json=settings,
        )

        try:
            r_json = r.json()
        except Exception:
            raise RuntimeError("Error when requesting to generate a new version for project.")

        # if the generation succeeds, return the version that is being generated
        if r.status_code == 200:
            sys.stdout.write("\r" + r_json["message"] + " for new version " + str(r_json["version"]) + ".")
            sys.stdout.write("\n")
            sys.stdout.flush()
            return int(r_json["version"])
        else:
            if "error" in r_json.keys():
                raise RuntimeError(r_json["error"])
            else:
                raise RuntimeError(json.dumps(r_json))

    def train(
        self,
        new_version_settings: Optional[Dict] = None,
        speed=None,
        checkpoint=None,
        plot_in_notebook=False,
    ):
        """
        Generate a dataset version and ask the Roboflow API to train it.

        Args:
            new_version_settings: Version generation settings. When omitted, enable
                auto-orient and resize to 640x640. Oriented object detection projects
                preserve the aspect ratio with black padding; other project types
                use Stretch. Explicit settings are passed through unchanged.
            speed: Whether to train quickly or accurately. Note: accurate training is a paid feature. Default speed is `fast`.
            checkpoint: A string representing the checkpoint to use while training
            plot_in_notebook: Whether to plot the training loss curve. Defaults to False and is unavailable for oriented object detection.

        Returns:
            The trained model.

        Raises:
            RuntimeError: If the Roboflow API returns an error with a helpful JSON body
            HTTPError: If the Network/Roboflow API fails and does not return JSON
            RoboflowError: If oriented object detection training cannot be started or completed.
            ValueError: If notebook plotting is requested for oriented object detection.
            TimeoutError: If the oriented object detection export is still preparing.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> model = project.train()
        """  # noqa: E501 // docs

        oriented = self.type == TYPE_ORIENTED_OBJECT_DETECTION
        if oriented and plot_in_notebook:
            raise ValueError("Notebook plotting is unavailable for oriented object detection training.")

        if new_version_settings is None:
            new_version_settings = {
                "preprocessing": {
                    "auto-orient": True,
                    "resize": {
                        "width": 640,
                        "height": 640,
                        "format": "Fit (black edges) in" if oriented else "Stretch to",
                    },
                },
                "augmentation": {},
            }

        version_number = self.generate_version(settings=new_version_settings)
        try:
            version = self.version(version_number)
            return version.train(speed=speed, checkpoint=checkpoint, plot_in_notebook=plot_in_notebook)
        except rfapi.RoboflowError as error:
            if not oriented:
                raise
            raise rfapi.RoboflowError(
                f"Dataset version {version_number} was created. {error}", status_code=error.status_code
            ) from error

    def version(self, version_number: int, local: Optional[str] = None):
        """
        Retrieves information about a specific version and returns a Version() object.

        Args:
            version_number (int): the version number that you want to retrieve
            local (str): specifies the localhost address and port if pointing towards local inference engine

        Returns:
            Version() object
        """  # noqa: E501 // docs

        if self.__api_key in DEMO_KEYS:
            name = ""
            if self.__api_key == "coco-128-sample":
                name = "coco-128"
            else:
                name = "chess-pieces-new"
            return Version(
                {},
                "type",
                self.__api_key,
                name,
                version_number,
                self.model_format,
                local=None,
                workspace="",
                project="",
                public=True,
            )

        version_info = self.get_version_information()

        for version_object in version_info:
            current_version_num = os.path.basename(version_object["id"])
            if current_version_num == str(version_number):
                vers = Version(
                    version_object,
                    self.type,
                    self.__api_key,
                    self.name,
                    current_version_num,
                    self.model_format,
                    local=local,
                    workspace=self.__workspace,
                    project=self.__project_name,
                    public=self.public,
                    colors=self.colors,
                )
                return vers

        raise RuntimeError(f"Version number {version_number} is not found.")

    def check_valid_image(self, image_path: str) -> bool:
        """
        Check if an image is valid. Useful before attempting to upload an image to Roboflow.

        Args:
            image_path (str): path to image you'd like to check

        Returns:
            bool: whether the image is valid or not
        """
        kind = filetype.guess(image_path)

        if kind is None:
            return False

        extension_mimetype, _ = mimetypes.guess_type(image_path)

        if extension_mimetype and extension_mimetype != kind.mime:
            print(f"[{image_path}] file type ({kind.mime}) does not match filename extension.")

        return kind.mime in ACCEPTED_IMAGE_FORMATS

    def upload(
        self,
        image_path: str,
        annotation_path: Optional[str] = None,
        hosted_image: bool = False,
        image_id: Optional[str] = None,
        split: str = "train",
        num_retry_uploads: int = 0,
        batch_name: Optional[str] = None,
        tag_names: Optional[List[str]] = None,
        is_prediction: bool = False,
        metadata: Optional[Dict] = None,
        **kwargs,
    ):
        """
        Upload an image or annotation to the Roboflow API.

        Args:
            image_path (str): path to image you'd like to upload
            annotation_path (str): path to the annotation file. If not provided, the image will be uploaded without annotation.
                Special case: in classification projects, this can instead be a class name. e.g. "dog".
            hosted_image (bool): whether the image is hosted
            image_id (str): id of the image
            split (str): which split to upload to - "train", "valid" or "test"
            num_retry_uploads (int): how many times to retry upload on failure
            batch_name (str): name of batch to upload to within project
            tag_names (list[str]): tags to be applied to an image
            is_prediction (bool): whether the annotation data is a prediction rather than ground truth
            metadata (dict, optional): custom key-value metadata to attach to the image.
                Example: {"camera_id": "cam001", "location": "warehouse"}

        Returns:
            A list of result dicts (one per successfully uploaded image), regardless of
            whether a single file or a directory was provided. Each dict is the return
            value of ``single_upload`` (keys: ``image``, ``annotation``, ``upload_time``,
            ``annotation_time``, ``upload_retry_attempts``, ``annotation_upload_retry_attempts``).
            Skipped (non-image) files in directory mode are excluded from the list.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> project.upload(image_path="YOUR_IMAGE.jpg")
        """  # noqa: E501 // docs

        if tag_names is None:
            tag_names = []

        is_hosted = image_path.startswith("http://") or image_path.startswith("https://")
        if is_hosted:
            hosted_image = True

        is_file = os.path.isfile(image_path) or is_hosted
        is_dir = os.path.isdir(image_path)

        if not is_file and not is_dir:
            raise RuntimeError(
                f"The provided image path [ {image_path} ] is not a valid path. Please provide a"
                " path to an image or a directory."
            )

        if is_file:
            is_image = is_hosted or self.check_valid_image(image_path)

            if not is_image:
                raise RuntimeError(
                    "The image you provided {} is not a supported file format. We currently support: {}.".format(
                        image_path, ", ".join(ACCEPTED_IMAGE_FORMATS)
                    )
                )

            return [
                self.single_upload(
                    image_path=image_path,
                    annotation_path=annotation_path,
                    hosted_image=hosted_image,
                    image_id=image_id,
                    split=split,
                    num_retry_uploads=num_retry_uploads,
                    batch_name=batch_name,
                    tag_names=tag_names,
                    is_prediction=is_prediction,
                    metadata=metadata,
                    **kwargs,
                )
            ]

        else:
            results = []
            images = os.listdir(image_path)
            for image in images:
                path = image_path + "/" + image
                if self.check_valid_image(path):
                    result = self.single_upload(
                        image_path=path,
                        annotation_path=annotation_path,
                        hosted_image=hosted_image,
                        image_id=image_id,
                        split=split,
                        num_retry_uploads=num_retry_uploads,
                        batch_name=batch_name,
                        tag_names=tag_names,
                        is_prediction=is_prediction,
                        metadata=metadata,
                        **kwargs,
                    )
                    results.append(result)
                    print("[ " + path + " ] was uploaded succesfully.")
                else:
                    print("[ " + path + " ] was skipped.")
                    continue
            return results

    def upload_image(
        self,
        image_path=None,
        hosted_image=False,
        split="train",
        num_retry_uploads=0,
        batch_name=None,
        tag_names: Optional[List[str]] = None,
        sequence_number=None,
        sequence_size=None,
        metadata: Optional[Dict] = None,
        **kwargs,
    ):
        project_url = self.id.rsplit("/")[1]

        if tag_names is None:
            tag_names = []

        t0 = time.time()
        retry = Retry(num_retry_uploads, ImageUploadError)

        try:
            image = retry(
                rfapi.upload_image,
                self.__api_key,
                project_url,
                image_path,
                hosted_image=hosted_image,
                split=split,
                batch_name=batch_name,
                tag_names=tag_names,
                sequence_number=sequence_number,
                sequence_size=sequence_size,
                metadata=metadata,
                **kwargs,
            )
        except ImageUploadError as e:
            e.retries = retry.retries
            raise e

        upload_time = time.time() - t0

        return image, upload_time, retry.retries

    def save_annotation(
        self,
        annotation_path=None,
        annotation_labelmap=None,
        image_id=None,
        job_name=None,
        is_prediction: bool = False,
        annotation_overwrite=False,
        num_retry_uploads=0,
        add_to_dataset: Optional[bool] = None,
    ):
        """
        Upload an annotation for an image that is already in the project.

        Args:
            add_to_dataset (bool | None): whether the annotated image joins the project's
                Dataset, and so the next dataset version. `None` (the default) leaves the
                choice to the API, which adds the image. Pass `False` to store the annotation
                without changing Dataset membership — for example while the image is still
                waiting to be labeled or reviewed in a batch.
        """
        project_url = self.id.rsplit("/")[1]
        annotation_name, annotation_str = self._annotation_params(annotation_path)
        t0 = time.time()
        retry = Retry(num_retry_uploads, AnnotationSaveError)

        try:
            annotation = retry(
                rfapi.save_annotation,
                self.__api_key,
                project_url,
                annotation_name,
                annotation_str,
                image_id,
                job_name=job_name,
                is_prediction=is_prediction,
                annotation_labelmap=annotation_labelmap,
                overwrite=annotation_overwrite,
                add_to_dataset=add_to_dataset,
            )
        except AnnotationSaveError as e:
            e.retries = retry.retries
            raise

        upload_time = time.time() - t0

        return annotation, upload_time, retry.retries

    def annotate_video_segments(
        self,
        video_id: str,
        document: Dict,
        *,
        overwrite: bool = False,
        split: Optional[str] = None,
        add_to_dataset: Optional[bool] = None,
    ) -> Dict:
        """Send a complete roboflow-video-coco document without converting timestamps.

        Use the final uploaded-status ``videoId``. The API adds the video to the
        Dataset unless ``add_to_dataset=False``; ``split`` assigns train/valid/test.
        Identical retries succeed; different segments require ``overwrite=True``.
        Returns the API response (``success``, ``inDataset``, ``createdClasses``).
        Rejections raise ``AnnotationSaveError`` with the server's HTTP status.
        """
        return rfapi.annotate_video_segments(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            video_id,
            document,
            overwrite=overwrite,
            split=split,
            add_to_dataset=add_to_dataset,
        )

    def single_upload(
        self,
        image_path=None,
        annotation_path=None,
        annotation_labelmap=None,
        hosted_image=False,
        image_id=None,
        split="train",
        num_retry_uploads=0,
        batch_name=None,
        tag_names: Optional[List[str]] = None,
        is_prediction: bool = False,
        annotation_overwrite=False,
        sequence_number=None,
        sequence_size=None,
        metadata: Optional[Dict] = None,
        add_to_dataset: Optional[bool] = None,
        **kwargs,
    ):
        if tag_names is None:
            tag_names = []
        if image_path and image_id:
            raise Exception("You can't pass both image_id and image_path")
        if not (image_path or image_id):
            raise Exception("You need to pass image_path or image_id")
        if isinstance(annotation_labelmap, str):
            annotation_labelmap = load_labelmap(annotation_labelmap)

        uploaded_image, uploaded_annotation = None, None
        upload_time, annotation_time = None, None
        upload_retry_attempts = 0
        annotation_upload_retry_attempts = 0

        if image_path:
            uploaded_image, upload_time, upload_retry_attempts = self.upload_image(
                image_path,
                hosted_image,
                split,
                num_retry_uploads,
                batch_name,
                tag_names,
                sequence_number,
                sequence_size,
                metadata=metadata,
                **kwargs,
            )
            image_id = uploaded_image["id"]  # type: ignore[index]

        if annotation_path and image_id:
            uploaded_annotation, annotation_time, annotation_upload_retry_attempts = self.save_annotation(
                annotation_path,
                annotation_labelmap,
                image_id,
                batch_name,
                is_prediction,
                annotation_overwrite,
                num_retry_uploads=num_retry_uploads,
                add_to_dataset=add_to_dataset,
            )

        return {
            "image": uploaded_image,
            "annotation": uploaded_annotation,
            "upload_time": upload_time,
            "annotation_time": annotation_time,
            "upload_retry_attempts": upload_retry_attempts,
            "annotation_upload_retry_attempts": annotation_upload_retry_attempts,
        }

    def _annotation_params(self, annotation_path):
        annotation_name, annotation_string = None, None
        if isinstance(annotation_path, dict) and annotation_path.get("rawText"):
            annotation_name = annotation_path["name"]
            annotation_string = annotation_path["rawText"]
        elif os.path.exists(annotation_path):  # type: ignore[arg-type]
            with open(annotation_path):  # type: ignore[arg-type]
                annotation_string = open(annotation_path).read()  # type: ignore[arg-type]
            annotation_name = os.path.basename(annotation_path)  # type: ignore[arg-type]
        elif self.type == "classification":
            print(f"-> using {annotation_path} as classname for classification project")
            annotation_string = annotation_path
            annotation_name = annotation_path
        else:
            raise Exception(
                f"File not found or uploading to non-classification "
                f"type project with invalid string. - {annotation_path}"
            )
        return annotation_name, annotation_string

    def search(
        self,
        like_image: Optional[str] = None,
        prompt: Optional[str] = None,
        offset: int = 0,
        limit: int = 100,
        tag: Optional[str] = None,
        class_name: Optional[str] = None,
        in_dataset: Optional[bool] = None,
        batch: bool = False,
        batch_id: Optional[str] = None,
        fields: Optional[List[str]] = None,
        *,
        annotation_job: Optional[bool] = None,
        annotation_job_id: Optional[str] = None,
        media_types: Optional[List[str]] = None,
    ):
        """
        Search for images in a project.

        Args:
            like_image (str): name of an image in your dataset to use if you want to find images similar to that one
            prompt (str): search prompt
            offset (int): offset of results
            limit (int): limit of results
            tag (str): tag that an image must have
            class_name (str): class name that an image must have
            in_dataset (bool): whether an image must be in this project's dataset
            batch (bool): whether the image must be in a batch
            batch_id (str): batch id that an image must be in
            annotation_job (bool): whether the image must be in an annotation job
            annotation_job_id (str): annotation job id that an image must be in
            media_types (list): media types to search: ``["image"]``, ``["video"]`` or
                ``["image", "video"]``. Omit to search images only (the API default).
            fields (list): fields to return in results (default: ["id", "created", "name", "labels"]).
                Available fields: id, name, created, annotations, labels, split, tags, owner,
                embedding, user_metadata.

        Returns:
            A list of media that match the search criteria. Every hit carries ``mediaType``
            (``"image"`` or ``"video"``); video hits add a signed ``videoUrl`` when ``url``
            is requested in ``fields``, while ``url`` itself stays the poster frame.

        Raises:
            RoboflowError: If the API answers with an error.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> # Basic search
            >>> results = project.search(prompt="cat", limit=10)

            >>> # Search with tags and user_metadata
            >>> results = project.search(
            ...     limit=10,
            ...     fields=["id", "name", "tags", "user_metadata"]
            ... )

            >>> # Native videos only, with a signed video URL on each hit
            >>> videos = project.search(
            ...     media_types=["video"],
            ...     fields=["id", "name", "url"]
            ... )
            >>> videos[0]["mediaType"], videos[0]["videoUrl"]

            >>> # Images and videos together
            >>> mixed = project.search(media_types=["image", "video"], limit=10)
        """  # noqa: E501 // docs
        if fields is None:
            fields = ["id", "created", "name", "labels"]

        payload: Dict[str, Union[str, int, bool, List[str]]] = {}

        if like_image is not None:
            payload["like_image"] = like_image

        if prompt is not None:
            payload["prompt"] = prompt

        if offset is not None:
            payload["offset"] = offset

        if limit is not None:
            payload["limit"] = limit

        if tag is not None:
            payload["tag"] = tag

        if class_name is not None:
            payload["class_name"] = class_name

        if in_dataset is not None:
            payload["in_dataset"] = in_dataset

        if batch is not None:
            payload["batch"] = batch

        if batch_id is not None:
            payload["batch_id"] = batch_id

        if annotation_job is not None:
            payload["annotation_job"] = annotation_job

        if annotation_job_id is not None:
            payload["annotation_job_id"] = annotation_job_id

        # Omitted media_types leaves `mediaTypes` off the body so the API default (images) applies.
        normalized_media_types = normalize_media_types(media_types)
        if normalized_media_types is not None:
            payload["mediaTypes"] = normalized_media_types

        payload["fields"] = fields

        data = http.post(
            API_URL + "/" + self.__workspace + "/" + self.__project_name + "/search?api_key=" + self.__api_key,
            json=payload,
        )

        return rfapi._json_response_or_raise(data)["results"]

    def search_all(
        self,
        like_image: Optional[str] = None,
        prompt: Optional[str] = None,
        offset: int = 0,
        limit: int = 100,
        tag: Optional[str] = None,
        class_name: Optional[str] = None,
        in_dataset: Optional[bool] = None,
        batch: bool = False,
        batch_id: Optional[str] = None,
        fields: Optional[List[str]] = None,
        *,
        annotation_job: Optional[bool] = None,
        annotation_job_id: Optional[str] = None,
        media_types: Optional[List[str]] = None,
    ):
        """
        Create a paginated list of search results for use in searching the images in a project.

        Args:
            like_image (str): name of an image in your dataset to use if you want to find images similar to that one
            prompt (str): search prompt
            offset (int): offset of results
            limit (int): limit of results
            tag (str): tag that an image must have
            class_name (str): class name that an image must have
            in_dataset (bool): whether an image must be in this project's dataset
            batch (bool): whether the image must be in a batch
            batch_id (str): batch id that an image must be in
            annotation_job (bool): whether the image must be in an annotation job
            annotation_job_id (str): annotation job id that an image must be in
            media_types (list): media types to search: ``["image"]``, ``["video"]`` or
                ``["image", "video"]``. Omit to search images only (the API default).
            fields (list): fields to return in results (default: ["id", "created"]).
                Available fields: id, name, created, annotations, labels, split, tags, owner,
                embedding, user_metadata.

        Returns:
            A generator yielding pages of media that match the search criteria. Every hit
            carries ``mediaType``; video hits add a signed ``videoUrl`` when ``url`` is
            requested in ``fields``.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> results = project.search_all(prompt="cat", limit=10)

            >>> for result in results:
            >>>     print(result)

            >>> # Page through every native video in the project
            >>> for page in project.search_all(media_types=["video"], limit=50):
            >>>     for video in page:
            >>>         print(video["id"])
        """  # noqa: E501 // docs
        if fields is None:
            fields = ["id", "created"]

        while True:
            data = self.search(
                like_image=like_image,
                prompt=prompt,
                offset=offset,
                limit=limit,
                tag=tag,
                class_name=class_name,
                in_dataset=in_dataset,
                batch=batch,
                batch_id=batch_id,
                fields=fields,
                annotation_job=annotation_job,
                annotation_job_id=annotation_job_id,
                media_types=media_types,
            )

            yield data

            if len(data) < limit:
                break

            offset += limit

    def __str__(self):
        """
        Show a string representation of a Project object.
        """
        # String representation of project
        json_str = {"name": self.name, "type": self.type, "workspace": self.__workspace}

        return json.dumps(json_str, indent=2)

    def upload_video(
        self,
        video_path: str,
        *,
        batch_name: Optional[str] = None,
        tag_names: Optional[Union[str, List[str]]] = None,
        metadata: Optional[Dict] = None,
        split: Optional[str] = None,
        wait: bool = False,
        poll_interval: float = 2,
        poll_timeout: float = 300,
    ) -> Dict:
        """Upload original MP4/MOV bytes as a native video Source.

        Returns the API processing status, including ``videoId``. Once the
        status is ``uploaded``, that ID is the canonical Source ID to annotate.
        The ID can change during ingestion if the video is deduplicated.
        ``wait=False`` reads status once after the signed PUT; use
        :meth:`wait_for_video_upload` to continue polling later.
        """
        if not os.path.isfile(video_path):
            raise ValueError(f"Video file not found: {video_path}")
        content_type = {".mp4": "video/mp4", ".mov": "video/quicktime"}.get(os.path.splitext(video_path)[1].lower())
        if content_type is None:
            raise ValueError("Native video upload accepts .mp4 and .mov files")

        body: Dict = {"name": os.path.basename(video_path), "contentType": content_type}
        if batch_name is not None:
            body["batch"] = batch_name
        if tag_names is not None:
            body["tag"] = tag_names
        if metadata is not None:
            body["metadata"] = metadata
        if split is not None:
            body["split"] = split

        prepared = rfapi.prepare_video_upload(self.__api_key, self.__workspace, self.__project_name, body)
        video_id = prepared["videoId"]
        if not prepared.get("signedUrl"):
            raise rfapi.RoboflowError("Video upload API did not return a signedUrl")
        rfapi.put_video_upload(prepared["signedUrl"], video_path, prepared.get("requiredHeaders", {}), content_type)
        if wait:
            return self.wait_for_video_upload(video_id, poll_interval=poll_interval, poll_timeout=poll_timeout)
        return self.get_video_upload_status(video_id)

    def get_video_upload_status(self, video_id: str, *, timeout: Optional[float] = None) -> Dict:
        """Get a native video's processing state and canonical Source ID.

        ``timeout`` limits connection and response-read inactivity. It is not
        a strict total request-duration cap.
        """
        return rfapi.get_video_upload_status(self.__api_key, self.__workspace, video_id, timeout=timeout)

    def wait_for_video_upload(self, video_id: str, *, poll_interval: float = 2, poll_timeout: float = 300) -> Dict:
        """Poll until uploaded or failed, limiting each status read to the remaining budget.

        With ``poll_timeout=0``, perform one status read using the default
        transport timeout and return a terminal result if it is already ready.
        Requests' timeouts measure connection/read inactivity, so this is not
        a strict wall-clock cap on a slowly streaming response.
        """
        if poll_interval <= 0 or poll_timeout < 0:
            raise ValueError("poll_interval must be positive and poll_timeout must be nonnegative")
        deadline = time.monotonic() + poll_timeout
        while True:
            remaining = deadline - time.monotonic()
            if poll_timeout > 0 and remaining <= 0:
                raise rfapi.RoboflowError(
                    f"Video upload {video_id} did not finish within the {poll_timeout}s polling budget; "
                    "call get_video_upload_status to check later"
                )
            request_timeout = min(rfapi.VIDEO_UPLOAD_STATUS_TIMEOUT, remaining) if poll_timeout > 0 else None
            status = self.get_video_upload_status(video_id, timeout=request_timeout)
            if status.get("status") in {"uploaded", "failed"}:
                return status
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise rfapi.RoboflowError(
                    f"Video upload {video_id} is still {status.get('status')} after {poll_timeout}s; "
                    "call get_video_upload_status to check later"
                )
            time.sleep(min(poll_interval, remaining))

    def image(self, image_id: str) -> Dict:
        """
        Fetch the details of a specific image from the Roboflow API.

        Args:
            image_id (str): The ID of the image to fetch.

        Returns:
            Dict: A dictionary containing the image details.

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="YOUR_API_KEY")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> image_details = project.image("image-id")
        """
        url = f"{API_URL}/{self.__workspace}/{self.__project_name}/images/{image_id}?api_key={self.__api_key}"

        data = http.get(url).json()

        if "error" in data:
            raise RuntimeError(data["error"])

        if "image" not in data:
            print(data, image_id)
            raise RuntimeError("Image not found")

        image_details = data["image"]

        return image_details

    def get_annotation_batches(self, limit: int = 50, after: Optional[str] = None, show_empty: bool = False) -> Dict:
        """List annotation-board batches with cursor pagination."""
        return rfapi.list_annotation_batches(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            limit=limit,
            after=after,
            show_empty=show_empty,
        )

    def get_annotation_batch(self, batch_id: str) -> Dict:
        """Get one annotation-board batch."""
        return rfapi.get_annotation_batch(self.__api_key, self.__workspace, self.__project_name, batch_id)

    def get_annotation_batch_images(self, batch_id: str, limit: int = 50, after: Optional[str] = None) -> Dict:
        """List image IDs in an annotation batch with cursor pagination."""
        return rfapi.list_annotation_batch_images(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            batch_id,
            limit=limit,
            after=after,
        )

    def create_annotation_batch(self, source_batch_id: str, image_ids: List[str], name: Optional[str] = None) -> Dict:
        """Move selected images from one batch into a new annotation batch."""
        return rfapi.create_annotation_batch(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            source_batch_id=source_batch_id,
            image_ids=image_ids,
            name=name,
        )

    def merge_annotation_batches(self, source_batch_ids: List[str], target_batch_id: str) -> Dict:
        """Move source-batch images into a target batch and remove the emptied sources."""
        return rfapi.merge_annotation_batches(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            source_batch_ids=source_batch_ids,
            target_batch_id=target_batch_id,
        )

    def move_images_to_batch(
        self,
        batch_name: Optional[str] = None,
        batch_id: Optional[str] = None,
        image_ids: Optional[List[str]] = None,
        tag: Optional[str] = None,
    ) -> Dict:
        """Move unassigned images into an annotation batch, from whichever batch holds them.

        Select the images with exactly one of ``image_ids`` or ``tag``, and the target with
        exactly one of ``batch_name`` (created if no batch has that name) or ``batch_id``.
        One call moves at most 1000 images: a longer ``image_ids`` list is refused here, and a
        tag carried by more than 1000 images in the project, or 20000 in the workspace, is
        refused by the API before any image moves. Images in an annotation job, in the dataset
        or already in the target batch stay where they are and count as skipped; a call that
        would move nothing is refused by the API.

        Args:
            batch_name (str): name of the target batch, at most 200 characters; reused if it
                exists, created otherwise
            batch_id (str): ID of an existing target batch
            image_ids (list[str]): IDs of the images to move, at most 1000
            tag (str): move every image in the project carrying this tag, at most 1000

        Returns:
            dict: ``{"batchId", "batchName", "moved", "skipped"}``; ``moved`` and ``skipped``
            are counts, ``skipped`` being selected images left where they were

        Raises:
            ValueError: if the exactly-one rules above are broken
            RoboflowError: if the API rejects the request

        Example:
            >>> project.move_images_to_batch(batch_name="serial-0042", tag="serial-0042")
        """
        if (image_ids is None) == (tag is None):
            raise ValueError("Pass exactly one of image_ids or tag.")
        if image_ids is not None and not image_ids:
            raise ValueError("image_ids cannot be empty.")
        if image_ids is not None and len(image_ids) > rfapi.MAX_MOVE_TO_BATCH_IMAGES:
            raise ValueError(f"At most {rfapi.MAX_MOVE_TO_BATCH_IMAGES} image_ids can be moved in one call.")
        if tag is not None and not tag.strip():
            raise ValueError("tag cannot be empty.")
        if (batch_name is None) == (batch_id is None):
            raise ValueError("Pass exactly one of batch_name or batch_id.")
        if not (batch_name or batch_id or "").strip():
            raise ValueError("batch_name or batch_id cannot be empty.")
        return rfapi.move_images_to_batch(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            batch_name=batch_name,
            batch_id=batch_id,
            image_ids=list(image_ids) if image_ids is not None else None,
            tag=tag,
        )

    def delete_annotation_batch(self, batch_id: str, permanent: bool = False) -> Dict:
        """Delete a batch, retaining its images as unassigned unless permanent is true."""
        return rfapi.delete_annotation_batch(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            batch_id,
            permanent=permanent,
        )

    def get_annotation_jobs(self) -> Dict:
        """List all annotation jobs through the established jobs endpoint."""
        return rfapi.list_annotation_jobs(self.__api_key, self.__workspace, self.__project_name)

    def get_annotation_jobs_admin(self, limit: int = 50, after: Optional[str] = None, show_empty: bool = False) -> Dict:
        """List annotation jobs through the administration endpoint with cursor pagination."""
        return rfapi.list_annotation_jobs_admin(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            limit=limit,
            after=after,
            show_empty=show_empty,
        )

    def get_annotation_job(self, job_id: str) -> Dict:
        """Get information for a specific annotation job.

        Args:
            job_id: The ID of the annotation job to retrieve.

        Returns:
            Dict: A dictionary containing the job details.
        """
        return rfapi.get_annotation_job(self.__api_key, self.__workspace, self.__project_name, job_id)

    def get_annotation_job_admin(self, job_id: str) -> Dict:
        """Get one annotation job through the administration endpoint."""
        return rfapi.get_annotation_job_admin(self.__api_key, self.__workspace, self.__project_name, job_id)

    def get_annotation_job_images(self, job_id: str, limit: int = 50, after: Optional[str] = None) -> Dict:
        """List image IDs assigned to an annotation job with cursor pagination."""
        return rfapi.list_annotation_job_images(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            job_id,
            limit=limit,
            after=after,
        )

    def create_annotation_job(
        self,
        name: Optional[str] = None,
        batch_id: Optional[str] = None,
        num_images: Optional[int] = None,
        labeler_email: Optional[str] = None,
        reviewer_email: Optional[str] = None,
        instructions: Optional[str] = None,
    ) -> Dict:
        """Create a job and move images from a batch into it.

        ``name`` and ``num_images`` are optional. Their position is retained for
        compatibility with older positional callers.
        """
        if not batch_id or not labeler_email or not reviewer_email:
            raise ValueError("batch_id, labeler_email, and reviewer_email are required")
        try:
            return rfapi.create_annotation_job_from_batch(
                self.__api_key,
                self.__workspace,
                self.__project_name,
                batch_id=batch_id,
                labeler_email=labeler_email,
                reviewer_email=reviewer_email,
                name=name,
                num_images=num_images,
                instructions=instructions,
            )
        except rfapi.RoboflowError as exc:
            # This public method historically raised RuntimeError for API failures.
            raise RuntimeError(str(exc)) from exc

    def create_annotation_job_admin(
        self,
        name: Optional[str] = None,
        batch_id: Optional[str] = None,
        num_images: Optional[int] = None,
        labeler_email: Optional[str] = None,
        reviewer_email: Optional[str] = None,
        instructions: Optional[str] = None,
    ) -> Dict:
        """Create a job through the administration endpoint."""
        if not batch_id or not labeler_email or not reviewer_email:
            raise ValueError("batch_id, labeler_email, and reviewer_email are required")
        return rfapi.create_annotation_job_admin(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            batch_id=batch_id,
            labeler_email=labeler_email,
            reviewer_email=reviewer_email,
            name=name,
            num_images=num_images,
            instructions=instructions,
        )

    def reassign_annotation_job_images(
        self,
        image_ids: List[str],
        labeler_email: str,
        reviewer_email: Optional[str] = None,
        instructions: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict:
        """Create a job by removing selected images from their prior assignment."""
        return rfapi.reassign_annotation_job_images(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            image_ids=image_ids,
            labeler_email=labeler_email,
            reviewer_email=reviewer_email,
            instructions=instructions,
            name=name,
        )

    def add_annotation_job_images(self, job_id: str, image_ids: List[str]) -> Dict:
        """Move selected images into an existing annotation job."""
        return rfapi.add_images_to_annotation_job(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            job_id,
            image_ids=image_ids,
        )

    def update_annotation_job(
        self,
        job_id: str,
        *,
        labeler_email: Optional[str] = None,
        reviewer_email: Optional[str] = None,
        instructions: Optional[str] = None,
    ) -> Dict:
        """Update exactly one of a job's labeler, reviewer, or instructions."""
        return rfapi.update_annotation_job(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            job_id,
            labeler_email=labeler_email,
            reviewer_email=reviewer_email,
            instructions=instructions,
        )

    def submit_annotation_job_for_review(self, job_id: str) -> Dict:
        """Advance a labeling job into review."""
        return rfapi.submit_annotation_job_for_review(self.__api_key, self.__workspace, self.__project_name, job_id)

    def return_annotation_job_for_edits(self, job_id: str, new_labeler_email: Optional[str] = None) -> Dict:
        """Move a review job back to labeling, optionally with a new labeler."""
        return rfapi.return_annotation_job_for_edits(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            job_id,
            new_labeler_email=new_labeler_email,
        )

    def review_annotation_job_image(self, job_id: str, image_id: str, status: str) -> Dict:
        """Set the review status for one image in a job."""
        return rfapi.review_annotation_job_image(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            job_id,
            image_id,
            status=status,
        )

    def review_annotation_job_images(self, job_id: str, status: str, current_status: str) -> Dict:
        """Set a status for every job image matching the supplied current status."""
        return rfapi.review_annotation_job_images(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            job_id,
            status=status,
            current_status=current_status,
        )

    def accept_annotation_job_images(
        self,
        job_id: str,
        split_method: str,
        statuses_to_include: List[str],
        train_count: int,
        valid_count: int,
        test_count: int,
        image_ids: Optional[List[str]] = None,
    ) -> Dict:
        """Accept selected job images into Dataset and assign their splits."""
        return rfapi.accept_annotation_job_images(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            job_id,
            split_method=split_method,
            statuses_to_include=statuses_to_include,
            train_count=train_count,
            valid_count=valid_count,
            test_count=test_count,
            image_ids=image_ids,
        )

    def move_annotation_job_to_unassigned(self, job_id: str) -> Dict:
        """Remove a job while retaining its images in an unassigned batch."""
        return rfapi.move_annotation_job_to_unassigned(self.__api_key, self.__workspace, self.__project_name, job_id)

    def delete_annotation_job_annotations(self, job_id: str) -> Dict:
        """Delete project annotations from every image assigned to a job."""
        return rfapi.delete_annotation_job_annotations(self.__api_key, self.__workspace, self.__project_name, job_id)

    def autolabel_preview(
        self,
        model: str,
        image: str,
        ontology: Optional[_AutolabelOntology] = None,
        confidence_threshold: Optional[float] = None,
        reference_examples: Optional[List[str]] = None,
    ) -> Dict:
        """Preview one image with a foundation model before starting an auto-label job.

        Image models only: ``video-segment`` has no preview.

        Previews are free: no job is created and no credits are spent. Use it to
        compare the candidates from ``Workspace.autolabel_models()`` on a sample
        image and start the real job with the winner.

        Args:
            model: Foundation model id from ``Workspace.autolabel_models()``
                (e.g. ``"gpt-6-2-sol-boxes"``, ``"sam3-rle"``, ``"gemini-4-argon-keypoints"``).
            image: HTTPS URL, local file path, or base64-encoded image.
            ontology: ``{"text prompt": "class name"}`` -- keyed by prompt, so
                several prompts can share one class
                (``{"kitten": "cat", "tabby": "cat"}``). A plain list of class
                names prompts each class with its own name. Defaults to the
                dataset's own classes.
            confidence_threshold: Detection threshold between 0.0 and 1.0
                (sam3 only; other models ignore it).
            reference_examples: Label by Example: ids of labeled images of this
                project the model sees as examples, as ``Project.autolabel``
                takes them, to check them on a sample before the job.

        Returns:
            Dict: ``{model, predictions, summary, blockErrors?}``. ``summary.byClass``
            carries per-class counts and max confidence, and
            ``summary.classesWithNoDetections`` lists requested classes the model
            did not find. A keypoint model's predictions carry each instance's
            ``keypoints``, named after the vertices of the project's class skeletons.
        """
        return rfapi.preview_autolabel(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            model_type=model,
            image=_autolabel_image_payload(image),
            ontology=_autolabel_ontology_payload(ontology),
            confidence_threshold=confidence_threshold,
            reference_examples=reference_examples,
        )

    def autolabel(
        self,
        batch_id: str,
        model: str,
        model_type: str = "foundational",
        ontology: Optional[_AutolabelOntology] = None,
        num_images: Optional[int] = None,
        confidence: Optional[float] = None,
        confidence_thresholds: Optional[Dict[str, float]] = None,
        run_nms: Optional[bool] = None,
        reviewer_email: Optional[str] = None,
        model_options: Optional[Dict] = None,
        preserve_existing_annotations: Optional[bool] = None,
        existing_annotations: Optional[str] = None,
        keypoint_confidence_threshold: Optional[float] = None,
        size_filter: Optional[Dict[str, float]] = None,
        class_mapping: Optional[Dict[str, str]] = None,
        workflow_output: Optional[str] = None,
        workflow_inputs: Optional[Dict[str, Any]] = None,
        workflow_image_input: Optional[str] = None,
        reference_examples: Optional[List[str]] = None,
    ) -> Dict:
        """Start a hosted auto-label job over a batch of images, or of videos.

        With ``model_type="workflow"``, a saved Workflow labels the batch:
        ``model`` is its URL slug (the URL column of ``roboflow workflow list``,
        the ``workflow_id`` in its deploy code). Name the Workflow output that
        holds the predictions in ``workflow_output`` and map the classes it
        outputs to project classes in ``class_mapping``; only mapped classes are
        saved. ``ontology`` does not apply. Every project class the mapping
        writes gets ``confidence`` (0.5 when omitted), or set them one by one
        in ``confidence_thresholds``. The job runs the Workflow's published
        version, not its draft.

        Keypoint-detection projects are labeled with a trained keypoint model
        (``model_type="roboflow"``) or with a model from
        ``Workspace.autolabel_models()`` whose ``projectTypes`` include
        ``keypoint-detection`` (e.g. ``"gemini-4-argon-keypoints"``), which places
        the keypoints of each class's skeleton. Classes without a skeleton in the
        project get no labels, and a job where no class has one is refused.

        Action-recognition projects label a batch of videos with
        ``model="video-segment"`` (not listed by ``Workspace.autolabel_models()``).
        The job labels every video in the batch (the server refuses a batch of
        more than 50 videos) and replaces each video's existing segments; a
        video that has frame annotations is left unchanged. Only ``ontology``, ``model_options={"sampleFps": n}``
        and ``reviewer_email`` apply; the server refuses the image-only
        options and ``existing_annotations="preserve"`` or ``"merge"``.

        Args:
            batch_id: Source batch containing the images (or videos) to auto-label.
            model: For ``model_type="foundational"``, a model id from
                ``Workspace.autolabel_models()`` (e.g. ``"gpt-6-2-sol-boxes"``,
                ``"gpt-6-1-terra-boxes"``, ``"sam3-rle"``, ``"sam3-polygon"``,
                ``"gemini-4-argon-keypoints"``), or ``"video-segment"`` on an
                action-recognition project. For
                ``model_type="roboflow"``, a Roboflow model id such as
                ``"project-slug/3"`` or ``"workspace-slug/model-id"``. For
                ``model_type="workflow"``, the URL slug of a saved Workflow in
                this workspace.
            model_type: ``"foundational"`` (hosted foundation model, sent as-is;
                the backend resolves catalog ids), ``"roboflow"`` (a
                Roboflow-trained model) or ``"workflow"`` (a saved Workflow).
            ontology: ``{"text prompt": "class name"}`` -- keyed by prompt, not
                by class, so several prompts can collapse onto one output class
                (``{"kitten": "cat", "tabby": "cat"}`` labels both as ``cat``).
                A plain list of class names prompts each class with its own
                name. For models with ``ontologyFormat="promptMap"`` (sam3) the
                prompts are sent to the model; for ``ontologyFormat="classes"``
                only the class names are used. Defaults to the dataset's classes
                (or the trained model's classes for ``model_type="roboflow"``).
                For ``"video-segment"``, the key is the action description the
                model reads (``{"a person jumps": "jump"}``), one description
                per class; every class must already exist in the project, and a
                class given by its own name
                (or in a list) uses the project's saved class description.
            num_images: Number of images from the batch to label. Defaults to
                the whole batch.
            confidence: Confidence threshold applied to every class (mirrors
                the UI slider). Ignored when ``confidence_thresholds`` is set.
                When both are omitted, a model that lists a
                ``defaultConfidenceThreshold`` in ``Workspace.autolabel_models()``
                starts every class at it, and a Workflow job starts every
                mapped class at 0.5.
            confidence_thresholds: Per-class threshold override, e.g.
                ``{"cat": 0.5, "dog": 0.6}``. For a Workflow job, keyed by
                project class, with an entry for every class
                ``class_mapping`` maps to.
            run_nms: Whether to run non-max suppression (server default: True).
            reviewer_email: Reviewer for the resulting annotation job. Must be a
                workspace member; defaults to the workspace owner.
            model_options: Model-specific options, e.g.
                ``{"outputFormat": "polygon"}`` for segmentation output. For
                ``"video-segment"``, only ``{"sampleFps": n}``: the frames per
                second the model sees, from 0.5 to 12 (server default 8).
            preserve_existing_annotations: Deprecated, use
                ``existing_annotations="preserve"``. ``True`` is the same as
                that mode; ``existing_annotations`` wins when both are set.
            existing_annotations: What to do with annotations already on the
                batch images. ``"replace"`` (the server default) removes them,
                ``"preserve"`` keeps them and adds every prediction, and
                ``"merge"`` keeps them and adds only the predictions that don't
                overlap an existing annotation of the same class (IoU >= 0.5),
                so objects that are already labeled aren't duplicated. Use
                ``"preserve"`` or ``"merge"`` when the batch contains images
                that were already labeled or reviewed.
            keypoint_confidence_threshold: Keypoint-detection projects only,
                labeled with a trained keypoint model
                (``model_type="roboflow"``). The lowest confidence, from 0 to
                1, a predicted keypoint needs to be saved as visible; points
                below it are saved as not visible. The server default is 0.6.
                ``confidence`` / ``confidence_thresholds`` still decide which
                instances are kept. The keypoint models from
                ``Workspace.autolabel_models()`` ignore it: they save a keypoint
                they see as visible, one they mark hidden as occluded, and one
                they cannot place as not visible.
            size_filter: Drop detections whose box is outside these sizes, in
                image pixels: any of ``minWidth``, ``maxWidth``, ``minHeight``
                and ``maxHeight``, each inclusive, e.g.
                ``{"minWidth": 20, "maxWidth": 400}``. A polygon, mask or
                keypoint instance is measured by the box around it.
                Classification projects ignore it, and the server refuses a
                minimum above its maximum (``INVALID_SIZE_FILTER``).
            class_mapping: Workflow jobs only, required. Maps each class the
                Workflow outputs to the project class it is saved as, e.g.
                ``{"car": "vehicle", "truck": "vehicle"}``. Classes the
                Workflow outputs that are not in it are dropped.
            workflow_output: Workflow jobs only, required. The name of the
                Workflow output that holds the predictions, e.g.
                ``"predictions"``.
            workflow_inputs: Workflow jobs only. Values for the Workflow's
                other inputs, by input name, e.g. ``{"confidence": 0.3}``.
            workflow_image_input: Workflow jobs only. The Workflow input that
                takes the image (server default: ``"image"``).
            reference_examples: Label by Example: ids of up to 10 labeled
                images of this project, which the model sees with their boxes
                of the job's classes before every image it labels, e.g.
                ``["image-id-1", "image-id-2"]`` (the ``id`` of an image from
                ``search(class_name="umbrella", in_dataset=True)``). Each must be
                in the project's dataset, not only in a batch or in review, and
                have at least one box of those classes. Only the models with
                ``takesReferenceExamples`` in ``Workspace.autolabel_models()``
                take them, on object- and keypoint-detection projects. The
                server refuses an image the project does not have
                (``REFERENCE_EXAMPLE_NOT_FOUND``), and examples for any other
                model or with more than one prompt for a class in ``ontology``
                (``INVALID_REFERENCE_EXAMPLES``).

        Returns:
            Dict: ``{jobId, annotationJobId, message}``. Poll progress with
            ``autolabel_job(jobId)``.

        Raises:
            ValueError: an unknown ``model_type``, a Workflow job without
                ``workflow_output`` or ``class_mapping``, or a Workflow option
                on another model type.

        Example:
            >>> job = project.autolabel("batch-id", model="gpt-6-2-sol-boxes",
            ...                         ontology={"a cat": "cat", "a dog": "dog"},
            ...                         size_filter={"minWidth": 20, "minHeight": 20})
            >>> project.autolabel_job(job["jobId"])["status"]

            Place the class skeletons on a keypoint-detection project:

            >>> job = project.autolabel("batch-id", model="gemini-4-argon-keypoints")

            Show the model labeled images of the project (Label by Example):

            >>> job = project.autolabel("batch-id", model="gemini-4-argon-boxes",
            ...                         ontology={"a green umbrella": "umbrella"},
            ...                         reference_examples=["image-id-1", "image-id-2"])

            Label a batch of videos in an action-recognition project:

            >>> job = project.autolabel("video-batch-id", model="video-segment",
            ...                         ontology={"a person jumps": "jump"},
            ...                         model_options={"sampleFps": 2})

            Label with a saved Workflow, keeping two of its classes as ``vehicle``:

            >>> job = project.autolabel("batch-id", model="vehicle-detector",
            ...                         model_type="workflow",
            ...                         workflow_output="predictions",
            ...                         class_mapping={"car": "vehicle", "truck": "vehicle"},
            ...                         confidence=0.4)
        """
        if preserve_existing_annotations is not None:
            replacement = "preserve" if preserve_existing_annotations else "replace"
            warnings.warn(
                "preserve_existing_annotations is deprecated and will be removed in a future release; "
                f'use existing_annotations="{replacement}" instead.',
                DeprecationWarning,
                stacklevel=2,
            )
            if existing_annotations is None and preserve_existing_annotations:
                existing_annotations = "preserve"
        wire_model_type, model_options = _resolve_autolabel_model(model, model_type, model_options)
        confidence_thresholds, workflow = _resolve_autolabel_workflow(
            model,
            model_type,
            workflow_output=workflow_output,
            class_mapping=class_mapping,
            workflow_inputs=workflow_inputs,
            workflow_image_input=workflow_image_input,
            confidence=confidence,
            confidence_thresholds=confidence_thresholds,
        )
        return rfapi.start_autolabel_job(
            self.__api_key,
            self.__workspace,
            self.__project_name,
            batch_id=batch_id,
            model_type=wire_model_type,
            ontology=_autolabel_ontology_payload(ontology),
            num_images_to_label=num_images,
            default_confidence=confidence,
            confidence_thresholds=confidence_thresholds,
            run_nms=run_nms,
            reviewer_email=reviewer_email,
            model_options=model_options,
            existing_annotations=existing_annotations,
            keypoint_confidence_threshold=keypoint_confidence_threshold,
            size_filter=size_filter,
            reference_examples=reference_examples,
            **workflow,
        )

    def autolabel_job(self, job_id: str) -> Dict:
        """Get status and progress for an auto-label job started with ``autolabel``.

        See ``Workspace.autolabel_job`` for the response fields, including video jobs.
        """
        return rfapi.get_autolabel_job(self.__api_key, self.__workspace, job_id)

    def get_batches(self) -> Dict:
        """
        Get a list of all batches in the project.

        Returns:
            Dict: A dictionary containing the list of batches

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="YOUR_API_KEY")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> batches = project.get_batches()
        """
        url = f"{API_URL}/{self.__workspace}/{self.__project_name}/batches?api_key={self.__api_key}"

        response = http.get(url)

        if response.status_code != 200:
            try:
                error_data = response.json()
                if "error" in error_data:
                    raise RuntimeError(error_data["error"])
                raise RuntimeError(response.text)
            except ValueError:
                raise RuntimeError(f"Failed to get batches: {response.text}")

        return response.json()

    def get_batch(self, batch_id: str) -> Dict:
        """
        Get information for a specific batch in the project.

        Args:
            batch_id (str): The ID of the batch to retrieve

        Returns:
            Dict: A dictionary containing the batch details

        Example:
            >>> import roboflow

            >>> rf = roboflow.Roboflow(api_key="YOUR_API_KEY")

            >>> project = rf.workspace().project("PROJECT_ID")

            >>> batch = project.get_batch("batch123")
        """
        url = f"{API_URL}/{self.__workspace}/{self.__project_name}/batches/{batch_id}?api_key={self.__api_key}"

        response = http.get(url)

        if response.status_code != 200:
            try:
                error_data = response.json()
                if "error" in error_data:
                    raise RuntimeError(error_data["error"])
                raise RuntimeError(response.text)
            except ValueError:
                raise RuntimeError(f"Failed to get batch {batch_id}: {response.text}")

        return response.json()

    def update_image_metadata(
        self,
        image_id: str,
        *,
        metadata: Optional[Dict] = None,
        remove_metadata: Optional[List[str]] = None,
        add_tags: Optional[List[str]] = None,
        remove_tags: Optional[List[str]] = None,
    ) -> Dict:
        """Update metadata and tags on a single image (synchronous).

        Values in ``metadata`` are upserted: new keys are added, existing keys
        are overwritten. The underlying endpoint is workspace-scoped, so the
        image only needs to belong to this project's workspace.

        Args:
            image_id: ID of an image in this workspace.
            metadata: Key-value pairs to set (string, number, or boolean values).
            remove_metadata: Metadata keys to delete.
            add_tags: Tags to add.
            remove_tags: Tags to remove.

        Returns:
            ``{"success": True}`` on success.

        Example:
            >>> import roboflow
            >>> rf = roboflow.Roboflow(api_key="YOUR_API_KEY")
            >>> project = rf.workspace().project("PROJECT_ID")
            >>> project.update_image_metadata(
            ...     "IMAGE_ID",
            ...     metadata={"camera_id": "cam001"},
            ...     add_tags=["reviewed"],
            ... )
        """
        return rfapi.update_image_metadata(
            api_key=self.__api_key,
            workspace_url=self.__workspace,
            image_id=image_id,
            metadata=metadata,
            remove_metadata=remove_metadata,
            add_tags=add_tags,
            remove_tags=remove_tags,
        )

    def delete_images(self, image_ids: List[str]):
        """
        Delete images from a project.

        Args:
            image_ids (List[str]): A list of image IDs to delete.

        Example:
            >>> import roboflow
            >>> rf = roboflow.Roboflow(api_key="")
            >>> project = rf.workspace().project("PROJECT_ID")
            >>> project.delete_images(image_ids=["image_id_1", "image_id_2"])
        """
        url = f"{API_URL}/{self.__workspace}/{self.__project_name}/images?api_key={self.__api_key}"

        payload = {"images": image_ids}

        response = http.delete(url, headers={"Content-Type": "application/json"}, json=payload)

        if response.status_code != 204:
            try:
                error_data = response.json()
                if "error" in error_data:
                    raise RuntimeError(error_data["error"])
                raise RuntimeError(response.text)
            except ValueError:
                raise RuntimeError(f"Failed to delete images: {response.text}")

    def delete(self):
        """
        Move this project to Trash (soft delete).

        The project is hidden from the workspace but retained for 30 days. Any
        in-flight training jobs for the project are cancelled. Within the 30-day
        window you can restore it via `Project.restore()` or from the Trash UI.

        Returns:
            dict: Server response with `{deleted: True, type: "project", ...}`.

        Example:
            >>> import roboflow
            >>> rf = roboflow.Roboflow(api_key="")
            >>> project = rf.workspace().project("PROJECT_ID")
            >>> project.delete()
        """
        return rfapi.delete_project(self.__api_key, self.__workspace, self.__project_name)

    def restore(self):
        """
        Restore this project from Trash.

        Looks up the project in the workspace Trash by its slug. Raises
        RuntimeError if the project isn't currently in Trash.

        Returns:
            dict: Server response with `{restored: True, type: "project", ...}`.

        Example:
            >>> import roboflow
            >>> rf = roboflow.Roboflow(api_key="")
            >>> project = rf.workspace().project("PROJECT_ID")
            >>> project.delete()
            >>> project.restore()
        """
        trash = rfapi.list_trash(self.__api_key, self.__workspace)
        projects = trash.get("sections", {}).get("projects", [])
        match = next((p for p in projects if p.get("url") == self.__project_name), None)
        if not match:
            raise RuntimeError(f"Project '{self.__project_name}' is not in Trash — nothing to restore.")
        return rfapi.restore_trash_item(self.__api_key, self.__workspace, "project", match["id"])

    def health(self, regenerate: bool = False) -> Dict:
        """Get health check statistics for this project.

        Args:
            regenerate: If True, force regeneration of health check data.

        Returns:
            Dict: Health check statistics including class balance,
                image dimensions, annotation counts, and split distribution.

        Example:
            >>> import roboflow
            >>> rf = roboflow.Roboflow(api_key="YOUR_API_KEY")
            >>> project = rf.workspace().project("PROJECT_ID")
            >>> health = project.health()
        """
        return rfapi.get_project_health(self.__api_key, self.__workspace, self.__project_name, regenerate=regenerate)
