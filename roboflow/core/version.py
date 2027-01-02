from __future__ import annotations

import copy
import json
import os
import sys
import time
import warnings
from typing import TYPE_CHECKING, Optional, Union

from dotenv import load_dotenv
from requests.exceptions import RequestException
from tqdm import tqdm

from roboflow.adapters import rfapi
from roboflow.config import (
    API_URL,
    APP_URL,
    DEMO_KEYS,
    TQDM_DISABLE,
    TYPE_ACTION_RECOGNITION,
    TYPE_CLASSICATION,
    TYPE_INSTANCE_SEGMENTATION,
    TYPE_KEYPOINT_DETECTION,
    TYPE_OBJECT_DETECTION,
    TYPE_ORIENTED_OBJECT_DETECTION,
    TYPE_SEMANTIC_SEGMENTATION,
    TYPE_TEXT_IMAGE_PAIRS,
    UNIVERSE_URL,
)
from roboflow.core.dataset import Dataset
from roboflow.models.classification import ClassificationModel
from roboflow.models.instance_segmentation import InstanceSegmentationModel
from roboflow.models.keypoint_detection import KeypointDetectionModel
from roboflow.models.object_detection import ObjectDetectionModel
from roboflow.models.semantic_segmentation import SemanticSegmentationModel
from roboflow.models.vlm import VLMModel
from roboflow.util import http
from roboflow.util.annotations import amend_data_yaml
from roboflow.util.general import extract_zip, write_line
from roboflow.util.model_processor import (
    UnsupportedModelError,
    package_custom_weights_interactive,
    validate_model_type_for_project,
)
from roboflow.util.train_recipe import fold_epochs_into_recipe
from roboflow.util.versions import get_model_format, get_wrong_dependencies_versions

if TYPE_CHECKING:
    import numpy as np

    from roboflow.core.training import TrainedModel, Training
    from roboflow.models.inference import InferenceModel

load_dotenv()

_TRAINING_POLL_INTERVAL = 5
_TRAINING_EXPORT_TIMEOUT = 1800
_ACTIVE_TRAINING_STATES = {"initializing", "queued", "generating", "training", "running", "mining"}


class Version:
    """
    Class representing a Roboflow dataset version.
    """

    def __init__(
        self,
        version_dict,
        type,
        api_key,
        name,
        version,
        model_format,
        local: Optional[str],
        workspace,
        project,
        public,
        colors=None,
    ):
        """
        Initialize a Version object.
        """
        self.colors = colors
        if api_key:
            self.__api_key = api_key
            self.name = name
            self.version = unwrap_version_id(version_id=version)
            self.type = type
            self.augmentation = version_dict["augmentation"]
            self.created = version_dict["created"]
            self.id = version_dict["id"]
            self.images = version_dict["images"]
            self.preprocessing = version_dict["preprocessing"]
            self.splits = version_dict["splits"]
            self.model_format = model_format
            self.workspace = workspace
            self.project = project
            self.public = public
            if "exports" in version_dict.keys():
                self.exports = version_dict["exports"]
            else:
                self.exports = []

            version_without_workspace = os.path.basename(str(version))

            # Derive the legacy single-model flag from the payload the caller
            # already fetched. Keeping __init__ free of network side effects means
            # a transient/mocked request failure can't break basic version
            # retrieval; the v2 surface (models()/trainings()) does its own reads.
            has_model = bool(version_dict.get("model"))

            if not has_model:
                self.model = None
            elif self.type == TYPE_OBJECT_DETECTION:
                self.model = ObjectDetectionModel(
                    self.__api_key,
                    self.id,
                    self.name,
                    version_without_workspace,
                    local=local,
                    colors=self.colors,
                    preprocessing=self.preprocessing,
                )
            elif self.type == TYPE_CLASSICATION:
                self.model = ClassificationModel(
                    self.__api_key,
                    self.id,
                    self.name,
                    version_without_workspace,
                    local=local,
                    colors=self.colors,
                    preprocessing=self.preprocessing,
                )
            elif self.type == TYPE_INSTANCE_SEGMENTATION:
                self.model = InstanceSegmentationModel(
                    self.__api_key,
                    self.id,
                    colors=self.colors,
                    preprocessing=self.preprocessing,
                    local=local,
                )
            elif self.type == TYPE_SEMANTIC_SEGMENTATION:
                self.model = SemanticSegmentationModel(self.__api_key, self.id)
            elif self.type == TYPE_KEYPOINT_DETECTION:
                self.model = KeypointDetectionModel(
                    self.__api_key, self.id, version=version_without_workspace, colors=self.colors
                )
            elif self.type == TYPE_TEXT_IMAGE_PAIRS:
                self.model = VLMModel(
                    self.__api_key,
                    self.id,
                    self.name,
                    version_without_workspace,
                    local=local,
                    colors=self.colors,
                    preprocessing=self.preprocessing,
                )
            else:
                self.model = None

        elif DEMO_KEYS:
            api_key = DEMO_KEYS[0]
            if api_key == "coco-128-sample":
                self.__api_key = api_key
                self.model_format = model_format
                self.name = "coco-128"
                self.version = "1"
            else:
                self.__api_key = api_key
                self.model_format = model_format
                self.name = "chess-pieces-new"
                self.version = "23"
                self.id = "joseph-nelson/chess-pieces-new"

    @property
    def model(self):
        """Deprecated. The version's legacy single inference model, or ``None``.

        A version may now own many trained models (MMPV). This single-model
        attribute cannot represent that, so it is deprecated in favor of
        :meth:`models`, which returns every trained model for the version, and
        :meth:`trainings`, which exposes the runs that produced them.
        """
        warnings.warn(
            "version.model is deprecated and will be removed in a future release; "
            "use version.models() (all trained models) or version.trainings() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(self, "_model", None)

    @model.setter
    def model(self, value):
        self._model = value

    def trainings(self):
        """List this version's trainings as Training objects (DNA ``trainings.list``).

        An MMPV version may own many; a legacy (SMPV) version reports its single
        run. Returns a list of :class:`~roboflow.core.training.Training`.
        """
        from roboflow.core.training import Training

        raw = rfapi.list_trainings_for_version(self.__api_key, self.workspace, self.project, self.version)
        return [
            Training(self.__api_key, self.workspace, self.project, self.version, t, colors=self.colors) for t in raw
        ]

    def models(self):
        """All trained models for this version — the union across its trainings.

        Mirrors the backend's "a version's models are the union across its
        trainings" rule. Returns a list of
        :class:`~roboflow.core.training.TrainedModel`.
        """
        result = []
        for training in self.trainings():
            result.extend(training.models)
        return result

    def describe_train_recipe(self, model_type: str) -> dict:
        """Fetch the v2 training recipe schema and template for a model type.

        Args:
            model_type: The model type to describe (e.g. ``"rfdetr-medium"``).

        Returns:
            dict: The API response with the tunable ``schema``
            (hyperparameters, allowed online augmentation/preprocessing
            steps, input constraints) and a ready-to-submit ``template``
            that can be edited and passed to :meth:`create_training`.

        Raises:
            RoboflowError: If the Roboflow API returns an error.
        """
        workspace, project, *_ = self.id.rsplit("/")
        return rfapi.get_train_recipe(
            api_key=self.__api_key,
            workspace_url=workspace,
            project_url=project,
            version=self.version,
            model_type=model_type,
        )

    def create_training(self, speed=None, model_type=None, checkpoint=None, epochs=None, train_recipe=None) -> Training:
        """Create a v2 training run and return a Training object.

        This returns after the API accepts the run, so callers can refresh its status
        or look up its models using the training ID.

        To customize hyperparameters or online augmentation, fetch the recipe
        template via :meth:`describe_train_recipe`, edit it, and pass it as
        ``train_recipe``; the server dense-fills any defaults the recipe
        omits. A recipe is optional for Action Recognition projects too.
        For oriented object detection, the server prepares the dataset export
        before starting the run.

        Args:
            speed: Training speed preset (e.g. ``"fast"``).
            model_type: The model type to train (e.g. ``"rfdetr-medium"``).
                Required for Action Recognition projects.
            checkpoint: Checkpoint to start training from.
            epochs: Number of epochs to train. When a ``train_recipe`` is
                given, this is folded into the recipe's hyperparameters
                unless they already set ``"epochs"``, because the server
                resolves the recipe's dense-filled epochs ahead of this
                top-level value.
            train_recipe: A full recipe to submit — typically the
                ``template`` from :meth:`describe_train_recipe` with edited
                ``hyperparameters`` / ``online_augmentation``. Requires
                ``model_type``: recipes are minted per model type.

        Raises:
            ValueError: If an Action Recognition project has no ``model_type``,
                or if ``train_recipe`` is given without ``model_type``.
            RoboflowError: If the API rejects the request, an oriented object
                detection version has no images, or its run cannot be confirmed.
            TimeoutError: If the oriented object detection export is still preparing.

        Example:
            Start Action Recognition training without blocking::

                training = version.create_training(model_type="cosmos3-edge", epochs=5)
                print(training.training_id)

            Launch a small learning-rate sweep and poll for completion::

                import copy
                import time

                template = version.describe_train_recipe("rfdetr-medium")["template"]
                trainings = []
                for lr in (1e-4, 3e-4, 1e-3):
                    recipe = copy.deepcopy(template)
                    recipe["hyperparameters"] = {"lr": lr}
                    trainings.append(
                        version.create_training(model_type="rfdetr-medium", train_recipe=recipe)
                    )
                pending = list(trainings)
                while pending:
                    for training in list(pending):
                        if training.refresh().status in ("finished", "failed"):
                            pending.remove(training)
                    time.sleep(60)
        """
        from roboflow.core.training import Training

        if self.type == TYPE_ACTION_RECOGNITION and not model_type:
            raise ValueError("model_type is required for Action Recognition training")

        if train_recipe is not None and not model_type:
            raise ValueError(
                "model_type is required when passing train_recipe: recipes are "
                "minted per model type (see describe_train_recipe)."
            )
        if train_recipe is not None and epochs is not None:
            # Fold epochs into the recipe: the server dense-fills recipe
            # hyperparameters (including a default epochs) and resolves them
            # ahead of the body's top-level epochs, which would otherwise be
            # silently ignored. An epochs set in the recipe wins.
            train_recipe = fold_epochs_into_recipe(train_recipe, epochs)

        oriented = self.type == TYPE_ORIENTED_OBJECT_DETECTION
        self.__wait_if_generating(reject_empty=oriented)

        if model_type and not oriented:
            train_model_format = get_model_format(model_type)
            if train_model_format not in self.exports:
                self.export(train_model_format)

        workspace, project, *_ = self.id.rsplit("/")
        request_options = {"ensure_export": True} if oriented else {}
        deadline = time.monotonic() + _TRAINING_EXPORT_TIMEOUT
        while True:
            try:
                raw = rfapi.create_training_v2(
                    api_key=self.__api_key,
                    workspace_url=workspace,
                    project_url=project,
                    version=self.version,
                    speed=speed if speed else None,
                    checkpoint=checkpoint if checkpoint else None,
                    model_type=model_type if model_type else None,
                    epochs=epochs,
                    train_recipe=train_recipe,
                    **request_options,
                )
            except rfapi.TrainingExportPendingError as error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"The export for version {self.version} is still preparing. "
                        "Retry training on this version to use the same export."
                    ) from error
                time.sleep(min(_TRAINING_POLL_INTERVAL, remaining))
            except RequestException:
                if not oriented:
                    raise
                raise rfapi.RoboflowError(
                    f"Could not confirm whether training started on version {self.version}. "
                    "Inspect its training runs before retrying."
                ) from None
            else:
                break

        training = Training(self.__api_key, workspace, project, self.version, raw, colors=self.colors)
        if oriented and (not isinstance(training.training_id, str) or not training.training_id.strip()):
            raise rfapi.RoboflowError(f"The API did not return a training ID for version {self.version}.")
        return training

    def __check_if_generating(self, *, reject_empty=False):
        # check Roboflow API to see if this version is still generating
        versiondict = rfapi.get_version(
            api_key=self.__api_key,
            workspace_url=self.workspace,
            project_url=self.project,
            version=self.version,
            nocache=True,
        )
        version_obj = versiondict.get("version", {})
        if reject_empty and version_obj.get("generating") is False and version_obj.get("images") == 0:
            raise rfapi.RoboflowError(f"Dataset version {self.version} has no generated images.")
        progress = 0.0 if version_obj.get("progress") is None else float(version_obj.get("progress"))
        generating = bool(version_obj.get("generating") or version_obj.get("images", 0) == 0)
        return generating, progress

    def __wait_if_generating(self, recurse=False, *, reject_empty=False):
        # checks if a given version is still in the progress of generating

        still_generating, progress = self.__check_if_generating(reject_empty=reject_empty)

        if still_generating:
            progress_message = "Generating version still in progress. Progress: " + str(round(progress * 100, 2)) + "%"
            sys.stdout.write("\r" + progress_message)
            sys.stdout.flush()
            time.sleep(5)
            return self.__wait_if_generating(recurse=True, reject_empty=reject_empty)

        else:
            if recurse:
                sys.stdout.write("\n")
                sys.stdout.flush()
            return

    def download(self, model_format=None, location=None, overwrite: bool = False):
        """
        Download and extract a ZIP of a version's dataset in a given format

        :param model_format: A format to use for downloading
        :param location: An optional path for saving the file
        :param overwrite: An optional flag to prevent dataset overwrite when dataset is already downloaded

        Args:
            model_format (str): A format to use for downloading
            location (str): An optional path for saving the file
            overwrite (bool): An optional flag to overwrite an existing dataset if the dataset has already downloaded

        Returns:
            Dataset Object

        Raises:
            RuntimeError: If the Roboflow API returns an error with a helpful JSON body
            HTTPError: If the Network/Roboflow API fails and does not return JSON
        """  # noqa: E501 // docs

        self.__wait_if_generating()

        model_format = self.__get_format_identifier(model_format)

        if model_format not in self.exports:
            self.export(model_format)

        # if model_format is not in

        if location is None:
            location = self.__get_download_location()
        if os.path.exists(location) and not overwrite:
            return Dataset(self.name, self.version, model_format, os.path.abspath(location))

        if self.__api_key == "coco-128-sample":
            link = "https://app.roboflow.com/ds/n9QwXwUK42?key=NnVCe2yMxP"
        else:
            workspace, project, *_ = self.id.rsplit("/")
            try:
                export_info = rfapi.get_version_export(
                    api_key=self.__api_key,
                    workspace_url=workspace,
                    project_url=project,
                    version=self.version,
                    format=model_format,
                )
            except rfapi.RoboflowError as e:
                raise RuntimeError(str(e))

            if "ready" in export_info and export_info.get("ready") is False:
                raise RuntimeError(export_info)

            link = export_info["export"]["link"]

        self.__download_zip(link, location, model_format)
        extract_zip(location, desc=f"Extracting Dataset Version Zip to {location} in {model_format}:")
        self.__reformat_yaml(location, model_format)  # TODO: is roboflow-python a place to be munging yaml files?

        return Dataset(self.name, self.version, model_format, os.path.abspath(location))

    def export(self, model_format=None) -> bool | None:
        """
        Ask the Roboflow API to generate a version's dataset in a given format so that it can be downloaded via the `download()` method.

        The export will be asynchronously generated and available for download after some amount of seconds - depending on dataset size.

        Args:
            model_format (str): A format to use for downloading

        Returns:
            True if the export was successful, RuntimeError if the export failed

        Raises:
            RuntimeError: If the Roboflow API returns an error with a helpful JSON body
            HTTPError: If the Network/Roboflow API fails and does not return JSON
        """  # noqa: E501 // docs

        model_format = self.__get_format_identifier(model_format)

        self.__wait_if_generating()

        workspace, project, *_ = self.id.rsplit("/")
        export_info = rfapi.get_version_export(
            api_key=self.__api_key,
            workspace_url=workspace,
            project_url=project,
            version=self.version,
            format=model_format,
        )
        while "ready" in export_info and export_info.get("ready") is False:
            progress = export_info.get("progress", 0.0)
            progress_message = (
                "Exporting format " + model_format + " in progress : " + str(round(progress * 100, 2)) + "%"
            )
            sys.stdout.write("\r" + progress_message)
            sys.stdout.flush()
            time.sleep(1)
            export_info = rfapi.get_version_export(
                api_key=self.__api_key,
                workspace_url=workspace,
                project_url=project,
                version=self.version,
                format=model_format,
            )
        if "export" in export_info:
            sys.stdout.write("\n")
            print("\r" + "Version export complete for " + model_format + " format")
            sys.stdout.flush()
            return True
        else:
            raise RuntimeError(f"Unexpected export {export_info}")

    def train(
        self, speed=None, model_type=None, checkpoint=None, plot_in_notebook=False, epochs=None
    ) -> InferenceModel | TrainedModel:
        """
        Train a dataset version and wait for the trained model.

        Args:
            speed: Whether to train quickly or accurately. Note: accurate training is a paid feature. Default speed is `fast`.
            model_type: The type of model to train. Default depends on kind of project. It takes precedence over speed. You can check the list of model ids by sending an invalid parameter in this argument.
            checkpoint: A string representing the checkpoint to use while training
            epochs: Number of epochs to train the model
            plot_in_notebook: Whether to plot the training results. Defaults to `False` and is unavailable for oriented object detection.

        Returns:
            The trained model. Oriented object detection returns a TrainedModel.

        Raises:
            RuntimeError: If the Roboflow API returns an error with a helpful JSON body
            HTTPError: If the Network/Roboflow API fails and does not return JSON
            RoboflowError: If oriented object detection training cannot be started or completed.
            ValueError: If notebook plotting is requested for oriented object detection.
            TimeoutError: If the oriented object detection export is still preparing.
        """  # noqa: E501 // docs

        if self.type == TYPE_ORIENTED_OBJECT_DETECTION:
            if plot_in_notebook:
                raise ValueError("Notebook plotting is unavailable for oriented object detection training.")
            training = self.create_training(speed=speed, model_type=model_type, checkpoint=checkpoint, epochs=epochs)
            return self._wait_for_oriented_model(training)

        self.__wait_if_generating()

        train_model_format = get_model_format(model_type)
        if train_model_format not in self.exports:
            self.export(train_model_format)

        workspace, project, *_ = self.id.rsplit("/")

        payload_speed = speed if speed else None
        payload_checkpoint = checkpoint if checkpoint else None
        payload_model_type = model_type if model_type else None

        write_line("Reaching out to Roboflow to start training...")

        rfapi.start_version_training(
            api_key=self.__api_key,
            workspace_url=workspace,
            project_url=project,
            version=self.version,
            speed=payload_speed,
            checkpoint=payload_checkpoint,
            model_type=payload_model_type,
            epochs=epochs,
        )

        status = "training"

        if plot_in_notebook:
            from IPython.display import clear_output
            from matplotlib import pyplot as plt

            def live_plot(epochs, mAP, loss, title=""):
                clear_output(wait=True)

                plt.subplot(2, 1, 1)
                plt.plot(epochs, mAP, "#00FFCE")
                plt.title(title)
                plt.ylabel("mAP")

                plt.subplot(2, 1, 2)
                plt.plot(epochs, loss, "#A351FB")
                plt.xlabel("epochs")
                plt.ylabel("loss")
                plt.show()

        first_graph_write = False
        previous_epochs: Union[np.ndarray, list] = []
        num_machine_spin_dots = []

        while status == "training" or status == "running":
            version_response = rfapi.get_version(
                api_key=self.__api_key,
                workspace_url=self.workspace,
                project_url=self.project,
                version=self.version,
                nocache=True,
            )
            version = version_response.get("version", {})
            if "models" in version.keys():
                models = version["models"]
            else:
                models = {}

            if "train" in version.keys():
                if "results" in version["train"].keys():
                    status = "finished"
                    break
                if "status" in version["train"].keys():
                    if version["train"]["status"] == "failed":
                        write_line(line="Training failed")
                        break

            epoch_ids: Union[np.ndarray, list]
            mAP: Union[np.ndarray, list]
            loss: Union[np.ndarray, list]

            if "roboflow-train" in models.keys():
                import numpy as np

                # training has started
                epoch_ids = np.array([int(epoch["epoch"]) for epoch in models["roboflow-train"]["epochs"]])
                mAP = np.array([float(epoch["mAP"]) for epoch in models["roboflow-train"]["epochs"]])
                loss = np.array(
                    [
                        sum(float(epoch[key]) for key in ["box_loss", "class_loss", "obj_loss"] if key in epoch)
                        for epoch in models["roboflow-train"]["epochs"]
                    ]
                )

                title = "Training in Progress"
                # plottling logic
            else:
                num_machine_spin_dots.append(".")
                if len(num_machine_spin_dots) > 5:
                    num_machine_spin_dots = ["."]
                title = "Training Machine Spinning Up" + "".join(num_machine_spin_dots)

                epoch_ids = []
                mAP = []
                loss = []

            if (len(epoch_ids) > len(previous_epochs)) or (len(epoch_ids) == 0):
                if plot_in_notebook:
                    live_plot(epoch_ids, mAP, loss, title)
                else:
                    if len(epoch_ids) > 0:
                        title = (
                            title
                            + ": Epoch: "
                            + str(epoch_ids[-1])
                            + " mAP: "
                            + str(mAP[-1])
                            + " loss: "
                            + str(loss[-1])
                        )
                    if not first_graph_write:
                        write_line(title)
                        first_graph_write = True

            previous_epochs = copy.deepcopy(epoch_ids)

            time.sleep(5)

        if not getattr(self, "_model", None):
            if self.type == TYPE_OBJECT_DETECTION:
                self.model = ObjectDetectionModel(
                    self.__api_key,
                    self.id,
                    self.name,
                    self.version,
                    colors=self.colors,
                    preprocessing=self.preprocessing,
                )
            elif self.type == TYPE_CLASSICATION:
                self.model = ClassificationModel(
                    self.__api_key,
                    self.id,
                    self.name,
                    self.version,
                    colors=self.colors,
                    preprocessing=self.preprocessing,
                )
            elif self.type == TYPE_INSTANCE_SEGMENTATION:
                self.model = InstanceSegmentationModel(
                    self.__api_key,
                    self.id,
                    colors=self.colors,
                    preprocessing=self.preprocessing,
                )
            elif self.type == TYPE_SEMANTIC_SEGMENTATION:
                self.model = SemanticSegmentationModel(self.__api_key, self.id)
            elif self.type == TYPE_KEYPOINT_DETECTION:
                self.model = KeypointDetectionModel(self.__api_key, self.id, version=self.version, colors=self.colors)
            else:
                raise ValueError(f"Unsupported model type: {self.type}")

        # return the model object
        assert self._model
        return self._model

    def _wait_for_oriented_model(self, training: Training) -> TrainedModel:
        """Wait for the specific run started by train() and return its model."""
        run = f"Training {training.training_id} on version {self.version}"
        try:
            while training.status in _ACTIVE_TRAINING_STATES:
                time.sleep(_TRAINING_POLL_INTERVAL)
                training.refresh()
            models = training.models if training.status in {"finished", "stopped"} else None
        except (rfapi.RoboflowError, RequestException) as error:
            raise rfapi.RoboflowError(
                f"{run} could not be read. Inspect the run on this version before retrying.",
                status_code=getattr(error, "status_code", None),
            ) from None

        if models is None:
            raise rfapi.RoboflowError(f"{run} ended with status {training.status!r}.")
        if len(models) != 1:
            raise rfapi.RoboflowError(f"{run} returned {len(models)} models. Inspect the run on this version.")
        return models[0]

    # @warn_for_wrong_dependencies_versions([("ultralytics", "==", "8.0.196")])
    def deploy(self, model_type: str, model_path: str, filename: str = "weights/best.pt") -> None:
        """Uploads provided weights file to Roboflow.

        Args:
            model_type (str): The type of the model to be deployed.
            model_path (str): File path to the model weights to be uploaded.
            filename (str, optional): The name of the weights file. Defaults to "weights/best.pt".
        """
        if model_type == "owlv2":
            raise UnsupportedModelError("Use workspace.deploy_model to upload an open-vocabulary OWLv2 model.")
        bundle = package_custom_weights_interactive(model_type, model_path, filename, build_dir=model_path)

        self._validate_against_project_type(bundle.model_type)
        self._upload_zip(bundle.model_type, model_path, bundle.archive_path.name)

    def _validate_against_project_type(self, model_type: str) -> None:
        validate_model_type_for_project(model_type, self.type, self.project)

    def _upload_zip(self, model_type: str, model_path: str, model_file_name: str):
        """Upload the packaged model archive to a signed URL.

        Raises:
            rfapi.RoboflowError: If the upload URL cannot be obtained or the
                upload itself fails, so callers (including the CLI) can tell
                a failed deploy from a successful one.
        """
        res = None
        try:
            res = http.get(
                f"{API_URL}/{self.workspace}/{self.project}/{self.version}"
                f"/uploadModel?api_key={self.__api_key}&modelType={model_type}&nocache=true"
            )
            if res.status_code == 429:
                raise rfapi.RoboflowError(
                    "Model upload was rejected (429). This version may already"
                    " have a trained model; generate and train a new version"
                    " in order to upload a model to Roboflow.",
                    status_code=429,
                )
            res.raise_for_status()
        except rfapi.RoboflowError:
            raise
        except Exception as e:
            raise rfapi.RoboflowError(
                f"Failed to get the model upload URL: {e}",
                status_code=getattr(res, "status_code", None),
            ) from e

        try:
            upload_url = res.json()["url"]
        except Exception as e:
            raise rfapi.RoboflowError(
                "The model upload response did not include an upload URL.",
                status_code=getattr(res, "status_code", None),
            ) from e

        res = None
        try:
            with open(os.path.join(model_path, model_file_name), "rb") as archive:
                res = http.put(upload_url, data=archive)
            res.raise_for_status()
        except Exception as e:
            raise rfapi.RoboflowError(
                f"Failed to upload the model: {e}",
                status_code=getattr(res, "status_code", None),
            ) from e

        print(f"View the status of your deployment at: {APP_URL}/{self.workspace}/{self.project}/{self.version}")
        if self.public:
            print(
                "Share your model with the world at:"
                f" {UNIVERSE_URL}/{self.workspace}/{self.project}/"
                f"model/{self.version}"
            )

    def __download_zip(self, link, location, format):
        """
        Download a dataset's zip file from the given URL and save it in the desired location

        Args:
            link (str): link the URL of the remote zip file
            location (str): filepath of the data directory to save the zip file to
            format (str): the format identifier string
        """  # noqa: E501 // docs
        if not os.path.exists(location):
            os.makedirs(location)

        def bar_progress(current, total, width=80):
            progress_message = (
                f"Downloading Dataset Version Zip in {location} to {format}: "
                f"{current / total * 100:.0f}% [{current} / {total}] bytes"
            )
            sys.stdout.write("\r" + progress_message)
            sys.stdout.flush()

        try:
            response = http.get(link, stream=True)

            # write the zip file to the desired location
            with open(location + "/roboflow.zip", "wb") as f:
                total_length = int(response.headers.get("content-length"))  # type: ignore[arg-type]
                desc = None if TQDM_DISABLE else f"Downloading Dataset Version Zip in {location} to {format}:"
                for chunk in tqdm(
                    response.iter_content(chunk_size=1024),
                    desc=desc,
                    total=int(total_length / 1024) + 1,
                ):
                    if chunk:
                        f.write(chunk)
                        f.flush()

        except Exception as e:
            print(f"Error when trying to download dataset @ {link}")
            raise e
        sys.stdout.write("\n")
        sys.stdout.flush()

    def __get_download_location(self):
        """
        Get the local path to save a downloaded dataset to

        Returns:
            str: the local path
        """
        version_slug = self.name.replace(" ", "-")
        filename = f"{version_slug}-{self.version}"

        directory = os.environ.get("DATASET_DIRECTORY")
        if directory:
            return f"{directory}/{filename}"

        return filename

    def __get_download_url(self, format):
        """
        Get the Roboflow API URL for downloading (and exporting downloadable zips)

        Args:
            format (str): the format identifier string

        Returns:
            str: the Roboflow API URL
        """
        workspace, project, *_ = self.id.rsplit("/")
        return f"{API_URL}/{workspace}/{project}/{self.version}/{format}"

    def __get_format_identifier(self, format):
        """
        If `format` is none, fall back to the instance's `model_format` value.

        If a human readable format name was passed, return the identifier that should be used for Roboflow API calls

        Otherwise, assume that the passed in format is also the identifier

        Args:
            format (str): a human readable format string

        Returns:
            str: format identifier string
        """  # noqa: E501 // docs
        if not format:
            format = self.model_format

        if not format:
            raise RuntimeError(
                "You must pass a format argument to version.download() or define a model in your Roboflow object"
            )

        friendly_formats = {"yolov5": "yolov5pytorch", "yolov7": "yolov7pytorch"}

        return friendly_formats.get(format, format)

    def __reformat_yaml(self, location: str, format: str):
        """
        Certain formats seem to require reformatting the downloaded YAML.

        Args:
            location (str): filepath of the data directory that contains the yaml file
            format (str): the format identifier string
        """  # noqa: E501 // docs
        data_path = os.path.join(location, "data.yaml")

        def data_yaml_callback(content: dict) -> dict:
            if format == "mt-yolov6":
                content["train"] = location + content["train"].lstrip(".")
                content["val"] = location + content["val"].lstrip(".")
                content["test"] = location + content["test"].lstrip(".")
            if format in ["yolov5pytorch", "yolov7pytorch"]:
                content["train"] = location + content["train"].lstrip("..")
                content["val"] = location + content["val"].lstrip("..")
            try:
                # get_wrong_dependencies_versions raises exception if ultralytics is not installed at all  # noqa: E501 // docs
                if format == "yolov8" and not get_wrong_dependencies_versions(
                    dependencies_versions=[("ultralytics", "==", "8.0.196")]
                ):
                    content["train"] = "train/images"
                    content["val"] = "valid/images"
                    content["test"] = "test/images"
            except ModuleNotFoundError:
                pass
            return content

        if format in ["yolov5pytorch", "mt-yolov6", "yolov7pytorch", "yolov8", "yolov9"]:
            amend_data_yaml(path=data_path, callback=data_yaml_callback)

    def delete(self):
        """
        Move this version to Trash (soft delete).

        Any in-flight training job on the version is cancelled. The version is
        retained for 30 days and can be restored via `Version.restore()` or the
        Trash UI.

        Returns:
            dict: Server response with `{deleted: True, type: "version", ...}`.
        """
        return rfapi.delete_version(self.__api_key, self.workspace, self.project, self.version)

    def restore(self):
        """
        Restore this version from Trash.

        Looks up the version in the workspace Trash by (project, version id).
        Raises RuntimeError if it isn't currently in Trash. The parent project
        must not itself be in Trash.

        Returns:
            dict: Server response with `{restored: True, type: "version", ...}`.
        """
        trash = rfapi.list_trash(self.__api_key, self.workspace)
        versions = trash.get("sections", {}).get("versions", [])
        # `self.project` is the project URL slug (set by Project at init time
        # from `a_project["id"].rsplit("/")[1]`), so we match against
        # `parentUrl`. The trash payload's `parentId` is the Firestore doc id,
        # which the SDK never holds — no need for a fallback.
        match = next(
            (v for v in versions if str(v.get("id")) == str(self.version) and v.get("parentUrl") == self.project),
            None,
        )
        if not match:
            raise RuntimeError(f"Version '{self.project}/{self.version}' is not in Trash — nothing to restore.")
        return rfapi.restore_trash_item(
            self.__api_key,
            self.workspace,
            "version",
            match["id"],
            parent_id=match.get("parentId"),
        )

    def delete_training(self, training_id: Optional[str] = None):
        """
        Move one of this version's training runs to Trash (soft delete).

        The run and every model it produced disappear from listings but stay
        restorable for 30 days via `Version.restore_training()` or the Trash
        UI, after which they are permanently deleted. The server refuses
        in-flight runs (stop or cancel first). The version's hosted endpoint
        always serves the oldest remaining run's model: deleting the serving
        run switches serving to the next-oldest run (`versionAliasAction:
        "repointed"`) or stops it when no other run survives (`"deleted"`);
        restoring the oldest run hands serving back.

        Args:
            training_id: Training id of the run to delete (a version can own
                several runs). Omit to target the version's sole run — resolved
                client-side; several runs raise with their ids listed.

        Returns:
            dict: Server response with `{deleted: True, type: "training", ..., trash: True}`
                (the same shape as project/version/workflow deletion).
        """
        resolved_id = rfapi.resolve_version_training_id(
            self.__api_key,
            self.workspace,
            self.project,
            self.version,
            training_id,
        )
        return rfapi.delete_version_training(
            self.__api_key,
            self.workspace,
            self.project,
            self.version,
            training_id=resolved_id,
        )

    def restore_training(self, training_id: str):
        """
        Restore one of this version's trashed training runs.

        Goes through the shared workspace trash-restore route (the same one
        project/version/workflow restores use) with `type: "training"`.

        Args:
            training_id: Training id of the trashed run (required — trashed
                runs are invisible to the sole-run fallback).

        Returns:
            dict: Server response from the trash restore route.
        """
        if not training_id or not str(training_id).strip():
            raise ValueError("training_id is required")
        return rfapi.restore_trash_item(self.__api_key, self.workspace, "training", training_id)

    def __str__(self):
        """
        String representation of version object.
        """
        json_value = {
            "name": self.name,
            "type": self.type,
            "version": self.version,
            "augmentation": self.augmentation,
            "created": self.created,
            "preprocessing": self.preprocessing,
            "splits": self.splits,
            "workspace": self.workspace,
        }
        return json.dumps(json_value, indent=2)


def unwrap_version_id(version_id: str) -> str:
    return version_id if "/" not in str(version_id) else version_id.rsplit("/", maxsplit=1)[-1]
