import json
import mimetypes
import os
import threading
import urllib
from typing import Any, Dict, List, Optional, Union
from urllib.parse import quote

import requests
from requests.exceptions import RequestException
from requests_toolbelt.multipart.encoder import MultipartEncoder

from roboflow.config import API_URL, DEFAULT_BATCH_NAME, DEFAULT_JOB_NAME
from roboflow.util import http
from roboflow.util.autolabel_utils import existing_annotations_flags
from roboflow.util.search_utils import normalize_media_types


class RoboflowError(Exception):
    """Generic API error.

    Optional `status_code` is the HTTP status from the upstream response
    when available — set by helpers like `_raise_for_trash_response` so
    callers can branch on auth (401) vs not-found (404) without string
    matching the message. Existing call sites that pass only a message
    still work; the attribute defaults to `None`.
    """

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class TrainingExportPendingError(RoboflowError):
    """The API is preparing an export and has not started a training run."""


class ImageUploadError(RoboflowError):
    def __init__(self, message, status_code=None):
        self.message = message
        self.retries = 0
        super().__init__(self.message, status_code=status_code)


class AnnotationSaveError(RoboflowError):
    def __init__(self, message, status_code=None):
        self.message = message
        self.retries = 0
        super().__init__(self.message, status_code=status_code)


def get_workspace(api_key, workspace_url):
    url = f"{API_URL}/{workspace_url}?api_key={api_key}"
    response = http.get(url)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    result = response.json()
    return result


def get_project(api_key, workspace_url, project_url):
    url = f"{API_URL}/{workspace_url}/{project_url}?api_key={api_key}"
    response = http.get(url)
    if response.status_code != 200:
        raise RoboflowError(response.text, status_code=response.status_code)
    result = response.json()
    return result


def get_project_health(api_key, workspace_url, project_url, regenerate=False):
    """GET /{workspace}/{project}/health — dataset health check statistics."""
    url = f"{API_URL}/{workspace_url}/{project_url}/health?api_key={api_key}"
    if regenerate:
        url += "&regenerate=true"
    response = http.get(url)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def start_version_training(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    *,
    speed: Optional[str] = None,
    checkpoint: Optional[str] = None,
    model_type: Optional[str] = None,
    epochs: Optional[int] = None,
):
    """
    Start a training job for a specific version.

    This is a thin plumbing wrapper around the backend endpoint.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/train?api_key={api_key}&nocache=true"

    data: Dict[str, Union[str, int]] = {}
    if speed is not None:
        data["speed"] = speed
    if checkpoint is not None:
        data["checkpoint"] = checkpoint
    if model_type is not None:
        # API expects camelCase
        data["modelType"] = model_type
    if epochs is not None:
        data["epochs"] = epochs

    response = http.post(url, json=data)
    if not response.ok:
        raise RoboflowError(response.text)
    return True


def cancel_version_training(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    *,
    continue_if_no_refund: bool = False,
):
    """Cancel an in-flight training run.

    Backend handler is canonical for both vanilla and NAS trainings — it
    accepts ``mining`` status, so this works for NAS sweeps too.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/train/cancel?api_key={api_key}"
    body: Dict[str, Union[str, int, bool]] = {}
    if continue_if_no_refund:
        body["continueIfNoRefund"] = True
    response = http.post(url, json=body)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json() if response.content else {"success": True}


def stop_version_training(api_key: str, workspace_url: str, project_url: str, version: str):
    """Request an early stop on an in-flight training run.

    The backend flips ``train.requestedStop``; the run finishes the current
    phase gracefully (mining or training).
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/train/stop?api_key={api_key}"
    response = http.post(url, json={})
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json() if response.content else {"success": True}


def resolve_version_training_id(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    training_id: Optional[str] = None,
) -> str:
    """Resolve the training run a version-scoped call targets.

    A supplied id is returned as-is (blank → ``ValueError``). When omitted,
    the version's sole run is resolved via ``list_trainings_for_version``;
    zero or multiple runs raise with the run ids so the caller can pick one.
    """
    if training_id is not None:
        if not str(training_id).strip():
            raise ValueError("training_id must be a non-empty string when provided")
        return training_id
    trainings = list_trainings_for_version(api_key, workspace_url, project_url, version)
    if not trainings:
        raise RoboflowError(f"No training runs found for {project_url}/{version}.")
    if len(trainings) > 1:
        ids = ", ".join(str(t.get("id")) for t in trainings)
        raise RoboflowError(
            f"MULTIPLE_TRAININGS: version {project_url}/{version} owns several runs ({ids}); pass training_id."
        )
    return str(trainings[0].get("id"))


def delete_version_training(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    *,
    training_id: str,
):
    """Move a terminal training run to the workspace Trash (soft delete).

    DELETE /{workspace}/{project}/{version}/v2/trainings/{training_id} — the
    same resource-DELETE pattern as project/version/workflow deletion, and the
    same ``{deleted, type, ..., trash: true}`` response shape. The run and
    every model it produced disappear from listings but stay restorable for
    30 days via ``restore_trash_item(..., "training", ...)`` or the Trash UI,
    after which they are permanently deleted. The server refuses in-flight
    runs (stop or cancel first) and the run backing the version's registered
    model. There is no permanent-delete option on the public API.

    ``training_id`` is required (it is the resource path). Use
    ``resolve_version_training_id`` to target a version's sole run.
    """
    if not training_id or not str(training_id).strip():
        raise ValueError("training_id is required")
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/v2/trainings/{training_id}?api_key={api_key}"
    response = http.delete(url)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json() if response.content else {"deleted": True}


def get_training_results(api_key: str, workspace_url: str, project_url: str, version: str):
    """Run-level training results bundle.

    For NAS runs returns ``{ trainingId, status, modelGroup, modelCount,
    recommendedByHardware, mining?, models: [...] }``. For non-NAS runs
    returns a minimal bundle with the produced model(s).
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/training/results?api_key={api_key}"
    response = http.get(url)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json()


# ---------------------------------------------------------------------------
# DNA v2 trainings surface (MMPV-aware). Mirrors the MCP's rf_api.py 1:1: a
# version owns many trainings, each owning one or more models (a NAS run owns
# many). trainingId rides in the query/body, never the path, because legacy ids
# contain slashes. The legacy-vs-MMPV branch lives entirely on the backend.
# ---------------------------------------------------------------------------


def list_trainings_for_version(api_key: str, workspace_url: str, project_url: str, version: str):
    """List a version's trainings (DNA ``trainings.list``).

    GET /{ws}/{proj}/{version}/v2/trainings. MMPV versions return every run;
    SMPV versions return a single entry synthesized from ``version.train``.
    Returns the raw ``trainings`` array — each entry carries
    ``{id, versionId, status, start, end, jobType, modelType, modelGroup, modelIds}``.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/v2/trainings?api_key={api_key}"
    response = http.get(url)
    if not response.ok:
        raise RoboflowError(response.text)
    data = response.json()
    return data.get("trainings", []) or []


def get_training(api_key: str, workspace_url: str, project_url: str, version: str, training_id=None):
    """A single run's results bundle (DNA ``trainings.get``).

    GET /{ws}/{proj}/{version}/v2/trainings/get[?trainingId=]. Omitting
    ``training_id`` targets the version's sole run; a version that owns several
    runs responds 409 (list them and pass a specific id). Returns
    ``{trainingId, status, modelType, modelGroup, modelCount, models: [...]}``,
    each model carrying an inference-style ``modelId`` (``<workspace>/<slug>``).
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/v2/trainings/get?api_key={api_key}"
    if training_id:
        url += f"&trainingId={quote(str(training_id), safe='')}"
    response = http.get(url)
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def get_train_recipe(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    *,
    model_type: str,
):
    """GET /{ws}/{proj}/{version}/v2/trainings/recipe — training schema for a model type.

    Returns the tunable-hyperparameter schema, the allowed online
    augmentation/preprocessing steps, and a ready-to-submit ``template``
    that can be edited and passed to ``create_training_v2`` as ``train_recipe``.
    """
    encoded_model_type = quote(model_type, safe="")
    url = (
        f"{API_URL}/{workspace_url}/{project_url}/{version}/v2/trainings/recipe"
        f"?api_key={api_key}&modelType={encoded_model_type}"
    )
    response = http.get(url)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json()


def create_training_v2(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    *,
    speed: Optional[str] = None,
    checkpoint: Optional[str] = None,
    model_type: Optional[str] = None,
    epochs: Optional[int] = None,
    train_recipe: Optional[Dict] = None,
    ensure_export: bool = False,
):
    """Create a training on a version (DNA ``trainings.create``).

    POST /{ws}/{proj}/{version}/v2/trainings. A version may own many trainings,
    so repeated/concurrent runs are allowed; the backend rejects a second run on
    a legacy (SMPV) version. Returns ``{trainingId, status, jobId}``.

    ``train_recipe`` submits a full recipe (camelCase ``trainRecipe`` body
    key) — typically the ``template`` from ``get_train_recipe`` with edited
    hyperparameters/online augmentation; the server dense-fills omitted
    defaults. Only non-None arguments are sent. With ``ensure_export``, the
    server prepares the required dataset export when it is missing. It returns
    a retryable conflict while the export is in progress.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/v2/trainings?api_key={api_key}"
    data: Dict[str, Union[str, int, Dict]] = {}
    if speed is not None:
        data["speed"] = speed
    if checkpoint is not None:
        data["checkpoint"] = checkpoint
    if model_type is not None:
        data["modelType"] = model_type
    if epochs is not None:
        data["epochs"] = epochs
    if train_recipe is not None:
        data["trainRecipe"] = train_recipe
    if ensure_export:
        data["ensureExport"] = True
    response = http.post(url, json=data, **({"timeout": 60} if ensure_export else {}))
    if not response.ok:
        if ensure_export and response.status_code == 409:
            try:
                error = response.json()
            except ValueError:
                error = None
            if (
                isinstance(error, dict)
                and error.get("code") == "TRAINING_EXPORT_PENDING"
                and error.get("retryable") is True
            ):
                raise TrainingExportPendingError(response.text, status_code=response.status_code)
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json() if response.content else {"status": "training_started"}


def cancel_training_v2(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    training_id=None,
    continue_if_no_refund: bool = False,
):
    """Cancel an in-flight run (DNA ``trainings.cancel``).

    POST /{ws}/{proj}/{version}/v2/trainings/cancel. ``training_id`` selects a
    specific run; omit it to target the version's sole run.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/v2/trainings/cancel?api_key={api_key}"
    body: Dict[str, Union[str, bool]] = {}
    if training_id:
        body["trainingId"] = training_id
    if continue_if_no_refund:
        body["continueIfNoRefund"] = True
    response = http.post(url, json=body)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json() if response.content else {"success": True}


def stop_training_v2(api_key: str, workspace_url: str, project_url: str, version: str, training_id=None):
    """Request an early stop on an in-flight run (DNA ``trainings.stop``).

    POST /{ws}/{proj}/{version}/v2/trainings/stop. ``training_id`` selects a
    specific run; omit it to target the version's sole run.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/v2/trainings/stop?api_key={api_key}"
    body: Dict[str, str] = {}
    if training_id:
        body["trainingId"] = training_id
    response = http.post(url, json=body)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json() if response.content else {"success": True}


def get_model_weights_url(api_key: str, workspace_url: str, project_url: str, model_id: str, model_format: str = "pt"):
    """Resolve a signed PyTorch weights URL for a single trained model.

    GET /{ws}/{proj}/{model_id}/ptFile, where ``model_id`` is the addressable
    segment of an inference-style id — a model slug (MMPV) or a version number
    (SMPV). Returns the signed ``weightsUrl``.
    """
    if model_format != "pt":
        raise RoboflowError(f"Unsupported weights format '{model_format}'. Only 'pt' is supported.")
    encoded = quote(str(model_id), safe="")
    url = f"{API_URL}/{workspace_url}/{project_url}/{encoded}/ptFile?api_key={api_key}"
    response = http.get(url)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json()["weightsUrl"]


def list_project_models(
    api_key: str,
    workspace_url: str,
    project_url: str,
    *,
    group: Optional[str] = None,
):
    """List models for a project; pass ``group`` to scope to one NAS run."""
    url = f"{API_URL}/{workspace_url}/{project_url}/models?api_key={api_key}"
    if group:
        url += f"&group={urllib.parse.quote(group, safe='')}"
    response = http.get(url)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json()


def get_model_by_url(api_key: str, workspace_url: str, model_url: str):
    """Fetch a single model by its URL slug."""
    encoded = urllib.parse.quote(model_url, safe="/")
    url = f"{API_URL}/models/{workspace_url}/{encoded}?api_key={api_key}"
    response = http.get(url)
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json()


def favorite_nas_model(api_key: str, workspace_url: str, model_id: str, *, starred: bool = True):
    """Star or unstar a NAS-trained model.

    ``model_id`` is the opaque public model id (e.g. ``my-project-3-nas-gpu-b``),
    the same value the public API returns as ``models[].modelId`` on
    ``GET /:workspace/:project/:version/training/results``. NAS-only on the
    server side.
    """
    encoded = urllib.parse.quote(model_id, safe="")
    url = f"{API_URL}/{workspace_url}/models/{encoded}/favorite?api_key={api_key}"
    response = http.post(url, json={"starred": bool(starred)})
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json()


def get_version(api_key: str, workspace_url: str, project_url: str, version: str, nocache: bool = False):
    """
    Fetch detailed information about a specific dataset version.

    Args:
        api_key: Roboflow API key
        workspace_url: Workspace slug/url
        project_url: Project slug/url
        version: Version identifier (number or slug)
        nocache: If True, bypass server-side cache

    Returns:
        Parsed JSON response from the API.

    Raises:
        RoboflowError: On non-200 response status codes.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}?api_key={api_key}"
    if nocache:
        url += "&nocache=true"

    response = http.get(url)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def get_version_export(
    api_key: str,
    workspace_url: str,
    project_url: str,
    version: str,
    format: str,
):
    """
    Fetch export status or finalized link for a specific version/format.

    Returns either:
      - {"ready": False, "progress": float} when the export is in progress (HTTP 202)
      - The raw JSON payload (dict) from the server when the export is ready (HTTP 200)

    Raises RoboflowError on non-200/202 statuses or invalid/missing JSON when 200/202.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}/{format}?api_key={api_key}&nocache=true"
    response = http.get(url)

    # Non-success codes other than 202 are errors
    if response.status_code not in (200, 202):
        raise RoboflowError(response.text)

    try:
        payload = response.json()
    except Exception:
        # If server returns a 200/202 without JSON, treat as error for consumers
        raise RoboflowError(str(response))

    if response.status_code == 202:
        progress = payload.get("progress")
        try:
            progress_val = float(progress) if progress is not None else 0.0
        except Exception:
            progress_val = 0.0
        return {"ready": False, "progress": progress_val}

    # 200 OK: export is ready; return payload unchanged
    return payload


def start_search_export(
    api_key: str,
    workspace_url: str,
    query: str,
    format: str,
    session: requests.Session,
    dataset: Optional[str] = None,
    annotation_group: Optional[str] = None,
    name: Optional[str] = None,
) -> str:
    """Start a search export job.

    Returns the export_id string used to poll for completion.

    Raises RoboflowError on non-202 responses.
    """
    url = f"{API_URL}/{workspace_url}/search/export?api_key={api_key}"
    body: Dict[str, str] = {"query": query, "format": format}
    if dataset is not None:
        body["dataset"] = dataset
    if annotation_group is not None:
        body["annotationGroup"] = annotation_group
    if name is not None:
        body["name"] = name

    response = session.post(url, json=body)
    if response.status_code != 202:
        raise RoboflowError(response.text)

    payload = response.json()
    return payload["link"]


def get_search_export(api_key: str, workspace_url: str, export_id: str, session: requests.Session) -> dict:
    """Poll the status of a search export job.

    Returns dict with ``ready`` (bool) and ``link`` (str, present when ready).

    Raises RoboflowError on non-200 responses.
    """
    url = f"{API_URL}/{workspace_url}/search/export/{export_id}?api_key={api_key}"
    response = session.get(url)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def workspace_search(
    api_key: str,
    workspace_url: str,
    query: str,
    page_size: int = 50,
    fields: Optional[List[str]] = None,
    continuation_token: Optional[str] = None,
    *,
    media_types: Optional[List[str]] = None,
) -> dict:
    """Search across all media in a workspace using RoboQL syntax.

    Args:
        api_key: Roboflow API key.
        workspace_url: Workspace slug/url.
        query: RoboQL search query (e.g. ``"tag:review"``, ``"project:false"``).
        page_size: Number of results per page (default 50).
        fields: Fields to include in each result.
        continuation_token: Token for fetching the next page.
        media_types: Media types to search: ``["image"]``, ``["video"]`` or
            ``["image", "video"]``. Omit to search images only (the API default).

    Returns:
        Parsed JSON response with ``results``, ``total``, and ``continuationToken``.

    Raises:
        ValueError: If ``media_types`` is not a non-empty list of ``"image"``/``"video"``.
        RoboflowError: On non-200 response status codes.
    """
    url = f"{API_URL}/{workspace_url}/search/v1?api_key={api_key}"
    payload: Dict[str, Union[str, int, List[str]]] = {
        "query": query,
        "pageSize": page_size,
    }
    if fields is not None:
        payload["fields"] = fields
    if continuation_token is not None:
        payload["continuationToken"] = continuation_token
    # Omitted media_types leaves `mediaTypes` off the body so the API default (images) applies.
    normalized_media_types = normalize_media_types(media_types)
    if normalized_media_types is not None:
        payload["mediaTypes"] = normalized_media_types

    response = http.post(url, json=payload)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def workspace_delete_images(
    api_key: str,
    workspace_url: str,
    image_ids: List[str],
) -> dict:
    """Delete orphan images from a workspace.

    Args:
        api_key: Roboflow API key.
        workspace_url: Workspace slug/url.
        image_ids: List of image IDs to delete.

    Returns:
        Parsed JSON response with deletion counts.

    Raises:
        RoboflowError: On non-200 response status codes.
    """
    url = f"{API_URL}/{workspace_url}/images?api_key={api_key}"
    response = http.delete(url, json={"images": image_ids})
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def update_image_metadata(
    api_key: str,
    workspace_url: str,
    image_id: str,
    *,
    metadata: Optional[Dict] = None,
    remove_metadata: Optional[List[str]] = None,
    add_tags: Optional[List[str]] = None,
    remove_tags: Optional[List[str]] = None,
) -> dict:
    """Update metadata and tags on a single image (synchronous).

    Args:
        api_key: Roboflow API key.
        workspace_url: Workspace slug/url.
        image_id: Image/source ID.
        metadata: Key-value pairs to set on the image.
        remove_metadata: Metadata keys to delete.
        add_tags: Tags to append.
        remove_tags: Tags to remove.

    Returns:
        Parsed JSON response (``{"success": true}``).

    Raises:
        RoboflowError: On non-200 response.
    """
    url = f"{API_URL}/{workspace_url}/images/{quote(image_id, safe='')}/metadata"
    body: Dict[str, Any] = {}
    if metadata is not None:
        body["metadata"] = metadata
    if remove_metadata is not None:
        body["removeMetadata"] = remove_metadata
    if add_tags is not None:
        body["addTags"] = add_tags
    if remove_tags is not None:
        body["removeTags"] = remove_tags

    response = http.post(url, params={"api_key": api_key}, json=body)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def batch_update_image_metadata(
    api_key: str,
    workspace_url: str,
    updates: List[Dict],
) -> dict:
    """Batch-update metadata and tags on multiple images (asynchronous).

    Args:
        api_key: Roboflow API key.
        workspace_url: Workspace slug/url.
        updates: List of update dicts, each containing ``imageId`` and optionally
            ``metadata``, ``removeMetadata``, ``addTags``, ``removeTags``.

    Returns:
        Parsed JSON with ``taskId`` and ``url`` for polling.

    Raises:
        RoboflowError: On non-202 response.
    """
    url = f"{API_URL}/{workspace_url}/images/metadata"
    response = http.post(url, params={"api_key": api_key}, json={"updates": updates})
    if response.status_code != 202:
        raise RoboflowError(response.text)
    return response.json()


# Image uploads and annotation saves keep their connections open between calls. requests does not
# document Session as thread-safe, so each thread gets its own; a child process started with fork
# gets a new one instead of sharing the parent's sockets.
_upload_sessions = threading.local()


def _upload_session() -> requests.Session:
    if getattr(_upload_sessions, "pid", None) != os.getpid():
        _upload_sessions.session = http.Session()
        _upload_sessions.pid = os.getpid()
    return _upload_sessions.session


def upload_image(
    api_key,
    project_url,
    image_path: str,
    hosted_image: bool = False,
    split: str = "train",
    batch_name: str = DEFAULT_BATCH_NAME,
    tag_names: Optional[List[str]] = None,
    sequence_number: Optional[int] = None,
    sequence_size: Optional[int] = None,
    metadata: Optional[Dict] = None,
    **kwargs,
):
    """
    Upload an image to a specific project.

    Args:
        image_path (str): path to image you'd like to upload
        hosted_image (bool): whether the image is hosted on Roboflow
        split (str): the dataset split the image to
        metadata (dict, optional): custom key-value metadata to attach to the image.
            Example: {"camera_id": "cam001", "location": "warehouse"}
    """

    coalesced_batch_name = batch_name or DEFAULT_BATCH_NAME
    if tag_names is None:
        tag_names = []

    # If image is not a hosted image
    if not hosted_image:
        image_name = os.path.basename(image_path)
        with open(image_path, "rb") as fh:
            image_bytes = fh.read()
        content_type = mimetypes.guess_type(image_path)[0] or "application/octet-stream"

        upload_url = _local_upload_url(
            api_key, project_url, coalesced_batch_name, tag_names, sequence_number, sequence_size, kwargs
        )
        fields = {
            "name": image_name,
            "split": split,
            "file": (image_name, image_bytes, content_type),
        }
        if metadata is not None:
            fields["metadata"] = json.dumps(metadata)
        m = MultipartEncoder(fields=fields)

        try:
            response = _upload_session().post(
                upload_url, data=m, headers={"Content-Type": m.content_type}, timeout=(300, 300)
            )
        except RequestException as e:
            raise ImageUploadError(str(e)) from e

    else:
        # Hosted image upload url
        hosted_kwargs = dict(kwargs)
        if metadata is not None:
            hosted_kwargs["metadata"] = json.dumps(metadata)
        upload_url = _hosted_upload_url(
            api_key, project_url, image_path, split, coalesced_batch_name, tag_names, hosted_kwargs
        )

        try:
            # Get response
            response = _upload_session().post(upload_url, timeout=(300, 300))
        except RequestException as e:
            raise ImageUploadError(str(e)) from e

    responsejson = None
    try:
        responsejson = response.json()
    except Exception:
        pass

    if response.status_code != 200:
        if responsejson and isinstance(responsejson, dict):
            err_msg = responsejson

            if err_msg.get("error"):
                err_msg = err_msg["error"]

            if err_msg.get("message"):
                err_msg = err_msg["message"]

            raise ImageUploadError(err_msg, status_code=response.status_code)
        else:
            raise ImageUploadError(str(response), status_code=response.status_code)

    if not responsejson:  # fail fast
        raise ImageUploadError(str(response), status_code=response.status_code)

    if not (responsejson.get("success") or responsejson.get("duplicate")):
        message = responsejson.get("message") or str(responsejson)
        raise ImageUploadError(message)

    return responsejson


def save_annotation(
    api_key: str,
    project_url: str,
    annotation_name: str,
    annotation_string: str,
    image_id: str,
    job_name: str = DEFAULT_JOB_NAME,
    is_prediction: bool = False,
    annotation_labelmap=None,
    overwrite: bool = False,
    add_to_dataset: Optional[bool] = None,
):
    """
    Upload an annotation to a specific project.

    Args:
        annotation_path (str): path to annotation you'd like to upload
        image_id (str): image id you'd like to upload that has annotations for it.
        add_to_dataset (bool | None): whether the annotated image joins the project's Dataset,
            and so the next dataset version. `None` (the default) leaves the choice to the API,
            which adds the image. Pass `False` to store the annotation without changing Dataset
            membership — for example while the image is still waiting to be labeled or reviewed
            in a batch. Prediction uploads never add the image to the Dataset.
    """

    upload_url = _save_annotation_url(
        api_key,
        project_url,
        annotation_name,
        image_id,
        job_name,
        is_prediction,
        overwrite,
        add_to_dataset,
    )

    try:
        response = _upload_session().post(
            upload_url,
            data=json.dumps({"annotationFile": annotation_string, "labelmap": annotation_labelmap}),
            headers={"Content-Type": "application/json"},
            timeout=(60, 60),
        )
    except RequestException as e:
        raise AnnotationSaveError(str(e)) from e

    # Handle response
    responsejson = None
    try:
        responsejson = response.json()
    except Exception:
        pass

    if not responsejson:
        raise _save_annotation_error(response)
    if response.status_code not in (200, 409):
        raise _save_annotation_error(response)
    if response.status_code == 409:
        err_obj = responsejson.get("error", {})
        err_message = err_obj.get("message", "") if isinstance(err_obj, dict) else str(err_obj)
        if "already annotated" in err_message:
            return {"warn": "already annotated"}
        else:
            raise _save_annotation_error(response)
    if responsejson.get("error"):
        raise _save_annotation_error(response)
    if not responsejson.get("success"):
        raise _save_annotation_error(response)

    return responsejson


def annotate_video_segments(
    api_key: str,
    workspace_url: str,
    project_url: str,
    video_id: str,
    document: Dict[str, Any],
    *,
    overwrite: bool = False,
    split: Optional[str] = None,
    add_to_dataset: Optional[bool] = None,
) -> Dict[str, Any]:
    """Send a roboflow-video-coco document to the public Source annotation route."""
    params = {"api_key": api_key, "name": "annotations.json"}
    if overwrite:
        params["overwrite"] = "true"
    if split is not None:
        params["split"] = split
    if add_to_dataset is not None:
        params["addToDataset"] = "true" if add_to_dataset else "false"

    url = f"{API_URL}/{quote(workspace_url, safe='')}/{quote(project_url, safe='')}/annotate/{quote(video_id, safe='')}"
    try:
        response = http.post(
            url,
            params=params,
            json={"annotationFile": json.dumps(document)},
            timeout=(60, 60),
        )
    except RequestException as e:
        raise AnnotationSaveError(str(e)) from e

    try:
        result = response.json()
    except ValueError:
        raise _save_annotation_error(response) from None
    if not isinstance(result, dict):
        raise AnnotationSaveError(response.text, status_code=response.status_code)
    if response.status_code != 200 or result.get("success") is not True:
        raise _save_annotation_error(response)
    return result


def _save_annotation_url(
    api_key, project_url, name, image_id, job_name, is_prediction, overwrite=False, add_to_dataset=None
):
    url = f"{API_URL}/dataset/{project_url}/annotate/{image_id}?api_key={api_key}&name={name}"
    if job_name:
        url += f"&jobName={job_name}"
    if is_prediction:
        url += "&prediction=true"
    if overwrite:
        url += "&overwrite=true"
    # Omitted means "whatever the API does by default", which today is to add the image.
    if add_to_dataset is not None:
        url += f"&addToDataset={'true' if add_to_dataset else 'false'}"
    return url


def _upload_url(api_key, project_url, **kwargs):
    url = f"{API_URL}/dataset/{project_url}/upload?api_key={api_key}"

    if kwargs:
        querystring = urllib.parse.urlencode(kwargs, doseq=True)
        url += f"&{querystring}"

    return url


def _hosted_upload_url(api_key, project_url, image_path, split, batch_name, tag_names, kwargs=None):
    extra = kwargs or {}
    return _upload_url(
        api_key,
        project_url,
        name=os.path.basename(image_path),
        split=split,
        image=image_path,
        batch=batch_name,
        tag=tag_names,
        **extra,
    )


def _local_upload_url(api_key, project_url, batch_name, tag_names, sequence_number, sequence_size, kwargs):
    query_params = dict(batch=batch_name, tag=tag_names, **kwargs)

    if sequence_number is not None and sequence_size is not None:
        query_params.update(sequence_number=sequence_number, sequence_size=sequence_size)

    return _upload_url(api_key, project_url, **query_params)


def _save_annotation_error(response):
    responsejson = None
    try:
        responsejson = response.json()
    except Exception:
        pass

    if not responsejson:
        return AnnotationSaveError(response, status_code=response.status_code)

    if responsejson.get("error"):
        err_msg = responsejson["error"]
        if isinstance(err_msg, dict):
            err_msg = err_msg.get("message", str(err_msg))
        return AnnotationSaveError(str(err_msg), status_code=response.status_code)

    return AnnotationSaveError(str(responsejson), status_code=response.status_code)


# ---------------------------------------------------------------------------
# Native video upload endpoints
# ---------------------------------------------------------------------------

VIDEO_UPLOAD_PREPARE_TIMEOUT = (5, 30)
VIDEO_UPLOAD_STATUS_TIMEOUT = 30


def prepare_video_upload(api_key, workspace_url, project_url, body) -> dict:
    """Prepare a native video Source upload and obtain its signed PUT URL."""
    try:
        response = http.post(
            f"{API_URL}/{workspace_url}/upload/video",
            params={"api_key": api_key},
            json={"project": project_url, **body},
            timeout=VIDEO_UPLOAD_PREPARE_TIMEOUT,
        )
    except RequestException as error:
        raise RoboflowError(f"Video upload preparation request failed: {type(error).__name__}") from None
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def put_video_upload(signed_url, video_path, required_headers, content_type) -> None:
    """Stream original video bytes to the API-issued signed URL."""
    with open(video_path, "rb") as video:
        response = http.put(
            signed_url,
            data=video,
            headers={"Content-Type": content_type, **required_headers},
            timeout=(30, 3600),
        )
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)


def get_video_upload_status(api_key, workspace_url, video_id, *, timeout=None) -> dict:
    """Read processing state and the canonical Source ID after ingestion."""
    if timeout is None:
        timeout = VIDEO_UPLOAD_STATUS_TIMEOUT
    if timeout <= 0:
        raise ValueError("Video upload status timeout must be positive")
    try:
        response = http.get(
            f"{API_URL}/{workspace_url}/upload/video/{video_id}",
            params={"api_key": api_key},
            timeout=timeout,
        )
    except RequestException as error:
        raise RoboflowError(f"Video upload status request failed for {video_id}: {type(error).__name__}") from None
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


# ---------------------------------------------------------------------------
# Zip upload endpoints
# ---------------------------------------------------------------------------


def init_zip_upload(
    api_key, workspace_url, project_url, split=None, tags=None, batch_name=None, annotation_overwrite=False
) -> dict:
    """POST /{ws}/{proj}/upload/zip — initialize a zip upload and get a signed URL."""
    url = f"{API_URL}/{workspace_url}/{project_url}/upload/zip"
    body: Dict[str, Union[str, List[str], bool]] = {"annotationOverwrite": annotation_overwrite}
    if split is not None:
        body["split"] = split
    if tags is not None:
        body["tags"] = tags
    if batch_name is not None:
        body["batchName"] = batch_name
    response = http.post(url, params={"api_key": api_key}, json=body)
    if response.status_code not in (200, 201):
        raise RoboflowError(response.text)
    return response.json()


def upload_zip_to_signed_url(signed_url, zip_path, required_headers=None) -> None:
    """PUT the zip file to the signed URL returned by init_zip_upload.

    ``required_headers`` is the ``requiredHeaders`` map init_zip_upload returns
    beside the URL. A signed URL may only validate with them: an Azure Blob SAS
    needs ``x-ms-blob-type`` and, when it is create-only, ``If-None-Match``.
    """
    with open(zip_path, "rb") as fh:
        response = http.put(
            signed_url,
            data=fh,
            headers={"Content-Type": "application/zip", **(required_headers or {})},
            timeout=(60, 3600),
        )
    if not response.ok:
        raise RoboflowError(f"Zip upload to signed URL failed ({response.status_code}): {response.text}")


def get_zip_upload_status(api_key, workspace_url, task_id) -> dict:
    """GET /{ws}/upload/zip/{task_id} — poll status of an async zip upload."""
    url = f"{API_URL}/{workspace_url}/upload/zip/{task_id}"
    response = http.get(url, params={"api_key": api_key})
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


# ---------------------------------------------------------------------------
# Annotation batch & job endpoints
# ---------------------------------------------------------------------------


def list_batches(api_key, workspace_url, project_url):
    """GET /{ws}/{proj}/batches — list established upload batches."""
    response = http.get(f"{API_URL}/{workspace_url}/{project_url}/batches", params={"api_key": api_key})
    return _annotation_administration_response(response)


def get_batch(api_key, workspace_url, project_url, batch_id):
    """GET /{ws}/{proj}/batches/{batch_id} — get an established upload batch."""
    response = http.get(f"{API_URL}/{workspace_url}/{project_url}/batches/{batch_id}", params={"api_key": api_key})
    return _annotation_administration_response(response)


def list_annotation_batches(api_key, workspace_url, project_url, *, limit=50, after=None, show_empty=False):
    """List annotation-board batches with cursor pagination."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-batches",
        params=_annotation_pagination_params(api_key, limit=limit, after=after, show_empty=show_empty),
    )
    return _annotation_administration_response(response)


def get_annotation_batch(api_key, workspace_url, project_url, batch_id):
    """Get one annotation-board batch."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-batches/{batch_id}",
        params={"api_key": api_key},
    )
    return _annotation_administration_response(response)


def list_annotation_batch_images(api_key, workspace_url, project_url, batch_id, *, limit=50, after=None):
    """List image IDs in an annotation batch with cursor pagination."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-batches/{batch_id}/images",
        params=_annotation_pagination_params(api_key, limit=limit, after=after),
    )
    return _annotation_administration_response(response)


def create_annotation_batch(api_key, workspace_url, project_url, *, source_batch_id, image_ids, name=None):
    """Move selected images from one batch into a new annotation batch."""
    payload = {"sourceBatchId": source_batch_id, "imageIds": image_ids}
    if name:
        payload["name"] = name
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-batches",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def merge_annotation_batches(api_key, workspace_url, project_url, *, source_batch_ids, target_batch_id):
    """Move source-batch images into a target batch and remove the emptied sources."""
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-batches/merge",
        params={"api_key": api_key},
        json={"sourceBatchIds": source_batch_ids, "targetBatchId": target_batch_id},
    )
    return _annotation_administration_response(response)


# Per-call cap on images moved into a batch, for imageIds and for the images a tag resolves to.
MAX_MOVE_TO_BATCH_IMAGES = 1000


def move_images_to_batch(
    api_key, workspace_url, project_url, *, batch_name=None, batch_id=None, image_ids=None, tag=None
):
    """POST /{ws}/{proj}/annotation-batches/move — move images, by IDs or tag, into a batch named or identified."""
    payload: Dict[str, Any] = {}
    if image_ids is not None:
        payload["imageIds"] = image_ids
    if tag is not None:
        payload["tag"] = tag
    if batch_name is not None:
        payload["batchName"] = batch_name
    if batch_id is not None:
        payload["batchId"] = batch_id
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-batches/move",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def delete_annotation_batch(api_key, workspace_url, project_url, batch_id, *, permanent=False):
    """Delete a batch, retaining its images as unassigned unless permanent is true."""
    response = http.delete(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-batches/{batch_id}",
        params={"api_key": api_key, "permanent": str(permanent).lower()},
    )
    return _annotation_administration_response(response)


def list_annotation_jobs(api_key, workspace_url, project_url):
    """List all annotation jobs through the established jobs endpoint."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/jobs",
        params={"api_key": api_key},
    )
    return _annotation_administration_response(response)


def list_annotation_jobs_admin(api_key, workspace_url, project_url, *, limit=50, after=None, show_empty=False):
    """List annotation jobs through the administration endpoint with cursor pagination."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs",
        params=_annotation_pagination_params(api_key, limit=limit, after=after, show_empty=show_empty),
    )
    return _annotation_administration_response(response)


def get_annotation_job(api_key, workspace_url, project_url, job_id):
    """Get one annotation job through the established jobs endpoint."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/jobs/{job_id}",
        params={"api_key": api_key},
    )
    return _annotation_administration_response(response)


def get_annotation_job_admin(api_key, workspace_url, project_url, job_id):
    """Get one annotation job through the administration endpoint."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}",
        params={"api_key": api_key},
    )
    return _annotation_administration_response(response)


def list_annotation_job_images(api_key, workspace_url, project_url, job_id, *, limit=50, after=None):
    """List image IDs assigned to a job with cursor pagination."""
    response = http.get(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/images",
        params=_annotation_pagination_params(api_key, limit=limit, after=after),
    )
    return _annotation_administration_response(response)


def create_annotation_job(api_key, workspace_url, project_url, *, name, batch_id=None, assignees=None):
    """Create an annotation job with the established low-level adapter contract."""
    payload = {"name": name}
    if batch_id:
        payload["batchId"] = batch_id
    if assignees:
        payload["assignees"] = assignees
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/jobs",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def create_annotation_job_from_batch(
    api_key,
    workspace_url,
    project_url,
    *,
    batch_id,
    labeler_email,
    reviewer_email,
    name=None,
    num_images=None,
    instructions=None,
):
    """Create a fully assigned job through the established jobs endpoint."""
    payload = {
        "name": name,
        "batch": batch_id,
        "num_images": num_images,
        "labelerEmail": labeler_email,
        "reviewerEmail": reviewer_email,
    }
    if instructions is not None:
        payload["instructionText"] = instructions
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/jobs",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def create_annotation_job_admin(
    api_key,
    workspace_url,
    project_url,
    *,
    batch_id,
    labeler_email,
    reviewer_email,
    name=None,
    num_images=None,
    instructions=None,
):
    """Create a job through the administration endpoint."""
    payload = {
        "batchId": batch_id,
        "labelerEmail": labeler_email,
        "reviewerEmail": reviewer_email,
    }
    payload.update(
        {
            key: value
            for key, value in {"name": name, "numImages": num_images, "instructions": instructions}.items()
            if value is not None
        }
    )
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def reassign_annotation_job_images(
    api_key,
    workspace_url,
    project_url,
    *,
    image_ids,
    labeler_email,
    reviewer_email=None,
    instructions=None,
    name=None,
):
    """Create a job by removing selected images from their prior assignment."""
    payload = {"imageIds": image_ids, "labelerEmail": labeler_email}
    payload.update(
        {
            key: value
            for key, value in {
                "reviewerEmail": reviewer_email,
                "instructions": instructions,
                "name": name,
            }.items()
            if value is not None
        }
    )
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/reassign-images",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def add_images_to_annotation_job(api_key, workspace_url, project_url, job_id, *, image_ids):
    """Move selected images into an existing annotation job."""
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/images",
        params={"api_key": api_key},
        json={"imageIds": image_ids},
    )
    return _annotation_administration_response(response)


def update_annotation_job(
    api_key,
    workspace_url,
    project_url,
    job_id,
    *,
    labeler_email=None,
    reviewer_email=None,
    instructions=None,
):
    """Update exactly one of a job's labeler, reviewer, or instructions."""
    payload = {
        key: value
        for key, value in {
            "labelerEmail": labeler_email,
            "reviewerEmail": reviewer_email,
            "instructions": instructions,
        }.items()
        if value is not None
    }
    if len(payload) != 1:
        raise ValueError("Provide exactly one of labeler_email, reviewer_email, or instructions")
    response = http.patch(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def submit_annotation_job_for_review(api_key, workspace_url, project_url, job_id):
    """Advance a labeling job into review."""
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/submit-review",
        params={"api_key": api_key},
        json={},
    )
    return _annotation_administration_response(response)


def return_annotation_job_for_edits(api_key, workspace_url, project_url, job_id, *, new_labeler_email=None):
    """Move a review job back to labeling, optionally with a new labeler."""
    payload = {"newLabelerEmail": new_labeler_email} if new_labeler_email else {}
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/return-edits",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def review_annotation_job_image(api_key, workspace_url, project_url, job_id, image_id, *, status):
    """Set the review status for one image in a job."""
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/images/{image_id}/status",
        params={"api_key": api_key},
        json={"status": status},
    )
    return _annotation_administration_response(response)


def review_annotation_job_images(api_key, workspace_url, project_url, job_id, *, status, current_status):
    """Set a status for every job image matching the supplied current status."""
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/images/status",
        params={"api_key": api_key},
        json={"status": status, "currentStatus": current_status},
    )
    return _annotation_administration_response(response)


def accept_annotation_job_images(
    api_key,
    workspace_url,
    project_url,
    job_id,
    *,
    split_method,
    statuses_to_include,
    train_count,
    valid_count,
    test_count,
    image_ids=None,
):
    """Accept selected job images into Dataset and assign their splits."""
    payload = {
        "splitMethod": split_method,
        "statusesToInclude": statuses_to_include,
        "trainCount": train_count,
        "validCount": valid_count,
        "testCount": test_count,
    }
    if image_ids is not None:
        payload["imageIds"] = image_ids
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/accept",
        params={"api_key": api_key},
        json=payload,
    )
    return _annotation_administration_response(response)


def move_annotation_job_to_unassigned(api_key, workspace_url, project_url, job_id):
    """Remove a job while retaining its images in an unassigned batch."""
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/move-to-unassigned",
        params={"api_key": api_key},
        json={},
    )
    return _annotation_administration_response(response)


def delete_annotation_job_annotations(api_key, workspace_url, project_url, job_id):
    """Delete project annotations from all images assigned to a job."""
    response = http.delete(
        f"{API_URL}/{workspace_url}/{project_url}/annotation-jobs/{job_id}/annotations",
        params={"api_key": api_key},
    )
    return _annotation_administration_response(response)


def _annotation_pagination_params(api_key, *, limit, after=None, show_empty=None):
    params = {"api_key": api_key, "limit": limit}
    if after:
        params["after"] = after
    if show_empty is not None:
        params["showEmpty"] = str(show_empty).lower()
    return params


def _annotation_administration_response(response):
    return _json_response_or_raise(response)


def _json_response_or_raise(response):
    """Return the JSON body of a 2xx response; raise ``RoboflowError`` with the HTTP status otherwise."""
    if not 200 <= response.status_code < 300:
        message = response.text
        try:
            error = response.json().get("error")
            if isinstance(error, dict):
                message = error.get("message", str(error))
            elif error:
                message = str(error)
        except (AttributeError, ValueError):
            pass
        raise RoboflowError(message, status_code=response.status_code)
    return response.json()


# ---------------------------------------------------------------------------
# Hosted auto-label endpoints
# ---------------------------------------------------------------------------


def _autolabel_response(response):
    return _json_response_or_raise(response)


def list_autolabel_models(api_key, workspace_url):
    """Fetch the foundation-model catalog for hosted auto-labeling.

    Calls ``GET /:workspace/autolabel/models``. Returns ``{models: [...]}``
    where each entry carries ``id``, ``name``, ``labelType``, ``guidance``,
    ``projectTypes``, ``ontologyFormat``, ``creditsPerImage``, ``isDefault``
    and per-workspace ``available`` (with an ``unavailableReason`` when the
    plan blocks a model); ``Workspace.autolabel_models`` lists every field.
    """
    response = http.get(
        f"{API_URL}/{workspace_url}/autolabel/models",
        params={"api_key": api_key},
    )
    return _autolabel_response(response)


def preview_autolabel(
    api_key,
    workspace_url,
    project_url,
    *,
    model_type,
    image,
    ontology=None,
    confidence_threshold=None,
):
    """Preview one image with a foundation model before starting a job.

    Calls ``POST /:workspace/:project/autolabel/preview``. Free: no job is
    created and no credits are spent. ``image`` is
    ``{"type": "url" | "base64", "value": ...}`` and ``ontology`` is keyed by
    prompt: ``{"kitten": "cat"}`` labels prompt matches as class ``cat``.
    Returns
    ``{model, predictions, summary, blockErrors?}``.
    """
    payload = {"modelType": model_type, "image": image}
    if ontology is not None:
        payload["ontology"] = ontology
    if confidence_threshold is not None:
        payload["confidenceThreshold"] = confidence_threshold
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/autolabel/preview",
        params={"api_key": api_key},
        json=payload,
    )
    return _autolabel_response(response)


def start_autolabel_job(
    api_key,
    workspace_url,
    project_url,
    *,
    batch_id,
    model_type,
    ontology=None,
    num_images_to_label=None,
    default_confidence=None,
    confidence_thresholds=None,
    run_nms=None,
    reviewer_email=None,
    model_options=None,
    existing_annotations=None,
    keypoint_confidence_threshold=None,
    size_filter=None,
):
    """Start a hosted auto-label job over a batch.

    Calls ``POST /:workspace/:project/autolabel``. ``model_type`` is sent
    as-is: a catalog id from ``list_autolabel_models`` (for example
    ``gpt-6-2-sol-boxes`` or ``sam3-rle``) or ``custom_roboflow`` with the
    Roboflow model id in ``model_options["modelId"]``, or ``video-segment``
    to label a batch of videos in an action-recognition project (see
    ``Project.autolabel``). ``ontology`` is keyed by prompt:
    ``{"kitten": "cat"}`` labels prompt matches as class ``cat``.
    The backend fans
    ``default_confidence`` out across the ontology when
    ``confidence_thresholds`` is omitted and defaults ``num_images_to_label``
    to the whole batch. ``existing_annotations`` is ``"replace"`` (the server
    default), ``"preserve"`` or ``"merge"``; see ``Project.autolabel``.
    ``keypoint_confidence_threshold`` (0-1, keypoint-detection projects
    labeled with a trained keypoint model) is the lowest confidence a
    predicted keypoint needs to be saved as visible; the server default is
    0.6. ``size_filter`` is sent as ``sizeFilter``: any of ``minWidth``,
    ``maxWidth``, ``minHeight`` and ``maxHeight`` in image pixels, e.g.
    ``{"minWidth": 20, "maxWidth": 400}``. Returns
    ``{jobId, annotationJobId, message}``.

    Raises:
        ValueError: ``existing_annotations`` is not one of those modes.
    """
    payload = {"batchId": batch_id, "modelType": model_type}
    optional = {
        "ontology": ontology,
        "numImagesToLabel": num_images_to_label,
        "defaultConfidence": default_confidence,
        "confidenceThresholds": confidence_thresholds,
        "runNMS": run_nms,
        "reviewerEmail": reviewer_email,
        "modelOptions": model_options,
        "keypointConfidenceThreshold": keypoint_confidence_threshold,
        "sizeFilter": size_filter,
    }
    payload.update({key: value for key, value in optional.items() if value is not None})
    payload.update(existing_annotations_flags(existing_annotations))
    response = http.post(
        f"{API_URL}/{workspace_url}/{project_url}/autolabel",
        params={"api_key": api_key},
        json=payload,
    )
    return _autolabel_response(response)


def get_autolabel_job(api_key, workspace_url, job_id):
    """Fetch per-subjob status and progress for a hosted auto-label job.

    Calls ``GET /:workspace/autolabel/jobs/:jobId``. Video jobs add
    progress fields; ``Workspace.autolabel_job`` lists them.
    """
    response = http.get(
        f"{API_URL}/{workspace_url}/autolabel/jobs/{job_id}",
        params={"api_key": api_key},
    )
    return _autolabel_response(response)


# ---------------------------------------------------------------------------
# Phase 2: Folder (project group) endpoints
# ---------------------------------------------------------------------------


def list_folders(api_key, workspace_url):
    """GET /{ws}/groups — list project folders."""
    response = http.get(f"{API_URL}/{workspace_url}/groups", params={"api_key": api_key})
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def get_folder(api_key, workspace_url, group_id):
    """GET /{ws}/groups?groupId={id} — get folder details."""
    response = http.get(
        f"{API_URL}/{workspace_url}/groups",
        params={"api_key": api_key, "groupId": group_id},
    )
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def create_folder(api_key, workspace_url, name, *, parent_id=None, project_ids=None):
    """POST /{ws}/groups — create a project folder."""
    payload: Dict[str, Union[str, List[str], None]] = {"name": name}
    if parent_id:
        payload["parent_id"] = parent_id
    if project_ids:
        payload["projects"] = project_ids
    response = http.post(
        f"{API_URL}/{workspace_url}/groups",
        params={"api_key": api_key},
        json=payload,
    )
    if response.status_code not in (200, 201):
        raise RoboflowError(response.text)
    return response.json()


def update_folder(api_key, workspace_url, group_id, *, name=None):
    """POST /{ws}/groups/{id} — update a project folder."""
    payload: Dict[str, Optional[str]] = {}
    if name:
        payload["name"] = name
    response = http.post(
        f"{API_URL}/{workspace_url}/groups/{group_id}",
        params={"api_key": api_key},
        json=payload,
    )
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def delete_folder(api_key, workspace_url, group_id):
    """DELETE /{ws}/groups/{id} — delete a project folder."""
    response = http.delete(
        f"{API_URL}/{workspace_url}/groups/{group_id}",
        params={"api_key": api_key},
    )
    if response.status_code not in (200, 204):
        raise RoboflowError(response.text)
    if response.status_code == 204 or not response.text.strip():
        return {}
    return response.json()


def add_projects_to_folder(api_key, workspace_url, group_id, project_ids):
    """PATCH /{ws}/groups/{id}/projects — add projects to a folder."""
    response = http.patch(
        f"{API_URL}/{workspace_url}/groups/{group_id}/projects",
        params={"api_key": api_key},
        json={"projects": project_ids},
    )
    if response.status_code not in (200, 204):
        raise RoboflowError(response.text)


def remove_projects_from_folder(api_key, workspace_url, group_id, project_ids):
    """DELETE /{ws}/groups/{id}/projects — remove projects from a folder."""
    response = http.delete(
        f"{API_URL}/{workspace_url}/groups/{group_id}/projects",
        params={"api_key": api_key},
        json={"projects": project_ids},
    )
    if response.status_code not in (200, 204):
        raise RoboflowError(response.text)


# ---------------------------------------------------------------------------
# Phase 2: Workflow endpoints
# ---------------------------------------------------------------------------


_WORKFLOW_SPEC_KEYS = frozenset({"version", "inputs", "steps", "outputs"})


def _normalize_workflow_config(config):
    """Return a JSON string suitable for the backend's ``config`` field.

    The backend stores the ``config`` value verbatim, and the Roboflow inference
    server expects to parse it to ``{"specification": {...}}`` (see
    ``inference.core.roboflow_api.get_workflow_specification``). User-facing
    Workflows JSON — as published in docs.roboflow.com/workflows,
    ``inference/development/workflows_examples/*``, and the web UI's "View JSON"
    export — is the flat shape ``{"version", "inputs", "steps", "outputs"}``.
    The web app silently wraps it in ``{"specification": ...}`` before POSTing;
    this helper does the same for SDK/CLI callers so that users don't need to
    know the backend's storage convention.

    Behavior:
    - ``None`` -> ``"{}"`` (preserves legacy "empty workflow" default).
    - Anything already wrapped (``{"specification": ...}``) is passed through.
    - Dicts or JSON strings that look like a bare workflow spec — i.e., contain
      any of ``version``/``inputs``/``steps``/``outputs`` at the top level —
      get wrapped.
    - A leading UTF-8 BOM on string input is stripped before parsing AND on
      the returned value, so files saved from Windows editors don't ship a
      BOM to the backend (the inference server's ``json.loads`` rejects it).
    - When a wrap happens, the result is serialized with compact separators
      (``","``, ``":"``) to match the shape the web app writes, so audit /
      diff tools don't see SDK-written and UI-written rows as different.
    - Any other input is preserved as-is (stringified if needed) so callers who
      intentionally send custom payloads aren't second-guessed.
    """
    if config is None:
        return "{}"
    if isinstance(config, str):
        stripped = config.lstrip("\ufeff")
        try:
            parsed = json.loads(stripped)
        except (ValueError, TypeError):
            return stripped
        if isinstance(parsed, dict) and "specification" not in parsed and _WORKFLOW_SPEC_KEYS & parsed.keys():
            return json.dumps({"specification": parsed}, separators=(",", ":"))
        return stripped  # preserve user-supplied string when no wrap needed (BOM stripped)
    if isinstance(config, dict) and "specification" not in config and _WORKFLOW_SPEC_KEYS & config.keys():
        return json.dumps({"specification": config}, separators=(",", ":"))
    return json.dumps(config)


def list_workflows(api_key, workspace_url):
    """GET /{ws}/workflows — list workflows."""
    response = http.get(f"{API_URL}/{workspace_url}/workflows", params={"api_key": api_key})
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def get_workflow(api_key, workspace_url, workflow_url):
    """GET /{ws}/workflows/{url} — get workflow details."""
    response = http.get(
        f"{API_URL}/{workspace_url}/workflows/{workflow_url}",
        params={"api_key": api_key},
    )
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def create_workflow(api_key, workspace_url, *, name, url=None, config=None, template=None):
    """POST /{ws}/createWorkflow — create a workflow.

    The API validates ``name``, ``url``, ``template``, and ``config`` as
    query-string parameters (all required strings).

    Args:
        name: Display name for the workflow.
        url: URL slug. Auto-generated from *name* when ``None``.
        config: JSON string of the workflow config. Defaults to ``"{}"``.
        template: JSON string of the workflow template. Defaults to ``"{}"``.
    """
    if url is None:
        import re

        url = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if template is None:
        template = "{}"
    # config must be the backend's stored shape (`{"specification": ...}`);
    # auto-wrap bare workflow definitions so docs-shaped JSON works unchanged.
    config = _normalize_workflow_config(config)
    if not isinstance(template, str):
        template = json.dumps(template)
    params: Dict[str, str] = {
        "api_key": api_key,
        "name": name,
        "url": url,
        "template": template,
        "config": config,
    }
    response = http.post(
        f"{API_URL}/{workspace_url}/createWorkflow",
        params=params,
    )
    if response.status_code not in (200, 201):
        raise RoboflowError(response.text)
    return response.json()


def update_workflow(api_key, workspace_url, *, workflow_id, workflow_name, workflow_url, config):
    """POST /{ws}/updateWorkflow — update a workflow definition.

    The API validates ``id``, ``name``, ``url``, and ``config`` in the
    request body (all required strings).

    Args:
        workflow_id: The workflow's internal ID.
        workflow_name: The workflow's display name.
        workflow_url: The workflow's URL slug.
        config: JSON string (or dict) of the workflow config. Bare workflow
            definitions (``{"version", "inputs", "steps", "outputs"}``) are
            auto-wrapped in ``{"specification": ...}`` to match the backend's
            stored shape; see ``_normalize_workflow_config``.
    """
    config = _normalize_workflow_config(config)
    payload: Dict[str, str] = {
        "id": workflow_id,
        "name": workflow_name,
        "url": workflow_url,
        "config": config,
    }
    response = http.post(
        f"{API_URL}/{workspace_url}/updateWorkflow",
        params={"api_key": api_key},
        json=payload,
    )
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def list_workflow_versions(api_key, workspace_url, workflow_url):
    """GET /{ws}/workflows/{url}/versions — list workflow versions."""
    response = http.get(
        f"{API_URL}/{workspace_url}/workflows/{workflow_url}/versions",
        params={"api_key": api_key},
    )
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def fork_project(
    api_key,
    dest_workspace,
    *,
    url=None,
    source_project_slug=None,
):
    """POST /{ws}/projects/fork — enqueue an async fork of a public Universe project.

    Pass ``url`` (a Universe URL) or an explicit ``source_project_slug``. The
    API owns parsing/validation. Returns the server's response, e.g.
    ``{"taskId": "...", "url": "<polling url>"}``.
    """
    payload: Dict[str, str] = {}
    if url:
        payload["url"] = url
    if source_project_slug:
        payload["source_project"] = source_project_slug
    response = http.post(
        f"{API_URL}/{dest_workspace}/projects/fork",
        params={"api_key": api_key},
        json=payload,
    )
    if not response.ok:
        raise RoboflowError(response.text)
    return response.json()


def get_async_task(api_key, workspace_url, task_id):
    """GET /{ws}/asynctasks/{id} — fetch the current status of an async task.

    Returns the server's status payload, e.g.
    ``{"taskId": "...", "status": "running", "progress": {...}}`` or
    ``{"taskId": "...", "status": "completed", "result": {...}}`` once
    terminal. Raises ``RoboflowError`` for any non-2xx response (including
    404 for unknown ids or cross-workspace probes).
    """
    # ``task_id`` comes from arbitrary external input; encode so a stray
    # ``/``, ``?`` or ``#`` cannot mutate the request path (and still send
    # the api_key with it).
    encoded_task_id = quote(task_id, safe="")
    response = http.get(
        f"{API_URL}/{workspace_url}/asynctasks/{encoded_task_id}",
        params={"api_key": api_key},
    )
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def get_async_task_at(api_key, polling_url):
    """GET an async-task polling URL returned verbatim by the server.

    Enqueue endpoints (e.g. ``/{ws}/projects/fork``) return a fully-qualified
    ``url`` alongside ``taskId``. The host may differ from ``API_URL`` (e.g.
    local dev against ``localapi.roboflow.one``), so hit it directly and
    only attach the api_key. Falls back to ``get_async_task`` callers when
    no server-supplied URL is available.
    """
    response = http.get(polling_url, params={"api_key": api_key})
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def fork_workflow(api_key, workspace_url, *, source_workspace, source_workflow, name=None, url=None):
    """POST /{ws}/forkWorkflow — fork a workflow into this workspace.

    Args:
        workspace_url: Target workspace that will own the fork.
        source_workspace: URL slug of the workspace that owns the source.
        source_workflow: URL slug of the source workflow.
        name: Optional display name for the fork.
        url: Optional URL slug for the fork.
    """
    payload: Dict[str, str] = {
        "source_workspace": source_workspace,
        "source_workflow": source_workflow,
    }
    if name:
        payload["name"] = name
    if url:
        payload["url"] = url
    response = http.post(
        f"{API_URL}/{workspace_url}/forkWorkflow",
        params={"api_key": api_key},
        json=payload,
    )
    if response.status_code not in (200, 201):
        raise RoboflowError(response.text)
    return response.json()


# ---------------------------------------------------------------------------
# Phase 2: Workspace statistics endpoints
# ---------------------------------------------------------------------------


def get_billing_usage(api_key, workspace_url):
    """POST /{ws}/billing-usage-report — get billing usage report."""
    response = http.post(
        f"{API_URL}/{workspace_url}/billing-usage-report",
        params={"api_key": api_key},
    )
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def get_plan_info(api_key):
    """GET /usage/plan — get workspace plan info and limits."""
    response = http.get(f"{API_URL}/usage/plan", params={"api_key": api_key})
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


def get_labeling_stats(api_key, workspace_url, *, start_date=None, end_date=None):
    """GET /{ws}/stats — get annotation/labeling statistics."""
    params: Dict[str, str] = {"api_key": api_key}
    if start_date:
        params["startDate"] = start_date
    if end_date:
        params["endDate"] = end_date
    response = http.get(f"{API_URL}/{workspace_url}/stats", params=params)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


# ---------------------------------------------------------------------------
# Phase 2: Video inference status
# ---------------------------------------------------------------------------


def get_video_job_status(api_key, job_id):
    """GET /videoinfer?jobId={id} — check video inference job status."""
    response = http.get(f"{API_URL}/videoinfer", params={"api_key": api_key, "job_id": job_id})
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


# ---------------------------------------------------------------------------
# Batch Processing (Asset Library orchestration)
# ---------------------------------------------------------------------------

BATCH_PROCESSING_REQUEST_TIMEOUT = (10, 60)


def _batch_processing_jobs_url(workspace_url, suffix=""):
    return f"{API_URL}/batch-processing/v1/external/{workspace_url}/jobs{suffix}"


def _asset_library_batch_processing_url(workspace_url):
    return f"{API_URL}/batch-processing/v1/external/{workspace_url}/asset-library/jobs"


def _batch_processing_headers(api_key):
    return {"Authorization": f"Bearer {api_key}"}


def _batch_processing_request(request, *args, **kwargs):
    """Make a Batch Processing request with CLI-safe transport errors."""
    try:
        return request(*args, **kwargs)
    except RequestException as exc:
        raise RoboflowError(str(exc)) from exc


def _raise_for_batch_processing_response(response):
    message = response.text
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                message = error.get("message") or error.get("hint") or message
            elif error:
                message = str(error)
            else:
                message = body.get("message") or message
    except (TypeError, ValueError):
        pass
    raise RoboflowError(message, status_code=response.status_code)


def create_asset_library_batch_job(
    api_key,
    workspace_url,
    *,
    workflow_id,
    idempotency_key,
    image_ids=None,
    query=None,
    machine_type="cpu",
    display_name=None,
):
    """Queue a published Workflow over an exact Asset Library selection."""
    payload = {
        "workflowId": workflow_id,
        "idempotencyKey": idempotency_key,
        "machineType": machine_type,
    }
    if image_ids is not None:
        payload["imageIds"] = image_ids
    if query is not None:
        payload["query"] = query
    if display_name:
        payload["displayName"] = display_name
    response = _batch_processing_request(
        http.post,
        _asset_library_batch_processing_url(workspace_url),
        headers=_batch_processing_headers(api_key),
        json=payload,
        timeout=BATCH_PROCESSING_REQUEST_TIMEOUT,
    )
    if response.status_code != 202:
        _raise_for_batch_processing_response(response)
    return response.json()


def list_batch_processing_jobs(api_key, workspace_url, *, page_size=10, next_page_token=None, search=None):
    """List durable Batch Processing jobs in a workspace."""
    params = {"pageSize": page_size}
    if next_page_token:
        params["nextPageToken"] = next_page_token
    if search:
        params["search"] = search
    response = _batch_processing_request(
        http.get,
        _batch_processing_jobs_url(workspace_url),
        headers=_batch_processing_headers(api_key),
        params=params,
        timeout=BATCH_PROCESSING_REQUEST_TIMEOUT,
    )
    if response.status_code != 200:
        _raise_for_batch_processing_response(response)
    return response.json()


def get_batch_processing_job(api_key, workspace_url, job_id):
    """Get current metadata for one Batch Processing job."""
    encoded = quote(job_id, safe="")
    response = _batch_processing_request(
        http.get,
        _batch_processing_jobs_url(workspace_url, f"/{encoded}"),
        headers=_batch_processing_headers(api_key),
        timeout=BATCH_PROCESSING_REQUEST_TIMEOUT,
    )
    if response.status_code != 200:
        _raise_for_batch_processing_response(response)
    return response.json()


def abort_batch_processing_job(api_key, workspace_url, job_id):
    """Abort one Batch Processing job."""
    encoded = quote(job_id, safe="")
    response = _batch_processing_request(
        http.post,
        _batch_processing_jobs_url(workspace_url, f"/{encoded}/abort"),
        headers=_batch_processing_headers(api_key),
        json={},
        timeout=BATCH_PROCESSING_REQUEST_TIMEOUT,
    )
    if response.status_code != 200:
        _raise_for_batch_processing_response(response)
    return response.json()


def restart_batch_processing_job(api_key, workspace_url, job_id):
    """Restart one Batch Processing job with its existing configuration."""
    encoded = quote(job_id, safe="")
    response = _batch_processing_request(
        http.post,
        _batch_processing_jobs_url(workspace_url, f"/{encoded}/restart"),
        headers=_batch_processing_headers(api_key),
        json={},
        timeout=BATCH_PROCESSING_REQUEST_TIMEOUT,
    )
    if response.status_code != 200:
        _raise_for_batch_processing_response(response)
    return response.json()


# ---------------------------------------------------------------------------
# Phase 2: Universe search
# ---------------------------------------------------------------------------


def search_universe(query, *, api_key=None, project_type=None, limit=12, page=1):
    """GET /universe/search — search Roboflow Universe."""
    params: Dict[str, Union[str, int]] = {"q": query, "limit": limit, "page": page}
    if api_key:
        params["api_key"] = api_key
    if project_type:
        params["type"] = project_type
    response = http.get(f"{API_URL}/universe/search", params=params)
    if response.status_code != 200:
        raise RoboflowError(response.text)
    return response.json()


# ---------------------------------------------------------------------------
# Soft-delete / Trash operations
# ---------------------------------------------------------------------------


def _raise_for_trash_response(response):
    """Raise RoboflowError with the cleanest message available.

    Backend trash endpoints return `{"error": "..."}` JSON on non-2xx.
    Surface that string to the caller instead of the raw response body so
    error messages are agent-friendly. Falls back to the raw text if the
    body isn't JSON or doesn't contain an `error` field.

    Carries the HTTP status code on the raised exception so callers (e.g.
    the CLI) can map auth failures (401) to the right exit code without
    string-matching. The single `raise` at the end means we can't
    accidentally swallow the intended error if a future refactor widens
    the except clause.
    """
    msg = None
    try:
        body = response.json()
        if isinstance(body, dict):
            msg = body.get("error")
    except ValueError:
        # Body wasn't JSON — fall through to response.text.
        pass
    raise RoboflowError(msg or response.text, status_code=response.status_code)


def delete_project(api_key, workspace_url, project_url):
    """DELETE /{workspace}/{project} — move a project to Trash (30-day retention).

    Any in-flight training jobs for the project will be cancelled automatically.
    The project can be restored via `restore_trash_item` within the retention
    window; after 30 days the cleanup cron permanently removes it.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}?api_key={api_key}"
    response = http.delete(url)
    if response.status_code != 200:
        _raise_for_trash_response(response)
    return response.json()


def delete_version(api_key, workspace_url, project_url, version):
    """DELETE /{workspace}/{project}/{version} — move a version to Trash.

    Any in-flight training on the version will be cancelled automatically.
    """
    url = f"{API_URL}/{workspace_url}/{project_url}/{version}?api_key={api_key}"
    response = http.delete(url)
    if response.status_code != 200:
        _raise_for_trash_response(response)
    return response.json()


def delete_workflow(api_key, workspace_url, workflow_url):
    """DELETE /{workspace}/workflows/{workflowUrl} — move a workflow to Trash
    (30-day retention). Restore via `restore_trash_item(..., "workflow", ...)`.
    """
    url = f"{API_URL}/{workspace_url}/workflows/{workflow_url}?api_key={api_key}"
    response = http.delete(url)
    if response.status_code != 200:
        _raise_for_trash_response(response)
    return response.json()


def list_trash(api_key, workspace_url):
    """GET /{workspace}/trash — list items currently in Trash.

    Returns a dict with `items` (flat list) and `sections` (grouped by type:
    `datasets`, `versions`, `workflows`). Each item includes `id`, `type`,
    `name`, `deletedAt`, `scheduledCleanupAt`, and (for versions) `parentId`.
    """
    url = f"{API_URL}/{workspace_url}/trash?api_key={api_key}"
    response = http.get(url)
    if response.status_code != 200:
        _raise_for_trash_response(response)
    return response.json()


def restore_trash_item(api_key, workspace_url, item_type, item_id, parent_id=None):
    """POST /{workspace}/trash/restore — restore an item from Trash.

    `item_type` must be one of "project", "version", "workflow", "training".
    `parent_id` is required when restoring a version (the parent project id).
    """
    if not item_id or not str(item_id).strip():
        raise ValueError("item_id is required")
    url = f"{API_URL}/{workspace_url}/trash/restore?api_key={api_key}"
    payload = {"type": item_type, "id": item_id}
    if parent_id is not None:
        payload["parentId"] = parent_id
    response = http.post(url, json=payload)
    if response.status_code != 200:
        _raise_for_trash_response(response)
    return response.json()


# Note: permanent-delete from Trash (deleteImmediately / empty) is
# intentionally not exposed on the public API — those actions destroy data
# irrecoverably and are only available through the web UI's Trash view.


# ---------------------------------------------------------------------------
# Model evaluations
# ---------------------------------------------------------------------------


class ModelEvalNotFoundError(RoboflowError):
    """Raised when an eval id, workspace, model, project or version does not exist (HTTP 404)."""


class ModelEvalNotDoneError(RoboflowError):
    """Raised when reading panel data for an eval whose status is not ``done`` (HTTP 409)."""


class ModelEvalAccessError(RoboflowError):
    """Raised when an evaluation request is not authorized (HTTP 401 or 403)."""


class ModelEvalBlockedError(RoboflowError):
    """Raised when a compatibility check blocks the eval (HTTP 409 with ``blocks``).

    ``blocks`` is the server list of ``{"code": ..., "message": ...}`` dicts.
    """

    def __init__(self, message, blocks, status_code=409):
        super().__init__(message, status_code=status_code)
        self.blocks = blocks


class ModelEvalConcurrencyLimitError(RoboflowError):
    """Raised when the workspace has too many active evals (HTTP 429, ``eval_concurrency_limit``)."""


class InvalidSplitError(RoboflowError):
    """Raised when ``split`` is not one of the accepted values (HTTP 400)."""


class InvalidConfidenceError(RoboflowError):
    """Raised when ``confidence`` is non-integer or out of range 0-100 (HTTP 400)."""


def _model_eval_error_for(response, start=False):
    """Translate a model-eval error response into the right RoboflowError subclass.

    The read routes return a flat envelope::

        {"error": "<code>", "message": "<human readable>"}

    The create and compatibility check calls (``start=True``) also return
    ``{"error": "<message>", "code": "<code>", "details": {"blocks": [...]}}`` for a blocked start
    and ``{"error": {"code": "<code>", "message": "<message>"}}`` for the concurrency limit.

    Falls back to plain :class:`RoboflowError` when the body isn't JSON or
    the code is unrecognised, so new error codes don't crash older SDK
    callers. Status-code fallbacks for 404/409 keep typed exceptions
    available even if the server omits the code.
    """
    code = None
    message = response.text
    blocks = None
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error")
            if start and isinstance(error, dict):
                code, text = error.get("code"), error.get("message")
            elif start and "code" in body:
                code, text = body["code"], error
            else:
                code, text = error, body.get("message")
            code = code if isinstance(code, str) else None
            message = text if isinstance(text, str) and text else code or message
            details = body.get("details")
            if start and isinstance(details, dict) and isinstance(details.get("blocks"), list):
                blocks = details["blocks"]
    except (ValueError, TypeError):
        pass

    cls_by_code = {
        "model_eval_not_found": ModelEvalNotFoundError,
        "model_eval_not_done": ModelEvalNotDoneError,
        "invalid_split": InvalidSplitError,
        "invalid_confidence": InvalidConfidenceError,
    }
    cls = cls_by_code.get(code or "")
    if response.status_code in (401, 403):
        return ModelEvalAccessError(message)
    if response.status_code == 409 and blocks:
        return ModelEvalBlockedError(
            "\n".join(f"{block.get('code')}: {block.get('message')}" for block in blocks),
            blocks,
            status_code=409,
        )
    if response.status_code == 429 and code == "eval_concurrency_limit":
        return ModelEvalConcurrencyLimitError(message, status_code=429)
    if cls is not None:
        return cls(message)
    if response.status_code == 404:
        return ModelEvalNotFoundError(message)
    if response.status_code == 409:
        return ModelEvalNotDoneError(message)
    return RoboflowError(message)


def _eval_get(api_key, workspace_url, path, params=None):
    """GET helper for model-eval endpoints with typed error mapping."""
    query: Dict[str, Union[str, int]] = {"api_key": api_key}
    if params:
        for key, value in params.items():
            if value is not None:
                query[key] = value
    url = f"{API_URL}/{workspace_url}/model-evals{path}"
    response = http.get(url, params=query)
    if response.status_code != 200:
        raise _model_eval_error_for(response)
    return response.json()


def _eval_post(api_key, workspace_url, path, body):
    """POST helper for model-eval endpoints with typed error mapping."""
    url = f"{API_URL}/{workspace_url}/model-evals{path}"
    response = http.post(url, params={"api_key": api_key}, json=body)
    if response.status_code != 200:
        raise _model_eval_error_for(response, start=True)
    return response.json()


def _eval_start_body(model, project, version):
    body: Dict[str, Any] = {"modelId": model, "project": project}
    if version is not None:
        body["version"] = str(version)
    return body


def create_model_eval(
    api_key: str,
    workspace_url: str,
    *,
    model: str,
    project: str,
    version: Optional[Union[str, int]] = None,
    rerun: bool = False,
) -> dict:
    """POST /{workspace}/model-evals — evaluate a model on a dataset version of its project.

    ``model`` is ``{workspace}/{model}`` or the bare model slug. ``version`` defaults to the
    version the model trained on. The call is idempotent: an eval that is pending, running or done
    for the same model, version and settings comes back with ``reused: true``. With ``rerun=True``
    a done eval does not count, so a new eval starts. A pending or running eval still comes back
    with ``reused: true``.

    Raises :class:`ModelEvalBlockedError` (409), :class:`ModelEvalConcurrencyLimitError` (429),
    :class:`ModelEvalNotFoundError` (404) and :class:`ModelEvalAccessError` (401 or 403).
    """
    body = _eval_start_body(model, project, version)
    if rerun:
        body["rerun"] = True
    return _eval_post(api_key, workspace_url, "", body)


def check_model_eval_compatibility(
    api_key: str,
    workspace_url: str,
    *,
    model: str,
    project: str,
    version: Optional[Union[str, int]] = None,
) -> dict:
    """POST /{workspace}/model-evals/check-compatibility — check an eval request without starting it.

    A blocked request is a normal result (``allowed: false`` with ``blocks``), not an error.
    """
    return _eval_post(api_key, workspace_url, "/check-compatibility", _eval_start_body(model, project, version))


def compare_model_evals(
    api_key: str,
    workspace_url: str,
    *,
    project: str,
    version: Union[str, int],
    frontier_metric: Optional[str] = None,
) -> dict:
    """GET /{workspace}/model-evals/compare — compare models on a dataset version."""
    return _eval_get(
        api_key,
        workspace_url,
        "/compare",
        params={"project": project, "version": version, "frontierMetric": frontier_metric},
    )


def list_model_evals(
    api_key: str,
    workspace_url: str,
    *,
    project: Optional[str] = None,
    version: Optional[Union[str, int]] = None,
    model: Optional[str] = None,
    status: Optional[str] = None,
    limit: Optional[int] = None,
) -> dict:
    """GET /{workspace}/model-evals — list evals in the workspace."""
    return _eval_get(
        api_key,
        workspace_url,
        "",
        params={"project": project, "version": version, "model": model, "status": status, "limit": limit},
    )


def get_model_eval(api_key: str, workspace_url: str, eval_id: str) -> dict:
    """GET /{workspace}/model-evals/{evalId} — fetch a single eval (with summary if done)."""
    return _eval_get(api_key, workspace_url, f"/{eval_id}")


def get_model_eval_map_results(api_key: str, workspace_url: str, eval_id: str) -> dict:
    """GET /{workspace}/model-evals/{evalId}/map-results — per-split mAP breakdown."""
    return _eval_get(api_key, workspace_url, f"/{eval_id}/map-results")


def get_model_eval_confidence_sweep(api_key: str, workspace_url: str, eval_id: str) -> dict:
    """GET /{workspace}/model-evals/{evalId}/confidence-sweep — F1/precision/recall sweep."""
    return _eval_get(api_key, workspace_url, f"/{eval_id}/confidence-sweep")


def get_model_eval_performance_by_class(
    api_key: str,
    workspace_url: str,
    eval_id: str,
    *,
    split: Optional[str] = None,
) -> dict:
    """GET /{workspace}/model-evals/{evalId}/performance-by-class — per-class metrics.

    Server rejects ``split=all`` for this panel; pass one of train/valid/test
    or omit to use the server default (test).
    """
    return _eval_get(api_key, workspace_url, f"/{eval_id}/performance-by-class", params={"split": split})


def get_model_eval_confusion_matrix(
    api_key: str,
    workspace_url: str,
    eval_id: str,
    *,
    split: Optional[str] = None,
    confidence: Optional[int] = None,
) -> dict:
    """GET /{workspace}/model-evals/{evalId}/confusion-matrix — confusion matrix for split."""
    return _eval_get(
        api_key,
        workspace_url,
        f"/{eval_id}/confusion-matrix",
        params={"split": split, "confidence": confidence},
    )


def get_model_eval_vector_analysis(
    api_key: str,
    workspace_url: str,
    eval_id: str,
    *,
    confidence: Optional[int] = None,
) -> dict:
    """GET /{workspace}/model-evals/{evalId}/vector-analysis — embedding clusters & metrics."""
    return _eval_get(
        api_key,
        workspace_url,
        f"/{eval_id}/vector-analysis",
        params={"confidence": confidence},
    )


def get_model_eval_image_predictions(
    api_key: str,
    workspace_url: str,
    eval_id: str,
    *,
    split: Optional[str] = None,
    confidence: Optional[int] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
) -> dict:
    """GET /{workspace}/model-evals/{evalId}/image-predictions — paginated per-image stats."""
    return _eval_get(
        api_key,
        workspace_url,
        f"/{eval_id}/image-predictions",
        params={"split": split, "confidence": confidence, "limit": limit, "offset": offset},
    )


def get_model_eval_recommendations(api_key: str, workspace_url: str, eval_id: str) -> dict:
    """GET /{workspace}/model-evals/{evalId}/recommendations — improvement suggestions."""
    return _eval_get(api_key, workspace_url, f"/{eval_id}/recommendations")


# ---------------------------------------------------------------------------
# API key management endpoints
# ---------------------------------------------------------------------------


class _FullAccess:
    """Sentinel distinguishing "unscoped/full access" from "omit scopes".

    The API treats three ``scopes`` states differently: omitted inherits the
    caller's own scopes, an explicit ``null`` grants full (unscoped) access, and
    an empty ``[]`` grants no abilities. Passing ``None`` from Python means
    "omit", so ``FULL_ACCESS`` is used to force an explicit ``"scopes": null``
    into the request body.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "FULL_ACCESS"


FULL_ACCESS = _FullAccess()


class _ClearValue:
    """Sentinel for "send JSON ``null``" on fields where ``None`` means "leave unchanged".

    ``update_api_key(..., rotation_due_at=CLEAR)`` clears the key's rotation due date.
    """

    def __repr__(self) -> str:
        return "CLEAR"


CLEAR = _ClearValue()


def list_api_keys(
    api_key: str,
    workspace_url: str,
    include_disabled: bool = False,
    include_folders: bool = False,
) -> dict:
    """GET /{workspace}/api-keys — list API keys for a workspace."""
    params: Dict[str, Union[str, bool]] = {"api_key": api_key}
    if include_disabled:
        params["includeDisabled"] = "true"
    if include_folders:
        params["includeFolders"] = "true"
    response = http.get(f"{API_URL}/{workspace_url}/api-keys", params=params)
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def get_api_key(api_key: str, workspace_url: str, key_id: str) -> dict:
    """GET /{workspace}/api-keys/{keyId} — get a single API key by ID."""
    encoded = quote(key_id, safe="")
    response = http.get(f"{API_URL}/{workspace_url}/api-keys/{encoded}", params={"api_key": api_key})
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def get_publishable_key(api_key: str, workspace_url: str) -> dict:
    """GET /{workspace}/api-keys/publishable — get the workspace publishable key."""
    response = http.get(f"{API_URL}/{workspace_url}/api-keys/publishable", params={"api_key": api_key})
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def create_api_key(
    api_key: str,
    workspace_url: str,
    name: Optional[str] = None,
    scopes: Union[List[str], _FullAccess, None] = None,
    folder_ids: Optional[List[str]] = None,
    custom_metadata: Optional[Dict] = None,
    protected: bool = False,
    rotation_due_at: Optional[str] = None,
    owners: Optional[List[str]] = None,
) -> dict:
    """POST /{workspace}/api-keys — create a new API key.

    The secret ``key`` value is returned only on creation (shown once).
    Omitting ``scopes`` (or passing ``None``) inherits the calling credential's
    own scopes, so a full-access credential creates a full-access key. Pass a list
    to scope the key (``role:<name>`` presets are accepted), ``[]`` for a key with
    no abilities, or ``FULL_ACCESS`` to send an explicit ``null`` (unscoped/full
    access). ``rotation_due_at`` (ISO date or date-time, UTC, in the future) and
    ``owners`` (member ids reminded before it; ``[]`` means everyone who can roll
    the key) set the rotation schedule. ``scopes``, ``folder_ids``,
    ``custom_metadata``, ``rotation_due_at`` and ``owners`` require the Advanced
    API Keys plan feature — the backend returns 403 if unavailable.
    """
    body: Dict[str, Any] = {}
    if name is not None:
        body["name"] = name
    if scopes is FULL_ACCESS:
        body["scopes"] = None
    elif scopes is not None:
        body["scopes"] = scopes
    if folder_ids is not None:
        body["folderIds"] = folder_ids
    if custom_metadata is not None:
        # Canonical wire field is camelCase `customMetadata` (consistent with `folderIds`).
        body["customMetadata"] = custom_metadata
    if protected:
        body["protected"] = True
    if rotation_due_at is not None:
        body["rotationDueAt"] = rotation_due_at
    if owners is not None:
        body["owners"] = owners
    response = http.post(f"{API_URL}/{workspace_url}/api-keys", params={"api_key": api_key}, json=body)
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def update_api_key(api_key: str, workspace_url: str, key_id: str, **fields: Any) -> dict:
    """PATCH /{workspace}/api-keys/{keyId} — update an existing API key.

    Pass only the fields you want to change as keyword arguments:
    ``name``, ``scopes``, ``custom_metadata``, ``protected``, ``disabled``,
    ``rotation_due_at``, ``owners``.
    ``None`` values are omitted (left unchanged). To send explicit values,
    pass ``scopes=[]`` (no abilities), ``scopes=FULL_ACCESS`` (unscoped/full
    access, serialized as ``null``), ``custom_metadata={}`` (clear metadata),
    ``rotation_due_at=CLEAR`` (clear the due date, serialized as ``null``) or
    ``owners=[]`` (remind everyone who can roll the key).
    The API cannot unprotect a key (``protected=False`` → 403).
    Disabling a protected key returns 409.
    """
    encoded = quote(key_id, safe="")
    # Canonical wire field is camelCase `customMetadata` (consistent with `folderIds`); callers may
    # pass the Pythonic `custom_metadata` kwarg, which is normalized here.
    wire_aliases = {"custom_metadata": "customMetadata", "rotation_due_at": "rotationDueAt"}
    body: Dict[str, Any] = {}
    for k, v in fields.items():
        wire_key = wire_aliases.get(k, k)
        if v is FULL_ACCESS or v is CLEAR:
            body[wire_key] = None
        elif v is not None:
            body[wire_key] = v
    response = http.patch(
        f"{API_URL}/{workspace_url}/api-keys/{encoded}",
        params={"api_key": api_key},
        json=body,
    )
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def revoke_api_key(api_key: str, workspace_url: str, key_id: str) -> dict:
    """DELETE /{workspace}/api-keys/{keyId} — revoke (permanently delete) an API key.

    Revoking a protected key returns 409. This action is irreversible.
    """
    encoded = quote(key_id, safe="")
    response = http.delete(
        f"{API_URL}/{workspace_url}/api-keys/{encoded}",
        params={"api_key": api_key},
    )
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()


def roll_api_key(
    api_key: str,
    workspace_url: str,
    key_id: str,
    rotation_due_at: Optional[str] = None,
    owners: Optional[List[str]] = None,
) -> dict:
    """POST /{workspace}/api-keys/{keyId}/roll — revoke a key and mint its replacement.

    The replacement keeps the old key's name, scopes, folders, metadata, protection
    and disabled state, and its secret ``key`` value is returned only here (shown
    once). ``rotation_due_at`` (ISO date or date-time, UTC, in the future) and
    ``owners`` set the replacement's rotation schedule; omitted, the old key's
    schedule carries over. Both require the Advanced API Keys plan feature.
    Rolling a protected or already rolled key returns 409; a credential that holds
    less access than the target key gets 403.
    """
    encoded = quote(key_id, safe="")
    body: Dict[str, Any] = {}
    if rotation_due_at is not None:
        body["rotationDueAt"] = rotation_due_at
    if owners is not None:
        body["owners"] = owners
    response = http.post(
        f"{API_URL}/{workspace_url}/api-keys/{encoded}/roll",
        params={"api_key": api_key},
        json=body or None,
    )
    if not response.ok:
        raise RoboflowError(response.text, status_code=response.status_code)
    return response.json()
