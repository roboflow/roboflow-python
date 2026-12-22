"""Helpers shared by the SDK and CLI for hosted auto-label requests."""

from __future__ import annotations

import base64
import binascii
import os
from typing import Any, Dict, Iterable, Optional, Tuple, Union

MODEL_TYPES = ("foundational", "roboflow", "workflow")
EXISTING_ANNOTATIONS_MODES = ("replace", "preserve", "merge")
# The threshold the web app starts every mapped class at for a Workflow job.
WORKFLOW_DEFAULT_CONFIDENCE = 0.5


def image_payload(image: str) -> Dict[str, str]:
    """Build the ``{type, value}`` image payload for the auto-label preview endpoint.

    Accepts an HTTP(S) URL, a local file path (``~`` is expanded; the file is
    read and base64-encoded) or an already base64-encoded string. Anything
    else is treated as a mistyped path and rejected here, rather than being
    sent to the API as "base64" and failing there with a generic inference
    error.

    Raises:
        ValueError: ``image`` is neither a URL, an existing file nor base64.
        OSError: the file exists but cannot be read.
    """
    if image.startswith(("http://", "https://")):
        return {"type": "url", "value": image}
    path = os.path.expanduser(image)
    if os.path.isfile(path):
        with open(path, "rb") as handle:
            return {"type": "base64", "value": base64.b64encode(handle.read()).decode("ascii")}
    compact = "".join(image.split())
    if _is_base64(compact):
        return {"type": "base64", "value": compact}
    raise ValueError(f"Image file not found: {image} (expected an HTTPS URL, an existing file path or base64 data)")


def _is_base64(value: str) -> bool:
    if not value:
        return False
    try:
        base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return False
    return True


Ontology = Union[Dict[str, str], Iterable[str]]


def ontology_payload(ontology: Optional[Ontology]) -> Optional[Dict[str, str]]:
    """Normalize an ontology into the API's ``{prompt: class name}`` object.

    Note the direction: the **key is the text prompt** sent to the model and the
    **value is the class name** written onto the annotations. It reads backwards
    at first, but it is the shape that lets several prompts collapse onto one
    output class, which is what the ontology is for::

        {"kitten": "cat", "tabby": "cat", "puppy": "dog"}

    A class-keyed object could not express that, since its keys would have to be
    unique. This is also the ``CaptionOntology`` shape the labeling worker
    consumes, so nothing is translated on the way out.

    A plain iterable of class names is expanded to ``{"cat": "cat"}``, each class
    prompted with its own name.
    """
    if ontology is None:
        return None
    if isinstance(ontology, str):
        raise ValueError(f"ontology must be a mapping or a list of classes, not a bare string {ontology!r}")
    if isinstance(ontology, dict):
        return dict(ontology)
    return {name: name for name in ontology}


def existing_annotations_flags(mode: Optional[str]) -> Dict[str, bool]:
    """Translate an ``existing_annotations`` mode into the API's two booleans.

    ``merge`` sends ``preserveExistingAnnotations`` too, the way the web app
    does, so a server without merge keeps the annotations instead of replacing
    them. ``replace`` is the server default and sends nothing.
    """
    if mode is None or mode == "replace":
        return {}
    if mode == "preserve":
        return {"preserveExistingAnnotations": True}
    if mode == "merge":
        return {"preserveExistingAnnotations": True, "mergeExistingAnnotations": True}
    raise ValueError("existing_annotations must be 'replace', 'preserve' or 'merge'")


def resolve_model(
    model: str, model_type: str, model_options: Optional[Dict[str, Any]] = None
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Translate the public ``model``/``model_type`` pair into wire values.

    Foundation models are sent as-is (the backend resolves catalog ids such as
    ``gpt-6-astra-boxes``). Roboflow-trained models are sent as
    ``custom_roboflow`` with the model id in ``modelOptions.modelId``. A saved
    Workflow is sent as ``workflow``; ``resolve_workflow`` adds its fields.
    """
    if model_type == "roboflow":
        return "custom_roboflow", {**(model_options or {}), "modelId": model}
    if model_type == "workflow":
        return "workflow", model_options
    if model_type == "foundational":
        return model, model_options
    raise ValueError("model_type must be 'foundational', 'roboflow' or 'workflow'")


def resolve_workflow(
    model: str,
    model_type: str,
    *,
    workflow_output: Optional[str] = None,
    class_mapping: Optional[Dict[str, str]] = None,
    workflow_inputs: Optional[Dict[str, Any]] = None,
    workflow_image_input: Optional[str] = None,
    confidence: Optional[float] = None,
    confidence_thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[Optional[Dict[str, float]], Dict[str, Any]]:
    """Resolve the saved-Workflow options of a job into ``start_autolabel_job`` arguments.

    For ``model_type="workflow"``, ``model`` is the Workflow's URL slug. The job
    needs the Workflow output that holds the predictions and a ``class_mapping``
    from the classes the Workflow outputs to project classes; classes left out
    are dropped. The API wants a threshold for every project class the mapping
    writes and does not fan ``defaultConfidence`` out for a Workflow job, so
    ``confidence`` (0.5 when omitted, as in the web app) is fanned out here
    unless ``confidence_thresholds`` is given.

    Returns:
        ``(confidence_thresholds, workflow_fields)``: the thresholds to send, and
        the Workflow keyword arguments of ``start_autolabel_job`` (empty for
        other model types).

    Raises:
        ValueError: a Workflow job lacks ``workflow_output`` or ``class_mapping``,
            or another model type got one of the Workflow options.
    """
    options = {
        "workflow_output": workflow_output,
        "class_mapping": class_mapping,
        "workflow_inputs": workflow_inputs,
        "workflow_image_input": workflow_image_input,
    }
    if model_type != "workflow":
        given = [name for name, value in options.items() if value is not None]
        if given:
            raise ValueError(f"{', '.join(given)} only apply to model_type='workflow'")
        return confidence_thresholds, {}
    if not workflow_output:
        raise ValueError("model_type='workflow' needs workflow_output: the Workflow output that holds the predictions")
    if not isinstance(class_mapping, dict) or not class_mapping:
        raise ValueError(
            "model_type='workflow' needs class_mapping: {workflow class: project class} for every class to keep"
        )
    if confidence_thresholds is None:
        threshold = WORKFLOW_DEFAULT_CONFIDENCE if confidence is None else confidence
        confidence_thresholds = {target: threshold for target in class_mapping.values()}
    return confidence_thresholds, {
        "workflow_id": model,
        "selected_output_name": workflow_output,
        "image_input_name": workflow_image_input,
        "input_values": workflow_inputs,
        "class_mapping": dict(class_mapping),
    }
