"""Hosted auto-label commands: list models, preview, start and track jobs."""

from __future__ import annotations

from typing import Annotated, Any, Callable, Optional

import typer

from roboflow.cli._compat import SortedGroup, ctx_to_args

autolabel_app = typer.Typer(cls=SortedGroup, help="Hosted auto-label jobs", no_args_is_help=True)


@autolabel_app.command("models")
def models(ctx: typer.Context) -> None:
    """List the foundation models available for auto-labeling in this workspace."""
    _models(ctx_to_args(ctx))


@autolabel_app.command("preview")
def preview(
    ctx: typer.Context,
    project: Annotated[str, typer.Option("-p", "--project", help="Project ID")],
    model: Annotated[str, typer.Option("-m", "--model", help="Foundation model ID from 'autolabel models'")],
    image: Annotated[str, typer.Option("--image", help="Sample image: HTTPS URL or local file path")],
    classes: Annotated[
        Optional[list[str]],
        typer.Option("--class", help="Class name to detect; repeat for multiple classes"),
    ] = None,
    ontology: Annotated[
        Optional[str],
        typer.Option(
            "--ontology",
            help="JSON object mapping each text prompt to the class name it labels, e.g. "
            '\'{"kitten": "cat", "tabby": "cat"}\'. Note the direction: prompt first. Also accepts @ontology.json',
        ),
    ] = None,
    confidence: Annotated[
        Optional[float], typer.Option("--confidence", help="Detection threshold from 0.0 to 1.0 (sam3 only)")
    ] = None,
    reference_examples: Annotated[
        Optional[list[str]],
        typer.Option(
            "--reference-example",
            help="Label by Example: ID of a labeled image of the project the model sees as an example; repeat for "
            "up to 10. Only models with EXAMPLES in 'autolabel models' take them",
        ),
    ] = None,
) -> None:
    """Preview one image with a foundation model. Free: no job is created. Not available for video-segment."""
    args = ctx_to_args(ctx, project=project)
    resolved_ontology = _parse_ontology(args, ontology, classes)
    resolved_image = _parse_image(args, image)

    _project_command(
        args,
        lambda key, workspace, proj: _rfapi().preview_autolabel(
            key,
            workspace,
            proj,
            model_type=model,
            image=resolved_image,
            ontology=resolved_ontology,
            confidence_threshold=confidence,
            reference_examples=reference_examples,
        ),
    )


@autolabel_app.command("start")
def start(
    ctx: typer.Context,
    project: Annotated[str, typer.Option("-p", "--project", help="Project ID")],
    batch_id: Annotated[
        str, typer.Option("--batch-id", help="Source batch ID containing the images (or videos) to label")
    ],
    model: Annotated[
        str,
        typer.Option(
            "-m",
            "--model",
            help="Foundation model ID from 'autolabel models', a Roboflow model ID with --model-type roboflow, "
            "a saved Workflow's URL (from 'workflow list') with --model-type workflow, "
            "or 'video-segment' for a batch of videos in an action-recognition project",
        ),
    ],
    model_type: Annotated[
        str,
        typer.Option(
            "--model-type",
            help="'foundational' (hosted foundation model), 'roboflow' (trained model) or 'workflow' (saved "
            "Workflow; needs --workflow-output and --class-mapping)",
        ),
    ] = "foundational",
    classes: Annotated[
        Optional[list[str]],
        typer.Option("--class", help="Class name to label; repeat for multiple classes"),
    ] = None,
    ontology: Annotated[
        Optional[str],
        typer.Option(
            "--ontology",
            help="JSON object mapping each text prompt to the class name it labels, e.g. "
            '\'{"kitten": "cat", "tabby": "cat"}\'. Note the direction: prompt first. Also accepts @ontology.json',
        ),
    ] = None,
    num_images: Annotated[
        Optional[int], typer.Option("--num-images", help="Number of images to label (default: whole batch)")
    ] = None,
    confidence: Annotated[
        Optional[float],
        typer.Option("--confidence", help="Confidence threshold applied to every class (Workflow jobs: default 0.5)"),
    ] = None,
    confidence_thresholds: Annotated[
        Optional[str],
        typer.Option(
            "--confidence-thresholds",
            help="JSON per-class thresholds, e.g. '{\"cat\": 0.5}'. For a Workflow job, one for every project "
            "class in --class-mapping",
        ),
    ] = None,
    no_nms: Annotated[bool, typer.Option("--no-nms", help="Disable non-max suppression")] = False,
    reviewer: Annotated[
        Optional[str], typer.Option("--reviewer", help="Reviewer email for the resulting annotation job")
    ] = None,
    model_options: Annotated[
        Optional[str],
        typer.Option(
            "--model-options",
            help='JSON model options, e.g. \'{"outputFormat": "polygon"}\', or @options.json. '
            "For video-segment, only '{\"sampleFps\": 2}' (0.5 to 12 frames per second, default 8)",
        ),
    ] = None,
    existing_annotations: Annotated[
        Optional[str],
        typer.Option(
            "--existing-annotations",
            help="What to do with annotations already on the batch images: 'replace' (default) removes "
            "them, 'preserve' keeps them and adds every prediction, 'merge' keeps them and skips "
            "predictions that overlap an existing annotation of the same class. video-segment accepts only "
            "'replace'",
        ),
    ] = None,
    preserve_existing: Annotated[
        bool,
        typer.Option("--preserve-existing", hidden=True, help="Same as --existing-annotations preserve"),
    ] = False,
    keypoint_confidence: Annotated[
        Optional[float],
        typer.Option(
            "--keypoint-confidence",
            help="Keypoint projects labeled with a trained keypoint model (--model-type roboflow): lowest "
            "confidence (0-1) a predicted keypoint needs to be saved as visible (server default: 0.6). "
            "The keypoint models from 'autolabel models' ignore it",
        ),
    ] = None,
    min_width: Annotated[
        Optional[float], typer.Option("--min-width", help="Drop labels whose box is narrower, in image pixels")
    ] = None,
    max_width: Annotated[
        Optional[float], typer.Option("--max-width", help="Drop labels whose box is wider, in image pixels")
    ] = None,
    min_height: Annotated[
        Optional[float], typer.Option("--min-height", help="Drop labels whose box is shorter, in image pixels")
    ] = None,
    max_height: Annotated[
        Optional[float], typer.Option("--max-height", help="Drop labels whose box is taller, in image pixels")
    ] = None,
    class_mapping: Annotated[
        Optional[str],
        typer.Option(
            "--class-mapping",
            help="Workflow jobs: JSON object mapping each class the Workflow outputs to the project class it is "
            'saved as, e.g. \'{"car": "vehicle"}\', or @mapping.json. Classes left out are dropped',
        ),
    ] = None,
    workflow_output: Annotated[
        Optional[str],
        typer.Option("--workflow-output", help="Workflow jobs: the Workflow output that holds the predictions"),
    ] = None,
    workflow_inputs: Annotated[
        Optional[str],
        typer.Option(
            "--workflow-inputs",
            help="Workflow jobs: JSON values for the Workflow's other inputs, e.g. '{\"confidence\": 0.3}', "
            "or @inputs.json",
        ),
    ] = None,
    workflow_image_input: Annotated[
        Optional[str],
        typer.Option(
            "--workflow-image-input", help="Workflow jobs: the Workflow input that takes the image (default: image)"
        ),
    ] = None,
    reference_examples: Annotated[
        Optional[list[str]],
        typer.Option(
            "--reference-example",
            help="Label by Example: ID of a labeled image of the project the model sees as an example; repeat for "
            "up to 10. Only models with EXAMPLES in 'autolabel models' take them",
        ),
    ] = None,
) -> None:
    """Start a hosted auto-label job over a batch of images, or of videos with -m video-segment.

    With --model-type workflow, a saved Workflow labels the images: -m is its URL, --workflow-output names the
    output with the predictions and --class-mapping maps its classes to project classes.
    """
    args = ctx_to_args(ctx, project=project)
    resolved_ontology = _parse_ontology(args, ontology, classes)
    resolved_thresholds = _parse_json_option(args, "--confidence-thresholds", confidence_thresholds)
    resolved_options = _parse_json_option(args, "--model-options", model_options)
    resolved_mapping = _parse_json_option(args, "--class-mapping", class_mapping)
    resolved_inputs = _parse_json_option(args, "--workflow-inputs", workflow_inputs)
    bounds = {"minWidth": min_width, "maxWidth": max_width, "minHeight": min_height, "maxHeight": max_height}
    size_filter = {key: value for key, value in bounds.items() if value is not None} or None
    from roboflow.util.autolabel_utils import resolve_model, resolve_workflow

    def start_job(key: str, workspace: str, proj: str) -> Any:
        wire_model_type, wire_options = resolve_model(model, model_type, resolved_options)
        thresholds, workflow = resolve_workflow(
            model,
            model_type,
            workflow_output=workflow_output,
            class_mapping=resolved_mapping,
            workflow_inputs=resolved_inputs,
            workflow_image_input=workflow_image_input,
            confidence=confidence,
            confidence_thresholds=resolved_thresholds,
        )
        return _rfapi().start_autolabel_job(
            key,
            workspace,
            proj,
            batch_id=batch_id,
            model_type=wire_model_type,
            ontology=resolved_ontology,
            num_images_to_label=num_images,
            default_confidence=confidence,
            confidence_thresholds=thresholds,
            run_nms=False if no_nms else None,
            reviewer_email=reviewer,
            model_options=wire_options,
            existing_annotations=(
                existing_annotations
                if existing_annotations is not None
                else ("preserve" if preserve_existing else None)
            ),
            keypoint_confidence_threshold=keypoint_confidence,
            size_filter=size_filter,
            reference_examples=reference_examples,
            **workflow,
        )

    _project_command(args, start_job)


@autolabel_app.command("job")
def job(
    ctx: typer.Context,
    job_id: Annotated[str, typer.Argument(help="Auto-label job ID returned by 'autolabel start'")],
    project: Annotated[
        Optional[str],
        typer.Option(
            "-p",
            "--project",
            help="Project the job was started on (accepts 'workspace/project'); resolves the workspace "
            "the same way 'autolabel start' does. Defaults to --workspace or the default workspace.",
        ),
    ] = None,
) -> None:
    """Get status and per-subjob progress for an auto-label job."""
    args = ctx_to_args(ctx, project=project)

    def get_job(key: str, workspace: str, *_project: str) -> Any:
        return _rfapi().get_autolabel_job(key, workspace, job_id)

    if project:
        _project_command(args, get_job)
    else:
        _workspace_command(args, get_job)


# ---------------------------------------------------------------------------
# Business logic
# ---------------------------------------------------------------------------


def _rfapi():
    from roboflow.adapters import rfapi

    return rfapi


def _parse_json_option(args: Any, flag: str, raw: Optional[str]) -> Optional[dict]:
    """Parse an optional JSON-object flag: inline JSON or ``@path`` to a file. Exits on invalid input."""
    if raw is None:
        return None
    from roboflow.cli.handlers.train import _parse_json_flag

    return _parse_json_flag(args, raw, flag)


def _parse_ontology(args: Any, ontology: Optional[str], classes: Optional[list[str]]) -> Optional[dict]:
    """Build the ontology from --ontology (JSON or @file, takes precedence) or repeated --class.

    ``--ontology`` is keyed by prompt, not by class: ``{"kitten": "cat"}`` labels
    whatever matches the prompt "kitten" as class ``cat``.
    """
    from roboflow.util.autolabel_utils import ontology_payload

    if ontology is not None:
        return ontology_payload(_parse_json_option(args, "--ontology", ontology))
    if classes:
        return ontology_payload(classes)
    return None


def _parse_image(args: Any, image: str) -> dict:
    """Build the --image payload before any network call, so a bad path fails fast and cleanly."""
    from roboflow.cli._output import output_error
    from roboflow.util.autolabel_utils import image_payload

    hint = "Pass --image as an HTTPS URL or the path of a readable local image file."
    try:
        return image_payload(image)
    except OSError as exc:
        output_error(args, f"Cannot read image {image}: {exc.strerror or exc}", hint=hint)
    except ValueError as exc:
        output_error(args, str(exc), hint=hint)
    return {}  # unreachable: output_error exits


def _run(args: Any, operation: Callable[[], Any], text: Optional[Callable[[Any], str]] = None) -> None:
    from roboflow.cli._output import output, output_api_error, output_error

    try:
        data = operation()
    except _rfapi().RoboflowError as exc:
        output_api_error(args, exc)
        return
    except ValueError as exc:
        output_error(args, str(exc))
        return
    output(args, data, text=text(data) if text else None)


def _workspace_command(
    args: Any, operation: Callable[[str, str], Any], text: Optional[Callable[[Any], str]] = None
) -> None:
    from roboflow.cli._resolver import resolve_ws_and_key

    resolved = resolve_ws_and_key(args)
    if resolved is None:
        return
    workspace_url, api_key = resolved
    _run(args, lambda: operation(api_key, workspace_url), text=text)


def _project_command(args: Any, operation: Callable[[str, str, str], Any]) -> None:
    from roboflow.cli._resolver import resolve_project_context

    resolved = resolve_project_context(args)
    if resolved is None:
        return
    api_key, workspace, project = resolved
    _run(args, lambda: operation(api_key, workspace, project))


def _project_types(model: dict) -> str:
    """The project types a catalog entry labels; ``projectTypes: null`` means all but the excluded ones."""
    if "projectTypes" not in model:
        return ""
    if model["projectTypes"] is not None:
        return ", ".join(model["projectTypes"])
    excluded = model.get("excludedProjectTypes") or []
    return f"all but {', '.join(excluded)}" if excluded else "all"


def _models(args: Any) -> None:
    from roboflow.cli._table import format_table

    def table(data: Any) -> str:
        rows = [
            {
                "id": model.get("id", ""),
                "name": model.get("name", ""),
                "project_types": _project_types(model),
                "available": "yes" if model.get("available", True) else "no",
                "default": "yes" if model.get("isDefault") else "",
                "credits": model.get("creditsPerImage", ""),
                "ontology": model.get("ontologyFormat", ""),
                "examples": "yes" if model.get("takesReferenceExamples") else "",
            }
            for model in data.get("models", [])
        ]
        return format_table(
            rows,
            columns=["id", "name", "project_types", "available", "default", "credits", "ontology", "examples"],
            headers=["ID", "NAME", "PROJECT TYPES", "AVAILABLE", "DEFAULT", "CREDITS/IMAGE", "ONTOLOGY", "EXAMPLES"],
        )

    _workspace_command(args, lambda key, workspace: _rfapi().list_autolabel_models(key, workspace), text=table)
