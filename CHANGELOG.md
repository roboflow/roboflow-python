# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

### Fixed

- Dataset, weight, and search export downloads use buffered 64 KiB writes with
  byte-based progress, handle missing or invalid Content-Length headers, and detect
  truncated responses with both current urllib3 and supported urllib3 1.x versions.
- Local video inference uploads stream from the file instead of loading the entire video into memory.
- `Version.train()` raises on failed training instead of returning a model, including
  when stale results from an earlier run are present.
- Vision Events requests follow region and environment changes made after SDK import.
- Weight downloads reject HTTP errors and replace existing weights only after the
  complete response has been written successfully.
- Dataset downloads reuse a directory only after download, extraction, and YAML
  processing have completed for the same version, format, and API endpoint. Interrupted
  SDK downloads can be retried; other non-empty directories require `overwrite=True`.
- Dataset and model uploads propagate failures to SDK and CLI callers. Directory
  uploads expose actual counts with `return_summary=True`, preserving the default
  `None` result. CLI model uploads reject packaging mismatches without prompting,
  and CLI upload output stays valid JSON without buffering SDK logs in memory.
  Directory and model upload commands preserve HTTP status codes to distinguish
  authentication, missing resources, and other failures.
- COCO imports resolve image paths relative to their annotation file, keeping
  identically named images in different splits separate and rejecting ambiguous matches.
- Object detection preserves response coordinates when the input image was not
  resized, and rescales boxes using the actual dimensions sent to inference.

## 1.10.0

### Added

- `Workspace.custom_blocks()` and `roboflow custom-block` manage Python drafts, tests, Serverless checks, publications and Workflow upgrade previews.

## 1.9.0

### Added

- Inspect saved Workflow Eval Case inputs with `list_cases(..., include_inputs=True)`
  or `roboflow workflow-eval case list --include-inputs`. By default, the list still omits inputs.
- Check which Cases can run before starting a Workflow Eval with
  `get_run_readiness(eval_id)` or `roboflow workflow-eval run readiness --eval <eval-id>`
  ([#653](https://github.com/roboflow/roboflow-python/pull/653)).

## 1.8.0

### Added

- Run Workflows and models on live cameras with [Cloud Streaming](https://github.com/roboflow/roboflow-python/blob/main/docs/core/cloud-streaming.md)
  in both `roboflow` and `roboflow-slim`. Use `workspace.cloud_streaming` to manage
  sources and camera groups, start and schedule jobs, subscribe to live results,
  manage recordings and stop processing
  ([#649](https://github.com/roboflow/roboflow-python/pull/649)).
- Auto Label with a saved Workflow:
  `Project.autolabel("batch-id", model="vehicle-detector", model_type="workflow", workflow_output="predictions", class_mapping={"car": "vehicle"})`
  and `roboflow autolabel start --model-type workflow --workflow-output
  predictions --class-mapping '{"car": "vehicle"}'`. `model` is the
  Workflow's URL, `class_mapping` maps each class it outputs to a project
  class (classes left out are dropped), and every mapped class starts at
  `confidence` (0.5 when omitted) unless `confidence_thresholds` sets it.
  `workflow_inputs` / `--workflow-inputs` fill the Workflow's other inputs
  ([#594](https://github.com/roboflow/roboflow-python/pull/594)).
- Label by Example:
  `Project.autolabel("batch-id", model="gemini-4-argon-boxes", reference_examples=["image-id-1", "image-id-2"])`
  and `roboflow autolabel start --reference-example image-id-1
  --reference-example image-id-2` show the model up to 10 labeled images of
  the project, with their boxes of the job's classes, before every image it
  labels. `Project.autolabel_preview` and `roboflow autolabel preview` take
  them too, and `roboflow autolabel models` marks the models that take them
  (`takesReferenceExamples` in `Workspace.autolabel_models()`)
  ([#595](https://github.com/roboflow/roboflow-python/pull/595)).

### Changed

- `PredictionGroup.save()` now draws bounding boxes in each class's project
  color when available, instead of using blue for every class. Boxes without
  a configured color still use blue
  ([#618](https://github.com/roboflow/roboflow-python/pull/618)).

### Fixed

- Redact API keys from SDK errors and unhandled CLI failures. Keep CLI output
  valid JSON when SDK calls print progress in `--json` mode
  ([#548](https://github.com/roboflow/roboflow-python/pull/548), [#547](https://github.com/roboflow/roboflow-python/pull/547)).
- Match annotations to the correct images in directory uploads, including YOLO
  datasets with mixed-case folder names or labels in multiple locations.
  Reject ambiguous YAML class mappings and accept missing COCO metadata
  ([#602](https://github.com/roboflow/roboflow-python/pull/602), [#421](https://github.com/roboflow/roboflow-python/pull/421), [#612](https://github.com/roboflow/roboflow-python/pull/612), [#613](https://github.com/roboflow/roboflow-python/pull/613), [#584](https://github.com/roboflow/roboflow-python/pull/584)).
- Send required headers on signed ZIP uploads, encode annotation query parameters,
  and handle retry limits correctly when uploading annotations
  ([#561](https://github.com/roboflow/roboflow-python/pull/561), [#622](https://github.com/roboflow/roboflow-python/pull/622), [#528](https://github.com/roboflow/roboflow-python/pull/528)).
- Respect EXIF orientation for local JPEGs, support RGBA and palette inputs,
  and use the dimensions returned by hosted prediction endpoints
  ([#603](https://github.com/roboflow/roboflow-python/pull/603), [#600](https://github.com/roboflow/roboflow-python/pull/600), [#592](https://github.com/roboflow/roboflow-python/pull/592)).
- Preserve dimensions and color order for NumPy frames, serialize their image
  paths as `null`, and support saving predictions from these frames
  ([#617](https://github.com/roboflow/roboflow-python/pull/617), [#608](https://github.com/roboflow/roboflow-python/pull/608), [#607](https://github.com/roboflow/roboflow-python/pull/607), [#601](https://github.com/roboflow/roboflow-python/pull/601)).
- Align semantic masks with image coordinates, set the prediction group type
  on the first addition, and report failed image writes
  ([#616](https://github.com/roboflow/roboflow-python/pull/616), [#614](https://github.com/roboflow/roboflow-python/pull/614), [#615](https://github.com/roboflow/roboflow-python/pull/615)).
- Classify each detected crop in two-stage inference, return JPEG bytes from
  `TrainedModel.predict()` for image responses, and preserve the selected model
  version for classification and keypoint video inference
  ([#606](https://github.com/roboflow/roboflow-python/pull/606), [#611](https://github.com/roboflow/roboflow-python/pull/611), [#624](https://github.com/roboflow/roboflow-python/pull/624)).
- Check download status before writing model weights and explain failures
  when loading legacy YOLO checkpoints
  ([#623](https://github.com/roboflow/roboflow-python/pull/623), [#523](https://github.com/roboflow/roboflow-python/pull/523)).
- Read package metadata files as UTF-8 during installation and restore
  the Quickstart and Changelog links in the SDK documentation
  ([#599](https://github.com/roboflow/roboflow-python/pull/599), [#521](https://github.com/roboflow/roboflow-python/pull/521)).
- The link that `Roboflow(api_key="YOUR_API_KEY")` prints, with a placeholder
  instead of a key, now takes you to your API keys. It used to open a "Train a
  Custom Model" dialog
  ([#634](https://github.com/roboflow/roboflow-python/pull/634)).
- Restore the SDK documentation build on Python 3.12 and check it on every pull request
  ([#589](https://github.com/roboflow/roboflow-python/pull/589)).

## 1.7.5

### Added

- Package custom OWLv2 checkpoints for upload with `Workspace.deploy_model()`.
  See [Upload a custom OWLv2 model](docs/owlv2-upload.md)
  ([#569](https://github.com/roboflow/roboflow-python/pull/569)).
- `Project.autolabel(..., size_filter={"minWidth": 20, "maxWidth": 400})` and
  `roboflow autolabel start --min-width 20 --max-width 400` (also
  `--min-height`, `--max-height`) drop labels whose box is outside those sizes,
  in image pixels. Each bound is optional and inclusive; a polygon, mask or
  keypoint instance is measured by the box around it, and classification
  projects ignore the filter. Sent as the API's `sizeFilter`
  ([#593](https://github.com/roboflow/roboflow-python/pull/593)).
- `roboflow autolabel models` shows the project types each model labels, now
  that the catalog has keypoint and classification models besides detection
  and segmentation ones
  ([#593](https://github.com/roboflow/roboflow-python/pull/593)).

### Changed

- The Auto Label docs cover keypoint-detection projects labeled by the
  catalog's keypoint models (ex: `gemini-4-argon-keypoints`), which place each
  class skeleton's keypoints and ignore `keypoint_confidence_threshold`, and
  use current model ids in their examples: `gpt-6-astra-boxes` still runs but
  is no longer listed by `Workspace.autolabel_models()`
  ([#593](https://github.com/roboflow/roboflow-python/pull/593)).

### Fixed

- `Project.train()` uses aspect-preserving resize with black padding by default
  for oriented object detection. `Version.train()` uses server-side export
  preparation for oriented object detection and returns the run's `TrainedModel`.
  Use `Version.create_training()` to start a run and track it separately
  ([#590](https://github.com/roboflow/roboflow-python/pull/590)).

## 1.7.4

### Added

- Move existing images into an annotation batch, by image IDs or by tag.
  `Project.move_images_to_batch(batch_name=..., image_ids=[...])` (or
  `tag=...`, or `batch_id=...` for an existing batch) returns
  `{batchId, batchName, moved, skipped}`; `batch_name` reuses the batch with
  that name or creates it. One call moves at most 1000 images, by IDs or by
  tag; a larger tag is refused before anything moves. The CLI is
  `roboflow annotation batch move -p <project> (--batch-name N | --batch-id ID)
  (--tag T | --image-id ID ...)`, with `--json` and the usual exit codes.
  Needs the `POST /{workspace}/{project}/annotation-batches/move` API
  ([#565](https://github.com/roboflow/roboflow-python/pull/565)).
- `rf.workspace().workflow_evals().search_dataset(dataset_id, query=..., limit=..., cursor=...)`
  searches the Cases of a Workflow Eval Dataset with semantic, source
  (filename, tags, size) and saved ground-truth filters, and returns a page of
  items with `coverage`, `total` and a `nextCursor` to continue from
  ([#578](https://github.com/roboflow/roboflow-python/pull/578)).
- Docs for video Auto Label on action-recognition projects:
  `Project.autolabel(batch_id, model="video-segment", ontology={"a person jumps": "jump"},
  model_options={"sampleFps": 2})` and
  `roboflow autolabel start -p <project> --batch-id <batch> -m video-segment --model-options '{"sampleFps": 2}'`
  label a batch of videos, and `Workspace.autolabel_job` documents the video
  progress fields (`framesPlanned`, `framesSampled`, `videos`, ...). Needs a
  Roboflow API release with action-recognition Auto Label
  ([#585](https://github.com/roboflow/roboflow-python/pull/585)).
- `Project.autolabel(..., keypoint_confidence_threshold=0.75)` and
  `roboflow autolabel start --keypoint-confidence 0.75` set the lowest confidence
  a predicted keypoint needs to be saved as visible when a keypoint-detection
  project is labeled with a trained keypoint model. Points below it are saved as
  not visible; omitted, the server default (0.6) applies
  ([#571](https://github.com/roboflow/roboflow-python/pull/571)).
- `Project.autolabel(..., existing_annotations=...)` and
  `roboflow autolabel start --existing-annotations ...` choose what a job does
  with annotations already on the batch images: `"replace"` (the default)
  removes them, `"preserve"` keeps them and adds every prediction, and
  `"merge"` keeps them and adds only the predictions that don't overlap an
  existing annotation of the same class (IoU of at least 0.5), so objects that
  are already labeled aren't duplicated
  ([#570](https://github.com/roboflow/roboflow-python/pull/570)).

### Deprecated

- `Project.autolabel(..., preserve_existing_annotations=True)` still works but
  warns; use `existing_annotations="preserve"`. `--preserve-existing` is now a
  hidden alias of `--existing-annotations preserve`
  ([#570](https://github.com/roboflow/roboflow-python/pull/570)).

### Removed

- Custom model weight uploads no longer support YOLOv5, YOLOv7, YOLOv9, or
  YOLOv10. Existing models remain available for inference, and YOLO dataset
  formats remain supported ([#572](https://github.com/roboflow/roboflow-python/pull/572)).

### Fixed

- `TrainedModel.download()` saves the file as `weights` plus the extension of
  the artifact that the API serves, for example `weights.onnx`. Before, it
  always used `weights.pt`
  ([#582](https://github.com/roboflow/roboflow-python/pull/582)).
- Folder uploads (`upload_dataset()` and `roboflow image upload <folder>`) skip
  a CSV with fewer than six columns, such as a table of image metadata, with a
  warning. Before, its rows were sent as the annotation of every image they
  named, which failed the save, even when the folder's annotation CSV also
  listed the image ([#583](https://github.com/roboflow/roboflow-python/pull/583)).

## 1.7.3

### Added

- `roboflow api-key roll <key_id>` revokes an API key and creates its replacement
  in one step, printing the new secret once. `--rotation-due-at` and `--owner`
  (repeatable) set the replacement's rotation schedule; omitted, the old key's
  schedule carries over. A protected key returns exit code 1 with a hint, like
  `revoke`; a key that was already rolled or revoked is not found (exit code 3)
  ([#566](https://github.com/roboflow/roboflow-python/pull/566)).
- `roboflow api-key create` and `update` accept `--rotation-due-at` and `--owner`
  (repeatable) to set a key's rotation schedule; `update` also takes
  `--clear-rotation-due-at` and `--clear-owners`
  ([#566](https://github.com/roboflow/roboflow-python/pull/566)).

## 1.7.2

### Fixed

- `upload_dataset(..., annotation_overwrite=True)` and
  `roboflow image upload ./dir --annotation-overwrite` now replace annotations
  on duplicate images outside the zip flow too, and `roboflow upload` accepts
  `--annotation-overwrite`. A duplicate whose annotations the API kept now logs
  `annotations = kept existing` instead of a misleading warning
  ([#552](https://github.com/roboflow/roboflow-python/pull/552)).
- `Project.search` raises `RoboflowError` with the API's message and status
  code instead of `KeyError: 'results'`
  ([#556](https://github.com/roboflow/roboflow-python/pull/556)).
- `Prediction.save()` no longer crashes on object-detection, keypoint,
  classification and semantic-segmentation predictions, or on hosted
  `https://` images ([#560](https://github.com/roboflow/roboflow-python/pull/560)).
- Failed annotation saves during upload are retried
  ([#558](https://github.com/roboflow/roboflow-python/pull/558)).

### Changed

- Image uploads and annotation saves reuse connections (one session per
  worker thread) instead of a new TCP + TLS handshake per request
  ([#558](https://github.com/roboflow/roboflow-python/pull/558)).
- Every SDK and CLI request sends `User-Agent: roboflow-python/<version>`
  ([#559](https://github.com/roboflow/roboflow-python/pull/559)).
- Auto-label docstring examples use `gemini-3-8-flash-boxes`
  ([#557](https://github.com/roboflow/roboflow-python/pull/557)).

## 1.7.1

### Added

- Native Action Recognition video in the CLI
  ([#544](https://github.com/roboflow/roboflow-python/pull/544)):
  - `roboflow video upload` streams the original MP4/MOV bytes unchanged and
    reports the canonical video ID. It waits for processing by default;
    `--no-wait` returns once the bytes are stored.
  - `roboflow video upload-status` reads or waits for ingestion state.
  - `roboflow video annotate` sends one complete `roboflow-video-coco` document
    unchanged, so native frame indices, PTS and rational time bases are kept.
    It supports `--overwrite`, `-s/--split` and
    `--add-to-dataset/--no-add-to-dataset`.
  - Errors follow the CLI exit-code contract: `2` for a rejected API key, `3`
    for an unknown project or video, `1` otherwise. See the
    [CLI quickstart](CLI-COMMANDS.md#native-video-upload-and-segment-annotation).
- `Project.annotate_video_segments(video_id, document, ...)` submits video
  segment annotations from Python
  ([#534](https://github.com/roboflow/roboflow-python/pull/534)). Identical
  re-submits succeed; different segments require `overwrite=True`.
- Search can select media types
  ([#542](https://github.com/roboflow/roboflow-python/pull/542)). Pass
  `media_types=["video"]` or `["image", "video"]` in the SDK, or
  `--media-types` in `roboflow search` and `roboflow image search`. Every hit
  carries `mediaType`; video hits add a signed `videoUrl` when `url` is
  requested. Omitting it keeps the image-only default.

### Changed

- JSON usage errors keep the option name, e.g.
  `Invalid value for '--poll-interval': ...`.
- NumPy is no longer capped below 2.4 at runtime
  ([#519](https://github.com/roboflow/roboflow-python/pull/519)).

## 1.7.0

### Added

- Workflow Evals in the SDK and CLI
  ([#540](https://github.com/roboflow/roboflow-python/pull/540)):
  - `rf.workspace().workflow_evals()` provides access to evaluations, specs,
    datasets and cases, bindings, preparation, runs, exports, embeddings,
    evaluator discovery, schemas, and agent resources.
  - Helpers support case asset uploads, streamed AI drafting, confirmed deletion,
    and bounded polling for runs and exports.
  - `roboflow workflow-eval ...` exposes the same operations. Request bodies
    accept inline JSON, files, or stdin; `--json` returns structured output and
    errors. Destructive commands request confirmation unless `--yes` is passed.
  - Requires Workflow Evals access in the workspace and the corresponding
    `workflow-evals:*` API-key scopes. See the
    [CLI quickstart](CLI-COMMANDS.md#evaluate-workflows-workflow-evals).

## 1.6.1

### Added

- Native Action Recognition video uploads with `Project.upload_video`
  ([#535](https://github.com/roboflow/roboflow-python/pull/535)). Upload original
  MP4/MOV bytes with batch, tags, metadata, and split; read processing state
  with `get_video_upload_status` or use bounded polling with
  `wait_for_video_upload` / `upload_video(..., wait=True)`. Use the final
  `uploaded` response's `videoId`: deduplication can change the canonical
  Source ID and return `resolvedBatch: null`. See the
  [public upload example](docs/core/project.md#upload-a-native-action-recognition-video).

### Fixed

- CLI project creation honors `--api-key` and the selected workspace's stored
  credentials ([#536](https://github.com/roboflow/roboflow-python/pull/536)).
- `roboflow train start --type cosmos3-edge` returns a `trainingId`
  through the v2 training API even without a custom recipe
  ([#537](https://github.com/roboflow/roboflow-python/pull/537)).

## 1.6.0

### Added

- EU region selection for the SDK and CLI
  ([#513](https://github.com/roboflow/roboflow-python/pull/513)):
  - `ROBOFLOW_REGION=us|eu` (case-insensitive) selects the platform; an
    environment value takes precedence over the saved region.
  - `roboflow auth login --region eu` authenticates against the EU
    data-residency platform and records the credentials' region.
  - `roboflow auth set-region <us|eu>` saves the region; `roboflow auth status`
    reports the region and environment.
  - Explicit per-URL settings such as `API_URL` still take precedence over the
    region. Hosted semantic segmentation has no EU deployment and raises an
    error in the EU region instead of sending images to the US.
- `project create --type action-recognition` in the CLI
  ([#532](https://github.com/roboflow/roboflow-python/pull/532)). Requires a
  Roboflow platform release that accepts the type; older releases answer
  HTTP 422 and the CLI adds a hint.
- Action Recognition training from the SDK
  ([#533](https://github.com/roboflow/roboflow-python/pull/533)):
  `Version.create_training(model_type="cosmos3-edge", ...)` ensures the
  `video-coco` export and returns a `Training` handle. `Version.train()` is
  unchanged.
- `add_to_dataset` on `Project.single_upload` / `Project.save_annotation`
  ([#531](https://github.com/roboflow/roboflow-python/pull/531)). Pass
  `False` to store an annotation without moving the image out of its batch
  into the Dataset. The default (`None`) keeps the API's current behavior.

## 1.5.1

### Added

- Model evaluation comparison for a dataset version
  ([#529](https://github.com/roboflow/roboflow-python/pull/529)):
  - `Workspace.compare_model_evaluations(project, version, frontier_metric=None)`
    — compare test-set accuracy and median latency, including Pareto frontier
    membership and reasons models are excluded.
  - `roboflow --workspace <workspace> eval compare --project <project> --version <N>`
    — display the comparison as a table; use `--json` for the public API response.
    Use `--frontier-metric` to choose the metric for frontier membership.
  - Both surfaces read existing results without starting evaluations.

### Changed

- All `roboflow eval` commands now return exit code `2` for HTTP 401/403
  access errors (previously `1`).

## 1.5.0

### Added

- Hosted auto-label support, matching the Roboflow MCP tools:
  - `Workspace.autolabel_models()` — list the foundation-model catalog
    (`gpt-6-astra-boxes`, `sam3-rle`, `gemini-boxes`, ...) with availability,
    guidance and credits per image.
  - `Project.autolabel_preview(model, image, ontology=...)` — free single-image
    preview to compare models before starting a job. `image` accepts an HTTPS
    URL, a local file path or a base64 string.
  - `Project.autolabel(batch_id, model, model_type="foundational" | "roboflow", ...)`
    — start a job over a batch; returns `{jobId, annotationJobId}`. The
    `ontology` is keyed by prompt (`{"kitten": "cat", "tabby": "cat"}`), so
    several prompts can share one output class. `preserve_existing_annotations=True`
    keeps annotations already on the images (the server default replaces them).
  - `Project.autolabel_job(job_id)` / `Workspace.autolabel_job(job_id)` — poll
    per-subjob progress.
  - `roboflow autolabel models | preview | start | job` CLI commands.
    `start --preserve-existing` mirrors the SDK flag; `job -p ws/project`
    resolves the workspace the same way `start` does.

### Changed

- HEIC/HEIF decoding is an optional extra: `pip install "roboflow[heic]"`
  installs `pillow-heif>=1.7.0`, and `import roboflow` registers its Pillow
  opener when it is installed. The default install no longer depends on
  `pi-heif`, which is discontinued upstream: its final release, 1.4.0, bundles
  libheif 1.23.0, which is affected by the security advisories fixed in libheif
  1.23.2 and 1.23.3 (including CVE-2026-84383). `roboflow` no longer registers
  `pi-heif` even when it is still installed.
  - Uploads and `Project.check_valid_image()` handle HEIC without the extra.
    Decoding a local HEIC file, for example with `model.predict("photo.heic")`,
    needs it.
  - The extra is opt-in because pillow-heif's binary wheels bundle the x265
    encoder, which makes them GPL-2.0 (#398).

## 1.4.1

### Added

- Custom train recipes on v2 trainings
  ([#510](https://github.com/roboflow/roboflow-python/pull/510)):
  - `Version.describe_train_recipe(model_type)` — fetch the tunable
    hyperparameter schema, allowed online augmentation/preprocessing steps,
    and a ready-to-edit recipe `template` for a model type.
  - `train_recipe` on `Version.create_training(...)` —
    pass an edited `describe_train_recipe` template for custom
    hyperparameters/online augmentation (the server dense-fills omitted
    defaults). A top-level `epochs` is folded into the recipe's
    hyperparameters (the server resolves recipe epochs ahead of the body
    value). `train_recipe` requires `model_type` — recipes are minted per
    model type, and without one the platform would train the project's
    default architecture.
  - `roboflow train recipe -p <project> -v <N> -m <model_type>` — print the
    recipe schema and template as JSON.
  - `roboflow train start --train-recipe '<json>'` — create the training
    through the v2 API and print the new `trainingId`. Accepts inline JSON
    or a curl-style file reference (`--train-recipe @train_recipe.json`).

## 1.4.0

### Added — Support for multiple models per version

A dataset version can now own many trainings, and a training can produce many
models (e.g. a NAS sweep). New object types expose this:

**SDK (`roboflow/core/training.py`, `roboflow/core/version.py`):**
- `Version.trainings()` — list the version's training runs as `Training` objects.
- `Version.models()` — every trained model for the version (the union across its
  trainings), as `TrainedModel` objects. This is now the canonical way to get a
  version's models.
- `Version.create_training(speed=, model_type=, checkpoint=, epochs=)` — launch a
  run without blocking, returning a `Training`.
- `Training` — `.models`, `.refresh()`, `.cancel()`, `.stop()`, plus
  `.training_id` / `.status` / `.model_type`.
- `TrainedModel` — `.predict()`, `.predict_video()`, `.download()`, plus
  `.model_id` / `.model_type` / `.metrics`. A `TrainedModel` does everything the
  old `version.model` could; you just reach it through `version.models()`.

**Adapters (`roboflow/adapters/rfapi.py`):** v2 trainings endpoints —
`list_trainings_for_version`, `get_training`, `create_training_v2`,
`cancel_training_v2`, `stop_training_v2`, `get_model_weights_url`.

### Added

- `workspace.update_image_metadata()` and `workspace.batch_update_image_metadata()`
  (plus a `project.update_image_metadata()` convenience alias) — public SDK
  wrappers for updating metadata and tags on existing images, previously only
  reachable via the internal `rfapi` adapter or the CLI. The batch method
  accepts `wait=True` to poll the async task until completion and return
  per-image results.
- Upload raw rf-detr PyTorch-Lightning checkpoints (e.g. `checkpoint_best_ema.pth`):
  `upload_model` detects them and rebuilds a deploy-ready bundle via rf-detr's
  `export_for_roboflow` (requires `rfdetr>=1.8.0`)
  ([#488](https://github.com/roboflow/roboflow-python/pull/488))

### Changed

- Keypoint detection inference now reports its prediction type correctly
  (previously mislabeled as classification), fixing rendering/plotting of
  keypoint predictions.

### Deprecated

- `version.model` (the singular attribute) is deprecated and emits a
  `DeprecationWarning`. It cannot represent a version with multiple models;
  use `version.models()` instead.

## 1.3.11

### Added

- `roboflow api-key` CLI command group and SDK methods to create, list, get,
  update, protect, and revoke workspace API keys — including scoped keys, folder
  restrictions, and custom metadata (scoping/metadata require the Advanced API
  Keys plan feature).

## 1.3.10

### Added

- Weight upload support for yolo26-sem semantic segmentation models via
  `version.deploy()` and `workspace.deploy_model()`

## 1.3.9

### Added — Model evaluations SDK & CLI

Wraps the public `/{workspace}/model-evals` REST surface
([roboflow/roboflow#11636](https://github.com/roboflow/roboflow/pull/11636))
so users can read evaluation results — mAP, confidence sweep, per-class
performance, confusion matrix, vector clusters, per-image stats,
recommendations — from Python and from the CLI without hitting the API
directly. Companion docs:
[roboflow-dev-reference#18](https://github.com/roboflow/roboflow-dev-reference/pull/18).

**SDK (`roboflow/core/model_eval.py`):**
- `Workspace.evals(project=None, version=None, model=None, status=None, limit=None)` — list evals as `ModelEval` instances pre-populated with metadata from the list response.
- `Workspace.eval(eval_id)` — fetch a single eval (returns a `ModelEval` with `.summary` populated when status is `done`).
- `ModelEval.refresh()` — re-fetch the eval header.
- `ModelEval.map_results()`, `.confidence_sweep()`, `.performance_by_class(split=None)`, `.confusion_matrix(split=None, confidence=None)`, `.vector_analysis(confidence=None)`, `.image_predictions(split=None, confidence=None, limit=None, offset=None)`, `.recommendations()` — one method per panel; each returns the raw JSON dict.

**CLI (`roboflow/cli/handlers/eval.py`):**
- `roboflow eval list [--project P] [--version V] [--model M] [--status S] [--limit N]`
- `roboflow eval get <eval_id>`
- `roboflow eval map-results <eval_id>`
- `roboflow eval confidence-sweep <eval_id>`
- `roboflow eval performance-by-class <eval_id> [--split S]`
- `roboflow eval confusion-matrix <eval_id> [--split S] [--confidence N]`
- `roboflow eval vector-analysis <eval_id> [--confidence N]`
- `roboflow eval image-predictions <eval_id> [--split S] [--confidence N] [--limit N] [--offset N]`
- `roboflow eval recommendations <eval_id>`

Exit codes are stable per error class so shell scripts and AI agents can
react without parsing message strings: `3` for `model_eval_not_found`
(404), `4` for `model_eval_not_done` (409), `5` for `invalid_split` /
`invalid_confidence` (400). Every command supports `--json` for
structured output.

**Low-level (`roboflow.adapters.rfapi`):**
- `list_model_evals`, `get_model_eval`, `get_model_eval_map_results`, `get_model_eval_confidence_sweep`, `get_model_eval_performance_by_class`, `get_model_eval_confusion_matrix`, `get_model_eval_vector_analysis`, `get_model_eval_image_predictions`, `get_model_eval_recommendations`.
- New typed exceptions `ModelEvalNotFoundError`, `ModelEvalNotDoneError`, `InvalidSplitError`, `InvalidConfidenceError` (all subclasses of `RoboflowError`) so callers can distinguish "eval doesn't exist" from "eval still running" from "bad argument" without parsing strings.

The endpoints require the `model-eval:read` scope. The base URL is
configurable via `API_URL` (set to `https://localapi.roboflow.one` to
test against a local API server).

### Fixed
- rf-detr model upload: accept checkpoints whose `args` is a plain dict (e.g. EMA checkpoints) when extracting class names, instead of raising `TypeError` from `vars()`.

### Changed
- Pin `typer<0.26` and declare `click` explicitly: typer 0.26 vendors its own click and drops the external dependency, which broke the CLI and its type checks.

## 1.3.7

### Added — Soft-delete / Trash support

Mirrors the soft-delete and Trash features added to the Roboflow web app
([roboflow/roboflow#11131](https://github.com/roboflow/roboflow/pull/11131)).
Deleting a project, version, or workflow now moves it to Trash with a
30-day retention window (and cancels any in-flight training jobs); items
can be restored within that window. Companion docs:
[roboflow-dev-reference#5](https://github.com/roboflow/roboflow-dev-reference/pull/5).

**SDK (`roboflow/`):**
- `Project.delete()` / `Project.restore()` — soft-delete and restore by slug.
- `Version.delete()` / `Version.restore()` — same shape on a version handle.
- `Workspace.trash()` — list everything currently in a workspace's Trash, grouped by `projects` / `versions` / `workflows`.
- `Workspace.restore_from_trash(item_type, item_id, parent_id=None)` — restore an item by id when you don't have a live SDK handle (or for workflows, which don't have a first-class object yet).

**CLI (`roboflow/cli/`):**
- `roboflow project delete` / `roboflow project restore`
- `roboflow version delete` / `roboflow version restore`
- `roboflow workflow delete` / `roboflow workflow restore`
- `roboflow trash list`

Destructive commands prompt for confirmation interactively and accept
`--yes` / `-y` for scripted use. Every command supports `--json` for
structured output and emits actionable error hints with stable exit codes.

**Low-level (`roboflow.adapters.rfapi`):**
- `delete_project`, `delete_version`, `delete_workflow`, `list_trash`, `restore_trash_item`.
- `RoboflowError` messages now extract the `error` field from JSON response bodies (e.g. "Not authorized to view trash") instead of the raw response text.

**Permanent deletion is intentionally web-UI-only.** Emptying Trash or
immediately deleting a single Trash item destroys data irrecoverably, so
those actions are not exposed on the SDK or CLI — they live only in the
Roboflow app's Trash view, which has an explicit confirmation dialog.
Items left in Trash are cleaned up automatically after 30 days.

### Fixed — Workflows created via SDK/CLI now execute successfully

`Workspace.create_workflow()` and `roboflow workflow create --definition`
auto-wrap bare workflow definitions in `{"specification": ...}` before
POSTing to the backend, matching what the web app does
([#460](https://github.com/roboflow/roboflow-python/pull/460)). Previously,
the user-facing flat shape (`{version, inputs, steps, outputs}`) was sent
verbatim, so `POST /infer/workflows/...` against the resulting workflow
returned `HTTP 502` with `MalformedWorkflowResponseError: Workflow
specification not found in Roboflow API response`.

Workflows already wrapped (top-level `specification` key) are passed
through unchanged. Non-workflow dicts and non-JSON strings are also
passed through verbatim so custom payloads aren't second-guessed.

> **Note:** workflows that were stored with the bare shape *before* this
> fix will still 502 until re-saved. Run `roboflow workflow update
> <url> --definition <file>` once per affected workflow to migrate.

### Changed — Image upload no longer re-encodes images

`upload_image` now uploads original image bytes instead of re-encoding to
JPEG client-side ([#464](https://github.com/roboflow/roboflow-python/pull/464)).

### Backward compatibility

Purely additive on the public API surface. The new endpoints require
`project:update`, `version:update`, or `workflow:update` scopes — most
existing keys already have these.

## 1.1.50

- Added support for Palligema2 model uploads via `upload_model` command with the following model types:
  - `paligemma2-3b-pt-224`
  - `paligemma2-3b-pt-448`
  - `paligemma2-3b-pt-896`
