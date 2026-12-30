:::roboflow.core.workspace

## List projects and dataset versions

Use `workspace.projects()` for a list of project ID strings. To read each
project's name and type as well, iterate over `workspace.project_list`.

```python
for project_info in workspace.project_list:
    print(project_info["id"], project_info["name"], project_info["type"])
```

To read version metadata for a project, use `get_version_information()`.

```python
project = workspace.project("PROJECT_SLUG")
for version_info in project.get_version_information():
    print(version_info["id"])
```

`workspace.list_projects()` and `project.list_versions()` print their listings
and return `None`.

## Search Workflow Eval Dataset Cases

```python
evals = workspace.workflow_evals()
query = {"groundTruth": {"output": "boxes", "className": "car", "count": {"min": 1}}}
cursor = None
while True:
    page = evals.search_dataset("DATASET_ID", query=query, limit=24, cursor=cursor)
    for case in page["items"]:
        print(case["id"], case["name"])
    cursor = page.get("nextCursor")
    if not cursor:
        break
```

`query` also accepts `semantic`, Source `filename`, `tags`, `width`/`height` ranges,
and ground-truth `state`, `slices`, `sliceMatch` and exact `scalar: {output, value}`.
Source and semantic filters require `image:read` in addition to `workflow-evals:read`
and only match Cases backed by platform Sources. Ground-truth filters also cover
artifact-only Cases. Class/count filters require an output name.

Pages include Dataset revisions, coverage counts and a possibly unknown (`None`)
`total`. Follow `nextCursor` even when `items` is empty, keeping the same query and
limit (1–48, default 24). On HTTP 409, restart without a cursor. Preview URLs expire.
This search does not execute a Workflow or create embeddings.

## Set Workflow parameters per Case

To list saved inputs and check Run readiness, use `roboflow` or `roboflow-slim` 1.9.0 or later.

For an Eval Dataset that declares an image input and an optional numeric `threshold` parameter,
import the same Source twice. The first Case uses the Workflow default. The second
overrides it. Only Source items accept `variant`, which defaults to 1.

```python
evals = workspace.workflow_evals()
items = [
    {"kind": "source", "sourceId": "SOURCE_ID"},
    {"kind": "source", "sourceId": "SOURCE_ID", "variant": 2, "inputs": {"threshold": 0.7}},
]
job = evals.import_cases("DATASET_ID", {"inputField": "image", "items": items})
```

Poll `evals.get_case_import("DATASET_ID", job["intakeId"])` until the import finishes.
Review and complete the ground truth for each Case. To edit parameters, read the
Case with `get_case`, then call `replace_case` with its current revision and the full
replacement body. Keep the image reference, ground truth, state, slices and evidence
you still need. Omit an optional parameter from `inputs` to revert to its Workflow default.

```python
page = evals.list_cases("DATASET_ID", include_inputs=True)
for case in page["items"]:
    print(case["name"], case["inputs"])

report = evals.get_run_readiness("EVAL_ID")
if not report["ready"]:
    print(report["message"], report["missingInputs"])
```

The list shows saved inputs. The engine resolves omitted defaults at execution.
The readiness check uses the Eval's saved Workflows and bindings and starts no Run.
