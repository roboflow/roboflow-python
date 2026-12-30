# Synthetic data generation

Use `project.synthetic_batches` to estimate a batch, review previews, approve the batch and follow its progress. **Previews, corrections, retries and generation can consume credits.** Review the quote before requesting a preview. Keep prompt files, task results and signed preview URLs private.

## Estimate a batch

Use image IDs from the project. Include any numbered reference images in `imageIds` too. Use `imageIds: []` to let the service plan from your prompt. The estimate returns a quote and may include example images, annotation options and scenes with selectable objects.

```python
import os
import uuid

from roboflow import Roboflow
from roboflow.core.synthetic_batches import SyntheticRecipe, SyntheticSelection

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")
batches = project.synthetic_batches
selection: SyntheticSelection = {"imageIds": ["YOUR_IMAGE_ID"]}
quote = batches.estimate(selection)
print(quote["creditsPerImage"], quote.get("reviewCreditsPerImage"))
```

If you specify a `renderer`, use the same settings in the estimate and recipe. To inspect a mask, pick a scene from `quote["scenes"]` and call `batches.mask(selection, quote_id=quote["quoteId"], image_id=scene["imageId"], index=0)` for its first box. The response includes a `matte` data URL.

## Preview and review

Create a UUID once for each new recipe. Save the recipe and original file bytes before submitting the request so you can recover from a lost response. The count includes the previews.

```python
recipe: SyntheticRecipe = {
    **selection,
    "prompt": "Show this street in heavy rain at dusk. Preserve the camera angle.",
    "count": 8,
    "quoteId": quote["quoteId"],
    "requestId": str(uuid.uuid4()),
}
response = batches.preview(recipe)
if "taskId" not in response:
    if "clarification" in response:
        print("Clarify", response["clarification"])
    proposals = response.get("variants", response.get("options", []))
    for proposal in proposals:
        print(proposal["name"], proposal["count"])
    raise SystemExit("Review the proposed outcomes before requesting another preview.")


def result_of(task_id):
    task = batches.wait(task_id)
    if task["status"] == "failed":
        raise RuntimeError(task.get("error", "Generation failed"))
    return task["result"]


preview = result_of(response["taskId"])
for index, sample in enumerate(preview["samples"]):
    print(index, sample["status"], sample.get("reason", ""))
```

Inspect each available `sample["url"]` privately, along with the proposed labels, expiry and any updated costs. A mixed batch may return `variants` and an optional `mixTitle` before rendering. Review the proposed counts and instructions, then include the approved fields in a new recipe. A `clarification` asks you to refine the prompt or select reference options. Set `propose_variants=False` to request a single outcome directly.

- To reference a project image in your prompt, add `{"imageId": "IMAGE_ID", "number": 1}` to `selection["references"]` before estimating, include its ID in `imageIds` and mention `@source1`.
- To reference a local image, mention `@file1` and pass `files=["example.jpg"]`. Supply the same ordered list to `preview`, `correct`, `start` and `keep`. Use up to four single-frame JPEG, PNG or WebP images, each at most 768 KiB. Paths and raw bytes are supported.
- To change one preview, call `batches.correct(recipe, index=0, instructions="Keep the road markings visible")`. Wait for its task and inspect the result before choosing it. For another paid correction of the same slot, pass `round=2` and then increment the round for each subsequent attempt.

## Approve and track

Only run this step after approving the images and cost. By default the service saves accepted previews and generates the remaining images. Pass `choices=[{"index": 0, "corrected": True}]` to use the first correction of preview zero, adding `"round": 2` for its second correction. You can also omit an accepted preview with `{"index": 0, "corrected": False, "omit": True}` or supply `labels` to relabel a preview annotation.

```python
started = batches.start(recipe, approved=True)
batch = result_of(started["taskId"])
print(batch["batchId"])
state = batches.resume(recipe["requestId"])
print(state["batch"]["saved"], len(state.get("pending", [])))
```

The start task can complete while generation is still running. Call `resume` again to refresh `batch`, `items` and `pending`. Inspect a single task with `status(task_id)`, or pass an `on_update` callback to `wait` for progress. For a failed or rejected slot beyond the previews, use `correct(recipe, index=slot)` to request a paid retry. After review, use `keep(recipe, index=slot, corrected=True)` to save the correction, or `corrected=False` to save an available flagged original. Both return task IDs.

A polling timeout leaves the task running. If a submission response is lost, replay only the identical operation with the same credential, request ID, recipe, files, choices and correction round. Changing the request ID or round can start new billable work.

::: roboflow.core.synthetic_batches.SyntheticBatches
