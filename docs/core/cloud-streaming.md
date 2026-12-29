# Cloud Streaming

Use `workspace.cloud_streaming` to run a Workflow or model on a live camera, consume JSON predictions and stop processing. Both `roboflow` and `roboflow-slim` include this client. No local Inference Server is required.

## Find a camera

Install or upgrade the SDK with `pip install --upgrade roboflow`. If you use the slim package, run `pip install --upgrade roboflow-slim` instead. The PyPI release of `roboflow` 1.7.5 does not include `workspace.cloud_streaming`. If the attribute is still missing after you upgrade, follow the [HTTP quickstart](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/quickstart#http-api).

Keep a workspace API key in `ROBOFLOW_API_KEY` on your server. The following example needs `video-inference-job:read`, `video-inference-job:create`, `workflow:read` and `model:infer`. Set `ROBOFLOW_REGION=eu` before importing the SDK for an EU workspace.

```python
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
streams = rf.workspace("YOUR_WORKSPACE").cloud_streaming
for source in streams.list_cloud_video_sources()["sources"]:
    print(source["id"], source["name"], source["status"])
```

Choose the ID of a connected camera. If there are none, [connect a camera](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/connect-a-source). For a network camera behind a firewall, use a Connector. For an internet-reachable camera, check `get_cloud_pull_capabilities()` and follow [Add cameras by URL](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/add-cameras-by-url) to construct the body for `create_cloud_pull_source(body)`. Wait for its connection test to succeed. Keep credentials out of logs.

## Preview a Workflow and read a prediction

**Processing uses credits.** The next example starts a bounded preview on the selected camera. Workflow sinks can run during a preview. Use a Workflow with appropriate outputs and review its side effects first. Replace the camera ID and the Workflow slug.

```python
import uuid

source_id = "YOUR_CAMERA_ID"
workflow = "YOUR_WORKFLOW_SLUG"
interface = streams.get_cloud_workflow_interface(workflow)
run_key = str(uuid.uuid4())
job = streams.create_cloud_video_job(
    source_id,
    {"workflowUrl": workflow, "purpose": "preview", "autoSize": True},
    idempotency_key=run_key,
)["job"]
job_id = job["id"]
try:
    print("Job", job_id, job["state"])
    for event in streams.iter_live_results(job_id):
        if event["type"] == "gap":
            print("Missed sequences", event["fromSeq"], event["toSeq"])
            continue
        print(event["seq"], event["result"]["outputs"])
        break
finally:
    streams.cancel_cloud_video_job(job_id)
```

A job can queue or wait for a camera. Inspect `streams.get_cloud_video_job(job_id)["job"]` for state. The iterator blocks until a result, gap, error or end. Stop the script with Ctrl+C to run the cleanup if no results arrive. Confirm cancellation in the Web App if the network fails. Use a new key for each intentional job. Reuse the original key, body and credential after an uncertain start. The SDK generates a new key for each call when omitted.

## Live results and video

- `iter_live_results(job_id, after=last_seq)` reads recent results over HTTPS from the subscription's polling feed. It refreshes expired grants, resets sequence numbers on execution changes and signals missed results with a gap. A restart can reuse sequence numbers. The iterator follows a successor job reported by the platform and resets its cursor.
- For video, select an image output from the Workflow interface, call `watch_cloud_video_job(job_id, {"output": "YOUR_IMAGE_OUTPUT"})` on a running job and open its `whepUrl` with a WHEP player. Renew every 30 seconds. Keep grants and URLs private. For a temporary WHIP source, renew the separate owner lease with `hold_cloud_preview_job(job_id)` at least once per minute.
- For continuous processing, choose `"purpose": "deployment"` on a persistent camera. Closing the viewer or exiting Python leaves the job running and billable. Call `cancel_cloud_video_job(job_id)` explicitly to stop.

### Read live results over a WebSocket

Use this when you want JSON results pushed to your application. Install the optional client with `pip install "websockets>=14"`. Set `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE` (workspace URL slug) and `ROBOFLOW_JOB_ID` for an **already running** job. The preview above cancels its job when it exits.

A single-camera job returns outputs directly in `result`. A multi-camera job returns one entry per camera in `result["sources"]`. The example prints each camera's ID and outputs, skipping cameras that had no new frame in that pass.

This example opens one connection. It uses the workspace key to request a grant and sends only the short-lived results token to the processor. Keep the token and feed URL private.

```python
import json
import os
from urllib.parse import urlsplit

from roboflow import Roboflow
from websockets.sync.client import connect

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
streams = rf.workspace(os.environ["ROBOFLOW_WORKSPACE"]).cloud_streaming
job_id = os.environ["ROBOFLOW_JOB_ID"]
grant = streams.subscribe_cloud_video_job_results(job_id)

if grant["ended"]:
    print("Job ended. Successor job ID:", grant.get("successorJobId"))
elif "retryAfterSeconds" in grant:
    print("Subscribe again in", grant["retryAfterSeconds"], "seconds")
else:
    url = urlsplit(grant["eventsUrl"])
    if url.scheme != "wss" or not url.hostname or url.username is not None:
        raise ValueError("Expected a secure results WebSocket")

    headers = {"Authorization": f"Bearer {grant['accessToken']}"}
    with connect(grant["eventsUrl"], additional_headers=headers) as feed:
        for message in feed:
            event = json.loads(message)
            if event["type"] == "result":
                result = event["result"]
                if "sources" in result:
                    for source in result["sources"]:
                        if source is not None:
                            print(event["seq"], source["sourceId"], source["outputs"])
                else:
                    print(event["seq"], result["outputs"])
            elif event["type"] == "gap":
                print("Missed sequences", event["fromSeq"], event["toSeq"])
            elif event["type"] == "end":
                print("Feed ended", event["reason"])
                break
```

Press Ctrl+C to disconnect. The job keeps running. Images appear as `image_ref` placeholders in JSON. Use the video grant above for playback.

For continuous consumption, subscribe again after any disconnect, even if no `end` message arrived. Follow `successorJobId` when present. Resume with `after` set to the last received sequence only for the same job and execution generation. Reset it on replacement or restart. See [Live Results](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/live-results) for backoff and replay limits. Use a Workflow sink for durable storage.

## Groups, schedules and recordings

To run multiple cameras together, choose live cameras that belong to your workspace. Shared public cameras, uploaded video files and temporary camera sessions are ineligible, even if they appear in `list_cloud_video_sources()`. A group job processes cameras in group order. Review [multi-camera billing and limits](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/multi-camera-quickstart) before starting it.

To schedule an existing deployment, pass a schedule object. Passing `{"schedule": None}` removes the schedule and allows continuous processing.

```python
streams.set_cloud_video_job_schedule("DEPLOYMENT_JOB_ID", {
    "schedule": {
        "timezone": "America/Chicago",
        "windows": [{"days": [1, 2, 3, 4, 5], "start": "08:00", "end": "18:00"}],
    },
})
```

To save raw video, call `create_cloud_source_recording(source_id, {"durationSeconds": 60})`. This records the camera to the Asset Library independently of any Workflow job. To list existing clips, use `list_cloud_source_recordings(source_id)`.

## Troubleshooting and migration

Catch `CloudStreamingError` from `roboflow.adapters.cloud_streaming` and inspect `status_code`. Check credentials and scopes for 401 or 403, verify workspace and resource IDs for 404, and back off for 429. Avoid blind retries of writes.

The hosted Serverless Video Streaming API is deprecated. Replace its client-managed session with a registered source and job. Map JSON callbacks to the results iterator and video callbacks to a watch grant. Use [Cloud Jobs](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-jobs) for asynchronous processing of stored files.

## Client reference

Use the request fields and response objects from the [Cloud Streaming HTTP API](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming#http-api). Pass path IDs separately and use the API's original field names inside each body dictionary.

::: roboflow.core.cloud_streaming.CloudStreamingClient
