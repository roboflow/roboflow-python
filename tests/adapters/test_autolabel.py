"""HTTP contract tests for hosted auto-label adapters."""

import unittest
from unittest.mock import MagicMock, patch

from roboflow.adapters import rfapi


def _response(payload=None, status_code=200, text="error"):
    return MagicMock(status_code=status_code, text=text, json=lambda: payload or {"success": True})


class TestAutolabelAdapters(unittest.TestCase):
    @patch("roboflow.util.http.requests.get")
    def test_list_models_contract(self, mock_get):
        mock_get.return_value = _response({"models": []})

        self.assertEqual(rfapi.list_autolabel_models("key", "ws"), {"models": []})
        self.assertTrue(mock_get.call_args.args[0].endswith("/ws/autolabel/models"))
        self.assertEqual(mock_get.call_args.kwargs["params"], {"api_key": "key"})

    @patch("roboflow.util.http.requests.get")
    def test_get_job_contract(self, mock_get):
        mock_get.return_value = _response({"status": "running"})

        self.assertEqual(rfapi.get_autolabel_job("key", "ws", "job-1"), {"status": "running"})
        self.assertTrue(mock_get.call_args.args[0].endswith("/ws/autolabel/jobs/job-1"))
        self.assertEqual(mock_get.call_args.kwargs["params"], {"api_key": "key"})

    @patch("roboflow.util.http.requests.post")
    def test_preview_contract(self, mock_post):
        mock_post.return_value = _response({"predictions": []})
        image = {"type": "url", "value": "https://example.com/cat.jpg"}

        rfapi.preview_autolabel("key", "ws", "proj", model_type="sam3-rle", image=image)
        self.assertTrue(mock_post.call_args.args[0].endswith("/ws/proj/autolabel/preview"))
        self.assertEqual(mock_post.call_args.kwargs["params"], {"api_key": "key"})
        self.assertEqual(mock_post.call_args.kwargs["json"], {"modelType": "sam3-rle", "image": image})

        rfapi.preview_autolabel(
            "key",
            "ws",
            "proj",
            model_type="sam3-rle",
            image=image,
            ontology={"cat": "cat"},
            confidence_threshold=0.4,
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {"modelType": "sam3-rle", "image": image, "ontology": {"cat": "cat"}, "confidenceThreshold": 0.4},
        )

    @patch("roboflow.util.http.requests.post")
    def test_start_job_contract_omits_unset_fields(self, mock_post):
        mock_post.return_value = _response({"jobId": "job-1"})

        result = rfapi.start_autolabel_job("key", "ws", "proj", batch_id="batch-1", model_type="gpt-6-astra-boxes")
        self.assertEqual(result, {"jobId": "job-1"})
        self.assertTrue(mock_post.call_args.args[0].endswith("/ws/proj/autolabel"))
        self.assertEqual(mock_post.call_args.kwargs["params"], {"api_key": "key"})
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {"batchId": "batch-1", "modelType": "gpt-6-astra-boxes"},
        )

    @patch("roboflow.util.http.requests.post")
    def test_start_job_contract_full_payload(self, mock_post):
        mock_post.return_value = _response({"jobId": "job-1"})

        rfapi.start_autolabel_job(
            "key",
            "ws",
            "proj",
            batch_id="batch-1",
            model_type="custom_roboflow",
            ontology={"a cat": "cat"},
            num_images_to_label=10,
            default_confidence=0.5,
            confidence_thresholds={"cat": 0.6},
            run_nms=False,
            reviewer_email="reviewer@example.com",
            model_options={"modelId": "proj/3"},
            existing_annotations="merge",
            keypoint_confidence_threshold=0.7,
            size_filter={"minWidth": 20, "maxWidth": 400},
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "batchId": "batch-1",
                "modelType": "custom_roboflow",
                "ontology": {"a cat": "cat"},
                "numImagesToLabel": 10,
                "defaultConfidence": 0.5,
                "confidenceThresholds": {"cat": 0.6},
                "runNMS": False,
                "reviewerEmail": "reviewer@example.com",
                "modelOptions": {"modelId": "proj/3"},
                "preserveExistingAnnotations": True,
                "mergeExistingAnnotations": True,
                "keypointConfidenceThreshold": 0.7,
                "sizeFilter": {"minWidth": 20, "maxWidth": 400},
            },
        )

    @patch("roboflow.util.http.requests.post")
    def test_reference_examples_are_sent_as_image_ids(self, mock_post):
        mock_post.return_value = _response({"jobId": "job-1"})
        image = {"type": "url", "value": "https://example.com/cat.jpg"}

        rfapi.preview_autolabel(
            "key", "ws", "proj", model_type="gemini-4-argon-boxes", image=image, reference_examples=["img-1", "img-2"]
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "modelType": "gemini-4-argon-boxes",
                "image": image,
                "referenceExamples": [{"imageId": "img-1"}, {"imageId": "img-2"}],
            },
        )

        # One id on its own is one example, not one per character.
        rfapi.start_autolabel_job(
            "key", "ws", "proj", batch_id="batch-1", model_type="gemini-4-argon-boxes", reference_examples="img-1"
        )
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {"batchId": "batch-1", "modelType": "gemini-4-argon-boxes", "referenceExamples": [{"imageId": "img-1"}]},
        )

    @patch("roboflow.util.http.requests.post")
    def test_start_workflow_job_contract(self, mock_post):
        mock_post.return_value = _response({"jobId": "job-1"})

        rfapi.start_autolabel_job(
            "key",
            "ws",
            "proj",
            batch_id="batch-1",
            model_type="workflow",
            confidence_thresholds={"vehicle": 0.5},
            workflow_id="vehicle-detector",
            selected_output_name="predictions",
            image_input_name="frame",
            input_values={"confidence": 0.3},
            class_mapping={"car": "vehicle"},
        )
        # The start route requires workspaceName on a Workflow job; it is the route's own workspace.
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "batchId": "batch-1",
                "modelType": "workflow",
                "confidenceThresholds": {"vehicle": 0.5},
                "workflowId": "vehicle-detector",
                "workspaceName": "ws",
                "selectedOutputName": "predictions",
                "imageInputName": "frame",
                "inputValues": {"confidence": 0.3},
                "classMapping": {"car": "vehicle"},
            },
        )

    @patch("roboflow.util.http.requests.post")
    def test_unknown_existing_annotations_mode_is_rejected_before_the_request(self, mock_post):
        with self.assertRaises(ValueError):
            rfapi.start_autolabel_job(
                "key", "ws", "proj", batch_id="batch-1", model_type="sam3-rle", existing_annotations="keep"
            )
        mock_post.assert_not_called()

    @patch("roboflow.util.http.requests.post")
    def test_errors_raise_roboflow_error_with_status(self, mock_post):
        mock_post.return_value = _response({"error": {"message": "batch not found"}}, status_code=404)

        with self.assertRaises(rfapi.RoboflowError) as ctx:
            rfapi.start_autolabel_job("key", "ws", "proj", batch_id="missing", model_type="sam3-rle")
        self.assertEqual(str(ctx.exception), "batch not found")
        self.assertEqual(ctx.exception.status_code, 404)
