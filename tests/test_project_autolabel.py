"""Public Project and Workspace wrapper coverage for hosted auto-label."""

from unittest.mock import patch

from tests import PROJECT_NAME, WORKSPACE_NAME, RoboflowTest


class TestProjectAutolabel(RoboflowTest):
    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_autolabel_foundational_passes_model_as_is(self, mock_start):
        result = self.project.autolabel(
            "batch-1",
            "gpt-6-astra-boxes",
            ontology={"a cat": "cat"},
            num_images=5,
            confidence=0.4,
            reviewer_email="reviewer@example.com",
        )

        self.assertEqual(result, {"jobId": "job-1"})
        mock_start.assert_called_once_with(
            self.rf.api_key,
            WORKSPACE_NAME,
            PROJECT_NAME,
            batch_id="batch-1",
            model_type="gpt-6-astra-boxes",
            ontology={"a cat": "cat"},
            num_images_to_label=5,
            default_confidence=0.4,
            confidence_thresholds=None,
            run_nms=None,
            reviewer_email="reviewer@example.com",
            model_options=None,
            existing_annotations=None,
            keypoint_confidence_threshold=None,
            size_filter=None,
            reference_examples=None,
        )

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_autolabel_forwards_size_filter(self, mock_start):
        self.project.autolabel("batch-1", "gpt-6-2-sol-boxes", size_filter={"minWidth": 20, "maxHeight": 300})

        self.assertEqual(mock_start.call_args.kwargs["size_filter"], {"minWidth": 20, "maxHeight": 300})

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_autolabel_forwards_existing_annotations(self, mock_start):
        self.project.autolabel("batch-1", "sam3-rle", existing_annotations="merge")

        self.assertEqual(mock_start.call_args.kwargs["existing_annotations"], "merge")

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_deprecated_preserve_existing_annotations_still_preserves(self, mock_start):
        with self.assertWarnsRegex(DeprecationWarning, 'existing_annotations="preserve"'):
            self.project.autolabel("batch-1", "sam3-rle", preserve_existing_annotations=True)

        self.assertEqual(mock_start.call_args.kwargs["existing_annotations"], "preserve")

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_deprecated_preserve_false_points_to_replace(self, mock_start):
        with self.assertWarnsRegex(DeprecationWarning, 'existing_annotations="replace"'):
            self.project.autolabel("batch-1", "sam3-rle", preserve_existing_annotations=False)

        self.assertIsNone(mock_start.call_args.kwargs["existing_annotations"])

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_existing_annotations_wins_over_the_deprecated_flag(self, mock_start):
        with self.assertWarns(DeprecationWarning):
            self.project.autolabel(
                "batch-1", "sam3-rle", preserve_existing_annotations=True, existing_annotations="merge"
            )

        self.assertEqual(mock_start.call_args.kwargs["existing_annotations"], "merge")

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_autolabel_forwards_keypoint_confidence_threshold(self, mock_start):
        self.project.autolabel(
            "batch-1", "court-keypoints/2", model_type="roboflow", keypoint_confidence_threshold=0.75
        )

        self.assertEqual(mock_start.call_args.kwargs["model_type"], "custom_roboflow")
        self.assertEqual(mock_start.call_args.kwargs["keypoint_confidence_threshold"], 0.75)

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_autolabel_roboflow_model_is_sent_as_custom_roboflow(self, mock_start):
        self.project.autolabel("batch-1", "my-project/3", model_type="roboflow", model_options={"outputFormat": "rle"})

        kwargs = mock_start.call_args.kwargs
        self.assertEqual(kwargs["model_type"], "custom_roboflow")
        self.assertEqual(kwargs["model_options"], {"outputFormat": "rle", "modelId": "my-project/3"})

    def test_autolabel_rejects_unknown_model_type(self):
        with self.assertRaises(ValueError):
            self.project.autolabel("batch-1", "sam3-rle", model_type="hosted")

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_autolabel_workflow_sends_the_workflow_fields(self, mock_start):
        self.project.autolabel(
            "batch-1",
            "vehicle-detector",
            model_type="workflow",
            workflow_output="predictions",
            class_mapping={"car": "vehicle", "truck": "vehicle"},
            workflow_inputs={"confidence": 0.3},
            confidence=0.4,
            existing_annotations="merge",
        )

        mock_start.assert_called_once_with(
            self.rf.api_key,
            WORKSPACE_NAME,
            PROJECT_NAME,
            batch_id="batch-1",
            model_type="workflow",
            ontology=None,
            num_images_to_label=None,
            default_confidence=0.4,
            confidence_thresholds={"vehicle": 0.4},
            run_nms=None,
            reviewer_email=None,
            model_options=None,
            existing_annotations="merge",
            keypoint_confidence_threshold=None,
            size_filter=None,
            reference_examples=None,
            workflow_id="vehicle-detector",
            selected_output_name="predictions",
            image_input_name=None,
            input_values={"confidence": 0.3},
            class_mapping={"car": "vehicle", "truck": "vehicle"},
        )

    @patch("roboflow.adapters.rfapi.start_autolabel_job")
    def test_autolabel_workflow_without_a_class_mapping_is_refused_before_the_request(self, mock_start):
        with self.assertRaisesRegex(ValueError, "class_mapping"):
            self.project.autolabel("batch-1", "vehicle-detector", model_type="workflow", workflow_output="predictions")
        mock_start.assert_not_called()

    @patch("roboflow.adapters.rfapi.preview_autolabel", return_value={"predictions": []})
    def test_autolabel_preview_builds_image_payload(self, mock_preview):
        result = self.project.autolabel_preview(
            "sam3-rle",
            "https://example.com/cat.jpg",
            ontology=["cat"],
            confidence_threshold=0.3,
        )

        self.assertEqual(result, {"predictions": []})
        mock_preview.assert_called_once_with(
            self.rf.api_key,
            WORKSPACE_NAME,
            PROJECT_NAME,
            model_type="sam3-rle",
            image={"type": "url", "value": "https://example.com/cat.jpg"},
            ontology={"cat": "cat"},
            confidence_threshold=0.3,
            reference_examples=None,
        )

    @patch("roboflow.adapters.rfapi.preview_autolabel", return_value={"predictions": []})
    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    def test_autolabel_forwards_reference_examples(self, mock_start, mock_preview):
        examples = ["image-1", "image-2"]
        self.project.autolabel_preview(
            "gemini-4-argon-boxes", "https://example.com/cat.jpg", reference_examples=examples
        )
        self.project.autolabel("batch-1", "gemini-4-argon-boxes", reference_examples=examples)

        self.assertEqual(mock_preview.call_args.kwargs["reference_examples"], examples)
        self.assertEqual(mock_start.call_args.kwargs["reference_examples"], examples)

    @patch("roboflow.adapters.rfapi.get_autolabel_job", return_value={"status": "done"})
    def test_autolabel_job_wrappers_delegate(self, mock_get):
        self.assertEqual(self.project.autolabel_job("job-1"), {"status": "done"})
        mock_get.assert_called_with(self.rf.api_key, WORKSPACE_NAME, "job-1")

        self.assertEqual(self.workspace.autolabel_job("job-2"), {"status": "done"})
        mock_get.assert_called_with(self.rf.api_key, WORKSPACE_NAME, "job-2")

    @patch("roboflow.adapters.rfapi.list_autolabel_models", return_value={"models": []})
    def test_workspace_autolabel_models_delegates(self, mock_list):
        self.assertEqual(self.workspace.autolabel_models(), {"models": []})
        mock_list.assert_called_once_with(self.rf.api_key, WORKSPACE_NAME)
