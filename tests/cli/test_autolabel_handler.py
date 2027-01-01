"""Unit tests for roboflow.cli.handlers.autolabel."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from roboflow.adapters.rfapi import RoboflowError
from roboflow.cli import app

runner = CliRunner()

# The handler resolves credentials through the shared CLI resolvers (imported lazily),
# so patching them at their definition site is what the handler sees.
_RESOLVE_PROJECT = "roboflow.cli._resolver.resolve_project_context"
_RESOLVE_WORKSPACE = "roboflow.cli._resolver.resolve_ws_and_key"
_DEFAULT_WORKSPACE = "roboflow.cli._resolver.resolve_default_workspace"
_IMAGE_PAYLOAD = "roboflow.util.autolabel_utils.image_payload"


class TestAutolabelRegistration(unittest.TestCase):
    def test_subcommands_have_help(self):
        for name in ["models", "preview", "start", "job"]:
            with self.subTest(command=name):
                result = runner.invoke(app, ["autolabel", name, "--help"])
                self.assertEqual(result.exit_code, 0, result.output)


class TestAutolabelModels(unittest.TestCase):
    @patch("roboflow.adapters.rfapi.list_autolabel_models")
    @patch(_RESOLVE_WORKSPACE, return_value=("ws", "key"))
    def test_text_output_is_a_table(self, _resolve, mock_api):
        mock_api.return_value = {
            "models": [
                {"id": "gpt-6-astra-boxes", "name": "GPT-6 Astra", "available": True, "isDefault": True},
                {"id": "gemini-3-8-flash-boxes", "name": "Gemini", "available": False, "unavailableReason": "plan"},
            ]
        }
        result = runner.invoke(app, ["autolabel", "models"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("gpt-6-astra-boxes", result.output)
        self.assertIn("gemini-3-8-flash-boxes", result.output)
        mock_api.assert_called_once_with("key", "ws")

    @patch("roboflow.adapters.rfapi.list_autolabel_models")
    @patch(_RESOLVE_WORKSPACE, return_value=("ws", "key"))
    def test_table_shows_the_project_types_each_model_labels(self, _resolve, mock_api):
        mock_api.return_value = {
            "models": [
                {"id": "gemini-4-argon-keypoints", "projectTypes": ["keypoint-detection"]},
                {
                    "id": "sam3-rle",
                    "projectTypes": None,
                    "excludedProjectTypes": ["classification", "keypoint-detection"],
                },
                {"id": "any-type-model", "projectTypes": None},
            ]
        }
        # Wide enough that no cell is cut to fit the terminal.
        result = runner.invoke(app, ["autolabel", "models"], env={"COLUMNS": "200"})
        self.assertEqual(result.exit_code, 0, result.output)
        lines = {line.split()[0]: line for line in result.output.splitlines() if line.strip()}
        self.assertIn("PROJECT TYPES", lines["ID"])
        self.assertIn("keypoint-detection", lines["gemini-4-argon-keypoints"])
        self.assertIn("all but classification, keypoint-detection", lines["sam3-rle"])
        self.assertIn(" all ", lines["any-type-model"])

    @patch("roboflow.adapters.rfapi.list_autolabel_models")
    @patch(_RESOLVE_WORKSPACE, return_value=("ws", "key"))
    def test_table_marks_the_models_that_take_reference_examples(self, _resolve, mock_api):
        mock_api.return_value = {
            "models": [
                {"id": "gemini-4-argon-boxes", "takesReferenceExamples": True},
                {"id": "sam3-rle", "takesReferenceExamples": False},
            ]
        }
        result = runner.invoke(app, ["autolabel", "models"])
        self.assertEqual(result.exit_code, 0, result.output)
        rows = [line for line in result.output.splitlines() if line.strip()]
        start = rows[0].index("EXAMPLES")
        self.assertEqual(
            {row.split()[0]: row[start:].strip() for row in rows[2:]},
            {"gemini-4-argon-boxes": "yes", "sam3-rle": ""},
        )

    @patch("roboflow.adapters.rfapi.list_autolabel_models", return_value={"models": [{"id": "sam3-rle"}]})
    @patch(_RESOLVE_WORKSPACE, return_value=("ws", "key"))
    def test_json_output(self, _resolve, _mock_api):
        result = runner.invoke(app, ["--json", "autolabel", "models"])
        self.assertEqual(json.loads(result.output), {"models": [{"id": "sam3-rle"}]})

    @patch("roboflow.adapters.rfapi.list_autolabel_models")
    @patch(_DEFAULT_WORKSPACE, return_value=None)
    def test_missing_workspace_exits_with_auth_code(self, _default, mock_api):
        # CLAUDE.md pins exit code 2 for auth errors; 'workflow list' exits 2 for the same condition.
        with patch.dict(os.environ, {"ROBOFLOW_API_KEY": ""}):
            result = runner.invoke(app, ["autolabel", "models"])
        self.assertEqual(result.exit_code, 2, result.output)
        mock_api.assert_not_called()


class TestAutolabelPreview(unittest.TestCase):
    @patch("roboflow.adapters.rfapi.preview_autolabel", return_value={"summary": {"totalDetections": 2}})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_classes_become_identity_ontology(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            [
                "--json",
                "autolabel",
                "preview",
                "-p",
                "ws/proj",
                "-m",
                "sam3-rle",
                "--image",
                "https://example.com/cat.jpg",
                "--class",
                "cat",
                "--class",
                "dog",
                "--confidence",
                "0.4",
            ],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.output), {"summary": {"totalDetections": 2}})
        mock_api.assert_called_once_with(
            "key",
            "ws",
            "proj",
            model_type="sam3-rle",
            image={"type": "url", "value": "https://example.com/cat.jpg"},
            ontology={"cat": "cat", "dog": "dog"},
            confidence_threshold=0.4,
            reference_examples=None,
        )

    @patch("roboflow.adapters.rfapi.preview_autolabel", return_value={})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_ontology_json_takes_precedence_over_classes(self, _resolve, mock_api):
        runner.invoke(
            app,
            ["autolabel", "preview", "-p", "ws/proj", "-m", "sam3-rle", "--image", "https://x/y.jpg"]
            + ["--class", "cat", "--ontology", '{"a tabby cat": "cat"}'],
        )
        self.assertEqual(mock_api.call_args.kwargs["ontology"], {"a tabby cat": "cat"})

    @patch("roboflow.adapters.rfapi.preview_autolabel", return_value={})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_ontology_can_be_read_from_a_file(self, _resolve, mock_api):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump({"a tabby cat": "cat"}, handle)
            path = handle.name
        try:
            result = runner.invoke(
                app,
                ["autolabel", "preview", "-p", "ws/proj", "-m", "sam3-rle", "--image", "https://x/y.jpg"]
                + ["--ontology", f"@{path}"],
            )
        finally:
            os.unlink(path)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(mock_api.call_args.kwargs["ontology"], {"a tabby cat": "cat"})

    @patch("roboflow.adapters.rfapi.preview_autolabel", return_value={})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_several_prompts_may_share_one_class(self, _resolve, mock_api):
        # Keying by prompt is what makes this expressible at all.
        result = runner.invoke(
            app,
            ["autolabel", "preview", "-p", "ws/proj", "-m", "sam3-rle", "--image", "https://x/y.jpg"]
            + ["--ontology", '{"kitten": "cat", "tabby": "cat"}'],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(mock_api.call_args.kwargs["ontology"], {"kitten": "cat", "tabby": "cat"})

    @patch("roboflow.adapters.rfapi.preview_autolabel")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_invalid_ontology_json_fails_without_calling_api(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "preview", "-p", "ws/proj", "-m", "sam3-rle", "--image", "https://x/y.jpg"]
            + ["--ontology", "not-json"],
        )
        self.assertNotEqual(result.exit_code, 0)
        mock_api.assert_not_called()

    @patch("roboflow.adapters.rfapi.preview_autolabel")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_mistyped_image_path_fails_before_resolving_credentials(self, mock_resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "preview", "-p", "ws/proj", "-m", "sam3-rle", "--image", "smaple.jpg", "--class", "cat"],
        )
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("smaple.jpg", result.output)
        mock_resolve.assert_not_called()
        mock_api.assert_not_called()

    @patch("roboflow.adapters.rfapi.preview_autolabel")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    @patch(_IMAGE_PAYLOAD, side_effect=PermissionError(13, "Permission denied"))
    def test_unreadable_image_is_a_structured_error_not_a_traceback(self, _payload, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "preview", "-p", "ws/proj", "-m", "sam3-rle", "--image", "locked.jpg", "--class", "cat"],
        )
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertNotIsInstance(result.exception, OSError)
        self.assertIn("Permission denied", result.output)
        mock_api.assert_not_called()


class TestAutolabelStart(unittest.TestCase):
    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_foundational_start(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["--json", "autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "gpt-6-astra-boxes"]
            + ["--class", "cat", "--num-images", "10", "--confidence", "0.5", "--no-nms"]
            + ["--reviewer", "r@example.com", "--model-options", '{"outputFormat": "polygon"}'],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.output), {"jobId": "job-1"})
        mock_api.assert_called_once_with(
            "key",
            "ws",
            "proj",
            batch_id="batch-1",
            model_type="gpt-6-astra-boxes",
            ontology={"cat": "cat"},
            num_images_to_label=10,
            default_confidence=0.5,
            confidence_thresholds=None,
            run_nms=False,
            reviewer_email="r@example.com",
            model_options={"outputFormat": "polygon"},
            existing_annotations=None,
            keypoint_confidence_threshold=None,
            size_filter=None,
            reference_examples=None,
        )

    @patch("roboflow.util.http.requests.post")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_size_flags_send_only_the_bounds_given(self, _resolve, mock_post):
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"jobId": "job-1"}
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "gpt-6-2-sol-boxes"]
            + ["--min-width", "20", "--max-width", "400.5", "--min-height", "0"],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "batchId": "batch-1",
                "modelType": "gpt-6-2-sol-boxes",
                "sizeFilter": {"minWidth": 20.0, "maxWidth": 400.5, "minHeight": 0.0},
            },
        )

    @patch("roboflow.util.http.requests.post")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_reference_example_flags_send_the_image_ids(self, _resolve, mock_post):
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"jobId": "job-1"}
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "gemini-4-argon-boxes"]
            + ["--reference-example", "img-1", "--reference-example", "img-2"],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "batchId": "batch-1",
                "modelType": "gemini-4-argon-boxes",
                "referenceExamples": [{"imageId": "img-1"}, {"imageId": "img-2"}],
            },
        )

    @patch("roboflow.util.http.requests.post")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_video_segment_start_sends_only_the_video_fields(self, _resolve, mock_post):
        # video-segment is not in the models catalog; the server owns validation, so nothing client-side may block it,
        # and the server refuses any image-only field, so none may leak into the body.
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"jobId": "job-1"}
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "videos-1", "-m", "video-segment"]
            + ["--ontology", '{"a person jumps": "jump"}', "--model-options", '{"sampleFps": 2}'],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "batchId": "videos-1",
                "modelType": "video-segment",
                "ontology": {"a person jumps": "jump"},
                "modelOptions": {"sampleFps": 2},
            },
        )

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_legacy_preserve_existing_flag(self, _resolve, mock_api):
        # Hidden alias of --existing-annotations preserve, kept for scripts written against 1.7.
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "sam3-rle", "--preserve-existing"],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(mock_api.call_args.kwargs["existing_annotations"], "preserve")

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_existing_annotations_option(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "sam3-rle"]
            + ["--existing-annotations", "merge"],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(mock_api.call_args.kwargs["existing_annotations"], "merge")

    @patch("roboflow.util.http.requests.post")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_unknown_existing_annotations_mode_is_an_error(self, _resolve, mock_post):
        # An empty value (ex: an unset $MODE in a script) must fail too, not fall back to replace.
        for mode in ("keep", ""):
            with self.subTest(mode=mode):
                result = runner.invoke(
                    app,
                    ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "sam3-rle"]
                    + ["--existing-annotations", mode],
                )
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("existing_annotations must be", result.output)
        mock_post.assert_not_called()

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_keypoint_confidence_flag(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "court-keypoints/2"]
            + ["--model-type", "roboflow", "--keypoint-confidence", "0.75"],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(mock_api.call_args.kwargs["keypoint_confidence_threshold"], 0.75)

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_roboflow_model_type(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "proj/3"]
            + ["--model-type", "roboflow", "--confidence-thresholds", '{"cat": 0.6}'],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        kwargs = mock_api.call_args.kwargs
        self.assertEqual(kwargs["model_type"], "custom_roboflow")
        self.assertEqual(kwargs["model_options"], {"modelId": "proj/3"})
        self.assertEqual(kwargs["confidence_thresholds"], {"cat": 0.6})
        self.assertIsNone(kwargs["run_nms"])

    @patch("roboflow.util.http.requests.post")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_workflow_start_sends_the_workflow_job_body(self, _resolve, mock_post):
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"jobId": "job-1"}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump({"car": "vehicle", "truck": "vehicle", "person": "pedestrian"}, handle)
            path = handle.name
        try:
            result = runner.invoke(
                app,
                ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "vehicle-detector"]
                + ["--model-type", "workflow", "--workflow-output", "predictions", "--class-mapping", f"@{path}"]
                + ["--workflow-inputs", '{"confidence": 0.3}', "--workflow-image-input", "frame"]
                + ["--confidence-thresholds", '{"vehicle": 0.6, "pedestrian": 0.4}', "--min-width", "20"],
            )
        finally:
            os.unlink(path)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {
                "batchId": "batch-1",
                "modelType": "workflow",
                "confidenceThresholds": {"vehicle": 0.6, "pedestrian": 0.4},
                "sizeFilter": {"minWidth": 20.0},
                "workflowId": "vehicle-detector",
                "workspaceName": "ws",
                "selectedOutputName": "predictions",
                "imageInputName": "frame",
                "inputValues": {"confidence": 0.3},
                "classMapping": {"car": "vehicle", "truck": "vehicle", "person": "pedestrian"},
            },
        )

    @patch("roboflow.adapters.rfapi.start_autolabel_job", return_value={"jobId": "job-1"})
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_workflow_confidence_covers_every_mapped_class(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "vehicle-detector"]
            + ["--model-type", "workflow", "--workflow-output", "predictions"]
            + ["--class-mapping", '{"car": "vehicle", "person": "pedestrian"}', "--confidence", "0.35"],
        )
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(mock_api.call_args.kwargs["confidence_thresholds"], {"vehicle": 0.35, "pedestrian": 0.35})

    @patch("roboflow.util.http.requests.post")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_workflow_without_an_output_is_an_error(self, _resolve, mock_post):
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "vehicle-detector"]
            + ["--model-type", "workflow", "--class-mapping", '{"car": "vehicle"}'],
        )
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("workflow_output", result.output)
        mock_post.assert_not_called()

    @patch("roboflow.util.http.requests.post")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_workflow_flags_on_a_foundation_model_are_an_error(self, _resolve, mock_post):
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "gpt-6-2-sol-boxes"]
            + ["--class-mapping", '{"car": "vehicle"}'],
        )
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("only apply to model_type='workflow'", result.output)
        mock_post.assert_not_called()

    @patch("roboflow.adapters.rfapi.start_autolabel_job")
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_unknown_model_type_is_an_error(self, _resolve, mock_api):
        result = runner.invoke(
            app,
            ["autolabel", "start", "-p", "ws/proj", "--batch-id", "batch-1", "-m", "x", "--model-type", "hosted"],
        )
        self.assertNotEqual(result.exit_code, 0)
        mock_api.assert_not_called()

    @patch("roboflow.adapters.rfapi.start_autolabel_job", side_effect=RoboflowError("batch not found", status_code=404))
    @patch(_RESOLVE_PROJECT, return_value=("key", "ws", "proj"))
    def test_api_error_maps_to_not_found_exit_code(self, _resolve, _mock_api):
        result = runner.invoke(app, ["autolabel", "start", "-p", "ws/proj", "--batch-id", "missing", "-m", "sam3-rle"])
        self.assertEqual(result.exit_code, 3, result.output)


class TestAutolabelJob(unittest.TestCase):
    @patch("roboflow.adapters.rfapi.get_autolabel_job", return_value={"status": "running", "progress": 0.5})
    @patch(_RESOLVE_WORKSPACE, return_value=("ws", "key"))
    def test_json_output(self, _resolve, mock_api):
        result = runner.invoke(app, ["--json", "autolabel", "job", "job-1"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.output)["status"], "running")
        mock_api.assert_called_once_with("key", "ws", "job-1")

    @patch("roboflow.adapters.rfapi.get_autolabel_job", return_value={"status": "running"})
    @patch(_RESOLVE_WORKSPACE)
    @patch(_RESOLVE_PROJECT, return_value=("key", "other-ws", "proj"))
    def test_project_shorthand_resolves_the_same_workspace_as_start(self, _resolve, mock_ws_resolve, mock_api):
        # 'start -p other-ws/proj' creates the job in other-ws; 'job -p other-ws/proj' must look there too,
        # since the API 404s on a job from another workspace.
        result = runner.invoke(app, ["autolabel", "job", "job-1", "-p", "other-ws/proj"])
        self.assertEqual(result.exit_code, 0, result.output)
        mock_api.assert_called_once_with("key", "other-ws", "job-1")
        mock_ws_resolve.assert_not_called()

    @patch("roboflow.adapters.rfapi.get_autolabel_job")
    @patch(_DEFAULT_WORKSPACE, return_value=None)
    def test_missing_workspace_exits_with_auth_code(self, _default, mock_api):
        with patch.dict(os.environ, {"ROBOFLOW_API_KEY": ""}):
            result = runner.invoke(app, ["autolabel", "job", "job-1"])
        self.assertEqual(result.exit_code, 2, result.output)
        mock_api.assert_not_called()
