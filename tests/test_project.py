import json
import os
import traceback
from copy import deepcopy
from unittest.mock import patch

import requests
import responses
from responses.matchers import json_params_matcher

from roboflow import API_URL
from roboflow.adapters.rfapi import AnnotationSaveError, ImageUploadError, RoboflowError
from roboflow.config import DEFAULT_BATCH_NAME
from roboflow.core.training import TrainedModel
from tests import PROJECT_NAME, ROBOFLOW_API_KEY, WORKSPACE_NAME, RoboflowTest, ordered


class TestProject(RoboflowTest):
    def _create_test_dataset(self, images=None):
        """
        Create a test dataset with specified images or a default image

        Args:
            images: List of image dictionaries. If None, a default image will be used.

        Returns:
            Dictionary representing a parsed dataset
        """
        if images is None:
            images = [{"file": "image1.jpg", "split": "train", "annotationfile": {"file": "image1.xml"}}]

        return {"location": "/test/location/", "images": images}

    def _setup_upload_dataset_mocks(
        self,
        test_dataset=None,
        image_return=None,
        annotation_return=None,
        project_created=False,
        save_annotation_side_effect=None,
        upload_image_side_effect=None,
    ):
        """
        Set up common mocks for upload_dataset tests

        Args:
            test_dataset: The dataset to return from parsefolder. If None, creates a default dataset
            image_return: Return value for upload_image. Default is successful upload
            annotation_return: Return value for save_annotation. Default is successful annotation
            project_created: Whether to simulate a newly created project
            save_annotation_side_effect: Side effect function for save_annotation
            upload_image_side_effect: Side effect function for upload_image

        Returns:
            Dictionary of mock objects with start and stop methods
        """
        if test_dataset is None:
            test_dataset = self._create_test_dataset()

        if image_return is None:
            image_return = ({"id": "test-id", "success": True}, 0.1, 0)

        if annotation_return is None:
            annotation_return = ({"success": True}, 0.1, 0)

        # Create the mock objects
        mocks = {
            "parser": patch("roboflow.util.folderparser.parsefolder", return_value=test_dataset),
            "upload": patch("roboflow.core.project.Project.upload_image", side_effect=upload_image_side_effect)
            if upload_image_side_effect
            else patch("roboflow.core.project.Project.upload_image", return_value=image_return),
            "save_annotation": patch(
                "roboflow.core.project.Project.save_annotation", side_effect=save_annotation_side_effect
            )
            if save_annotation_side_effect
            else patch("roboflow.core.project.Project.save_annotation", return_value=annotation_return),
            "get_project": patch(
                "roboflow.core.workspace.Workspace._get_or_create_project", return_value=(self.project, project_created)
            ),
        }

        return mocks

    def test_train_generates_type_appropriate_default_preprocessing(self):
        project_types = [
            ("object-detection", "Stretch to"),
            ("classification", "Stretch to"),
            ("instance-segmentation", "Stretch to"),
            ("semantic-segmentation", "Stretch to"),
            ("keypoint-detection", "Stretch to"),
        ]

        for project_type, resize_format in project_types:
            with self.subTest(project_type=project_type):
                self.project.type = project_type
                generation_response = responses.add(
                    responses.POST,
                    f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/generate?api_key={ROBOFLOW_API_KEY}",
                    json={"version": 1, "message": "Generated"},
                    status=200,
                    match=[
                        json_params_matcher(
                            {
                                "preprocessing": {
                                    "auto-orient": True,
                                    "resize": {"width": 640, "height": 640, "format": resize_format},
                                },
                                "augmentation": {},
                            }
                        )
                    ],
                )

                with patch("roboflow.core.version.Version.train", return_value=True):
                    self.assertTrue(self.project.train())

                self.assertEqual(generation_response.call_count, 1)

    def _mock_obb_generation(self):
        self.project.type = "oriented-object-detection"
        project_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}"
        version_url = f"{project_url}/2"
        responses.replace(
            responses.GET,
            f"{project_url}?api_key={ROBOFLOW_API_KEY}",
            json={
                "versions": [
                    {
                        "id": f"{WORKSPACE_NAME}/{PROJECT_NAME}/2",
                        "created": 0,
                        "images": 10,
                        "splits": {"train": 8, "valid": 2, "test": 0},
                        "preprocessing": {},
                        "augmentation": {},
                    },
                ],
            },
        )
        generation = responses.add(
            responses.POST,
            f"{project_url}/generate?api_key={ROBOFLOW_API_KEY}",
            json={"version": 2, "message": "Generated"},
            match=[
                json_params_matcher(
                    {
                        "preprocessing": {
                            "auto-orient": True,
                            "resize": {"width": 640, "height": 640, "format": "Fit (black edges) in"},
                        },
                        "augmentation": {},
                    }
                )
            ],
        )
        responses.add(
            responses.GET,
            f"{version_url}?api_key={ROBOFLOW_API_KEY}&nocache=true",
            json={"version": {"generating": False, "images": 10}},
        )
        return generation, f"{version_url}/v2/trainings"

    @patch("roboflow.core.version.time.sleep")
    def test_train_obb_returns_model_from_the_started_run(self, _sleep):
        generation, trainings_url = self._mock_obb_generation()
        start_url = f"{trainings_url}?api_key={ROBOFLOW_API_KEY}"
        start_body = {"ensureExport": True, "speed": "fast", "checkpoint": "example-checkpoint"}
        pending = responses.add(
            responses.POST,
            start_url,
            status=409,
            json={
                "error": "Preparing the training export.",
                "code": "TRAINING_EXPORT_PENDING",
                "retryable": True,
                "details": {"format": "coco-obb", "progress": 0.25},
            },
            match=[json_params_matcher(start_body)],
        )
        started = responses.add(
            responses.POST,
            start_url,
            json={"trainingId": "training-1", "status": "queued", "jobId": "job-1"},
            match=[json_params_matcher(start_body)],
        )
        status_url = f"{trainings_url}/get?api_key={ROBOFLOW_API_KEY}&trainingId=training-1"
        running = responses.add(
            responses.GET,
            status_url,
            json={"trainingId": "training-1", "status": "running", "models": []},
        )
        model_id = f"{WORKSPACE_NAME}/example-oriented-model"
        responses.add(
            responses.GET,
            status_url,
            json={
                "trainingId": "training-1",
                "status": "finished",
                "models": [{"modelId": model_id, "modelType": "rfdetr-obb-example", "metrics": {"mAP": 0.75}}],
            },
        )

        model = self.project.train(speed="fast", checkpoint="example-checkpoint")

        self.assertIsInstance(model, TrainedModel)
        self.assertEqual(model.model_id, model_id)
        self.assertEqual(model.metrics, {"mAP": 0.75})
        self.assertEqual(
            (generation.call_count, pending.call_count, started.call_count, running.call_count), (1, 1, 1, 1)
        )

    @patch("roboflow.core.version.time.sleep")
    def test_train_obb_does_not_retry_a_different_conflict(self, _sleep):
        generation, trainings_url = self._mock_obb_generation()
        conflict = responses.add(
            responses.POST,
            f"{trainings_url}?api_key={ROBOFLOW_API_KEY}",
            status=409,
            json={"error": {"code": "LEGACY_VERSION_SINGLE_MODEL", "message": "This version already has a training."}},
            match=[json_params_matcher({"ensureExport": True})],
        )

        with self.assertRaisesRegex(RoboflowError, "Dataset version 2 was created.*already has a training"):
            self.project.train()

        self.assertEqual((generation.call_count, conflict.call_count), (1, 1))

    def test_train_obb_reports_an_unconfirmed_submission_without_retrying(self):
        generation, trainings_url = self._mock_obb_generation()
        start_url = f"{trainings_url}?api_key={ROBOFLOW_API_KEY}"
        submission = responses.add(responses.POST, start_url, body=requests.ReadTimeout(f"Timed out: {start_url}"))

        with self.assertRaisesRegex(
            RoboflowError, "Dataset version 2 was created.*Could not confirm whether training started"
        ) as raised:
            self.project.train()

        self.assertNotIn(ROBOFLOW_API_KEY, "".join(traceback.format_exception(raised.exception)))
        self.assertEqual((generation.call_count, submission.call_count), (1, 1))

    def test_train_preserves_explicit_obb_version_settings(self):
        self.project.type = "oriented-object-detection"
        version_settings = [
            {
                "preprocessing": {
                    "resize": {"width": 320, "height": 480, "format": "Stretch to"},
                },
                "augmentation": {"flip": {"horizontal": True}},
            },
            {"preprocessing": {}, "augmentation": {}},
        ]

        for settings in version_settings:
            with self.subTest(settings=settings):
                generation_response = responses.add(
                    responses.POST,
                    f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/generate?api_key={ROBOFLOW_API_KEY}",
                    json={"version": 1, "message": "Generated"},
                    status=200,
                    match=[json_params_matcher(settings)],
                )

                with patch("roboflow.core.version.Version.train", return_value=True):
                    self.assertTrue(self.project.train(new_version_settings=deepcopy(settings)))

                self.assertEqual(generation_response.call_count, 1)

    def test_check_valid_image_with_accepted_formats(self):
        images_to_test = [
            "rabbit.JPG",
            "rabbit2.jpg",
            "hand-rabbit.PNG",
            "woodland-rabbit.png",
            "file_example_TIFF_1MB.tiff",
            "sky-rabbit.heic",
            "whatsnew.avif",
        ]

        for image in images_to_test:
            self.assertTrue(self.project.check_valid_image(f"tests/images/{image}"))

    def test_check_valid_image_with_unaccepted_formats(self):
        images_to_test = [
            "sky-rabbit.gif",
        ]

        for image in images_to_test:
            self.assertFalse(self.project.check_valid_image(f"tests/images/{image}"))

    def test_upload_raises_upload_image_error(self):
        responses.add(
            responses.POST,
            f"{API_URL}/dataset/{PROJECT_NAME}/upload?api_key={ROBOFLOW_API_KEY}&batch={DEFAULT_BATCH_NAME}",
            json={
                "error": {
                    "message": "Invalid image.",
                    "type": "InvalidImageException",
                    "hint": "This image was already annotated; to overwrite the annotation, pass overwrite=true...",
                }
            },
            status=400,
        )

        with self.assertRaises(ImageUploadError) as error:
            self.project.upload(
                "tests/images/rabbit.JPG",
                annotation_path="tests/annotations/valid_annotation.json",
            )

        self.assertEqual(str(error.exception), "Invalid image.")

    def test_upload_raises_upload_annotation_error(self):
        image_id = "hbALkCFdNr9rssgOUXug"
        image_name = "invalid_annotation.json"

        # Image upload
        responses.add(
            responses.POST,
            f"{API_URL}/dataset/{PROJECT_NAME}/upload?api_key={ROBOFLOW_API_KEY}&batch={DEFAULT_BATCH_NAME}",
            json={"success": True, "id": image_id},
            status=200,
        )

        # Annotation
        responses.add(
            responses.POST,
            f"{API_URL}/dataset/{PROJECT_NAME}/annotate/{image_id}?api_key={ROBOFLOW_API_KEY}&name={image_name}",
            json={
                "error": {
                    "message": "Image was already annotated.",
                    "type": "InvalidImageException",
                    "hint": "This image was already annotated; to overwrite the annotation, pass overwrite=true...",
                }
            },
            status=400,
        )

        with self.assertRaises(AnnotationSaveError) as error:
            self.project.upload(
                "tests/images/rabbit.JPG",
                annotation_path=f"tests/annotations/{image_name}",
            )

        self.assertEqual(str(error.exception), "Image was already annotated.")

    ANNOTATE_URL = (
        f"{API_URL}/dataset/{PROJECT_NAME}/annotate/img-1?api_key={ROBOFLOW_API_KEY}&name=valid_annotation.json"
    )

    def _save_annotation(self, num_retry_uploads):
        with patch("roboflow.util.general.time.sleep"):
            return self.project.save_annotation(
                annotation_path="tests/annotations/valid_annotation.json",
                image_id="img-1",
                num_retry_uploads=num_retry_uploads,
            )

    def test_save_annotation_retries_a_failed_save(self):
        responses.add(responses.POST, self.ANNOTATE_URL, json={"error": {"message": "Internal error"}}, status=500)
        responses.add(responses.POST, self.ANNOTATE_URL, json={"success": True}, status=200)

        annotation, _, retry_attempts = self._save_annotation(num_retry_uploads=2)

        self.assertEqual(annotation, {"success": True})
        self.assertEqual(retry_attempts, 1)
        responses.assert_call_count(self.ANNOTATE_URL, 2)

    def test_save_annotation_raises_after_the_configured_retries(self):
        responses.add(responses.POST, self.ANNOTATE_URL, json={"error": {"message": "Internal error"}}, status=500)

        with self.assertRaises(AnnotationSaveError) as error:
            self._save_annotation(num_retry_uploads=2)

        self.assertEqual(str(error.exception), "Internal error")
        responses.assert_call_count(self.ANNOTATE_URL, 3)

    def test_upload_single_file_returns_result(self):
        """upload() should return a list with the single_upload result dict for a single file (#254)."""
        image_id = "test-upload-id"

        responses.add(
            responses.POST,
            f"{API_URL}/dataset/{PROJECT_NAME}/upload?api_key={ROBOFLOW_API_KEY}&batch={DEFAULT_BATCH_NAME}",
            json={"success": True, "id": image_id},
            status=200,
        )

        result = self.project.upload("tests/images/rabbit.JPG")

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        entry = result[0]
        self.assertIsInstance(entry, dict)
        self.assertEqual(entry["image"]["id"], image_id)
        self.assertIn("upload_time", entry)
        self.assertIn("upload_retry_attempts", entry)

    def test_upload_directory_returns_list_of_results(self):
        """upload() should return a list of single_upload results for a directory (#254)."""
        test_dir = "tests/images"
        # Determine how many valid images are in the directory so we can mock
        # exactly that many upload responses.
        valid_images = [f for f in os.listdir(test_dir) if self.project.check_valid_image(os.path.join(test_dir, f))]

        for i, _ in enumerate(valid_images):
            responses.add(
                responses.POST,
                f"{API_URL}/dataset/{PROJECT_NAME}/upload?api_key={ROBOFLOW_API_KEY}&batch={DEFAULT_BATCH_NAME}",
                json={"success": True, "id": f"img-{i}"},
                status=200,
            )

        result = self.project.upload(test_dir)

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), len(valid_images))
        for i, entry in enumerate(result):
            self.assertIsInstance(entry, dict)
            self.assertEqual(entry["image"]["id"], f"img-{i}")

    def test_image_success(self):
        image_id = "test-image-id"
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/images/{image_id}?api_key={ROBOFLOW_API_KEY}"
        mock_response = {
            "image": {
                "id": image_id,
                "name": "test_image.jpg",
                "annotation": {
                    "key": "some-key",
                    "width": 640,
                    "height": 480,
                    "boxes": [{"label": "person", "x": 100, "y": 150, "width": 50, "height": 80}],
                },
                "labels": ["person"],
                "split": "train",
                "tags": ["tag1", "tag2"],
                "created": 1616161616,
                "urls": {
                    "original": "https://example.com/image.jpg",
                    "thumb": "https://example.com/thumb.jpg",
                    "annotation": "https://example.com/annotation.json",
                },
                "embedding": [0.1, 0.2, 0.3],
            }
        }

        responses.add(responses.GET, expected_url, json=mock_response, status=200)

        image_details = self.project.image(image_id)

        self.assertIsInstance(image_details, dict)
        self.assertEqual(image_details["id"], image_id)
        self.assertEqual(image_details["name"], "test_image.jpg")
        self.assertIn("annotation", image_details)
        self.assertIn("labels", image_details)
        self.assertEqual(image_details["split"], "train")

    def test_image_not_found(self):
        image_id = "nonexistent-image-id"
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/images/{image_id}?api_key={ROBOFLOW_API_KEY}"
        mock_response = {"error": "Image not found."}

        responses.add(responses.GET, expected_url, json=mock_response, status=404)

        with self.assertRaises(RuntimeError) as context:
            self.project.image(image_id)

            self.assertIn("HTTP error occurred while fetching image details", str(context.exception))

    def test_image_invalid_json_response(self):
        image_id = "invalid-json-image-id"
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/images/{image_id}?api_key={ROBOFLOW_API_KEY}"
        invalid_json = "Invalid JSON response"

        responses.add(responses.GET, expected_url, body=invalid_json, status=200)

        with self.assertRaises(requests.exceptions.JSONDecodeError) as context:
            self.project.image(image_id)

        self.assertIn("Expecting value", str(context.exception))

    def test_create_annotation_job_success(self):
        job_name = "Test Job"
        batch_id = "test-batch-123"
        num_images = 10
        labeler_email = "labeler@example.com"
        reviewer_email = "reviewer@example.com"

        expected_response = {
            "success": True,
            "job": {
                "id": "job-123",
                "name": job_name,
                "batch": batch_id,
                "num_images": num_images,
                "labeler": labeler_email,
                "reviewer": reviewer_email,
                "status": "created",
                "created": 1616161616,
            },
        }

        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/jobs?api_key={ROBOFLOW_API_KEY}"

        responses.add(
            responses.POST,
            expected_url,
            json=expected_response,
            status=200,
            match=[
                json_params_matcher(
                    {
                        "name": job_name,
                        "batch": batch_id,
                        "num_images": num_images,
                        "labelerEmail": labeler_email,
                        "reviewerEmail": reviewer_email,
                    }
                )
            ],
        )

        result = self.project.create_annotation_job(
            name=job_name,
            batch_id=batch_id,
            num_images=num_images,
            labeler_email=labeler_email,
            reviewer_email=reviewer_email,
        )

        self.assertEqual(result, expected_response)
        self.assertTrue(result["success"])
        self.assertEqual(result["job"]["id"], "job-123")
        self.assertEqual(result["job"]["name"], job_name)

    def test_create_annotation_job_error(self):
        job_name = "Test Job"
        batch_id = "invalid-batch"
        num_images = 10
        labeler_email = "labeler@example.com"
        reviewer_email = "reviewer@example.com"

        error_response = {"error": "Batch not found"}

        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/jobs?api_key={ROBOFLOW_API_KEY}"

        responses.add(responses.POST, expected_url, json=error_response, status=404)

        with self.assertRaises(RuntimeError) as context:
            self.project.create_annotation_job(
                name=job_name,
                batch_id=batch_id,
                num_images=num_images,
                labeler_email=labeler_email,
                reviewer_email=reviewer_email,
            )

        self.assertEqual(str(context.exception), "Batch not found")

    @ordered
    @responses.activate
    def test_project_upload_dataset(self):
        """Test upload_dataset functionality with various scenarios"""
        test_scenarios = [
            {
                "name": "string_annotationdesc",
                "dataset": [{"file": "test_image.jpg", "split": "train", "annotationfile": "string_annotation.txt"}],
                "params": {"num_workers": 1},
                "assertions": {},
            },
            {
                "name": "success_basic",
                "dataset": [
                    {"file": "image1.jpg", "split": "train", "annotationfile": {"file": "image1.xml"}},
                    {"file": "image2.jpg", "split": "valid", "annotationfile": {"file": "image2.xml"}},
                ],
                "params": {},
                "assertions": {"parser": [("/test/dataset",)], "upload": {"count": 2}, "save_annotation": {"count": 2}},
                "image_return": ({"id": "test-id-1", "success": True}, 0.1, 0),
            },
            {
                "name": "custom_parameters",
                "dataset": None,
                "params": {
                    "num_workers": 2,
                    "project_license": "CC BY 4.0",
                    "project_type": "classification",
                    "batch_name": "test-batch",
                    "num_retries": 3,
                },
                "assertions": {"upload": {"count": 1, "kwargs": {"batch_name": "test-batch", "num_retry_uploads": 3}}},
            },
            {
                "name": "explicit_split_overrides_parsed_directory_splits",
                "dataset": [
                    {"file": "image1.jpg", "split": "train"},
                    {"file": "image2.jpg", "split": "test"},
                ],
                "params": {"split": "valid", "num_workers": 1},
                "assertions": {"upload": {"count": 2, "kwargs": {"split": "valid"}}},
            },
            {
                "name": "project_creation",
                "dataset": None,
                "params": {"project_name": "new-project"},
                "assertions": {},
                "project_created": True,
            },
            {
                "name": "with_labelmap",
                "dataset": [
                    {
                        "file": "image1.jpg",
                        "split": "train",
                        "annotationfile": {"file": "image1.xml", "labelmap": "path/to/labelmap.json"},
                    }
                ],
                "params": {},
                "assertions": {"save_annotation": {"count": 1}, "load_labelmap": {"count": 1}},
                "extra_mocks": [
                    (
                        "load_labelmap",
                        "roboflow.util.image_utils.load_labelmap",
                        {"return_value": {"old_label": "new_label"}},
                    )
                ],
            },
            {
                "name": "concurrent_uploads",
                "dataset": [{"file": f"image{i}.jpg", "split": "train"} for i in range(10)],
                "params": {"num_workers": 5},
                "assertions": {"thread_pool": {"count": 1, "kwargs": {"max_workers": 5}}},
                "extra_mocks": [("thread_pool", "concurrent.futures.ThreadPoolExecutor", {})],
            },
            {"name": "empty_dataset", "dataset": [], "params": {}, "assertions": {"upload": {"count": 0}}},
            {
                "name": "raw_text_annotation",
                "dataset": [
                    {
                        "file": "image1.jpg",
                        "split": "train",
                        "annotationfile": {"rawText": "annotation content here", "format": "json"},
                    }
                ],
                "params": {},
                "assertions": {"save_annotation": {"count": 1}},
            },
            {
                "name": "with_predictions_flag_true",
                "dataset": [
                    {"file": "pred1.jpg", "split": "train", "annotationfile": {"file": "pred1.xml"}},
                    {"file": "pred2.jpg", "split": "valid", "annotationfile": {"file": "pred2.xml"}},
                ],
                "params": {"is_prediction": True},
                "assertions": {
                    "upload": {"count": 2},
                    "save_annotation": {"count": 2, "kwargs": {"is_prediction": True}},
                },
            },
            {
                "name": "with_predictions_flag_false",
                "dataset": [
                    {"file": "gt1.jpg", "split": "train", "annotationfile": {"file": "gt1.xml"}},
                ],
                "params": {"is_prediction": False},
                "assertions": {
                    "upload": {"count": 1},
                    "save_annotation": {"count": 1, "kwargs": {"is_prediction": False}},
                },
            },
            {
                "name": "predictions_with_batch",
                "dataset": [
                    {"file": "batch_pred.jpg", "split": "train", "annotationfile": {"file": "batch_pred.xml"}},
                ],
                "params": {
                    "is_prediction": True,
                    "batch_name": "prediction-batch",
                    "num_retries": 2,
                },
                "assertions": {
                    "upload": {
                        "count": 1,
                        "kwargs": {
                            "batch_name": "prediction-batch",
                            "num_retry_uploads": 2,
                        },
                    },
                    "save_annotation": {
                        "count": 1,
                        "kwargs": {
                            "is_prediction": True,
                            "job_name": "prediction-batch",
                            "num_retry_uploads": 2,
                        },
                    },
                },
            },
        ]

        error_cases = [
            {
                "name": "image_upload_error",
                "side_effect": {
                    "upload_image_side_effect": lambda *args, **kwargs: (_ for _ in ()).throw(
                        ImageUploadError("Failed to upload image")
                    )
                },
                "params": {"num_workers": 1},
            },
            {
                "name": "annotation_upload_error",
                "side_effect": {
                    "save_annotation_side_effect": lambda *args, **kwargs: (_ for _ in ()).throw(
                        AnnotationSaveError("Failed to save annotation")
                    )
                },
                "params": {"num_workers": 1},
            },
        ]

        for scenario in test_scenarios:
            test_dataset = (
                self._create_test_dataset(scenario.get("dataset")) if scenario.get("dataset") is not None else None
            )

            extra_mocks = {}
            if "extra_mocks" in scenario:
                for mock_name, target, config in scenario.get("extra_mocks", []):
                    extra_mocks[mock_name] = patch(target, **config)

            mocks = self._setup_upload_dataset_mocks(
                test_dataset=test_dataset,
                image_return=scenario.get("image_return"),
                project_created=scenario.get("project_created", False),
            )

            mock_objects = {}
            for name, mock in mocks.items():
                mock_objects[name] = mock.start()

            for name, mock in extra_mocks.items():
                mock_objects[name] = mock.start()

            try:
                params = {"dataset_path": "/test/dataset", "project_name": PROJECT_NAME}
                params.update(scenario.get("params", {}))

                self.workspace.upload_dataset(**params)

                for mock_name, assertion in scenario.get("assertions", {}).items():
                    if isinstance(assertion, list):
                        mock_obj = mock_objects.get(mock_name)
                        call_args_list = [args for args, _ in mock_obj.call_args_list]
                        for expected_args in assertion:
                            self.assertIn(expected_args, call_args_list)
                    elif isinstance(assertion, dict):
                        mock_obj = mock_objects.get(mock_name)
                        if "count" in assertion:
                            self.assertEqual(mock_obj.call_count, assertion["count"])
                        if "kwargs" in assertion and mock_obj.call_count > 0:
                            _, kwargs = mock_obj.call_args
                            for key, value in assertion["kwargs"].items():
                                self.assertEqual(kwargs.get(key), value)
            finally:
                for mock in list(mocks.values()) + list(extra_mocks.values()):
                    mock.stop()

        for case in error_cases:
            mocks = self._setup_upload_dataset_mocks(**case.get("side_effect", {}))

            for mock in mocks.values():
                mock.start()

            try:
                params = {"dataset_path": "/test/dataset", "project_name": PROJECT_NAME}
                params.update(case.get("params", {}))
                self.workspace.upload_dataset(**params)
            finally:
                for mock in mocks.values():
                    mock.stop()

    def test_get_batches_success(self):
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/batches?api_key={ROBOFLOW_API_KEY}"
        mock_response = {
            "batches": [
                {
                    "name": "Uploaded on 11/22/22 at 1:39 pm",
                    "numJobs": 2,
                    "images": 115,
                    "uploaded": {"_seconds": 1669146024, "_nanoseconds": 818000000},
                    "id": "batch-1",
                },
                {
                    "numJobs": 0,
                    "images": 11,
                    "uploaded": {"_seconds": 1669236873, "_nanoseconds": 47000000},
                    "name": "Upload via API",
                    "id": "batch-2",
                },
            ]
        }

        responses.add(responses.GET, expected_url, json=mock_response, status=200)

        batches = self.project.get_batches()

        self.assertIsInstance(batches, dict)
        self.assertIn("batches", batches)
        self.assertEqual(len(batches["batches"]), 2)
        self.assertEqual(batches["batches"][0]["id"], "batch-1")
        self.assertEqual(batches["batches"][0]["name"], "Uploaded on 11/22/22 at 1:39 pm")
        self.assertEqual(batches["batches"][0]["images"], 115)
        self.assertEqual(batches["batches"][0]["numJobs"], 2)
        self.assertEqual(batches["batches"][1]["id"], "batch-2")
        self.assertEqual(batches["batches"][1]["name"], "Upload via API")

    def test_get_batches_error(self):
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/batches?api_key={ROBOFLOW_API_KEY}"
        error_response = {"error": "Cannot retrieve batches"}

        responses.add(responses.GET, expected_url, json=error_response, status=404)

        with self.assertRaises(RuntimeError) as context:
            self.project.get_batches()

        self.assertEqual(str(context.exception), "Cannot retrieve batches")

    def test_get_batch_success(self):
        batch_id = "batch-123"
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/batches/{batch_id}?api_key={ROBOFLOW_API_KEY}"
        mock_response = {
            "batch": {
                "name": "Uploaded on 11/22/22 at 1:39 pm",
                "numJobs": 2,
                "images": 115,
                "uploaded": {"_seconds": 1669146024, "_nanoseconds": 818000000},
                "id": batch_id,
            }
        }

        responses.add(responses.GET, expected_url, json=mock_response, status=200)

        batch = self.project.get_batch(batch_id)

        self.assertIsInstance(batch, dict)
        self.assertIn("batch", batch)
        self.assertEqual(batch["batch"]["id"], batch_id)
        self.assertEqual(batch["batch"]["name"], "Uploaded on 11/22/22 at 1:39 pm")
        self.assertEqual(batch["batch"]["images"], 115)
        self.assertEqual(batch["batch"]["numJobs"], 2)
        self.assertIn("uploaded", batch["batch"])

    def test_get_batch_error(self):
        batch_id = "nonexistent-batch"
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/batches/{batch_id}?api_key={ROBOFLOW_API_KEY}"
        error_response = {"error": "Batch not found"}

        responses.add(responses.GET, expected_url, json=error_response, status=404)

        with self.assertRaises(RuntimeError) as context:
            self.project.get_batch(batch_id)

        self.assertEqual(str(context.exception), "Batch not found")

    def test_delete_images_success(self):
        image_ids = ["image1.jpg", "image2.jpg"]
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/images?api_key={ROBOFLOW_API_KEY}"

        responses.add(
            responses.DELETE,
            expected_url,
            status=204,
            match=[
                json_params_matcher(
                    {
                        "images": image_ids,
                    }
                )
            ],
        )

        self.project.delete_images(image_ids=image_ids)

    def test_delete_images_error(self):
        image_ids = ["image1.jpg", "image2.jpg"]
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/images?api_key={ROBOFLOW_API_KEY}"
        error_response = {"error": "Failed to delete images"}

        responses.add(
            responses.DELETE,
            expected_url,
            json=error_response,
            status=400,
            match=[
                json_params_matcher(
                    {
                        "images": image_ids,
                    }
                )
            ],
        )

        with self.assertRaises(RuntimeError) as context:
            self.project.delete_images(image_ids=image_ids)

        self.assertEqual(str(context.exception), "Failed to delete images")

    def test_update_image_metadata_delegates_with_workspace_slug(self):
        with patch("roboflow.adapters.rfapi.update_image_metadata") as mock_update:
            mock_update.return_value = {"success": True}

            result = self.project.update_image_metadata(
                "img-1",
                metadata={"camera_id": "cam001"},
                add_tags=["reviewed"],
            )

        self.assertEqual(result, {"success": True})
        mock_update.assert_called_once_with(
            api_key=ROBOFLOW_API_KEY,
            workspace_url=WORKSPACE_NAME,
            image_id="img-1",
            metadata={"camera_id": "cam001"},
            remove_metadata=None,
            add_tags=["reviewed"],
            remove_tags=None,
        )

    def test_classification_dataset_upload(self):
        from roboflow.util import folderparser

        classification_folder = "tests/datasets/corrosion-singlelabel-classification"
        # Parse with classification flag to get inferred annotations
        parsed_dataset = folderparser.parsefolder(classification_folder, is_classification=True)

        # Create a mock project with classification type
        self.project.type = "classification"
        annotation_calls = []

        def capture_annotation_calls(annotation_path, **kwargs):
            annotation_calls.append({"annotation_path": annotation_path, "image_id": kwargs.get("image_id")})
            return ({"success": True}, 0.1, 0)

        mocks = {
            "parser": patch("roboflow.util.folderparser.parsefolder", return_value=parsed_dataset),
            "upload": patch(
                "roboflow.core.project.Project.upload_image",
                return_value=({"id": "test-id", "success": True}, 0.1, 0),
            ),
            "save_annotation": patch(
                "roboflow.core.project.Project.save_annotation", side_effect=capture_annotation_calls
            ),
            "get_project": patch(
                "roboflow.core.workspace.Workspace._get_or_create_project", return_value=(self.project, False)
            ),
        }
        mock_objects = {}
        for name, mock in mocks.items():
            mock_objects[name] = mock.start()
        try:
            self.workspace.upload_dataset(dataset_path=classification_folder, project_name=PROJECT_NAME, num_workers=1)
            self.assertEqual(mock_objects["upload"].call_count, 10)
            self.assertEqual(len(annotation_calls), 10)

            corrosion_count = sum(1 for call in annotation_calls if call["annotation_path"] == "Corrosion")
            no_corrosion_count = sum(1 for call in annotation_calls if call["annotation_path"] == "no-corrosion")
            self.assertEqual(corrosion_count, 5)
            self.assertEqual(no_corrosion_count, 5)

            for call in annotation_calls:
                self.assertIn(call["annotation_path"], ["Corrosion", "no-corrosion"])
        finally:
            for mock in mocks.values():
                mock.stop()

    def test_classification_edge_cases(self):
        edge_case_dataset = [
            # These should not get annotations
            {"file": "root_img.jpg", "split": "train", "dirname": "/"},
            {"file": "dot_img.jpg", "split": "train", "dirname": "/."},
            # These should get annotations from folder structure
            {
                "file": "nested.jpg",
                "split": "train",
                "dirname": "/train/defects/rust/severe",
                "annotationfile": {"type": "classification_folder", "classification_label": "severe"},
            },
            {
                "file": "normal.jpg",
                "split": "train",
                "dirname": "/train/good",
                "annotationfile": {"type": "classification_folder", "classification_label": "good"},
            },
        ]
        self.project.type = "classification"
        annotation_calls = []

        def capture_annotation_calls(annotation_path, **kwargs):
            annotation_calls.append(annotation_path)
            return ({"success": True}, 0.1, 0)

        test_dataset = self._create_test_dataset(edge_case_dataset)
        mocks = self._setup_upload_dataset_mocks(
            test_dataset=test_dataset, save_annotation_side_effect=capture_annotation_calls
        )
        for mock in mocks.values():
            mock.start()
        try:
            self.workspace.upload_dataset(dataset_path="/test/dataset", project_name=PROJECT_NAME, num_workers=1)
            self.assertEqual(len(annotation_calls), 2)
            self.assertIn("severe", annotation_calls)
            self.assertIn("good", annotation_calls)
        finally:
            for mock in mocks.values():
                mock.stop()

    def test_multilabel_classification_dataset_upload(self):
        from roboflow.util import folderparser

        multilabel_folder = "tests/datasets/skinproblem-multilabel-classification"
        parsed_dataset = folderparser.parsefolder(multilabel_folder, is_classification=True)

        self.project.type = "classification"
        self.project.multilabel = True
        annotation_calls = []

        def capture_annotation_calls(annotation_path, **kwargs):
            annotation_calls.append(annotation_path)
            return ({"success": True}, 0.1, 0)

        mocks = {
            "parser": patch("roboflow.util.folderparser.parsefolder", return_value=parsed_dataset),
            "upload": patch(
                "roboflow.core.project.Project.upload_image",
                return_value=({"id": "test-id", "success": True}, 0.1, 0),
            ),
            "save_annotation": patch(
                "roboflow.core.project.Project.save_annotation", side_effect=capture_annotation_calls
            ),
            "get_project": patch(
                "roboflow.core.workspace.Workspace._get_or_create_project", return_value=(self.project, False)
            ),
        }
        for mock in mocks.values():
            mock.start()
        try:
            self.workspace.upload_dataset(dataset_path=multilabel_folder, project_name=PROJECT_NAME, num_workers=1)
            self.assertEqual(len(annotation_calls), len(parsed_dataset["images"]))
            for call in annotation_calls:
                labels = json.loads(call)
                self.assertIsInstance(labels, list)
                self.assertGreater(len(labels), 0)
        finally:
            for mock in mocks.values():
                mock.stop()

    def test_search_with_annotation_job_params(self):
        """Test that annotation_job and annotation_job_id parameters are properly included in search requests"""
        # Test 1: Search with annotation_job=True
        expected_url = f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/search?api_key={ROBOFLOW_API_KEY}"
        mock_response = {
            "results": [
                {"id": "image1", "name": "test1.jpg", "created": 1616161616, "labels": ["person"]},
                {"id": "image2", "name": "test2.jpg", "created": 1616161617, "labels": ["car"]},
            ]
        }

        responses.add(
            responses.POST,
            expected_url,
            json=mock_response,
            status=200,
            match=[
                json_params_matcher(
                    {
                        "offset": 0,
                        "limit": 100,
                        "batch": False,
                        "annotation_job": True,
                        "fields": ["id", "created", "name", "labels"],
                    }
                )
            ],
        )

        results = self.project.search(annotation_job=True)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], "image1")

        # Test 2: Search with annotation_job_id
        test_job_id = "job_123456"
        responses.add(
            responses.POST,
            expected_url,
            json=mock_response,
            status=200,
            match=[
                json_params_matcher(
                    {
                        "offset": 0,
                        "limit": 100,
                        "batch": False,
                        "annotation_job_id": test_job_id,
                        "fields": ["id", "created", "name", "labels"],
                    }
                )
            ],
        )

        results = self.project.search(annotation_job_id=test_job_id)
        self.assertEqual(len(results), 2)

        # Test 3: Search with both parameters
        responses.add(
            responses.POST,
            expected_url,
            json=mock_response,
            status=200,
            match=[
                json_params_matcher(
                    {
                        "offset": 0,
                        "limit": 50,
                        "batch": False,
                        "annotation_job": False,
                        "annotation_job_id": test_job_id,
                        "prompt": "dog",
                        "fields": ["id", "created", "name", "labels"],
                    }
                )
            ],
        )

        results = self.project.search(prompt="dog", annotation_job=False, annotation_job_id=test_job_id, limit=50)
        self.assertEqual(len(results), 2)

        # Test 4: Verify parameters are not included when None
        responses.add(
            responses.POST,
            expected_url,
            json=mock_response,
            status=200,
            match=[
                json_params_matcher(
                    {
                        "offset": 0,
                        "limit": 100,
                        "batch": False,
                        "fields": ["id", "created", "name", "labels"],
                        # annotation_job and annotation_job_id should NOT be in the payload
                    }
                )
            ],
        )

        # This should pass because json_params_matcher only checks that the
        # specified keys match, it doesn't fail if additional keys are missing
        results = self.project.search()
        self.assertEqual(len(results), 2)

    def test_search_raises_the_api_error(self):
        message = "Invalid search request."
        responses.add(
            responses.POST,
            f"{API_URL}/{WORKSPACE_NAME}/{PROJECT_NAME}/search?api_key={ROBOFLOW_API_KEY}",
            json={"error": message},
            status=400,
        )

        with self.assertRaises(RoboflowError) as ctx:
            self.project.search()

        self.assertEqual(str(ctx.exception), message)
        self.assertEqual(ctx.exception.status_code, 400)


class TestZipUpload(RoboflowTest):
    def _rfapi_mocks(self, get_status_side_effect=None, get_status_return=None):
        import_target = "roboflow.core.workspace.rfapi"
        init_mock = patch(
            f"{import_target}.init_zip_upload",
            return_value={
                "signedUrl": "https://signed.example/upload",
                "taskId": "task-123",
                "requiredHeaders": {"x-ms-blob-type": "BlockBlob"},
            },
        )
        put_mock = patch(f"{import_target}.upload_zip_to_signed_url", return_value=None)
        if get_status_side_effect is not None:
            status_mock = patch(f"{import_target}.get_zip_upload_status", side_effect=get_status_side_effect)
        else:
            status_mock = patch(
                f"{import_target}.get_zip_upload_status",
                return_value=get_status_return or {"status": "completed", "result": {"ok": True}},
            )
        project_mock = patch(
            "roboflow.core.workspace.Workspace._get_or_create_project",
            return_value=(self.project, False),
        )
        return {"init": init_mock, "put": put_mock, "status": status_mock, "project": project_mock}

    def test_zip_path_passthrough(self):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as fh:
            fh.write(b"fake zip")
            zip_path = fh.name

        mocks = self._rfapi_mocks()
        zip_dir_mock = patch("roboflow.core.workspace._zip_directory")
        started = {name: m.start() for name, m in mocks.items()}
        started["zip_dir"] = zip_dir_mock.start()
        try:
            result = self.workspace.upload_dataset(dataset_path=zip_path, project_name=PROJECT_NAME)
            self.assertEqual(result, {"status": "completed", "result": {"ok": True}})
            started["init"].assert_called_once()
            started["put"].assert_called_once()
            started["zip_dir"].assert_not_called()
            put_args, _ = started["put"].call_args
            self.assertEqual(put_args[0], "https://signed.example/upload")
            self.assertEqual(put_args[1], zip_path)
            self.assertEqual(put_args[2], {"x-ms-blob-type": "BlockBlob"})
        finally:
            for m in list(mocks.values()) + [zip_dir_mock]:
                m.stop()
            import os as _os

            if _os.path.exists(zip_path):
                _os.unlink(zip_path)

    def test_directory_with_use_zip_upload_zips_and_cleans_up(self):
        import os as _os
        import tempfile

        # Pre-create a temp zip path to be returned by _zip_directory
        fd, fake_zip = tempfile.mkstemp(suffix=".zip", prefix="roboflow-upload-")
        _os.close(fd)
        with open(fake_zip, "wb") as fh:
            fh.write(b"fake zip payload")

        src_dir = tempfile.mkdtemp()
        try:
            mocks = self._rfapi_mocks()
            zip_dir_mock = patch("roboflow.core.workspace._zip_directory", return_value=fake_zip)
            started = {name: m.start() for name, m in mocks.items()}
            started["zip_dir"] = zip_dir_mock.start()
            try:
                self.workspace.upload_dataset(dataset_path=src_dir, project_name=PROJECT_NAME, use_zip_upload=True)
                started["zip_dir"].assert_called_once_with(src_dir)
                started["init"].assert_called_once()
                self.assertFalse(_os.path.exists(fake_zip), "temp zip was not cleaned up")
            finally:
                for m in list(mocks.values()) + [zip_dir_mock]:
                    m.stop()
        finally:
            if _os.path.exists(fake_zip):
                _os.unlink(fake_zip)
            if _os.path.isdir(src_dir):
                _os.rmdir(src_dir)

    def test_annotation_overwrite_defaults_false(self):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as fh:
            fh.write(b"fake zip")
            zip_path = fh.name

        mocks = self._rfapi_mocks()
        started = {name: m.start() for name, m in mocks.items()}
        try:
            self.workspace.upload_dataset(dataset_path=zip_path, project_name=PROJECT_NAME)
            _, kwargs = started["init"].call_args
            self.assertEqual(kwargs.get("annotation_overwrite"), False)
        finally:
            for m in mocks.values():
                m.stop()
            import os as _os

            if _os.path.exists(zip_path):
                _os.unlink(zip_path)

    def test_annotation_overwrite_defaults_true_for_classification(self):
        import tempfile
        from types import SimpleNamespace

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as fh:
            fh.write(b"fake zip")
            zip_path = fh.name

        mocks = self._rfapi_mocks()
        mocks["project"] = patch(
            "roboflow.core.workspace.Workspace._get_or_create_project",
            return_value=(SimpleNamespace(id=f"{WORKSPACE_NAME}/{PROJECT_NAME}", type="classification"), False),
        )
        started = {name: m.start() for name, m in mocks.items()}
        try:
            self.workspace.upload_dataset(dataset_path=zip_path, project_name=PROJECT_NAME)
            _, kwargs = started["init"].call_args
            self.assertEqual(kwargs.get("annotation_overwrite"), True)
        finally:
            for m in mocks.values():
                m.stop()
            import os as _os

            if _os.path.exists(zip_path):
                _os.unlink(zip_path)

    def test_annotation_overwrite_explicit_passthrough(self):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as fh:
            fh.write(b"fake zip")
            zip_path = fh.name

        mocks = self._rfapi_mocks()
        started = {name: m.start() for name, m in mocks.items()}
        try:
            self.workspace.upload_dataset(dataset_path=zip_path, project_name=PROJECT_NAME, annotation_overwrite=True)
            _, kwargs = started["init"].call_args
            self.assertEqual(kwargs.get("annotation_overwrite"), True)
        finally:
            for m in mocks.values():
                m.stop()
            import os as _os

            if _os.path.exists(zip_path):
                _os.unlink(zip_path)

    def test_directory_default_stays_on_per_image(self):
        import tempfile

        src_dir = tempfile.mkdtemp()
        try:
            rfapi_mocks = self._rfapi_mocks()
            per_image = {
                "parser": patch(
                    "roboflow.util.folderparser.parsefolder",
                    return_value={"location": "/tmp/", "images": []},
                ),
            }
            started = {name: m.start() for name, m in {**rfapi_mocks, **per_image}.items()}
            try:
                result = self.workspace.upload_dataset(dataset_path=src_dir, project_name=PROJECT_NAME)
                self.assertIsNone(result)
                started["init"].assert_not_called()
                started["parser"].assert_called_once()
            finally:
                for m in list(rfapi_mocks.values()) + list(per_image.values()):
                    m.stop()
        finally:
            import os as _os

            _os.rmdir(src_dir)

    def test_use_zip_upload_with_is_prediction_raises(self):
        import tempfile

        from roboflow.adapters.rfapi import RoboflowError

        src_dir = tempfile.mkdtemp()
        try:
            mocks = self._rfapi_mocks()
            started = {name: m.start() for name, m in mocks.items()}
            try:
                with self.assertRaises(RoboflowError):
                    self.workspace.upload_dataset(
                        dataset_path=src_dir,
                        project_name=PROJECT_NAME,
                        use_zip_upload=True,
                        is_prediction=True,
                    )
                started["init"].assert_not_called()
            finally:
                for m in mocks.values():
                    m.stop()
        finally:
            import os as _os

            _os.rmdir(src_dir)

    def test_wait_false_returns_task_id_without_polling(self):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as fh:
            fh.write(b"fake")
            zip_path = fh.name

        mocks = self._rfapi_mocks()
        started = {name: m.start() for name, m in mocks.items()}
        try:
            result = self.workspace.upload_dataset(dataset_path=zip_path, project_name=PROJECT_NAME, wait=False)
            self.assertEqual(result, {"task_id": "task-123", "status": "pending"})
            started["status"].assert_not_called()
        finally:
            for m in mocks.values():
                m.stop()
            import os as _os

            if _os.path.exists(zip_path):
                _os.unlink(zip_path)

    def test_poll_loop_completes(self):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as fh:
            fh.write(b"fake")
            zip_path = fh.name

        responses_seq = [
            {"status": "running", "progress": {"current": "10%"}},
            {"status": "completed", "result": {"imageCount": 5}},
        ]
        mocks = self._rfapi_mocks(get_status_side_effect=responses_seq)
        sleep_mock = patch("roboflow.core.workspace.time.sleep", return_value=None)
        started = {name: m.start() for name, m in mocks.items()}
        started["sleep"] = sleep_mock.start()
        try:
            result = self.workspace.upload_dataset(dataset_path=zip_path, project_name=PROJECT_NAME, poll_interval=0.0)
            self.assertEqual(result, {"status": "completed", "result": {"imageCount": 5}})
            self.assertEqual(started["status"].call_count, 2)
        finally:
            for m in list(mocks.values()) + [sleep_mock]:
                m.stop()
            import os as _os

            if _os.path.exists(zip_path):
                _os.unlink(zip_path)

    def test_poll_loop_timeout(self):
        import tempfile

        from roboflow.adapters.rfapi import RoboflowError

        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as fh:
            fh.write(b"fake")
            zip_path = fh.name

        mocks = self._rfapi_mocks(get_status_return={"status": "running"})
        # Make time.monotonic advance past the deadline on the second call.
        monotonic_values = iter([1000.0, 1000.0, 9999.0])
        monotonic_mock = patch("roboflow.core.workspace.time.monotonic", side_effect=lambda: next(monotonic_values))
        sleep_mock = patch("roboflow.core.workspace.time.sleep", return_value=None)
        started = {name: m.start() for name, m in mocks.items()}
        started["monotonic"] = monotonic_mock.start()
        started["sleep"] = sleep_mock.start()
        try:
            with self.assertRaises(RoboflowError):
                self.workspace.upload_dataset(
                    dataset_path=zip_path, project_name=PROJECT_NAME, poll_timeout=1.0, poll_interval=0.0
                )
        finally:
            for m in list(mocks.values()) + [monotonic_mock, sleep_mock]:
                m.stop()
            import os as _os

            if _os.path.exists(zip_path):
                _os.unlink(zip_path)


class TestPerImageAnnotationOverwrite(RoboflowTest):
    """upload_dataset on a directory (per-image flow) forwards annotation_overwrite to the annotate POST."""

    def _upload(self, image, annotate_status=200, annotate_json=None, **kwargs):
        import re

        dataset = {
            "location": "/test/location/",
            "images": [
                {
                    "file": "img.jpg",
                    "split": "train",
                    "annotationfile": {"name": "annotation.coco.json", "rawText": "{}"},
                }
            ],
        }
        responses.add(
            responses.POST,
            re.compile(rf"{API_URL}/dataset/{PROJECT_NAME}/annotate/img-id\?.*"),
            json=annotate_json or {"success": True},
            status=annotate_status,
        )
        with (
            patch("roboflow.util.folderparser.parsefolder", return_value=dataset),
            patch("roboflow.core.project.Project.upload_image", return_value=(image, 0.1, 0)),
            patch("roboflow.core.workspace.Workspace._get_or_create_project", return_value=(self.project, False)),
            patch("builtins.print") as mock_print,
        ):
            self.workspace.upload_dataset(dataset_path="/test/dataset", project_name=PROJECT_NAME, **kwargs)
        annotate_calls = [c for c in responses.calls if "/annotate/" in c.request.url]
        logs = " ".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        return annotate_calls, logs

    @responses.activate
    def test_fresh_image_annotates_without_overwrite(self):
        calls, logs = self._upload({"id": "img-id", "success": True})
        self.assertEqual(len(calls), 1)
        self.assertNotIn("overwrite=true", calls[0].request.url)
        self.assertIn("annotations = OK", logs)

    @responses.activate
    def test_duplicate_without_overwrite_keeps_existing_annotations(self):
        calls, logs = self._upload(
            {"id": "img-id", "duplicate": True},
            annotate_status=409,
            annotate_json={"error": {"message": "Image was already annotated. To overwrite, pass overwrite=true."}},
        )
        self.assertEqual(len(calls), 1)
        self.assertNotIn("overwrite=true", calls[0].request.url)
        self.assertIn(
            "annotations = kept existing (pass --annotation-overwrite / annotation_overwrite=True to replace)", logs
        )

    @responses.activate
    def test_duplicate_with_overwrite_true_sends_overwrite(self):
        calls, _ = self._upload({"id": "img-id", "duplicate": True}, annotation_overwrite=True)
        self.assertEqual(len(calls), 1)
        self.assertIn("overwrite=true", calls[0].request.url)

    @responses.activate
    def test_classification_defaults_to_overwrite(self):
        self.project.type = "classification"
        calls, _ = self._upload({"id": "img-id", "duplicate": True})
        self.assertEqual(len(calls), 1)
        self.assertIn("overwrite=true", calls[0].request.url)

    def test_poll_loop_caps_sleep_and_passes_request_timeout(self):
        from unittest.mock import patch

        from roboflow.adapters.rfapi import RoboflowError
        from roboflow.core.workspace import _poll_zip_status

        now = [0.0]
        sleeps = []
        timeouts = []

        def fake_monotonic():
            return now[0]

        def fake_sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds

        def fake_get_status(api_key, ws, task_id, timeout=None):
            timeouts.append(timeout)
            return {"status": "running"}

        with (
            patch("roboflow.core.workspace.time.monotonic", side_effect=fake_monotonic),
            patch("roboflow.core.workspace.time.sleep", side_effect=fake_sleep),
            patch("roboflow.core.workspace.rfapi.get_zip_upload_status", side_effect=fake_get_status),
        ):
            with self.assertRaises(RoboflowError):
                _poll_zip_status("key", "ws", "task-1", poll_interval=10.0, poll_timeout=0.5)

        self.assertEqual(sleeps, [0.5])
        self.assertTrue(all(t is not None and t <= 0.5 for t in timeouts))

    @responses.activate
    def test_poll_request_timeout_raises_roboflow_error_without_api_key(self):
        from roboflow.core.workspace import _poll_zip_status

        url = f"{API_URL}/ws/upload/zip/task-1"
        responses.add(responses.GET, url, json={"status": "running"}, status=200)
        responses.add(
            responses.GET,
            url,
            body=requests.exceptions.ConnectTimeout(f"Max retries exceeded with url: {url}?api_key=secret-key"),
        )

        with self.assertRaises(RoboflowError) as ctx:
            _poll_zip_status("secret-key", "ws", "task-1", poll_interval=0, poll_timeout=60)

        self.assertIn("timed out after 60s (task_id=task-1, last_status=running)", str(ctx.exception))
        printed = "".join(traceback.format_exception(type(ctx.exception), ctx.exception, ctx.exception.__traceback__))
        self.assertNotIn("api_key=secret-key", printed)
