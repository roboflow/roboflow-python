"""Unit tests for module-level helpers in roboflow.core.workspace."""

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from roboflow.adapters.rfapi import AnnotationSaveError, ImageUploadError, RoboflowError
from roboflow.core.workspace import Workspace, _poll_zip_status, _zip_directory


def _make_workspace():
    return Workspace(
        {"workspace": {"name": "Test", "projects": [], "url": "test-ws"}},
        api_key="test-key",
        default_workspace="test-ws",
        model_format="yolov8",
    )


class TestTwoStage(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.workspace = _make_workspace()
        self.detector = Mock(type="object-detection")
        self.classifier = Mock(type="classification")
        projects = {"detector": self.detector, "classifier": self.classifier}
        lookup = patch.object(self.workspace, "project", side_effect=projects.__getitem__)
        lookup.start()
        self.addCleanup(lookup.stop)
        self.detect = self.detector.version.return_value.model.predict
        self.classify = self.classifier.version.return_value.model.predict
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = os.path.join(folder.name, "source.png")
        image = Image.new("RGB", (6, 4))
        image.putdata([(x, y, 127) for y in range(4) for x in range(6)])
        image.save(self.source)

    def run_two_stage(self):
        return self.workspace.two_stage(self.source, "detector", 1, "classifier", 2)

    def test_classifies_each_crop_in_detection_order(self):
        from PIL import Image

        from roboflow.config import CLASSIFICATION_MODEL
        from roboflow.util.prediction import PredictionGroup

        self.detect.return_value = [
            {"x": 5, "y": 2, "width": 2, "height": 4},
            {"x": 2, "y": 1, "width": 1, "height": 1},
            {"x": 2, "y": 2, "width": 3, "height": 2},
        ]
        seen = []

        def classify_crop(filename):
            with Image.open(filename) as crop:
                seen.append((crop.size, crop.getpixel((0, 0))))
                return PredictionGroup.create_prediction_group(
                    {"top": str(len(seen)), "confidence": 0.9}, filename, CLASSIFICATION_MODEL, crop.size
                )

        self.classify.side_effect = classify_crop
        predictions = self.run_two_stage()
        self.assertEqual([p["top"] for p in predictions], ["1", "2", "3"])
        self.assertEqual(seen, [((2, 4), (4, 0, 127)), ((1, 1), (2, 1, 127)), ((3, 2), (1, 1, 127))])
        self.detect.assert_called_once_with(self.source)
        self.assertEqual(self.classify.call_count, 3)
        for call in self.classify.call_args_list:
            self.assertFalse(Path(call.args[0]).exists())

    def test_no_detections(self):
        self.detect.return_value = []
        self.assertEqual(self.run_two_stage(), [])
        self.detect.assert_called_once_with(self.source)
        self.classify.assert_not_called()

    def test_classification_failure_cleans_up_crop(self):
        self.detect.return_value = [{"x": 1, "y": 1, "width": 2, "height": 2}]
        self.classify.side_effect = RuntimeError("classification failed")
        with self.assertRaisesRegex(RuntimeError, "classification failed"):
            self.run_two_stage()
        self.assertFalse(Path(self.classify.call_args.args[0]).exists())

    def test_unsupported_second_stage(self):
        self.classifier.type = "object-detection"
        self.detect.return_value = [{"x": 1, "y": 1, "width": 2, "height": 2}]
        self.assertEqual(self.run_two_stage(), [])
        self.classify.assert_not_called()


class TestZipDirectory(unittest.TestCase):
    def test_filters_hidden_and_junk_entries(self):
        with tempfile.TemporaryDirectory() as src:
            # Real content
            with open(os.path.join(src, "sample.jpg"), "wb") as fh:
                fh.write(b"jpg bytes")
            # Hidden / junk files at the top level
            with open(os.path.join(src, ".DS_Store"), "wb") as fh:
                fh.write(b"x")
            with open(os.path.join(src, "Thumbs.db"), "wb") as fh:
                fh.write(b"x")
            # macOS junk directory
            mac_dir = os.path.join(src, "__MACOSX")
            os.mkdir(mac_dir)
            with open(os.path.join(mac_dir, "whatever.txt"), "wb") as fh:
                fh.write(b"x")
            # Hidden directory
            hidden_dir = os.path.join(src, ".hidden")
            os.mkdir(hidden_dir)
            with open(os.path.join(hidden_dir, "inside.txt"), "wb") as fh:
                fh.write(b"x")

            zip_path = _zip_directory(src)
            try:
                with zipfile.ZipFile(zip_path) as zf:
                    names = set(zf.namelist())
                self.assertEqual(names, {"sample.jpg"})
            finally:
                os.unlink(zip_path)


class TestDatasetUploadResults(unittest.TestCase):
    @patch("roboflow.util.folderparser.parsefolder", return_value={"location": "/dataset", "images": []})
    def test_default_success_return_is_backward_compatible(self, parsefolder):
        workspace = _make_workspace()
        project = MagicMock(id="test-ws/project", type="object-detection")
        with patch.object(workspace, "_get_or_create_project", return_value=(project, False)):
            self.assertIsNone(workspace.upload_dataset("/dataset", "project"))

    @patch("roboflow.util.folderparser.parsefolder")
    def test_counts_uploaded_and_duplicate_images(self, parsefolder):
        project = MagicMock(id="test-ws/project", type="object-detection")
        project.upload_image.side_effect = [
            ({"id": "new", "success": True}, 0.1, 0),
            ({"id": "existing", "duplicate": True}, 0.1, 0),
        ]
        parsefolder.return_value = {
            "location": "/dataset",
            "images": [{"file": f"/{name}.jpg", "split": "train"} for name in ("new", "existing")],
        }
        workspace = _make_workspace()
        with patch.object(workspace, "_get_or_create_project", return_value=(project, False)):
            result = workspace.upload_dataset("/dataset", "project", num_workers=1, return_summary=True)
        self.assertEqual(result, {"uploaded": 1, "duplicates": 1})

    @patch("roboflow.util.folderparser.parsefolder")
    def test_reports_all_failures_after_attempting_every_image(self, parsefolder):
        project = MagicMock(id="test-ws/project", type="object-detection")

        def upload_image(image_path, **kwargs):
            if image_path.endswith("image.jpg"):
                raise ImageUploadError("Upload rejected")
            if image_path.endswith("unexpected.jpg"):
                raise ValueError("Invalid image")
            return {"id": image_path, "success": True}, 0.1, 0

        project.upload_image.side_effect = upload_image
        project.save_annotation.side_effect = AnnotationSaveError("Annotation rejected")
        parsefolder.return_value = {
            "location": "/dataset",
            "images": [
                {"file": "/image.jpg", "split": "train"},
                {"file": "/annotation.jpg", "split": "train", "annotationfile": {"file": "/annotation.xml"}},
                {"file": "/unexpected.jpg", "split": "train"},
                {"file": "/ok.jpg", "split": "train"},
            ],
        }
        workspace = _make_workspace()
        with patch.object(workspace, "_get_or_create_project", return_value=(project, False)):
            with self.assertRaisesRegex(RoboflowError, "failed for 3 of 4 images") as raised:
                workspace.upload_dataset("/dataset", "project", num_workers=2)
        self.assertEqual(project.upload_image.call_count, 4)
        for message in (
            "image.jpg: Upload rejected",
            "annotation.jpg: annotations: Annotation rejected",
            "unexpected.jpg: Invalid image",
        ):
            self.assertIn(message, str(raised.exception))

    @patch("roboflow.adapters.rfapi.get_zip_upload_status")
    def test_failed_zip_processing_raises(self, get_status):
        get_status.return_value = {"status": "failed", "error": "Invalid annotations"}
        with self.assertRaisesRegex(RoboflowError, "task_id=task-1.*Invalid annotations"):
            _poll_zip_status("key", "workspace", "task-1", 0, 10)


class TestWorkspaceAsyncTasks(unittest.TestCase):
    @patch("roboflow.adapters.rfapi.fork_project")
    def test_fork_project_uses_workspace_destination(self, mock_fork):
        workspace = _make_workspace()
        mock_fork.return_value = {"taskId": "task-1", "url": "poll-url"}

        result = workspace.fork_project(url="source-ws/source-project")

        self.assertEqual(result, {"taskId": "task-1", "url": "poll-url"})
        mock_fork.assert_called_once_with(
            "test-key",
            "test-ws",
            url="source-ws/source-project",
            source_project_slug=None,
        )

    @patch("roboflow.adapters.rfapi.fork_project")
    def test_fork_project_accepts_explicit_source_slug(self, mock_fork):
        workspace = _make_workspace()
        mock_fork.return_value = {"taskId": "task-1", "url": "poll-url"}

        workspace.fork_project(source_project_slug="source-project")

        mock_fork.assert_called_once_with(
            "test-key",
            "test-ws",
            url=None,
            source_project_slug="source-project",
        )

    @patch("roboflow.adapters.rfapi.get_async_task")
    def test_get_async_task_uses_workspace_destination(self, mock_get):
        workspace = _make_workspace()
        mock_get.return_value = {"taskId": "task-1", "status": "running"}

        result = workspace.get_async_task("task-1")

        self.assertEqual(result, {"taskId": "task-1", "status": "running"})
        mock_get.assert_called_once_with("test-key", "test-ws", "task-1")


class TestWorkspaceImageMetadata(unittest.TestCase):
    @patch("roboflow.adapters.rfapi.update_image_metadata")
    def test_update_image_metadata_delegates(self, mock_update):
        workspace = _make_workspace()
        mock_update.return_value = {"success": True}

        result = workspace.update_image_metadata(
            "img-1",
            metadata={"quality": 95},
            remove_metadata=["old"],
            add_tags=["reviewed"],
            remove_tags=["pending"],
        )

        self.assertEqual(result, {"success": True})
        mock_update.assert_called_once_with(
            api_key="test-key",
            workspace_url="test-ws",
            image_id="img-1",
            metadata={"quality": 95},
            remove_metadata=["old"],
            add_tags=["reviewed"],
            remove_tags=["pending"],
        )

    @patch("roboflow.adapters.rfapi.update_image_metadata")
    def test_update_image_metadata_propagates_error(self, mock_update):
        from roboflow.adapters.rfapi import RoboflowError

        workspace = _make_workspace()
        mock_update.side_effect = RoboflowError('{"error": {"message": "Invalid tag"}}')

        with self.assertRaises(RoboflowError):
            workspace.update_image_metadata("img-1", add_tags=["bad tag"])

    @patch("roboflow.adapters.rfapi.batch_update_image_metadata")
    def test_batch_update_returns_enqueue_response_without_wait(self, mock_batch):
        workspace = _make_workspace()
        mock_batch.return_value = {"taskId": "task-9", "url": "https://api.test/poll"}
        updates = [{"imageId": "img-1", "addTags": ["t"]}]

        result = workspace.batch_update_image_metadata(updates)

        self.assertEqual(result, {"taskId": "task-9", "url": "https://api.test/poll"})
        mock_batch.assert_called_once_with(
            api_key="test-key",
            workspace_url="test-ws",
            updates=updates,
        )

    @patch("roboflow.core.async_tasks.time.sleep", lambda *_: None)
    @patch("roboflow.adapters.rfapi.get_async_task_at")
    @patch("roboflow.adapters.rfapi.batch_update_image_metadata")
    def test_batch_update_wait_polls_until_terminal(self, mock_batch, mock_poll):
        workspace = _make_workspace()
        mock_batch.return_value = {"taskId": "task-9", "url": "https://api.test/poll"}
        final = {
            "taskId": "task-9",
            "status": "completed",
            "result": {"totalProcessed": 2, "succeeded": 2, "failed": 0, "failedItems": []},
        }
        mock_poll.side_effect = [
            {"taskId": "task-9", "status": "running"},
            final,
        ]

        result = workspace.batch_update_image_metadata([{"imageId": "img-1", "addTags": ["t"]}], wait=True)

        self.assertEqual(result, final)
        self.assertEqual(mock_poll.call_count, 2)
        mock_poll.assert_called_with("test-key", "https://api.test/poll")

    @patch("roboflow.core.async_tasks.time.sleep", lambda *_: None)
    @patch("roboflow.adapters.rfapi.get_async_task")
    @patch("roboflow.adapters.rfapi.batch_update_image_metadata")
    def test_batch_update_wait_falls_back_to_task_id_poll(self, mock_batch, mock_get):
        workspace = _make_workspace()
        mock_batch.return_value = {"taskId": "task-9"}  # no polling url in response
        mock_get.return_value = {"taskId": "task-9", "status": "completed", "result": {}}

        result = workspace.batch_update_image_metadata([{"imageId": "img-1", "addTags": ["t"]}], wait=True)

        self.assertEqual(result["status"], "completed")
        mock_get.assert_called_once_with("test-key", "test-ws", "task-9")


if __name__ == "__main__":
    unittest.main()
