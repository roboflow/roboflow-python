"""Failed model uploads must raise instead of being reported as success.

Regression tests for https://github.com/roboflow/roboflow-python/issues/545:
``Version.deploy()`` / ``Workspace.deploy_model()`` used to catch upload
errors, print them, and return normally, so scripts and the
``roboflow model upload`` CLI could not detect a failed upload.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import responses

from roboflow.adapters import rfapi
from roboflow.core.workspace import Workspace
from tests.helpers import get_version

SIGNED_URL = "https://storage.example.com/signed-upload"


def _bundle():
    return SimpleNamespace(
        model_type="yolov8n",
        archive_path=SimpleNamespace(name="roboflow_deploy.zip"),
    )


class _ArchiveMixin:
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model_path = folder.name
        with open(os.path.join(self.model_path, "roboflow_deploy.zip"), "wb") as archive:
            archive.write(b"fake-weights-archive")


class TestVersionDeployErrors(_ArchiveMixin, unittest.TestCase):
    def _deploy(self):
        with patch(
            "roboflow.core.version.package_custom_weights_interactive",
            return_value=_bundle(),
        ):
            return get_version().deploy("yolov8n", self.model_path, "weights/best.pt")

    @responses.activate
    def test_signed_url_failure_raises(self):
        responses.add(
            responses.GET,
            "https://api.roboflow.com/Test Workspace Name/Test Project Name/1/uploadModel",
            status=500,
        )
        with self.assertRaises(rfapi.RoboflowError) as ctx:
            self._deploy()
        self.assertEqual(ctx.exception.status_code, 500)

    @responses.activate
    def test_rate_limited_signed_url_raises(self):
        responses.add(
            responses.GET,
            "https://api.roboflow.com/Test Workspace Name/Test Project Name/1/uploadModel",
            status=429,
        )
        with self.assertRaises(rfapi.RoboflowError) as ctx:
            self._deploy()
        self.assertEqual(ctx.exception.status_code, 429)

    @responses.activate
    def test_missing_upload_url_raises(self):
        responses.add(
            responses.GET,
            "https://api.roboflow.com/Test Workspace Name/Test Project Name/1/uploadModel",
            json={"status": "ok"},
        )
        with self.assertRaisesRegex(rfapi.RoboflowError, "did not include an upload URL"):
            self._deploy()

    @responses.activate
    def test_put_failure_raises(self):
        responses.add(
            responses.GET,
            "https://api.roboflow.com/Test Workspace Name/Test Project Name/1/uploadModel",
            json={"url": SIGNED_URL},
        )
        responses.add(responses.PUT, SIGNED_URL, status=403)
        with self.assertRaises(rfapi.RoboflowError) as ctx:
            self._deploy()
        self.assertEqual(ctx.exception.status_code, 403)

    @responses.activate
    def test_successful_deploy_still_returns_normally(self):
        responses.add(
            responses.GET,
            "https://api.roboflow.com/Test Workspace Name/Test Project Name/1/uploadModel",
            json={"url": SIGNED_URL},
        )
        responses.add(responses.PUT, SIGNED_URL, status=200)
        self.assertIsNone(self._deploy())


class TestWorkspaceDeployModelErrors(_ArchiveMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.workspace = Workspace(
            {
                "workspace": {
                    "name": "Test",
                    "projects": [{"id": "test-ws/proj1", "type": "object-detection"}],
                    "url": "test-ws",
                }
            },
            api_key="test-key",
            default_workspace="test-ws",
            model_format="yolov8",
        )

    def _deploy(self):
        with patch(
            "roboflow.util.model_processor.package_custom_weights_interactive",
            return_value=_bundle(),
        ):
            return self.workspace.deploy_model(
                model_type="yolov8n",
                model_path=self.model_path,
                project_ids=["proj1"],
                model_name="my-model",
            )

    @responses.activate
    def test_prepare_upload_failure_raises(self):
        responses.add(
            responses.POST,
            "https://api.roboflow.com/test-ws/models/prepareUpload",
            status=500,
            body="server exploded",
        )
        with self.assertRaises(rfapi.RoboflowError) as ctx:
            self._deploy()
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertIn("server exploded", str(ctx.exception))

    @responses.activate
    def test_put_failure_raises(self):
        responses.add(
            responses.POST,
            "https://api.roboflow.com/test-ws/models/prepareUpload",
            json={"url": SIGNED_URL},
        )
        responses.add(responses.PUT, SIGNED_URL, status=403)
        with self.assertRaises(rfapi.RoboflowError) as ctx:
            self._deploy()
        self.assertEqual(ctx.exception.status_code, 403)

    @responses.activate
    def test_successful_deploy_still_returns_normally(self):
        responses.add(
            responses.POST,
            "https://api.roboflow.com/test-ws/models/prepareUpload",
            json={"url": SIGNED_URL},
        )
        responses.add(responses.PUT, SIGNED_URL, status=200)
        self.assertIsNone(self._deploy())


if __name__ == "__main__":
    unittest.main()


class TestCliModelUploadFailure(unittest.TestCase):
    """The CLI must exit non-zero and never print "uploaded" on failure."""

    @patch("roboflow.Roboflow")
    def test_failed_deploy_exits_nonzero_without_uploaded_status(self, mock_rf_cls):
        import io
        import sys
        from unittest.mock import MagicMock

        from roboflow.cli.handlers.model import _upload_model

        mock_version = MagicMock()
        mock_version.deploy.side_effect = rfapi.RoboflowError(
            "Failed to get the model upload URL: 500 Server Error", status_code=500
        )
        mock_project = MagicMock()
        mock_project.version.return_value = mock_version
        mock_workspace = MagicMock()
        mock_workspace.project.return_value = mock_project
        mock_rf_cls.return_value.workspace.return_value = mock_workspace

        args = SimpleNamespace(
            json=True,
            api_key="test-key",
            workspace="test-ws",
            project=["proj1"],
            version_number=1,
            model_type="yolov8",
            model_path="/path/to/model",
            filename="weights/best.pt",
            model_name=None,
        )
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            with self.assertRaises(SystemExit) as ctx:
                _upload_model(args)
        finally:
            sys.stdout = old_stdout
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertNotIn('"uploaded"', buf.getvalue())
