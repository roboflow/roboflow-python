import tempfile
import unittest
from unittest.mock import patch

import responses

from roboflow.adapters.rfapi import RoboflowError
from roboflow.config import API_URL
from roboflow.core.workspace import Workspace

API_KEY = "test-key"
PROJECT_URL = f"{API_URL}/ws/my-dataset?api_key={API_KEY}"
CREATE_URL = f"{API_URL}/ws/projects?api_key={API_KEY}"


class TestUploadDatasetProjectLookup(unittest.TestCase):
    def setUp(self):
        info = {"workspace": {"name": "ws", "url": "ws", "projects": [], "members": []}}
        self.workspace = Workspace(info, API_KEY, "ws", "coco")

    def upload(self):
        with tempfile.TemporaryDirectory() as empty_dataset:
            self.workspace.upload_dataset(empty_dataset, "my-dataset")

    @responses.activate
    def test_lookup_failure_does_not_create_a_project(self):
        for status in (429, 500, 502, 503):
            with self.subTest(status=status):
                responses.reset()
                responses.add(responses.GET, PROJECT_URL, body="try again later", status=status)
                responses.add(responses.POST, CREATE_URL, json={"id": "ws/my-dataset-abcde"}, status=200)

                with (
                    patch("roboflow.core.project.Project") as project,
                    self.assertRaises(RoboflowError) as raised,
                ):
                    self.upload()

                self.assertEqual(raised.exception.status_code, status)
                project.assert_not_called()
                self.assertEqual([call.request.method for call in responses.calls], ["GET"])

    @responses.activate
    def test_missing_project_is_still_created(self):
        responses.add(responses.GET, PROJECT_URL, json={"error": "not found"}, status=404)
        responses.add(responses.POST, CREATE_URL, json={"id": "ws/my-dataset"}, status=200)

        with patch("roboflow.core.project.Project"):
            self.upload()

        self.assertEqual([call.request.method for call in responses.calls], ["GET", "POST"])


if __name__ == "__main__":
    unittest.main()
