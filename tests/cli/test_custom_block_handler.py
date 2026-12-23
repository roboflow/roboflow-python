"""The CLI uses the SDK transport and the same optimistic revision fields."""

import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from typer.testing import CliRunner

from roboflow.cli import _reorder_argv, app
from roboflow.core.custom_blocks import CustomBlocks


class TestCustomBlocks(unittest.TestCase):
    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_draft_and_published_revisions(self, request):
        client = CustomBlocks("test-token", "line-a")
        block = str(uuid4())
        request.return_value = Mock(status_code=200, json=lambda: {"run": {"cases": []}})
        target = {"version": 1, "draftId": None, "includeOutputs": False}
        client.run_tests(block, target)
        args, kwargs = request.call_args
        self.assertEqual(args[0], "POST")
        self.assertTrue(args[1].endswith(f"/line-a/custom-blocks/{block}/runs"))
        self.assertEqual(kwargs["json"], target)
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-token")
        self.assertFalse(kwargs["allow_redirects"])
        client.get(block, version=1)
        self.assertEqual(request.call_args.kwargs["params"], {"version": "1"})
        with self.assertRaises(ValueError):
            client.get("../another-block")
        self.assertEqual(request.call_count, 2)

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_cli_preserves_input_and_requires_intent_to_delete(self, request):
        block, draft = str(uuid4()), str(uuid4())
        command = ["--json", "--workspace", "line-a", "--api-key", "test-token", "custom-block"]
        runner = CliRunner()
        body = {"version": 0, "draftId": draft}
        request.return_value = Mock(status_code=200, json=lambda: {"checkId": "report"})
        result = runner.invoke(app, command + ["check", block, "--body", "-"], input=json.dumps(body))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.stdout), {"checkId": "report"})
        self.assertEqual(request.call_args.kwargs["json"], body)
        remove = command + [
            "discard-draft",
            block,
            "--body",
            json.dumps({"expectedVersion": 0, "expectedDraftId": draft}),
        ]
        result = runner.invoke(app, remove)
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(request.call_count, 1)
        request.return_value = Mock(status_code=409, json=lambda: {"error": "The draft changed."})
        result = runner.invoke(app, remove + ["--yes"])
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Refresh", json.loads(result.stderr)["error"]["hint"])

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_cli_get_pinned_version_survives_global_flag_reordering(self, request):
        request.return_value = Mock(status_code=200, json=lambda: {"version": 2})
        args = [
            "--workspace",
            "line-a",
            "--api-key",
            "test-token",
            "custom-block",
            "get",
            str(uuid4()),
            "--block-version",
            "2",
            "--json",
        ]
        result = CliRunner().invoke(app, _reorder_argv(args))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(request.call_args.kwargs["params"], {"version": "2"})
        self.assertEqual(json.loads(result.stdout)["version"], 2)
