"""The CLI uses the SDK transport and the same optimistic revision fields."""

import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from typer.testing import CliRunner

from roboflow.cli import _reorder_argv, app
from roboflow.core.custom_blocks import CustomBlocks


class TestCustomBlocks(unittest.TestCase):
    @patch("requests.sessions.Session.send")
    def test_invalid_header_never_prints_key(self, send):
        for flags in ([], ["--json"]):
            with self.subTest(flags=flags):
                result = CliRunner().invoke(
                    app,
                    [*flags, "--workspace", "line-a", "custom-block", "list"],
                    env={"ROBOFLOW_API_KEY": "dummy-malformed-key\r\n"},
                )
                self.assertEqual(result.exit_code, 2)
                self.assertNotIn("dummy-malformed-key", result.output + result.stderr)
                self.assertIn("line breaks", result.stderr)
                if flags:
                    self.assertIn("hint", json.loads(result.stderr)["error"])
        send.assert_not_called()

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_cli_follows_run_pages_once_and_returns_all_results(self, request):
        token = str(uuid4())
        request.side_effect = [
            Mock(status_code=200, json=lambda: {"results": [{"id": "a"}], "continuation": token}),
            Mock(status_code=200, json=lambda: {"results": [{"id": "b"}], "run": {"scope": "all"}}),
        ]
        body = {"version": 1, "draftId": None, "includeOutputs": True}
        command = ["--json", "--workspace", "line-a", "--api-key", "test-token", "custom-block"]
        args = command + ["run-tests", str(uuid4()), "--body", json.dumps(body)]
        result = CliRunner().invoke(app, args)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual([c.kwargs["json"] for c in request.call_args_list], [body, {**body, "continuation": token}])
        self.assertEqual(json.loads(result.stdout)["results"], [{"id": "a"}, {"id": "b"}])

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_check_preserves_draft_revision_and_returns_final_report(self, request):
        block, draft, token = str(uuid4()), str(uuid4()), str(uuid4())
        target = {"version": 2, "draftId": draft}
        cases = [{"id": "first", "status": "passed"}, {"id": "last", "status": "failed"}]
        report = {"version": 3, "checkId": str(uuid4()), "cases": cases}
        request.side_effect = [
            Mock(status_code=200, json=lambda: {"results": cases[:1], "continuation": token}),
            Mock(status_code=200, json=lambda: dict(report)),
        ]

        result = CustomBlocks("test-token", "line-a").check(block, target)

        self.assertEqual(result, report)
        self.assertEqual(target, {"version": 2, "draftId": draft})
        self.assertEqual(
            [c.kwargs["json"] for c in request.call_args_list], [target, {**target, "continuation": token}]
        )

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_sdk_warns_about_previous_pages_without_replaying(self, request):
        from roboflow.adapters.rfapi import RoboflowError

        request.side_effect = [
            Mock(status_code=200, json=lambda: {"continuation": str(uuid4())}),
            Mock(status_code=409, json=lambda: {"error": "Expired."}),
        ]
        with self.assertRaisesRegex(RoboflowError, "credits") as caught:
            CustomBlocks("test-token", "line-a").run_tests(str(uuid4()), {"version": 1, "draftId": None})
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(request.call_count, 2)

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_cli_warns_on_timeout_on_any_page(self, request):
        from requests.exceptions import Timeout

        args = ["--json", "--workspace", "line-a", "--api-key", "test-token", "custom-block"]
        for pages in ([], [Mock(status_code=200, json=lambda: {"continuation": str(uuid4())})]):
            with self.subTest(completed_pages=len(pages)):
                request.reset_mock()
                request.side_effect = [*pages, Timeout("private transport details")]
                result = CliRunner().invoke(
                    app, args + ["run-tests", str(uuid4()), "--body", '{"version":1,"draftId":null}']
                )
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("credits", result.stderr)
                self.assertNotIn("private transport", result.stderr)
                self.assertEqual(request.call_count, len(pages) + 1)

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_imported_binding_survives_sdk_read_and_cli_save(self, request):
        block = str(uuid4())
        binding = {
            "type": "DynamicInputDefinition",
            "selector_types": ["input_parameter"],
            "selector_data_kind": {"input_parameter": ["integer"]},
            "value_types": ["integer"],
            "has_default_value": True,
            "default_value": 0,
        }
        definition = {
            "name": "Counter",
            "description": "",
            "inputs": [{"name": "count", "kinds": ["integer"], "binding": binding}],
            "outputs": [{"name": "total", "kinds": ["integer"]}],
            "code": 'def run(self, count) -> BlockResult:\n    return {"total": count}',
            "accepts_batch_input": False,
            "accepts_empty_values": True,
        }
        request.return_value = Mock(status_code=200, json=lambda: {"definition": definition})
        published = CustomBlocks("test-token", "line-a").get(block, version=1)
        body = {"definition": published["definition"], "expectedVersion": 1, "expectedDraftId": None}
        command = ["--json", "--workspace", "line-a", "--api-key", "test-token", "custom-block"]
        result = CliRunner().invoke(app, command + ["save-draft", block, "--body", "-"], input=json.dumps(body))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(request.call_args.kwargs["json"]["definition"], definition)

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_folder_access_and_confirmed_move(self, request):
        runner = CliRunner()
        cmd = ["--workspace", "line-a", "--api-key", "test-token", "--json", "custom-block"]
        request.return_value = Mock(status_code=200, json=lambda: {"canPublish": False})
        result = runner.invoke(app, cmd + ["access", "--folder-id", "QaA"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(request.call_args.kwargs["params"], {"folderId": "QaA"})
        self.assertFalse(json.loads(result.stdout)["canPublish"])
        block = str(uuid4())
        body = {"expectedVersion": 1, "expectedFolderId": "QaA", "folderId": None}
        args = cmd + ["move", block, "--body", json.dumps(body)]
        self.assertNotEqual(runner.invoke(app, args).exit_code, 0)
        request.assert_called_once()
        request.return_value = Mock(status_code=204)
        result = runner.invoke(app, args + ["--yes"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertTrue(request.call_args.args[1].endswith(f"/{block}/move"))
        self.assertEqual(request.call_args.kwargs["json"], body)
        self.assertEqual(json.loads(result.stdout), {})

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

    @patch("roboflow.adapters.customblocksapi.http.request")
    def test_read_published_outputs(self, request):
        request.return_value = Mock(status_code=200, json=lambda: {"versions": []})
        args = [
            "--workspace",
            "line-a",
            "--api-key",
            "test-token",
            "custom-block",
            "history",
            str(uuid4()),
            "--output-version",
            "2",
            "--json",
        ]
        result = CliRunner().invoke(app, _reorder_argv(args))
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(request.call_args.kwargs["params"], {"outputVersion": "2"})
