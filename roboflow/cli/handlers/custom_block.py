"""Manage the workspace Custom Block library."""

from __future__ import annotations

from typing import Annotated, Any, Callable, Optional

import typer
from requests.exceptions import InvalidHeader, RequestException

from roboflow.cli._compat import SortedGroup, ctx_to_args
from roboflow.cli._json_input import load_object
from roboflow.cli._output import confirm_destructive, output, output_error, suppress_sdk_output
from roboflow.cli._resolver import resolve_ws_and_key

custom_block_app = typer.Typer(
    cls=SortedGroup, help="Create, test and publish reusable Python blocks", no_args_is_help=True
)

BlockId = Annotated[str, typer.Argument(help="Block UUID. Choose a new UUID when creating a draft.")]
Body = Annotated[str, typer.Option("--body", "-b", help="REST JSON object, @file.json or - for stdin")]
Yes = Annotated[bool, typer.Option("--yes", "-y", help="Confirm this change")]


def _invoke(args: Any, action: Callable[..., Any], prompt: Optional[str] = None) -> None:
    from roboflow.adapters.rfapi import RoboflowError
    from roboflow.core.custom_blocks import CustomBlocks

    resolved = resolve_ws_and_key(args)
    if not resolved:
        return
    workspace, key = resolved
    if prompt and not confirm_destructive(args, prompt):
        return
    try:
        with suppress_sdk_output(args):
            result = action(CustomBlocks(key, workspace))
    except RoboflowError as exc:
        status = exc.status_code
        hint = {
            401: "Check your API key or run 'roboflow auth login'.",
            403: "Check Custom Blocks access, key scopes and workspace permissions.",
            404: "Check key scopes, folder access, the block UUID and draft credential.",
            409: "Refresh the block location and revisions, then review the changes.",
        }.get(status, "Check the Custom Block request and try again.")
        output_error(args, str(exc), hint=hint, exit_code=2 if status in (401, 403) else 3 if status == 404 else 1)
        return
    except InvalidHeader:
        output_error(args, "Invalid request header.", hint="Check your API key for spaces or line breaks.", exit_code=2)
        return
    except RequestException:
        output_error(
            args, "Custom Block request failed.", hint="Check your connection and the latest state before retrying."
        )
        return
    except ValueError as exc:
        output_error(args, str(exc), hint="Check the block UUID and JSON body.")
        return
    except Exception:
        output_error(
            args, "Custom Block request failed.", hint="Check your connection and the latest state before retrying."
        )
        return
    output(args, result)


@custom_block_app.command("list")
def list_blocks(ctx: typer.Context, published_only: bool = False, archived_only: bool = False) -> None:
    """List visible blocks. Optional publishedOnly or archivedOnly boolean."""
    args = ctx_to_args(ctx)
    _invoke(args, lambda client: client.list(published_only=published_only, archived_only=archived_only))


@custom_block_app.command("access")
def access(
    ctx: typer.Context,
    folder_id: Annotated[Optional[str], typer.Option(help="Folder ID. Omit for the workspace library.")] = None,
) -> None:
    """Show what this credential can do in a library."""
    _invoke(ctx_to_args(ctx), lambda client: client.access(folder_id=folder_id))


@custom_block_app.command("sources")
def sources(ctx: typer.Context) -> None:
    """List eligible Workflows and inline Python steps for promotion."""
    args = ctx_to_args(ctx)
    _invoke(args, lambda client: client.sources())


@custom_block_app.command("get")
def get(
    ctx: typer.Context,
    block_id: BlockId,
    block_version: Annotated[Optional[int], typer.Option(min=1, help="Published block version to read.")] = None,
) -> None:
    """Read the current draft or latest release. Use --block-version for a pinned Workflow definition."""
    args = ctx_to_args(ctx)
    _invoke(args, lambda client: client.get(block_id, version=block_version))


@custom_block_app.command("usage")
def usage(ctx: typer.Context, block_id: BlockId) -> None:
    """List saved and deployed Workflow pins and local modifications."""
    args = ctx_to_args(ctx)
    _invoke(args, lambda client: client.usage(block_id))


@custom_block_app.command("history")
def history(
    ctx: typer.Context,
    block_id: BlockId,
    output_version: Annotated[
        Optional[int], typer.Option(min=1, help="Include saved outputs for this proposed or published version.")
    ] = None,
) -> None:
    """Read draft and published check reports."""
    args = ctx_to_args(ctx)
    _invoke(args, lambda client: client.history(block_id, output_version=output_version))


@custom_block_app.command("save-draft")
def save_draft(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Create or update a private draft with definition, expectedVersion, expectedDraftId and
    optional folderId or sourceWorkflowId. Promotion inherits the source folder."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.save_draft(block_id, payload))


@custom_block_app.command("discard-draft")
def discard_draft(ctx: typer.Context, block_id: BlockId, body: Body, yes: Yes = False) -> None:
    """Delete a private draft with expectedVersion and expectedDraftId. Also deletes tests for a
    never-published block."""
    args = ctx_to_args(ctx, yes=yes)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.discard_draft(block_id, payload), "Discard Custom Block Draft?")


@custom_block_app.command("publish")
def publish(ctx: typer.Context, block_id: BlockId, body: Body, yes: Yes = False) -> None:
    """Publish the reviewed draft with definition, expectedVersion, expectedDraftId, optional
    checkId, changeNote and acknowledged."""
    args = ctx_to_args(ctx, yes=yes)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.publish(block_id, payload), "Publish Custom Block?")


@custom_block_app.command("move")
def move(ctx: typer.Context, block_id: BlockId, body: Body, yes: Yes = False) -> None:
    """Move all versions and shared tests. Supply expectedVersion, expectedFolderId and folderId.
    Use null for the workspace library. Existing Workflow pins keep their code."""
    args = ctx_to_args(ctx, yes=yes)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.move(block_id, payload), "Move this block and change who can access it?")


@custom_block_app.command("archive")
def archive(ctx: typer.Context, block_id: BlockId, body: Body, yes: Yes = False) -> None:
    """Archive a published block at expectedVersion. Existing pins keep working."""
    args = ctx_to_args(ctx, yes=yes)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.archive(block_id, payload), "Archive Custom Block?")


@custom_block_app.command("restore")
def restore(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Restore the block with expectedVersion and expectedArchivedAt."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.restore(block_id, payload))


@custom_block_app.command("list-tests")
def list_tests(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Read tests and inputs visible at version and draftId. Includes saved media."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.list_tests(block_id, payload))


@custom_block_app.command("create-tests")
def create_tests(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Add one to five cases with version, draftId, shared and tests."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.create_tests(block_id, payload))


@custom_block_app.command("save-test")
def save_test(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Save one test, including captured frames or approved baselines, with version, draftId,
    shared, expectedRevision and test."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.save_test(block_id, payload))


@custom_block_app.command("remove-test")
def remove_test(ctx: typer.Context, block_id: BlockId, body: Body, yes: Yes = False) -> None:
    """Remove a case with version, draftId, shared, testId and expectedRevision."""
    args = ctx_to_args(ctx, yes=yes)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.remove_test(block_id, payload), "Remove Custom Block Test?")


@custom_block_app.command("list-runs")
def list_runs(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """List shared runs for a release or private draft runs. Set includeOutputs to read saved results."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.list_runs(block_id, payload))


@custom_block_app.command("run-tests")
def run_tests(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Run saved tests on Serverless with version, draftId and optional testIds.

    History saves eligible outputs automatically. Set includeOutputs to also return
    actual values in this response."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.run_tests(block_id, payload))


@custom_block_app.command("check")
def check(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Check all visible cases on Serverless for version and draftId before publishing.

    Review the returned checkId and cases. To see saved outputs before publication,
    run history with --output-version set to the report’s version."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.check(block_id, payload))


@custom_block_app.command("review-images")
def review_images(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Ask Agent to select or compare inline images with version 0, draftId, intent and preview.
    Requires Agent access."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.review_images(block_id, payload))


@custom_block_app.command("plan-upgrade")
def plan_upgrade(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Build a candidate from a Workflow specification, fromVersion, toVersion and stepNames for
    Evals without changing the Workflow."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.plan_upgrade(block_id, payload))


@custom_block_app.command("preview")
def preview(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Run trusted Python with inputs or a mapped Workflow on Serverless without saving a case."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.preview(block_id, payload))


@custom_block_app.command("preview-video")
def preview_video(ctx: typer.Context, block_id: BlockId, body: Body) -> None:
    """Run a saved revision on one to five seconds of an Asset Library video at 4 fps."""
    args = ctx_to_args(ctx)
    payload = load_object(args, body)
    _invoke(args, lambda client: client.preview_video(block_id, payload))
