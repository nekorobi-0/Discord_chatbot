from unittest.mock import AsyncMock

import pytest

from ai_kun import workspace_worker
from ai_kun.workspace_mcp import WorkspaceClient, WorkspaceFile, WorkspaceMCP


async def test_workspace_mcp_binds_tools_to_request_owner():
    client = WorkspaceClient("/unused.sock")
    client.request = AsyncMock(return_value={"exit_code": 0})
    workspace = WorkspaceMCP(client, "12345")
    result = await workspace.execute("workspace_run", {"argv": ["python3", "main.py"]})
    assert '"exit_code": 0' in result
    client.request.assert_awaited_once_with("12345", "run", {"argv": ["python3", "main.py"]})
    client.request.reset_mock()
    await workspace.execute("workspace_run", {"argv": ["true"], "user": "67890"})
    client.request.assert_not_awaited()


async def test_mcp_attaches_binary_snapshot_from_outbox_only():
    client = WorkspaceClient("/unused.sock")
    client.request = AsyncMock(return_value=b"\x7fELF\x00\xff")
    workspace = WorkspaceMCP(client, "12345")
    await workspace.execute("discord_attach_workspace_file", {"path": "inbox/other"})
    client.request.assert_not_awaited()
    assert "queued" in await workspace.execute("discord_attach_workspace_file", {"path": "outbox/app"})
    client.request.assert_awaited_once_with("12345", "read", {"path": "outbox/app"})
    assert list(workspace.files.values()) == [WorkspaceFile("app", b"\x7fELF\x00\xff")]


async def test_worker_provisions_distinct_volumes_and_disables_network(monkeypatch):
    monkeypatch.setenv("WORKSPACE_PROJECT", "test")
    monkeypatch.setenv("WORKSPACE_IMAGE", "test-workspace:local")
    monkeypatch.setenv("WORKSPACE_RUNTIME", "runsc")
    docker = AsyncMock(return_value=b"")
    monkeypatch.setattr(workspace_worker, "docker", docker)
    worker = workspace_worker.Worker()
    await worker.ensure_running("12345", None)
    await worker.ensure_running("67890", None)
    commands = [call.args for call in docker.await_args_list if call.args[0] == "run"]
    assert len(commands) == 2
    for command, user in zip(commands, ("12345", "67890"), strict=True):
        assert command[command.index("--mount") + 1] == f"type=volume,src=test-workspace-{user},dst=/workspace"
        assert command[command.index("--runtime") + 1] == "runsc"
        assert "--network=none" in command
        assert "--read-only" in command
        assert "--cap-drop=ALL" in command
        assert "--user=10001:10001" in command
        assert command[-1] == "test-workspace:local"


async def test_worker_refuses_container_with_another_owner(monkeypatch):
    monkeypatch.setenv("WORKSPACE_PROJECT", "test")
    monkeypatch.setenv("WORKSPACE_IMAGE", "test-workspace:local")
    monkeypatch.setattr(
        workspace_worker, "docker",
        AsyncMock(return_value=b'[{"Config":{"Labels":{"ai-kun.workspace-project":"test","ai-kun.workspace-owner":"2"}}}]'),
    )
    with pytest.raises(workspace_worker.WorkspaceError):
        await workspace_worker.Worker().inspect("1")
