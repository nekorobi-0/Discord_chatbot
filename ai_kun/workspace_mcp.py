"""MCP tools bound to the Discord identity of one request."""

import json
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import PurePosixPath

import httpx
from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool

from .mcp_session import memory_session

REPLY_LIMIT = 24 * 1024 * 1024
TEXT_LIMIT = 64 * 1024
workspace_actions: ContextVar[set[tuple[str, str]] | None] = ContextVar("workspace_actions", default=None)
PATH = {"type": "string", "maxLength": 512, "description": "/workspace からの相対パス"}
ARGV = {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 64}


def tool(name, description, properties, required=()):
    return Tool(
        name=name,
        description=description,
        inputSchema={
            "type": "object", "properties": properties, "required": list(required), "additionalProperties": False,
        },
    )


TOOLS = (
    tool("workspace_list", "本人の作業領域のファイル・ディレクトリを一覧する。", {"path": PATH}),
    tool("workspace_read", "本人の作業領域のUTF-8テキストを読む。", {"path": PATH}, ("path",)),
    tool(
        "workspace_write", "本人の作業領域にUTF-8テキストを書く。",
        {"path": PATH, "text": {"type": "string", "maxLength": TEXT_LIMIT}}, ("path", "text"),
    ),
    tool(
        "workspace_run", "隔離環境でビルドや実行を行う。argv[0]が実行ファイル。Go、C++、Java、Pythonを利用可能。",
        {"argv": ARGV, "cwd": PATH, "timeout": {"type": "integer", "minimum": 1, "maximum": 120}}, ("argv",),
    ),
    tool(
        "workspace_start_job", "常駐を有効にしてバックグラウンド実行を開始する。timeout=0または省略で時間制限なし。",
        {"argv": ARGV, "cwd": PATH, "timeout": {"type": "integer", "minimum": 0, "maximum": 86400}}, ("argv",),
    ),
    tool(
        "workspace_job_result", "本人のジョブの状態を調べ、終了後の出力を読む。",
        {"job_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"}}, ("job_id",),
    ),
    tool("workspace_status", "本人の環境の稼働状態と常駐設定を確認する。", {}),
    tool(
        "workspace_keepalive", "本人の環境の常駐設定を変更する。",
        {"enabled": {"type": "boolean"}}, ("enabled",),
    ),
    tool("workspace_stop", "本人の環境と実行中の処理を停止する。ファイルは保存される。", {}),
    tool(
        "discord_attach_workspace_file",
        "outbox 内の成果物を今回のDiscord返信に添付する。送信先は元の依頼で決まる。",
        {"path": PATH}, ("path",),
    ),
)


class WorkspaceError(Exception):
    pass


@dataclass(frozen=True)
class WorkspaceFile:
    filename: str
    content: bytes


def safe_filename(name):
    name = re.sub(r"[^\w.() +@-]", "_", name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]).strip(" .")
    return name[-70:] or "file"


class WorkspaceClient:
    def __init__(self, socket):
        self.socket = socket

    @classmethod
    def configured(cls):
        socket = os.getenv("WORKSPACE_SOCKET")
        return cls(socket) if socket else None

    async def request(self, user, action, options=None, *, data=None):
        if not re.fullmatch(r"[1-9][0-9]{0,19}", user):
            raise WorkspaceError("Discordユーザーを確認できません。")
        options = options or {}
        actions = workspace_actions.get()
        if actions is not None and action not in {"usage", "start_job"}:
            actions.add((user, action))
        request = {"json": options}
        if data is not None:
            request = {"content": data, "headers": {"X-Workspace-Options": json.dumps(options)}}
        try:
            async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=self.socket), timeout=150) as client:
                response = await client.post(f"http://workspace/{user}/{action}", **request)
            if response.is_error:
                raise WorkspaceError(response.json().get("error", "ワークスペース操作に失敗しました。"))
            if actions is not None and action == "start_job":
                actions.add((user, action))
            return response.content if action == "read" else response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise WorkspaceError("ワークスペースに接続できませんでした。") from exc

    async def transfer(self, user, path, data):
        await self.request(user, "write", {"path": path}, data=data)
        staged = await self.request(user, "read", {"path": path})
        if staged != data:
            raise WorkspaceError("受け渡し中にファイルが変更されました。")
        return staged

    async def storage(self, user):
        return (await self.request(user, "usage")).get("storage")


def storage_warning(storage):
    if storage and storage.get("warning"):
        used = storage["used_bytes"] / 1_000_000_000
        return f"⚠️ ワークスペースの使用量が80%に達しました（{used:.2f} GB / 5 GB）。"
    return None


async def request_storage_warning(workspace):
    if workspace is not None:
        client, user = workspace
        actions = workspace_actions.get()
        if actions and any(owner == user for owner, _ in actions):
            try:
                return storage_warning(await client.storage(user))
            except WorkspaceError:
                pass
    return None


class WorkspaceMCP:
    def __init__(self, client, user):
        self.client = client
        self.user = user
        self.files = {}
        self.server = Server("ai-kun-workspace")
        self.server.list_tools()(self.list_tools)
        self.server.call_tool()(self.call_tool)

    async def list_tools(self):
        return TOOLS

    def specs(self):
        return [
            {
                "type": "function",
                "function": {"name": item.name, "description": item.description, "parameters": item.inputSchema},
            }
            for item in TOOLS
        ]

    async def call_tool(self, name, arguments):
        try:
            data = await self.perform(name, dict(arguments or {}))
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
            )
        except WorkspaceError as exc:
            return CallToolResult(
                isError=True, content=[TextContent(type="text", text=json.dumps({"error": str(exc)}, ensure_ascii=False))],
            )

    async def perform(self, name, options):
        if name == "discord_attach_workspace_file":
            path = options["path"]
            if not path.startswith("outbox/"):
                raise WorkspaceError("添付するファイルは outbox 内に置いてください。")
            content = await self.client.request(self.user, "read", {"path": path})
            total = sum(len(file.content) for key, file in self.files.items() if key != path)
            if (path not in self.files and len(self.files) >= 10) or total + len(content) > REPLY_LIMIT:
                raise WorkspaceError("1返信の添付上限を超えました。")
            filename = safe_filename(PurePosixPath(path).name)
            self.files[path] = WorkspaceFile(filename, content)
            return {"queued": filename}
        action = name.removeprefix("workspace_")
        if action == "read":
            data = await self.client.request(self.user, action, {**options, "limit": TEXT_LIMIT})
            return {"untrusted_data": data.decode("utf-8", errors="replace")}
        if action == "write":
            text = options.pop("text").encode("utf-8")
            if len(text) > TEXT_LIMIT:
                raise WorkspaceError("テキストが64 KiBを超えています。")
            return await self.client.request(self.user, action, options, data=text)
        return await self.client.request(self.user, action, options)

    async def execute(self, name, arguments):
        async with memory_session(self.server, timeout=150) as session:
            result = await session.call_tool(name, dict(arguments))
        return "\n".join(item.text for item in result.content if item.type == "text")
