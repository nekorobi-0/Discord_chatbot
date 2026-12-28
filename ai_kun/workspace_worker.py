"""Trusted broker for the per-user Docker workspaces. Its API is a private Unix socket."""

import asyncio
import json
import os
import re
import time
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from aiohttp import web

FILE_LIMIT = 8 * 1024 * 1024
SOCKET = Path("/run/ai-kun-workspace/worker.sock")
AGENT = ("python3", "/opt/workspace-agent.py")
LABEL = "ai-kun.workspace-project"
OWNER = "ai-kun.workspace-owner"
DISK_LAYOUT = "ai-kun.workspace-disk"
DISK_VERSION = "ext4-v3"
WORKSPACE_USER = "10001:10001"


class WorkspaceError(Exception):
    pass


async def docker(*args, data=None, limit=FILE_LIMIT, timeout=30, allow_failure=False):
    process = await asyncio.create_subprocess_exec(
        "docker", *args,
        stdin=asyncio.subprocess.PIPE if data is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def write():
        if data is not None:
            with suppress(BrokenPipeError, ConnectionResetError):
                process.stdin.write(data)
                await process.stdin.drain()
            process.stdin.close()

    async def read(stream, bound):
        result = bytearray()
        while chunk := await stream.read(65536):
            if len(result) + len(chunk) > bound:
                raise WorkspaceError("ワークスペースの出力上限を超えました。")
            result.extend(chunk)
        return bytes(result)

    async def drain(stream):
        while await stream.read(65536):
            pass

    tasks = [asyncio.create_task(coro) for coro in (write(), read(process.stdout, limit), read(process.stderr, 65536))]
    try:
        async with asyncio.timeout(timeout):
            _, output, error = await asyncio.gather(*tasks)
            code = await process.wait()
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(drain(process.stdout), drain(process.stderr))
        await process.wait()
    if code and not allow_failure:
        raise WorkspaceError(error.decode(errors="replace").strip()[:600] or "ワークスペースの処理に失敗しました。")
    return output if code == 0 else None


class Worker:
    def __init__(self):
        self.project = os.environ["WORKSPACE_PROJECT"]
        self.image = os.environ["WORKSPACE_IMAGE"]
        self.runtime = os.getenv("WORKSPACE_RUNTIME", "")
        self.maximum = max(1, int(os.getenv("WORKSPACE_MAX_RUNNING", "8")))
        self.idle = max(30, int(os.getenv("WORKSPACE_IDLE_SECONDS", "600")))
        self.locks = {}
        self.last_used = {}
        self.start_lock = asyncio.Lock()

    def name(self, user):
        return f"{self.project}-workspace-{user}"

    async def inspect(self, user):
        output = await docker("container", "inspect", self.name(user), allow_failure=True)
        if output is None:
            return None
        info = json.loads(output)[0]
        labels = info["Config"]["Labels"] or {}
        if labels.get(LABEL) != self.project or labels.get(OWNER) != user:
            raise WorkspaceError("ワークスペースの所有者を確認できません。")
        return info

    async def running(self):
        output = await docker("ps", "--filter", f"label={LABEL}={self.project}", "--format", "{{.Names}}")
        return output.decode().splitlines()

    async def ensure_running(self, user, info):
        name = self.name(user)
        running = bool(info and info["State"]["Running"])
        if running and self.current(info):
            await self.wait_for_disk(name)
            return
        async with self.start_lock:
            if not running and len(await self.running()) >= self.maximum:
                raise WorkspaceError("稼働中のワークスペースが上限に達しています。")
            if info and self.current(info):
                await docker("start", name)
            else:
                keepalive = bool(info and info["HostConfig"]["RestartPolicy"]["Name"] == "unless-stopped")
                if running:
                    await docker("stop", "--time", "15", name)
                if info:
                    await docker("rm", name)
                await self.create(user, name, keepalive)
        await self.wait_for_disk(name)

    def current(self, info):
        return (
            info["Config"]["Labels"].get(DISK_LAYOUT) == DISK_VERSION
            and (not self.runtime or info["HostConfig"]["Runtime"] == self.runtime)
        )

    async def create(self, user, name, keepalive):
        native_fuse = self.runtime in {"", "runc", "io.containerd.runc.v2"}
        await docker(
            "run", "--detach", "--pull=never", "--name", name,
            "--label", f"{LABEL}={self.project}", "--label", f"{OWNER}={user}",
            "--label", f"{DISK_LAYOUT}={DISK_VERSION}", "--restart", "unless-stopped" if keepalive else "no",
            "--network=none", "--read-only", "--init", "--user=0:0",
            "--cap-drop=ALL", "--cap-add=SYS_ADMIN", "--cap-add=DAC_READ_SEARCH",
            "--security-opt=no-new-privileges", "--stop-timeout=20",
            "--cpus=2", "--memory=1g", "--memory-swap=1g", "--pids-limit=192",
            "--log-driver=local", "--log-opt", "max-size=1m", "--log-opt", "max-file=2",
            "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=256m,mode=1777",
            "--mount", f"type=volume,src={name}-disk,dst=/var/lib/workspace-disk",
            "--mount", f"type=volume,src={name},dst=/var/lib/workspace-legacy/files,readonly",
            *(("--device=/dev/fuse",) if native_fuse else ()),
            *(("--runtime", self.runtime) if self.runtime else ()),
            self.image,
        )

    async def wait_for_disk(self, name):
        try:
            async with asyncio.timeout(60):
                while await docker(
                    "exec", "--user", WORKSPACE_USER, name, "test", "-f", "/tmp/.workspace-ready",
                    allow_failure=True,
                ) is None:
                    state = await docker("inspect", "--format", "{{.State.Running}}", name)
                    if state.strip() != b"true":
                        raise WorkspaceError("容量制限付きディスクを起動できませんでした。")
                    await asyncio.sleep(0.5)
        except TimeoutError as exc:
            raise WorkspaceError("ワークスペースのディスクを準備中です。少し待ってからお試しください。") from exc

    async def handle(self, request):
        user = request.match_info["user"]
        action = request.match_info["action"]
        if not re.fullmatch(r"[1-9][0-9]{0,19}", user):
            raise web.HTTPBadRequest()
        try:
            options = (
                json.loads(request.headers["X-Workspace-Options"]) if action == "write" else await request.json()
            )
            if not isinstance(options, dict):
                raise ValueError("invalid options")
            data = await request.read() if action == "write" else None
            if data is not None and len(data) > FILE_LIMIT:
                raise WorkspaceError("ファイルは1つ8 MiBまでです。")
            lock = self.locks.setdefault(user, asyncio.Lock())
            async with lock:
                result = await self.perform(user, action, options, data)
            if action == "read":
                return web.Response(body=result, content_type="application/octet-stream")
            return web.json_response(result)
        except (WorkspaceError, TimeoutError, ValueError, TypeError, KeyError) as exc:
            message = str(exc) if isinstance(exc, WorkspaceError) else "ワークスペースの操作に失敗しました。"
            return web.json_response({"error": message}, status=400)

    async def agent(self, user, action, options, *, data=None, detached=False, timeout=30):
        flags = ("--detach",) if detached else ("--interactive",) if data is not None else ()
        return await docker(
            "exec", *flags, "--user", WORKSPACE_USER, "--workdir", "/workspace",
            self.name(user), *AGENT, action, json.dumps(options),
            data=data, timeout=timeout,
        )

    async def perform(self, user, action, options, data):
        info = await self.inspect(user)
        running = bool(info and info["State"]["Running"])
        name = self.name(user)
        if action in {"status", "usage"}:
            policy = info["HostConfig"]["RestartPolicy"]["Name"] if info else ""
            result = {"created": bool(info), "running": running, "keepalive": policy == "unless-stopped"}
            if running and self.current(info):
                await self.wait_for_disk(name)
                result["storage"] = json.loads(await self.agent(user, "usage", {}))
            return result
        if action == "stop" or (action == "keepalive" and not running and options["enabled"] is False):
            if info:
                await docker("update", "--restart=no", name)
            if running:
                await docker("stop", "--time", "15", name)
            self.last_used.pop(user, None)
            return {"running": False}
        if action == "job_result" and not running:
            raise WorkspaceError("環境が停止しています。ジョブの状態は取得できません。")
        if action in {"run", "start_job"}:
            argv = options["argv"]
            if (
                not isinstance(argv, list) or not 1 <= len(argv) <= 64
                or any(not isinstance(item, str) or "\x00" in item for item in argv)
                or not argv[0] or sum(map(len, argv)) > 4096
            ):
                raise WorkspaceError("argv に実行ファイルと引数を指定してください。")
            maximum = 86400 if action == "start_job" else 120
            minimum = 0 if action == "start_job" else 1
            seconds = options.get("timeout", 0 if action == "start_job" else 60)
            if type(seconds) is not int or not minimum <= seconds <= maximum:
                raise WorkspaceError(f"実行時間は{minimum}〜{maximum}秒で指定してください。")
            options = {"argv": argv, "cwd": options.get("cwd", "."), "timeout": seconds}
        elif action == "job_result":
            if not re.fullmatch(r"[0-9a-f]{32}", options["job_id"]):
                raise WorkspaceError("ジョブIDが無効です。")
        elif action not in {"list", "read", "write", "keepalive"}:
            raise WorkspaceError("この操作は利用できません。")
        await self.ensure_running(user, info)
        self.last_used[user] = time.monotonic()
        if action in {"keepalive", "start_job"}:
            enabled = action == "start_job" or options["enabled"] is True
            await docker("update", "--restart=unless-stopped" if enabled else "--restart=no", name)
            if action == "keepalive":
                return {"keepalive": enabled}
            job_id = uuid4().hex
            await self.agent(user, "reserve", {"job_id": job_id})
            await self.agent(user, "job", {**options, "job_id": job_id}, detached=True)
            return {"job_id": job_id}
        timeout = options["timeout"] + 10 if action == "run" else 30
        result = await self.agent(user, action, options, data=data, timeout=timeout)
        return result if action == "read" else json.loads(result)

    async def reap(self):
        while True:
            await asyncio.sleep(30)
            try:
                for name in await self.running():
                    user = name.removeprefix(f"{self.project}-workspace-")
                    if not re.fullmatch(r"[1-9][0-9]{0,19}", user):
                        continue
                    now = time.monotonic()
                    if now - self.last_used.setdefault(user, now) < self.idle:
                        continue
                    lock = self.locks.setdefault(user, asyncio.Lock())
                    if lock.locked():
                        continue
                    async with lock:
                        if time.monotonic() - self.last_used.get(user, now) < self.idle:
                            continue
                        info = await self.inspect(user)
                        if (
                            info and info["State"]["Running"]
                            and info["HostConfig"]["RestartPolicy"]["Name"] != "unless-stopped"
                        ):
                            await docker("stop", "--time", "15", name)
                            self.last_used.pop(user, None)
            except (OSError, TimeoutError, WorkspaceError):
                continue


async def main():
    worker = Worker()
    app = web.Application(client_max_size=FILE_LIMIT + 1)
    app.router.add_post("/{user}/{action}", worker.handle)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    SOCKET.unlink(missing_ok=True)
    await web.UnixSite(runner, str(SOCKET)).start()
    SOCKET.chmod(0o666)
    reaper = asyncio.create_task(worker.reap())
    try:
        await asyncio.Future()
    finally:
        reaper.cancel()
        await asyncio.gather(reaper, return_exceptions=True)
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
