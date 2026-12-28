"""File and process operations executed inside a single user's container."""

import errno
import json
import os
import secrets
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, suppress

WORKSPACE = "/workspace"
JOBS = "/tmp/workspace-jobs"
FILE_LIMIT = 8 * 1024 * 1024
OUTPUT_LIMIT = 64 * 1024
DIRECTORY = os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def directory(root, parts, *, create=False):
    with ExitStack() as stack:
        fd = os.open(root, DIRECTORY)
        stack.callback(os.close, fd)
        for part in parts:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, mode=0o700, dir_fd=fd)
            fd = os.open(part, DIRECTORY, dir_fd=fd)
            stack.callback(os.close, fd)
        yield fd


def path_parts(path):
    if path == ".":
        return []
    parts = path.split("/")
    if len(path) > 512 or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("relative workspace path required")
    return parts


def read_file(root, path, limit):
    parts = path_parts(path)
    with directory(root, parts[:-1]) as parent:
        fd = os.open(parts[-1], os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError("regular file required")
            data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError("file exceeds size limit")
    return data


def write_file(root, path, data):
    parts = path_parts(path)
    with directory(root, parts[:-1], create=True) as parent:
        staging = ".transfer-" + secrets.token_hex(12)
        fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as target:
                target.write(data)
            os.replace(staging, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(staging, dir_fd=parent)


def run_command(argv, cwd, seconds):
    output = bytearray()
    truncated = False
    timed_out = False
    with ExitStack() as stack:
        working_dir = stack.enter_context(directory(WORKSPACE, path_parts(cwd)))
        selector = stack.enter_context(selectors.DefaultSelector())
        config = {
            "cwd": f"/proc/self/fd/{working_dir}",
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "start_new_session": True,
        }
        try:
            process = subprocess.Popen(argv, **config)
        except OSError as exc:
            if exc.errno != errno.ENOSYS or "/" not in argv[0]:
                raise
            # gVisor cannot mmap executables on FUSE. Keep the original working directory and argv.
            fd = os.open(argv[0], os.O_NONBLOCK, dir_fd=working_dir)
            with os.fdopen(fd, "rb") as source:
                if not stat.S_ISREG(os.fstat(fd).st_mode) or not os.access(f"/proc/self/fd/{fd}", os.X_OK):
                    raise
                temporary = stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp"))
                executable = os.path.join(temporary, "program")
                with open(executable, "wb") as target:
                    shutil.copyfileobj(source, target)
            os.chmod(executable, 0o700)
            process = subprocess.Popen(argv, executable=executable, **config)
        deadline = time.monotonic() + seconds if seconds else None
        try:
            with process.stdout:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        break
                    if not selector.select(remaining):
                        break
                    chunk = os.read(process.stdout.fileno(), 8192)
                    if not chunk:
                        break
                    available = OUTPUT_LIMIT - len(output)
                    truncated |= len(chunk) > available
                    output.extend(chunk[:available])
            try:
                remaining = None if deadline is None else max(0, deadline - time.monotonic())
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    return {
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "truncated": truncated,
        "output": output.decode("utf-8", errors="replace"),
    }


def execute(action, options):
    if action == "usage":
        stats = os.statvfs(WORKSPACE)
        used = (stats.f_blocks - stats.f_bfree) * stats.f_frsize
        limit = int(os.environ["WORKSPACE_DISK_BYTES"])
        return {"used_bytes": used, "limit_bytes": limit, "warning": used * 5 >= limit * 4}

    path = options.get("path", ".")
    if action == "list":
        with directory(WORKSPACE, path_parts(path)) as fd:
            with os.scandir(fd) as entries:
                return {"entries": [entry.name[:255] for _, entry in zip(range(200), entries)]}
    if action == "read":
        return read_file(WORKSPACE, path, options.get("limit", FILE_LIMIT))
    if action == "write":
        data = sys.stdin.buffer.read(FILE_LIMIT + 1)
        if len(data) > FILE_LIMIT:
            raise ValueError("file exceeds size limit")
        write_file(WORKSPACE, path, data)
        return {"written": len(data)}
    if action == "run":
        return run_command(options["argv"], options["cwd"], options["timeout"])

    job_id = options["job_id"]
    if action == "reserve":
        with directory("/tmp", ["workspace-jobs"], create=True) as fd:
            os.mkdir(job_id, mode=0o700, dir_fd=fd)
        return {"job_id": job_id}
    if action == "job":
        try:
            result = run_command(options["argv"], options["cwd"], options["timeout"])
        except (OSError, ValueError) as exc:
            result = {"error": str(exc)}
        write_file(JOBS, f"{job_id}/result.json", json.dumps(result, ensure_ascii=False).encode())
        return {}
    if action == "job_result":
        with directory(JOBS, [job_id]):
            try:
                result = read_file(JOBS, f"{job_id}/result.json", 512 * 1024)
            except FileNotFoundError:
                return {"state": "running"}
        return {"state": "finished", "result": json.loads(result)}
    raise ValueError("unknown operation")


if __name__ == "__main__":
    try:
        result = execute(sys.argv[1], json.loads(sys.argv[2]))
        sys.stdout.buffer.write(result if isinstance(result, bytes) else json.dumps(result, ensure_ascii=False).encode())
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
