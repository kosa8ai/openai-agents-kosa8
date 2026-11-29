"""A fake kosa8 Cloud API for the unit tests, plugged into `kosa8.AsyncCloud` as its transport.

Commands really run, on this machine, through `sh` (the same wrapper scripts the package sends to
kosa8), and the files API reads and writes real paths, so tests use a temporary directory as the
manifest root. It covers the routes the package uses: create/get/delete/sleep/wake a sandbox,
buffered exec, files (plain with an 8 MiB cap and Range reads, and raw), snapshots and previews.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from kosa8 import AsyncCloud

API_KEY = "k8c_live_fakefakefakefakefake"
BASE_URL = "https://fake.kosa8.test"


@dataclass
class FakeSandbox:
    id: str
    state: str = "running"
    create_body: dict[str, Any] = field(default_factory=dict)

    def info(self) -> dict[str, Any]:
        return {"id": self.id, "state": self.state}


class FakeKosa8:
    def __init__(self, *, path_prefix: str | None = None) -> None:
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.calls: list[tuple[str, str]] = []
        self.exec_bodies: list[dict[str, Any]] = []
        self.snapshots: list[str] = []
        self.previews: dict[tuple[str, int], str] = {}
        self.max_file_bytes = 8 * 1024 * 1024
        # (method, path suffix) -> list of (status, error code) answers to give before the real one.
        self.faults: dict[tuple[str, str], list[tuple[int, str]]] = {}
        self._path_prefix = path_prefix
        self._procs: set[asyncio.subprocess.Process] = set()

    # Plumbing --------------------------------------------------------------------------------

    def cloud(self) -> AsyncCloud:
        return AsyncCloud(API_KEY, base_url=BASE_URL, async_opener=self.opener)

    def fail(self, method: str, suffix: str, status: int, code: str = "host_failed", times: int = 1) -> None:
        self.faults.setdefault((method, suffix), []).extend([(status, code)] * times)

    def count(self, method: str, suffix: str) -> int:
        return sum(1 for m, p in self.calls if m == method and p.endswith(suffix))

    async def reap(self) -> None:
        """Kill wrapper processes a test left behind (a cancelled or timed-out command)."""
        for proc in list(self._procs):
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

    @staticmethod
    def _json(status: int, body: Any) -> tuple[int, bytes, dict[str, str]]:
        return status, json.dumps(body).encode(), {"Content-Type": "application/json"}

    def _error(self, status: int, code: str, message: str = "") -> tuple[int, bytes, dict[str, str]]:
        return self._json(status, {"error": code, "message": message or code})

    async def opener(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> Any:
        parts = urlsplit(url)
        path, query = parts.path, parse_qs(parts.query)
        self.calls.append((method, path))
        for (fault_method, suffix), queue in self.faults.items():
            if fault_method == method and path.endswith(suffix) and queue:
                status, code = queue.pop(0)
                return self._error(status, code)
        try:
            return await self._route(method, path, query, headers, body)
        except FileNotFoundError:
            return self._error(404, "not_found", "no such file or directory")

    # Routes ----------------------------------------------------------------------------------

    async def _route(self, method: str, path: str, query: dict[str, list[str]], headers: dict[str, str], body: bytes | None) -> Any:
        if path == "/v1/sandboxes" and method == "POST":
            data = json.loads(body or b"{}")
            box = FakeSandbox(id=f"sbx_{uuid.uuid4().hex[:16]}", create_body=data)
            self.sandboxes[box.id] = box
            return self._json(201, {"sandbox": box.info()})
        m = re.fullmatch(r"/v1/sandboxes/([^/]+)(/.*)?", path)
        if not m:
            return self._error(404, "not_found", f"no route {path}")
        box = self.sandboxes.get(m.group(1))
        if box is None or box.state == "deleted":
            return self._error(404, "not_found", "no such sandbox")
        rest = m.group(2) or ""
        file_path = (query.get("path") or [""])[0]

        if rest == "" and method == "GET":
            return self._json(200, {"sandbox": box.info()})
        if rest == "" and method == "DELETE":
            box.state = "deleted"
            return self._json(200, {"deleted": True})
        if rest == "/sleep" and method == "POST":
            box.state = "sleeping"
            return self._json(200, {"sandbox": box.info()})
        if rest == "/wake" and method == "POST":
            box.state = "running"
            return self._json(200, {"sandbox": box.info(), "wake_ms": 5})
        if rest == "/exec" and method == "POST":
            box.state = "running"
            return await self._exec(box, json.loads(body or b"{}"))
        if rest in ("/files", "/files/raw") and method == "GET":
            data = Path(file_path).read_bytes()
            if rest == "/files" and len(data) > self.max_file_bytes:
                return self._error(413, "too_large", "one file is at most 8 MiB through the API")
            rng = next((v for k, v in headers.items() if k.lower() == "range"), None)
            if rng:
                start_s, _, end_s = rng.removeprefix("bytes=").partition("-")
                start = int(start_s)
                if start >= len(data):
                    return self._error(416, "range_not_satisfiable")
                end = int(end_s) + 1 if end_s else len(data)
                return 206, data[start:end], {"Content-Type": "application/octet-stream"}
            return 200, data, {"Content-Type": "application/octet-stream"}
        if rest in ("/files", "/files/raw") and method == "PUT":
            data = body or b""
            if rest == "/files" and len(data) > self.max_file_bytes:
                return self._error(413, "too_large")
            target = Path(file_path)
            if not target.parent.is_dir():
                return self._error(404, "not_found", "no such directory")
            target.write_bytes(data)
            return self._json(200, {"file": {"path": file_path, "size": len(data)}})
        if rest == "/snapshots" and method == "POST":
            snap = f"snap_{uuid.uuid4().hex[:12]}"
            self.snapshots.append(snap)
            return self._json(201, {"snapshot": {"id": snap, "sandbox_id": box.id}})
        if rest == "/previews" and method == "POST":
            port = json.loads(body or b"{}")["port"]
            if (box.id, port) in self.previews:
                return self._error(409, "conflict", "port already has a preview")
            url = f"https://p{port}-{box.id}.preview.fake.test/?k8_token=t{port}"
            self.previews[(box.id, port)] = url
            return self._json(201, {"preview": {"port": port, "url": url}})
        pm = re.fullmatch(r"/previews/(\d+)/link", rest)
        if pm and method == "POST":
            url = self.previews[(box.id, int(pm.group(1)))]
            return self._json(200, {"preview": {"port": int(pm.group(1)), "url": url}})
        return self._error(404, "not_found", f"no route {method} {path}")

    async def _exec(self, box: FakeSandbox, data: dict[str, Any]) -> Any:
        self.exec_bodies.append(data)
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "LC_ALL": "C"}
        if self._path_prefix:
            env["PATH"] = f"{self._path_prefix}:{env['PATH']}"
        env.update(box.create_body.get("env") or {})
        for item in data.get("env") or []:
            key, _, value = item.partition("=")
            env[key] = value
        proc = await asyncio.create_subprocess_exec(
            *data["cmd"],
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd="/",
            start_new_session=True,
        )
        self._procs.add(proc)
        try:
            out, err = await proc.communicate()
        finally:
            self._procs.discard(proc)
        return self._json(
            200, {"exit": proc.returncode, "stdout": out.decode("utf-8", "replace"), "stderr": err.decode("utf-8", "replace")}
        )
