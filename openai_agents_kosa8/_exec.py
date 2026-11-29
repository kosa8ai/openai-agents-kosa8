"""Run one command in a kosa8 Cloud sandbox over buffered exec requests.

kosa8 Cloud holds a buffered exec to 90 seconds and returns its output as text. To give the
Agents SDK commands of any length and byte-exact output, a command runs like this:

- One request starts a POSIX ``sh`` wrapper in the background and returns at once.
- Further requests wait for the wrapper, each for at most ``WAIT_S`` seconds, so a command can
  outlive one buffered exec.
- The wrapper starts the command in a process group of its own (``setsid``, or job control where
  ``setsid`` is missing), with stdin at EOF and stdout/stderr redirected to files in a per-command
  run directory. It waits for the direct command only, so a background child that keeps its
  output open does not hold the call up.
- ``timeout`` is enforced inside the sandbox by a watchdog that kills the process group.
  Cancelling the call sends one more exec that kills it.
- The wrapper prints a status line and the two outputs in base64. Output too large for one
  answer is read back in chunks by further execs.
- A command too large for one request body is staged in a file first.

Every request is a buffered exec: kosa8's streamed exec can run in a PID namespace and ``/tmp``
of its own, where a later request could not see or stop the processes it started.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

# The API takes a 64 KiB JSON body per exec; past this the command is staged in a file.
BODY_LIMIT = 56_000
# Raw bytes the wrapper may print inline (base64 grows them by a third; a buffered exec keeps 1 MiB per stream).
INLINE_BYTES = 512 * 1024
CHUNK_BYTES = 384 * 1024
# Bytes of each stream kept from one command.
MAX_CAPTURE_BYTES = 16 * 1024 * 1024
# Raw bytes of a staged command per exec.
STAGE_CHUNK_BYTES = 30_000
# Seconds past `timeout` the client waits for the in-sandbox watchdog before it gives up itself.
SERVER_GRACE_S = 15
# Seconds one wait request polls for the wrapper to finish (under the 90 s buffered exec limit).
WAIT_S = 50
KILL_TIMEOUT_S = 15

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# $K8_RUN run dir, $K8_CMD (or the script file $K8_CMDFILE), $K8_CWD, $K8_TIMEOUT (whole seconds), $K8_INLINE.
# Prints "K8RUN <exit> <timed out> <stdout bytes> <stderr bytes>", then, when they fit inline, the two
# outputs in base64 separated by a K8SEP line. The command never sees the K8_* variables.
RUN = (
    "r=$K8_RUN; c=$K8_CMD; cf=$K8_CMDFILE; w=$K8_CWD; t=$K8_TIMEOUT; n=$K8_INLINE; "
    "unset K8_RUN K8_CMD K8_CMDFILE K8_CWD K8_TIMEOUT K8_INLINE; "
    'mkdir -p "$r" 2>/dev/null || { echo "K8FAIL cannot create $r"; exit 0; }; '
    'cd "$w" 2>/dev/null || { echo "K8FAIL cannot change to $w"; exit 0; }; '
    'if [ -n "$cf" ]; then set -- "$cf"; else set -- -c "$c"; fi; '
    'if command -v setsid >/dev/null 2>&1; then setsid sh "$@" </dev/null >"$r/o" 2>"$r/e" & '
    'else set -m 2>/dev/null; sh "$@" </dev/null >"$r/o" 2>"$r/e" & fi; '
    'p=$!; echo "$p" > "$r/pid"; '
    "k8k(){ kill -KILL -- -$p 2>/dev/null || kill -KILL $p 2>/dev/null; }; "
    "trap 'k8k' TERM HUP INT; "
    '[ -f "$r/cancel" ] && k8k; '
    'wd=; if [ -n "$t" ]; then ( sleep "$t"; : > "$r/to"; k8k ) </dev/null >/dev/null 2>&1 & wd=$!; fi; '
    'wait "$p"; rc=$?; '
    'while kill -0 "$p" 2>/dev/null && [ ! -f "$r/to" ] && [ ! -f "$r/cancel" ]; do wait "$p"; rc=$?; done; '
    '[ -n "$wd" ] && kill "$wd" 2>/dev/null; '
    '[ -n "$cf" ] && rm -f "$cf"; '
    'to=0; [ -f "$r/to" ] && to=1; '
    'os=$(wc -c < "$r/o"); es=$(wc -c < "$r/e"); os=$((os + 0)); es=$((es + 0)); '
    'echo "K8RUN $rc $to $os $es"; '
    'if [ $((os + es)) -le "$n" ]; then base64 < "$r/o"; echo K8SEP; base64 < "$r/e"; rm -rf "$r"; fi'
)

# $1 the wrapper script, $2 run dir: start the wrapper detached; it writes its answer to $2.out, then $2.done.
LAUNCH = (
    'r=$2; mkdir -p "${r%/*}" 2>/dev/null; rm -f "$r.out" "$r.done"; '
    "if command -v setsid >/dev/null 2>&1; then "
    'setsid sh -c \'sh -c "$1" k8 >"$2.out" 2>/dev/null; : >"$2.done"\' k8 "$1" "$r" </dev/null >/dev/null 2>&1 & '
    'else ( sh -c "$1" k8 >"$r.out" 2>/dev/null; : >"$r.done" ) </dev/null >/dev/null 2>&1 & fi; '
    "echo K8STARTED"
)

# $1 run dir, $2 tenths of a second to wait: print the wrapper's answer once it is done, else K8WAIT.
WAIT = (
    'r=$1; i=0; while [ ! -f "$r.done" ] && [ "$i" -lt "$2" ]; do sleep 0.1; i=$((i + 1)); done; '
    'if [ -f "$r.done" ]; then cat "$r.out"; rm -f "$r.out" "$r.done"; else echo K8WAIT; fi'
)

# $1 run dir: mark it cancelled and kill the command's process group, if it started.
KILL = (
    'r=$1; mkdir -p "$r" 2>/dev/null; : > "$r/cancel"; '
    'p=$(cat "$r/pid" 2>/dev/null) && [ -n "$p" ] && { kill -KILL -- -"$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null; }; '
    "exit 0"
)

# $1 file, $2 chunk size, $3 chunk index: one chunk in base64.
CHUNK = 'dd if="$1" bs="$2" skip="$3" count=1 2>/dev/null | base64'

# $1 file, $2 w or a; data in K8_DATA (base64).
STAGE = (
    'd=$K8_DATA; unset K8_DATA; mkdir -p "${1%/*}" || exit 1; '
    'if [ "$2" = w ]; then : > "$1" || exit 1; fi; printf %s "$d" | base64 -d >> "$1"'
)


class ExecAnswer(Protocol):
    """What one kosa8 buffered exec returns (``kosa8.CloudExecResult``)."""

    exit_code: int | None
    stdout: str
    stderr: str


ExecFn = Callable[[list[str], Mapping[str, str]], Awaitable[ExecAnswer]]


@dataclass(frozen=True)
class RunOutput:
    exit_code: int
    stdout: bytes
    stderr: bytes
    timed_out: bool = False


class RunError(Exception):
    """The wrapper did not start or answered something this module does not understand."""


class RunTimeout(Exception):
    """The command outlived its timeout and the in-sandbox watchdog did not report back in time."""


def check_env(env: Mapping[str, str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in (env or {}).items():
        if not isinstance(key, str) or not _ENV_NAME_RE.match(key):
            raise ValueError(f"invalid environment variable name: {key!r}")
        if key.startswith("K8_"):
            raise ValueError(f"environment variable names starting with K8_ are reserved: {key!r}")
        if not isinstance(value, str):
            raise TypeError(f"environment variable {key!r} must be a string, got {type(value).__name__}")
        out[key] = value
    return out


def decode_b64(text: str) -> bytes:
    cleaned = re.sub(r"[^A-Za-z0-9+/=]", "", text)
    return base64.b64decode(cleaned) if cleaned else b""


class CommandRunner:
    """Runs commands through ``exec_fn`` (one buffered exec request per call)."""

    def __init__(self, exec_fn: ExecFn, *, run_root: str) -> None:
        self._exec = exec_fn
        self._run_root = run_root.rstrip("/") or "/tmp"

    async def run(
        self,
        script: str,
        *,
        cwd: str,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> RunOutput:
        if timeout is not None and (isinstance(timeout, bool) or not math.isfinite(timeout)):
            raise ValueError("timeout must be a finite number of seconds or None")
        run_dir = f"{self._run_root}/{uuid.uuid4().hex}"
        k8: dict[str, str] = {"K8_RUN": run_dir, "K8_CWD": cwd, "K8_INLINE": str(INLINE_BYTES), "K8_CMD": script}
        secs: int | None = None
        if timeout is not None:
            secs = max(1, math.ceil(timeout))
            k8["K8_TIMEOUT"] = str(secs)
        argv = ["/bin/sh", "-c", LAUNCH, "k8", RUN, run_dir]
        full_env = {**dict(env or {}), **k8}
        try:
            body = json.dumps({"cmd": argv, "env": [f"{k}={v}" for k, v in full_env.items()]})
            if len(body) > BODY_LIMIT:
                del full_env["K8_CMD"]
                full_env["K8_CMDFILE"] = await self._stage(f"{run_dir}.sh", script.encode("utf-8"))
            answer = await self._run_detached(argv, full_env, run_dir, secs)
            return await self._result(answer, run_dir)
        except BaseException:
            await self.kill(run_dir)
            raise

    async def _run_detached(self, argv: list[str], env: Mapping[str, str], run_dir: str, secs: int | None) -> ExecAnswer:
        started = await self._exec(argv, env)
        if started.exit_code != 0 or started.stdout.strip() != "K8STARTED":
            detail = (started.stderr or started.stdout).strip()[:300]
            raise RunError(f"kosa8 could not start the command (exit {started.exit_code}): {detail}")
        deadline = None if secs is None else time.monotonic() + secs + SERVER_GRACE_S
        wait = ["/bin/sh", "-c", WAIT, "k8", run_dir, str(WAIT_S * 10)]
        while True:
            out = await self._exec(wait, {})
            if out.exit_code == 0 and out.stdout.strip() == "K8WAIT":
                if deadline is not None and time.monotonic() > deadline:
                    raise RunTimeout("the command outlived its timeout in the sandbox")
                continue
            return out

    async def _result(self, out: ExecAnswer, run_dir: str) -> RunOutput:
        head, _, rest = out.stdout.partition("\n")
        fields = head.split()
        if fields[:1] == ["K8FAIL"]:
            raise RunError(f"kosa8 could not start the command: {head[7:]}")
        if len(fields) != 5 or fields[0] != "K8RUN" or out.exit_code != 0:
            detail = (out.stderr or out.stdout).strip()[:300]
            raise RunError(f"kosa8 returned an unexpected answer for the command (exit {out.exit_code}): {detail}")
        exit_code, timed_out, out_size, err_size = (int(value) for value in fields[1:])
        if out_size + err_size <= INLINE_BYTES:
            encoded_out, sep, encoded_err = rest.partition("K8SEP")
            if not sep:
                raise RunError("kosa8 returned incomplete command output")
            stdout, stderr = decode_b64(encoded_out), decode_b64(encoded_err)
        else:
            try:
                stdout = await self._read_back(f"{run_dir}/o", min(out_size, MAX_CAPTURE_BYTES))
                stderr = await self._read_back(f"{run_dir}/e", min(err_size, MAX_CAPTURE_BYTES))
            finally:
                await self._exec(["rm", "-rf", run_dir], {})
        if (len(stdout), len(stderr)) != (min(out_size, MAX_CAPTURE_BYTES), min(err_size, MAX_CAPTURE_BYTES)):
            raise RunError("kosa8 returned incomplete command output")
        return RunOutput(exit_code=exit_code, stdout=stdout, stderr=stderr, timed_out=bool(timed_out))

    async def _read_back(self, path: str, size: int) -> bytes:
        data = bytearray()
        index = 0
        while len(data) < size:
            out = await self._exec(["/bin/sh", "-c", CHUNK, "k8", path, str(CHUNK_BYTES), str(index)], {})
            if out.exit_code != 0:
                raise RunError(f"could not read command output from kosa8: {out.stderr.strip()[:300]}")
            chunk = decode_b64(out.stdout)
            if not chunk:
                break
            data.extend(chunk)
            index += 1
        return bytes(data[:size])

    async def kill(self, run_dir: str) -> None:
        """Best effort and shielded from cancellation: the caller's own error still propagates."""
        task = asyncio.ensure_future(self._kill_once(run_dir))
        try:
            await asyncio.shield(task)
        except BaseException:
            pass

    async def _kill_once(self, run_dir: str) -> None:
        try:
            await asyncio.wait_for(self._exec(["/bin/sh", "-c", KILL, "k8", run_dir], {}), KILL_TIMEOUT_S)
        except Exception:
            pass

    async def _stage(self, path: str, data: bytes) -> str:
        """Put a command too large for one request body into a file in the sandbox; return its path."""
        for index, start in enumerate(range(0, max(len(data), 1), STAGE_CHUNK_BYTES)):
            part = data[start : start + STAGE_CHUNK_BYTES]
            out = await self._exec(
                ["/bin/sh", "-c", STAGE, "k8", path, "w" if index == 0 else "a"],
                {"K8_DATA": base64.b64encode(part).decode("ascii")},
            )
            if out.exit_code != 0:
                raise RunError(f"could not stage a large command in the kosa8 sandbox: {out.stderr.strip()[:300]}")
        return path
