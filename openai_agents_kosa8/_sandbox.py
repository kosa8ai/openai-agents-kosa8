"""kosa8 Cloud sandboxes behind the OpenAI Agents SDK's sandbox client interface.

`Kosa8SandboxClient` creates, resumes and deletes kosa8 Cloud microVM sandboxes through the
`kosa8` Python SDK. `Kosa8SandboxSession` implements `BaseSandboxSession`:

- commands run over buffered exec requests (see `_exec.py`), in the manifest root, with the
  manifest's environment;
- `read` and `write` use the kosa8 files API, after the SDK's remote path check;
- `persist_workspace` / `hydrate_workspace` move a tar of the workspace root through the files
  API, or, with `workspace_persistence="snapshot"`, use a kosa8 snapshot of the whole sandbox;
- exposed ports resolve to kosa8 previews (an https URL per port).

The API key lives on the client (or the `kosa8.AsyncCloud` you pass in), never in options or in
the serialized session state.
"""

from __future__ import annotations

import io
import json
import logging
import posixpath
import re
import shlex
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NoReturn
from urllib.parse import urlsplit

from agents.sandbox.errors import (
    ConfigurationError,
    ErrorCode,
    ExecTimeoutError,
    ExecTransportError,
    ExposedPortUnavailableError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
    WorkspaceStartError,
    WorkspaceWriteTypeError,
)
from agents.sandbox.manifest import Manifest
from agents.sandbox.session import SandboxSession, SandboxSessionState
from agents.sandbox.session.base_sandbox_session import BaseSandboxSession
from agents.sandbox.session.dependencies import Dependencies
from agents.sandbox.session.manager import Instrumentation
from agents.sandbox.session.runtime_helpers import RESOLVE_WORKSPACE_PATH_HELPER, RuntimeHelperScript
from agents.sandbox.session.sandbox_client import BaseSandboxClient, BaseSandboxClientOptions
from agents.sandbox.session.tar_workspace import shell_tar_exclude_args
from agents.sandbox.snapshot import SnapshotBase, SnapshotSpec, resolve_snapshot
from agents.sandbox.types import ExecResult, ExposedPortEndpoint, User
from agents.sandbox.util.tar_utils import UnsafeTarMemberError, validate_tar_bytes
from agents.sandbox.workspace_paths import posix_path_for_error, sandbox_path_str
from kosa8 import AsyncCloud, AsyncCloudSandbox
from kosa8.errors import Kosa8ApiError, Kosa8ConflictError, Kosa8Error, Kosa8TimeoutError
from pydantic import ConfigDict, field_validator

from ._exec import CommandRunner, RunError, RunOutput, RunTimeout, check_env

logger = logging.getLogger(__name__)

BACKEND_ID = "kosa8"

OnExit = Literal["delete", "sleep", "keep"]
WorkspacePersistence = Literal["tar", "snapshot"]

#: One file through the plain files API is at most 8 MiB; bigger files use the streamed endpoint.
FILES_API_MAX_BYTES = 8 * 1024 * 1024
#: Seconds a workspace tar (create or extract) may take inside the sandbox.
ARCHIVE_TIMEOUT_S = 600
#: Seconds for small setup commands (mkdir, rm).
FAST_OP_TIMEOUT_S = 60
#: Where workspace archives are staged, relative to the workspace root; excluded from archives.
STAGE_DIR = ".kosa8-openai-agents"
DEFAULT_RUN_DIR = "/tmp/.kosa8-openai-agents"

_SANDBOX_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_GONE_STATES = frozenset({"deleted", "expired", "failed", "error", "host_removed", "host_lost"})
_ASLEEP_STATES = frozenset({"sleeping", "paused", "stopped"})
_LIVE_STATES = frozenset({"running", "creating"}) | _ASLEEP_STATES
_SNAPSHOT_MAGIC = b"KOSA8_SANDBOX_SNAPSHOT_V1\n"
_MAX_TTL_S = 90 * 24 * 3600


# Errors -------------------------------------------------------------------------------------------


def _kosa8_context(error: BaseException) -> dict[str, object]:
    """What a kosa8 error says, without its raw body (which may echo request data)."""
    ctx: dict[str, object] = {"backend": BACKEND_ID}
    if isinstance(error, Kosa8Error):
        ctx["provider_error"] = (error.message or type(error).__name__)[:500]
        for attr in ("status", "code", "request_id", "retry_after"):
            value = getattr(error, attr, None)
            if value is not None:
                ctx[attr] = value
        upgrade_url = getattr(error, "upgrade_url", None)
        if isinstance(upgrade_url, str) and upgrade_url:
            ctx["upgrade_url"] = upgrade_url
    else:
        ctx["provider_error"] = (str(error) or type(error).__name__)[:500]
    return ctx


def _retryable(error: BaseException) -> bool | None:
    if isinstance(error, Kosa8Error):
        if _is_gone_error(error):
            return False
        return bool(error.retryable)
    return None


def _is_gone_error(error: BaseException) -> bool:
    return isinstance(error, Kosa8Error) and error.status in (404, 410)


def _unsupported(message: str, *, op: Any, **context: object) -> ConfigurationError:
    return ConfigurationError(
        message=message,
        error_code=ErrorCode.SANDBOX_CONFIG_INVALID,
        op=op,
        context={"backend": BACKEND_ID, **context},
        retryable=False,
    )


def _check_sandbox_id(value: str) -> str:
    if not isinstance(value, str) or not _SANDBOX_ID_RE.match(value):
        raise ValueError(f"not a kosa8 sandbox id: {value!r}")
    return value


def _reject_unsupported_manifest(manifest: Manifest) -> None:
    """Refuse manifest features this backend does not implement, before any sandbox exists."""
    if manifest.users or manifest.groups:
        raise _unsupported(
            "kosa8 sandboxes run commands as one user; manifest users and groups are not supported",
            op="start",
            users=[u.name for u in manifest.users],
            groups=[g.name for g in manifest.groups],
        )
    mounts = manifest.mount_targets()
    if mounts:
        raise _unsupported(
            "kosa8 sandboxes do not support manifest mounts",
            op="materialize",
            mount_paths=[path.as_posix() for _, path in mounts],
        )


# Options and state --------------------------------------------------------------------------------


class Kosa8SandboxClientOptions(BaseSandboxClientOptions):
    """How `Kosa8SandboxClient.create` starts a kosa8 Cloud sandbox. Unknown fields are refused."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    type: Literal["kosa8"] = "kosa8"
    #: kosa8 template key (default: the account's default template).
    template: str | None = None
    #: OCI image for a sized sandbox.
    image: str | None = None
    #: Size as vCPU x GiB, for example ``"2x4"`` (a sized sandbox).
    size: str | None = None
    #: Region such as ``"us-ash1"``, ``"eu-hel1"``, ``"us"`` or ``"eu"`` (default: chosen by kosa8).
    region: str | None = None
    #: Lifetime: kosa8 deletes the sandbox this many seconds after it starts (60 s to 90 days).
    ttl_s: int | None = None
    #: Idle seconds before kosa8 puts the sandbox to sleep (default: the account setting).
    sleep_after_s: int | None = None
    #: Run every command in one long-lived container, so the whole filesystem and background
    #: processes last between commands (otherwise only ``/workspace`` is promised to).
    persistent: bool | None = None
    #: Environment for every command in the sandbox. Kept on the sandbox, not in session state.
    env: dict[str, str] | None = None
    #: Egress: ``False`` turns off the open internet; then only ``egress_allow`` hosts and
    #: ``egress_presets`` (named host sets such as ``"pypi"``) are reachable.
    internet: bool | None = None
    egress_allow: tuple[str, ...] | None = None
    egress_presets: tuple[str, ...] | None = None
    #: Names of org secrets the sandbox holds (set in the kosa8 dashboard or CLI).
    secrets: tuple[str, ...] | None = None
    labels: dict[str, str] | None = None
    name: str | None = None
    #: Ports `SandboxSession.resolve_exposed_port` may open as kosa8 previews.
    exposed_ports: tuple[int, ...] = ()
    #: Open exposed ports as public previews (default: private, signed links).
    public_ports: bool = False
    #: What shutdown does with the sandbox: delete it, put it to sleep, or leave it running.
    on_exit: OnExit = "delete"
    #: ``"tar"`` archives the workspace root; ``"snapshot"`` takes a kosa8 snapshot of the sandbox.
    workspace_persistence: WorkspacePersistence = "tar"
    #: Directory in the sandbox for the command wrapper's run files.
    run_dir: str = DEFAULT_RUN_DIR

    @field_validator("ttl_s")
    @classmethod
    def _check_ttl(cls, value: int | None) -> int | None:
        if value is not None and not 60 <= value <= _MAX_TTL_S:
            raise ValueError(f"ttl_s must be from 60 to {_MAX_TTL_S} seconds")
        return value

    @field_validator("sleep_after_s")
    @classmethod
    def _check_sleep(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("sleep_after_s must be 0 (never) or more")
        return value

    @field_validator("env")
    @classmethod
    def _check_env(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        return None if value is None else check_env(value)

    @field_validator("exposed_ports")
    @classmethod
    def _check_ports(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        for port in value:
            if isinstance(port, bool) or not 1 <= port <= 65535:
                raise ValueError(f"not a TCP port: {port!r}")
        return value

    @field_validator("run_dir")
    @classmethod
    def _check_run_dir(cls, value: str) -> str:
        if not value.startswith("/") or value.rstrip("/") == "":
            raise ValueError("run_dir must be an absolute path other than /")
        return value


class Kosa8SandboxSessionState(SandboxSessionState):
    """What resume needs to reconnect to (or recreate) a kosa8 sandbox. Holds no credentials and no
    environment values; ``secrets`` are org secret names only."""

    type: Literal["kosa8"] = "kosa8"
    sandbox_id: str
    template: str | None = None
    image: str | None = None
    size: str | None = None
    region: str | None = None
    ttl_s: int | None = None
    sleep_after_s: int | None = None
    persistent: bool | None = None
    internet: bool | None = None
    egress_allow: tuple[str, ...] | None = None
    egress_presets: tuple[str, ...] | None = None
    secrets: tuple[str, ...] | None = None
    labels: dict[str, str] | None = None
    name: str | None = None
    public_ports: bool = False
    on_exit: OnExit = "delete"
    workspace_persistence: WorkspacePersistence = "tar"
    run_dir: str = DEFAULT_RUN_DIR

    @field_validator("sandbox_id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return _check_sandbox_id(value)


def _egress_body(internet: bool | None, allow: tuple[str, ...] | None, presets: tuple[str, ...] | None) -> dict[str, Any] | None:
    body: dict[str, Any] = {}
    if internet is not None:
        body["internet"] = internet
    if allow is not None:
        body["allow"] = list(allow)
    if presets is not None:
        body["presets"] = list(presets)
    return body or None


def _create_kwargs(source: Kosa8SandboxClientOptions | Kosa8SandboxSessionState) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "template": source.template,
        "image": source.image,
        "size": source.size,
        "region": source.region,
        "ttl_s": source.ttl_s,
        "sleep_after_s": source.sleep_after_s,
        "persistent": source.persistent,
        "egress": _egress_body(source.internet, source.egress_allow, source.egress_presets),
        "secrets": list(source.secrets) if source.secrets is not None else None,
        "labels": dict(source.labels) if source.labels else None,
        "name": source.name,
    }
    return {k: v for k, v in kwargs.items() if v is not None}


# Session ------------------------------------------------------------------------------------------


class Kosa8SandboxSession(BaseSandboxSession):
    """One kosa8 Cloud sandbox as an Agents SDK sandbox session.

    Not supported, and refused rather than emulated: PTY sessions (``supports_pty()`` is False, so
    the Shell capability offers no ``write_stdin``), running as another user, and manifest mounts.
    """

    state: Kosa8SandboxSessionState

    def __init__(
        self,
        *,
        state: Kosa8SandboxSessionState,
        sandbox: AsyncCloudSandbox,
        cloud: AsyncCloud,
        create_env: Mapping[str, str] | None = None,
    ) -> None:
        self.state = state
        self._sandbox = sandbox
        self._cloud = cloud
        # Options env, kept in memory only, for a sandbox this session has to recreate.
        self._create_env = dict(create_env or {})
        self._workspace_root_ready = state.workspace_root_ready
        self._deleted = False
        self._runner = CommandRunner(self._exec_request, run_root=state.run_dir)
        self.register_persist_workspace_skip_path(STAGE_DIR)

    @classmethod
    def from_state(
        cls,
        state: Kosa8SandboxSessionState,
        *,
        sandbox: AsyncCloudSandbox,
        cloud: AsyncCloud,
        create_env: Mapping[str, str] | None = None,
    ) -> Kosa8SandboxSession:
        return cls(state=state, sandbox=sandbox, cloud=cloud, create_env=create_env)

    @property
    def sandbox_id(self) -> str:
        return self.state.sandbox_id

    @property
    def sandbox(self) -> AsyncCloudSandbox:
        """The `kosa8.AsyncCloudSandbox` behind this session, for kosa8 features the SDK has no
        interface for (checkpoints, fork, previews, egress)."""
        return self._sandbox

    # Runtime helpers and paths ---------------------------------------------------------------

    def _runtime_helpers(self) -> tuple[RuntimeHelperScript, ...]:
        return (RESOLVE_WORKSPACE_PATH_HELPER,)

    def _current_runtime_helper_cache_key(self) -> object | None:
        return self.state.sandbox_id

    async def _validate_path_access(self, path: Path | str, *, for_write: bool = False) -> Path:
        return await self._validate_remote_path_access(path, for_write=for_write)

    def _mark_workspace_root_ready_from_probe(self) -> None:
        super()._mark_workspace_root_ready_from_probe()
        self._workspace_root_ready = True

    # Commands --------------------------------------------------------------------------------

    async def _exec_request(self, argv: list[str], env: Mapping[str, str]) -> Any:
        return await self._sandbox.exec(argv, env=dict(env) if env else None)

    def _prepare_exec_command(self, *command: str | Path, shell: bool | list[str], user: str | User | None) -> list[str]:
        if user:
            raise _unsupported("kosa8 sandboxes do not run commands as another user", op="exec")
        return super()._prepare_exec_command(*command, shell=shell, user=None)

    async def _run(self, script: str, *, cwd: str, timeout: float | None, env: Mapping[str, str] | None = None) -> RunOutput:
        if env is None:
            env = check_env(await self.state.manifest.environment.resolve())
        return await self._runner.run(script, cwd=cwd, env=env, timeout=timeout)

    async def _exec_internal(self, *command: str | Path, timeout: float | None = None) -> ExecResult:
        argv = [str(c) for c in command]
        if not argv:
            raise ValueError("exec needs a command")
        if timeout is not None and timeout <= 0:
            timeout = 1
        cwd = self.state.manifest.root if self._workspace_root_ready else "/"
        try:
            out = await self._run(shlex.join(argv), cwd=cwd, timeout=timeout)
        except RunTimeout as error:
            raise ExecTimeoutError(command=argv, timeout_s=timeout, context={"backend": BACKEND_ID}, cause=error) from error
        except Kosa8TimeoutError as error:
            raise ExecTimeoutError(command=argv, timeout_s=timeout, context=_kosa8_context(error), cause=error) from error
        except Kosa8Error as error:
            ctx = _kosa8_context(error)
            if _is_gone_error(error):
                ctx["reason"] = "sandbox_gone"
            raise ExecTransportError(command=argv, context=ctx, cause=error, retryable=_retryable(error)) from error
        except RunError as error:
            raise ExecTransportError(command=argv, context={"backend": BACKEND_ID, "reason": str(error)}, cause=error) from error
        if out.timed_out:
            raise ExecTimeoutError(
                command=argv,
                timeout_s=timeout,
                context={
                    "backend": BACKEND_ID,
                    "stdout": out.stdout.decode("utf-8", "replace")[-4000:],
                    "stderr": out.stderr.decode("utf-8", "replace")[-4000:],
                },
            )
        return ExecResult(stdout=out.stdout, stderr=out.stderr, exit_code=out.exit_code)

    async def _checked(self, script: str, *, error_path: Path, reason: str, timeout: float, write: bool) -> RunOutput:
        """Run a setup command from ``/``; a failure becomes a workspace archive error."""
        error_cls = WorkspaceArchiveWriteError if write else WorkspaceArchiveReadError
        try:
            out = await self._run(script, cwd="/", timeout=timeout)
        except (Kosa8Error, RunError, RunTimeout) as error:
            raise error_cls(
                path=error_path, context={**_kosa8_context(error), "reason": reason}, cause=error, retryable=_retryable(error)
            ) from error
        if out.timed_out or out.exit_code != 0:
            raise error_cls(
                path=error_path,
                context={
                    "backend": BACKEND_ID,
                    "reason": reason,
                    "exit_code": out.exit_code,
                    "timed_out": out.timed_out,
                    "stderr": out.stderr.decode("utf-8", "replace")[-2000:],
                },
                retryable=False,
            )
        return out

    # Lifecycle -------------------------------------------------------------------------------

    async def _prepare_backend_workspace(self) -> None:
        if self._workspace_state_preserved_on_start() and self._workspace_root_ready:
            return
        root = self._workspace_root_path()
        try:
            out = await self._run(f"mkdir -p -- {shlex.quote(root.as_posix())}", cwd="/", timeout=FAST_OP_TIMEOUT_S)
        except (Kosa8Error, RunError, RunTimeout) as error:
            raise WorkspaceStartError(path=root, context=_kosa8_context(error), cause=error, retryable=_retryable(error)) from error
        if out.exit_code != 0:
            raise WorkspaceStartError(
                path=root,
                context={
                    "backend": BACKEND_ID,
                    "reason": "workspace_root_nonzero_exit",
                    "exit_code": out.exit_code,
                    "stderr": out.stderr.decode("utf-8", "replace")[-2000:],
                },
            )
        self._workspace_root_ready = True

    async def _after_start(self) -> None:
        # A snapshot restore replaces the sandbox; reinstall runtime helpers on the new one.
        if self._runtime_helper_cache_key != self._current_runtime_helper_cache_key():
            await self._ensure_runtime_helpers()

    async def running(self) -> bool:
        if not self._workspace_root_ready or self._deleted:
            return False
        try:
            await self._sandbox.refresh()
        except Exception:
            return False
        # A sleeping sandbox wakes on its next command, so it still counts as running.
        return self._sandbox.state in _LIVE_STATES

    async def _shutdown_backend(self) -> None:
        if self.state.on_exit == "keep" or self._deleted:
            return
        if self.state.on_exit == "sleep":
            try:
                await self._sandbox.sleep()
            except Kosa8Error as error:
                if not _is_gone_error(error):
                    logger.warning("could not put kosa8 sandbox %s to sleep on shutdown: %s", self.state.sandbox_id, error)
            return
        await self._delete_sandbox()

    async def _delete_sandbox(self) -> None:
        if self._deleted:
            return
        try:
            await self._sandbox.delete()
        except Kosa8Error as error:
            if not _is_gone_error(error):
                logger.warning("could not delete kosa8 sandbox %s: %s", self.state.sandbox_id, error)
                raise
        self._deleted = True

    # Files -----------------------------------------------------------------------------------

    def _reject_user(self, user: str | User | None, op: Any) -> None:
        if user is not None:
            raise _unsupported("kosa8 sandboxes do not read or write files as another user", op=op)

    async def _missing(self, path: Path) -> bool:
        """After a files API error: is the sandbox there and the path not?"""
        try:
            out = await self._run(f"test -e {shlex.quote(sandbox_path_str(path))}", cwd="/", timeout=FAST_OP_TIMEOUT_S)
        except Exception:
            return False
        return out.exit_code != 0 and not out.timed_out

    async def read(self, path: Path, *, user: str | User | None = None) -> io.IOBase:
        self._reject_user(user, "read")
        workspace_path = await self._validate_path_access(path)
        remote = sandbox_path_str(workspace_path)
        try:
            try:
                data = await self._sandbox.files.read(remote)
            except Kosa8ApiError as error:
                if error.status != 413:
                    raise
                data = await self._sandbox.files.read_raw(remote)
        except Kosa8Error as error:
            if await self._missing(workspace_path):
                raise WorkspaceReadNotFoundError(path=path, cause=error) from error
            raise WorkspaceArchiveReadError(path=path, context=_kosa8_context(error), cause=error, retryable=_retryable(error)) from error
        return io.BytesIO(bytes(data))

    async def _read_bounded(self, path: Path, *, max_bytes: int) -> bytes:
        workspace_path = await self._validate_path_access(path)
        remote = sandbox_path_str(workspace_path)
        try:
            data = await self._sandbox.files.read(remote, offset=0, length=max_bytes)
        except Kosa8ApiError as error:
            if error.status == 416:
                return b""
            if await self._missing(workspace_path):
                raise WorkspaceReadNotFoundError(path=path) from None
            raise WorkspaceArchiveReadError(path=path, retryable=_retryable(error)) from None
        except Kosa8Error as error:
            raise WorkspaceArchiveReadError(path=path, retryable=_retryable(error)) from None
        return bytes(data[:max_bytes])

    async def _put(self, remote: str, payload: bytes) -> None:
        if len(payload) > FILES_API_MAX_BYTES:
            await self._sandbox.files.write_raw(remote, payload)
        else:
            await self._sandbox.files.write(remote, payload)

    async def write(self, path: Path, data: io.IOBase, *, user: str | User | None = None) -> None:
        self._reject_user(user, "write")
        payload = data.read()
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        if not isinstance(payload, bytes | bytearray):
            raise WorkspaceWriteTypeError(path=path, actual_type=type(payload).__name__)
        workspace_path = await self._validate_path_access(path, for_write=True)
        remote = sandbox_path_str(workspace_path)
        try:
            try:
                await self._put(remote, bytes(payload))
            except Kosa8Error:
                # Retry once only when the parent directory is what was missing.
                if not await self._missing(workspace_path.parent):
                    raise
                parent = posixpath.dirname(remote) or "/"
                out = await self._run(f"mkdir -p -- {shlex.quote(parent)}", cwd="/", timeout=FAST_OP_TIMEOUT_S)
                if out.exit_code != 0:
                    raise
                await self._put(remote, bytes(payload))
        except (Kosa8Error, RunError, RunTimeout) as error:
            raise WorkspaceArchiveWriteError(
                path=workspace_path, context=_kosa8_context(error), cause=error, retryable=_retryable(error)
            ) from error

    # Workspace archives ----------------------------------------------------------------------

    def _stage_paths(self) -> tuple[str, str]:
        root = self._workspace_root_path().as_posix().rstrip("/") or "/"
        stage_dir = posixpath.join(root, STAGE_DIR)
        return stage_dir, posixpath.join(stage_dir, f"{uuid.uuid4().hex}.tar")

    async def _remove_quietly(self, remote: str) -> None:
        try:
            await self._run(f"rm -f -- {shlex.quote(remote)}", cwd="/", timeout=FAST_OP_TIMEOUT_S)
        except Exception:
            pass

    async def persist_workspace(self) -> io.IOBase:
        if self.state.workspace_persistence == "snapshot":
            return await self._persist_via_snapshot()
        return await self._persist_via_tar()

    async def _persist_via_tar(self) -> io.IOBase:
        root = self._workspace_root_path()
        error_root = posix_path_for_error(root)
        stage_dir, stage_file = self._stage_paths()
        excludes = " ".join(
            [*shell_tar_exclude_args(self._persist_workspace_skip_relpaths()), f"--exclude={shlex.quote('./' + STAGE_DIR)}"]
        )
        script = (
            f"mkdir -p -- {shlex.quote(stage_dir)} && "
            f"tar {excludes} -C {shlex.quote(root.as_posix())} -cf {shlex.quote(stage_file)} . && "
            f"wc -c < {shlex.quote(stage_file)}"
        )
        try:
            out = await self._checked(script, error_path=error_root, reason="snapshot_tar_failed", timeout=ARCHIVE_TIMEOUT_S, write=False)
            size = int(out.stdout.decode("ascii", "replace").strip() or "0")
            try:
                if size > FILES_API_MAX_BYTES:
                    raw = await self._sandbox.files.read_raw(stage_file)
                else:
                    raw = await self._sandbox.files.read(stage_file)
            except Kosa8Error as error:
                raise WorkspaceArchiveReadError(
                    path=error_root,
                    context={**_kosa8_context(error), "reason": "snapshot_download_failed"},
                    cause=error,
                    retryable=_retryable(error),
                ) from error
            if len(raw) != size:
                raise WorkspaceArchiveReadError(
                    path=error_root, context={"backend": BACKEND_ID, "reason": "snapshot_size_mismatch", "expected": size, "got": len(raw)}
                )
        finally:
            await self._remove_quietly(stage_file)
        return io.BytesIO(bytes(raw))

    async def _persist_via_snapshot(self) -> io.IOBase:
        error_root = posix_path_for_error(self._workspace_root_path())
        try:
            snap = await self._sandbox.snapshot(f"openai-agents-{self.state.session_id.hex[:12]}")
        except Kosa8Error as error:
            raise WorkspaceArchiveReadError(
                path=error_root,
                context={**_kosa8_context(error), "reason": "native_snapshot_failed"},
                cause=error,
                retryable=_retryable(error),
            ) from error
        snapshot_id = snap.get("id") if isinstance(snap, dict) else None
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise WorkspaceArchiveReadError(path=error_root, context={"backend": BACKEND_ID, "reason": "native_snapshot_no_id"})
        return io.BytesIO(_encode_snapshot_ref(snapshot_id))

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = self._workspace_root_path()
        error_root = posix_path_for_error(root)
        raw = data.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if not isinstance(raw, bytes | bytearray):
            raise WorkspaceWriteTypeError(path=error_root, actual_type=type(raw).__name__)
        raw = bytes(raw)

        snapshot_id = _decode_snapshot_ref(raw)
        if snapshot_id is not None:
            await self._restore_snapshot(snapshot_id, error_root)
            return

        try:
            validate_tar_bytes(raw, allow_external_symlink_targets=False)
        except UnsafeTarMemberError as error:
            raise WorkspaceArchiveWriteError(
                path=error_root,
                context={"backend": BACKEND_ID, "reason": "unsafe_or_invalid_tar", "member": error.member, "detail": str(error)},
                cause=error,
            ) from error

        stage_dir, stage_file = self._stage_paths()
        await self._checked(
            f"mkdir -p -- {shlex.quote(stage_dir)}",
            error_path=error_root,
            reason="hydrate_mkdir_failed",
            timeout=FAST_OP_TIMEOUT_S,
            write=True,
        )
        try:
            try:
                await self._put(stage_file, raw)
            except Kosa8Error as error:
                raise WorkspaceArchiveWriteError(
                    path=error_root,
                    context={**_kosa8_context(error), "reason": "hydrate_upload_failed"},
                    cause=error,
                    retryable=_retryable(error),
                ) from error
            await self._checked(
                f"tar -C {shlex.quote(root.as_posix())} -xf {shlex.quote(stage_file)}",
                error_path=error_root,
                reason="hydrate_nonzero_exit",
                timeout=ARCHIVE_TIMEOUT_S,
                write=True,
            )
        finally:
            await self._remove_quietly(stage_file)
        self._workspace_root_ready = True

    async def _restore_snapshot(self, snapshot_id: str, error_root: Path) -> None:
        """Replace this session's sandbox with a new one started from a kosa8 snapshot."""
        try:
            await self._delete_sandbox()
        except Exception:
            pass
        kwargs = _create_kwargs(self.state)
        # A create from a snapshot takes the snapshot's template, size and image.
        for key in ("template", "image", "size", "region", "persistent"):
            kwargs.pop(key, None)
        try:
            box = await self._cloud.sandboxes.create(snapshot=snapshot_id, env=self._create_env or None, **kwargs)
        except Kosa8Error as error:
            raise WorkspaceArchiveWriteError(
                path=error_root,
                context={**_kosa8_context(error), "reason": "native_snapshot_restore_failed", "snapshot_id": snapshot_id},
                cause=error,
                retryable=_retryable(error),
            ) from error
        self._sandbox = box
        self._deleted = False
        self.state.sandbox_id = _check_sandbox_id(box.id)
        self._workspace_root_ready = True

    # Exposed ports ---------------------------------------------------------------------------

    async def _resolve_exposed_port(self, port: int) -> ExposedPortEndpoint:
        try:
            try:
                # AsyncCloudPreviews shares CloudPreviews' signatures but its calls are coroutines.
                previews: Any = self._sandbox.previews
                preview = await previews.create(port, public=True if self.state.public_ports else None)
            except Kosa8ConflictError:
                preview = await previews.link(port)
        except Kosa8Error as error:
            raise ExposedPortUnavailableError(
                port=port,
                exposed_ports=self.state.exposed_ports,
                reason="backend_unavailable",
                context=_kosa8_context(error),
                cause=error,
                retryable=_retryable(error),
            ) from error
        url = preview.get("url") if isinstance(preview, dict) else None
        endpoint = _endpoint_from_url(url) if isinstance(url, str) else None
        if endpoint is None:
            raise ExposedPortUnavailableError(
                port=port,
                exposed_ports=self.state.exposed_ports,
                reason="backend_unavailable",
                context={"backend": BACKEND_ID, "detail": "preview_without_url"},
            )
        return endpoint


def _encode_snapshot_ref(snapshot_id: str) -> bytes:
    return _SNAPSHOT_MAGIC + json.dumps({"snapshot_id": snapshot_id}, separators=(",", ":")).encode("utf-8")


def _decode_snapshot_ref(raw: bytes) -> str | None:
    if not raw.startswith(_SNAPSHOT_MAGIC):
        return None
    try:
        value = json.loads(raw[len(_SNAPSHOT_MAGIC) :].decode("utf-8")).get("snapshot_id")
    except (ValueError, AttributeError):
        return None
    return value if isinstance(value, str) and value else None


def _endpoint_from_url(url: str) -> ExposedPortEndpoint | None:
    split = urlsplit(url)
    if split.scheme not in ("http", "https") or not split.hostname:
        return None
    tls = split.scheme == "https"
    port = split.port or (443 if tls else 80)
    return ExposedPortEndpoint(host=split.hostname, port=port, tls=tls, query=split.query)


# Client -------------------------------------------------------------------------------------------


class Kosa8SandboxClient(BaseSandboxClient[Kosa8SandboxClientOptions]):
    """Creates, resumes and deletes kosa8 Cloud sandboxes for `SandboxRunConfig(client=...)`.

    The API key comes from ``api_key``, else ``KOSA8_API_KEY``, else ``kosa8 login``; or pass a
    ready `kosa8.AsyncCloud` as ``cloud`` (you close it). A client that opened its own connection
    pool closes it in `aclose()` (or ``async with``).
    """

    backend_id = BACKEND_ID
    supports_default_options = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        cloud: AsyncCloud | None = None,
        instrumentation: Instrumentation | None = None,
        dependencies: Dependencies | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._cloud = cloud
        self._own_cloud: AsyncCloud | None = None
        self._instrumentation = instrumentation if instrumentation is not None else Instrumentation()
        self._dependencies = dependencies

    def __repr__(self) -> str:
        return f"Kosa8SandboxClient(base_url={self._base_url or (self._cloud.base_url if self._cloud else None)!r})"

    @property
    def cloud(self) -> AsyncCloud:
        """The `kosa8.AsyncCloud` this client uses (opened on first use)."""
        if self._cloud is not None:
            return self._cloud
        if self._own_cloud is None:
            self._own_cloud = AsyncCloud(self._api_key, base_url=self._base_url)
        return self._own_cloud

    async def aclose(self) -> None:
        """Close the connection pool this client opened. Sandboxes are not touched."""
        own, self._own_cloud = self._own_cloud, None
        if own is not None:
            await own.aclose()

    async def __aenter__(self) -> Kosa8SandboxClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def create(
        self,
        *,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        manifest: Manifest | None = None,
        options: Kosa8SandboxClientOptions | None = None,
    ) -> SandboxSession:
        if options is None:
            options = Kosa8SandboxClientOptions()
        if not isinstance(options, Kosa8SandboxClientOptions):
            raise TypeError(f"Kosa8SandboxClient.create expects Kosa8SandboxClientOptions, got {type(options).__name__}")
        manifest = manifest if manifest is not None else Manifest()
        self._validate_manifest_for_create(manifest)
        _reject_unsupported_manifest(manifest)

        session_id = uuid.uuid4()
        snapshot_instance = resolve_snapshot(snapshot, str(session_id))
        root = Path(manifest.root)
        try:
            box = await self.cloud.sandboxes.create(env=dict(options.env) if options.env else None, **_create_kwargs(options))
        except Kosa8Error as error:
            _raise_start_error(error, root, "sandbox_create_failed")
        try:
            state = Kosa8SandboxSessionState(
                session_id=session_id,
                manifest=manifest,
                snapshot=snapshot_instance,
                sandbox_id=box.id,
                exposed_ports=options.exposed_ports,
                **{field: getattr(options, field) for field in _STATE_FIELDS},
            )
            inner = Kosa8SandboxSession.from_state(state, sandbox=box, cloud=self.cloud, create_env=options.env)
            return self._wrap_session(inner, instrumentation=self._instrumentation)
        except BaseException:
            try:
                await box.delete()
            except Exception:
                pass
            raise

    async def resume(self, state: SandboxSessionState) -> SandboxSession:
        if not isinstance(state, Kosa8SandboxSessionState):
            raise TypeError("Kosa8SandboxClient.resume expects a Kosa8SandboxSessionState")
        state.assert_path_grants_rebound()
        _reject_unsupported_manifest(state.manifest)
        root = Path(state.manifest.root)

        box: AsyncCloudSandbox | None = None
        try:
            box = await self.cloud.sandboxes.get(state.sandbox_id)
            if box.state in _GONE_STATES:
                box = None
            elif box.state in _ASLEEP_STATES:
                await box.wake()
        except Kosa8Error as error:
            if not _is_gone_error(error):
                _raise_start_error(error, root, "sandbox_resume_failed")
            box = None

        reconnected = box is not None
        if box is None:
            # The sandbox is gone: start a replacement; start() restores the saved snapshot into it.
            try:
                box = await self.cloud.sandboxes.create(**_create_kwargs(state))
            except Kosa8Error as error:
                _raise_start_error(error, root, "sandbox_create_failed")
            state.sandbox_id = _check_sandbox_id(box.id)
            state.workspace_root_ready = False

        inner = Kosa8SandboxSession.from_state(state, sandbox=box, cloud=self.cloud)
        inner._set_start_state_preserved(reconnected, system=reconnected)
        return self._wrap_session(inner, instrumentation=self._instrumentation)

    async def delete(self, session: SandboxSession) -> SandboxSession:
        """Delete the session's sandbox when its ``on_exit`` is ``"delete"`` (shutdown usually
        already has; this is idempotent). ``"sleep"`` and ``"keep"`` sandboxes are left alone."""
        inner = session._inner
        if not isinstance(inner, Kosa8SandboxSession):
            raise TypeError("Kosa8SandboxClient.delete expects a Kosa8SandboxSession")
        if inner.state.on_exit == "delete":
            await inner._delete_sandbox()
        return session

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return self._deserialize_session_state_payload(payload, Kosa8SandboxSessionState)

    async def delete_sandbox(self, sandbox_id: str) -> None:
        """Delete a sandbox by id (one already gone is fine), for sandboxes left with
        ``on_exit="sleep"`` or ``"keep"``."""
        box = AsyncCloudSandbox(self.cloud, {"id": _check_sandbox_id(sandbox_id)})
        try:
            await box.delete()
        except Kosa8Error as error:
            if not _is_gone_error(error):
                raise


_STATE_FIELDS = (
    "template",
    "image",
    "size",
    "region",
    "ttl_s",
    "sleep_after_s",
    "persistent",
    "internet",
    "egress_allow",
    "egress_presets",
    "secrets",
    "labels",
    "name",
    "public_ports",
    "on_exit",
    "workspace_persistence",
    "run_dir",
)


def _raise_start_error(error: Kosa8Error, root: Path, reason: str) -> NoReturn:
    raise WorkspaceStartError(
        path=root,
        message=f"kosa8 Cloud: {error.message or type(error).__name__}",
        context={**_kosa8_context(error), "reason": reason},
        cause=error,
        retryable=_retryable(error),
    ) from error
