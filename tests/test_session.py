"""Every `BaseSandboxSession` method the package implements, against the fake kosa8 API."""

from __future__ import annotations

import asyncio
import io
import os
import tarfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from agents.sandbox import Manifest, User
from agents.sandbox.entries import File
from agents.sandbox.errors import (
    ConfigurationError,
    ExecTimeoutError,
    ExecTransportError,
    ExposedPortUnavailableError,
    InvalidManifestPathError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
    WorkspaceStartError,
)
from agents.sandbox.session import SandboxSession

import openai_agents_kosa8._exec as k8exec
import openai_agents_kosa8._sandbox as k8sandbox
from openai_agents_kosa8 import Kosa8SandboxClient, Kosa8SandboxClientOptions, Kosa8SandboxSession, Kosa8SandboxSessionState

from .fake_kosa8 import FakeKosa8

Make = Callable[..., Awaitable[SandboxSession]]


@pytest.fixture
def make(client: Kosa8SandboxClient, root: Path, run_dir: str) -> Make:
    async def _make(manifest: Manifest | None = None, **options: Any) -> SandboxSession:
        options.setdefault("run_dir", run_dir)
        return await client.create(
            manifest=manifest or Manifest(root=str(root)),
            options=Kosa8SandboxClientOptions(**options),
        )

    return _make


def inner(session: SandboxSession) -> Kosa8SandboxSession:
    assert isinstance(session._inner, Kosa8SandboxSession)
    return session._inner


# Create ---------------------------------------------------------------------------------------


async def test_create_sends_options_to_kosa8(make: Make, fake: FakeKosa8) -> None:
    session = await make(
        template="universal",
        size="2x4",
        region="eu",
        ttl_s=900,
        sleep_after_s=120,
        persistent=True,
        env={"GREETING": "hi"},
        internet=False,
        egress_allow=("pypi.org",),
        egress_presets=("pypi",),
        secrets=("GH_TOKEN",),
        labels={"team": "a"},
        name="agent-1",
    )
    box = fake.sandboxes[inner(session).sandbox_id]
    assert box.create_body == {
        "template": "universal",
        "size": "2x4",
        "region": "eu",
        "ttl_s": 900,
        "sleep_after_s": 120,
        "persistent": True,
        "env": {"GREETING": "hi"},
        "egress": {"internet": False, "allow": ["pypi.org"], "presets": ["pypi"]},
        "secrets": ["GH_TOKEN"],
        "labels": {"team": "a"},
        "name": "agent-1",
    }
    state = inner(session).state
    assert isinstance(state, Kosa8SandboxSessionState)
    assert state.egress_allow == ("pypi.org",)
    assert "env" not in state.model_dump()


async def test_create_with_default_options(client: Kosa8SandboxClient, fake: FakeKosa8) -> None:
    session = await client.create(options=None)
    assert fake.sandboxes[inner(session).sandbox_id].create_body == {}
    await client.delete(session)


async def test_create_refuses_other_options_types(client: Kosa8SandboxClient) -> None:
    with pytest.raises(TypeError):
        await client.create(options={"type": "kosa8"})  # type: ignore[arg-type]


async def test_create_refuses_users_before_allocating(make: Make, fake: FakeKosa8, root: Path) -> None:
    with pytest.raises(ConfigurationError, match="users"):
        await make(Manifest(root=str(root), users=[User(name="agent")]))
    assert fake.count("POST", "/v1/sandboxes") == 0


async def test_create_error_is_a_start_error(make: Make, fake: FakeKosa8) -> None:
    fake.fail("POST", "/v1/sandboxes", 402, "payment_required")
    with pytest.raises(WorkspaceStartError) as info:
        await make()
    assert info.value.retryable is False
    assert info.value.context["code"] == "payment_required"
    assert info.value.context["status"] == 402


# Start, exec ----------------------------------------------------------------------------------


async def test_start_creates_the_root_and_applies_the_manifest(make: Make, root: Path) -> None:
    session = await make(Manifest(root=str(root), entries={"notes/a.txt": File(content=b"from manifest")}))
    async with session:
        assert (root / "notes" / "a.txt").read_bytes() == b"from manifest"
        assert await session.running()


async def test_exec_output_exit_code_and_cwd(make: Make, root: Path) -> None:
    async with await make() as session:
        result = await session.exec("pwd; printf out; printf err >&2; exit 7")
        assert result.exit_code == 7
        assert result.stdout == f"{root}\nout".encode()
        assert result.stderr == b"err"


async def test_exec_is_byte_exact(make: Make) -> None:
    async with await make() as session:
        result = await session.exec("printf '\\000\\377\\200abc'")
        assert result.stdout == b"\x00\xff\x80abc"


async def test_exec_argv_without_shell(make: Make) -> None:
    async with await make() as session:
        result = await session.exec("printf", "%s|", "a b", "$HOME", shell=False)
        assert result.stdout == b"a b|$HOME|"


async def test_exec_uses_manifest_env_and_create_env(make: Make, root: Path) -> None:
    session = await make(Manifest(root=str(root), environment={"value": {"FROM_MANIFEST": "m"}}), env={"FROM_OPTIONS": "o"})
    async with session:
        result = await session.exec('printf "%s %s %s" "$FROM_MANIFEST" "$FROM_OPTIONS" "${K8_RUN:-unset}"')
        assert result.stdout == b"m o unset"


async def test_exec_large_output_is_read_back_in_chunks(make: Make, fake: FakeKosa8) -> None:
    async with await make() as session:
        size = k8exec.INLINE_BYTES + 3 * k8exec.CHUNK_BYTES + 17
        result = await session.exec(f"head -c {size} /dev/zero | tr '\\0' 'x'")
        assert result.exit_code == 0
        assert result.stdout == b"x" * size
        chunk_reads = [b for b in fake.exec_bodies if k8exec.CHUNK in b["cmd"]]
        assert len(chunk_reads) >= 4


async def test_exec_large_command_is_staged(make: Make, fake: FakeKosa8) -> None:
    async with await make() as session:
        payload = "y" * (k8exec.BODY_LIMIT + 5000)
        result = await session.exec(f"printf %s {payload} | wc -c")
        assert result.stdout.strip() == str(len(payload)).encode()
        assert any(k8exec.STAGE in b["cmd"] for b in fake.exec_bodies)


async def test_exec_outlives_one_wait_request(make: Make, fake: FakeKosa8, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(k8exec, "WAIT_S", 1)
    async with await make() as session:
        result = await session.exec("sleep 2.5; echo done")
        assert result.stdout == b"done\n"
        waits = [b for b in fake.exec_bodies if k8exec.WAIT in b["cmd"]]
        assert len(waits) >= 2


async def test_exec_timeout_kills_the_command(make: Make, root: Path) -> None:
    async with await make() as session:
        marker = root / "late"
        started = time.monotonic()
        with pytest.raises(ExecTimeoutError) as info:
            await session.exec(f"echo early; sleep 5; touch {marker}", timeout=1)
        assert time.monotonic() - started < 4.5
        assert info.value.timeout_s == 1
        assert "early" in str(info.value.context.get("stdout"))
        await asyncio.sleep(5)
        assert not marker.exists()


async def test_exec_cancel_kills_the_command(make: Make, root: Path, fake: FakeKosa8) -> None:
    async with await make() as session:
        marker = root / "after-cancel"
        task = asyncio.create_task(session.exec(f"sleep 3; touch {marker}"))
        await asyncio.sleep(1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert any(k8exec.KILL in b["cmd"] for b in fake.exec_bodies)
        await asyncio.sleep(3)
        assert not marker.exists()


async def test_exec_on_a_deleted_sandbox_is_a_transport_error(make: Make, fake: FakeKosa8) -> None:
    async with await make() as session:
        fake.sandboxes[inner(session).sandbox_id].state = "deleted"
        with pytest.raises(ExecTransportError) as info:
            await session.exec("true")
        assert info.value.retryable is False
        assert info.value.context["reason"] == "sandbox_gone"


async def test_exec_org_frozen_is_not_retryable(make: Make, fake: FakeKosa8) -> None:
    async with await make() as session:
        fake.fail("POST", "/exec", 423, "org_frozen")
        with pytest.raises(ExecTransportError) as info:
            await session.exec("true")
        assert info.value.retryable is False
        assert info.value.context["code"] == "org_frozen"


async def test_exec_as_another_user_is_refused(make: Make) -> None:
    async with await make() as session:
        with pytest.raises(ConfigurationError):
            await session.exec("id", user="nobody")


async def test_no_pty(make: Make) -> None:
    async with await make() as session:
        assert session.supports_pty() is False
        with pytest.raises(NotImplementedError):
            await session.pty_exec_start("sh")


# Files ----------------------------------------------------------------------------------------


async def test_write_read_round_trip_and_parent_dirs(make: Make, root: Path) -> None:
    async with await make() as session:
        data = bytes(range(256)) * 10
        await session.write(Path("deep/er/file.bin"), io.BytesIO(data))
        assert (root / "deep" / "er" / "file.bin").read_bytes() == data
        assert (await session.read(Path("deep/er/file.bin"))).read() == data
        await session.write(Path(str(root / "abs.txt")), io.BytesIO(b"absolute"))
        assert (root / "abs.txt").read_bytes() == b"absolute"


async def test_read_missing_file(make: Make) -> None:
    async with await make() as session:
        with pytest.raises(WorkspaceReadNotFoundError):
            await session.read(Path("nope.txt"))


async def test_paths_outside_the_root_are_refused(make: Make, root: Path, tmp_path: Path) -> None:
    async with await make() as session:
        with pytest.raises(InvalidManifestPathError):
            await session.read(Path("../outside.txt"))
        (tmp_path / "secret.txt").write_text("secret")
        os.symlink(tmp_path / "secret.txt", root / "link.txt")
        with pytest.raises(InvalidManifestPathError):
            await session.read(Path("link.txt"))
        with pytest.raises(InvalidManifestPathError):
            await session.write(Path("link.txt"), io.BytesIO(b"overwrite"))
        assert (tmp_path / "secret.txt").read_text() == "secret"


async def test_large_files_use_the_streamed_endpoint(make: Make, fake: FakeKosa8, monkeypatch: pytest.MonkeyPatch) -> None:
    fake.max_file_bytes = 1000
    monkeypatch.setattr(k8sandbox, "FILES_API_MAX_BYTES", 1000)
    async with await make() as session:
        data = os.urandom(5000)
        await session.write(Path("big.bin"), io.BytesIO(data))
        assert fake.count("PUT", "/files/raw") == 1
        assert (await session.read(Path("big.bin"))).read() == data
        assert fake.count("GET", "/files/raw") == 1


async def test_read_bounded(make: Make, root: Path) -> None:
    async with await make() as session:
        (root / "ten.txt").write_bytes(b"0123456789")
        (root / "empty.txt").write_bytes(b"")
        assert await session.read_bounded(Path("ten.txt"), max_bytes=4) == b"0123"
        assert await session.read_bounded(Path("ten.txt"), max_bytes=100) == b"0123456789"
        assert await session.read_bounded(Path("empty.txt"), max_bytes=4) == b""
        with pytest.raises(WorkspaceReadNotFoundError):
            await session.read_bounded(Path("missing.txt"), max_bytes=4)


async def test_files_as_another_user_are_refused(make: Make) -> None:
    async with await make() as session:
        with pytest.raises(ConfigurationError):
            await session.read(Path("a"), user="nobody")
        with pytest.raises(ConfigurationError):
            await session.write(Path("a"), io.BytesIO(b"x"), user="nobody")


async def test_inherited_file_helpers(make: Make, root: Path) -> None:
    async with await make() as session:
        await session.mkdir("d/e", parents=True)
        await session.write(Path("d/e/f.txt"), io.BytesIO(b"f"))
        names = sorted(Path(entry.path).name for entry in await session.ls("d/e"))
        assert names == ["f.txt"]
        # The SDK's mv needs GNU `mv -T`; the fake runs commands on this machine (live tier covers it).
        if (await session.exec("mv --version")).ok():
            await session.mv("d/e/f.txt", "d/g.txt")
            assert (root / "d" / "g.txt").read_bytes() == b"f"
        await session.rm("d", recursive=True)
        assert not (root / "d").exists()


# Status and shutdown --------------------------------------------------------------------------


async def test_running_follows_the_sandbox(make: Make, fake: FakeKosa8) -> None:
    session = await make()
    assert await session.running() is False  # not started
    await session.start()
    box = fake.sandboxes[inner(session).sandbox_id]
    assert await session.running() is True
    box.state = "sleeping"
    assert await session.running() is True  # wakes on its next command
    box.state = "deleted"
    assert await session.running() is False
    await session.aclose()


async def test_shutdown_deletes_once(make: Make, fake: FakeKosa8, client: Kosa8SandboxClient) -> None:
    session = await make()
    await session.start()
    sid = inner(session).sandbox_id
    await session.aclose()
    assert fake.sandboxes[sid].state == "deleted"
    await session.shutdown()
    await client.delete(session)
    assert fake.count("DELETE", f"/v1/sandboxes/{sid}") == 1


async def test_shutdown_sleep_and_keep(make: Make, fake: FakeKosa8, client: Kosa8SandboxClient) -> None:
    sleeper = await make(on_exit="sleep")
    keeper = await make(on_exit="keep")
    for s in (sleeper, keeper):
        await s.start()
        await s.aclose()
        await client.delete(s)
    assert fake.sandboxes[inner(sleeper).sandbox_id].state == "sleeping"
    assert fake.sandboxes[inner(keeper).sandbox_id].state == "running"
    assert fake.count("DELETE", "") == 0
    await client.delete_sandbox(inner(keeper).sandbox_id)
    await client.delete_sandbox(inner(keeper).sandbox_id)  # already gone is fine
    assert fake.sandboxes[inner(keeper).sandbox_id].state == "deleted"


async def test_partial_start_is_cleaned_up(make: Make, fake: FakeKosa8) -> None:
    session = await make()
    fake.fail("POST", "/exec", 402, "payment_required")
    with pytest.raises(WorkspaceStartError):
        await session.start()
    await session.aclose()
    assert fake.sandboxes[inner(session).sandbox_id].state == "deleted"


# Workspace persistence ------------------------------------------------------------------------


async def test_persist_and_hydrate_tar(make: Make, root: Path, tmp_path: Path, run_dir: str, client: Kosa8SandboxClient) -> None:
    async with await make() as session:
        await session.write(Path("src/app.py"), io.BytesIO(b"print('hi')\n"))
        await session.exec("mkdir -p empty-dir && ln -s src/app.py link.py")
        archive = (await session.persist_workspace()).read()
    names = tarfile.open(fileobj=io.BytesIO(archive)).getnames()
    assert "./src/app.py" in names
    assert not any(k8sandbox.STAGE_DIR in n for n in names)

    other_root = (tmp_path / "other").resolve()
    other = await client.create(manifest=Manifest(root=str(other_root)), options=Kosa8SandboxClientOptions(run_dir=run_dir))
    async with other:
        await other.hydrate_workspace(io.BytesIO(archive))
        assert (other_root / "src" / "app.py").read_bytes() == b"print('hi')\n"
        assert (other_root / "link.py").is_symlink()
        assert (other_root / "empty-dir").is_dir()
        assert list((other_root / k8sandbox.STAGE_DIR).iterdir()) == []


async def test_hydrate_refuses_unsafe_tar(make: Make, tmp_path: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    async with await make() as session:
        with pytest.raises(WorkspaceArchiveWriteError):
            await session.hydrate_workspace(io.BytesIO(buf.getvalue()))
    assert not (tmp_path / "escape.txt").exists()


async def test_persist_and_hydrate_with_kosa8_snapshots(make: Make, fake: FakeKosa8) -> None:
    async with await make(workspace_persistence="snapshot", ttl_s=600, env={"K": "v"}) as session:
        first = inner(session).sandbox_id
        ref = (await session.persist_workspace()).read()
        assert ref.startswith(b"KOSA8_SANDBOX_SNAPSHOT_V1\n")
        assert len(fake.snapshots) == 1
        await session.hydrate_workspace(io.BytesIO(ref))
        second = inner(session).sandbox_id
        assert second != first
        assert fake.sandboxes[first].state == "deleted"
        assert fake.sandboxes[second].create_body == {"snapshot": fake.snapshots[0], "ttl_s": 600, "env": {"K": "v"}}
        assert (await session.exec("echo after")).stdout == b"after\n"
    assert fake.sandboxes[second].state == "deleted"


# Resume ---------------------------------------------------------------------------------------


async def _saved_state(make: Make, client: Kosa8SandboxClient, **options: Any) -> dict[str, object]:
    session = await make(**options)
    await session.start()
    payload = client.serialize_session_state(inner(session).state)
    return payload


async def test_resume_reconnects_to_a_live_sandbox(make: Make, client: Kosa8SandboxClient, fake: FakeKosa8) -> None:
    payload = await _saved_state(make, client, on_exit="keep")
    sid = payload["sandbox_id"]
    fake.sandboxes[str(sid)].state = "sleeping"
    resumed = await client.resume(client.deserialize_session_state(payload))
    assert inner(resumed).sandbox_id == sid
    assert fake.count("POST", "/wake") == 1
    assert inner(resumed)._workspace_state_preserved_on_start() is True
    async with resumed:
        assert (await resumed.exec("echo back")).stdout == b"back\n"


async def test_resume_replaces_a_deleted_sandbox(make: Make, client: Kosa8SandboxClient, fake: FakeKosa8) -> None:
    payload = await _saved_state(make, client, on_exit="keep", template="universal")
    old = str(payload["sandbox_id"])
    fake.sandboxes[old].state = "deleted"
    resumed = await client.resume(client.deserialize_session_state(payload))
    new = inner(resumed).sandbox_id
    assert new != old
    assert fake.sandboxes[new].create_body == {"template": "universal"}
    assert inner(resumed).state.workspace_root_ready is False
    assert inner(resumed)._workspace_state_preserved_on_start() is False
    async with resumed:
        assert (await resumed.exec("echo new")).stdout == b"new\n"


async def test_resume_does_not_replace_on_a_transient_error(make: Make, client: Kosa8SandboxClient, fake: FakeKosa8) -> None:
    payload = await _saved_state(make, client, on_exit="keep")
    creates = fake.count("POST", "/v1/sandboxes")
    fake.fail("GET", f"/v1/sandboxes/{payload['sandbox_id']}", 400, "bad_request")
    with pytest.raises(WorkspaceStartError):
        await client.resume(client.deserialize_session_state(payload))
    assert fake.count("POST", "/v1/sandboxes") == creates


async def test_resume_refuses_other_state_types(client: Kosa8SandboxClient) -> None:
    with pytest.raises(TypeError):
        await client.resume(object())  # type: ignore[arg-type]


# Exposed ports --------------------------------------------------------------------------------


async def test_exposed_ports_resolve_to_previews(make: Make) -> None:
    async with await make(exposed_ports=(3000,)) as session:
        endpoint = await session.resolve_exposed_port(3000)
        assert endpoint.tls is True and endpoint.port == 443
        assert endpoint.host.startswith("p3000-")
        assert endpoint.query == "k8_token=t3000"
        again = await session.resolve_exposed_port(3000)  # 409 from create, then a fresh link
        assert again.host == endpoint.host
        with pytest.raises(ExposedPortUnavailableError):
            await session.resolve_exposed_port(8080)
