"""Live tier: real kosa8 Cloud sandboxes. Skipped unless KOSA8_API_KEY is set.

Each test gives its sandboxes a 15 minute lifetime (``ttl_s``), so a crashed run cannot leak them.
"""

from __future__ import annotations

import io
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from agents import RunConfig, Runner
from agents.sandbox import Manifest, SandboxAgent, SandboxRunConfig
from agents.sandbox.capabilities import Shell
from agents.sandbox.errors import ExecTimeoutError, WorkspaceReadNotFoundError
from agents.sandbox.session import SandboxSession
from agents.testing import ScriptedModel, assistant_message, function_call
from kosa8.errors import Kosa8NotFoundError

from openai_agents_kosa8 import Kosa8SandboxClient, Kosa8SandboxClientOptions, Kosa8SandboxSession

pytestmark = pytest.mark.kosa8_live

TTL_S = 900


def opts(**kw: object) -> Kosa8SandboxClientOptions:
    kw.setdefault("ttl_s", TTL_S)
    kw.setdefault("labels", {"purpose": "openai-agents-kosa8-tests"})
    return Kosa8SandboxClientOptions(**kw)  # type: ignore[arg-type]


@pytest.fixture
async def client() -> AsyncIterator[Kosa8SandboxClient]:
    async with Kosa8SandboxClient(base_url=os.getenv("KOSA8_CLOUD_URL") or None) as c:
        yield c


@pytest.fixture
async def session(client: Kosa8SandboxClient) -> AsyncIterator[SandboxSession]:
    s = await client.create(options=opts())
    async with s:
        yield s


def sid(s: SandboxSession) -> str:
    assert isinstance(s._inner, Kosa8SandboxSession)
    return s._inner.sandbox_id


async def gone(client: Kosa8SandboxClient, sandbox_id: str) -> bool:
    try:
        box = await client.cloud.sandboxes.get(sandbox_id)
    except Kosa8NotFoundError:
        return True
    return box.state in ("deleted", "deleting")


async def test_exec_basics(session: SandboxSession) -> None:
    r = await session.exec("pwd; printf '\\000\\377ok'; echo err >&2; exit 3")
    assert r.exit_code == 3
    assert r.stdout == b"/workspace\n\x00\xffok"
    assert r.stderr == b"err\n"


async def test_env_from_options_and_manifest(client: Kosa8SandboxClient) -> None:
    s = await client.create(manifest=Manifest(environment={"value": {"FROM_M": "m"}}), options=opts(env={"FROM_O": "o"}))
    async with s:
        r = await s.exec('printf "%s %s" "$FROM_M" "$FROM_O"')
        assert r.stdout == b"m o"


async def test_files_round_trip(session: SandboxSession) -> None:
    data = os.urandom(300_000)
    await session.write(Path("dir/sub/blob.bin"), io.BytesIO(data))
    assert (await session.read(Path("dir/sub/blob.bin"))).read() == data
    assert await session.read_bounded(Path("dir/sub/blob.bin"), max_bytes=10) == data[:10]
    with pytest.raises(WorkspaceReadNotFoundError):
        await session.read(Path("missing.txt"))
    await session.mkdir("m/n", parents=True)
    await session.write(Path("m/n/a.txt"), io.BytesIO(b"a"))
    await session.mv("m/n/a.txt", "m/b.txt")
    assert (await session.exec("cat m/b.txt")).stdout == b"a"
    await session.rm("m", recursive=True)
    assert not (await session.exec("test -e m")).ok()


async def test_large_file_over_8_mib(session: SandboxSession) -> None:
    data = os.urandom(9 * 1024 * 1024)
    await session.write(Path("big.bin"), io.BytesIO(data))
    assert (await session.exec("wc -c < big.bin")).stdout.strip() == str(len(data)).encode()
    assert (await session.read(Path("big.bin"))).read() == data


async def test_large_output(session: SandboxSession) -> None:
    size = 3 * 1024 * 1024 + 5
    r = await session.exec(f"head -c {size} /dev/zero | tr '\\0' 'z'")
    assert r.stdout == b"z" * size


async def test_timeout_kills_the_command(session: SandboxSession) -> None:
    started = time.monotonic()
    with pytest.raises(ExecTimeoutError):
        await session.exec("sleep 30; touch late", timeout=2)
    assert time.monotonic() - started < 25
    assert not (await session.exec("sleep 1; test -e late")).ok()


async def test_command_longer_than_one_buffered_exec(session: SandboxSession) -> None:
    r = await session.exec("sleep 95; echo survived", timeout=200)
    assert r.stdout == b"survived\n"


async def test_persist_and_hydrate_into_another_sandbox(client: Kosa8SandboxClient, session: SandboxSession) -> None:
    await session.write(Path("src/app.py"), io.BytesIO(b"print(1)\n"))
    await session.exec("mkdir -p keep && echo x > keep/x && ln -sf src/app.py link.py")
    archive = (await session.persist_workspace()).read()
    other = await client.create(options=opts())
    async with other:
        assert sid(other) != sid(session)
        assert not (await other.exec("test -e src/app.py")).ok()  # isolated from the first sandbox
        await other.hydrate_workspace(io.BytesIO(archive))
        assert (await other.exec("cat src/app.py keep/x; readlink link.py")).stdout == b"print(1)\nx\nsrc/app.py\n"
        assert not (await other.exec("ls -A .kosa8-openai-agents 2>/dev/null | grep -q .")).ok()


def _fetch(url: str) -> str:
    return (
        f"if command -v curl >/dev/null; then curl -sS -m 10 -o /dev/null {url}; "
        f"elif command -v wget >/dev/null; then wget -q -T 10 -O /dev/null {url}; "
        "else exit 99; fi"
    )


async def test_egress_internet_and_allow_list(client: Kosa8SandboxClient) -> None:
    open_box = await client.create(options=opts(internet=True))
    async with open_box:
        control = await open_box.exec(_fetch("https://example.com"), timeout=30)
    if control.exit_code == 99:
        pytest.skip("the template has neither curl nor wget")
    assert control.exit_code == 0, control.stderr
    closed = await client.create(options=opts(internet=False))
    async with closed:
        assert (await closed.exec(_fetch("https://example.com"), timeout=30)).exit_code != 0
    allowed = await client.create(options=opts(internet=False, egress_allow=("example.com",)))
    async with allowed:
        assert (await allowed.exec(_fetch("https://example.com"), timeout=30)).exit_code == 0
        assert (await allowed.exec(_fetch("https://www.wikipedia.org"), timeout=30)).exit_code != 0


async def test_runner_with_scripted_model_deletes_its_sandbox(client: Kosa8SandboxClient) -> None:
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "uname -s; echo live-kosa8"}, call_id="c1")],
            [assistant_message("done")],
        ]
    )
    agent = SandboxAgent(name="live", model=model, capabilities=[Shell()])
    created: list[str] = []
    original = client.create

    async def tracking_create(**kw: object) -> SandboxSession:
        s = await original(**kw)  # type: ignore[arg-type]
        created.append(sid(s))
        return s

    client.create = tracking_create  # type: ignore[method-assign]
    result = await Runner.run(
        agent,
        "go",
        run_config=RunConfig(tracing_disabled=True, sandbox=SandboxRunConfig(client=client, options=opts())),
    )
    model.assert_complete()
    outputs = [str(i.output) for i in result.new_items if i.type == "tool_call_output_item"]
    assert any("live-kosa8" in o and "Linux" in o for o in outputs), outputs
    assert len(created) == 1
    assert await gone(client, created[0])


async def test_snapshot_persistence(client: Kosa8SandboxClient) -> None:
    s = await client.create(options=opts(workspace_persistence="snapshot"))
    async with s:
        await s.write(Path("state.txt"), io.BytesIO(b"snap"))
        first = sid(s)
        ref = (await s.persist_workspace()).read()
        await s.hydrate_workspace(io.BytesIO(ref))
        assert sid(s) != first
        assert (await s.exec("cat state.txt")).stdout == b"snap"
    assert await gone(client, first)


async def test_exposed_port_resolves_to_a_preview(client: Kosa8SandboxClient) -> None:
    s = await client.create(options=opts(exposed_ports=(8080,)))
    async with s:
        endpoint = await s.resolve_exposed_port(8080)
        assert endpoint.tls is True and endpoint.host
        assert (await s.resolve_exposed_port(8080)).host == endpoint.host
