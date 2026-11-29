"""The public `Runner` path with `ScriptedModel`: client-owned sessions, app-owned sessions,
persisted resume, and cleanup after tool errors, model errors, cancellation and partial start."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from agents import RunConfig, Runner
from agents.sandbox import LocalSnapshotSpec, Manifest, SandboxAgent, SandboxRunConfig
from agents.sandbox.capabilities import Shell
from agents.sandbox.capabilities.shell import ShellToolSet
from agents.testing import ScriptedModel, assistant_message, function_call

from openai_agents_kosa8 import Kosa8SandboxClient, Kosa8SandboxClientOptions, Kosa8SandboxSession

from .fake_kosa8 import FakeKosa8


def _outputs(result: Any) -> list[str]:
    return [str(item.output) for item in result.new_items if item.type == "tool_call_output_item"]


def _run_config(client: Kosa8SandboxClient, root: Path, run_dir: str, **kw: Any) -> RunConfig:
    options = Kosa8SandboxClientOptions(run_dir=run_dir, **kw.pop("options", {}))
    return RunConfig(
        tracing_disabled=True,
        sandbox=SandboxRunConfig(client=client, options=options, manifest=Manifest(root=str(root)), **kw),
    )


def _states(fake: FakeKosa8) -> list[str]:
    return [box.state for box in fake.sandboxes.values()]


async def test_client_owned_session_runs_and_is_deleted(client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str) -> None:
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "printf 'kosa8 provider works\\n'"}, call_id="c1")],
            [assistant_message("done")],
        ]
    )
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell()])
    result = await Runner.run(agent, "go", run_config=_run_config(client, root, run_dir))
    model.assert_complete()
    assert any("kosa8 provider works" in out for out in _outputs(result))
    assert _states(fake) == ["deleted"]


async def test_app_owned_session_is_left_to_the_app(client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str) -> None:
    session = await client.create(manifest=Manifest(root=str(root)), options=Kosa8SandboxClientOptions(run_dir=run_dir))
    async with session:
        for n in range(2):
            model = ScriptedModel(
                [
                    [function_call("exec_command", {"cmd": f"echo run{n} >> log.txt; cat log.txt"}, call_id=f"r{n}")],
                    [assistant_message("ok")],
                ]
            )
            agent = SandboxAgent(name="t", model=model, capabilities=[Shell()])
            result = await Runner.run(agent, "go", run_config=RunConfig(tracing_disabled=True, sandbox=SandboxRunConfig(session=session)))
            assert any(f"run{n}" in out for out in _outputs(result))
            assert _states(fake) == ["running"]
        assert (root / "log.txt").read_text() == "run0\nrun1\n"
    assert _states(fake) == ["deleted"]


def _needs_approval(toolset: ShellToolSet) -> None:
    toolset.exec_command.needs_approval = True


async def test_persisted_resume_restores_the_workspace(
    client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str, tmp_path: Path
) -> None:
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "echo first > note.txt"}, call_id="c1")],
            [function_call("exec_command", {"cmd": "cat note.txt"}, call_id="c2")],
            [assistant_message("done")],
        ]
    )
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell(configure_tools=_needs_approval)])
    config = _run_config(client, root, run_dir, snapshot=LocalSnapshotSpec(base_path=snapshots))

    first = await Runner.run(agent, "go", run_config=config)
    assert len(first.interruptions) == 1
    state = first.to_state()
    state.approve(first.interruptions[0])
    # The run paused: its sandbox was persisted to the snapshot and deleted. Lose the files too.
    assert _states(fake) == ["deleted"]
    for child in root.iterdir():
        if child.is_file():
            child.unlink()

    restored_state = await type(state).from_string(agent, state.to_string())
    second = await Runner.run(agent, restored_state, run_config=config)
    assert len(second.interruptions) == 1
    third_state = second.to_state()
    third_state.approve(second.interruptions[0])
    third = await Runner.run(agent, third_state, run_config=config)
    model.assert_complete()
    assert any("first" in out for out in _outputs(third))
    assert len(fake.sandboxes) == 3  # a new sandbox per resumed run, each restored from the snapshot
    assert all(s == "deleted" for s in _states(fake))


async def test_persisted_resume_reconnects_to_a_sleeping_sandbox(
    client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str
) -> None:
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "echo kept > note.txt"}, call_id="c1")],
            [function_call("exec_command", {"cmd": "cat note.txt"}, call_id="c2")],
            [assistant_message("done")],
        ]
    )
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell(configure_tools=_needs_approval)])
    config = _run_config(client, root, run_dir, options={"on_exit": "sleep"})
    first = await Runner.run(agent, "go", run_config=config)
    state = first.to_state()
    state.approve(first.interruptions[0])
    assert _states(fake) == ["sleeping"]
    second = await Runner.run(agent, state, run_config=config)
    state = second.to_state()
    state.approve(second.interruptions[0])
    third = await Runner.run(agent, state, run_config=config)
    assert any("kept" in out for out in _outputs(third))
    assert len(fake.sandboxes) == 1
    assert fake.count("POST", "/wake") >= 1


async def test_cleanup_after_a_tool_error(client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str) -> None:
    model = ScriptedModel([[function_call("exec_command", {"cmd": "echo hi"}, call_id="x1")], [assistant_message("recovered")]])
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell()])
    config = _run_config(client, root, run_dir)

    original = Kosa8SandboxSession._exec_internal
    calls = {"n": 0}

    async def flaky(self: Kosa8SandboxSession, *command: Any, timeout: float | None = None) -> Any:
        if "echo hi" in " ".join(map(str, command)):
            calls["n"] += 1
            fake.fail("POST", "/exec", 423, "org_frozen")
        return await original(self, *command, timeout=timeout)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Kosa8SandboxSession, "_exec_internal", flaky)
        try:
            await Runner.run(agent, "go", run_config=config)
        except Exception:
            pass
    assert calls["n"] == 1
    assert _states(fake) == ["deleted"]


async def test_cleanup_after_a_model_error(client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str) -> None:
    model = ScriptedModel([[function_call("exec_command", {"cmd": "echo hi"}, call_id="x2")], RuntimeError("model down")])
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell()])
    with pytest.raises(RuntimeError, match="model down"):
        await Runner.run(agent, "go", run_config=_run_config(client, root, run_dir))
    assert _states(fake) == ["deleted"]


async def test_cleanup_after_cancel(client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str) -> None:
    marker = root / "finished"
    model = ScriptedModel([[function_call("exec_command", {"cmd": f"sleep 3; touch {marker}"}, call_id="s1")], [assistant_message("x")]])
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell()])
    task = asyncio.create_task(Runner.run(agent, "go", run_config=_run_config(client, root, run_dir)))
    for _ in range(100):
        await asyncio.sleep(0.1)
        if any("sleep 3" in " ".join(b["cmd"][-2:]) or "sleep 3" in str(b.get("env")) for b in fake.exec_bodies):
            break
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.5)
    assert _states(fake) == ["deleted"]
    await asyncio.sleep(3)
    assert not marker.exists()


async def test_cleanup_after_a_command_timeout(client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str) -> None:
    model = ScriptedModel([[function_call("exec_command", {"cmd": "sleep 30"}, call_id="x3")], [assistant_message("x")]])
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell()])

    original = Kosa8SandboxSession._exec_internal

    async def short(self: Kosa8SandboxSession, *command: Any, timeout: float | None = None) -> Any:
        if "sleep 30" in " ".join(map(str, command)):
            timeout = 1
        return await original(self, *command, timeout=timeout)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Kosa8SandboxSession, "_exec_internal", short)
        result = await Runner.run(agent, "go", run_config=_run_config(client, root, run_dir))
    assert any("timed out" in out.lower() for out in _outputs(result)), _outputs(result)
    assert _states(fake) == ["deleted"]


async def test_cleanup_after_a_partial_start(client: Kosa8SandboxClient, fake: FakeKosa8, root: Path, run_dir: str) -> None:
    model = ScriptedModel([[assistant_message("never")]])
    agent = SandboxAgent(name="t", model=model, capabilities=[Shell()])
    fake.fail("POST", "/exec", 402, "payment_required")
    with pytest.raises(Exception):  # noqa: B017 - the start error, however the runner wraps it
        await Runner.run(agent, "go", run_config=_run_config(client, root, run_dir))
    assert _states(fake) == ["deleted"]
