"""Options and session state: validation, typed parsing and round trips (also in a fresh interpreter)."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import uuid

import pytest
from agents.sandbox import Manifest
from agents.sandbox.session import BaseSandboxClientOptions, SandboxSessionState
from agents.sandbox.snapshot import NoopSnapshot
from pydantic import ValidationError

from openai_agents_kosa8 import Kosa8SandboxClient, Kosa8SandboxClientOptions, Kosa8SandboxSessionState


def test_default_options_are_valid() -> None:
    options = Kosa8SandboxClientOptions()
    assert options.type == "kosa8"
    assert options.on_exit == "delete"
    assert options.workspace_persistence == "tar"
    assert Kosa8SandboxClient.supports_default_options is True


def test_options_parse_by_type_and_round_trip() -> None:
    options = Kosa8SandboxClientOptions(
        template="universal",
        size="2x4",
        ttl_s=3600,
        env={"A": "1"},
        internet=False,
        egress_allow=("pypi.org",),
        egress_presets=("pypi",),
        exposed_ports=(3000,),
        on_exit="sleep",
    )
    payload = json.loads(options.model_dump_json())
    assert payload["type"] == "kosa8"
    parsed = BaseSandboxClientOptions.parse(payload)
    assert isinstance(parsed, Kosa8SandboxClientOptions)
    assert parsed == options


@pytest.mark.parametrize(
    "bad",
    [
        {"bogus": 1},
        {"ttl_s": 10},
        {"ttl_s": 91 * 24 * 3600},
        {"sleep_after_s": -1},
        {"env": {"1BAD": "x"}},
        {"env": {"K8_RUN": "x"}},
        {"exposed_ports": (0,)},
        {"exposed_ports": (70000,)},
        {"on_exit": "pause"},
        {"workspace_persistence": "zip"},
        {"run_dir": "relative"},
        {"run_dir": "/"},
    ],
)
def test_bad_options_are_refused(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Kosa8SandboxClientOptions(**bad)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        BaseSandboxClientOptions.parse({"type": "kosa8", **bad})


def test_options_are_frozen() -> None:
    options = Kosa8SandboxClientOptions()
    with pytest.raises(ValidationError):
        options.size = "4x8"  # type: ignore[misc]


def _state(**kw: object) -> Kosa8SandboxSessionState:
    return Kosa8SandboxSessionState(
        session_id=uuid.uuid4(),
        manifest=Manifest(root="/workspace"),
        snapshot=NoopSnapshot(id="s"),
        sandbox_id="sbx_abc123",
        **kw,  # type: ignore[arg-type]
    )


def test_state_round_trip_through_the_client() -> None:
    client = Kosa8SandboxClient(api_key="k8c_live_unused")
    state = _state(template="universal", egress_allow=("pypi.org",), secrets=("GITHUB_TOKEN",), on_exit="keep")
    payload = client.serialize_session_state(state)
    assert payload["type"] == "kosa8"
    restored = client.deserialize_session_state(json.loads(json.dumps(payload)))
    assert isinstance(restored, Kosa8SandboxSessionState)
    assert restored.sandbox_id == "sbx_abc123"
    assert restored.secrets == ("GITHUB_TOKEN",)
    assert restored.on_exit == "keep"
    assert isinstance(SandboxSessionState.parse(payload), Kosa8SandboxSessionState)


def test_state_holds_no_credentials_or_env_values() -> None:
    fields = set(Kosa8SandboxSessionState.model_fields)
    assert not fields & {"api_key", "env", "base_url", "token"}
    payload = Kosa8SandboxClient(api_key="k8c_live_secretvalue").serialize_session_state(_state())
    assert "k8c_live_secretvalue" not in json.dumps(payload)


@pytest.mark.parametrize("bad_id", ["", "../x", "sbx/1", "a" * 200, "sbx 1"])
def test_state_refuses_malformed_sandbox_ids(bad_id: str) -> None:
    client = Kosa8SandboxClient(api_key="k8c_live_unused")
    payload = client.serialize_session_state(_state())
    payload["sandbox_id"] = bad_id
    with pytest.raises(Exception):  # noqa: B017 - the SDK redacts the validation error
        client.deserialize_session_state(payload)


def test_state_refuses_unknown_type() -> None:
    client = Kosa8SandboxClient(api_key="k8c_live_unused")
    payload = client.serialize_session_state(_state())
    payload["type"] = "e2b"
    with pytest.raises(Exception):  # noqa: B017
        client.deserialize_session_state(payload)


def test_fresh_interpreter_resolves_types_after_import(tmp_path: object) -> None:
    code = textwrap.dedent(
        """
        import json, uuid
        import openai_agents_kosa8
        from agents.sandbox.session import BaseSandboxClientOptions, SandboxSessionState
        o = BaseSandboxClientOptions.parse({"type": "kosa8", "size": "2x4", "on_exit": "sleep"})
        assert type(o).__name__ == "Kosa8SandboxClientOptions", type(o)
        try:
            BaseSandboxClientOptions.parse({"type": "kosa8", "nope": 1})
        except Exception:
            pass
        else:
            raise SystemExit("unknown field accepted")
        s = SandboxSessionState.parse({
            "type": "kosa8", "session_id": str(uuid.uuid4()), "sandbox_id": "sbx_1",
            "manifest": {"root": "/workspace"}, "snapshot": {"type": "noop", "id": "x"},
        })
        assert type(s).__name__ == "Kosa8SandboxSessionState", type(s)
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd="/", timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


def test_client_needs_no_key_until_first_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KOSA8_API_KEY", raising=False)
    client = Kosa8SandboxClient()
    assert client.backend_id == "kosa8"
    assert "Kosa8SandboxClient" in repr(client)
