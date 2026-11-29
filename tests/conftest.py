"""Shared fixtures: the fake kosa8 API, a client on it, and the gate for the live tier."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from openai_agents_kosa8 import Kosa8SandboxClient

from .fake_kosa8 import FakeKosa8


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Run the live tier only with a non-empty `KOSA8_API_KEY`."""
    if item.get_closest_marker("kosa8_live") is None:
        return
    if os.getenv("KOSA8_API_KEY"):  # pragma: no cover - live job
        return
    pytest.skip("requires a non-empty KOSA8_API_KEY")


# util-linux `setsid`, for hosts without one (macOS): a new session, forking first if already a group leader.
_SETSID = """#!{python}
import os, sys
try:
    os.setsid()
except OSError:
    if os.fork():
        os._exit(0)
    os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
"""


@pytest.fixture(scope="session")
def setsid_dir(tmp_path_factory: pytest.TempPathFactory) -> str | None:
    if shutil.which("setsid"):
        return None
    bin_dir = tmp_path_factory.mktemp("bin")
    shim = bin_dir / "setsid"
    shim.write_text(_SETSID.format(python=sys.executable))
    shim.chmod(0o755)
    return str(bin_dir)


@pytest.fixture
async def fake(setsid_dir: str | None) -> AsyncIterator[FakeKosa8]:
    fake = FakeKosa8(path_prefix=setsid_dir)
    yield fake
    await fake.reap()


@pytest.fixture
async def client(fake: FakeKosa8) -> AsyncIterator[Kosa8SandboxClient]:
    cloud = fake.cloud()
    yield Kosa8SandboxClient(cloud=cloud)
    await cloud.aclose()


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A workspace root on this machine (resolved, so the remote path check agrees with it)."""
    path = (tmp_path / "workspace").resolve()
    return path


@pytest.fixture
def run_dir(tmp_path: Path) -> str:
    path = (tmp_path / "run").resolve()
    path.mkdir()
    return str(path)
