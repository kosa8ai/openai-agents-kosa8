"""kosa8 Cloud microVM sandboxes for the OpenAI Agents SDK.

    from agents import Runner, RunConfig
    from agents.sandbox import SandboxAgent, SandboxRunConfig
    from openai_agents_kosa8 import Kosa8SandboxClient, Kosa8SandboxClientOptions

    run_config = RunConfig(sandbox=SandboxRunConfig(client=Kosa8SandboxClient(), options=Kosa8SandboxClientOptions()))

Importing this package registers the ``"kosa8"`` options and session-state types, so
``BaseSandboxClientOptions.parse({"type": "kosa8", ...})`` and saved run states resolve to them.
"""

from ._sandbox import (
    BACKEND_ID,
    Kosa8SandboxClient,
    Kosa8SandboxClientOptions,
    Kosa8SandboxSession,
    Kosa8SandboxSessionState,
)

__version__ = "0.1.1"

__all__ = [
    "BACKEND_ID",
    "Kosa8SandboxClient",
    "Kosa8SandboxClientOptions",
    "Kosa8SandboxSession",
    "Kosa8SandboxSessionState",
    "__version__",
]
