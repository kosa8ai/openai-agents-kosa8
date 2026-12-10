# Changelog

## 0.1.1 - 2026-12-09

- README: Zero Trust tagline and current pricing (Starter free, no card). No code changes.

## 0.1.0

- First version: `Kosa8SandboxClient`, `Kosa8SandboxClientOptions`, `Kosa8SandboxSession` and `Kosa8SandboxSessionState` for the OpenAI Agents SDK's sandbox feature (`openai-agents` 0.26).
- Commands run detached over kosa8 buffered exec and are waited on in 50 s polls, so they can outlive one buffered request; output is byte-exact; `timeout` and cancellation kill the command's process group inside the sandbox.
- Files through the kosa8 files API (the streamed endpoint past 8 MiB), workspace persistence by tar or by kosa8 snapshot, exposed ports as kosa8 previews, resume that reconnects (waking a sleeping sandbox) or replaces a deleted one.
- PTY sessions, other users and manifest mounts are refused explicitly.
