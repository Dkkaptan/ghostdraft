"""Run the orchestrator on Codex (a ChatGPT login) instead of Claude.

The tools are the same Python objects a Claude run uses. Here they are served over a local MCP
endpoint with a random port and token, and `codex exec` is started against it. Codex gets those tools
only: its shell, file editing, web search and the user's own settings are switched off, so a paraphrase
run cannot open the source file.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import tempfile
from collections import deque
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path

from .splice import sample_path

DEFAULT_MODEL = "gpt-6-astra"
SERVER = "ghostdraft"
TOKEN_VAR = "GHOSTDRAFT_MCP_TOKEN"
TOOL_TIMEOUT = 1800  # seconds; the first sample may wait for a cold GPU
CLAUDE_NAMES = ("claude", "opus", "sonnet", "haiku", "fable")
MAC_APPS = ("/Applications/Codex.app/Contents/Resources/codex",
            "/Applications/ChatGPT.app/Contents/Resources/codex")

# Built-in tools and add-ons the writer must not have.
OFF = ("shell_tool", "unified_exec", "shell_snapshot", "multi_agent", "apps", "plugins", "hooks", "goals",
       "browser_use", "browser_use_external", "in_app_browser", "computer_use", "image_generation",
       "view_image", "sleep_tool", "skill_search", "skill_mcp_dependency_install", "code_mode_host",
       "tool_suggest", "workspace_dependencies")


def handles(model: str) -> bool:
    """True if this model runs through Codex."""
    return not model.lower().startswith(CLAUDE_NAMES)


def find_codex() -> str:
    for path in (os.environ.get("GHOSTDRAFT_CODEX_BIN"), shutil.which("codex"), *MAC_APPS):
        if path and Path(path).is_file():
            return str(path)
    raise RuntimeError("Codex command line not found. Install it (brew install --cask codex, or "
                       "npm i -g @openai/codex), then run: codex login")


@dataclass
class Result:
    """The fields of an SDK ResultMessage that a run reports."""
    session_id: str | None = None
    subtype: str = "success"
    num_turns: int = 0
    errors: list[str] | None = None
    total_cost_usd: float | None = None  # a ChatGPT plan has no per-run price


def _child_env(token: str | None = None) -> dict[str, str]:
    """The ChatGPT login only: an API key in the environment would be billed per token."""
    drop = {"OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_THREAD_ID"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    if token:
        env[TOKEN_VAR] = token
    return env


def _settings(model: str, effort: str, instructions: Path, catalog: Path | None,
              url: str | None = None) -> list[str]:
    """Options that both `codex exec` and `codex exec resume` accept."""
    config = {
        "model_instructions_file": str(instructions),
        "model_reasoning_effort": effort,
        "model_reasoning_summary": "auto",
        "sandbox_mode": "read-only",
        "approval_policy": "never",
        "web_search": "disabled",
        "project_doc_max_bytes": 0,
        "tool_output_token_limit": 50000,
        # nothing about the user's skills, apps or machine goes to the writer
        "skills.include_instructions": False,
        "include_permissions_instructions": False,
        "include_collaboration_mode_instructions": False,
        "include_apps_instructions": False,
        "include_environment_context": False,
    }
    if catalog:
        config["model_catalog_json"] = str(catalog)
    if url:
        config |= {
            f"mcp_servers.{SERVER}.url": url,
            f"mcp_servers.{SERVER}.bearer_token_env_var": TOKEN_VAR,
            f"mcp_servers.{SERVER}.default_tools_approval_mode": "approve",
            f"mcp_servers.{SERVER}.tool_timeout_sec": TOOL_TIMEOUT,
            f"mcp_servers.{SERVER}.required": True,
        }
    out = ["--json", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "-m", model]
    for key, value in config.items():
        out += ["-c", f"{key}={json.dumps(value)}"]  # a JSON string, number or bool is also valid TOML
    for feature in OFF:
        out += ["--disable", feature]
    return out


async def _catalog(model: str, folder: Path) -> Path | None:
    """Codex's own entry for this model, changed to plain tool calls with no sub-agents.

    Some models are set up to call tools from inside JavaScript, which would put every draft in a
    string literal and break exact quoting. None if Codex lists no such model: it then runs as is.
    """
    proc = await asyncio.create_subprocess_exec(
        find_codex(), "debug", "models", env=_child_env(), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    out, _ = await proc.communicate()
    try:
        entry = next(m for m in json.loads(out)["models"] if m.get("slug") == model)
    except (ValueError, KeyError, StopIteration):
        return None
    for key in ("tool_mode", "multi_agent_version", "multi_agent_reasoning_effort", "apply_patch_tool_type",
                "model_messages"):
        entry.pop(key, None)
    entry.update(shell_type="disabled", experimental_supported_tools=[], supports_search_tool=False)
    path = folder / "codex_models.json"
    path.write_text(json.dumps({"models": [entry]}), encoding="utf-8")
    return path


async def _exec(args: list[str], prompt: str, cwd: Path, env: dict, on_event) -> None:
    """One `codex exec` call, its JSON events passed to `on_event`. Raises with Codex's own message."""
    proc = await asyncio.create_subprocess_exec(
        find_codex(), *args, "-", cwd=str(cwd), env=env, limit=2**25,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    errors: list[str] = []
    tail: deque[str] = deque(maxlen=12)

    async def read_errors() -> None:
        async for line in proc.stderr:
            tail.append(line.decode(errors="replace").rstrip())

    drain = asyncio.create_task(read_errors())
    try:
        with suppress(BrokenPipeError, ConnectionResetError):  # it exited early: its own message is below
            proc.stdin.write(prompt.encode())
            await proc.stdin.drain()
            proc.stdin.close()
        async for line in proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "turn.failed":
                errors.append(str((event.get("error") or {}).get("message")))
            on_event(event)
        code = await proc.wait()
        await drain
    finally:
        if proc.returncode is None:
            proc.kill()
    if code or errors:
        why = "; ".join(errors) or "\n".join(tail) or f"exit code {code}"
        raise RuntimeError(f"Codex failed: {why}\nIf this is a login problem, run: codex login")


def _schema(input_schema: dict) -> dict:
    """The SDK also accepts a short {name: type} form; MCP wants JSON Schema."""
    if input_schema.get("type") == "object":
        return input_schema
    return {"type": "object", "properties": {k: {"type": "string"} for k in input_schema},
            "required": list(input_schema)}


def read_tool(samples: Path):
    """`read`: the saved samples and documents, by id, and nothing else."""
    async def handler(a: dict) -> dict:
        parts = []
        for gid in a.get("gens") or []:
            path = sample_path(samples, int(gid))
            body = path.read_text(encoding="utf-8") if path.is_file() else "(no such sample)"
            parts.append(f"=== gen={int(gid)} ===\n{body}")
        return {"content": [{"type": "text", "text": "\n\n".join(parts) or "Pass `gens`: a list of ids."}]}

    schema = {"type": "object", "required": ["gens"], "properties": {
        "gens": {"type": "array", "items": {"type": "integer"}, "description": "Ids, the N of gen_N."}}}
    return _Tool("read", "Show saved samples or supplied documents, by id.", schema, handler)


@dataclass
class _Tool:
    name: str
    description: str
    input_schema: dict
    handler: object


@asynccontextmanager
async def serve(tools: list, on_call):
    """Serve SDK-style tools over MCP on localhost. Yields (url, token)."""
    import uvicorn
    from mcp import types
    from mcp.server.lowlevel import Server

    by_name = {t.name: t for t in tools}
    token = secrets.token_urlsafe(32)
    one_at_a_time = asyncio.Lock()  # the run's counters are not built for overlapping calls

    async def list_tools(_ctx, _params):
        return types.ListToolsResult(tools=[
            types.Tool(name=t.name, description=t.description, input_schema=_schema(t.input_schema))
            for t in tools])

    async def call_tool(_ctx, params):
        t, args = by_name.get(params.name), params.arguments or {}
        async with one_at_a_time:
            try:
                if t is None:
                    raise ValueError(f"no tool named {params.name}")
                out = await t.handler(args)
            except Exception as e:  # noqa: BLE001 - the model is told and can retry
                out = {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "is_error": True}
        text = "\n".join(c["text"] for c in out["content"])
        failed = bool(out.get("is_error"))
        on_call(params.name, args, text, failed)
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=failed)

    app = Server(SERVER, on_list_tools=list_tools, on_call_tool=call_tool).streamable_http_app(
        stateless_http=True, json_response=True)

    async def guarded(scope, receive, send):
        if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != f"Bearer {token}".encode():
            await send({"type": "http.response.start", "status": 401, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    server = uvicorn.Server(uvicorn.Config(guarded, host="127.0.0.1", port=0, log_level="critical",
                                           timeout_graceful_shutdown=1,  # a draw in progress may take minutes
                                           lifespan="on"))
    server.capture_signals = nullcontext  # or it swallows the signal that should stop the run
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                task.result()
                raise RuntimeError("the local tool server did not start")
            await asyncio.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/mcp", token
    finally:
        server.should_exit = True
        await task


async def run(*, prompt: str, instructions: Path, tools: list, model: str, effort: str, cwd: Path,
              events, log, verbose: bool = False, resume: str | None = None) -> Result:
    """One orchestrator session, or one more message to it (`resume`)."""
    result = Result(session_id=resume)

    def on_call(name: str, args: dict, text: str, failed: bool) -> None:
        result.num_turns += 1
        cid = f"call_{secrets.token_hex(6)}"
        events.add("tool_use", msg=None, usage=None, id=cid, name=f"mcp__{SERVER}__{name}", input=args)
        events.add("tool_result", id=cid, content=text, is_error=failed)
        if name == "submit":
            log("  submit", dim=True)

    def on_event(event: dict) -> None:
        kind, item = event.get("type"), event.get("item") or {}
        if kind == "thread.started":
            result.session_id = event.get("thread_id")
        elif kind == "item.completed" and item.get("type") in ("reasoning", "agent_message"):
            text = item.get("text") or ""
            events.add("thinking" if item["type"] == "reasoning" else "text", msg=item.get("id"), usage=None,
                       text=text)
            if verbose and item["type"] == "agent_message":
                log(text, dim=True)

    catalog = await _catalog(model, instructions.parent)
    async with serve(tools, on_call) as (url, token):
        head = ["exec", "resume", resume] if resume else ["exec"]
        args = head + _settings(model, effort, instructions, catalog, url)
        await _exec(args, prompt, cwd, _child_env(token), on_event)
    result.num_turns += 1
    events.add("result", subtype=result.subtype, turns=result.num_turns, cost_usd=None,
               session_id=result.session_id, errors=None, terminal_reason=None)
    return result


async def ask(model: str, system: str, prompt: str) -> str:
    """One single-turn call with no tools. Returns the reply text."""
    reply: list[str] = []

    def on_event(event: dict) -> None:
        item = event.get("item") or {}
        if event.get("type") == "item.completed" and item.get("type") == "agent_message":
            reply.append(item.get("text") or "")

    with tempfile.TemporaryDirectory() as tmp:  # an empty folder, so nothing is there to read
        instructions = Path(tmp) / "instructions.md"
        instructions.write_text(system, encoding="utf-8")
        catalog = await _catalog(model, Path(tmp))
        args = ["exec", "--ephemeral", *_settings(model, "medium", instructions, catalog)]
        await _exec(args, prompt, Path(tmp), _child_env(), on_event)
    return reply[-1] if reply else ""
