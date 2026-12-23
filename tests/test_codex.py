"""ghostdraft on Codex: backend choice, what Codex is allowed, and the local tool server. No model calls.

    uv run python -m unittest discover tests
"""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from ghostdraft import cli, codex
from ghostdraft.splice import sample_path


class Choice(unittest.TestCase):
    def resolve(self, env: dict, model=None, backend=None) -> str:
        with mock.patch.dict(os.environ, env, clear=True):
            return cli.resolve_model(model, backend)

    def test_default_follows_the_agent_that_started_the_run(self) -> None:
        self.assertEqual(self.resolve({}), cli.DEFAULT_MODEL)
        self.assertEqual(self.resolve({"CODEX_THREAD_ID": "t"}), codex.DEFAULT_MODEL)
        self.assertEqual(self.resolve({"CODEX_THREAD_ID": "t"}, backend="claude"), cli.DEFAULT_MODEL)
        self.assertEqual(self.resolve({"GHOSTDRAFT_BACKEND": "codex"}), codex.DEFAULT_MODEL)

    def test_a_named_model_decides(self) -> None:
        self.assertEqual(self.resolve({"CODEX_THREAD_ID": "t"}, model="claude-opus-5-5"), "claude-opus-5-5")
        self.assertEqual(self.resolve({}, model="gpt-6.1-sol"), "gpt-6.1-sol")
        with self.assertRaises(SystemExit):
            self.resolve({}, model="claude-opus-5-5", backend="codex")


class Settings(unittest.TestCase):
    def test_codex_gets_no_shell_and_no_user_settings(self) -> None:
        args = codex._settings("gpt-6-astra", "high", Path("i.md"), None, "http://127.0.0.1:1/mcp")
        off = {args[i + 1] for i, a in enumerate(args) if a == "--disable"}
        self.assertLessEqual({"shell_tool", "unified_exec", "multi_agent", "plugins"}, off)
        for wanted in ("--ignore-user-config", 'sandbox_mode="read-only"', 'web_search="disabled"',
                       "skills.include_instructions=false"):
            self.assertIn(wanted, args)

    def test_api_keys_are_not_passed_on(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k", "CODEX_API_KEY": "k"}):
            env = codex._child_env("tok")
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("CODEX_API_KEY", env)
        self.assertEqual(env[codex.TOKEN_VAR], "tok")


class ToolServer(unittest.TestCase):
    def test_serves_the_tools_to_holders_of_the_token_only(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        samples = Path(tmp.name)
        sample_path(samples, 2).write_text("A quiet harbour.", encoding="utf-8")
        seen = []

        def rpc(method: str, params: dict) -> dict:
            return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}

        async def go():
            tools = [codex.read_tool(samples, sample_path)]
            async with codex.serve(tools, lambda *a: seen.append(a)) as (url, token):
                head = {"Accept": "application/json, text/event-stream", "Authorization": f"Bearer {token}"}
                async with httpx.AsyncClient(trust_env=False) as http:
                    refused = await http.post(url, json=rpc("tools/list", {}), headers={"Accept": head["Accept"]})
                    listed = await http.post(url, json=rpc("tools/list", {}), headers=head)
                    called = await http.post(url, json=rpc("tools/call", {"name": "read", "arguments": {"gens": [2]}}),
                                             headers=head)
            return refused, listed, called

        refused, listed, called = asyncio.run(go())
        self.assertEqual(refused.status_code, 401)
        self.assertIn('"read"', json.dumps(listed.json()))
        self.assertIn("A quiet harbour.", called.json()["result"]["content"][0]["text"])
        self.assertEqual(seen[0][0], "read")


if __name__ == "__main__":
    unittest.main()
