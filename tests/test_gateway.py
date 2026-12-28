"""The gateway: codes, credits, what reaches the GPU, the owner's commands, and the skill's side of it.
No GPU, model or Modal calls: a few lines stand in for the GPU server."""

import asyncio
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
import uvicorn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from ghostdraft import account, cli  # noqa: E402
from server.gateway import manage  # noqa: E402
from server.gateway.access import OWNER, make_code, read_code, slug  # noqa: E402
from server.gateway.gateway import Gateway, make_app  # noqa: E402
from server.gateway.ledger import CALLS_PER_CREDIT, Ledger  # noqa: E402

SECRET = "s" * 40
RUN, RUN2 = "a" * 32, "b" * 32


class Gpu:
    """Stands in for the GPU server."""

    def __init__(self) -> None:
        self.seen, self.down, self.delay = [], False, 0.0

    async def __call__(self, scope, receive, send) -> None:
        body = (await receive()).get("body", b"")
        await asyncio.sleep(self.delay)
        self.seen.append((scope["path"], dict(scope["headers"])[b"authorization"], json.loads(body or b"null")))
        status = 503 if self.down else 200
        n = (json.loads(body or b"null") or {}).get("n", 0)
        out = {"choices": [{"text": f"draw {i}", "finish_reason": "stop", "secret": "internal"} for i in range(n)]}
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": json.dumps(out).encode()})


def make(gpu: Gpu, path: str = ":memory:", **credits: int) -> Gateway:
    g = Gateway(Ledger(path, free=OWNER), SECRET, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gpu), base_url="http://gpu", headers={"Authorization": "Bearer MASTER"}))
    for name, n in credits.items():
        g.ledger.add(name, n)
    return g


class Codes(unittest.TestCase):
    def test_only_real_codes_are_read(self) -> None:
        self.assertEqual([slug("Ayşe Yılmaz"), slug("IŞIK & Co.")], ["ayse-yilmaz", "isik-co"])
        code = make_code(SECRET, "Ayşe")
        self.assertEqual(read_code(SECRET, code), "ayse")
        for bad in ("", "gd_ayse_" + "0" * 32, code.replace("ayse", "mehmet"), code[:-1], make_code("other", "Ayşe")):
            self.assertIsNone(read_code(SECRET, bad))


class Door(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.gpu = Gpu()

    def client(self, gateway: Gateway, name: str | None) -> httpx.AsyncClient:
        headers = {} if name is None else {"Authorization": f"Bearer {make_code(SECRET, name)}"}
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(gateway)), base_url="http://x", headers=headers)

    async def draw(self, c: httpx.AsyncClient, run: str | None = RUN, **body) -> httpx.Response:
        return await c.post("/v1/completions", json={"prompt": "p", "n": 2, **body}, headers={"X-Ghostdraft-Run": run} if run else {})

    async def test_strangers_and_blocked_people_stay_out(self) -> None:
        g = make(self.gpu, ayse=5)
        g.ledger.block("ayse", True)
        for name, status in ((None, 401), ("nobody", 401), ("ayse", 403)):
            async with self.client(g, name) as c:
                for r in (await c.get("/v1/me"), await c.get("/v1/models"), await self.draw(c)):
                    self.assertEqual(r.status_code, status)
        self.assertEqual(self.gpu.seen, [])

    async def test_a_piece_costs_one_credit_however_many_draws(self) -> None:
        g = make(self.gpu, ayse=2)
        async with self.client(g, "ayse") as c:
            for _ in range(CALLS_PER_CREDIT):
                self.assertEqual((await self.draw(c)).json(), {
                "choices": [{"text": f"draw {i}", "finish_reason": "stop"} for i in range(2)],
                "settings": {"n": 2, "max_tokens": 200}})
            self.assertEqual((await c.get("/v1/me")).json()["credits"], 1)
            await self.draw(c)  # beyond what one credit covers
            self.assertEqual((await c.get("/v1/me")).json()["credits"], 0)
            self.assertEqual((await self.draw(c)).status_code, 200)  # the second credit covers more of the same piece
            self.assertEqual((await self.draw(c, RUN2)).status_code, 402)

    async def test_the_last_credit_is_spent_once(self) -> None:
        self.gpu.delay = 0.05
        g = make(self.gpu, ayse=1)
        async with self.client(g, "ayse") as c:
            got = await asyncio.gather(*(self.draw(c, f"{i:032x}") for i in range(5)))
        self.assertEqual(sorted(r.status_code for r in got), [200, 402, 402, 402, 402])

    async def test_a_gpu_failure_costs_nothing(self) -> None:
        g = make(self.gpu, ayse=1)
        async with self.client(g, "ayse") as c:
            self.gpu.down = True
            got = await asyncio.gather(*(self.draw(c) for _ in range(3)))
            self.assertEqual({r.status_code for r in got}, {502})
            self.assertEqual((await c.get("/v1/me")).json()["credits"], 1)
            self.gpu.down = False
            await self.draw(c)
            self.gpu.down = True
            await self.draw(c)  # the piece has a good draw, so its credit stays spent
            self.assertEqual((await c.get("/v1/me")).json()["credits"], 0)

    async def test_an_unreadable_answer_is_the_servers_fault_and_costs_nothing(self) -> None:
        g = make(self.gpu, ayse=1)
        for answer in ("<html>starting</html>", "{}", "[]", '{"choices": [{}]}', '{"choices": null}'):
            g.gpu = httpx.AsyncClient(base_url="http://gpu", transport=httpx.MockTransport(
                lambda _r, answer=answer: httpx.Response(200, text=answer)))
            async with self.client(g, "ayse") as c:
                self.assertEqual((await self.draw(c)).status_code, 502, answer)
            self.assertEqual(g.ledger.person("ayse")["credits"], 1, answer)

    async def test_a_ledger_that_cannot_be_saved_does_not_change_the_answer(self) -> None:
        async def save() -> None:
            raise OSError("the volume is away")
        g = make(self.gpu, ayse=1)
        g.save = save
        async with self.client(g, "ayse") as c:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual((await self.draw(c)).json()["choices"][0]["text"], "draw 0")
                self.assertEqual(g.ledger.person("ayse")["credits"], 0)  # delivered, so charged
                self.gpu.down = True
                self.assertEqual((await self.draw(c, RUN2)).status_code, 402)
                g.ledger.change("ayse", 1, "more")
                self.assertEqual((await self.draw(c, RUN2)).status_code, 502)
        self.assertEqual(g.ledger.person("ayse")["credits"], 1)  # the failed draw was given back

    async def test_draws_without_a_piece_count_as_one_for_a_while(self) -> None:
        g = make(self.gpu, ayse=3)
        async with self.client(g, "ayse") as c:
            for _ in range(3):
                await self.draw(c, None)
            self.assertEqual(g.ledger.person("ayse")["credits"], 2)
            g.ledger.db.execute("UPDATE pieces SET last = last - 7200")
            await self.draw(c, None)
            self.assertEqual(g.ledger.person("ayse")["credits"], 1)

    async def test_people_do_not_share_pieces(self) -> None:
        g = make(self.gpu, ayse=1, mehmet=1)
        async with self.client(g, "ayse") as a, self.client(g, "mehmet") as m:
            await self.draw(a)
            await self.draw(m)  # the same run id
        self.assertEqual([g.ledger.person(n)["credits"] for n in ("ayse", "mehmet")], [0, 0])

    async def test_only_known_settings_and_the_master_key_reach_the_gpu(self) -> None:
        g = make(self.gpu, ayse=1)
        async with self.client(g, "ayse") as c:
            await self.draw(c, temperature=1.2, model="other", stream=True, best_of=50, min_p=None)
            self.assertEqual(self.gpu.seen, [("/v1/completions", b"Bearer MASTER", {
                "model": "base", "prompt": "p", "n": 2, "max_tokens": 200, "temperature": 1.2})])
            for bad in ({"n": 50}, {"max_tokens": 9999}, {"temperature": "hot"}, {"n": True}, {"prompt": ""}, {"prompt": "x" * 60001}):
                self.assertEqual((await self.draw(c, RUN2, **bad)).status_code, 400, bad)
            self.assertEqual((await self.draw(c, "not-an-id")).status_code, 400)
        self.assertEqual(len(self.gpu.seen), 1)

    async def test_penalties_reach_the_gpu_and_the_answer_says_so(self) -> None:
        g = make(self.gpu, ayse=1)
        async with self.client(g, "ayse") as c:
            r = await self.draw(c, repetition_penalty=1.05, frequency_penalty=0.2)
            sent = self.gpu.seen[0][2]
            self.assertEqual((sent["repetition_penalty"], sent["frequency_penalty"]), (1.05, 0.2))
            self.assertEqual(r.json()["settings"]["repetition_penalty"], 1.05)
            for bad in ({"repetition_penalty": 0.5}, {"frequency_penalty": -1}):
                self.assertEqual((await self.draw(c, RUN2, **bad)).status_code, 400, bad)

    async def test_waking_the_gpu_needs_a_credit_or_a_piece_in_progress(self) -> None:
        g = make(self.gpu, ayse=1, ali=0)
        async with self.client(g, "ayse") as c, self.client(g, "ali") as empty:
            await self.draw(c)
            self.assertEqual((await c.get("/v1/models")).status_code, 200)
            self.assertEqual((await empty.get("/v1/models")).status_code, 402)

    async def test_the_owner_is_free_and_only_the_owner_manages(self) -> None:
        g = make(self.gpu, ayse=1)
        async with self.client(g, OWNER) as o, self.client(g, "ayse") as c:
            self.assertEqual((await self.draw(o)).status_code, 200)
            self.assertIsNone((await o.get("/v1/me")).json()["credits"])
            for r in (await c.post("/owner/credits", json={"name": "ayse", "amount": 99}), await c.get("/owner/people")):
                self.assertEqual(r.status_code, 401)
            for body in ({}, {"name": "ayse"}, {"name": "!!!", "credits": 1}, {"name": "x", "credits": "many"}, []):
                self.assertEqual((await o.post("/owner/add", json=body)).status_code, 400, body)
            self.assertEqual((await o.post("/owner/add", json={"name": "Owner", "credits": 1})).status_code, 400)
        self.assertEqual(g.ledger.person("ayse")["credits"], 1)


@contextlib.contextmanager
def online(gateway: Gateway):
    """The gateway on a real port, in a thread, so that ordinary programs can talk to it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(make_app(gateway), host="127.0.0.1", port=port, log_level="critical"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join()


class HangUp(unittest.TestCase):
    def test_a_computer_that_hangs_up_is_still_charged(self) -> None:
        gpu = Gpu()
        gpu.delay = 0.5
        g = make(gpu, ayse=1)
        with online(g) as url:
            headers = {"Authorization": f"Bearer {make_code(SECRET, 'ayse')}", "X-Ghostdraft-Run": RUN}
            with self.assertRaises(httpx.ReadTimeout):
                httpx.post(f"{url}/v1/completions", json={"prompt": "p"}, headers=headers, timeout=0.1)
            time.sleep(0.8)
        self.assertEqual((len(gpu.seen), g.ledger.person("ayse")["credits"]), (1, 0))


class Commands(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.gateway = make(Gpu(), str(self.dir / "ledger.db"))
        server = online(self.gateway)
        self.url = server.__enter__()
        self.addCleanup(server.__exit__, None, None, None)

    def owner(self, *argv: str) -> str:
        out = io.StringIO()
        with mock.patch.object(manage, "SETTINGS", self.dir / "gateway.env"), mock.patch.object(manage, "HOME", self.dir), \
                mock.patch.object(manage, "CUSTOMERS", self.dir / "customers.md"), \
                mock.patch.object(sys, "argv", ["manage.py", *argv]), contextlib.redirect_stdout(out):
            manage.save({"CODE_SECRET": SECRET, "ADDRESS": self.url})
            manage.main()
        return out.getvalue()

    def skill(self, *argv: str) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GHOSTDRAFT_")}
        return subprocess.run([sys.executable, "-m", "ghostdraft.cli", *argv], cwd=REPO, capture_output=True, text=True,
                              env={**env, "GHOSTDRAFT_HOME": str(self.dir / "home")})

    def test_from_a_payment_to_a_draw_and_back(self) -> None:
        text = self.owner("add", "Ayşe", "2", "--note", "paid 500 cash")
        code = make_code(SECRET, "ayse")
        self.assertIn(f"sh -s -- {self.url} {code}", text)

        env = self.dir / "home" / ".env"
        env.parent.mkdir()
        env.write_text("GHOSTDRAFT_BASE_URL=https://old\n", encoding="utf-8")
        r = self.skill("connect", self.url, code)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "Connected as ayse, credits left: 2."), r.stderr)
        self.assertEqual(env.stat().st_mode & 0o777, 0o600)
        self.assertEqual(len(list(env.parent.glob(".env.before-*"))), 1)  # the old settings are kept

        r = self.skill("base", "Once", "-n", "2")
        self.assertIn("draw 1", r.stdout, r.stderr)
        self.assertIn("credits left: 1", self.skill("credits").stdout)
        self.assertIn("ayse now has 0", self.owner("credits", "Ayşe", "-5", "--note", "mistake"))
        r = self.skill("construction", "a task")
        self.assertEqual(r.returncode, 1)
        self.assertIn("No credits left", r.stderr)
        self.assertFalse((env.parent / "runs").exists())  # stopped before anything began

        self.assertIn("ayse: 0 credits left, 1 used on 1 pieces, 1 calls", self.owner("people"))
        log = self.owner("activity")
        self.assertIn("+2 (paid 500 cash)", log)
        self.assertIn("-1 (mistake)", log)
        self.owner("block", "Ayşe")
        self.assertIn("switched off", self.skill("credits").stderr)
        customers = self.dir / "customers.md"
        self.assertIn(f"| ayse | 0 | 1 | blocked | `{code}` |", customers.read_text(encoding="utf-8"))
        self.assertEqual(customers.stat().st_mode & 0o777, 0o600)
        self.owner("unblock", "Ayşe")
        self.assertIn("credits left: 0", self.skill("credits").stdout)
        self.assertEqual(Ledger(str(self.dir / "ledger.db")).person("ayse")["credits"], 0)  # on disk, so a restart keeps it

    def test_only_somebody_who_never_wrote_can_be_deleted(self) -> None:
        for name in ("Ayşe", "Ayşe K"):
            self.owner("add", name, "5")
        self.gateway.ledger.begin("ayse-k", RUN)
        with mock.patch.object(manage, "backup") as backup:
            self.assertIn("ayse is deleted", self.owner("remove", "Ayşe"))
            backup.assert_called_once()
            for name in ("Ayşe K", "nobody"):
                with self.assertRaisesRegex(SystemExit, "Refused"):
                    self.owner("remove", name)
        self.assertEqual([p["name"] for p in self.gateway.ledger.overview()], ["ayse-k"])
        self.assertEqual({c["name"] for c in self.gateway.ledger.activity(1)["changes"]}, {"ayse-k"})
        self.assertNotIn("| ayse |", (self.dir / "customers.md").read_text(encoding="utf-8"))
        self.assertIn("not valid", self.skill("connect", self.url, make_code(SECRET, "ayse")).stderr)

    def test_a_wrong_code_changes_nothing(self) -> None:
        for argv in ((self.url, "gd_x_1"), (self.url, make_code(SECRET, "nobody")), ("http://evil.example", make_code(SECRET, "a"))):
            self.assertEqual(self.skill("connect", *argv).returncode, 1)
        self.assertFalse((self.dir / "home" / ".env").exists())

    def test_the_owner_gets_plain_refusals(self) -> None:
        self.owner("add", "Ayşe", "1")
        for argv in (("add", "ayse", "5"), ("credits", "nobody", "5")):
            with self.assertRaisesRegex(SystemExit, "Refused"):
                self.owner(*argv)

    def test_deploy_keeps_the_gpu_key_when_the_owner_switches_to_a_code(self) -> None:
        with mock.patch.object(manage, "HOME", self.dir):
            env = self.dir / ".env"
            env.write_text("GHOSTDRAFT_BASE_URL=https://gpu\nGHOSTDRAFT_API_KEY=master\n", encoding="utf-8")
            first = manage.gpu_settings({})
            self.assertEqual(first, {"GPU_URL": "https://gpu", "GPU_KEY": "master"})
            env.write_text("GHOSTDRAFT_BASE_URL=https://door\nGHOSTDRAFT_API_KEY=gd_owner_1\n", encoding="utf-8")
            self.assertEqual(manage.gpu_settings(first), first)


class OwnServer(unittest.TestCase):
    def test_people_with_their_own_gpu_notice_nothing(self) -> None:
        with mock.patch.dict(os.environ, GHOSTDRAFT_BASE_URL="http://nowhere.invalid", GHOSTDRAFT_API_KEY="mine"):
            self.assertIsNone(account.require_credit())
            self.assertNotIn("x-ghostdraft-run", cli.BaseLM().http.headers)
            self.assertEqual(cli.BaseLM(RUN).http.headers["x-ghostdraft-run"], RUN)


if __name__ == "__main__":
    unittest.main()
