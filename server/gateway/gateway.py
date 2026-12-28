"""The door in front of the GPU. The skill talks to it exactly as it would to the GPU server.

    GET  /v1/me            who the code belongs to and the credits left; does not wake the GPU
    GET  /v1/models        wakes the GPU
    POST /v1/completions   draws from the base model; the header X-Ghostdraft-Run names the piece
    /owner/...             people, credits and use, with the owner's code only

Only the settings listed in LIMITS reach the GPU, and what people write is neither stored nor logged.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Awaitable, Callable

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .access import OWNER, make_code, read_code, slug
from .ledger import CALLS_PER_CREDIT, Ledger

LIMITS = {"n": (int, 1, 8), "max_tokens": (int, 1, 700), "temperature": (float, 0.1, 2.0), "top_p": (float, 0.0, 1.0),
          "min_p": (float, 0.0, 1.0), "repetition_penalty": (float, 1.0, 2.0), "frequency_penalty": (float, 0.0, 2.0)}
MAX_PROMPT = 60_000  # characters; the model's own limit is 8,192 tokens
UNREADABLE = "The base model's answer could not be read. Try again in a few minutes."


class Refused(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status, self.message = status, message


async def _nothing() -> None:
    pass


def clean(body: object) -> dict:
    """The request for the GPU, rebuilt from the settings a person may choose."""
    if not isinstance(body, dict) or not isinstance(body.get("prompt"), str) or not body["prompt"]:
        raise Refused(400, "`prompt` must be a non-empty text.")
    if len(body["prompt"]) > MAX_PROMPT:
        raise Refused(400, "The prompt is too long.")
    out = {"model": "base", "prompt": body["prompt"], "n": 1, "max_tokens": 200}
    for key, (kind, low, high) in LIMITS.items():
        if (v := body.get(key)) is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (kind is int and v != int(v)) or not low <= v <= high:
            raise Refused(400, f"`{key}` must be between {low} and {high}.")
        out[key] = kind(v)
    return out


class Gateway:
    def __init__(self, ledger: Ledger, secret: str, gpu: httpx.AsyncClient,
                 save: Callable[[], Awaitable[None]] = _nothing) -> None:
        self.ledger, self.secret, self.gpu, self.save = ledger, secret, gpu, save

    def who(self, request: Request, owner: bool = False) -> str:
        name = read_code(self.secret, request.headers.get("authorization", "").removeprefix("Bearer "))
        if name is None:
            raise Refused(401, "This access code is not valid.")
        if name == OWNER:
            return name
        person = self.ledger.person(name)
        if owner or person is None:
            raise Refused(401, "This access code is not valid.")
        if person["blocked"]:
            raise Refused(403, "This access code has been switched off. Ask the person who gave it to you.")
        return name

    # -- for everybody

    async def me(self, request: Request) -> dict:
        name = self.who(request)
        return {"name": name, "credits": None if name == OWNER else self.ledger.person(name)["credits"],
                "calls_per_credit": CALLS_PER_CREDIT}

    async def models(self, request: Request) -> dict:
        if not self.ledger.may_wake(self.who(request)):
            raise Refused(402, "No credits left. Ask the person who gave you your code for more.")
        return await self.ask_gpu("GET", "/v1/models")

    async def completions(self, request: Request) -> dict:
        name = self.who(request)
        run = request.headers.get("x-ghostdraft-run")
        if run is not None and not re.fullmatch(r"[0-9a-f]{32}", run):
            raise Refused(400, "X-Ghostdraft-Run is not a run id.")
        try:
            body = clean(await request.json())
        except ValueError:
            raise Refused(400, "The request is not valid JSON.") from None
        piece = self.ledger.begin(name, run)
        if piece is None:
            raise Refused(402, "No credits left. Ask the person who gave you your code for more.")
        t = time.monotonic()
        try:
            answer = await self.ask_gpu("POST", "/v1/completions", json=body)
            try:
                texts = [{"text": c["text"], "finish_reason": c.get("finish_reason")} for c in answer["choices"]]
            except (KeyError, TypeError):
                raise Refused(502, UNREADABLE) from None
        except BaseException:  # also a cancelled request; a computer that merely hangs up does not cancel it
            self.ledger.failed(name, piece)
            await self.keep()
            raise
        self.ledger.worked(name, piece, time.monotonic() - t)
        await self.keep()
        # the settings too, so that the skill can tell a gateway that passed a penalty on from one that dropped it
        return {"choices": texts, "settings": {k: body[k] for k in LIMITS if k in body}}

    async def keep(self) -> None:
        """Save the ledger after a draw. A failure must not replace the draw's own answer: the change stays in the
        file, and the next save takes it along."""
        try:
            await self.save()
        except Exception as e:  # noqa: BLE001
            print(f"Ledger not saved: {type(e).__name__}", flush=True)

    async def ask_gpu(self, method: str, path: str, **kw) -> dict:
        try:
            r = await self.gpu.request(method, path, **kw)
        except httpx.HTTPError as e:
            print(f"GPU server: {type(e).__name__}", flush=True)
            raise Refused(502, "The base model could not be reached. Try again in a few minutes.") from None
        if r.status_code >= 400:
            print(f"GPU server: HTTP {r.status_code}", flush=True)
            if r.status_code == 400:  # most likely a prompt over the model's limit
                raise Refused(400, "The base model refused the request. The prompt may be too long.")
            raise Refused(502, "The base model answered with an error. Try again in a few minutes.")
        try:
            return r.json()
        except ValueError:
            print("GPU server: not JSON", flush=True)
            raise Refused(502, UNREADABLE) from None

    # -- for the owner

    async def owner_get(self, request: Request) -> object:
        self.who(request, owner=True)
        if request.path_params["what"] == "people":
            return self.ledger.overview()
        if request.path_params["what"] == "activity":
            return self.ledger.activity(float(request.query_params.get("days", 7)))
        raise Refused(404, "Unknown.")

    async def owner_post(self, request: Request) -> dict:
        self.who(request, owner=True)
        a, what = await request.json(), request.path_params["what"]
        name = slug(a["name"])
        if what == "add":
            if name == OWNER:
                raise Refused(400, "That name is reserved.")
            try:
                self.ledger.add(name, max(int(a["credits"]), 0), a.get("note") or "")
            except sqlite3.IntegrityError:
                raise Refused(409, f"{name} exists already.") from None
        elif self.ledger.person(name) is None:
            raise Refused(404, f"There is nobody called {name}.")
        elif what == "credits":
            self.ledger.change(name, int(a["amount"]), a.get("note") or "")
        elif what == "block":
            self.ledger.block(name, bool(a["blocked"]))
        elif what == "remove":
            if not self.ledger.remove(name):
                raise Refused(409, f"{name} has written pieces, so their record is kept. Use `block` instead.")
            await self.save()
            return {"name": name}
        elif what != "code":
            raise Refused(404, "Unknown.")
        await self.save()
        return {**dict(self.ledger.person(name)), "code": make_code(self.secret, name)}


def make_app(gateway: Gateway) -> Starlette:
    def answer(handler):
        async def endpoint(request: Request) -> JSONResponse:
            try:
                return JSONResponse(await handler(request))
            except Refused as e:
                return JSONResponse({"error": e.message}, status_code=e.status)
            except (KeyError, TypeError, ValueError) as e:
                return JSONResponse({"error": f"Bad request: {type(e).__name__}"}, status_code=400)
        return endpoint

    return Starlette(routes=[
        Route("/v1/me", answer(gateway.me)),
        Route("/v1/models", answer(gateway.models)),
        Route("/v1/completions", answer(gateway.completions), methods=["POST"]),
        Route("/owner/{what}", answer(gateway.owner_get), methods=["GET"]),
        Route("/owner/{what}", answer(gateway.owner_post), methods=["POST"]),
    ])
