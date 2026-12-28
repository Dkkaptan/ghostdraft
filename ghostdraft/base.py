"""The base model behind its HTTP endpoint: a vLLM server, or a gateway in front of one."""

from __future__ import annotations

import asyncio
import os
import re
import time

import httpx

TOP_P, MIN_P = 0.95, 0.0
REPETITION, FREQUENCY = 1.0, 0.0  # penalties; these values are off
RETRY_AFTER = (2, 8)       # seconds before the second and the third try of one draw
RETRY_UNTIL = 300          # no new try once a draw has taken this long
BUSY = {502, 503, 504}     # worth another try
UNCOUNTED = {400, 402} | BUSY  # answers for which a gateway does not count the call


class BaseLMError(Exception):
    """Why there is no draw, in words that also make sense to the user."""


class PromptRefused(BaseLMError):
    """The server is there, but this prompt cannot be continued: too long, most likely."""


class BaseLM:
    def __init__(self, run: str | None = None) -> None:
        """`run` names the piece, so that a gateway counts all its draws as one."""
        self.url = os.environ.get("GHOSTDRAFT_BASE_URL", "").rstrip("/")
        self.key = os.environ.get("GHOSTDRAFT_API_KEY", "")
        if not self.url or not self.key:
            raise SystemExit("GHOSTDRAFT_BASE_URL / GHOSTDRAFT_API_KEY missing. With the address and code you were given, "
                             "run: ghostdraft connect ADDRESS CODE")
        self.http = httpx.AsyncClient(
            base_url=self.url,
            headers={"Authorization": f"Bearer {self.key}", **({"X-Ghostdraft-Run": run} if run else {})},
            timeout=httpx.Timeout(1200, connect=60),  # first call may wait for a cold GPU
            follow_redirects=True,  # Modal answers 303 while a container is still booting
        )
        self.top_p, self.min_p = TOP_P, MIN_P
        self.calls = 0     # requests that a gateway has counted, or may have
        self.limit = None  # no retry beyond this many
        self.ignored = False  # a penalty was asked for, and the server drew without it

    async def warm(self) -> float:
        t = time.time()
        r = await self.http.get("/v1/models")
        r.raise_for_status()
        return time.time() - t

    async def complete(self, prompt: str, n: int, temperature: float, max_tokens: int,
                       repetition: float = REPETITION, frequency: float = FREQUENCY) -> list[str]:
        """Draw `n` continuations. A dropped connection or a busy server is tried again without a word to the planner."""
        body = {"model": "base", "prompt": prompt, "n": n, "temperature": temperature,
                "top_p": self.top_p, "max_tokens": max_tokens}
        if self.min_p:  # a vLLM extension: other servers may not know it
            body["min_p"] = self.min_p
        penalties = {k: v for k, v, off in (("repetition_penalty", repetition, REPETITION),
                                            ("frequency_penalty", frequency, FREQUENCY)) if v != off}
        body.update(penalties)
        start = time.monotonic()
        for wait in (*RETRY_AFTER, None):
            self.calls += 1
            try:
                r = await self.http.post("/v1/completions", json=body)
            except httpx.TransportError as e:
                if isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):  # it never arrived
                    self.calls -= 1
                again, why = not isinstance(e, httpx.ReadTimeout), f"no connection to the base model ({type(e).__name__})"
            else:
                if r.status_code < 400:
                    answer = r.json()
                    self.ignored = self.ignored or _dropped(penalties, answer)
                    return [_whole_words(c) for c in answer["choices"]]
                if r.status_code in UNCOUNTED:
                    self.calls -= 1
                again, why = r.status_code in BUSY, f"base model HTTP {r.status_code}: {r.text[:400]}"
            spent = self.limit is not None and self.calls >= self.limit
            if not again or wait is None or spent or time.monotonic() - start > RETRY_UNTIL:
                raise (PromptRefused if "HTTP 400" in why[:24] else BaseLMError)(why)
            await asyncio.sleep(wait)


def _dropped(penalties: dict, answer: dict) -> bool:
    """Whether a gateway left the penalties out. One from before them drops what it doesn't know without a word; a newer one
    lists the settings it passed on. A vLLM server, known by its `object`, takes them itself."""
    if answer.get("object") == "text_completion":
        return False
    used = answer.get("settings") or {}
    return any(used.get(k) != v for k, v in penalties.items())


def _whole_words(choice: dict) -> str:
    """The text of one draw. Where the token limit cut it off, half a word may be left at the end: it goes."""
    text = choice["text"]
    if choice.get("finish_reason", "length") == "length":  # a gateway from before 1.2 doesn't say why a draw ended
        return re.sub(r"\s+\S*\w$", "", text) or text
    return text
