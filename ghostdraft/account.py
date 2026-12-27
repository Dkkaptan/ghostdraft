"""Personal access codes, for people who use somebody else's GPU server through its gateway (server/gateway).

A code starts with "gd_". With any other key the endpoint is the user's own, and nothing here applies.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

import httpx


class AccountError(Exception):
    """The reason, in words for the user."""


def is_code(key: str) -> bool:
    return key.startswith("gd_")


def fetch(address: str, code: str) -> dict:
    """{"name", "credits"}; credits is None for the owner. Does not wake the GPU."""
    try:
        r = httpx.get(f"{address.rstrip('/')}/v1/me", headers={"Authorization": f"Bearer {code}"}, timeout=90,
                      follow_redirects=True)
        body = r.json()
    except (httpx.HTTPError, ValueError) as e:
        raise AccountError(f"Ghostdraft's server could not be reached ({type(e).__name__}). Check the internet "
                           "connection, and whether a sandbox is blocking the network.") from None
    if r.status_code != 200 or not isinstance(body, dict) or "credits" not in body:
        raise AccountError((isinstance(body, dict) and body.get("error"))
                           or f"Ghostdraft's server answered HTTP {r.status_code}.")
    return body


def current() -> dict | None:
    """The account behind the saved code, or None if the endpoint is the user's own."""
    key = os.environ.get("GHOSTDRAFT_API_KEY", "")
    if not is_code(key):
        return None
    try:
        return fetch(os.environ.get("GHOSTDRAFT_BASE_URL", ""), key)
    except AccountError as e:
        sys.exit(str(e))


def require_credit() -> None:
    """Stop before anything is spent if the code is refused or empty."""
    me = current()
    if me and me["credits"] == 0:
        sys.exit("No credits left. Ask the person who gave you your code for more.")


def balance(me: dict) -> str:
    return "credits: unlimited (the owner's code)" if me["credits"] is None else f"credits left: {me['credits']}"


def credits_cmd(_args: argparse.Namespace) -> None:
    me = current()
    print(balance(me) if me else "This computer uses its own GPU server, so there are no credits to count.")


def connect(args: argparse.Namespace) -> None:
    from .common import ENV_FILE
    address, code = args.address.strip().rstrip("/"), args.code.strip()
    if not re.fullmatch(r"https://[\w.-]+(:\d+)?|http://127\.0\.0\.1:\d+", address):
        sys.exit(f"{address!r} is not a server address. It should look like https://name.modal.run")
    if not re.fullmatch(r"gd_[a-z0-9-]+_[0-9a-f]{32}", code):
        sys.exit("That is not a complete access code. It starts with gd_ and has no spaces.")
    try:
        me = fetch(address, code)
    except AccountError as e:
        sys.exit(str(e))
    env = Path(ENV_FILE)
    env.parent.mkdir(parents=True, exist_ok=True)
    if env.exists():
        shutil.copy2(env, env.with_name(f".env.before-{time.strftime('%Y%m%d-%H%M%S')}"))
    env.touch(mode=0o600)
    env.chmod(0o600)
    env.write_text(f"GHOSTDRAFT_BASE_URL={address}\nGHOSTDRAFT_API_KEY={code}\n", encoding="utf-8")
    print(f"Connected as {me['name']}, {balance(me)}.")


def add_parser(sub) -> None:
    p = sub.add_parser("connect", help="use a personal access code (address and code come from whoever runs the server)")
    p.add_argument("address")
    p.add_argument("code")
    p.set_defaults(fn=connect)
    sub.add_parser("credits", help="credits left on your access code").set_defaults(fn=credits_cmd)
