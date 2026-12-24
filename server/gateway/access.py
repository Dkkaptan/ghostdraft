"""Access codes: one per person.

A code is the person's name plus a signature made with a secret only the owner has, so codes are never
stored. The ledger says whether that person exists and is not blocked. To replace a leaked code, block the
name and add the person under a new one ("ayse-2").
"""

from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata

OWNER = "owner"  # the name in the owner's own code


def slug(name: str) -> str:
    """'Ayşe Yılmaz' -> 'ayse-yilmaz'"""
    s = unicodedata.normalize("NFKD", name.replace("ı", "i")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    if not s:
        raise ValueError(f"no usable letters in the name {name!r}")
    return s[:40].strip("-")


def _sign(secret: str, who: str) -> str:
    return hmac.new(secret.encode(), f"code\n{who}".encode(), hashlib.sha256).hexdigest()[:32]


def make_code(secret: str, name: str) -> str:
    who = slug(name)
    return f"gd_{who}_{_sign(secret, who)}"


def read_code(secret: str, code: str) -> str | None:
    """The person a code belongs to, or None if it is invented or damaged."""
    m = re.fullmatch(r"gd_([a-z0-9-]{1,40})_([0-9a-f]{32})", code.strip())
    return m[1] if m and hmac.compare_digest(m[2], _sign(secret, m[1])) else None
