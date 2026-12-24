"""People, their credits and what they used, in one SQLite file."""

from __future__ import annotations

import math
import sqlite3
import time

CALLS_PER_CREDIT = 40  # the default budget of a piece (30) and its extension for a hard minimum (10)
LOOSE_MINUTES = 60     # calls that name no piece count as one piece while they are this close together

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (name TEXT PRIMARY KEY, credits INTEGER NOT NULL, blocked INTEGER NOT NULL DEFAULT 0,
                                   created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS pieces (name TEXT NOT NULL, id TEXT NOT NULL, calls INTEGER NOT NULL, credits INTEGER NOT NULL,
                                   seconds REAL NOT NULL DEFAULT 0, started REAL NOT NULL, last REAL NOT NULL,
                                   PRIMARY KEY (name, id));
CREATE TABLE IF NOT EXISTS changes (name TEXT NOT NULL, amount INTEGER NOT NULL, note TEXT NOT NULL, at REAL NOT NULL);
"""


class Ledger:
    """One credit covers a piece of up to CALLS_PER_CREDIT calls to the base model; a bigger piece takes
    another one. It is taken at the first call, and given back if no call of the piece worked."""

    def __init__(self, path: str, free: str | None = None) -> None:
        # Every statement is saved at once. The file may be opened in another thread than the one that serves
        # requests; only that one uses it afterwards.
        self.db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.free = free  # this name's pieces are recorded but cost nothing

    def _one(self, sql: str, *args) -> sqlite3.Row | None:
        return self.db.execute(sql, args).fetchone()

    def person(self, name: str) -> sqlite3.Row | None:
        return self._one("SELECT * FROM people WHERE name = ?", name)

    # -- the owner's side

    def add(self, name: str, credits: int, note: str = "") -> None:
        """sqlite3.IntegrityError if the name is taken."""
        self.db.execute("INSERT INTO people (name, credits, created) VALUES (?, ?, ?)", (name, credits, time.time()))
        self._note(name, credits, note or "first credits")

    def change(self, name: str, amount: int, note: str) -> int:
        """Add credits, or take them away down to 0. Returns the new balance."""
        before = self.person(name)["credits"]
        after = max(before + amount, 0)
        self.db.execute("UPDATE people SET credits = ? WHERE name = ?", (after, name))
        self._note(name, after - before, note)
        return after

    def block(self, name: str, blocked: bool) -> None:
        self.db.execute("UPDATE people SET blocked = ? WHERE name = ?", (int(blocked), name))

    def remove(self, name: str) -> bool:
        """Delete somebody added by mistake, with their credit notes. False if they have used the server: their
        pieces are the owner's record of what the GPU was used for, so such a person can only be blocked."""
        if self._one("SELECT 1 FROM pieces WHERE name = ?", name):
            return False
        self.db.execute("DELETE FROM changes WHERE name = ?", (name,))
        self.db.execute("DELETE FROM people WHERE name = ?", (name,))
        return True

    def overview(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("""
            SELECT p.name, p.credits, p.blocked, COUNT(w.id) AS pieces, COALESCE(SUM(w.credits), 0) AS spent,
                   COALESCE(SUM(w.calls), 0) AS calls, COALESCE(SUM(w.seconds), 0) AS seconds, MAX(w.last) AS last
            FROM people p LEFT JOIN pieces w ON w.name = p.name GROUP BY p.name ORDER BY last DESC NULLS LAST, p.name""")]

    def activity(self, days: float) -> dict:
        since = time.time() - days * 86400
        return {"pieces": [dict(r) for r in self.db.execute(
                    "SELECT * FROM pieces WHERE last > ? ORDER BY last DESC LIMIT 500", (since,))],
                "changes": [dict(r) for r in self.db.execute(
                    "SELECT * FROM changes WHERE at > ? ORDER BY at DESC LIMIT 500", (since,))]}

    def _note(self, name: str, amount: int, note: str) -> None:
        self.db.execute("INSERT INTO changes VALUES (?, ?, ?, ?)", (name, amount, note, time.time()))

    # -- the counting. No `await` inside, so two requests cannot get between these statements.

    def begin(self, name: str, piece: str | None) -> str | None:
        """Count one call before it is made. Returns the piece it belongs to, or None if a credit is needed
        and there is none left."""
        now = time.time()
        if piece is None:
            row = self._one("SELECT * FROM pieces WHERE name = ? AND id LIKE 'loose-%' AND last > ? AND calls < ? "
                            "ORDER BY last DESC", name, now - LOOSE_MINUTES * 60, CALLS_PER_CREDIT)
            piece = row["id"] if row else f"loose-{time.time_ns()}"
        else:
            row = self._one("SELECT * FROM pieces WHERE name = ? AND id = ?", name, piece)
        if row is None or row["calls"] >= row["credits"] * CALLS_PER_CREDIT:
            if name != self.free and self.db.execute("UPDATE people SET credits = credits - 1 WHERE name = ? AND credits > 0",
                                                     (name,)).rowcount == 0:
                return None
            self.db.execute("INSERT INTO pieces (name, id, calls, credits, started, last) VALUES (?, ?, 0, 1, ?, ?) "
                            "ON CONFLICT DO UPDATE SET credits = credits + 1", (name, piece, now, now))
        self.db.execute("UPDATE pieces SET calls = calls + 1, last = ? WHERE name = ? AND id = ?", (now, name, piece))
        return piece

    def worked(self, name: str, piece: str, seconds: float) -> None:
        self.db.execute("UPDATE pieces SET seconds = seconds + ? WHERE name = ? AND id = ?", (seconds, name, piece))

    def failed(self, name: str, piece: str) -> None:
        """Uncount a call that brought nothing, and give back a credit that is no longer needed."""
        self.db.execute("UPDATE pieces SET calls = calls - 1 WHERE name = ? AND id = ?", (name, piece))
        row = self._one("SELECT * FROM pieces WHERE name = ? AND id = ?", name, piece)
        spare = row["credits"] - math.ceil(row["calls"] / CALLS_PER_CREDIT)
        if spare > 0:
            self.db.execute("UPDATE pieces SET credits = credits - ? WHERE name = ? AND id = ?", (spare, name, piece))
            if name != self.free:
                self.db.execute("UPDATE people SET credits = credits + ? WHERE name = ?", (spare, name))
        if row["calls"] == 0:
            self.db.execute("DELETE FROM pieces WHERE name = ? AND id = ?", (name, piece))

    def may_wake(self, name: str) -> bool:
        """Waking the GPU costs money, so it takes a credit in hand or a piece in progress."""
        if name == self.free or self.person(name)["credits"] > 0:
            return True
        return self._one("SELECT 1 FROM pieces WHERE name = ? AND last > ?", name, time.time() - LOOSE_MINUTES * 60) is not None
