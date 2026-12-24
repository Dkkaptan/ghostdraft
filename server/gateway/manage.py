# /// script
# requires-python = ">=3.12"
# dependencies = ["modal>=1.6.4"]
# ///
"""Everything the owner does: put the gateway online, and manage people and credits.

    scripts/admin deploy                                  put it online, or update it
    scripts/admin add "Ayşe" 20 --note "paid 500 cash"    prints the message to send her
    scripts/admin credits "Ayşe" 10 --note "paid cash"    give more, or take away with a negative number
    scripts/admin people                                  credits, pieces, GPU time and last use of everybody
    scripts/admin activity --days 7                       pieces and payments of the last days
    scripts/admin block "Ayşe"  /  scripts/admin unblock "Ayşe"
    scripts/admin remove "Ayşe"                           delete somebody who never wrote anything; saves a backup first
    scripts/admin message "Ayşe"                          her setup message again
    scripts/admin backup                                  save a copy of the ledger on this computer

Settings are kept in ~/.ghostdraft/gateway.env. Keep a copy of that file: without its CODE_SECRET, everybody needs a new code.
Every command about people also rewrites customers.md in the skill's folder: everybody with their code. Git ignores it.
"""

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from server.gateway.access import OWNER, make_code  # noqa: E402

HOME = Path(os.environ.get("GHOSTDRAFT_HOME") or Path.home() / ".ghostdraft").expanduser()
SETTINGS = HOME / "gateway.env"
CUSTOMERS = HERE.parents[1] / "customers.md"  # holds codes: private, and in .gitignore
INSTALLER = "https://raw.githubusercontent.com/Dkkaptan/ghostdraft/main/install.sh"


def read(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def save(values: dict[str, str]) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    SETTINGS.touch(mode=0o600)
    SETTINGS.chmod(0o600)
    SETTINGS.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


def message(address: str, code: str) -> str:
    return f"""\
Open Claude Code or Codex on your Mac and paste this:

  Please install the Ghostdraft skill for me. The installer is {INSTALLER} (read it first if you like).
  Run it with my address and code:
  curl -fsSL {INSTALLER} | sh -s -- {address} {code}
  The server is already running, so don't set one up. Then tell me how to use it.

Afterwards restart the app, and ask for example: "Use ghostdraft to paraphrase essay.md, about 600 words."
The code is yours alone, so please don't share it. One credit is one piece."""


# ---------------------------------------------------------------- online

def modal(*args: str, quiet: bool = False) -> None:
    subprocess.run([sys.executable, "-m", "modal", *args], check=True, stdout=subprocess.DEVNULL if quiet else None)


def gpu_settings(mine: dict[str, str]) -> dict[str, str]:
    """The GPU's address and master key: from .env the first time, then from gateway.env. Afterwards .env may
    hold the owner's own code instead."""
    env = read(HOME / ".env")
    url, key = env.get("GHOSTDRAFT_BASE_URL", ""), env.get("GHOSTDRAFT_API_KEY", "")
    if url and key and not key.startswith("gd_"):
        return {"GPU_URL": url, "GPU_KEY": key}
    if mine.get("GPU_URL") and mine.get("GPU_KEY"):
        return {k: mine[k] for k in ("GPU_URL", "GPU_KEY")}
    sys.exit(f"No GPU server in {HOME / '.env'}. Run server/deploy.py first.")


def deploy(_args: argparse.Namespace) -> None:
    mine = read(SETTINGS)
    mine |= gpu_settings(mine)
    mine.setdefault("CODE_SECRET", secrets.token_hex(32))
    save(mine)
    modal("secret", "create", "ghostdraft-gateway", *(f"{k}={mine[k]}" for k in ("GPU_URL", "GPU_KEY", "CODE_SECRET")),
          "--force", quiet=True)
    modal("deploy", str(HERE / "app.py"))
    import modal as m
    mine["ADDRESS"] = m.Function.from_name("ghostdraft-gateway", "web").get_web_url().rstrip("/")
    save(mine)
    print(f"\nOnline: {mine['ADDRESS']}")


# ---------------------------------------------------------------- people

def call(what: str, body: dict | None = None, **query) -> object:
    mine = read(SETTINGS)
    if not mine.get("ADDRESS"):
        sys.exit("Not online yet: run `deploy` first.")
    url = f"{mine['ADDRESS']}/owner/{what}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {make_code(mine['CODE_SECRET'], OWNER)}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            why = json.load(e)["error"]
        except (ValueError, KeyError):
            why = f"HTTP {e.code}"
        sys.exit(f"Refused: {why}")
    except urllib.error.URLError as e:
        sys.exit(f"The gateway could not be reached: {e.reason}")


def when(at: float | None) -> str:
    return time.strftime("%d %b %H:%M", time.localtime(at)) if at else "never"


def save_customers() -> list[dict]:
    """Write everybody and their codes to this computer. The server's ledger stays the truth."""
    rows = call("people")
    mine = read(SETTINGS)
    lines = ["# Ghostdraft customers", "",
             f"Private: a code is as good as a key. Written by `scripts/admin` on {time.strftime('%d %b %Y %H:%M')}, so edits "
             "here are lost and change nothing on the server.", "",
             f"Address: {mine['ADDRESS']}", "", "| Name | Credits left | Used | Status | Code |", "|---|---|---|---|---|"]
    lines += [f"| {r['name']} | {r['credits']} | {r['spent']} | {'blocked' if r['blocked'] else 'active'} | "
              f"`{make_code(mine['CODE_SECRET'], r['name'])}` |" for r in rows]
    CUSTOMERS.touch(mode=0o600)
    CUSTOMERS.chmod(0o600)
    CUSTOMERS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def add(a: argparse.Namespace) -> None:
    p = call("add", {"name": a.name, "credits": a.credits, "note": a.note})
    print(f"Added {p['name']} with {p['credits']} credits. Send them this:\n\n{message(read(SETTINGS)['ADDRESS'], p['code'])}")
    save_customers()


def credits(a: argparse.Namespace) -> None:
    p = call("credits", {"name": a.name, "amount": a.amount, "note": a.note})
    print(f"{p['name']} now has {p['credits']} credits.")
    save_customers()


def block(a: argparse.Namespace) -> None:
    p = call("block", {"name": a.name, "blocked": a.command == "block"})
    print(f"{p['name']} is {'blocked' if p['blocked'] else 'active'}.")
    save_customers()


def remove(a: argparse.Namespace) -> None:
    call("code", {"name": a.name})  # stops here if there is nobody of that name
    backup(a)
    print(f"{call('remove', {'name': a.name})['name']} is deleted.")
    save_customers()


def again(a: argparse.Namespace) -> None:
    print(message(read(SETTINGS)["ADDRESS"], call("code", {"name": a.name})["code"]))


def people(_a: argparse.Namespace) -> None:
    rows = save_customers()
    for r in rows:
        print(f"{r['name']}{' (BLOCKED)' if r['blocked'] else ''}: {r['credits']} credits left, {r['spent']} used on {r['pieces']} "
              f"pieces, {r['calls']} calls, {r['seconds'] / 60:.0f} min of waiting on the GPU, last used {when(r['last'])}")
    if not rows:
        print("Nobody yet.")


def activity(a: argparse.Namespace) -> None:
    got = call("activity", days=a.days)
    print(f"Pieces in the last {a.days:g} days: {len(got['pieces'])}")
    for r in got["pieces"]:
        print(f"  {when(r['started'])}  {r['name']}: {r['calls']} calls, {r['credits']} credits, {r['seconds'] / 60:.1f} min")
    print("Credits given or taken:")
    for r in got["changes"]:
        print(f"  {when(r['at'])}  {r['name']}: {r['amount']:+d} ({r['note']})")


def backup(_a: argparse.Namespace) -> None:
    folder = HOME / "ledger-backups"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"ledger-{time.strftime('%Y%m%d-%H%M%S')}.db"
    modal("volume", "get", "ghostdraft-ledger", "ledger.db", str(target), quiet=True)
    print(f"Saved: {target}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, fn, *args: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        for arg in args:
            p.add_argument(arg, **({} if arg == "name" else {"type": int}))
        p.set_defaults(fn=fn)
        return p
    command("deploy", deploy)
    command("add", add, "name", "credits").add_argument("--note", default="")
    command("credits", credits, "name", "amount").add_argument("--note", default="")
    command("people", people)
    command("activity", activity).add_argument("--days", type=float, default=7)
    command("block", block, "name")
    command("unblock", block, "name")
    command("remove", remove, "name")
    command("message", again, "name")
    command("backup", backup)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
