# /// script
# requires-python = ">=3.12"
# dependencies = ["modal>=1.6.4"]
# ///
"""One-time deployment of TildeOpen-30B on your own Modal account.

    uv run --script server/deploy.py

Log in first with `uvx modal setup`. Safe to run again: it keeps the API key you already have.
"""

import gzip
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = str(HERE / "modal_app.py")
HOME = Path(os.environ.get("GHOSTDRAFT_HOME") or Path.home() / ".ghostdraft").expanduser()
ENV_FILE = HOME / ".env"


def modal(*args: str, quiet: bool = False) -> None:
    subprocess.run([sys.executable, "-m", "modal", *args], check=True,
                   stdout=subprocess.DEVNULL if quiet else None)


def api_key() -> str:
    old = ENV_FILE.read_text(encoding="utf-8") if ENV_FILE.exists() else ""
    m = re.search(r"^GHOSTDRAFT_API_KEY=(\S+)", old, re.M)
    return m.group(1) if m and m.group(1) != "your-key" else secrets.token_urlsafe(32)


def main() -> None:
    key = api_key()
    print("1/6 creating the Modal secret ghostdraft-vllm")
    modal("secret", "create", "ghostdraft-vllm", f"GHOSTDRAFT_API_KEY={key}", "--force", quiet=True)
    print("2/6 downloading the weights into a Modal volume (about 62 GB, on a CPU container)")
    modal("run", f"{APP}::download")
    print("3/6 installing the corrected tokenizer")
    with tempfile.TemporaryDirectory() as tmp:
        fixed = Path(tmp) / "tokenizer.json"
        fixed.write_bytes(gzip.decompress((HERE / "tokenizer" / "tokenizer.json.gz").read_bytes()))
        for f in (fixed, HERE / "tokenizer" / "tokenizer_config.json"):
            modal("volume", "put", "--force", "ghostdraft-weights", str(f), f"tildeopen-30b/{f.name}")
    print("4/6 checking the tokenizer as vLLM loads it (CPU)")
    modal("run", f"{APP}::tokcheck")
    print("5/6 deploying the endpoint")
    modal("deploy", APP)

    import modal as m
    url = m.Function.from_name("ghostdraft-base-lm", "serve").get_web_url()
    HOME.mkdir(parents=True, exist_ok=True)
    if ENV_FILE.exists():
        shutil.copy2(ENV_FILE, HOME / ".env.bak")
    ENV_FILE.touch(mode=0o600)
    ENV_FILE.chmod(0o600)
    ENV_FILE.write_text(f"GHOSTDRAFT_BASE_URL={url}\nGHOSTDRAFT_API_KEY={key}\n", encoding="utf-8")
    print(f"6/6 saved the address and key to {ENV_FILE}")


if __name__ == "__main__":
    main()
