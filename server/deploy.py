# /// script
# requires-python = ">=3.12"
# dependencies = ["modal>=1.6.4"]
# ///
"""One-time deployment of TildeOpen-30B on your own Modal account.

    uv run --script server/deploy.py

Log in first with `uvx modal setup`. Safe to run again: it keeps the key and the address you already have. A server from
before 1.2 gets a new address the first time. With a gateway in front of it, run
`scripts/admin deploy` right afterwards, while nobody is writing: until then the gateway asks at the old address.
`--new-key` replaces the GPU's key.
"""

import argparse
import gzip
import os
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
GATEWAY_FILE = HOME / "gateway.env"  # the GPU's settings, and the gateway's if you run one


def modal(*args: str, quiet: bool = False) -> None:
    subprocess.run([sys.executable, "-m", "modal", *args], check=True,
                   stdout=subprocess.DEVNULL if quiet else None)


def read(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
    return {name.strip(): value.strip() for name, value in pairs}


def save(path: Path, new: dict[str, str]) -> None:
    """Put `new` into the settings file, keeping its other settings."""
    values = read(path) | new
    HOME.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600)
    path.chmod(0o600)
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


def holds_code() -> bool:
    return read(ENV_FILE).get("GHOSTDRAFT_API_KEY", "").startswith("gd_")


def api_key() -> str:
    """The key the GPU already has, or a new one for a new server. An access code (gd_...) is never taken: it would
    lock the gateway out, and everybody with it."""
    mine = read(GATEWAY_FILE)
    for key in (mine.get("GPU_KEY", ""), read(ENV_FILE).get("GHOSTDRAFT_API_KEY", "")):
        if key and key != "your-key" and not key.startswith("gd_"):
            return key
    if holds_code() or "CODE_SECRET" in mine:
        sys.exit(f"Stopped before anything was changed: the GPU's key is not known here. {GATEWAY_FILE} has no GPU_KEY, "
                 f"and {ENV_FILE} has no key of your own (an access code is not one). Put GPU_KEY=... back into "
                 f"{GATEWAY_FILE}, or run again with --new-key and then `scripts/admin deploy`.")
    return secrets.token_urlsafe(32)


def gpu_label() -> str:
    """The random name in the GPU's address. It is kept, so that deploying again keeps the address."""
    return (read(GATEWAY_FILE).get("GPU_LABEL") or read(ENV_FILE).get("GHOSTDRAFT_GPU_LABEL")
            or f"gd-{secrets.token_hex(10)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new-key", action="store_true", help="give the GPU a new key, for one that got out or was lost")
    args = ap.parse_args(argv)
    key = secrets.token_urlsafe(32) if args.new_key else api_key()
    label = gpu_label()
    if "GPU_LABEL" not in read(GATEWAY_FILE) and "CODE_SECRET" in read(GATEWAY_FILE):
        print("NOTE: the GPU gets a new address this time. Run `scripts/admin deploy` as soon as this is finished: until then "
              "your customers' draws fail.")
    os.environ["GHOSTDRAFT_GPU_LABEL"] = label  # for every `modal` command below: each one reads modal_app.py
    for path in (ENV_FILE, GATEWAY_FILE):
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".bak"))
    print("1/6 creating the Modal secret ghostdraft-vllm")
    modal("secret", "create", "ghostdraft-vllm", f"GHOSTDRAFT_API_KEY={key}", "--force", quiet=True)
    save(GATEWAY_FILE, {"GPU_KEY": key, "GPU_LABEL": label})  # the secret has this key now, whatever happens next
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
    url = m.Function.from_name("ghostdraft-base-lm", "serve").get_web_url().rstrip("/")
    save(GATEWAY_FILE, {"GPU_URL": url})
    if holds_code():  # an owner who connected with their own code keeps it
        print(f"6/6 saved the address and key to {GATEWAY_FILE}; your access code in {ENV_FILE} stays")
    else:
        save(ENV_FILE, {"GHOSTDRAFT_BASE_URL": url, "GHOSTDRAFT_API_KEY": key, "GHOSTDRAFT_GPU_LABEL": label})
        print(f"6/6 saved the address and key to {ENV_FILE}")
    if "CODE_SECRET" in read(GATEWAY_FILE):
        print("Now run `scripts/admin deploy`, so that the gateway has the GPU's address and key.")


if __name__ == "__main__":
    main()
