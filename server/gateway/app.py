"""The gateway on Modal. Deploy it with manage.py. It is a small CPU program that sleeps when unused."""

import os
import sys
from pathlib import Path

import modal

CODE = "/root/gateway-code"
if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    HERE = Path(__file__).resolve().parent
else:
    HERE = Path(CODE) / "server" / "gateway"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("httpx==0.29.0", "starlette==1.11.2")  # the versions the tests ran with
    .env({"PYTHONPATH": CODE})
    .add_local_dir(HERE, f"{CODE}/server/gateway", ignore=["__pycache__"])
)
app = modal.App("ghostdraft-gateway", image=image, secrets=[modal.Secret.from_name("ghostdraft-gateway")])
volume = modal.Volume.from_name("ghostdraft-ledger", create_if_missing=True)


@app.function(
    volumes={"/ledger": volume},
    max_containers=1,  # the ledger is a single file
    timeout=30 * 60,   # a call may wait for a cold GPU
    scaledown_window=5 * 60,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import httpx
    from server.gateway.access import OWNER
    from server.gateway.gateway import Gateway, make_app
    from server.gateway.ledger import Ledger
    gpu = httpx.AsyncClient(
        base_url=os.environ["GPU_URL"], headers={"Authorization": f"Bearer {os.environ['GPU_KEY']}"},
        timeout=httpx.Timeout(1200, connect=60),
        follow_redirects=True,  # Modal answers 303 while the GPU is still starting
    )
    return make_app(Gateway(Ledger("/ledger/ledger.db", free=OWNER), os.environ["CODE_SECRET"], gpu,
                            save=volume.commit.aio))
