"""Modal deployment of the base model behind a vLLM OpenAI-compatible endpoint.

Run it through deploy.py, which does every step in order. It scales to zero when idle.
The API key is stored in the Modal secret `ghostdraft-vllm` (key GHOSTDRAFT_API_KEY).
"""

import os
import subprocess

import modal

MODEL_ID = "TildeAI/TildeOpen-30b"
MODEL_REVISION = "main"
SERVED_NAME = "base"
MODEL_DIR = "/models/tildeopen-30b"
GPU = os.environ.get("GHOSTDRAFT_GPU", "A100-80GB")  # 31B bf16 = ~62 GB of weights
MAX_MODEL_LEN = 8192  # TildeOpen's training sequence length

app = modal.App("ghostdraft-base-lm")

weights = modal.Volume.from_name("ghostdraft-weights", create_if_missing=True)
vllm_cache = modal.Volume.from_name("ghostdraft-vllm-cache", create_if_missing=True)

download_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "huggingface_hub[hf_transfer]"
).env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.34.0", "transformers==5.22.2", "huggingface_hub[hf_transfer]")  # tokcheck verified on these
)


@app.function(image=download_image, volumes={"/models": weights}, timeout=2 * 60 * 60)
def download():
    import json
    from huggingface_hub import snapshot_download

    # Once deploy.py has installed server/tokenizer/, a re-download would put the stock
    # tokenizer_config.json back (the Hub ships no tokenizer.json, so only the config is at risk)
    # and silently re-break the tokenizer. The fixed config is the one with this tokenizer_class.
    cfg = f"{MODEL_DIR}/tokenizer_config.json"
    fixed = os.path.exists(cfg) and json.load(open(cfg)).get("tokenizer_class") == "PreTrainedTokenizerFast"
    if fixed:
        print("Corrected tokenizer is installed; leaving tokenizer_config.json as is.")
    snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
        ignore_patterns=["tokenizer_config.json"] if fixed else None,
    )
    # Keep the stock tokenizer files once, before deploy.py overwrites them with server/tokenizer/.
    import shutil
    backup = "/models/tildeopen-30b-tokenizer-orig"
    if not os.path.exists(backup):
        os.makedirs(backup)
        for fn in ("tokenizer.json", "tokenizer_config.json"):
            if os.path.exists(f"{MODEL_DIR}/{fn}"):
                shutil.copy(f"{MODEL_DIR}/{fn}", backup)
    weights.commit()
    print(f"Downloaded {MODEL_ID} to {MODEL_DIR}")


# TildeOpen's stock fast tokenizer is broken: transformers' sentencepiece converter turns the
# literal-space user symbols into added tokens and splits a ' ' token between every word, and
# `add_prefix_space` in tokenizer_config.json forces that reconversion on every load. vLLM loads
# the fast tokenizer, so the model saw garbage and wrote garbage. server/tokenizer/ holds a
# corrected tokenizer.json + config, verified against the slow tokenizer; deploy.py installs them in
# the volume. Original config: tildeopen-30b-tokenizer-orig/.
EXPECTED_IDS = {
    "Geçen hafta Kadıköy'deki küçük bir kahvecide eski bir arkadaşımla buluştum.\n\nYıllardır görüşmemiştik ve":
        [70642, 20292, 7736, 121572, 129013, 10079, 18083, 974, 6008, 14138, 1052, 21359, 974, 102116, 573,
         41467, 47824, 128969, 186, 129116, 1135, 22427, 14510, 46525, 2278, 736],
    "The quarterly results came in above expectations, said the CFO.\nRevenue rose 12%.":
        [1207, 48007, 1057, 9100, 16589, 524, 14474, 95542, 128971, 4247, 603, 568, 14284, 128969, 185,
         2659, 29009, 31346, 128948, 128993, 129000, 8083],
}


@app.function(image=vllm_image, volumes={"/models": weights}, timeout=15 * 60)
def tokcheck():
    """CPU-only: load the tokenizer exactly as vLLM does and compare with sentencepiece's ids."""
    import importlib.metadata as md
    try:
        from vllm.tokenizers import get_tokenizer
    except ImportError:
        from vllm.transformers_utils.tokenizer import get_tokenizer

    print("vllm", md.version("vllm"), "| transformers", md.version("transformers"))
    tok = get_tokenizer(MODEL_DIR)
    print(type(tok).__name__)
    ok = True
    for text, want in EXPECTED_IDS.items():
        got = tok.encode(text, add_special_tokens=False)
        same = got == want
        ok &= same
        if same:
            print("OK  ", tok.convert_ids_to_tokens(got)[:12])
        else:
            k = next((i for i in range(min(len(got), len(want))) if got[i] != want[i]), min(len(got), len(want)))
            print("BAD at", k, "got", tok.convert_ids_to_tokens(got[k - 2:k + 4]), "want", tok.convert_ids_to_tokens(want[k - 2:k + 4]))
            print("    roundtrip:", repr(tok.decode(got)))
    print("TOKENIZER", "OK" if ok else "BROKEN")
    if not ok:
        raise RuntimeError("tokenizer does not match sentencepiece; see server/tokenizer/")  # non-zero exit for deploy.py
    return ok


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes={"/models": weights, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("ghostdraft-vllm")],
    scaledown_window=5 * 60,  # stay warm 5 min after the last request, then sleep
    timeout=60 * 60,
    max_containers=1,  # hard cap on spend: never more than one GPU
)
@modal.concurrent(max_inputs=16)
# The label is the address: <workspace>--<label>.modal.run. deploy.py passes a random one
# and keeps it. Unset, Modal names it after the app.
@modal.web_server(port=8000, startup_timeout=20 * 60, label=os.environ.get("GHOSTDRAFT_GPU_LABEL") or None)
def serve():
    cmd = [
        "vllm", "serve", MODEL_DIR,
        "--served-model-name", SERVED_NAME,
        "--host", "0.0.0.0", "--port", "8000",
        "--api-key", os.environ["GHOSTDRAFT_API_KEY"],
        "--dtype", "bfloat16",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--generation-config", "vllm",  # ignore any sampling defaults shipped with the weights
    ]
    subprocess.Popen(cmd)
