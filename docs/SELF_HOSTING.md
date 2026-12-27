# Run your own server

**You don't need this if somebody gave you an address and a code.** Their server is already running. Go back to
[Install](../README.md#install).

This is for people who want to run the base model on their own Modal account, or on a GPU server of their own, and pay for it.

## Install

**1. Clone the skill.** Codex and Antigravity both read `~/.agents/skills`, so one copy serves both:

```bash
mkdir -p ~/.agents/skills
git clone https://github.com/Dkkaptan/ghostdraft.git ~/.agents/skills/ghostdraft
```

**2. For Claude Code, link that copy** into its own skills folder:

```bash
mkdir -p ~/.claude/skills
ln -s ~/.agents/skills/ghostdraft ~/.claude/skills/ghostdraft
```

If you only use Claude Code, you can clone straight into `~/.claude/skills/ghostdraft` instead and adjust the
paths below.

**3. Set up the endpoint.** To deploy it on your own Modal account:

```bash
uvx modal setup
uv run --script ~/.agents/skills/ghostdraft/server/deploy.py
```

This downloads about 62 GB of weights into your Modal storage, installs the corrected tokenizer, deploys the server
and saves its address and key to `~/.ghostdraft/.env`, with a copy in `~/.ghostdraft/gateway.env`. It runs on one
A100 80 GB GPU, which sleeps after 5 idle minutes, so you pay for the GPU only while it is awake.

The address ends in a random name, and running the script again keeps it, along with the key. Keep the address to yourself, like
the key. `--new-key` replaces the key.

If you already have an endpoint, save its address and key yourself:

```bash
mkdir -p ~/.ghostdraft
cat > ~/.ghostdraft/.env <<'EOT'
GHOSTDRAFT_BASE_URL=https://your-endpoint
GHOSTDRAFT_API_KEY=your-key
EOT
chmod 600 ~/.ghostdraft/.env
```

Give the address without `/v1` at the end.

**4. Check it.** The first call downloads the Python packages. `warm` waits for the GPU, and `base` draws a sample,
which should read as fluent text:

```bash
G=~/.agents/skills/ghostdraft/scripts/ghostdraft
"$G" --help
"$G" warm
"$G" base "The harbour was quiet that morning"
```

If the skill doesn't show up in your agent, restart it.

## Without Modal

`server/deploy.py` covers all of this. To run your own server instead, you need an OpenAI-style completions API,
for example [vLLM](https://docs.vllm.ai), with:

- `POST /v1/completions` and `GET /v1/models`, with the key sent as a bearer token
- [TildeAI/TildeOpen-30b](https://huggingface.co/TildeAI/TildeOpen-30b), served under the model name `base`
- a context of 8,192 tokens. In bfloat16 the weights take about 62 GB, so plan for an 80 GB GPU

**Keep the server itself off the public internet.** Put a proxy in front of it that lets only the `/v1` paths through.

**Use the corrected tokenizer.** vLLM loads the fast tokenizer, and the one that transformers converts from the stock
model files puts a stray space token between words, so the model reads and writes garbage. Download the model to a
local folder, unpack `server/tokenizer/tokenizer.json.gz` into it, and copy `server/tokenizer/tokenizer_config.json`
over the stock one. Then:

```bash
vllm serve /path/to/tildeopen-30b --served-model-name base --api-key your-key \
  --dtype bfloat16 --max-model-len 8192 --generation-config vllm
```

If the sample in step 4 above is gibberish, the stock tokenizer is the likely cause.

## Share it with other people

[server/gateway](../server/gateway/README.md) gives each person a code and credits.
