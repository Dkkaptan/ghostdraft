# Ghostdraft

A Claude Code skill for drafting prose with two models. Claude Opus plans the piece and checks it. A base
language model, TildeOpen-30B, supplies most of the wording, which is spliced in word for word.

It can:
- **write** a new piece from a task
- **paraphrase** a text from its content, without the writer seeing the original
- turn a text into a spoken **YouTube narration** script

## Set up

You need macOS or Linux, [uv](https://docs.astral.sh/uv/), a Claude Pro or Max subscription signed in through
Claude Code, and the address and key of a running TildeOpen-30B endpoint.

1. Put this repo in your skills folder:

   ```bash
   git clone <this-repo-url> ~/.claude/skills/ghostdraft
   ```

2. Save the endpoint's address and key:

   ```bash
   mkdir -p ~/.ghostdraft
   cat > ~/.ghostdraft/.env <<'EOF'
   GHOSTDRAFT_BASE_URL=https://your-endpoint
   GHOSTDRAFT_API_KEY=your-key
   EOF
   chmod 600 ~/.ghostdraft/.env
   ```

3. Check the install. The first call downloads the Python packages, then lists the commands:

   ```bash
   ~/.claude/skills/ghostdraft/scripts/ghostdraft --help
   ```

4. Wake the GPU and draw a sample. A cold start takes 2 to 5 minutes:

   ```bash
   ~/.claude/skills/ghostdraft/scripts/ghostdraft warm
   ~/.claude/skills/ghostdraft/scripts/ghostdraft base "The harbour was quiet that morning"
   ```

## Use

In Claude Code, from any folder:

```
/ghostdraft write a 300-word note to the board on warehouse automation
/ghostdraft paraphrase notes/essay.md
/ghostdraft youtube scripts/kodak.md, about 6 minutes
```

The finished text is saved in the folder you called it from. A run takes about 5 to 10 minutes.

## Files

| Path | Contents |
|---|---|
| `SKILL.md` | The instructions Claude follows |
| `scripts/ghostdraft` | The launcher |
| `ghostdraft/` | The engine. These files are generated, so edits here are replaced by the next build |
| `tests/` | Tests, with no GPU or model calls |
| `~/.ghostdraft/` | Outside this repo: your endpoint and key, the saved runs, the Python environment |

Run the tests from this folder:

```bash
UV_PROJECT_ENVIRONMENT=~/.ghostdraft/venv uv run python -m unittest discover tests
```
