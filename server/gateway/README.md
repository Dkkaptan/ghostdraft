# Gateway: share your server with other people

A small program on Modal in front of the GPU server. Each person gets a code of their own and a number of credits. They
use the skill on their own computer, with their own Claude or ChatGPT plan for the planning. You pay for the GPU only.

| What | Where |
|---|---|
| Who may draw | The code, checked on every request. Codes are signed and never stored |
| People, credits, use, payment notes | One SQLite file on the Modal volume `ghostdraft-ledger` |
| The GPU's master key | Modal's secret storage. Nobody else sees it |
| What people write | Not stored and not logged here. It passes through to the GPU and back |

It costs next to nothing: the program sleeps when unused and needs no GPU of its own.

## Set up

Put the GPU server online first (`server/deploy.py`), and set a monthly spending limit in Modal. Then, from the skill's folder:

```bash
M="uv run --script server/gateway/manage.py"     # in zsh, run `setopt sh_word_split` first, or type it out
$M deploy
```

Keep a copy of `~/.ghostdraft/gateway.env`. Without its `CODE_SECRET`, everybody needs a new code.

If you ever gave somebody the GPU's own key, replace that key: the gateway cannot count or stop people who go around it.

## Day to day

You can also ask Claude Code or Codex for these in plain words, in this folder.

| You want | Command |
|---|---|
| Add somebody, and get the message to send them | `$M add "Ayşe" 20 --note "paid 500 cash"` |
| Give credits, or take them away | `$M credits "Ayşe" 10 --note "paid cash"` |
| See everybody | `$M people` |
| See pieces and payments | `$M activity --days 7` |
| Shut somebody out, or let them back in | `$M block "Ayşe"`, `$M unblock "Ayşe"` |
| See a setup message again | `$M message "Ayşe"` |
| Save a copy of the ledger | `$M backup` |

- **A credit** covers a piece of up to 40 calls. It is given back by itself only if the base model never answered. If a piece
  failed for another reason, give it back with `credits`.
- **A leaked code:** block the name, and add the person under a new one, such as "Ayşe 2".
- **Updates:** run `deploy` when nobody is writing. For a moment the old and the new program both have the ledger open.
