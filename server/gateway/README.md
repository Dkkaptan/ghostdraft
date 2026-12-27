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
scripts/admin deploy
```

Keep a copy of `~/.ghostdraft/gateway.env`. Without its `CODE_SECRET`, everybody needs a new code. It also holds the GPU's
key and address.

The GPU's address ends in a random name. Keep it to yourself: whoever has it can wake the GPU, which costs you money.
Running `server/deploy.py` again keeps the address and the key. Run `scripts/admin deploy` after it.

If you ever gave somebody the GPU's own key, replace that key: the gateway cannot count or stop people who go around it.

```bash
uv run --script server/deploy.py --new-key
scripts/admin deploy
```

## Day to day

You can also ask Claude Code or Codex for these in plain words, in this folder.

| You want | Command |
|---|---|
| Add somebody, and get the message to send them (with [the setup guide](../../docs/SETUP.md)) | `scripts/admin add "Ayşe" 20 --note "paid 500 cash"` |
| Give credits, or take them away | `scripts/admin credits "Ayşe" 10 --note "paid cash"` |
| See everybody | `scripts/admin people` |
| See pieces and payments | `scripts/admin activity --days 7` |
| Shut somebody out, or let them back in | `scripts/admin block "Ayşe"`, `scripts/admin unblock "Ayşe"` |
| Delete somebody added by mistake, who never wrote anything | `scripts/admin remove "Ayşe"` |
| See a setup message again | `scripts/admin message "Ayşe"` |
| Save a copy of the ledger | `scripts/admin backup` |

- **Everybody with their codes** is in `customers.md` in the skill's folder, on your computer only. Every command about people
  rewrites it (`scripts/admin people` refreshes it), and git ignores it. Don't share it: a code is as good as a key.
- **A credit** covers a piece of up to 40 calls. It is given back by itself only if the base model never answered. If a piece
  failed for another reason, give it back with `credits`.
- **Deleting is not blocking.** Codes come from the name, so adding a deleted name again brings the same code back to life.
- **A leaked code:** block the name (don't delete it), and add the person under a new one, such as "Ayşe 2".
- **Updates:** run `deploy` when nobody is writing. For a moment the old and the new program both have the ledger open.
