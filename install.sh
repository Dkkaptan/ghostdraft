#!/bin/sh
# Installs or updates the Ghostdraft skill for Claude Code, Codex and Antigravity, on macOS and Linux.
#
#   curl -fsSL https://raw.githubusercontent.com/Dkkaptan/ghostdraft/main/install.sh | sh -s -- ADDRESS CODE
#
# ADDRESS and CODE come from whoever runs your Ghostdraft server. Without them it only installs or updates.
# It writes to ~/.agents/skills, ~/.claude/skills and ~/.ghostdraft, and installs uv (which runs the skill's Python)
# if it is missing. It needs no administrator password and deletes nothing: an older copy is moved to
# ~/.ghostdraft/archive.
set -eu

main() {
  source=${GHOSTDRAFT_SOURCE:-https://github.com/Dkkaptan/ghostdraft/archive/refs/heads/main.tar.gz}
  home=${GHOSTDRAFT_HOME:-$HOME/.ghostdraft}
  skill=$HOME/.agents/skills/ghostdraft
  link=$HOME/.claude/skills/ghostdraft

  case $(uname -s) in Darwin | Linux) ;; *) echo "Ghostdraft runs on macOS and Linux only." >&2; exit 1 ;; esac
  if [ $# -ne 0 ] && [ $# -ne 2 ]; then echo "Give both the address and the code, or neither." >&2; exit 1; fi

  PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"
  if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    command -v uv >/dev/null 2>&1 || { echo "uv could not be installed, so nothing was changed. See https://docs.astral.sh/uv/" >&2; exit 1; }
  fi

  # A copy that is a git checkout belongs to somebody who works on it: leave it alone.
  if [ -e "$skill/.git" ]; then
    echo "Kept your git checkout in $skill. Update it with: git -C $skill pull"
  else
    echo "Downloading Ghostdraft..."
    mkdir -p "$home/archive" "$HOME/.agents/skills"
    new=$(mktemp -d "$HOME/.agents/skills/.ghostdraft-new.XXXXXX")
    trap 'rm -rf "$new"' EXIT
    curl -fsSL "$source" -o "$new/skill.tar.gz"
    mkdir "$new/skill"
    tar -xzf "$new/skill.tar.gz" -C "$new/skill" --strip-components 1
    [ -f "$new/skill/SKILL.md" ] || { echo "The download is not complete. Nothing was changed." >&2; exit 1; }
    if [ -e "$skill" ] || [ -L "$skill" ]; then mv "$skill" "$home/archive/skill-$(date +%Y%m%d-%H%M%S)-$$"; fi
    mv "$new/skill" "$skill"
  fi

  mkdir -p "$HOME/.claude/skills"
  if [ ! -e "$link" ] && [ ! -L "$link" ]; then
    ln -s "$skill" "$link"
  elif [ "$(cd "$link" 2>/dev/null && pwd -P)" != "$(cd "$skill" && pwd -P)" ]; then
    echo "Note: Claude Code has another copy in $link. It was left as it is, and Claude Code goes on using it."
  fi

  echo "Preparing the skill (the first time takes a minute)..."
  if [ $# -eq 2 ]; then
    "$skill/scripts/ghostdraft" connect "$1" "$2"
  else
    "$skill/scripts/ghostdraft" --help >/dev/null
  fi
  echo "Ghostdraft is ready. Restart Claude Code or Codex, then ask: Use ghostdraft to paraphrase my text."
}

main "$@" # last line, so a download that breaks off runs nothing
