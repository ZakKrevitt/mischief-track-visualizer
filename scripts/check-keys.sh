#!/usr/bin/env bash
# Fails if anything that looks like an API key is in the working tree or in git history.
# Runs as the pre-push hook (.githooks/pre-push) and with `scripts/check-keys.sh`.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# OpenRouter keys (sk-or-...), other common sk- keys, and a filled-in OPENROUTER_API_KEY= line.
# KE[Y] and the leading [A-Za-z0-9] keep this file (and its older versions) from matching
# the pattern, so the scan covers this file too.
pattern='sk-or-[A-Za-z0-9_-]{20,}|sk-(proj|ant|live)-[A-Za-z0-9_-]{20,}|OPENROUTER_API_KE[Y]=[A-Za-z0-9][^[:space:]$"'"'"'<]{7,}'

found=0
# Tracked and staged files (excludes .gitignored ones such as .env).
if git grep -I -n -E "$pattern" 2>/dev/null; then found=1; fi
if git grep --cached -I -n -E "$pattern" 2>/dev/null; then found=1; fi
# Every commit, so a key that was added and later deleted is still caught.
if git rev-parse --verify -q HEAD >/dev/null; then
  if git log --all -p --no-color | grep -n -E "^\+.*($pattern)"; then found=1; fi
fi

if [ "$found" = 1 ]; then
  echo "check-keys: something that looks like an API key is in the repo (see above). Remove it, rotate the key, and keep it only in .env." >&2
  exit 1
fi
echo "check-keys: no keys found."
