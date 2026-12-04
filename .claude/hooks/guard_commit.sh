#!/usr/bin/env bash
# PreToolUse hook: Claude may commit only on branches whose name starts with "claude".
# Receives the tool call as JSON on stdin. Exit 2 = block the call (stderr is shown to Claude).

input=$(cat)

# Only care about commands that commit
echo "$input" | grep -qE 'git[^"]*\bcommit\b' || exit 0

# A branch switch in the same command could bypass the check: refuse it
if echo "$input" | grep -qE 'git[^"]*\b(checkout|switch)\b'; then
  echo "Blocked: do not combine a branch switch and a commit in one command." >&2
  exit 2
fi

branch=$(git -C "$CLAUDE_PROJECT_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null)
case "$branch" in
  claude*) exit 0 ;;
  *)
    echo "Blocked: Claude may only commit on a 'claude*' branch (current: '$branch'). Ask the user." >&2
    exit 2
    ;;
esac
