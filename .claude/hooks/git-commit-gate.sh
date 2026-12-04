#!/usr/bin/env bash
# Forces a confirmation prompt on every `git commit` Claude runs.
# Uses jq to extract the command if installed, else greps the raw JSON.
# Over-matching only costs an extra prompt.
# Test:
#   echo '{"tool_input":{"command":"git -C x commit"}}' \
#     | .claude/hooks/git-commit-gate.sh

input=$(cat)
if command -v jq >/dev/null 2>&1; then
  cmd=$(printf '%s' "$input" | jq -r '.tool_input.command // ""')
else
  cmd=$input
fi

# git [global options] commit, e.g. `git -C dir commit`, `git -c k=v commit`
ws='[[:space:]]+'
option='-[^[:space:]]+'
word='[^-[:space:]][^[:space:]]*'
pattern="git($ws($option|$word))*${ws}commit"

if printf '%s' "$cmd" | tr '\n' ' ' | grep -qE "$pattern"; then
  reason="Review/edit this commit message and confirm"
  reason="$reason docs/developer_guidelines.md was checked."
  cat <<EOF
{"hookSpecificOutput":{"hookEventName":"PreToolUse",
"permissionDecision":"ask","permissionDecisionReason":"$reason"}}
EOF
fi
exit 0
