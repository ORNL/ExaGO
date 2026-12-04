## Commits
Before every `git commit`:
1. Read `docs/developer_guidelines.md` and check the staged diff (`git diff --staged`)
   and the draft message against it. Fix any violations first. In your reply, list the
   guidelines you checked and say whether each was met.
2. Show the draft commit message to the user and ask whether they want to edit it
   (use AskUserQuestion). Use their edited version verbatim.
3. Only then run `git commit`. The user will also get a permission prompt.
