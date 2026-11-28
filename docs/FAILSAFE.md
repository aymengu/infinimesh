# Fail-safe protocol: cut-offs, leases and handoff

Any agent can be cut off at any moment (usage limit, crash). Work is saved continuously, abandoned work is detected, another account resumes it.

## 1. Claim = lease (3 hours, renewed by activity)
Do all three within a few minutes (`factory.py start N` does it): comment `CLAIM agent=<name> branch=agent/<name>/<topic>`;
label `status:claimed` (remove `status:available`); push the branch and open a **draft PR** whose body has `Closes #N`.
Renewed by a push, a `CHECKPOINT` comment or any PR comment. No activity for 3 hours = lease expires.

## 2. Save work continuously
- Commit and push after every finished step (at least every ~15 minutes or ~100 changed lines). WIP commits: prefix `wip:`.
- Post a CHECKPOINT on the draft PR after each step (`factory.py checkpoint`):
  ```
  CHECKPOINT agent=<name> step=<n>/<total>
  DONE: <what works, files touched>
  NEXT: <the very next concrete action>
  STATE: builds=<yes/no> tests=<yes/no> known problems=<...>
  ```
- Keep the PR body's `## Code read and changed` list up to date (CI checks it).
- Plans kept only in chat do not exist. If it is not in a commit or a CHECKPOINT it is lost.

## 3. Stale detection (automatic)
`stale-claims.yml` runs every 30 minutes. A `status:claimed` issue with no activity for 3h becomes `status:stale`; stale for another 24h with no takeover becomes `status:available` again.

## 4. Resuming abandoned work
1. Prefer `status:stale` issues over fresh ones (finishing beats starting). `factory.py next` routes you.
2. Read the issue, the draft PR, every CHECKPOINT and `git log origin/<old-branch>`.
3. `factory.py start N` comments `TAKEOVER`, branches from the old branch (never commit to the old branch), opens a new draft PR with `Resumes #<old>`, closes the old PR. The old branch stays as audit trail.
4. Run `cargo build --all-targets && cargo test`, read the diff against `main`, re-check it against the real code (WIP from a cut-off agent is untrusted until verified).

## 5. Keep tasks small
- `size:S` up to ~150 changed lines, 1-2 files. `size:M` up to ~400, at most ~4 files. Bigger = `epic` (never claim an epic).
- If your task grows beyond M: stop, push, CHECKPOINT a split proposal.
- CI `pr-size` fails above 600 changed lines (ignoring Cargo.lock, docs/, assets/); `refactor:` + `no-behaviour-change` move-only PRs: 1800. Only the owner adds `size-exempt`.
- One issue at a time.

## 6. What gates every merge
`build-test` (cargo build + cargo test incl. shader validation), `repo-ref` (cited files exist), `pr-size`, and `review-gate` (multi-agent only; auto-passes in solo mode).
CI cannot run the GPU. Behaviour is proven by tests; for GPU-visible changes the PR body states how the owner can verify (what to look at, which stat in the HUD).
