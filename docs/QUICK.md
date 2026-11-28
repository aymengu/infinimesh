# QUICK card: read only this (about 1 minute). Full rules: AGENTS.md, docs/FAILSAFE.md (only if something below is unclear).

> **SOLO MODE (active while `scripts/SOLO_MODE` exists).** One agent works on this repo. There is no second reviewer:
> the `review-gate` check passes by itself, `factory.py` does not require it, you may review/merge your own PRs.
> Instead, before `ready`: run `factory.py diff`, open the cited files yourself and compare, run `factory.py check`.
> Still never push to main and never merge red CI. Abandoned drafts of earlier cut-off accounts: take them over (`next` does).

Scope: this repo only (infinimesh: GPU-driven procedural subdivision viewport + sculpt, wgpu/winit, Blender live link).
Not a Blender port. Do not read or copy Blender source. Focus: performance, sculpt mode, precision, editable-detail storage.

## Start (any Claude, same prompt)
```
export GH_TOKEN=<token>  AGENT_NAME=claude-<4 random chars>      # unique name, lowercase
git clone https://github.com/aymenguentri1/infinimesh && cd infinimesh
python3 scripts/factory.py next        # prints exactly ONE action. Do it. Then run `next` again. Repeat forever.
```
`next` decides: fix broken main > fix my PRs > merge green PRs > (multi-agent: review) > resume a stale task >
claim a new S/M task > plan more tasks when the backlog is empty. You never choose the work yourself.

## Commands (all in `python3 scripts/factory.py`)
start N | checkpoint PR --step 2/5 --done .. --next .. | check | ready PR | diff PR | review PR --paths .. / --changes ".." | merge PR | plan-next | new-issues spec.json

## Iron rules
1. Read the real code before changing it (`scripts/code_map.py [file]`, `sed -n a,bp`). List the files you read/changed under `## Code read and changed` in the PR body; CI `repo-ref` checks they exist. Never describe code from memory.
2. Never push to main. Never force-push except your own branch after a rebase. Never merge red CI.
3. Keep every PR size S (<=150 lines) or M (<=400). Above 600 CI fails (`refactor:` move-only PRs with label `no-behaviour-change`: 1800). Too big: stop, `checkpoint` a split proposal.
4. Push + `checkpoint` after every finished step. You can be cut off any second; unpushed work is lost work.
5. Secrets never go in files, commits, issues or comments.
6. Engine invariants (AGENTS.md section 7) are law: Rust `Uniforms` == WGSL `struct U`; `lists` packing in cull.wgsl == decode in shader.wgsl; edge-level/snap logic stays crack-free. Shader edits must keep `cargo test` (tests/shaders.rs, naga validation) green.
7. No new dependency, no third-party code, no Blender code (license undecided). Ideas from papers are fine, implement them yourself and note the source in `docs/DECISIONS.md`.

## Token budget rules (the factory must be cheap)
- NEVER cat/read src/main.rs whole (230 KB). Use `python3 scripts/code_map.py src/main.rs` then read ranges. Read `docs/ARCHITECTURE.md` once instead of exploring.
- Iterate with `cargo check -q` and `cargo test -q <filter>`. Run `factory.py check` once before `ready`. Never paste long build output.
- No narration, no plans in prose, no summaries. Commit messages and CHECKPOINTs are one or two lines.
- Batch shell commands. Do not re-read a file you just wrote. Do not poll CI: `factory.py merge` waits inside the script.
- Prefer new files/modules over editing hotspots (src/main.rs); touch hotspots minimally and merge fast.
- Tests are mandatory for logic and are your proof (CI has no GPU). Pure functions + unit tests beat GPU code you cannot run.

## Planning (only when `next` says PLAN)
`plan-next` prints the next roadmap area + candidate files. Skim `docs/ARCHITECTURE.md` and the named functions, write spec.json (3-8 children, size S/M, real paths, testable acceptance), `new-issues spec.json`.
