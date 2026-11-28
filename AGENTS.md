# AGENTS.md - rules for every Claude (and human) working on infinimesh

> **SOLO MODE (active while `scripts/SOLO_MODE` exists).** Only one agent works on this repo. There is no second reviewer:
> the `review-gate` check passes by itself, `factory.py` does not require it, you may review/merge your own PRs and the
> REVIEW and "never review your own PR" rules below do not apply. Instead, before `ready`: run `factory.py diff`, open the
> cited files yourself and compare, run `factory.py check`. Still never push to main and never merge red CI.
> Abandoned drafts of agents that no longer exist: take them over (`next` does) or close them. Delete the file to go back to many agents.

Goal: make infinimesh a fast, precise, editable engine for models with trillions of nominal polygons (GPU-driven procedural subdivision,
sculpt, Blender live link). Start with `docs/QUICK.md` and run `python3 scripts/factory.py next`; read the rest only when a rule is unclear.
`CLAUDE.md` points here. These rules apply to every agent equally.

## 0. Golden rules (never break these)
1. **Never push directly to `main`.** Always work on a branch and merge through a PR.
2. **Never force-push, never rewrite history on a shared branch, never delete `main`.**
3. **One agent per branch.** Never commit to a branch another agent created (exception: fork a `status:stale` branch, `docs/FAILSAFE.md` section 4).
4. **Never merge a PR whose CI is red.** Never disable, skip or weaken CI or tests to get a merge.
5. **Never leave `main` broken.** `cargo build` and `cargo test` must pass on `main` at all times.
6. **If unsure, stop and open an issue / ask the owner (aymenguentri1).** Do not guess on design.
7. **Never print, commit or store tokens/secrets.** Check `git diff` before each commit.

## 1. Source of truth: this repository only
- This is **not** a Blender port. Do not read, copy or port Blender source. There is no external reference repo.
- The truth is the code in this repo plus `docs/ARCHITECTURE.md` and `docs/DECISIONS.md`. Never describe or change code from memory.
### Mandatory procedure (no exceptions)
1. `python3 scripts/code_map.py` (files) and `python3 scripts/code_map.py <file>` (items with line numbers). Read ranges with `sed -n a,bp`. **Never cat `src/main.rs`.**
2. Read the functions you change **and their counterpart** (CPU struct <-> WGSL struct, cull.wgsl writer <-> shader.wgsl reader, brush <-> render sampling).
3. List every file you read or changed under `## Code read and changed` in the PR body (full repo-relative paths, at least one that already exists on `main`).
   The `repo-ref` CI check blocks the merge if the section is missing or a path does not exist.
4. Ideas from papers/other engines (Nanite-style clusters, virtual texturing, OpenSubdiv, ...) are allowed as ideas. Implement them yourself and record the source and the reason in `docs/DECISIONS.md`.
5. Every deliberate trade-off or limitation goes in `docs/DECISIONS.md` and the README "Deviations / honest limits".
Doc/CI/meta-only PRs are exempt from the `repo-ref` check, never from rule 4 of section 0.

## 2. Licensing
License is **undecided** (owner decides). Therefore: add no LICENSE file, add no third-party or Blender code (Blender is GPL), add no copied snippets. Write original code.

## 3. Workflow for every task
1. Pick or create a GitHub Issue (`factory.py next` does it). **Claim it** (`factory.py start N`). Check open issues/PRs first.
2. `git fetch origin && git checkout -b agent/<name>/<short-topic> origin/main`.
3. **Open a Draft PR immediately** (start does it). It is the "I am working here" signal.
4. Small commits, **push after every finished step** (at least every ~15 minutes), `factory.py checkpoint` after each. Keep PRs **size S or M** (<400 lines; CI fails above 600).
5. Rebase on `origin/main` often. Never discard another agent's work to resolve a conflict.
6. Before `ready`: `factory.py check` (cargo build + test), `factory.py diff`, re-open the cited files and compare.
7. Mark ready, fill in the PR template, wait for green CI via `factory.py merge`.

## 4. Review and merge
- **Squash-merge only.** Delete the branch after merge.
- Solo mode: you review your own PR with `factory.py diff`, then `factory.py merge N`. Required checks: `build-test`, `repo-ref`, `pr-size`.
- Multi-agent mode (no `scripts/SOLO_MODE`): a different agent reviews and comments exactly
  `REVIEWED agent=<you> VERDICT=APPROVE: compared against <paths>`; `review-gate` accepts only that, posted after the last push.
- **Reviewer/self-review checklist:** builds and tests pass; shader validation test passes; invariants in section 7 intact; no unrelated changes;
  no new dependency; no `unsafe` without a justification comment; no `unwrap()`/`panic!` on user-driven paths (files, network, GPU limits);
  tests added for new logic; README/DECISIONS updated for user-visible changes.
- If two PRs conflict, the one merged second rebases.

## 5. Quality gates (CI runs these)
```
cargo build --all-targets          # blocking
cargo test                         # blocking (includes tests/shaders.rs: every WGSL file parses and validates)
cargo fmt --check                  # warning for now
cargo clippy -- -D warnings        # warning for now
```
New code should be fmt- and clippy-clean. Do not reformat files you are not otherwise changing (conflicts).

## 6. Architecture and conflict avoidance
- Single crate. `src/main.rs` is a 6000-line hotspot: prefer **new modules**; extract from it in small mechanical PRs
  (title `refactor:`, label `no-behaviour-change`, body says `NO BEHAVIOUR CHANGE`, moves only, size limit 1800 changed lines).
- Before editing a hotspot check open PRs touching it (`gh pr list` / `git diff origin/main...origin/<branch> --stat`).
- A new dependency needs the owner's approval in the issue first. Prefer std + the existing crates (wgpu, winit, glam, bytemuck, pollster, image).
- Performance matters: no new per-frame allocations, no new blocking GPU readbacks in the render loop, no new full-scene CPU loops per frame.

## 7. Engine invariants (breaking one silently corrupts rendering; CI cannot see the GPU)
1. Rust `Uniforms` (src/main.rs) and WGSL `struct U` (src/common.wgsl) have identical field order/size. Change both in the same PR.
2. The `lists` entry packing written in `cull.wgsl` (`vec4<u32>(pid|..., e0..e3|d|tile bits, txl, tyl)`) must match the decode in `shader.wgsl` `vs`. `pid` has 26 bits; tile indices are 64-bit split low/high.
3. Crack-free LOD: per-edge levels (`edge_n`, `lv_of`) and `snap` must give both neighbours the same value on a shared edge. `eval_pos` on a patch border may only depend on that edge's corners and normals.
4. `SHADER_MAX_LEVEL = 24` is the f32-exact limit for tile indices; raising it needs a precision plan (roadmap `precision`).
5. `dmax` (largest displacement per patch) must bound every sculpted value, or culling will drop visible geometry.
6. `args` layout (5 u32 per level, STAT at 50) and bind group layouts in Rust must match the `@group/@binding` declarations in all four WGSL files.
7. Shared quantities stay on the GPU: the frame must not wait for readbacks except the existing 1-2 frame delayed stats.
8. GPU behaviour cannot be tested in CI. Prefer pure functions with unit tests; keep risky GPU changes behind a runtime toggle; for GPU-visible changes the PR body says how the owner verifies (what to look at, which HUD stat).

## 8. Records
- `docs/ARCHITECTURE.md`: how the engine works and its known weak points (update it when you change the design).
- `docs/DECISIONS.md`: every design decision and deliberate limitation. `docs/TASKS.md`: ownership. `docs/roadmap.json`: planned areas.

## 9. When something goes wrong
- Broken `main`: the agent whose merge caused it reverts it **immediately** (`git revert`, via PR), then fixes forward. Never force-push.
- Tell the owner in the PR/issue what happened.

## 10. Fail-safe: cut-offs, leases and handoff (`docs/FAILSAFE.md`, mandatory)
- Claiming is a 3-hour lease: CLAIM comment + `status:claimed` + draft PR with `Closes #N`. Activity renews it.
- Push early, push often, post a `CHECKPOINT` after every step. Unpushed work is lost work.
- A bot marks claims with no activity for 3h `status:stale`. Prefer resuming a stale issue over starting a new one.
- Only claim `size:S` or `size:M` issues. Never claim an `epic`. One issue at a time.
- Formatting/lint-only PRs: title starts `fmt:` or `clippy:`, label `no-behaviour-change`, body says `NO BEHAVIOUR CHANGE`.
