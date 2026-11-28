## What and why
Closes #   <!-- REQUIRED by CI: 'Closes #N', 'Part of #N' or 'Resumes #N' -->
Resumes #   <!-- only when taking over a stale PR; delete otherwise -->

## Code read and changed
<!-- REQUIRED, checked by CI. One real repo-relative path per line, at least one that already exists on main, e.g.: -->
- `src/cull.wgsl`

## Checklist
- [ ] Claimed the issue (CLAIM comment + `status:claimed`), no other open PR covers this
- [ ] Size S or M, pushed in small steps, CHECKPOINT comments posted (docs/FAILSAFE.md)
- [ ] Rebased on latest `main`
- [ ] `cargo build --all-targets` and `cargo test` pass (shader validation included)
- [ ] Engine invariants kept (AGENTS.md section 7): Uniforms/`struct U`, `lists` packing, crack-free edge levels
- [ ] GPU-visible change: PR body says how the owner can verify it (what to look at / which HUD stat)
- [ ] No unrelated changes, no new dependency, no secrets, no third-party/Blender code
- [ ] `docs/DECISIONS.md` / README updated for user-visible changes or deviations
