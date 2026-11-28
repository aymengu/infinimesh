# Decisions log
Format: date - decision - why - author.

- 2026-11-28 - Workflow rules, scripts and CI ported from aymenguentri1/blender_rust; the Blender-reference requirement is replaced by `repo-ref` (PRs cite the real files they read/changed in this repo). Reason: infinimesh is its own engine, not a Blender port. - owner/claude-setup
- 2026-11-28 - Solo mode on (`scripts/SOLO_MODE`): one agent plans, builds, self-reviews, merges once `build-test`, `repo-ref`, `pr-size` are green. - owner
- 2026-11-28 - License undecided. Do not add a LICENSE and do not paste third-party or Blender code until the owner decides. - owner
- 2026-11-28 - Single crate. New code goes in new modules; `src/main.rs` (~6000 lines) is split first (roadmap key `modularize`). - claude-setup
- 2026-11-28 - CI has no GPU: WGSL files are validated with naga in `tests/shaders.rs` (dev-dependency `naga`, same version family as wgpu 22.1). - claude-setup
- 2026-11-28 - Project name: infinimesh (previously mega-poly; strings still use the old name until roadmap key `rename`). - owner
- 2026-11-28 - Blender live link and the Blender add-on are removed and must not be reintroduced; no Blender code is read, ported or copied. - owner
