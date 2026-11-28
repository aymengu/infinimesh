# infinimesh

GPU-driven procedural subdivision viewport and sculpt engine (Rust, wgpu 22, winit). A coarse quad-patch cage is tessellated on the GPU
every frame (frustum, normal-cone and Hi-Z culling, per-edge adaptive LOD, crack-free), so a model of trillions of nominal polygons costs about
one million drawn quads. Sculpting edits a sparse per-patch displacement layer.

- Engine overview: `docs/ARCHITECTURE.md`
- Contributing / AI agents: `CLAUDE.md`, `docs/QUICK.md`
- Build: `cargo build --release`, run: `cargo run --release`, tests: `cargo test` (validates every WGSL shader)

## SAGE research layer (Self-Aware Geometry Engine, experimental)
Question under test: can the engine reach better visual accuracy with less computation by letting each patch describe its own complexity and
by allocating a fixed quad budget globally? **Nothing is claimed as achieved; no benchmark result is recorded yet.** What exists today:

- **Allocator and metrics (CPU, tested, mostly not yet wired to the renderer):** per-patch self-description (`PatchSelfInfo`), importance-weighted greedy
  benefit-per-cost level allocation, stop rules, temporal step limiting and visible-set hysteresis, and `run_sage_path`, which replays modes
  A original / B improved LOD / C self-describing / D perceptual / E temporal / F full SAGE on identical frames.
- **Priority explanation (CPU, tested, not yet shown in a UI):** `explain_priority` returns the four multiplicative factors of the importance score (area, shape, motion, centre) and which one limits it; this is the data the planned per-patch inspector will display.
- **Timing instrumentation (wired):** per-pass CPU encode times (`PassTimes`, HUD row `enc us ...`) and GPU cull/draw times from timestamp queries
  (`src/gpu_timer.rs`: 3-slot readback ring, never waits; HUD row `gpu cull .. draw .. ms`, `gpu n/a` when the adapter lacks `TIMESTAMP_QUERY`).
  With the "Budget controller v2" toggle (key K) the measured GPU time steers the LOD scale (8 ms target).
- **Benchmark path (in progress):** `src/bench.rs` provides a deterministic closed camera orbit so all modes see identical conditions.
  `bench_report_csv` writes the per-frame metrics plus per-mode mean and p95 rows with a fixed column order (`gpu_ms` empty when unmeasured).
  Key M cycles the selected SAGE mode A..F (HUD row `SAGE A: original (M)`); this is a label only for now, the renderer still runs the original path.
  `bench_frames_px` additionally returns each patch's projected edge length in px per frame and the CSV has the columns `err_px_mean` / `err_px_max` = measured level error (patch-relative) x projected patch edge length, over visible patches (screen-space error in px, `run_sage_path_px`).
  `bench_frames` turns a mesh plus the path into per-frame `SagePatch` lists (projected area, view angle, curvature and motion give the importance; back-facing and off-screen quads get 0).
  **Run it:** `infinimesh --bench model.obj [out.csv] [--budget N] [--radius R] [--frames F] [--max-step S]` (S = E/F level step limit per frame, 1..8, default 1; F = cameras per orbit, 2..2000, default 60: fewer frames = faster camera; R = orbit radius in half bounding-box diagonals, default 2.5; small values fill the screen so screen-space errors grow; N = quads per cage quad, default 16; use a value off a level boundary such as 12 or 24, see audit below) (no window or GPU needed) replays all six modes on the same 60-frame orbit, same viewport, same budget
  (16 quads per cage quad) and prints or writes the CSV. The cage is refined to >= 1500 quads for speed. Error tables are measured against the engine's own
  patch surface (not the Catmull-Clark limit), `gpu_ms` stays empty, and `cpu_ms` is only the allocator's CPU time. New CSV column `pop_vis` (level changes among patches visible in both frames): on the cube the plain visible-only LOD (B) is the calmest of B-F and full SAGE (F) the least stable, so the temporal modes show no stability gain yet. Close-up (`--radius 0.9`): still sub-pixel everywhere (worst patch 0.73 px); the temporal modes E/F use 20-35% fewer quads than B but with 3-5x higher error and the highest pop_vis, i.e. the step limiter currently hurts on a close orbit. Screen-space check: on the cube every mode's mean error is 0.01-0.03 px, so no mode shows a visible difference there; E/F have a 3x worse worst-case patch (0.14 px, step limiter). Budget sweep (6/12/24): C/D keep the lowest weighted error at every budget, B-F pop stays 2.6-4.7x A's (`docs/DECISIONS.md`). Audit: on the unit cube mode A (distance LOD) assigns one constant level (2) to every patch in every frame at this budget, so its pop 0 is a protocol artifact, not stability (`mode_a_constant_level`). F-vs-D sweep (camera speed 8x range, max_step 1/2/4, close-up cube, `--frames`/`--max-step`): F is identical to D (the step limiter never binds), so full SAGE adds nothing over perceptual allocation here; only E (temporal allocator) lowers level changes among visible patches, by 10-20% vs D at equal error and 22-28% lower error than B at 0.4-0.6% more quads. One cube, one run, sub-pixel errors: not proof (`docs/DECISIONS.md`). Step-lag fix (`entry_prev`, new, CPU model only): in modes E/F a patch entering the view starts from its plain allocator target instead of climbing from level 0 at `max_step` per frame. Re-run of the close-up sweep (radius 0.9, budgets 12/24): E and F now use the full budget and match C/D error (27% / 12% below B at equal quads, worst patch 0.04-0.07 px instead of 0.73 px), so the E/F under-spend and error reported above were caused by the lag, not by temporal intelligence; F is now nearly identical to D and no stability gain over B is shown (E pop_vis 16.4 vs B 24.0 at budget 12, 25.6 vs 16.7 at 24). The E/F figures earlier in this paragraph are pre-fix. First measured run (unit cube only): modes B-F lower the importance-weighted error vs A, but most of that comes from visibility restriction alone (B); nothing yet shows SAGE beating conventional LOD. Table, protocol and caveats: `docs/DECISIONS.md`.

## Deviations / honest limits
Detail finer than the 256x256 displacement tile of an edited patch is interpolated, and the patch surface is an approximation of the subdivision limit surface (see `docs/ARCHITECTURE.md`, known weak points).
