# infinimesh

GPU-driven procedural subdivision viewport and sculpt engine (Rust, wgpu 22, winit). A coarse quad-patch cage is tessellated on the GPU
every frame (frustum, normal-cone and Hi-Z culling, per-edge adaptive LOD, crack-free), so a model of trillions of nominal polygons costs about
one million drawn quads. Sculpting edits a sparse per-patch displacement layer. A Blender add-on (`blender/`) acts as a live link.

- Engine overview: `docs/ARCHITECTURE.md`
- Contributing / AI agents: `CLAUDE.md`, `docs/QUICK.md`
- Build: `cargo build --release`, run: `cargo run --release`, tests: `cargo test` (validates every WGSL shader)

## Deviations / honest limits
Detail finer than the 256x256 displacement tile of an edited patch is interpolated, and the patch surface is an approximation of the subdivision limit surface (see `docs/ARCHITECTURE.md`, known weak points).
