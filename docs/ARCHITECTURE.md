# infinimesh architecture (read this instead of src/main.rs; ~2 minutes)

Idea: the model is a few hundred thousand quad **patches**. Nothing finer is stored. Every frame the GPU decides which
pieces of which patch are worth drawing and generates their vertices procedurally. Cost follows screen pixels
(`QUAD_BUDGET` ~1M quads), not the nominal polygon count (`patch_count * 4^lmax`, e.g. 240k patches at level 14 = ~129T tris).

## Files
| File | Role |
| --- | --- |
| `src/main.rs` | everything on the CPU: mesh build/refine (`refine_mesh`, Catmull-Clark), upload (`upload_mesh`), `PatchGrid` (CPU spatial grid for picking/brush), camera (f64 distance, `rebase`), sculpt/undo bookkeeping, UI, export (OBJ/FBX/.mpz), render loop (`State::render`) |
| `src/common.wgsl` | prepended to render/cull/brush shaders: `struct U` (uniforms), `eval_pos` / `eval_nrm` (patch surface at uv), `patch_s` |
| `src/cull.wgsl` | compute: `reset`, `cull` (1 thread per patch: culling + quadtree LOD + emit tiles into `lists`) |
| `src/shader.wgsl` | render: `vs` rebuilds each vertex from (patch, tile coords, vertex index), adds displacement; `fs` shading |
| `src/brush.wgsl` | compute: sculpt brush writes f16 displacement texels (atomic CAS on packed pairs) |
| `src/hiz.wgsl` | compute: depth -> Hi-Z mip chain (min, reverse-Z) for next frame's occlusion test |

## Per-frame pipeline (State::render)
1. Write `Uniforms` (Rust struct == WGSL `struct U`, same field order). `cfg0..cfg3` are packed knobs:
   cfg0=[lmax(<=24), target_px*lod_scale, disp_res, patch_count], cfg1=[noise on, noise amp, lod on, hiz on],
   cfg2=[display mode, hiz mips, cone slack, cull margin], cfg3=[list capacity, TILE_LEVEL].
2. Brush compute (only while sculpting): per touched patch, 8x8 texel blocks, early reject outside brush.
3. `reset` then `cull` (1 thread / patch). Order of tests: coarse 64-patch sphere (`cbs`) -> patch sphere (+ `dmax*patch_s` displacement
   padding) -> normal cone -> Hi-Z (previous frame `prev_vp`) -> quadtree DFS with a private 128-entry stack: split while an edge is
   longer than `2^lt` px and `d + lt < lmax`; otherwise emit a tile.
4. Emit: `lvl = max(edge levels)`, `slot = atomicAdd(args[lvl*5+1])`, write `lists[lvl*cap+slot]` (packed, see below). Over capacity = dropped.
5. Render: for l in 0..NL one `draw_indexed_indirect` (l <= IDX_MAX) or `draw_indirect`; instance count comes from the GPU counter. Level uniform via dynamic offset `l*256`.
6. Hi-Z build for the next frame. Stats readback adjusts `lod_scale` to hold the quad budget.

## Optional node-queue culling (key Q, default off)
`cull_queue` replaces the per-thread DFS by `seed` + R x (`next_round`, indirect `expand`) + `drain` (`State::record_cull_queue`, cull.wgsl). Queue nodes are
`(d | pid<<6, txl, tyl, txh | tyh<<16)`; two ping-pong buffers (`q_nodes`, capacity `node_queue_capacity`), control words in `q_ctl`, copied to `q_disp` for the indirect dispatch
(a buffer cannot be STORAGE and INDIRECT in one dispatch). Same `lists` output and STAT counters: STAT+4 = queue full, STAT+5 = nodes left after the last round. Design: docs/DECISIONS.md.

## Encodings that must stay in sync (cull.wgsl writes, shader.wgsl reads)
`lists` entry = vec4<u32>:
- x = `pid | (((txh>>5) | ((tyh>>5)<<3)) << 26)`  (pid uses 26 bits)
- y = `e0 | e1<<4 | e2<<8 | e3<<12 | d<<16 | (txh&31)<<22 | (tyh&31)<<27`  (e* = per-edge level, d = quadtree depth)
- z = txl, w = tyl  (tile x/y = 64-bit integers split low/high; f32 reconstruction is exact only up to depth 24 = `SHADER_MAX_LEVEL`)
`args`: 5 u32 per level (indirect draw args, instance count at +1), `STAT=50..52` counters, `ARGS_U32=56`.
Bind groups: cull = `u, verts, quads, pbs, dmax, lists(rw), args(rw), hiz, cbs, ..., caps (binding 15, per-patch level cap, 0xFFFFFFFF = none, `plmax(pid)=min(lmax,caps[pid])`, src/caps.rs)`; render = `u, verts, quads, disp, lists, ptable` + group1 level uniform;
brush = its own `B` uniform + `verts, quads, disp(rw), dmax(rw), plist, alpha, ptable`.

## Crack-free LOD
Each tile gets a level per edge from the edge's projected pixel length (`edge_n`/`lv_of`). Both patches sharing an edge compute it from the same
two corners (`eval_pos` on an edge only uses that edge's corners+normals), so they agree. `snap()` in `vs` moves border vertices to the coarser grid.
Do not change `edge_n`, `lv_of`, `snap` or `eval_pos` on borders independently.

## Sculpt data
`ptable[pid]` -> tile index or `NO_TILE`. A tile = (257*257 rounded to even) f16 texels, two per u32, from a pool (`disp`, budget 1 GiB -> `max_tiles`).
Displacement is along the interpolated normal, scaled by `patch_s`. `dmax[pid]` = largest |value| (atomic max) feeds culling bounds.
Undo = whole-tile copies into `UNDO_SLOTS=256` slots. Brush patch selection and picking use the CPU `PatchGrid` on the *undisplaced* cage.

## Known weak points (the roadmap in docs/roadmap.json comes from these)
- main.rs is ~6000 lines / 230 KB: modularise first, it blocks cheap agent work.
- Fixed 256^2 tile per patch: ~8k editable patches max, detail below tile resolution is interpolated, not real.
- Cull uses one thread per patch with a 128-entry private stack (divergence, register pressure); no patch hierarchy/BVH.
- Hi-Z uses last frame's depth only (no second-phase re-test); popping on fast camera moves.
- Vertex shader does ~5 displacement samples per vertex, each 16 manual f16 loads.
- Pixel-sized quads go through the hardware rasteriser.
- Patch surface is an approximation (bilinear + tangent-plane projection blend 0.75), not the exact subdivision limit surface.
- `refine_mesh` is CPU HashMap based; stats/pick readbacks use `map_async`.
- Whole-tile undo, CAS-loop brush writes.
- Border texels of neighbouring tiles are not guaranteed equal after sculpting (unverified).
- (Renamed: crate and strings are now infinimesh.)
