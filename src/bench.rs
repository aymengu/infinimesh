//! Reproducible SAGE benchmark pieces (mission section 9): the fixed camera path every mode is replayed on.
//! Everything here is pure and deterministic (no RNG, no clock) so two runs see identical conditions.
#![allow(dead_code)]

use super::{eval_pos_blend_cpu, measured_level_errors, mesh_self_infos, visual_importance, Mesh, SageFrameMetrics, SageMode, SagePatch, SageRunConfig};
use glam::{Mat4, Vec3, Vec4};

/// One camera of the bench path: looks from `eye` at `target`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchCam {
    pub eye: Vec3,
    pub target: Vec3,
}

/// Camera at `phase` (1.0 = one full orbit; the path is periodic). Orbit around `center` at distance
/// `radius * (1 + 0.15 sin(3a))` with elevation `0.35 sin(2a)` rad, where a = 2 pi phase. The distance is exactly that
/// factor, so it stays within [0.85, 1.15] radius.
pub fn bench_cam_at(phase: f32, radius: f32, center: Vec3) -> BenchCam {
    let a = std::f32::consts::TAU * phase;
    let el = 0.35 * (2.0 * a).sin();
    let dist = radius * (1.0 + 0.15 * (3.0 * a).sin());
    let dir = Vec3::new(a.cos() * el.cos(), el.sin(), a.sin() * el.cos());
    BenchCam { eye: center + dir * dist, target: center }
}

/// `frames` cameras at phases i / frames (frame `frames` would equal frame 0). Empty for 0 frames or a non-finite or
/// non-positive radius or a non-finite center. Same output on every call.
pub fn bench_camera_path(frames: usize, radius: f32, center: Vec3) -> Vec<BenchCam> {
    if frames == 0 || !radius.is_finite() || radius <= 0.0 || !center.is_finite() {
        return Vec::new();
    }
    (0..frames).map(|i| bench_cam_at(i as f32 / frames as f32, radius, center)).collect()
}

/// Vertical field of view of the bench camera (radians) and clip planes. Fixed so every run projects identically.
pub const BENCH_FOV: f32 = 0.9;
const BENCH_NEAR: f32 = 0.01;
const BENCH_FAR: f32 = 1.0e5;

/// One `SagePatch` per quad of `mesh` for every camera of `path`, same patches in the same order every frame (so the frames can be
/// fed to `run_sage_path`). Self-info comes from `mesh_self_infos` (computed once). Per frame and quad:
/// - `distance` = eye to quad-centre distance;
/// - importance 0 (invisible) when all four corners are behind the eye, the projected bounding box misses the viewport, or the
///   quad faces away (mean normal . direction to eye < -0.2; the slack keeps silhouette quads visible);
/// - otherwise `visual_importance(area, silhouette, curvature, motion, centre)` with `area` = projected bounding box in px^2
///   (clamped to the viewport; a quad crossing the eye plane counts as the whole viewport), `silhouette` = 1 - |n . v|,
///   `motion` = pixel distance of the quad centre from the previous frame (0 on frame 0), `centre` = NDC distance / sqrt 2.
/// Pure and deterministic; empty when `viewport` has a zero side or the mesh has no quads. Quads with bad indices have all-zero
/// geometry and importance 0.
pub fn bench_frames(mesh: &Mesh, path: &[BenchCam], viewport: (u32, u32)) -> Vec<Vec<SagePatch>> {
    bench_frames_px(mesh, path, viewport).0
}

/// `bench_frames` plus, per frame and patch, the projected patch edge length in pixels (`sqrt` of the clamped screen-space
/// bounding-box area used for the importance; 0 when the patch is hidden, i.e. importance 0). Same order as the patches.
pub fn bench_frames_px(mesh: &Mesh, path: &[BenchCam], viewport: (u32, u32)) -> (Vec<Vec<SagePatch>>, Vec<Vec<f32>>) {
    let (vw, vh) = (viewport.0 as f32, viewport.1 as f32);
    if viewport.0 == 0 || viewport.1 == 0 || mesh.quads.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let infos = mesh_self_infos(mesh);
    let proj = Mat4::perspective_rh(BENCH_FOV, vw / vh, BENCH_NEAR, BENCH_FAR);
    let ok = |q: &[u32; 4]| q.iter().all(|&i| (i as usize) < mesh.pos.len() && (i as usize) < mesh.nrm.len());
    let mut prev: Vec<Option<(f32, f32)>> = vec![None; mesh.quads.len()];
    let mut frames = Vec::with_capacity(path.len());
    let mut sizes = Vec::with_capacity(path.len());
    for cam in path {
        let vp = proj * Mat4::look_at_rh(cam.eye, cam.target, Vec3::Y);
        let mut cur: Vec<Option<(f32, f32)>> = vec![None; mesh.quads.len()];
        let mut frame = Vec::with_capacity(mesh.quads.len());
        let mut size_row = vec![0.0f32; mesh.quads.len()];
        for (qi, q) in mesh.quads.iter().enumerate() {
            let info = infos[qi];
            if !ok(q) {
                frame.push(SagePatch { info, importance: 0.0, distance: 0.0 });
                continue;
            }
            let pts = q.map(|i| mesh.pos[i as usize]);
            let nrm = q.map(|i| mesh.nrm[i as usize]);
            let centre = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
            let distance = (centre - cam.eye).length();
            let n = (nrm[0] + nrm[1] + nrm[2] + nrm[3]).normalize_or_zero();
            let v = (cam.eye - centre).normalize_or_zero();
            let facing = n.dot(v);
            let clip: Vec<Vec4> = pts.iter().map(|p| vp * p.extend(1.0)).collect();
            let front = clip.iter().filter(|c| c.w > BENCH_NEAR).count();
            let mut importance = 0.0;
            if front > 0 && facing >= -0.2 {
                let (mut lo, mut hi) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
                for c in clip.iter().filter(|c| c.w > BENCH_NEAR) {
                    let (x, y) = (c.x / c.w, c.y / c.w);
                    lo = (lo.0.min(x), lo.1.min(y));
                    hi = (hi.0.max(x), hi.1.max(y));
                }
                let on_screen = hi.0 >= -1.0 && lo.0 <= 1.0 && hi.1 >= -1.0 && lo.1 <= 1.0;
                if on_screen {
                    let area = if front < 4 {
                        vw * vh
                    } else {
                        let (x0, x1) = (lo.0.clamp(-1.0, 1.0), hi.0.clamp(-1.0, 1.0));
                        let (y0, y1) = (lo.1.clamp(-1.0, 1.0), hi.1.clamp(-1.0, 1.0));
                        (x1 - x0) * 0.5 * vw * (y1 - y0) * 0.5 * vh
                    };
                    let cc = vp * centre.extend(1.0);
                    let (nx, ny) = if cc.w > BENCH_NEAR { (cc.x / cc.w, cc.y / cc.w) } else { (0.0, 0.0) };
                    let px = (nx * 0.5 * vw, ny * 0.5 * vh);
                    cur[qi] = if cc.w > BENCH_NEAR { Some(px) } else { None };
                    let motion = match (prev[qi], cur[qi]) {
                        (Some(a), Some(b)) => ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt(),
                        _ => 0.0,
                    };
                    let centre_dist = ((nx * nx + ny * ny).sqrt() / std::f32::consts::SQRT_2).min(1.0);
                    importance = visual_importance(area, 1.0 - facing.abs().min(1.0), info.curvature, motion, centre_dist);
                    if importance > 0.0 {
                        size_row[qi] = area.max(0.0).sqrt();
                    }
                }
            }
            frame.push(SagePatch { info, importance, distance });
        }
        prev = cur;
        frames.push(frame);
        sizes.push(size_row);
    }
    (frames, sizes)
}

/// Fixed bench settings: frames on the path, viewport, highest level of the per-patch error tables.
pub const BENCH_FRAMES: usize = 60;
pub const BENCH_VIEWPORT: (u32, u32) = (1280, 720);
const BENCH_TABLE_LEVEL: u32 = 5;
/// The bench refines the cage to at least this many quads (the viewer's 200k would make the CPU-only run take minutes).
pub const BENCH_MIN_PATCHES: usize = 1500;

/// Default budget of the bench: quads per cage quad (16 = exactly level 2, see DECISIONS "mode A pop = 0").
pub const BENCH_BUDGET_PER_QUAD: f64 = 16.0;
/// Default orbit radius in half bounding-box diagonals.
pub const BENCH_RADIUS: f32 = 2.5;
const BENCH_USAGE: &str = "usage: infinimesh --bench model.obj [out.csv] [--budget QUADS_PER_CAGE_QUAD] [--radius HALF_DIAGONALS] [--frames N] [--max-step N] [--caps]";

/// Parsed `--bench model.obj [out.csv] [--budget N]` command line.
#[derive(Debug, PartialEq)]
pub struct BenchArgs {
    pub model: String,
    pub out: Option<String>,
    /// Quads per cage quad (finite, >= 1); default `BENCH_BUDGET_PER_QUAD`.
    pub budget: f64,
    /// Orbit radius in half bounding-box diagonals (finite, > 0); default `BENCH_RADIUS`.
    pub radius: f32,
    /// Cameras per orbit (camera speed = 1 / frames; integer 2..=2000); default `BENCH_FRAMES`.
    pub frames: usize,
    /// Level step limit per frame of modes E/F (integer 1..=8); default 1.
    pub max_step: u32,
    /// `--caps`: run the caps-path bench (`run_caps_bench`) instead of the six-mode bench.
    pub caps: bool,
}

/// `args` as given by `std::env::args()` (program name first). None when the command is not `--bench`; Some(Err) when the
/// model path is missing, `--budget` has no valid value (finite, >= 1) or there are extra arguments.
pub fn parse_bench_args(args: &[String]) -> Option<Result<BenchArgs, String>> {
    if args.get(1).map(String::as_str) != Some("--bench") {
        return None;
    }
    let mut budget = BENCH_BUDGET_PER_QUAD;
    let mut radius = BENCH_RADIUS;
    let mut frames = BENCH_FRAMES;
    let mut max_step = 1u32;
    let mut caps = false;
    let mut pos: Vec<&String> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--budget" {
            match args.get(i + 1).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 1.0) {
                Some(v) => budget = v,
                None => return Some(Err(format!("--budget needs a number >= 1; {BENCH_USAGE}"))),
            }
            i += 2;
        } else if args[i] == "--radius" {
            match args.get(i + 1).and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && *v > 0.0) {
                Some(v) => radius = v,
                None => return Some(Err(format!("--radius needs a number > 0; {BENCH_USAGE}"))),
            }
            i += 2;
        } else if args[i] == "--frames" {
            match args.get(i + 1).and_then(|v| v.parse::<usize>().ok()).filter(|v| (2..=2000).contains(v)) {
                Some(v) => frames = v,
                None => return Some(Err(format!("--frames needs an integer 2..=2000; {BENCH_USAGE}"))),
            }
            i += 2;
        } else if args[i] == "--max-step" {
            match args.get(i + 1).and_then(|v| v.parse::<u32>().ok()).filter(|v| (1..=8).contains(v)) {
                Some(v) => max_step = v,
                None => return Some(Err(format!("--max-step needs an integer 1..=8; {BENCH_USAGE}"))),
            }
            i += 2;
        } else if args[i] == "--caps" {
            caps = true;
            i += 1;
        } else {
            pos.push(&args[i]);
            i += 1;
        }
    }
    Some(match (pos.first(), pos.get(1), pos.get(2)) {
        (Some(m), o, None) => Ok(BenchArgs { model: (*m).clone(), out: o.map(|x| (*x).clone()), budget, radius, frames, max_step, caps }),
        (None, ..) => Err(BENCH_USAGE.to_string()),
        _ => Err(format!("too many arguments; {BENCH_USAGE}")),
    })
}

/// Runs all six modes on the same path with the same `SageRunConfig` and returns the CSV (`bench_report_csv`). Identical
/// conditions: path = `BENCH_FRAMES` cameras orbiting the mesh bounding box centre at 2.5 x its half diagonal, viewport
/// `BENCH_VIEWPORT`, budget = 16 quads per cage quad, decay 0.9, floor 0.4, 400 px/unit, min 0.05 px, step limit 1, no hold.
/// Error tables are MEASURED against the engine's own patch surface (blend 0.75, continuous) for levels 0..=5, so they say how
/// well a tessellation level reproduces that surface, not how close it is to the Catmull-Clark limit. `gpu_ms` is never set
/// (CPU-only run). `cpu_ms` is the allocator wall time and varies between runs; every other column is deterministic.
pub fn run_bench(mesh: &Mesh, frames: usize) -> String {
    run_bench_budget(mesh, frames, BENCH_BUDGET_PER_QUAD)
}

/// `run_bench` with the budget in quads per cage quad (`--budget`); everything else identical.
pub fn run_bench_budget(mesh: &Mesh, frames: usize, quads_per_cage_quad: f64) -> String {
    run_bench_cfg(mesh, frames, quads_per_cage_quad, BENCH_RADIUS)
}

/// `run_bench_budget` with the orbit radius in half bounding-box diagonals (`--radius`; a small value fills the screen with
/// few patches, so their screen-space error is larger).
pub fn run_bench_cfg(mesh: &Mesh, frames: usize, quads_per_cage_quad: f64, radius: f32) -> String {
    run_bench_full(mesh, frames, quads_per_cage_quad, radius, 1)
}

/// `run_bench_cfg` with the E/F step limit `max_step` (`--max-step`, clamped to >= 1); 1 is the previous behaviour.
pub fn run_bench_full(mesh: &Mesh, frames: usize, quads_per_cage_quad: f64, radius: f32, max_step: u32) -> String {
    if mesh.quads.is_empty() || mesh.pos.is_empty() {
        return bench_report_csv(&[]);
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in mesh.pos.iter().filter(|p| p.is_finite()) {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let (centre, half_diag) = ((lo + hi) * 0.5, ((hi - lo) * 0.5).length().max(1e-6));
    let path = bench_camera_path(frames, half_diag * radius, centre);
    let (patch_frames, px) = bench_frames_px(mesh, &path, BENCH_VIEWPORT);
    let tabs: Vec<Vec<f32>> = mesh
        .quads
        .iter()
        .map(|q| {
            if q.iter().any(|&i| i as usize >= mesh.pos.len() || i as usize >= mesh.nrm.len()) {
                return vec![0.0];
            }
            let (p, n) = (q.map(|i| mesh.pos[i as usize]), q.map(|i| mesh.nrm[i as usize]));
            measured_level_errors(&p, &n, &|uv| eval_pos_blend_cpu(&p, &n, uv, 0.75), BENCH_TABLE_LEVEL)
        })
        .collect();
    let cfg = SageRunConfig { budget: mesh.quads.len() as f64 * quads_per_cage_quad, decay: 0.9, floor_frac: 0.4, px_per_unit: 400.0, min_px: 0.05, max_step: max_step.max(1), hold_frames: 0 };
    let mut all: Vec<SageFrameMetrics> = Vec::new();
    for mode in SageMode::ALL {
        all.extend(crate::run_sage_path_px(mode, &patch_frames, &tabs, &cfg, Some(&px)));
    }
    bench_report_csv(&all)
}

/// Header of `run_caps_bench`. `cpu_ms` = wall time of plan + edge pass + metrics for the frame (varies between runs); every other
/// column is deterministic.
/// Pixel size one edge level stands for in the caps bench (renderer default `target_px` 3 at `lod_scale` 1).
pub const CAPS_LOD_PX: f32 = 3.0;
pub const CAPS_HEADER: &str = "frame,quads_plain,quads_consistent,err_plain,err_consistent,mismatch_plain,mismatch_consistent,capped,cpu_ms,quads_aware,err_aware,mismatch_aware,quads_raised,err_raised,mismatch_raised,cache_hits,cache_changed,quads_lifted,err_lifted,mismatch_lifted\n";

/// Caps-path bench: the same camera path and patch frames as `run_bench_full`, but each frame is planned as the caps path does
/// (`caps_frame_stats`, previous levels carried over, `max_step` 1) and plain caps are compared with edge-consistent caps.
/// Empty mesh: header only. Budget = `quads_per_cage_quad` x cage quads.
pub fn run_caps_bench(mesh: &Mesh, frames: usize, quads_per_cage_quad: f64, radius: f32) -> String {
    let mut out = String::from(CAPS_HEADER);
    if mesh.quads.is_empty() || mesh.pos.is_empty() {
        return out;
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in mesh.pos.iter().filter(|p| p.is_finite()) {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let (centre, half_diag) = ((lo + hi) * 0.5, ((hi - lo) * 0.5).length().max(1e-6));
    let path = bench_camera_path(frames, half_diag * radius, centre);
    let patch_frames = bench_frames(mesh, &path, BENCH_VIEWPORT);
    let ev = crate::sage_caps::shared_edges_with_verts(&mesh.quads);
    let edges: Vec<(u32, u32)> = ev.iter().map(|e| (e.0, e.1)).collect();
    let proj = Mat4::perspective_rh(BENCH_FOV, BENCH_VIEWPORT.0 as f32 / BENCH_VIEWPORT.1 as f32, BENCH_NEAR, BENCH_FAR);
    let budget = mesh.quads.len() as f64 * quads_per_cage_quad;
    let mut prev: Vec<u32> = Vec::new();
    let mut prev_caps: Vec<u32> = Vec::new();
    for (f, patches) in patch_frames.iter().enumerate() {
        let vp = proj * Mat4::look_at_rh(path[f].eye, path[f].target, Vec3::Y);
        let wanted = crate::sage_caps::edge_wanted_levels(&mesh.pos, &ev, vp, (BENCH_VIEWPORT.0 as f32, BENCH_VIEWPORT.1 as f32), 1.0 / (BENCH_FOV * 0.5).tan(), BENCH_NEAR * 4.0, CAPS_LOD_PX);
        let t = std::time::Instant::now();
        let (st, levels, plain) = crate::sage_caps::caps_frame_stats_full(patches, &prev, budget, &edges, &wanted);
        let cache = if f == 0 { Default::default() } else { crate::sage_caps::cap_cache_stats(&prev_caps, &plain) };
        let (cache_hits, cache_changed) = (cache.hits, cache.total - cache.hits);
        prev_caps = plain;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        prev = levels;
        out.push_str(&format!(
            "{f},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            cell(st.quads_plain, 0),
            cell(st.quads_consistent, 0),
            cell(st.err_plain, 4),
            cell(st.err_consistent, 4),
            st.mismatches_plain,
            st.mismatches_consistent,
            st.capped,
            cell(ms, 3),
            cell(st.quads_aware, 0),
            cell(st.err_aware, 4),
            st.mismatches_aware,
            cell(st.quads_raised, 0),
            cell(st.err_raised, 4),
            st.mismatches_raised,
            cache_hits,
            cache_changed,
            cell(st.quads_lifted, 0),
            cell(st.err_lifted, 4),
            st.mismatches_lifted
        ));
    }
    out
}

/// Deterministic built-in bench cages as OBJ text: `cube` (8 vertices, 6 quads), `sphere` (cube faces split 8x8 and projected to the
/// unit sphere, 384 quads) and `bumpy` (the sphere with radius `1 + 0.08 sin(5x) sin(5y) sin(5z)` evaluated at the unit-sphere
/// direction, so radii stay in [0.92, 1.08]). Faces share vertices (integer grid keys), winding is outward. No RNG: two calls
/// give the same text. Unknown name: None. Lets the bench run on curved and detailed cages without an input file.
pub fn bench_builtin_obj(name: &str) -> Option<String> {
    let (n, shape): (i32, u8) = match name {
        "cube" => (1, 0),
        "sphere" => (8, 1),
        "bumpy" => (8, 2),
        _ => return None,
    };
    let mut ids: std::collections::HashMap<(i32, i32, i32), usize> = std::collections::HashMap::new();
    let mut verts: Vec<Vec3> = Vec::new();
    let mut quads: Vec<[usize; 4]> = Vec::new();
    for axis in 0..3usize {
        for sign in [-1i32, 1] {
            let mut vid = |u: i32, v: i32| -> usize {
                // integer cube-surface point: coordinate along `axis` is +-n, the other two are 2*i - n
                let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut c = [0i32; 3];
                c[axis] = sign * n;
                c[a] = 2 * u - n;
                c[b] = 2 * v - n;
                let key = (c[0], c[1], c[2]);
                *ids.entry(key).or_insert_with(|| {
                    let p = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) / n as f32;
                    let p = if shape == 0 { p } else { p.normalize() };
                    let p = if shape == 2 { p * (1.0 + 0.08 * (5.0 * p.x).sin() * (5.0 * p.y).sin() * (5.0 * p.z).sin()) } else { p };
                    verts.push(p);
                    verts.len() - 1
                })
            };
            for i in 0..n {
                for j in 0..n {
                    quads.push([vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]);
                }
            }
        }
    }
    for q in quads.iter_mut() {
        let p = q.map(|i| verts[i]);
        let c = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        if (p[1] - p[0]).cross(p[3] - p[0]).dot(c) < 0.0 {
            q.swap(1, 3);
        }
    }
    let mut out = String::new();
    for v in &verts {
        out.push_str(&format!("v {:.6} {:.6} {:.6}\n", v.x, v.y, v.z));
    }
    for q in &quads {
        out.push_str(&format!("f {} {} {} {}\n", q[0] + 1, q[1] + 1, q[2] + 1, q[3] + 1));
    }
    Some(out)
}

/// Column header of `bench_report_csv`.
pub const REPORT_HEADER: &str = "mode,frame,quads,weighted_error,pop,cache_hit,cpu_ms,gpu_ms,pop_vis,err_px_mean,err_px_max";

fn cell(v: f64, prec: usize) -> String {
    if v.is_finite() { format!("{v:.prec$}") } else { String::new() }
}

/// Nearest-rank percentile (q in 0..=1) of the finite values; None when there are none.
fn percentile(v: &[f64], q: f64) -> Option<f64> {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return None;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rank = ((q * s.len() as f64).ceil() as usize).clamp(1, s.len());
    Some(s[rank - 1])
}

fn mean(v: &[f64]) -> Option<f64> {
    let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if f.is_empty() { None } else { Some(f.iter().sum::<f64>() / f.len() as f64) }
}

/// CSV of a bench run: `REPORT_HEADER`, one row per frame (in input order), then for each mode of `SageMode::ALL` that has
/// frames a `mean` and a `p95` (nearest rank) row in the frame column. `gpu_ms` is empty when not measured (None); non-finite
/// values are empty. Fixed column order and precision, so two runs on the same path diff cleanly. Empty input gives the header only.
pub fn bench_report_csv(m: &[SageFrameMetrics]) -> String {
    let mut out = String::from(REPORT_HEADER);
    out.push('\n');
    for r in m {
        out += &format!(
            "{},{},{},{},{},{},{},{},{},{},{}\n",
            r.mode.key(),
            r.frame,
            cell(r.quads, 0),
            cell(r.weighted_error, 6),
            cell(r.pop as f64, 6),
            cell(r.cache_hit as f64, 4),
            cell(r.cpu_ms, 4),
            r.gpu_ms.map(|g| cell(g, 4)).unwrap_or_default(),
            cell(r.pop_vis as f64, 6),
            cell(r.err_px_mean, 6),
            cell(r.err_px_max, 6)
        );
    }
    for mode in SageMode::ALL {
        let rows: Vec<&SageFrameMetrics> = m.iter().filter(|r| r.mode == mode).collect();
        if rows.is_empty() {
            continue;
        }
        let cols: [(Vec<f64>, usize); 9] = [
            (rows.iter().map(|r| r.quads).collect(), 0),
            (rows.iter().map(|r| r.weighted_error).collect(), 6),
            (rows.iter().map(|r| r.pop as f64).collect(), 6),
            (rows.iter().map(|r| r.cache_hit as f64).collect(), 4),
            (rows.iter().map(|r| r.cpu_ms).collect(), 4),
            (rows.iter().filter_map(|r| r.gpu_ms).collect(), 4),
            (rows.iter().map(|r| r.pop_vis as f64).collect(), 6),
            (rows.iter().map(|r| r.err_px_mean).collect(), 6),
            (rows.iter().map(|r| r.err_px_max).collect(), 6),
        ];
        for (name, f) in [("mean", mean as fn(&[f64]) -> Option<f64>), ("p95", |v: &[f64]| percentile(v, 0.95))] {
            out += &format!("{},{}", mode.key(), name);
            for (v, prec) in &cols {
                out.push(',');
                out += &f(v).map(|x| cell(x, *prec)).unwrap_or_default();
            }
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_sage_path;

    #[test]
    fn bench_camera_path_deterministic_closed_bounded() {
        let c = Vec3::new(1.0, -2.0, 3.0);
        let a = bench_camera_path(120, 10.0, c);
        let b = bench_camera_path(120, 10.0, c);
        assert_eq!(a.len(), 120);
        assert_eq!(a, b);
        // closed loop: phase 1.0 is phase 0
        let (w, f) = (bench_cam_at(1.0, 10.0, c), a[0]);
        assert!((w.eye - f.eye).length() < 1e-3, "{:?} {:?}", w.eye, f.eye);
        for cam in &a {
            let d = (cam.eye - c).length();
            assert!((8.0..=12.0).contains(&d), "{d}");
            assert_eq!(cam.target, c);
        }
        // it really moves
        assert!((a[0].eye - a[30].eye).length() > 1.0);
    }

    #[test]
    fn bench_camera_path_rejects_bad_input() {
        assert!(bench_camera_path(0, 1.0, Vec3::ZERO).is_empty());
        for r in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(bench_camera_path(10, r, Vec3::ZERO).is_empty());
        }
        assert!(bench_camera_path(10, 1.0, Vec3::new(f32::NAN, 0.0, 0.0)).is_empty());
    }

    #[test]
    fn bench_report_csv_exact() {
        assert_eq!(bench_report_csv(&[]), format!("{REPORT_HEADER}\n"));
        let mk = |frame, quads, we, pop, ch, cpu, gpu| SageFrameMetrics { mode: SageMode::Original, frame, quads, weighted_error: we, pop, cache_hit: ch, cpu_ms: cpu, gpu_ms: gpu, pop_vis: pop * 2.0, err_px_mean: we * 10.0, err_px_max: we * 20.0 };
        let m = [mk(0, 100.0, 1.5, 0.0, 1.0, 2.0, None), mk(1, 200.0, 0.5, 0.25, 0.5, 4.0, Some(1.0))];
        let want = format!(
            "{REPORT_HEADER}\nA,0,100,1.500000,0.000000,1.0000,2.0000,,0.000000,15.000000,30.000000\nA,1,200,0.500000,0.250000,0.5000,4.0000,1.0000,0.500000,5.000000,10.000000\nA,mean,150,1.000000,0.125000,0.7500,3.0000,1.0000,0.250000,10.000000,20.000000\nA,p95,200,1.500000,0.250000,1.0000,4.0000,1.0000,0.500000,15.000000,30.000000\n"
        );
        assert_eq!(bench_report_csv(&m), want);
        // non-finite is empty, no gpu measurement gives empty gpu summary
        let bad = [mk(0, 1.0, f64::NAN, 0.0, 1.0, 1.0, None)];
        let csv = bench_report_csv(&bad);
        assert!(csv.contains("A,0,1,,0.000000,1.0000,1.0000,,0.000000,,\n"), "{csv}");
        assert!(csv.contains("A,mean,1,,0.000000,1.0000,1.0000,,0.000000,,\n"), "{csv}");
    }

    fn quad_mesh(z: f32, nz: f32) -> Mesh {
        Mesh {
            pos: vec![Vec3::new(-1.0, -1.0, z), Vec3::new(1.0, -1.0, z), Vec3::new(1.0, 1.0, z), Vec3::new(-1.0, 1.0, z)],
            nrm: vec![Vec3::new(0.0, 0.0, nz); 4],
            quads: vec![[0, 1, 2, 3]],
        }
    }

    #[test]
    fn bench_frames_visibility_and_determinism() {
        // eye at origin looking down +z
        let cam = BenchCam { eye: Vec3::ZERO, target: Vec3::new(0.0, 0.0, 10.0) };
        let path = [cam, cam];
        let ahead = bench_frames(&quad_mesh(10.0, -1.0), &path, (640, 480));
        assert_eq!((ahead.len(), ahead[0].len()), (2, 1));
        assert!(ahead[0][0].importance > 0.0 && (ahead[0][0].distance - 10.0).abs() < 0.2);
        let behind = bench_frames(&quad_mesh(-10.0, 1.0), &path, (640, 480));
        assert_eq!(behind[0][0].importance, 0.0);
        let away = bench_frames(&quad_mesh(10.0, 1.0), &path, (640, 480));
        assert_eq!(away[0][0].importance, 0.0, "back-facing quad");
        let again = bench_frames(&quad_mesh(10.0, -1.0), &path, (640, 480));
        assert_eq!(again[0][0].importance, ahead[0][0].importance);
        assert_eq!(again[1][0].importance, ahead[1][0].importance);
        // closer is bigger on screen, so more important
        let near = bench_frames(&quad_mesh(4.0, -1.0), &path, (640, 480));
        assert!(near[0][0].importance > ahead[0][0].importance);
        assert!(bench_frames(&quad_mesh(10.0, -1.0), &path, (0, 480)).is_empty());
    }

    #[test]
    fn bench_frames_sphere_same_order_every_frame() {
        let m = super::super::sphere_mesh();
        let path = bench_camera_path(4, 4.0, Vec3::ZERO);
        let f = bench_frames(&m, &path, (320, 240));
        assert_eq!(f.len(), 4);
        for fr in &f {
            assert_eq!(fr.len(), m.quads.len());
            assert!(fr.iter().any(|p| p.importance > 0.0) && fr.iter().any(|p| p.importance == 0.0));
            assert!(fr.iter().all(|p| p.importance.is_finite() && (0.0..=1.0).contains(&p.importance)));
        }
        let g = bench_frames(&m, &path, (320, 240));
        assert!(f.iter().zip(&g).all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.importance == y.importance && x.distance == y.distance)));
    }

    #[test]
    fn caps_bench_header_rows_and_determinism() {
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let pos = vec![v(-1., -1., -1.), v(1., -1., -1.), v(1., 1., -1.), v(-1., 1., -1.), v(-1., -1., 1.), v(1., -1., 1.), v(1., 1., 1.), v(-1., 1., 1.)];
        let nrm: Vec<Vec3> = pos.iter().map(|p| p.normalize()).collect();
        let m = Mesh { pos, nrm, quads: vec![[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]] };
        let a = run_caps_bench(&m, 6, 16.0, 2.5);
        let b = run_caps_bench(&m, 6, 16.0, 2.5);
        assert!(a.starts_with(CAPS_HEADER));
        assert_eq!(a.lines().count(), 7);
        let strip = |s: &str| s.lines().map(|l| l.split(',').enumerate().filter(|(i, _)| *i != 8).map(|(_, c)| c).collect::<Vec<_>>().join(",")).collect::<Vec<_>>();
        assert_eq!(strip(&a), strip(&b));
        for l in a.lines().skip(1) {
            let c: Vec<&str> = l.split(',').collect();
            assert_eq!(c.len(), CAPS_HEADER.trim_end().split(',').count());
            assert_eq!(c.len(), 20);
            assert_eq!(c[19], "0", "no effective mismatches after the lift: {l}");
            assert!(c[17].parse::<f64>().is_ok() && c[18].parse::<f64>().is_ok(), "lifted columns are numbers: {l}");
            let (h, ch): (usize, usize) = (c[15].parse().unwrap(), c[16].parse().unwrap());
            assert!(h + ch == 0 || h + ch == 6, "hits + changed is 0 on frame 0 and the patch count after: {l}");
            assert_eq!(c[6], "0", "no mismatches after the pass: {l}");
            assert_eq!(c[11], "0", "no effective mismatches after the aware pass: {l}");
            let (qa, qc): (f64, f64) = (c[9].parse().unwrap(), c[2].parse().unwrap());
            assert!(qa >= qc, "aware never has fewer quads than consistent: {l}");
            assert_eq!(c[14], "0", "no effective mismatches after the raise: {l}");
        }
        assert_eq!(run_caps_bench(&Mesh { pos: vec![], nrm: vec![], quads: vec![] }, 4, 16.0, 2.5), CAPS_HEADER);
        assert!(matches!(parse_bench_args(&["x".into(), "--bench".into(), "m".into(), "--caps".into()]), Some(Ok(BenchArgs { caps: true, .. }))));
    }

    #[test]
    fn caps_bench_builtin_sphere_aware_columns() {
        let m = crate::load_obj_str(&bench_builtin_obj("sphere").unwrap()).unwrap();
        let out = run_caps_bench(&m, 8, 16.0, 0.9);
        assert_eq!(out.lines().count(), 9);
        for l in out.lines().skip(1) {
            let c: Vec<&str> = l.split(',').collect();
            let (qa, qc, qp): (f64, f64, f64) = (c[9].parse().unwrap(), c[2].parse().unwrap(), c[1].parse().unwrap());
            assert!(qa >= qc && qa <= qp, "plain {qp} aware {qa} consistent {qc}");
            assert_eq!(c[11], "0");
            let (ea, er, qr): (f64, f64, f64) = (c[10].parse().unwrap(), c[13].parse().unwrap(), c[12].parse().unwrap());
            assert!(er <= ea + 1e-3 && qr >= qa && qr <= 16.0 * m.quads.len() as f64, "err aware {ea} raised {er} quads {qr}");
            assert_eq!(c[14], "0");
        }
    }

    #[test]
    fn bench_cli_args() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(parse_bench_args(&a(&["x"])), None);
        assert_eq!(parse_bench_args(&a(&["x", "m.obj"])), None);
        assert_eq!(parse_bench_args(&a(&["x", "--bench", "m.obj"])), Some(Ok(BenchArgs { model: "m.obj".into(), out: None, budget: 16.0, radius: 2.5, frames: BENCH_FRAMES, max_step: 1, caps: false })));
        assert_eq!(parse_bench_args(&a(&["x", "--bench", "m.obj", "o.csv"])), Some(Ok(BenchArgs { model: "m.obj".into(), out: Some("o.csv".into()), budget: 16.0, radius: 2.5, frames: BENCH_FRAMES, max_step: 1, caps: false })));
        let b = parse_bench_args(&a(&["x", "--bench", "m.obj", "--budget", "24", "o.csv"])).unwrap().unwrap();
        assert_eq!((b.budget, b.out.as_deref()), (24.0, Some("o.csv")));
        assert!(matches!(parse_bench_args(&a(&["x", "--bench", "m.obj", "--budget"])), Some(Err(_))));
        assert!(matches!(parse_bench_args(&a(&["x", "--bench", "m.obj", "--budget", "0.5"])), Some(Err(_))));
        let r = parse_bench_args(&a(&["x", "--bench", "m.obj", "--radius", "0.9"])).unwrap().unwrap();
        assert_eq!((r.radius, r.budget), (0.9, 16.0));
        let f = parse_bench_args(&a(&["x", "--bench", "m.obj", "--frames", "120"])).unwrap().unwrap();
        assert_eq!((f.frames, f.budget), (120, 16.0));
        for bad in ["0", "1", "2001", "abc", "-5"] {
            assert!(matches!(parse_bench_args(&a(&["x", "--bench", "m.obj", "--frames", bad])), Some(Err(_))), "{bad}");
        }
        assert!(matches!(parse_bench_args(&a(&["x", "--bench", "m.obj", "--frames"])), Some(Err(_))));
        let m = parse_bench_args(&a(&["x", "--bench", "m.obj", "--max-step", "3"])).unwrap().unwrap();
        assert_eq!((m.max_step, m.frames), (3, BENCH_FRAMES));
        for bad in ["0", "9", "x"] {
            assert!(matches!(parse_bench_args(&a(&["x", "--bench", "m.obj", "--max-step", bad])), Some(Err(_))), "{bad}");
        }
        assert!(matches!(parse_bench_args(&a(&["x", "--bench", "m.obj", "--radius", "0"])), Some(Err(_))));
        assert!(matches!(parse_bench_args(&a(&["x", "--bench", "m.obj", "--radius"])), Some(Err(_))));
        assert!(matches!(parse_bench_args(&a(&["x", "--bench"])), Some(Err(_))));
        assert!(matches!(parse_bench_args(&a(&["x", "--bench", "a", "b", "c"])), Some(Err(_))));
    }

    #[test]
    fn run_bench_six_modes_deterministic_columns() {
        // two curved quads of a cube-like corner
        let n = |x: f32, y: f32, z: f32| Vec3::new(x, y, z).normalize();
        let pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.2), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.2), Vec3::new(2.0, 0.0, 0.0), Vec3::new(2.0, 1.0, 0.2)];
        let nrm = vec![n(0.0, 0.0, 1.0), n(0.3, 0.0, 1.0), n(0.3, 0.3, 1.0), n(0.0, 0.3, 1.0), n(0.6, 0.0, 1.0), n(0.6, 0.3, 1.0)];
        let m = Mesh { pos, nrm, quads: vec![[0, 1, 2, 3], [1, 4, 5, 2]] };
        let strip = |csv: &str| csv.lines().map(|l| l.split(',').take(6).collect::<Vec<_>>().join(",")).collect::<Vec<_>>();
        let (a, b) = (run_bench(&m, 3), run_bench(&m, 3));
        assert_eq!(strip(&a), strip(&b));
        for key in ["A", "B", "C", "D", "E", "F"] {
            let rows = a.lines().filter(|l| l.starts_with(&format!("{key},"))).count();
            assert_eq!(rows, 3 + 2, "mode {key}");
        }
        assert!(a.starts_with(REPORT_HEADER));
        assert!(run_bench(&Mesh { pos: vec![], nrm: vec![], quads: vec![] }, 3).lines().count() == 1);
    }

    #[test]
    fn mode_a_constant_level() {
        let h = 0.5f32;
        let c: [Vec3; 8] = [Vec3::new(-h,-h,-h),Vec3::new(h,-h,-h),Vec3::new(h,h,-h),Vec3::new(-h,h,-h),Vec3::new(-h,-h,h),Vec3::new(h,-h,h),Vec3::new(h,h,h),Vec3::new(-h,h,h)];
        let quads = vec![[0u32,3,2,1],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[3,0,4,7]];
        let m = Mesh { pos: c.to_vec(), nrm: c.iter().map(|p| p.normalize()).collect(), quads };
        let m = crate::refine_mesh_to(m, BENCH_MIN_PATCHES);
        let path = bench_camera_path(BENCH_FRAMES, 0.866 * 2.5, Vec3::ZERO);
        let fr = bench_frames(&m, &path, BENCH_VIEWPORT);
        // mode A = distance LOD at 16 quads per cage quad: 4^2 = 16 sits exactly on level 2, and the eye distance spreads over
        // less than a factor 2, so floor(s - log2 d) is 2 for every patch in every frame (that is why A reports pop 0).
        for f in &fr {
            let lv = crate::distance_lod_levels(f, m.quads.len() as f64 * 16.0);
            assert!(lv.iter().all(|&l| l == 2), "levels {:?}", (lv.iter().min(), lv.iter().max()));
        }
    }

    #[test]
    fn budget_24_makes_mode_a_vary() {
        let h = 0.5f32;
        let c: [Vec3; 8] = [Vec3::new(-h, -h, -h), Vec3::new(h, -h, -h), Vec3::new(h, h, -h), Vec3::new(-h, h, -h), Vec3::new(-h, -h, h), Vec3::new(h, -h, h), Vec3::new(h, h, h), Vec3::new(-h, h, h)];
        let quads = vec![[0u32, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]];
        let m = crate::refine_mesh_to(Mesh { pos: c.to_vec(), nrm: c.iter().map(|p| p.normalize()).collect(), quads }, BENCH_MIN_PATCHES);
        let pop_a = |csv: &str| -> f64 { csv.lines().filter(|l| l.starts_with("A,") && !l.starts_with("A,mean") && !l.starts_with("A,p95")).filter_map(|l| l.split(',').nth(4)?.parse::<f64>().ok()).sum() };
        assert_eq!(pop_a(&run_bench_budget(&m, 20, 16.0)), 0.0);
        assert!(pop_a(&run_bench_budget(&m, 20, 24.0)) > 0.0);
    }

    #[test]
    fn pop_vis_ignores_entering_patches() {
        let info = crate::PatchSelfInfo { geom_err: 1.0, disp_max: 0.0, curvature: 0.1, uncertainty: 0, tile_state: 0, age_frames: 0 };
        let p = |imp: f32, d: f32| SagePatch { info, importance: imp, distance: d };
        // patch 0 visible in both frames and moves far -> level may change; patch 1 enters in frame 1 (importance 0 -> >0)
        let frames = vec![vec![p(1.0, 1.0), p(0.0, 1.0)], vec![p(1.0, 8.0), p(1.0, 1.0)]];
        let tabs = vec![vec![1.0f32; 6]; 2];
        let cfg = SageRunConfig { budget: 40.0, decay: 0.9, floor_frac: 0.4, px_per_unit: 400.0, min_px: 0.05, max_step: 1, hold_frames: 0 };
        let r = run_sage_path(SageMode::ImprovedLod, &frames, &tabs, &cfg);
        assert_eq!(r[0].pop_vis, 0.0);
        // pop counts the entering patch (0 -> level), pop_vis only patch 0
        assert!(r[1].pop >= r[1].pop_vis);
        assert!(r[1].pop_vis <= r[1].pop - 0.0);
        let entering = r[1].pop - r[1].pop_vis;
        assert!(entering > 0.0, "entering patch must be in pop but not in pop_vis: {r:?}");
    }

    #[test]
    fn bench_frames_px_hidden_zero_visible_positive_and_deterministic() {
        let m = quad_mesh(0.0, 1.0);
        let path = bench_camera_path(4, 3.0, Vec3::new(0.5, 0.5, 0.0));
        let (f, px) = bench_frames_px(&m, &path, BENCH_VIEWPORT);
        assert_eq!((f.len(), px.len()), (4, 4));
        for (fr, row) in f.iter().zip(&px) {
            assert_eq!(fr.len(), row.len());
            for (p, &s) in fr.iter().zip(row) {
                assert!(s.is_finite() && s >= 0.0);
                assert_eq!(p.importance > 0.0, s > 0.0, "size must be 0 exactly for hidden patches");
            }
        }
        assert!(px.iter().flatten().any(|&s| s > 0.0), "a quad in front of the camera must be visible in some frame");
        assert_eq!(bench_frames_px(&m, &path, BENCH_VIEWPORT).1, px);
        assert_eq!(bench_frames(&m, &path, BENCH_VIEWPORT).len(), 4);
    }

    #[test]
    fn err_px_scales_with_size_and_excludes_hidden() {
        let info = crate::PatchSelfInfo { geom_err: 1.0, disp_max: 0.0, curvature: 0.1, uncertainty: 0, tile_state: 0, age_frames: 0 };
        let p = |imp: f32| SagePatch { info, importance: imp, distance: 1.0 };
        let frames = vec![vec![p(1.0), p(1.0), p(0.0)]];
        let tabs = vec![vec![0.5f32; 6]; 3];
        let px = vec![vec![10.0f32, 30.0, 1000.0]];
        let cfg = SageRunConfig { budget: 3.0, decay: 0.9, floor_frac: 0.4, px_per_unit: 400.0, min_px: 0.05, max_step: 1, hold_frames: 0 };
        let r = crate::run_sage_path_px(SageMode::ImprovedLod, &frames, &tabs, &cfg, Some(&px));
        assert!((r[0].err_px_mean - 10.0).abs() < 1e-9, "{r:?}");
        assert!((r[0].err_px_max - 15.0).abs() < 1e-9);
        assert!(r[0].err_px_max >= r[0].err_px_mean);
        let none = crate::run_sage_path_px(SageMode::ImprovedLod, &frames, &tabs, &cfg, None);
        assert_eq!((none[0].err_px_mean, none[0].err_px_max), (0.0, 0.0));
    }

    #[test]
    fn default_radius_reproduces_run_bench_and_close_up_differs() {
        let n = |x: f32, y: f32, z: f32| Vec3::new(x, y, z).normalize();
        let pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.2), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.2)];
        let nrm = vec![n(0.0, 0.0, 1.0), n(0.3, 0.0, 1.0), n(0.3, 0.3, 1.0), n(0.0, 0.3, 1.0)];
        let m = Mesh { pos, nrm, quads: vec![[0, 1, 2, 3]] };
        // drop cpu_ms (column 6) which varies between runs
        let strip = |csv: String| csv.lines().map(|l| l.split(',').enumerate().filter(|(i, _)| *i != 6).map(|(_, c)| c).collect::<Vec<_>>().join(",")).collect::<Vec<_>>();
        assert_eq!(strip(run_bench(&m, 4)), strip(run_bench_cfg(&m, 4, BENCH_BUDGET_PER_QUAD, BENCH_RADIUS)));
        assert_ne!(strip(run_bench(&m, 4)), strip(run_bench_cfg(&m, 4, BENCH_BUDGET_PER_QUAD, 0.9)));
        // max_step 1 is the previous behaviour; 0 is clamped to 1; larger steps keep the row layout
        let base = strip(run_bench_cfg(&m, 4, BENCH_BUDGET_PER_QUAD, BENCH_RADIUS));
        assert_eq!(base, strip(run_bench_full(&m, 4, BENCH_BUDGET_PER_QUAD, BENCH_RADIUS, 1)));
        assert_eq!(base, strip(run_bench_full(&m, 4, BENCH_BUDGET_PER_QUAD, BENCH_RADIUS, 0)));
        assert_eq!(base.len(), run_bench_full(&m, 4, BENCH_BUDGET_PER_QUAD, BENCH_RADIUS, 8).lines().count());
    }

    #[test]
    fn builtin_models_are_deterministic_and_well_formed() {
        let parse = |t: &str| -> (Vec<Vec3>, Vec<Vec<usize>>) {
            let mut v = Vec::new();
            let mut f = Vec::new();
            for l in t.lines() {
                let w: Vec<&str> = l.split_whitespace().collect();
                if w[0] == "v" {
                    v.push(Vec3::new(w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse().unwrap()));
                } else {
                    f.push(w[1..].iter().map(|x| x.parse::<usize>().unwrap() - 1).collect());
                }
            }
            (v, f)
        };
        let (cv, cf) = parse(&bench_builtin_obj("cube").unwrap());
        assert_eq!((cv.len(), cf.len()), (8, 6));
        let (sv, sf) = parse(&bench_builtin_obj("sphere").unwrap());
        assert_eq!(sf.len(), 6 * 64);
        assert_eq!(sv.len(), 6 * 64 + 2); // closed quad mesh of genus 0: V = F + 2
        assert!(sv.iter().all(|p| (p.length() - 1.0).abs() < 1e-5));
        let (bv, bf) = parse(&bench_builtin_obj("bumpy").unwrap());
        assert_eq!(bf.len(), 384);
        assert!(bv.iter().all(|p| (0.92 - 1e-4..=1.08 + 1e-4).contains(&p.length())));
        assert!(bv.iter().any(|p| (p.length() - 1.0).abs() > 0.01));
        // outward winding on every face of every model
        for (v, f) in [(&cv, &cf), (&sv, &sf), (&bv, &bf)] {
            for q in f.iter() {
                let (p0, p1, p3) = (v[q[0]], v[q[1]], v[q[3]]);
                let c = (v[q[0]] + v[q[1]] + v[q[2]] + v[q[3]]) * 0.25;
                assert!((p1 - p0).cross(p3 - p0).dot(c) > 0.0);
            }
        }
        assert_eq!(bench_builtin_obj("bumpy"), bench_builtin_obj("bumpy"));
        assert_eq!(bench_builtin_obj("teapot"), None);
    }
}
