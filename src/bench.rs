//! Reproducible SAGE benchmark pieces (mission section 9): the fixed camera path every mode is replayed on.
//! Everything here is pure and deterministic (no RNG, no clock) so two runs see identical conditions.
#![allow(dead_code)]

use super::{mesh_self_infos, visual_importance, Mesh, SageFrameMetrics, SageMode, SagePatch};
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
    let (vw, vh) = (viewport.0 as f32, viewport.1 as f32);
    if viewport.0 == 0 || viewport.1 == 0 || mesh.quads.is_empty() {
        return Vec::new();
    }
    let infos = mesh_self_infos(mesh);
    let proj = Mat4::perspective_rh(BENCH_FOV, vw / vh, BENCH_NEAR, BENCH_FAR);
    let ok = |q: &[u32; 4]| q.iter().all(|&i| (i as usize) < mesh.pos.len() && (i as usize) < mesh.nrm.len());
    let mut prev: Vec<Option<(f32, f32)>> = vec![None; mesh.quads.len()];
    let mut frames = Vec::with_capacity(path.len());
    for cam in path {
        let vp = proj * Mat4::look_at_rh(cam.eye, cam.target, Vec3::Y);
        let mut cur: Vec<Option<(f32, f32)>> = vec![None; mesh.quads.len()];
        let mut frame = Vec::with_capacity(mesh.quads.len());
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
                }
            }
            frame.push(SagePatch { info, importance, distance });
        }
        prev = cur;
        frames.push(frame);
    }
    frames
}

/// Column header of `bench_report_csv`.
pub const REPORT_HEADER: &str = "mode,frame,quads,weighted_error,pop,cache_hit,cpu_ms,gpu_ms";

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
            "{},{},{},{},{},{},{},{}\n",
            r.mode.key(),
            r.frame,
            cell(r.quads, 0),
            cell(r.weighted_error, 6),
            cell(r.pop as f64, 6),
            cell(r.cache_hit as f64, 4),
            cell(r.cpu_ms, 4),
            r.gpu_ms.map(|g| cell(g, 4)).unwrap_or_default()
        );
    }
    for mode in SageMode::ALL {
        let rows: Vec<&SageFrameMetrics> = m.iter().filter(|r| r.mode == mode).collect();
        if rows.is_empty() {
            continue;
        }
        let cols: [(Vec<f64>, usize); 6] = [
            (rows.iter().map(|r| r.quads).collect(), 0),
            (rows.iter().map(|r| r.weighted_error).collect(), 6),
            (rows.iter().map(|r| r.pop as f64).collect(), 6),
            (rows.iter().map(|r| r.cache_hit as f64).collect(), 4),
            (rows.iter().map(|r| r.cpu_ms).collect(), 4),
            (rows.iter().filter_map(|r| r.gpu_ms).collect(), 4),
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
        let mk = |frame, quads, we, pop, ch, cpu, gpu| SageFrameMetrics { mode: SageMode::Original, frame, quads, weighted_error: we, pop, cache_hit: ch, cpu_ms: cpu, gpu_ms: gpu };
        let m = [mk(0, 100.0, 1.5, 0.0, 1.0, 2.0, None), mk(1, 200.0, 0.5, 0.25, 0.5, 4.0, Some(1.0))];
        let want = format!(
            "{REPORT_HEADER}\nA,0,100,1.500000,0.000000,1.0000,2.0000,\nA,1,200,0.500000,0.250000,0.5000,4.0000,1.0000\nA,mean,150,1.000000,0.125000,0.7500,3.0000,1.0000\nA,p95,200,1.500000,0.250000,1.0000,4.0000,1.0000\n"
        );
        assert_eq!(bench_report_csv(&m), want);
        // non-finite is empty, no gpu measurement gives empty gpu summary
        let bad = [mk(0, 1.0, f64::NAN, 0.0, 1.0, 1.0, None)];
        let csv = bench_report_csv(&bad);
        assert!(csv.contains("A,0,1,,0.000000,1.0000,1.0000,\n"), "{csv}");
        assert!(csv.contains("A,mean,1,,0.000000,1.0000,1.0000,\n"), "{csv}");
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
}
