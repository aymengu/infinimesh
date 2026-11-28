//! Reproducible SAGE benchmark pieces (mission section 9): the fixed camera path every mode is replayed on.
//! Everything here is pure and deterministic (no RNG, no clock) so two runs see identical conditions.
#![allow(dead_code)]

use super::{SageFrameMetrics, SageMode};
use glam::Vec3;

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
}
