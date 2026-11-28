//! Reproducible SAGE benchmark pieces (mission section 9): the fixed camera path every mode is replayed on.
//! Everything here is pure and deterministic (no RNG, no clock) so two runs see identical conditions.
#![allow(dead_code)]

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
}
