//! GPU stage timing (cull, draw) through a timestamp QuerySet, resolved into a ring of readback buffers that are mapped
//! without ever waiting (docs/DECISIONS.md). Pure helpers first; the GPU part is `GpuTimer`.
#![allow(dead_code)]

/// Number of readback slots: one being written, the others in flight or being read.
pub const RING: usize = 3;
/// Timestamp slots per frame: cull begin/end, draw begin/end.
pub const QUERIES: u32 = 4;

/// (write slot, read slot) for `frame` in a ring of `ring` slots (clamped to >= 2). The write slot cycles 0..ring; the read
/// slot is the oldest one (written ring-1 frames ago), so the two are never equal.
pub fn ring_slot(frame: u64, ring: usize) -> (usize, usize) {
    let r = ring.max(2) as u64;
    let w = (frame % r) as usize;
    (w, (w + 1) % r as usize)
}

/// (cull_ms, draw_ms) from the 4 resolved ticks [cull_begin, cull_end, draw_begin, draw_end]. None when any span is invalid.
pub fn stage_ms(t: [u64; 4], period_ns: f32) -> Option<(f64, f64)> {
    let c = super::ticks_to_ms(t[0], t[1], period_ns)?;
    let d = super::ticks_to_ms(t[2], t[3], period_ns)?;
    Some((c, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_slot_cycles_and_read_never_equals_write() {
        for ring in [2usize, 3, 4, 7] {
            let mut seen = vec![false; ring];
            for f in 0..(ring as u64 * 5) {
                let (w, r) = ring_slot(f, ring);
                assert!(w < ring && r < ring);
                assert_ne!(w, r, "ring {ring} frame {f}");
                assert_eq!(w, (f % ring as u64) as usize);
                seen[w] = true;
                // the slot read now is the one written ring-1 frames ago
                if f >= ring as u64 - 1 {
                    assert_eq!(r, ring_slot(f - (ring as u64 - 1), ring).0);
                }
            }
            assert!(seen.iter().all(|&s| s));
        }
        assert_eq!(ring_slot(5, 0), ring_slot(5, 2));
        assert_ne!(ring_slot(u64::MAX, 3).0, ring_slot(u64::MAX, 3).1);
    }

    #[test]
    fn stage_ms_cases() {
        let (c, d) = stage_ms([0, 1_000_000, 10, 2_000_010], 1.0).unwrap();
        assert!((c - 1.0).abs() < 1e-9 && (d - 2.0).abs() < 1e-9);
        assert_eq!(stage_ms([5, 1, 0, 9], 1.0), None);
        assert_eq!(stage_ms([0, 1, 9, 5], 1.0), None);
        assert_eq!(stage_ms([0, 1, 0, 1], f32::NAN), None);
    }
}
