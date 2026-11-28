//! Per-patch refinement caps (binding 15 of the cull bind group).
//! `CAP_NONE` means "no cap". The GPU helper `plmax` in cull.wgsl must equal `plmax` here.

/// Sentinel: patch is not capped, the global `lmax` applies.
pub const CAP_NONE: u32 = 0xFFFF_FFFF;

/// Effective maximum level of a patch: `min(lmax, cap)` (CPU mirror of the shader helper).
#[allow(dead_code)]
pub fn plmax(lmax: u32, cap: u32) -> u32 {
    lmax.min(cap)
}

/// Initial caps buffer contents for `patch_count` patches (all uncapped).
pub fn uncapped(patch_count: u32) -> Vec<u32> {
    vec![CAP_NONE; patch_count.max(1) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncapped_equals_lmax() {
        for l in [0, 1, 7, 14, 24] {
            assert_eq!(plmax(l, CAP_NONE), l);
        }
    }

    #[test]
    fn cap_three_gives_three() {
        assert_eq!(plmax(14, 3), 3);
        assert_eq!(plmax(2, 3), 2);
    }

    #[test]
    fn buffer_is_filled_and_never_empty() {
        assert!(uncapped(5).iter().all(|&c| c == CAP_NONE));
        assert_eq!(uncapped(5).len(), 5);
        assert_eq!(uncapped(0).len(), 1);
    }

    #[test]
    fn shader_declares_binding_15_once_and_helper_matches() {
        let cull = include_str!("cull.wgsl");
        assert_eq!(cull.matches("@binding(15)").count(), 1);
        assert!(cull.contains("return min(u32(u.cfg0.x), caps[pid]);"));
        assert!(!cull.contains("let lmax = u32(u.cfg0.x);"), "all lmax uses must go through plmax(pid)");
    }
}
