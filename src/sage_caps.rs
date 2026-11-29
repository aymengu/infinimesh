//! SAGE caps path (key Y, default off). Each frame, for small meshes only, the CPU plans per-patch level caps from the cage
//! (`cage_patches_look` -> `allocate_levels_stable` -> `caps_from_levels`) and writes them into the cull `caps` buffer.
//! Off, over `SAGE_CAPS_MAX_PATCHES`, or an empty mesh: the buffer holds `CAP_NONE` everywhere (original cull, unchanged).
//! KNOWN LIMIT: neighbouring patches with different caps compute different edge levels for their shared edge, so cracks are
//! possible where the wanted level exceeds the lower cap. This is why the path is experimental and off by default.
use super::*;

/// Per-frame state of the caps path.
#[derive(Default)]
pub struct CapsState {
    cage: Option<(Mesh, Vec<PatchSelfInfo>)>,
    prev: Vec<u32>,
    last: Vec<u32>,
    written: bool,
}

impl CapsState {
    /// Forget everything tied to the current mesh (call when the mesh is replaced; the new caps buffer starts uncapped).
    pub fn reset(&mut self) {
        *self = CapsState::default();
    }

    /// HUD line of the caps path.
    pub fn hud(&self, enabled: bool, patch_count: usize) -> String {
        sage_caps_hud_line(enabled, &self.last, patch_count)
    }
}

/// Plans one frame: allocator levels (previous levels damp changes, budget `quad_budget` is a hard limit) and the cap words.
/// Returns `(levels, caps)`; `caps[i]` is `CAP_NONE` for patches that are not visible.
pub fn plan_caps(patches: &[SagePatch], prev: &[u32], quad_budget: f64, max_step: u32) -> (Vec<u32>, Vec<u32>) {
    let levels = allocate_levels_stable(prev, patches, quad_budget, max_step);
    let visible: Vec<bool> = patches.iter().map(|p| p.importance > 0.0).collect();
    let caps = caps_from_levels(&levels, &visible);
    (levels, caps)
}

/// What the caps buffer must hold: the plan when the path is active and the plan has one word per patch, else all `CAP_NONE`.
pub fn caps_to_write(enabled: bool, patch_count: usize, planned: Option<&[u32]>) -> Vec<u32> {
    match planned {
        Some(p) if enabled && patch_count <= SAGE_CAPS_MAX_PATCHES && p.len() == patch_count && patch_count > 0 => p.to_vec(),
        _ => caps::uncapped(patch_count as u32),
    }
}

/// One `(patch a, patch b)` pair (a < b) per undirected vertex-index edge shared by exactly two quads, sorted. Boundary edges
/// (one quad) and non-manifold edges (three or more quads) are skipped. Pure.
#[allow(dead_code)]
pub fn shared_edges(quads: &[[u32; 4]]) -> Vec<(u32, u32)> {
    let mut map: std::collections::BTreeMap<(u32, u32), Vec<u32>> = std::collections::BTreeMap::new();
    for (qi, q) in quads.iter().enumerate() {
        for k in 0..4 {
            let (a, b) = (q[k], q[(k + 1) % 4]);
            map.entry((a.min(b), a.max(b))).or_default().push(qi as u32);
        }
    }
    let mut out: Vec<(u32, u32)> = map.values().filter(|v| v.len() == 2 && v[0] != v[1]).map(|v| (v[0].min(v[1]), v[0].max(v[1]))).collect();
    out.sort_unstable();
    out
}

impl State {
    /// Called once per frame before the uniforms are written. Costs nothing while the path is off and was never on.
    pub(crate) fn update_sage_caps(&mut self, eye: Vec3, viewport_h: f32) {
        let pc = self.mesh.patch_count as usize;
        let active = self.sage_caps_on && pc > 0 && pc <= SAGE_CAPS_MAX_PATCHES;
        if !active {
            if self.sage_caps_st.written {
                let off = caps_to_write(false, pc, None);
                self.queue.write_buffer(&self.mesh.caps, 0, bytemuck::cast_slice(&off));
                let keep_cage = self.sage_caps_st.cage.take();
                self.sage_caps_st = CapsState { cage: keep_cage, ..CapsState::default() };
            }
            return;
        }
        if self.sage_caps_st.cage.is_none() {
            let m = Mesh { pos: self.mesh.cpu_pos.clone(), nrm: self.mesh.cpu_nrm.clone(), quads: self.mesh.cpu_quads.clone() };
            let infos = mesh_self_infos(&m);
            self.sage_caps_st.cage = Some((m, infos));
        }
        let patches = match &self.sage_caps_st.cage {
            Some((m, infos)) => cage_patches_look(m, infos, eye, self.cam.target, FOV_Y, viewport_h),
            None => return,
        };
        let (levels, caps) = plan_caps(&patches, &self.sage_caps_st.prev, QUAD_BUDGET, 1);
        let words = caps_to_write(true, pc, Some(&caps));
        self.queue.write_buffer(&self.mesh.caps, 0, bytemuck::cast_slice(&words));
        self.sage_caps_st.prev = levels;
        self.sage_caps_st.last = words;
        self.sage_caps_st.written = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patch(importance: f32, err: f32) -> SagePatch {
        SagePatch {
            info: PatchSelfInfo { geom_err: err, disp_max: 0.0, curvature: 0.5, uncertainty: 0, tile_state: 1, age_frames: 0 },
            importance,
            distance: 2.0,
        }
    }

    fn many(n: usize) -> Vec<SagePatch> {
        (0..n).map(|i| patch(if i % 7 == 0 { 0.0 } else { 0.2 + (i % 5) as f32 * 0.15 }, 0.1 + (i % 3) as f32)).collect()
    }

    #[test]
    fn plan_never_exceeds_the_budget() {
        let ps = many(200);
        for budget in [0.0, 50.0, 1_000.0, 30_000.0, QUAD_BUDGET] {
            let mut prev: Vec<u32> = Vec::new();
            for _ in 0..4 {
                let (levels, caps) = plan_caps(&ps, &prev, budget, 1);
                assert_eq!(levels.len(), ps.len());
                assert_eq!(caps.len(), ps.len());
                let floor = level_quads(0) * ps.len() as f64; // level 0 is the minimum a patch can get
                assert!(levels_quads(&levels) <= budget.max(floor) + 1e-6, "budget {budget}: {}", levels_quads(&levels));
                prev = levels;
            }
        }
    }

    #[test]
    fn hidden_patches_are_uncapped() {
        let ps = many(30);
        let (_, caps) = plan_caps(&ps, &[], QUAD_BUDGET, 1);
        for (p, c) in ps.iter().zip(&caps) {
            if p.importance <= 0.0 {
                assert_eq!(*c, caps::CAP_NONE);
            } else {
                assert!(*c <= SHADER_MAX_LEVEL as u32);
            }
        }
    }

    #[test]
    fn off_or_over_limit_or_mismatch_restores_all_cap_none() {
        let plan = vec![3u32; 10];
        assert_eq!(caps_to_write(true, 10, Some(&plan)), plan);
        for w in [caps_to_write(false, 10, Some(&plan)), caps_to_write(true, 10, None), caps_to_write(true, 9, Some(&plan)), caps_to_write(true, 0, Some(&[]))] {
            assert!(w.iter().all(|&c| c == caps::CAP_NONE) && !w.is_empty());
        }
        let big = vec![3u32; SAGE_CAPS_MAX_PATCHES + 1];
        assert!(caps_to_write(true, big.len(), Some(&big)).iter().all(|&c| c == caps::CAP_NONE));
    }

    #[test]
    fn shared_edges_cube_single_quad_and_fan() {
        let cube = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let e = shared_edges(&cube);
        assert_eq!(e.len(), 12);
        assert_eq!(e, shared_edges(&cube));
        assert!(e.windows(2).all(|w| w[0] < w[1]));
        assert!(shared_edges(&[[0, 1, 2, 3]]).is_empty());
        // three quads on edge (0,1): that edge is skipped, no other edge is shared
        assert!(shared_edges(&[[0, 1, 2, 3], [1, 0, 4, 5], [0, 1, 6, 7]]).is_empty());
    }

    #[test]
    fn look_at_target_matches_origin_version() {
        let m = Mesh {
            pos: vec![Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(-1.0, 1.0, 0.0)],
            nrm: vec![Vec3::Z; 4],
            quads: vec![[0, 1, 2, 3]],
        };
        let infos = mesh_self_infos(&m);
        let eye = Vec3::new(0.0, 0.0, 4.0);
        let a = cage_patches(&m, &infos, eye, FOV_Y, 800.0);
        let b = cage_patches_look(&m, &infos, eye, Vec3::ZERO, FOV_Y, 800.0);
        assert_eq!(a[0].importance, b[0].importance);
        // looking away from the quad makes it invisible
        let c = cage_patches_look(&m, &infos, eye, Vec3::new(0.0, 0.0, 9.0), FOV_Y, 800.0);
        assert_eq!(c[0].importance, 0.0);
    }
}
