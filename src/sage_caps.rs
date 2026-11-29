//! SAGE caps path (key Y, default off). Each frame, for small meshes only, the CPU plans per-patch level caps from the cage
//! (`cage_patches_look` -> `allocate_levels_stable` -> `caps_from_levels`) and writes them into the cull `caps` buffer.
//! Off, over `SAGE_CAPS_MAX_PATCHES`, or an empty mesh: the buffer holds `CAP_NONE` everywhere (original cull, unchanged).
//! Neighbouring capped patches are made edge-consistent (`make_caps_edge_consistent`, caps only go down). Remaining limit: a
//! capped patch next to an uncapped (hidden) one can still differ on the shared edge. Experimental, off by default.
use super::*;

/// Per-frame state of the caps path.
#[derive(Default)]
pub struct CapsState {
    cage: Option<(Mesh, Vec<PatchSelfInfo>)>,
    prev: Vec<u32>,
    last: Vec<u32>,
    written: bool,
    edges: Vec<(u32, u32)>,
    mismatches: u32,
    /// Cap words vs the previous frame's; None on the first frame after (re)start.
    cache: Option<CapCacheStats>,
}

impl CapsState {
    /// Forget everything tied to the current mesh (call when the mesh is replaced; the new caps buffer starts uncapped).
    pub fn reset(&mut self) {
        *self = CapsState::default();
    }

    /// HUD line of the caps path.
    pub fn hud(&self, enabled: bool, patch_count: usize) -> String {
        let base = hud_with_mismatches(sage_caps_hud_line(enabled, &self.last, patch_count), enabled, patch_count, self.mismatches);
        hud_with_cache(base, enabled, patch_count, self.cache)
    }
}

/// Appends the edge-mismatch count to the caps HUD line while the path is active (`enabled`, within the patch limit).
pub fn hud_with_mismatches(base: String, enabled: bool, patch_count: usize, mismatches: u32) -> String {
    if enabled && patch_count > 0 && patch_count <= SAGE_CAPS_MAX_PATCHES {
        format!("{base}, edge mismatches {mismatches}")
    } else {
        base
    }
}

/// Appends `, cache NN%` (share of patches whose cap word equals the previous frame's, whole percent, rounded down) while the
/// path is active (`enabled`, within the patch limit) and a previous frame exists. A hit means an unchanged cull input, not skipped work.
pub fn hud_with_cache(base: String, enabled: bool, patch_count: usize, cache: Option<CapCacheStats>) -> String {
    match cache {
        Some(c) if enabled && patch_count > 0 && patch_count <= SAGE_CAPS_MAX_PATCHES => format!("{base}, cache {}%", (c.hit_rate() * 100.0).floor() as u32),
        _ => base,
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

/// Like `shared_edges`, plus the two (sorted) vertex indices of each shared edge: `(patch a, patch b, vertex lo, vertex hi)`.
/// Same edges in the same order as `shared_edges` (identical `(a, b)` sequence), so `out[i]` and `shared_edges(q)[i]` describe
/// the same edge. Pure.
#[allow(dead_code)]
pub fn shared_edges_with_verts(quads: &[[u32; 4]]) -> Vec<(u32, u32, u32, u32)> {
    let mut map: std::collections::BTreeMap<(u32, u32), Vec<u32>> = std::collections::BTreeMap::new();
    for (qi, q) in quads.iter().enumerate() {
        for k in 0..4 {
            let (a, b) = (q[k], q[(k + 1) % 4]);
            map.entry((a.min(b), a.max(b))).or_default().push(qi as u32);
        }
    }
    let mut out: Vec<(u32, u32, u32, u32)> =
        map.iter().filter(|(_, v)| v.len() == 2 && v[0] != v[1]).map(|(k, v)| (v[0].min(v[1]), v[0].max(v[1]), k.0, k.1)).collect();
    out.sort_unstable_by_key(|e| (e.0, e.1));
    out
}

/// Wanted level of every shared edge for one camera, CPU copy of `edge_n` + `lv_of` in src/cull.wgsl: both end points are
/// projected with `view_proj`; if either has `w < near_w` (the shader uses `4 * near`) the length falls back to the world length
/// x `proj_y` x 0.5 x viewport height / `near_w`, else it is the NDC distance x 0.5 x viewport. Then `wanted_edge_level(px, lod_px)`.
/// `edges[i] = (_, _, v0, v1)` as from `shared_edges_with_verts`; an out-of-range vertex gives level 0. Pure, never panics.
#[allow(dead_code)]
pub fn edge_wanted_levels(pos: &[Vec3], edges: &[(u32, u32, u32, u32)], view_proj: glam::Mat4, viewport: (f32, f32), proj_y: f32, near_w: f32, lod_px: f32) -> Vec<u32> {
    edges
        .iter()
        .map(|&(_, _, v0, v1)| {
            let (Some(&pa), Some(&pb)) = (pos.get(v0 as usize), pos.get(v1 as usize)) else { return 0 };
            let (a, b) = (view_proj * pa.extend(1.0), view_proj * pb.extend(1.0));
            let px = if a.w < near_w || b.w < near_w {
                (pa - pb).length() * proj_y * 0.5 * viewport.1 / near_w.max(1e-12)
            } else {
                let d = glam::Vec2::new(a.x / a.w - b.x / b.w, a.y / a.w - b.y / b.w) * 0.5 * glam::Vec2::new(viewport.0, viewport.1);
                d.length()
            };
            wanted_edge_level(px, lod_px)
        })
        .collect()
}

/// Makes caps agree across shared edges so both patches compute the same edge level (no cracks from different `capl`).
/// Patches joined by an edge whose two words are both capped (not `CAP_NONE`) form a region (union-find); every patch of a region
/// gets the lowest cap in it. Exact fixed point in O(n + e) (an earlier sweep version stopped after 64 sweeps and left
/// mismatches on large cages). Caps only ever go down, so the quad budget cannot be exceeded. `CAP_NONE` words are never touched
/// (a capped patch next to an uncapped one is NOT made consistent: the uncapped patch is not visible to the allocator). Edge pairs
/// with an out-of-range index are ignored. Returns the number of capped edges still mismatched (0 unless input is inconsistent).
/// Conservative: it flattens every capped region to its lowest cap. Pure, deterministic.
pub fn make_caps_edge_consistent(caps: &mut [u32], edges: &[(u32, u32)]) -> u32 {
    let n = caps.len();
    let ok = |a: u32, b: u32| (a as usize) < n && (b as usize) < n && a != b && caps[a as usize] != caps::CAP_NONE && caps[b as usize] != caps::CAP_NONE;
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    for &(a, b) in edges {
        if ok(a, b) {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb) as usize] = ra.min(rb);
            }
        }
    }
    let mut low = vec![caps::CAP_NONE; n];
    for i in 0..n {
        if caps[i] != caps::CAP_NONE {
            let r = find(&mut parent, i as u32) as usize;
            low[r] = low[r].min(caps[i]);
        }
    }
    for i in 0..n {
        if caps[i] != caps::CAP_NONE {
            let r = find(&mut parent, i as u32) as usize;
            caps[i] = low[r];
        }
    }
    count_mismatches(caps, edges)
}

/// Metrics of one planned frame, plain caps vs caps after `make_caps_edge_consistent`. Effective level of a patch =
/// `min(allocator level, cap)`; quads and weighted error are computed on those levels.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsFrameStats {
    pub quads_plain: f64,
    pub quads_consistent: f64,
    pub err_plain: f64,
    pub err_consistent: f64,
    pub mismatches_plain: u32,
    pub mismatches_consistent: u32,
    pub capped: u32,
    /// After `make_caps_edge_aware` with the frame's wanted edge levels.
    pub quads_aware: f64,
    pub err_aware: f64,
    /// Effective mismatches (`count_effective_mismatches`) left after the aware pass.
    pub mismatches_aware: u32,
    /// After `raise_plateaus` on the aware result (leftover budget spent on whole plateaus).
    pub quads_raised: f64,
    pub err_raised: f64,
    pub mismatches_raised: u32,
    /// After `raise_levels_with_caps` on the aware result (levels and caps lifted together within the budget).
    pub quads_lifted: f64,
    pub err_lifted: f64,
    pub mismatches_lifted: u32,
}

/// Edges whose two patches are both capped with different caps.
fn count_mismatches(caps: &[u32], edges: &[(u32, u32)]) -> u32 {
    edges
        .iter()
        .filter(|&&(a, b)| {
            let (ca, cb) = (caps.get(a as usize).copied(), caps.get(b as usize).copied());
            matches!((ca, cb), (Some(x), Some(y)) if x != caps::CAP_NONE && y != caps::CAP_NONE && x != y)
        })
        .count() as u32
}

/// Wanted level of one shared edge from its projected length: `ceil(log2(max(px_len / lod_px, 1)))`, the same formula as
/// `edge_n` (length / `cfg0.y`) followed by `lv_of` in src/cull.wgsl (without its `cap` clamp). Non-finite or non-positive
/// inputs give 0. Pure.
#[allow(dead_code)]
pub fn wanted_edge_level(px_len: f32, lod_px: f32) -> u32 {
    if !(px_len.is_finite() && lod_px.is_finite() && px_len > 0.0 && lod_px > 0.0) {
        return 0;
    }
    (px_len / lod_px).max(1.0).log2().ceil() as u32
}

/// Edges whose two patches are both capped and reach different effective edge levels, `min(wanted[i], cap)`. Edges where both
/// caps are at or above the wanted level agree and are not counted. `wanted[i]` belongs to `edges[i]`; a missing entry counts as
/// `u32::MAX` (no constraint from the view). Out-of-range patch indices are ignored. Pure.
#[allow(dead_code)]
pub fn count_effective_mismatches(caps: &[u32], edges: &[(u32, u32)], wanted: &[u32]) -> u32 {
    edges
        .iter()
        .enumerate()
        .filter(|&(i, &(a, b))| {
            let (ca, cb) = (caps.get(a as usize).copied(), caps.get(b as usize).copied());
            let w = wanted.get(i).copied().unwrap_or(u32::MAX);
            matches!((ca, cb), (Some(x), Some(y)) if x != caps::CAP_NONE && y != caps::CAP_NONE && x.min(w) != y.min(w))
        })
        .count() as u32
}

/// Edge-aware version of `make_caps_edge_consistent`: an edge is only equalised when its two capped patches reach different
/// effective edge levels, `min(wanted[i], cap)`. Then the higher cap is lowered to the lower one. Two caps that are both at or
/// above the wanted level stay as they are, so detail is kept where the view does not ask for more. Worklist to the exact fixed
/// point (every lowering re-queues the edges of that patch); caps only go down (to a value some neighbour already has), so the
/// quad budget cannot be exceeded and every result cap is >= the one of `make_caps_edge_consistent`. `CAP_NONE` words are never
/// touched; out-of-range indices are ignored; a missing `wanted[i]` means no view constraint (`u32::MAX`). Returns the effective
/// mismatches left (0 unless the input has self-loops). Pure, deterministic.
#[allow(dead_code)]
pub fn make_caps_edge_aware(caps: &mut [u32], edges: &[(u32, u32)], wanted: &[u32]) -> u32 {
    let n = caps.len();
    let valid = |a: u32, b: u32| (a as usize) < n && (b as usize) < n && a != b;
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, &(a, b)) in edges.iter().enumerate() {
        if valid(a, b) {
            adj[a as usize].push(i as u32);
            adj[b as usize].push(i as u32);
        }
    }
    let mut queue: Vec<u32> = (0..edges.len() as u32).rev().collect();
    while let Some(i) = queue.pop() {
        let (a, b) = edges[i as usize];
        if !valid(a, b) || caps[a as usize] == caps::CAP_NONE || caps[b as usize] == caps::CAP_NONE {
            continue;
        }
        let w = wanted.get(i as usize).copied().unwrap_or(u32::MAX);
        let (ca, cb) = (caps[a as usize], caps[b as usize]);
        if ca.min(w) == cb.min(w) {
            continue;
        }
        let (hi, lo_cap) = if ca > cb { (a, cb) } else { (b, ca) };
        caps[hi as usize] = lo_cap;
        queue.extend(adj[hi as usize].iter().copied());
    }
    count_effective_mismatches(caps, edges, wanted)
}

/// Raisable plateaus: groups of capped patches with the same cap, connected by shared edges whose wanted level exceeds that cap
/// (those edges are where the cap binds, so raising only part of a group would create an effective mismatch). A group is
/// returned only if every member has allocator level > cap (there is something to gain). Members are sorted, groups are ordered
/// by their lowest member, so the result is deterministic. `CAP_NONE` patches and out-of-range edge ends are ignored; a missing
/// `wanted[i]` means no view constraint (the edge never binds). Pure.
#[allow(dead_code)]
pub fn cap_plateaus(caps: &[u32], levels: &[u32], edges: &[(u32, u32)], wanted: &[u32]) -> Vec<Vec<u32>> {
    let n = caps.len().min(levels.len());
    let capped = |i: u32| (i as usize) < n && caps[i as usize] != caps::CAP_NONE;
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    for (i, &(a, b)) in edges.iter().enumerate() {
        if a != b && capped(a) && capped(b) && caps[a as usize] == caps[b as usize] && wanted.get(i).is_some_and(|&w| w > caps[a as usize]) {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb) as usize] = ra.min(rb);
            }
        }
    }
    let mut groups: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    for i in 0..n as u32 {
        if capped(i) {
            let r = find(&mut parent, i);
            groups.entry(r).or_default().push(i);
        }
    }
    let mut out: Vec<Vec<u32>> = groups.into_values().filter(|g| g.iter().all(|&i| levels[i as usize] > caps[i as usize])).collect();
    out.sort_by_key(|g| g[0]);
    out
}

/// Spends leftover quad budget after an edge pass by raising whole plateaus (`cap_plateaus`) by one level at a time. Raising a
/// whole plateau keeps the effective edge levels equal across its binding edges, so an input with 0 effective mismatches
/// stays at 0. Per step: cost = sum of `level_quads(cap + 1) - level_quads(cap)` over the members, benefit = sum of
/// `importance * (geom_err(cap) - geom_err(cap + 1))`; the raise with the highest benefit per quad that still fits
/// `budget` wins (ties: lowest first member), raises with benefit <= 0 are skipped. Effective quads = `level_quads(min(level,
/// cap))` over all patches (`CAP_NONE` = level). Nothing is raised if the input already exceeds `budget`. At most `max_raises`
/// steps; every step recomputes the plateaus, O(n) each, so this is a bench/experiment pass, not yet a per-frame one for 50k
/// patches. Returns the number of raises. Pure, deterministic.
#[allow(dead_code)]
pub fn raise_plateaus(caps: &mut [u32], levels: &[u32], patches: &[SagePatch], edges: &[(u32, u32)], wanted: &[u32], budget: f64, max_raises: u32) -> u32 {
    let n = caps.len().min(levels.len()).min(patches.len());
    let eff = |caps: &[u32]| -> f64 { (0..n).map(|i| level_quads(levels[i].min(caps[i]))).sum() };
    let mut quads = eff(caps);
    let mut done = 0;
    while done < max_raises {
        let mut best: Option<(f64, usize)> = None;
        let groups = cap_plateaus(&caps[..n], &levels[..n], edges, wanted);
        for (gi, g) in groups.iter().enumerate() {
            let (mut cost, mut benefit) = (0.0f64, 0.0f64);
            for &i in g {
                let i = i as usize;
                let c = caps[i];
                cost += level_quads(c + 1) - level_quads(c);
                let w = if patches[i].importance.is_finite() { patches[i].importance.max(0.0) as f64 } else { 0.0 };
                benefit += w * (geom_err_at_level(&patches[i].info, c) as f64 - geom_err_at_level(&patches[i].info, c + 1) as f64);
            }
            if benefit <= 0.0 || cost <= 0.0 || quads + cost > budget {
                continue;
            }
            let ratio = benefit / cost;
            if best.is_none_or(|(r, _)| ratio > r) {
                best = Some((ratio, gi));
            }
        }
        let Some((_, gi)) = best else { break };
        for &i in &groups[gi] {
            let c = caps[i as usize];
            quads += level_quads(c + 1) - level_quads(c);
            caps[i as usize] = c + 1;
        }
        done += 1;
    }
    done
}

/// How much of the cap buffer stayed the same between two frames. A hit = the cap word is identical (the cull input did not
/// change; this says nothing about work saved). Changes are classified only by what the words show: `entered` (was `CAP_NONE`,
/// now capped), `left` (reverse), `raised` / `lowered` (both capped, different). Reasons such as camera motion or sculpting are
/// not visible here and are not claimed.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapCacheStats {
    pub hits: u32,
    pub entered: u32,
    pub left: u32,
    pub raised: u32,
    pub lowered: u32,
    pub total: u32,
}

impl CapCacheStats {
    /// `hits / total`; 1.0 when there are no patches.
    #[allow(dead_code)]
    pub fn hit_rate(&self) -> f64 {
        if self.total == 0 { 1.0 } else { self.hits as f64 / self.total as f64 }
    }
}

/// Compares the cap words of the previous and the current frame. Patches are matched by index over the longer of the two slices;
/// a missing word counts as `CAP_NONE`, so extra capped patches count as `entered` (or `left` when only `prev` has them) and
/// extra uncapped ones as hits. Never panics. Pure.
#[allow(dead_code)]
pub fn cap_cache_stats(prev: &[u32], now: &[u32]) -> CapCacheStats {
    let n = prev.len().max(now.len());
    let mut s = CapCacheStats { total: n as u32, ..Default::default() };
    for i in 0..n {
        let (a, b) = (prev.get(i).copied().unwrap_or(caps::CAP_NONE), now.get(i).copied().unwrap_or(caps::CAP_NONE));
        match (a == caps::CAP_NONE, b == caps::CAP_NONE) {
            (true, true) => s.hits += 1,
            (true, false) => s.entered += 1,
            (false, true) => s.left += 1,
            (false, false) if a == b => s.hits += 1,
            (false, false) if b > a => s.raised += 1,
            (false, false) => s.lowered += 1,
        }
    }
    s
}

/// Plans a frame like `State::update_sage_caps` and measures it. Returns the stats and the new allocator levels (feed them back
/// as `prev`). Deterministic; no GPU.
#[allow(dead_code)]
pub fn caps_frame_stats(patches: &[SagePatch], prev: &[u32], budget: f64, edges: &[(u32, u32)], wanted: &[u32]) -> (CapsFrameStats, Vec<u32>) {
    let (st, levels, _) = caps_frame_stats_full(patches, prev, budget, edges, wanted);
    (st, levels)
}

/// `caps_frame_stats` that also returns the plain cap words of the frame (before any edge pass), e.g. to feed `cap_cache_stats`.
#[allow(dead_code)]
pub fn caps_frame_stats_full(patches: &[SagePatch], prev: &[u32], budget: f64, edges: &[(u32, u32)], wanted: &[u32]) -> (CapsFrameStats, Vec<u32>, Vec<u32>) {
    let (levels, plain) = plan_caps(patches, prev, budget, 1);
    let mut cons = plain.clone();
    make_caps_edge_consistent(&mut cons, edges);
    let mut aware = plain.clone();
    let mismatches_aware = make_caps_edge_aware(&mut aware, edges, wanted);
    let mut raised = aware.clone();
    raise_plateaus(&mut raised, &levels, patches, edges, wanted, budget, 20 * levels.len() as u32 + 20);
    let mismatches_raised = count_effective_mismatches(&raised, edges, wanted);
    let (mut lifted, mut lifted_levels) = (aware.clone(), levels.clone());
    raise_levels_with_caps(&mut lifted, &mut lifted_levels, patches, edges, wanted, budget, (20 * levels.len() as u32 + 20).min(256));
    let mismatches_lifted = count_effective_mismatches(&lifted, edges, wanted);
    let el: Vec<u32> = lifted_levels.iter().zip(&lifted).map(|(&l, &c)| l.min(c)).collect();
    let eff = |caps: &[u32]| -> Vec<u32> { levels.iter().zip(caps).map(|(&l, &c)| l.min(c)).collect() };
    let (ep, ec, ea, er) = (eff(&plain), eff(&cons), eff(&aware), eff(&raised));
    let stats = CapsFrameStats {
        quads_plain: levels_quads(&ep),
        quads_consistent: levels_quads(&ec),
        err_plain: weighted_error(patches, &ep),
        err_consistent: weighted_error(patches, &ec),
        mismatches_plain: count_mismatches(&plain, edges),
        mismatches_consistent: count_mismatches(&cons, edges),
        capped: plain.iter().filter(|&&c| c != caps::CAP_NONE).count() as u32,
        quads_aware: levels_quads(&ea),
        err_aware: weighted_error(patches, &ea),
        mismatches_aware,
        quads_raised: levels_quads(&er),
        err_raised: weighted_error(patches, &er),
        mismatches_raised,
        quads_lifted: levels_quads(&el),
        err_lifted: weighted_error(patches, &el),
        mismatches_lifted,
    };
    (stats, levels, plain)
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
                let keep = (self.sage_caps_st.cage.take(), std::mem::take(&mut self.sage_caps_st.edges));
                self.sage_caps_st = CapsState { cage: keep.0, edges: keep.1, ..CapsState::default() };
            }
            return;
        }
        if self.sage_caps_st.cage.is_none() {
            let m = Mesh { pos: self.mesh.cpu_pos.clone(), nrm: self.mesh.cpu_nrm.clone(), quads: self.mesh.cpu_quads.clone() };
            let infos = mesh_self_infos(&m);
            self.sage_caps_st.edges = shared_edges(&m.quads);
            self.sage_caps_st.cage = Some((m, infos));
        }
        let patches = match &self.sage_caps_st.cage {
            Some((m, infos)) => cage_patches_look(m, infos, eye, self.cam.target, FOV_Y, viewport_h),
            None => return,
        };
        let (levels, mut caps) = plan_caps(&patches, &self.sage_caps_st.prev, QUAD_BUDGET, 1);
        // caps only go down here, so the budget still holds; shared edges then get equal edge levels
        self.sage_caps_st.mismatches = make_caps_edge_consistent(&mut caps, &self.sage_caps_st.edges);
        let words = caps_to_write(true, pc, Some(&caps));
        self.queue.write_buffer(&self.mesh.caps, 0, bytemuck::cast_slice(&words));
        self.sage_caps_st.cache = if self.sage_caps_st.written { Some(cap_cache_stats(&self.sage_caps_st.last, &words)) } else { None };
        self.sage_caps_st.prev = levels;
        self.sage_caps_st.last = words;
        self.sage_caps_st.written = true;
    }
}

/// Cost and benefit of lifting a whole plateau (`group` = patch indices) by one level: every member's cap becomes `cap + 1`
/// and its allocator level becomes `max(level, cap + 1)`. The effective level is `min(level, cap)` (`CAP_NONE` = level), so
/// cost = sum of `level_quads(new_eff) - level_quads(old_eff)` and benefit = sum of `importance * (err(old_eff) - err(new_eff))`
/// with `geom_err_at_level`. NaN or negative importance counts 0; indices out of range are skipped. Pure.
#[allow(dead_code)]
pub fn plateau_lift_cost_benefit(group: &[u32], caps: &[u32], levels: &[u32], patches: &[SagePatch]) -> (f64, f64) {
    let (mut cost, mut benefit) = (0.0f64, 0.0f64);
    for &i in group {
        let i = i as usize;
        if i >= caps.len() || i >= levels.len() || i >= patches.len() || caps[i] == caps::CAP_NONE {
            continue;
        }
        let (c, l) = (caps[i], levels[i]);
        let old = l.min(c);
        let new = l.max(c.saturating_add(1)).min(c.saturating_add(1));
        cost += level_quads(new) - level_quads(old);
        let w = if patches[i].importance.is_finite() { patches[i].importance.max(0.0) as f64 } else { 0.0 };
        benefit += w * (geom_err_at_level(&patches[i].info, old) as f64 - geom_err_at_level(&patches[i].info, new) as f64);
    }
    (cost, benefit)
}

/// Like `raise_plateaus` but lifts allocator LEVELS together with caps, so plateaus whose members sit at `level == cap` (every
/// plateau the allocator produces, see DECISIONS 2026-11-29) can use the budget the edge pass freed. Plateaus come from
/// `cap_plateaus` with headroom ignored; one step lifts the best benefit-per-quad plateau (`plateau_lift_cost_benefit`, ties:
/// lowest first member) by one: `cap += 1`, `level = max(level, cap + 1)`, if effective quads (`level_quads(min(level, cap))`
/// over all patches, `CAP_NONE` = level) stay <= `budget`. Binding edges only join plateaus with `wanted > cap`, so a lifted
/// cap never passes the view's wanted level and an input with 0 effective mismatches stays at 0. Nothing is lifted if the input
/// already exceeds `budget`. At most `max_raises` steps, O(n) each: a bench pass, not a per-frame one. Returns the lift count.
/// Pure, deterministic.
#[allow(dead_code)]
pub fn raise_levels_with_caps(caps: &mut [u32], levels: &mut [u32], patches: &[SagePatch], edges: &[(u32, u32)], wanted: &[u32], budget: f64, max_raises: u32) -> u32 {
    let n = caps.len().min(levels.len()).min(patches.len());
    let eff = |caps: &[u32], levels: &[u32]| -> f64 { (0..n).map(|i| level_quads(levels[i].min(caps[i]))).sum() };
    let mut quads = eff(caps, levels);
    let mut done = 0;
    while done < max_raises {
        let unbounded = vec![u32::MAX; n];
        let groups = cap_plateaus(&caps[..n], &unbounded, edges, wanted);
        let mut best: Option<(f64, usize)> = None;
        for (gi, g) in groups.iter().enumerate() {
            let (cost, benefit) = plateau_lift_cost_benefit(g, &caps[..n], &levels[..n], patches);
            if benefit <= 0.0 || cost <= 0.0 || quads + cost > budget {
                continue;
            }
            let ratio = benefit / cost;
            if best.is_none_or(|(r, _)| ratio > r) {
                best = Some((ratio, gi));
            }
        }
        let Some((_, gi)) = best else { break };
        let (cost, _) = plateau_lift_cost_benefit(&groups[gi], &caps[..n], &levels[..n], patches);
        for &i in &groups[gi] {
            let i = i as usize;
            caps[i] += 1;
            levels[i] = levels[i].max(caps[i]);
        }
        quads += cost;
        done += 1;
    }
    done
}

/// Source-data flags of a [`DescriptorExt`] (bit set).
pub const SOURCE_CAGE: u8 = 1;
pub const SOURCE_TILE: u8 = 2;
pub const SOURCE_RECOVERABLE: u8 = 4;

/// Extra per-patch geometry-intelligence descriptor packed in one `u32` (w3).
/// Layout (LSB first): importance u8 | level u8 | source flags u8 | confidence u8.
/// importance/confidence are quantised to 8 bits over 0..1 (round-trip error <= 1/510).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DescriptorExt {
    pub importance: f32,
    pub level: u8,
    pub source: u8,
    pub confidence: f32,
}

fn q8(v: f32) -> u32 {
    if v.is_nan() { 0 } else { (v.clamp(0.0, 1.0) * 255.0).round() as u32 }
}

pub fn pack_descriptor_ext(d: &DescriptorExt) -> u32 {
    q8(d.importance) | (d.level as u32) << 8 | (d.source as u32) << 16 | q8(d.confidence) << 24
}

pub fn unpack_descriptor_ext(w: u32) -> DescriptorExt {
    DescriptorExt {
        importance: (w & 255) as f32 / 255.0,
        level: (w >> 8 & 255) as u8,
        source: (w >> 16 & 255) as u8,
        confidence: (w >> 24) as f32 / 255.0,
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
    fn edge_consistent_caps_cube_and_budget() {
        let cube = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let edges = shared_edges(&cube);
        let mut seed = 12345u32;
        let mut r = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % 12
        };
        for _ in 0..50 {
            let before: Vec<u32> = (0..6).map(|_| r()).collect();
            let mut caps = before.clone();
            assert_eq!(make_caps_edge_consistent(&mut caps, &edges), 0);
            assert!(edges.iter().all(|&(a, b)| caps[a as usize] == caps[b as usize]));
            assert!(caps.iter().zip(&before).all(|(c, b)| c <= b), "caps only go down");
            assert!(levels_quads(&caps) <= levels_quads(&before));
        }
    }

    #[test]
    fn edge_consistent_leaves_uncapped_and_bad_edges_alone() {
        let mut caps = vec![3, caps::CAP_NONE, 5, 9];
        let left = make_caps_edge_consistent(&mut caps, &[(0, 1), (1, 2), (2, 9), (3, 3), (0, 2)]);
        assert_eq!(caps, vec![3, caps::CAP_NONE, 3, 9]);
        assert_eq!(left, 0);
        let mut chain = vec![9, 8, 7, 6, 5, 4];
        assert_eq!(make_caps_edge_consistent(&mut chain, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]), 0);
        assert_eq!(chain, vec![4; 6]);
    }

    #[test]
    fn hud_mismatch_suffix_only_when_active() {
        assert_eq!(hud_with_mismatches("x".into(), true, 10, 2), "x, edge mismatches 2");
        assert_eq!(hud_with_mismatches("x".into(), false, 10, 2), "x");
        assert_eq!(hud_with_mismatches("x".into(), true, SAGE_CAPS_MAX_PATCHES + 1, 2), "x");
    }

    #[test]
    fn caps_frame_stats_consistent_never_costs_more_quads() {
        let cube = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let edges = shared_edges(&cube);
        let ps: Vec<SagePatch> = (0..6).map(|i| patch(0.1 + 0.15 * i as f32, 0.2 + i as f32)).collect();
        let wanted: Vec<u32> = (0..edges.len() as u32).map(|i| i % 4).collect();
        let (a, la) = caps_frame_stats(&ps, &[], 5_000.0, &edges, &wanted);
        let (b, lb) = caps_frame_stats(&ps, &[], 5_000.0, &edges, &wanted);
        assert_eq!((a, &la), (b, &lb));
        assert!(a.quads_consistent <= a.quads_plain + 1e-9);
        assert_eq!(a.mismatches_consistent, 0);
        assert_eq!(a.mismatches_aware, 0);
        assert!(a.quads_aware + 1e-9 >= a.quads_consistent && a.quads_aware <= a.quads_plain + 1e-9);
        assert!(a.err_aware <= a.err_consistent + 1e-9);
        assert_eq!(a.mismatches_raised, 0);
        assert!(a.err_raised <= a.err_aware + 1e-9);
        assert_eq!(a.mismatches_lifted, 0);
        assert!(a.err_lifted <= a.err_aware + 1e-9);
        assert!(a.quads_lifted <= a.quads_plain.max(5_000.0) + 1e-9);
        assert!(a.quads_raised >= a.quads_aware - 1e-9 && a.quads_raised <= a.quads_plain.max(5_000.0) + 1e-9);
        assert!(a.err_consistent + 1e-12 >= a.err_plain);
        assert_eq!(a.capped, 6);
        let (c, _) = caps_frame_stats(&ps, &la, 5_000.0, &edges, &wanted);
        assert_eq!(c.mismatches_consistent, 0);
    }

    #[test]
    fn edge_consistent_long_chain_reaches_fixed_point() {
        let n = 5000u32;
        let mut caps: Vec<u32> = (0..n).map(|i| 3 + (i % 7)).collect();
        caps[(n - 1) as usize] = 2;
        let edges: Vec<(u32, u32)> = (0..n - 1).map(|i| (i, i + 1)).collect();
        assert_eq!(make_caps_edge_consistent(&mut caps, &edges), 0);
        assert!(caps.iter().all(|&c| c == 2));
    }

    #[test]
    fn wanted_edge_level_matches_lv_of() {
        assert_eq!(wanted_edge_level(1.0, 1.0), 0);
        assert_eq!(wanted_edge_level(2.0, 1.0), 1);
        assert_eq!(wanted_edge_level(3.0, 1.0), 2);
        assert_eq!(wanted_edge_level(0.1, 1.0), 0);
        assert_eq!(wanted_edge_level(64.0, 2.0), 5);
        assert_eq!(wanted_edge_level(f32::NAN, 1.0), 0);
        assert_eq!(wanted_edge_level(5.0, 0.0), 0);
    }

    #[test]
    fn effective_mismatches_follow_the_wanted_level() {
        let edges = [(0, 1)];
        assert_eq!(count_effective_mismatches(&[3, 3], &edges, &[9]), 0);
        assert_eq!(count_effective_mismatches(&[5, 7], &edges, &[4]), 0);
        assert_eq!(count_effective_mismatches(&[3, 7], &edges, &[4]), 1);
        assert_eq!(count_effective_mismatches(&[3, caps::CAP_NONE], &edges, &[4]), 0);
        assert_eq!(count_effective_mismatches(&[3, 7], &edges, &[]), 1);
        assert_eq!(count_effective_mismatches(&[3, 7], &[(0, 9)], &[4]), 0);
    }

    #[test]
    fn edge_aware_keeps_detail_where_wanted_is_low() {
        let edges = [(0, 1), (1, 2)];
        let mut c = [5, 7, 9];
        assert_eq!(make_caps_edge_aware(&mut c, &edges, &[3, 3]), 0);
        assert_eq!(c, [5, 7, 9], "all caps above wanted: nothing to do");
        let mut c = [2, 7, 9];
        assert_eq!(make_caps_edge_aware(&mut c, &edges, &[3, 3]), 0);
        assert_eq!(c, [2, 2, 2], "cap below wanted spreads");
        let mut c = [5, 7, 9];
        assert_eq!(make_caps_edge_aware(&mut c, &edges, &[0, 0]), 0);
        assert_eq!(c, [5, 7, 9], "wanted 0 changes nothing");
        let mut c = [3, caps::CAP_NONE, 1];
        make_caps_edge_aware(&mut c, &edges, &[9, 9]);
        assert_eq!(c, [3, caps::CAP_NONE, 1]);
    }

    #[test]
    fn edge_aware_vs_consistent_on_cube_and_chain() {
        let cube = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let edges = shared_edges(&cube);
        for seed in 0..40u32 {
            let caps0: Vec<u32> = (0..6).map(|i| (seed.wrapping_mul(7) + i * 5) % 6).collect();
            let wanted: Vec<u32> = (0..edges.len() as u32).map(|i| (seed + i * 3) % 6).collect();
            let (mut aware, mut cons) = (caps0.clone(), caps0.clone());
            assert_eq!(make_caps_edge_aware(&mut aware, &edges, &wanted), 0);
            make_caps_edge_consistent(&mut cons, &edges);
            for i in 0..6 {
                assert!(aware[i] <= caps0[i] && aware[i] >= cons[i], "seed {seed} patch {i}");
            }
        }
        let n = 5000u32;
        let mut c: Vec<u32> = (0..n).map(|i| 3 + (i % 7)).collect();
        c[(n - 1) as usize] = 2;
        let chain: Vec<(u32, u32)> = (0..n - 1).map(|i| (i, i + 1)).collect();
        assert_eq!(make_caps_edge_aware(&mut c, &chain, &vec![8; chain.len()]), 0);
        assert!(c.iter().all(|&x| x == 2));
    }

    #[test]
    fn edge_wanted_levels_double_length_adds_one_level() {
        let quads = [[0u32, 1, 2, 3], [1, 4, 5, 2]];
        let ev = shared_edges_with_verts(&quads);
        let pairs: Vec<(u32, u32)> = ev.iter().map(|e| (e.0, e.1)).collect();
        assert_eq!(pairs, shared_edges(&quads));
        assert_eq!(ev, vec![(0, 1, 1, 2)]);
        let (proj_y, vp_size) = (1.0 / (0.9f32 * 0.5).tan(), (1280.0f32, 720.0f32));
        let proj = glam::Mat4::perspective_rh(0.9, vp_size.0 / vp_size.1, 0.01, 1.0e5);
        let vp = proj * glam::Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let pos = [Vec3::ZERO, Vec3::X, Vec3::new(2.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0), Vec3::ZERO, Vec3::ZERO];
        let short = [(0, 1, 0, 1)];
        let long = [(0, 1, 0, 2)];
        let a = edge_wanted_levels(&pos, &short, vp, vp_size, proj_y, 0.04, 40.0);
        let b = edge_wanted_levels(&pos, &long, vp, vp_size, proj_y, 0.04, 40.0);
        assert_eq!((a[0], b[0]), (2, 3));
        assert!(edge_wanted_levels(&pos, &[(0, 1, 0, 99)], vp, vp_size, proj_y, 0.04, 40.0) == vec![0]);
    }

    #[test]
    fn edge_wanted_levels_near_plane_fallback_is_finite() {
        let proj = glam::Mat4::perspective_rh(0.9, 1.7, 0.01, 1.0e5);
        let vp = proj * glam::Mat4::look_at_rh(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
        let pos = [Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, -0.001)];
        let l = edge_wanted_levels(&pos, &[(0, 1, 0, 1)], vp, (1280.0, 720.0), 2.07, 0.04, 40.0);
        assert_eq!(l.len(), 1);
        assert!(l[0] < 64);
    }

    #[test]
    fn plateaus_group_equal_caps_over_binding_edges() {
        let edges = [(0, 1), (1, 2), (3, 4)];
        // 0-1 equal cap 2 and wanted 5 > 2 -> joined; 1-2 differ -> not joined; 3-4 equal cap 4 but wanted 3 <= 4 -> not joined
        let caps = [2, 2, 3, 4, 4, caps::CAP_NONE];
        let levels = [6, 6, 6, 6, 6, 6];
        let g = cap_plateaus(&caps, &levels, &edges, &[5, 5, 3]);
        assert_eq!(g, vec![vec![0, 1], vec![2], vec![3], vec![4]]);
        assert_eq!(cap_plateaus(&caps, &levels, &edges, &[5, 5, 3]), g, "deterministic");
    }

    #[test]
    fn plateaus_need_headroom_and_skip_uncapped() {
        let edges = [(0, 1)];
        let g = cap_plateaus(&[2, 2], &[2, 6], &edges, &[9]);
        assert!(g.is_empty(), "one member already at its level: whole plateau not raisable");
        assert_eq!(cap_plateaus(&[2, 2], &[6, 6], &edges, &[]), vec![vec![0], vec![1]], "missing wanted never binds");
        assert!(cap_plateaus(&[caps::CAP_NONE], &[6], &[(0, 7)], &[1]).is_empty());
    }

    fn sphere_like(n: usize) -> (Vec<SagePatch>, Vec<(u32, u32)>) {
        let ps: Vec<SagePatch> = (0..n).map(|i| patch(0.2 + 0.1 * (i % 5) as f32, 0.5 + (i % 3) as f32)).collect();
        let edges: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, (i + 1) % n as u32)).collect();
        (ps, edges)
    }

    #[test]
    fn raise_plateaus_respects_budget_and_keeps_zero_mismatches() {
        let (ps, edges) = sphere_like(12);
        let levels = vec![5u32; 12];
        let wanted = vec![9u32; 12];
        for budget in [12.0 * 16.0, 12.0 * 64.0 + 100.0, 12.0 * 256.0, 1.0e9] {
            let mut caps = vec![2u32; 12];
            let before = weighted_error(&ps, &levels.iter().zip(&caps).map(|(&l, &c)| l.min(c)).collect::<Vec<_>>());
            raise_plateaus(&mut caps, &levels, &ps, &edges, &wanted, budget, 1000);
            let eff: Vec<u32> = levels.iter().zip(&caps).map(|(&l, &c)| l.min(c)).collect();
            assert!(levels_quads(&eff) <= budget.max(12.0 * 16.0) + 1e-9, "budget {budget}");
            assert!(weighted_error(&ps, &eff) <= before + 1e-12);
            assert_eq!(count_effective_mismatches(&caps, &edges, &wanted), 0);
            assert!(caps.iter().zip(&levels).all(|(&c, &l)| c <= l));
        }
    }

    #[test]
    fn raise_plateaus_noop_without_room_and_deterministic() {
        let (ps, edges) = sphere_like(6);
        let levels = vec![5u32; 6];
        let mut caps = vec![3u32; 6];
        assert_eq!(raise_plateaus(&mut caps, &levels, &ps, &edges, &vec![9; 6], 6.0 * 64.0, 100), 0, "budget already used");
        assert_eq!(caps, vec![3; 6]);
        let (mut a, mut b) = (vec![2u32; 6], vec![2u32; 6]);
        let ra = raise_plateaus(&mut a, &levels, &ps, &edges, &vec![9; 6], 1.0e9, 100);
        let rb = raise_plateaus(&mut b, &levels, &ps, &edges, &vec![9; 6], 1.0e9, 100);
        assert_eq!((ra, &a), (rb, &b));
        assert_eq!(a, vec![5; 6], "unlimited budget raises everything to its level");
        let mut c = vec![caps::CAP_NONE, 2];
        assert_eq!(raise_plateaus(&mut c, &[4, 4], &ps[..2], &[(0, 1)], &[9], 1.0e9, 100), 2);
    }

    #[test]
    fn cap_cache_stats_classes_and_rate() {
        let n = caps::CAP_NONE;
        let st = cap_cache_stats(&[n, 3, 4, 5, 6, n], &[n, 3, n, 7, 1, 9]);
        assert_eq!(st, CapCacheStats { hits: 2, entered: 1, left: 1, raised: 1, lowered: 1, total: 6 });
        assert!((st.hit_rate() - 2.0 / 6.0).abs() < 1e-12);
        assert_eq!(st.hits + st.entered + st.left + st.raised + st.lowered, st.total);
        let same = cap_cache_stats(&[1, n, 5], &[1, n, 5]);
        assert_eq!((same.hit_rate(), same.hits), (1.0, 3));
    }

    #[test]
    fn cap_cache_stats_empty_and_length_mismatch() {
        let n = caps::CAP_NONE;
        assert_eq!(cap_cache_stats(&[], &[]).hit_rate(), 1.0);
        let a = cap_cache_stats(&[], &[2, n]);
        assert_eq!((a.entered, a.hits, a.total), (1, 1, 2));
        let b = cap_cache_stats(&[2, n, 4], &[]);
        assert_eq!((b.left, b.hits, b.total), (2, 1, 3));
    }

    #[test]
    fn hud_cache_suffix_rules() {
        let c = Some(CapCacheStats { hits: 3, total: 4, ..Default::default() });
        assert_eq!(hud_with_cache("x".into(), true, 10, c), "x, cache 75%");
        assert_eq!(hud_with_cache("x".into(), false, 10, c), "x");
        assert_eq!(hud_with_cache("x".into(), true, SAGE_CAPS_MAX_PATCHES + 1, c), "x");
        assert_eq!(hud_with_cache("x".into(), true, 10, None), "x");
        assert_eq!(hud_with_cache("x".into(), true, 0, c), "x");
        let third = Some(CapCacheStats { hits: 1, total: 3, ..Default::default() });
        assert_eq!(hud_with_cache("x".into(), true, 3, third), "x, cache 33%");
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

    #[test]
    fn descriptor_ext_round_trip_and_clamps() {
        for k in 0..=1000 {
            let v = k as f32 / 1000.0;
            let d = DescriptorExt { importance: v, level: 7, source: SOURCE_CAGE | SOURCE_RECOVERABLE, confidence: 1.0 - v };
            let u = unpack_descriptor_ext(pack_descriptor_ext(&d));
            assert!((u.importance - v).abs() <= 1.0 / 255.0 && (u.confidence - (1.0 - v)).abs() <= 1.0 / 255.0);
            assert_eq!((u.level, u.source), (7, SOURCE_CAGE | SOURCE_RECOVERABLE));
        }
        let d = DescriptorExt { importance: f32::NAN, level: 255, source: 0, confidence: 5.0 };
        let u = unpack_descriptor_ext(pack_descriptor_ext(&d));
        assert_eq!((u.importance, u.confidence), (0.0, 1.0));
        let n = unpack_descriptor_ext(pack_descriptor_ext(&DescriptorExt { importance: -3.0, ..Default::default() }));
        assert_eq!(n.importance, 0.0);
        assert_eq!(unpack_descriptor_ext(0), DescriptorExt::default());
        assert_eq!(unpack_descriptor_ext(pack_descriptor_ext(&DescriptorExt { level: 255, ..Default::default() })).level, 255);
        let _ = SOURCE_TILE;
    }

    #[test]
    fn lift_cost_benefit_cases() {
        let ps = [patch(1.0, 1.0), patch(0.5, 1.0), patch(f32::NAN, 1.0)];
        // level == cap: new level = cap + 1
        let (c, b) = plateau_lift_cost_benefit(&[0], &[2, 2, 2], &[2, 5, 2], &ps);
        assert_eq!(c, level_quads(3) - level_quads(2));
        assert!(c > 0.0 && b >= 0.0);
        // level > cap: same as the old raise_plateaus term
        let (c1, b1) = plateau_lift_cost_benefit(&[1], &[2, 2, 2], &[2, 5, 2], &ps);
        assert_eq!(c1, level_quads(3) - level_quads(2));
        assert_eq!(b1, 0.5 * (geom_err_at_level(&ps[1].info, 2) as f64 - geom_err_at_level(&ps[1].info, 3) as f64));
        assert_eq!(plateau_lift_cost_benefit(&[], &[2], &[2], &ps), (0.0, 0.0));
        let (cn, bn) = plateau_lift_cost_benefit(&[2], &[2, 2, 2], &[2, 5, 2], &ps);
        assert!(cn > 0.0);
        assert_eq!(bn, 0.0);
        assert_eq!(plateau_lift_cost_benefit(&[0, 7], &[caps::CAP_NONE], &[2], &ps), (0.0, 0.0));
    }

    #[test]
    fn lift_levels_with_caps_fires_where_raise_plateaus_cannot() {
        let (ps, edges) = sphere_like(12);
        let wanted = vec![9u32; 12];
        let base_levels = vec![2u32; 12]; // level == cap: raise_plateaus is a no-op here
        let mut c0 = vec![2u32; 12];
        assert_eq!(raise_plateaus(&mut c0, &base_levels, &ps, &edges, &wanted, 1.0e9, 100), 0);
        for budget in [12.0 * 16.0, 12.0 * 64.0 + 100.0, 12.0 * 256.0, 1.0e9] {
            let (mut caps, mut levels) = (vec![2u32; 12], base_levels.clone());
            let eff0: Vec<u32> = levels.iter().zip(&caps).map(|(&l, &c)| l.min(c)).collect();
            let before = weighted_error(&ps, &eff0);
            let k = raise_levels_with_caps(&mut caps, &mut levels, &ps, &edges, &wanted, budget, 20);
            let eff: Vec<u32> = levels.iter().zip(&caps).map(|(&l, &c)| l.min(c)).collect();
            assert!(levels_quads(&eff) <= budget.max(12.0 * 16.0) + 1e-9, "budget {budget}");
            assert!(weighted_error(&ps, &eff) <= before + 1e-12);
            assert_eq!(count_effective_mismatches(&caps, &edges, &wanted), 0);
            if budget > 12.0 * 64.0 {
                assert!(k >= 1, "budget {budget}");
            }
        }
        // deterministic, no-op without room
        let (mut a, mut al) = (vec![2u32; 12], base_levels.clone());
        let (mut b, mut bl) = (vec![2u32; 12], base_levels.clone());
        let ra = raise_levels_with_caps(&mut a, &mut al, &ps, &edges, &wanted, 5000.0, 50);
        let rb = raise_levels_with_caps(&mut b, &mut bl, &ps, &edges, &wanted, 5000.0, 50);
        assert_eq!((ra, &a, &al), (rb, &b, &bl));
        let (mut c, mut cl) = (vec![2u32; 12], base_levels.clone());
        assert_eq!(raise_levels_with_caps(&mut c, &mut cl, &ps, &edges, &wanted, 12.0 * 16.0, 50), 0);
        // CAP_NONE patches are never touched
        let (mut d, mut dl) = (vec![caps::CAP_NONE, 2], vec![4u32, 2]);
        raise_levels_with_caps(&mut d, &mut dl, &ps[..2], &[(0, 1)], &[9], 1.0e9, 10);
        assert_eq!((d[0], dl[0]), (caps::CAP_NONE, 4));
    }
}
