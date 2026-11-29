struct PB {
  c: vec4<f32>,
  cone: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: U;

fn eval_pos_u(pid: u32, uv: vec2<f32>) -> vec3<f32> {
  return eval_pos_b(pid, uv, u.cfg4.x);
}
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quads: array<u32>;
@group(0) @binding(3) var<storage, read> pbs: array<PB>;
@group(0) @binding(4) var<storage, read> dmax: array<u32>;
@group(0) @binding(5) var<storage, read_write> lists: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(7) var hiz: texture_2d<f32>;
@group(0) @binding(8) var<storage, read> cbs: array<vec4<f32>>;
// Node work queue (flag-gated path, see docs/DECISIONS.md): node = (d | pid << 6, txl, tyl, txh | tyh << 16).
@group(0) @binding(9) var<storage, read> nodes_in: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read_write> nodes_out: array<vec4<u32>>;
@group(0) @binding(11) var<storage, read_write> qctl: array<atomic<u32>>;
// Patch ids the Hi-Z test rejected (phase 2 re-tests them); length is the capacity, count lives in qctl[Q_REJ].
@group(0) @binding(12) var<storage, read_write> hz_rej: array<u32>;
// Phase 2 output (same layout as `lists` / `args`): tiles of patches that the rebuilt Hi-Z lets through.
@group(0) @binding(13) var<storage, read_write> lists2: array<vec4<u32>>;
@group(0) @binding(14) var<storage, read_write> args2: array<atomic<u32>>;
// Per-patch refinement cap (SAGE budget allocator output). 0xFFFFFFFF = no cap.
@group(0) @binding(15) var<storage, read> caps: array<u32>;

fn plmax(pid: u32) -> u32 {
  return min(u32(u.cfg0.x), caps[pid]);
}

const NL: u32 = 10u;
const STAT: u32 = 50u;
const Q_OUT: u32 = 0u;
const Q_IN: u32 = 1u;
const Q_DISPATCH: u32 = 2u;
const Q_REJ: u32 = 5u;

fn edge_n(pa: vec3<f32>, pb: vec3<f32>) -> f32 {
  let a = u.view_proj * vec4<f32>(pa, 1.0);
  let b = u.view_proj * vec4<f32>(pb, 1.0);
  let nearw = u.cam.w * 4.0;
  if (a.w < nearw || b.w < nearw) {
    return length(pa - pb) * u.proj.y * 0.5 * u.screen.y / nearw / u.cfg0.y;
  }
  let d = (a.xy / a.w - b.xy / b.w) * 0.5 * u.screen.xy;
  return length(d) / u.cfg0.y;
}

fn lv_of(n: f32, cap: u32) -> u32 {
  if (u.cfg1.z < 0.5) {
    return cap;
  }
  return u32(min(ceil(log2(max(n, 1.0))), f32(cap)));
}

@compute @workgroup_size(64)
fn reset(@builtin(local_invocation_index) i: u32) {
  if (i < NL) {
    atomicStore(&args[i * 5u + 1u], 0u);
  }
  if (i < NL && i * 5u + 1u < arrayLength(&args2)) {
    atomicStore(&args2[i * 5u + 1u], 0u);
  }
  if (i < 6u) {
    atomicStore(&args[STAT + i], 0u);
    if (STAT + i < arrayLength(&args2)) {
      atomicStore(&args2[STAT + i], 0u);
    }
  }
  if (i == 0u) {
    atomicStore(&qctl[Q_REJ], 0u);
  }
}

fn patch_r(pid: u32) -> f32 {
  let pb = pbs[pid];
  var r = pb.c.w + bitcast<f32>(dmax[pid]) * patch_s(pid);
  if (u.cfg1.x > 0.5) {
    r = r + u.cfg1.y;
  }
  return r;
}

// Hi-Z test only (patch centre `c`, radius `r` from patch_r): true when last Hi-Z says the patch is hidden.
// Used by patch_visible (phase 1) and recull (phase 2, against the rebuilt Hi-Z with prev_vp = this frame's view_proj).
fn hiz_rejects(c: vec3<f32>, r: f32) -> bool {
  if (u.cfg1.w > 0.5) {
    let pc4 = u.prev_vp * vec4<f32>(c, 1.0);
    let dist = pc4.w;
    let near = u.cam.w;
    if (dist - r > near * 2.0) {
      let ndc = pc4.xy / dist;
      let rx = r * u.proj.z / dist;
      let ry = r * u.proj.w / dist;
      let sx = u.vpr.x + (ndc.x * 0.5 + 0.5) * u.vpr.z;
      let sy = u.vpr.y + (0.5 - ndc.y * 0.5) * u.vpr.w;
      let minx = clamp(sx - rx * u.vpr.z * 0.5, u.vpr.x, u.vpr.x + u.vpr.z);
      let maxx = clamp(sx + rx * u.vpr.z * 0.5, u.vpr.x, u.vpr.x + u.vpr.z);
      let miny = clamp(sy - ry * u.vpr.w * 0.5, u.vpr.y, u.vpr.y + u.vpr.w);
      let maxy = clamp(sy + ry * u.vpr.w * 0.5, u.vpr.y, u.vpr.y + u.vpr.w);
      let wpx = (maxx - minx) * u.screen.z;
      let hpx = (maxy - miny) * u.screen.w;
      var mip = i32(ceil(log2(max(max(wpx, hpx), 1.0))));
      mip = clamp(mip, 0, i32(u.cfg2.y) - 1);
      let dim = vec2<f32>(textureDimensions(hiz, mip));
      let x0 = i32(min(minx * dim.x, dim.x - 1.0));
      let x1 = i32(min(maxx * dim.x, dim.x - 1.0));
      let y0 = i32(min(miny * dim.y, dim.y - 1.0));
      let y1 = i32(min(maxy * dim.y, dim.y - 1.0));
      var hz = textureLoad(hiz, vec2<i32>(x0, y0), mip).r;
      if (x1 != x0 || y1 != y0) {
        let d1 = textureLoad(hiz, vec2<i32>(x1, y0), mip).r;
        let d2 = textureLoad(hiz, vec2<i32>(x0, y1), mip).r;
        let d3 = textureLoad(hiz, vec2<i32>(x1, y1), mip).r;
        hz = min(min(hz, d1), min(d2, d3));
      }
      let dn = near / (dist - r);
      if (dn * 1.02 < hz) {
        return true;
      }
    }
  }

  return false;
}

// Coarse sphere, patch sphere, normal cone and Hi-Z tests of one patch (shared by `cull` and `seed`).
fn patch_visible(pid: u32) -> bool {
  let cb = cbs[pid / 64u];
  var cm = u.cfg2.w;
  if (u.cfg1.x > 0.5) {
    cm = cm + u.cfg1.y;
  }
  for (var k = 0u; k < 5u; k = k + 1u) {
    let cp = u.planes[k];
    if (dot(cp.xyz, cb.xyz) + cp.w < -(cb.w + cm)) {
      return false;
    }
  }

  let pb = pbs[pid];
  let c = pb.c.xyz;
  let r = patch_r(pid);

  for (var i = 0u; i < 5u; i = i + 1u) {
    let pl = u.planes[i];
    if (dot(pl.xyz, c) + pl.w < -r) {
      return false;
    }
  }
  atomicAdd(&args[STAT], 1u);

  let a = asin(clamp(pb.cone.w, 0.0, 1.0)) + u.cfg2.z;
  if (a < 1.5707 && u.cfg1.x < 0.5 && u.cfg2.w < 0.001) {
    let v = c - u.cam.xyz;
    if (dot(v, pb.cone.xyz) >= sin(a) * length(v) + r) {
      return false;
    }
  }
  atomicAdd(&args[STAT + 1u], 1u);

  if (hiz_rejects(c, r)) {
    if (u.cfg3.w > 0.5) {
      let rs = atomicAdd(&qctl[Q_REJ], 1u);
      if (rs < arrayLength(&hz_rej)) {
        hz_rej[rs] = pid;
      }
    }
    return false;
  }

  return true;
}

// The one `lists` entry packing (decoded by shader.wgsl vs); used by the DFS, its phase-2 twin and emit_tile.
fn pack_list(pid: u32, e0: u32, e1: u32, e2: u32, e3: u32, d: u32, txl: u32, tyl: u32, txh: u32, tyh: u32) -> vec4<u32> {
  return vec4<u32>(pid | (((txh >> 5u) | ((tyh >> 5u) << 3u)) << 26u), e0 | (e1 << 4u) | (e2 << 8u) | (e3 << 12u) | (d << 16u) | ((txh & 31u) << 22u) | ((tyh & 31u) << 27u), txl, tyl);
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pid = gid.y * 2097152u + gid.x;
  let pc = u32(u.cfg0.w);
  if (pid >= pc) {
    return;
  }
  if (!patch_visible(pid)) {
    return;
  }
  dfs_emit(pid, false);
}

// Per-patch DFS refinement and tile emission. `second` selects the phase-2 outputs (lists2/args2) instead of lists/args.
fn dfs_emit(pid: u32, second: bool) {
  let pb = pbs[pid];
  let r = patch_r(pid);

  let cap = u32(u.cfg3.x);
  let lt = u32(u.cfg3.y);
  let lmax = plmax(pid);
  let lod_on = u.cfg1.z > 0.5;
  let marg = r - pb.c.w;

  var stack: array<vec4<u32>, 128>;
  stack[0] = vec4<u32>(0u, 0u, 0u, 0u);
  var sp = 1u;
  var guard = 0u;
  loop {
    if (sp == 0u) {
      break;
    }
    if (guard > 4096u) {
      atomicAdd(&args[STAT + 5u], 1u);
      break;
    }
    guard = guard + 1u;
    sp = sp - 1u;
    let node = stack[sp];
    let d = node.x;
    let txl = node.y;
    let tyl = node.z;
    let txh = node.w & 0xFFFFu;
    let tyh = node.w >> 16u;
    let tx = f32(txl) + f32(txh) * 4294967296.0;
    let ty = f32(tyl) + f32(tyh) * 4294967296.0;
    let kk = exp2(f32(d));
    let u0 = f32(tx) / kk;
    let v0 = f32(ty) / kk;
    let u1 = (tx + 1.0) / kk;
    let v1 = (ty + 1.0) / kk;
    let p00 = eval_pos_u(pid, vec2<f32>(u0, v0));
    let p10 = eval_pos_u(pid, vec2<f32>(u1, v0));
    let p11 = eval_pos_u(pid, vec2<f32>(u1, v1));
    let p01 = eval_pos_u(pid, vec2<f32>(u0, v1));

    if (d > 0u) {
      let cc = (p00 + p10 + p11 + p01) * 0.25;
      let tr = max(max(length(p00 - cc), length(p10 - cc)), max(length(p11 - cc), length(p01 - cc))) * 1.3 + marg + 1e-20;
      var vis = true;
      for (var k2 = 0u; k2 < 5u; k2 = k2 + 1u) {
        let pl2 = u.planes[k2];
        if (dot(pl2.xyz, cc) + pl2.w < -tr) {
          vis = false;
        }
      }
      if (!vis) {
        continue;
      }
    }

    let n0 = edge_n(p00, p10);
    let n1 = edge_n(p10, p11);
    let n2 = edge_n(p01, p11);
    let n3 = edge_n(p00, p01);
    let nmax = max(max(n0, n1), max(n2, n3));

    let want_split = lod_on && d + lt < lmax && nmax > exp2(f32(lt));
    if (want_split && sp + 4u > 128u) {
      atomicAdd(&args[STAT + 4u], 1u);
    }
    if (want_split && sp + 4u <= 128u) {
      let cxl = txl << 1u;
      let cyl = tyl << 1u;
      let cxh = (txh << 1u) | (txl >> 31u);
      let cyh = (tyh << 1u) | (tyl >> 31u);
      let ch = cxh | (cyh << 16u);
      let cd = d + 1u;
      stack[sp] = vec4<u32>(cd, cxl, cyl, ch);
      stack[sp + 1u] = vec4<u32>(cd, cxl + 1u, cyl, ch);
      stack[sp + 2u] = vec4<u32>(cd, cxl, cyl + 1u, ch);
      stack[sp + 3u] = vec4<u32>(cd, cxl + 1u, cyl + 1u, ch);
      sp = sp + 4u;
      continue;
    }

    let capl = min(lt, lmax - d);
    let e0 = lv_of(n0, capl);
    let e1 = lv_of(n1, capl);
    let e2 = lv_of(n2, capl);
    let e3 = lv_of(n3, capl);
    let lvl = max(max(e0, e1), max(e2, e3));
    if (second) {
      let slot2 = atomicAdd(&args2[lvl * 5u + 1u], 1u);
      if (slot2 >= cap) {
        atomicSub(&args2[lvl * 5u + 1u], 1u);
        atomicAdd(&args2[STAT + 3u], 1u);
      } else {
        lists2[lvl * cap + slot2] = pack_list(pid, e0, e1, e2, e3, d, txl, tyl, txh, tyh);
        atomicAdd(&args2[STAT + 2u], 1u);
      }
      continue;
    }
    let slot = atomicAdd(&args[lvl * 5u + 1u], 1u);
    if (slot >= cap) {
      atomicSub(&args[lvl * 5u + 1u], 1u);
      atomicAdd(&args[STAT + 3u], 1u);
    } else {
      lists[lvl * cap + slot] = pack_list(pid, e0, e1, e2, e3, d, txl, tyl, txh, tyh);
      atomicAdd(&args[STAT + 2u], 1u);
    }
  }
}

// Phase 2: one thread per patch recorded in hz_rej (count in qctl[Q_REJ], dispatch rounded up by the host).
// Re-runs only the Hi-Z test (same patch_r radius) against the rebuilt Hi-Z; survivors take the same DFS and
// `pack_list` packing as phase 1 but write lists2/args2, so the phase-1 outputs stay untouched.
@compute @workgroup_size(64)
fn recull(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * 2097152u + gid.x;
  if (i >= min(atomicLoad(&qctl[Q_REJ]), arrayLength(&hz_rej))) {
    return;
  }
  let pid = hz_rej[i];
  let c = pbs[pid].c.xyz;
  if (hiz_rejects(c, patch_r(pid))) {
    return;
  }
  dfs_emit(pid, true);
}

// ---------------------------------------------------------------------------------------------
// Node work queue entry points. Round r reads depth-r nodes from nodes_in and writes depth-(r+1) nodes to nodes_out.
// Host order per frame: reset, qreset, seed, then R times { next_round, expand (indirect at Q_DISPATCH) }, next_round, drain (indirect).
// Queue capacity is cfg3.z rounded down to a multiple of 4, so a 4-child push either fits completely or is skipped.
// Indirect dispatches are 2D: group (x, y) covers node index y * Q_ROW + x * 64 + lane.
// ---------------------------------------------------------------------------------------------

const Q_GROUPS_X: u32 = 32768u;
const Q_ROW: u32 = 2097152u; // Q_GROUPS_X * 64

fn q_cap() -> u32 {
  return u32(u.cfg3.z) & 0xFFFFFFFCu;
}

fn q_word0(pid: u32, d: u32) -> u32 {
  return d | (pid << 6u);
}

fn node_corners(pid: u32, d: u32, txl: u32, tyl: u32, txh: u32, tyh: u32) -> array<vec3<f32>, 4> {
  let tx = f32(txl) + f32(txh) * 4294967296.0;
  let ty = f32(tyl) + f32(tyh) * 4294967296.0;
  let kk = exp2(f32(d));
  return array<vec3<f32>, 4>(
    eval_pos_u(pid, vec2<f32>(tx / kk, ty / kk)),
    eval_pos_u(pid, vec2<f32>((tx + 1.0) / kk, ty / kk)),
    eval_pos_u(pid, vec2<f32>((tx + 1.0) / kk, (ty + 1.0) / kk)),
    eval_pos_u(pid, vec2<f32>(tx / kk, (ty + 1.0) / kk)));
}

fn node_edges(c: array<vec3<f32>, 4>) -> array<f32, 4> {
  return array<f32, 4>(edge_n(c[0], c[1]), edge_n(c[1], c[2]), edge_n(c[3], c[2]), edge_n(c[0], c[3]));
}

// Same per-node frustum test as the DFS (applied for d > 0 only).
fn node_in_frustum(pid: u32, c: array<vec3<f32>, 4>) -> bool {
  let cc = (c[0] + c[1] + c[2] + c[3]) * 0.25;
  let marg = patch_r(pid) - pbs[pid].c.w;
  let tr = max(max(length(c[0] - cc), length(c[1] - cc)), max(length(c[2] - cc), length(c[3] - cc))) * 1.3 + marg + 1e-20;
  for (var k2 = 0u; k2 < 5u; k2 = k2 + 1u) {
    let pl2 = u.planes[k2];
    if (dot(pl2.xyz, cc) + pl2.w < -tr) {
      return false;
    }
  }
  return true;
}

// Writes one tile with the unchanged `lists` packing (identical to the DFS emit).
fn emit_tile(pid: u32, d: u32, txl: u32, tyl: u32, txh: u32, tyh: u32, n: array<f32, 4>) {
  let cap = u32(u.cfg3.x);
  let lt = u32(u.cfg3.y);
  let lmax = plmax(pid);
  let capl = min(lt, lmax - min(d, lmax));
  let e0 = lv_of(n[0], capl);
  let e1 = lv_of(n[1], capl);
  let e2 = lv_of(n[2], capl);
  let e3 = lv_of(n[3], capl);
  let lvl = max(max(e0, e1), max(e2, e3));
  let slot = atomicAdd(&args[lvl * 5u + 1u], 1u);
  if (slot >= cap) {
    atomicSub(&args[lvl * 5u + 1u], 1u);
    atomicAdd(&args[STAT + 3u], 1u);
  } else {
    lists[lvl * cap + slot] = pack_list(pid, e0, e1, e2, e3, d, txl, tyl, txh, tyh);
    atomicAdd(&args[STAT + 2u], 1u);
  }
}

@compute @workgroup_size(64)
fn qreset(@builtin(local_invocation_index) i: u32) {
  if (i < 8u) {
    atomicStore(&qctl[i], 0u);
  }
}

// One depth-0 node per surviving patch; if the queue is full the root is emitted as a tile (STAT+4).
@compute @workgroup_size(64)
fn seed(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pid = gid.y * 2097152u + gid.x;
  if (pid >= u32(u.cfg0.w)) {
    return;
  }
  if (!patch_visible(pid)) {
    return;
  }
  let slot = atomicAdd(&qctl[Q_OUT], 1u);
  if (slot < q_cap()) {
    nodes_out[slot] = vec4<u32>(q_word0(pid, 0u), 0u, 0u, 0u);
  } else {
    atomicAdd(&args[STAT + 4u], 1u);
    emit_tile(pid, 0u, 0u, 0u, 0u, 0u, node_edges(node_corners(pid, 0u, 0u, 0u, 0u, 0u)));
  }
}

// Single thread between rounds: publish the clamped node count and the indirect dispatch size, clear the output counter.
@compute @workgroup_size(1)
fn next_round() {
  let n = min(atomicLoad(&qctl[Q_OUT]), q_cap());
  let groups = (n + 63u) / 64u;
  atomicStore(&qctl[Q_IN], n);
  atomicStore(&qctl[Q_DISPATCH], min(groups, Q_GROUPS_X));
  atomicStore(&qctl[Q_DISPATCH + 1u], (groups + Q_GROUPS_X - 1u) / Q_GROUPS_X);
  atomicStore(&qctl[Q_DISPATCH + 2u], 1u);
  atomicStore(&qctl[Q_OUT], 0u);
}

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * Q_ROW + gid.x;
  if (i >= atomicLoad(&qctl[Q_IN])) {
    return;
  }
  let w = nodes_in[i];
  let pid = w.x >> 6u;
  let d = w.x & 63u;
  let txl = w.y;
  let tyl = w.z;
  let txh = w.w & 0xFFFFu;
  let tyh = w.w >> 16u;
  let c = node_corners(pid, d, txl, tyl, txh, tyh);
  if (d > 0u && !node_in_frustum(pid, c)) {
    return;
  }
  let n = node_edges(c);
  let nmax = max(max(n[0], n[1]), max(n[2], n[3]));
  let lt = u32(u.cfg3.y);
  let lmax = plmax(pid);
  let want_split = u.cfg1.z > 0.5 && d + lt < lmax && nmax > exp2(f32(lt));
  if (want_split) {
    let slot = atomicAdd(&qctl[Q_OUT], 4u);
    if (slot + 4u <= q_cap()) {
      let cxl = txl << 1u;
      let cyl = tyl << 1u;
      let ch = ((txh << 1u) | (txl >> 31u)) | (((tyh << 1u) | (tyl >> 31u)) << 16u);
      let w0 = q_word0(pid, d + 1u);
      nodes_out[slot] = vec4<u32>(w0, cxl, cyl, ch);
      nodes_out[slot + 1u] = vec4<u32>(w0, cxl + 1u, cyl, ch);
      nodes_out[slot + 2u] = vec4<u32>(w0, cxl, cyl + 1u, ch);
      nodes_out[slot + 3u] = vec4<u32>(w0, cxl + 1u, cyl + 1u, ch);
      return;
    }
    atomicAdd(&args[STAT + 4u], 1u);
  }
  emit_tile(pid, d, txl, tyl, txh, tyh, n);
}

// After the last round: whatever is still queued is emitted as a tile (STAT+5), so area is never lost.
@compute @workgroup_size(64)
fn drain(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * Q_ROW + gid.x;
  if (i >= atomicLoad(&qctl[Q_IN])) {
    return;
  }
  let w = nodes_in[i];
  let pid = w.x >> 6u;
  let d = w.x & 63u;
  let txh = w.w & 0xFFFFu;
  let tyh = w.w >> 16u;
  atomicAdd(&args[STAT + 5u], 1u);
  emit_tile(pid, d, w.y, w.z, txh, tyh, node_edges(node_corners(pid, d, w.y, w.z, txh, tyh)));
}
