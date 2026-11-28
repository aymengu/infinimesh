struct PB {
  c: vec4<f32>,
  cone: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quads: array<u32>;
@group(0) @binding(3) var<storage, read> pbs: array<PB>;
@group(0) @binding(4) var<storage, read> dmax: array<u32>;
@group(0) @binding(5) var<storage, read_write> lists: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(7) var hiz: texture_2d<f32>;
@group(0) @binding(8) var<storage, read> cbs: array<vec4<f32>>;

const NL: u32 = 10u;
const STAT: u32 = 50u;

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
  if (i < 6u) {
    atomicStore(&args[STAT + i], 0u);
  }
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pid = gid.x;
  let pc = u32(u.cfg0.w);
  if (pid >= pc) {
    return;
  }
  let cb = cbs[pid / 64u];
  var cm = u.cfg2.w;
  if (u.cfg1.x > 0.5) {
    cm = cm + u.cfg1.y;
  }
  for (var k = 0u; k < 5u; k = k + 1u) {
    let cp = u.planes[k];
    if (dot(cp.xyz, cb.xyz) + cp.w < -(cb.w + cm)) {
      return;
    }
  }

  let pb = pbs[pid];
  let c = pb.c.xyz;
  var r = pb.c.w + bitcast<f32>(dmax[pid]) * patch_s(pid);
  if (u.cfg1.x > 0.5) {
    r = r + u.cfg1.y;
  }

  for (var i = 0u; i < 5u; i = i + 1u) {
    let pl = u.planes[i];
    if (dot(pl.xyz, c) + pl.w < -r) {
      return;
    }
  }
  atomicAdd(&args[STAT], 1u);

  let a = asin(clamp(pb.cone.w, 0.0, 1.0)) + u.cfg2.z;
  if (a < 1.5707 && u.cfg1.x < 0.5 && u.cfg2.w < 0.001) {
    let v = c - u.cam.xyz;
    if (dot(v, pb.cone.xyz) >= sin(a) * length(v) + r) {
      return;
    }
  }
  atomicAdd(&args[STAT + 1u], 1u);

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
        return;
      }
    }
  }

  let cap = u32(u.cfg3.x);
  let lt = u32(u.cfg3.y);
  let lmax = u32(u.cfg0.x);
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
    let p00 = eval_pos(pid, vec2<f32>(u0, v0));
    let p10 = eval_pos(pid, vec2<f32>(u1, v0));
    let p11 = eval_pos(pid, vec2<f32>(u1, v1));
    let p01 = eval_pos(pid, vec2<f32>(u0, v1));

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
    let slot = atomicAdd(&args[lvl * 5u + 1u], 1u);
    if (slot >= cap) {
      atomicSub(&args[lvl * 5u + 1u], 1u);
      atomicAdd(&args[STAT + 3u], 1u);
    } else {
      lists[lvl * cap + slot] = vec4<u32>(pid | (((txh >> 5u) | ((tyh >> 5u) << 3u)) << 26u), e0 | (e1 << 4u) | (e2 << 8u) | (e3 << 12u) | (d << 16u) | ((txh & 31u) << 22u) | ((tyh & 31u) << 27u), txl, tyl);
      atomicAdd(&args[STAT + 2u], 1u);
    }
  }
}
