struct B {
  pos: vec4<f32>,
  p: vec4<f32>,
  rx: vec4<f32>,
  ry: vec4<f32>,
  fw: vec4<f32>,
};

@group(0) @binding(0) var<uniform> b: B;
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> quads: array<u32>;
@group(0) @binding(3) var<storage, read_write> disp: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> dmax: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> plist: array<u32>;
@group(0) @binding(6) var alpha: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> ptable: array<u32>;

fn alpha_at(uv: vec2<f32>, n: u32) -> f32 {
  let dim = vec2<i32>(textureDimensions(alpha));
  let fp = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(dim) - vec2<f32>(0.5);
  let f0 = floor(fp);
  let t = fp - f0;
  let i0 = vec2<i32>(f0);
  let lo = vec2<i32>(0);
  let hi = dim - vec2<i32>(1);
  let p00 = clamp(i0, lo, hi);
  let p11 = clamp(i0 + vec2<i32>(1), lo, hi);
  let a00 = textureLoad(alpha, vec2<i32>(p00.x, p00.y), 0).r;
  let a10 = textureLoad(alpha, vec2<i32>(p11.x, p00.y), 0).r;
  let a01 = textureLoad(alpha, vec2<i32>(p00.x, p11.y), 0).r;
  let a11 = textureLoad(alpha, vec2<i32>(p11.x, p11.y), 0).r;
  return mix(mix(a00, a10, t.x), mix(a01, a11, t.x), t.y);
}

fn rd_h(gi: u32) -> f32 {
  let uu = unpack2x16float(atomicLoad(&disp[gi >> 1u]));
  return select(uu.x, uu.y, (gi & 1u) == 1u);
}


@compute @workgroup_size(64)
fn brush(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let d = u32(b.p.y);
  let s = d + 1u;
  let texels = s * s;
  let pid = plist[wg.x];
  let tile = ptable[pid];
  if (tile == 0xFFFFFFFFu) {
    return;
  }
  let sc = patch_s(pid);
  let lim = min(b.p.w / sc, 60000.0);
  let bpr = (s + 7u) / 8u;
  let bx = (wg.y % bpr) * 8u;
  let by = (wg.y / bpr) * 8u;
  let bx1 = min(bx + 7u, d);
  let by1 = min(by + 7u, d);
  let fd = f32(d);
  let cc = eval_pos(pid, vec2<f32>(f32(bx + bx1), f32(by + by1)) * 0.5 / fd);
  let c1 = eval_pos(pid, vec2<f32>(f32(bx), f32(by)) / fd);
  let c2 = eval_pos(pid, vec2<f32>(f32(bx1), f32(by)) / fd);
  let c3 = eval_pos(pid, vec2<f32>(f32(bx1), f32(by1)) / fd);
  let c4 = eval_pos(pid, vec2<f32>(f32(bx), f32(by1)) / fd);
  let br = max(max(length(c1 - cc), length(c2 - cc)), max(length(c3 - cc), length(c4 - cc))) * 1.25 + 1e-35 + bitcast<f32>(atomicLoad(&dmax[pid])) * sc;
  var reach = b.pos.w;
  if (u32(b.rx.w) == 2u) {
    reach = reach * 1.75;
  }
  if (length(cc - b.pos.xyz) > reach + br) {
    return;
  }
  let tx = bx + li % 8u;
  let ty = by + li / 8u;
  if (tx >= s || ty >= s) {
    return;
  }
  let idx = ty * s + tx;
  let uv = vec2<f32>(f32(tx), f32(ty)) / f32(d);
  let cur0 = rd_h(tile * ((texels + 1u) & ~1u) + idx);
  let p = eval_pos(pid, uv) + eval_nrm(pid, uv) * (cur0 * sc);
  let o = p - b.pos.xyz;
  let r = b.pos.w;
  let mode = u32(b.rx.w);
  var f = 0.0;
  if (mode == 2u) {
    let x = dot(o, b.rx.xyz);
    let y = dot(o, b.ry.xyz);
    let z = dot(o, b.fw.xyz);
    if (abs(x) >= r || abs(y) >= r || abs(z) >= r) {
      return;
    }
    let a = alpha_at(vec2<f32>(x / (2.0 * r) + 0.5, 0.5 - y / (2.0 * r)), u32(b.ry.w));
    let e = max(abs(x), abs(y)) / r;
    let fo = b.fw.w;
    var fall = 1.0;
    if (fo > 0.001) {
      fall = smoothstep(0.0, fo, 1.0 - e);
    }
    f = a * fall;
  } else {
    let dist = length(o);
    if (dist >= r) {
      return;
    }
    let t = 1.0 - dist / r;
    if (mode == 1u) {
      f = smoothstep(0.0, 0.4, t);
    } else {
      f = t * t * (3.0 - 2.0 * t);
    }
  }
  let stride = (texels + 1u) & ~1u;
  let gi = tile * stride + idx;
  let wi = gi >> 1u;
  let odd = (gi & 1u) == 1u;
  var v = 0.0;
  var avg = 0.0;
  var sm = 0.0;
  if (mode == 3u) {
    // Border texels are shared with the neighbouring patch: smooth them only along the edge
    // (never across it), and leave corners alone, so both tiles compute the same world value.
    let on_x = tx == 0u || tx == d;
    let on_y = ty == 0u || ty == d;
    let xl = select(tx - 1u, 0u, tx == 0u);
    let xr = min(tx + 1u, d);
    let yu = select(ty - 1u, 0u, ty == 0u);
    let yd = min(ty + 1u, d);
    let tb = tile * stride;
    if (on_x && on_y) {
      avg = cur0;
    } else if (on_y) {
      avg = (rd_h(tb + ty * s + xl) + rd_h(tb + ty * s + xr)) * 0.5;
    } else if (on_x) {
      avg = (rd_h(tb + yu * s + tx) + rd_h(tb + yd * s + tx)) * 0.5;
    } else {
      avg = (rd_h(tb + ty * s + xl) + rd_h(tb + ty * s + xr) + rd_h(tb + yu * s + tx) + rd_h(tb + yd * s + tx)) * 0.25;
    }
    if (!(on_x && on_y)) {
      sm = clamp(abs(b.p.x) / max(b.pos.w * 0.8, 1e-30) * 12.0 * f, 0.0, 1.0);
    }
  }
  loop {
    let old = atomicLoad(&disp[wi]);
    let uu = unpack2x16float(old);
    let cur = select(uu.x, uu.y, odd);
    if (mode == 3u) {
      v = mix(cur, avg, sm);
    } else {
      v = clamp(cur + b.p.x * f / sc, -lim, lim);
    }
    var nu = uu;
    if (odd) {
      nu.y = v;
    } else {
      nu.x = v;
    }
    let r = atomicCompareExchangeWeak(&disp[wi], old, pack2x16float(nu));
    if (r.exchanged) {
      break;
    }
  }
  atomicMax(&dmax[pid], bitcast<u32>(abs(v)));
}
