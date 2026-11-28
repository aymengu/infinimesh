struct U {
  view_proj: mat4x4<f32>,
  prev_vp: mat4x4<f32>,
  planes: array<vec4<f32>, 5>,
  cam: vec4<f32>,
  screen: vec4<f32>,
  proj: vec4<f32>,
  cfg0: vec4<f32>,
  cfg1: vec4<f32>,
  cfg2: vec4<f32>,
  cfg3: vec4<f32>,
  vpr: vec4<f32>,
  cfg4: vec4<f32>,
};

fn vp_(i: u32) -> vec3<f32> {
  return verts[i * 2u].xyz;
}

fn vn_(i: u32) -> vec3<f32> {
  return verts[i * 2u + 1u].xyz;
}

fn patch_s(pid: u32) -> f32 {
  let p0 = vp_(quads[pid * 4u]);
  let p1 = vp_(quads[pid * 4u + 1u]);
  let p2 = vp_(quads[pid * 4u + 2u]);
  let p3 = vp_(quads[pid * 4u + 3u]);
  let d0 = abs(p2 - p0);
  let d1 = abs(p3 - p1);
  return max(max(d0.x, max(d0.y, d0.z)), max(d1.x, max(d1.y, d1.z))) + 1e-30;
}


// bl = blend towards the corner tangent-plane projections (0.75 = default, Uniforms.cfg4.x, see blend_for in main.rs)
fn eval_pos_b(pid: u32, uv: vec2<f32>, bl: f32) -> vec3<f32> {
  let i0 = quads[pid * 4u];
  let i1 = quads[pid * 4u + 1u];
  let i2 = quads[pid * 4u + 2u];
  let i3 = quads[pid * 4u + 3u];
  let p0 = vp_(i0);
  let p1 = vp_(i1);
  let p2 = vp_(i2);
  let p3 = vp_(i3);
  let n0 = vn_(i0);
  let n1 = vn_(i1);
  let n2 = vn_(i2);
  let n3 = vn_(i3);
  let w0 = (1.0 - uv.x) * (1.0 - uv.y);
  let w1 = uv.x * (1.0 - uv.y);
  let w2 = uv.x * uv.y;
  let w3 = (1.0 - uv.x) * uv.y;
  let p = w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3;
  let q0 = p - dot(p - p0, n0) * n0;
  let q1 = p - dot(p - p1, n1) * n1;
  let q2 = p - dot(p - p2, n2) * n2;
  let q3 = p - dot(p - p3, n3) * n3;
  let ph = w0 * q0 + w1 * q1 + w2 * q2 + w3 * q3;
  return mix(p, ph, bl);
}

// brush.wgsl has no U binding: it keeps the default blend
fn eval_pos(pid: u32, uv: vec2<f32>) -> vec3<f32> {
  return eval_pos_b(pid, uv, 0.75);
}

fn eval_nrm(pid: u32, uv: vec2<f32>) -> vec3<f32> {
  let n0 = vn_(quads[pid * 4u]);
  let n1 = vn_(quads[pid * 4u + 1u]);
  let n2 = vn_(quads[pid * 4u + 2u]);
  let n3 = vn_(quads[pid * 4u + 3u]);
  let w0 = (1.0 - uv.x) * (1.0 - uv.y);
  let w1 = uv.x * (1.0 - uv.y);
  let w2 = uv.x * uv.y;
  let w3 = (1.0 - uv.x) * uv.y;
  return normalize(w0 * n0 + w1 * n1 + w2 * n2 + w3 * n3);
}
