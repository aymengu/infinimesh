@group(0) @binding(0) var src_d: texture_depth_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var src_m: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn from_depth(@builtin(global_invocation_id) g: vec3<u32>) {
  let dim = textureDimensions(dst);
  if (g.x >= dim.x || g.y >= dim.y) {
    return;
  }
  let sd = vec2<i32>(textureDimensions(src_d));
  let b = vec2<i32>(g.xy) * 2;
  var m = 1.0;
  for (var dy = 0; dy < 2; dy = dy + 1) {
    for (var dx = 0; dx < 2; dx = dx + 1) {
      let p = min(b + vec2<i32>(dx, dy), sd - vec2<i32>(1, 1));
      m = min(m, textureLoad(src_d, p, 0));
    }
  }
  textureStore(dst, vec2<i32>(g.xy), vec4<f32>(m, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn from_mip(@builtin(global_invocation_id) g: vec3<u32>) {
  let dim = textureDimensions(dst);
  if (g.x >= dim.x || g.y >= dim.y) {
    return;
  }
  let sd = vec2<i32>(textureDimensions(src_m));
  let b = vec2<i32>(g.xy) * 2;
  var m = 1.0;
  for (var dy = 0; dy < 2; dy = dy + 1) {
    for (var dx = 0; dx < 2; dx = dx + 1) {
      let p = min(b + vec2<i32>(dx, dy), sd - vec2<i32>(1, 1));
      m = min(m, textureLoad(src_m, p, 0).r);
    }
  }
  textureStore(dst, vec2<i32>(g.xy), vec4<f32>(m, 0.0, 0.0, 0.0));
}
