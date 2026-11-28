//! CI cannot run the GPU, so every WGSL shader is parsed and validated here, assembled exactly like `State::new` in src/main.rs
//! does it (common.wgsl is prepended to shader/cull/brush; hiz stands alone).
use naga::{
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};

const COMMON: &str = include_str!("../src/common.wgsl");

fn check(name: &str, src: &str) {
    let module = wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
}

#[test]
fn render_shader_is_valid() {
    check("shader.wgsl", &format!("{}\n{}", COMMON, include_str!("../src/shader.wgsl")));
}

#[test]
fn cull_shader_is_valid() {
    check("cull.wgsl", &format!("{}\n{}", COMMON, include_str!("../src/cull.wgsl")));
}

#[test]
fn brush_shader_is_valid() {
    check("brush.wgsl", &format!("{}\n{}", COMMON, include_str!("../src/brush.wgsl")));
}

#[test]
fn hiz_shader_is_valid() {
    check("hiz.wgsl", include_str!("../src/hiz.wgsl"));
}

#[test]
fn vertex_shader_samples_patch_scale_once() {
    let src = include_str!("../src/shader.wgsl");
    let vs = &src[src.find("fn vs(").unwrap()..];
    let vs = &vs[..vs.find("@fragment").unwrap()];
    assert_eq!(vs.matches("patch_s(").count(), 1, "vs must compute patch_s once per vertex");
    assert_eq!(vs.matches("ptable[").count(), 1, "vs must read ptable once per vertex");
    assert!(!vs.contains("disp_at("), "vs must use the hoisted disp_tile");
}
