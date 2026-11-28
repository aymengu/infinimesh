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

#[test]
fn cull_reset_clears_all_stat_counters() {
    let src = include_str!("../src/cull.wgsl");
    assert!(src.contains("if (i < 6u) {\n    atomicStore(&args[STAT + i], 0u);"), "reset must clear STAT+0..5");
    for k in ["STAT + 3u", "STAT + 4u", "STAT + 5u"] {
        assert!(src.contains(k), "missing counter {k}");
    }
}

#[test]
fn cull_has_node_queue_entry_points() {
    let src = include_str!("../src/cull.wgsl");
    for e in ["fn cull(", "fn reset(", "fn qreset(", "fn seed(", "fn next_round(", "fn expand(", "fn drain("] {
        assert!(src.contains(e), "cull.wgsl lost entry point `{e}`");
    }
    assert!(src.contains("if (!patch_visible(pid))"), "cull and seed must share patch_visible");
    assert_eq!(src.matches("if (!patch_visible(pid))").count(), 2, "cull and seed must share patch_visible");
}

#[test]
fn queue_emit_uses_the_same_list_packing_as_the_dfs() {
    let src = include_str!("../src/cull.wgsl");
    let pack = "e0 | (e1 << 4u) | (e2 << 8u) | (e3 << 12u) | (d << 16u) | ((txh & 31u) << 22u) | ((tyh & 31u) << 27u)";
    assert_eq!(src.matches(pack).count(), 2, "dfs emit and emit_tile must pack identically");
    let pid = "pid | (((txh >> 5u) | ((tyh >> 5u) << 3u)) << 26u)";
    assert_eq!(src.matches(pid).count(), 2);
}

#[test]
fn queue_node_word0_packs_pid_above_six_depth_bits() {
    let src = include_str!("../src/cull.wgsl");
    assert!(src.contains("return d | (pid << 6u);"));
    assert!(src.contains("let pid = w.x >> 6u;") && src.contains("let d = w.x & 63u;"));
}

#[test]
fn hiz_rejected_patches_are_recorded_only_on_the_hiz_reject_path() {
    let src = include_str!("../src/cull.wgsl");
    assert_eq!(src.matches("hz_rej[").count(), 1, "exactly one write to the rejected list");
    let hiz = &src[src.find("if (u.cfg1.w > 0.5) {").unwrap()..];
    let hiz = &hiz[..hiz.find("@compute").unwrap()];
    let w = hiz.find("hz_rej[rs] = pid;").expect("rejected write must sit inside the Hi-Z block");
    let rej = &hiz[..w];
    assert!(rej.contains("if (dn * 1.02 < hz) {"), "write must follow the Hi-Z reject condition");
    assert!(rej.contains("if (u.cfg3.w > 0.5) {"), "write must be gated by cfg3.w");
    assert!(rej.contains("atomicAdd(&qctl[Q_REJ], 1u)"), "count goes through Q_REJ");
    assert!(hiz.contains("if (rs < arrayLength(&hz_rej))"), "write must be bounds-checked");
    assert!(src.contains("atomicStore(&qctl[Q_REJ], 0u);"), "reset must clear the count");
}
