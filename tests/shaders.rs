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
    assert!(src.contains("fn recull("), "phase 2 entry point");
}

#[test]
fn queue_emit_uses_the_same_list_packing_as_the_dfs() {
    let src = include_str!("../src/cull.wgsl");
    let pack = "e0 | (e1 << 4u) | (e2 << 8u) | (e3 << 12u) | (d << 16u) | ((txh & 31u) << 22u) | ((tyh & 31u) << 27u)";
    assert_eq!(src.matches(pack).count(), 1, "the packing lives only in pack_list");
    assert_eq!(src.matches("= pack_list(").count(), 3, "dfs (both phases) and emit_tile must go through pack_list");
    let pid = "pid | (((txh >> 5u) | ((tyh >> 5u) << 3u)) << 26u)";
    assert_eq!(src.matches(pid).count(), 1);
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
    assert_eq!(src.matches("hz_rej[").count(), 2, "one write (patch_visible) and one read (recull)");
    assert_eq!(src.matches("hz_rej[rs] = pid;").count(), 1, "exactly one write to the rejected list");
    let pv = &src[src.find("fn patch_visible(").unwrap()..];
    let pv = &pv[..pv.find("\n}\n").unwrap()];
    let reject = pv.find("if (hiz_rejects(c, r)) {").expect("patch_visible must call hiz_rejects");
    let w = pv.find("hz_rej[rs] = pid;").expect("rejected write must sit in patch_visible");
    assert!(w > reject, "write must follow the Hi-Z reject condition");
    assert!(pv[reject..w].contains("if (u.cfg3.w > 0.5) {"), "write must be gated by cfg3.w");
    assert!(pv[reject..w].contains("atomicAdd(&qctl[Q_REJ], 1u)"), "count goes through Q_REJ");
    assert!(pv.contains("if (rs < arrayLength(&hz_rej))"), "write must be bounds-checked");
    assert!(src.contains("atomicStore(&qctl[Q_REJ], 0u);"), "reset must clear the count");
}

#[test]
fn recull_reuses_patch_r_hiz_test_and_list_packing() {
    let src = include_str!("../src/cull.wgsl");
    let rc = &src[src.find("fn recull(").unwrap()..];
    let rc = &rc[..rc.find("\n}\n").unwrap()];
    assert!(rc.contains("hiz_rejects(c, patch_r(pid))"), "recull must use the shared Hi-Z test and patch_r");
    assert!(rc.contains("dfs_emit(pid, true)"), "survivors take the shared DFS into lists2/args2");
    assert!(!rc.contains("hz_rej[rs]") && !rc.contains("atomicAdd(&qctl[Q_REJ]"), "phase 2 must not record rejects");
    assert!(!rc.contains("patch_visible("), "phase 2 re-tests Hi-Z only");
    assert!(src.contains("fn dfs_emit(pid: u32, second: bool)"));
    assert_eq!(src.matches("pack_list(pid, e0, e1, e2, e3, d, txl, tyl, txh, tyh)").count(), 3, "dfs phase 1, dfs phase 2 and emit_tile");
    assert!(src.contains("@group(0) @binding(13) var<storage, read_write> lists2") && src.contains("@group(0) @binding(14) var<storage, read_write> args2"));
}

#[test]
fn multi_instance_vertex_entry_exists_and_shares_the_core() {
    let src = include_str!("../src/shader.wgsl");
    assert!(src.contains("fn vs_mi("), "vs_mi entry missing");
    assert_eq!(src.matches("return vs_core(vi").count(), 2, "vs and vs_mi must both call vs_core");
    assert!(src.matches("lists[").count() == 1, "the lists decode must live only in vs_core");
}
