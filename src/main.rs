// mega-poly v2: GPU-driven procedural subdivision viewport (wgpu + winit)
//
// Every mesh is a set of quad patches (imported OBJ polygons are split into quads).
// Patches are tessellated in the vertex shader (Phong tessellation + per-patch displacement grid).
// A compute pass culls (frustum, normal cone, Hi-Z occlusion), picks per-edge LOD levels and
// builds indirect draw lists per level. Edge vertices snap to the coarser neighbour level -> no cracks.

use std::{
    collections::HashMap,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3, Vec4};
use wgpu::util::DeviceExt;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::*,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

const NL: usize = 10; // tile LOD levels 0..=9 (grid 1..512 per tile edge)
const MAX_LEVEL: usize = 10000; // user-facing subdivision level
const SHADER_MAX_LEVEL: usize = 24; // deepest level the f32 GPU path can resolve exactly
const IDX_MAX: usize = 9; // levels above this are drawn non-indexed (procedural indices)
const TILE_LEVEL: usize = 9;
const LIST_CAP: u32 = 262_144;
const NEAR: f32 = 1e-4;
const FOV_Y: f32 = std::f32::consts::FRAC_PI_4;
const SPH_P: i32 = 200; // sphere: 6*200*200 = 240000 patches -> 129T tris at level 14
const NOISE_AMP: f32 = 0.03;
const DISP_CLAMP: f32 = 0.3;
const OVERLAY_CAP: usize = 524_288;
const STAT_BASE: usize = 50;
const ARGS_U32: usize = 56;
const NO_TILE: u32 = 0xFFFF_FFFF;
const UNDO_SLOTS: u32 = 256;
const BRUSH_PATCH_CAP: usize = 1500;
const QUAD_BUDGET: f64 = 1_000_000.0;
const MIN_CAM_DIST: f64 = 1e-30;
const MIN_SURF: f64 = 1e-30;

const FACE_NI: [[i32; 3]; 6] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const FACE_RI: [[i32; 3]; 6] = [[0, 0, -1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0], [-1, 0, 0]];
const FACE_UI: [[i32; 3]; 6] = [[0, 1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1], [0, 1, 0], [0, 1, 0]];

// ---------------------------------------------------------------------------------------------
// GPU structs
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    planes: [[f32; 4]; 5],
    cam: [f32; 4],
    screen: [f32; 4],
    proj: [f32; 4],
    cfg0: [f32; 4],
    cfg1: [f32; 4],
    cfg2: [f32; 4],
    cfg3: [f32; 4],
    vpr: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OVert {
    pos: [f32; 2],
    col: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PBGpu {
    c: [f32; 4],
    cone: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrushU {
    pos: [f32; 4],
    p: [f32; 4],
    rx: [f32; 4],
    ry: [f32; 4],
    fw: [f32; 4],
}

// ---------------------------------------------------------------------------------------------
// Mesh data (CPU side)
// ---------------------------------------------------------------------------------------------

struct Mesh {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    quads: Vec<[u32; 4]>,
}

struct PatchCpu {
    center: Vec3,
    radius: f32,
}

fn sphere_mesh() -> Mesh {
    let p = SPH_P;
    let mut map: HashMap<[i32; 3], u32> = HashMap::new();
    let mut pos: Vec<Vec3> = Vec::new();
    let mut quads: Vec<[u32; 4]> = Vec::new();
    let w = |c: i32| (c as f32 / p as f32 * std::f32::consts::FRAC_PI_4).tan();
    let mut vid = |c: [i32; 3]| -> u32 {
        *map.entry(c).or_insert_with(|| {
            pos.push(Vec3::new(w(c[0]), w(c[1]), w(c[2])).normalize());
            (pos.len() - 1) as u32
        })
    };
    for f in 0..6 {
        let n = FACE_NI[f];
        let r = FACE_RI[f];
        let up = FACE_UI[f];
        let corner = |i: i32, j: i32| -> [i32; 3] {
            [
                n[0] * p + (2 * i - p) * r[0] + (2 * j - p) * up[0],
                n[1] * p + (2 * i - p) * r[1] + (2 * j - p) * up[1],
                n[2] * p + (2 * i - p) * r[2] + (2 * j - p) * up[2],
            ]
        };
        for j in 0..p {
            for i in 0..p {
                let a = vid(corner(i, j));
                let b = vid(corner(i + 1, j));
                let c = vid(corner(i + 1, j + 1));
                let d = vid(corner(i, j + 1));
                quads.push([a, b, c, d]);
            }
        }
    }
    let nrm = pos.clone();
    Mesh { pos, nrm, quads }
}

fn get_mid(map: &mut HashMap<(u32, u32), u32>, pos: &mut Vec<Vec3>, nrm: &mut Vec<Vec3>, a: u32, b: u32) -> u32 {
    let key = if a < b { (a, b) } else { (b, a) };
    if let Some(&i) = map.get(&key) {
        return i;
    }
    let p = (pos[a as usize] + pos[b as usize]) * 0.5;
    let n = (nrm[a as usize] + nrm[b as usize]).normalize_or_zero();
    let n = if n == Vec3::ZERO { nrm[a as usize] } else { n };
    pos.push(p);
    nrm.push(n);
    let i = (pos.len() - 1) as u32;
    map.insert(key, i);
    i
}

fn build_mesh(pos: Vec<Vec3>, faces: Vec<Vec<u32>>) -> Result<Mesh, String> {
    build_mesh_ex(pos, faces, true)
}

fn build_mesh_ex(mut pos: Vec<Vec3>, faces: Vec<Vec<u32>>, norm: bool) -> Result<Mesh, String> {
    if pos.is_empty() || faces.is_empty() {
        return Err("no geometry".to_string());
    }
    let mut mn = Vec3::splat(f32::MAX);
    let mut mx = Vec3::splat(f32::MIN);
    for p in &pos {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    let center = if norm { (mn + mx) * 0.5 } else { Vec3::ZERO };
    let mut rad = 0.0f32;
    for p in &pos {
        rad = rad.max((*p - center).length());
    }
    let inv = if norm { 1.0 / rad.max(1e-12) } else { 1.0 };
    for p in pos.iter_mut() {
        *p = (*p - center) * inv;
    }

    let mut nrm = vec![Vec3::ZERO; pos.len()];
    for f in &faces {
        let mut n = Vec3::ZERO;
        for i in 0..f.len() {
            n += pos[f[i] as usize].cross(pos[f[(i + 1) % f.len()] as usize]);
        }
        for &i in f {
            nrm[i as usize] += n;
        }
    }
    for n in nrm.iter_mut() {
        let m = n.normalize_or_zero();
        *n = if m == Vec3::ZERO { Vec3::Y } else { m };
    }

    let mut map: HashMap<(u32, u32), u32> = HashMap::new();
    let mut quads: Vec<[u32; 4]> = Vec::new();
    for f in &faces {
        let n = f.len();
        if n == 4 {
            quads.push([f[0], f[1], f[2], f[3]]);
            continue;
        }
        let mut cp = Vec3::ZERO;
        let mut cn = Vec3::ZERO;
        for &i in f {
            cp += pos[i as usize];
            cn += nrm[i as usize];
        }
        cp /= n as f32;
        let cn2 = cn.normalize_or_zero();
        pos.push(cp);
        nrm.push(if cn2 == Vec3::ZERO { Vec3::Y } else { cn2 });
        let fp = (pos.len() - 1) as u32;
        let mut mids: Vec<u32> = Vec::with_capacity(n);
        for i in 0..n {
            mids.push(get_mid(&mut map, &mut pos, &mut nrm, f[i], f[(i + 1) % n]));
        }
        for i in 0..n {
            quads.push([f[i], mids[i], fp, mids[(i + n - 1) % n]]);
        }
    }
    Ok(refine_mesh(Mesh { pos, nrm, quads }))
}

const MIN_PATCHES: usize = 200_000; // 200k patches * 2 * 4^14 = 107T tris at level 14
static REFINE_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(MIN_PATCHES);

fn refine_mesh(mut m: Mesh) -> Mesh {
    while m.quads.len() < REFINE_MIN.load(Ordering::Relaxed) {
        let nv = m.pos.len();
        let old = std::mem::take(&mut m.quads);
        let nq = old.len();
        let oldp = m.pos.clone();
        let fpts: Vec<Vec3> = old
            .iter()
            .map(|q| (oldp[q[0] as usize] + oldp[q[1] as usize] + oldp[q[2] as usize] + oldp[q[3] as usize]) * 0.25)
            .collect();
        let mut edges: HashMap<(u32, u32), (u32, [usize; 2])> = HashMap::new();
        let mut fsum = vec![Vec3::ZERO; nv];
        let mut cnt = vec![0u32; nv];
        for (fi, q) in old.iter().enumerate() {
            for k in 0..4 {
                let a = q[k];
                let b = q[(k + 1) % 4];
                let key = if a < b { (a, b) } else { (b, a) };
                let e = edges.entry(key).or_insert((0, [fi, fi]));
                if e.0 < 2 {
                    e.1[e.0 as usize] = fi;
                }
                e.0 += 1;
                fsum[a as usize] += fpts[fi];
                cnt[a as usize] += 1;
            }
        }
        let mut rsum = vec![Vec3::ZERO; nv];
        let mut bsum = vec![Vec3::ZERO; nv];
        let mut bcnt = vec![0u32; nv];
        let mut eidx: HashMap<(u32, u32), u32> = HashMap::with_capacity(edges.len());
        let mut epos: Vec<Vec3> = Vec::with_capacity(edges.len());
        for (&(a, b), &(c, fs)) in edges.iter() {
            let pa = oldp[a as usize];
            let pb = oldp[b as usize];
            let mid = (pa + pb) * 0.5;
            rsum[a as usize] += mid;
            rsum[b as usize] += mid;
            let ep = if c == 2 {
                (pa + pb + fpts[fs[0]] + fpts[fs[1]]) * 0.25
            } else {
                bsum[a as usize] += pb;
                bsum[b as usize] += pa;
                bcnt[a as usize] += 1;
                bcnt[b as usize] += 1;
                mid
            };
            eidx.insert((a, b), (nv + nq + epos.len()) as u32);
            epos.push(ep);
        }
        let mut np: Vec<Vec3> = Vec::with_capacity(nv + nq + epos.len());
        for v in 0..nv {
            let p = oldp[v];
            let n = cnt[v] as f32;
            let pv = if bcnt[v] > 0 {
                if bcnt[v] == 2 {
                    p * 0.75 + bsum[v] * 0.125
                } else {
                    p
                }
            } else if n > 0.0 {
                let f = fsum[v] / n;
                let r = rsum[v] / n;
                (f + r * 2.0 + p * (n - 3.0)) / n
            } else {
                p
            };
            np.push(pv);
        }
        np.extend_from_slice(&fpts);
        np.extend_from_slice(&epos);
        let key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
        let mut quads: Vec<[u32; 4]> = Vec::with_capacity(nq * 4);
        for (fi, q) in old.iter().enumerate() {
            let f = (nv + fi) as u32;
            let e01 = eidx[&key(q[0], q[1])];
            let e12 = eidx[&key(q[1], q[2])];
            let e23 = eidx[&key(q[2], q[3])];
            let e30 = eidx[&key(q[3], q[0])];
            quads.push([q[0], e01, f, e30]);
            quads.push([q[1], e12, f, e01]);
            quads.push([q[2], e23, f, e12]);
            quads.push([q[3], e30, f, e23]);
        }
        let mut nn = vec![Vec3::ZERO; np.len()];
        for q in &quads {
            let fnrm = (np[q[2] as usize] - np[q[0] as usize]).cross(np[q[3] as usize] - np[q[1] as usize]);
            for &i in q {
                nn[i as usize] += fnrm;
            }
        }
        for n in nn.iter_mut() {
            let z = n.normalize_or_zero();
            *n = if z == Vec3::ZERO { Vec3::Y } else { z };
        }
        m.pos = np;
        m.nrm = nn;
        m.quads = quads;
    }
    m
}


fn load_obj(path: &Path) -> Result<Mesh, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut pos: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f32> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                if c.len() == 3 {
                    pos.push(Vec3::new(c[0], c[1], c[2]));
                }
            }
            Some("f") => {
                let mut f: Vec<u32> = Vec::new();
                for tok in it {
                    let idx = tok.split('/').next().unwrap_or("");
                    if let Ok(i) = idx.parse::<i64>() {
                        let n = pos.len() as i64;
                        let k = if i > 0 { i - 1 } else { n + i };
                        if k >= 0 && k < n {
                            f.push(k as u32);
                        }
                    }
                }
                if f.len() >= 3 {
                    faces.push(f);
                }
            }
            _ => {}
        }
    }
    build_mesh(pos, faces)
}

struct LiveLink {
    rx: std::sync::mpsc::Receiver<Mesh>,
    ctl: std::sync::mpsc::Receiver<LiveMsg>,
    out: Arc<std::sync::Mutex<Option<std::net::TcpStream>>>,
    connected: Arc<AtomicBool>,
    port: u16,
    wtx: std::sync::mpsc::Sender<Vec<u8>>,
}

enum LiveMsg {
    Geo(LiveRaw),
    WinReq(u32, u32),
    View(u32, u32, [f32; 6]),
    ViewLocal(u32, u32, [f32; 6], u32),
    WinDelta(Vec<u32>, Vec<f32>, u32),
}

struct WinProxy {
    pc: u32,
    pids: Vec<u32>,
    g: usize,
    uid: Vec<u32>,
    base: Vec<f32>,
    r: f32,
    c: Vec3,
    disp: Vec<u8>,
    tmax: HashMap<u32, f32>,
    wgen: u32,
}

type LiveRaw = (Vec<Vec3>, Vec<Vec<u32>>);

fn live_read_msg(s: &mut std::net::TcpStream) -> Option<LiveMsg> {
    use std::io::Read;
    let mut hdr = [0u8; 12];
    s.read_exact(&mut hdr).ok()?;
    let a = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    match &hdr[0..4] {
        b"MPLK" => live_read_frame(s, hdr).map(LiveMsg::Geo),
        b"MPWR" => {
            let f = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
            Some(LiveMsg::WinReq(a, f))
        }
        b"MPVW" => {
            let f = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
            let mut vb = [0u8; 24];
            s.read_exact(&mut vb).ok()?;
            let g = |i: usize| f32::from_le_bytes([vb[i * 4], vb[i * 4 + 1], vb[i * 4 + 2], vb[i * 4 + 3]]);
            Some(LiveMsg::View(a, f, [g(0), g(1), g(2), g(3), g(4), g(5)]))
        }
        b"MPVL" => {
            let f = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
            let mut vb = [0u8; 28];
            s.read_exact(&mut vb).ok()?;
            let g = |i: usize| f32::from_le_bytes([vb[i * 4], vb[i * 4 + 1], vb[i * 4 + 2], vb[i * 4 + 3]]);
            let gn = u32::from_le_bytes([vb[24], vb[25], vb[26], vb[27]]);
            Some(LiveMsg::ViewLocal(a, f, [g(0), g(1), g(2), g(3), g(4), g(5)], gn))
        }
        b"MPWD" => {
            let n = a as usize;
            if n > (1 << 26) {
                return None;
            }
            let mut ib = vec![0u8; n * 4];
            s.read_exact(&mut ib).ok()?;
            let mut pb = vec![0u8; n * 12];
            s.read_exact(&mut pb).ok()?;
            let idx: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let pos: Vec<f32> = pb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let gn = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
            Some(LiveMsg::WinDelta(idx, pos, gn))
        }
        _ => None,
    }
}

fn live_read_frame(s: &mut std::net::TcpStream, hdr: [u8; 12]) -> Option<LiveRaw> {
    use std::io::Read;
    if &hdr[0..4] != b"MPLK" {
        return None;
    }
    let nv = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let nf = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    if nv == 0 || nf == 0 || nv > (1 << 26) || nf > (1 << 26) {
        return None;
    }
    let mut vb = vec![0u8; nv * 12];
    s.read_exact(&mut vb).ok()?;
    let mut cb = [0u8; 4];
    s.read_exact(&mut cb).ok()?;
    let nc = u32::from_le_bytes(cb) as usize;
    if nc > (1 << 28) {
        return None;
    }
    let mut sb = vec![0u8; nf * 4];
    s.read_exact(&mut sb).ok()?;
    let mut ib = vec![0u8; nc * 4];
    s.read_exact(&mut ib).ok()?;
    let f = |b: &[u8], i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    let mut pos: Vec<Vec3> = Vec::with_capacity(nv);
    for i in 0..nv {
        pos.push(Vec3::new(
            f32::from_bits(f(&vb, i * 3)),
            f32::from_bits(f(&vb, i * 3 + 1)),
            f32::from_bits(f(&vb, i * 3 + 2)),
        ));
    }
    let mut faces: Vec<Vec<u32>> = Vec::with_capacity(nf);
    let mut o = 0usize;
    for i in 0..nf {
        let n = f(&sb, i) as usize;
        if o + n > nc {
            break;
        }
        if n >= 3 {
            let mut face: Vec<u32> = Vec::with_capacity(n);
            let mut ok = true;
            for k in 0..n {
                let v = f(&ib, o + k);
                if v as usize >= nv {
                    ok = false;
                    break;
                }
                face.push(v);
            }
            if ok {
                faces.push(face);
            }
        }
        o += n;
    }
    if faces.is_empty() {
        return None;
    }
    Some((pos, faces))
}

fn start_live_link(port: u16) -> Option<LiveLink> {
    let (listener, port) = (port..port.saturating_add(10))
        .find_map(|p| std::net::TcpListener::bind(("127.0.0.1", p)).ok().map(|l| (l, p)))?;
    let (tx, rx) = std::sync::mpsc::channel::<Mesh>();
    let (ctl_tx, ctl_rx) = std::sync::mpsc::channel::<LiveMsg>();
    let connected = Arc::new(AtomicBool::new(false));
    let out: Arc<std::sync::Mutex<Option<std::net::TcpStream>>> = Arc::new(std::sync::Mutex::new(None));
    let latest: Arc<std::sync::Mutex<Option<LiveRaw>>> = Arc::new(std::sync::Mutex::new(None));
    {
        let latest = latest.clone();
        let connected = connected.clone();
        let out = out.clone();
        let gn = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let _ = s.set_nodelay(true);
                {
                    use std::io::Write;
                    if s.write_all(b"MPHI").is_err() {
                        continue;
                    }
                }
                let my = gn.fetch_add(1, Ordering::SeqCst) + 1;
                if let Ok(mut g) = out.lock() {
                    if let Some(old) = g.take() {
                        let _ = old.shutdown(std::net::Shutdown::Both);
                    }
                    *g = s.try_clone().ok();
                }
                connected.store(true, Ordering::Relaxed);
                let latest = latest.clone();
                let connected = connected.clone();
                let out = out.clone();
                let gn = gn.clone();
                let ctl_tx = ctl_tx.clone();
                std::thread::spawn(move || {
                    while let Some(msg) = live_read_msg(&mut s) {
                        if gn.load(Ordering::SeqCst) != my {
                            break;
                        }
                        match msg {
                            LiveMsg::Geo(raw) => {
                                if let Ok(mut g) = latest.lock() {
                                    *g = Some(raw);
                                }
                            }
                            other => {
                                let _ = ctl_tx.send(other);
                            }
                        }
                    }
                    if gn.load(Ordering::SeqCst) == my {
                        if let Ok(mut g) = out.lock() {
                            *g = None;
                        }
                        connected.store(false, Ordering::Relaxed);
                    }
                });
            }
        });
    }
    std::thread::spawn(move || loop {
        let raw = latest.lock().ok().and_then(|mut g| g.take());
        match raw {
            Some((pos, faces)) => {
                if let Ok(m) = build_mesh_ex(pos, faces, false) {
                    if tx.send(m).is_err() {
                        break;
                    }
                }
            }
            None => std::thread::sleep(std::time::Duration::from_millis(3)),
        }
    });
    let (wtx, wrx) = std::sync::mpsc::channel::<Vec<u8>>();
    {
        let out = out.clone();
        std::thread::spawn(move || {
            use std::io::Write;
            for bytes in wrx {
                let s = out.lock().ok().and_then(|g| g.as_ref().and_then(|s| s.try_clone().ok()));
                if let Some(mut s) = s {
                    let _ = s.write_all(&bytes);
                }
            }
        });
    }
    Some(LiveLink { rx, ctl: ctl_rx, out, connected, port, wtx })
}


struct MeshRef<'a> {
    pos: &'a [Vec3],
    nrm: &'a [Vec3],
    quads: &'a [[u32; 4]],
}

fn build_bounds(m: MeshRef) -> (Vec<PBGpu>, Vec<PatchCpu>) {
    let mut gpu = Vec::with_capacity(m.quads.len());
    let mut cpu = Vec::with_capacity(m.quads.len());
    for q in m.quads.iter() {
        let p = [
            m.pos[q[0] as usize],
            m.pos[q[1] as usize],
            m.pos[q[2] as usize],
            m.pos[q[3] as usize],
        ];
        let n = [
            m.nrm[q[0] as usize],
            m.nrm[q[1] as usize],
            m.nrm[q[2] as usize],
            m.nrm[q[3] as usize],
        ];
        let c = (p[0] + p[1] + p[2] + p[3]) * 0.25;
        let mut rad = 0.0f32;
        for k in 0..4 {
            rad = rad.max((p[k] - c).length());
        }
        rad = rad * 1.25 + 1e-30;
        let gn = (p[2] - p[0]).cross(p[3] - p[1]).normalize_or_zero();
        let axis = (n[0] + n[1] + n[2] + n[3] + gn).normalize_or_zero();
        let mut sinc = 1.0f32;
        if axis != Vec3::ZERO {
            let mut mind = 1.0f32;
            for v in [n[0], n[1], n[2], n[3], gn] {
                if v != Vec3::ZERO {
                    mind = mind.min(axis.dot(v));
                }
            }
            if mind > 0.0 {
                sinc = (1.0 - mind * mind).max(0.0).sqrt();
            }
        }
        gpu.push(PBGpu { c: [c.x, c.y, c.z, rad], cone: [axis.x, axis.y, axis.z, sinc] });
        cpu.push(PatchCpu { center: c, radius: rad });
    }
    (gpu, cpu)
}


// ---------------------------------------------------------------------------------------------
// GPU mesh
// ---------------------------------------------------------------------------------------------

struct PatchGrid {
    origin: Vec3,
    cell: f32,
    dim: [i32; 3],
    cells: Vec<Vec<u32>>,
    max_r: f32,
    avg_r: f32,
}

impl PatchGrid {
    fn build(pb: &[PatchCpu]) -> Self {
        let mut mn = Vec3::splat(f32::MAX);
        let mut mx = Vec3::splat(f32::MIN);
        let mut max_r = 0.0f32;
        let mut sum_r = 0.0f64;
        for p in pb {
            mn = mn.min(p.center);
            mx = mx.max(p.center);
            max_r = max_r.max(p.radius);
            sum_r += p.radius as f64;
        }
        if pb.is_empty() {
            mn = Vec3::ZERO;
            mx = Vec3::ZERO;
        }
        let ext = (mx - mn).max_element().max(1e-6);
        let n = ((pb.len() as f32 / 4.0).cbrt().ceil() as i32).clamp(1, 128);
        let cell = ext / n as f32 + 1e-6;
        let d = ((mx - mn) / cell).floor();
        let dim = [d.x as i32 + 1, d.y as i32 + 1, d.z as i32 + 1];
        let mut cells: Vec<Vec<u32>> = vec![Vec::new(); (dim[0] * dim[1] * dim[2]) as usize];
        for (i, p) in pb.iter().enumerate() {
            let c = ((p.center - mn) / cell).floor();
            let x = (c.x as i32).clamp(0, dim[0] - 1);
            let y = (c.y as i32).clamp(0, dim[1] - 1);
            let z = (c.z as i32).clamp(0, dim[2] - 1);
            cells[((z * dim[1] + y) * dim[0] + x) as usize].push(i as u32);
        }
        Self { origin: mn, cell, dim, cells, max_r, avg_r: (sum_r / pb.len().max(1) as f64) as f32 }
    }

    fn ray_candidates(&self, eye: Vec3, dir: Vec3, out: &mut Vec<u32>) {
        let rr = self.cell * 0.8761 + self.max_r;
        let kn = (self.max_r / self.cell).ceil().max(0.0) as i32;
        let total = self.dim[0] as i64 * self.dim[1] as i64 * self.dim[2] as i64;
        if kn > 2 || total <= 4096 {
            for z in 0..self.dim[2] {
                for y in 0..self.dim[1] {
                    for x in 0..self.dim[0] {
                        let list = &self.cells[((z * self.dim[1] + y) * self.dim[0] + x) as usize];
                        if list.is_empty() {
                            continue;
                        }
                        let cc = self.origin + Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) * self.cell;
                        let o = cc - eye;
                        let t = o.dot(dir);
                        let perp2 = (o.length_squared() - t * t).max(0.0);
                        if t + rr > 0.0 && perp2 <= rr * rr {
                            out.extend_from_slice(list);
                        }
                    }
                }
            }
            return;
        }
        let lo = self.origin - Vec3::splat(self.max_r);
        let hi = self.origin
            + Vec3::new(self.dim[0] as f32, self.dim[1] as f32, self.dim[2] as f32) * self.cell
            + Vec3::splat(self.max_r);
        let ea = eye.to_array();
        let da = dir.to_array();
        let la = lo.to_array();
        let ha = hi.to_array();
        let mut t0 = 0.0f32;
        let mut t1 = f32::MAX;
        for a in 0..3 {
            if da[a].abs() < 1e-12 {
                if ea[a] < la[a] || ea[a] > ha[a] {
                    return;
                }
            } else {
                let u = (la[a] - ea[a]) / da[a];
                let v = (ha[a] - ea[a]) / da[a];
                t0 = t0.max(u.min(v));
                t1 = t1.min(u.max(v));
            }
        }
        if t0 > t1 {
            return;
        }
        let oa = self.origin.to_array();
        let cs = self.cell;
        let mut cell = [0i32; 3];
        let mut step = [0i32; 3];
        let mut tmax = [f32::MAX; 3];
        let mut tdel = [f32::MAX; 3];
        for a in 0..3 {
            let pa = ea[a] + da[a] * t0;
            cell[a] = ((pa - oa[a]) / cs).floor() as i32;
            if da[a] > 1e-12 {
                step[a] = 1;
                tmax[a] = t0 + (oa[a] + (cell[a] + 1) as f32 * cs - pa) / da[a];
                tdel[a] = cs / da[a];
            } else if da[a] < -1e-12 {
                step[a] = -1;
                tmax[a] = t0 + (oa[a] + cell[a] as f32 * cs - pa) / da[a];
                tdel[a] = -cs / da[a];
            }
        }
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let max_iter = (self.dim[0] + self.dim[1] + self.dim[2]) as usize + 4 * kn as usize + 8;
        for _ in 0..max_iter {
            for dz in -kn..=kn {
                for dy in -kn..=kn {
                    for dx in -kn..=kn {
                        let x = cell[0] + dx;
                        let y = cell[1] + dy;
                        let z = cell[2] + dz;
                        if x < 0 || y < 0 || z < 0 || x >= self.dim[0] || y >= self.dim[1] || z >= self.dim[2] {
                            continue;
                        }
                        let ci = ((z * self.dim[1] + y) * self.dim[0] + x) as usize;
                        if seen.insert(ci) {
                            out.extend_from_slice(&self.cells[ci]);
                        }
                    }
                }
            }
            let ax = if tmax[0] <= tmax[1] && tmax[0] <= tmax[2] {
                0
            } else if tmax[1] <= tmax[2] {
                1
            } else {
                2
            };
            if tmax[ax] > t1 {
                break;
            }
            cell[ax] += step[ax];
            tmax[ax] += tdel[ax];
        }
    }
    fn query(&self, pb: &[PatchCpu], hit: Vec3, reach: f32, out: &mut Vec<u32>, cap: usize) {
        let e = Vec3::splat(reach + self.max_r);
        let lo = ((hit - e - self.origin) / self.cell).floor();
        let hi = ((hit + e - self.origin) / self.cell).floor();
        let x0 = (lo.x as i32).clamp(0, self.dim[0] - 1);
        let y0 = (lo.y as i32).clamp(0, self.dim[1] - 1);
        let z0 = (lo.z as i32).clamp(0, self.dim[2] - 1);
        let x1 = (hi.x as i32).clamp(0, self.dim[0] - 1);
        let y1 = (hi.y as i32).clamp(0, self.dim[1] - 1);
        let z1 = (hi.z as i32).clamp(0, self.dim[2] - 1);
        for z in z0..=z1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    for &i in &self.cells[((z * self.dim[1] + y) * self.dim[0] + x) as usize] {
                        let p = &pb[i as usize];
                        if (p.center - hit).length() < reach + p.radius {
                            out.push(i);
                            if out.len() > cap {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
}


struct MeshGpu {
    verts: wgpu::Buffer,
    quads: wgpu::Buffer,
    pbs: wgpu::Buffer,
    disp: wgpu::Buffer,
    dmax: wgpu::Buffer,
    lists: wgpu::Buffer,
    plist: wgpu::Buffer,
    ptable: wgpu::Buffer,
    max_tiles: u32,
    list_cap: u32,
    patch_count: u32,
    disp_res: u32,
    bytes: u64,
    cpu_pb: Vec<PatchCpu>,
    grid: PatchGrid,
    cbs: wgpu::Buffer,
    cpu_pos: Vec<Vec3>,
    cpu_nrm: Vec<Vec3>,
    cpu_quads: Vec<[u32; 4]>,
}


const ALPHA_RES: u32 = 256;

fn default_alpha() -> Vec<f32> {
    let n = ALPHA_RES as usize;
    let mut v = vec![0.0f32; n * n];
    for y in 0..n {
        for x in 0..n {
            let fx = (x as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let fy = (y as f32 + 0.5) / n as f32 * 2.0 - 1.0;
            let r = (fx * fx + fy * fy).sqrt();
            let ring = (1.0 - r).max(0.0);
            let bumps = 0.5 + 0.5 * (fx * 14.0).sin() * (fy * 14.0).sin();
            v[y * n + x] = ring.sqrt().min(1.0) * bumps;
        }
    }
    v
}

fn load_alpha_img(path: &Path, max_dim: u32) -> Result<(Vec<u8>, u32, u32), String> {
    let mut rd = image::ImageReader::open(path)
        .map_err(|e| e.to_string())?
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    rd.no_limits();
    let mut img = rd.decode().map_err(|e| e.to_string())?;
    let (w0, h0) = (img.width(), img.height());
    if w0 > max_dim || h0 > max_dim {
        let k = max_dim as f32 / w0.max(h0) as f32;
        img = img.resize_exact(
            ((w0 as f32 * k) as u32).max(1),
            ((h0 as f32 * k) as u32).max(1),
            image::imageops::FilterType::Triangle,
        );
    }
    let (w, h) = (img.width(), img.height());
    let rgba = img.into_rgba8();
    let mut v: Vec<u8> = Vec::with_capacity(w as usize * h as usize);
    for px in rgba.pixels() {
        let lum = (px.0[0] as u32 * 77 + px.0[1] as u32 * 150 + px.0[2] as u32 * 29) >> 8;
        v.push(((lum * px.0[3] as u32 + 127) / 255) as u8);
    }
    Ok((v, w, h))
}

fn make_alpha_tex(device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8], w: u32, h: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("alpha"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    tex.create_view(&Default::default())
}


fn make_cdata(pb_cpu: &[PatchCpu]) -> Vec<[f32; 4]> {
    let mut cdata: Vec<[f32; 4]> = Vec::new();
    for chunk in pb_cpu.chunks(64) {
        let mut c = Vec3::ZERO;
        for p in chunk {
            c += p.center;
        }
        c /= chunk.len() as f32;
        let mut r = 0.0f32;
        for p in chunk {
            r = r.max((p.center - c).length() + p.radius);
        }
        cdata.push([c.x, c.y, c.z, r * 1.01 + 1e-30]);
    }
    cdata
}

fn face_sums(pos: &[Vec3], quads: &[[u32; 4]]) -> Vec<Vec3> {
    let mut nn = vec![Vec3::ZERO; pos.len()];
    for q in quads {
        let f = (pos[q[2] as usize] - pos[q[0] as usize]).cross(pos[q[3] as usize] - pos[q[1] as usize]);
        for &i in q {
            nn[i as usize] += f;
        }
    }
    nn
}


fn upload_mesh(device: &wgpu::Device, mesh: &Mesh) -> Result<MeshGpu, String> {
    let pc = mesh.quads.len() as u32;
    let lim = device.limits();
    let maxb = (lim.max_storage_buffer_binding_size as u64).min(lim.max_buffer_size);
    let list_cap = pc.max(LIST_CAP);
    let lists_bytes = NL as u64 * list_cap as u64 * 16;
    if lists_bytes > maxb {
        return Err("mesh too large for this GPU's storage buffer limit".to_string());
    }
    let budget = (1024u64 << 20).min(maxb);
    let d = 256u32;
    let tile_bytes = (((d + 1) * (d + 1) + 1) & !1) as u64 * 2;
    let max_tiles = ((budget / tile_bytes).min(pc as u64)).max(1) as u32;
    let disp_bytes = max_tiles as u64 * tile_bytes;

    let mut vdata: Vec<[f32; 4]> = Vec::with_capacity(mesh.pos.len() * 2);
    for (p, n) in mesh.pos.iter().zip(mesh.nrm.iter()) {
        vdata.push([p.x, p.y, p.z, 0.0]);
        vdata.push([n.x, n.y, n.z, 0.0]);
    }
    let (pb_gpu, pb_cpu) = build_bounds(MeshRef { pos: &mesh.pos, nrm: &mesh.nrm, quads: &mesh.quads });

    let verts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("verts"),
        contents: bytemuck::cast_slice(&vdata),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let quads = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("quads"),
        contents: bytemuck::cast_slice(&mesh.quads),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let pbs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pbs"),
        contents: bytemuck::cast_slice(&pb_gpu),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let disp = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("disp"),
        size: disp_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let dmax = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dmax"),
        size: pc as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let lists = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lists"),
        size: lists_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let plist = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("plist"),
        size: pc as u64 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let ptable = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ptable"),
        contents: bytemuck::cast_slice(&vec![NO_TILE; pc as usize]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let cdata = make_cdata(&pb_cpu);
    let cbs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cbs"),
        contents: bytemuck::cast_slice(&cdata),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let grid = PatchGrid::build(&pb_cpu);
    let bytes = (vdata.len() * 16) as u64
        + mesh.quads.len() as u64 * 16
        + pc as u64 * 32
        + disp_bytes
        + pc as u64 * 4
        + lists_bytes
        + pc as u64 * 4;
    Ok(MeshGpu {
        verts,
        quads,
        pbs,
        disp,
        dmax,
        lists,
        plist,
        ptable,
        max_tiles,
        list_cap,
        patch_count: pc,
        disp_res: d,
        bytes,
        cpu_pb: pb_cpu,
        grid,
        cbs,
        cpu_pos: mesh.pos.clone(),
        cpu_nrm: mesh.nrm.clone(),
        cpu_quads: mesh.quads.clone(),
    })
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let v = mant as f32 / 1024.0 * 2f32.powi(-14);
            if sign == 1 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
    }
}

fn tile_max_f16(b: &[u8], tw: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for t in 0..n {
        let mut m = 0.0f32;
        for k in 0..tw / 2 {
            let o = t * tw + k * 2;
            m = m.max(f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]])).abs());
        }
        out[t] = m;
    }
    out
}


fn noise_cpu(p: Vec3) -> f32 {
    let a = (p.x * 7.0 + (p.y * 5.0).sin()).sin() * (p.y * 6.0 + (p.z * 4.0).sin()).sin() * (p.z * 8.0 + (p.x * 3.0).sin()).sin();
    let b = (p.x * 23.0).sin() * (p.y * 29.0).sin() * (p.z * 31.0).sin();
    a * 0.6 + b * 0.25
}

#[derive(Default)]
struct FastH(u64);

impl std::hash::Hasher for FastH {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 { 0xcbf29ce484222325u64 } else { self.0 };
        for &b in bytes {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        self.0 = h;
    }
}


struct ExportCtx<'a> {
    pos: &'a [Vec3],
    nrm: &'a [Vec3],
    quads: &'a [[u32; 4]],
    page: &'a [u32],
    disp: &'a [u8],
    d: usize,
    stride: usize,
    noise: bool,
}

impl<'a> ExportCtx<'a> {
    fn eval_pos(&self, pid: usize, u: f32, v: f32) -> Vec3 {
        let q = self.quads[pid];
        let p0 = self.pos[q[0] as usize];
        let p1 = self.pos[q[1] as usize];
        let p2 = self.pos[q[2] as usize];
        let p3 = self.pos[q[3] as usize];
        let n0 = self.nrm[q[0] as usize];
        let n1 = self.nrm[q[1] as usize];
        let n2 = self.nrm[q[2] as usize];
        let n3 = self.nrm[q[3] as usize];
        let w0 = (1.0 - u) * (1.0 - v);
        let w1 = u * (1.0 - v);
        let w2 = u * v;
        let w3 = (1.0 - u) * v;
        let p = p0 * w0 + p1 * w1 + p2 * w2 + p3 * w3;
        let q0 = p - (p - p0).dot(n0) * n0;
        let q1 = p - (p - p1).dot(n1) * n1;
        let q2 = p - (p - p2).dot(n2) * n2;
        let q3 = p - (p - p3).dot(n3) * n3;
        let ph = q0 * w0 + q1 * w1 + q2 * w2 + q3 * w3;
        p * 0.25 + ph * 0.75
    }

    fn eval_nrm(&self, pid: usize, u: f32, v: f32) -> Vec3 {
        let q = self.quads[pid];
        let w0 = (1.0 - u) * (1.0 - v);
        let w1 = u * (1.0 - v);
        let w2 = u * v;
        let w3 = (1.0 - u) * v;
        let n = self.nrm[q[0] as usize] * w0
            + self.nrm[q[1] as usize] * w1
            + self.nrm[q[2] as usize] * w2
            + self.nrm[q[3] as usize] * w3;
        n.normalize_or_zero()
    }

    fn patch_s(&self, pid: usize) -> f32 {
        let q = self.quads[pid];
        let a = (self.pos[q[2] as usize] - self.pos[q[0] as usize]).abs();
        let b = (self.pos[q[3] as usize] - self.pos[q[1] as usize]).abs();
        a.max_element().max(b.max_element()) + 1e-30
    }
    fn disp_at(&self, pid: usize, u: f32, v: f32) -> f32 {
        let tile = self.page[pid];
        if tile == NO_TILE {
            return 0.0;
        }
        let d = self.d;
        let s = d + 1;
        let fx = u * d as f32;
        let fy = v * d as f32;
        let x0 = (fx as usize).min(d - 1);
        let y0 = (fy as usize).min(d - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let b = tile as usize * self.stride;
        let h = |gi: usize| -> f32 {
            let o = gi * 2;
            if o + 1 >= self.disp.len() {
                0.0
            } else {
                f16_to_f32(u16::from_le_bytes([self.disp[o], self.disp[o + 1]]))
            }
        };
        let d00 = h(b + y0 * s + x0);
        let d10 = h(b + y0 * s + x0 + 1);
        let d01 = h(b + (y0 + 1) * s + x0);
        let d11 = h(b + (y0 + 1) * s + x0 + 1);
        let a = d00 + (d10 - d00) * tx;
        let c = d01 + (d11 - d01) * tx;
        (a + (c - a) * ty) * self.patch_s(pid)
    }

    fn surf(&self, pid: usize, u: f32, v: f32) -> Vec3 {
        let pos = self.eval_pos(pid, u, v);
        let n = self.eval_nrm(pid, u, v);
        let mut dd = self.disp_at(pid, u, v);
        if self.noise {
            dd += NOISE_AMP * noise_cpu(pos);
        }
        pos + n * dd
    }

    fn vertex(&self, pid: usize, u: f32, v: f32) -> (Vec3, Vec3) {
        let p = self.surf(pid, u, v);
        let n = self.eval_nrm(pid, u, v);
        let eps = 0.5 / self.d as f32;
        let tu = self.surf(pid, (u + eps).min(1.0), v) - self.surf(pid, (u - eps).max(0.0), v);
        let tv = self.surf(pid, u, (v + eps).min(1.0)) - self.surf(pid, u, (v - eps).max(0.0));
        let cr = tu.cross(tv);
        let l = cr.length_squared();
        let nn = if l > 1e-30 { cr / l.sqrt() } else { n };
        (p, nn)
    }
}


enum FP {
    I(i32),
    L(i64),
    S(String),
}

struct FNode {
    name: &'static str,
    props: Vec<FP>,
    ch: Vec<FNode>,
    extra: u64,
}

impl FNode {
    fn new(name: &'static str, props: Vec<FP>, ch: Vec<FNode>) -> Self {
        Self { name, props, ch, extra: 0 }
    }

    fn plen(&self) -> u64 {
        self.props
            .iter()
            .map(|p| match p {
                FP::I(_) => 5u64,
                FP::L(_) => 9u64,
                FP::S(s) => 5 + s.len() as u64,
            })
            .sum()
    }

    fn size(&self) -> u64 {
        let mut s = 25 + self.name.len() as u64 + self.plen();
        if !self.ch.is_empty() || self.extra > 0 {
            s += self.ch.iter().map(|c| c.size()).sum::<u64>() + self.extra + 25;
        }
        s
    }

    fn write_head(&self, start: u64, out: &mut Vec<u8>) {
        out.extend_from_slice(&(start + self.size()).to_le_bytes());
        out.extend_from_slice(&(self.props.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.plen().to_le_bytes());
        out.push(self.name.len() as u8);
        out.extend_from_slice(self.name.as_bytes());
        for p in &self.props {
            match p {
                FP::I(v) => {
                    out.push(b'I');
                    out.extend_from_slice(&v.to_le_bytes());
                }
                FP::L(v) => {
                    out.push(b'L');
                    out.extend_from_slice(&v.to_le_bytes());
                }
                FP::S(s) => {
                    out.push(b'S');
                    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
            }
        }
    }

    fn write(&self, start: u64, out: &mut Vec<u8>) {
        self.write_head(start, out);
        if !self.ch.is_empty() {
            let mut p = start + 25 + self.name.len() as u64 + self.plen();
            for c in &self.ch {
                c.write(p, out);
                p += c.size();
            }
            out.extend_from_slice(&[0u8; 25]);
        }
    }
}

fn fbx_arr_size(name: &str, bytes: u64) -> u64 {
    25 + name.len() as u64 + 13 + bytes
}

fn fbx_arr_head(start: u64, name: &str, tc: u8, count: u32, bytes: u64, out: &mut Vec<u8>) {
    out.extend_from_slice(&(start + fbx_arr_size(name, bytes)).to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&(13 + bytes).to_le_bytes());
    out.push(name.len() as u8);
    out.extend_from_slice(name.as_bytes());
    out.push(tc);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(bytes as u32).to_le_bytes());
}

struct FbxOut {
    w: std::io::BufWriter<std::fs::File>,
    pos: u64,
}

impl FbxOut {
    fn put(&mut self, b: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        self.w.write_all(b)?;
        self.pos += b.len() as u64;
        Ok(())
    }
}


// ---------------------------------------------------------------------------------------------
// MPZ1: compact procedural-patch format
//   header | cage (u16x3 pos + i16x2 octahedral normal per vertex) | quads (zigzag varint deltas)
//   | tile->patch table (varint deltas) | per tile: f32 scale + 8-bit planar-predicted residuals
//   (zero runs collapsed). The polygon count is unbounded: only the cage and sparse detail is stored.
// ---------------------------------------------------------------------------------------------

fn zz(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzz(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

fn put_var(o: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        o.push((v as u8) | 0x80);
        v >>= 7;
    }
    o.push(v as u8);
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let e = self.p.checked_add(n)?;
        let s = self.b.get(self.p..e)?;
        self.p = e;
        Some(s)
    }
    fn left(&self) -> usize {
        self.b.len() - self.p
    }
    fn u16(&mut self) -> Option<u16> {
        let s = self.take(2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Option<u32> {
        let s = self.take(4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_bits(self.u32()?))
    }
    fn var(&mut self) -> Option<u64> {
        let mut v = 0u64;
        let mut s = 0u32;
        loop {
            let b = *self.b.get(self.p)?;
            self.p += 1;
            v |= ((b & 0x7f) as u64) << s;
            if b & 0x80 == 0 {
                return Some(v);
            }
            s += 7;
            if s > 63 {
                return None;
            }
        }
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut h = (m >> shift) as u16;
        if (m >> (shift - 1)) & 1 == 1 {
            h += 1;
        }
        return sign | h;
    }
    let mut h = sign | ((e as u16) << 10) | ((mant >> 13) as u16);
    if mant & 0x1000 != 0 {
        h = h.wrapping_add(1);
    }
    h
}

fn oct_enc(n: Vec3) -> [i16; 2] {
    let l = n.x.abs() + n.y.abs() + n.z.abs();
    if l < 1e-20 {
        return [0, 0];
    }
    let a = n / l;
    let (mut x, mut y) = (a.x, a.y);
    if a.z < 0.0 {
        let ox = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = ox;
        y = oy;
    }
    [
        (x * 32767.0).round().clamp(-32767.0, 32767.0) as i16,
        (y * 32767.0).round().clamp(-32767.0, 32767.0) as i16,
    ]
}

fn oct_dec(ex: f32, ey: f32) -> Vec3 {
    let mut x = ex;
    let mut y = ey;
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let ox = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = ox;
        y = oy;
    }
    let n = Vec3::new(x, y, z).normalize_or_zero();
    if n == Vec3::ZERO {
        Vec3::Y
    } else {
        n
    }
}

fn mpz_pred(q: &[i32], x: usize, y: usize, s: usize) -> i32 {
    let i = y * s + x;
    if x > 0 && y > 0 {
        (q[i - 1] + q[i - s] - q[i - s - 1]).clamp(-127, 127)
    } else if x > 0 {
        q[i - 1]
    } else if y > 0 {
        q[i - s]
    } else {
        0
    }
}

fn mpz_encode(
    pos: &[Vec3],
    nrm: &[Vec3],
    quads: &[[u32; 4]],
    page: &[u32],
    n: u32,
    d: u32,
    disp: &[u8],
    noise: bool,
) -> Vec<u8> {
    let mut o: Vec<u8> = Vec::new();
    o.extend_from_slice(b"MPZ1");
    for v in [quads.len() as u32, pos.len() as u32, n, d, noise as u32] {
        o.extend_from_slice(&v.to_le_bytes());
    }
    let mut mn = Vec3::splat(f32::MAX);
    let mut mx = Vec3::splat(f32::MIN);
    for p in pos {
        mn = mn.min(*p);
        mx = mx.max(*p);
    }
    if pos.is_empty() {
        mn = Vec3::ZERO;
        mx = Vec3::ZERO;
    }
    let ext = (mx - mn).max(Vec3::splat(1e-12));
    for v in [mn.x, mn.y, mn.z, ext.x, ext.y, ext.z] {
        o.extend_from_slice(&v.to_le_bytes());
    }
    for i in 0..pos.len() {
        let q = (pos[i] - mn) / ext;
        for c in [q.x, q.y, q.z] {
            let v = (c * 65535.0).round().clamp(0.0, 65535.0) as u16;
            o.extend_from_slice(&v.to_le_bytes());
        }
        for c in oct_enc(nrm[i]) {
            o.extend_from_slice(&c.to_le_bytes());
        }
    }
    let mut prev = 0i64;
    for q in quads {
        for &i in q {
            put_var(&mut o, zz(i as i64 - prev));
            prev = i as i64;
        }
    }
    let mut pids = vec![0u32; n as usize];
    for (pid, &t) in page.iter().enumerate() {
        if t != NO_TILE && (t as usize) < pids.len() {
            pids[t as usize] = pid as u32;
        }
    }
    let mut pp = 0i64;
    for &p in &pids {
        put_var(&mut o, zz(p as i64 - pp));
        pp = p as i64;
    }
    let s = d as usize + 1;
    let texels = s * s;
    let tw = ((texels + 1) & !1) * 2;
    for t in 0..n as usize {
        let base = t * tw;
        let hv = |i: usize| -> f32 {
            let k = base + i * 2;
            if k + 1 >= disp.len() {
                0.0
            } else {
                f16_to_f32(u16::from_le_bytes([disp[k], disp[k + 1]]))
            }
        };
        let mut mxa = 0.0f32;
        for i in 0..texels {
            let a = hv(i).abs();
            if a > mxa {
                mxa = a;
            }
        }
        if !(mxa > 0.0) {
            o.extend_from_slice(&0.0f32.to_le_bytes());
            o.extend_from_slice(&0u32.to_le_bytes());
            continue;
        }
        let q: Vec<i32> = (0..texels).map(|i| (hv(i) / mxa * 127.0).round().clamp(-127.0, 127.0) as i32).collect();
        let mut pay: Vec<u8> = Vec::new();
        let mut run = 0u64;
        for i in 0..texels {
            let r = q[i] - mpz_pred(&q, i % s, i / s, s);
            if r == 0 {
                run += 1;
            } else {
                if run > 0 {
                    pay.push(0);
                    put_var(&mut pay, run);
                    run = 0;
                }
                put_var(&mut pay, zz(r as i64));
            }
        }
        if run > 0 {
            pay.push(0);
            put_var(&mut pay, run);
        }
        o.extend_from_slice(&mxa.to_le_bytes());
        o.extend_from_slice(&(pay.len() as u32).to_le_bytes());
        o.extend_from_slice(&pay);
    }
    o
}

struct MpzData {
    mesh: Mesh,
    page: Vec<u32>,
    n: u32,
    d: u32,
    disp: Vec<u8>,
    tile_max: Vec<f32>,
    noise: bool,
}

fn mpz_decode(b: &[u8]) -> Option<MpzData> {
    let mut r = Rd { b, p: 0 };
    if r.take(4)? != &b"MPZ1"[..] {
        return None;
    }
    let pc = r.u32()? as usize;
    let vc = r.u32()? as usize;
    let n = r.u32()? as usize;
    let d = r.u32()? as usize;
    let flags = r.u32()?;
    if d == 0 || d > 1024 || n > pc || pc > (1 << 28) || vc > (1 << 28) {
        return None;
    }
    let mut f = [0f32; 6];
    for v in f.iter_mut() {
        *v = r.f32()?;
    }
    if r.left() < vc * 10 {
        return None;
    }
    let mn = Vec3::new(f[0], f[1], f[2]);
    let ext = Vec3::new(f[3], f[4], f[5]);
    let mut pos: Vec<Vec3> = Vec::with_capacity(vc);
    let mut nrm: Vec<Vec3> = Vec::with_capacity(vc);
    for _ in 0..vc {
        let x = r.u16()? as f32 / 65535.0;
        let y = r.u16()? as f32 / 65535.0;
        let z = r.u16()? as f32 / 65535.0;
        pos.push(mn + Vec3::new(x, y, z) * ext);
        let ox = r.u16()? as i16 as f32 / 32767.0;
        let oy = r.u16()? as i16 as f32 / 32767.0;
        nrm.push(oct_dec(ox, oy));
    }
    if r.left() < pc * 4 {
        return None;
    }
    let mut quads: Vec<[u32; 4]> = Vec::with_capacity(pc);
    let mut prev = 0i64;
    for _ in 0..pc {
        let mut q = [0u32; 4];
        for k in 0..4 {
            let v = prev + unzz(r.var()?);
            if v < 0 || v >= vc as i64 {
                return None;
            }
            q[k] = v as u32;
            prev = v;
        }
        quads.push(q);
    }
    let mut page = vec![NO_TILE; pc];
    let mut pp = 0i64;
    for t in 0..n {
        pp += unzz(r.var()?);
        if pp < 0 || pp >= pc as i64 {
            return None;
        }
        page[pp as usize] = t as u32;
    }
    let s = d + 1;
    let texels = s * s;
    let tw = ((texels + 1) & !1) * 2;
    if (n as u64) * (tw as u64) > (1u64 << 32) {
        return None;
    }
    let mut disp = vec![0u8; n * tw];
    let mut tile_max = vec![0.0f32; n];
    for t in 0..n {
        let scale = r.f32()?;
        let len = r.u32()? as usize;
        let pay = r.take(len)?;
        if len == 0 {
            continue;
        }
        let mut pr = Rd { b: pay, p: 0 };
        let mut q = vec![0i32; texels];
        let mut i = 0usize;
        while i < texels {
            let v = pr.var()?;
            if v == 0 {
                let run = pr.var()? as usize;
                if run == 0 || i + run > texels {
                    return None;
                }
                for _ in 0..run {
                    q[i] = mpz_pred(&q, i % s, i / s, s);
                    i += 1;
                }
            } else {
                q[i] = (mpz_pred(&q, i % s, i / s, s) + unzz(v) as i32).clamp(-127, 127);
                i += 1;
            }
        }
        let mut qm = 0i32;
        for i in 0..texels {
            qm = qm.max(q[i].abs());
            let h = f32_to_f16(q[i] as f32 / 127.0 * scale);
            let k = t * tw + i * 2;
            disp[k] = (h & 0xff) as u8;
            disp[k + 1] = (h >> 8) as u8;
        }
        tile_max[t] = scale * qm as f32 / 127.0;
    }
    Some(MpzData {
        mesh: Mesh { pos, nrm, quads },
        page,
        n: n as u32,
        d: d as u32,
        disp,
        tile_max,
        noise: flags & 1 != 0,
    })
}


fn build_indices(r: u32) -> Vec<u32> {
    let s = r + 1;
    let mut v = Vec::with_capacity((r * r * 6) as usize);
    for j in 0..r {
        for i in 0..r {
            let a = j * s + i;
            let b = a + 1;
            let c = a + s;
            let d = c + 1;
            v.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    v
}

fn frustum_planes(m: &Mat4) -> [Vec4; 5] {
    let (r0, r1, r2, r3) = (m.row(0), m.row(1), m.row(2), m.row(3));
    let mut p = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2];
    for pl in p.iter_mut() {
        let l = pl.truncate().length();
        *pl /= l;
    }
    p
}

// ---------------------------------------------------------------------------------------------
// Tiny overlay: colored rects + 5x7 bitmap font
// ---------------------------------------------------------------------------------------------

fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        ',' => [0, 0, 0, 0, 0x0C, 0x04, 0x08],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '×' => [0, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0],
        '·' => [0, 0, 0, 0x04, 0, 0, 0],
        '−' => [0, 0, 0, 0x1F, 0, 0, 0],
        '–' => [0, 0, 0, 0x1F, 0, 0, 0],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        _ => [0; 7],
    }
}

struct Overlay {
    v: Vec<OVert>,
    w: f32,
    h: f32,
}

impl Overlay {
    fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, c: [f32; 4]) {
        let x0 = x / self.w * 2.0 - 1.0;
        let x1 = (x + w) / self.w * 2.0 - 1.0;
        let y0 = 1.0 - y / self.h * 2.0;
        let y1 = 1.0 - (y + h) / self.h * 2.0;
        for p in [[x0, y0], [x0, y1], [x1, y1], [x0, y0], [x1, y1], [x1, y0]] {
            self.v.push(OVert { pos: p, col: c });
        }
    }

}

#[derive(Clone, Copy, PartialEq)]
enum Action {
    SubdivUp,
    SubdivDown,
    ToggleLod,
    ToggleOcclusion,
    ToggleWire,
    ToggleHeat,
    ToggleSculpt,
    ToggleNoise,
    ToggleVsync,
    ToggleCull,
    CycleBrush,
    ToggleFollow,
    ToggleAuto,
    ToggleDeform,
    ToggleAlphaRot,
    SetView(u32),
    SetBrush(u32),
    SaveMpz,
    LoadMpz,
    Export1M,
    Export10M,
    Export100M,
    ExportFbx1M,
    ExportFbx10M,
    ExportFbx100M,
    ToggleLinkLive,
    LinkGrab,
    LinkBudget,
    LinkDisconnect,
    ToggleLinkWhole,
    ToggleRegionSelect,
    ClearRegion,
}

struct Button {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    action: Action,
}

fn human(n: f64) -> String {
    if !n.is_finite() {
        return ">1e308".to_string();
    }
    if n >= 1e15 {
        format!("{:.2e}", n)
    } else if n >= 1e12 {
        format!("{:.2}T", n / 1e12)
    } else if n >= 1e9 {
        format!("{:.2}B", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.1}M", n / 1e6)
    } else if n >= 1e3 {
        format!("{:.1}K", n / 1e3)
    } else {
        format!("{:.0}", n)
    }
}

fn human_words(n: f64) -> String {
    if !n.is_finite() {
        return ">1e308".to_string();
    }
    const NAMES: [&str; 11] = [
        "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion", "sextillion", "septillion",
        "octillion", "nonillion",
    ];
    if n < 1000.0 {
        return format!("{:.0}", n);
    }
    let mut idx = 0usize;
    let mut v = n;
    while v >= 1000.0 && idx < 10 {
        v /= 1000.0;
        idx += 1;
    }
    if v >= 1000.0 {
        return format!("{:.2e}", n);
    }
    let s = if v >= 100.0 {
        format!("{:.0}", v)
    } else if v >= 10.0 {
        format!("{:.1}", v)
    } else {
        format!("{:.2}", v)
    };
    let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
    format!("{} {}", s, NAMES[idx])
}

fn commas(n: u64) -> String {
    let s = n.to_string();
    let b = s.as_bytes();
    let mut o = String::new();
    for (i, c) in b.iter().enumerate() {
        if i > 0 && (b.len() - i) % 3 == 0 {
            o.push(',');
        }
        o.push(*c as char);
    }
    o
}

fn lin_ch(x: f32, srgb: bool) -> f32 {
    if !srgb {
        x
    } else if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

struct Ui {
    ov: Overlay,
    k: f32,
    srgb: bool,
    buttons: Vec<Button>,
}

impl Ui {
    fn c(&self, hex: u32, a: f32) -> [f32; 4] {
        let f = |v: u32| lin_ch((v & 255) as f32 / 255.0, self.srgb);
        [f(hex >> 16), f(hex >> 8), f(hex), a]
    }

    fn fill(&mut self, x: f32, y: f32, w: f32, h: f32, hex: u32, a: f32) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let k = self.k;
        let x0 = (x * k).round();
        let y0 = (y * k).round();
        let x1 = ((x + w) * k).round().max(x0 + 1.0);
        let y1 = ((y + h) * k).round().max(y0 + 1.0);
        let c = self.c(hex, a);
        self.ov.rect(x0, y0, x1 - x0, y1 - y0, c);
    }

    fn hot(&mut self, x: f32, y: f32, w: f32, h: f32, action: Action) {
        let k = self.k;
        self.buttons.push(Button { x: x * k, y: y * k, w: w * k, h: h * k, action });
    }

    fn ts(&self, fs: f32) -> f32 {
        let t = fs * self.k / 10.5;
        if self.k < 1.25 {
            t.round().max(1.0)
        } else {
            ((t * 2.0).round() / 2.0).max(1.0)
        }
    }

    fn tw(&self, s: &str, fs: f32) -> f32 {
        let t = self.ts(fs);
        (s.chars().count() as f32 * 6.0 * t - t) / self.k
    }

    fn textc(&mut self, x: f32, cy: f32, fs: f32, s: &str, hex: u32) {
        let t = self.ts(fs);
        let px = (x * self.k).round();
        let py = (cy * self.k - 3.5 * t).round();
        let col = self.c(hex, 1.0);
        let mut cx = px;
        for ch in s.chars() {
            let g = glyph(ch.to_ascii_uppercase());
            for (row, bits) in g.iter().enumerate() {
                let mut c = 0;
                while c < 5 {
                    if bits & (0x10 >> c) != 0 {
                        let st = c;
                        while c < 5 && bits & (0x10 >> c) != 0 {
                            c += 1;
                        }
                        let x0 = (cx + st as f32 * t).round();
                        let x1 = (cx + c as f32 * t).round();
                        let y0 = (py + row as f32 * t).round();
                        let y1 = (py + (row as f32 + 1.0) * t).round();
                        self.ov.rect(x0, y0, x1 - x0, y1 - y0, col);
                    } else {
                        c += 1;
                    }
                }
            }
            cx += 6.0 * t;
        }
    }

    fn textr(&mut self, xr: f32, cy: f32, fs: f32, s: &str, hex: u32) {
        let w = self.tw(s, fs);
        self.textc(xr - w, cy, fs, s, hex);
    }

    fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, th: f32, hex: u32) {
        let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt() * self.k;
        let n = len.ceil().max(1.0) as u32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            self.fill(x0 + (x1 - x0) * t - th * 0.5, y0 + (y1 - y0) * t - th * 0.5, th, th, hex, 1.0);
        }
    }

    fn dashed(&mut self, x: f32, y: f32, w: f32, h: f32, hex: u32) {
        let mut p = 0.0f32;
        while p < w {
            let l = (w - p).min(4.0);
            self.fill(x + p, y, l, 1.0, hex, 1.0);
            self.fill(x + p, y + h - 1.0, l, 1.0, hex, 1.0);
            p += 7.0;
        }
        let mut p = 0.0f32;
        while p < h {
            let l = (h - p).min(4.0);
            self.fill(x, y + p, 1.0, l, hex, 1.0);
            self.fill(x + w - 1.0, y + p, 1.0, l, hex, 1.0);
            p += 7.0;
        }
    }

    fn header(&mut self, x: f32, y: f32, w: f32, label: &str, right: Option<&str>, pad: f32) {
        self.fill(x, y, w, 26.0, 0x232529, 1.0);
        self.fill(x, y, w, 1.0, 0x2a2c31, 1.0);
        self.fill(x, y + 25.0, w, 1.0, 0x2a2c31, 1.0);
        self.textc(x + pad, y + 13.0, 11.0, label, 0x9aa0aa);
        if let Some(r) = right {
            self.textr(x + w - pad, y + 13.0, 11.0, r, 0x9aa0aa);
        }
    }

    fn slider(&mut self, x: f32, y: f32, w: f32, label: &str, val: &str, frac: f32, accent: u32) {
        self.textc(x, y + 7.5, 12.0, label, 0xdcdfe4);
        self.textr(x + w, y + 7.5, 12.0, val, accent);
        self.fill(x, y + 21.0, w, 4.0, 0x2c2e34, 1.0);
        self.fill(x, y + 21.0, w * frac.clamp(0.0, 1.0), 4.0, accent, 1.0);
    }

    fn toggle(&mut self, x: f32, y: f32, w: f32, label: &str, on: bool, a: Action, accent: u32) {
        self.textc(x, y + 15.0, 12.0, label, 0xdcdfe4);
        let tx = x + w - 32.0;
        let ty = y + 7.0;
        self.fill(tx, ty, 32.0, 16.0, if on { accent } else { 0x3a3d45 }, 1.0);
        let kx = if on { tx + 32.0 - 2.0 - 12.0 } else { tx + 2.0 };
        self.fill(kx, ty + 2.0, 12.0, 12.0, if on { 0x04101f } else { 0xdcdfe4 }, 1.0);
        self.hot(x, y, w, 30.0, a);
    }

    fn button(&mut self, x: f32, y: f32, w: f32, h: f32, label: &str, bg: u32, border: Option<u32>, fg: u32, fs: f32, a: Action) {
        match border {
            Some(b) => {
                self.fill(x, y, w, h, b, 1.0);
                self.fill(x + 1.0, y + 1.0, w - 2.0, h - 2.0, bg, 1.0);
            }
            None => self.fill(x, y, w, h, bg, 1.0),
        }
        let tw = self.tw(label, fs);
        self.textc(x + (w - tw) / 2.0, y + h / 2.0, fs, label, fg);
        self.hot(x, y, w, h, a);
    }

    fn icon(&mut self, i: usize, x: f32, y: f32, col: u32) {
        let s = 20.0 / 22.0;
        let (pts, closed, extra): (Vec<(f32, f32)>, bool, Option<((f32, f32), (f32, f32))>) = match i {
            0 => (vec![(4.0, 18.0), (8.0, 17.0), (17.0, 8.0), (14.0, 5.0), (5.0, 14.0)], true, None),
            1 => (
                vec![(3.0, 15.0), (7.0, 8.0), (11.0, 12.0), (15.0, 6.0), (19.0, 9.0)],
                false,
                Some(((3.0, 18.0), (19.0, 18.0))),
            ),
            _ => (vec![(11.0, 3.0), (19.0, 18.0), (3.0, 18.0)], true, None),
        };
        let n = pts.len();
        let cnt = if closed { n } else { n - 1 };
        for j in 0..cnt {
            let a = pts[j];
            let b = pts[(j + 1) % n];
            self.line(x + a.0 * s, y + a.1 * s, x + b.0 * s, y + b.1 * s, 1.5, col);
        }
        if let Some((a, b)) = extra {
            self.line(x + a.0 * s, y + a.1 * s, x + b.0 * s, y + b.1 * s, 1.5, col);
        }
    }

    fn swatch(&mut self, i: usize, x: f32, y: f32, side: f32, sel: bool, accent: u32) {
        if sel {
            self.fill(x - 1.0, y - 1.0, side + 2.0, side + 2.0, accent, 1.0);
        }
        self.fill(x, y, side, side, if sel { accent } else { 0x34373e }, 1.0);
        let n = 10usize;
        let cs = (side - 2.0) / n as f32;
        let a = [0xdcu32, 0xdf, 0xe4];
        let b = [0x26u32, 0x28, 0x2d];
        for cy in 0..n {
            for cx in 0..n {
                let u = (cx as f32 + 0.5) / n as f32;
                let v = (cy as f32 + 0.5) / n as f32;
                let t = match i {
                    0 => {
                        let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() / 0.7071;
                        d / 0.7
                    }
                    1 => {
                        let ang = (u - 0.5).atan2(-(v - 0.5));
                        let fr = (ang / std::f32::consts::TAU).rem_euclid(1.0);
                        let q = fr * 4.0;
                        let idx = q.floor();
                        let f = q - idx;
                        if (idx as i32) % 2 == 0 {
                            f
                        } else {
                            1.0 - f
                        }
                    }
                    2 => (u + v) * 0.5,
                    _ => {
                        let d = ((u - 0.3).powi(2) + (v - 0.3).powi(2)).sqrt() / 0.99;
                        d / 0.6
                    }
                }
                .clamp(0.0, 1.0);
                let mix = |p: usize| -> u32 { (a[p] as f32 + (b[p] as f32 - a[p] as f32) * t).round() as u32 };
                let hex = (mix(0) << 16) | (mix(1) << 8) | mix(2);
                self.fill(x + 1.0 + cx as f32 * cs, y + 1.0 + cy as f32 * cs, cs, cs, hex, 1.0);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------------------------

struct Camera {
    target: Vec3,
    yaw: f32,
    pitch: f32,
    dist: f64,
}

impl Camera {
    fn new() -> Self {
        Self { target: Vec3::ZERO, yaw: 0.6, pitch: 0.35, dist: 3.0 }
    }
    fn dir(&self) -> Vec3 {
        Vec3::new(self.pitch.cos() * self.yaw.sin(), self.pitch.sin(), self.pitch.cos() * self.yaw.cos())
    }
    fn eye(&self) -> Vec3 {
        self.target + self.dir() * self.dist as f32
    }
    fn basis(&self) -> (Vec3, Vec3) {
        let fwd = -self.dir();
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd);
        (right, up)
    }
}

// ---------------------------------------------------------------------------------------------
// Targets
// ---------------------------------------------------------------------------------------------

struct Hiz {
    all: wgpu::TextureView,
    mip_views: Vec<wgpu::TextureView>,
    w: u32,
    h: u32,
    mips: u32,
}

fn make_depth_tex(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn make_hiz(device: &wgpu::Device, w: u32, h: u32) -> Hiz {
    let hw = (w / 2).max(1);
    let hh = (h / 2).max(1);
    let mips = 32 - hw.max(hh).leading_zeros();
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hiz"),
        size: wgpu::Extent3d { width: hw, height: hh, depth_or_array_layers: 1 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let all = tex.create_view(&Default::default());
    let mut mip_views = Vec::new();
    for k in 0..mips {
        mip_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: k,
            mip_level_count: Some(1),
            ..Default::default()
        }));
    }
    Hiz { all, mip_views, w: hw, h: hh, mips }
}

fn pick_present(modes: &[wgpu::PresentMode], vsync: bool) -> wgpu::PresentMode {
    if vsync {
        return wgpu::PresentMode::Fifo;
    }
    if modes.contains(&wgpu::PresentMode::Immediate) {
        wgpu::PresentMode::Immediate
    } else if modes.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else {
        wgpu::PresentMode::Fifo
    }
}

const OVERLAY_WGSL: &str = r#"
struct VIn { @location(0) pos: vec2<f32>, @location(1) col: vec4<f32> };
struct VOut { @builtin(position) p: vec4<f32>, @location(0) c: vec4<f32> };
@vertex fn vs(i: VIn) -> VOut {
  var o: VOut;
  o.p = vec4<f32>(i.pos, 0.0, 1.0);
  o.c = i.col;
  return o;
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> { return i.c; }
"#;

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    present_modes: Vec<wgpu::PresentMode>,
    wire_supported: bool,
    depth_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    hiz: Hiz,

    pipes: Vec<Option<wgpu::RenderPipeline>>,
    overlay_pipe: wgpu::RenderPipeline,
    cs_reset: wgpu::ComputePipeline,
    cs_cull: wgpu::ComputePipeline,
    cs_brush: wgpu::ComputePipeline,
    cs_hiz_depth: wgpu::ComputePipeline,
    cs_hiz_mip: wgpu::ComputePipeline,

    bgl_render: wgpu::BindGroupLayout,
    bgl_cull: wgpu::BindGroupLayout,
    bgl_brush: wgpu::BindGroupLayout,
    bgl_hiz_depth: wgpu::BindGroupLayout,
    bgl_hiz_mip: wgpu::BindGroupLayout,

    level_bg: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    brush_buf: wgpu::Buffer,
    args_buf: wgpu::Buffer,
    rb_buf: wgpu::Buffer,
    index_bufs: Vec<wgpu::Buffer>,
    overlay_buf: wgpu::Buffer,

    render_bg: Option<wgpu::BindGroup>,
    cull_bg: Option<wgpu::BindGroup>,
    brush_bg: Option<wgpu::BindGroup>,
    hiz_bgs: Vec<(wgpu::BindGroup, u32, u32)>,

    mesh: MeshGpu,
    mesh_label: String,
    base_obj: bool,
    gpu_name: String,

    rb_pending: bool,
    rb_ready: Arc<AtomicBool>,
    stats: [u32; ARGS_U32],

    cam: Camera,
    lmax: usize,
    target_px: f32,
    lod: bool,
    occlusion: bool,
    wire: bool,
    heat: bool,
    noise: bool,
    sculpt: bool,
    vsync: bool,
    hw_cull: bool,
    brush_radius: f32,
    brush_scr: f32,
    hover: Option<Vec3>,
    reset_sculpt: bool,
    brush_mode: u32,
    strength: f32,
    falloff: f32,
    follow: bool,
    auto_subdiv: bool,
    lod_scale: f32,
    stroke_dir: (f32, f32),
    deform: bool,
    deform_active: bool,
    deform_grab: Vec<(u32, f32, Vec3)>,
    deform_s0: Vec<Vec3>,
    deform_n0: Vec<Vec3>,
    deform_hit: Vec3,
    deform_start: (f32, f32),
    prev_mouse: (f32, f32),
    alpha_view: wgpu::TextureView,
    alpha_name: String,
    redraw: u32,
    page: Vec<u32>,
    next_tile: u32,
    pick_buf: wgpu::Buffer,
    pick_pending: bool,
    pick_ready: Arc<AtomicBool>,
    pick_hit: Option<Vec3>,
    pick_vp: Mat4,
    pick_px: (f32, f32),
    undo_buf: wgpu::Buffer,
    undo_stack: Vec<Vec<(u32, u32)>>,
    free_slots: Vec<u32>,
    stroke_tiles: Vec<(u32, u32)>,
    stroke_seen: std::collections::HashSet<u32>,
    pending_undo: Vec<(u32, u32)>,
    pending_restore: Vec<(u32, u32)>,

    prev_vp: Mat4,
    prev_p: (f32, f32),
    prev_near: f32,
    have_prev: bool,

    buttons: Vec<Button>,
    mouse: (f32, f32),
    vrect: (f32, f32, f32, f32),
    live: Option<LiveLink>,
    win: Option<WinProxy>,
    prev_win: Option<WinProxy>,
    win_gen: u32,
    alpha_rot: bool,
    link_live: bool,
    link_budget: u32,
    link_retry: Instant,
    last_autosave: Instant,
    sculpt_dirty: bool,
    region_mode: bool,
    region_lock: bool,
    region_n: usize,
    sel_drag: Option<(f32, f32)>,
    win_sel: Option<Vec<u32>>,
    link_was: bool,
    link_whole: bool,
    rebased: Vec3,
    win_focus: Option<(Vec3, f32)>,
    win_cone: Option<(Vec3, Vec3)>,
    left: bool,
    right: bool,
    mid: bool,
    shift: bool,
    ctrl: bool,

    last: Instant,
    ema: f32,
    worst: f32,
    worst_shown: f32,
    worst_t: Instant,
}

impl State {
    async fn new(window: Arc<Window>, first: Mesh, label: String) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window.clone()).unwrap();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("no GPU adapter");
        let info = adapter.get_info();
        let gpu_name = format!("{} · {:?}", info.name, info.backend);
        let wire_supported = adapter.features().contains(wgpu::Features::POLYGON_MODE_LINE);
        let mut features = wgpu::Features::empty();
        if wire_supported {
            features |= wgpu::Features::POLYGON_MODE_LINE;
        }
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features: features,
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .expect("device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
        let present_modes = caps.present_modes.clone();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: pick_present(&present_modes, true),
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        let depth_tex = make_depth_tex(&device, config.width, config.height);
        let depth_view = depth_tex.create_view(&Default::default());
        let hiz = make_hiz(&device, config.width, config.height);

        // ---- bind group layouts ----
        let uni = || wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let sto = |ro: bool| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: ro },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let ent = |binding: u32, vis: wgpu::ShaderStages, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: vis,
            ty,
            count: None,
        };
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let vs = wgpu::ShaderStages::VERTEX;
        let cs = wgpu::ShaderStages::COMPUTE;

        let bgl_render = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_render"),
            entries: &[
                ent(0, vf, uni()),
                ent(1, vs, sto(true)),
                ent(2, vs, sto(true)),
                ent(3, vs, sto(true)),
                ent(4, vs, sto(true)),
                ent(5, vs, sto(true)),
            ],
        });
        let bgl_level = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_level"),
            entries: &[ent(
                0,
                vs,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
            )],
        });
        let bgl_cull = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_cull"),
            entries: &[
                ent(0, cs, uni()),
                ent(1, cs, sto(true)),
                ent(2, cs, sto(true)),
                ent(3, cs, sto(true)),
                ent(4, cs, sto(true)),
                ent(5, cs, sto(false)),
                ent(6, cs, sto(false)),
                ent(8, cs, sto(true)),
                ent(
                    7,
                    cs,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });
        let bgl_brush = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_brush"),
            entries: &[
                ent(0, cs, uni()),
                ent(1, cs, sto(true)),
                ent(2, cs, sto(true)),
                ent(3, cs, sto(false)),
                ent(4, cs, sto(false)),
                ent(5, cs, sto(true)),
                ent(
                    6,
                    cs,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                ent(7, cs, sto(true)),
            ],
        });
        let storage_tex = || wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::R32Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let bgl_hiz_depth = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_hiz_depth"),
            entries: &[
                ent(
                    0,
                    cs,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                ent(1, cs, storage_tex()),
            ],
        });
        let bgl_hiz_mip = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_hiz_mip"),
            entries: &[
                ent(
                    2,
                    cs,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                ent(1, cs, storage_tex()),
            ],
        });

        // ---- shaders ----
        let common = include_str!("common.wgsl");
        let render_src = format!("{}\n{}", common, include_str!("shader.wgsl"));
        let cull_src = format!("{}\n{}", common, include_str!("cull.wgsl"));
        let brush_src = format!("{}\n{}", common, include_str!("brush.wgsl"));
        let render_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render"),
            source: wgpu::ShaderSource::Wgsl(render_src.into()),
        });
        let cull_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cull"),
            source: wgpu::ShaderSource::Wgsl(cull_src.into()),
        });
        let brush_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("brush"),
            source: wgpu::ShaderSource::Wgsl(brush_src.into()),
        });
        let hiz_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hiz"),
            source: wgpu::ShaderSource::Wgsl(include_str!("hiz.wgsl").into()),
        });

        // ---- compute pipelines ----
        let mk_compute = |label: &str, bgl: &wgpu::BindGroupLayout, sm: &wgpu::ShaderModule, entry: &str| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: sm,
                entry_point: entry,
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let cs_reset = mk_compute("reset", &bgl_cull, &cull_sm, "reset");
        let cs_cull = mk_compute("cull", &bgl_cull, &cull_sm, "cull");
        let cs_brush = mk_compute("brush", &bgl_brush, &brush_sm, "brush");
        let cs_hiz_depth = mk_compute("hiz_depth", &bgl_hiz_depth, &hiz_sm, "from_depth");
        let cs_hiz_mip = mk_compute("hiz_mip", &bgl_hiz_mip, &hiz_sm, "from_mip");

        // ---- render pipelines: index = wire*2 + cull ----
        let rpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render_layout"),
            bind_group_layouts: &[&bgl_render, &bgl_level],
            push_constant_ranges: &[],
        });
        let make_pipe = |cull: Option<wgpu::Face>, wire: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("mesh"),
                layout: Some(&rpl),
                vertex: wgpu::VertexState {
                    module: &render_sm,
                    entry_point: "vs",
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_sm,
                    entry_point: "fs",
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: cull,
                    polygon_mode: if wire { wgpu::PolygonMode::Line } else { wgpu::PolygonMode::Fill },
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Greater,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let mut pipes: Vec<Option<wgpu::RenderPipeline>> = Vec::new();
        pipes.push(Some(make_pipe(None, false)));
        pipes.push(Some(make_pipe(Some(wgpu::Face::Back), false)));
        if wire_supported {
            pipes.push(Some(make_pipe(None, true)));
            pipes.push(Some(make_pipe(Some(wgpu::Face::Back), true)));
        } else {
            pipes.push(None);
            pipes.push(None);
        }

        // ---- overlay pipeline ----
        let oshader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("overlay"),
            source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()),
        });
        let opl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let overlay_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: Some(&opl),
            vertex: wgpu::VertexState {
                module: &oshader,
                entry_point: "vs",
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<OVert>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &oshader,
                entry_point: "fs",
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        // ---- buffers ----
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let brush_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("brush"),
            size: std::mem::size_of::<BrushU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut args_init = vec![0u32; ARGS_U32];
        for l in 0..NL {
            args_init[l * 5] = 6 * 4u32.pow(l as u32);
        }
        let args_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("args"),
            contents: bytemuck::cast_slice(&args_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (ARGS_U32 * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut level_init = vec![0u32; NL * 64];
        for l in 0..NL {
            level_init[l * 64] = l as u32;
            if l > IDX_MAX {
                level_init[l * 64 + 1] = 1;
            }
        }
        let level_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("levels"),
            contents: bytemuck::cast_slice(&level_init),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let level_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("level_bg"),
            layout: &bgl_level,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &level_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(16),
                }),
            }],
        });
        let mut index_bufs = Vec::new();
        for l in 0..=IDX_MAX {
            index_bufs.push(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("indices"),
                contents: bytemuck::cast_slice(&build_indices(1u32 << l)),
                usage: wgpu::BufferUsages::INDEX,
            }));
        }
        let overlay_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay"),
            size: (OVERLAY_CAP * std::mem::size_of::<OVert>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mesh = upload_mesh(&device, &first).expect("initial mesh upload");
        let alpha_view = {
            let da: Vec<u8> = default_alpha().iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
            make_alpha_tex(&device, &queue, &da, ALPHA_RES, ALPHA_RES)
        };
        let page = vec![NO_TILE; mesh.patch_count as usize];
        let undo_tw = (((mesh.disp_res + 1) * (mesh.disp_res + 1) + 1) / 2 * 4) as u64;
        let undo_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("undo"),
            size: UNDO_SLOTS as u64 * undo_tw,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pick_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let now = Instant::now();
        let mut s = Self {
            window,
            surface,
            device,
            queue,
            config,
            present_modes,
            wire_supported,
            depth_view,
            depth_tex,
            hiz,
            pipes,
            overlay_pipe,
            cs_reset,
            cs_cull,
            cs_brush,
            cs_hiz_depth,
            cs_hiz_mip,
            bgl_render,
            bgl_cull,
            bgl_brush,
            bgl_hiz_depth,
            bgl_hiz_mip,
            level_bg,
            uniform_buf,
            brush_buf,
            args_buf,
            rb_buf,
            index_bufs,
            overlay_buf,
            render_bg: None,
            cull_bg: None,
            brush_bg: None,
            hiz_bgs: Vec::new(),
            mesh,
            base_obj: label != "SPHERE",
            mesh_label: label,
            gpu_name,
            rb_pending: false,
            rb_ready: Arc::new(AtomicBool::new(false)),
            stats: [0; ARGS_U32],
            cam: Camera::new(),
            lmax: 5,
            target_px: 3.0,
            lod: true,
            occlusion: true,
            wire: false,
            heat: false,
            noise: false,
            sculpt: false,
            vsync: true,
            hw_cull: false,
            brush_radius: 0.08,
            brush_scr: 0.06,
            hover: None,
            reset_sculpt: false,
            brush_mode: 0,
            strength: 1.0,
            falloff: 0.35,
            follow: true,
            auto_subdiv: true,
            lod_scale: 1.0,
            stroke_dir: (1.0, 0.0),
            deform: false,
            deform_active: false,
            deform_grab: Vec::new(),
            deform_s0: Vec::new(),
            deform_n0: Vec::new(),
            deform_hit: Vec3::ZERO,
            deform_start: (0.0, 0.0),
            prev_mouse: (0.0, 0.0),
            alpha_view,
            alpha_name: "DEFAULT".to_string(),
            redraw: 8,
            page,
            next_tile: 0,
            pick_buf,
            pick_pending: false,
            pick_ready: Arc::new(AtomicBool::new(false)),
            pick_hit: None,
            pick_vp: Mat4::IDENTITY,
            pick_px: (0.0, 0.0),
            undo_buf,
            undo_stack: Vec::new(),
            free_slots: (0..UNDO_SLOTS).rev().collect(),
            stroke_tiles: Vec::new(),
            stroke_seen: std::collections::HashSet::new(),
            pending_undo: Vec::new(),
            pending_restore: Vec::new(),
            prev_vp: Mat4::IDENTITY,
            prev_p: (1.0, 1.0),
            prev_near: NEAR,
            have_prev: false,
            buttons: vec![],
            vrect: (0.0, 0.0, size.width.max(1) as f32, size.height.max(1) as f32),
            live: start_live_link(9876),
            win: None,
            prev_win: None,
            win_gen: 0,
            alpha_rot: true,
            link_live: true,
            link_budget: 1_000_000,
            link_retry: now,
            last_autosave: now,
            sculpt_dirty: false,
            region_mode: false,
            region_lock: false,
            region_n: 0,
            sel_drag: None,
            win_sel: None,
            link_was: false,
            link_whole: true,
            rebased: Vec3::ZERO,
            win_focus: None,
            win_cone: None,
            mouse: (0.0, 0.0),
            left: false,
            right: false,
            mid: false,
            shift: false,
            ctrl: false,
            last: now,
            ema: 0.0,
            worst: 0.0,
            worst_shown: 0.0,
            worst_t: now,
        };
        s.rebuild_bgs();
        s
    }

    fn rebuild_bgs(&mut self) {
        let m = &self.mesh;
        self.render_bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_bg"),
            layout: &self.bgl_render,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: m.verts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: m.quads.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m.disp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: m.lists.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: m.ptable.as_entire_binding() },
            ],
        }));
        self.cull_bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull_bg"),
            layout: &self.bgl_cull,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: m.verts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: m.quads.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m.pbs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: m.dmax.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: m.lists.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.args_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.hiz.all) },
                wgpu::BindGroupEntry { binding: 8, resource: m.cbs.as_entire_binding() },
            ],
        }));
        self.brush_bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("brush_bg"),
            layout: &self.bgl_brush,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.brush_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: m.verts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: m.quads.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m.disp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: m.dmax.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: m.plist.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.alpha_view) },
                wgpu::BindGroupEntry { binding: 7, resource: m.ptable.as_entire_binding() },
            ],
        }));

        let mut bgs: Vec<(wgpu::BindGroup, u32, u32)> = Vec::new();
        let depth_view = &self.depth_view;
        for k in 0..self.hiz.mips as usize {
            let dw = (self.hiz.w >> k).max(1);
            let dh = (self.hiz.h >> k).max(1);
            let bg = if k == 0 {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hiz_bg0"),
                    layout: &self.bgl_hiz_depth,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depth_view) },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.hiz.mip_views[0]),
                        },
                    ],
                })
            } else {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hiz_bgk"),
                    layout: &self.bgl_hiz_mip,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&self.hiz.mip_views[k - 1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.hiz.mip_views[k]),
                        },
                    ],
                })
            };
            bgs.push((bg, dw, dh));
        }
        self.hiz_bgs = bgs;
    }

    fn save_sculpt(&mut self) {
        let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as u64;
        let n = self.next_tile as u64;
        if n == 0 {
            return;
        }
        let size = n * tw;
        let st = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("save_staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.mesh.disp, 0, &st, 0, size);
        self.queue.submit(Some(enc.finish()));
        st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"MPS1");
        out.extend_from_slice(&self.mesh.patch_count.to_le_bytes());
        out.extend_from_slice(&self.mesh.disp_res.to_le_bytes());
        out.extend_from_slice(&self.next_tile.to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&self.page));
        {
            let data = st.slice(..).get_mapped_range();
            out.extend_from_slice(&data[..]);
        }
        st.unmap();
        if let Err(e) = std::fs::write("sculpt.mps", out) {
            eprintln!("sculpt save failed: {}", e);
        }
    }

    fn export_gltf(&mut self, target_quads: u64) {
        use std::io::Write;
        let pc = self.mesh.patch_count as usize;
        let g = ((target_quads as f64 / pc as f64).sqrt().round() as usize).max(1);
        let vpp = (g + 1) * (g + 1);
        let total_nq = pc as u64 * (g * g) as u64;
        let per_patch_bytes = vpp as u64 * 24 + (g * g) as u64 * 24;
        let ppp = ((1_500_000_000u64 / per_patch_bytes).max(1) as usize).min(pc);
        let parts = (pc + ppp - 1) / ppp;
        let title_idle = "mega-poly  |  GPU-driven subdivision viewport";
        self.window.set_title(&format!("mega-poly  |  EXPORTING {} QUADS ...", total_nq));

        let d = self.mesh.disp_res as usize;
        let s = d + 1;
        let stride = (s * s + 1) & !1;
        let tw = (((d + 1) * (d + 1) + 1) / 2 * 4) as u64;
        let n = self.next_tile as u64;
        let mut disp: Vec<u8> = Vec::new();
        if n > 0 {
            let size = n * tw;
            let st = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("export_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&self.mesh.disp, 0, &st, 0, size);
            self.queue.submit(Some(enc.finish()));
            st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::Maintain::Wait);
            {
                let data = st.slice(..).get_mapped_range();
                disp.extend_from_slice(&data[..]);
            }
            st.unmap();
        }

        let ctx = ExportCtx {
            pos: &self.mesh.cpu_pos,
            nrm: &self.mesh.cpu_nrm,
            quads: &self.mesh.cpu_quads,
            page: &self.page,
            disp: &disp,
            d,
            stride,
            noise: self.noise,
        };
        let nth = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).max(1);

        for part in 0..parts {
            let part_p0 = part * ppp;
            let part_p1 = (part_p0 + ppp).min(pc);
            let np_part = part_p1 - part_p0;
            let nv = np_part * vpp;
            let nq = np_part * g * g;
            let ni = nq * 6;
            let bin_len = nv as u64 * 24 + ni as u64 * 4;
            self.window.set_title(&format!(
                "mega-poly  |  EXPORTING PART {}/{} ({} QUADS TOTAL) ...",
                part + 1,
                parts,
                total_nq
            ));

            let mut pos = vec![0.0f32; nv * 3];
            let mut nrm = vec![0.0f32; nv * 3];
            let per = ((np_part + nth - 1) / nth).max(1);
            let mut bounds = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for (ci, (pch, nch)) in pos.chunks_mut(per * vpp * 3).zip(nrm.chunks_mut(per * vpp * 3)).enumerate() {
                    let ctx = &ctx;
                    hs.push(sc.spawn(move || {
                        let mut mn = Vec3::splat(f32::MAX);
                        let mut mx = Vec3::splat(f32::MIN);
                        let first = part_p0 + ci * per;
                        let np = pch.len() / (vpp * 3);
                        for lp in 0..np {
                            let pid = first + lp;
                            for j in 0..=g {
                                for i in 0..=g {
                                    let (p, nn) = ctx.vertex(pid, i as f32 / g as f32, j as f32 / g as f32);
                                    let o = (lp * vpp + j * (g + 1) + i) * 3;
                                    pch[o] = p.x;
                                    pch[o + 1] = p.y;
                                    pch[o + 2] = p.z;
                                    nch[o] = nn.x;
                                    nch[o + 1] = nn.y;
                                    nch[o + 2] = nn.z;
                                    mn = mn.min(p);
                                    mx = mx.max(p);
                                }
                            }
                        }
                        (mn, mx)
                    }));
                }
                for h in hs {
                    let (a, b) = h.join().unwrap();
                    bounds.0 = bounds.0.min(a);
                    bounds.1 = bounds.1.max(b);
                }
            });

            let (mnx, mny, mnz) = (bounds.0.x, bounds.0.y, bounds.0.z);
            let (mxx, mxy, mxz) = (bounds.1.x, bounds.1.y, bounds.1.z);
            let pb = nv * 12;
            let pb2 = pb * 2;
            let idx_len = ni * 4;
            let json = format!(
                r#"{{"asset":{{"version":"2.0","generator":"mega-poly"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"mode":4}}]}}],"buffers":[{{"byteLength":{bin_len}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{pb},"target":34962}},{{"buffer":0,"byteOffset":{pb},"byteLength":{pb},"target":34962}},{{"buffer":0,"byteOffset":{pb2},"byteLength":{idx_len},"target":34963}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{nv},"type":"VEC3","min":[{mnx},{mny},{mnz}],"max":[{mxx},{mxy},{mxz}]}},{{"bufferView":1,"componentType":5126,"count":{nv},"type":"VEC3"}},{{"bufferView":2,"componentType":5125,"count":{ni},"type":"SCALAR"}}]}}"#
            );
            let mut jb = json.into_bytes();
            while jb.len() % 4 != 0 {
                jb.push(b' ');
            }
            let total = 12u64 + 8 + jb.len() as u64 + 8 + bin_len;
            if total > u32::MAX as u64 {
                eprintln!("export failed: GLB part would exceed 4 GB");
                self.window.set_title(title_idle);
                return;
            }
            let name = if parts == 1 {
                format!("mega_export_{}q.glb", total_nq)
            } else {
                format!("mega_export_{}q_part{}of{}.glb", total_nq, part + 1, parts)
            };
            let file = match std::fs::File::create(&name) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("export failed: {}", e);
                    self.window.set_title(title_idle);
                    return;
                }
            };
            let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
            let res: std::io::Result<()> = (|| {
                w.write_all(&0x4654_6C67u32.to_le_bytes())?;
                w.write_all(&2u32.to_le_bytes())?;
                w.write_all(&(total as u32).to_le_bytes())?;
                w.write_all(&(jb.len() as u32).to_le_bytes())?;
                w.write_all(&0x4E4F_534Au32.to_le_bytes())?;
                w.write_all(&jb)?;
                w.write_all(&(bin_len as u32).to_le_bytes())?;
                w.write_all(&0x004E_4942u32.to_le_bytes())?;
                w.write_all(bytemuck::cast_slice(&pos))?;
                w.write_all(bytemuck::cast_slice(&nrm))?;
                let mut ibuf: Vec<u8> = Vec::with_capacity(g * g * 24);
                for lp in 0..np_part {
                    ibuf.clear();
                    let base = (lp * vpp) as u32;
                    for j in 0..g {
                        for i in 0..g {
                            let a = base + (j * (g + 1) + i) as u32;
                            let b = a + 1;
                            let c = a + (g as u32 + 1);
                            let e = c + 1;
                            for v in [a, b, e, a, e, c] {
                                ibuf.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    w.write_all(&ibuf)?;
                }
                w.flush()
            })();
            match res {
                Ok(()) => eprintln!(
                    "exported {} ({} quads, {} triangles, {} vertices)",
                    name,
                    nq,
                    nq * 2,
                    nv
                ),
                Err(e) => {
                    eprintln!("export failed: {}", e);
                    self.window.set_title(title_idle);
                    return;
                }
            }
        }
        self.window.set_title(title_idle);
    }
    fn export_fbx(&mut self, target_quads: u64) {
        use std::io::Write;
        let pc = self.mesh.patch_count as usize;
        let g = ((target_quads as f64 / pc as f64).sqrt().round() as usize).max(1);
        let vpp = (g + 1) * (g + 1);
        let total_nq = pc as u64 * (g * g) as u64;
        let per_patch_bytes = 1u64;
        let ppp = ((1_500_000_000u64 / per_patch_bytes).max(1) as usize).min(pc);
        let parts = (pc + ppp - 1) / ppp;
        let title_idle = "mega-poly  |  GPU-driven subdivision viewport";
        self.window.set_title(&format!("mega-poly  |  EXPORTING FBX {} QUADS ...", total_nq));

        let d = self.mesh.disp_res as usize;
        let s = d + 1;
        let stride = (s * s + 1) & !1;
        let tw = (((d + 1) * (d + 1) + 1) / 2 * 4) as u64;
        let n = self.next_tile as u64;
        let mut disp: Vec<u8> = Vec::new();
        if n > 0 {
            let size = n * tw;
            let st = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("export_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&self.mesh.disp, 0, &st, 0, size);
            self.queue.submit(Some(enc.finish()));
            st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::Maintain::Wait);
            {
                let data = st.slice(..).get_mapped_range();
                disp.extend_from_slice(&data[..]);
            }
            st.unmap();
        }

        let ctx = ExportCtx {
            pos: &self.mesh.cpu_pos,
            nrm: &self.mesh.cpu_nrm,
            quads: &self.mesh.cpu_quads,
            page: &self.page,
            disp: &disp,
            d,
            stride,
            noise: self.noise,
        };
        let nth = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).max(1);

        for part in 0..parts {
            let part_p0 = part * ppp;
            let part_p1 = (part_p0 + ppp).min(pc);
            let np_part = part_p1 - part_p0;
            let nv = np_part * vpp;
            let nq = np_part * g * g;
            let nvu = nv as u64;
            let nqu = nq as u64;
            self.window.set_title(&format!(
                "mega-poly  |  EXPORTING FBX PART {}/{} ({} QUADS TOTAL) ...",
                part + 1,
                parts,
                total_nq
            ));

            let mut pos = vec![0.0f32; nv * 3];
            let mut nrm = vec![0.0f32; nv * 3];
            let per = ((np_part + nth - 1) / nth).max(1);
            std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for (ci, (pch, nch)) in pos.chunks_mut(per * vpp * 3).zip(nrm.chunks_mut(per * vpp * 3)).enumerate() {
                    let ctx = &ctx;
                    hs.push(sc.spawn(move || {
                        let first = part_p0 + ci * per;
                        let np = pch.len() / (vpp * 3);
                        for lp in 0..np {
                            let pid = first + lp;
                            for j in 0..=g {
                                for i in 0..=g {
                                    let (p, nn) = ctx.vertex(pid, i as f32 / g as f32, j as f32 / g as f32);
                                    let o = (lp * vpp + j * (g + 1) + i) * 3;
                                    pch[o] = p.x;
                                    pch[o + 1] = p.y;
                                    pch[o + 2] = p.z;
                                    nch[o] = nn.x;
                                    nch[o + 1] = nn.y;
                                    nch[o + 2] = nn.z;
                                }
                            }
                        }
                    }));
                }
                for h in hs {
                    h.join().unwrap();
                }
            });

            let gid: i64 = 1_000_001 + part as i64 * 2;
            let mid: i64 = gid + 1;
            let vert_sz = fbx_arr_size("Vertices", nvu * 24);
            let idx_sz = fbx_arr_size("PolygonVertexIndex", nqu * 16);
            let norm_sz = fbx_arr_size("Normals", nvu * 24);
            let gver = FNode::new("GeometryVersion", vec![FP::I(124)], vec![]);
            let ne = FNode {
                name: "LayerElementNormal",
                props: vec![FP::I(0)],
                ch: vec![
                    FNode::new("Version", vec![FP::I(101)], vec![]),
                    FNode::new("Name", vec![FP::S(String::new())], vec![]),
                    FNode::new("MappingInformationType", vec![FP::S("ByVertice".to_string())], vec![]),
                    FNode::new("ReferenceInformationType", vec![FP::S("Direct".to_string())], vec![]),
                ],
                extra: norm_sz,
            };
            let layer = FNode::new(
                "Layer",
                vec![FP::I(0)],
                vec![
                    FNode::new("Version", vec![FP::I(100)], vec![]),
                    FNode::new(
                        "LayerElement",
                        vec![],
                        vec![
                            FNode::new("Type", vec![FP::S("LayerElementNormal".to_string())], vec![]),
                            FNode::new("TypedIndex", vec![FP::I(0)], vec![]),
                        ],
                    ),
                ],
            );
            let geom = FNode {
                name: "Geometry",
                props: vec![FP::L(gid), FP::S("Geo\u{0}\u{1}Geometry".to_string()), FP::S("Mesh".to_string())],
                ch: vec![],
                extra: vert_sz + idx_sz + gver.size() + ne.size() + layer.size(),
            };
            let model = FNode::new(
                "Model",
                vec![FP::L(mid), FP::S("Mesh\u{0}\u{1}Model".to_string()), FP::S("Mesh".to_string())],
                vec![
                    FNode::new("Version", vec![FP::I(232)], vec![]),
                    FNode::new("Culling", vec![FP::S("CullingOff".to_string())], vec![]),
                ],
            );
            let msize = model.size();
            let objects = FNode { name: "Objects", props: vec![], ch: vec![model], extra: geom.size() };
            let hdr = FNode::new(
                "FBXHeaderExtension",
                vec![],
                vec![
                    FNode::new("FBXHeaderVersion", vec![FP::I(1003)], vec![]),
                    FNode::new("FBXVersion", vec![FP::I(7500)], vec![]),
                    FNode::new("Creator", vec![FP::S("mega-poly".to_string())], vec![]),
                ],
            );
            let defs = FNode::new(
                "Definitions",
                vec![],
                vec![
                    FNode::new("Version", vec![FP::I(100)], vec![]),
                    FNode::new("Count", vec![FP::I(2)], vec![]),
                ],
            );
            let conns = FNode::new(
                "Connections",
                vec![],
                vec![
                    FNode::new("C", vec![FP::S("OO".to_string()), FP::L(mid), FP::L(0)], vec![]),
                    FNode::new("C", vec![FP::S("OO".to_string()), FP::L(gid), FP::L(mid)], vec![]),
                ],
            );
            if nvu * 24 >= u32::MAX as u64 || nqu * 16 >= u32::MAX as u64 {
                eprintln!("export failed: FBX part too large");
                self.window.set_title(title_idle);
                return;
            }

            let name = if parts == 1 {
                format!("mega_export_{}q.fbx", total_nq)
            } else {
                format!("mega_export_{}q_part{}of{}.fbx", total_nq, part + 1, parts)
            };
            let file = match std::fs::File::create(&name) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("export failed: {}", e);
                    self.window.set_title(title_idle);
                    return;
                }
            };
            let mut o = FbxOut { w: std::io::BufWriter::with_capacity(1 << 20, file), pos: 0 };
            let res: std::io::Result<()> = (|| {
                let mut b: Vec<u8> = Vec::new();
                o.put(b"Kaydara FBX Binary  \x00\x1a\x00")?;
                o.put(&7500u32.to_le_bytes())?;
                b.clear();
                hdr.write(o.pos, &mut b);
                o.put(&b)?;
                b.clear();
                defs.write(o.pos, &mut b);
                o.put(&b)?;

                b.clear();
                objects.write_head(o.pos, &mut b);
                o.put(&b)?;

                b.clear();
                geom.write_head(o.pos, &mut b);
                o.put(&b)?;

                b.clear();
                fbx_arr_head(o.pos, "Vertices", b'd', (nv * 3) as u32, nvu * 24, &mut b);
                o.put(&b)?;
                let mut pb: Vec<u8> = Vec::with_capacity(vpp * 24);
                for lp in 0..np_part {
                    pb.clear();
                    for k in 0..vpp * 3 {
                        pb.extend_from_slice(&(pos[lp * vpp * 3 + k] as f64).to_le_bytes());
                    }
                    o.put(&pb)?;
                }

                b.clear();
                fbx_arr_head(o.pos, "PolygonVertexIndex", b'i', (nq * 4) as u32, nqu * 16, &mut b);
                o.put(&b)?;
                for lp in 0..np_part {
                    pb.clear();
                    let base = (lp * vpp) as i32;
                    for j in 0..g {
                        for i in 0..g {
                            let a = base + (j * (g + 1) + i) as i32;
                            let qb = a + 1;
                            let c = a + (g as i32 + 1);
                            let e = c + 1;
                            pb.extend_from_slice(&a.to_le_bytes());
                            pb.extend_from_slice(&qb.to_le_bytes());
                            pb.extend_from_slice(&e.to_le_bytes());
                            pb.extend_from_slice(&(!c).to_le_bytes());
                        }
                    }
                    o.put(&pb)?;
                }

                b.clear();
                gver.write(o.pos, &mut b);
                o.put(&b)?;

                b.clear();
                ne.write_head(o.pos, &mut b);
                o.put(&b)?;
                for c in &ne.ch {
                    b.clear();
                    c.write(o.pos, &mut b);
                    o.put(&b)?;
                }
                b.clear();
                fbx_arr_head(o.pos, "Normals", b'd', (nv * 3) as u32, nvu * 24, &mut b);
                o.put(&b)?;
                for lp in 0..np_part {
                    pb.clear();
                    for k in 0..vpp * 3 {
                        pb.extend_from_slice(&(nrm[lp * vpp * 3 + k] as f64).to_le_bytes());
                    }
                    o.put(&pb)?;
                }
                o.put(&[0u8; 25])?;

                b.clear();
                layer.write(o.pos, &mut b);
                o.put(&b)?;
                o.put(&[0u8; 25])?;

                let _ = msize;
                b.clear();
                objects.ch[0].write(o.pos, &mut b);
                o.put(&b)?;
                o.put(&[0u8; 25])?;

                b.clear();
                conns.write(o.pos, &mut b);
                o.put(&b)?;

                o.put(&[0u8; 25])?;
                o.put(&[0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e])?;
                let mut pad = ((o.pos + 15) & !15) - o.pos;
                if pad == 0 {
                    pad = 16;
                }
                o.put(&vec![0u8; pad as usize])?;
                o.put(&0u32.to_le_bytes())?;
                o.put(&7500u32.to_le_bytes())?;
                o.put(&[0u8; 120])?;
                o.put(&[0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b])?;
                o.w.flush()
            })();
            match res {
                Ok(()) => eprintln!("exported {} ({} quads, {} vertices)", name, nq, nv),
                Err(e) => {
                    eprintln!("export failed: {}", e);
                    self.window.set_title(title_idle);
                    return;
                }
            }
        }
        self.window.set_title(title_idle);
    }
    fn autosave(&mut self) {
        let disp = self.read_disp_bytes();
        let out = mpz_encode(
            &self.mesh.cpu_pos,
            &self.mesh.cpu_nrm,
            &self.mesh.cpu_quads,
            &self.page,
            self.next_tile,
            self.mesh.disp_res,
            &disp,
            self.noise,
        );
        let tmp = "autosave.mpz.tmp";
        match std::fs::write(tmp, &out).and_then(|_| std::fs::rename(tmp, "autosave.mpz")) {
            Ok(()) => eprintln!("autosaved autosave.mpz ({} bytes, {} tiles)", out.len(), self.next_tile),
            Err(e) => eprintln!("autosave failed: {}", e),
        }
        self.sculpt_dirty = false;
        self.last_autosave = Instant::now();
    }
    fn load_sculpt(&mut self) {
        let bytes = match std::fs::read("sculpt.mps") {
            Ok(b) => b,
            Err(e) => {
                eprintln!("sculpt load failed: {}", e);
                return;
            }
        };
        let rd = |o: usize| -> Option<u32> {
            bytes.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        if bytes.len() < 16 || &bytes[0..4] != b"MPS1" {
            eprintln!("sculpt load failed: bad file");
            return;
        }
        let (pc, res, n) = (rd(4).unwrap(), rd(8).unwrap(), rd(12).unwrap());
        let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as usize;
        let page_end = 16 + pc as usize * 4;
        let data_end = page_end + n as usize * tw;
        if pc != self.mesh.patch_count || res != self.mesh.disp_res || n > self.mesh.max_tiles || bytes.len() != data_end {
            eprintln!("sculpt load failed: file does not match current mesh");
            return;
        }
        let mut page: Vec<u32> = Vec::with_capacity(pc as usize);
        for i in 0..pc as usize {
            let t = rd(16 + i * 4).unwrap();
            page.push(if t != NO_TILE && t >= n { NO_TILE } else { t });
        }
        let tm = tile_max_f16(&bytes[page_end..data_end], tw, n as usize);
        let dm: Vec<u32> = page.iter().map(|&t| if t == NO_TILE { 0 } else { tm[t as usize].to_bits() }).collect();
        self.queue.write_buffer(&self.mesh.ptable, 0, bytemuck::cast_slice(&page));
        self.queue.write_buffer(&self.mesh.dmax, 0, bytemuck::cast_slice(&dm));
        if n > 0 {
            self.queue.write_buffer(&self.mesh.disp, 0, &bytes[page_end..data_end]);
        }
        self.page = page;
        self.next_tile = n;
        self.clear_undo();
    }
    fn refresh_base(&mut self) {
        let s1 = face_sums(&self.mesh.cpu_pos, &self.mesh.cpu_quads);
        for i in 0..s1.len() {
            let a = self.deform_s0[i];
            let b = s1[i];
            let n0 = self.deform_n0[i];
            let n = if a.length_squared() > 1e-30 && b.length_squared() > 1e-30 {
                (Quat::from_rotation_arc(a.normalize(), b.normalize()) * n0).normalize_or_zero()
            } else {
                n0
            };
            self.mesh.cpu_nrm[i] = if n == Vec3::ZERO { n0 } else { n };
        }
        let mut vdata: Vec<[f32; 4]> = Vec::with_capacity(self.mesh.cpu_pos.len() * 2);
        for (p, n) in self.mesh.cpu_pos.iter().zip(self.mesh.cpu_nrm.iter()) {
            vdata.push([p.x, p.y, p.z, 0.0]);
            vdata.push([n.x, n.y, n.z, 0.0]);
        }
        self.queue.write_buffer(&self.mesh.verts, 0, bytemuck::cast_slice(&vdata));
        let (pbg, pbc) = build_bounds(MeshRef {
            pos: &self.mesh.cpu_pos,
            nrm: &self.mesh.cpu_nrm,
            quads: &self.mesh.cpu_quads,
        });
        self.queue.write_buffer(&self.mesh.pbs, 0, bytemuck::cast_slice(&pbg));
        let cd = make_cdata(&pbc);
        self.queue.write_buffer(&self.mesh.cbs, 0, bytemuck::cast_slice(&cd));
        self.mesh.cpu_pb = pbc;
    }
    fn rebase(&mut self, shift: Vec3) {
        if shift == Vec3::ZERO {
            return;
        }
        for p in self.mesh.cpu_pos.iter_mut() {
            *p -= shift;
        }
        let mut vdata: Vec<[f32; 4]> = Vec::with_capacity(self.mesh.cpu_pos.len() * 2);
        for (p, n) in self.mesh.cpu_pos.iter().zip(self.mesh.cpu_nrm.iter()) {
            vdata.push([p.x, p.y, p.z, 0.0]);
            vdata.push([n.x, n.y, n.z, 0.0]);
        }
        self.queue.write_buffer(&self.mesh.verts, 0, bytemuck::cast_slice(&vdata));
        let (pbg, pbc) = build_bounds(MeshRef {
            pos: &self.mesh.cpu_pos,
            nrm: &self.mesh.cpu_nrm,
            quads: &self.mesh.cpu_quads,
        });
        self.queue.write_buffer(&self.mesh.pbs, 0, bytemuck::cast_slice(&pbg));
        let cd = make_cdata(&pbc);
        self.queue.write_buffer(&self.mesh.cbs, 0, bytemuck::cast_slice(&cd));
        self.mesh.cpu_pb = pbc;
        self.mesh.grid = PatchGrid::build(&self.mesh.cpu_pb);
        self.rebased += shift;
        if let Some(w) = self.win.as_mut() {
            w.c -= shift;
        }
        if let Some(w) = self.prev_win.as_mut() {
            w.c -= shift;
        }
        self.cam.target -= shift;
        if let Some(h) = self.pick_hit {
            self.pick_hit = Some(h - shift);
        }
        let t = Mat4::from_translation(shift);
        self.pick_vp = self.pick_vp * t;
        self.prev_vp = self.prev_vp * t;
        self.hover = None;
    }
    fn clear_undo(&mut self) {
        self.undo_stack.clear();
        self.stroke_tiles.clear();
        self.stroke_seen.clear();
        self.pending_undo.clear();
        self.pending_restore.clear();
        self.free_slots = (0..UNDO_SLOTS).rev().collect();
    }

    fn undo(&mut self) {
        if let Some(stroke) = self.undo_stack.pop() {
            for (tile, slot) in stroke {
                self.pending_restore.push((tile, slot));
                self.free_slots.push(slot);
            }
        }
    }
    fn save_mpz(&mut self) {
        let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as u64;
        let n = self.next_tile as u64;
        let mut disp: Vec<u8> = Vec::new();
        if n > 0 {
            let size = n * tw;
            let st = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mpz_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&self.mesh.disp, 0, &st, 0, size);
            self.queue.submit(Some(enc.finish()));
            st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::Maintain::Wait);
            {
                let data = st.slice(..).get_mapped_range();
                disp.extend_from_slice(&data[..]);
            }
            st.unmap();
        }
        let out = mpz_encode(
            &self.mesh.cpu_pos,
            &self.mesh.cpu_nrm,
            &self.mesh.cpu_quads,
            &self.page,
            self.next_tile,
            self.mesh.disp_res,
            &disp,
            self.noise,
        );
        match std::fs::write("model.mpz", &out) {
            Ok(()) => eprintln!(
                "saved model.mpz: {} bytes, {} patches, {} sculpt tiles, {} quads at level {}",
                out.len(),
                self.mesh.patch_count,
                self.next_tile,
                human(self.mesh.patch_count as f64 * 4f64.powi(self.lmax as i32)),
                self.lmax
            ),
            Err(e) => eprintln!("mpz save failed: {}", e),
        }
    }

    fn load_mpz(&mut self, path: &Path) {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("mpz load failed: {}", e);
                return;
            }
        };
        let r = match mpz_decode(&bytes) {
            Some(r) => r,
            None => {
                eprintln!("mpz load failed: bad or corrupt file");
                return;
            }
        };
        let pc = r.mesh.quads.len() as u32;
        let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "MPZ".to_string());
        let dm: Vec<u32> = r
            .page
            .iter()
            .map(|&t| if t == NO_TILE { 0 } else { r.tile_max[t as usize].to_bits() })
            .collect();
        self.set_mesh(r.mesh, name);
        if self.mesh.patch_count != pc {
            return;
        }
        if r.d != self.mesh.disp_res || r.n > self.mesh.max_tiles {
            eprintln!("mpz load failed: detail does not fit this GPU budget");
            return;
        }
        self.queue.write_buffer(&self.mesh.ptable, 0, bytemuck::cast_slice(&r.page));
        self.queue.write_buffer(&self.mesh.dmax, 0, bytemuck::cast_slice(&dm));
        if r.n > 0 {
            self.queue.write_buffer(&self.mesh.disp, 0, &r.disp);
        }
        self.noise = r.noise;
        self.page = r.page;
        self.next_tile = r.n;
    }
    fn set_mesh(&mut self, mesh: Mesh, label: String) {
        match upload_mesh(&self.device, &mesh) {
            Ok(m) => {
                self.mesh = m;
                self.page = vec![NO_TILE; self.mesh.patch_count as usize];
                self.clear_undo();
                self.next_tile = 0;
                self.base_obj = label != "SPHERE";
                self.rebased = Vec3::ZERO;
                self.mesh_label = label;
                self.cam = Camera::new();
                self.deform_active = false;
                self.deform_grab.clear();
                self.hover = None;
                self.have_prev = false;
                self.rebuild_bgs();
            }
            Err(e) => eprintln!("mesh load failed: {}", e),
        }
    }

    fn cursor_px(&self) -> Option<(f32, f32)> {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::POINT;
            use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
            use windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos;
            use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
            let h = self.window.window_handle().ok()?;
            if let RawWindowHandle::Win32(w) = h.as_raw() {
                let mut pt = POINT { x: 0, y: 0 };
                unsafe {
                    if GetCursorPos(&mut pt) == 0 {
                        return None;
                    }
                    if ScreenToClient(w.hwnd.get() as isize, &mut pt) == 0 {
                        return None;
                    }
                }
                return Some((pt.x as f32, pt.y as f32));
            }
        }
        None
    }

    fn pick_sync(&self, px: f32, py: f32) -> Option<Vec3> {
        let w = self.config.width as f32;
        let h = self.config.height as f32;
        if px < 0.0 || py < 0.0 || px >= w || py >= h {
            return None;
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick_sync"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px as u32, y: py as u32, z: 0 },
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buf,
                layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) },
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let dv = {
            let data = buf.slice(..).get_mapped_range();
            f32::from_le_bytes([data[0], data[1], data[2], data[3]])
        };
        buf.unmap();
        if dv <= 0.0 {
            return None;
        }
        let nx = (px.floor() + 0.5 - self.vrect.0) / self.vrect.2 * 2.0 - 1.0;
        let ny = 1.0 - (py.floor() + 0.5 - self.vrect.1) / self.vrect.3 * 2.0;
        let q = self.prev_vp.as_dmat4().inverse() * glam::DVec4::new(nx as f64, ny as f64, dv as f64, 1.0);
        Some((q.truncate() / q.w).as_vec3())
    }
    fn add_object(&mut self, obj: Mesh) {
        let hp0 = match self.cursor_px() {
            Some((cx, cy)) => self.pick_sync(cx, cy).unwrap_or(self.cam.target),
            None => self.pick_hit.unwrap_or(self.cam.target),
        };
        self.rebase(hp0);
        let eye = self.cam.eye();
        let hp = Vec3::ZERO;
        let dist = (hp - eye).length().max(1e-30);
        let scale = (dist * 0.1).clamp(1e-30, 1.0);
        let lift = scale.min(dist * 0.5);
        let cen = hp - (hp - eye) / dist * lift;
        let old_pc = self.mesh.patch_count as usize;
        let old_n = self.next_tile;
        let base = self.mesh.cpu_pos.len() as u32;
        let mut pos = self.mesh.cpu_pos.clone();
        let mut nrm = self.mesh.cpu_nrm.clone();
        let mut quads = self.mesh.cpu_quads.clone();
        for p in &obj.pos {
            pos.push(cen + *p * scale);
        }
        nrm.extend_from_slice(&obj.nrm);
        for q in &obj.quads {
            quads.push([q[0] + base, q[1] + base, q[2] + base, q[3] + base]);
        }
        let merged = Mesh { pos, nrm, quads };
        let g = match upload_mesh(&self.device, &merged) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("object drop failed: {}", e);
                return;
            }
        };
        if g.max_tiles < old_n {
            eprintln!("object drop failed: not enough sculpt tiles");
            return;
        }
        let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        if old_n > 0 {
            enc.copy_buffer_to_buffer(&self.mesh.disp, 0, &g.disp, 0, old_n as u64 * tw);
        }
        enc.copy_buffer_to_buffer(&self.mesh.dmax, 0, &g.dmax, 0, old_pc as u64 * 4);
        self.queue.submit(Some(enc.finish()));
        let mut page = std::mem::take(&mut self.page);
        page.resize(g.patch_count as usize, NO_TILE);
        self.queue.write_buffer(&g.ptable, 0, bytemuck::cast_slice(&page));
        self.page = page;
        self.mesh = g;
        self.clear_undo();
        self.deform_active = false;
        self.deform_grab.clear();
        self.hover = None;
        self.have_prev = false;
        self.rebuild_bgs();
    }
    fn load_path(&mut self, path: &Path) {
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        if ext == "mpz" {
            self.load_mpz(path);
            return;
        }
        if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "tga") {
            match load_alpha_img(path, self.device.limits().max_texture_dimension_2d) {
                Ok((a, aw, ah)) => {
                    self.alpha_view = make_alpha_tex(&self.device, &self.queue, &a, aw, ah);
                    self.alpha_name = path
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "ALPHA".to_string());
                    self.brush_mode = 2;
                    self.sculpt = true;
                    self.deform = false;
                    self.rebuild_bgs();
                }
                Err(e) => eprintln!("alpha load failed: {}", e),
            }
            return;
        }
        if self.base_obj {
            REFINE_MIN.store(20_000, Ordering::Relaxed);
        }
        let loaded = load_obj(path);
        REFINE_MIN.store(MIN_PATCHES, Ordering::Relaxed);
        match loaded {
            Ok(m) => {
                if self.base_obj {
                    self.add_object(m);
                } else {
                    let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "MESH".to_string());
                    self.set_mesh(m, name);
                }
            }
            Err(e) => eprintln!("OBJ load failed: {}", e),
        }
    }

    fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
        self.depth_tex = make_depth_tex(&self.device, w, h);
        self.depth_view = self.depth_tex.create_view(&Default::default());
        self.hiz = make_hiz(&self.device, w, h);
        self.have_prev = false;
        self.rebuild_bgs();
    }

    fn apply(&mut self, a: Action) {
        match a {
            Action::SubdivUp => self.lmax = (self.lmax + 1).min(MAX_LEVEL),
            Action::SubdivDown => {
                self.auto_subdiv = false;
                self.lmax = self.lmax.saturating_sub(1);
            }
            Action::ToggleLod => self.lod = !self.lod,
            Action::ToggleOcclusion => self.occlusion = !self.occlusion,
            Action::ToggleWire => {
                if self.wire_supported {
                    self.wire = !self.wire;
                }
            }
            Action::ToggleHeat => self.heat = !self.heat,
            Action::ToggleSculpt => {
                self.sculpt = !self.sculpt;
                if self.sculpt {
                    self.deform = false;
                }
            }
            Action::ToggleDeform => {
                self.deform = !self.deform;
                if self.deform {
                    self.sculpt = false;
                }
            }
            Action::ToggleNoise => self.noise = !self.noise,
            Action::ToggleCull => self.hw_cull = !self.hw_cull,
            Action::CycleBrush => self.brush_mode = (self.brush_mode + 1) % 4,
            Action::ToggleFollow => self.follow = !self.follow,
            Action::ToggleAuto => self.auto_subdiv = !self.auto_subdiv,
            Action::ToggleAlphaRot => self.alpha_rot = !self.alpha_rot,
            Action::SetBrush(m) => self.brush_mode = m,
            Action::SetView(v) => match v {
                1 => {
                    if self.wire_supported {
                        self.wire = true;
                        self.heat = false;
                    }
                }
                2 => {
                    self.wire = false;
                    self.heat = true;
                }
                _ => {
                    self.wire = false;
                    self.heat = false;
                }
            },
            Action::SaveMpz => self.save_mpz(),
            Action::LoadMpz => self.load_mpz(Path::new("model.mpz")),
            Action::ToggleLinkLive => self.link_live = !self.link_live,
            Action::ToggleLinkWhole => self.link_whole = !self.link_whole,
            Action::ToggleRegionSelect => {
                self.region_mode = !self.region_mode;
                if self.region_mode {
                    self.sculpt = false;
                    self.deform = false;
                }
                self.sel_drag = None;
            }
            Action::ClearRegion => {
                self.region_lock = false;
                self.win_sel = None;
                self.region_n = 0;
            }
            Action::LinkGrab => {
                let (gvx, gvy, gvw, gvh) = self.vrect;
                self.select_region((gvx, gvy), (gvx + gvw, gvy + gvh));
            }
            Action::LinkBudget => {
                self.link_budget = match self.link_budget {
                    b if b < 500_000 => 500_000,
                    b if b < 1_000_000 => 1_000_000,
                    b if b < 2_000_000 => 2_000_000,
                    b if b < 4_000_000 => 4_000_000,
                    b if b < 8_000_000 => 8_000_000,
                    _ => 250_000,
                };
            }
            Action::LinkDisconnect => {
                if let Some(l) = &self.live {
                    if let Ok(mut g) = l.out.lock() {
                        if let Some(s) = g.take() {
                            let _ = s.shutdown(std::net::Shutdown::Both);
                        }
                    }
                }
            }
            Action::Export1M => self.export_gltf(1_000_000),
            Action::Export10M => self.export_gltf(10_000_000),
            Action::Export100M => self.export_gltf(100_000_000),
            Action::ExportFbx1M => self.export_fbx(1_000_000),
            Action::ExportFbx10M => self.export_fbx(10_000_000),
            Action::ExportFbx100M => self.export_fbx(100_000_000),
            Action::ToggleVsync => {
                self.vsync = !self.vsync;
                self.config.present_mode = pick_present(&self.present_modes, self.vsync);
                self.surface.configure(&self.device, &self.config);
            }
        }
    }

    fn read_depth_rect(&self, x: u32, y: u32, w: u32, h: u32) -> Option<(Vec<f32>, u32, u32)> {
        if w == 0 || h == 0 || x + w > self.config.width || y + h > self.config.height {
            return None;
        }
        let bpr = (w * 4 + 255) & !255;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("depth_rect"),
            size: bpr as u64 * h as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.depth_tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::DepthOnly,
            },
            wgpu::ImageCopyBuffer {
                buffer: &buf,
                layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(enc.finish()));
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let mut out: Vec<f32> = Vec::with_capacity((w * h) as usize);
        {
            let data = buf.slice(..).get_mapped_range();
            for row in 0..h as usize {
                let o = row * bpr as usize;
                for col in 0..w as usize {
                    let k = o + col * 4;
                    out.push(f32::from_le_bytes([data[k], data[k + 1], data[k + 2], data[k + 3]]));
                }
            }
        }
        buf.unmap();
        Some((out, w, h))
    }
    fn select_region(&mut self, a: (f32, f32), b: (f32, f32)) {
        let connected = self.live.as_ref().map_or(false, |l| l.connected.load(Ordering::Relaxed));
        if !connected {
            eprintln!("region: Blender is not connected");
            return;
        }
        let (vx, vy, vw, vh) = self.vrect;
        let mut x0 = a.0.min(b.0);
        let mut x1 = a.0.max(b.0);
        let mut y0 = a.1.min(b.1);
        let mut y1 = a.1.max(b.1);
        if x1 - x0 < 6.0 && y1 - y0 < 6.0 {
            let cx = (x0 + x1) * 0.5;
            let cy = (y0 + y1) * 0.5;
            let hs = 100.0 * (self.window.scale_factor() as f32).max(0.5);
            x0 = cx - hs;
            x1 = cx + hs;
            y0 = cy - hs;
            y1 = cy + hs;
        }
        let eye = self.cam.eye();
        let vp = self.prev_vp;
        let near = self.prev_near;
        let sw = self.config.width as i32;
        let sh = self.config.height as i32;
        let rx0 = ((x0.floor() as i32) - 3).clamp(0, sw - 1);
        let ry0 = ((y0.floor() as i32) - 3).clamp(0, sh - 1);
        let rx1 = ((x1.ceil() as i32) + 3).clamp(rx0 + 1, sw);
        let ry1 = ((y1.ceil() as i32) + 3).clamp(ry0 + 1, sh);
        let depth = self.read_depth_rect(rx0 as u32, ry0 as u32, (rx1 - rx0) as u32, (ry1 - ry0) as u32);
        let mut pids: Vec<u32> = Vec::new();
        for (i, p) in self.mesh.cpu_pb.iter().enumerate() {
            let c = vp * p.center.extend(1.0);
            if c.w <= 0.0 {
                continue;
            }
            let sx = vx + (c.x / c.w * 0.5 + 0.5) * vw;
            let sy = vy + (0.5 - c.y / c.w * 0.5) * vh;
            let rpx = (p.radius / c.w * self.prev_p.1 * vh * 0.5).min(4096.0);
            if sx + rpx < x0 || sx - rpx > x1 || sy + rpx < y0 || sy - rpx > y1 {
                continue;
            }
            let q = self.mesh.cpu_quads[i];
            let n = self.mesh.cpu_nrm[q[0] as usize]
                + self.mesh.cpu_nrm[q[1] as usize]
                + self.mesh.cpu_nrm[q[2] as usize]
                + self.mesh.cpu_nrm[q[3] as usize];
            let v = (p.center - eye).normalize_or_zero();
            if n.normalize_or_zero().dot(v) > 0.0 {
                continue;
            }
            if let Some((dd, dw, dh)) = &depth {
                let nw = c.w - p.radius;
                if nw > near * 0.5 {
                    let dn = near / nw;
                    let px = sx.floor() as i32 - rx0;
                    let py = sy.floor() as i32 - ry0;
                    let mut hz = 1.0f32;
                    for oy in -1..=1i32 {
                        for ox in -1..=1i32 {
                            let ax = (px + ox).clamp(0, *dw as i32 - 1) as usize;
                            let ay = (py + oy).clamp(0, *dh as i32 - 1) as usize;
                            hz = hz.min(dd[ay * *dw as usize + ax]);
                        }
                    }
                    if dn * 1.02 < hz {
                        continue;
                    }
                }
            }
            pids.push(i as u32);
        }
        if pids.is_empty() {
            eprintln!("region: nothing selected");
            return;
        }
        let budget = (self.link_budget as usize).max(64);
        let dres = (self.mesh.disp_res as usize).max(1);
        let gsel = (((budget as f32 / pids.len() as f32).sqrt().ceil()) as usize).clamp(1, dres);
        let keep = (budget / (gsel * gsel)).max(1);
        if pids.len() > keep {
            let mut c = Vec3::ZERO;
            for &p in &pids {
                c += self.mesh.cpu_pb[p as usize].center;
            }
            c /= pids.len() as f32;
            let pb = &self.mesh.cpu_pb;
            pids.sort_by(|x, y| {
                let dx = (pb[*x as usize].center - c).length_squared();
                let dy = (pb[*y as usize].center - c).length_squared();
                dx.partial_cmp(&dy).unwrap_or(std::cmp::Ordering::Equal)
            });
            pids.truncate(keep);
        }
        eprintln!("region: {} patches selected, sending to Blender", pids.len());
        self.region_n = pids.len();
        self.win_sel = Some(pids);
        self.region_lock = true;
        self.win_request(self.link_budget, self.link_whole);
        self.win_sel = None;
        self.redraw = 8;
    }
    fn win_view(&mut self, budget: u32, pv: bool, v: [f32; 6], local_eye: Option<Vec3>) {
        let eye = local_eye.unwrap_or_else(|| Vec3::new(v[0], v[1], v[2]) - self.rebased);
        let dir = Vec3::new(v[3], v[4], v[5]).normalize_or_zero();
        if dir == Vec3::ZERO {
            return;
        }
        {
            let dd = self.cam.dist as f32;
            self.cam.target = eye + dir * dd;
            self.cam.pitch = (-dir.y).clamp(-1.0, 1.0).asin();
            self.cam.yaw = (-dir.x).atan2(-dir.z);
            self.redraw = 4;
        }
        if budget == 0 || self.region_lock {
            return;
        }
        let mut hit: Option<(f32, usize)> = None;
        let mut miss: Option<(f32, usize)> = None;
        let mut cand: Vec<u32> = Vec::new();
        self.mesh.grid.ray_candidates(eye, dir, &mut cand);
        let use_all = cand.is_empty();
        let scan_n = if use_all { self.mesh.cpu_pb.len() } else { cand.len() };
        for k in 0..scan_n {
            let i = if use_all { k } else { cand[k] as usize };
            let p = &self.mesh.cpu_pb[i];
            let o = p.center - eye;
            let t = o.dot(dir);
            let perp2 = (o.length_squared() - t * t).max(0.0);
            let r2 = p.radius * p.radius;
            if perp2 <= r2 {
                let te = (t - (r2 - perp2).sqrt()).max(0.0);
                if hit.map_or(true, |b| te < b.0) {
                    hit = Some((te, i));
                }
            } else if t > 0.0 {
                let m = perp2.sqrt() - p.radius;
                if miss.map_or(true, |b| m < b.0) {
                    miss = Some((m, i));
                }
            }
        }
        let Some((_, bi)) = hit.or(miss) else { return };
        let c = self.mesh.cpu_pb[bi].center;
        let dist = (c - eye).length().max(1e-30);
        self.win_focus = Some((c, dist * 0.6));
        self.win_cone = Some((eye, dir));
        self.win_request(budget, pv);
        self.win_focus = None;
        self.redraw = 8;
    }
    fn win_flush(&mut self, pend: &mut HashMap<u32, [f32; 3]>) {
        if pend.is_empty() {
            return;
        }
        let mut idx: Vec<u32> = Vec::with_capacity(pend.len());
        let mut pos: Vec<f32> = Vec::with_capacity(pend.len() * 3);
        for (&i, p) in pend.iter() {
            idx.push(i);
            pos.extend_from_slice(p);
        }
        pend.clear();
        self.win_apply(&idx, &pos);
    }
    fn poll_live(&mut self) {
        if self.live.is_none() && self.link_retry.elapsed().as_secs_f32() > 1.0 {
            self.link_retry = Instant::now();
            self.live = start_live_link(9876);
            if self.live.is_some() {
                self.redraw = 8;
            }
        }
        let cn = self.live.as_ref().map_or(false, |l| l.connected.load(Ordering::Relaxed));
        if cn != self.link_was {
            self.link_was = cn;
            self.redraw = 8;
        }
        let mut last: Option<Mesh> = None;
        let mut ctl: Vec<LiveMsg> = Vec::new();
        if let Some(l) = &self.live {
            while let Ok(c) = l.ctl.try_recv() {
                ctl.push(c);
            }
        }
        let mut pend: HashMap<u32, [f32; 3]> = HashMap::new();
        for c in ctl {
            match c {
                LiveMsg::WinReq(b, f) => {
                    self.win_flush(&mut pend);
                    self.win_request(b, f & 1 != 0);
                }
                LiveMsg::WinDelta(i, p, gn) => {
                    let cur = self.win.as_ref().map_or(false, |w| w.wgen == gn);
                    let old = self.prev_win.as_ref().map_or(false, |w| w.wgen == gn);
                    if cur {
                        for (k, &id) in i.iter().enumerate() {
                            if k * 3 + 2 < p.len() {
                                pend.insert(id, [p[k * 3], p[k * 3 + 1], p[k * 3 + 2]]);
                            }
                        }
                    } else if old {
                        let mut one: HashMap<u32, [f32; 3]> = HashMap::new();
                        for (k, &id) in i.iter().enumerate() {
                            if k * 3 + 2 < p.len() {
                                one.insert(id, [p[k * 3], p[k * 3 + 1], p[k * 3 + 2]]);
                            }
                        }
                        self.win_flush(&mut pend);
                        std::mem::swap(&mut self.win, &mut self.prev_win);
                        self.win_flush(&mut one);
                        std::mem::swap(&mut self.win, &mut self.prev_win);
                    }
                }
                LiveMsg::View(b, f, v) => {
                    self.win_flush(&mut pend);
                    self.win_view(b, f & 1 != 0, v, None);
                }
                LiveMsg::ViewLocal(b, f, v, gn) => {
                    self.win_flush(&mut pend);
                    let wc = self
                        .win
                        .as_ref()
                        .filter(|w| w.wgen == gn)
                        .or(self.prev_win.as_ref().filter(|w| w.wgen == gn))
                        .map(|w| (w.c, w.r));
                    if let Some((c, r)) = wc {
                        let eye = c + Vec3::new(v[0], v[1], v[2]) * r;
                        self.win_view(b, f & 1 != 0, v, Some(eye));
                    }
                }
                LiveMsg::Geo(_) => {}
            }
        }
        self.win_flush(&mut pend);
        if let Some(l) = &self.live {
            while let Ok(m) = l.rx.try_recv() {
                last = Some(m);
            }
        }
        if !self.link_live {
            last = None;
        }
        if let Some(m) = last {
            self.apply_live_mesh(m);
            self.redraw = 8;
        }
    }

    fn live_send(&self, bytes: Vec<u8>) {
        if let Some(l) = &self.live {
            let s2 = l.out.lock().ok().and_then(|g| g.as_ref().and_then(|s| s.try_clone().ok()));
            if s2.is_some() {
                let _ = l.wtx.send(bytes);
            }
        }
    }

    fn read_disp_bytes(&self) -> Vec<u8> {
        let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as u64;
        let n = self.next_tile as u64;
        let mut disp: Vec<u8> = Vec::new();
        if n > 0 {
            let size = n * tw;
            let st = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("win_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&self.mesh.disp, 0, &st, 0, size);
            self.queue.submit(Some(enc.finish()));
            st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            self.device.poll(wgpu::Maintain::Wait);
            {
                let data = st.slice(..).get_mapped_range();
                disp.extend_from_slice(&data[..]);
            }
            st.unmap();
        }
        disp
    }

    fn read_disp_tiles(&self, tiles: &[u32]) -> Vec<u8> {
        let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as u64;
        let n = self.next_tile as u64;
        if n == 0 || tiles.is_empty() {
            return Vec::new();
        }
        let mut ts: Vec<u32> = tiles.iter().copied().filter(|&t| (t as u64) < n).collect();
        ts.sort_unstable();
        ts.dedup();
        if ts.is_empty() {
            return Vec::new();
        }
        let st = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("win_tiles_staging"),
            size: ts.len() as u64 * tw,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        for (k, t) in ts.iter().enumerate() {
            enc.copy_buffer_to_buffer(&self.mesh.disp, *t as u64 * tw, &st, k as u64 * tw, tw);
        }
        self.queue.submit(Some(enc.finish()));
        st.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let twu = tw as usize;
        let mut disp = vec![0u8; n as usize * twu];
        {
            let data = st.slice(..).get_mapped_range();
            for (k, t) in ts.iter().enumerate() {
                let o = *t as usize * twu;
                disp[o..o + twu].copy_from_slice(&data[k * twu..(k + 1) * twu]);
            }
        }
        st.unmap();
        disp
    }
    fn win_request(&mut self, budget: u32, whole: bool) {
        let budget = (budget as usize).clamp(64, 8_000_000);
        let d = self.mesh.disp_res as usize;
        let s = d + 1;
        let stride = (s * s + 1) & !1;
        let focus = self.win_focus.take();
        let cone = self.win_cone.take();
        let sel = self.win_sel.take();
        let sel_c = sel.as_ref().filter(|s| !s.is_empty()).map(|s| {
            let mut c = Vec3::ZERO;
            for &p in s.iter() {
                c += self.mesh.cpu_pb[p as usize].center;
            }
            c / s.len() as f32
        });
        let center = sel_c
            .or(focus.map(|f| f.0))
            .unwrap_or_else(|| self.pick_hit.unwrap_or(self.cam.target));
        let mut reach = focus.map(|f| f.1).unwrap_or(self.cam.dist as f32 * 0.6).max(1e-30);
        if cone.is_some() {
            reach *= 5.0;
        }
        let mut pids: Vec<u32> = Vec::new();
        if let Some(s) = &sel {
            pids = s.clone();
        }
        for _ in 0..60 {
            if sel.is_some() {
                break;
            }
            pids.clear();
            self.mesh.grid.query(&self.mesh.cpu_pb, center, reach, &mut pids, usize::MAX);
            if !pids.is_empty() {
                break;
            }
            reach *= 2.0;
        }
        if pids.is_empty() {
            eprintln!("window: no patches near focus");
            return;
        }
        let maxp = (budget / if sel.is_some() { 1 } else if cone.is_some() { 4 } else { 9 }).max(1);
        if let Some((eye, dir)) = cone {
            let mut sc: Vec<(f32, u32)> = Vec::with_capacity(pids.len());
            for &p in &pids {
                let pb = &self.mesh.cpu_pb[p as usize];
                let o = pb.center - eye;
                let t = o.dot(dir);
                let perp = (o.length_squared() - t * t).max(0.0).sqrt();
                if t + pb.radius > 0.0 && perp - pb.radius <= (t + pb.radius) * 0.9 {
                    sc.push((perp.atan2(t), p));
                }
            }
            if !sc.is_empty() {
                sc.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                sc.truncate(maxp);
                pids = sc.into_iter().map(|x| x.1).collect();
            }
        }
        let mut guard = 0;
        while sel.is_none() && pids.len() > maxp && guard < 80 {
            let mut t: Vec<u32> = Vec::new();
            self.mesh.grid.query(&self.mesh.cpu_pb, center, reach * 0.8, &mut t, usize::MAX);
            if t.is_empty() {
                break;
            }
            reach *= 0.8;
            pids = t;
            guard += 1;
        }
        pids.truncate(maxp);
        let mut r = 1e-30f32;
        for &p in &pids {
            let pb = &self.mesh.cpu_pb[p as usize];
            r = r.max((pb.center - center).length() + pb.radius);
        }
        let per = budget as f32 / pids.len() as f32;
        let g = (per.sqrt().floor() as usize).clamp(1, d);
        let s1 = g + 1;
        let np = pids.len();
        let disp = if whole && self.mesh.patch_count <= 4_000_000 {
            self.read_disp_bytes()
        } else {
            let tl: Vec<u32> = pids
                .iter()
                .map(|&p| self.page[p as usize])
                .filter(|&t| t != NO_TILE)
                .collect();
            self.read_disp_tiles(&tl)
        };
        let mut base: Vec<f32> = Vec::with_capacity(np * g * g * 3);
        let mut uid: Vec<u32> = Vec::with_capacity(np * s1 * s1);
        let mut quadsv: Vec<u32> = Vec::with_capacity(np * g * g * 4);
        {
            let ctx = ExportCtx {
                pos: &self.mesh.cpu_pos,
                nrm: &self.mesh.cpu_nrm,
                quads: &self.mesh.cpu_quads,
                page: &self.page,
                disp: &disp,
                d,
                stride,
                noise: false,
            };
            let mut map: HashMap<[i64; 3], u32, std::hash::BuildHasherDefault<FastH>> =
                HashMap::with_capacity_and_hasher(np * g * g + 16, Default::default());
            let q = 2e4f32 / r;
            for &pid in &pids {
                for j in 0..=g {
                    for i in 0..=g {
                        let u = i as f32 / g as f32;
                        let v = j as f32 / g as f32;
                        let bp = ctx.eval_pos(pid as usize, u, v);
                        let key = [
                            ((bp.x - center.x) * q).round() as i64,
                            ((bp.y - center.y) * q).round() as i64,
                            ((bp.z - center.z) * q).round() as i64,
                        ];
                        let id = match map.get(&key) {
                            Some(&id) => id,
                            None => {
                                let p = ctx.surf(pid as usize, u, v);
                                let id = (base.len() / 3) as u32;
                                let l = (p - center) / r;
                                base.extend_from_slice(&[l.x, l.y, l.z]);
                                map.insert(key, id);
                                id
                            }
                        };
                        uid.push(id);
                    }
                }
            }
        }
        for k in 0..np {
            let b = k * s1 * s1;
            for j in 0..g {
                for i in 0..g {
                    quadsv.push(uid[b + j * s1 + i]);
                    quadsv.push(uid[b + j * s1 + i + 1]);
                    quadsv.push(uid[b + (j + 1) * s1 + i + 1]);
                    quadsv.push(uid[b + (j + 1) * s1 + i]);
                }
            }
        }
        let nv = base.len() / 3;
        let nq = np * g * g;
        let co = center + self.rebased;
        let mut msg: Vec<u8> = Vec::with_capacity(28 + nv * 12 + nq * 16);
        msg.extend_from_slice(b"MPWN");
        msg.extend_from_slice(&(nv as u32).to_le_bytes());
        msg.extend_from_slice(&(nq as u32).to_le_bytes());
        msg.extend_from_slice(&r.to_le_bytes());
        msg.extend_from_slice(&co.x.to_le_bytes());
        msg.extend_from_slice(&co.y.to_le_bytes());
        msg.extend_from_slice(&co.z.to_le_bytes());
        msg.extend_from_slice(&self.win_gen.wrapping_add(1).to_le_bytes());
        msg.extend_from_slice(bytemuck::cast_slice(&base));
        msg.extend_from_slice(bytemuck::cast_slice(&quadsv));
        if whole && self.mesh.patch_count <= 4_000_000 {
            let pctx = ExportCtx {
                pos: &self.mesh.cpu_pos,
                nrm: &self.mesh.cpu_nrm,
                quads: &self.mesh.cpu_quads,
                page: &self.page,
                disp: &disp,
                d,
                stride,
                noise: false,
            };
            let inset = self.mesh.grid.avg_r * 0.3;
            let mut pv: Vec<f32> = Vec::with_capacity(self.mesh.cpu_pos.len() * 3 + 12);
            for (p, n) in self.mesh.cpu_pos.iter().zip(self.mesh.cpu_nrm.iter()) {
                let l = (*p - *n * inset - center) / r;
                pv.extend_from_slice(&[l.x, l.y, l.z]);
            }
            let mut pq: Vec<u32> = Vec::with_capacity(self.mesh.cpu_quads.len() * 4);
            for (pid, q) in self.mesh.cpu_quads.iter().enumerate() {
                if self.page[pid] == NO_TILE {
                    pq.extend_from_slice(&q[..]);
                } else {
                    let b0 = (pv.len() / 3) as u32;
                    for (k, uv) in [[0.0f32, 0.0f32], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].iter().enumerate() {
                        let l = (pctx.surf(pid, uv[0], uv[1]) - pctx.eval_nrm(pid, uv[0], uv[1]) * inset - center) / r;
                        pv.extend_from_slice(&[l.x, l.y, l.z]);
                        pq.push(b0 + k as u32);
                    }
                }
            }
            if !pq.is_empty() {
                let nvp = pv.len() / 3;
                let nqp = pq.len() / 4;
                msg.extend_from_slice(b"MPPV");
                msg.extend_from_slice(&(nvp as u32).to_le_bytes());
                msg.extend_from_slice(&(nqp as u32).to_le_bytes());
                msg.extend_from_slice(&r.to_le_bytes());
                msg.extend_from_slice(&co.x.to_le_bytes());
                msg.extend_from_slice(&co.y.to_le_bytes());
                msg.extend_from_slice(&co.z.to_le_bytes());
                msg.extend_from_slice(&self.win_gen.wrapping_add(1).to_le_bytes());
                msg.extend_from_slice(bytemuck::cast_slice(&pv));
                msg.extend_from_slice(bytemuck::cast_slice(&pq));
            }
        }
        self.live_send(msg);
        eprintln!("window: {} patches, {} verts, {} quads, grid {}", np, nv, nq, g);
        self.win_gen = self.win_gen.wrapping_add(1);
        self.prev_win = self.win.take();
        self.win = Some(WinProxy { pc: self.mesh.patch_count, pids, g, uid, base, r, c: center, disp, tmax: HashMap::new(), wgen: self.win_gen });
    }

    fn win_apply(&mut self, idx: &[u32], pos: &[f32]) {
        let Some(mut w) = self.win.take() else { return };
        if w.pc != self.mesh.patch_count {
            self.prev_win = None;
            eprintln!("window dropped: patch count changed");
            return;
        }
        let nu = w.base.len() / 3;
        let mut dv = vec![Vec3::ZERO; nu];
        let mut mark = vec![false; nu];
        for (k, &i) in idx.iter().enumerate() {
            let i = i as usize;
            if i >= nu || k * 3 + 2 >= pos.len() {
                continue;
            }
            let nw = Vec3::new(pos[k * 3], pos[k * 3 + 1], pos[k * 3 + 2]);
            let o = Vec3::new(w.base[i * 3], w.base[i * 3 + 1], w.base[i * 3 + 2]);
            let dl = nw - o;
            if dl.length_squared() > 0.0 {
                dv[i] = dl;
                mark[i] = true;
            }
            w.base[i * 3] = nw.x;
            w.base[i * 3 + 1] = nw.y;
            w.base[i * 3 + 2] = nw.z;
        }
        let d = self.mesh.disp_res as usize;
        let s = d + 1;
        let stride = (s * s + 1) & !1;
        let tw = stride * 2;
        let g = w.g;
        let s1 = g + 1;
        let ctx = ExportCtx {
            pos: &self.mesh.cpu_pos,
            nrm: &self.mesh.cpu_nrm,
            quads: &self.mesh.cpu_quads,
            page: &[],
            disp: &[],
            d,
            stride,
            noise: false,
        };
        let mut dd = vec![0f32; s1 * s1];
        for k in 0..w.pids.len() {
            let pid = w.pids[k];
            let pu = pid as usize;
            let b = k * s1 * s1;
            let mut any = false;
            for t in 0..s1 * s1 {
                if mark[w.uid[b + t] as usize] {
                    any = true;
                    break;
                }
            }
            if !any {
                continue;
            }
            let ps = ctx.patch_s(pu);
            for j in 0..=g {
                for i in 0..=g {
                    let id = w.uid[b + j * s1 + i] as usize;
                    dd[j * s1 + i] = if mark[id] {
                        let n = ctx.eval_nrm(pu, i as f32 / g as f32, j as f32 / g as f32);
                        dv[id].dot(n) * w.r / ps
                    } else {
                        0.0
                    };
                }
            }
            let mut tile = self.page[pu];
            if tile == NO_TILE {
                if self.next_tile >= self.mesh.max_tiles {
                    continue;
                }
                tile = self.next_tile;
                self.next_tile += 1;
                self.page[pu] = tile;
                self.queue.write_buffer(&self.mesh.ptable, pu as u64 * 4, bytemuck::bytes_of(&tile));
            }
            let tb = tile as usize * tw;
            if w.disp.len() < tb + tw {
                w.disp.resize(tb + tw, 0);
            }
            let lim = (DISP_CLAMP / ps).min(60000.0);
            let mut mn = usize::MAX;
            let mut mxi = 0usize;
            let mut cmax = 0f32;
            for cj in 0..g {
                for ci in 0..g {
                    let c00 = dd[cj * s1 + ci];
                    let c10 = dd[cj * s1 + ci + 1];
                    let c01 = dd[(cj + 1) * s1 + ci];
                    let c11 = dd[(cj + 1) * s1 + ci + 1];
                    if c00 == 0.0 && c10 == 0.0 && c01 == 0.0 && c11 == 0.0 {
                        continue;
                    }
                    let x0 = (ci * d) / g;
                    let x1 = if ci == g - 1 { d + 1 } else { ((ci + 1) * d) / g };
                    let y0 = (cj * d) / g;
                    let y1 = if cj == g - 1 { d + 1 } else { ((cj + 1) * d) / g };
                    for ty in y0..y1 {
                        let fy = ty as f32 * g as f32 / d as f32 - cj as f32;
                        for tx in x0..x1 {
                            let fx = tx as f32 * g as f32 / d as f32 - ci as f32;
                            let add = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy;
                            let it = ty * s + tx;
                            let o = tb + it * 2;
                            let old = f16_to_f32(u16::from_le_bytes([w.disp[o], w.disp[o + 1]]));
                            let val = (old + add).clamp(-lim, lim);
                            let h = f32_to_f16(val);
                            w.disp[o] = (h & 0xff) as u8;
                            w.disp[o + 1] = (h >> 8) as u8;
                            mn = mn.min(it);
                            mxi = mxi.max(it);
                            cmax = cmax.max(val.abs());
                        }
                    }
                }
            }
            if mn == usize::MAX {
                continue;
            }
            let st = (mn * 2) & !3;
            let en = ((((mxi + 1) * 2) + 3) & !3).min(tw);
            self.queue.write_buffer(&self.mesh.disp, (tb + st) as u64, &w.disp[tb + st..tb + en]);
            let tm = match w.tmax.get(&pid) {
                Some(&v) => v.max(cmax),
                None => {
                    let mut m = 0f32;
                    for t in 0..s * s {
                        let o = tb + t * 2;
                        m = m.max(f16_to_f32(u16::from_le_bytes([w.disp[o], w.disp[o + 1]])).abs());
                    }
                    m
                }
            };
            w.tmax.insert(pid, tm);
            self.queue.write_buffer(&self.mesh.dmax, pu as u64 * 4, bytemuck::bytes_of(&tm.to_bits()));
        }
        self.win = Some(w);
        self.sculpt_dirty = true;
        self.redraw = 8;
    }
    fn apply_live_mesh(&mut self, mesh: Mesh) {
        let is_live = self.mesh_label == "BLENDER LIVE";
        self.rebased = Vec3::ZERO;
        if is_live && mesh.quads == self.mesh.cpu_quads && mesh.pos.len() == self.mesh.cpu_pos.len() {
            self.mesh.cpu_pos = mesh.pos;
            self.mesh.cpu_nrm = mesh.nrm;
            let mut vdata: Vec<[f32; 4]> = Vec::with_capacity(self.mesh.cpu_pos.len() * 2);
            for (p, n) in self.mesh.cpu_pos.iter().zip(self.mesh.cpu_nrm.iter()) {
                vdata.push([p.x, p.y, p.z, 0.0]);
                vdata.push([n.x, n.y, n.z, 0.0]);
            }
            self.queue.write_buffer(&self.mesh.verts, 0, bytemuck::cast_slice(&vdata));
            let (pbg, pbc) = build_bounds(MeshRef {
                pos: &self.mesh.cpu_pos,
                nrm: &self.mesh.cpu_nrm,
                quads: &self.mesh.cpu_quads,
            });
            self.queue.write_buffer(&self.mesh.pbs, 0, bytemuck::cast_slice(&pbg));
            let cd = make_cdata(&pbc);
            self.queue.write_buffer(&self.mesh.cbs, 0, bytemuck::cast_slice(&cd));
            self.mesh.cpu_pb = pbc;
            self.mesh.grid = PatchGrid::build(&self.mesh.cpu_pb);
            self.have_prev = false;
            return;
        }
        let g = match upload_mesh(&self.device, &mesh) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("live mesh failed: {}", e);
                return;
            }
        };
        let old_pc = self.mesh.patch_count as usize;
        let old_n = self.next_tile;
        let same = g.patch_count as usize == old_pc && g.disp_res == self.mesh.disp_res && g.max_tiles >= old_n;
        if same {
            let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as u64;
            let mut enc = self.device.create_command_encoder(&Default::default());
            if old_n > 0 {
                enc.copy_buffer_to_buffer(&self.mesh.disp, 0, &g.disp, 0, old_n as u64 * tw);
            }
            enc.copy_buffer_to_buffer(&self.mesh.dmax, 0, &g.dmax, 0, old_pc as u64 * 4);
            self.queue.submit(Some(enc.finish()));
            self.queue.write_buffer(&g.ptable, 0, bytemuck::cast_slice(&self.page));
        } else {
            self.page = vec![NO_TILE; g.patch_count as usize];
            self.next_tile = 0;
            self.clear_undo();
        }
        if !is_live {
            self.cam = Camera::new();
        }
        self.mesh = g;
        self.mesh_label = "BLENDER LIVE".to_string();
        self.base_obj = true;
        self.deform_active = false;
        self.deform_grab.clear();
        self.hover = None;
        self.have_prev = false;
        self.rebuild_bgs();
    }
    fn in_vp(&self, m: (f32, f32)) -> bool {
        let v = self.vrect;
        m.0 >= v.0 && m.0 < v.0 + v.2 && m.1 >= v.1 && m.1 < v.1 + v.3
    }
    fn hit(&self, m: (f32, f32)) -> Option<Action> {
        self.buttons
            .iter()
            .find(|b| m.0 >= b.x && m.0 <= b.x + b.w && m.1 >= b.y && m.1 <= b.y + b.h)
            .map(|b| b.action)
    }

    fn render(&mut self) {
        if self.redraw == 0 && !(self.sculpt && self.left) {
            self.last = Instant::now();
            return;
        }
        self.redraw = self.redraw.saturating_sub(1);
        // ---- timing ----
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32();
        self.last = now;
        self.ema = if self.ema == 0.0 { dt } else { self.ema * 0.97 + dt * 0.03 };
        self.worst = self.worst.max(dt);
        if now.duration_since(self.worst_t).as_secs_f32() > 1.0 {
            self.worst_shown = self.worst;
            self.worst = 0.0;
            self.worst_t = now;
        }
        let fps = 1.0 / self.ema.max(1e-6);

        if !self.deform_active && self.cam.dist < 0.5 && (self.cam.target.length() as f64) > self.cam.dist * 8.0 {
            let sh = self.cam.target;
            self.rebase(sh);
        }
        // ---- camera ----
        let w = self.config.width as f32;
        let h = self.config.height as f32;
        let kui = (self.window.scale_factor() as f32).max(0.5);
        let ui_w = w / kui;
        let ui_h = h / kui;
        let lw = (ui_w * 0.19).clamp(230.0, 280.0);
        let rw = (ui_w * 0.215).clamp(250.0, 310.0);
        let menu_h = 32.0f32;
        let status_h = 26.0f32;
        let bottom_h = 232.0f32;
        let vx_l = lw;
        let vy_l = menu_h;
        let vw_l = (ui_w - lw - rw).max(64.0);
        let vh_l = (ui_h - menu_h - status_h - bottom_h).max(100.0);
        let vx = (vx_l * kui).round().min(w - 1.0);
        let vy = (vy_l * kui).round().min(h - 1.0);
        let vw = ((vx_l + vw_l) * kui).round().min(w).max(vx + 1.0) - vx;
        let vh = ((vy_l + vh_l) * kui).round().min(h).max(vy + 1.0) - vy;
        self.vrect = (vx, vy, vw, vh);
        let eye = self.cam.eye();
        let near = ((self.cam.dist * 0.1) as f32).clamp(1e-30, NEAR * 100.0);
        let proj = Mat4::perspective_infinite_reverse_rh(FOV_Y, vw / vh, near);
        let vp = proj * Mat4::look_to_rh(eye, -self.cam.dir(), Vec3::Y);
        let p00 = proj.x_axis.x;
        let p11 = proj.y_axis.y;
        if self.auto_subdiv {
            let pxu = vh * p11 * 0.5 / self.cam.dist.max(1e-30) as f32;
            let s0 = 3.5 / (self.mesh.patch_count.max(1) as f32).sqrt();
            let need = (s0 * pxu / self.target_px.max(0.5)).max(1.0).log2().ceil() as usize + 1;
            self.lmax = self.lmax.max(need.min(MAX_LEVEL));
        }

        // ---- sculpt hover + brush dab ----
        self.hover = None;
        if (self.sculpt || self.deform) && !self.right && !self.mid {
            self.hover = self.pick_hit;
            if let Some(hp) = self.hover {
                let mut near: Vec<u32> = Vec::new();
                self.mesh.grid.query(&self.mesh.cpu_pb, hp, 0.0, &mut near, 0);
                let lr = near.first().map(|&i| self.mesh.cpu_pb[i as usize].radius).unwrap_or(self.mesh.grid.avg_r);
                let min_r = (lr / self.mesh.disp_res as f32 * 1.5).max(1e-30);
                self.brush_radius = (self.brush_scr * (hp - eye).length() * 2.0 / p11).clamp(min_r, 1.0);
            }
        }
        let mdx = self.mouse.0 - self.prev_mouse.0;
        let mdy = self.mouse.1 - self.prev_mouse.1;
        self.prev_mouse = self.mouse;
        if self.sculpt && self.left && self.follow && self.alpha_rot {
            let l = (mdx * mdx + mdy * mdy).sqrt();
            if l > 1.5 {
                let sx = self.stroke_dir.0 * 0.85 + mdx / l * 0.15;
                let sy = self.stroke_dir.1 * 0.85 + mdy / l * 0.15;
                let sl = (sx * sx + sy * sy).sqrt().max(1e-6);
                self.stroke_dir = (sx / sl, sy / sl);
            }
        } else if !self.left {
            self.stroke_dir = (1.0, 0.0);
        }
        if self.reset_sculpt {
            for t in self.page.iter_mut() {
                *t = NO_TILE;
            }
            self.next_tile = 0;
            self.queue.write_buffer(&self.mesh.ptable, 0, bytemuck::cast_slice(&self.page));
            self.clear_undo();
        }
        if !(self.sculpt && self.left) && !self.stroke_seen.is_empty() {
            if !self.stroke_tiles.is_empty() {
                let st = std::mem::take(&mut self.stroke_tiles);
                self.undo_stack.push(st);
            }
            self.stroke_seen.clear();
        }
        let mut brush_count = 0u32;
        if self.sculpt && self.left {
            if let Some(hit) = self.hover {
                let mut list: Vec<u32> = Vec::new();
                let rmul = if self.brush_mode == 2 { 1.75 } else { 1.0 };
                let mut rad = self.brush_radius;
                for _ in 0..10 {
                    list.clear();
                    self.mesh.grid.query(&self.mesh.cpu_pb, hit, rad * rmul, &mut list, BRUSH_PATCH_CAP);
                    if list.len() <= BRUSH_PATCH_CAP {
                        break;
                    }
                    rad *= 0.8;
                }
                list.truncate(BRUSH_PATCH_CAP);
                self.brush_radius = rad;
                for &pid in &list {
                    if self.page[pid as usize] == NO_TILE && self.next_tile < self.mesh.max_tiles {
                        self.page[pid as usize] = self.next_tile;
                        self.queue
                            .write_buffer(&self.mesh.ptable, pid as u64 * 4, bytemuck::bytes_of(&self.next_tile));
                        self.next_tile += 1;
                    }
                }
                list.retain(|&p| self.page[p as usize] != NO_TILE);
                for &pid in &list {
                    let tile = self.page[pid as usize];
                    if self.stroke_seen.insert(tile) {
                        if self.free_slots.is_empty() && !self.undo_stack.is_empty() {
                            let old = self.undo_stack.remove(0);
                            for (_, sl) in old {
                                self.free_slots.push(sl);
                            }
                        }
                        if let Some(slot) = self.free_slots.pop() {
                            self.stroke_tiles.push((tile, slot));
                            self.pending_undo.push((tile, slot));
                        }
                    }
                }
                if !list.is_empty() {
                    self.queue.write_buffer(&self.mesh.plist, 0, bytemuck::cast_slice(&list));
                    let sign = if self.ctrl { -1.0 } else { 1.0 };
                    let (cr, cu) = self.cam.basis();
                    let fwd = -self.cam.dir();
                    let dirw = (cr * self.stroke_dir.0 - cu * self.stroke_dir.1).normalize_or_zero();
                    let rxv = if dirw == Vec3::ZERO { cr } else { dirw };
                    let ryv = rxv.cross(fwd);
                    let k = match self.brush_mode {
                        1 => 1.2,
                        2 => 1.2,
                        _ => 0.8,
                    };
                    let b = BrushU {
                        pos: [hit.x, hit.y, hit.z, self.brush_radius],
                        p: [
                            sign * self.brush_radius * k * self.strength * dt.min(0.1),
                            self.mesh.disp_res as f32,
                            list.len() as f32,
                            DISP_CLAMP,
                        ],
                        rx: [rxv.x, rxv.y, rxv.z, self.brush_mode as f32],
                        ry: [ryv.x, ryv.y, ryv.z, ALPHA_RES as f32],
                        fw: [fwd.x, fwd.y, fwd.z, self.falloff],
                    };
                    self.queue.write_buffer(&self.brush_buf, 0, bytemuck::bytes_of(&b));
                    brush_count = list.len() as u32;
                    self.sculpt_dirty = true;
                }
            }
        }

        // ---- multires deformation stage: move coarse base cage, detail follows ----
        if self.deform && self.left {
            if !self.deform_active {
                if let Some(hit) = self.hover {
                    let reach = self.brush_radius;
                    let mut g: Vec<(u32, f32, Vec3)> = Vec::new();
                    for (i, p) in self.mesh.cpu_pos.iter().enumerate() {
                        let d = (*p - hit).length();
                        if d < reach {
                            let t = 1.0 - d / reach;
                            g.push((i as u32, t * t * (3.0 - 2.0 * t), *p));
                        }
                    }
                    if !g.is_empty() {
                        self.deform_s0 = face_sums(&self.mesh.cpu_pos, &self.mesh.cpu_quads);
                        self.deform_n0 = self.mesh.cpu_nrm.clone();
                        self.deform_grab = g;
                        self.deform_hit = hit;
                        self.deform_start = self.mouse;
                        self.deform_active = true;
                    }
                }
            }
            if self.deform_active {
                let (cr, cu) = self.cam.basis();
                let k = (self.deform_hit - eye).length() * 2.0 / p11 / vh;
                let ddx = self.mouse.0 - self.deform_start.0;
                let ddy = self.mouse.1 - self.deform_start.1;
                let delta = (cr * ddx - cu * ddy) * k;
                for &(i, wgt, p0) in &self.deform_grab {
                    self.mesh.cpu_pos[i as usize] = p0 + delta * wgt;
                }
                self.refresh_base();
            }
        } else if self.deform_active {
            self.deform_active = false;
            self.deform_grab.clear();
            self.mesh.grid = PatchGrid::build(&self.mesh.cpu_pb);
        }
        // ---- uniforms ----
        {
            let mut dq = 0.0f64;
            for l in 0..NL {
                dq += self.stats[l * 5 + 1] as f64 * 4f64.powi(l as i32);
            }
            if dq > QUAD_BUDGET * 2.0 {
                self.lod_scale *= 1.3;
            } else if dq > QUAD_BUDGET {
                self.lod_scale *= 1.06;
            } else if dq < QUAD_BUDGET * 0.6 {
                self.lod_scale *= 0.92;
            }
            self.lod_scale = self.lod_scale.clamp(1.0, 4096.0);
        }
        let planes = frustum_planes(&vp);
        let mut pl = [[0.0f32; 4]; 5];
        for i in 0..5 {
            pl[i] = planes[i].to_array();
        }
        let mode = if self.wire { 2.0 } else if self.heat { 1.0 } else { 0.0 };
        let pc = self.mesh.patch_count;
        let uni = Uniforms {
            view_proj: vp.to_cols_array_2d(),
            prev_vp: self.prev_vp.to_cols_array_2d(),
            planes: pl,
            cam: [eye.x, eye.y, eye.z, near],
            screen: [vw, vh, self.hiz.w as f32, self.hiz.h as f32],
            proj: [p00, p11, self.prev_p.0, self.prev_p.1],
            cfg0: [self.lmax.min(SHADER_MAX_LEVEL) as f32, self.target_px * self.lod_scale, self.mesh.disp_res as f32, pc as f32],
            cfg1: [
                if self.noise { 1.0 } else { 0.0 },
                NOISE_AMP,
                if self.lod { 1.0 } else { 0.0 },
                if self.occlusion
                    && self.have_prev
                    && !(self.deform && self.left)
                    && (near - self.prev_near).abs() <= self.prev_near * 0.001
                {
                    1.0
                } else {
                    0.0
                },
            ],
            cfg2: [
                mode,
                self.hiz.mips as f32,
                if self.noise { 0.4 } else { 0.25 },
                if self.next_tile > 0 { DISP_CLAMP } else { 0.0 },
            ],
            cfg3: [self.mesh.list_cap as f32, TILE_LEVEL as f32, 0.0, 0.0],
            vpr: [vx / w, vy / h, vw / w, vh / h],
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uni));

        // ---- stats ----
        let st = self.stats;
        let mut drawn_tris = 0.0f64;
        let mut lvl_cnt = [0u32; NL];
        for l in 0..NL {
            lvl_cnt[l] = st[l * 5 + 1];
            drawn_tris += lvl_cnt[l] as f64 * 4f64.powi(l as i32);
        }
        let model_tris = pc as f64 * 4f64.powi(self.lmax as i32);
        let explicit_gb = model_tris * 48.0 / 1e9;
        let mem_mb = self.mesh.bytes as f64 / 1e6;
        let per_patch = 4f64.powi(self.lmax as i32);
        let grid_pp = 2f64.powi(self.lmax as i32);

        let mut ui = Ui {
            ov: Overlay { v: Vec::with_capacity(65536), w, h },
            k: kui,
            srgb: self.config.format.is_srgb(),
            buttons: Vec::new(),
        };
        let accent = 0x3d9bffu32;
        let txt = 0xdcdfe4u32;
        let dim = 0x9aa0aau32;
        let brd = 0x2a2c31u32;
        let panel = 0x1b1c1fu32;
        let bgc = {
            let b = ui.c(0x17181b, 1.0);
            wgpu::Color { r: b[0] as f64, g: b[1] as f64, b: b[2] as f64, a: 1.0 }
        };
        let top = menu_h;
        let bot = ui_h - status_h;

        // brush ring (inside viewport, drawn first so panels cover overflow)
        if let Some(hit) = self.hover {
            let c = vp * hit.extend(1.0);
            if c.w > 0.0 {
                let sx = vx + (c.x / c.w * 0.5 + 0.5) * vw;
                let sy = vy + (0.5 - c.y / c.w * 0.5) * vh;
                let rpx = self.brush_radius / c.w * p11 * vh * 0.5;
                let sr = (2.0 * kui).round().max(1.0);
                let col = ui.c(0xffcc33, 0.9);
                for kk in 0..32 {
                    let a = kk as f32 / 32.0 * std::f32::consts::TAU;
                    ui.ov.rect(sx + a.cos() * rpx - sr, sy + a.sin() * rpx - sr, 2.0 * sr, 2.0 * sr, col);
                }
            }
        }

        if let Some(a) = self.sel_drag {
            let rx0 = a.0.min(self.mouse.0) / kui;
            let ry0 = a.1.min(self.mouse.1) / kui;
            let rx1 = a.0.max(self.mouse.0) / kui;
            let ry1 = a.1.max(self.mouse.1) / kui;
            ui.fill(rx0, ry0, rx1 - rx0, ry1 - ry0, 0x3d9bff, 0.15);
            ui.fill(rx0, ry0, rx1 - rx0, 1.0, 0x3d9bff, 1.0);
            ui.fill(rx0, ry1 - 1.0, rx1 - rx0, 1.0, 0x3d9bff, 1.0);
            ui.fill(rx0, ry0, 1.0, ry1 - ry0, 0x3d9bff, 1.0);
            ui.fill(rx1 - 1.0, ry0, 1.0, ry1 - ry0, 0x3d9bff, 1.0);
        }
        // HUD
        {
            let hw = vw_l.min(280.0);
            let x0 = vx_l;
            let y0 = vy_l;
            let hud_h = 243.0f32;
            ui.fill(x0, y0, hw, hud_h, 0x141517, 0.94);
            ui.fill(x0 + hw - 1.0, y0, 1.0, hud_h, brd, 1.0);
            ui.fill(x0, y0 + hud_h - 1.0, hw, 1.0, brd, 1.0);
            let px = x0 + 14.0;
            let pr = x0 + hw - 14.0;
            let mut y = y0 + 14.0;
            let fps_s = format!("{:.1}", fps);
            let fw = ui.tw(&fps_s, 24.0);
            ui.textc(px, y + 15.0, 24.0, &fps_s, 0xffb454);
            ui.textc(px + fw + 8.0, y + 15.0, 11.0, "FPS", dim);
            ui.textr(pr, y + 15.0, 12.0, &format!("{:.2} ms", self.ema * 1000.0), txt);
            y += 30.0 + 12.0;
            ui.fill(px, y, hw - 28.0, 1.0, brd, 1.0);
            y += 1.0 + 12.0;
            ui.textc(px, y + 7.0, 11.0, "Model at max level", dim);
            y += 14.0 + 2.0;
            ui.textc(px, y + 14.5, 26.0, &human_words(model_tris), accent);
            y += 29.0 + 2.0;
            ui.textc(px, y + 7.0, 11.0, &format!("quads · {:.2e}", model_tris), dim);
            y += 14.0 + 12.0;
            ui.fill(px, y, hw - 28.0, 1.0, brd, 1.0);
            y += 1.0 + 12.0;
            let rows = [
                ("Worst 1s frame", format!("{:.1} ms", self.worst_shown * 1000.0)),
                ("Drawn quads", human_words(drawn_tris)),
                ("Throughput", format!("{} quads/s", human_words(drawn_tris * fps as f64))),
                ("Per patch", human_words(per_patch)),
            ];
            for (l, v) in rows.iter() {
                ui.textc(px, y + 7.0, 11.0, l, dim);
                ui.textr(pr, y + 7.0, 11.0, v, txt);
                y += 14.0 + 6.0;
            }
        }

        // view mode switcher
        {
            let labels = ["Shaded", "Wireframe", "LOD heat"];
            let cur = if self.wire {
                1
            } else if self.heat {
                2
            } else {
                0
            };
            let widths: Vec<f32> = labels.iter().map(|l| ui.tw(*l, 11.0) + 24.0).collect();
            let total: f32 = widths.iter().sum();
            let sx0 = vx_l + vw_l - 12.0 - total - 2.0;
            let sy0 = vy_l + 12.0;
            let bh = 28.0f32;
            ui.fill(sx0, sy0, total + 2.0, bh + 2.0, brd, 1.0);
            ui.fill(sx0 + 1.0, sy0 + 1.0, total, bh, 0x141517, 0.94);
            let mut bx = sx0 + 1.0;
            for (i, l) in labels.iter().enumerate() {
                let on = cur == i;
                if on {
                    ui.fill(bx, sy0 + 1.0, widths[i], bh, accent, 1.0);
                }
                ui.textc(bx + 12.0, sy0 + 1.0 + bh / 2.0, 11.0, *l, if on { 0x04101f } else { txt });
                ui.hot(bx, sy0 + 1.0, widths[i], bh, Action::SetView(i as u32));
                bx += widths[i];
            }
        }

        // axis gizmo
        if vw_l >= 380.0 {
            let (cr, cu) = self.cam.basis();
            let gx = vx_l + 300.0 + 28.0;
            let gy = vy_l + vh_l - 14.0 - 28.0;
            let axes = [(Vec3::X, 0xe5604fu32), (Vec3::Y, 0x6fcf6f), (Vec3::Z, 0x3d9bff)];
            for (a, col) in axes {
                let ex = a.dot(cr) * 24.0;
                let ey = -a.dot(cu) * 24.0;
                ui.line(gx, gy, gx + ex, gy + ey, 2.0, col);
            }
            ui.fill(gx - 3.0, gy - 3.0, 6.0, 6.0, txt, 1.0);
        }

        // camera readout
        {
            let d = self.cam.dist;
            let ds = if d < 1e-3 { format!("{:.3e}", d) } else { format!("{:.4}", d) };
            let l1 = "Camera dist";
            let bw_ = 1.0 + 12.0 + ui.tw(l1, 11.0) + 12.0 + ui.tw(&ds, 11.0) + 12.0;
            let bh_ = 1.0 + 6.0 * 2.0 + 14.0;
            let bx = vx_l + vw_l - bw_;
            let by = vy_l + vh_l - bh_;
            ui.fill(bx, by, bw_, bh_, 0x141517, 0.94);
            ui.fill(bx, by, bw_, 1.0, brd, 1.0);
            ui.fill(bx, by, 1.0, bh_, brd, 1.0);
            ui.textc(bx + 13.0, by + 14.0, 11.0, l1, dim);
            let vx2 = bx + 13.0 + ui.tw(l1, 11.0) + 12.0;
            ui.textc(vx2, by + 14.0, 11.0, &ds, txt);
        }

        // ---------------- LEFT PANEL ----------------
        {
            ui.fill(0.0, top, lw, bot - top, panel, 1.0);
            ui.fill(lw - 1.0, top, 1.0, bot - top, brd, 1.0);
            let iw = lw - 1.0 - 24.0;
            let mut y = top;
            ui.header(0.0, y, lw - 1.0, "Tools", None, 12.0);
            y += 26.0;
            let bwt = (iw - 2.0) / 3.0;
            let defs: [(&str, u32); 3] = [("Draw", 0), ("Clay", 1), ("Alpha", 2)];
            for (i, (label, id)) in defs.iter().enumerate() {
                let bx = 12.0 + i as f32 * (bwt + 1.0);
                let by = y + 12.0;
                let on = self.brush_mode == *id;
                ui.fill(bx, by, bwt, 59.0, if on { accent } else { 0x34373e }, 1.0);
                ui.fill(bx + 1.0, by + 1.0, bwt - 2.0, 57.0, if on { accent } else { 0x26282d }, 1.0);
                let fg = if on { 0x04101f } else { txt };
                let ix = bx + (bwt - 20.0) / 2.0;
                let iy = by + 10.0;
                ui.icon(i, ix, iy, fg);
                let lwid = ui.tw(label, 11.0);
                ui.textc(bx + (bwt - lwid) / 2.0, by + 10.0 + 20.0 + 5.0 + 7.0, 11.0, label, fg);
                ui.hot(bx, by, bwt, 59.0, Action::SetBrush(*id));
            }
            y += 12.0 + 59.0 + 12.0;

            ui.header(0.0, y, lw - 1.0, "Brush", None, 12.0);
            y += 26.0;
            let mut sy = y + 12.0;
            let brush_sl = [
                ("Radius", format!("{:.3}", self.brush_scr), self.brush_scr / 0.5),
                ("Strength", format!("{:.2}", self.strength), self.strength.min(1.0)),
                ("Falloff", format!("{:.2}", self.falloff), self.falloff),
            ];
            for (label, val, fr) in brush_sl.iter() {
                ui.slider(12.0, sy, iw, label, val, *fr, accent);
                sy += 25.0 + 12.0;
            }
            y += 12.0 + 3.0 * 25.0 + 2.0 * 12.0 + 12.0;

            ui.header(0.0, y, lw - 1.0, "Alpha", None, 12.0);
            y += 26.0;
            let side = (iw - 12.0) / 4.0;
            for i in 0..4usize {
                let sx = 12.0 + i as f32 * (side + 4.0);
                ui.swatch(i, sx, y + 12.0, side, i == 0, accent);
            }
            let by = y + 12.0 + side + 10.0;
            ui.dashed(12.0, by, iw, 36.0, 0x3a3d45);
            ui.textc(12.0 + 11.0, by + 18.0, 11.0, "Drop PNG / JPG to load alpha", dim);
            y += 12.0 + side + 10.0 + 36.0 + 12.0;

            ui.header(0.0, y, lw - 1.0, "Sculpt options", None, 12.0);
            y += 26.0 + 8.0;
            let rows = [
                ("Sculpt", self.sculpt, Action::ToggleSculpt),
                ("Deform base cage", self.deform, Action::ToggleDeform),
                ("Alpha rotation", self.alpha_rot, Action::ToggleAlphaRot),
                ("Alpha follows stroke", self.follow, Action::ToggleFollow),
            ];
            for (l, on, a) in rows.iter() {
                ui.toggle(12.0, y, iw, l, *on, *a, accent);
                y += 30.0;
            }
        }

        // ---------------- RIGHT PANEL ----------------
        {
            let xr = ui_w - rw;
            ui.fill(xr, top, rw, bot - top, panel, 1.0);
            ui.fill(xr, top, 1.0, bot - top, brd, 1.0);
            let ix = xr + 1.0 + 12.0;
            let iwr = rw - 1.0 - 24.0;
            let hx = xr + 1.0;
            let hwid = rw - 1.0;
            let mut y = top;
            ui.header(hx, y, hwid, "Mesh", None, 12.0);
            y += 26.0 + 12.0;
            let d_res = self.mesh.disp_res;
            let mesh_rows = [
                ("Base", self.mesh_label.clone()),
                ("Patches", human_words(pc as f64)),
                ("Displacement grid", format!("{} × {}", d_res, d_res)),
                ("Grid per patch", format!("{} × {}", human_words(grid_pp), human_words(grid_pp))),
            ];
            for (l, v) in mesh_rows.iter() {
                ui.textc(ix, y + 7.0, 11.0, l, dim);
                ui.textr(ix + iwr, y + 7.0, 11.0, v, txt);
                y += 20.0;
            }
            y += 12.0 - 6.0;

            ui.header(hx, y, hwid, "Subdivision", None, 12.0);
            y += 26.0 + 12.0;
            let lf = (self.lmax as f32 / MAX_LEVEL as f32).max(0.04);
            ui.slider(ix, y, iwr, "Max level", &format!("{} / {}", self.lmax, MAX_LEVEL), lf, accent);
            y += 25.0 + 10.0;
            let bw2 = (iwr - 4.0) / 2.0;
            ui.button(ix, y, bw2, 31.0, "Subdiv +", 0x26282d, Some(0x34373e), txt, 12.0, Action::SubdivUp);
            ui.button(ix + bw2 + 4.0, y, bw2, 31.0, "Subdiv −", 0x26282d, Some(0x34373e), txt, 12.0, Action::SubdivDown);
            y += 31.0 + 10.0;
            ui.toggle(ix, y, iwr, "Auto subdiv (zoom raises level)", self.auto_subdiv, Action::ToggleAuto, accent);
            y += 30.0 + 12.0;

            ui.header(hx, y, hwid, "Level of detail", None, 12.0);
            y += 26.0 + 12.0;
            let lod_px = self.target_px * self.lod_scale;
            ui.slider(ix, y, iwr, "LOD target", &format!("{:.1} px", lod_px), lod_px / 20.0, accent);
            y += 25.0 + 10.0;
            ui.toggle(ix, y, iwr, "LOD", self.lod, Action::ToggleLod, accent);
            y += 30.0;
            ui.toggle(ix, y, iwr, "LOD heat map", self.heat, Action::ToggleHeat, accent);
            y += 30.0 + 12.0;

            ui.header(hx, y, hwid, "Culling", None, 12.0);
            y += 26.0 + 8.0;
            ui.toggle(ix, y, iwr, "Occlusion culling", self.occlusion, Action::ToggleOcclusion, accent);
            y += 30.0;
            ui.toggle(ix, y, iwr, "Hardware cull", self.hw_cull, Action::ToggleCull, accent);
            y += 30.0 + 8.0;

            ui.header(hx, y, hwid, "Display", None, 12.0);
            y += 26.0 + 8.0;
            ui.toggle(ix, y, iwr, "VSync", self.vsync, Action::ToggleVsync, accent);
            y += 30.0;
            ui.toggle(ix, y, iwr, "Noise", self.noise, Action::ToggleNoise, accent);
            y += 30.0 + 8.0;

            ui.header(hx, y, hwid, "Blender link", None, 12.0);
            y += 26.0 + 8.0;
            let (link_txt, link_on) = match &self.live {
                Some(l) if l.connected.load(Ordering::Relaxed) => (format!("Connected :{}", l.port), true),
                Some(l) => (format!("Waiting :{}", l.port), false),
                None => ("All ports busy".to_string(), false),
            };
            ui.textc(ix, y + 7.0, 11.0, "Status", dim);
            ui.textr(ix + iwr, y + 7.0, 11.0, &link_txt, if link_on { accent } else { txt });
            y += 20.0;
            ui.toggle(ix, y, iwr, "Live cage sync", self.link_live, Action::ToggleLinkLive, accent);
            y += 30.0;
            ui.textc(ix, y + 7.0, 11.0, "Window polys", dim);
            ui.textr(ix + iwr, y + 7.0, 11.0, &human_words(self.link_budget as f64), txt);
            y += 20.0;
            ui.toggle(ix, y, iwr, "Whole mesh preview", self.link_whole, Action::ToggleLinkWhole, accent);
            y += 30.0 + 4.0;
            let lbw = (iwr - 4.0) / 2.0;
            ui.button(ix, y, lbw, 31.0, "Grab window", accent, None, 0x04101f, 12.0, Action::LinkGrab);
            ui.button(ix + lbw + 4.0, y, lbw, 31.0, "Budget", 0x26282d, Some(0x34373e), txt, 12.0, Action::LinkBudget);
            y += 31.0 + 4.0;
            ui.button(ix, y, iwr, 28.0, "Disconnect", 0x26282d, Some(0x34373e), txt, 12.0, Action::LinkDisconnect);
            y += 28.0 + 4.0;
            let rbw = (iwr - 4.0) / 2.0;
            let (rbg, rbd, rfg) = if self.region_mode {
                (accent, None, 0x04101f)
            } else {
                (0x26282d, Some(0x34373e), txt)
            };
            let rlab = if self.region_mode { "Drag in view" } else { "Select region" };
            ui.button(ix, y, rbw, 31.0, rlab, rbg, rbd, rfg, 11.0, Action::ToggleRegionSelect);
            ui.button(ix + rbw + 4.0, y, rbw, 31.0, "Clear region", 0x26282d, Some(0x34373e), txt, 11.0, Action::ClearRegion);
            y += 31.0 + 4.0;
            ui.textc(ix, y + 7.0, 11.0, "Region", dim);
            let rtxt = if self.region_lock { format!("{} patches (locked)", self.region_n) } else { "none".to_string() };
            ui.textr(ix + iwr, y + 7.0, 11.0, &rtxt, if self.region_lock { accent } else { txt });
        }

        // ---------------- BOTTOM PANEL ----------------
        {
            let x0 = lw;
            let bw = ui_w - lw - rw;
            let y0 = vy_l + vh_l;
            ui.fill(x0, y0, bw, bot - y0, panel, 1.0);
            ui.fill(x0, y0, bw, 1.0, brd, 1.0);
            let basis = [320.0f32, 280.0, 340.0];
            let sum = 940.0f32;
            let cw: Vec<f32> = if bw >= sum {
                basis.iter().map(|b| b + (bw - sum) / 3.0).collect()
            } else {
                basis.iter().map(|b| b * bw / sum).collect()
            };
            let hy = y0 + 1.0;

            // culling pipeline
            {
                let x = x0;
                let wc = cw[0];
                ui.fill(x + wc - 1.0, hy, 1.0, bot - hy, brd, 1.0);
                ui.header(x, hy, wc - 1.0, "Culling pipeline", None, 14.0);
                let ix = x + 14.0;
                let iwc = wc - 1.0 - 28.0;
                let mut y = hy + 26.0 + 12.0;
                let total = pc.max(1) as f32;
                let rows = [
                    ("Patches total", pc as u64, 0x5b6472u32),
                    ("Frustum", st[STAT_BASE] as u64, 0x5b6472),
                    ("Normal cone", st[STAT_BASE + 1] as u64, 0x5b6472),
                    ("Occlusion · drawn", st[STAT_BASE + 2] as u64, accent),
                ];
                for (l, n, col) in rows.iter() {
                    ui.textc(ix, y + 7.0, 12.0, l, txt);
                    ui.textr(ix + iwc, y + 7.0, 12.0, &commas(*n), txt);
                    ui.fill(ix, y + 14.0 + 5.0, iwc, 4.0, 0x2c2e34, 1.0);
                    ui.fill(ix, y + 14.0 + 5.0, iwc * (*n as f32 / total).clamp(0.0, 1.0), 4.0, *col, 1.0);
                    y += 23.0 + 10.0;
                }
            }

            // patches per level
            {
                let x = x0 + cw[0];
                let wc = cw[1];
                ui.fill(x + wc - 1.0, hy, 1.0, bot - hy, brd, 1.0);
                ui.header(x, hy, wc - 1.0, "Patches per level", Some("log scale"), 14.0);
                let ix = x + 14.0;
                let iwc = wc - 1.0 - 28.0;
                let mut y = hy + 26.0 + 12.0;
                let maxn = lvl_cnt[0..4].iter().copied().max().unwrap_or(1).max(2);
                let mx = (maxn as f32).log10();
                let bar_x = ix + 22.0 + 10.0;
                let bar_w = (iwc - 22.0 - 10.0 - 10.0 - 64.0).max(10.0);
                for l in 0..4usize {
                    let n = lvl_cnt[l];
                    ui.textc(ix, y + 7.0, 12.0, &format!("L{}", l), dim);
                    ui.fill(bar_x, y + 4.0, bar_w, 6.0, 0x2c2e34, 1.0);
                    if n > 0 {
                        let fr = ((n as f32).log10() / mx).clamp(0.02, 1.0);
                        ui.fill(bar_x, y + 4.0, bar_w * fr, 6.0, accent, 1.0);
                    }
                    ui.textr(ix + iwc, y + 7.0, 12.0, &commas(n as u64), txt);
                    y += 14.0 + 12.0;
                }
                let rest: u64 = lvl_cnt[4..NL].iter().map(|&v| v as u64).sum();
                ui.textc(ix, y + 7.0, 11.0, &format!("Levels 4–9: {} patches", commas(rest)), dim);
            }

            // memory & export
            {
                let x = x0 + cw[0] + cw[1];
                let wc = cw[2];
                ui.header(x, hy, wc, "Memory & export", None, 14.0);
                let ix = x + 14.0;
                let iwc = wc - 28.0;
                let mut y = hy + 26.0 + 12.0;
                let rows = [
                    ("GPU memory used", format!("{:.1} MB", mem_mb), accent),
                    ("Explicit mesh would be", format!("{} GB", human_words(explicit_gb)), txt),
                    ("Sculpt tiles", format!("{} / {}", self.next_tile, self.mesh.max_tiles), txt),
                ];
                for (l, v, col) in rows.iter() {
                    ui.textc(ix, y + 7.0, 11.0, l, dim);
                    ui.textr(ix + iwc, y + 7.0, 11.0, v, *col);
                    y += 20.0;
                }
                y += 12.0 - 6.0;
                let exps = [
                    ("Export GLB 1M", Action::Export1M),
                    ("Export GLB 10M", Action::Export10M),
                    ("Export GLB 100M", Action::Export100M),
                    ("Export FBX 1M", Action::ExportFbx1M),
                    ("Export FBX 10M", Action::ExportFbx10M),
                    ("Export FBX 100M", Action::ExportFbx100M),
                ];
                let mut ex = ix;
                let mut ey = y;
                for (lab, a) in exps.iter() {
                    let bwid = ui.tw(lab, 11.0) + 20.0;
                    if ex + bwid > ix + iwc && ex > ix {
                        ex = ix;
                        ey += 32.0;
                    }
                    ui.button(ex, ey, bwid, 28.0, lab, 0x26282d, Some(0x34373e), txt, 11.0, *a);
                    ex += bwid + 4.0;
                }
                y = ey + 28.0 + 12.0;
                let bw2 = (iwc - 4.0) / 2.0;
                ui.button(ix, y, bw2, 31.0, "Save .mpz", accent, None, 0x04101f, 12.0, Action::SaveMpz);
                ui.button(ix + bw2 + 4.0, y, bw2, 31.0, "Load .mpz", 0x26282d, Some(0x34373e), txt, 12.0, Action::LoadMpz);
            }
        }

        // ---------------- MENU BAR ----------------
        {
            ui.fill(0.0, 0.0, ui_w, menu_h, panel, 1.0);
            ui.fill(0.0, menu_h - 1.0, ui_w, 1.0, brd, 1.0);
            ui.fill(12.0, 11.0, 10.0, 10.0, accent, 1.0);
            ui.textc(30.0, 16.0, 12.0, "MEGA-POLY", txt);
            let mut mx = 30.0 + ui.tw("MEGA-POLY", 12.0) + 16.0;
            for name in ["File", "Edit", "Sculpt", "View", "Export", "Help"] {
                ui.textc(mx + 12.0, 16.0, 12.0, name, txt);
                mx += ui.tw(name, 12.0) + 24.0;
            }
            let gpu = self.gpu_name.clone();
            let gw = ui.tw(&gpu, 11.0);
            ui.textr(ui_w - 12.0, 16.0, 11.0, &gpu, dim);
            ui.fill(ui_w - 12.0 - gw - 8.0 - 6.0, 13.0, 6.0, 6.0, accent, 1.0);
        }

        // ---------------- STATUS BAR ----------------
        {
            let y = ui_h - status_h;
            ui.fill(0.0, y, ui_w, status_h, panel, 1.0);
            ui.fill(0.0, y, ui_w, 1.0, brd, 1.0);
            let cy = y + status_h / 2.0 + 0.5;
            let items = [
                ("LMB", "orbit"),
                ("RMB / MMB", "pan"),
                ("Wheel", "zoom"),
                ("S", "sculpt"),
                ("F", "region"),
                ("Ctrl+Z", "undo"),
                ("F10", "save .mpz"),
            ];
            let mut sx = 12.0f32;
            for (kk, d) in items.iter() {
                ui.textc(sx, cy, 11.0, kk, txt);
                sx += ui.tw(kk, 11.0) + 6.0;
                ui.textc(sx, cy, 11.0, d, dim);
                sx += ui.tw(d, 11.0) + 18.0;
            }
            let (lt, lon) = match &self.live {
                Some(l) if l.connected.load(Ordering::Relaxed) => ("Blender link: connected", true),
                Some(_) => ("Blender link: waiting", false),
                None => ("Blender link: off", false),
            };
            ui.textc(sx + 12.0, cy, 11.0, lt, if lon { accent } else { dim });
            ui.textr(ui_w - 12.0, cy, 11.0, "Drop an .obj or .mpz file to import", dim);
        }

        let mut ov = ui.ov;
        self.buttons = ui.buttons;
        ov.v.truncate(OVERLAY_CAP);
        self.queue.write_buffer(&self.overlay_buf, 0, bytemuck::cast_slice(&ov.v));

        // ---- frame ----
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost) | Err(wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(_) => return,
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self.device.create_command_encoder(&Default::default());

        if self.reset_sculpt {
            enc.clear_buffer(&self.mesh.disp, 0, None);
            enc.clear_buffer(&self.mesh.dmax, 0, None);
            self.reset_sculpt = false;
        }

        {
            let tw = (((self.mesh.disp_res + 1) * (self.mesh.disp_res + 1) + 1) / 2 * 4) as u64;
            for (tile, slot) in std::mem::take(&mut self.pending_restore) {
                enc.copy_buffer_to_buffer(&self.undo_buf, slot as u64 * tw, &self.mesh.disp, tile as u64 * tw, tw);
            }
            for (tile, slot) in std::mem::take(&mut self.pending_undo) {
                enc.copy_buffer_to_buffer(&self.mesh.disp, tile as u64 * tw, &self.undo_buf, slot as u64 * tw, tw);
            }
        }
        if brush_count > 0 {
            let bpr = (self.mesh.disp_res + 8) / 8;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("brush"), timestamp_writes: None });
            pass.set_pipeline(&self.cs_brush);
            pass.set_bind_group(0, self.brush_bg.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(brush_count, bpr * bpr, 1);
        }

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cull"), timestamp_writes: None });
            pass.set_bind_group(0, self.cull_bg.as_ref().unwrap(), &[]);
            pass.set_pipeline(&self.cs_reset);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.cs_cull);
            pass.dispatch_workgroups((pc + 63) / 64, 1, 1);
        }

        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(bgc),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let pi = (if self.wire { 2 } else { 0 }) + (if self.hw_cull { 1 } else { 0 });
            let pipe = self.pipes[pi].as_ref().or(self.pipes[if self.hw_cull { 1 } else { 0 }].as_ref()).unwrap();
            pass.set_pipeline(pipe);
            pass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
            pass.set_scissor_rect(vx as u32, vy as u32, vw as u32, vh as u32);
            pass.set_bind_group(0, self.render_bg.as_ref().unwrap(), &[]);
            for l in 0..NL {
                pass.set_bind_group(1, &self.level_bg, &[(l * 256) as u32]);
                if l <= IDX_MAX {
                    pass.set_index_buffer(self.index_bufs[l].slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed_indirect(&self.args_buf, (l * 20) as u64);
                } else {
                    pass.draw_indirect(&self.args_buf, (l * 20) as u64);
                }
            }
        }

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hiz"), timestamp_writes: None });
            for (k, (bg, dw, dh)) in self.hiz_bgs.iter().enumerate() {
                pass.set_pipeline(if k == 0 { &self.cs_hiz_depth } else { &self.cs_hiz_mip });
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups((*dw + 7) / 8, (*dh + 7) / 8, 1);
            }
        }

        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.overlay_pipe);
            pass.set_vertex_buffer(0, self.overlay_buf.slice(..));
            pass.draw(0..ov.v.len() as u32, 0..1);
        }

        let pick_copy = !self.pick_pending;
        if pick_copy {
            let px = (self.mouse.0.max(0.0) as u32).min(self.config.width - 1);
            let py = (self.mouse.1.max(0.0) as u32).min(self.config.height - 1);
            enc.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &self.pick_buf,
                    layout: wgpu::ImageDataLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) },
                },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            self.pick_px = (px as f32, py as f32);
            self.pick_vp = vp;
        }
        let do_copy = !self.rb_pending;
        if do_copy {
            enc.copy_buffer_to_buffer(&self.args_buf, 0, &self.rb_buf, 0, (ARGS_U32 * 4) as u64);
        }
        self.queue.submit(Some(enc.finish()));
        self.window.pre_present_notify();
        frame.present();

        if do_copy {
            let ready = self.rb_ready.clone();
            self.rb_buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                ready.store(r.is_ok(), Ordering::SeqCst);
            });
            self.rb_pending = true;
        }
        if pick_copy {
            let ready = self.pick_ready.clone();
            self.pick_buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                ready.store(r.is_ok(), Ordering::SeqCst);
            });
            self.pick_pending = true;
        }
        self.device.poll(wgpu::Maintain::Poll);
        if self.pick_pending && self.pick_ready.load(Ordering::SeqCst) {
            let dv = {
                let data = self.pick_buf.slice(..).get_mapped_range();
                f32::from_le_bytes([data[0], data[1], data[2], data[3]])
            };
            self.pick_buf.unmap();
            self.pick_pending = false;
            self.pick_ready.store(false, Ordering::SeqCst);
            if dv > 0.0 {
                let nx = (self.pick_px.0 + 0.5 - vx) / vw * 2.0 - 1.0;
                let ny = 1.0 - (self.pick_px.1 + 0.5 - vy) / vh * 2.0;
                let q = self.pick_vp.as_dmat4().inverse() * glam::DVec4::new(nx as f64, ny as f64, dv as f64, 1.0);
                self.pick_hit = Some((q.truncate() / q.w).as_vec3());
            } else {
                self.pick_hit = None;
            }
        }
        if self.rb_pending && self.rb_ready.load(Ordering::SeqCst) {
            {
                let data = self.rb_buf.slice(..).get_mapped_range();
                let v: &[u32] = bytemuck::cast_slice(&data[..]);
                self.stats.copy_from_slice(&v[..ARGS_U32]);
            }
            self.rb_buf.unmap();
            self.rb_pending = false;
            self.rb_ready.store(false, Ordering::SeqCst);
        }

        self.prev_vp = vp;
        self.prev_p = (p00, p11);
        self.prev_near = near;
        self.have_prev = true;
    }
}

// ---------------------------------------------------------------------------------------------
// App / events
// ---------------------------------------------------------------------------------------------

struct App {
    state: Option<State>,
    initial: Option<String>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.state.is_none() {
            let win = Arc::new(
                el.create_window(
                    Window::default_attributes()
                        .with_title("mega-poly  |  GPU-driven subdivision viewport")
                        .with_inner_size(LogicalSize::new(1600.0, 900.0)),
                )
                .unwrap(),
            );
            let mut first = (sphere_mesh(), "SPHERE".to_string());
            if let Some(p) = &self.initial {
                match load_obj(Path::new(p)) {
                    Ok(m) => {
                        let name = Path::new(p)
                            .file_name()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| "MESH".to_string());
                        first = (m, name);
                    }
                    Err(e) => eprintln!("OBJ load failed: {}", e),
                }
            }
            self.state = Some(pollster::block_on(State::new(win, first.0, first.1)));
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = self.state.as_mut() else { return };
        if !matches!(event, WindowEvent::RedrawRequested) {
            s.redraw = 8;
        }
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(sz) => s.resize(sz.width, sz.height),
            WindowEvent::RedrawRequested => s.render(),
            WindowEvent::DroppedFile(path) => s.load_path(&path),
            WindowEvent::ModifiersChanged(m) => {
                s.shift = m.state().shift_key();
                s.ctrl = m.state().control_key();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Space | KeyCode::ArrowUp | KeyCode::Equal => s.apply(Action::SubdivUp),
                        KeyCode::ArrowDown | KeyCode::Minus => s.apply(Action::SubdivDown),
                        KeyCode::KeyL => s.apply(Action::ToggleLod),
                        KeyCode::KeyO => s.apply(Action::ToggleOcclusion),
                        KeyCode::KeyW => s.apply(Action::ToggleWire),
                        KeyCode::KeyH => s.apply(Action::ToggleHeat),
                        KeyCode::KeyS => s.apply(Action::ToggleSculpt),
                        KeyCode::KeyF => s.apply(Action::ToggleRegionSelect),
                        KeyCode::KeyE => s.apply(Action::ClearRegion),
                        KeyCode::KeyG => s.apply(Action::ToggleDeform),
                        KeyCode::KeyD => s.apply(Action::ToggleNoise),
                        KeyCode::KeyV => s.apply(Action::ToggleVsync),
                        KeyCode::KeyC => s.apply(Action::ToggleCull),
                        KeyCode::KeyR => s.cam = Camera::new(),
                        KeyCode::KeyX => s.reset_sculpt = true,
                        KeyCode::KeyZ if s.ctrl => s.undo(),
                        KeyCode::F5 => s.save_sculpt(),
                        KeyCode::F9 => s.load_sculpt(),
                        KeyCode::F10 => s.apply(Action::SaveMpz),
                        KeyCode::F11 => s.apply(Action::LoadMpz),
                        KeyCode::F6 => s.apply(Action::Export1M),
                        KeyCode::F7 => s.apply(Action::Export10M),
                        KeyCode::F8 => s.apply(Action::Export100M),
                        KeyCode::F2 => s.apply(Action::ExportFbx1M),
                        KeyCode::F3 => s.apply(Action::ExportFbx10M),
                        KeyCode::F4 => s.apply(Action::ExportFbx100M),
                        KeyCode::KeyB => s.apply(Action::CycleBrush),
                        KeyCode::KeyT => s.apply(Action::ToggleFollow),
                        KeyCode::KeyA => s.apply(Action::ToggleAuto),
                        KeyCode::Semicolon => s.falloff = (s.falloff - 0.05).max(0.0),
                        KeyCode::Quote => s.falloff = (s.falloff + 0.05).min(1.0),
                        KeyCode::Digit1 => s.brush_scr = (s.brush_scr / 1.15).max(0.002),
                        KeyCode::Digit2 => s.brush_scr = (s.brush_scr * 1.15).min(0.5),
                        KeyCode::Digit3 => s.strength = (s.strength / 1.15).max(0.05),
                        KeyCode::Digit4 => s.strength = (s.strength * 1.15).min(10.0),
                        KeyCode::Digit5 => s.set_mesh(sphere_mesh(), "SPHERE".to_string()),
                        KeyCode::BracketLeft => s.brush_scr = (s.brush_scr / 1.15).max(0.002),
                        KeyCode::BracketRight => s.brush_scr = (s.brush_scr * 1.15).min(0.5),
                        KeyCode::Comma => s.target_px = (s.target_px / 1.25).max(0.5),
                        KeyCode::Period => s.target_px = (s.target_px * 1.25).min(32.0),
                        KeyCode::Escape => el.exit(),
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        if pressed {
                            if let Some(a) = s.hit(s.mouse) {
                                s.apply(a);
                            } else if s.in_vp(s.mouse) {
                                if s.region_mode && !s.sculpt && !s.deform {
                                    s.sel_drag = Some(s.mouse);
                                } else {
                                    s.left = true;
                                }
                            }
                        } else {
                            s.left = false;
                            if let Some(a) = s.sel_drag.take() {
                                let b = s.mouse;
                                s.select_region(a, b);
                            }
                        }
                    }
                    MouseButton::Right => s.right = pressed && s.in_vp(s.mouse),
                    MouseButton::Middle => s.mid = pressed && s.in_vp(s.mouse),
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (nx, ny) = (position.x as f32, position.y as f32);
                let (dx, dy) = (nx - s.mouse.0, ny - s.mouse.1);
                s.mouse = (nx, ny);
                let tool = s.sculpt || s.deform || s.region_mode;
                let pan = s.mid || (!tool && (s.right || (s.left && s.shift)));
                let orbit = (!tool && s.left && !s.shift) || (tool && s.right);
                if pan {
                    let (right, up) = s.cam.basis();
                    let k = (s.cam.dist * 2.0 * (FOV_Y * 0.5).tan() as f64 / s.vrect.3 as f64) as f32;
                    s.cam.target += (-right * dx + up * dy) * k;
                } else if orbit {
                    s.cam.yaw -= dx * 0.005;
                    s.cam.pitch = (s.cam.pitch + dy * 0.005).clamp(-1.55, 1.55);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !s.in_vp(s.mouse) {
                    return;
                }
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                let mut f = 0.88f32.powf(y);
                let eye = s.cam.eye();
                if let Some(hp) = s.pick_hit {
                    let dh = (hp - eye).length().max(1e-30);
                    if f < 1.0 {
                        f = ((MIN_SURF / dh as f64) as f32).max(f).min(1.0);
                    }
                    let ne = eye + (hp - eye) * (1.0 - f);
                    let nd = ((hp - ne).length() as f64).clamp(MIN_CAM_DIST, 12.0);
                    s.cam.target = ne - s.cam.dir() * nd as f32;
                    s.cam.dist = nd;
                } else {
                    s.cam.dist = (s.cam.dist * f as f64).clamp(MIN_SURF, 12.0);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if let Some(s) = self.state.as_mut() {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.poll_live())).is_err() {
                eprintln!("poll_live panicked; dropping the Blender window state");
                s.win = None;
                s.prev_win = None;
                s.redraw = 8;
            }
            if s.sculpt_dirty && !s.left && s.next_tile > 0 && s.last_autosave.elapsed().as_secs() >= 60 {
                s.autosave();
            }
            if s.redraw > 0 || (s.sculpt && s.left) {
                el.set_control_flow(ControlFlow::Poll);
                s.window.request_redraw();
            } else {
                let wake = if s.live.is_some() {
                    ControlFlow::WaitUntil(Instant::now() + std::time::Duration::from_millis(8))
                } else {
                    ControlFlow::WaitUntil(Instant::now() + std::time::Duration::from_millis(500))
                };
                el.set_control_flow(wake);
            }
        }
    }
}

fn main() {
    let el = EventLoop::new().unwrap();
    el.set_control_flow(ControlFlow::Poll);
    let mut app = App { state: None, initial: std::env::args().nth(1) };
    el.run_app(&mut app).unwrap();
}
