// infinimesh v2: GPU-driven procedural subdivision viewport (wgpu + winit)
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
    /// x = patch blend for `eval_pos` (0.75 default, see `blend_for`), yzw reserved (0)
    cfg4: [f32; 4],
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

fn refine_mesh(m: Mesh) -> Mesh {
    refine_mesh_to(m, REFINE_MIN.load(Ordering::Relaxed))
}

/// Catmull-Clark steps until the mesh has at least `min_quads` quads (`refine_mesh` with an explicit target).
/// Uses the deterministic, parallel `refine_once_det`; the old HashMap version survives as `refine_mesh_to_ref` (tests).
fn refine_mesh_to(mut m: Mesh, min_quads: usize) -> Mesh {
    while m.quads.len() < min_quads {
        m = refine_once_det(&m);
    }
    m
}

/// Reference implementation (HashMap edge tables, serial, non-deterministic vertex order). Tests only.
#[cfg(test)]
fn refine_mesh_to_ref(mut m: Mesh, min_quads: usize) -> Mesh {
    while m.quads.len() < min_quads {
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
    // Streamed: a multi-GB OBJ is never held in memory as one String.
    let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut rd = std::io::BufReader::with_capacity(8 << 20, f);
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let (mut pos, mut faces) = (Vec::new(), Vec::new());
    loop {
        buf.clear();
        match std::io::BufRead::read_until(&mut rd, b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => obj_line(&String::from_utf8_lossy(&buf), &mut pos, &mut faces),
            Err(e) => return Err(e.to_string()),
        }
    }
    build_mesh(pos, faces)
}

/// Bench model argument: `builtin:cube|sphere|bumpy` (generated by `bench::bench_builtin_obj`) or an OBJ file path.
fn load_bench_model(spec: &str) -> Result<Mesh, String> {
    match spec.strip_prefix("builtin:") {
        Some(name) => match bench::bench_builtin_obj(name) {
            Some(text) => load_obj_str(&text),
            None => Err(format!("unknown builtin model '{name}'; valid: cube, sphere, bumpy")),
        },
        None => load_obj(Path::new(spec)),
    }
}

fn load_obj_str(text: &str) -> Result<Mesh, String> {
    let mut pos: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for line in text.lines() {
        obj_line(line, &mut pos, &mut faces);
    }
    build_mesh(pos, faces)
}

fn obj_line(line: &str, pos: &mut Vec<Vec3>, faces: &mut Vec<Vec<u32>>) {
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
    lists2: wgpu::Buffer,
    hz_rej: wgpu::Buffer,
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
    caps: wgpu::Buffer,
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


/// Two-phase Hi-Z buffer sizes in bytes: (lists2, hz_rej). Disabled gives 16-byte placeholders that keep the bind group valid
/// (the shader bounds-checks every write); enabled mirrors `lists` (levels x list_cap x 16) and one u32 per patch.
fn phase2_sizes(patch_count: u32, list_cap: u32, enabled: bool) -> (u64, u64) {
    if !enabled {
        return (16, 16);
    }
    ((NL as u64 * list_cap as u64 * 16).max(16), (patch_count as u64 * 4).max(16))
}

fn alloc_phase2(device: &wgpu::Device, patch_count: u32, list_cap: u32, enabled: bool) -> (wgpu::Buffer, wgpu::Buffer) {
    let (lb, rb) = phase2_sizes(patch_count, list_cap, enabled);
    let lists2 = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lists2"),
        size: lb,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let hz_rej = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hz_rej"),
        size: rb,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    (lists2, hz_rej)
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
    let tile_bytes = tile_bytes(d);
    let max_tiles = max_tiles_for(budget, tile_bytes, pc);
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
    let (lists2, hz_rej) = alloc_phase2(device, pc, list_cap, false);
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
    let caps = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("caps"),
        contents: bytemuck::cast_slice(&caps::uncapped(pc)),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    });
    let grid = PatchGrid::build(&pb_cpu);
    let bytes = (vdata.len() * 16) as u64
        + mesh.quads.len() as u64 * 16
        + pc as u64 * 32
        + disp_bytes
        + pc as u64 * 4
        + lists_bytes
        + pc as u64 * 8;
    Ok(MeshGpu {
        verts,
        quads,
        pbs,
        disp,
        dmax,
        lists,
        lists2,
        hz_rej,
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
        caps,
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
    ToggleCullQueue,
    TogglePhase2,
    ToggleWire,
    ToggleHeat,
    ToggleSculpt,
    ToggleNoise,
    ToggleVsync,
    ToggleCtrlV2,
    ToggleSageCaps,
    ToggleBlend025,
    CycleSageMode,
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
}

struct Button {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    action: Action,
}

/// Quad-budget feedback: coarsen fast when far over budget, slowly when slightly over, refine slowly when well under.
fn next_lod_scale(scale: f32, drawn_quads: f64) -> f32 {
    let f = if drawn_quads > QUAD_BUDGET * 2.0 {
        1.3
    } else if drawn_quads > QUAD_BUDGET {
        1.06
    } else if drawn_quads < QUAD_BUDGET * 0.6 {
        0.92
    } else {
        1.0
    };
    (scale * f).clamp(1.0, 4096.0)
}

/// Screen-space geometric error (px) of a tile drawn at `level` (2^level segments per edge of `edge_px` px) against the
/// finest level `lmax`, which is the reference surface. Chord sagitta model: segment = edge_px / 2^level, error = curv * segment^2 / 8
/// with `curv` the curvature in 1/px (0 = flat). Quadratic, so it drops by 4 per level step; exactly 0 at `level >= lmax`.
/// Pure model for the joint error/stability/cost budget; not wired.
#[allow(dead_code)]
fn tile_error_px(edge_px: f32, level: u32, lmax: u32, curv: f32) -> f32 {
    if level >= lmax || !(edge_px > 0.0) || !(curv > 0.0) {
        return 0.0;
    }
    let seg = edge_px / (2.0f32).powi(level.min(30) as i32);
    curv * seg * seg * 0.125
}

/// Per-edge level with hysteresis. `want` = log2(max(edge_px / target_px, 1)) as in `lv_of` (before the ceil), `prev` = level used
/// for this edge last frame, `band` in levels (>= 0). Plain `lv_of` gives ceil(want); `prev` is kept while it is still within `band`
/// of that choice: prev - 1 - band < want <= prev + band. band 0 equals `lv_of`. Pure in (prev, want, band, cap): two patches sharing
/// an edge get the same level only if they also share `prev`, so a real wiring must store `prev` per edge, never per tile (invariant 3).
/// Not wired.
#[allow(dead_code)]
fn level_with_hysteresis(prev: u32, want: f32, band: f32, cap: u32) -> u32 {
    let w = if want.is_nan() { 0.0 } else { want.max(0.0) };
    let band = if band.is_nan() { 0.0 } else { band.max(0.0) };
    let plain = (w.ceil() as u32).min(cap);
    let p = prev.min(cap);
    let pf = p as f32;
    if w > pf - 1.0 - band && w <= pf + band {
        p
    } else {
        plain
    }
}

/// Popping score between two frames: sum over tiles of `areas_px[i] * |cur[i] - prev[i]|` (screen area in px^2 times the level
/// change), so one level step over a tile scores exactly its area. The three slices are the same tiles in the same order;
/// extra entries in the longer slices are ignored, non-finite or negative areas count as 0. 0 means no visible level change.
/// Pure metric for the HUD and tests; not wired.
#[allow(dead_code)]
fn pop_score(prev_levels: &[u32], cur_levels: &[u32], areas_px: &[f32]) -> f32 {
    let n = prev_levels.len().min(cur_levels.len()).min(areas_px.len());
    let mut sum = 0.0f64;
    for i in 0..n {
        let a = areas_px[i];
        if a.is_finite() && a > 0.0 {
            let d = (cur_levels[i] as i64 - prev_levels[i] as i64).unsigned_abs();
            sum += a as f64 * d as f64;
        }
    }
    sum as f32
}

/// Relative cost model (arbitrary units, only ratios matter) for hardware raster vs a compute visibility-buffer rasteriser.
/// Hardware: per quad `hw_setup` + `hw_px` * shaded pixels, where tiny triangles shade whole 2x2 helper blocks, modelled as
/// a + 2*sqrt(a) + 1 for an area of `a` px^2. Compute: per quad `cs_setup` + `cs_px` * a, plus `cs_fixed` per frame (clear, resolve).
/// Constants are a first estimate to be calibrated with HUD timings (docs/DECISIONS.md); not wired.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct RasterCostModel {
    hw_setup: f64,
    hw_px: f64,
    cs_setup: f64,
    cs_px: f64,
    cs_fixed: f64,
}

#[allow(dead_code)]
impl RasterCostModel {
    const DEFAULT: RasterCostModel = RasterCostModel { hw_setup: 1.0, hw_px: 0.5, cs_setup: 1.2, cs_px: 1.0, cs_fixed: 2.0e4 };

    /// (hardware cost, compute cost) of `quads` quads of average area `avg_quad_px` (px^2). Bad inputs cost 0.
    fn costs(&self, avg_quad_px: f32, quads: f64) -> (f64, f64) {
        if !(avg_quad_px > 0.0) || !avg_quad_px.is_finite() || !(quads > 0.0) || !quads.is_finite() {
            return (0.0, 0.0);
        }
        let a = avg_quad_px as f64;
        let hw = quads * (self.hw_setup + self.hw_px * (a + 2.0 * a.sqrt() + 1.0));
        let cs = quads * (self.cs_setup + self.cs_px * a) + self.cs_fixed;
        (hw, cs)
    }
}

/// True when the compute rasteriser is estimated cheaper than hardware raster for this frame's quads.
#[allow(dead_code)]
fn micro_raster_wins(avg_quad_px: f32, quads: f64, m: &RasterCostModel) -> bool {
    let (hw, cs) = m.costs(avg_quad_px, quads);
    cs < hw
}

/// GPU cull+draw time (ms) the v2 controller steers to when timestamps are available (half of a 60 Hz frame).
const GPU_MS_BUDGET: f32 = 8.0;

/// HUD text for the GPU stage times: `gpu cull 0.12 draw 1.50 ms`, or `gpu n/a` without a measurement (non-finite counts as none).
fn gpu_hud_line(t: Option<(f64, f64)>) -> String {
    match t {
        Some((c, d)) if c.is_finite() && d.is_finite() => format!("gpu cull {:.2} draw {:.2} ms", c, d),
        _ => "gpu n/a".to_string(),
    }
}

#[cfg(test)]
mod gpu_hud_line_tests {
    use super::*;

    #[test]
    fn gpu_hud_line_cases() {
        assert_eq!(gpu_hud_line(None), "gpu n/a");
        assert_eq!(gpu_hud_line(Some((0.123, 1.5))), "gpu cull 0.12 draw 1.50 ms");
        assert_eq!(gpu_hud_line(Some((f64::NAN, 1.0))), "gpu n/a");
    }
}

/// Parameters of `next_lod_scale_v2`. `gpu_ms_budget` 0 turns the GPU-time term off.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct BudgetParams {
    quad_budget: f64,
    gpu_ms_budget: f32,
    /// Largest scale factor per frame when coarsening (> 1) and smallest when refining (< 1): the frame-to-frame rate limit.
    max_coarsen: f32,
    max_refine: f32,
    /// Load ratios in [1 - deadband, 1] leave the scale unchanged.
    deadband: f32,
}

#[allow(dead_code)]
impl BudgetParams {
    const DEFAULT: BudgetParams = BudgetParams { quad_budget: QUAD_BUDGET, gpu_ms_budget: 0.0, max_coarsen: 1.5, max_refine: 0.92, deadband: 0.2 };
}

/// Budget controller v2. Drawn quads fall as 1/scale^2, so the exact correction for a load ratio r = max(quads / budget,
/// gpu_ms / gpu_budget) is sqrt(r / centre), centre = the middle of the deadband. The factor is rate limited per frame
/// (temporal stability) and the result clamped like `next_lod_scale`. Non-finite inputs keep the scale. Wired behind the "Budget controller v2" toggle (key K, default off); gpu_ms is not fed yet (0).
#[allow(dead_code)]
fn next_lod_scale_v2(scale: f32, drawn_quads: f64, gpu_ms: f32, p: &BudgetParams) -> f32 {
    if !scale.is_finite() || !drawn_quads.is_finite() || !(p.quad_budget > 0.0) {
        return scale;
    }
    let mut r = (drawn_quads / p.quad_budget).max(0.0);
    if p.gpu_ms_budget > 0.0 && gpu_ms.is_finite() && gpu_ms > 0.0 {
        r = r.max((gpu_ms / p.gpu_ms_budget) as f64);
    }
    let dead = p.deadband.clamp(0.0, 0.9) as f64;
    if r <= 1.0 && r >= 1.0 - dead {
        return scale.clamp(1.0, 4096.0);
    }
    let centre = 1.0 - dead * 0.5;
    let f = (r.max(1e-6) / centre).sqrt() as f32;
    (scale * f.clamp(p.max_refine, p.max_coarsen)).clamp(1.0, 4096.0)
}

/// Bilinear weights of a quad corner order (0,0) (1,0) (1,1) (0,1), as in `eval_pos` of src/common.wgsl.
#[allow(dead_code)]
fn quad_weights(uv: (f32, f32)) -> [f32; 4] {
    let (u, v) = uv;
    [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v]
}

/// CPU mirror of `eval_pos` in src/common.wgsl: bilinear point blended 0.75 towards the average of its projections onto the
/// four corner tangent planes. Keep identical to the WGSL (reference for tests and the limit-surface error metric).
#[allow(dead_code)]
fn eval_pos_cpu(p: &[Vec3; 4], n: &[Vec3; 4], uv: (f32, f32)) -> Vec3 {
    eval_pos_blend_cpu(p, n, uv, 0.75)
}

/// `eval_pos_cpu` with an explicit blend factor (0 = bilinear, 1 = full tangent-plane projection average).
#[allow(dead_code)]
fn eval_pos_blend_cpu(p: &[Vec3; 4], n: &[Vec3; 4], uv: (f32, f32), blend: f32) -> Vec3 {
    let w = quad_weights(uv);
    let b = p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] * w[3];
    let mut ph = Vec3::ZERO;
    for i in 0..4 {
        ph += (b - (b - p[i]).dot(n[i]) * n[i]) * w[i];
    }
    b.lerp(ph, blend)
}

/// Patch blend selected by the default-off SAGE toggle: 0.75 (the shader's value) when off, 0.25 when on
/// (DECISIONS #216: 11-19% lower position error against the Catmull-Clark limit surface).
#[allow(dead_code)]
fn blend_for(low: bool) -> f32 {
    if low { 0.25 } else { 0.75 }
}

/// Passes whose CPU encode time is tracked (see `PassTimes`).
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Debug)]
enum PassId {
    Hiz = 0,
    Cull = 1,
    Render = 2,
    Brush = 3,
}

/// Per-pass CPU time spent encoding commands, in microseconds: last value and an EMA (factor 0.1; the first sample seeds it).
/// Encode time only, not submit or GPU time. Non-finite or negative samples are ignored.
#[allow(dead_code)]
#[derive(Clone, Copy, Default, Debug)]
struct PassTimes {
    ema_us: [f64; 4],
    last_us: [f64; 4],
    seen: [bool; 4],
}

#[allow(dead_code)]
impl PassTimes {
    fn record(&mut self, id: PassId, us: f64) {
        if !us.is_finite() || us < 0.0 {
            return;
        }
        let i = id as usize;
        self.ema_us[i] = if self.seen[i] { self.ema_us[i] * 0.9 + us * 0.1 } else { us };
        self.seen[i] = true;
        self.last_us[i] = us;
    }

    /// Sum of the four EMAs.
    fn total_us(&self) -> f64 {
        self.ema_us.iter().sum()
    }
}

/// Runs `f` and records its wall time under `id`.
#[allow(dead_code)]
fn timed<T>(t: &mut PassTimes, id: PassId, f: impl FnOnce() -> T) -> T {
    let t0 = std::time::Instant::now();
    let r = f();
    t.record(id, t0.elapsed().as_secs_f64() * 1e6);
    r
}

mod bench;
mod caps;
mod gpu_timer;
mod sage_caps;

#[cfg(test)]
mod pass_times_tests {
    use super::*;

    #[test]
    fn pass_times_ema_converges_and_ignores_bad_samples() {
        let mut t = PassTimes::default();
        t.record(PassId::Cull, 100.0);
        assert_eq!(t.ema_us[1], 100.0);
        for _ in 0..200 {
            t.record(PassId::Cull, 50.0);
        }
        assert!((t.ema_us[1] - 50.0).abs() < 1e-3, "{}", t.ema_us[1]);
        let before = t;
        t.record(PassId::Cull, f64::NAN);
        t.record(PassId::Cull, -1.0);
        t.record(PassId::Cull, f64::INFINITY);
        assert_eq!((t.ema_us, t.last_us), (before.ema_us, before.last_us));
        t.record(PassId::Hiz, 10.0);
        assert!((t.total_us() - (t.ema_us[1] + 10.0)).abs() < 1e-9);
    }

    #[test]
    fn timed_returns_value_and_records() {
        let mut t = PassTimes::default();
        let v = timed(&mut t, PassId::Render, || (0..1000u64).sum::<u64>());
        assert_eq!(v, 499_500);
        assert!(t.seen[2] && t.last_us[2] >= 0.0 && !t.seen[0]);
    }
}

/// HUD text for the per-pass CPU encode EMAs, e.g. `enc us hiz 12 cull 85 draw 310 brush 0` (rounded microseconds; non-finite or negative shown as 0).
fn encode_hud_line(t: &PassTimes) -> String {
    let r = |id: PassId| {
        let v = t.ema_us[id as usize];
        if v.is_finite() && v > 0.0 { v.round() as u64 } else { 0 }
    };
    format!("enc us hiz {} cull {} draw {} brush {}", r(PassId::Hiz), r(PassId::Cull), r(PassId::Render), r(PassId::Brush))
}

#[cfg(test)]
mod encode_hud_line_tests {
    use super::*;

    #[test]
    fn encode_hud_line_exact_and_sanitised() {
        let mut t = PassTimes::default();
        assert_eq!(encode_hud_line(&t), "enc us hiz 0 cull 0 draw 0 brush 0");
        t.record(PassId::Hiz, 12.4);
        t.record(PassId::Cull, 84.6);
        t.record(PassId::Render, 310.0);
        assert_eq!(encode_hud_line(&t), "enc us hiz 12 cull 85 draw 310 brush 0");
        t.ema_us[3] = f64::NAN;
        t.ema_us[0] = f64::INFINITY;
        assert_eq!(encode_hud_line(&t), "enc us hiz 0 cull 85 draw 310 brush 0");
    }
}

/// `Uniforms::cfg4` for the blend toggle: x = `blend_for(low)`, the rest reserved (0).
#[allow(dead_code)]
fn cfg4_for(low: bool) -> [f32; 4] {
    [blend_for(low), 0.0, 0.0, 0.0]
}

/// CPU mirror of `eval_nrm` in src/common.wgsl: normalised bilinear blend of the corner normals.
#[allow(dead_code)]
fn eval_nrm_cpu(n: &[Vec3; 4], uv: (f32, f32)) -> Vec3 {
    let w = quad_weights(uv);
    (n[0] * w[0] + n[1] * w[1] + n[2] * w[2] + n[3] * w[3]).normalize()
}

/// Catmull-Clark limit point and normal of a vertex `v` with valence n = `edges.len()` (>= 3). `edges[i]` are the other ends of
/// the n edges in order around the vertex, `faces[i]` is the corner opposite `v` of the quad between edge i and edge i+1
/// (`faces.len() == n`). Position: standard limit stencil (n^2 v + 4 sum(E) + sum(F)) / (n (n + 5)). Normal: cross product of the
/// cos/sin weighted tangent sums (edges weight 4, faces 1 / cos(pi/n) at the half angle), exact for n = 4 and an approximation
/// for other valences. Returns None for bad input or a degenerate (zero) tangent. Own implementation, not wired.
#[allow(dead_code)]
fn cc_limit_vertex(v: Vec3, edges: &[Vec3], faces: &[Vec3]) -> Option<(Vec3, Vec3)> {
    let n = edges.len();
    if n < 3 || faces.len() != n {
        return None;
    }
    let nf = n as f32;
    let (mut se, mut sf) = (Vec3::ZERO, Vec3::ZERO);
    for i in 0..n {
        se += edges[i];
        sf += faces[i];
    }
    let pos = (v * (nf * nf) + se * 4.0 + sf) / (nf * (nf + 5.0));
    let k = 1.0 / (std::f32::consts::PI / nf).cos();
    let (mut t1, mut t2) = (Vec3::ZERO, Vec3::ZERO);
    for i in 0..n {
        let a = std::f32::consts::TAU * i as f32 / nf;
        let h = std::f32::consts::TAU * (i as f32 + 0.5) / nf;
        t1 += edges[i] * (4.0 * a.cos()) + faces[i] * (k * h.cos());
        t2 += edges[i] * (4.0 * a.sin()) + faces[i] * (k * h.sin());
    }
    let nrm = t1.cross(t2);
    if !(nrm.length() > 1e-12) || !nrm.is_finite() || !pos.is_finite() {
        return None;
    }
    Some((pos, nrm.normalize()))
}

/// Catmull-Clark limit positions of all vertices of a closed, consistently wound quad mesh (`cc_limit_vertex`). Vertices whose
/// one-ring cannot be walked (boundary, non-manifold, valence < 3) keep their own position. Own implementation, not wired.
#[allow(dead_code)]
fn limit_positions(m: &Mesh) -> Vec<Vec3> {
    // per vertex: neighbour a -> (neighbour b, opposite corner) of the quad where b follows a around the vertex
    let mut ring: Vec<HashMap<u32, (u32, u32)>> = vec![HashMap::new(); m.pos.len()];
    for q in &m.quads {
        for k in 0..4 {
            ring[q[k] as usize].insert(q[(k + 1) % 4], (q[(k + 3) % 4], q[(k + 2) % 4]));
        }
    }
    (0..m.pos.len())
        .map(|v| {
            let r = &ring[v];
            let fallback = m.pos[v];
            let Some(&start) = r.keys().min() else { return fallback };
            let (mut edges, mut faces) = (Vec::new(), Vec::new());
            let mut a = start;
            for _ in 0..=r.len() {
                let Some(&(b, opp)) = r.get(&a) else { return fallback };
                edges.push(m.pos[a as usize]);
                faces.push(m.pos[opp as usize]);
                a = b;
                if a == start {
                    break;
                }
            }
            if a != start || edges.len() != r.len() {
                return fallback;
            }
            cc_limit_vertex(fallback, &edges, &faces).map_or(fallback, |x| x.0)
        })
        .collect()
}

/// Merges vertices closer than about `tol` (positions snapped to a `tol` grid; quad vertex ids are remapped, quad order and count
/// stay). Meshes with duplicated seam vertices have open one-rings, which `limit_positions` cannot walk. Normals of merged
/// vertices keep the first one. Pure, not wired.
#[allow(dead_code)]
fn weld_by_position(m: &Mesh, tol: f32) -> Mesh {
    let t = tol.max(1e-9);
    let mut ids: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let (mut pos, mut nrm) = (Vec::new(), Vec::new());
    let map: Vec<u32> = m
        .pos
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let key = ((p.x / t).round() as i64, (p.y / t).round() as i64, (p.z / t).round() as i64);
            *ids.entry(key).or_insert_with(|| {
                pos.push(*p);
                nrm.push(m.nrm.get(i).copied().unwrap_or(Vec3::Y));
                (pos.len() - 1) as u32
            })
        })
        .collect();
    Mesh { pos, nrm, quads: m.quads.iter().map(|q| q.map(|v| map[v as usize])).collect() }
}

/// SAGE reference surface: the Catmull-Clark limit surface of quad `quad` of `m`, sampled through `depth` extra subdivision
/// steps (clamped 0..=4): the quad's 4^depth descendants are laid on a uv lattice (corner 0 = (0,0), 1 = (1,0), 2 = (1,1),
/// 3 = (0,1), as `quad_weights`) and the result is bilinear inside each descendant between the limit positions of its corners.
/// Welds vertices closer than 1e-4 first (seam duplicates would leave open rings). Subdivides the whole mesh, so it is a
/// measurement tool, not a runtime function (repeatable to float noise: `refine_mesh` sums in HashMap order). A bad quad index
/// gives the origin.
#[allow(dead_code)]
fn limit_patch_reference(m: &Mesh, quad: usize, depth: u32) -> impl Fn((f32, f32)) -> Vec3 {
    let depth = depth.min(4);
    let mut cells: Vec<([(f32, f32); 4], [Vec3; 4])> = Vec::new();
    if quad < m.quads.len() {
        // each step multiplies the quad count by exactly 4, so this runs `depth` steps
        let work = refine_mesh_to(weld_by_position(m, 1e-4), m.quads.len() << (2 * depth));
        let lim = limit_positions(&work);
        let mut uvs = vec![[(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]];
        for _ in 0..depth {
            let mid = |a: (f32, f32), b: (f32, f32)| ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
            uvs = uvs
                .iter()
                .flat_map(|c| {
                    let f = ((c[0].0 + c[1].0 + c[2].0 + c[3].0) * 0.25, (c[0].1 + c[1].1 + c[2].1 + c[3].1) * 0.25);
                    let (e01, e12, e23, e30) = (mid(c[0], c[1]), mid(c[1], c[2]), mid(c[2], c[3]), mid(c[3], c[0]));
                    [[c[0], e01, f, e30], [c[1], e12, f, e01], [c[2], e23, f, e12], [c[3], e30, f, e23]]
                })
                .collect();
        }
        let n = 1usize << (2 * depth);
        for (i, c) in uvs.into_iter().enumerate() {
            let wq = work.quads[quad * n + i];
            cells.push((c, wq.map(|v| lim[v as usize])));
        }
    }
    move |(u, v): (f32, f32)| {
        let (u, v) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
        let mut best: Option<(f32, usize)> = None;
        for (i, (c, _)) in cells.iter().enumerate() {
            let (u0, u1) = (c.iter().map(|x| x.0).fold(f32::MAX, f32::min), c.iter().map(|x| x.0).fold(f32::MIN, f32::max));
            let (v0, v1) = (c.iter().map(|x| x.1).fold(f32::MAX, f32::min), c.iter().map(|x| x.1).fold(f32::MIN, f32::max));
            let miss = (u0 - u).max(u - u1).max(v0 - v).max(v - v1).max(0.0);
            if best.map_or(true, |b| miss < b.0) {
                best = Some((miss, i));
            }
        }
        let Some((_, i)) = best else { return Vec3::ZERO };
        let (c, p) = &cells[i];
        let (u0, u1) = (c.iter().map(|x| x.0).fold(f32::MAX, f32::min), c.iter().map(|x| x.0).fold(f32::MIN, f32::max));
        let (v0, v1) = (c.iter().map(|x| x.1).fold(f32::MAX, f32::min), c.iter().map(|x| x.1).fold(f32::MIN, f32::max));
        let (fu, fv) = (((u - u0) / (u1 - u0).max(1e-12)).clamp(0.0, 1.0), ((v - v0) / (v1 - v0).max(1e-12)).clamp(0.0, 1.0));
        // corner at (min u, min v) etc.
        let at = |tu: f32, tv: f32| {
            let k = (0..4).min_by(|&a, &b| ((c[a].0 - tu).abs() + (c[a].1 - tv).abs()).total_cmp(&((c[b].0 - tu).abs() + (c[b].1 - tv).abs()))).unwrap_or(0);
            p[k]
        };
        let top = at(u0, v0).lerp(at(u1, v0), fu);
        let bot = at(u0, v1).lerp(at(u1, v1), fu);
        top.lerp(bot, fv)
    }
}

/// CPU mirror of `patch_s` in src/common.wgsl: largest absolute component of the two diagonals.
#[allow(dead_code)]
fn patch_s_cpu(p: &[Vec3; 4]) -> f32 {
    let d0 = (p[2] - p[0]).abs();
    let d1 = (p[3] - p[1]).abs();
    d0.max_element().max(d1.max_element()) + 1e-30
}

/// Geometric error of `eval_pos_blend_cpu` against a reference surface (the limit surface or a known shape) sampled on an
/// (grid+1)^2 uv lattice: returns (max, rms) distance divided by `patch_s_cpu` so patches of any size compare. Non-finite samples
/// are skipped; no usable sample gives (0, 0). Pure metric for choosing blend factors, not wired.
#[allow(dead_code)]
fn patch_geom_error(p: &[Vec3; 4], n: &[Vec3; 4], blend: f32, grid: usize, reference: &dyn Fn((f32, f32)) -> Vec3) -> (f32, f32) {
    let g = grid.max(1);
    let (mut mx, mut sum, mut cnt) = (0.0f64, 0.0f64, 0usize);
    for j in 0..=g {
        for i in 0..=g {
            let uv = (i as f32 / g as f32, j as f32 / g as f32);
            let d = (eval_pos_blend_cpu(p, n, uv, blend) - reference(uv)).length() as f64;
            if d.is_finite() {
                mx = mx.max(d);
                sum += d * d;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        return (0.0, 0.0);
    }
    let sc = patch_s_cpu(p) as f64;
    (
        if sc.is_finite() { (mx / sc) as f32 } else { 0.0 },
        if sc.is_finite() { ((sum / cnt as f64).sqrt() / sc) as f32 } else { 0.0 },
    )
}

/// Blend factor candidates for `best_blend`; 0.75 (the shader's current value) is the tie winner.
#[allow(dead_code)]
const BLEND_CANDIDATES: [f32; 5] = [0.75, 0.0, 0.25, 0.5, 1.0];

/// Blend factor in `BLEND_CANDIDATES` with the smallest max error from `patch_geom_error`; a candidate must be better by more
/// than 1e-6 to displace an earlier one, so ties keep 0.75. Pure helper for the limit-surface work, not wired.
#[allow(dead_code)]
fn best_blend(p: &[Vec3; 4], n: &[Vec3; 4], grid: usize, reference: &dyn Fn((f32, f32)) -> Vec3) -> f32 {
    let mut best = BLEND_CANDIDATES[0];
    let mut best_e = patch_geom_error(p, n, best, grid, reference).0;
    for &b in &BLEND_CANDIDATES[1..] {
        let e = patch_geom_error(p, n, b, grid, reference).0;
        if e < best_e - 1e-6 {
            best = b;
            best_e = e;
        }
    }
    best
}

/// Weights and budgets of `joint_score`. `err_budget_px` is the visual-quality budget (largest tolerated geometric error in
/// px); `gpu_ms_budget` 0 turns the GPU-time term and its feasibility test off.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct JointWeights {
    err_budget_px: f32,
    gpu_ms_budget: f32,
    w_err: f32,
    w_pop: f32,
    w_gpu: f32,
}

#[allow(dead_code)]
impl JointWeights {
    const DEFAULT: JointWeights = JointWeights { err_budget_px: 0.5, gpu_ms_budget: 0.0, w_err: 1.0, w_pop: 0.01, w_gpu: 1.0 };
}

/// One scalar for a frame (lower is better) and whether it is feasible: score = w_err * err / budget + w_pop * pop +
/// w_gpu * gpu_ms / gpu budget. Feasible means err <= err_budget_px and, when a GPU budget is set, gpu_ms <= budget.
/// Negative inputs count as 0; any non-finite input gives (INFINITY, false). Pure, not wired.
#[allow(dead_code)]
fn joint_score(geom_err_px: f32, pop_score: f32, gpu_ms: f32, w: &JointWeights) -> (f32, bool) {
    if !(geom_err_px.is_finite() && pop_score.is_finite() && gpu_ms.is_finite() && w.err_budget_px > 0.0) {
        return (f32::INFINITY, false);
    }
    let (e, p, g) = (geom_err_px.max(0.0), pop_score.max(0.0), gpu_ms.max(0.0));
    let mut score = w.w_err * e / w.err_budget_px + w.w_pop * p;
    let mut ok = e <= w.err_budget_px;
    if w.gpu_ms_budget > 0.0 {
        score += w.w_gpu * g / w.gpu_ms_budget;
        ok &= g <= w.gpu_ms_budget;
    }
    (score, ok)
}

/// Catmull-Rom segment between p1 and p2, mirror of `cr4` in src/shader.wgsl.
#[allow(dead_code)]
fn cr4_cpu(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
}

/// CPU mirror of `disp_tile` (with `dtex`/`crow`) in src/shader.wgsl: bicubic Catmull-Rom sample of a (d+1)^2 texel tile
/// (row major, `texels[y * (d + 1) + x]`) at `uv`, taps clamped to the tile, times the patch scale `sc`. Pure model for the
/// seam tests, not wired. Needs d >= 1 and texels.len() == (d+1)^2, otherwise returns 0.
#[allow(dead_code)]
fn disp_sample_cpu(texels: &[f32], d: u32, sc: f32, uv: (f32, f32)) -> f32 {
    let s = d as usize + 1;
    if d < 1 || texels.len() != s * s {
        return 0.0;
    }
    let tex = |x: i32, y: i32| texels[y.clamp(0, d as i32) as usize * s + x.clamp(0, d as i32) as usize];
    let (fx, fy) = (uv.0 * d as f32, uv.1 * d as f32);
    let x0 = (fx as u32).min(d - 1) as i32;
    let y0 = (fy as u32).min(d - 1) as i32;
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let row = |y: i32| cr4_cpu(tex(x0 - 1, y), tex(x0, y), tex(x0 + 1, y), tex(x0 + 2, y), tx);
    cr4_cpu(row(y0 - 1), row(y0), row(y0 + 1), row(y0 + 2), ty) * sc
}

/// Texel (x, y) of the i-th texel (0..=d) along tile edge `edge` of a (d+1)^2 tile. Edge order follows the `eval_pos` corners:
/// 0 = v=0 (x = i, y = 0), 1 = u=1 (x = d, y = i), 2 = v=1 (x = i, y = d), 3 = u=0 (x = 0, y = i). None for edge > 3 or i > d.
#[allow(dead_code)]
fn edge_texel(d: u32, edge: u32, i: u32) -> Option<(u32, u32)> {
    if i > d {
        return None;
    }
    match edge {
        0 => Some((i, 0)),
        1 => Some((d, i)),
        2 => Some((i, d)),
        3 => Some((0, i)),
        _ => None,
    }
}

/// Index along the neighbour's edge for index `i` along ours: the same index when both patches run the shared edge in the same
/// direction, `d - i` when reversed. An involution. Out of range i returns None.
#[allow(dead_code)]
fn neighbour_index(i: u32, d: u32, reversed: bool) -> Option<u32> {
    if i > d {
        return None;
    }
    Some(if reversed { d - i } else { i })
}

/// Largest world-space difference |a * scale_a - b * scale_b| between the texels of tile A's edge `edge_a` and tile B's edge
/// `edge_b` (both (d+1)^2 tiles). `reversed` = the shared edge runs in opposite directions in the two patches. 0 means the two
/// patches displace the shared edge identically (what `disp_tile` needs for a crack-free sculpt). None for bad sizes or edges
/// or non-finite values. Pure metric, not wired.
#[allow(dead_code)]
fn border_mismatch(a: &[f32], scale_a: f32, edge_a: u32, b: &[f32], scale_b: f32, edge_b: u32, d: u32, reversed: bool) -> Option<f32> {
    let s = d as usize + 1;
    if d < 1 || a.len() != s * s || b.len() != s * s {
        return None;
    }
    let mut worst = 0.0f32;
    for i in 0..=d {
        let (xa, ya) = edge_texel(d, edge_a, i)?;
        let (xb, yb) = edge_texel(d, edge_b, neighbour_index(i, d, reversed)?)?;
        let diff = (a[ya as usize * s + xa as usize] * scale_a - b[yb as usize * s + xb as usize] * scale_b).abs();
        if !diff.is_finite() {
            return None;
        }
        worst = worst.max(diff);
    }
    Some(worst)
}

/// Makes two tiles agree on a shared edge: each pair of border texels is replaced by the world-space mean
/// (a * scale_a + b * scale_b) / 2, stored back as mean / own scale. Interior texels and other edges are not touched.
/// Returns the largest |texel| of each whole tile afterwards: it can grow when the scales differ, so the caller must raise
/// `dmax` to these values. None (nothing written) for bad sizes, edges, non-positive or non-finite scales or non-finite texels.
#[allow(dead_code)]
fn reconcile_border(a: &mut [f32], scale_a: f32, edge_a: u32, b: &mut [f32], scale_b: f32, edge_b: u32, d: u32, reversed: bool) -> Option<(f32, f32)> {
    let s = d as usize + 1;
    if d < 1 || a.len() != s * s || b.len() != s * s || !(scale_a > 0.0 && scale_a.is_finite() && scale_b > 0.0 && scale_b.is_finite()) {
        return None;
    }
    if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let mut pairs = Vec::with_capacity(s);
    for i in 0..=d {
        let (xa, ya) = edge_texel(d, edge_a, i)?;
        let (xb, yb) = edge_texel(d, edge_b, neighbour_index(i, d, reversed)?)?;
        pairs.push((ya as usize * s + xa as usize, yb as usize * s + xb as usize));
    }
    for (ia, ib) in pairs {
        let mean = (a[ia] * scale_a + b[ib] * scale_b) * 0.5;
        a[ia] = mean / scale_a;
        b[ib] = mean / scale_b;
    }
    let mx = |t: &[f32]| t.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    Some((mx(a), mx(b)))
}

/// CPU mirror of the normal-mode texel write in src/brush.wgsl: `clamp(cur + strength * f / sc, -lim, lim)` with
/// `lim = min(world_limit / sc, 60000)`. `f` is the brush falloff at the texel's world position, which on a shared edge is the
/// same in both patches (eval_pos/eval_nrm on an edge only use that edge). Pure model for the seam tests, not wired.
#[allow(dead_code)]
fn brush_write_cpu(cur: f32, strength: f32, f: f32, sc: f32, world_limit: f32) -> f32 {
    let lim = (world_limit / sc).min(60000.0);
    (cur + strength * f / sc).clamp(-lim, lim)
}

/// SAGE: what a patch knows about itself. `geom_err` = approximation error in px-normalised units (see `patch_geom_error`),
/// `disp_max` = largest stored displacement (like `dmax`), `curvature` = bending measure, `uncertainty` 0..255 (how much the
/// numbers above may be stale or estimated), `tile_state` 0 none / 1 resident / 2 dirty / 3 stale, `age_frames` frames since the
/// record was refreshed (saturating). Phase 1 CPU model, not wired.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct PatchSelfInfo {
    geom_err: f32,
    disp_max: f32,
    curvature: f32,
    uncertainty: u8,
    tile_state: u8,
    age_frames: u16,
}

/// Fixed 16-byte layout: w0 = geom_err f16 | disp_max f16 << 16; w1 = curvature f16 | uncertainty << 16 | tile_state << 24;
/// w2 = age_frames; w3 = 0 (reserved). Floats are clamped to 0..=65504 and NaN becomes 0; tile_state is masked to 2 bits.
#[allow(dead_code)]
fn pack_self_info(i: &PatchSelfInfo) -> [u32; 4] {
    let h = |v: f32| -> u32 { f32_to_f16(if v.is_finite() { v.clamp(0.0, 65504.0) } else if v == f32::INFINITY { 65504.0 } else { 0.0 }) as u32 };
    [
        h(i.geom_err) | (h(i.disp_max) << 16),
        h(i.curvature) | ((i.uncertainty as u32) << 16) | (((i.tile_state & 3) as u32) << 24),
        i.age_frames as u32,
        0,
    ]
}

#[allow(dead_code)]
fn unpack_self_info(w: &[u32; 4]) -> PatchSelfInfo {
    PatchSelfInfo {
        geom_err: f16_to_f32((w[0] & 0xffff) as u16),
        disp_max: f16_to_f32((w[0] >> 16) as u16),
        curvature: f16_to_f32((w[1] & 0xffff) as u16),
        uncertainty: ((w[1] >> 16) & 0xff) as u8,
        tile_state: ((w[1] >> 24) & 3) as u8,
        age_frames: (w[2] & 0xffff) as u16,
    }
}

/// Age after one more frame: saturates at u16::MAX instead of wrapping.
#[allow(dead_code)]
fn age_self_info(i: &mut PatchSelfInfo) {
    i.age_frames = i.age_frames.saturating_add(1);
}

/// SAGE visual importance in [0, 1] of a patch: how much extra detail on it would be noticed. Own formula:
/// area term a/(a+500) (screen area in px^2, saturating), shape term 0.4 + 0.6 * (0.5 silhouette + 0.5 k/(k+1)) with k = curvature,
/// motion term 0.5 + 0.5 / (1 + motion_px / 16) (fast motion hides fine detail), centre term 1 - 0.5 * centre_dist
/// (0 = screen centre, 1 = corner). Inputs are clamped to their ranges; any non-finite input gives 0. Not wired.
#[allow(dead_code)]
fn visual_importance(screen_area_px: f32, silhouette: f32, curvature: f32, motion_px: f32, centre_dist: f32) -> f32 {
    if ![screen_area_px, silhouette, curvature, motion_px, centre_dist].iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    let a = screen_area_px.max(0.0);
    let k = curvature.max(0.0);
    let area = a / (a + 500.0);
    let shape = 0.4 + 0.6 * (0.5 * silhouette.clamp(0.0, 1.0) + 0.5 * k / (k + 1.0));
    let motion = 0.5 + 0.5 / (1.0 + motion_px.max(0.0) / 16.0);
    let centre = 1.0 - 0.5 * centre_dist.clamp(0.0, 1.0);
    (area * shape * motion * centre).clamp(0.0, 1.0)
}

/// The four factors whose product is `visual_importance` (inspector data: why a patch got its priority).
/// `limiting` names the smallest factor, i.e. what holds the importance down: 0 area, 1 shape, 2 motion, 3 centre.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct PriorityFactors {
    area: f32,
    shape: f32,
    motion: f32,
    centre: f32,
    limiting: u8,
}

/// Same inputs, clamping and formula as `visual_importance`, but returns the factors. All factors are in [0, 1]; any
/// non-finite input gives all zeros (limiting = 0). Their product (clamped to [0, 1]) equals `visual_importance`.
#[allow(dead_code)]
fn explain_priority(screen_area_px: f32, silhouette: f32, curvature: f32, motion_px: f32, centre_dist: f32) -> PriorityFactors {
    if ![screen_area_px, silhouette, curvature, motion_px, centre_dist].iter().all(|v| v.is_finite()) {
        return PriorityFactors { area: 0.0, shape: 0.0, motion: 0.0, centre: 0.0, limiting: 0 };
    }
    let a = screen_area_px.max(0.0);
    let k = curvature.max(0.0);
    let area = a / (a + 500.0);
    let shape = 0.4 + 0.6 * (0.5 * silhouette.clamp(0.0, 1.0) + 0.5 * k / (k + 1.0));
    let motion = 0.5 + 0.5 / (1.0 + motion_px.max(0.0) / 16.0);
    let centre = 1.0 - 0.5 * centre_dist.clamp(0.0, 1.0);
    let f = [area, shape, motion, centre];
    let limiting = (0..4).fold(0, |b, i| if f[i] < f[b] { i } else { b }) as u8;
    PriorityFactors { area, shape, motion, centre, limiting }
}

#[cfg(test)]
mod explain_priority_tests {
    use super::*;

    #[test]
    fn product_equals_visual_importance_on_a_grid() {
        for &a in &[0.0f32, 1.0, 50.0, 500.0, 1e5] {
            for &s in &[0.0f32, 0.5, 1.0] {
                for &k in &[0.0f32, 0.3, 5.0] {
                    for &mo in &[0.0f32, 4.0, 200.0] {
                        for &c in &[0.0f32, 0.7, 1.0] {
                            let f = explain_priority(a, s, k, mo, c);
                            let imp = visual_importance(a, s, k, mo, c);
                            assert!(((f.area * f.shape * f.motion * f.centre).clamp(0.0, 1.0) - imp).abs() < 1e-6);
                            for v in [f.area, f.shape, f.motion, f.centre] {
                                assert!((0.0..=1.0).contains(&v), "{f:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn limiting_factor_and_non_finite() {
        // tiny patch: area limits; huge patch at a corner moving fast: motion (0.5..) or centre limits, never area
        assert_eq!(explain_priority(1.0, 1.0, 1.0, 0.0, 0.0).limiting, 0);
        assert_ne!(explain_priority(1e6, 1.0, 1.0, 1000.0, 0.0).limiting, 0);
        let z = explain_priority(f32::NAN, 0.0, 0.0, 0.0, 0.0);
        assert_eq!((z.area, z.shape, z.motion, z.centre), (0.0, 0.0, 0.0, 0.0));
    }
}

/// SAGE memory residency: which tiles stay resident under `memory_budget` bytes, every tile costing `tile_bytes`. Tiles with
/// `tile_state == 0` (no tile) are never resident; dirty tiles (state 2, unsaved edits) are always kept, even when they alone
/// exceed the budget (the caller sees that through the returned flags); the remaining budget goes to the other tiles in order of
/// `importance * disp_max`, ties by lower index. Output length = min(infos, importance). Not wired.
#[allow(dead_code)]
fn plan_residency(infos: &[PatchSelfInfo], importance: &[f32], tile_bytes: u64, memory_budget: u64) -> Vec<bool> {
    let n = infos.len().min(importance.len());
    let mut keep = vec![false; n];
    let mut used = 0u64;
    for i in 0..n {
        if infos[i].tile_state == 2 {
            keep[i] = true;
            used = used.saturating_add(tile_bytes);
        }
    }
    let mut cand: Vec<(usize, f32)> = (0..n)
        .filter(|&i| infos[i].tile_state != 0 && infos[i].tile_state != 2)
        .map(|i| {
            let v = importance[i] * infos[i].disp_max;
            (i, if v.is_finite() { v } else { 0.0 })
        })
        .collect();
    cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    for (i, _) in cand {
        if used.saturating_add(tile_bytes) > memory_budget {
            break;
        }
        keep[i] = true;
        used += tile_bytes;
    }
    keep
}

/// SAGE: a tile waiting for upload.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct UploadItem {
    importance: f32,
    age_frames: u16,
    bytes: u64,
}

/// SAGE bandwidth plan for one frame: indices of the tiles to upload within `bytes_budget`, in upload order. Priority is
/// `importance * (1 + age)`. Starvation guard: items with `age >= age_cap` go first (oldest first) so nothing waits forever; if a
/// starved item alone is larger than the budget it is still sent when nothing else was chosen (one over-budget item per frame).
/// Items that do not fit are skipped and smaller ones may still fill the budget. NaN priority counts as 0. Not wired.
#[allow(dead_code)]
fn plan_uploads(items: &[UploadItem], bytes_budget: u64, age_cap: u16) -> Vec<usize> {
    let prio = |i: usize| {
        let p = items[i].importance * (1.0 + items[i].age_frames as f32);
        if p.is_finite() { p } else { 0.0 }
    };
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        let (sa, sb) = (items[a].age_frames >= age_cap, items[b].age_frames >= age_cap);
        sb.cmp(&sa)
            .then_with(|| if sa && sb { items[b].age_frames.cmp(&items[a].age_frames) } else { std::cmp::Ordering::Equal })
            .then_with(|| prio(b).partial_cmp(&prio(a)).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.cmp(&b))
    });
    let (mut out, mut used) = (Vec::new(), 0u64);
    for &i in &order {
        if used.saturating_add(items[i].bytes) <= bytes_budget {
            used += items[i].bytes;
            out.push(i);
        }
    }
    if out.is_empty() {
        if let Some(&i) = order.iter().find(|&&i| items[i].age_frames >= age_cap) {
            out.push(i);
        }
    }
    out
}

/// Quads a patch costs at subdivision `level`: 4^level.
#[allow(dead_code)]
fn level_quads(level: u32) -> f64 {
    4f64.powi(level.min(30) as i32)
}

/// SAGE error model: approximation error (px-normalised, `info.geom_err` is the error at level 0) halves per level and stops
/// improving at `TILE_LEVEL`, because detail below the stored tile resolution is interpolated, not real. Bad values give 0.
#[allow(dead_code)]
fn geom_err_at_level(info: &PatchSelfInfo, level: u32) -> f32 {
    geom_err_at_level_decay(info, level, 0.5)
}

/// `geom_err_at_level` with the per-level error ratio `decay` (0.5 = the SAGE default, 0.25 = ideal chord error, close to 1 =
/// error that refinement barely removes, see the measured values in docs/DECISIONS.md). `decay` is clamped to 0.01..=1, NaN
/// counts as 0.5.
#[allow(dead_code)]
fn geom_err_at_level_decay(info: &PatchSelfInfo, level: u32, decay: f32) -> f32 {
    let e = effective_geom_err(info);
    if e == 0.0 {
        return 0.0;
    }
    let d = if decay.is_nan() { 0.5 } else { decay.clamp(0.01, 1.0) };
    e * d.powi(level.min(TILE_LEVEL as u32) as i32)
}

/// SAGE: `geom_err` made conservative for records that may be wrong. Factor 1 + 0.5 * u + 0.5 * a with u = uncertainty / 255 and
/// a = age_frames / (age_frames + 64) (saturating), so 1.0 for a fresh exact record and at most 2.0. Bad `geom_err` gives 0.
#[allow(dead_code)]
fn effective_geom_err(info: &PatchSelfInfo) -> f32 {
    if !(info.geom_err.is_finite() && info.geom_err > 0.0) {
        return 0.0;
    }
    let u = info.uncertainty as f32 / 255.0;
    let a = info.age_frames as f32 / (info.age_frames as f32 + 64.0);
    info.geom_err * (1.0 + 0.5 * u + 0.5 * a)
}

/// SAGE: confidence in a patch record, `(1 - u) * (1 - a)` with u = uncertainty / 255 and a = age / (age + 64) (the same age
/// term as `effective_geom_err`). Assumes uncertainty and staleness are independent. 1.0 for a fresh certain record, 0 at
/// uncertainty 255, strictly falling with age, always within 0..=1.
#[allow(dead_code)]
fn descriptor_confidence(info: &PatchSelfInfo) -> f32 {
    let u = info.uncertainty as f32 / 255.0;
    let age = info.age_frames as f32;
    ((1.0 - u) * (1.0 - age / (age + 64.0))).clamp(0.0, 1.0)
}

/// SAGE: full 16-byte descriptor = `pack_self_info` words 0..=2 plus w3 from `DescriptorExt` (importance, level saturated to
/// 255, source flags: cage always, tile when `has_tile`, recoverable whenever the cage is present, confidence from
/// `descriptor_confidence`). `pack_self_info` itself is unchanged and keeps w3 = 0.
#[allow(dead_code)]
fn full_descriptor(info: &PatchSelfInfo, importance: f32, level: u32, has_tile: bool) -> [u32; 4] {
    use sage_caps::{pack_descriptor_ext, DescriptorExt, SOURCE_CAGE, SOURCE_RECOVERABLE, SOURCE_TILE};
    let mut w = pack_self_info(info);
    let source = SOURCE_CAGE | SOURCE_RECOVERABLE | if has_tile { SOURCE_TILE } else { 0 };
    w[3] = pack_descriptor_ext(&DescriptorExt { importance, level: level.min(255) as u8, source, confidence: descriptor_confidence(info) });
    w
}

/// Importance-weighted error removed by going from `level` to `level + 1`. 0 at or beyond `TILE_LEVEL`; negative or
/// non-finite importance counts as 0.
#[allow(dead_code)]
fn refine_gain(info: &PatchSelfInfo, level: u32, importance: f32) -> f32 {
    refine_gain_decay(info, level, importance, 0.5)
}

/// `refine_gain` with an explicit error `decay`.
#[allow(dead_code)]
fn refine_gain_decay(info: &PatchSelfInfo, level: u32, importance: f32, decay: f32) -> f32 {
    let w = if importance.is_finite() { importance.max(0.0) } else { 0.0 };
    w * (geom_err_at_level_decay(info, level, decay) - geom_err_at_level_decay(info, level + 1, decay))
}

/// Marginal utility of one more level: `refine_gain` per extra quad (4^(level+1) - 4^level). The allocator refines the patch
/// with the highest value first.
#[allow(dead_code)]
fn refine_utility(info: &PatchSelfInfo, level: u32, importance: f32) -> f64 {
    refine_utility_decay(info, level, importance, 0.5)
}

/// `refine_utility` with an explicit error `decay`.
#[allow(dead_code)]
fn refine_utility_decay(info: &PatchSelfInfo, level: u32, importance: f32, decay: f32) -> f64 {
    refine_gain_decay(info, level, importance, decay) as f64 / (level_quads(level + 1) - level_quads(level))
}

/// SAGE allocator input: what the patch knows about itself, its visual importance (0..1) and camera distance (world units).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct SagePatch {
    info: PatchSelfInfo,
    importance: f32,
    distance: f32,
}

/// Total quads of a level assignment.
#[allow(dead_code)]
fn levels_quads(levels: &[u32]) -> f64 {
    levels.iter().map(|&l| level_quads(l)).sum()
}

/// Importance-weighted geometric error of a level assignment (the quantity SAGE minimises). Bad importance counts as 0.
#[allow(dead_code)]
fn weighted_error(patches: &[SagePatch], levels: &[u32]) -> f64 {
    patches
        .iter()
        .zip(levels)
        .map(|(p, &l)| {
            let w = if p.importance.is_finite() { p.importance.max(0.0) } else { 0.0 };
            w as f64 * geom_err_at_level(&p.info, l) as f64
        })
        .sum()
}

/// Heap entry: refine `idx` from `level` to `level + 1`. Highest utility first, ties go to the lower index (deterministic).
struct RefineStep {
    utility: f64,
    idx: usize,
    level: u32,
}
impl PartialEq for RefineStep {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == std::cmp::Ordering::Equal
    }
}
impl Eq for RefineStep {}
impl PartialOrd for RefineStep {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for RefineStep {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.utility.total_cmp(&o.utility).then(o.idx.cmp(&self.idx))
    }
}

/// SAGE greedy allocator: every patch starts at level 0 (1 quad each, the floor), then the step with the best
/// `refine_utility` (error removed per extra quad) is taken while it fits in `quad_budget`. A step that does not fit is dropped
/// for that patch only, cheaper steps elsewhere still run. Levels never exceed `TILE_LEVEL`. If even level 0 everywhere exceeds
/// the budget, all levels are 0. Deterministic. Not wired.
#[allow(dead_code)]
fn allocate_levels(patches: &[SagePatch], quad_budget: f64) -> Vec<u32> {
    allocate_levels_decay(patches, quad_budget, 0.5)
}

/// `allocate_levels` with an explicit per-level error `decay` (see `geom_err_at_level_decay`). With decay 0.5 the result is
/// identical to `allocate_levels`. Not wired.
#[allow(dead_code)]
fn allocate_levels_decay(patches: &[SagePatch], quad_budget: f64, decay: f32) -> Vec<u32> {
    let mut levels = vec![0u32; patches.len()];
    let mut used = patches.len() as f64;
    let mut heap = std::collections::BinaryHeap::new();
    let push = |heap: &mut std::collections::BinaryHeap<RefineStep>, idx: usize, level: u32| {
        if level < TILE_LEVEL as u32 {
            let p = &patches[idx];
            let utility = refine_utility_decay(&p.info, level, p.importance, decay);
            if utility > 0.0 {
                heap.push(RefineStep { utility, idx, level });
            }
        }
    };
    for i in 0..patches.len() {
        push(&mut heap, i, 0);
    }
    while let Some(s) = heap.pop() {
        let extra = level_quads(s.level + 1) - level_quads(s.level);
        if used + extra <= quad_budget {
            used += extra;
            levels[s.idx] = s.level + 1;
            push(&mut heap, s.idx, s.level + 1);
        }
    }
    levels
}

/// SAGE error model with an irreducible floor: `floor = floor_frac * effective_geom_err` (floor_frac clamped 0..=1, NaN = 0) is
/// error no refinement removes (e.g. source-data noise); `err = floor + (e - floor) * decay^level`, level capped at `TILE_LEVEL`.
/// `floor_frac` 0 equals `geom_err_at_level_decay`. Bad `geom_err` gives 0.
#[allow(dead_code)]
fn geom_err_with_floor(info: &PatchSelfInfo, level: u32, decay: f32, floor_frac: f32) -> f32 {
    let e = effective_geom_err(info);
    if e == 0.0 {
        return 0.0;
    }
    let d = if decay.is_nan() { 0.5 } else { decay.clamp(0.01, 1.0) };
    let f = if floor_frac.is_nan() { 0.0 } else { floor_frac.clamp(0.0, 1.0) };
    let floor = f * e;
    floor + (e - floor) * d.powi(level.min(TILE_LEVEL as u32) as i32)
}

/// `allocate_levels_decay` on the floored error model, plus a stop rule: a refinement step whose importance-weighted gain is
/// below `min_gain` is never taken (that patch stops there; NaN `min_gain` counts as 0). With `floor_frac` 0 and `min_gain` 0
/// the result equals `allocate_levels_decay`. Budget is a hard limit. Deterministic. Not wired.
#[allow(dead_code)]
fn allocate_levels_floor(patches: &[SagePatch], quad_budget: f64, decay: f32, floor_frac: f32, min_gain: f32) -> Vec<u32> {
    let min_gain = if min_gain.is_nan() { 0.0 } else { min_gain };
    let mut levels = vec![0u32; patches.len()];
    let mut used = patches.len() as f64;
    let mut heap = std::collections::BinaryHeap::new();
    let push = |heap: &mut std::collections::BinaryHeap<RefineStep>, idx: usize, level: u32| {
        if level < TILE_LEVEL as u32 {
            let p = &patches[idx];
            let w = if p.importance.is_finite() { p.importance.max(0.0) } else { 0.0 };
            let gain = w * (geom_err_with_floor(&p.info, level, decay, floor_frac) - geom_err_with_floor(&p.info, level + 1, decay, floor_frac));
            let utility = gain as f64 / (level_quads(level + 1) - level_quads(level));
            if utility > 0.0 && gain >= min_gain {
                heap.push(RefineStep { utility, idx, level });
            }
        }
    };
    for i in 0..patches.len() {
        push(&mut heap, i, 0);
    }
    while let Some(s) = heap.pop() {
        let extra = level_quads(s.level + 1) - level_quads(s.level);
        if used + extra <= quad_budget {
            used += extra;
            levels[s.idx] = s.level + 1;
            push(&mut heap, s.idx, s.level + 1);
        }
    }
    levels
}

/// SAGE stop rule: smallest level `l` whose next refinement step removes at most `min_px` pixels of error, i.e.
/// `(err(l) - err(l+1)) * px_per_unit <= min_px` on the floored model (`geom_err_with_floor`). Capped at `TILE_LEVEL`; 0 for zero
/// error or a full floor (`floor_frac` 1). A non-finite `px_per_unit` counts as 0, a NaN `min_px` as 0.
/// Larger `min_px` never gives a larger level. Not wired.
#[allow(dead_code)]
fn stop_level(info: &PatchSelfInfo, decay: f32, floor_frac: f32, px_per_unit: f32, min_px: f32) -> u32 {
    let k = if px_per_unit.is_finite() { px_per_unit.max(0.0) } else { 0.0 };
    let m = if min_px.is_nan() { 0.0 } else { min_px };
    for l in 0..TILE_LEVEL as u32 {
        let gain = (geom_err_with_floor(info, l, decay, floor_frac) - geom_err_with_floor(info, l + 1, decay, floor_frac)) * k;
        if gain <= m {
            return l;
        }
    }
    TILE_LEVEL as u32
}

/// `allocate_levels_floor` (min_gain 0) with a per-patch level cap (`caps[i]`, clamped to `TILE_LEVEL`; a `caps` of another length
/// than `patches` means no caps). With every cap at `TILE_LEVEL` the result equals `allocate_levels_floor(.., 0.0)`. Budget is a
/// hard limit. Deterministic. Not wired.
#[allow(dead_code)]
fn allocate_levels_capped(patches: &[SagePatch], quad_budget: f64, decay: f32, floor_frac: f32, caps: &[u32]) -> Vec<u32> {
    let cap = |i: usize| if caps.len() == patches.len() { caps[i].min(TILE_LEVEL as u32) } else { TILE_LEVEL as u32 };
    let mut levels = vec![0u32; patches.len()];
    let mut used = patches.len() as f64;
    let mut heap = std::collections::BinaryHeap::new();
    let push = |heap: &mut std::collections::BinaryHeap<RefineStep>, idx: usize, level: u32| {
        if level < cap(idx) {
            let p = &patches[idx];
            let w = if p.importance.is_finite() { p.importance.max(0.0) } else { 0.0 };
            let gain = w * (geom_err_with_floor(&p.info, level, decay, floor_frac) - geom_err_with_floor(&p.info, level + 1, decay, floor_frac));
            let utility = gain as f64 / (level_quads(level + 1) - level_quads(level));
            if utility > 0.0 {
                heap.push(RefineStep { utility, idx, level });
            }
        }
    };
    for i in 0..patches.len() {
        push(&mut heap, i, 0);
    }
    while let Some(s) = heap.pop() {
        let extra = level_quads(s.level + 1) - level_quads(s.level);
        if used + extra <= quad_budget {
            used += extra;
            levels[s.idx] = s.level + 1;
            push(&mut heap, s.idx, s.level + 1);
        }
    }
    levels
}

/// SAGE experiment modes (research framework): A original distance LOD over every patch, B distance LOD over visible patches only,
/// C self-describing (`allocate_levels`, model decay 0.5), D perceptual (`allocate_levels_floor` with the configured decay and
/// floor), E temporal (`allocate_levels_stable` on top of C), F full (stop-rule caps from `stop_level` + step limiter).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SageMode {
    Original,
    ImprovedLod,
    SelfDescribing,
    Perceptual,
    Temporal,
    Full,
}

impl SageMode {
    #[allow(dead_code)]
    const ALL: [SageMode; 6] = [SageMode::Original, SageMode::ImprovedLod, SageMode::SelfDescribing, SageMode::Perceptual, SageMode::Temporal, SageMode::Full];

    /// "A".."F" (case-insensitive) or the lower-case name (`original`, `improved`, `self`, `perceptual`, `temporal`, `full`).
    #[allow(dead_code)]
    fn from_key(k: &str) -> Option<SageMode> {
        match k.trim().to_ascii_lowercase().as_str() {
            "a" | "original" => Some(SageMode::Original),
            "b" | "improved" => Some(SageMode::ImprovedLod),
            "c" | "self" => Some(SageMode::SelfDescribing),
            "d" | "perceptual" => Some(SageMode::Perceptual),
            "e" | "temporal" => Some(SageMode::Temporal),
            "f" | "full" => Some(SageMode::Full),
            _ => None,
        }
    }

    #[allow(dead_code)]
    fn key(self) -> char {
        (b'A' + SageMode::ALL.iter().position(|&m| m == self).unwrap_or(0) as u8) as char
    }

    #[allow(dead_code)]
    fn label(self) -> &'static str {
        ["original", "improved LOD", "self-describing", "perceptual", "temporal", "full SAGE"][SageMode::ALL.iter().position(|&m| m == self).unwrap_or(0)]
    }
}

/// Next mode in A..F order, wrapping F -> A.
fn next_mode(m: SageMode) -> SageMode {
    let i = SageMode::ALL.iter().position(|&x| x == m).unwrap_or(0);
    SageMode::ALL[(i + 1) % SageMode::ALL.len()]
}

/// HUD text for the selected mode, e.g. `SAGE A: original (M)`.
fn sage_mode_hud_line(m: SageMode) -> String {
    format!("SAGE {}: {} (M)", m.key(), m.label())
}

/// Max patch count for which the CPU fills the SAGE caps buffer each frame (the allocator is O(n log n) on the CPU).
const SAGE_CAPS_MAX_PATCHES: usize = 50_000;

/// HUD text of the SAGE caps path: `off`, `over limit` (too many patches for the CPU fill) or `on N capped / M` where N counts
/// the cap words below `u32::MAX` in `caps`. Pure.
#[allow(dead_code)]
fn sage_caps_hud_line(enabled: bool, caps: &[u32], patch_count: usize) -> String {
    if !enabled {
        return "SAGE caps: off".to_string();
    }
    if patch_count > SAGE_CAPS_MAX_PATCHES {
        return format!("SAGE caps: off ({patch_count} patches > {SAGE_CAPS_MAX_PATCHES} limit)");
    }
    let capped = caps.iter().filter(|&&c| c != u32::MAX).count();
    format!("SAGE caps: on {capped} capped / {}", caps.len())
}

#[cfg(test)]
mod sage_mode_switch_tests {
    use super::*;

    #[test]
    fn caps_hud_line_off_on_and_over_limit() {
        assert_eq!(sage_caps_hud_line(false, &[], 10), "SAGE caps: off");
        assert_eq!(sage_caps_hud_line(true, &[3, u32::MAX, 0, u32::MAX], 4), "SAGE caps: on 2 capped / 4");
        assert_eq!(sage_caps_hud_line(true, &[], SAGE_CAPS_MAX_PATCHES + 1), format!("SAGE caps: off ({} patches > {} limit)", SAGE_CAPS_MAX_PATCHES + 1, SAGE_CAPS_MAX_PATCHES));
        assert_eq!(sage_caps_hud_line(true, &[], 0), "SAGE caps: on 0 capped / 0");
    }

    #[test]
    fn next_mode_cycles_all_six_and_wraps() {
        let mut m = SageMode::Original;
        let mut seen = vec![m];
        for _ in 0..5 {
            m = next_mode(m);
            seen.push(m);
        }
        assert_eq!(seen, SageMode::ALL.to_vec());
        assert_eq!(next_mode(m), SageMode::Original);
        assert_eq!(sage_mode_hud_line(SageMode::Full), "SAGE F: full SAGE (M)");
    }
}

/// Knobs shared by every mode of a run (identical conditions): quad budget, error decay and floor fraction for D/F, the pixel
/// threshold of the stop rule (`px_per_unit`, `min_px`) and the per-frame level step limit of E/F.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct SageRunConfig {
    budget: f64,
    decay: f32,
    floor_frac: f32,
    px_per_unit: f32,
    min_px: f32,
    max_step: u32,
    /// Frames a patch that left the view keeps a fading importance in mode F (`hold_visible`); 0 = off.
    hold_frames: u32,
}

/// One frame of one mode. `cpu_ms` is the wall time of the allocator call (the only non-deterministic field); `cache_hit` is the
/// fraction of visible patches whose level equals the previous frame's (a proxy for reusable evaluation, 1 on the first frame);
/// `pop` is `pop_score` with every patch weighing 1 (level changes per patch); `weighted_error` is measured error x importance.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct SageFrameMetrics {
    mode: SageMode,
    frame: usize,
    quads: f64,
    weighted_error: f64,
    pop: f32,
    cache_hit: f32,
    cpu_ms: f64,
    gpu_ms: Option<f64>,
    /// Level changes (|delta|, every patch weighs 1) summed over patches visible in BOTH this and the previous frame, so patches
    /// entering or leaving the view do not count; 0 on the first frame. Last CSV column (`pop_vis`).
    pop_vis: f32,
    /// Screen-space error in px over the visible patches: `tabs[i][level] * size_px[i]` (patch-relative error x projected patch
    /// edge length), mean and max; 0 when no pixel sizes were given. Last two CSV columns.
    err_px_mean: f64,
    err_px_max: f64,
}

/// Replays one camera path (`frames[f]` = the patches of frame f, same quads in the same order every frame) through `mode` and
/// scores each frame with the measured error tables `tabs[i][level]` (levels above the table end use its last entry). Patches with
/// importance 0 are invisible: modes B-F give them level 0 and they cost nothing (`quads` counts the patches the allocator spent on: the visible ones, plus held ones in mode F with `hold_frames` > 0; error and cache hit are scored on the truly visible ones), mode A (the
/// original engine model) does not know and spends on them. Deterministic apart from `cpu_ms`. Budgets: `quads <= max(budget,
/// visible patch count)` (A: all patches). Not wired.
#[allow(dead_code)]
fn run_sage_path(mode: SageMode, frames: &[Vec<SagePatch>], tabs: &[Vec<f32>], cfg: &SageRunConfig) -> Vec<SageFrameMetrics> {
    run_sage_path_px(mode, frames, tabs, cfg, None)
}

/// `run_sage_path` with the projected patch edge length in px per frame and patch (`bench::bench_frames_px`), which fills
/// `err_px_mean` / `err_px_max`; `None` leaves them 0.
#[allow(dead_code)]
fn run_sage_path_px(mode: SageMode, frames: &[Vec<SagePatch>], tabs: &[Vec<f32>], cfg: &SageRunConfig, px: Option<&[Vec<f32>]>) -> Vec<SageFrameMetrics> {
    let mut prev: Vec<u32> = Vec::new();
    let mut prev_vis: Vec<bool> = Vec::new();
    let mut prev_live_flag: Vec<bool> = Vec::new();
    let mut hold = VisibleHold::default();
    let mut out = Vec::with_capacity(frames.len());
    for (f, all) in frames.iter().enumerate() {
        // `vis` = truly visible patches (scored); `live` = patches the allocator spends on (mode F adds held ones)
        let vis: Vec<usize> = (0..all.len()).filter(|&i| all[i].importance > 0.0).collect();
        let held: Vec<SagePatch> = if mode == SageMode::Full && cfg.hold_frames > 0 { hold_visible(&mut hold, all, cfg.hold_frames) } else { all.clone() };
        let live: Vec<usize> = (0..held.len()).filter(|&i| held[i].importance > 0.0).collect();
        let p: Vec<SagePatch> = live.iter().map(|&i| held[i]).collect();
        let prev_live: Vec<u32> = if prev.len() == all.len() { live.iter().map(|&i| prev[i]).collect() } else { Vec::new() };
        let was_live: Vec<bool> = live.iter().map(|&i| prev_live_flag.get(i).copied().unwrap_or(false)).collect();
        let t0 = std::time::Instant::now();
        let full: Vec<u32> = match mode {
            SageMode::Original => distance_lod_levels(all, cfg.budget),
            _ => {
                let lv = match mode {
                    SageMode::ImprovedLod => distance_lod_levels(&p, cfg.budget),
                    SageMode::SelfDescribing => allocate_levels(&p, cfg.budget),
                    SageMode::Perceptual => allocate_levels_floor(&p, cfg.budget, cfg.decay, cfg.floor_frac, 0.0),
                    SageMode::Temporal => {
                        let pl = if prev_live.len() == p.len() { entry_prev(&prev_live, &was_live, &allocate_levels(&p, cfg.budget)) } else { prev_live.clone() };
                        allocate_levels_stable(&pl, &p, cfg.budget, cfg.max_step)
                    }
                    _ => {
                        let caps: Vec<u32> = p.iter().map(|x| stop_level(&x.info, cfg.decay, cfg.floor_frac, cfg.px_per_unit, cfg.min_px)).collect();
                        let target = allocate_levels_capped(&p, cfg.budget, cfg.decay, cfg.floor_frac, &caps);
                        if prev_live.len() == target.len() {
                            let prev_live = entry_prev(&prev_live, &was_live, &target);
                            let lim: Vec<u32> = target.iter().zip(&prev_live).map(|(&t, &q)| t.clamp(q.saturating_sub(cfg.max_step), q + cfg.max_step).min(TILE_LEVEL as u32)).collect();
                            if levels_quads(&lim) <= cfg.budget.max(p.len() as f64) { lim } else { target }
                        } else {
                            target
                        }
                    }
                };
                let mut full = vec![0u32; all.len()];
                for (k, &i) in live.iter().enumerate() {
                    full[i] = lv[k];
                }
                full
            }
        };
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        let at = |i: usize, l: u32| tabs.get(i).and_then(|t| t.get(l as usize).or(t.last())).copied().unwrap_or(0.0) as f64;
        let weighted_error: f64 = vis.iter().map(|&i| all[i].importance as f64 * at(i, full[i])).sum();
        let (pop, cache_hit) = if prev.len() == full.len() {
            let hits = vis.iter().filter(|&&i| prev[i] == full[i]).count();
            (pop_score(&prev, &full, &vec![1.0; full.len()]), if vis.is_empty() { 1.0 } else { hits as f32 / vis.len() as f32 })
        } else {
            (0.0, 1.0)
        };
        let (err_px_mean, err_px_max) = match px.and_then(|p| p.get(f)) {
            Some(sz) if !vis.is_empty() => {
                let e: Vec<f64> = vis.iter().map(|&i| at(i, full[i]) * sz.get(i).copied().unwrap_or(0.0) as f64).collect();
                (e.iter().sum::<f64>() / e.len() as f64, e.iter().cloned().fold(0.0, f64::max))
            }
            _ => (0.0, 0.0),
        };
        let pop_vis = if prev.len() == full.len() && prev_vis.len() == full.len() { vis.iter().filter(|&&i| prev_vis[i]).map(|&i| (full[i] as i64 - prev[i] as i64).unsigned_abs() as f32).sum() } else { 0.0 };
        out.push(SageFrameMetrics { mode, frame: f, quads: if mode == SageMode::Original { levels_quads(&full) } else { live.iter().map(|&i| level_quads(full[i])).sum() }, weighted_error, pop, cache_hit, cpu_ms, gpu_ms: None, pop_vis, err_px_mean, err_px_max });
        prev_vis = all.iter().map(|p| p.importance > 0.0).collect();
        prev_live_flag = (0..held.len()).map(|i| held[i].importance > 0.0).collect();
        prev = full;
    }
    out
}

/// Entering patches (live now, not live in the previous frame) take their plain allocator target as `prev`, so the `max_step`
/// limit does not make them climb from level 0 over several frames; patches live in both frames keep `prev`. All slices are
/// indexed by live patch and must have equal length, otherwise `prev` is returned unchanged. Used by modes E and F in `run_sage_path`.
#[allow(dead_code)]
fn entry_prev(prev: &[u32], was_live: &[bool], target: &[u32]) -> Vec<u32> {
    if prev.len() != was_live.len() || prev.len() != target.len() {
        return prev.to_vec();
    }
    prev.iter().zip(was_live).zip(target).map(|((&p, &w), &t)| if w { p } else { t }).collect()
}

/// Allocator levels -> per-patch cap words for the cull shader (`caps[pid]`, a level L means at most 4^L quads for the patch, the
/// same unit as `lmax` = total quadtree depth d + lt). Visible patches (`visible[i]`) get their level clamped to
/// `SHADER_MAX_LEVEL`; hidden patches, and a `visible` slice of a different length, get `u32::MAX` = no cap, so the original
/// cull decides. Pure; the fill that uploads it is wired separately.
#[allow(dead_code)]
pub(crate) fn caps_from_levels(levels: &[u32], visible: &[bool]) -> Vec<u32> {
    if levels.len() != visible.len() {
        return vec![u32::MAX; levels.len()];
    }
    levels.iter().zip(visible).map(|(&l, &v)| if v { l.min(SHADER_MAX_LEVEL as u32) } else { u32::MAX }).collect()
}

/// State of `hold_visible`: the last visible importance of each patch and the frames since it was visible.
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
struct VisibleHold {
    last: Vec<f32>,
    age: Vec<u32>,
}

/// SAGE visible-set hysteresis. A patch that stops being visible (importance 0) keeps a linearly fading importance
/// `last * (1 - age / (hold_frames + 1))` for `hold_frames` frames, so the allocator neither drops it to level 0 at once nor
/// restarts it from 0 when it re-enters. Visible patches pass unchanged and refresh the state. `hold_frames` 0 returns the input;
/// a patch count different from the state's resets the state. Held importance never exceeds the last visible importance.
/// Deterministic. Not wired.
#[allow(dead_code)]
fn hold_visible(state: &mut VisibleHold, patches: &[SagePatch], hold_frames: u32) -> Vec<SagePatch> {
    if state.last.len() != patches.len() || state.age.len() != patches.len() {
        state.last = vec![0.0; patches.len()];
        state.age = vec![u32::MAX; patches.len()];
    }
    patches
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut out = *p;
            if p.importance.is_finite() && p.importance > 0.0 {
                state.last[i] = p.importance;
                state.age[i] = 0;
            } else if state.age[i] < hold_frames {
                state.age[i] += 1;
                out.importance = state.last[i] * (1.0 - state.age[i] as f32 / (hold_frames as f32 + 1.0));
            } else {
                state.age[i] = state.age[i].saturating_add(1).max(hold_frames);
            }
            out
        })
        .collect()
}

/// SAGE: how much of a sculpted displacement tile each tessellation level misses. `tile` is `res` x `res` values (row major,
/// texel centres on the patch border, so uv = texel / (res - 1)). For level L the tile is sampled on a (2^L + 1)^2 lattice (bilinear
/// where a node falls between texels), the lattice is interpolated bilinearly back to every texel and the largest absolute
/// difference is divided by the tile's largest absolute value (so 0..=2, 2 only for a lattice that flips the sign of the peak). 0 for an all-zero or non-finite-free flat tile, 0 once the lattice
/// has at least `res - 1` cells (every texel is a node), and zeros of length `max_level + 1` (max_level capped at 12) for a bad
/// size (`res < 2` or `tile.len() != res * res`). Non-finite texels count as 0. Pure measurement, not wired.
#[allow(dead_code)]
fn disp_level_errors(tile: &[f32], res: usize, max_level: u32) -> Vec<f32> {
    let ml = max_level.min(12);
    let n = ml as usize + 1;
    if res < 2 || tile.len() != res * res {
        return vec![0.0; n];
    }
    let t: Vec<f32> = tile.iter().map(|&x| if x.is_finite() { x } else { 0.0 }).collect();
    let peak = t.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak <= 0.0 {
        return vec![0.0; n];
    }
    let sample = |u: f32, v: f32| -> f32 {
        let (fx, fy) = (u.clamp(0.0, 1.0) * (res - 1) as f32, v.clamp(0.0, 1.0) * (res - 1) as f32);
        let (x0, y0) = ((fx as usize).min(res - 2), (fy as usize).min(res - 2));
        let (ax, ay) = (fx - x0 as f32, fy - y0 as f32);
        let at = |x: usize, y: usize| t[y * res + x];
        let top = at(x0, y0) * (1.0 - ax) + at(x0 + 1, y0) * ax;
        let bot = at(x0, y0 + 1) * (1.0 - ax) + at(x0 + 1, y0 + 1) * ax;
        top * (1.0 - ay) + bot * ay
    };
    (0..=ml)
        .map(|l| {
            let c = 1usize << l;
            if c >= res - 1 {
                return 0.0;
            }
            let nodes: Vec<f32> = (0..(c + 1) * (c + 1)).map(|k| sample((k % (c + 1)) as f32 / c as f32, (k / (c + 1)) as f32 / c as f32)).collect();
            let mut worst = 0.0f32;
            for y in 0..res {
                for x in 0..res {
                    let (u, v) = (x as f32 / (res - 1) as f32, y as f32 / (res - 1) as f32);
                    let (ci, cj) = (((u * c as f32) as usize).min(c - 1), ((v * c as f32) as usize).min(c - 1));
                    let (fu, fv) = (u * c as f32 - ci as f32, v * c as f32 - cj as f32);
                    let nd = |a: usize, b: usize| nodes[b * (c + 1) + a];
                    let top = nd(ci, cj) * (1.0 - fu) + nd(ci + 1, cj) * fu;
                    let bot = nd(ci, cj + 1) * (1.0 - fu) + nd(ci + 1, cj + 1) * fu;
                    worst = worst.max((t[y * res + x] - (top * (1.0 - fv) + bot * fv)).abs());
                }
            }
            worst / peak
        })
        .collect()
}

/// Baseline: classic distance LOD. Level = floor(s - log2(distance)) clamped to 0..=TILE_LEVEL, with one global offset `s`
/// chosen (bisection) as the largest that still fits `quad_budget`. Uses distance only, ignores importance and error.
/// Non-finite distance counts as infinitely far (level 0); distance below 1e-6 is clamped to 1e-6.
#[allow(dead_code)]
fn distance_lod_levels(patches: &[SagePatch], quad_budget: f64) -> Vec<u32> {
    let logd: Vec<f32> = patches
        .iter()
        .map(|p| if p.distance.is_finite() { p.distance.max(1e-6).log2() } else { f32::INFINITY })
        .collect();
    let at = |s: f32| -> Vec<u32> { logd.iter().map(|&ld| (s - ld).floor().clamp(0.0, TILE_LEVEL as f32) as u32).collect() };
    let (mut lo, mut hi) = (-64.0f32, 64.0f32);
    if levels_quads(&at(lo)) > quad_budget {
        return at(lo);
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if levels_quads(&at(mid)) <= quad_budget { lo = mid } else { hi = mid }
    }
    at(lo)
}

/// Utility margin factor of `allocate_levels_stable`: a step must clear the allocator's marginal utility by this factor.
const STABLE_MARGIN: f64 = 1.0;

/// SAGE temporal stability. `lambda` = the lowest `refine_utility` the plain allocator accepted (its price per quad). A patch
/// moves from its `prev` level toward the plain target by at most `max_step` levels per frame, and only with a utility margin:
/// going up needs the step's utility >= lambda * (1 + STABLE_MARGIN), going down needs the undone step's utility
/// < lambda / (1 + STABLE_MARGIN); otherwise it holds `prev`. The budget stays a hard limit: if holding overshoots
/// `quad_budget`, the steps with the lowest utility are undone first, even if that breaks `max_step`; spare budget is filled
/// with the best steps toward the target (within `max_step`, margin ignored). `prev` of a different
/// length than `patches` is ignored (plain allocation). Deterministic. Not wired.
#[allow(dead_code)]
fn allocate_levels_stable(prev: &[u32], patches: &[SagePatch], quad_budget: f64, max_step: u32) -> Vec<u32> {
    let target = allocate_levels(patches, quad_budget);
    if prev.len() != patches.len() {
        return target;
    }
    let util = |i: usize, l: u32| refine_utility(&patches[i].info, l, patches[i].importance);
    let lambda = (0..patches.len()).filter(|&i| target[i] > 0).map(|i| util(i, target[i] - 1)).fold(f64::INFINITY, f64::min);
    let lambda = if lambda.is_finite() { lambda } else { 0.0 };
    let mut levels: Vec<u32> = (0..patches.len())
        .map(|i| {
            let p = prev[i].min(TILE_LEVEL as u32);
            let cand = target[i].clamp(p.saturating_sub(max_step), (p + max_step).min(TILE_LEVEL as u32));
            if cand > p && util(i, p) >= lambda * (1.0 + STABLE_MARGIN) {
                cand
            } else if cand < p && util(i, p - 1) < lambda / (1.0 + STABLE_MARGIN) {
                cand
            } else {
                p
            }
        })
        .collect();
    let mut used = levels_quads(&levels).max(patches.len() as f64);
    if used > quad_budget {
        let mut heap = std::collections::BinaryHeap::new();
        let push = |heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<RefineStep>>, idx: usize, level: u32| {
            if level > 0 {
                let p = &patches[idx];
                heap.push(std::cmp::Reverse(RefineStep { utility: refine_utility(&p.info, level - 1, p.importance), idx, level: level - 1 }));
            }
        };
        for i in 0..levels.len() {
            push(&mut heap, i, levels[i]);
        }
        while used > quad_budget {
            let Some(std::cmp::Reverse(s)) = heap.pop() else { break };
            used -= level_quads(s.level + 1) - level_quads(s.level);
            levels[s.idx] = s.level;
            push(&mut heap, s.idx, s.level);
        }
    }
    // Spare budget (held patches under-use it): fill toward the target with the best steps, still within `max_step` of prev.
    if used < quad_budget {
        let room = |i: usize, l: u32| l < target[i] && l < (prev[i].min(TILE_LEVEL as u32) + max_step).min(TILE_LEVEL as u32);
        let mut heap = std::collections::BinaryHeap::new();
        for i in 0..levels.len() {
            let u = util(i, levels[i]);
            if room(i, levels[i]) && u > 0.0 {
                heap.push(RefineStep { utility: u, idx: i, level: levels[i] });
            }
        }
        while let Some(s) = heap.pop() {
            let extra = level_quads(s.level + 1) - level_quads(s.level);
            if used + extra <= quad_budget {
                used += extra;
                levels[s.idx] = s.level + 1;
                let u = util(s.idx, s.level + 1);
                if room(s.idx, s.level + 1) && u > 0.0 {
                    heap.push(RefineStep { utility: u, idx: s.idx, level: s.level + 1 });
                }
            }
        }
    }
    levels
}

/// SAGE: build the self-knowledge record of a real cage patch (corners `p`, vertex normals `n`, largest stored displacement
/// `disp_max`). `geom_err` = max `patch_geom_error` of the flat bilinear surface (blend 0) against the normal-projected one
/// (blend 1) on a 5x5 lattice: how much the normals bend the patch away from a flat quad, relative to `patch_s_cpu` (so it is
/// scale invariant). `curvature` = mean angle in radians between the normals at the four corners (cyclic order). Fresh record:
/// tile_state 0, uncertainty 0, age 0. Non-finite results become 0. Not wired.
#[allow(dead_code)]
fn self_info_from_patch(p: &[Vec3; 4], n: &[Vec3; 4], disp_max: f32) -> PatchSelfInfo {
    let fin = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    let geom_err = patch_geom_error(p, n, 0.0, 4, &|uv| eval_pos_blend_cpu(p, n, uv, 1.0)).0;
    let mut ang = 0.0f32;
    for i in 0..4 {
        let (a, b) = (n[i].normalize_or_zero(), n[(i + 1) % 4].normalize_or_zero());
        ang += a.dot(b).clamp(-1.0, 1.0).acos();
    }
    PatchSelfInfo { geom_err: fin(geom_err), disp_max: fin(disp_max), curvature: fin(ang * 0.25), uncertainty: 0, tile_state: 0, age_frames: 0 }
}

/// SAGE: the three per-frame budgets. `quads` = drawn quads (GPU work), `resident_bytes` = displacement tiles kept in memory,
/// `upload_bytes` = tile bytes sent to the GPU this frame (bandwidth).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct SageBudgets {
    quads: f64,
    resident_bytes: u64,
    upload_bytes: u64,
}

/// Frames after which a waiting upload jumps the queue (see `plan_uploads`).
#[allow(dead_code)]
const PLAN_UPLOAD_AGE_CAP: u16 = 120;

/// SAGE decision for one frame. `levels` per patch, `resident[i]` = keep patch i's tile, `uploads` = patch indices whose stale
/// tile is re-uploaded this frame, in upload order.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
struct FramePlan {
    levels: Vec<u32>,
    resident: Vec<bool>,
    uploads: Vec<usize>,
}

/// SAGE: one plan under all three budgets. Levels = `allocate_levels_stable` (quads). Residency = `plan_residency` on the
/// patches' records (memory; every tile costs `tile_bytes`). Uploads = resident patches whose tile is stale (`tile_state` 3)
/// through `plan_uploads` (bandwidth, `PLAN_UPLOAD_AGE_CAP` starvation guard). Levels are chosen from geometry alone: the
/// residency flag only says whether displacement detail exists for that patch, it never changes the level. Budgets hold as
/// documented by the three planners (dirty tiles stay resident and one starved upload per frame may exceed their budgets).
/// `prev_levels` of another length is ignored. Deterministic. Not wired.
#[allow(dead_code)]
fn plan_frame(prev_levels: &[u32], patches: &[SagePatch], tile_bytes: u64, budgets: &SageBudgets, max_step: u32) -> FramePlan {
    let levels = allocate_levels_stable(prev_levels, patches, budgets.quads, max_step);
    let infos: Vec<PatchSelfInfo> = patches.iter().map(|p| p.info).collect();
    let importance: Vec<f32> = patches.iter().map(|p| p.importance).collect();
    let resident = plan_residency(&infos, &importance, tile_bytes, budgets.resident_bytes);
    let waiting: Vec<usize> = (0..patches.len()).filter(|&i| resident[i] && infos[i].tile_state == 3).collect();
    let items: Vec<UploadItem> = waiting
        .iter()
        .map(|&i| UploadItem { importance: importance[i], age_frames: infos[i].age_frames, bytes: tile_bytes })
        .collect();
    let uploads = plan_uploads(&items, budgets.upload_bytes, PLAN_UPLOAD_AGE_CAP).into_iter().map(|k| waiting[k]).collect();
    FramePlan { levels, resident, uploads }
}

/// SAGE: one fresh self-info record per quad of `m` (`self_info_from_patch` on the quad's corners and vertex normals, disp_max 0).
/// A quad with an out-of-range vertex index gets an all-zero record instead of panicking. Not wired.
#[allow(dead_code)]
fn mesh_self_infos(m: &Mesh) -> Vec<PatchSelfInfo> {
    m.quads
        .iter()
        .map(|q| {
            if q.iter().any(|&i| i as usize >= m.pos.len() || i as usize >= m.nrm.len()) {
                return PatchSelfInfo { geom_err: 0.0, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 0, age_frames: 0 };
            }
            self_info_from_patch(&q.map(|i| m.pos[i as usize]), &q.map(|i| m.nrm[i as usize]), 0.0)
        })
        .collect()
}

/// SAGE HUD diagnostics line (pure, for a later HUD hook): `SAGE q=<quads> e=<weighted error> | base q=<..> e=<..> | gain=<pct>%`.
/// `levels` = allocator result, `baseline` = distance-LOD result for the same `patches`. Empty input gives `SAGE: no patches`.
/// Non-finite numbers print as 0. Short ASCII, one String.
#[allow(dead_code)]
fn sage_hud_line(levels: &[u32], baseline: &[u32], patches: &[SagePatch]) -> String {
    if patches.is_empty() {
        return "SAGE: no patches".to_string();
    }
    let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
    let (qa, qb) = (levels_quads(levels), levels_quads(baseline));
    let (ea, eb) = (fin(weighted_error(patches, levels)), fin(weighted_error(patches, baseline)));
    let gain = if eb > 0.0 { fin((1.0 - ea / eb) * 100.0) } else { 0.0 };
    format!("SAGE q={qa:.0} e={ea:.2} | base q={qb:.0} e={eb:.2} | gain={gain:.1}%")
}

/// SAGE: a cage seen from `eye`, one `SagePatch` per quad of `m`. The camera looks at the origin (cages are normalised around
/// it), square pixels, vertical field of view `fov_y` (radians), `screen_h_px` pixels high. Per quad: distance = centre to eye;
/// screen area = (`patch_s_cpu` * pixels per world unit at that distance)^2; silhouette = 1 - |n.v| (n = mean vertex normal,
/// v = direction to the eye; a zero normal counts as facing); centre distance = projected offset from the screen centre / sqrt 2
/// (clamped 0..1); motion 0; importance = `visual_importance`. Quads behind the camera or back-facing (n.v <= 0) get importance 0,
/// so closed cages spend nothing on their far side. `infos` shorter than the quad list falls back to a zero record. Not wired.
#[allow(dead_code)]
fn cage_patches(m: &Mesh, infos: &[PatchSelfInfo], eye: Vec3, fov_y: f32, screen_h_px: f32) -> Vec<SagePatch> {
    cage_patches_look(m, infos, eye, Vec3::ZERO, fov_y, screen_h_px)
}

/// `cage_patches` for a camera that looks at `target` instead of the origin (the real orbit camera). Same rules otherwise.
fn cage_patches_look(m: &Mesh, infos: &[PatchSelfInfo], eye: Vec3, target: Vec3, fov_y: f32, screen_h_px: f32) -> Vec<SagePatch> {
    let fwd = (target - eye).normalize_or_zero();
    let mut right = fwd.cross(Vec3::Y).normalize_or_zero();
    if right == Vec3::ZERO {
        right = Vec3::X;
    }
    let up = right.cross(fwd);
    let th = (fov_y * 0.5).tan();
    let zero = PatchSelfInfo { geom_err: 0.0, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 0, age_frames: 0 };
    m.quads
        .iter()
        .enumerate()
        .map(|(qi, q)| {
            let info = infos.get(qi).copied().unwrap_or(zero);
            if q.iter().any(|&i| i as usize >= m.pos.len() || i as usize >= m.nrm.len()) {
                return SagePatch { info, importance: 0.0, distance: f32::INFINITY };
            }
            let p = q.map(|i| m.pos[i as usize]);
            let centre = (p[0] + p[1] + p[2] + p[3]) * 0.25;
            let rel = centre - eye;
            let distance = rel.length().max(1e-6);
            let depth = rel.dot(fwd);
            let nrm = q.map(|i| m.nrm[i as usize]).iter().fold(Vec3::ZERO, |a, b| a + *b).normalize_or_zero();
            let facing = if nrm == Vec3::ZERO { 1.0 } else { nrm.dot(-rel / distance) };
            if !(depth > 0.0) || !(facing > 0.0) {
                return SagePatch { info, importance: 0.0, distance };
            }
            let side_px = patch_s_cpu(&p) * screen_h_px / (2.0 * distance * th);
            let (sx, sy) = (rel.dot(right) / (depth * th), rel.dot(up) / (depth * th));
            let centre_dist = (sx * sx + sy * sy).sqrt() / std::f32::consts::SQRT_2;
            let importance = visual_importance(side_px * side_px, 1.0 - facing.min(1.0), info.curvature, 0.0, centre_dist);
            SagePatch { info, importance, distance }
        })
        .collect()
}

/// SAGE: measured error of what is actually drawn. For each level 0..=`max_level` (max 10) the patch surface
/// (`eval_pos_blend_cpu`, blend 0.75 as in the shader) is sampled at the vertices of a 2^L x 2^L cell lattice and interpolated
/// bilinearly inside each cell; the result is the largest distance to `reference` over a test lattice of max(4 * 2^L, 16) points
/// per axis (capped at 256), divided by `patch_s_cpu` so patches of any size compare. Because the drawn surface itself differs
/// from `reference`, the series ends in a floor instead of reaching 0. Non-finite samples are skipped. Length max_level + 1.
/// Pure measurement for calibrating the error model; not wired.
#[allow(dead_code)]
fn measured_level_errors(p: &[Vec3; 4], n: &[Vec3; 4], reference: &dyn Fn((f32, f32)) -> Vec3, max_level: u32) -> Vec<f32> {
    let sc = patch_s_cpu(p);
    (0..=max_level.min(10))
        .map(|l| {
            let c = 1usize << l;
            let verts: Vec<Vec3> = (0..(c + 1) * (c + 1))
                .map(|k| eval_pos_blend_cpu(p, n, ((k % (c + 1)) as f32 / c as f32, (k / (c + 1)) as f32 / c as f32), 0.75))
                .collect();
            let t = (4 * c).max(16).min(256);
            let mut mx = 0.0f32;
            for j in 0..=t {
                for i in 0..=t {
                    let (u, v) = (i as f32 / t as f32, j as f32 / t as f32);
                    let (ci, cj) = (((u * c as f32) as usize).min(c - 1), ((v * c as f32) as usize).min(c - 1));
                    let (fu, fv) = (u * c as f32 - ci as f32, v * c as f32 - cj as f32);
                    let at = |a: usize, b: usize| verts[b * (c + 1) + a];
                    let top = at(ci, cj).lerp(at(ci + 1, cj), fu);
                    let bot = at(ci, cj + 1).lerp(at(ci + 1, cj + 1), fu);
                    let d = top.lerp(bot, fv).distance(reference((u, v)));
                    if d.is_finite() {
                        mx = mx.max(d);
                    }
                }
            }
            if sc.is_finite() { mx / sc } else { 0.0 }
        })
        .collect()
}

/// SAGE: fitted per-level error ratio of a measured series (see `measured_level_errors`): geometric mean of `errs[l+1] / errs[l]`
/// over the consecutive pairs where both values exceed 1e-9. 0.5 is the SAGE model's assumption, 0.25 is ideal chord error of a
/// smooth patch. 1.0 (no improvement) if no pair qualifies. Not wired.
#[allow(dead_code)]
fn fit_error_decay(errs: &[f32]) -> f32 {
    let (mut sum, mut cnt) = (0.0f64, 0u32);
    for w in errs.windows(2) {
        if w[0] > 1e-9 && w[1] > 1e-9 && w[0].is_finite() && w[1].is_finite() {
            sum += (w[1] as f64 / w[0] as f64).ln();
            cnt += 1;
        }
    }
    if cnt == 0 { 1.0 } else { (sum / cnt as f64).exp() as f32 }
}

/// CPU mirror of the `lists` entry packed in cull.wgsl and decoded in shader.wgsl (see docs/ARCHITECTURE.md).
/// Tile coordinates are 64-bit integers split into low/high u32; the high parts hold at most 8 bits here.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ListEntry {
    pid: u32,
    edges: [u32; 4],
    depth: u32,
    tx: u64,
    ty: u64,
}

#[allow(dead_code)]
fn pack_list_entry(e: &ListEntry) -> [u32; 4] {
    let (txl, txh) = (e.tx as u32, (e.tx >> 32) as u32);
    let (tyl, tyh) = (e.ty as u32, (e.ty >> 32) as u32);
    let x = e.pid | (((txh >> 5) | ((tyh >> 5) << 3)) << 26);
    let y = e.edges[0]
        | (e.edges[1] << 4)
        | (e.edges[2] << 8)
        | (e.edges[3] << 12)
        | (e.depth << 16)
        | ((txh & 31) << 22)
        | ((tyh & 31) << 27);
    [x, y, txl, tyl]
}

#[allow(dead_code)]
fn unpack_list_entry(v: [u32; 4]) -> ListEntry {
    let xh = v[0] >> 26;
    let txh = ((v[1] >> 22) & 31) | ((xh & 7) << 5);
    let tyh = (v[1] >> 27) | ((xh >> 3) << 5);
    ListEntry {
        pid: v[0] & 0x3FF_FFFF,
        edges: [v[1] & 15, (v[1] >> 4) & 15, (v[1] >> 8) & 15, (v[1] >> 12) & 15],
        depth: (v[1] >> 16) & 63,
        tx: v[2] as u64 | ((txh as u64) << 32),
        ty: v[3] as u64 | ((tyh as u64) << 32),
    }
}

/// Undo bookkeeping: a fixed pool of tile-copy slots, one stack entry per finished stroke.
/// When the pool is empty the oldest stroke is evicted so the newest strokes stay undoable.
struct UndoBook {
    stack: Vec<Vec<(u32, u32)>>,
    free: Vec<u32>,
    stroke: Vec<(u32, u32)>,
    seen: std::collections::HashSet<u32>,
    cap: u32,
}

impl UndoBook {
    fn new(cap: u32) -> Self {
        Self { stack: Vec::new(), free: (0..cap).rev().collect(), stroke: Vec::new(), seen: Default::default(), cap }
    }
    fn clear(&mut self) {
        *self = Self::new(self.cap);
    }
    fn in_stroke(&self) -> bool {
        !self.seen.is_empty()
    }
    /// First touch of `tile` in this stroke: returns the slot its pre-stroke copy must be saved to (None if already saved or no slot).
    fn touch(&mut self, tile: u32) -> Option<u32> {
        if !self.seen.insert(tile) {
            return None;
        }
        if self.free.is_empty() && !self.stack.is_empty() {
            let old = self.stack.remove(0);
            self.free.extend(old.into_iter().map(|(_, s)| s));
        }
        let slot = self.free.pop()?;
        self.stroke.push((tile, slot));
        Some(slot)
    }
    fn end_stroke(&mut self) {
        if !self.stroke.is_empty() {
            let st = std::mem::take(&mut self.stroke);
            self.stack.push(st);
        }
        self.seen.clear();
    }
    /// Pops the newest stroke; its (tile, slot) pairs must be restored by the caller. Slots return to the pool.
    fn undo(&mut self) -> Vec<(u32, u32)> {
        let st = self.stack.pop().unwrap_or_default();
        self.free.extend(st.iter().map(|&(_, s)| s));
        st
    }
}

/// CPU mirror of the smooth-brush tap pattern in brush.wgsl for texel (tx, ty) of a (d+1)^2 tile.
/// Border texels are shared with the neighbour patch, so they are smoothed only along the edge; corners are not smoothed.
#[allow(dead_code)]
fn smooth_taps(tx: u32, ty: u32, d: u32) -> Vec<(u32, u32)> {
    let (xl, xr) = (tx.saturating_sub(1), (tx + 1).min(d));
    let (yu, yd) = (ty.saturating_sub(1), (ty + 1).min(d));
    let on_x = tx == 0 || tx == d;
    let on_y = ty == 0 || ty == d;
    match (on_x, on_y) {
        (true, true) => vec![],
        (false, true) => vec![(xl, ty), (xr, ty)],
        (true, false) => vec![(tx, yu), (tx, yd)],
        _ => vec![(xl, ty), (xr, ty), (tx, yu), (tx, yd)],
    }
}

/// Re-centre the mesh on the camera target once zoomed in and the target is far from the origin relative to the view distance.
fn should_rebase(target_len: f32, dist: f64) -> bool {
    dist < 0.5 && (target_len as f64) > dist * 8.0
}

/// Rebase shifts are applied to f32 positions; the f64 sum keeps the absolute offset exact.
fn accumulate_origin(origin: glam::DVec3, shift: Vec3) -> glam::DVec3 {
    origin + shift.as_dvec3()
}

/// Bytes of one displacement tile: (d+1)^2 f16 texels rounded up to an even count (two per u32), matching `stride` in brush.wgsl.
fn tile_bytes(d: u32) -> u64 {
    (((d + 1) * (d + 1) + 1) & !1) as u64 * 2
}

/// Number of displacement tiles that fit in `budget` bytes, capped at one per patch, at least 1.
fn max_tiles_for(budget: u64, tile_bytes: u64, patch_count: u32) -> u32 {
    ((budget / tile_bytes.max(1)).min(patch_count as u64)).max(1) as u32
}

/// Bytes of one tile at resolution `res` (alias of `tile_bytes`; res 256 is today's tile).
#[allow(dead_code)]
fn tile_bytes_for_res(res: u32) -> u64 {
    tile_bytes(res)
}

/// How many tiles of one resolution fit in `budget` bytes (no per-patch cap, may be 0).
#[allow(dead_code)]
fn pool_capacity(budget: u64, res: u32) -> u32 {
    (budget / tile_bytes_for_res(res).max(1)).min(u32::MAX as u64) as u32
}

/// Total bytes of a tile mix given as (resolution, count) pairs.
#[allow(dead_code)]
fn mix_bytes(mix: &[(u32, u32)]) -> u64 {
    mix.iter().map(|&(r, n)| tile_bytes_for_res(r) * n as u64).sum()
}

/// CPU reference for promoting a displacement tile to double resolution. `src` holds (r+1)^2 vertex samples of an r x r cell grid
/// (row-major, like a tile); the result has (2r+1)^2 samples. Even grid points are exact copies, so every border texel (and thus
/// every shared edge with a neighbouring tile) is unchanged; odd points are bilinear averages, which reproduces bilinear data exactly.
#[allow(dead_code)]
fn resample_double(src: &[f32], r: usize) -> Vec<f32> {
    let n = r + 1;
    assert_eq!(src.len(), n * n, "tile must hold (r+1)^2 samples");
    let m = 2 * r + 1;
    let mut out = vec![0.0f32; m * m];
    for j in 0..m {
        for i in 0..m {
            let (i0, j0) = (i / 2, j / 2);
            let (i1, j1) = ((i + 1) / 2, (j + 1) / 2);
            out[j * m + i] = 0.25 * (src[j0 * n + i0] + src[j0 * n + i1] + src[j1 * n + i0] + src[j1 * n + i1]);
        }
    }
    out
}

/// LRU model for the displacement pool (not wired): tiles carry the frame they were last used and a pin flag
/// (tiles referenced by undo slots or under the brush). `evict_candidates` returns the oldest unpinned tiles first.
#[allow(dead_code)]
#[derive(Default)]
struct TileLru {
    tiles: std::collections::HashMap<u32, (u64, bool)>,
}

#[allow(dead_code)]
impl TileLru {
    fn touch(&mut self, tile: u32, frame: u64) {
        let e = self.tiles.entry(tile).or_insert((frame, false));
        e.0 = e.0.max(frame);
    }

    fn set_pinned(&mut self, tile: u32, pinned: bool) {
        if let Some(e) = self.tiles.get_mut(&tile) {
            e.1 = pinned;
        }
    }

    fn remove(&mut self, tile: u32) {
        self.tiles.remove(&tile);
    }

    /// Up to `n` unpinned tiles, oldest first; ties break by lower tile index so the result is deterministic.
    fn evict_candidates(&self, n: usize) -> Vec<u32> {
        let mut v: Vec<(u64, u32)> = self.tiles.iter().filter(|(_, e)| !e.1).map(|(&t, e)| (e.0, t)).collect();
        v.sort_unstable();
        v.into_iter().take(n).map(|(_, t)| t).collect()
    }
}

/// World position of a depth-buffer sample: NDC (nx, ny) and reverse-Z depth through the f64 inverse of `vp`.
/// None when nothing was drawn there (depth <= 0).
fn unproject_depth(vp: Mat4, nx: f32, ny: f32, depth: f32) -> Option<Vec3> {
    if depth <= 0.0 {
        return None;
    }
    let q = vp.as_dmat4().inverse() * glam::DVec4::new(nx as f64, ny as f64, depth as f64, 1.0);
    Some((q.truncate() / q.w).as_vec3())
}

/// Pick id record for a future id render target (Rgba32Uint, not wired): [pid | level << 26, tx, ty, u8 | v8 << 8].
/// pid has 26 bits, level <= SHADER_MAX_LEVEL (24, so 63 never occurs), tile coords 24 bits each, in-tile uv quantised to 8 bits.
/// `PICK_NONE` (w0 all ones) means nothing was drawn. This is a different shape than the depth readback and gives the brush the
/// hit patch directly, including on the displaced surface.
#[allow(dead_code)]
const PICK_NONE: [u32; 4] = [u32::MAX, 0, 0, 0];

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PickId {
    pid: u32,
    level: u32,
    tx: u32,
    ty: u32,
    u8_: u32,
    v8: u32,
}

#[allow(dead_code)]
impl PickId {
    fn pack(self) -> Option<[u32; 4]> {
        if self.pid >= 1 << 26 || self.level > 24 || self.tx >= 1 << 24 || self.ty >= 1 << 24 || self.u8_ > 255 || self.v8 > 255 {
            return None;
        }
        Some([self.pid | (self.level << 26), self.tx, self.ty, self.u8_ | (self.v8 << 8)])
    }

    fn unpack(w: [u32; 4]) -> Option<PickId> {
        if w[0] == u32::MAX {
            return None;
        }
        Some(PickId { pid: w[0] & 0x03FF_FFFF, level: w[0] >> 26, tx: w[1] & 0x00FF_FFFF, ty: w[2] & 0x00FF_FFFF, u8_: w[3] & 255, v8: (w[3] >> 8) & 255 })
    }

    /// In-tile uv from a float in [0,1], rounded to the nearest of 256 steps.
    fn quantise(x: f32) -> u32 {
        (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u32
    }
}

/// Dirty-block bitmap of one displacement tile ((d+1)^2 texels) in 16 x 16 texel blocks (not wired; for the stroke journal).
#[allow(dead_code)]
const DIRTY_BLOCK: u32 = 16;

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct DirtyBlocks {
    d: u32,
    n: u32,
    bits: Vec<bool>,
}

#[allow(dead_code)]
impl DirtyBlocks {
    fn new(d: u32) -> Self {
        let n = (d + 1 + DIRTY_BLOCK - 1) / DIRTY_BLOCK;
        Self { d, n, bits: vec![false; (n * n) as usize] }
    }

    /// Marks every block touched by the inclusive texel rect, clamped to the tile. An empty/inverted rect marks nothing.
    fn mark_rect(&mut self, x0: u32, y0: u32, x1: u32, y1: u32) {
        if x1 < x0 || y1 < y0 || x0 > self.d || y0 > self.d {
            return;
        }
        let (x1, y1) = (x1.min(self.d), y1.min(self.d));
        for by in y0 / DIRTY_BLOCK..=y1 / DIRTY_BLOCK {
            for bx in x0 / DIRTY_BLOCK..=x1 / DIRTY_BLOCK {
                self.bits[(by * self.n + bx) as usize] = true;
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        let n = self.n;
        self.bits.iter().enumerate().filter(|(_, &b)| b).map(move |(i, _)| (i as u32 % n, i as u32 / n))
    }

    fn count(&self) -> usize {
        self.bits.iter().filter(|&&b| b).count()
    }
}

/// Word spans (offset, count) of a tile's packed f16-pair layout (texel idx = y * (d+1) + x, two texels per u32, even stride as in
/// `tile_bytes`) that cover every texel row of every dirty block. Sorted, merged, never beyond the tile. Not wired.
#[allow(dead_code)]
fn dirty_word_spans(b: &DirtyBlocks) -> Vec<(u32, u32)> {
    let s = b.d + 1;
    let tile_words = ((s * s + 1) & !1) / 2;
    let mut v: Vec<(u32, u32)> = Vec::new();
    for (bx, by) in b.iter() {
        let xs = bx * DIRTY_BLOCK;
        let xe = (xs + DIRTY_BLOCK - 1).min(b.d);
        for y in by * DIRTY_BLOCK..=((by + 1) * DIRTY_BLOCK - 1).min(b.d) {
            let w0 = (y * s + xs) / 2;
            let w1 = ((y * s + xe) / 2).min(tile_words - 1);
            v.push((w0, w1 - w0 + 1));
        }
    }
    v.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (o, n) in v {
        match out.last_mut() {
            Some(l) if o <= l.0 + l.1 => l.1 = l.1.max(o + n - l.0),
            _ => out.push((o, n)),
        }
    }
    out
}

/// One journalled tile: the word spans saved from it and the logical byte offset of its saved data in the journal pool.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
struct JournalEntry {
    tile: u32,
    spans: Vec<(u32, u32)>,
    offset: u64,
}

/// Byte-budgeted undo journal (not wired; will replace the slot-count `UndoBook`). Offsets are logical and grow monotonically;
/// the pool is a ring of `budget` bytes, so physical position is `offset % budget`.
#[allow(dead_code)]
struct JournalBook {
    budget: u64,
    stack: Vec<Vec<JournalEntry>>,
    stroke: Vec<JournalEntry>,
    stroke_bytes: u64,
    used: u64,
    next_offset: u64,
}

#[allow(dead_code)]
impl JournalBook {
    fn new(budget: u64) -> Self {
        Self { budget, stack: Vec::new(), stroke: Vec::new(), stroke_bytes: 0, used: 0, next_offset: 0 }
    }

    fn entry_bytes(spans: &[(u32, u32)]) -> u64 {
        spans.iter().map(|&(_, n)| n as u64 * 4).sum()
    }

    /// Adds a tile's pre-stroke spans to the current stroke. Older strokes are evicted until it fits; None (nothing recorded)
    /// when the stroke alone would exceed the budget.
    fn add(&mut self, tile: u32, spans: Vec<(u32, u32)>) -> Option<u64> {
        let bytes = Self::entry_bytes(&spans);
        if self.stroke_bytes + bytes > self.budget {
            return None;
        }
        while self.used + bytes > self.budget && !self.stack.is_empty() {
            let old = self.stack.remove(0);
            self.used -= old.iter().map(|e| Self::entry_bytes(&e.spans)).sum::<u64>();
        }
        let offset = self.next_offset;
        self.next_offset += bytes;
        self.used += bytes;
        self.stroke_bytes += bytes;
        self.stroke.push(JournalEntry { tile, spans, offset });
        Some(offset)
    }

    fn end_stroke(&mut self) {
        if !self.stroke.is_empty() {
            self.stack.push(std::mem::take(&mut self.stroke));
        }
        self.stroke_bytes = 0;
    }

    /// Pops the newest finished stroke; entries come back in the order they were added.
    fn undo(&mut self) -> Vec<JournalEntry> {
        let st = self.stack.pop().unwrap_or_default();
        self.used -= st.iter().map(|e| Self::entry_bytes(&e.spans)).sum::<u64>();
        st
    }
}

/// Sparse displacement page-table entry (not wired yet): tile slot in bits 0..24, resolution level in bits 24..27
/// (texels per side = 32 << level, level 3 = today's 256), flags in bits 27..32. `NO_TILE` (all ones) means no tile,
/// so the largest valid slot is `PAGE_SLOT_MAX` (0xFFFFFE) and the all-ones word can never be a real entry.
#[allow(dead_code)]
const PAGE_SLOT_MAX: u32 = 0x00FF_FFFE;
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageEntry {
    slot: u32,
    level: u32,
    flags: u32,
}

#[allow(dead_code)]
impl PageEntry {
    fn res(self) -> u32 {
        32 << self.level
    }

    /// None when a field does not fit (slot above PAGE_SLOT_MAX, level above 7, flags above 31).
    fn pack(self) -> Option<u32> {
        if self.slot > PAGE_SLOT_MAX || self.level > 7 || self.flags > 31 {
            return None;
        }
        Some(self.slot | (self.level << 24) | (self.flags << 27))
    }

    fn unpack(w: u32) -> Option<PageEntry> {
        if w == NO_TILE {
            return None;
        }
        Some(PageEntry { slot: w & 0x00FF_FFFF, level: (w >> 24) & 7, flags: w >> 27 })
    }
}

/// One quadtree node of the cull traversal: depth and 64-bit integer tile coordinates.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CullNode {
    d: u32,
    tx: u64,
    ty: u64,
}

/// Packs a node exactly like the DFS stack entries in cull.wgsl: (d, txl, tyl, txh | tyh << 16), high halves are 16 bits.
#[allow(dead_code)]
fn pack_node(n: &CullNode) -> [u32; 4] {
    [n.d, n.tx as u32, n.ty as u32, (((n.tx >> 32) & 0xFFFF) as u32) | ((((n.ty >> 32) & 0xFFFF) as u32) << 16)]
}

#[allow(dead_code)]
fn unpack_node(w: [u32; 4]) -> CullNode {
    CullNode { d: w[0], tx: (w[1] as u64) | (((w[3] & 0xFFFF) as u64) << 32), ty: (w[2] as u64) | (((w[3] >> 16) as u64) << 32) }
}

/// The four children of a packed node with the same u32 shift/or steps cull.wgsl uses (order: (0,0), (1,0), (0,1), (1,1)).
#[allow(dead_code)]
fn node_children_packed(w: [u32; 4]) -> [[u32; 4]; 4] {
    let (txl, tyl, txh, tyh) = (w[1], w[2], w[3] & 0xFFFF, w[3] >> 16);
    let (cxl, cyl) = (txl << 1, tyl << 1);
    let ch = ((txh << 1) | (txl >> 31)) | (((tyh << 1) | (tyl >> 31)) << 16);
    let cd = w[0] + 1;
    [[cd, cxl, cyl, ch], [cd, cxl + 1, cyl, ch], [cd, cxl, cyl + 1, ch], [cd, cxl + 1, cyl + 1, ch]]
}

/// Capacity (in nodes) of one node-queue buffer: 4 children per patch, scaled up slowly with the number of rounds, clamped to [1024, 2^24].
/// Overflow is not an error: the shader emits the node as a tile instead (see docs/DECISIONS.md, cull node work queue).
#[allow(dead_code)]
fn node_queue_capacity(patch_count: u32, rounds: u32) -> u32 {
    (patch_count as u64 * 4 * (1 + rounds as u64 / 8)).clamp(1024, 1 << 24) as u32
}

/// Number of expand rounds per frame: one per quadtree depth the shader can split to, `lmax - TILE_LEVEL + 1`.
fn queue_rounds(lmax: usize) -> u32 {
    (lmax.min(SHADER_MAX_LEVEL).saturating_sub(TILE_LEVEL) + 1) as u32
}

const QUEUE_ROUNDS_MAX: u32 = (SHADER_MAX_LEVEL - TILE_LEVEL + 1) as u32;

/// Hi-Z mip for a screen rect of `w_px` x `h_px` pixels, as in the Hi-Z block of cull.wgsl (`ceil(log2(max side))`, clamped).
#[allow(dead_code)]
fn hiz_mip_for_rect(w_px: f32, h_px: f32, mips: u32) -> u32 {
    let m = w_px.max(h_px).max(1.0).log2().ceil() as i32;
    m.clamp(0, mips as i32 - 1).max(0) as u32
}

/// Hi-Z occlusion test of a bounding sphere (reverse-Z): `near / (dist - r)` is its nearest depth, `hz` the minimum stored depth over its rect.
#[allow(dead_code)]
fn hiz_occluded(near: f32, dist: f32, r: f32, hz: f32) -> bool {
    near / (dist - r) * 1.02 < hz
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
    #[allow(dead_code)]
    has_timestamps: bool, // device was created with TIMESTAMP_QUERY (GPU stage times possible)
    multi_draw: bool, // device was created with MULTI_DRAW_INDIRECT (not used by the render loop yet)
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
    cull_bg_b: Option<wgpu::BindGroup>,
    cs_qreset: wgpu::ComputePipeline,
    cs_recull: wgpu::ComputePipeline,
    uniform_buf2: wgpu::Buffer,
    cull_bg2: Option<wgpu::BindGroup>,
    render_bg2: Option<wgpu::BindGroup>,
    phase2: bool,
    phase2_stats: [u32; 2],
    ctrl_v2: bool,
    /// Selected SAGE experiment mode (key M). Only labels the HUD and the bench for now: the renderer does not use it yet.
    sage_mode: SageMode,
    /// SAGE caps path (key Y, default off): the CPU plans per-patch level caps from the cage and writes the caps buffer.
    sage_caps_on: bool,
    sage_caps_st: sage_caps::CapsState,
    /// SAGE: draw patches with blend 0.25 instead of 0.75 (default off)
    blend_low: bool,
    ctrl_dq: f64,
    ctrl_step: f32,
    cs_seed: wgpu::ComputePipeline,
    cs_next: wgpu::ComputePipeline,
    cs_expand: wgpu::ComputePipeline,
    cs_drain: wgpu::ComputePipeline,
    q_ctl: wgpu::Buffer,
    args2_buf: wgpu::Buffer,
    q_disp: wgpu::Buffer,
    q_nodes: [wgpu::Buffer; 2],
    q_cap: u32,
    cull_queue: bool,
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
    /// Sum of all rebase shifts in f64: absolute position = cpu_pos + world_origin.
    world_origin: glam::DVec3,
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
    undo: UndoBook,
    pending_undo: Vec<(u32, u32)>,
    pending_restore: Vec<(u32, u32)>,

    prev_vp: Mat4,
    prev_p: (f32, f32),
    prev_near: f32,
    have_prev: bool,

    buttons: Vec<Button>,
    mouse: (f32, f32),
    vrect: (f32, f32, f32, f32),
    alpha_rot: bool,
    last_autosave: Instant,
    sculpt_dirty: bool,
    rebased: Vec3,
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
    /// Per-pass CPU encode time EMAs filled by `render` (see `PassTimes`).
    pass_times: PassTimes,
    /// GPU stage timing ring; None without TIMESTAMP_QUERY (HUD shows `gpu n/a`).
    gpu_timer: Option<gpu_timer::GpuTimer>,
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
        let features = pick_features(adapter.features());
        let multi_draw = features.contains(wgpu::Features::MULTI_DRAW_INDIRECT);
        let has_timestamps = features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let gpu_name = if multi_draw { format!("{gpu_name} · MDI") } else { gpu_name };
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
                ent(9, cs, sto(true)),
                ent(10, cs, sto(false)),
                ent(11, cs, sto(false)),
                ent(12, cs, sto(false)),
                ent(13, cs, sto(false)),
                ent(14, cs, sto(false)),
                ent(15, cs, sto(true)),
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
        let cs_qreset = mk_compute("qreset", &bgl_cull, &cull_sm, "qreset");
        let cs_recull = mk_compute("recull", &bgl_cull, &cull_sm, "recull");
        let cs_seed = mk_compute("seed", &bgl_cull, &cull_sm, "seed");
        let cs_next = mk_compute("next_round", &bgl_cull, &cull_sm, "next_round");
        let cs_expand = mk_compute("expand", &bgl_cull, &cull_sm, "expand");
        let cs_drain = mk_compute("drain", &bgl_cull, &cull_sm, "drain");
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
        let uniform_buf2 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms2"),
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
        let args2_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("args2"),
            contents: bytemuck::cast_slice(&args_init),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let q_ctl = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qctl"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let q_disp = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qdisp"),
            size: 16,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let q_dummy = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("qnodes_off"),
                size: 64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let q_nodes = [q_dummy(), q_dummy()];
        let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: ((ARGS_U32 + 2) * 4) as u64,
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
        let undo_tw = tile_bytes(mesh.disp_res) as u64;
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
        let gpu_timer = if has_timestamps { Some(gpu_timer::GpuTimer::new(&device, &queue)) } else { None };
        let mut s = Self {
            window,
            surface,
            device,
            queue,
            config,
            present_modes,
            wire_supported,
            multi_draw,
            has_timestamps,
            depth_view,
            depth_tex,
            hiz,
            pipes,
            overlay_pipe,
            cs_reset,
            cs_cull,
            cs_qreset,
            cs_recull,
            uniform_buf2,
            cull_bg2: None,
            render_bg2: None,
            phase2: false,
            phase2_stats: [0; 2],
            ctrl_v2: false,
            sage_mode: SageMode::Original,
            sage_caps_on: false,
            sage_caps_st: Default::default(),
            blend_low: false,
            ctrl_dq: 0.0,
            ctrl_step: 0.0,
            cs_seed,
            cs_next,
            cs_expand,
            cs_drain,
            q_ctl,
            args2_buf,
            q_disp,
            q_nodes,
            q_cap: 0,
            cull_queue: false,
            cull_bg_b: None,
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
            world_origin: glam::DVec3::ZERO,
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
            undo: UndoBook::new(UNDO_SLOTS),
            pending_undo: Vec::new(),
            pending_restore: Vec::new(),
            prev_vp: Mat4::IDENTITY,
            prev_p: (1.0, 1.0),
            prev_near: NEAR,
            have_prev: false,
            buttons: vec![],
            vrect: (0.0, 0.0, size.width.max(1) as f32, size.height.max(1) as f32),
            alpha_rot: true,
            last_autosave: now,
            sculpt_dirty: false,
            rebased: Vec3::ZERO,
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
            pass_times: PassTimes::default(),
            gpu_timer,
        };
        s.rebuild_bgs();
        s
    }

    /// Node work queue culling: seed, then one `next_round` + indirect `expand` per depth round, then `drain` (docs/DECISIONS.md).
    /// `cull_bg` binds (in = nodes[0], out = nodes[1]), `cull_bg_b` the swapped pair; seed writes nodes[0].
    fn record_hiz(&self, enc: &mut wgpu::CommandEncoder) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hiz"), timestamp_writes: None });
        for (k, (bg, dw, dh)) in self.hiz_bgs.iter().enumerate() {
            pass.set_pipeline(if k == 0 { &self.cs_hiz_depth } else { &self.cs_hiz_mip });
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups((*dw + 7) / 8, (*dh + 7) / 8, 1);
        }
    }

    fn record_cull_queue(&self, enc: &mut wgpu::CommandEncoder, pc: u32) {
        let a = self.cull_bg.as_ref().unwrap();
        let b = self.cull_bg_b.as_ref().unwrap();
        let rounds = queue_rounds(self.lmax);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cull_seed"), timestamp_writes: self.gpu_timer.as_ref().and_then(|t| t.cull_first()) });
            pass.set_bind_group(0, a, &[]);
            pass.set_pipeline(&self.cs_reset);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&self.cs_qreset);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(0, b, &[]);
            pass.set_pipeline(&self.cs_seed);
            { let g = (pc + 63) / 64; pass.dispatch_workgroups(g.min(32768), (g + 32767) / 32768, 1); }
        }
        for k in 0..=rounds {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cull_next"), timestamp_writes: None });
                pass.set_bind_group(0, a, &[]);
                pass.set_pipeline(&self.cs_next);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.q_ctl, 8, &self.q_disp, 0, 12);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cull_expand"), timestamp_writes: if k == rounds { self.gpu_timer.as_ref().and_then(|t| t.cull_last()) } else { None } });
            pass.set_bind_group(0, if k % 2 == 0 { a } else { b }, &[]);
            pass.set_pipeline(if k == rounds { &self.cs_drain } else { &self.cs_expand });
            pass.dispatch_workgroups_indirect(&self.q_disp, 0);
        }
    }

    /// Allocates the node queue buffers when the queue path is on (tiny placeholders otherwise).
    fn resize_queue(&mut self) {
        let mk = |device: &wgpu::Device, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("qnodes"),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        if !self.cull_queue {
            self.q_cap = 0;
            self.q_nodes = [mk(&self.device, 64), mk(&self.device, 64)];
            return;
        }
        let lim = (self.device.limits().max_storage_buffer_binding_size as u64 / 16).min(1 << 24) as u32;
        let cap = node_queue_capacity(self.mesh.patch_count, QUEUE_ROUNDS_MAX).min(lim) & !3;
        self.q_cap = cap;
        self.q_nodes = [mk(&self.device, cap as u64 * 16), mk(&self.device, cap as u64 * 16)];
    }

    fn rebuild_bgs(&mut self) {
        self.resize_queue();
        let (l2, hr) = alloc_phase2(&self.device, self.mesh.patch_count, self.mesh.list_cap, self.phase2);
        self.mesh.lists2 = l2;
        self.mesh.hz_rej = hr;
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
                wgpu::BindGroupEntry { binding: 9, resource: self.q_nodes[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: self.q_nodes[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: self.q_ctl.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: m.hz_rej.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: m.lists2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: self.args2_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: m.caps.as_entire_binding() },
            ],
        }));
        self.cull_bg_b = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull_bg_b"),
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
                wgpu::BindGroupEntry { binding: 9, resource: self.q_nodes[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: self.q_nodes[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: self.q_ctl.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: m.hz_rej.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: m.lists2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: self.args2_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: m.caps.as_entire_binding() },
            ],
        }));
        self.cull_bg2 = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull_bg2"),
            layout: &self.bgl_cull,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: m.verts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: m.quads.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m.pbs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: m.dmax.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: m.lists.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.args_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.hiz.all) },
                wgpu::BindGroupEntry { binding: 8, resource: m.cbs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: self.q_nodes[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: self.q_nodes[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: self.q_ctl.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: m.hz_rej.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: m.lists2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: self.args2_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: m.caps.as_entire_binding() },
            ],
        }));
        self.render_bg2 = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_bg2"),
            layout: &self.bgl_render,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: m.verts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: m.quads.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: m.disp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: m.lists2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: m.ptable.as_entire_binding() },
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
        let tw = tile_bytes(self.mesh.disp_res) as u64;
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
        let title_idle = "infinimesh  |  GPU-driven subdivision viewport";
        self.window.set_title(&format!("infinimesh  |  EXPORTING {} QUADS ...", total_nq));

        let d = self.mesh.disp_res as usize;
        let s = d + 1;
        let stride = (s * s + 1) & !1;
        let tw = tile_bytes(d as u32) as u64;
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
                "infinimesh  |  EXPORTING PART {}/{} ({} QUADS TOTAL) ...",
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
                r#"{{"asset":{{"version":"2.0","generator":"infinimesh"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"mode":4}}]}}],"buffers":[{{"byteLength":{bin_len}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{pb},"target":34962}},{{"buffer":0,"byteOffset":{pb},"byteLength":{pb},"target":34962}},{{"buffer":0,"byteOffset":{pb2},"byteLength":{idx_len},"target":34963}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{nv},"type":"VEC3","min":[{mnx},{mny},{mnz}],"max":[{mxx},{mxy},{mxz}]}},{{"bufferView":1,"componentType":5126,"count":{nv},"type":"VEC3"}},{{"bufferView":2,"componentType":5125,"count":{ni},"type":"SCALAR"}}]}}"#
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
        let title_idle = "infinimesh  |  GPU-driven subdivision viewport";
        self.window.set_title(&format!("infinimesh  |  EXPORTING FBX {} QUADS ...", total_nq));

        let d = self.mesh.disp_res as usize;
        let s = d + 1;
        let stride = (s * s + 1) & !1;
        let tw = tile_bytes(d as u32) as u64;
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
                "infinimesh  |  EXPORTING FBX PART {}/{} ({} QUADS TOTAL) ...",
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
                    FNode::new("Creator", vec![FP::S("infinimesh".to_string())], vec![]),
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
        let tw = tile_bytes(self.mesh.disp_res) as usize;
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
        self.world_origin = accumulate_origin(self.world_origin, shift);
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
        self.undo.clear();
        self.pending_undo.clear();
        self.pending_restore.clear();
    }

    fn undo(&mut self) {
        for (tile, slot) in self.undo.undo() {
            self.pending_restore.push((tile, slot));
        }
    }
    fn save_mpz(&mut self) {
        let tw = tile_bytes(self.mesh.disp_res) as u64;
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
                self.sage_caps_st.reset();
                self.world_origin = glam::DVec3::ZERO;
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
        unproject_depth(self.prev_vp, nx, ny, dv)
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
        let tw = tile_bytes(self.mesh.disp_res) as u64;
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
        self.sage_caps_st.reset();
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
            Action::ToggleCtrlV2 => self.ctrl_v2 = !self.ctrl_v2,
            Action::ToggleSageCaps => self.sage_caps_on = !self.sage_caps_on,
            Action::ToggleBlend025 => self.blend_low = !self.blend_low,
            Action::CycleSageMode => self.sage_mode = next_mode(self.sage_mode),
            Action::TogglePhase2 => {
                self.phase2 = !self.phase2;
                self.rebuild_bgs();
            }
            Action::ToggleCullQueue => {
                self.cull_queue = !self.cull_queue;
                self.rebuild_bgs();
            }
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


    fn read_disp_bytes(&self) -> Vec<u8> {
        let tw = tile_bytes(self.mesh.disp_res) as u64;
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

        if !self.deform_active && should_rebase(self.cam.target.length(), self.cam.dist) {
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
        if !(self.sculpt && self.left) && self.undo.in_stroke() {
            self.undo.end_stroke();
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
                    if let Some(slot) = self.undo.touch(tile) {
                        self.pending_undo.push((tile, slot));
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
            let old = self.lod_scale;
            self.lod_scale = if self.ctrl_v2 {
                match self.gpu_timer.as_ref().and_then(|t| t.last) {
                    Some((c, d)) => next_lod_scale_v2(old, dq, (c + d) as f32, &BudgetParams { gpu_ms_budget: GPU_MS_BUDGET, ..BudgetParams::DEFAULT }),
                    None => next_lod_scale_v2(old, dq, 0.0, &BudgetParams::DEFAULT),
                }
            } else {
                next_lod_scale(old, dq)
            };
            self.ctrl_dq = dq;
            self.ctrl_step = (self.lod_scale / old.max(1e-6)).ln().abs();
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
            cfg3: [self.mesh.list_cap as f32, TILE_LEVEL as f32, self.q_cap as f32, if self.phase2 { 1.0 } else { 0.0 }],
            vpr: [vx / w, vy / h, vw / w, vh / h],
            cfg4: cfg4_for(self.blend_low),
        };
        self.update_sage_caps(eye, vh);
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uni));
        if self.phase2 {
            // Phase 2 tests against the Hi-Z rebuilt from this frame: its view is this frame's, Hi-Z test forced on, no re-recording.
            let mut uni2 = uni;
            uni2.prev_vp = vp.to_cols_array_2d();
            uni2.proj = [p00, p11, p00, p11];
            uni2.cfg1[3] = 1.0;
            uni2.cfg3[3] = 0.0;
            self.queue.write_buffer(&self.uniform_buf2, 0, bytemuck::bytes_of(&uni2));
        }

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

        // HUD
        {
            let hw = vw_l.min(280.0);
            let x0 = vx_l;
            let y0 = vy_l;
            let hud_h = 297.0f32;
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
            ui.textc(px, y + 7.0, 10.0, &encode_hud_line(&self.pass_times), dim);
            y += 18.0;
            ui.textc(px, y + 7.0, 10.0, &gpu_hud_line(self.gpu_timer.as_ref().and_then(|t| t.last)), dim);
            y += 18.0;
            ui.textc(px, y + 7.0, 10.0, &sage_mode_hud_line(self.sage_mode), dim);
            y += 18.0;
            ui.textc(px, y + 7.0, 10.0, &self.sage_caps_st.hud(self.sage_caps_on, self.mesh.patch_count as usize), dim);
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
            y += 30.0;
            ui.toggle(ix, y, iwr, "Budget controller v2", self.ctrl_v2, Action::ToggleCtrlV2, accent);
            y += 30.0;
            ui.toggle(ix, y, iwr, "SAGE caps (Y)", self.sage_caps_on, Action::ToggleSageCaps, accent);
            y += 30.0;
            ui.toggle(ix, y, iwr, "Patch blend 0.25 (J)", self.blend_low, Action::ToggleBlend025, accent);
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
                    ("Dropped (list full)", st[STAT_BASE + 3] as u64, 0xd9534f),
                    ("Stack/queue full", st[STAT_BASE + 4] as u64, 0xd9534f),
                    ("Guard / rounds left", st[STAT_BASE + 5] as u64, 0xd9534f),
                ];
                let mut rows = rows.to_vec();
                if self.phase2 {
                    rows.push(("Phase 2 · Hi-Z rejected", self.phase2_stats[1] as u64, 0x5b6472u32));
                    rows.push(("Phase 2 · recovered tiles", self.phase2_stats[0] as u64, accent));
                }
                if self.ctrl_v2 {
                    rows.push(("Ctrl v2 · LOD scale x100", (self.lod_scale * 100.0) as u64, accent));
                    rows.push(("Ctrl v2 · drawn quads", self.ctrl_dq as u64, accent));
                    rows.push(("Ctrl v2 · scale step x1000 (pop proxy)", (self.ctrl_step * 1000.0) as u64, 0x5b6472u32));
                }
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
            ui.textc(30.0, 16.0, 12.0, "INFINIMESH", txt);
            let mut mx = 30.0 + ui.tw("INFINIMESH", 12.0) + 16.0;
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
        let mut pt = self.pass_times;
        if let Some(t) = self.gpu_timer.as_mut() {
            t.begin_frame();
        }

        if self.reset_sculpt {
            enc.clear_buffer(&self.mesh.disp, 0, None);
            enc.clear_buffer(&self.mesh.dmax, 0, None);
            self.reset_sculpt = false;
        }

        {
            let tw = tile_bytes(self.mesh.disp_res) as u64;
            for (tile, slot) in std::mem::take(&mut self.pending_restore) {
                enc.copy_buffer_to_buffer(&self.undo_buf, slot as u64 * tw, &self.mesh.disp, tile as u64 * tw, tw);
            }
            for (tile, slot) in std::mem::take(&mut self.pending_undo) {
                enc.copy_buffer_to_buffer(&self.mesh.disp, tile as u64 * tw, &self.undo_buf, slot as u64 * tw, tw);
            }
        }
        if brush_count > 0 {
            let bpr = (self.mesh.disp_res + 8) / 8;
            timed(&mut pt, PassId::Brush, || {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("brush"), timestamp_writes: None });
                pass.set_pipeline(&self.cs_brush);
                pass.set_bind_group(0, self.brush_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(brush_count, bpr * bpr, 1);
            });
        }

        timed(&mut pt, PassId::Cull, || {
            if self.cull_queue && self.q_cap > 0 {
                self.record_cull_queue(&mut enc, pc);
            } else {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cull"), timestamp_writes: self.gpu_timer.as_ref().and_then(|t| t.cull_only()) });
                pass.set_bind_group(0, self.cull_bg.as_ref().unwrap(), &[]);
                pass.set_pipeline(&self.cs_reset);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.cs_cull);
                { let g = (pc + 63) / 64; pass.dispatch_workgroups(g.min(32768), (g + 32767) / 32768, 1); }
            }
        });

        timed(&mut pt, PassId::Render, || {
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
                    timestamp_writes: self.gpu_timer.as_ref().and_then(|t| t.draw()),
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
        });

        if let Some(t) = self.gpu_timer.as_ref() {
            t.resolve(&mut enc);
        }
        timed(&mut pt, PassId::Hiz, || self.record_hiz(&mut enc));

        if self.phase2 {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("recull"), timestamp_writes: None });
                pass.set_bind_group(0, self.cull_bg2.as_ref().unwrap(), &[]);
                pass.set_pipeline(&self.cs_recull);
                { let g = (pc + 63) / 64; pass.dispatch_workgroups(g.min(32768), (g + 32767) / 32768, 1); }
            }
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("main_phase2"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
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
                pass.set_bind_group(0, self.render_bg2.as_ref().unwrap(), &[]);
                for l in 0..NL {
                    pass.set_bind_group(1, &self.level_bg, &[(l * 256) as u32]);
                    if l <= IDX_MAX {
                        pass.set_index_buffer(self.index_bufs[l].slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed_indirect(&self.args2_buf, (l * 20) as u64);
                    } else {
                        pass.draw_indirect(&self.args2_buf, (l * 20) as u64);
                    }
                }
            }
            timed(&mut pt, PassId::Hiz, || self.record_hiz(&mut enc));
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
            enc.copy_buffer_to_buffer(&self.args2_buf, (STAT_BASE as u64 + 2) * 4, &self.rb_buf, (ARGS_U32 * 4) as u64, 4);
            enc.copy_buffer_to_buffer(&self.q_ctl, 20, &self.rb_buf, ((ARGS_U32 + 1) * 4) as u64, 4);
        }
        self.pass_times = pt;
        self.queue.submit(Some(enc.finish()));
        if let Some(t) = self.gpu_timer.as_mut() {
            t.after_submit();
        }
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
        if let Some(t) = self.gpu_timer.as_mut() {
            t.collect();
        }
        if self.pick_pending && self.pick_ready.load(Ordering::SeqCst) {
            let dv = {
                let data = self.pick_buf.slice(..).get_mapped_range();
                f32::from_le_bytes([data[0], data[1], data[2], data[3]])
            };
            self.pick_buf.unmap();
            self.pick_pending = false;
            self.pick_ready.store(false, Ordering::SeqCst);
            let nx = (self.pick_px.0 + 0.5 - vx) / vw * 2.0 - 1.0;
            let ny = 1.0 - (self.pick_px.1 + 0.5 - vy) / vh * 2.0;
            self.pick_hit = unproject_depth(self.pick_vp, nx, ny, dv);
        }
        if self.rb_pending && self.rb_ready.load(Ordering::SeqCst) {
            {
                let data = self.rb_buf.slice(..).get_mapped_range();
                let v: &[u32] = bytemuck::cast_slice(&data[..]);
                self.stats.copy_from_slice(&v[..ARGS_U32]);
                self.phase2_stats = [v[ARGS_U32], v[ARGS_U32 + 1]];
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
                        .with_title("infinimesh  |  GPU-driven subdivision viewport")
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
                        KeyCode::KeyQ => s.apply(Action::ToggleCullQueue),
                        KeyCode::KeyP => s.apply(Action::TogglePhase2),
                        KeyCode::KeyW => s.apply(Action::ToggleWire),
                        KeyCode::KeyH => s.apply(Action::ToggleHeat),
                        KeyCode::KeyS => s.apply(Action::ToggleSculpt),
                        KeyCode::KeyG => s.apply(Action::ToggleDeform),
                        KeyCode::KeyD => s.apply(Action::ToggleNoise),
                        KeyCode::KeyV => s.apply(Action::ToggleVsync),
                        KeyCode::KeyK => s.apply(Action::ToggleCtrlV2),
                        KeyCode::KeyY => s.apply(Action::ToggleSageCaps),
                        KeyCode::KeyM => s.apply(Action::CycleSageMode),
                        KeyCode::KeyJ => s.apply(Action::ToggleBlend025),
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
                                s.left = true;
                            }
                        } else {
                            s.left = false;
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
                let tool = s.sculpt || s.deform;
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
            if s.sculpt_dirty && !s.left && s.next_tile > 0 && s.last_autosave.elapsed().as_secs() >= 60 {
                s.autosave();
            }
            if s.redraw > 0 || (s.sculpt && s.left) {
                el.set_control_flow(ControlFlow::Poll);
                s.window.request_redraw();
            } else {
                el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + std::time::Duration::from_millis(500)));
            }
        }
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if let Some(parsed) = bench::parse_bench_args(&argv) {
        let code = match parsed.and_then(|a| {
            REFINE_MIN.store(bench::BENCH_MIN_PATCHES, Ordering::Relaxed);
            let mesh = load_bench_model(&a.model)?;
            let csv = if a.caps { bench::run_caps_bench(&mesh, a.frames, a.budget, a.radius) } else { bench::run_bench_full(&mesh, a.frames, a.budget, a.radius, a.max_step) };
            match &a.out {
                Some(o) => std::fs::write(o, &csv).map_err(|e| format!("write {o}: {e}")),
                None => {
                    print!("{csv}");
                    Ok(())
                }
            }
        }) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e}");
                1
            }
        };
        std::process::exit(code);
    }
    let el = EventLoop::new().unwrap();
    el.set_control_flow(ControlFlow::Poll);
    let mut app = App { state: None, initial: std::env::args().nth(1) };
    el.run_app(&mut app).unwrap();
}

#[cfg(test)]
mod lod_scale_tests {
    use super::*;

    /// Toy load: drawn quads fall as 1/scale^2 (edge length in px shrinks with scale).
    fn load(scale: f32, base: f64) -> f64 {
        base / (scale as f64 * scale as f64)
    }

    #[test]
    fn converges_within_budget_band() {
        for base in [3.0e6, 5.0e7, 1.0e9] {
            let mut s = 1.0f32;
            for _ in 0..200 {
                s = next_lod_scale(s, load(s, base));
            }
            let q = load(s, base);
            assert!(q <= QUAD_BUDGET * 1.2 && q >= QUAD_BUDGET * 0.5, "base {base}: quads {q}");
        }
    }

    #[test]
    fn stable_inside_band() {
        let s = 7.0f32;
        assert_eq!(next_lod_scale(s, QUAD_BUDGET * 0.8), s);
        assert_eq!(next_lod_scale(s, QUAD_BUDGET), s);
    }

    #[test]
    fn clamps() {
        assert_eq!(next_lod_scale(1.0, 0.0), 1.0);
        assert_eq!(next_lod_scale(4096.0, 1e12), 4096.0);
    }

    #[test]
    fn direction_matches_load() {
        assert!(next_lod_scale(10.0, QUAD_BUDGET * 3.0) > 12.9);
        assert!(next_lod_scale(10.0, QUAD_BUDGET * 1.5) > 10.0);
        assert!(next_lod_scale(10.0, QUAD_BUDGET * 0.1) < 10.0);
    }
}

#[cfg(test)]
mod tile_error_tests {
    use super::*;

    #[test]
    fn error_quarters_per_level_step() {
        for l in 0..10 {
            let a = tile_error_px(1024.0, l, 24, 0.01);
            let b = tile_error_px(1024.0, l + 1, 24, 0.01);
            assert!(a > 0.0 && ((b / a) - 0.25).abs() < 1e-5, "level {l}: {a} {b}");
        }
    }

    #[test]
    fn zero_at_finest_flat_or_degenerate() {
        assert_eq!(tile_error_px(512.0, 24, 24, 0.5), 0.0);
        assert_eq!(tile_error_px(512.0, 30, 24, 0.5), 0.0);
        assert_eq!(tile_error_px(512.0, 3, 24, 0.0), 0.0);
        assert_eq!(tile_error_px(0.0, 3, 24, 0.5), 0.0);
        assert_eq!(tile_error_px(f32::NAN, 3, 24, 0.5), 0.0);
    }

    #[test]
    fn monotone_in_edge_length_and_curvature() {
        let mut prev = 0.0;
        for e in [1.0f32, 4.0, 16.0, 64.0, 256.0] {
            let v = tile_error_px(e, 2, 24, 0.02);
            assert!(v > prev);
            prev = v;
        }
        assert!(tile_error_px(64.0, 2, 24, 0.04) > tile_error_px(64.0, 2, 24, 0.02));
    }

    #[test]
    fn matches_lod_choice_scale() {
        // lv_of picks ceil(log2(edge/target)): the chosen level keeps segments <= target px, so error <= curv * target^2 / 8.
        let (edge, target, curv) = (300.0f32, 4.0f32, 0.01f32);
        let l = (edge / target).log2().ceil() as u32;
        assert!(tile_error_px(edge, l, 24, curv) <= curv * target * target * 0.125 + 1e-6);
    }
}

#[cfg(test)]
mod level_hysteresis_tests {
    use super::*;

    fn plain(w: f32, cap: u32) -> u32 {
        (w.max(0.0).ceil() as u32).min(cap)
    }

    #[test]
    fn band_zero_equals_plain_level() {
        for i in 0..400 {
            let w = i as f32 * 0.05;
            for prev in 0..24 {
                assert_eq!(level_with_hysteresis(prev, w, 0.0, 24), plain(w, 24), "w {w} prev {prev}");
            }
        }
    }

    #[test]
    fn oscillation_inside_band_never_flips() {
        let mut lv = 5;
        let mut flips = 0;
        for i in 0..200 {
            let w = 4.9 + if i % 2 == 0 { 0.2 } else { -0.2 }; // straddles the 5 -> 6 edge
            let n = level_with_hysteresis(lv, w, 0.3, 24);
            flips += (n != lv) as u32;
            lv = n;
        }
        assert_eq!(flips, 0);
        // without hysteresis the same input flips every frame
        let mut lp = 5;
        let mut f0 = 0;
        for i in 0..200 {
            let w = 4.9 + if i % 2 == 0 { 0.2 } else { -0.2 };
            let n = level_with_hysteresis(lp, w, 0.0, 24);
            f0 += (n != lp) as u32;
            lp = n;
        }
        assert!(f0 > 100);
    }

    #[test]
    fn jump_outside_band_flips_once_then_holds() {
        let mut lv = 5;
        lv = level_with_hysteresis(lv, 8.4, 0.3, 24);
        assert_eq!(lv, 9);
        for _ in 0..10 {
            assert_eq!(level_with_hysteresis(lv, 8.4, 0.3, 24), 9);
        }
    }

    #[test]
    fn shared_edge_same_inputs_same_level_and_cap_nan_safe() {
        for prev in 0..30 {
            for i in 0..100 {
                let w = i as f32 * 0.31;
                assert_eq!(level_with_hysteresis(prev, w, 0.25, 12), level_with_hysteresis(prev, w, 0.25, 12));
                assert!(level_with_hysteresis(prev, w, 0.25, 12) <= 12);
            }
        }
        assert_eq!(level_with_hysteresis(3, f32::NAN, 0.3, 24), 0);
        assert_eq!(level_with_hysteresis(0, -2.0, f32::NAN, 24), 0);
    }
}

#[cfg(test)]
mod pop_score_tests {
    use super::*;

    #[test]
    fn identical_frames_score_zero() {
        let l = [3u32, 5, 7, 7];
        assert_eq!(pop_score(&l, &l, &[10.0, 20.0, 30.0, 40.0]), 0.0);
        assert_eq!(pop_score(&[], &[], &[]), 0.0);
    }

    #[test]
    fn one_level_change_scores_its_area() {
        assert_eq!(pop_score(&[3, 5], &[4, 5], &[12.5, 99.0]), 12.5);
        assert_eq!(pop_score(&[4, 5], &[3, 5], &[12.5, 99.0]), 12.5);
        assert_eq!(pop_score(&[3], &[6], &[2.0]), 6.0);
    }

    #[test]
    fn order_independent() {
        let (p, c, a) = ([1u32, 4, 6, 2, 9], [2u32, 4, 3, 2, 8], [5.0f32, 7.0, 11.0, 13.0, 17.0]);
        let base = pop_score(&p, &c, &a);
        let idx = [3usize, 0, 4, 2, 1];
        let pp: Vec<u32> = idx.iter().map(|&i| p[i]).collect();
        let cc: Vec<u32> = idx.iter().map(|&i| c[i]).collect();
        let aa: Vec<f32> = idx.iter().map(|&i| a[i]).collect();
        assert_eq!(pop_score(&pp, &cc, &aa), base);
        assert_eq!(base, 5.0 + 33.0 + 17.0);
    }

    #[test]
    fn ignores_bad_areas_and_length_mismatch() {
        assert_eq!(pop_score(&[1, 1, 1], &[2, 2, 2], &[f32::NAN, -4.0, 3.0]), 3.0);
        assert_eq!(pop_score(&[1, 1, 1], &[2, 2], &[1.0, 1.0, 1.0]), 2.0);
    }
}

#[cfg(test)]
mod micro_raster_cost_tests {
    use super::*;

    const M: RasterCostModel = RasterCostModel::DEFAULT;

    #[test]
    fn wins_for_pixel_sized_quads_loses_for_big_ones() {
        for a in [0.5f32, 1.0, 2.0] {
            assert!(micro_raster_wins(a, 2.0e6, &M), "area {a}");
        }
        for a in [8.0f32, 16.0, 64.0] {
            assert!(!micro_raster_wins(a, 2.0e6, &M), "area {a}");
        }
    }

    #[test]
    fn single_crossover_monotone_in_quad_size() {
        let mut was_loss = false;
        let mut a = 1.0f32;
        while a < 200.0 {
            let w = micro_raster_wins(a, 1.0e6, &M);
            assert!(!(was_loss && w), "flipped back to a win at {a}");
            was_loss |= !w;
            a += 0.25;
        }
        assert!(was_loss);
    }

    #[test]
    fn few_quads_never_pay_the_fixed_cost() {
        assert!(!micro_raster_wins(1.0, 1000.0, &M));
        assert!(micro_raster_wins(1.0, 1.0e6, &M));
    }

    #[test]
    fn bad_inputs_do_not_win() {
        assert!(!micro_raster_wins(f32::NAN, 1.0e6, &M));
        assert!(!micro_raster_wins(0.0, 1.0e6, &M));
        assert!(!micro_raster_wins(1.0, f64::NAN, &M));
        assert!(!micro_raster_wins(1.0, -5.0, &M));
    }
}

#[cfg(test)]
mod budget_v2_tests {
    use super::*;

    const P: BudgetParams = BudgetParams::DEFAULT;

    fn load(scale: f32, base: f64) -> f64 {
        base / (scale as f64 * scale as f64)
    }

    fn frames_to_band(base: f64, v2: bool) -> usize {
        let mut s = 1.0f32;
        for i in 0..300 {
            let q = load(s, base);
            if q <= QUAD_BUDGET * 1.2 && q >= QUAD_BUDGET * 0.6 && i > 0 {
                return i;
            }
            s = if v2 { next_lod_scale_v2(s, q, 0.0, &P) } else { next_lod_scale(s, q) };
        }
        300
    }

    #[test]
    fn converges_in_fewer_frames_than_v1() {
        for base in [3.0e6, 5.0e7, 1.0e9] {
            let (a, b) = (frames_to_band(base, true), frames_to_band(base, false));
            assert!(a < b && a < 300, "base {base}: v2 {a} v1 {b}");
        }
    }

    #[test]
    fn per_frame_ratio_is_limited() {
        for (q, ms) in [(1e12, 0.0f32), (0.0, 0.0), (5e6, 0.0), (1.0, 1000.0)] {
            let n = next_lod_scale_v2(10.0, q, ms, &BudgetParams { gpu_ms_budget: 8.0, ..P });
            assert!(n <= 10.0 * P.max_coarsen + 1e-4 && n >= 10.0 * P.max_refine - 1e-4, "q {q}: {n}");
        }
    }

    #[test]
    fn stable_inside_band_and_clamps() {
        let s = 7.0f32;
        for r in [0.8, 0.9, 1.0] {
            assert_eq!(next_lod_scale_v2(s, QUAD_BUDGET * r, 0.0, &P), s);
        }
        assert_eq!(next_lod_scale_v2(1.0, 0.0, 0.0, &P), 1.0);
        assert_eq!(next_lod_scale_v2(4096.0, 1e12, 0.0, &P), 4096.0);
        assert_eq!(next_lod_scale_v2(3.0, f64::NAN, 0.0, &P), 3.0);
        assert!(next_lod_scale_v2(f32::NAN, 1e6, 0.0, &P).is_nan());
    }

    #[test]
    fn gpu_time_over_budget_coarsens_even_with_few_quads() {
        let p = BudgetParams { gpu_ms_budget: 8.0, ..P };
        assert!(next_lod_scale_v2(5.0, QUAD_BUDGET * 0.5, 16.0, &p) > 5.0);
        assert!(next_lod_scale_v2(5.0, QUAD_BUDGET * 0.5, 0.0, &p) < 5.0);
        assert!(next_lod_scale_v2(5.0, QUAD_BUDGET * 0.5, 16.0, &P) < 5.0, "gpu term off when budget is 0");
    }

    #[test]
    fn settles_when_the_load_model_is_off() {
        for exp in [1.5f64, 2.5] {
            let mut s = 1.0f32;
            let mut last = s;
            for _ in 0..300 {
                last = s;
                let q = 2.0e8 / (s as f64).powf(exp);
                s = next_lod_scale_v2(s, q, 0.0, &P);
            }
            assert!((s - last).abs() / s < 0.02, "exp {exp}: {last} -> {s}");
        }
    }
}

#[cfg(test)]
mod list_pack_tests {
    use super::*;

    #[test]
    fn round_trip_all_depths() {
        for depth in 0..=SHADER_MAX_LEVEL as u32 {
            let top = (1u64 << depth) - 1;
            for &pid in &[0u32, 1, 0x3FF_FFFF, 123_456] {
                for &(tx, ty) in &[(0, 0), (top, 0), (0, top), (top, top), (top / 3, top / 5)] {
                    let e = ListEntry { pid, edges: [0, 5, 10, 15], depth, tx, ty };
                    assert_eq!(unpack_list_entry(pack_list_entry(&e)), e, "depth {depth}");
                }
            }
        }
    }

    #[test]
    fn high_parts_round_trip() {
        let e = ListEntry { pid: 7, edges: [15; 4], depth: 40, tx: (255u64 << 32) | 0xFFFF_FFFF, ty: (170u64 << 32) | 12345 };
        assert_eq!(unpack_list_entry(pack_list_entry(&e)), e);
    }

    #[test]
    fn f32_tile_coordinates_exact_up_to_max_level() {
        let top = (1u64 << SHADER_MAX_LEVEL) - 1;
        assert_eq!(top as f32 as u64, top, "2^24-1 must be exact in f32");
        assert_eq!(((top + 1) as f32) as u64, top + 1);
    }

    #[test]
    fn wgsl_sources_keep_the_documented_shifts() {
        let cull = include_str!("cull.wgsl");
        let rend = include_str!("shader.wgsl");
        for t in ["<< 26u", "(d << 16u)", "<< 22u", "<< 27u", "(e1 << 4u)", "(e3 << 12u)"] {
            assert!(cull.contains(t), "cull.wgsl lost `{t}`");
        }
        for t in [">> 26u", ">> 16u) & 63u", ">> 22u) & 31u", ">> 27u", "0x3FFFFFFu"] {
            assert!(rend.contains(t), "shader.wgsl lost `{t}`");
        }
    }
}

#[cfg(test)]
mod undo_book_tests {
    use super::*;

    fn stroke(b: &mut UndoBook, tiles: &[u32]) {
        for &t in tiles {
            b.touch(t);
        }
        b.end_stroke();
    }

    fn all_slots(b: &UndoBook) -> Vec<u32> {
        let mut v: Vec<u32> = b.free.clone();
        v.extend(b.stack.iter().flatten().map(|&(_, s)| s));
        v.extend(b.stroke.iter().map(|&(_, s)| s));
        v.sort();
        v
    }

    #[test]
    fn tile_saved_once_per_stroke() {
        let mut b = UndoBook::new(8);
        assert!(b.touch(5).is_some());
        assert!(b.touch(5).is_none());
        b.end_stroke();
        assert!(b.touch(5).is_some());
    }

    #[test]
    fn oldest_stroke_evicted_when_slots_run_out() {
        let mut b = UndoBook::new(4);
        stroke(&mut b, &[1, 2]);
        stroke(&mut b, &[3, 4]);
        stroke(&mut b, &[5, 6]);
        assert_eq!(b.stack.len(), 2);
        let newest = b.undo();
        assert_eq!(newest.iter().map(|p| p.0).collect::<Vec<_>>(), vec![5, 6]);
        let next = b.undo();
        assert_eq!(next.iter().map(|p| p.0).collect::<Vec<_>>(), vec![3, 4]);
        assert!(b.undo().is_empty());
    }

    #[test]
    fn slots_are_never_lost_or_duplicated() {
        let mut b = UndoBook::new(16);
        for i in 0..200u32 {
            let tiles: Vec<u32> = (0..(i % 5 + 1)).map(|k| i * 7 + k).collect();
            stroke(&mut b, &tiles);
            if i % 3 == 0 {
                b.undo();
            }
            assert_eq!(all_slots(&b), (0..16).collect::<Vec<_>>(), "iteration {i}");
        }
        b.clear();
        assert_eq!(all_slots(&b), (0..16).collect::<Vec<_>>());
        assert!(b.stack.is_empty() && !b.in_stroke());
    }

    #[test]
    fn single_stroke_larger_than_pool_keeps_what_fits() {
        let mut b = UndoBook::new(3);
        let saved = (0..10u32).filter(|&t| b.touch(t).is_some()).count();
        assert_eq!(saved, 3);
        b.end_stroke();
        assert_eq!(b.undo().len(), 3);
    }
}

#[cfg(test)]
mod brush_border_tests {
    use super::*;

    #[test]
    fn border_taps_stay_on_the_edge() {
        let d = 16;
        for k in 1..d {
            for &(tx, ty) in &[(k, 0), (k, d), (0, k), (d, k)] {
                for (x, y) in smooth_taps(tx, ty, d) {
                    assert!((x == 0 || x == d) && tx == x || (y == 0 || y == d) && ty == y, "tap ({x},{y}) left the edge of ({tx},{ty})");
                    assert!(x == tx || y == ty);
                }
            }
        }
    }

    #[test]
    fn corners_are_not_smoothed() {
        for &(tx, ty) in &[(0, 0), (8, 0), (0, 8), (8, 8)] {
            assert!(smooth_taps(tx, ty, 8).is_empty());
        }
    }

    #[test]
    fn neighbour_sees_the_same_taps_along_a_shared_edge() {
        // Neighbour patch indexes the shared edge reversed (k -> d-k); the tap sets must match as positions along the edge.
        let d = 32;
        for k in 1..d {
            let mut a: Vec<u32> = smooth_taps(k, 0, d).iter().map(|t| t.0).collect();
            let mut b: Vec<u32> = smooth_taps(d - k, 0, d).iter().map(|t| d - t.0).collect();
            a.sort();
            b.sort();
            assert_eq!(a, b, "edge position {k}");
        }
    }

    #[test]
    fn interior_uses_four_taps() {
        assert_eq!(smooth_taps(3, 4, 8).len(), 4);
    }

    #[test]
    fn brush_shader_keeps_the_border_rule() {
        let b = include_str!("brush.wgsl");
        assert!(b.contains("on_x && on_y") && b.contains("else if (on_y)") && b.contains("else if (on_x)"));
    }
}

#[cfg(test)]
mod rebase_policy_tests {
    use super::*;

    #[test]
    fn never_when_zoomed_out() {
        assert!(!should_rebase(100.0, 0.5));
        assert!(!should_rebase(100.0, 3.0));
    }

    #[test]
    fn never_at_origin() {
        assert!(!should_rebase(0.0, 1e-9));
    }

    #[test]
    fn rebases_when_target_far_relative_to_dist() {
        assert!(should_rebase(1.0, 0.1));
        assert!(should_rebase(1e-6, 1e-9));
        assert!(!should_rebase(0.7, 0.1));
    }

    #[test]
    fn monotone_in_dist() {
        // For a fixed target, once rebasing triggers at some distance it keeps triggering when closer.
        let mut triggered = false;
        for i in 0..60 {
            let dist = 0.49 * 0.5f64.powi(i);
            let r = should_rebase(1.0, dist);
            if triggered {
                assert!(r, "dist {dist}");
            }
            triggered |= r;
        }
        assert!(triggered);
        assert!(should_rebase(1.0, 1e-20));
    }
}

#[cfg(test)]
mod camera_tests {
    use super::*;

    fn cam(yaw: f32, pitch: f32, dist: f64) -> Camera {
        Camera { target: Vec3::ZERO, yaw, pitch, dist }
    }

    #[test]
    fn basis_is_orthonormal_over_pitch_range() {
        for yi in 0..12 {
            for pi in 0..=31 {
                let pitch = -1.55 + pi as f32 * (3.1 / 31.0);
                let c = cam(yi as f32 * 0.55, pitch, 1.0);
                let (r, u) = c.basis();
                let f = -c.dir();
                assert!(r.is_finite() && u.is_finite(), "pitch {pitch}");
                assert!((r.length() - 1.0).abs() < 1e-4 && (u.length() - 1.0).abs() < 1e-4);
                assert!(r.dot(u).abs() < 1e-3 && r.dot(f).abs() < 1e-3 && u.dot(f).abs() < 1e-3, "pitch {pitch}");
            }
        }
    }

    #[test]
    fn eye_distance_matches_dist() {
        for e in -12..=1 {
            let d = 10f64.powi(e);
            let c = cam(0.6, 0.35, d);
            let got = c.eye().length() as f64;
            assert!((got - d).abs() <= d * 1e-5, "dist {d}: {got}");
        }
    }

    #[test]
    fn dir_is_unit() {
        for pitch in [-1.55f32, 0.0, 0.35, 1.55] {
            assert!((cam(2.0, pitch, 1.0).dir().length() - 1.0).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod origin_tests {
    use super::*;

    #[test]
    fn f64_accumulation_is_exact_where_f32_drifts() {
        let shift = Vec3::new(0.1, -0.2, 0.3);
        let mut o = glam::DVec3::ZERO;
        let mut f = Vec3::ZERO;
        for _ in 0..10_000 {
            o = accumulate_origin(o, shift);
            f += shift;
        }
        let exact = shift.as_dvec3() * 10_000.0;
        assert!((o - exact).length() < 1e-9);
        assert!((f.as_dvec3() - exact).length() > 1e-6, "f32 sum should drift");
    }

    #[test]
    fn opposite_shifts_cancel() {
        let s = Vec3::new(3.7, 1.1, -9.9);
        assert_eq!(accumulate_origin(accumulate_origin(glam::DVec3::ZERO, s), -s), glam::DVec3::ZERO);
    }
}

#[cfg(test)]
mod tile_size_tests {
    use super::*;

    #[test]
    fn matches_old_formula() {
        for d in [1u32, 2, 3, 7, 8, 63, 128, 255, 256, 257] {
            assert_eq!(tile_bytes(d), (((d + 1) * (d + 1) + 1) / 2 * 4) as u64, "d {d}");
        }
    }

    #[test]
    fn multiple_of_four_and_holds_all_texels() {
        for d in 1..300u32 {
            let b = tile_bytes(d);
            assert_eq!(b % 4, 0);
            assert!(b >= ((d + 1) * (d + 1)) as u64 * 2);
        }
    }

    #[test]
    fn brush_shader_uses_even_stride() {
        assert!(include_str!("brush.wgsl").contains("(texels + 1u) & ~1u"));
    }
}

#[cfg(test)]
mod max_tiles_tests {
    use super::*;

    #[test]
    fn about_8k_tiles_per_gib_at_d256() {
        let n = max_tiles_for(1024 << 20, tile_bytes(256), 1_000_000);
        assert!((8000..8300).contains(&n), "{n}");
    }

    #[test]
    fn capped_by_patch_count_and_never_zero() {
        assert_eq!(max_tiles_for(1 << 30, tile_bytes(256), 100), 100);
        assert_eq!(max_tiles_for(0, tile_bytes(256), 100), 1);
        assert_eq!(max_tiles_for(1 << 30, tile_bytes(256), 0), 1);
    }
}

#[cfg(test)]
mod name_tests {
    #[test]
    fn no_old_product_name_in_source() {
        let src = include_str!("main.rs");
        let end = src.find(concat!("mod name", "_tests")).unwrap();
        let old = ["mega", "poly"].join("-");
        for (i, line) in src[..end].lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            assert!(!line.to_lowercase().contains(&old), "line {}: old product name", i + 1);
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    fn block<'a>(src: &'a str, head: &str) -> &'a str {
        let i = src.find(head).unwrap_or_else(|| panic!("missing {head}"));
        let rest = &src[i + head.len()..];
        &rest[..rest.find('}').unwrap()]
    }

    fn rust_fields(src: &str) -> Vec<(String, usize)> {
        block(src, "struct Uniforms {")
            .lines()
            .filter_map(|l| {
                let l = l.trim().trim_end_matches(',');
                let (name, ty) = l.split_once(':')?;
                let ty = ty.trim();
                let floats = if ty == "[[f32; 4]; 4]" {
                    16
                } else if let Some(n) = ty.strip_prefix("[[f32; 4]; ").and_then(|t| t.strip_suffix(']')) {
                    4 * n.parse::<usize>().unwrap()
                } else if ty == "[f32; 4]" {
                    4
                } else {
                    panic!("unhandled Rust type {ty}")
                };
                Some((name.trim().to_string(), floats))
            })
            .collect()
    }

    fn wgsl_fields(src: &str) -> Vec<(String, usize)> {
        block(src, "struct U {")
            .lines()
            .filter_map(|l| {
                let l = l.trim().trim_end_matches(',');
                let (name, ty) = l.split_once(':')?;
                let ty = ty.trim();
                let floats = if ty == "mat4x4<f32>" {
                    16
                } else if ty == "vec4<f32>" {
                    4
                } else if let Some(n) = ty.strip_prefix("array<vec4<f32>, ").and_then(|t| t.strip_suffix('>')) {
                    4 * n.parse::<usize>().unwrap()
                } else {
                    panic!("unhandled WGSL type {ty}")
                };
                Some((name.trim().to_string(), floats))
            })
            .collect()
    }

    #[test]
    fn uniforms_match_wgsl_struct_u() {
        let r = rust_fields(include_str!("main.rs"));
        let w = wgsl_fields(include_str!("common.wgsl"));
        assert_eq!(r.len(), w.len(), "field count: rust {r:?} wgsl {w:?}");
        for (a, b) in r.iter().zip(w.iter()) {
            assert_eq!(a, b, "Uniforms field mismatch");
        }
        let total: usize = r.iter().map(|f| f.1).sum();
        assert_eq!(std::mem::size_of::<Uniforms>(), total * 4);
        assert_eq!(std::mem::size_of::<Uniforms>() % 16, 0);
    }

    fn wgsl_const(src: &str, name: &str) -> usize {
        let key = format!("const {name}: u32 = ");
        let i = src.find(&key).unwrap_or_else(|| panic!("missing {name}")) + key.len();
        let rest = &src[i..];
        rest[..rest.find('u').unwrap()].trim().parse().unwrap()
    }

    #[test]
    fn indirect_args_constants_agree() {
        let cull = include_str!("cull.wgsl");
        assert_eq!(wgsl_const(cull, "NL"), NL, "NL");
        assert_eq!(wgsl_const(cull, "STAT"), STAT_BASE, "STAT");
        assert!(ARGS_U32 >= NL * 5, "args too small for {NL} levels");
        assert!(ARGS_U32 >= STAT_BASE + 6, "args too small for 6 stat counters");
        assert!(STAT_BASE >= NL * 5, "stats overlap draw args");
    }
}

#[cfg(test)]
mod node_queue_tests {
    use super::*;

    #[test]
    fn node_pack_roundtrip() {
        for depth in 0..=SHADER_MAX_LEVEL as u32 {
            let top = (1u64 << depth) - 1;
            for &(tx, ty) in &[(0, 0), (top, 0), (0, top), (top, top), (top / 3, top / 5)] {
                let n = CullNode { d: depth, tx, ty };
                assert_eq!(unpack_node(pack_node(&n)), n, "depth {depth}");
            }
        }
        let n = CullNode { d: 40, tx: (0xFFFFu64 << 32) | 0xFFFF_FFFF, ty: (0x1234u64 << 32) | 99 };
        assert_eq!(unpack_node(pack_node(&n)), n);
    }

    #[test]
    fn node_children_match_reference() {
        for depth in 0..SHADER_MAX_LEVEL as u32 {
            let top = (1u64 << depth) - 1;
            for &(tx, ty) in &[(0, 0), (top, 0), (0, top), (top, top), (top / 3, top / 5)] {
                let n = CullNode { d: depth, tx, ty };
                let kids = node_children_packed(pack_node(&n));
                for (i, k) in kids.iter().enumerate() {
                    let want = CullNode { d: depth + 1, tx: tx * 2 + (i as u64 & 1), ty: ty * 2 + (i as u64 >> 1) };
                    assert_eq!(unpack_node(*k), want, "depth {depth} child {i}");
                }
            }
        }
    }

    #[test]
    fn node_queue_capacity_monotonic() {
        let mut last = 0;
        for pc in [0u32, 1, 100, 10_000, 240_000, 5_000_000, u32::MAX] {
            let c = node_queue_capacity(pc, 10);
            assert!(c >= last && (1024..=1 << 24).contains(&c));
            last = c;
        }
        let mut last = 0;
        for r in 0..=40 {
            let c = node_queue_capacity(240_000, r);
            assert!(c >= last);
            last = c;
        }
    }

    #[test]
    fn wgsl_stack_push_keeps_the_documented_shifts() {
        let cull = include_str!("cull.wgsl");
        for t in ["txl << 1u", "(txh << 1u) | (txl >> 31u)", "cxh | (cyh << 16u)", "node.w & 0xFFFFu", "node.w >> 16u"] {
            assert!(cull.contains(t), "cull.wgsl lost `{t}`");
        }
    }
}

/// CPU model of the cull quadtree traversal: the per-thread DFS with a bounded stack (today's cull.wgsl) against the
/// level-by-level node queue (docs/DECISIONS.md). `want_split` stands in for the `edge_n`/`lod` decision.
#[cfg(test)]
mod cull_model_tests {
    use super::*;

    type Tile = (u32, u32, u64, u64); // (pid, depth, tx, ty)

    fn kids(n: &CullNode) -> [CullNode; 4] {
        let c = node_children_packed(pack_node(n));
        [unpack_node(c[0]), unpack_node(c[1]), unpack_node(c[2]), unpack_node(c[3])]
    }

    fn tile(pid: u32, n: &CullNode) -> Tile {
        (pid, n.d, n.tx, n.ty)
    }

    /// DFS exactly like the shader loop: split only if 4 children fit on the stack, otherwise emit the node.
    fn dfs(pids: &[u32], split: &dyn Fn(u32, &CullNode) -> bool, stack_cap: usize) -> Vec<Tile> {
        let mut out = Vec::new();
        for &pid in pids {
            let mut stack = vec![CullNode { d: 0, tx: 0, ty: 0 }];
            while let Some(n) = stack.pop() {
                if split(pid, &n) && stack.len() + 4 <= stack_cap {
                    stack.extend(kids(&n));
                } else {
                    out.push(tile(pid, &n));
                }
            }
        }
        out.sort();
        out
    }

    /// Round-based expansion: one round per depth, nodes that do not fit in the next buffer are emitted, leftovers after the last round too.
    fn queue(pids: &[u32], split: &dyn Fn(u32, &CullNode) -> bool, cap: usize, rounds: u32) -> Vec<Tile> {
        let mut out = Vec::new();
        let mut cur: Vec<(u32, CullNode)> = pids.iter().map(|&p| (p, CullNode { d: 0, tx: 0, ty: 0 })).collect();
        for _ in 0..rounds {
            let mut next = Vec::new();
            for (pid, n) in cur {
                if split(pid, &n) && next.len() + 4 <= cap {
                    next.extend(kids(&n).map(|k| (pid, k)));
                } else {
                    out.push(tile(pid, &n));
                }
            }
            cur = next;
        }
        out.extend(cur.iter().map(|(p, n)| tile(*p, n)));
        out.sort();
        out
    }

    /// Area of all tiles in units of the deepest tile; equals 4^maxd per root when the tiles partition the patch.
    fn covered(tiles: &[Tile], pids: usize, maxd: u32) -> u128 {
        assert!(!tiles.is_empty() && pids > 0);
        tiles.iter().map(|t| 4u128.pow(maxd - t.1)).sum::<u128>() / pids as u128
    }

    fn hash_split(pid: u32, n: &CullNode) -> bool {
        let h = (pid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ n.tx.wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ n.ty.wrapping_mul(0x1656_67B1_9E37_79F9) ^ n.d as u64;
        n.d < 8 && (n.d < 2 || (h >> 7) % 3 != 0)
    }

    /// LOD-like oracle: refine near a focus point, coarser away from it.
    fn focus_split(_pid: u32, n: &CullNode) -> bool {
        let k = (1u64 << n.d) as f64;
        let (cx, cy) = ((n.tx as f64 + 0.5) / k, (n.ty as f64 + 0.5) / k);
        let dist = (cx - 0.3).abs().max((cy - 0.7).abs());
        n.d < 12 && dist < 2.5 / k
    }

    #[test]
    fn dfs_equals_queue_tiles() {
        let pids = [0u32, 7, 123_456];
        let oracles: [&dyn Fn(u32, &CullNode) -> bool; 2] = [&hash_split, &focus_split];
        for split in oracles {
            let a = dfs(&pids, split, 128);
            let b = queue(&pids, split, usize::MAX, 25);
            assert_eq!(a, b);
            assert!(a.len() > pids.len(), "oracle never split");
        }
    }

    #[test]
    fn queue_overflow_keeps_coverage() {
        let pids = [1u32, 2, 3];
        let oracles: [&dyn Fn(u32, &CullNode) -> bool; 2] = [&hash_split, &focus_split];
        for split in oracles {
            let full = queue(&pids, split, usize::MAX, 25);
            for cap in [4usize, 8, 16, 100] {
                let q = queue(&pids, split, cap, 25);
                assert_eq!(covered(&q, pids.len(), 12), 4u128.pow(12), "cap {cap}");
                assert!(q.len() <= full.len(), "overflow may only coarsen, cap {cap}");
            }
            for rounds in [1u32, 3, 6] {
                let q = queue(&pids, split, usize::MAX, rounds);
                assert_eq!(covered(&q, pids.len(), 12), 4u128.pow(12), "rounds {rounds}");
                assert!(q.iter().all(|t| t.1 <= rounds), "rounds {rounds} bound the depth");
            }
            let d = dfs(&pids, split, 4);
            assert_eq!(covered(&d, pids.len(), 12), 4u128.pow(12), "tiny dfs stack");
        }
    }

    #[test]
    fn real_depth_never_overflows_the_shader_stack() {
        // Each split nets +3 stack entries; the shader splits at most lmax - TILE_LEVEL times, so 3 * levels + 1 <= 128.
        let levels = SHADER_MAX_LEVEL - TILE_LEVEL;
        assert!(3 * levels + 1 <= 128, "stack bound {}", 3 * levels + 1);
    }
}

#[cfg(test)]
mod queue_wiring_tests {
    use super::*;

    #[test]
    fn queue_rounds_follow_lmax() {
        assert_eq!(queue_rounds(0), 1);
        assert_eq!(queue_rounds(TILE_LEVEL), 1);
        assert_eq!(queue_rounds(TILE_LEVEL + 3), 4);
        assert_eq!(queue_rounds(99), QUEUE_ROUNDS_MAX);
        assert_eq!(QUEUE_ROUNDS_MAX as usize, SHADER_MAX_LEVEL - TILE_LEVEL + 1);
    }

    #[test]
    fn phase2_sizes_cover_zero_and_large_patch_counts() {
        assert_eq!(phase2_sizes(0, 0, true), (16, 16), "empty mesh keeps valid non-zero buffers");
        assert_eq!(phase2_sizes(1_000_000, 1 << 20, false), (16, 16), "disabled costs nothing");
        let (l, r) = phase2_sizes(0, LIST_CAP, true);
        assert_eq!((l, r), (NL as u64 * LIST_CAP as u64 * 16, 16));
        let (l, r) = phase2_sizes(u32::MAX, u32::MAX, true);
        assert_eq!(l, NL as u64 * u32::MAX as u64 * 16, "no u32 overflow for huge counts");
        assert_eq!(r, u32::MAX as u64 * 4);
    }

    #[test]
    fn page_entry_roundtrips_and_keeps_no_tile_free() {
        for level in 0..=7u32 {
            for &slot in &[0u32, 1, 8191, PAGE_SLOT_MAX] {
                for &flags in &[0u32, 1, 31] {
                    let e = PageEntry { slot, level, flags };
                    let w = e.pack().unwrap();
                    assert_ne!(w, NO_TILE);
                    assert_eq!(PageEntry::unpack(w), Some(e));
                }
            }
        }
        assert_eq!(PageEntry::unpack(NO_TILE), None);
        assert_eq!(PageEntry { slot: 0, level: 3, flags: 0 }.res(), 256);
        assert_eq!(PageEntry { slot: 0, level: 0, flags: 0 }.res(), 32);
    }

    #[test]
    fn page_entry_rejects_overflowing_fields() {
        assert_eq!(PageEntry { slot: PAGE_SLOT_MAX + 1, level: 0, flags: 0 }.pack(), None);
        assert_eq!(PageEntry { slot: 0, level: 8, flags: 0 }.pack(), None);
        assert_eq!(PageEntry { slot: 0, level: 0, flags: 32 }.pack(), None);
    }

    #[test]
    fn tile_pool_sizing_per_resolution() {
        assert_eq!(tile_bytes_for_res(256), tile_bytes(256));
        assert_eq!(pool_capacity(0, 256), 0);
        let b = 1u64 << 30;
        let c256 = pool_capacity(b, 256) as u64;
        let c128 = pool_capacity(b, 128) as u64;
        let c32 = pool_capacity(b, 32) as u64;
        assert!(c128 > 3 * c256 && c128 < 5 * c256, "halving the resolution gives about 4x tiles ((d+1)^2 texels)");
        assert!(c32 > 50 * c256);
        assert_eq!(pool_capacity(u64::MAX, 32), u32::MAX);
        assert_eq!(mix_bytes(&[]), 0);
        assert_eq!(mix_bytes(&[(256, 2), (128, 4)]), 2 * tile_bytes(256) + 4 * tile_bytes(128));
        assert!(mix_bytes(&[(256, 1)]) <= b);
    }

    #[test]
    fn resample_double_keeps_constants_borders_and_ramps() {
        let r = 4usize;
        let n = r + 1;
        let m = 2 * r + 1;
        let c = resample_double(&vec![0.5; n * n], r);
        assert!(c.len() == m * m && c.iter().all(|&v| v == 0.5));
        let f = |x: f32, y: f32| 0.25 + 2.0 * x - 3.0 * y + 1.5 * x * y;
        let mut src = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                src[j * n + i] = f(i as f32, j as f32);
            }
        }
        let o = resample_double(&src, r);
        for j in 0..m {
            for i in 0..m {
                let want = f(i as f32 * 0.5, j as f32 * 0.5);
                assert!((o[j * m + i] - want).abs() < 1e-4, "({i},{j})");
            }
        }
        for k in 0..n {
            assert_eq!(o[(2 * k) * m], src[k * n], "left border");
            assert_eq!(o[(2 * k) * m + 2 * r], src[k * n + r], "right border");
            assert_eq!(o[2 * k], src[k], "top border");
            assert_eq!(o[2 * r * m + 2 * k], src[r * n + k], "bottom border");
        }
    }

    #[test]
    fn tile_lru_orders_by_age_and_respects_pins() {
        let mut l = TileLru::default();
        assert!(l.evict_candidates(4).is_empty());
        l.touch(7, 10);
        l.touch(3, 5);
        l.touch(9, 5);
        assert_eq!(l.evict_candidates(2), vec![3, 9], "oldest first, ties by index");
        l.touch(3, 20);
        assert_eq!(l.evict_candidates(3), vec![9, 7, 3], "touch refreshes");
        l.touch(3, 1);
        assert_eq!(l.evict_candidates(3), vec![9, 7, 3], "touch never makes a tile older");
        l.set_pinned(9, true);
        assert_eq!(l.evict_candidates(3), vec![7, 3], "pinned tiles are never candidates");
        l.set_pinned(7, true);
        l.set_pinned(3, true);
        assert!(l.evict_candidates(3).is_empty());
        l.set_pinned(9, false);
        l.remove(9);
        assert!(l.evict_candidates(3).is_empty());
    }

    #[test]
    fn unproject_depth_inverts_the_reverse_z_projection() {
        let view = Mat4::look_at_rh(Vec3::new(0.3, 0.2, 0.0), Vec3::new(0.3, 0.2, -1.0), Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(1.0, 1.5, 0.1);
        let vp = proj * view;
        for &z in &[1.0f32, 10.0, 1.0e4] {
            let w = Vec3::new(0.3 + 0.2 * z, 0.2 - 0.1 * z, -z);
            let c = vp * w.extend(1.0);
            let (nx, ny, d) = (c.x / c.w, c.y / c.w, c.z / c.w);
            let back = unproject_depth(vp, nx, ny, d).unwrap();
            assert!((back - w).length() <= 1e-3 * z.max(1.0), "z={z}: {back:?} vs {w:?}");
        }
        assert_eq!(unproject_depth(vp, 0.0, 0.0, 0.0), None);
        assert_eq!(unproject_depth(vp, 0.0, 0.0, -1.0), None);
    }

    #[test]
    fn pick_id_roundtrips_extremes_and_none_is_distinct() {
        let max = PickId { pid: (1 << 26) - 1, level: 24, tx: (1 << 24) - 1, ty: (1 << 24) - 1, u8_: 255, v8: 255 };
        let w = max.pack().unwrap();
        assert_ne!(w[0], u32::MAX, "no real record may look like PICK_NONE");
        assert_eq!(PickId::unpack(w), Some(max));
        let zero = PickId { pid: 0, level: 0, tx: 0, ty: 0, u8_: 0, v8: 0 };
        assert_eq!(PickId::unpack(zero.pack().unwrap()), Some(zero));
        assert_eq!(PickId::unpack(PICK_NONE), None);
        assert_eq!(PickId { pid: 1 << 26, ..zero }.pack(), None);
        assert_eq!(PickId { level: 25, ..zero }.pack(), None);
        assert_eq!(PickId { tx: 1 << 24, ..zero }.pack(), None);
        assert_eq!(PickId { v8: 256, ..zero }.pack(), None);
    }

    #[test]
    fn pick_uv_quantisation_error_is_within_one_step() {
        for i in 0..=1000 {
            let x = i as f32 / 1000.0;
            let back = PickId::quantise(x) as f32 / 255.0;
            assert!((back - x).abs() <= 0.5 / 255.0 + 1e-6, "{x}");
        }
        assert_eq!(PickId::quantise(-1.0), 0);
        assert_eq!(PickId::quantise(2.0), 255);
    }

    #[test]
    fn dirty_blocks_mark_rects_and_clamp() {
        let mut b = DirtyBlocks::new(256);
        assert_eq!(b.n, 17, "257 texels in 16-texel blocks");
        assert_eq!(b.count(), 0);
        b.mark_rect(5, 5, 5, 5);
        assert_eq!(b.iter().collect::<Vec<_>>(), vec![(0, 0)]);
        b.mark_rect(15, 15, 16, 16);
        assert_eq!(b.count(), 4, "rect across block edges touches 2x2 blocks (one already set)");
        let mut c = DirtyBlocks::new(256);
        c.mark_rect(250, 250, 9999, 9999);
        assert_eq!(c.iter().collect::<Vec<_>>(), vec![(15, 15), (16, 15), (15, 16), (16, 16)]);
        c.mark_rect(300, 0, 400, 5);
        c.mark_rect(10, 10, 3, 3);
        assert_eq!(c.count(), 4, "outside or inverted rects mark nothing");
        let mut d = DirtyBlocks::new(15);
        d.mark_rect(0, 0, 15, 15);
        assert_eq!((d.n, d.count()), (1, 1));
    }

    #[test]
    fn dirty_word_spans_cover_dirty_texels_inside_the_tile() {
        let d = 40u32;
        let s = d + 1;
        let tile_words = ((s * s + 1) & !1) / 2;
        assert!(dirty_word_spans(&DirtyBlocks::new(d)).is_empty());
        let mut b = DirtyBlocks::new(d);
        b.mark_rect(17, 3, 20, 5);
        b.mark_rect(d, d, d, d);
        let spans = dirty_word_spans(&b);
        let covered = |w: u32| spans.iter().any(|&(o, n)| w >= o && w < o + n);
        for (bx, by) in b.iter() {
            for y in by * DIRTY_BLOCK..=((by + 1) * DIRTY_BLOCK - 1).min(d) {
                for x in bx * DIRTY_BLOCK..=((bx + 1) * DIRTY_BLOCK - 1).min(d) {
                    assert!(covered((y * s + x) / 2), "texel ({x},{y})");
                }
            }
        }
        assert!(spans.iter().all(|&(o, n)| n > 0 && o + n <= tile_words), "spans stay in the tile");
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "sorted and merged");
        let total: u32 = spans.iter().map(|x| x.1).sum();
        assert!(total <= tile_words);
        let mut all = DirtyBlocks::new(d);
        all.mark_rect(0, 0, d, d);
        assert_eq!(dirty_word_spans(&all), vec![(0, tile_words)], "everything dirty merges to the whole tile");
    }

    #[test]
    fn dirty_word_spans_handle_odd_start_alignment() {
        let d = 32u32; // stride 33 is odd, so odd rows start on the second half of a word
        let mut b = DirtyBlocks::new(d);
        b.mark_rect(0, 1, 0, 1);
        let spans = dirty_word_spans(&b);
        let first = 33 / 2;
        assert!(spans.iter().any(|&(o, n)| o <= first && first < o + n), "word holding texel (0,1) is covered");
    }

    #[test]
    fn journal_book_respects_budget_and_order() {
        let mut j = JournalBook::new(100); // 25 words
        assert_eq!(j.add(1, vec![(0, 10)]), Some(0));
        assert_eq!(j.add(2, vec![(5, 5)]), Some(40));
        j.end_stroke();
        assert_eq!(j.add(3, vec![(0, 10)]), Some(60));
        j.end_stroke();
        assert_eq!(j.used, 100);
        // a new stroke needing 40 bytes evicts the oldest stroke (60 bytes) first
        assert!(j.add(4, vec![(0, 10)]).is_some());
        assert!(j.used <= 100);
        assert_eq!(j.stack.len(), 1, "oldest stroke evicted");
        j.end_stroke();
        let newest = j.undo();
        assert_eq!(newest.len(), 1);
        assert_eq!(newest[0].tile, 4);
        let older = j.undo();
        assert_eq!(older[0].tile, 3);
        assert!(j.undo().is_empty());
        assert_eq!(j.used, 0);
    }

    #[test]
    fn journal_book_refuses_a_stroke_larger_than_the_budget() {
        let mut j = JournalBook::new(64);
        assert!(j.add(1, vec![(0, 10)]).is_some());
        assert_eq!(j.add(2, vec![(0, 10)]), None, "40 + 40 bytes in one stroke exceeds 64");
        assert_eq!(j.stroke.len(), 1, "refused add records nothing");
        let mut k = JournalBook::new(64);
        assert_eq!(k.add(1, vec![(0, 17)]), None, "single entry bigger than budget");
        assert_eq!(JournalBook::new(8).undo(), vec![]);
        let mut e = JournalBook::new(100);
        e.end_stroke();
        assert!(e.undo().is_empty(), "empty strokes are not pushed");
    }

    #[test]
    fn journal_book_keeps_the_newest_stroke_when_it_fits_alone() {
        let mut j = JournalBook::new(100);
        for t in 0..10 {
            assert!(j.add(t, vec![(0, 20)]).is_some(), "stroke {t}");
            j.end_stroke();
        }
        assert_eq!(j.undo()[0].tile, 9);
        assert!(j.used <= 100);
    }

    #[test]
    fn queue_bindings_match_the_shader() {
        let cull = include_str!("cull.wgsl");
        for b in ["@binding(9) var<storage, read> nodes_in", "@binding(10) var<storage, read_write> nodes_out", "@binding(11) var<storage, read_write> qctl", "@binding(12) var<storage, read_write> hz_rej"] {
            assert!(cull.contains(b), "cull.wgsl lost `{b}`");
        }
        assert!(cull.contains("const Q_DISPATCH: u32 = 2u;"), "copy offset 8 bytes in record_cull_queue");
    }
}

#[cfg(test)]
mod hiz_model_tests {
    use super::*;

    #[test]
    fn hiz_mip_monotonic() {
        let mut last = 0;
        for w in [0.0f32, 0.5, 1.0, 2.0, 3.0, 8.0, 100.0, 5000.0] {
            let m = hiz_mip_for_rect(w, 1.0, 8);
            assert!(m >= last && m < 8, "w {w}");
            last = m;
        }
        assert_eq!(hiz_mip_for_rect(1.0, 1.0, 8), 0);
        assert_eq!(hiz_mip_for_rect(8.0, 3.0, 8), 3);
        assert_eq!(hiz_mip_for_rect(1e9, 1e9, 5), 4);
        assert_eq!(hiz_mip_for_rect(100.0, 100.0, 1), 0);
    }

    #[test]
    fn hiz_occluded_cases() {
        // reverse-Z: larger value = nearer. Occluder stored at 0.5 means anything with nearest depth < 0.5/1.02 is hidden.
        assert!(hiz_occluded(0.1, 10.0, 1.0, 0.5), "far sphere behind a near occluder");
        assert!(!hiz_occluded(0.1, 0.5, 0.1, 0.2), "sphere nearer (0.25) than the stored 0.2 is visible");
        let near = 0.1;
        let r = 1.0;
        let dist = 10.0;
        let dn = near / (dist - r);
        assert!(!hiz_occluded(near, dist, r, dn), "equal depth is visible");
        assert!(!hiz_occluded(near, dist, r, dn * 1.01), "inside the 2% slack stays visible");
        assert!(hiz_occluded(near, dist, r, dn * 1.03), "beyond the slack is occluded");
    }

    #[test]
    fn wgsl_hiz_block_keeps_the_modelled_math() {
        let cull = include_str!("cull.wgsl");
        for t in ["ceil(log2(max(max(wpx, hpx), 1.0)))", "clamp(mip, 0, i32(u.cfg2.y) - 1)", "let dn = near / (dist - r);", "dn * 1.02 < hz"] {
            assert!(cull.contains(t), "cull.wgsl lost `{t}`");
        }
    }
}

#[cfg(test)]
mod blend_toggle_tests {
    use super::*;

    #[test]
    fn blend_toggle_cfg4_values() {
        assert_eq!(cfg4_for(false), [0.75, 0.0, 0.0, 0.0]);
        assert_eq!(cfg4_for(true), [0.25, 0.0, 0.0, 0.0]);
        assert!(Action::ToggleBlend025 != Action::ToggleCtrlV2);
    }
}

#[cfg(test)]
mod blend_for_tests {
    use super::*;

    #[test]
    fn blend_for_values() {
        assert_eq!(blend_for(false), 0.75);
        assert_eq!(blend_for(true), 0.25);
    }

    #[test]
    fn blend_for_shared_edge_is_identical_from_both_patches() {
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let (p0, p1) = (v(0.0, 0.0, 0.1), v(1.0, 0.0, -0.05));
        let (n0, n1) = (v(0.1, 0.2, 1.0).normalize(), v(-0.2, 0.1, 1.0).normalize());
        // A: edge p0->p1 along v = 0; B: same edge walked p1->p0, other corners and normals unrelated
        let a = ([p0, p1, v(1.0, 1.0, 0.3), v(0.0, 1.0, 0.0)], [n0, n1, v(0.0, 0.5, 1.0).normalize(), v(0.3, 0.0, 1.0).normalize()]);
        let b = ([p1, p0, v(0.0, -1.0, -0.2), v(1.0, -1.0, 0.4)], [n1, n0, v(0.4, -0.2, 1.0).normalize(), v(-0.5, 0.1, 1.0).normalize()]);
        for low in [false, true] {
            for k in 0..=8 {
                let t = k as f32 / 8.0;
                let pa = eval_pos_blend_cpu(&a.0, &a.1, (t, 0.0), blend_for(low));
                let pb = eval_pos_blend_cpu(&b.0, &b.1, (1.0 - t, 0.0), blend_for(low));
                assert!((pa - pb).length() < 1e-6, "low={low} t={t}: {pa:?} vs {pb:?}");
            }
        }
    }
}

#[cfg(test)]
mod eval_pos_cpu_tests {
    use super::*;

    fn patch() -> ([Vec3; 4], [Vec3; 4]) {
        let p = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.2), Vec3::new(1.1, 1.0, 0.5), Vec3::new(0.0, 1.0, 0.1)];
        let n = [
            Vec3::new(0.1, 0.0, 1.0).normalize(),
            Vec3::new(-0.2, 0.1, 1.0).normalize(),
            Vec3::new(-0.1, -0.2, 1.0).normalize(),
            Vec3::new(0.2, -0.1, 1.0).normalize(),
        ];
        (p, n)
    }

    #[test]
    fn corners_return_corner_positions() {
        let (p, n) = patch();
        for (i, uv) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].into_iter().enumerate() {
            assert!((eval_pos_cpu(&p, &n, uv) - p[i]).length() < 1e-6);
        }
    }

    #[test]
    fn edge_depends_only_on_its_two_corners() {
        let (p, n) = patch();
        let mut p2 = p;
        let mut n2 = n;
        p2[2] = Vec3::new(5.0, 7.0, -3.0);
        p2[3] = Vec3::new(-4.0, 2.0, 9.0);
        n2[2] = Vec3::new(1.0, 0.0, 0.0);
        n2[3] = Vec3::new(0.0, 1.0, 0.0);
        for k in 0..=8 {
            let t = k as f32 / 8.0;
            assert!((eval_pos_cpu(&p, &n, (t, 0.0)) - eval_pos_cpu(&p2, &n2, (t, 0.0))).length() < 1e-6);
            assert!((eval_nrm_cpu(&n, (t, 0.0)) - eval_nrm_cpu(&n2, (t, 0.0))).length() < 1e-6);
        }
    }

    #[test]
    fn shared_edge_of_two_patches_agrees() {
        let (p, n) = patch();
        // Neighbour shares edge p[1]-p[2] but traverses it in the opposite direction (its edge v=0 runs p[2] -> p[1]).
        let q = [p[2], p[1], Vec3::new(2.0, 0.0, 0.3), Vec3::new(2.2, 1.0, 0.4)];
        let m = [n[2], n[1], Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.1, 0.1, 1.0).normalize()];
        for k in 0..=8 {
            let t = k as f32 / 8.0;
            let a = eval_pos_cpu(&p, &n, (1.0, t));
            let b = eval_pos_cpu(&q, &m, (1.0 - t, 0.0));
            assert!((a - b).length() < 1e-5, "t={t}");
        }
    }
}

#[cfg(test)]
mod cc_limit_tests {
    use super::*;

    #[test]
    fn regular_plane_vertex_stays_and_points_up() {
        let v = Vec3::new(0.3, -0.2, 0.0);
        let e = [Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y].map(|d| v + d);
        let f = [Vec3::new(1.0, 1.0, 0.0), Vec3::new(-1.0, 1.0, 0.0), Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0)].map(|d| v + d);
        let (p, n) = cc_limit_vertex(v, &e, &f).unwrap();
        assert!((p - v).length() < 1e-6);
        assert!((n - Vec3::Z).length() < 1e-5, "{n:?}");
    }

    #[test]
    fn cube_corner_limit_is_inside_and_on_the_diagonal() {
        let v = Vec3::splat(1.0);
        let e = [Vec3::new(-1.0, 1.0, 1.0), Vec3::new(1.0, -1.0, 1.0), Vec3::new(1.0, 1.0, -1.0)];
        let f = [Vec3::new(-1.0, -1.0, 1.0), Vec3::new(1.0, -1.0, -1.0), Vec3::new(-1.0, 1.0, -1.0)];
        let (p, n) = cc_limit_vertex(v, &e, &f).unwrap();
        assert!(p.length() < v.length());
        assert!((p - Vec3::splat(p.x)).length() < 1e-6);
        assert!((p.x - 0.5).abs() < 1e-6);
        assert!(n.dot(Vec3::ONE.normalize()).abs() > 0.999, "{n:?}");
    }

    #[test]
    fn rotating_the_ring_does_not_change_the_position() {
        let v = Vec3::ZERO;
        let e = [Vec3::new(1.0, 0.1, 0.0), Vec3::new(0.0, 1.0, 0.3), Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.2)];
        let f = [Vec3::new(1.0, 1.0, 0.1), Vec3::new(-1.0, 1.0, 0.2), Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.4)];
        let (p0, _) = cc_limit_vertex(v, &e, &f).unwrap();
        let er = [e[1], e[2], e[3], e[0]];
        let fr = [f[1], f[2], f[3], f[0]];
        let (p1, _) = cc_limit_vertex(v, &er, &fr).unwrap();
        assert!((p0 - p1).length() < 1e-6);
    }

    #[test]
    fn bad_input_is_none() {
        assert!(cc_limit_vertex(Vec3::ZERO, &[Vec3::X, Vec3::Y], &[Vec3::ONE, Vec3::ONE]).is_none());
        assert!(cc_limit_vertex(Vec3::ZERO, &[Vec3::X; 3], &[Vec3::ONE; 2]).is_none());
        assert!(cc_limit_vertex(Vec3::ZERO, &[Vec3::ZERO; 4], &[Vec3::ZERO; 4]).is_none());
    }
}

#[cfg(test)]
mod patch_geom_error_tests {
    use super::*;

    fn sphere_patch(lo: (f32, f32), hi: (f32, f32)) -> ([Vec3; 4], [Vec3; 4], impl Fn((f32, f32)) -> Vec3) {
        let pt = |u: f32, v: f32| Vec3::new(0.3 + 0.8 * u, -0.4 + 0.8 * v, 1.0).normalize();
        let c = [(lo.0, lo.1), (hi.0, lo.1), (hi.0, hi.1), (lo.0, hi.1)].map(|(u, v)| pt(u, v));
        let r = move |uv: (f32, f32)| pt(lo.0 + (hi.0 - lo.0) * uv.0, lo.1 + (hi.1 - lo.1) * uv.1);
        (c, c, r)
    }

    #[test]
    fn flat_patch_has_zero_error() {
        let p = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y];
        let n = [Vec3::Z; 4];
        let bil = |uv: (f32, f32)| Vec3::new(uv.0, uv.1, 0.0);
        let (mx, rms) = patch_geom_error(&p, &n, 0.75, 8, &bil);
        assert!(mx < 1e-6 && rms < 1e-6, "{mx} {rms}");
    }

    #[test]
    fn refining_a_sphere_patch_reduces_the_error() {
        let (p, n, r) = sphere_patch((0.0, 0.0), (1.0, 1.0));
        let (pc, nc, rc) = sphere_patch((0.0, 0.0), (0.5, 0.5));
        let (e0, _) = patch_geom_error(&p, &n, 0.75, 8, &r);
        let (e1, _) = patch_geom_error(&pc, &nc, 0.75, 8, &rc);
        assert!(e0 > 0.0 && e1 < e0, "{e0} {e1}");
    }

    #[test]
    fn tangent_blend_beats_plain_bilinear_on_a_sphere() {
        let (p, n, r) = sphere_patch((0.0, 0.0), (1.0, 1.0));
        let (e_bil, _) = patch_geom_error(&p, &n, 0.0, 8, &r);
        let (e_blend, _) = patch_geom_error(&p, &n, 0.75, 8, &r);
        assert!(e_blend < e_bil, "{e_blend} {e_bil}");
    }

    #[test]
    fn degenerate_input_is_finite() {
        let p = [Vec3::ZERO; 4];
        let n = [Vec3::ZERO; 4];
        let (mx, rms) = patch_geom_error(&p, &n, 0.75, 4, &|_| Vec3::ZERO);
        assert!(mx.is_finite() && rms.is_finite());
        let nan = patch_geom_error(&p, &n, 0.75, 4, &|_| Vec3::NAN);
        assert_eq!(nan, (0.0, 0.0));
    }
}

#[cfg(test)]
mod best_blend_tests {
    use super::*;

    #[test]
    fn flat_patch_keeps_the_current_blend() {
        let p = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y];
        let n = [Vec3::Z; 4];
        let bil = |uv: (f32, f32)| Vec3::new(uv.0, uv.1, 0.0);
        assert_eq!(best_blend(&p, &n, 8, &bil), 0.75);
    }

    #[test]
    fn sphere_patch_is_never_worse_than_the_default() {
        let pt = |u: f32, v: f32| Vec3::new(0.3 + 0.8 * u, -0.4 + 0.8 * v, 1.0).normalize();
        let c = [pt(0.0, 0.0), pt(1.0, 0.0), pt(1.0, 1.0), pt(0.0, 1.0)];
        let r = |uv: (f32, f32)| pt(uv.0, uv.1);
        let b = best_blend(&c, &c, 8, &r);
        assert!(BLEND_CANDIDATES.contains(&b));
        let e_b = patch_geom_error(&c, &c, b, 8, &r).0;
        let e_d = patch_geom_error(&c, &c, 0.75, 8, &r).0;
        assert!(e_b <= e_d, "{e_b} {e_d}");
    }

    #[test]
    fn degenerate_input_returns_default() {
        let z = [Vec3::ZERO; 4];
        assert_eq!(best_blend(&z, &z, 4, &|_| Vec3::NAN), 0.75);
    }
}

#[cfg(test)]
mod joint_score_tests {
    use super::*;

    const W: JointWeights = JointWeights::DEFAULT;

    #[test]
    fn feasibility_follows_the_budgets() {
        assert!(joint_score(0.5, 0.0, 99.0, &W).1);
        assert!(!joint_score(0.51, 0.0, 0.0, &W).1);
        let w = JointWeights { gpu_ms_budget: 8.0, ..W };
        assert!(joint_score(0.1, 0.0, 8.0, &w).1);
        assert!(!joint_score(0.1, 0.0, 8.1, &w).1);
    }

    #[test]
    fn score_grows_with_each_term_and_bad_input_is_infeasible() {
        let w = JointWeights { gpu_ms_budget: 8.0, ..W };
        let base = joint_score(0.2, 10.0, 4.0, &w).0;
        assert!(joint_score(0.3, 10.0, 4.0, &w).0 > base);
        assert!(joint_score(0.2, 20.0, 4.0, &w).0 > base);
        assert!(joint_score(0.2, 10.0, 6.0, &w).0 > base);
        assert_eq!(joint_score(f32::NAN, 0.0, 0.0, &W), (f32::INFINITY, false));
        assert_eq!(joint_score(0.1, 0.0, 0.0, &JointWeights { err_budget_px: 0.0, ..W }), (f32::INFINITY, false));
    }

    /// Simulated slow camera dolly: the nominal quad load drifts by 1% per frame for 300 frames (x19). Geometric error in px
    /// grows linearly with the LOD scale (coarser = worse), the pop proxy is |ln(scale ratio)| per frame, as in the HUD.
    /// Returns (feasible per frame after a 60 frame warm-up, pop sum over the same frames, number of frames with a scale change).
    fn run(v2: bool) -> (Vec<bool>, f32, usize) {
        let (mut s, mut pop_sum, mut feas, mut changes) = (1.0f32, 0.0f32, Vec::new(), 0usize);
        for f in 0..300 {
            let base = 3.0e7f64 * 1.01f64.powi(f);
            let q = base / (s as f64 * s as f64);
            let n = if v2 { next_lod_scale_v2(s, q, 0.0, &BudgetParams::DEFAULT) } else { next_lod_scale(s, q) };
            let pop = (n / s).ln().abs();
            if f >= 60 {
                feas.push(joint_score(0.02 * n, pop, 0.0, &W).1);
                pop_sum += pop;
                changes += (n != s) as usize;
            }
            s = n;
        }
        (feas, pop_sum, changes)
    }

    #[test]
    fn v2_is_feasible_on_the_trace_and_pops_no_more_than_v1() {
        let (f2, p2, _) = run(true);
        let (_, p1, _) = run(false);
        assert!(f2.iter().all(|&b| b), "v2 infeasible");
        assert!(p1 > 0.0, "trace too easy: v1 never moves");
        assert!(p2 <= p1 + 1e-3, "pop proxy v2 {p2} v1 {p1}");
    }
}

#[cfg(test)]
mod disp_sample_cpu_tests {
    use super::*;

    fn tile(d: u32) -> Vec<f32> {
        let s = d as usize + 1;
        (0..s * s).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.1).collect()
    }

    #[test]
    fn lattice_points_return_the_texel_times_scale() {
        let d = 8u32;
        let t = tile(d);
        for y in 0..=d {
            for x in 0..=d {
                let v = disp_sample_cpu(&t, d, 2.5, (x as f32 / d as f32, y as f32 / d as f32));
                let want = t[(y * (d + 1) + x) as usize] * 2.5;
                assert!((v - want).abs() < 1e-5, "({x},{y}) {v} {want}");
            }
        }
    }

    #[test]
    fn constant_tile_is_constant_and_scaled() {
        let d = 4u32;
        let t = vec![0.3f32; 25];
        for (u, v) in [(0.0, 0.0), (0.37, 0.81), (1.0, 1.0), (0.5, 1.0)] {
            assert!((disp_sample_cpu(&t, d, 4.0, (u, v)) - 1.2).abs() < 1e-5);
        }
    }

    #[test]
    fn upper_edge_uses_the_last_texel_and_bad_input_is_zero() {
        let d = 4u32;
        let mut t = vec![0.0f32; 25];
        for y in 0..5 {
            t[y * 5 + 4] = 1.0;
        }
        assert!((disp_sample_cpu(&t, d, 1.0, (1.0, 0.25)) - 1.0).abs() < 1e-5);
        assert_eq!(disp_sample_cpu(&t, 0, 1.0, (0.5, 0.5)), 0.0);
        assert_eq!(disp_sample_cpu(&t[..10], d, 1.0, (0.5, 0.5)), 0.0);
    }
}

#[cfg(test)]
mod edge_texel_tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn four_edges_cover_the_border_exactly() {
        for d in [1u32, 2, 8, 256] {
            let mut set = HashSet::new();
            for e in 0..4 {
                for i in 0..=d {
                    let (x, y) = edge_texel(d, e, i).unwrap();
                    assert!(x == 0 || y == 0 || x == d || y == d);
                    set.insert((x, y));
                }
            }
            assert_eq!(set.len() as u32, 4 * d, "d {d}");
        }
    }

    #[test]
    fn corners_are_shared_by_adjacent_edges() {
        let d = 8;
        assert_eq!(edge_texel(d, 0, d), edge_texel(d, 1, 0));
        assert_eq!(edge_texel(d, 1, d), edge_texel(d, 2, d));
        assert_eq!(edge_texel(d, 2, 0), edge_texel(d, 3, d));
        assert_eq!(edge_texel(d, 3, 0), edge_texel(d, 0, 0));
    }

    #[test]
    fn reversal_is_an_involution_and_maps_ends_to_ends() {
        let d = 8;
        for i in 0..=d {
            assert_eq!(neighbour_index(i, d, false), Some(i));
            let j = neighbour_index(i, d, true).unwrap();
            assert_eq!(neighbour_index(j, d, true), Some(i));
        }
        assert_eq!(neighbour_index(0, d, true), Some(d));
        assert_eq!(neighbour_index(d, d, true), Some(0));
    }

    #[test]
    fn out_of_range_is_none() {
        assert_eq!(edge_texel(8, 4, 0), None);
        assert_eq!(edge_texel(8, 0, 9), None);
        assert_eq!(neighbour_index(9, 8, false), None);
    }
}

#[cfg(test)]
mod border_mismatch_tests {
    use super::*;

    const D: u32 = 4;

    fn ramp(k: f32) -> Vec<f32> {
        (0..25).map(|i| i as f32 * k).collect()
    }

    /// Patch A edge 1 (x = D) and patch B edge 3 (x = 0) hold the same world values when B is stored with a scale 2x smaller.
    fn pair() -> (Vec<f32>, Vec<f32>) {
        let a = ramp(0.01);
        let mut b = vec![0.0f32; 25];
        for i in 0..=D {
            b[(i * 5) as usize] = a[(i * 5 + D) as usize] * 3.0 / 1.5;
        }
        (a, b)
    }

    #[test]
    fn scale_compensated_tiles_have_zero_mismatch() {
        let (a, b) = pair();
        assert_eq!(border_mismatch(&a, 3.0, 1, &b, 1.5, 3, D, false), Some(0.0));
    }

    #[test]
    fn one_perturbed_texel_gives_exactly_that_error() {
        let (a, mut b) = pair();
        b[10] += 0.02;
        let m = border_mismatch(&a, 3.0, 1, &b, 1.5, 3, D, false).unwrap();
        assert!((m - 0.03).abs() < 1e-6, "{m}");
    }

    #[test]
    fn orientation_matters() {
        let (a, b) = pair();
        let m = border_mismatch(&a, 3.0, 1, &b, 1.5, 3, D, true).unwrap();
        assert!(m > 0.01, "{m}");
        let mut b2 = b.clone();
        for i in 0..=D {
            b2[(i * 5) as usize] = b[((D - i) * 5) as usize];
        }
        assert_eq!(border_mismatch(&a, 3.0, 1, &b2, 1.5, 3, D, true), Some(0.0));
    }

    #[test]
    fn bad_input_is_none() {
        let (a, b) = pair();
        assert_eq!(border_mismatch(&a, 3.0, 4, &b, 1.5, 3, D, false), None);
        assert_eq!(border_mismatch(&a[..10], 3.0, 1, &b, 1.5, 3, D, false), None);
        assert_eq!(border_mismatch(&a, f32::NAN, 1, &b, 1.5, 3, D, false), None);
    }
}

#[cfg(test)]
mod reconcile_border_tests {
    use super::*;

    const D: u32 = 4;

    fn tiles() -> (Vec<f32>, Vec<f32>) {
        let a: Vec<f32> = (0..25).map(|i| (i % 7) as f32 * 0.01).collect();
        let b: Vec<f32> = (0..25).map(|i| (i % 5) as f32 * -0.02).collect();
        (a, b)
    }

    #[test]
    fn mismatch_is_zero_after_and_interior_is_untouched() {
        for rev in [false, true] {
            let (mut a, mut b) = tiles();
            let (a0, b0) = (a.clone(), b.clone());
            assert!(border_mismatch(&a, 3.0, 1, &b, 1.5, 3, D, rev).unwrap() > 0.0);
            reconcile_border(&mut a, 3.0, 1, &mut b, 1.5, 3, D, rev).unwrap();
            assert!(border_mismatch(&a, 3.0, 1, &b, 1.5, 3, D, rev).unwrap() < 1e-6);
            for y in 1..D as usize {
                for x in 1..D as usize {
                    assert_eq!(a[y * 5 + x], a0[y * 5 + x]);
                    assert_eq!(b[y * 5 + x], b0[y * 5 + x]);
                }
            }
        }
    }

    #[test]
    fn idempotent() {
        let (mut a, mut b) = tiles();
        reconcile_border(&mut a, 3.0, 1, &mut b, 1.5, 3, D, true).unwrap();
        let (a1, b1) = (a.clone(), b.clone());
        reconcile_border(&mut a, 3.0, 1, &mut b, 1.5, 3, D, true).unwrap();
        for i in 0..25 {
            assert!((a[i] - a1[i]).abs() < 1e-7 && (b[i] - b1[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn returned_max_is_exact_and_equal_scales_never_grow_it() {
        let (mut a, mut b) = tiles();
        let before = (a.iter().fold(0.0f32, |m, v| m.max(v.abs())), b.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        let (ma, mb) = reconcile_border(&mut a, 2.0, 0, &mut b, 2.0, 2, D, false).unwrap();
        assert_eq!(ma, a.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        assert_eq!(mb, b.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        assert!(ma <= before.0.max(before.1) + 1e-7 && mb <= before.0.max(before.1) + 1e-7);
    }

    #[test]
    fn bad_input_writes_nothing() {
        let (mut a, mut b) = tiles();
        let (a0, b0) = (a.clone(), b.clone());
        assert!(reconcile_border(&mut a, 0.0, 1, &mut b, 1.5, 3, D, false).is_none());
        assert!(reconcile_border(&mut a, 1.0, 9, &mut b, 1.5, 3, D, false).is_none());
        assert!(reconcile_border(&mut a[..9].to_vec(), 1.0, 1, &mut b, 1.5, 3, D, false).is_none());
        assert_eq!((a, b), (a0, b0));
    }
}

#[cfg(test)]
mod brush_seam_tests {
    use super::*;

    const D: u32 = 4;
    const SA: f32 = 3.0;
    const SB: f32 = 1.5;

    /// A edge 1 and B edge 3 with equal world values; returns the two tiles.
    fn pair() -> (Vec<f32>, Vec<f32>) {
        let a: Vec<f32> = (0..25).map(|i| (i % 6) as f32 * 0.01).collect();
        let mut b = vec![0.0f32; 25];
        for i in 0..=D {
            b[(i * 5) as usize] = a[(i * 5 + D) as usize] * SA / SB;
        }
        (a, b)
    }

    fn stroke(a: &mut [f32], b: Option<&mut [f32]>, strength: f32, limit: f32) {
        // Same falloff on both sides of a border texel (same world position), different per texel along the edge.
        let mut b = b;
        for i in 0..=D {
            let f = 0.2 + 0.2 * i as f32;
            let ia = (i * 5 + D) as usize;
            a[ia] = brush_write_cpu(a[ia], strength, f, SA, limit);
            if let Some(b) = b.as_deref_mut() {
                let ib = (i * 5) as usize;
                b[ib] = brush_write_cpu(b[ib], strength, f, SB, limit);
            }
        }
    }

    #[test]
    fn two_tiles_stay_seam_free_after_a_stroke() {
        let (mut a, mut b) = pair();
        assert_eq!(border_mismatch(&a, SA, 1, &b, SB, 3, D, false), Some(0.0));
        stroke(&mut a, Some(&mut b), 0.05, 1.0e6);
        assert!(border_mismatch(&a, SA, 1, &b, SB, 3, D, false).unwrap() < 1e-5);
    }

    #[test]
    fn clamp_is_world_consistent() {
        let (mut a, mut b) = pair();
        stroke(&mut a, Some(&mut b), 100.0, 0.5);
        assert!(border_mismatch(&a, SA, 1, &b, SB, 3, D, false).unwrap() < 1e-5);
        assert!((a[4] * SA - 0.5).abs() < 1e-5);
    }

    #[test]
    fn neighbour_without_a_tile_leaves_a_seam() {
        // The brush returns early for ptable[pid] == NO_TILE, so B keeps displacement 0 while A's border moves.
        let (mut a, _) = pair();
        let b0 = vec![0.0f32; 25];
        a.iter_mut().for_each(|v| *v = 0.0);
        stroke(&mut a, None, 0.05, 1.0e6);
        assert!(border_mismatch(&a, SA, 1, &b0, SB, 3, D, false).unwrap() > 0.01);
    }
}

#[cfg(test)]
mod self_info_tests {
    use super::*;

    fn info() -> PatchSelfInfo {
        PatchSelfInfo { geom_err: 0.125, disp_max: 3.5, curvature: 0.75, uncertainty: 200, tile_state: 2, age_frames: 1234 }
    }

    #[test]
    fn round_trip_is_exact_for_f16_representable_values() {
        let i = info();
        assert_eq!(unpack_self_info(&pack_self_info(&i)), i);
    }

    #[test]
    fn round_trip_is_within_f16_precision() {
        let i = PatchSelfInfo { geom_err: 0.1234, disp_max: 17.3, curvature: 0.0371, ..info() };
        let o = unpack_self_info(&pack_self_info(&i));
        for (a, b) in [(i.geom_err, o.geom_err), (i.disp_max, o.disp_max), (i.curvature, o.curvature)] {
            assert!((a - b).abs() <= a * 1.0e-3 + 1e-6, "{a} {b}");
        }
    }

    #[test]
    fn age_saturates_and_reserved_word_is_zero() {
        let mut i = PatchSelfInfo { age_frames: u16::MAX - 1, ..info() };
        age_self_info(&mut i);
        age_self_info(&mut i);
        assert_eq!(i.age_frames, u16::MAX);
        let w = pack_self_info(&i);
        assert_eq!(w[2], u16::MAX as u32);
        assert_eq!(w[3], 0);
    }

    #[test]
    fn bad_floats_and_wide_state_are_sanitised() {
        let i = PatchSelfInfo { geom_err: f32::NAN, disp_max: -4.0, curvature: f32::INFINITY, tile_state: 7, ..info() };
        let o = unpack_self_info(&pack_self_info(&i));
        assert_eq!(o.geom_err, 0.0);
        assert_eq!(o.disp_max, 0.0);
        assert_eq!(o.curvature, 65504.0);
        assert_eq!(o.tile_state, 3);
        assert_eq!(o.uncertainty, 200);
    }
}

#[cfg(test)]
mod visual_importance_tests {
    use super::*;

    fn vi(a: f32, s: f32, k: f32, m: f32, c: f32) -> f32 {
        visual_importance(a, s, k, m, c)
    }

    #[test]
    fn monotone_in_area_silhouette_and_curvature() {
        let mut last = -1.0;
        for a in [0.0, 1.0, 10.0, 100.0, 1e3, 1e5, 1e9] {
            let v = vi(a, 0.5, 1.0, 0.0, 0.0);
            assert!(v >= last);
            last = v;
        }
        assert!(vi(1e3, 1.0, 1.0, 0.0, 0.0) > vi(1e3, 0.0, 1.0, 0.0, 0.0));
        assert!(vi(1e3, 0.5, 5.0, 0.0, 0.0) > vi(1e3, 0.5, 0.0, 0.0, 0.0));
    }

    #[test]
    fn decreases_with_centre_distance_and_motion() {
        assert!(vi(1e3, 0.5, 1.0, 0.0, 1.0) < vi(1e3, 0.5, 1.0, 0.0, 0.0));
        assert!(vi(1e3, 0.5, 1.0, 64.0, 0.0) < vi(1e3, 0.5, 1.0, 0.0, 0.0));
        assert!(vi(1e3, 0.5, 1.0, 1e6, 0.0) > 0.0, "motion never removes importance entirely");
    }

    #[test]
    fn bounded_and_bad_input_is_zero() {
        for a in [0.0, 5.0, 1e12] {
            let v = vi(a, 1.0, 1e6, 0.0, 0.0);
            assert!((0.0..=1.0).contains(&v));
        }
        assert_eq!(vi(0.0, 1.0, 1.0, 0.0, 0.0), 0.0);
        assert_eq!(vi(f32::NAN, 0.5, 1.0, 0.0, 0.0), 0.0);
        assert_eq!(vi(100.0, 0.5, f32::INFINITY, 0.0, 0.0), 0.0);
        assert_eq!(vi(-5.0, 0.5, 1.0, -3.0, 9.0), 0.0);
    }
}

#[cfg(test)]
mod residency_tests {
    use super::*;

    fn inf(state: u8, dmax: f32) -> PatchSelfInfo {
        PatchSelfInfo { geom_err: 0.0, disp_max: dmax, curvature: 0.0, uncertainty: 0, tile_state: state, age_frames: 0 }
    }

    #[test]
    fn budget_is_respected_and_best_value_wins() {
        let infos = [inf(1, 1.0), inf(1, 5.0), inf(1, 3.0), inf(1, 4.0)];
        let imp = [1.0; 4];
        let k = plan_residency(&infos, &imp, 100, 250);
        assert_eq!(k, vec![false, true, false, true]);
        assert_eq!(k.iter().filter(|&&b| b).count() as u64 * 100 <= 250, true);
    }

    #[test]
    fn importance_scales_the_value() {
        let infos = [inf(1, 5.0), inf(1, 1.0)];
        assert_eq!(plan_residency(&infos, &[0.1, 1.0], 10, 10), vec![false, true]);
    }

    #[test]
    fn dirty_tiles_are_always_kept_even_over_budget() {
        let infos = [inf(2, 0.0), inf(2, 0.0), inf(1, 9.0)];
        let k = plan_residency(&infos, &[0.0, 0.0, 1.0], 100, 150);
        assert_eq!(k, vec![true, true, false]);
    }

    #[test]
    fn no_tile_is_never_resident_and_lengths_are_min() {
        let infos = [inf(0, 9.0), inf(3, 1.0), inf(1, 1.0)];
        let k = plan_residency(&infos, &[1.0, 1.0], 1, 100);
        assert_eq!(k, vec![false, true]);
        // Equal value: the lower index wins the single slot.
        assert_eq!(plan_residency(&infos, &[1.0, 1.0, 1.0], 1, 1), vec![false, true, false]);
        // A NaN importance counts as value 0, so the finite one wins.
        assert_eq!(plan_residency(&infos, &[1.0, f32::NAN, 1.0], 1, 1), vec![false, false, true]);
    }
}

#[cfg(test)]
mod upload_plan_tests {
    use super::*;

    fn it(importance: f32, age: u16, bytes: u64) -> UploadItem {
        UploadItem { importance, age_frames: age, bytes }
    }

    #[test]
    fn budget_is_respected_and_order_follows_priority() {
        let items = [it(1.0, 0, 100), it(5.0, 0, 100), it(3.0, 0, 100)];
        assert_eq!(plan_uploads(&items, 250, 1000), vec![1, 2]);
        assert_eq!(plan_uploads(&items, 1000, 1000), vec![1, 2, 0]);
    }

    #[test]
    fn age_raises_priority() {
        let items = [it(1.0, 9, 10), it(2.0, 0, 10)];
        assert_eq!(plan_uploads(&items, 10, 1000), vec![0]);
    }

    #[test]
    fn starved_tiles_go_first_and_eventually_get_uploaded() {
        let items = [it(100.0, 0, 10), it(0.0, 50, 10), it(100.0, 0, 10)];
        assert_eq!(plan_uploads(&items, 10, 50), vec![1]);
        // A starved tile larger than the budget is still sent alone.
        let big = [it(1.0, 0, 5), it(0.0, 80, 500)];
        assert_eq!(plan_uploads(&big, 100, 50), vec![0]);
        let only = [it(1.0, 0, 600), it(0.0, 80, 500)];
        assert_eq!(plan_uploads(&only, 100, 50), vec![1]);
    }

    #[test]
    fn small_items_fill_after_a_skipped_big_one_and_empty_is_empty() {
        let items = [it(9.0, 0, 90), it(1.0, 0, 10), it(f32::NAN, 0, 5)];
        assert_eq!(plan_uploads(&items, 20, 1000), vec![1, 2]);
        assert!(plan_uploads(&[], 100, 10).is_empty());
    }
}

#[cfg(test)]
mod refine_utility_tests {
    use super::*;

    fn inf(err: f32) -> PatchSelfInfo {
        PatchSelfInfo { geom_err: err, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 0, age_frames: 0 }
    }

    #[test]
    fn utility_has_diminishing_returns() {
        let i = inf(1.0);
        let mut last = f64::INFINITY;
        for l in 0..TILE_LEVEL as u32 {
            let u = refine_utility(&i, l, 1.0);
            assert!(u > 0.0 && u < last, "level {l}: {u} vs {last}");
            last = u;
        }
    }

    #[test]
    fn no_gain_at_or_beyond_the_tile_resolution() {
        let i = inf(1.0);
        assert_eq!(refine_gain(&i, TILE_LEVEL as u32, 1.0), 0.0);
        assert_eq!(refine_utility(&i, TILE_LEVEL as u32 + 3, 1.0), 0.0);
        assert!(refine_gain(&i, TILE_LEVEL as u32 - 1, 1.0) > 0.0);
    }

    #[test]
    fn linear_in_importance_and_error() {
        let (a, b) = (inf(1.0), inf(3.0));
        assert!((refine_gain(&a, 2, 0.5) * 2.0 - refine_gain(&a, 2, 1.0)).abs() < 1e-9);
        assert!((refine_gain(&b, 2, 1.0) - 3.0 * refine_gain(&a, 2, 1.0)).abs() < 1e-6);
        assert_eq!(level_quads(0), 1.0);
        assert_eq!(level_quads(3), 64.0);
    }

    #[test]
    fn bad_values_give_zero() {
        assert_eq!(refine_gain(&inf(f32::NAN), 1, 1.0), 0.0);
        assert_eq!(refine_gain(&inf(-1.0), 1, 1.0), 0.0);
        assert_eq!(refine_gain(&inf(1.0), 1, f32::NAN), 0.0);
        assert_eq!(refine_gain(&inf(1.0), 1, -2.0), 0.0);
    }
}

#[cfg(test)]
mod sage_allocator_tests {
    use super::*;

    fn scene(n: usize, seed: u64) -> Vec<SagePatch> {
        let mut s = seed;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        (0..n)
            .map(|_| SagePatch {
                info: PatchSelfInfo { geom_err: 0.05 + 4.0 * r() * r(), disp_max: 0.0, curvature: r(), uncertainty: 0, tile_state: 1, age_frames: 0 },
                importance: r(),
                distance: 1.0 + 60.0 * r(),
            })
            .collect()
    }

    #[test]
    fn both_stay_within_budget() {
        for seed in 1..6 {
            let p = scene(300, seed);
            for budget in [300.0, 1_000.0, 20_000.0, 500_000.0, 5e7] {
                assert!(levels_quads(&allocate_levels(&p, budget)) <= budget, "alloc seed {seed} budget {budget}");
                assert!(levels_quads(&distance_lod_levels(&p, budget)) <= budget, "dist seed {seed} budget {budget}");
            }
        }
    }

    #[test]
    fn allocator_beats_distance_baseline() {
        for seed in 1..9 {
            let p = scene(300, seed);
            for budget in [1_000.0, 20_000.0, 500_000.0, 5e6] {
                let a = weighted_error(&p, &allocate_levels(&p, budget));
                let b = weighted_error(&p, &distance_lod_levels(&p, budget));
                assert!(a <= b + 1e-9, "seed {seed} budget {budget}: alloc {a} > baseline {b}");
            }
        }
    }

    #[test]
    fn more_budget_never_increases_error() {
        for seed in 1..6 {
            let p = scene(200, seed);
            let mut last = f64::INFINITY;
            for k in 0..40 {
                let budget = 200.0 * 1.4f64.powi(k);
                let e = weighted_error(&p, &allocate_levels(&p, budget));
                assert!(e <= last + 1e-9, "seed {seed} budget {budget}: {e} > {last}");
                last = e;
            }
        }
    }

    #[test]
    fn important_patch_gets_at_least_the_level_of_an_unimportant_twin() {
        let info = PatchSelfInfo { geom_err: 1.0, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 };
        let twin = |importance| SagePatch { info, importance, distance: 10.0 };
        for budget in [2.0, 10.0, 40.0, 200.0, 3_000.0, 1e6] {
            let l = allocate_levels(&[twin(0.1), twin(1.0)], budget);
            assert!(l[1] >= l[0], "budget {budget}: {l:?}");
        }
    }

    #[test]
    fn edge_cases() {
        assert!(allocate_levels(&[], 100.0).is_empty());
        assert!(distance_lod_levels(&[], 100.0).is_empty());
        let p = scene(10, 3);
        assert_eq!(allocate_levels(&p, 5.0), vec![0; 10]);
        assert_eq!(distance_lod_levels(&p, 5.0), vec![0; 10]);
        let l = allocate_levels(&p, 1e12);
        assert!(l.iter().all(|&x| x <= TILE_LEVEL as u32));
        assert_eq!(allocate_levels(&p, 5_000.0), allocate_levels(&p, 5_000.0));
    }
}

#[cfg(test)]
mod sage_stable_tests {
    use super::*;

    fn base(n: usize) -> Vec<SagePatch> {
        let mut s = 7u64;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        (0..n)
            .map(|_| SagePatch {
                info: PatchSelfInfo { geom_err: 0.05 + 4.0 * r() * r(), disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 },
                importance: 0.1 + 0.9 * r(),
                distance: 1.0 + 60.0 * r(),
            })
            .collect()
    }

    /// Slowly moving camera: distances drift and importance wobbles a little each frame.
    fn frame(b: &[SagePatch], t: usize) -> Vec<SagePatch> {
        b.iter()
            .enumerate()
            .map(|(i, p)| {
                let ph = i as f32 * 0.37 + t as f32 * 0.05;
                SagePatch { distance: p.distance * (1.0 + 0.1 * ph.sin()), importance: (p.importance * (1.0 + 0.15 * (ph * 3.1).cos())).clamp(0.0, 1.0), ..*p }
            })
            .collect()
    }

    #[test]
    fn stable_pops_less_with_error_within_10_percent() {
        let b = base(300);
        let budget = 40_000.0;
        let (mut plain_prev, mut stab_prev): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
        let (mut pop_p, mut pop_s, mut err_p, mut err_s) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for t in 0..60 {
            let f = frame(&b, t);
            let areas: Vec<f32> = f.iter().map(|p| 1000.0 / (p.distance * p.distance)).collect();
            let plain = allocate_levels(&f, budget);
            let stab = allocate_levels_stable(&stab_prev, &f, budget, 1);
            assert!(levels_quads(&stab) <= budget, "frame {t}");
            if t > 0 {
                pop_p += pop_score(&plain_prev, &plain, &areas) as f64;
                pop_s += pop_score(&stab_prev, &stab, &areas) as f64;
                err_p += weighted_error(&f, &plain);
                err_s += weighted_error(&f, &stab);
            }
            plain_prev = plain;
            stab_prev = stab;
        }
        assert!(pop_s < pop_p, "pop stable {pop_s} vs plain {pop_p}");
        assert!(err_s <= err_p * 1.10, "error stable {err_s} vs plain {err_p}");
    }

    #[test]
    fn step_limit_holds_when_budget_is_not_binding() {
        let f = base(100);
        let prev = vec![0u32; 100];
        let l = allocate_levels_stable(&prev, &f, 1e12, 2);
        assert!(l.iter().all(|&x| x <= 2));
        let l2 = allocate_levels_stable(&l, &f, 1e12, 2);
        assert!(l2.iter().zip(&l).all(|(a, b)| a.abs_diff(*b) <= 2));
    }

    #[test]
    fn static_scene_converges_and_then_stops_changing() {
        let f = base(100);
        let plain = allocate_levels(&f, 30_000.0);
        let mut l = vec![0u32; 100];
        for _ in 0..TILE_LEVEL + 2 {
            l = allocate_levels_stable(&l, &f, 30_000.0, 1);
        }
        let next = allocate_levels_stable(&l, &f, 30_000.0, 1);
        assert_eq!(l, next);
        assert!(weighted_error(&f, &l) <= weighted_error(&f, &plain) * 1.10);
    }

    #[test]
    fn budget_is_a_hard_limit_and_bad_prev_falls_back() {
        let f = base(100);
        let high = vec![TILE_LEVEL as u32; 100];
        for budget in [100.0, 5_000.0, 80_000.0] {
            assert!(levels_quads(&allocate_levels_stable(&high, &f, budget, 1)) <= budget);
        }
        assert_eq!(allocate_levels_stable(&[1, 2], &f, 9_000.0, 1), allocate_levels(&f, 9_000.0));
        assert!(allocate_levels_stable(&[], &[], 10.0, 1).is_empty());
    }
}

#[cfg(test)]
mod effective_err_tests {
    use super::*;

    fn inf(err: f32, unc: u8, age: u16) -> PatchSelfInfo {
        PatchSelfInfo { geom_err: err, disp_max: 0.0, curvature: 0.0, uncertainty: unc, tile_state: 1, age_frames: age }
    }

    #[test]
    fn descriptor_confidence_bounds_and_monotone() {
        assert_eq!(descriptor_confidence(&inf(1.0, 0, 0)), 1.0);
        assert_eq!(descriptor_confidence(&inf(1.0, 255, 0)), 0.0);
        let mut prev = 1.0f32;
        for a in [1u16, 8, 64, 1000, u16::MAX] {
            let c = descriptor_confidence(&inf(1.0, 10, a));
            assert!(c < prev && (0.0..=1.0).contains(&c));
            prev = c;
        }
        for u in 0..=255u16 {
            let c = descriptor_confidence(&inf(1.0, u as u8, 17));
            assert!((0.0..=1.0).contains(&c));
        }
    }

    #[test]
    fn full_descriptor_joins_words() {
        let i = inf(1.5, 20, 5);
        let w = full_descriptor(&i, 0.5, 300, true);
        assert_eq!(std::mem::size_of_val(&w), 16);
        assert_eq!(w[..3], pack_self_info(&i)[..3]);
        let e = sage_caps::unpack_descriptor_ext(w[3]);
        assert!((e.importance - 0.5).abs() <= 1.0 / 255.0);
        assert!((e.confidence - descriptor_confidence(&i)).abs() <= 1.0 / 255.0);
        assert_eq!(e.level, 255);
        assert!(e.source & sage_caps::SOURCE_CAGE != 0 && e.source & sage_caps::SOURCE_TILE != 0);
        let n = sage_caps::unpack_descriptor_ext(full_descriptor(&i, 0.1, 2, false)[3]);
        assert_eq!(n.source & sage_caps::SOURCE_TILE, 0);
        assert_ne!(n.source & sage_caps::SOURCE_CAGE, 0);
        assert_eq!(pack_self_info(&i)[3], 0);
    }

    #[test]
    fn identity_when_fresh_and_exact() {
        assert_eq!(effective_geom_err(&inf(1.5, 0, 0)), 1.5);
        assert_eq!(geom_err_at_level(&inf(1.0, 0, 0), 3), 0.125);
    }

    #[test]
    fn monotone_and_bounded() {
        let (mut last_u, mut last_a) = (0.0f32, 0.0f32);
        for u in 0..=255u32 {
            let e = effective_geom_err(&inf(1.0, u as u8, 0));
            assert!(e >= last_u && e <= 1.5 + 1e-6);
            last_u = e;
        }
        for a in [0u16, 1, 10, 100, 1000, u16::MAX] {
            let e = effective_geom_err(&inf(1.0, 0, a));
            assert!(e >= last_a && e <= 1.5 + 1e-6);
            last_a = e;
        }
        let worst = effective_geom_err(&inf(1.0, 255, u16::MAX));
        assert!(worst <= 2.0 && worst > 1.99);
    }

    #[test]
    fn bad_values_give_zero() {
        assert_eq!(effective_geom_err(&inf(f32::NAN, 255, 9)), 0.0);
        assert_eq!(effective_geom_err(&inf(-1.0, 0, 0)), 0.0);
        assert_eq!(geom_err_at_level(&inf(f32::INFINITY, 0, 0), 2), 0.0);
    }

    #[test]
    fn uncertain_patch_wants_more_detail() {
        let (a, b) = (inf(1.0, 0, 0), inf(1.0, 200, 500));
        assert!(refine_gain(&b, 2, 1.0) > refine_gain(&a, 2, 1.0));
    }
}

#[cfg(test)]
mod self_info_from_patch_tests {
    use super::*;

    fn quad(s: f32) -> [Vec3; 4] {
        [Vec3::new(0.0, 0.0, 0.0) * s, Vec3::new(1.0, 0.0, 0.0) * s, Vec3::new(1.0, 1.0, 0.0) * s, Vec3::new(0.0, 1.0, 0.0) * s]
    }

    fn bent_normals(k: f32) -> [Vec3; 4] {
        // tilt each corner normal outward from the centre by k
        let c = Vec3::new(0.5, 0.5, 0.0);
        let q = quad(1.0);
        [0, 1, 2, 3].map(|i| (Vec3::Z + (q[i] - c) * k).normalize())
    }

    #[test]
    fn flat_quad_knows_it_is_flat() {
        let i = self_info_from_patch(&quad(1.0), &[Vec3::Z; 4], 0.25);
        assert!(i.geom_err < 1e-6 && i.curvature < 1e-3, "{i:?}");
        assert_eq!((i.disp_max, i.uncertainty, i.tile_state, i.age_frames), (0.25, 0, 0, 0));
    }

    #[test]
    fn bent_quad_has_more_error_and_curvature() {
        let flat = self_info_from_patch(&quad(1.0), &[Vec3::Z; 4], 0.0);
        let (a, b) = (self_info_from_patch(&quad(1.0), &bent_normals(0.3), 0.0), self_info_from_patch(&quad(1.0), &bent_normals(0.8), 0.0));
        assert!(a.geom_err > flat.geom_err && b.geom_err > a.geom_err, "{flat:?} {a:?} {b:?}");
        assert!(a.curvature > flat.curvature && b.curvature > a.curvature);
    }

    #[test]
    fn scale_invariant() {
        let n = bent_normals(0.5);
        let (a, b) = (self_info_from_patch(&quad(1.0), &n, 0.0), self_info_from_patch(&quad(37.0), &n, 0.0));
        assert!((a.geom_err - b.geom_err).abs() < 1e-4 * a.geom_err.max(1e-3), "{a:?} {b:?}");
        assert!((a.curvature - b.curvature).abs() < 1e-6);
    }

    #[test]
    fn degenerate_input_never_gives_nan() {
        let z = [Vec3::ZERO; 4];
        for (p, n) in [(z, [Vec3::ZERO; 4]), (quad(1.0), [Vec3::ZERO; 4]), (z, [Vec3::Z; 4]), (quad(f32::MAX), [Vec3::Z; 4]), ([Vec3::splat(f32::NAN); 4], [Vec3::Z; 4])] {
            let i = self_info_from_patch(&p, &n, f32::NAN);
            assert!(i.geom_err.is_finite() && i.curvature.is_finite() && i.disp_max == 0.0, "{i:?}");
        }
    }
}

#[cfg(test)]
mod sage_scale_tests {
    use super::*;

    fn big(n: usize) -> Vec<SagePatch> {
        let mut s = 99u64;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        (0..n)
            .map(|_| SagePatch {
                info: PatchSelfInfo { geom_err: 0.05 + 4.0 * r() * r(), disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 },
                importance: r(),
                distance: 1.0 + 100.0 * r(),
            })
            .collect()
    }

    #[test]
    fn sphere_preset_size_stays_in_budget_and_time() {
        let p = big(240_000);
        let budget = 1.0e6;
        let t = std::time::Instant::now();
        let a = allocate_levels(&p, budget);
        let b = distance_lod_levels(&p, budget);
        let s = allocate_levels_stable(&a, &p, budget, 1);
        let el = t.elapsed().as_secs_f32();
        assert!(levels_quads(&a) <= budget && levels_quads(&b) <= budget && levels_quads(&s) <= budget);
        assert!(weighted_error(&p, &a) <= weighted_error(&p, &b));
        assert!(el < 5.0, "took {el}s");
    }
}

#[cfg(test)]
mod frame_plan_tests {
    use super::*;

    fn scene(n: usize, seed: u64, dirty: bool) -> Vec<SagePatch> {
        let mut s = seed;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        (0..n)
            .map(|_| {
                let st = (r() * 4.0) as u8;
                SagePatch {
                    info: PatchSelfInfo {
                        geom_err: 0.05 + 4.0 * r() * r(),
                        disp_max: r(),
                        curvature: r(),
                        uncertainty: 0,
                        tile_state: if st == 2 && !dirty { 1 } else { st },
                        age_frames: (r() * 100.0) as u16,
                    },
                    importance: r(),
                    distance: 1.0 + 60.0 * r(),
                }
            })
            .collect()
    }

    #[test]
    fn all_three_budgets_hold() {
        for seed in 1..6 {
            let p = scene(400, seed, false);
            for (q, m, u) in [(500.0, 0u64, 0u64), (3_000.0, 40_000, 8_000), (60_000.0, 400_000, 80_000), (1e7, 1 << 40, 1 << 40)] {
                let b = SageBudgets { quads: q, resident_bytes: m, upload_bytes: u };
                let plan = plan_frame(&vec![0; 400], &p, 1_000, &b, 2);
                assert!(levels_quads(&plan.levels) <= q.max(400.0));
                assert!(plan.resident.iter().filter(|&&k| k).count() as u64 * 1_000 <= m);
                assert!(plan.uploads.len() as u64 * 1_000 <= u);
                for &i in &plan.uploads {
                    assert!(plan.resident[i] && p[i].info.tile_state == 3);
                }
            }
        }
    }

    #[test]
    fn zero_budgets_and_empty_input() {
        let p = scene(50, 3, false);
        let plan = plan_frame(&[], &p, 1_000, &SageBudgets { quads: 0.0, resident_bytes: 0, upload_bytes: 0 }, 1);
        assert!(plan.levels.iter().all(|&l| l == 0) && plan.resident.iter().all(|&k| !k) && plan.uploads.is_empty());
        let e = plan_frame(&[], &[], 1_000, &SageBudgets { quads: 10.0, resident_bytes: 10, upload_bytes: 10 }, 1);
        assert_eq!(e, FramePlan { levels: vec![], resident: vec![], uploads: vec![] });
    }

    #[test]
    fn dirty_tiles_stay_resident_even_over_budget() {
        let p = scene(100, 5, true);
        let plan = plan_frame(&[], &p, 1_000, &SageBudgets { quads: 1e4, resident_bytes: 0, upload_bytes: 0 }, 1);
        for i in 0..100 {
            assert_eq!(plan.resident[i], p[i].info.tile_state == 2);
        }
    }

    #[test]
    fn deterministic_and_levels_follow_the_stable_allocator() {
        let p = scene(200, 9, true);
        let b = SageBudgets { quads: 20_000.0, resident_bytes: 100_000, upload_bytes: 20_000 };
        let prev = allocate_levels(&p, 20_000.0);
        let a = plan_frame(&prev, &p, 1_000, &b, 1);
        assert_eq!(a, plan_frame(&prev, &p, 1_000, &b, 1));
        assert_eq!(a.levels, allocate_levels_stable(&prev, &p, 20_000.0, 1));
    }
}

/// SAGE evaluation scene kinds (phase 1 synthetic suite).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
enum SceneKind {
    Uniform,
    SilhouetteHeavy,
    FarClutter,
    FastMotion,
}

/// Deterministic synthetic scene of `n` patches. Importance comes from `visual_importance` (area from distance, silhouette,
/// curvature, motion, centre) so the suite exercises the real formula, errors follow the kind.
#[cfg(test)]
fn synthetic_scene(kind: SceneKind, n: usize, seed: u64) -> Vec<SagePatch> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut r = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as f32) / (1u64 << 31) as f32
    };
    (0..n)
        .map(|_| {
            let far = matches!(kind, SceneKind::FarClutter) && r() < 0.7;
            let distance = if far { 50.0 + 150.0 * r() } else { 1.0 + 59.0 * r() };
            let silhouette = if matches!(kind, SceneKind::SilhouetteHeavy) { if r() < 0.15 { 1.0 } else { 0.0 } } else { r() };
            let curvature = r();
            let motion = if matches!(kind, SceneKind::FastMotion) { 60.0 + 180.0 * r() } else { 8.0 * r() };
            let mut err = 0.05 + 4.0 * r() * r();
            if matches!(kind, SceneKind::SilhouetteHeavy) && silhouette > 0.5 {
                err *= 2.0;
            }
            if far {
                err *= 1.5;
            }
            SagePatch {
                info: PatchSelfInfo { geom_err: err, disp_max: 0.0, curvature, uncertainty: 0, tile_state: 1, age_frames: 0 },
                importance: visual_importance(4000.0 / (distance * distance), silhouette, curvature, motion, r()),
                distance,
            }
        })
        .collect()
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct SageReport {
    err_alloc: f64,
    err_baseline: f64,
    err_stable: f64,
    quads_alloc: f64,
    quads_baseline: f64,
    pop_plain: f64,
    pop_stable: f64,
}

/// Runs 40 frames of slow camera drift over `synthetic_scene(kind, 400, 11)` and sums error, peak quads and popping.
#[cfg(test)]
fn evaluate_scene(kind: SceneKind, budget: f64) -> SageReport {
    let base = synthetic_scene(kind, 400, 11);
    let mut r = SageReport { err_alloc: 0.0, err_baseline: 0.0, err_stable: 0.0, quads_alloc: 0.0, quads_baseline: 0.0, pop_plain: 0.0, pop_stable: 0.0 };
    let (mut prev_plain, mut prev_stable): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
    for t in 0..40 {
        let f: Vec<SagePatch> = base
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let ph = i as f32 * 0.37 + t as f32 * 0.05;
                SagePatch { distance: p.distance * (1.0 + 0.1 * ph.sin()), importance: (p.importance * (1.0 + 0.6 * (ph * 3.1).cos())).clamp(0.0, 1.0), ..*p }
            })
            .collect();
        let areas: Vec<f32> = f.iter().map(|p| 4000.0 / (p.distance * p.distance)).collect();
        let plain = allocate_levels(&f, budget);
        let dist = distance_lod_levels(&f, budget);
        let stab = allocate_levels_stable(&prev_stable, &f, budget, 1);
        r.err_alloc += weighted_error(&f, &plain);
        r.err_baseline += weighted_error(&f, &dist);
        r.err_stable += weighted_error(&f, &stab);
        r.quads_alloc = r.quads_alloc.max(levels_quads(&plain));
        r.quads_baseline = r.quads_baseline.max(levels_quads(&dist));
        if t > 0 {
            r.pop_plain += pop_score(&prev_plain, &plain, &areas) as f64;
            r.pop_stable += pop_score(&prev_stable, &stab, &areas) as f64;
        }
        prev_plain = plain;
        prev_stable = stab;
    }
    r
}

#[cfg(test)]
mod sage_suite_tests {
    use super::*;

    #[test]
    fn allocator_and_stability_hold_on_every_scene_kind() {
        eprintln!("kind budget | err_alloc err_base err_stable | quads_alloc quads_base | pop_plain pop_stable");
        for kind in [SceneKind::Uniform, SceneKind::SilhouetteHeavy, SceneKind::FarClutter, SceneKind::FastMotion] {
            for budget in [2_000.0, 20_000.0, 200_000.0] {
                let r = evaluate_scene(kind, budget);
                eprintln!(
                    "{:?} {budget} | {:.1} {:.1} {:.1} | {} {} | {:.0} {:.0}",
                    kind, r.err_alloc, r.err_baseline, r.err_stable, r.quads_alloc, r.quads_baseline, r.pop_plain, r.pop_stable
                );
                assert!(r.err_alloc <= r.err_baseline + 1e-9, "{kind:?} {budget}: alloc error above baseline");
                assert!(r.quads_alloc <= budget && r.quads_baseline <= budget);
                assert!(r.pop_stable <= r.pop_plain, "{kind:?} {budget}: stable pops more");
                assert!(r.err_stable <= r.err_alloc * 1.10 + 1e-9, "{kind:?} {budget}: stable error above +10%");
            }
        }
    }

    #[test]
    fn scenes_are_deterministic_and_distinct() {
        let a = synthetic_scene(SceneKind::Uniform, 50, 1);
        let b = synthetic_scene(SceneKind::Uniform, 50, 1);
        assert!(a.iter().zip(&b).all(|(x, y)| x.distance == y.distance && x.importance == y.importance));
        let c = synthetic_scene(SceneKind::FarClutter, 50, 1);
        assert!(a.iter().zip(&c).any(|(x, y)| x.distance != y.distance));
    }
}

#[cfg(test)]
mod mesh_self_info_tests {
    use super::*;

    fn cube(smooth: bool) -> Mesh {
        let c = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let corners = [c(-1., -1., -1.), c(1., -1., -1.), c(1., 1., -1.), c(-1., 1., -1.), c(-1., -1., 1.), c(1., -1., 1.), c(1., 1., 1.), c(-1., 1., 1.)];
        let faces: [[usize; 4]; 6] = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]];
        let (mut pos, mut nrm, mut quads) = (vec![], vec![], vec![]);
        if smooth {
            pos = corners.to_vec();
            nrm = corners.iter().map(|p| p.normalize()).collect();
            quads = faces.iter().map(|f| f.map(|i| i as u32)).collect();
        } else {
            for f in &faces {
                let n = (corners[f[1]] - corners[f[0]]).cross(corners[f[2]] - corners[f[1]]).normalize();
                let base = pos.len() as u32;
                for &i in f {
                    pos.push(corners[i]);
                    nrm.push(n);
                }
                quads.push([base, base + 1, base + 2, base + 3]);
            }
        }
        Mesh { pos, nrm, quads }
    }

    #[test]
    fn one_record_per_quad() {
        assert_eq!(mesh_self_infos(&cube(true)).len(), 6);
        assert!(mesh_self_infos(&Mesh { pos: vec![], nrm: vec![], quads: vec![] }).is_empty());
    }

    #[test]
    fn flat_plane_cage_is_flat() {
        let pos: Vec<Vec3> = (0..9).map(|i| Vec3::new((i % 3) as f32, (i / 3) as f32, 0.0)).collect();
        let quads = vec![[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]];
        let m = Mesh { nrm: vec![Vec3::Z; 9], pos, quads };
        for i in mesh_self_infos(&m) {
            assert!(i.geom_err < 1e-6 && i.curvature < 1e-3, "{i:?}");
        }
    }

    #[test]
    fn smooth_cube_bends_more_than_sharp_cube() {
        let (a, b) = (mesh_self_infos(&cube(true)), mesh_self_infos(&cube(false)));
        for (s, h) in a.iter().zip(&b) {
            assert!(s.curvature > h.curvature + 0.1 && s.geom_err > h.geom_err, "{s:?} {h:?}");
        }
    }

    #[test]
    fn degenerate_and_bad_indices_never_panic_or_nan() {
        let m = Mesh { pos: vec![Vec3::ZERO; 4], nrm: vec![Vec3::ZERO; 4], quads: vec![[0, 1, 2, 3], [0, 1, 2, 99]] };
        for i in mesh_self_infos(&m) {
            assert!(i.geom_err.is_finite() && i.curvature.is_finite());
        }
    }
}

#[cfg(test)]
mod hud_line_tests {
    use super::*;

    fn p(err: f32, imp: f32) -> SagePatch {
        SagePatch { info: PatchSelfInfo { geom_err: err, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 }, importance: imp, distance: 1.0 }
    }

    #[test]
    fn exact_format() {
        // level 0: error 1*1 + 2*0.5 = 2.0 (base); level 1: 0.5 + 0.5 = 1.0 (alloc), quads 8 vs 2.
        let ps = [p(1.0, 1.0), p(2.0, 0.5)];
        assert_eq!(sage_hud_line(&[1, 1], &[0, 0], &ps), "SAGE q=8 e=1.00 | base q=2 e=2.00 | gain=50.0%");
    }

    #[test]
    fn empty_and_non_finite() {
        assert_eq!(sage_hud_line(&[], &[], &[]), "SAGE: no patches");
        let s = sage_hud_line(&[0], &[0], &[p(f32::NAN, f32::INFINITY)]);
        assert!(!s.contains("NaN") && !s.contains("inf"), "{s}");
        assert!(s.is_ascii());
    }
}

#[cfg(test)]
mod cage_patches_tests {
    use super::*;

    fn quad_at(c: Vec3, n: Vec3, half: f32) -> Mesh {
        let t = if n.dot(Vec3::Y).abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let (a, b) = (n.cross(t).normalize() * half, n.cross(n.cross(t)).normalize() * half);
        Mesh { pos: vec![c - a - b, c + a - b, c + a + b, c - a + b], nrm: vec![n.normalize(); 4], quads: vec![[0, 1, 2, 3]] }
    }

    fn imp(m: &Mesh) -> f32 {
        cage_patches(m, &mesh_self_infos(m), Vec3::new(0.0, 0.0, 5.0), 1.0, 1000.0)[0].importance
    }

    #[test]
    fn length_matches_and_nearer_is_more_important() {
        let near = quad_at(Vec3::new(0.0, 0.0, 2.0), Vec3::Z, 0.1);
        let far = quad_at(Vec3::new(0.0, 0.0, -4.0), Vec3::Z, 0.1);
        assert_eq!(cage_patches(&near, &[], Vec3::new(0.0, 0.0, 5.0), 1.0, 1000.0).len(), 1);
        assert!(imp(&near) > imp(&far) && imp(&far) > 0.0);
    }

    #[test]
    fn grazing_patch_has_the_higher_shape_term() {
        let facing = quad_at(Vec3::new(0.1, 0.0, 0.0), Vec3::Z, 0.1);
        let grazing = quad_at(Vec3::new(-0.1, 0.0, 0.0), Vec3::new(0.995, 0.0, 0.1), 0.1);
        let (a, b) = (imp(&facing), imp(&grazing));
        assert!(b > a * 0.6 && b > 0.0, "{a} {b}"); // shape term up, projected size is the same by construction
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let sil = |m: &Mesh| cage_patches(m, &[], eye, 1.0, 1000.0)[0].importance;
        assert!(sil(&grazing) > 0.0);
    }

    #[test]
    fn behind_camera_and_back_facing_get_zero() {
        assert_eq!(imp(&quad_at(Vec3::new(0.0, 0.0, 10.0), Vec3::Z, 0.1)), 0.0);
        assert_eq!(imp(&quad_at(Vec3::ZERO, -Vec3::Z, 0.1)), 0.0);
    }

    #[test]
    fn bad_input_is_safe() {
        let m = Mesh { pos: vec![Vec3::ZERO; 4], nrm: vec![Vec3::ZERO; 4], quads: vec![[0, 1, 2, 3], [0, 1, 2, 99]] };
        for p in cage_patches(&m, &[], Vec3::ZERO, 1.0, 1000.0) {
            assert!(p.importance.is_finite() && p.importance >= 0.0);
        }
        assert!(cage_patches(&Mesh { pos: vec![], nrm: vec![], quads: vec![] }, &[], Vec3::Z, 1.0, 100.0).is_empty());
    }
}

#[cfg(test)]
mod sage_real_cage_tests {
    use super::*;

    /// Cube-sphere quad cage, `p` x `p` quads per face. `bump` = 0 gives a unit sphere, >0 modulates the radius by direction so
    /// the quads bend very differently. Normals are the numeric gradient of |x| - r(x/|x|), so they are exact for the shape.
    pub(super) fn radius(bump: f32, d: Vec3) -> f32 {
        1.0 + bump * (5.0 * d.x).sin() * (4.0 * d.y + 1.0).cos() * (3.0 * d.z).sin()
    }

    /// Exact surface of a `cage(_, bump)` quad: uv bilinear in the cube-face parameter of the corners, projected to the shape.
    pub(super) fn quad_reference(bump: f32, p: &[Vec3; 4]) -> impl Fn((f32, f32)) -> Vec3 {
        let d0 = p[0].normalize();
        let ax = if d0.x.abs() >= d0.y.abs() && d0.x.abs() >= d0.z.abs() { 0 } else if d0.y.abs() >= d0.z.abs() { 1 } else { 2 };
        let c = p.map(|x| {
            let d = x.normalize();
            d / d[ax].abs().max(1e-12)
        });
        move |uv: (f32, f32)| {
            let d = c[0].lerp(c[1], uv.0).lerp(c[3].lerp(c[2], uv.0), uv.1).normalize();
            d * radius(bump, d)
        }
    }

    pub(super) fn cage(p: usize, bump: f32) -> Mesh {
        let r = |d: Vec3| radius(bump, d);
        let f = |x: Vec3| x.length() - r(x.normalize_or_zero());
        let nrm_at = |x: Vec3| {
            let e = 1e-3;
            Vec3::new(f(x + Vec3::X * e) - f(x - Vec3::X * e), f(x + Vec3::Y * e) - f(x - Vec3::Y * e), f(x + Vec3::Z * e) - f(x - Vec3::Z * e)).normalize_or_zero()
        };
        let axes = [(Vec3::X, Vec3::Y, Vec3::Z), (-Vec3::X, Vec3::Z, Vec3::Y), (Vec3::Y, Vec3::Z, Vec3::X), (-Vec3::Y, Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X, Vec3::Y), (-Vec3::Z, Vec3::Y, Vec3::X)];
        let (mut pos, mut nrm, mut quads) = (vec![], vec![], vec![]);
        for (n, u, v) in axes {
            let base = pos.len() as u32;
            for j in 0..=p {
                for i in 0..=p {
                    let d = (n + u * (2.0 * i as f32 / p as f32 - 1.0) + v * (2.0 * j as f32 / p as f32 - 1.0)).normalize();
                    let x = d * r(d);
                    pos.push(x);
                    nrm.push(nrm_at(x));
                }
            }
            let w = p as u32 + 1;
            for j in 0..p as u32 {
                for i in 0..p as u32 {
                    quads.push([base + j * w + i, base + j * w + i + 1, base + (j + 1) * w + i + 1, base + (j + 1) * w + i]);
                }
            }
        }
        Mesh { pos, nrm, quads }
    }

    #[test]
    fn allocator_beats_distance_lod_on_two_real_cages() {
        eprintln!("cage eye budget | err_alloc err_base gain | quads_alloc quads_base | live patches");
        let cages = [("sphere", cage(12, 0.0)), ("bumpy", cage(12, 0.35))];
        let eyes = [Vec3::new(0.0, 0.0, 4.0), Vec3::new(3.0, 2.0, 3.0), Vec3::new(0.5, -0.5, 1.8)];
        for (name, m) in &cages {
            let infos = mesh_self_infos(m);
            assert_eq!(infos.len(), 6 * 144);
            for (k, &eye) in eyes.iter().enumerate() {
                let all = cage_patches(m, &infos, eye, 1.0, 1080.0);
                // Fair to the baseline: both only see patches that survive back-face / behind-camera culling (the engine culls those anyway).
                let p: Vec<SagePatch> = all.iter().copied().filter(|x| x.importance > 0.0).collect();
                let live = p.len();
                assert!(live > 0 && live < all.len(), "{name} eye {k}: live {live}");
                for budget in [3_000.0, 30_000.0, 300_000.0] {
                    let (a, b) = (allocate_levels(&p, budget), distance_lod_levels(&p, budget));
                    let (ea, eb) = (weighted_error(&p, &a), weighted_error(&p, &b));
                    eprintln!("{name} {k} {budget} | {ea:.4} {eb:.4} {:.0}% | {} {} | {live}", (1.0 - ea / eb.max(1e-12)) * 100.0, levels_quads(&a), levels_quads(&b));
                    assert!(levels_quads(&a) <= budget && levels_quads(&b) <= budget);
                    assert!(ea <= eb + 1e-12, "{name} eye {k} budget {budget}: {ea} > {eb}");
                }
            }
        }
    }

    #[test]
    fn bumpy_cage_has_a_wider_error_spread_than_the_sphere() {
        let spread = |m: &Mesh| {
            let e: Vec<f32> = mesh_self_infos(m).iter().map(|i| i.geom_err).collect();
            e.iter().cloned().fold(0.0f32, f32::max) / (e.iter().sum::<f32>() / e.len() as f32).max(1e-9)
        };
        assert!(spread(&cage(12, 0.35)) > spread(&cage(12, 0.0)));
    }
}

#[cfg(test)]
mod measured_error_tests {
    use super::*;

    fn sphere_quad() -> ([Vec3; 4], [Vec3; 4]) {
        let pt = |u: f32, v: f32| Vec3::new(0.3 + 0.8 * u, -0.4 + 0.8 * v, 1.0).normalize();
        let c = [pt(0.0, 0.0), pt(1.0, 0.0), pt(1.0, 1.0), pt(0.0, 1.0)];
        (c, c)
    }

    #[test]
    fn non_increasing_against_the_sphere() {
        let (p, n) = sphere_quad();
        let pt = |u: f32, v: f32| Vec3::new(0.3 + 0.8 * u, -0.4 + 0.8 * v, 1.0).normalize();
        let e = measured_level_errors(&p, &n, &|uv| pt(uv.0, uv.1), 6);
        assert_eq!(e.len(), 7);
        for l in 0..6 {
            assert!(e[l + 1] <= e[l] * 1.02 + 1e-7, "{e:?}");
        }
    }

    #[test]
    fn about_four_times_per_level_against_its_own_smooth_surface() {
        let (p, n) = sphere_quad();
        let own = |uv: (f32, f32)| eval_pos_blend_cpu(&p, &n, uv, 0.75);
        let e = measured_level_errors(&p, &n, &own, 6);
        for l in 2..5 {
            let r = e[l] / e[l + 1];
            assert!(r > 3.0 && r < 5.0, "level {l}: ratio {r} in {e:?}");
        }
    }

    #[test]
    fn flat_patch_gives_zeros_and_degenerate_stays_finite() {
        let p = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y];
        let e = measured_level_errors(&p, &[Vec3::Z; 4], &|uv| Vec3::new(uv.0, uv.1, 0.0), 4);
        assert!(e.iter().all(|&x| x < 1e-6), "{e:?}");
        let z = [Vec3::ZERO; 4];
        for x in measured_level_errors(&z, &z, &|_| Vec3::ZERO, 3) {
            assert!(x.is_finite());
        }
    }
}

#[cfg(test)]
mod fit_decay_tests {
    use super::sage_real_cage_tests::{cage, quad_reference};
    use super::*;

    #[test]
    fn fits_a_geometric_series() {
        let e: Vec<f32> = (0..6).map(|l| 2.0 * 0.25f32.powi(l)).collect();
        assert!((fit_error_decay(&e) - 0.25).abs() < 1e-4);
        assert!((fit_error_decay(&[1.0, 0.5, 0.25]) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn empty_constant_and_zero_series_give_one() {
        assert_eq!(fit_error_decay(&[]), 1.0);
        assert_eq!(fit_error_decay(&[0.0, 0.0, 0.0]), 1.0);
        assert!((fit_error_decay(&[0.3, 0.3, 0.3]) - 1.0).abs() < 1e-6);
        assert_eq!(fit_error_decay(&[f32::NAN, 1.0]), 1.0);
    }

    #[test]
    fn measured_decay_of_the_two_real_cages() {
        eprintln!("cage | fitted decay levels 0..5 | fitted decay levels 0..2 | error floor at level 5 (mean)");
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = cage(12, bump);
            let (mut d_all, mut d_low, mut floor, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0u32);
            for q in m.quads.iter().step_by(7) {
                let (p, n) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                let e = measured_level_errors(&p, &n, &quad_reference(bump, &p), 5);
                d_all += fit_error_decay(&e);
                d_low += fit_error_decay(&e[..3]);
                floor += e[5];
                cnt += 1;
            }
            let c = cnt as f32;
            eprintln!("{name} | {:.3} | {:.3} | {:.5}", d_all / c, d_low / c, floor / c);
            assert!(d_all / c > 0.0 && d_all / c <= 1.0);
        }
    }
}

#[cfg(test)]
mod decay_allocator_tests {
    use super::*;

    fn scene(n: usize, seed: u64) -> Vec<SagePatch> {
        let mut s = seed;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        (0..n)
            .map(|_| SagePatch {
                info: PatchSelfInfo { geom_err: 0.05 + 4.0 * r() * r(), disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 },
                importance: r(),
                distance: 1.0 + 60.0 * r(),
            })
            .collect()
    }

    #[test]
    fn default_decay_is_identical_to_the_plain_allocator() {
        for seed in 1..5 {
            let p = scene(200, seed);
            for budget in [300.0, 5_000.0, 400_000.0] {
                assert_eq!(allocate_levels_decay(&p, budget, 0.5), allocate_levels(&p, budget));
            }
        }
        let i = scene(1, 3)[0].info;
        assert_eq!(geom_err_at_level_decay(&i, 4, 0.5), geom_err_at_level(&i, 4));
        assert_eq!(refine_utility_decay(&i, 2, 0.7, 0.5), refine_utility(&i, 2, 0.7));
    }

    #[test]
    fn budget_holds_for_any_decay_and_bad_decay_is_safe() {
        let p = scene(200, 7);
        for decay in [0.0, 0.01, 0.25, 0.8, 0.95, 1.0, 5.0, f32::NAN, -1.0] {
            for budget in [200.0, 4_000.0, 90_000.0] {
                assert!(levels_quads(&allocate_levels_decay(&p, budget, decay)) <= budget, "decay {decay}");
            }
        }
    }

    #[test]
    fn slower_decay_spreads_the_budget_over_more_patches_at_low_levels() {
        // With decay near 1 refinement barely helps, so a deep level is a worse buy than level 1 on another patch.
        let p = scene(300, 11);
        let (fast, slow) = (allocate_levels_decay(&p, 20_000.0, 0.25), allocate_levels_decay(&p, 20_000.0, 0.9));
        let deep = |l: &[u32]| l.iter().cloned().max().unwrap_or(0);
        assert!(deep(&slow) <= deep(&fast), "{} {}", deep(&slow), deep(&fast));
    }
}

#[cfg(test)]
mod floor_allocator_tests {
    use super::*;

    fn scene(n: usize, seed: u64) -> Vec<SagePatch> {
        let mut s = seed;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        (0..n)
            .map(|_| SagePatch {
                info: PatchSelfInfo { geom_err: 0.05 + 4.0 * r() * r(), disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 },
                importance: r(),
                distance: 1.0 + 60.0 * r(),
            })
            .collect()
    }

    #[test]
    fn zero_floor_and_zero_min_gain_equal_decay_allocator() {
        for seed in 1..5 {
            let p = scene(200, seed);
            for budget in [300.0, 5_000.0, 400_000.0] {
                for decay in [0.25, 0.5, 0.9] {
                    assert_eq!(allocate_levels_floor(&p, budget, decay, 0.0, 0.0), allocate_levels_decay(&p, budget, decay));
                }
            }
        }
        let i = scene(1, 3)[0].info;
        for l in 0..8 {
            assert_eq!(geom_err_with_floor(&i, l, 0.5, 0.0), geom_err_at_level_decay(&i, l, 0.5));
        }
    }

    #[test]
    fn floor_and_min_gain_use_strictly_less_than_a_big_budget() {
        let p = scene(200, 9);
        let budget = 50_000_000.0;
        let plain = levels_quads(&allocate_levels_decay(&p, budget, 0.5));
        let floored = levels_quads(&allocate_levels_floor(&p, budget, 0.5, 0.3, 0.01));
        assert!(floored < plain && floored < budget, "{floored} {plain}");
    }

    #[test]
    fn budget_respected_and_deterministic_with_bad_inputs() {
        let p = scene(150, 5);
        for (f, g) in [(0.0, 0.0), (0.5, 0.02), (1.0, 0.0), (f32::NAN, f32::NAN), (-2.0, -1.0), (9.0, 1e9)] {
            for budget in [100.0, 3_000.0, 80_000.0] {
                let a = allocate_levels_floor(&p, budget, 0.5, f, g);
                assert!(levels_quads(&a) <= budget.max(p.len() as f64) || a.iter().all(|&l| l == 0));
                assert_eq!(a, allocate_levels_floor(&p, budget, 0.5, f, g));
            }
        }
        assert!(allocate_levels_floor(&p, 1e12, 0.5, 1.0, 0.0).iter().all(|&l| l == 0), "full floor leaves nothing to remove");
    }
}

#[cfg(test)]
mod stop_level_tests {
    use super::*;

    fn info(e: f32) -> PatchSelfInfo {
        PatchSelfInfo { geom_err: e, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 }
    }

    fn scene(n: usize) -> Vec<SagePatch> {
        (0..n).map(|i| SagePatch { info: info(0.1 + 0.37 * (i % 7) as f32), importance: 0.1 + 0.13 * (i % 5) as f32, distance: 1.0 + i as f32 }).collect()
    }

    #[test]
    fn monotone_bounded_and_degenerate_cases() {
        let i = info(2.0);
        let mut prev = u32::MAX;
        for m in [0.0, 0.001, 0.01, 0.1, 1.0, 10.0] {
            let l = stop_level(&i, 0.5, 0.0, 100.0, m);
            assert!(l <= prev && l <= TILE_LEVEL as u32);
            prev = l;
        }
        assert_eq!(stop_level(&info(0.0), 0.5, 0.0, 100.0, 0.0), 0);
        assert_eq!(stop_level(&i, 0.5, 1.0, 100.0, 0.0), 0);
        assert_eq!(stop_level(&i, 0.5, 0.0, 100.0, f32::NAN), stop_level(&i, 0.5, 0.0, 100.0, 0.0));
        assert_eq!(stop_level(&info(1e9), 0.9, 0.0, 1.0, 1e-6), TILE_LEVEL as u32);
    }

    #[test]
    fn full_caps_equal_floor_allocator_and_budget_holds() {
        let p = scene(120);
        let full = vec![TILE_LEVEL as u32; p.len()];
        for budget in [200.0, 5_000.0, 300_000.0] {
            assert_eq!(allocate_levels_capped(&p, budget, 0.8, 0.4, &full), allocate_levels_floor(&p, budget, 0.8, 0.4, 0.0));
            let caps: Vec<u32> = p.iter().map(|x| stop_level(&x.info, 0.8, 0.4, 50.0, 0.05)).collect();
            let a = allocate_levels_capped(&p, budget, 0.8, 0.4, &caps);
            assert!(levels_quads(&a) <= budget.max(p.len() as f64));
            assert!(a.iter().zip(&caps).all(|(l, c)| l <= c));
            assert_eq!(a, allocate_levels_capped(&p, budget, 0.8, 0.4, &caps));
        }
        assert_eq!(allocate_levels_capped(&p, 5_000.0, 0.8, 0.4, &[1, 2]), allocate_levels_floor(&p, 5_000.0, 0.8, 0.4, 0.0));
    }
}

#[cfg(test)]
mod limit_reference_tests {
    use super::sage_real_cage_tests::cage;
    use super::*;

    #[test]
    fn corners_match_limit_of_cage_corners_at_every_depth() {
        let m = cage(4, 0.2);
        let w = weld_by_position(&m, 1e-4);
        let base = limit_positions(&w);
        assert!((0..w.pos.len()).all(|i| base[i] != w.pos[i]), "every vertex of the welded cage has a walkable ring");
        for quad in [0usize, 17, 50] {
            let q = w.quads[quad];
            for depth in 0..=2 {
                let f = limit_patch_reference(&m, quad, depth);
                let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
                for k in 0..4 {
                    let want = base[q[k] as usize];
                    let got = f(corners[k]);
                    // the limit point of a vertex is the same at every depth only up to the subdivision of its neighbours: tolerance 1e-4
                    // relative to the unit-size cage
                    assert!(got.distance(want) < 1e-4 * 1.0 + 1e-4, "quad {quad} depth {depth} corner {k}: {got:?} vs {want:?}");
                }
            }
        }
    }

    #[test]
    fn repeatable_finite_and_safe_for_bad_input() {
        let m = cage(3, 0.0);
        let a = limit_patch_reference(&m, 5, 2);
        let b = limit_patch_reference(&m, 5, 2);
        for (u, v) in [(0.3, 0.7), (0.5, 0.5), (1.2, -0.1)] {
            // refine_mesh sums in HashMap order, so two runs agree to float noise, not bit for bit
            assert!(a((u, v)).distance(b((u, v))) < 1e-6);
            assert!(a((u, v)).is_finite());
        }
        assert_eq!(limit_patch_reference(&m, 100_000, 1)((0.5, 0.5)), Vec3::ZERO);
        assert!(limit_patch_reference(&m, 0, 99)((0.5, 0.5)).is_finite());
    }

    #[test]
    fn limit_of_a_sphere_cage_is_close_to_the_sphere_but_shrunk() {
        let m = cage(8, 0.0);
        let f = limit_patch_reference(&m, 10, 1);
        let r = f((0.5, 0.5)).length();
        assert!(r > 0.9 && r < 1.0, "{r}");
    }
}

#[cfg(test)]
mod sage_modes_tests {
    use super::sage_real_cage_tests::{cage, quad_reference};
    use super::*;

    #[test]
    fn mode_keys_roundtrip() {
        for (i, m) in SageMode::ALL.iter().enumerate() {
            assert_eq!(SageMode::from_key(&m.key().to_string()), Some(*m));
            assert_eq!(SageMode::from_key(&m.key().to_ascii_lowercase().to_string()), Some(*m));
            assert_eq!(m.key() as u8, b'A' + i as u8);
            assert!(!m.label().is_empty());
        }
        assert_eq!(SageMode::from_key(" Full "), Some(SageMode::Full));
        assert_eq!(SageMode::from_key("g"), None);
    }

    #[test]
    fn hold_changes_only_mode_f_and_table_is_printed() {
        eprintln!("cage mode hold | mean quads | sum true weighted err | sum pop | mean cache hit (budget 5000)");
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = cage(8, bump);
            let infos = mesh_self_infos(&m);
            let tabs: Vec<Vec<f32>> = m
                .quads
                .iter()
                .map(|q| {
                    let (p, n) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                    measured_level_errors(&p, &n, &quad_reference(bump, &p), 5)
                })
                .collect();
            let frames: Vec<Vec<SagePatch>> = (0..12)
                .map(|k| {
                    let a = k as f32 * 0.09;
                    cage_patches(&m, &infos, Vec3::new(3.0 * a.cos() + 3.0 * a.sin(), 2.0, -3.0 * a.sin() + 3.0 * a.cos()), 1.0, 1080.0)
                })
                .collect();
            let base = SageRunConfig { budget: 5_000.0, decay: 0.9, floor_frac: 0.4, px_per_unit: 400.0, min_px: 0.05, max_step: 1, hold_frames: 0 };
            for mode in SageMode::ALL {
                let (r0, r4) = (run_sage_path(mode, &frames, &tabs, &base), run_sage_path(mode, &frames, &tabs, &SageRunConfig { hold_frames: 4, ..base }));
                if mode != SageMode::Full {
                    for (a, b) in r0.iter().zip(&r4) {
                        assert_eq!((a.quads, a.weighted_error, a.pop, a.cache_hit), (b.quads, b.weighted_error, b.pop, b.cache_hit), "{mode:?} must ignore hold_frames");
                    }
                } else {
                    for (h, r) in [(0, &r0), (4, &r4)] {
                        let n = r.len() as f64;
                        eprintln!(
                            "{name} F {h} | {:.0} | {:.3} | {:.0} | {:.3}",
                            r.iter().map(|x| x.quads).sum::<f64>() / n,
                            r.iter().map(|x| x.weighted_error).sum::<f64>(),
                            r.iter().map(|x| x.pop as f64).sum::<f64>(),
                            r.iter().map(|x| x.cache_hit as f64).sum::<f64>() / n
                        );
                        assert!(r.iter().all(|x| x.quads <= base.budget.max(frames[0].len() as f64)));
                    }
                }
            }
        }
    }

    #[test]
    fn same_path_same_rows_budget_held_and_table_printed() {
        eprintln!("cage mode | mean quads | sum weighted err | sum pop | mean cache hit | mean cpu ms (budget 5000, 12 frames orbit)");
        let cfg = SageRunConfig { budget: 5_000.0, decay: 0.9, floor_frac: 0.4, px_per_unit: 400.0, min_px: 0.05, max_step: 1, hold_frames: 0 };
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = cage(8, bump);
            let infos = mesh_self_infos(&m);
            let tabs: Vec<Vec<f32>> = m
                .quads
                .iter()
                .map(|q| {
                    let (p, n) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                    measured_level_errors(&p, &n, &quad_reference(bump, &p), 5)
                })
                .collect();
            let frames: Vec<Vec<SagePatch>> = (0..12)
                .map(|k| {
                    let a = k as f32 * 0.09;
                    let eye = Vec3::new(3.0 * a.cos() + 3.0 * a.sin(), 2.0, -3.0 * a.sin() + 3.0 * a.cos());
                    cage_patches(&m, &infos, eye, 1.0, 1080.0)
                })
                .collect();
            for mode in SageMode::ALL {
                let (r1, r2) = (run_sage_path(mode, &frames, &tabs, &cfg), run_sage_path(mode, &frames, &tabs, &cfg));
                assert_eq!(r1.len(), frames.len());
                for (a, b) in r1.iter().zip(&r2) {
                    assert_eq!((a.quads, a.weighted_error, a.pop, a.cache_hit), (b.quads, b.weighted_error, b.pop, b.cache_hit));
                    assert!(a.quads <= cfg.budget.max(frames[0].len() as f64), "{name} {mode:?} quads {}", a.quads);
                    assert!(a.quads > 0.0);
                    assert!(a.weighted_error.is_finite() && a.cache_hit >= 0.0 && a.cache_hit <= 1.0);
                }
                let n = r1.len() as f64;
                eprintln!(
                    "{name} {} {} | {:.0} | {:.3} | {:.0} | {:.3} | {:.3}",
                    mode.key(),
                    mode.label(),
                    r1.iter().map(|x| x.quads).sum::<f64>() / n,
                    r1.iter().map(|x| x.weighted_error).sum::<f64>(),
                    r1.iter().map(|x| x.pop as f64).sum::<f64>(),
                    r1.iter().map(|x| x.cache_hit as f64).sum::<f64>() / n,
                    r1.iter().map(|x| x.cpu_ms).sum::<f64>() / n
                );
            }
            // Original is exactly the distance LOD over all patches
            let a = run_sage_path(SageMode::Original, &frames, &tabs, &cfg);
            assert_eq!(a[0].quads, levels_quads(&distance_lod_levels(&frames[0], cfg.budget)));
        }
    }
}

#[cfg(test)]
mod limit_floor_tests {
    use super::sage_real_cage_tests::{cage, quad_reference};
    use super::*;

    /// (mean level-5 error, fitted decay, mean floor / geom_err) over every `step`-th quad against `reference(quad)`.
    fn stats(m: &Mesh, step: usize, reference: &dyn Fn(usize, &[Vec3; 4]) -> Box<dyn Fn((f32, f32)) -> Vec3>) -> (f32, f32, f32) {
        let infos = mesh_self_infos(m);
        let (mut floor, mut decay, mut ratio, mut n) = (0.0f32, 0.0f32, 0.0f32, 0u32);
        for qi in (0..m.quads.len()).step_by(step) {
            let q = m.quads[qi];
            let (p, nr) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
            let e = measured_level_errors(&p, &nr, &*reference(qi, &p), 5);
            floor += e[5];
            decay += fit_error_decay(&e);
            ratio += e[5] / infos[qi].geom_err.max(1e-9);
            n += 1;
        }
        let c = n.max(1) as f32;
        (floor / c, decay / c, ratio / c)
    }

    #[test]
    fn floor_on_the_limit_surface_vs_the_analytic_proxy() {
        eprintln!("mesh reference | mean floor(level 5) | fitted decay | mean floor/geom_err");
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            // coarse cage: 384 quads, proxy = analytic shape, limit = Catmull-Clark limit of the cage itself
            let m = cage(8, bump);
            let proxy = stats(&m, 14, &|_, p| Box::new(quad_reference(bump, p)));
            let limit = stats(&m, 14, &|qi, _| Box::new(limit_patch_reference(&m, qi, 2)));
            eprintln!("{name}-coarse proxy | {:.4} | {:.2} | {:.3}", proxy.0, proxy.1, proxy.2);
            eprintln!("{name}-coarse limit | {:.4} | {:.2} | {:.3}", limit.0, limit.1, limit.2);
            // engine-like density: a 96-quad cage refined twice (1536 quads), limit of the refined mesh itself
            let r = refine_mesh_to(weld_by_position(&cage(4, bump), 1e-4), 1536);
            let rl = stats(&r, 100, &|qi, _| Box::new(limit_patch_reference(&r, qi, 2)));
            eprintln!("{name}-refined limit | {:.4} | {:.2} | {:.3}", rl.0, rl.1, rl.2);
            assert!(proxy.0.is_finite() && limit.0.is_finite() && rl.0.is_finite());
            assert!(limit.0 > 0.0 && rl.0 > 0.0);
        }
    }

    #[test]
    fn reference_converges_with_depth() {
        let m = cage(4, 0.35);
        let (a, b) = (limit_patch_reference(&m, 9, 2), limit_patch_reference(&m, 9, 4));
        let mut worst = 0.0f32;
        for j in 0..=8 {
            for i in 0..=8 {
                let uv = (i as f32 / 8.0, j as f32 / 8.0);
                worst = worst.max(a(uv).distance(b(uv)));
            }
        }
        eprintln!("limit reference depth 2 vs 4 max gap {worst:.5}");
        assert!(worst < 0.05, "{worst}");
    }
}

#[cfg(test)]
mod limit_blend_tests {
    use super::sage_real_cage_tests::cage;
    use super::*;

    #[test]
    fn blend_histogram_against_the_limit_surface() {
        eprintln!("mesh | winners 0.75/0.0/0.25/0.5/1.0 | mean max err (patch size) at 0.75 0.0 0.25 0.5 1.0 | mean of per-patch best");
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = refine_mesh_to(weld_by_position(&cage(4, bump), 1e-4), 1536);
            let (mut hist, mut sums, mut best_sum, mut n) = ([0u32; 5], [0.0f64; 5], 0.0f64, 0u32);
            for qi in (0..m.quads.len()).step_by(100) {
                let q = m.quads[qi];
                let (p, nr) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                let reference = limit_patch_reference(&m, qi, 2);
                let errs: Vec<f32> = BLEND_CANDIDATES.iter().map(|&b| patch_geom_error(&p, &nr, b, 16, &reference).0).collect();
                let w = best_blend(&p, &nr, 16, &reference);
                hist[BLEND_CANDIDATES.iter().position(|&b| b == w).unwrap_or(0)] += 1;
                for k in 0..5 {
                    sums[k] += errs[k] as f64;
                }
                best_sum += errs.iter().cloned().fold(f32::MAX, f32::min) as f64;
                n += 1;
                assert!(errs.iter().all(|e| e.is_finite()));
            }
            let c = n as f64;
            eprintln!(
                "{name} | {:?} | {:.4} {:.4} {:.4} {:.4} {:.4} | {:.4}",
                hist,
                sums[0] / c,
                sums[1] / c,
                sums[2] / c,
                sums[3] / c,
                sums[4] / c,
                best_sum / c
            );
            assert!(hist.iter().sum::<u32>() == n && n > 5);
            assert!(best_sum <= sums[0] + 1e-9, "per-patch best cannot be worse than fixed 0.75");
        }
    }

    /// Mean angle (degrees) between the finite-difference surface normal of `f` and of the limit reference, on a 5x5 interior lattice.
    fn mean_normal_angle(f: &dyn Fn((f32, f32)) -> Vec3, r: &dyn Fn((f32, f32)) -> Vec3) -> f32 {
        let nrm = |g: &dyn Fn((f32, f32)) -> Vec3, u: f32, v: f32| -> Vec3 {
            let h = 0.02;
            (g((u + h, v)) - g((u - h, v))).cross(g((u, v + h)) - g((u, v - h))).normalize_or_zero()
        };
        let (mut sum, mut n) = (0.0f32, 0u32);
        for i in 1..=5 {
            for j in 1..=5 {
                let (u, v) = (i as f32 / 6.0, j as f32 / 6.0);
                let (a, b) = (nrm(f, u, v), nrm(r, u, v));
                if a != Vec3::ZERO && b != Vec3::ZERO {
                    sum += a.dot(b).clamp(-1.0, 1.0).acos().to_degrees();
                    n += 1;
                }
            }
        }
        sum / n.max(1) as f32
    }

    #[test]
    fn limit_blend_normal() {
        eprintln!("mesh | mean normal angle to the limit surface (deg) at blend 0.75 / 0.25");
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = refine_mesh_to(weld_by_position(&cage(4, bump), 1e-4), 1536);
            let (mut a75, mut a25, mut n) = (0.0f32, 0.0f32, 0u32);
            for qi in (0..m.quads.len()).step_by(100) {
                let q = m.quads[qi];
                let (p, nr) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                let reference = limit_patch_reference(&m, qi, 2);
                a75 += mean_normal_angle(&|uv| eval_pos_blend_cpu(&p, &nr, uv, blend_for(false)), &reference);
                a25 += mean_normal_angle(&|uv| eval_pos_blend_cpu(&p, &nr, uv, blend_for(true)), &reference);
                n += 1;
            }
            let c = n as f32;
            eprintln!("{name} | {:.3} / {:.3} ({n} patches)", a75 / c, a25 / c);
            assert!(n > 5 && (a75 / c).is_finite() && (a25 / c).is_finite());
        }
    }
}

#[cfg(test)]
mod visible_hold_tests {
    use super::sage_real_cage_tests::{cage, quad_reference};
    use super::*;

    fn sp(imp: f32) -> SagePatch {
        SagePatch { info: PatchSelfInfo { geom_err: 1.0, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 1, age_frames: 0 }, importance: imp, distance: 5.0 }
    }

    #[test]
    fn zero_hold_is_identity_and_hold_expires() {
        let frames = [vec![sp(0.8), sp(0.5)], vec![sp(0.0), sp(0.5)], vec![sp(0.0), sp(0.5)], vec![sp(0.0), sp(0.5)], vec![sp(0.0), sp(0.5)]];
        let mut st = VisibleHold::default();
        for f in &frames {
            let o = hold_visible(&mut st, f, 0);
            assert!(o.iter().zip(f).all(|(a, b)| a.importance == b.importance));
        }
        let mut st = VisibleHold::default();
        let imps: Vec<f32> = frames.iter().map(|f| hold_visible(&mut st, f, 2)[0].importance).collect();
        assert_eq!(imps[0], 0.8);
        assert!(imps[1] > 0.0 && imps[1] < 0.8 && imps[2] > 0.0 && imps[2] < imps[1], "{imps:?}");
        assert_eq!((imps[3], imps[4]), (0.0, 0.0), "expired after hold_frames");
    }

    #[test]
    fn never_exceeds_last_visible_and_survives_resizes_and_bad_values() {
        let mut st = VisibleHold::default();
        hold_visible(&mut st, &[sp(0.6), sp(f32::NAN)], 3);
        let o = hold_visible(&mut st, &[sp(0.0), sp(-1.0)], 3);
        assert!(o[0].importance <= 0.6 && o[0].importance > 0.0);
        assert_eq!(o[1].importance, -1.0, "never visible: passes through untouched");
        let o = hold_visible(&mut st, &[sp(0.0)], 3);
        assert_eq!(o[0].importance, 0.0, "resized state starts empty");
    }

    #[test]
    fn hysteresis_lowers_pop_on_both_cages() {
        eprintln!("cage hold | mean quads | sum weighted err (held patches count) | sum pop (mode C, budget 5000)");
        let cfg = SageRunConfig { budget: 5_000.0, decay: 0.9, floor_frac: 0.4, px_per_unit: 400.0, min_px: 0.05, max_step: 1, hold_frames: 0 };
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = cage(8, bump);
            let infos = mesh_self_infos(&m);
            let tabs: Vec<Vec<f32>> = m
                .quads
                .iter()
                .map(|q| {
                    let (p, n) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                    measured_level_errors(&p, &n, &quad_reference(bump, &p), 5)
                })
                .collect();
            let raw: Vec<Vec<SagePatch>> = (0..12)
                .map(|k| {
                    let a = k as f32 * 0.09;
                    cage_patches(&m, &infos, Vec3::new(3.0 * a.cos() + 3.0 * a.sin(), 2.0, -3.0 * a.sin() + 3.0 * a.cos()), 1.0, 1080.0)
                })
                .collect();
            let mut pops = Vec::new();
            for hold in [0u32, 4] {
                let mut st = VisibleHold::default();
                let frames: Vec<Vec<SagePatch>> = raw.iter().map(|f| hold_visible(&mut st, f, hold)).collect();
                let r = run_sage_path(SageMode::SelfDescribing, &frames, &tabs, &cfg);
                let pop: f64 = r.iter().map(|x| x.pop as f64).sum();
                eprintln!("{name} {hold} | {:.0} | {:.3} | {:.0}", r.iter().map(|x| x.quads).sum::<f64>() / r.len() as f64, r.iter().map(|x| x.weighted_error).sum::<f64>(), pop);
                assert!(r.iter().all(|x| x.quads <= cfg.budget.max(frames[0].len() as f64)));
                pops.push(pop);
            }
            assert!(pops[1] < pops[0], "{name}: hold must lower pop, {pops:?}");
        }
    }
}

#[cfg(test)]
mod disp_level_error_tests {
    use super::*;

    fn sine(res: usize, k: f32) -> Vec<f32> {
        (0..res * res).map(|i| (std::f32::consts::TAU * k * (i % res) as f32 / (res - 1) as f32).sin()).collect()
    }

    #[test]
    fn flat_and_bad_inputs_give_zeros_of_the_right_length() {
        assert_eq!(disp_level_errors(&vec![0.0; 33 * 33], 33, 5), vec![0.0; 6]);
        assert_eq!(disp_level_errors(&vec![0.7; 33 * 33], 33, 5)[5], 0.0);
        assert_eq!(disp_level_errors(&[1.0, 2.0], 33, 4), vec![0.0; 5]);
        assert_eq!(disp_level_errors(&[1.0], 1, 2), vec![0.0; 3]);
        assert_eq!(disp_level_errors(&vec![f32::NAN; 9], 3, 20).len(), 13);
    }

    #[test]
    fn low_frequency_is_monotone_and_ends_at_zero() {
        let e = disp_level_errors(&sine(65, 1.0), 65, 8);
        assert!(e[0] > 0.9, "{e:?}");
        for w in e.windows(2) {
            assert!(w[1] <= w[0] + 1e-6, "{e:?}");
        }
        assert_eq!(e[6], 0.0, "2^6 cells = res - 1: every texel is a node");
        assert_eq!(e[8], 0.0);
    }

    #[test]
    fn high_frequency_needs_deeper_levels() {
        let (lo, hi) = (disp_level_errors(&sine(129, 1.0), 129, 7), disp_level_errors(&sine(129, 8.0), 129, 7));
        assert!(hi[3] > 0.5 && hi[5] < 0.3, "{hi:?}");
        assert!(lo[3] < hi[3] && lo[4] < 0.1, "{lo:?} {hi:?}");
        assert_eq!(hi[7], 0.0);
        assert!(hi.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 2.0 + 1e-6));
    }
}

#[cfg(test)]
mod sculpted_scene_tests {
    use super::*;

    const ML: u32 = 6;
    const RES: usize = 65;

    fn scene(seed: u64) -> (Vec<SagePatch>, Vec<Vec<f32>>) {
        let mut s = seed;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32) / (1u64 << 31) as f32
        };
        let (mut patches, mut tabs) = (Vec::new(), Vec::new());
        for _ in 0..200 {
            let (amp, kx, ky, ph) = (0.02 + 0.3 * r() * r(), 0.5 + 11.0 * r() * r(), 0.5 + 11.0 * r() * r(), r() * 6.28);
            let tile: Vec<f32> = (0..RES * RES)
                .map(|i| amp * ((std::f32::consts::TAU * kx * (i % RES) as f32 / (RES - 1) as f32 + ph).sin() + (std::f32::consts::TAU * ky * (i / RES) as f32 / (RES - 1) as f32).sin()) * 0.5)
                .collect();
            let tab: Vec<f32> = disp_level_errors(&tile, RES, ML).iter().map(|e| e * amp).collect();
            let distance = 1.0 + 60.0 * r();
            patches.push(SagePatch {
                info: PatchSelfInfo { geom_err: tab[0], disp_max: amp, curvature: 0.0, uncertainty: 0, tile_state: 2, age_frames: 0 },
                importance: (0.3 + 0.7 * r()) / (1.0 + distance / 20.0),
                distance,
            });
            tabs.push(tab);
        }
        (patches, tabs)
    }

    fn oracle(w: &[f32], tab: &[Vec<f32>], budget: f64) -> Vec<u32> {
        let mut lv = vec![0u32; w.len()];
        let mut used = w.len() as f64;
        let mut heap = std::collections::BinaryHeap::new();
        let push = |h: &mut std::collections::BinaryHeap<RefineStep>, i: usize, l: u32| {
            if l < ML {
                let u = w[i] as f64 * (tab[i][l as usize] - tab[i][l as usize + 1]) as f64 / (level_quads(l + 1) - level_quads(l));
                if u > 0.0 {
                    h.push(RefineStep { utility: u, idx: i, level: l });
                }
            }
        };
        for i in 0..w.len() {
            push(&mut heap, i, 0);
        }
        while let Some(st) = heap.pop() {
            let extra = level_quads(st.level + 1) - level_quads(st.level);
            if used + extra <= budget {
                used += extra;
                lv[st.idx] = st.level + 1;
                push(&mut heap, st.idx, st.level + 1);
            }
        }
        lv
    }

    /// Reference allocator that looks past zero-gain first steps: repeatedly takes the (patch, target level) jump of any length
    /// with the best weighted error removed per extra quad that still fits `budget` (base cost: every patch at level 0).
    /// On convex tables the best jump is always one level, so it equals `oracle`. Test helper, O(n * levels^2) per pick.
    fn oracle_lookahead(w: &[f32], tab: &[Vec<f32>], budget: f64) -> Vec<u32> {
        let mut lv = vec![0u32; w.len()];
        let mut used = w.len() as f64;
        loop {
            let mut best: Option<(f64, usize, u32)> = None;
            for i in 0..w.len() {
                let l = lv[i];
                for t in l + 1..tab[i].len() as u32 {
                    let extra = level_quads(t) - level_quads(l);
                    let gain = w[i] as f64 * (tab[i][l as usize] - tab[i][t as usize]) as f64;
                    if gain > 0.0 && used + extra <= budget && best.map_or(true, |b| gain / extra > b.0) {
                        best = Some((gain / extra, i, t));
                    }
                }
            }
            let Some((_, i, t)) = best else { return lv };
            used += level_quads(t) - level_quads(lv[i]);
            lv[i] = t;
        }
    }

    fn weighted_err(w: &[f32], tab: &[Vec<f32>], lv: &[u32]) -> f64 {
        (0..w.len()).map(|i| w[i] as f64 * tab[i][lv[i] as usize] as f64).sum()
    }

    #[test]
    fn oracle_lookahead_beats_greedy_on_zero_first_step() {
        let tab = vec![vec![10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![1.0, 0.5, 0.25, 0.125, 0.0625, 0.03, 0.015]];
        let w = [1.0f32, 1.0];
        let (g, l) = (oracle(&w, &tab, 17.0), oracle_lookahead(&w, &tab, 17.0));
        assert!(weighted_err(&w, &tab, &l) < weighted_err(&w, &tab, &g), "greedy {g:?} lookahead {l:?}");
        assert_eq!(l, vec![2, 0]);
    }

    #[test]
    fn oracle_lookahead_respects_budget_and_equals_greedy_on_convex() {
        let convex: Vec<Vec<f32>> = (0..6).map(|i| (0..=ML as i32).map(|l| (1.0 + i as f32) * 0.5f32.powi(l)).collect()).collect();
        let w: Vec<f32> = (0..6).map(|i| 0.3 + 0.1 * i as f32).collect();
        let nonconvex = vec![vec![10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![1.0, 0.5, 0.25, 0.125, 0.0625, 0.03, 0.015]];
        for budget in [6.0, 20.0, 60.0, 150.0, 400.0, 2000.0] {
            let (g, l) = (oracle(&w, &convex, budget), oracle_lookahead(&w, &convex, budget));
            assert_eq!(g, l, "budget {budget}");
            assert!(levels_quads(&l) <= budget.max(6.0));
            let n = oracle_lookahead(&[1.0, 1.0], &nonconvex, budget.min(100.0).max(2.0));
            assert!(levels_quads(&n) <= budget.min(100.0).max(2.0));
        }
    }

    fn quads_at(score: &dyn Fn(&[u32]) -> f64, alloc: &dyn Fn(f64) -> Vec<u32>, target: f64) -> Option<f64> {
        let (lo, hi) = (200.0f64, 1e8f64);
        if score(&alloc(hi)) > target {
            return None;
        }
        let (mut a, mut b) = (lo.ln(), hi.ln());
        for _ in 0..40 {
            let mid = 0.5 * (a + b);
            if score(&alloc(mid.exp())) <= target { b = mid } else { a = mid }
        }
        Some(levels_quads(&alloc(b.exp())))
    }

    #[test]
    fn sculpted_scene_allocator_vs_distance_lod() {
        eprintln!("seed budget | weighted err: oracle model(0.5) fitted distLOD | quads used: oracle model fitted dist");
        let mut eq = Vec::new();
        for seed in [1u64, 2, 3] {
            let (p, tab) = scene(seed);
            let w: Vec<f32> = p.iter().map(|x| x.importance).collect();
            let score = |lv: &[u32]| -> f64 { (0..lv.len()).map(|i| w[i] as f64 * tab[i][lv[i].min(ML) as usize] as f64).sum() };
            let fitted = tab.iter().map(|t| fit_error_decay(t)).sum::<f32>() / tab.len() as f32;
            for budget in [1_000.0, 5_000.0, 30_000.0] {
                let lv = [oracle(&w, &tab, budget), allocate_levels(&p, budget), allocate_levels_decay(&p, budget, fitted), distance_lod_levels(&p, budget)];
                let e: Vec<f64> = lv.iter().map(|l| score(l)).collect();
                let q: Vec<f64> = lv.iter().map(|l| levels_quads(l)).collect();
                eprintln!("{seed} {budget} | {:.4} {:.4} {:.4} {:.4} | {} {} {} {}", e[0], e[1], e[2], e[3], q[0], q[1], q[2], q[3]);
                assert!(q.iter().all(|&x| x <= budget) && e.iter().all(|x| x.is_finite()));
            }
            let target = score(&oracle(&w, &tab, 30_000.0)) * 1.02;
            let r = [
                quads_at(&score, &|b| oracle(&w, &tab, b), target),
                quads_at(&score, &|b| allocate_levels(&p, b), target),
                quads_at(&score, &|b| allocate_levels_decay(&p, b, fitted), target),
                quads_at(&score, &|b| distance_lod_levels(&p, b), target),
            ];
            eprintln!("seed {seed} quads at equal error (oracle@30k +2% = {target:.4}), fitted decay {fitted:.2}: oracle {:?} model {:?} fitted {:?} distLOD {:?}", r[0], r[1], r[2], r[3]);
            eq.push(r);
        }
        assert!(eq.iter().all(|r| r[0].is_some()));
    }
}

#[cfg(test)]
mod sage_measured_score_tests {
    use super::sage_real_cage_tests::{cage, quad_reference};
    use super::*;

    const ML: u32 = 5; // deepest measured level; deeper levels are scored at the level-5 error

    /// Greedy allocator that reads the measured error table directly (upper bound for any decay model).
    fn oracle_levels(w: &[f32], tab: &[Vec<f32>], budget: f64) -> Vec<u32> {
        let mut lv = vec![0u32; w.len()];
        let mut used = w.len() as f64;
        let mut heap = std::collections::BinaryHeap::new();
        let push = |h: &mut std::collections::BinaryHeap<RefineStep>, i: usize, l: u32| {
            if l < ML {
                let u = w[i] as f64 * (tab[i][l as usize] - tab[i][l as usize + 1]) as f64 / (level_quads(l + 1) - level_quads(l));
                if u > 0.0 {
                    h.push(RefineStep { utility: u, idx: i, level: l });
                }
            }
        };
        for i in 0..w.len() {
            push(&mut heap, i, 0);
        }
        while let Some(s) = heap.pop() {
            let extra = level_quads(s.level + 1) - level_quads(s.level);
            if used + extra <= budget {
                used += extra;
                lv[s.idx] = s.level + 1;
                push(&mut heap, s.idx, s.level + 1);
            }
        }
        lv
    }

    #[test]
    fn measured_error_comparison_on_two_real_cages() {
        eprintln!("cage eye budget | measured err: model0.5 fitted oracle distLOD | quads: model fitted oracle dist | fitted decay");
        let eyes = [Vec3::new(0.0, 0.0, 4.0), Vec3::new(3.0, 2.0, 3.0), Vec3::new(0.5, -0.5, 1.8)];
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = cage(8, bump);
            let infos = mesh_self_infos(&m);
            let tabs: Vec<Vec<f32>> = m
                .quads
                .iter()
                .map(|q| {
                    let (p, n) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                    measured_level_errors(&p, &n, &quad_reference(bump, &p), ML)
                })
                .collect();
            let fitted = tabs.iter().map(|t| fit_error_decay(t)).sum::<f32>() / tabs.len() as f32;
            for (k, &eye) in eyes.iter().enumerate() {
                let all = cage_patches(&m, &infos, eye, 1.0, 1080.0);
                let live: Vec<usize> = (0..all.len()).filter(|&i| all[i].importance > 0.0).collect();
                let p: Vec<SagePatch> = live.iter().map(|&i| all[i]).collect();
                let tab: Vec<Vec<f32>> = live.iter().map(|&i| tabs[i].clone()).collect();
                let w: Vec<f32> = p.iter().map(|x| x.importance).collect();
                let score = |lv: &[u32]| -> f64 { (0..lv.len()).map(|i| w[i] as f64 * tab[i][lv[i].min(ML) as usize] as f64).sum() };
                for budget in [1_000.0, 5_000.0, 30_000.0] {
                    let lv = [allocate_levels(&p, budget), allocate_levels_decay(&p, budget, fitted), oracle_levels(&w, &tab, budget), distance_lod_levels(&p, budget)];
                    let e: Vec<f64> = lv.iter().map(|l| score(l)).collect();
                    let q: Vec<f64> = lv.iter().map(|l| levels_quads(l)).collect();
                    eprintln!("{name} {k} {budget} | {:.4} {:.4} {:.4} {:.4} | {} {} {} {} | {fitted:.2}", e[0], e[1], e[2], e[3], q[0], q[1], q[2], q[3]);
                    assert!(q.iter().all(|&x| x <= budget));
                    assert!(e[2] <= e[0] + 1e-9 && e[2] <= e[1] + 1e-9 && e[2] <= e[3] + 1e-9, "oracle must be best");
                }
            }
        }
    }
}

#[cfg(test)]
mod equal_error_tests {
    use super::sage_real_cage_tests::{cage, quad_reference};
    use super::*;

    const ML: u32 = 5;

    /// Smallest budget (bisection in log space, `lo`..`hi`) for which `alloc` reaches `target` measured error; returns the quads that
    /// assignment really uses, or None when even `hi` does not reach it.
    fn quads_at_error(score: &dyn Fn(&[u32]) -> f64, alloc: &dyn Fn(f64) -> Vec<u32>, target: f64, lo: f64, hi: f64) -> Option<f64> {
        if score(&alloc(hi)) > target {
            return None;
        }
        let (mut a, mut b) = (lo.ln(), hi.ln());
        for _ in 0..40 {
            let mid = 0.5 * (a + b);
            if score(&alloc(mid.exp())) <= target { b = mid } else { a = mid }
        }
        let lv = alloc(b.exp());
        assert!(levels_quads(&lv) <= b.exp() + 1e-6);
        Some(levels_quads(&lv))
    }

    #[test]
    fn quads_needed_at_equal_error_on_two_real_cages() {
        eprintln!("cage eye | target err (oracle+2%) | quads needed: oracle distLOD decay(fitted) floor(0.4, min_gain)");
        let eyes = [Vec3::new(0.0, 0.0, 4.0), Vec3::new(3.0, 2.0, 3.0), Vec3::new(0.5, -0.5, 1.8)];
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = cage(8, bump);
            let infos = mesh_self_infos(&m);
            let tabs: Vec<Vec<f32>> = m
                .quads
                .iter()
                .map(|q| {
                    let (p, n) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                    measured_level_errors(&p, &n, &quad_reference(bump, &p), ML)
                })
                .collect();
            let fitted = tabs.iter().map(|t| fit_error_decay(t)).sum::<f32>() / tabs.len() as f32;
            for (k, &eye) in eyes.iter().enumerate() {
                let all = cage_patches(&m, &infos, eye, 1.0, 1080.0);
                let live: Vec<usize> = (0..all.len()).filter(|&i| all[i].importance > 0.0).collect();
                if live.is_empty() {
                    continue;
                }
                let p: Vec<SagePatch> = live.iter().map(|&i| all[i]).collect();
                let tab: Vec<Vec<f32>> = live.iter().map(|&i| tabs[i].clone()).collect();
                let w: Vec<f32> = p.iter().map(|x| x.importance).collect();
                let score = |lv: &[u32]| -> f64 { (0..lv.len()).map(|i| w[i] as f64 * tab[i][lv[i].min(ML) as usize] as f64).sum() };
                // Oracle stopping point: the error it reaches with a huge budget, plus 2%.
                let oracle = |b: f64| -> Vec<u32> {
                    let mut lv = vec![0u32; w.len()];
                    let mut used = w.len() as f64;
                    let mut heap = std::collections::BinaryHeap::new();
                    let push = |h: &mut std::collections::BinaryHeap<RefineStep>, i: usize, l: u32| {
                        if l < ML {
                            let u = w[i] as f64 * (tab[i][l as usize] - tab[i][l as usize + 1]) as f64 / (level_quads(l + 1) - level_quads(l));
                            if u > 0.0 {
                                h.push(RefineStep { utility: u, idx: i, level: l });
                            }
                        }
                    };
                    for i in 0..w.len() {
                        push(&mut heap, i, 0);
                    }
                    while let Some(s) = heap.pop() {
                        let extra = level_quads(s.level + 1) - level_quads(s.level);
                        if used + extra <= b {
                            used += extra;
                            lv[s.idx] = s.level + 1;
                            push(&mut heap, s.idx, s.level + 1);
                        }
                    }
                    lv
                };
                let (lo, hi) = (p.len() as f64, 1e9);
                let target = score(&oracle(hi)) * 1.02;
                let mean_ge = p.iter().map(|x| x.importance as f64 * x.info.geom_err as f64).sum::<f64>() / p.len() as f64;
                let min_gain = (0.01 * mean_ge) as f32;
                let q_or = quads_at_error(&score, &oracle, target, lo, hi);
                let q_dist = quads_at_error(&score, &|b| distance_lod_levels(&p, b), target, lo, hi);
                let q_dec = quads_at_error(&score, &|b| allocate_levels_decay(&p, b, fitted), target, lo, hi);
                let q_flo = quads_at_error(&score, &|b| allocate_levels_floor(&p, b, fitted, 0.4, min_gain), target, lo, hi);
                let f = |q: Option<f64>| q.map_or("unreached".to_string(), |x| format!("{x}"));
                eprintln!("{name} {k} | {target:.4} | {} {} {} {} | min_gain {min_gain:.2e}", f(q_or), f(q_dist), f(q_dec), f(q_flo));
                assert!(q_or.is_some(), "the oracle reaches its own target by construction");
            }
        }
    }
}

#[cfg(test)]
mod floor_predictor_tests {
    use super::sage_real_cage_tests::{cage, quad_reference};
    use super::*;

    fn pearson(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for i in 0..a.len() {
            sab += (a[i] - ma) * (b[i] - mb);
            saa += (a[i] - ma).powi(2);
            sbb += (b[i] - mb).powi(2);
        }
        if saa <= 0.0 || sbb <= 0.0 { 0.0 } else { sab / (saa * sbb).sqrt() }
    }

    fn ranks(v: &[f64]) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0; v.len()];
        for (rank, &i) in idx.iter().enumerate() {
            r[i] = rank as f64;
        }
        r
    }

    #[test]
    fn correlation_helpers() {
        let a = [1.0, 2.0, 3.0, 4.0];
        assert!((pearson(&a, &[2.0, 4.0, 6.0, 8.0]) - 1.0).abs() < 1e-12);
        assert!((pearson(&a, &[8.0, 6.0, 4.0, 2.0]) + 1.0).abs() < 1e-12);
        assert_eq!(pearson(&a, &[1.0; 4]), 0.0);
        assert_eq!(ranks(&[10.0, 30.0, 20.0]), vec![0.0, 2.0, 1.0]);
    }

    #[test]
    fn does_geom_err_predict_the_measured_floor() {
        eprintln!("cage | pearson(geom_err, floor) spearman | pearson(curvature, floor) spearman | mean floor / mean geom_err");
        for (name, bump) in [("sphere", 0.0f32), ("bumpy", 0.35)] {
            let m = cage(8, bump);
            let infos = mesh_self_infos(&m);
            let floor: Vec<f64> = m
                .quads
                .iter()
                .map(|q| {
                    let (p, n) = (q.map(|i| m.pos[i as usize]), q.map(|i| m.nrm[i as usize]));
                    measured_level_errors(&p, &n, &quad_reference(bump, &p), 5)[5] as f64
                })
                .collect();
            let ge: Vec<f64> = infos.iter().map(|i| i.geom_err as f64).collect();
            let cu: Vec<f64> = infos.iter().map(|i| i.curvature as f64).collect();
            let (rf, rg, rc) = (ranks(&floor), ranks(&ge), ranks(&cu));
            eprintln!(
                "{name} | {:.2} {:.2} | {:.2} {:.2} | {:.3}",
                pearson(&ge, &floor),
                pearson(&rg, &rf),
                pearson(&cu, &floor),
                pearson(&rc, &rf),
                floor.iter().sum::<f64>() / ge.iter().sum::<f64>().max(1e-12)
            );
            assert!(floor.iter().all(|x| x.is_finite()) && ge.iter().all(|x| x.is_finite()));
        }
    }
}

/// Consecutive tile levels drawn the same way (indexed with a shared index-buffer kind, or procedural).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrawGroup {
    first: usize,
    last: usize, // inclusive
    indexed: bool,
}

/// Groups levels 0..nl into runs: levels <= idx_max are indexed, the rest procedural. Pure, no GPU use.
#[allow(dead_code)]
fn plan_level_draws(nl: usize, idx_max: usize) -> Vec<DrawGroup> {
    let mut out: Vec<DrawGroup> = Vec::new();
    for l in 0..nl {
        let indexed = l <= idx_max;
        match out.last_mut() {
            Some(g) if g.indexed == indexed => g.last = l,
            _ => out.push(DrawGroup { first: l, last: l, indexed }),
        }
    }
    out
}

#[cfg(test)]
mod plan_level_draws_tests {
    use super::*;

    #[test]
    fn plan_level_draws_groups() {
        assert!(plan_level_draws(0, 9).is_empty());
        // current engine constants: every level is indexed, one group
        assert_eq!(plan_level_draws(NL, IDX_MAX), vec![DrawGroup { first: 0, last: NL - 1, indexed: true }]);
        // hypothetical split: indexed 0..=9, procedural 10..12
        assert_eq!(
            plan_level_draws(13, 9),
            vec![DrawGroup { first: 0, last: 9, indexed: true }, DrawGroup { first: 10, last: 12, indexed: false }]
        );
        // only level 0 indexed
        assert_eq!(plan_level_draws(3, 0), vec![DrawGroup { first: 0, last: 0, indexed: true }, DrawGroup { first: 1, last: 2, indexed: false }]);
    }

    #[test]
    fn plan_level_draws_covers_every_level_once() {
        for nl in 0..16 {
            for im in 0..16 {
                let g = plan_level_draws(nl, im);
                let covered: usize = g.iter().map(|x| x.last - x.first + 1).sum();
                assert_eq!(covered, nl);
            }
        }
    }
}

/// Optional device features the engine asks for: only those the adapter really has.
fn pick_features(avail: wgpu::Features) -> wgpu::Features {
    avail & (wgpu::Features::POLYGON_MODE_LINE | wgpu::Features::MULTI_DRAW_INDIRECT | wgpu::Features::TIMESTAMP_QUERY)
}

/// Milliseconds between two GPU timestamp ticks of a queue whose tick length is `period_ns` nanoseconds
/// (`Queue::get_timestamp_period`). None when `end < begin` (counter wrapped or unwritten), or the period is not finite and > 0.
#[allow(dead_code)]
fn ticks_to_ms(begin: u64, end: u64, period_ns: f32) -> Option<f64> {
    if end < begin || !period_ns.is_finite() || period_ns <= 0.0 {
        return None;
    }
    Some((end - begin) as f64 * period_ns as f64 * 1e-6)
}

#[cfg(test)]
mod pick_features_tests {
    use super::*;

    #[test]
    fn ticks_to_ms_cases() {
        assert_eq!(ticks_to_ms(0, 1000, 1.0), Some(0.001));
        assert!((ticks_to_ms(10, 2_000_010, 1.0).unwrap() - 2.0).abs() < 1e-12);
        assert!((ticks_to_ms(0, 1_000_000, 52.0).unwrap() - 52.0).abs() < 1e-9);
        assert_eq!(ticks_to_ms(5, 5, 1.0), Some(0.0));
        assert_eq!(ticks_to_ms(9, 5, 1.0), None);
        for bad in [f32::NAN, 0.0, -1.0, f32::INFINITY] {
            assert_eq!(ticks_to_ms(0, 10, bad), None);
        }
    }

    #[test]
    fn pick_features_only_available_ones() {
        assert_eq!(pick_features(wgpu::Features::empty()), wgpu::Features::empty());
        let all = wgpu::Features::POLYGON_MODE_LINE | wgpu::Features::MULTI_DRAW_INDIRECT | wgpu::Features::TIMESTAMP_QUERY;
        let p = pick_features(all);
        assert!(p.contains(wgpu::Features::POLYGON_MODE_LINE) && p.contains(wgpu::Features::MULTI_DRAW_INDIRECT));
        assert!(p.contains(wgpu::Features::TIMESTAMP_QUERY));
        assert_eq!(pick_features(wgpu::Features::TIMESTAMP_QUERY), wgpu::Features::TIMESTAMP_QUERY);
        assert_eq!(pick_features(wgpu::Features::MULTI_DRAW_INDIRECT), wgpu::Features::MULTI_DRAW_INDIRECT);
    }
}

/// CPU mirror (f32, same operation order) of the uv expression in `vs_core` (src/shader.wgsl):
/// `ntx = f32(lo) + f32(hi) * 2^32; uv = ntx / 2^d + (gi / r) / 2^d`. For tests/measurements only.
#[allow(dead_code)]
fn shader_uv_f32(tx: u64, ty: u64, d: u32, gi: u32, gj: u32, r: u32) -> [f32; 2] {
    let n = |t: u64| (t & 0xFFFF_FFFF) as u32 as f32 + (t >> 32) as u32 as f32 * 4294967296.0;
    let kk = (d as f32).exp2();
    let uvt = [gi as f32 / r as f32, gj as f32 / r as f32];
    [n(tx) / kk + uvt[0] / kk, n(ty) / kk + uvt[1] / kk]
}

/// f64 reference for `shader_uv_f32`.
#[allow(dead_code)]
fn shader_uv_f64(tx: u64, ty: u64, d: u32, gi: u32, gj: u32, r: u32) -> [f64; 2] {
    let k = 2f64.powi(d as i32);
    [(tx as f64 + gi as f64 / r as f64) / k, (ty as f64 + gj as f64 / r as f64) / k]
}

#[cfg(test)]
mod uv_f32_error_tests {
    use super::*;

    /// Max uv error at quadtree depth `d` (tile level 9, r = 512), in units of the finest quad 2^-(d+9).
    fn max_err_quads(d: u32) -> f64 {
        let r = 1u32 << TILE_LEVEL;
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ d as u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 11
        };
        let mask = if d >= 63 { u64::MAX } else { (1u64 << d) - 1 };
        let mut worst = 0f64;
        for i in 0..2000u32 {
            // include the far corner (tile index 2^d - 1, last vertex) where f32 uv in [0,1) is coarsest
            let (tx, ty, gi, gj) = if i < 4 { (mask, mask, r, r) } else { (rnd() & mask, rnd() & mask, (rnd() % (r as u64 + 1)) as u32, (rnd() % (r as u64 + 1)) as u32) };
            let a = shader_uv_f32(tx, ty, d, gi, gj, r);
            let b = shader_uv_f64(tx, ty, d, gi, gj, r);
            let quad = 2f64.powi(-(d as i32 + TILE_LEVEL as i32));
            for k in 0..2 {
                worst = worst.max((a[k] as f64 - b[k]).abs() / quad);
            }
        }
        worst
    }

    #[test]
    fn uv_f32_error() {
        eprintln!("depth total_level | max uv error in finest quads");
        let mut first_bad = None;
        let mut prev = 0f64;
        for d in 0..=30u32 {
            let e = max_err_quads(d);
            eprintln!("{d} {} | {e:.3}", d + TILE_LEVEL as u32);
            assert!(e.is_finite());
            if first_bad.is_none() && e > 1.0 {
                first_bad = Some(d);
            }
            if d == 0 {
                assert!(e <= 1.0, "depth 0 must be exact to a finest quad, got {e}");
            }
            prev = prev.max(e);
        }
        eprintln!("first depth with error > 1 finest quad: {first_bad:?}, worst overall {prev:.1}");
        assert!(first_bad.is_some(), "f32 uv must run out of precision somewhere in depth 0..=30");
    }
}

/// Two-float (hi, lo) representation of one uv coordinate `(tx + gi/r) / 2^d`: `hi` is the f32 nearest to the exact
/// value, `lo` the f32 nearest to the remainder (double-float). Pure CPU prototype; exact value computed in f64
/// (tx < 2^53 so tx, gi/r and the power of two are exact).
#[allow(dead_code)]
fn split_uv(tx: u64, d: u32, gi: u32, r: u32) -> (f32, f32) {
    let exact = (tx as f64 + gi as f64 / r as f64) / 2f64.powi(d as i32);
    let hi = exact as f32;
    (hi, (exact - hi as f64) as f32)
}

#[allow(dead_code)]
fn join_uv(hi: f32, lo: f32) -> f64 {
    hi as f64 + lo as f64
}

#[cfg(test)]
mod split_uv_tests {
    use super::*;

    #[test]
    fn split_uv_round_trip() {
        let r = 1u32 << TILE_LEVEL;
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 11
        };
        for d in 0..=40u32 {
            let mask = (1u64 << d) - 1;
            let quad = 2f64.powi(-(d as i32 + TILE_LEVEL as i32));
            let mut worst = 0f64;
            for i in 0..1000u32 {
                let (tx, gi) = if i < 2 { (mask, r) } else { (rnd() & mask, (rnd() % (r as u64 + 1)) as u32) };
                let (hi, lo) = split_uv(tx, d, gi, r);
                let exact = (tx as f64 + gi as f64 / r as f64) / 2f64.powi(d as i32);
                worst = worst.max((join_uv(hi, lo) - exact).abs() / quad);
                assert!(lo.abs() <= hi.abs() * 2f32.powi(-23) + f32::MIN_POSITIVE, "lo must be below one ulp of hi");
            }
            assert!(worst <= 0.5, "depth {d}: hi/lo error {worst} finest quads");
        }
    }
}

/// Deterministic edge table of a quad mesh. Returns (unique edges sorted by (min,max), edge id of each quad side
/// `k` = edge (q[k], q[k+1]), number of incident quad sides per edge). Replaces HashMap iteration whose order is
/// randomised per process.
#[allow(dead_code)]
fn quad_edge_table(quads: &[[u32; 4]]) -> (Vec<(u32, u32)>, Vec<[u32; 4]>, Vec<u8>) {
    let mut keys: Vec<(u32, u32, u32)> = Vec::with_capacity(quads.len() * 4); // (min, max, quad*4+slot)
    for (fi, q) in quads.iter().enumerate() {
        for k in 0..4 {
            let (a, b) = (q[k], q[(k + 1) % 4]);
            keys.push((a.min(b), a.max(b), (fi * 4 + k) as u32));
        }
    }
    keys.sort_unstable();
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut count: Vec<u8> = Vec::new();
    let mut side = vec![[0u32; 4]; quads.len()];
    for &(a, b, s) in &keys {
        if edges.last() != Some(&(a, b)) {
            edges.push((a, b));
            count.push(0);
        }
        let id = edges.len() - 1;
        count[id] = count[id].saturating_add(1);
        side[(s / 4) as usize][(s % 4) as usize] = id as u32;
    }
    (edges, side, count)
}

#[cfg(test)]
mod quad_edge_table_tests {
    use super::*;

    #[test]
    fn quad_edge_table_closed_cube() {
        // cube cage: 8 vertices, 6 quads, 12 edges, every edge shared by 2 quads
        let q: Vec<[u32; 4]> = vec![[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]];
        let (e, side, cnt) = quad_edge_table(&q);
        assert_eq!(e.len(), 12);
        assert_eq!(e.len(), 2 * q.len());
        assert!(cnt.iter().all(|&c| c == 2));
        assert!(e.windows(2).all(|w| w[0] < w[1]), "edges must be sorted and unique");
        for (fi, qq) in q.iter().enumerate() {
            for k in 0..4 {
                let (a, b) = (qq[k], qq[(k + 1) % 4]);
                assert_eq!(e[side[fi][k] as usize], (a.min(b), a.max(b)));
            }
        }
        assert_eq!(quad_edge_table(&q), (e, side, cnt));
    }

    #[test]
    fn quad_edge_table_open_grid_has_boundary() {
        // 2x1 grid of quads: 6 vertices, 7 edges; 1 shared, 6 boundary
        let q: Vec<[u32; 4]> = vec![[0, 1, 4, 3], [1, 2, 5, 4]];
        let (e, _, cnt) = quad_edge_table(&q);
        assert_eq!(e.len(), 7);
        assert_eq!(cnt.iter().filter(|&&c| c == 2).count(), 1);
        assert_eq!(cnt.iter().filter(|&&c| c == 1).count(), 6);
    }
}

/// One Catmull-Clark step with the same formulas as the loop body of `refine_mesh_to`, but on the sorted edge table of
/// `quad_edge_table`: vertex layout [old verts | face points | edge points in sorted edge order], so the result does not
/// depend on HashMap iteration order. Edges with exactly 2 incident quad sides are interior; all others use the boundary rule.
#[allow(dead_code)]
fn refine_once_det(m: &Mesh) -> Mesh {
    let nth = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).max(1);
    refine_once_with(m, nth, 4096)
}

/// `n` results of `f(0..n)` in index order, computed on up to `nth` scoped threads (serial when `nth <= 1` or `n < min_par`).
/// Results are concatenated in chunk order, so the output never depends on the thread count.
#[allow(dead_code)]
fn par_collect<T: Send, F: Fn(usize) -> T + Sync>(n: usize, nth: usize, min_par: usize, f: F) -> Vec<T> {
    if nth <= 1 || n < min_par.max(2) {
        return (0..n).map(&f).collect();
    }
    let chunk = (n + nth - 1) / nth;
    let f = &f;
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..n).step_by(chunk).map(|lo| sc.spawn(move || (lo..(lo + chunk).min(n)).map(f).collect::<Vec<T>>())).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// `refine_once_det` with explicit thread count and parallel threshold. The per-quad / per-vertex maps run in parallel;
/// all scatter-adds stay serial in quad order, so the result is byte-identical for every `nth`.
#[allow(dead_code)]
fn refine_once_with(m: &Mesh, nth: usize, min_par: usize) -> Mesh {
    let (nv, nq) = (m.pos.len(), m.quads.len());
    let (edges, side, count) = quad_edge_table(&m.quads);
    let fpts: Vec<Vec3> = par_collect(nq, nth, min_par, |fi| {
        let q = &m.quads[fi];
        (m.pos[q[0] as usize] + m.pos[q[1] as usize] + m.pos[q[2] as usize] + m.pos[q[3] as usize]) * 0.25
    });
    let mut efaces = vec![[0usize; 2]; edges.len()];
    let mut efill = vec![0u8; edges.len()];
    let mut fsum = vec![Vec3::ZERO; nv];
    let mut cnt = vec![0u32; nv];
    for (fi, q) in m.quads.iter().enumerate() {
        for k in 0..4 {
            let e = side[fi][k] as usize;
            if efill[e] < 2 {
                efaces[e][efill[e] as usize] = fi;
                if efill[e] == 0 {
                    efaces[e][1] = fi;
                }
            }
            efill[e] = efill[e].saturating_add(1);
            fsum[q[k] as usize] += fpts[fi];
            cnt[q[k] as usize] += 1;
        }
    }
    let mut rsum = vec![Vec3::ZERO; nv];
    let mut bsum = vec![Vec3::ZERO; nv];
    let mut bcnt = vec![0u32; nv];
    let mut epos: Vec<Vec3> = Vec::with_capacity(edges.len());
    for (ei, &(a, b)) in edges.iter().enumerate() {
        let (pa, pb) = (m.pos[a as usize], m.pos[b as usize]);
        let mid = (pa + pb) * 0.5;
        rsum[a as usize] += mid;
        rsum[b as usize] += mid;
        if count[ei] == 2 {
            epos.push((pa + pb + fpts[efaces[ei][0]] + fpts[efaces[ei][1]]) * 0.25);
        } else {
            bsum[a as usize] += pb;
            bsum[b as usize] += pa;
            bcnt[a as usize] += 1;
            bcnt[b as usize] += 1;
            epos.push(mid);
        }
    }
    let mut np: Vec<Vec3> = par_collect(nv, nth, min_par, |v| {
        let p = m.pos[v];
        let n = cnt[v] as f32;
        if bcnt[v] > 0 {
            if bcnt[v] == 2 { p * 0.75 + bsum[v] * 0.125 } else { p }
        } else if n > 0.0 {
            (fsum[v] / n + rsum[v] / n * 2.0 + p * (n - 3.0)) / n
        } else {
            p
        }
    });
    np.reserve(nq + epos.len());
    np.extend_from_slice(&fpts);
    np.extend_from_slice(&epos);
    let quads: Vec<[u32; 4]> = par_collect(nq, nth, min_par, |fi| {
        let q = &m.quads[fi];
        let f = (nv + fi) as u32;
        let e = |k: usize| (nv + nq) as u32 + side[fi][k];
        [[q[0], e(0), f, e(3)], [q[1], e(1), f, e(0)], [q[2], e(2), f, e(1)], [q[3], e(3), f, e(2)]]
    })
    .into_iter()
    .flatten()
    .collect();
    let mut nn = vec![Vec3::ZERO; np.len()];
    let fnrms: Vec<Vec3> = par_collect(quads.len(), nth, min_par, |i| {
        let q = &quads[i];
        (np[q[2] as usize] - np[q[0] as usize]).cross(np[q[3] as usize] - np[q[1] as usize])
    });
    for (q, fnrm) in quads.iter().zip(&fnrms) {
        for &i in q {
            nn[i as usize] += *fnrm;
        }
    }
    for n in nn.iter_mut() {
        let z = n.normalize_or_zero();
        *n = if z == Vec3::ZERO { Vec3::Y } else { z };
    }
    Mesh { pos: np, nrm: nn, quads }
}

#[cfg(test)]
mod refine_once_det_tests {
    use super::*;

    fn cube(bump: bool) -> Mesh {
        let mut pos: Vec<Vec3> = (0..8).map(|i| Vec3::new(if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 })).collect();
        if bump {
            for (i, p) in pos.iter_mut().enumerate() {
                *p += Vec3::new((i as f32 * 1.7).sin(), (i as f32 * 2.3).cos(), (i as f32 * 0.9).sin()) * 0.15;
            }
        }
        let nrm = pos.iter().map(|p| p.normalize()).collect();
        let quads = vec![[0, 1, 3, 2], [4, 6, 7, 5], [0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6]];
        Mesh { pos, nrm, quads }
    }

    fn keyed(m: &Mesh) -> Vec<([i64; 3], [Vec3; 4], [Vec3; 4])> {
        let mut v: Vec<_> = m
            .quads
            .iter()
            .map(|q| {
                let p = [m.pos[q[0] as usize], m.pos[q[1] as usize], m.pos[q[2] as usize], m.pos[q[3] as usize]];
                let n = [m.nrm[q[0] as usize], m.nrm[q[1] as usize], m.nrm[q[2] as usize], m.nrm[q[3] as usize]];
                let c = (p[0] + p[1] + p[2] + p[3]) * 0.25;
                ([(c.x * 1000.0).round() as i64, (c.y * 1000.0).round() as i64, (c.z * 1000.0).round() as i64], p, n)
            })
            .collect();
        v.sort_by_key(|x| x.0);
        v
    }

    #[test]
    fn refine_once_det_matches_reference_step() {
        for bump in [false, true] {
            let m = cube(bump);
            let det = refine_once_det(&m);
            let refm = refine_mesh_to_ref(cube(bump), 7); // exactly one step: 6 -> 24 quads
            assert_eq!((det.quads.len(), det.pos.len()), (refm.quads.len(), refm.pos.len()));
            let (a, b) = (keyed(&det), keyed(&refm));
            for (x, y) in a.iter().zip(b.iter()) {
                assert_eq!(x.0, y.0);
                for k in 0..4 {
                    assert!((x.1[k] - y.1[k]).length() < 1e-5, "bump={bump} position mismatch");
                    assert!((x.2[k] - y.2[k]).length() < 1e-4, "bump={bump} normal mismatch");
                }
            }
        }
    }

    #[test]
    fn refine_once_det_is_deterministic() {
        let a = refine_once_det(&refine_once_det(&cube(true)));
        let b = refine_once_det(&refine_once_det(&cube(true)));
        assert_eq!(a.quads, b.quads);
        assert!(a.pos.iter().zip(&b.pos).all(|(x, y)| x.to_array().map(f32::to_bits) == y.to_array().map(f32::to_bits)));
        assert!(a.nrm.iter().zip(&b.nrm).all(|(x, y)| x.to_array().map(f32::to_bits) == y.to_array().map(f32::to_bits)));
    }
}

#[cfg(test)]
mod refine_once_par_tests {
    use super::*;

    #[test]
    fn refine_once_par_identical_for_every_thread_count() {
        let pos: Vec<Vec3> = (0..8).map(|i| Vec3::new(if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 }) + Vec3::new((i as f32).sin(), (i as f32 * 1.3).cos(), 0.2) * 0.1).collect();
        let nrm = pos.iter().map(|p| p.normalize()).collect();
        let mut m = Mesh { pos, nrm, quads: vec![[0, 1, 3, 2], [4, 6, 7, 5], [0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6]] };
        for _ in 0..3 {
            let base = refine_once_with(&m, 1, 0);
            for nth in [2usize, 3, 8] {
                let t = refine_once_with(&m, nth, 0);
                assert_eq!(t.quads, base.quads, "quads differ at {nth} threads");
                assert!(t.pos.iter().zip(&base.pos).all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)), "pos differ at {nth} threads");
                assert!(t.nrm.iter().zip(&base.nrm).all(|(a, b)| a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)), "nrm differ at {nth} threads");
            }
            m = base;
        }
    }

    #[test]
    fn par_collect_keeps_order() {
        for n in [0usize, 1, 2, 7, 100] {
            for nth in [1usize, 2, 5, 16] {
                assert_eq!(par_collect(n, nth, 0, |i| i * 3), (0..n).map(|i| i * 3).collect::<Vec<_>>());
            }
        }
    }
}

#[cfg(test)]
mod refine_switch_tests {
    use super::*;

    fn cube() -> Mesh {
        let pos: Vec<Vec3> = (0..8).map(|i| Vec3::new(if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 })).collect();
        let nrm = pos.iter().map(|p| p.normalize()).collect();
        Mesh { pos, nrm, quads: vec![[0, 1, 3, 2], [4, 6, 7, 5], [0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6]] }
    }

    #[test]
    fn refine_mesh_to_matches_reference_counts_and_bounds() {
        let (a, b) = (refine_mesh_to(cube(), 1000), refine_mesh_to_ref(cube(), 1000));
        assert_eq!((a.quads.len(), a.pos.len()), (b.quads.len(), b.pos.len()));
        let ext = |m: &Mesh| m.pos.iter().fold(Vec3::ZERO, |e, p| e.max(p.abs()));
        assert!((ext(&a) - ext(&b)).length() < 1e-4);
        assert!(a.quads.iter().all(|q| q.iter().all(|&i| (i as usize) < a.pos.len())));
    }

    /// Timing (not run by default): `cargo test --release refine_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn refine_timing_old_vs_new() {
        let t0 = std::time::Instant::now();
        let old = refine_mesh_to_ref(cube(), 200_000);
        let t1 = std::time::Instant::now();
        let new = refine_mesh_to(cube(), 200_000);
        let t2 = std::time::Instant::now();
        eprintln!("quads {} / {}: old {:?}, new {:?}", old.quads.len(), new.quads.len(), t1 - t0, t2 - t1);
    }
}

/// Dominant spatial frequency of a `res x res` displacement tile, in periods per tile (0 for flat or too small tiles).
/// Per axis: take the second difference of each row (column) after removing its mean; for a pure sine of `k` periods the
/// ratio rms(second diff) / rms(value) is exactly `2 - 2cos(2*pi*k*h)` (h = 1/(res-1)), so `k = acos(1 - ratio/2) / (2*pi*h)`.
/// Energy-weighted over all rows/columns; non-finite texels count as 0. Returns the larger of the two axes.
#[allow(dead_code)]
fn detail_frequency(tile: &[f32], res: usize) -> f32 {
    if res < 3 || tile.len() != res * res {
        return 0.0;
    }
    let t: Vec<f64> = tile.iter().map(|&x| if x.is_finite() { x as f64 } else { 0.0 }).collect();
    let axis = |at: &dyn Fn(usize, usize) -> f64| -> f64 {
        let (mut e2, mut ev) = (0.0f64, 0.0f64);
        for a in 0..res {
            let mean = (0..res).map(|b| at(a, b)).sum::<f64>() / res as f64;
            for b in 0..res {
                let v = at(a, b) - mean;
                ev += v * v;
            }
            for b in 1..res - 1 {
                let s = at(a, b - 1) - 2.0 * at(a, b) + at(a, b + 1);
                e2 += s * s;
            }
        }
        if ev <= 1e-24 {
            return 0.0;
        }
        // e2 sums res-2 samples per line, ev sums res: rescale to per-sample means
        let ratio = ((e2 / (res - 2) as f64) / (ev / res as f64)).sqrt().clamp(0.0, 4.0);
        (1.0 - ratio / 2.0).clamp(-1.0, 1.0).acos() / (std::f64::consts::TAU / (res - 1) as f64)
    };
    let kx = axis(&|row, col| t[row * res + col]);
    let ky = axis(&|col, row| t[row * res + col]);
    kx.max(ky) as f32
}

/// SAGE: build a `PatchSelfInfo` from a sculpted `res` x `res` displacement tile. `peak` = largest finite |texel|;
/// `disp_max = peak * patch_scale`; `geom_err = disp_level_errors(tile, res, max_level)[0] * peak * patch_scale` (what the coarsest
/// lattice misses, in world displacement units); `curvature` = largest |second difference| along rows and columns in uv units
/// (`d2 * (res-1)^2`) times `patch_scale`. `tile_state` = 2 (dirty, freshly measured), `uncertainty` 0, `age_frames` 0.
/// Flat, non-finite-only or badly sized tiles and non-finite or negative `patch_scale` give all-zero measurements.
#[allow(dead_code)]
fn tile_descriptor(tile: &[f32], res: usize, max_level: u32, patch_scale: f32) -> PatchSelfInfo {
    let mut info = PatchSelfInfo { geom_err: 0.0, disp_max: 0.0, curvature: 0.0, uncertainty: 0, tile_state: 2, age_frames: 0 };
    if res < 2 || tile.len() != res * res || !patch_scale.is_finite() || patch_scale <= 0.0 {
        return info;
    }
    let t: Vec<f32> = tile.iter().map(|&x| if x.is_finite() { x } else { 0.0 }).collect();
    let peak = t.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak <= 0.0 {
        return info;
    }
    info.disp_max = peak * patch_scale;
    info.geom_err = disp_level_errors(&t, res, max_level)[0] * peak * patch_scale;
    let mut d2 = 0.0f32;
    for a in 0..res {
        for b in 1..res.saturating_sub(1) {
            d2 = d2.max((t[a * res + b - 1] - 2.0 * t[a * res + b] + t[a * res + b + 1]).abs());
            d2 = d2.max((t[(b - 1) * res + a] - 2.0 * t[b * res + a] + t[(b + 1) * res + a]).abs());
        }
    }
    info.curvature = d2 * ((res - 1) * (res - 1)) as f32 * patch_scale;
    info
}

#[cfg(test)]
mod tile_descriptor_tests {
    use super::*;

    fn sine(res: usize, k: f32, amp: f32) -> Vec<f32> {
        (0..res * res).map(|i| amp * (std::f32::consts::PI * k * (i % res) as f32 / (res - 1) as f32).sin()).collect()
    }

    #[test]
    fn grows_with_frequency_at_fixed_amplitude() {
        let d: Vec<PatchSelfInfo> = [1.0f32, 2.0, 3.0].iter().map(|&k| tile_descriptor(&sine(33, k, 0.2), 33, 5, 1.0)).collect();
        assert!(d.windows(2).all(|w| w[0].curvature < w[1].curvature), "curvature {d:?}");
        assert!(d[0].geom_err > 0.0);
        assert!(d.iter().all(|x| (x.disp_max - 0.2).abs() < 1e-3 && x.tile_state == 2 && x.uncertainty == 0 && x.age_frames == 0));
        let (lo, hi) = (tile_descriptor(&sine(33, 3.0, 0.2), 33, 5, 1.0), tile_descriptor(&sine(33, 9.0, 0.2), 33, 5, 1.0));
        assert!(lo.curvature < hi.curvature);
    }

    #[test]
    fn scales_with_patch_scale_and_zero_for_flat_or_bad() {
        let a = tile_descriptor(&sine(33, 2.0, 0.2), 33, 5, 1.0);
        let b = tile_descriptor(&sine(33, 2.0, 0.2), 33, 5, 3.0);
        for (x, y) in [(a.geom_err, b.geom_err), (a.disp_max, b.disp_max), (a.curvature, b.curvature)] {
            assert!((y - 3.0 * x).abs() <= 1e-4 * y.abs().max(1.0), "{x} {y}");
        }
        for t in [tile_descriptor(&vec![0.0; 33 * 33], 33, 5, 1.0), tile_descriptor(&vec![f32::NAN; 33 * 33], 33, 5, 1.0), tile_descriptor(&[0.0; 3], 33, 5, 1.0), tile_descriptor(&sine(33, 2.0, 0.2), 33, 5, 0.0), tile_descriptor(&sine(33, 2.0, 0.2), 33, 5, f32::NAN)] {
            assert_eq!((t.geom_err, t.disp_max, t.curvature), (0.0, 0.0, 0.0));
            assert_eq!(t.tile_state, 2);
        }
        let c = tile_descriptor(&vec![0.7; 33 * 33], 33, 5, 1.0);
        assert!(c.curvature == 0.0 && c.geom_err < 1e-6 && (c.disp_max - 0.7).abs() < 1e-6);
    }

    /// Cost of one descriptor on the engine tile size (257x257, max_level 8). Run with
    /// `cargo test --release tile_descriptor_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn tile_descriptor_timing() {
        let res = 257;
        let tile: Vec<f32> = (0..res * res)
            .map(|i| 0.1 * ((i % res) as f32 * 0.21).sin() + 0.05 * ((i / res) as f32 * 0.37).sin())
            .collect();
        let _ = tile_descriptor(&tile, res, 8, 1.0);
        let n = 5;
        let t0 = std::time::Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..n {
            acc += tile_descriptor(std::hint::black_box(&tile), res, 8, 1.0).geom_err;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        eprintln!("tile_descriptor 257x257 max_level 8: {ms:.2} ms per tile (acc {acc})");
        assert!(ms.is_finite());
    }

    #[test]
    fn roundtrips_through_pack_within_f16() {
        let i = tile_descriptor(&sine(33, 3.0, 0.2), 33, 5, 1.5);
        let u = unpack_self_info(&pack_self_info(&i));
        for (x, y) in [(i.geom_err, u.geom_err), (i.disp_max, u.disp_max), (i.curvature, u.curvature)] {
            assert!((x - y).abs() <= 1e-3 * x.abs().max(1.0), "{x} vs {y}");
        }
        assert_eq!((u.tile_state, u.uncertainty, u.age_frames), (2, 0, 0));
    }
}

#[cfg(test)]
mod detail_frequency_tests {
    use super::*;

    fn sine_tile(res: usize, kx: f32, ky: f32, amp: f32) -> Vec<f32> {
        (0..res * res)
            .map(|i| {
                let (x, y) = ((i % res) as f32 / (res - 1) as f32, (i / res) as f32 / (res - 1) as f32);
                amp * ((std::f32::consts::TAU * kx * x + 0.3).sin() * (kx > 0.0) as u32 as f32 + (std::f32::consts::TAU * ky * y).sin() * (ky > 0.0) as u32 as f32)
            })
            .collect()
    }

    #[test]
    fn detail_frequency_recovers_sine_frequency() {
        for k in [1.0f32, 4.0, 10.0] {
            let f = detail_frequency(&sine_tile(65, k, 0.0, 0.2), 65);
            assert!((f - k).abs() <= 0.15 * k, "k={k} estimated {f}");
            let g = detail_frequency(&sine_tile(65, 0.0, k, 0.2), 65);
            assert!((g - k).abs() <= 0.15 * k, "k={k} y estimated {g}");
        }
        // separable mix: dominant axis wins
        let m = detail_frequency(&sine_tile(65, 3.0, 8.0, 0.2), 65);
        assert!((m - 8.0).abs() <= 1.2, "mixed estimated {m}");
    }

    #[test]
    fn detail_frequency_flat_nan_and_amplitude_invariance() {
        assert_eq!(detail_frequency(&vec![0.0; 65 * 65], 65), 0.0);
        assert_eq!(detail_frequency(&vec![0.7; 65 * 65], 65), 0.0);
        assert_eq!(detail_frequency(&vec![f32::NAN; 65 * 65], 65), 0.0);
        assert_eq!(detail_frequency(&[0.0; 4], 2), 0.0);
        let (a, b) = (detail_frequency(&sine_tile(65, 4.0, 0.0, 0.01), 65), detail_frequency(&sine_tile(65, 4.0, 0.0, 3.0), 65));
        assert!((a - b).abs() < 1e-2, "amplitude must not change the frequency ({a} vs {b})");
        let f: Vec<f32> = [1.0f32, 2.0, 4.0, 8.0, 12.0].iter().map(|&k| detail_frequency(&sine_tile(65, k, 0.0, 0.2), 65)).collect();
        assert!(f.windows(2).all(|w| w[0] < w[1]), "monotone in frequency: {f:?}");
    }
}

#[cfg(test)]
mod sage_entry_lag_tests {
    use super::*;

    fn scene() -> (Vec<Vec<SagePatch>>, Vec<Vec<f32>>, SageRunConfig) {
        let info = PatchSelfInfo { geom_err: 1.0, disp_max: 0.0, curvature: 0.5, uncertainty: 0, tile_state: 0, age_frames: 0 };
        let p = |imp: f32| SagePatch { info, importance: imp, distance: 1.0 };
        // patch 0 always visible; patch 1 hidden in frame 0 and visible afterwards
        let mut frames = vec![vec![p(1.0), p(0.0)]];
        for _ in 0..5 {
            frames.push(vec![p(1.0), p(1.0)]);
        }
        let tabs = vec![(0..=5).map(|l| 0.5f32.powi(l)).collect::<Vec<f32>>(); 2];
        let cfg = SageRunConfig { budget: 4.0 * level_quads(3), decay: 0.5, floor_frac: 0.0, px_per_unit: 400.0, min_px: 0.0, max_step: 1, hold_frames: 0 };
        (frames, tabs, cfg)
    }

    #[test]
    fn caps_from_levels_maps_visible_and_leaves_hidden_uncapped() {
        assert!(caps_from_levels(&[], &[]).is_empty());
        assert_eq!(caps_from_levels(&[3, 5, 99], &[true, false, true]), vec![3, u32::MAX, SHADER_MAX_LEVEL as u32]);
        // length mismatch: nothing is capped
        assert_eq!(caps_from_levels(&[3, 4], &[true]), vec![u32::MAX, u32::MAX]);
        assert_eq!(caps_from_levels(&[0], &[true]), vec![0]);
    }

    #[test]
    fn entering_patch_reaches_target_in_first_frame_in_e_and_f() {
        let (frames, tabs, cfg) = scene();
        for mode in [SageMode::Temporal, SageMode::Full] {
            let m = run_sage_path(mode, &frames, &tabs, &cfg);
            // no climb: the entry frame already spends what the steady state spends
            assert!((m[1].quads - m[5].quads).abs() < 1e-9, "{mode:?} entry {} vs steady {}", m[1].quads, m[5].quads);
            assert!(m.iter().all(|f| f.quads <= cfg.budget.max(2.0) + 1e-9), "{mode:?} budget exceeded");
        }
        // plain B is the reference for the target in the entry frame (same level spend as E)
        let e = run_sage_path(SageMode::Temporal, &frames, &tabs, &cfg);
        assert!(e[1].quads > 0.0);
    }

    #[test]
    fn entry_prev_helper_only_changes_entering_patches() {
        assert_eq!(entry_prev(&[0, 3, 5], &[false, true, false], &[4, 9, 2]), vec![4, 3, 2]);
        assert_eq!(entry_prev(&[1, 2], &[true, true], &[9, 9]), vec![1, 2]);
        assert_eq!(entry_prev(&[1, 2], &[true], &[9, 9]), vec![1, 2]); // length mismatch: unchanged
        assert!(entry_prev(&[], &[], &[]).is_empty());
    }
}

#[cfg(test)]
mod bench_model_tests {
    use super::*;

    #[test]
    fn builtin_models_load_and_unknown_is_an_error() {
        let c = load_bench_model("builtin:cube").unwrap();
        // build_mesh refines to REFINE_MIN, so the counts are the cage counts times 4^k (cube 6, sphere 384)
        let k = |n: usize, base: usize| (0..12).any(|e| n == base * 4usize.pow(e));
        assert!(k(c.quads.len(), 6), "cube quads {}", c.quads.len());
        let s = load_bench_model("builtin:sphere").unwrap();
        assert!(k(s.quads.len(), 384), "sphere quads {}", s.quads.len());
        let e = load_bench_model("builtin:teapot").err().unwrap();
        assert!(e.contains("cube") && e.contains("sphere") && e.contains("bumpy"), "{e}");
        // a file path gives the same mesh as parsing its text
        let p = std::env::temp_dir().join("infinimesh_bench_model_test.obj");
        std::fs::write(&p, bench::bench_builtin_obj("cube").unwrap()).unwrap();
        let f = load_obj(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!((f.pos.len(), f.quads.len()), (c.pos.len(), c.quads.len()));
        assert!(load_bench_model("/nonexistent/x.obj").is_err());
    }
}
