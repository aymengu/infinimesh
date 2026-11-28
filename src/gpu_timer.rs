//! GPU stage timing (cull, draw) through a timestamp QuerySet, resolved into a ring of readback buffers that are mapped
//! without ever waiting (docs/DECISIONS.md). Pure helpers first; the GPU part is `GpuTimer`.
#![allow(dead_code)]

/// Number of readback slots: one being written, the others in flight or being read.
pub const RING: usize = 3;
/// Timestamp slots per frame: cull begin/end, draw begin/end.
pub const QUERIES: u32 = 4;

/// (write slot, read slot) for `frame` in a ring of `ring` slots (clamped to >= 2). The write slot cycles 0..ring; the read
/// slot is the oldest one (written ring-1 frames ago), so the two are never equal.
pub fn ring_slot(frame: u64, ring: usize) -> (usize, usize) {
    let r = ring.max(2) as u64;
    let w = (frame % r) as usize;
    (w, (w + 1) % r as usize)
}

/// (cull_ms, draw_ms) from the 4 resolved ticks [cull_begin, cull_end, draw_begin, draw_end]. None when any span is invalid.
pub fn stage_ms(t: [u64; 4], period_ns: f32) -> Option<(f64, f64)> {
    let c = super::ticks_to_ms(t[0], t[1], period_ns)?;
    let d = super::ticks_to_ms(t[2], t[3], period_ns)?;
    Some((c, d))
}

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Slot {
    Idle,
    Submitted,
    Mapping,
}

/// Timestamp QuerySet + resolve buffer + ring of readback buffers. Never blocks: a slot is only written when Idle, mapped with
/// `map_async` one frame cycle later and collected after a `Maintain::Poll` once its callback fired.
pub struct GpuTimer {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    rb: Vec<wgpu::Buffer>,
    flag: Vec<Arc<AtomicU8>>, // 0 pending, 1 mapped ok, 2 map failed
    state: Vec<Slot>,
    frame: u64,
    cur: Option<usize>,
    period_ns: f32,
    /// Latest (cull_ms, draw_ms), None until the first readback completes.
    pub last: Option<(f64, f64)>,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let size = QUERIES as u64 * 8;
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("stage_ts"), ty: wgpu::QueryType::Timestamp, count: QUERIES });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb = (0..RING)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ts_readback"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        GpuTimer {
            qs,
            resolve,
            rb,
            flag: (0..RING).map(|_| Arc::new(AtomicU8::new(0))).collect(),
            state: vec![Slot::Idle; RING],
            frame: 0,
            cur: None,
            period_ns: queue.get_timestamp_period(),
            last: None,
        }
    }

    /// Picks this frame's write slot; None (no timing this frame) when it is still in flight.
    pub fn begin_frame(&mut self) -> Option<usize> {
        let (w, _) = ring_slot(self.frame, RING);
        self.cur = if self.state[w] == Slot::Idle { Some(w) } else { None };
        self.cur
    }

    fn writes(&self, b: u32, e: u32) -> Option<(&wgpu::QuerySet, u32, u32)> {
        self.cur.map(|_| (&self.qs, b, e))
    }
    /// First cull pass of the frame: writes the cull begin stamp.
    pub fn cull_first(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.writes(0, 1).map(|(q, b, _)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: None })
    }
    /// Last cull pass: writes the cull end stamp.
    pub fn cull_last(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.writes(0, 1).map(|(q, _, e)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(e) })
    }
    /// The only cull pass (non-queue path): both stamps.
    pub fn cull_only(&self) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.writes(0, 1).map(|(q, b, e)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(e) })
    }
    /// Main draw pass: both draw stamps.
    pub fn draw(&self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.writes(2, 3).map(|(q, b, e)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(e) })
    }

    /// Resolves the four stamps and copies them into this frame's readback slot (outside any pass, after the draw pass).
    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(w) = self.cur {
            enc.resolve_query_set(&self.qs, 0..QUERIES, &self.resolve, 0);
            enc.copy_buffer_to_buffer(&self.resolve, 0, &self.rb[w], 0, QUERIES as u64 * 8);
        }
    }

    /// Call right after `queue.submit`: marks this frame's slot submitted, advances the frame and starts mapping the oldest
    /// submitted slot. Does not wait.
    pub fn after_submit(&mut self) {
        if let Some(w) = self.cur.take() {
            self.state[w] = Slot::Submitted;
        }
        let (_, r) = ring_slot(self.frame, RING);
        if self.state[r] == Slot::Submitted {
            let f = self.flag[r].clone();
            f.store(0, Ordering::SeqCst);
            self.rb[r].slice(..).map_async(wgpu::MapMode::Read, move |res| f.store(if res.is_ok() { 1 } else { 2 }, Ordering::SeqCst));
            self.state[r] = Slot::Mapping;
        }
        self.frame += 1;
    }

    /// Call after `Device::poll(Maintain::Poll)`: reads every slot whose map completed and updates `last`.
    pub fn collect(&mut self) {
        for i in 0..RING {
            if self.state[i] != Slot::Mapping {
                continue;
            }
            match self.flag[i].load(Ordering::SeqCst) {
                1 => {
                    let mut t = [0u64; QUERIES as usize];
                    {
                        let data = self.rb[i].slice(..).get_mapped_range();
                        for (k, c) in data.chunks_exact(8).take(t.len()).enumerate() {
                            t[k] = u64::from_le_bytes(c.try_into().unwrap());
                        }
                    }
                    self.rb[i].unmap();
                    if let Some(v) = stage_ms(t, self.period_ns) {
                        self.last = Some(v);
                    }
                    self.state[i] = Slot::Idle;
                }
                2 => self.state[i] = Slot::Idle,
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_slot_cycles_and_read_never_equals_write() {
        for ring in [2usize, 3, 4, 7] {
            let mut seen = vec![false; ring];
            for f in 0..(ring as u64 * 5) {
                let (w, r) = ring_slot(f, ring);
                assert!(w < ring && r < ring);
                assert_ne!(w, r, "ring {ring} frame {f}");
                assert_eq!(w, (f % ring as u64) as usize);
                seen[w] = true;
                // the slot read now is the one written ring-1 frames ago
                if f >= ring as u64 - 1 {
                    assert_eq!(r, ring_slot(f - (ring as u64 - 1), ring).0);
                }
            }
            assert!(seen.iter().all(|&s| s));
        }
        assert_eq!(ring_slot(5, 0), ring_slot(5, 2));
        assert_ne!(ring_slot(u64::MAX, 3).0, ring_slot(u64::MAX, 3).1);
    }

    #[test]
    fn stage_ms_cases() {
        let (c, d) = stage_ms([0, 1_000_000, 10, 2_000_010], 1.0).unwrap();
        assert!((c - 1.0).abs() < 1e-9 && (d - 2.0).abs() < 1e-9);
        assert_eq!(stage_ms([5, 1, 0, 9], 1.0), None);
        assert_eq!(stage_ms([0, 1, 9, 5], 1.0), None);
        assert_eq!(stage_ms([0, 1, 0, 1], f32::NAN), None);
    }
}
