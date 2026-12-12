//! TP2 shards every routed expert across both GPUs. Rank 0 already has
//! the shared routing decisions. Track recency, independent of shard size.
use serde::Serialize;
use std::time::Instant;

#[derive(Clone, Serialize)]
pub struct ExpertMap {
    layers: usize,
    experts_per_layer: usize,
    top_k: usize,
    samples: u64,
    heat: Vec<u8>,
}

pub struct ExpertActivity {
    layers: usize,
    experts_per_layer: usize,
    top_k: usize,
    samples: u64,
    start: Instant,
    // 0 means never selected. Other values are elapsed milliseconds + 1.
    last_seen: Vec<u64>,
}

impl ExpertActivity {
    pub fn new(layers: usize, experts_per_layer: usize, top_k: usize) -> Self {
        Self {
            layers,
            experts_per_layer,
            top_k,
            samples: 0,
            start: Instant::now(),
            last_seen: vec![0; layers * experts_per_layer],
        }
    }

    fn tick(&self, now: Instant) -> u64 {
        now.saturating_duration_since(self.start).as_millis() as u64 + 1
    }

    // [layer, row, top_k]. Only row 0 is guaranteed committed in a
    // speculative step. Each live slot in an ordinary batch owns one row.
    pub fn record(&mut self, ids: &[i32], width: usize, batched: bool, now: Instant) {
        if !(1..=8).contains(&width)
            || self.top_k == 0
            || ids.len() != self.layers * width * self.top_k
        {
            return;
        }
        let tick = self.tick(now);
        let rows = if batched { width } else { 1 };
        for (layer, chunk) in ids.chunks_exact(width * self.top_k).enumerate() {
            for &id in &chunk[..rows * self.top_k] {
                if (id as usize) < self.experts_per_layer {
                    self.last_seen[layer * self.experts_per_layer + id as usize] = tick;
                }
            }
        }
        self.samples += rows as u64;
    }

    pub fn snapshot(&self, now: Instant) -> ExpertMap {
        let tick = self.tick(now);
        let heat = self
            .last_seen
            .iter()
            .map(|&last| {
                let age = tick.saturating_sub(last);
                if last == 0 || age >= 2800 {
                    0
                } else {
                    (255.0 * (-(age as f64) / 350.0).exp2()).round() as u8
                }
            })
            .collect();
        ExpertMap {
            layers: self.layers,
            experts_per_layer: self.experts_per_layer,
            top_k: self.top_k,
            samples: self.samples,
            heat,
        }
    }
}

impl ExpertMap {
    // Preserve the legacy grid by grouping contiguous experts by peak heat.
    pub fn grouped(&self, cells: usize) -> Vec<u8> {
        let mut out = vec![0; cells];
        if cells != 0 {
            for (i, &v) in self.heat.iter().enumerate() {
                let cell = &mut out[i * cells / self.heat.len()];
                *cell = (*cell).max(v);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn only_committed_anchors_contribute_and_idle_time_cools_the_map() {
        let mut activity = ExpertActivity::new(2, 4, 2);
        let t = Instant::now();
        assert_eq!(activity.snapshot(t).heat, [0; 8]);
        activity.record(&[0, 2, 1, 3, 3, 1, 0, 2], 2, false, t);
        let m = activity.snapshot(t);
        assert_eq!(m.samples, 1);
        assert_eq!(m.heat, [255, 0, 255, 0, 0, 255, 0, 255]);
        assert_eq!(m.grouped(4), [255; 4]);
        assert_eq!(
            activity.snapshot(t + Duration::from_millis(350)).heat[0],
            128
        );
        assert_eq!(
            activity.snapshot(t + Duration::from_millis(2800)).heat,
            [0; 8]
        );
    }

    #[test]
    fn each_batch_row_counts_once_and_bad_indexes_cannot_spill_to_other_layers() {
        let mut activity = ExpertActivity::new(2, 4, 1);
        let t = Instant::now();
        activity.record(&[], 0, false, t);
        activity.record(&[1], 2, true, t);
        activity.record(&[1, 2, 3, 2], 2, true, t);
        activity.record(&[4, -1], 1, false, t);
        let m = activity.snapshot(t);
        assert_eq!(m.samples, 3);
        assert_eq!(m.heat, [0, 255, 255, 0, 0, 0, 255, 255]);
        assert_eq!(m.grouped(4), [255, 255, 0, 255]);
    }
}
