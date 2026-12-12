//! Immutable ranges of the TP attention cache. Each range covers the same
//! byte interval of each rank/layer's K and V buffer. The GPU appends new rows
//! after the last committed token, so only the suffix needs a fresh copy.
use std::sync::{Arc, Weak};

pub type LayerKv = (usize, Vec<u8>, Vec<u8>);

pub struct KvPart {
    pub start: usize,
    pub layers: Vec<LayerKv>,
}

#[derive(Default)]
pub struct KvSnapshot {
    pub parts: Vec<Arc<KvPart>>,
    end: usize,
}

// The LRU owns the snapshots. The live engine must not keep evicted data alive.
#[derive(Default)]
pub struct LiveKv {
    // Checkpoints known to be prefixes of the actual live GPU rows. Keep
    // weak handles even when a small part gets coalesced into a later save.
    checkpoints: Vec<Weak<KvSnapshot>>,
}

impl LiveKv {
    pub fn reset(&mut self) {
        self.checkpoints.clear();
    }

    pub fn remember(&mut self, saved: &Arc<KvSnapshot>) {
        self.checkpoints
            .retain(|weak| weak.upgrade().is_some_and(|live| live.end < saved.end));
        self.checkpoints.push(Arc::downgrade(saved));
    }

    pub fn can_reuse(&self, saved: &Arc<KvSnapshot>) -> bool {
        let weak = Arc::downgrade(saved);
        self.checkpoints.iter().any(|cp| cp.ptr_eq(&weak))
    }

    pub fn restore(&mut self, saved: &Arc<KvSnapshot>, copied: bool) {
        if copied {
            self.reset();
        } else if !self.can_reuse(saved) {
            // Never attach unrelated GPU rows to an immutable snapshot.
            self.reset();
            return;
        }
        self.remember(saved);
    }

    pub fn extend(
        &mut self,
        end: usize,
        read: impl FnOnce(usize) -> Vec<LayerKv>,
    ) -> Arc<KvSnapshot> {
        let mut next = KvSnapshot::default();
        if let Some(prev) = self
            .checkpoints
            .iter()
            .rev()
            .filter_map(Weak::upgrade)
            .find(|p| p.end <= end)
        {
            next.parts.clone_from(&prev.parts);
            next.end = prev.end;
            // Fold a tiny last part into the new suffix to bound the number
            // of DMA submissions on full restore after many small turns.
            if let Some(last) = next.parts.last() {
                if end > prev.end && prev.end - last.start < 512 * 1024 {
                    next.end = last.start;
                    next.parts.pop();
                }
            }
        }
        if end > next.end {
            let layers = read(next.end);
            debug_assert!(layers
                .iter()
                .all(|(_, k, v)| k.len() == end - next.end && k.len() == v.len()));
            next.parts.push(Arc::new(KvPart {
                start: next.end,
                layers,
            }));
            next.end = end;
        }
        let snapshot = Arc::new(next);
        self.remember(&snapshot);
        snapshot
    }
}

impl KvSnapshot {
    // Count shared ranges at their full logical size. This keeps the same
    // admission/eviction policy and never undercharges the cache budget.
    pub fn byte_size(&self) -> usize {
        self.parts
            .iter()
            .map(|p| {
                p.layers
                    .iter()
                    .map(|(_, k, v)| k.len() + v.len())
                    .sum::<usize>()
            })
            .sum()
    }
}

/// Split [start, end) at the GPU/host boundary. The tuple holds the length
/// of the GPU portion and the source/destination offset in the host spill.
#[cfg(any(ferrence_tp, test))]
pub fn split_range(start: usize, end: usize, cap: usize) -> (usize, usize) {
    (
        end.min(cap).saturating_sub(start),
        start.saturating_sub(cap),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    const PAGE: usize = 512 * 1024;

    fn chunk(n: usize, value: u8) -> Vec<LayerKv> {
        vec![(3, vec![value; n], vec![value + 1; n])]
    }

    #[test]
    fn append_branch_and_evict() {
        let mut live = LiveKv::default();
        let first = live.extend(PAGE, |start| {
            assert_eq!(start, 0);
            chunk(PAGE, 1)
        });
        let second = live.extend(PAGE + 10, |start| {
            assert_eq!(start, PAGE);
            chunk(10, 3)
        });
        let third = live.extend(PAGE + 20, |start| {
            assert_eq!(start, PAGE);
            chunk(20, 5)
        });
        assert_eq!(third.parts.len(), 2);
        assert_eq!(third.byte_size(), (PAGE + 20) * 2);
        live.restore(&first, false);
        let branch = live.extend(PAGE + 8, |start| {
            assert_eq!(start, PAGE);
            chunk(8, 7)
        });
        assert!(Arc::ptr_eq(&branch.parts[0], &second.parts[0]));
        drop(first);
        assert_eq!(branch.parts[0].layers[0].1[0], 1);
        assert_eq!(second.parts[1].layers[0].1[0], 3);
        assert_eq!(branch.parts[1].layers[0].1[0], 7);
        drop(branch);
        assert!(live.checkpoints.iter().all(|weak| weak.upgrade().is_none()));
    }

    #[test]
    fn reuse_requires_the_same_computation_even_if_a_short_part_was_folded() {
        let mut live = LiveKv::default();
        let first = live.extend(16, |_| chunk(16, 1));
        let second = live.extend(32, |_| chunk(32, 2));
        assert_eq!(second.parts.len(), 1);
        assert!(live.can_reuse(&first) && live.can_reuse(&second));
        live.restore(&first, false);
        assert!(live.can_reuse(&first) && !live.can_reuse(&second));
        let other = live.extend(32, |_| chunk(32, 3));
        assert!(!live.can_reuse(&second) && live.can_reuse(&other));
        live.restore(&second, true);
        assert!(!live.can_reuse(&other) && live.can_reuse(&second));
        live.reset();
        assert!(!live.can_reuse(&second));
    }

    #[test]
    fn fast_restore_never_shares_unrelated_rows() {
        let mut live = LiveKv::default();
        let saved = live.extend(PAGE, |_| chunk(PAGE, 1));
        live.reset();
        let _other = live.extend(PAGE, |start| {
            assert_eq!(start, 0);
            chunk(PAGE, 2)
        });
        live.restore(&saved, false);
        let new = live.extend(PAGE + 1, |start| {
            assert_eq!(start, 0);
            chunk(PAGE + 1, 2)
        });
        assert_eq!(new.parts[0].layers[0].1[0], 2);
        live.restore(&saved, true);
        let restored = live.extend(PAGE + 1, |start| {
            assert_eq!(start, PAGE);
            chunk(1, 3)
        });
        assert_eq!(restored.parts[0].layers[0].1[0], 1);
    }

    #[test]
    fn splits_before_across_and_after_spill() {
        assert_eq!(split_range(8, 20, 32), (12, 0));
        assert_eq!(split_range(8, 40, 32), (24, 0));
        assert_eq!(split_range(32, 40, 32), (0, 0));
        assert_eq!(split_range(33, 40, 32), (0, 1));
    }
}
