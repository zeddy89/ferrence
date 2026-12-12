//! A bounded prefix tree for the eight existing TP2 verification rows.
//! Candidate scores only choose where to spend rows. The output is drawn from
//! the target at every node, including a fork, before following a child.
use std::collections::HashMap;

pub const K: usize = 16;
pub const WIDTH: usize = 8;
pub const SCORE_ROWS: usize = 1 + (WIDTH - 2) * K;
#[cfg(any(ferrence_tp, test))]
pub const META_WORDS: usize = 1 + 3 * WIDTH;
pub type Scores = [[f32; K]; SCORE_ROWS];

#[derive(Clone, Debug)]
pub struct DraftTree {
    pub tokens: [i32; WIDTH],
    // Bit i means that row i is on this row's path, including the row itself.
    pub paths: [u8; WIDTH],
    pub len: usize,
}

impl DraftTree {
    fn root(anchor: i32) -> Self {
        let mut tree = Self {
            tokens: [0; WIDTH],
            paths: [0; WIDTH],
            len: 1,
        };
        tree.tokens[0] = anchor;
        tree.paths[0] = 1;
        tree
    }

    fn add(&mut self, parent: usize, token: i32) {
        let i = self.len;
        self.tokens[i] = token;
        self.paths[i] = self.paths[parent] | (1 << i);
        self.len += 1;
    }

    pub fn is_chain(&self) -> bool {
        self.paths[self.len - 1].count_ones() as usize == self.len
    }

    // Layout shared with tree_verify.cuh. For GDN, assign each shared
    // ancestor to just one leaf so its output has exactly one writer.
    #[cfg(any(ferrence_tp, test))]
    pub fn metadata(&self, start: usize) -> [i32; META_WORDS] {
        let mut meta = [0; META_WORDS];
        meta[0] = start as i32;
        let mut seen = 0;
        let mut leaf = 1 + WIDTH;
        for i in (0..self.len).rev() {
            let mask = self.paths[i] as i32;
            meta[1 + i] = mask;
            if mask & !seen != 0 {
                meta[leaf] = mask | ((mask & !seen) << WIDTH);
                // Pack the physical KV row at each logical depth into 3 bits.
                // The last attention tiles load keys in the linear path order.
                let mut bits = mask;
                let mut offset = 0;
                while bits != 0 {
                    meta[leaf + WIDTH] |= (bits.trailing_zeros() as i32) << offset;
                    offset += 3;
                    bits &= bits - 1;
                }
                leaf += 1;
                seen |= mask;
            }
        }
        meta
    }

    pub fn verify<F>(&self, mut draw: F) -> (Vec<i32>, [usize; WIDTH])
    where
        F: FnMut(usize, &[i32]) -> i32,
    {
        let mut visited = [0; WIDTH];
        let mut emitted = Vec::with_capacity(self.len);
        let mut row = 0;
        loop {
            visited[emitted.len()] = row;
            let next = draw(row, &emitted);
            emitted.push(next);
            let child = (row + 1..self.len)
                .find(|&i| self.paths[i] == (self.paths[row] | (1 << i)) && self.tokens[i] == next);
            let Some(child) = child else { break };
            row = child;
        }
        (emitted, visited)
    }
}

// A candidate's probability is conditioned on the parent token. Selecting
// the largest remaining prefix mass always selects a parent before a child.
pub fn plan(
    anchor: i32,
    ids: &[[i32; K]; WIDTH - 1],
    scores: &Scores,
    counts: &HashMap<i32, u32>,
    presence: f32,
    remaining: usize,
) -> Option<DraftTree> {
    let cap = remaining.min(WIDTH);
    if cap < 4 {
        return None;
    }
    let mut tree = DraftTree::root(anchor);
    let mut masses = [[0.0f32; K]; WIDTH];
    let mut weights = [1.0; WIDTH];
    let mut pred = [0; WIDTH];
    let mut best = (0.0f32, 1);
    let mut expected = 1.0;
    for node in 0..cap - 1 {
        let depth = tree.paths[node].count_ones() as usize - 1;
        let row = if node == 0 {
            0
        } else {
            1 + (depth - 1) * K + pred[node]
        };
        let mut peak = f32::NEG_INFINITY;
        for k in 0..K {
            let id = ids[depth][k];
            let seen = presence != 0.0
                && (counts.contains_key(&id)
                    || (1..=node)
                        .any(|i| tree.paths[node] & (1 << i) != 0 && tree.tokens[i] == id));
            let value = scores[row][k] - if seen { presence } else { 0.0 };
            masses[node][k] = value;
            peak = peak.max(value);
        }
        let mut sum = 0.0;
        for v in &mut masses[node] {
            *v = ((*v - peak) / 0.85).exp();
            sum += *v;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return None;
        }
        for v in &mut masses[node] {
            *v *= weights[node] / sum;
        }
        let mut chosen = (0, 0, 0.0);
        for (p, choices) in masses.iter().take(node + 1).enumerate() {
            for (k, &prob) in choices.iter().enumerate() {
                if prob > chosen.2 {
                    chosen = (p, k, prob);
                }
            }
        }
        let (parent, k, mass) = chosen;
        if mass <= 0.0 {
            break;
        }
        let pos = tree.paths[parent].count_ones() as usize - 1;
        if ids[pos][k] < 0 {
            return None;
        }
        masses[parent][k] = 0.0;
        pred[node + 1] = k;
        weights[node + 1] = mass;
        tree.add(parent, ids[pos][k]);
        expected += mass;
        let rate = expected / (6.65 + 0.41 * node as f32);
        if tree.len >= 4 && rate > best.0 {
            best = (rate, tree.len);
        }
    }
    tree.len = best.1;
    (tree.len >= 4 && !tree.is_chain()).then_some(tree)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(m: usize) -> DraftTree {
        let mut tree = DraftTree::root(122);
        for (parent, token) in [
            (0, 382),
            (0, 8888),
            (2, 105),
            (1, 202),
            (3, 5678),
            (0, 901),
            (5, 5),
        ]
        .into_iter()
        .take(m - 1)
        {
            tree.add(parent, token);
        }
        tree
    }

    #[test]
    fn forks_use_the_correct_prefix_and_one_writer_per_node() {
        let t = example(8);
        let gold = [8888, 105, 5678, 5, 998];
        let (out, rows) = t.verify(|_, prefix| {
            assert_eq!(prefix, &gold[..prefix.len()]);
            gold[prefix.len()]
        });
        assert_eq!(out, gold);
        assert_eq!(&rows[..5], &[0, 2, 3, 5, 7]);
        let meta = t.metadata(721);
        assert_eq!(meta[0], 721);
        assert_eq!(meta[8], 0b10101101);
        let mut seen = 0;
        for &leaf in &meta[9..17] {
            let owners = leaf >> 8;
            assert_eq!(owners & !leaf, 0);
            assert_eq!(owners & seen, 0);
            seen |= owners;
        }
        assert_eq!(seen, 255);
        assert_eq!(t.verify(|_, _| 109).0, [109]);
    }

    #[test]
    fn all_tree_shapes_have_an_ordered_path_to_every_node() {
        fn check(t: DraftTree) {
            let meta = t.metadata(0);
            let mut writes = 0;
            for (&leaf, &slots) in meta[9..17].iter().zip(&meta[17..]) {
                let owner = leaf >> 8;
                assert_eq!(owner & writes, 0);
                assert_eq!(owner & !leaf, 0);
                let mut index = 0;
                for i in 0..t.len {
                    if leaf & (1 << i) != 0 {
                        assert_eq!((slots >> index) & 7, i as i32);
                        index += 3;
                    }
                }
                writes |= owner;
            }
            assert_eq!(writes, (1 << t.len) - 1);
            for node in 0..t.len {
                let path: Vec<_> = (0..t.len)
                    .filter(|i| t.paths[node] & (1 << i) != 0)
                    .collect();
                assert_eq!(path[0], 0);
                assert_eq!(path.last(), Some(&node));
                let (out, rows) =
                    t.verify(|_, prev| path.get(prev.len() + 1).map_or(-1, |&r| t.tokens[r]));
                assert_eq!(&rows[..out.len()], path);
            }
            if t.len < WIDTH {
                for p in 0..t.len {
                    let mut child = t.clone();
                    child.add(p, t.len as i32);
                    check(child);
                }
            }
        }
        check(DraftTree::root(0));
    }

    #[test]
    fn conditional_scores_choose_a_different_successor_after_a_fork() {
        let ids = std::array::from_fn(|r| std::array::from_fn(|k| (r * K + k) as i32));
        let mut scores = [[-90.; K]; SCORE_ROWS];
        for row in &mut scores {
            row[0] = 10.;
        }
        scores[0][1] = 9.9;
        scores[1][1] = 10.;
        scores[2][12] = 30.;
        let counts = HashMap::new();
        let t = plan(985, &ids, &scores, &counts, 0., 8).unwrap();
        let (out, _) = t.verify(|_, p| [1, 28, 900][p.len()]);
        assert_eq!(out, [1, 28, 900]);
        assert!(plan(985, &ids, &scores, &counts, 0., 3).is_none());
        scores[0][1] = -90.;
        scores[1][1] = -90.;
        assert!(plan(985, &ids, &scores, &counts, 0., 8).is_none());
    }
}
