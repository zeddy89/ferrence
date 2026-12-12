//! Match a bounded number of earlier occurrences of the current suffix.
//! The target verifies every proposed continuation, including exact repeats.
use std::collections::HashMap;

const END: u32 = u32::MAX;
const MAX_MATCH: usize = 64;
const SEARCH_DEPTH: usize = 16;

/// Short matches frequently preempt a better neural guess. Keep the historical
/// minimum for other backends. Zero disables copy drafting for comparisons.
pub fn min_match(tp2_nvfp4: bool, sampled: bool) -> usize {
    let default = match (tp2_nvfp4, sampled) {
        (true, _) => 32,
        (false, true) => 6,
        (false, false) => 4,
    };
    std::env::var("FERRENCE_COPY_MIN_MATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|m| *m == 0 || (4..=MAX_MATCH).contains(m))
        .unwrap_or(default)
}

pub struct SuffixSpeculator {
    enabled: bool,
    tokens: Vec<i32>,
    latest: HashMap<[i32; 4], u32>,
    // A backward link per token avoids allocating a Vec for every unique key.
    previous: Vec<u32>,
}

impl SuffixSpeculator {
    pub fn new(prompt: &[i32], enabled: bool) -> Self {
        if !enabled {
            return Self {
                enabled,
                tokens: prompt.to_vec(),
                latest: HashMap::new(),
                previous: Vec::new(),
            };
        }
        let mut s = Self {
            enabled,
            tokens: Vec::with_capacity(prompt.len() + 512),
            latest: HashMap::with_capacity(prompt.len().min(65536)),
            previous: Vec::with_capacity(prompt.len() + 512),
        };
        for &token in prompt {
            s.push(token);
        }
        s
    }

    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }

    pub fn push(&mut self, token: i32) {
        let idx = self.tokens.len();
        self.tokens.push(token);
        if !self.enabled {
            return;
        }
        let link = if idx >= 3 {
            let key = self.tokens[idx - 3..=idx].try_into().unwrap();
            self.latest.insert(key, idx as u32).unwrap_or(END)
        } else {
            END
        };
        self.previous.push(link);
    }

    pub fn lookup(&self, min_match: usize) -> Option<([i32; 7], usize)> {
        let n = self.tokens.len();
        if !self.enabled || !(4..=MAX_MATCH).contains(&min_match) || n < min_match + 4 {
            return None;
        }
        let mut link = self.previous[n - 1];
        let mut best = min_match - 1;
        let mut start = None;
        for _ in 0..SEARCH_DEPTH {
            if link == END {
                break;
            }
            let end = link as usize + 1;
            if end <= best {
                break;
            }
            link = self.previous[end - 1];
            if n - end < 4 {
                continue;
            }
            let mut matched = 4;
            while matched < end.min(MAX_MATCH)
                && self.tokens[end - 1 - matched] == self.tokens[n - 1 - matched]
            {
                matched += 1;
            }
            if matched > best {
                best = matched;
                start = Some(end);
                if best == MAX_MATCH {
                    break;
                }
            }
        }
        let start = start?;
        let len = (n - start).min(7);
        let mut draft = [0; 7];
        draft[..len].copy_from_slice(&self.tokens[start..start + len]);
        Some((draft, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enabled(prompt: &[i32]) -> SuffixSpeculator {
        SuffixSpeculator::new(prompt, true)
    }

    #[test]
    fn disabled_keeps_prompt_for_shortlist_without_building_an_index() {
        let mut s = SuffixSpeculator::new(&[1; 100], false);
        s.push(2);
        assert_eq!(s.tokens().len(), 101);
        assert!(s.previous.is_empty());
        assert!(s.latest.is_empty());
        assert_eq!(s.lookup(4), None);
    }

    #[test]
    fn long_match_avoids_misleading_boilerplate() {
        let mut tokens: Vec<i32> = (0..32).chain(80..87).chain(0..31).collect();
        assert_eq!(enabled(&tokens).lookup(32), None);
        tokens.push(31);
        assert_eq!(
            enabled(&tokens).lookup(32),
            Some(([80, 81, 82, 83, 84, 85, 86], 7))
        );
    }

    #[test]
    fn longest_match_can_be_older_than_the_last_four_gram() {
        let s = enabled(&[
            1, 2, 3, 4, 5, 6, 7, 8, 40, 41, 42, 43, 44, 45, 46, 0, 5, 6, 7, 8, 10, 11, 12, 13, 14,
            15, 16, 1, 2, 3, 4, 5, 6, 7, 8,
        ]);
        assert_eq!(s.lookup(8), Some(([40, 41, 42, 43, 44, 45, 46], 7)));
        assert_eq!(s.lookup(4), s.lookup(8));
        assert_eq!(s.lookup(9), None);
    }

    #[test]
    fn ties_prefer_recent_and_never_copy_missing_tokens() {
        let s = enabled(&[1, 2, 3, 4, 9, 8, 7, 6, 1, 2, 3, 4, 5, 1, 2, 3, 4]);
        assert_eq!(s.lookup(4), Some(([5, 1, 2, 3, 4, 0, 0], 5)));
        assert_eq!(s.lookup(6), None);
        assert_eq!(enabled(&[1; 7]).lookup(4), None);
        assert_eq!(enabled(&[]).lookup(4), None);
    }
}
