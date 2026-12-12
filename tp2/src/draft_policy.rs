// The selector builds each draft distribution conditioned on the preceding
// samples. Using a later confidence to decide whether to test an earlier draw
// would bias that draw. Only inspect probabilities up to the next proposal.
// Stop if its expected gain fails to cover one additional verification row.
pub fn sampled_width(confs: &[f32; 7], remaining: usize, gamma: f32) -> usize {
    let cap = remaining.clamp(2, 8);
    let mut expected = 1.0;
    let mut survival = 1.0;
    for width in 1..cap {
        survival *= confs[width - 1].clamp(0.0, 1.0).powf(0.5 * gamma);
        // TP2 short-context measurements, including the draft and rollback.
        let ms = 6.65 + 0.41 * (width as f32 - 2.0);
        if width >= 2 && survival * ms < expected * 0.41 {
            return width;
        }
        expected += survival;
    }
    cap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_decision_cannot_look_at_later_draws() {
        for idx in 1..7 {
            let mut confs = [1.0; 7];
            confs[idx] = 0.0;
            assert_eq!(sampled_width(&confs, 8, 1.15), idx + 1);
            confs[idx + 1..].fill(0.0);
            assert_eq!(sampled_width(&confs, 8, 1.15), idx + 1);
        }
        for rem in 1..=10 {
            assert_eq!(sampled_width(&[1.0; 7], rem, 1.15), rem.clamp(2, 8));
        }
    }
}
