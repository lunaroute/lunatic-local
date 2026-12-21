//! Comparison of two probability arrays (reference vs. Metal), as `tools/diar_reference/score.py agree`.

use super::N_SPK;

/// Both arrays must be non-empty and the same length; the caller slices the reference explicitly.
fn check_comparable(a: &[[f32; 8]], b: &[[f32; 8]]) -> anyhow::Result<()> {
    anyhow::ensure!(!a.is_empty() && !b.is_empty(), "cannot compare empty probability arrays ({} vs {} rows)", a.len(), b.len());
    anyhow::ensure!(a.len() == b.len(), "probability arrays differ in length ({} vs {} rows)", a.len(), b.len());
    Ok(())
}

/// Largest absolute difference. Errors on unequal lengths or empty input.
pub fn max_abs_diff(a: &[[f32; 8]], b: &[[f32; 8]]) -> anyhow::Result<f32> {
    check_comparable(a, b)?;
    Ok(a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
        .fold(0.0, f32::max))
}

fn permutations(items: &[usize], k: usize, cur: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
    if k == items.len() {
        out.push(cur.clone());
        return;
    }
    for i in 0..items.len() {
        if !used[i] {
            used[i] = true;
            cur.push(items[i]);
            permutations(items, k + 1, cur, used, out);
            cur.pop();
            used[i] = false;
        }
    }
}

/// Share of frames where either side has speech on which the binarised activity agrees, after the best
/// one-to-one slot permutation (brute force over the slots active in either file; the permutation that
/// maximises co-active frames, as `best_mapping` does). The array maps hyp slot -> reference slot; slots
/// active in neither file map to themselves. Errors on unequal lengths or empty input; no speech gives 1.0.
pub fn frame_agreement(reference: &[[f32; 8]], hyp: &[[f32; 8]], threshold: f32) -> anyhow::Result<(f64, [usize; 8])> {
    check_comparable(reference, hyp)?;
    let mut active_any = [false; N_SPK];
    let mut overlap = [[0u64; N_SPK]; N_SPK]; // [ref][hyp]
    for (r, h) in reference.iter().zip(hyp) {
        for i in 0..N_SPK {
            if r[i] > threshold || h[i] > threshold {
                active_any[i] = true;
            }
            if r[i] > threshold {
                for j in 0..N_SPK {
                    if h[j] > threshold {
                        overlap[i][j] += 1;
                    }
                }
            }
        }
    }
    let slots: Vec<usize> = (0..N_SPK).filter(|&i| active_any[i]).collect();
    let mut perms = Vec::new();
    permutations(&slots, 0, &mut Vec::new(), &mut vec![false; slots.len()], &mut perms);
    // perm[k] = ref slot for hyp slot slots[k]
    let mut best: Option<(u64, &Vec<usize>)> = None;
    for p in &perms {
        let score: u64 = slots.iter().zip(p).map(|(&h, &r)| overlap[r][h]).sum();
        if best.map_or(true, |(b, _)| score > b) {
            best = Some((score, p));
        }
    }
    let mut map: [usize; 8] = std::array::from_fn(|i| i);
    if let Some((_, p)) = best {
        for (&h, &r) in slots.iter().zip(p) {
            map[h] = r;
        }
    }
    let (mut speech, mut same) = (0usize, 0usize);
    for (r, h) in reference.iter().zip(hyp) {
        let mut mapped = [false; N_SPK];
        for j in 0..N_SPK {
            mapped[map[j]] = h[j] > threshold;
        }
        let ref_active: [bool; N_SPK] = std::array::from_fn(|i| r[i] > threshold);
        if ref_active.iter().any(|&a| a) || mapped.iter().any(|&a| a) {
            speech += 1;
            if ref_active == mapped {
                same += 1;
            }
        }
    }
    let agree = if speech == 0 { 1.0 } else { same as f64 / speech as f64 };
    Ok((agree, map))
}
