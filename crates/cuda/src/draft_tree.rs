//! Draft-tree builders shared by the CUDA engines' best-first DFlash tree verification
//! (Qwen3.5 GGUF and Qwen4 GGUF). Shapes come from `dflash::DFlashProposal` or the DFlash-2 selector
//! walk's `(tokens, parents)`; the result is DFS-ordered so `parent[i] < i` and the attention kernels'
//! ancestor masks are plain prefix bits.

use crate::dflash::DFlashProposal;

/// DFS-ordered draft tree shared by the Qwen3.5 and Qwen4 GGUF CUDA engines' tree verification.
#[derive(Clone, Debug)]
pub(crate) struct DraftTree {
    pub tokens: Vec<u32>,
    pub parent: [i32; 16],
    pub depth: [u32; 16],
    pub anc_mask: [u32; 16],
    pub save_mask: u32,
}

pub(crate) fn q35_tree_max_branches() -> usize {
    match std::env::var("LUNATIC_Q35_TREE").ok().as_deref().map(str::trim) {
        Some("0" | "off" | "false") => 0,
        Some("1" | "on" | "true") | None => 4,
        Some(s) => s.parse::<usize>().ok().unwrap_or(4).clamp(0, 16),
    }
}

/// Convert raw `(anchor_tok, draft_toks[0..n-1], parents[1..n])` from DFlash-2 `df_selector_tree`
/// into DFS-ordered `DraftTree` (maximizing `parent[i] == i - 1` GDN register hits).
pub(crate) fn build_q35_tree_from_selector_parents(
    anchor_tok: u32,
    draft_toks: &[u32],
    raw_parents: &[u32; 16],
    max_nodes: usize,
) -> DraftTree {
    let n = (1 + draft_toks.len()).min(max_nodes).clamp(2, 16);
    let mut tokens = Vec::with_capacity(n);
    tokens.push(anchor_tok);
    tokens.extend_from_slice(&draft_toks[..n - 1]);
    let mut parent = [-1i32; 16];
    let mut depth = [0u32; 16];
    for i in 1..n {
        let p = (raw_parents[i] as usize).min(i - 1);
        parent[i] = p as i32;
        depth[i] = depth[p] + 1;
    }
    dfs_reorder_q35_tree(&tokens, &parent, &depth)
}

fn dfs_reorder_q35_tree(tokens: &[u32], parent: &[i32; 16], depth: &[u32; 16]) -> DraftTree {
    let n = tokens.len();
    let mut children: [Vec<usize>; 16] = std::array::from_fn(|_| Vec::new());
    for i in 1..n {
        children[parent[i] as usize].push(i);
    }
    let mut dfs_order = Vec::with_capacity(n);
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        dfs_order.push(u);
        for &ch in children[u].iter().rev() {
            stack.push(ch);
        }
    }
    let mut old_to_new = [0usize; 16];
    for (new_i, &old_i) in dfs_order.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }
    let mut new_tokens = Vec::with_capacity(n);
    let mut new_parent = [-1i32; 16];
    let mut new_depth = [0u32; 16];
    let mut new_anc_mask = [0u32; 16];
    for (new_i, &old_i) in dfs_order.iter().enumerate() {
        new_tokens.push(tokens[old_i]);
        new_depth[new_i] = depth[old_i];
        if new_i == 0 {
            new_parent[0] = -1;
            new_anc_mask[0] = 1u32;
        } else {
            let np = old_to_new[parent[old_i] as usize];
            new_parent[new_i] = np as i32;
            new_anc_mask[new_i] = new_anc_mask[np] | (1u32 << new_i);
        }
    }
    let mut save_mask = 0u32;
    for v in 1..n {
        let p = new_parent[v] as usize;
        if v != p + 1 {
            save_mask |= 1u32 << p;
        }
    }
    DraftTree {
        tokens: new_tokens,
        parent: new_parent,
        depth: new_depth,
        anc_mask: new_anc_mask,
        save_mask,
    }
}

/// Build a calibrated best-first draft tree (`2 <= m <= 16`, topological `parent[i] < i`) from
/// DFlash v1 top-2 `(tokens, p1, top2, p2)` probabilities.
/// - Confident predictions (`p1 >> p2`) naturally collapse into the full linear chain (`save_mask == 0`).
/// - Uncertain positions automatically branch up to `max_branches` leaves while keeping `m <= max_nodes`.
pub(crate) fn build_q35_best_first_tree(
    anchor_tok: u32,
    prop: &crate::dflash::DFlashProposal,
    max_nodes: usize,
    max_depth: usize,
    max_branches: usize,
) -> DraftTree {
    let beta0: f32 = std::env::var("LUNATIC_Q35_TREE_BETA0")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &f32| v.is_finite())
        .unwrap_or(1.0)
        .clamp(0.1, 10.0);
    let beta_deep: f32 = std::env::var("LUNATIC_Q35_TREE_BETA_DEEP")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &f32| v.is_finite())
        .unwrap_or(1.0)
        .clamp(0.1, 10.0);
    let gamma: f32 = std::env::var("LUNATIC_Q35_TREE_GAMMA")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &f32| v.is_finite())
        .unwrap_or(1.0)
        .clamp(0.1, 1.0);
    let ln_gamma = gamma.ln();

    let cap = max_nodes.clamp(2, 16);
    let steps = prop.tokens.len().min(max_depth).min(15);
    let mut tokens = Vec::with_capacity(cap);
    let mut parent = [-1i32; 16];
    let mut depth = [0u32; 16];
    let mut anc_mask = [0u32; 16];
    tokens.push(anchor_tok);
    anc_mask[0] = 1u32;

    // Candidate extensions: `(cum_logp, parent_node, child_depth, tok, is_branch)`
    #[derive(Clone, Copy)]
    struct Cand {
        score: f32,
        par: usize,
        dep: usize,
        tok: u32,
        is_branch: bool,
    }
    let mut cands: Vec<Cand> = Vec::with_capacity(32);
    let push_children = |cands: &mut Vec<Cand>, par: usize, par_score: f32, next_d: usize| {
        if next_d == 0 || next_d > steps {
            return;
        }
        let s = next_d - 1;
        let beta = if s == 0 { beta0 } else { beta_deep };
        let p1 = prop.p1[s].clamp(1e-6, 1.0);
        cands.push(Cand {
            score: par_score + beta * p1.ln() + ln_gamma,
            par,
            dep: next_d,
            tok: prop.tokens[s],
            is_branch: false,
        });
        let p2 = prop.p2.get(s).copied().unwrap_or(0.0);
        let t2 = prop.top2.get(s).copied().unwrap_or(prop.tokens[s]);
        if t2 != prop.tokens[s] && p2 > 0.05 {
            cands.push(Cand {
                score: par_score + beta * p2.clamp(1e-6, 1.0).ln() + ln_gamma,
                par,
                dep: next_d,
                tok: t2,
                is_branch: true,
            });
        }
    };
    push_children(&mut cands, 0, 0.0, 1);

    let p_min: f32 = std::env::var("LUNATIC_Q35_TREE_PMIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v: &f32| v.is_finite())
        .unwrap_or(0.15)
        .clamp(0.0, 0.99);
    let min_log_score = if p_min > 0.0 { p_min.ln() } else { f32::NEG_INFINITY };

    let mut branches_used = 1usize;
    while tokens.len() < cap && !cands.is_empty() {
        let mut best_i: Option<usize> = None;
        for (i, c) in cands.iter().enumerate() {
            if c.is_branch && branches_used >= max_branches {
                continue;
            }
            if best_i.is_none_or(|bi| c.score > cands[bi].score) {
                best_i = Some(i);
            }
        }
        let Some(bi) = best_i else { break };
        // Once `tokens.len() > 8`, the target GEMMs already run the fixed 16-row `IMMA.16832` tile
        // (`m16_tc`), so filling slots `9..16` with calibrated branches costs almost zero extra GEMM time!
        let eff_min_log = if tokens.len() > 8 {
            min_log_score.min(0.03f32.ln())
        } else {
            min_log_score
        };
        if tokens.len() >= 2 && cands[bi].score < eff_min_log {
            break;
        }
        let c = cands.swap_remove(bi);
        if c.is_branch {
            branches_used += 1;
        }
        let idx = tokens.len();
        tokens.push(c.tok);
        parent[idx] = c.par as i32;
        depth[idx] = c.dep as u32;
        anc_mask[idx] = anc_mask[c.par] | (1u32 << idx);
        push_children(&mut cands, idx, c.score, c.dep + 1);
    }

    dfs_reorder_q35_tree(&tokens, &parent, &depth)
}

/// Whether best-first tree rounds are enabled for the Qwen4 GGUF engine (`LUNATIC_Q4_TREE=1`; default **off**: on
/// GB10 trees verified exact but decoded slower than the linear chain, see the recipe).
pub fn tree_enabled() -> bool {
    matches!(std::env::var("LUNATIC_Q4_TREE").ok().as_deref().map(str::trim), Some("1" | "on" | "true"))
}

/// Maximum tree nodes for the Qwen4 GGUF engine (`LUNATIC_Q4_TREE_MAXNODES`, default 16, clamped 2..=16).
pub fn tree_max_nodes() -> usize {
    std::env::var("LUNATIC_Q4_TREE_MAXNODES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(2, 16)
}
