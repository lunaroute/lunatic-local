//! Pure-CPU unit tests for Metal Glimmer multi-slot delta-cached `LookupIndex`
//! and `LookupAcceptance` coupled tree merging (`batch.rs` / `dflash.rs` / `glimmer.rs`).
//!
//! These tests never initialize Metal or load any model weights.

use std::sync::Mutex;

use crate::qwen4_spec::{LookupAcceptance, LookupAgreement, VerifyBudget};
use crate::sample::Rng;

use super::batch::{
    batch_lookup_enabled, extract_slot_lookup_chain, observe_batch_lookup_outcome,
    parse_batch_lookup_enabled, sync_bank_lookup_with_tokens, sync_slot_lookup_on_prefill,
};
use super::dflash::{
    build_coupled_tree, LookupBranch, LookupIndex, TreeConfig, MAX_STEPS, TOP_K,
};

static BATCH_LOOKUP_ENV_LOCK: Mutex<()> = Mutex::new(());

struct EnvRestoreGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvRestoreGuard {
    fn set(key: &'static str, val: Option<&str>) -> Self {
        let prev = std::env::var(key).ok();
        // SAFETY: Serialized by `BATCH_LOOKUP_ENV_LOCK` across all tests in this module.
        unsafe {
            match val {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
        Self { key, prev }
    }
}

impl Drop for EnvRestoreGuard {
    fn drop(&mut self) {
        // SAFETY: Serialized by `BATCH_LOOKUP_ENV_LOCK` across all tests in this module.
        unsafe {
            match self.prev.as_deref() {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

fn default_tree_cfg() -> TreeConfig {
    TreeConfig {
        enabled: true,
        fixed_size: None,
        inv_temp: 0.65,
        beta0: 1.0,
        beta_deep: 1.0,
        gamma: 1.0,
    }
}

/// Build synthetic DFlash candidate tables where each step proposes tokens starting at `base_tok`
/// with decreasing logits and zero transition bias.
fn synthetic_draft_tables(
    steps: usize,
    base_tok: u32,
) -> (
    Vec<[u32; TOP_K]>,
    Vec<[f32; TOP_K]>,
    Vec<[[f32; TOP_K]; TOP_K]>,
) {
    let mut cand_ids = vec![[u32::MAX; TOP_K]; steps];
    let mut unary_vals = vec![[f32::NEG_INFINITY; TOP_K]; steps];
    let trans_edges = vec![[[0.0f32; TOP_K]; TOP_K]; steps];
    for step in 0..steps {
        for k in 0..4 {
            cand_ids[step][k] = base_tok + (step as u32) * 16 + k as u32;
            unary_vals[step][k] = 2.0 - 0.5 * k as f32;
        }
    }
    (cand_ids, unary_vals, trans_edges)
}

/// Trace `chain` from root (node 0) inside `tree`, returning the matching node indices.
fn find_chain_nodes(tree: &super::dflash::DraftTree, chain: &[u32]) -> Vec<usize> {
    let (active, p8) = tree.active_len_and_parents_u8();
    let mut path = Vec::new();
    let mut parent = 0usize;
    for &tok in chain {
        let Some(child) = ((parent + 1)..active)
            .find(|&i| usize::from(p8[i]) == parent && tree.tokens[i] == tok)
        else {
            break;
        };
        path.push(child);
        parent = child;
    }
    path
}

#[test]
fn warm_prefix_delta_reuse_does_not_reindex_existing_tokens() {
    // Turn 1: 2,000-token prompt containing a repeated 8-token code pattern.
    let mut p1: Vec<u32> = (0..2_000).map(|i| 1_000 + ((i * 37) % 900) as u32).collect();
    let pattern = [42u32, 43, 44, 45, 700, 701, 702, 703];
    p1[500..508].copy_from_slice(&pattern);

    let mut slot0 = LookupIndex::new();
    let mut bank_lookup: Option<LookupIndex> = None;

    // Cold Turn 1 prefill builds the full trie once.
    let reused_cold = sync_slot_lookup_on_prefill(&mut slot0, None, &p1, true);
    assert!(!reused_cold, "cold slot should not report warm reuse");
    assert_eq!(slot0.tokens(), p1.as_slice());
    assert_eq!(
        slot0.extend_calls(),
        p1.len() - (LookupIndex::MIN_MATCH - 1),
        "cold build must index every suffix position once"
    );

    // End of prefill: bank snapshots `slot0`'s index in place (0 extra extend calls).
    sync_bank_lookup_with_tokens(&mut bank_lookup, &p1, Some(&slot0), true, false);
    let bank_after_prefill = bank_lookup.as_ref().expect("bank lookup populated");
    assert_eq!(bank_after_prefill.tokens(), p1.as_slice());
    let bank_calls_at_prefill = bank_after_prefill.extend_calls();

    // Turn 1 decode generates 20 tokens (19 committed to KV + 1 trailing anchor).
    let gen_toks: Vec<u32> = (0..20).map(|i| 5_000 + i).collect();
    slot0.append(&gen_toks);
    let mut kv_turn1 = p1.clone();
    kv_turn1.extend_from_slice(&gen_toks[..19]);

    // Turn 1 Done: bank extends ONLY the 19 newly committed KV tokens.
    sync_bank_lookup_with_tokens(&mut bank_lookup, &kv_turn1, Some(&slot0), true, false);
    let bank_after_turn1 = bank_lookup.as_ref().expect("bank lookup retained");
    assert_eq!(bank_after_turn1.tokens(), kv_turn1.as_slice());
    assert_eq!(
        bank_after_turn1.extend_calls() - bank_calls_at_prefill,
        19,
        "bank sync must index ONLY the 19 new committed tokens"
    );
    let bank_calls_before_turn2 = bank_after_turn1.extend_calls();

    // Turn 2: slot reset, then warm continuation adds 200 new tokens ending with `pattern[..4]`.
    slot0.clear();
    let mut p2 = kv_turn1.clone();
    let mut delta: Vec<u32> = (0..196).map(|i| 6_000 + i).collect();
    delta.extend_from_slice(&pattern[..4]); // ends with [42, 43, 44, 45] -> should propose [700..703]
    p2.extend_from_slice(&delta);

    let reused_warm =
        sync_slot_lookup_on_prefill(&mut slot0, bank_lookup.as_ref(), &p2, true);
    assert!(reused_warm, "warm bank hit must reuse prefix");
    assert_eq!(
        bank_lookup
            .as_ref()
            .expect("bank lookup must remain intact across begin_prefill_slot")
            .tokens(),
        kv_turn1.as_slice()
    );
    assert_eq!(slot0.tokens(), p2.as_slice());
    assert_eq!(
        slot0.extend_calls() - bank_calls_before_turn2,
        delta.len(),
        "warm Turn 2 must index ONLY the {} delta tokens, never re-indexing the {} prefix tokens",
        delta.len(),
        kv_turn1.len()
    );

    // End of Turn 2 prefill: bank extends in place by ONLY `delta.len()` (no full re-clone!).
    sync_bank_lookup_with_tokens(&mut bank_lookup, &p2, Some(&slot0), true, false);
    let bank_after_turn2_prefill = bank_lookup.as_ref().expect("bank lookup intact");
    assert_eq!(bank_after_turn2_prefill.tokens(), p2.as_slice());
    assert_eq!(
        bank_after_turn2_prefill.extend_calls() - bank_calls_before_turn2,
        delta.len(),
        "end-of-prefill bank sync must extend in O(delta)"
    );

    // Proposals must match a freshly built LookupIndex over `p2` bit-for-bit.
    let mut fresh = LookupIndex::new();
    fresh.append(&p2);
    assert_eq!(slot0.match_len(), fresh.match_len());
    assert_eq!(slot0.proposals(8), fresh.proposals(8));
    assert_eq!(slot0.proposals(4), &[700, 701, 702, 703]);

    // Shared bank case: sibling slot also clones from intact bank and only indexes delta.
    let shared_calls_before = bank_lookup.as_ref().unwrap().extend_calls();
    let mut slot1 = LookupIndex::new();
    let mut p3 = p2.clone();
    p3.extend_from_slice(&[8_001, 8_002, 8_003, 8_004, 8_005]);
    let reused_shared =
        sync_slot_lookup_on_prefill(&mut slot1, bank_lookup.as_ref(), &p3, true);
    assert!(reused_shared, "shared bank hit must reuse prefix via clone");
    assert_eq!(
        bank_lookup.as_ref().expect("shared bank must remain intact").tokens(),
        p2.as_slice()
    );
    assert_eq!(slot1.tokens(), p3.as_slice());
    assert_eq!(
        slot1.extend_calls() - shared_calls_before,
        5,
        "shared bank reuse must index ONLY the 5 new tokens"
    );

    // In-place slot reuse without a bank hit (e.g., direct continuation on same slot).
    let slot1_before = slot1.extend_calls();
    let mut p4 = p3.clone();
    p4.extend_from_slice(&[9_001, 9_002, 9_003]);
    let reused_inplace = sync_slot_lookup_on_prefill(&mut slot1, None, &p4, true);
    assert!(reused_inplace, "in-place slot prefix continuation must reuse");
    assert_eq!(slot1.tokens(), p4.as_slice());
    assert_eq!(slot1.extend_calls() - slot1_before, 3);
}

#[test]
fn divergence_shorter_prompt_and_reset_rebuild_cleanly_without_contamination() {
    // Conversation A contains a unique trigger `[100, 101, 102, 103] -> [999, 998, 997, 996]`
    // after token position 50.
    let mut conv_a: Vec<u32> = (0..120).map(|i| 200 + i).collect();
    conv_a[60..68].copy_from_slice(&[100, 101, 102, 103, 999, 998, 997, 996]);

    let mut slot = LookupIndex::new();
    let _ = sync_slot_lookup_on_prefill(&mut slot, None, &conv_a, true);
    let mut bank_lookup: Option<LookupIndex> = None;
    sync_bank_lookup_with_tokens(&mut bank_lookup, &conv_a, Some(&slot), true, false);

    // (1) Prefix divergence at position 50: Conversation B ends with `[100, 101, 102, 103]`,
    // which NEVER occurred earlier in B (only in A's diverged tail!).
    let mut conv_b: Vec<u32> = conv_a[..50].to_vec();
    conv_b.extend((0..30).map(|i| 4_000 + i));
    conv_b.extend_from_slice(&[100, 101, 102, 103]);

    let calls_before = slot.extend_calls();
    let reused_div =
        sync_slot_lookup_on_prefill(&mut slot, bank_lookup.as_ref(), &conv_b, true);
    assert!(!reused_div, "diverged prompt must NOT reuse old trie");
    assert_eq!(slot.tokens(), conv_b.as_slice());
    assert_eq!(
        slot.extend_calls() - calls_before,
        conv_b.len() - (LookupIndex::MIN_MATCH - 1),
        "diverged prompt must cleanly rebuild full trie"
    );
    assert_eq!(
        slot.match_len(),
        0,
        "must not match tokens from conversation A's diverged tail"
    );
    assert!(slot.proposals(8).is_empty());

    // (2) Shorter prompt (truncation of conv_a to first 40 tokens, then appending trigger):
    // Even if `slot` holds full `conv_a`, passing a strict prefix `conv_a[..40]` must rebuild.
    let _ = sync_slot_lookup_on_prefill(&mut slot, None, &conv_a, true);
    let shorter = &conv_a[..40];
    let reused_short = sync_slot_lookup_on_prefill(&mut slot, None, shorter, true);
    assert!(!reused_short, "shorter prompt must rebuild cleanly");
    assert_eq!(slot.tokens(), shorter);
    // Appending the trigger from conv_a[60..64] must NOT find conv_a[64..68]!
    slot.append(&[100, 101, 102, 103]);
    assert_eq!(slot.match_len(), 0);
    assert!(slot.proposals(8).is_empty());

    // (3) Slot reset clears all state so no stale proposals remain.
    slot.clear();
    assert!(slot.is_empty());
    assert_eq!(slot.match_len(), 0);
    assert!(slot.proposals(8).is_empty());
    assert!(extract_slot_lookup_chain(&slot, 103, 16, true).is_none());

    // (4) Bank truncation / divergence never allows `bank.lookup_idx` to drift out of sync.
    assert_eq!(bank_lookup.as_ref().unwrap().tokens(), conv_a.as_slice());
    sync_bank_lookup_with_tokens(&mut bank_lookup, &conv_a[..50], None, true, false);
    assert!(
        bank_lookup.is_none(),
        "bank truncation without matching slot lookup must clear bank.lookup_idx"
    );
}

#[test]
fn coupled_tree_merges_lookup_chains_for_multislot_greedy_and_sampled() {
    // Two concurrent slots with completely disjoint 16-token verbatim suffix matches:
    // Slot 0 ends with [10..26] -> verbatim continuation [50, 60, 70, 80, 90]
    // Slot 1 ends with [100..116] -> verbatim continuation [140, 150, 160, 170, 180]
    let mut prompt0: Vec<u32> = vec![1, 2, 3];
    let suffix0: Vec<u32> = (10..26).collect();
    prompt0.extend_from_slice(&suffix0);
    prompt0.extend_from_slice(&[50, 60, 70, 80, 90, 91, 92, 93]);
    prompt0.extend_from_slice(&suffix0);

    let mut prompt1: Vec<u32> = vec![4, 5, 6];
    let suffix1: Vec<u32> = (100..116).collect();
    prompt1.extend_from_slice(&suffix1);
    prompt1.extend_from_slice(&[140, 150, 160, 170, 180, 181, 182, 183]);
    prompt1.extend_from_slice(&suffix1);

    let mut lookups = [LookupIndex::new(), LookupIndex::new()];
    lookups[0].append(&prompt0);
    lookups[1].append(&prompt1);
    let anchors = [25u32, 115u32];
    let expected_chains = [
        vec![50u32, 60, 70, 80],
        vec![140u32, 150, 160, 170],
    ];

    // Anchor mismatch guard: wrong anchor must yield None.
    assert!(extract_slot_lookup_chain(&lookups[0], 999, 16, true).is_none());

    let tree_size = 16usize;
    let vocab = 100_000u32;
    let cfg = default_tree_cfg();
    let budget = VerifyBudget::new();
    let lookup_acc = LookupAcceptance::new();

    // Draft proposes tokens in 10_000..11_000 (completely disjoint from lookup chains!).
    let (cand0, unary0, trans0) = synthetic_draft_tables(MAX_STEPS, 10_000);
    let (cand1, unary1, trans1) = synthetic_draft_tables(MAX_STEPS, 20_000);
    let drafts = [
        (&cand0, &unary0, &trans0),
        (&cand1, &unary1, &trans1),
    ];

    for sampled in [false, true] {
        let acc = budget.acceptance(sampled);
        let chains: Vec<Option<(Vec<u32>, usize)>> = (0..2)
            .map(|i| extract_slot_lookup_chain(&lookups[i], anchors[i], tree_size, true))
            .collect();
        assert!(chains[0].is_some() && chains[1].is_some());

        let mut rng0 = Rng::new(101);
        let mut rng1 = Rng::new(202);
        let keys0: [u64; MAX_STEPS] = std::array::from_fn(|_| rng0.next_u64());
        let keys1: [u64; MAX_STEPS] = std::array::from_fn(|_| rng1.next_u64());
        let gumbels = [
            sampled.then_some((0.7f32, &keys0)),
            sampled.then_some((0.7f32, &keys1)),
        ];

        // Parallel per-slot tree construction mirroring `batch.rs`'s `std::thread::scope`.
        let (trees_no_lookup, trees_with_lookup): (Vec<_>, Vec<_>) = std::thread::scope(|s| {
            let la_ref = &lookup_acc;
            let cfg_ref = &cfg;
            let acc_ref = &acc;
            let handles: Vec<_> = (0..2)
                .map(|i| {
                    let (cands, unary, trans) = drafts[i];
                    let anchor = anchors[i];
                    let gumbel = gumbels[i];
                    let lchain = chains[i].as_ref();
                    s.spawn(move || {
                        let without = build_coupled_tree(
                            anchor,
                            tree_size,
                            vocab,
                            cands,
                            unary,
                            trans,
                            cfg_ref,
                            acc_ref,
                            gumbel,
                            None,
                        );
                        let lb = lchain.map(|(ch, mlen)| LookupBranch {
                            chain: ch.as_slice(),
                            match_len: *mlen,
                            acc: la_ref,
                            sampled,
                        });
                        let with = build_coupled_tree(
                            anchor,
                            tree_size,
                            vocab,
                            cands,
                            unary,
                            trans,
                            cfg_ref,
                            acc_ref,
                            gumbel,
                            lb.as_ref(),
                        );
                        (without, with)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).unzip()
        });

        for i in 0..2 {
            // Without lookup: verbatim chain is absent and all agreements are None.
            assert!(
                find_chain_nodes(&trees_no_lookup[i], &expected_chains[i]).is_empty(),
                "sampled={sampled} slot={i}: chain must not appear without LookupBranch"
            );
            assert!(trees_no_lookup[i].agreements.iter().all(Option::is_none));

            // With lookup: verbatim chain is merged directly under root with Some(agreement).
            let merged_nodes = find_chain_nodes(&trees_with_lookup[i], &expected_chains[i]);
            assert!(
                merged_nodes.len() >= 3,
                "sampled={sampled} slot={i}: expected >=3 verbatim lookup nodes merged, got {}",
                merged_nodes.len()
            );
            for &node in &merged_nodes {
                assert!(
                    trees_with_lookup[i].agreements[node].is_some(),
                    "merged lookup node {node} must record LookupAgreement"
                );
            }

            // No cross-slot contamination.
            let other = 1 - i;
            assert!(
                !trees_with_lookup[i].tokens.contains(&expected_chains[other][0]),
                "slot {i} must never receive slot {other}'s lookup tokens"
            );
        }
    }
}

#[test]
fn lookup_acceptance_observation_updates_greedy_and_sampled_tables() {
    let vocab = 100_000u32;
    let tree_size = 16usize;
    let cfg = default_tree_cfg();
    let budget = VerifyBudget::new();
    let chain = [50u32, 60, 70, 80];
    let match_len = 8usize;

    // Make draft agree at step 0 (`Top`: 50), step 1 (`Candidate`: 60), and be absent at steps 2..3.
    let (mut cands, unary, trans) = synthetic_draft_tables(MAX_STEPS, 10_000);
    cands[0][0] = 50; // LookupAgreement::Top
    cands[1][2] = 60; // LookupAgreement::Candidate

    for sampled in [false, true] {
        let mut la = LookupAcceptance::new();
        let acc = budget.acceptance(sampled);
        let mut rng = Rng::new(777);
        let keys: [u64; MAX_STEPS] = std::array::from_fn(|_| rng.next_u64());
        let gumbel = sampled.then_some((0.6f32, &keys));

        let la_snap = la.clone();
        let lb = LookupBranch {
            chain: &chain,
            match_len,
            acc: &la_snap,
            sampled,
        };
        let tree = build_coupled_tree(
            40,
            tree_size,
            vocab,
            &cands,
            &unary,
            &trans,
            &cfg,
            &acc,
            gumbel,
            Some(&lb),
        );
        let nodes = find_chain_nodes(&tree, &chain);
        assert_eq!(
            nodes.len(),
            4,
            "sampled={sampled}: full 4-token chain must be present in tree for outcome testing"
        );
        assert_eq!(tree.agreements[nodes[0]], Some(LookupAgreement::Top));
        assert_eq!(tree.agreements[nodes[1]], Some(LookupAgreement::Candidate));
        assert_eq!(tree.agreements[nodes[2]], Some(LookupAgreement::Absent));

        // Capture sibling table (opposite `sampled`) to assert strict isolation.
        let other = !sampled;
        let other_prior_0 = la.rate(other, match_len, 0, LookupAgreement::Top);
        let other_prior_2 = la.rate(other, match_len, 2, LookupAgreement::Absent);

        // (a) Full acceptance of all 4 lookup tokens.
        let mut la_full = la.clone();
        let prior_d2 = la_full.rate(sampled, match_len, 2, LookupAgreement::Absent);
        let out_full = observe_batch_lookup_outcome(
            &mut la_full,
            sampled,
            match_len,
            &chain,
            &tree,
            &nodes,
            999,
        );
        assert_eq!(out_full.accepted, 4);
        assert_eq!(out_full.verified.len(), 4);
        assert!(
            la_full.rate(sampled, match_len, 2, LookupAgreement::Absent) > prior_d2,
            "sampled={sampled}: accepted lookup node must raise acceptance rate"
        );
        assert_eq!(
            la_full.rate(other, match_len, 0, LookupAgreement::Top).to_bits(),
            other_prior_0.to_bits(),
            "observing sampled={sampled} must not mutate sampled={other} table"
        );
        assert_eq!(
            la_full.rate(other, match_len, 2, LookupAgreement::Absent).to_bits(),
            other_prior_2.to_bits()
        );

        // (b) Partial acceptance: first 2 lookup tokens accepted, 3rd rejected (`bonus_tok = 999 != 70`).
        let mut la_partial = la.clone();
        let prior_d1 = la_partial.rate(sampled, match_len, 1, LookupAgreement::Candidate);
        let prior_d2 = la_partial.rate(sampled, match_len, 2, LookupAgreement::Absent);
        let out_partial = observe_batch_lookup_outcome(
            &mut la_partial,
            sampled,
            match_len,
            &chain,
            &tree,
            &nodes[..2],
            999,
        );
        assert_eq!(out_partial.accepted, 2);
        assert_eq!(out_partial.verified.len(), 3);
        assert!(
            la_partial.rate(sampled, match_len, 1, LookupAgreement::Candidate) > prior_d1,
            "accepted prefix depth 1 must increase"
        );
        assert!(
            la_partial.rate(sampled, match_len, 2, LookupAgreement::Absent) < prior_d2,
            "rejected depth 2 must decrease"
        );

        // (c) 0-accepted path: rejected immediately at depth 0 (`accepted_path = []`, `bonus_tok = 888 != 50`).
        let prior_d0 = la.rate(sampled, match_len, 0, LookupAgreement::Top);
        let out_zero = observe_batch_lookup_outcome(
            &mut la,
            sampled,
            match_len,
            &chain,
            &tree,
            &[],
            888,
        );
        assert_eq!(out_zero.accepted, 0);
        assert_eq!(out_zero.verified.len(), 1);
        assert!(
            la.rate(sampled, match_len, 0, LookupAgreement::Top) < prior_d0,
            "0-accepted path must lower depth-0 acceptance rate"
        );
        assert_eq!(
            la.rate(other, match_len, 0, LookupAgreement::Top).to_bits(),
            other_prior_0.to_bits()
        );
    }
}

#[test]
fn batch_lookup_env_opt_out_disables_lookup_injection() {
    // Pure parser checks (no env mutation).
    assert!(parse_batch_lookup_enabled(None));
    assert!(parse_batch_lookup_enabled(Some("")));
    assert!(parse_batch_lookup_enabled(Some("1")));
    assert!(parse_batch_lookup_enabled(Some("true")));
    assert!(parse_batch_lookup_enabled(Some("on")));
    assert!(!parse_batch_lookup_enabled(Some("0")));
    assert!(!parse_batch_lookup_enabled(Some(" 0 ")));
    assert!(!parse_batch_lookup_enabled(Some("false")));
    assert!(!parse_batch_lookup_enabled(Some("FALSE")));
    assert!(!parse_batch_lookup_enabled(Some("off")));
    assert!(!parse_batch_lookup_enabled(Some("OFF")));

    let _lock = BATCH_LOOKUP_ENV_LOCK.lock().unwrap();

    let prompt = [
        1u32, 2, 3, 10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 10, 20, 30, 40,
    ];
    let mut idx = LookupIndex::new();
    idx.append(&prompt);
    assert!(idx.match_len() >= LookupIndex::MIN_MATCH);

    let cfg = default_tree_cfg();
    let budget = VerifyBudget::new();
    let acc = budget.acceptance(false);
    let la = LookupAcceptance::new();
    let (cands, unary, trans) = synthetic_draft_tables(MAX_STEPS, 10_000);
    let baseline = build_coupled_tree(40, 16, 100_000, &cands, &unary, &trans, &cfg, &acc, None, None);

    for off_val in ["0", "false", "off"] {
        let _guard = EnvRestoreGuard::set("LUNATIC_GLIMMER_BATCH_LOOKUP", Some(off_val));
        assert!(
            !batch_lookup_enabled(),
            "LUNATIC_GLIMMER_BATCH_LOOKUP={off_val} must disable batch lookup"
        );
        let chain = extract_slot_lookup_chain(&idx, 40, 16, batch_lookup_enabled());
        assert!(
            chain.is_none(),
            "extract_slot_lookup_chain must return None when opt-out={off_val}"
        );
        let lb = chain.as_ref().map(|(ch, mlen)| LookupBranch {
            chain: ch.as_slice(),
            match_len: *mlen,
            acc: &la,
            sampled: false,
        });
        let tree = build_coupled_tree(
            40,
            16,
            100_000,
            &cands,
            &unary,
            &trans,
            &cfg,
            &acc,
            None,
            lb.as_ref(),
        );
        assert_eq!(tree.tokens, baseline.tokens);
        assert_eq!(tree.parents, baseline.parents);
        assert!(tree.agreements.iter().all(Option::is_none));
    }

    // Re-enabling (unset or "1") restores lookup injection.
    for on_val in [None, Some("1")] {
        let _guard = EnvRestoreGuard::set("LUNATIC_GLIMMER_BATCH_LOOKUP", on_val);
        assert!(batch_lookup_enabled());
        let chain = extract_slot_lookup_chain(&idx, 40, 16, batch_lookup_enabled());
        assert!(
            chain.is_some(),
            "batch lookup must be active when LUNATIC_GLIMMER_BATCH_LOOKUP={on_val:?}"
        );
    }
}

#[test]
fn concurrent_sibling_admission_on_same_bank_reuses_prefix_without_rebuild() {
    // Shared 2,000-token prefix already synced into Bank 0.
    let prefix: Vec<u32> = (0..2_000).map(|i| 1_000 + ((i * 29) % 900) as u32).collect();
    let mut seed = LookupIndex::new();
    let _ = sync_slot_lookup_on_prefill(&mut seed, None, &prefix, true);
    let mut bank_lookup: Option<LookupIndex> = None;
    sync_bank_lookup_with_tokens(&mut bank_lookup, &prefix, Some(&seed), true, false);
    let bank_calls_before = bank_lookup.as_ref().unwrap().extend_calls();

    // Two sibling requests arrive in the same admission wave (serve/prefill_ragged_slots),
    // both extending Bank 0's cached prefix before `advance_prefill_wave` completes.
    let mut ids0 = prefix.clone();
    ids0.extend_from_slice(&[7_001, 7_002, 7_003, 7_004, 7_005]);
    let mut ids1 = prefix.clone();
    ids1.extend_from_slice(&[8_001, 8_002, 8_003, 8_004, 8_005, 8_006]);

    // Slot 0 is admitted first.
    let mut slot0 = LookupIndex::new();
    let reused0 = sync_slot_lookup_on_prefill(&mut slot0, bank_lookup.as_ref(), &ids0, true);
    assert!(reused0, "slot 0 must reuse bank prefix");
    assert_eq!(slot0.extend_calls() - bank_calls_before, 5);

    // Slot 1 is admitted immediately after against the SAME Bank 0 while Slot 0 has not finished prefill yet.
    let mut slot1 = LookupIndex::new();
    let reused1 = sync_slot_lookup_on_prefill(&mut slot1, bank_lookup.as_ref(), &ids1, true);
    assert!(
        reused1,
        "slot 1 admitted against same bank before slot 0 finishes prefill must reuse prefix, not rebuild O(ctx)"
    );
    assert_eq!(slot1.tokens(), ids1.as_slice());
    assert_eq!(
        slot1.extend_calls() - bank_calls_before,
        6,
        "slot 1 must only index its 6 delta tokens"
    );
}

#[test]
fn mid_prefill_cancel_preserves_bank_lookup_for_next_turn() {
    // Turn 1 committed 2,000 tokens into Bank 0.
    let p1: Vec<u32> = (0..2_000).map(|i| 1_000 + ((i * 31) % 900) as u32).collect();
    let mut slot0 = LookupIndex::new();
    let _ = sync_slot_lookup_on_prefill(&mut slot0, None, &p1, true);
    let mut bank_lookup: Option<LookupIndex> = None;
    sync_bank_lookup_with_tokens(&mut bank_lookup, &p1, Some(&slot0), true, false);

    // Turn 2 starts prefill on p1 + 500 new tokens (hit on Bank 0),
    // processes 100 tokens in wave 1, and is cancelled mid-prefill.
    slot0.clear();
    let mut p2 = p1.clone();
    p2.extend((0..500).map(|i| 5_000 + i));
    let reused_t2 = sync_slot_lookup_on_prefill(&mut slot0, bank_lookup.as_ref(), &p2, true);
    assert!(reused_t2);

    // Mid-prefill cancel syncs only the 2,100 committed KV tokens (`committed.len() < slot0.len()`)
    // and then calls `reset_seq_slot(0)` (`slot0.clear()`).
    let committed = &p2[..2_100];
    sync_bank_lookup_with_tokens(&mut bank_lookup, committed, Some(&slot0), true, false);
    slot0.clear();

    // Turn 3 retries `p2` against Bank 0 (now at 2,100 committed tokens): must reuse in O(delta)!
    let bank_calls_after_cancel = bank_lookup
        .as_ref()
        .expect("mid-prefill cancel must preserve bank_lookup at committed prefix")
        .extend_calls();
    let reused_t3 = sync_slot_lookup_on_prefill(&mut slot0, bank_lookup.as_ref(), &p2, true);
    assert!(reused_t3, "turn after mid-prefill cancel must reuse bank_lookup");
    assert_eq!(slot0.tokens(), p2.as_slice());
    assert_eq!(
        slot0.extend_calls() - bank_calls_after_cancel,
        400,
        "turn 3 must index only the remaining 400 tokens"
    );
}

#[test]
fn disabled_batch_lookup_skips_prefill_and_bank_indexing() {
    let prompt: Vec<u32> = (0..500).map(|i| 100 + i).collect();
    let mut slot = LookupIndex::new();
    let mut bank_lookup: Option<LookupIndex> = None;

    // Cold prefill while disabled must not index anything.
    let reused = sync_slot_lookup_on_prefill(&mut slot, bank_lookup.as_ref(), &prompt, false);
    assert!(!reused);
    assert!(slot.is_empty());
    assert_eq!(slot.extend_calls(), 0);

    // Bank sync while disabled must not allocate or populate `bank_lookup`.
    sync_bank_lookup_with_tokens(&mut bank_lookup, &prompt, Some(&slot), false, false);
    assert!(bank_lookup.is_none());

    // Previously populated slot/bank tries are cleared when disabled so no stale state lingers.
    let _ = sync_slot_lookup_on_prefill(&mut slot, None, &prompt, true);
    sync_bank_lookup_with_tokens(&mut bank_lookup, &prompt, Some(&slot), true, false);
    assert!(!slot.is_empty() && bank_lookup.is_some());
    let calls_before = slot.extend_calls();
    let reused_off = sync_slot_lookup_on_prefill(&mut slot, bank_lookup.as_ref(), &prompt, false);
    assert!(!reused_off);
    assert!(slot.is_empty());
    assert_eq!(slot.extend_calls(), calls_before);
    sync_bank_lookup_with_tokens(&mut bank_lookup, &prompt, Some(&slot), false, false);
    assert!(bank_lookup.is_none());
}

#[test]
fn prompt_anchor_thinking_strip_avoids_full_rebuild() {
    // Turn 1: 2,000-token prompt P1 synced at prefill end (saving prompt_anchor at 2,000),
    // followed by 300 generated `<think>...</think> answer` tokens synced at Turn 1 end
    // (`save_prompt_anchor = false`, `prompt_anchor.is_some()` => `pin_to_anchor = true`).
    let p1: Vec<u32> = (0..2_000).map(|i| 1_000 + ((i * 41) % 900) as u32).collect();
    let mut slot0 = LookupIndex::new();
    let _ = sync_slot_lookup_on_prefill(&mut slot0, None, &p1, true);
    let mut bank_lookup: Option<LookupIndex> = None;
    sync_bank_lookup_with_tokens(&mut bank_lookup, &p1, Some(&slot0), true, false);
    let calls_at_p1 = bank_lookup.as_ref().unwrap().extend_calls();

    let think_and_answer: Vec<u32> = (0..300).map(|i| 20_000 + i).collect();
    slot0.append(&think_and_answer);
    let mut bank_tokens = p1.clone();
    bank_tokens.extend_from_slice(&think_and_answer);
    // Decode-end sync on an anchored bank keeps `bank_lookup` pinned at P1 (zero extra RAM).
    sync_bank_lookup_with_tokens(&mut bank_lookup, &bank_tokens, Some(&slot0), true, true);
    assert_eq!(bank_lookup.as_ref().unwrap().tokens(), p1.as_slice());
    assert_eq!(bank_lookup.as_ref().unwrap().extend_calls(), calls_at_p1);
    slot0.clear();

    // Turn 2 (reasoning mode `xhigh`): `<think>` stripped, so P2 = P1 + answer + user_msg
    // matches Bank 0's `prompt_anchor` at position 2,000 (`use_anchor = true`).
    let mut p2 = p1.clone();
    p2.extend((0..150).map(|i| 30_000 + i));
    let reused = sync_slot_lookup_on_prefill(&mut slot0, bank_lookup.as_ref(), &p2, true);
    assert!(
        reused,
        "prompt_anchor follow-up turn (thinking stripped) must not regress to O(ctx) full rebuild"
    );
    assert_eq!(slot0.tokens(), p2.as_slice());
    assert_eq!(
        slot0.extend_calls() - calls_at_p1,
        150,
        "thinking-stripped follow-up must only index the 150 delta tokens"
    );

    // End of Turn 2 prefill (`save_prompt_anchor = true` => `pin_to_anchor = false`):
    // `bank.tokens` truncated to `common = 2000` (keeping `bank_lookup` at 2000) then extended to P2.
    sync_bank_lookup_with_tokens(&mut bank_lookup, &p2, Some(&slot0), true, false);
    assert_eq!(bank_lookup.as_ref().unwrap().tokens(), p2.as_slice());
    assert_eq!(
        bank_lookup.as_ref().unwrap().extend_calls() - calls_at_p1,
        150,
        "Turn 2 prefill-end bank sync must extend in place by only 150 tokens"
    );

    // Truncation below `bank_lookup.len()` even with `pin_to_anchor = true` MUST still clear it.
    sync_bank_lookup_with_tokens(&mut bank_lookup, &p1[..500], None, true, true);
    assert!(
        bank_lookup.is_none(),
        "truncation below pinned anchor length must clear stale bank_lookup"
    );
}
