use super::{ExpertBundleGroup, PoolClassKey};
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug)]
pub enum PoolBudget {
    Minimum,
    Bytes(u64),
    SlotsPerClass(u32),
}

#[derive(Clone, Copy)]
pub struct PoolLimits {
    pub descriptor: u64,
    pub allocation: u64,
    pub alignment: u64,
}

impl PoolLimits {
    pub fn from_gpu(gpu: &vk::Gpu) -> Self {
        Self {
            descriptor: gpu.props.limits.max_storage_buffer_range as u64,
            allocation: gpu.max_mem_alloc_size,
            alignment: sidecar::BUNDLE_ALIGN,
        }
    }
}

#[derive(Debug)]
pub struct PoolGroup {
    pub key: PoolClassKey,
    pub layers: Vec<usize>,
    pub slots: u32,
}

#[derive(Debug)]
pub struct PoolPlan {
    pub groups: Vec<PoolGroup>,
    pub layer_to_group: Vec<usize>,
    pub pool_bytes: u64,
    pub minimum_bytes: u64,
    pub stage_slots: usize,
    pub stage_bytes: u64,
}

pub fn plan_pools(
    layers: &[ExpertBundleGroup],
    top_k: u32,
    width: u32,
    budget: PoolBudget,
    limits: PoolLimits,
) -> Result<PoolPlan> {
    ensure!(
        !layers.is_empty() && top_k > 0 && width > 0 && limits.alignment.is_power_of_two(),
        "invalid expert geometry"
    );
    let step = top_k
        .checked_mul(width)
        .ok_or_else(|| anyhow::anyhow!("verify width overflow"))?;
    let range = limits
        .descriptor
        .min(limits.allocation)
        .min(u32::MAX as u64);
    let mut classes: Vec<PoolGroup> = Vec::new();
    let mut max_stride = 0;
    let mut max_experts = 0;
    for (il, l) in layers.iter().enumerate() {
        let stride = l.bundle_stride;
        ensure!(
            l.layer_idx as usize == il && (1..=65535).contains(&l.n_experts),
            "invalid MoE layer {il}"
        );
        ensure!(
            stride != 0 && stride % limits.alignment == 0 && stride <= range,
            "invalid expert stride {stride} for range {range}"
        );
        let key = PoolClassKey {
            bundle_stride: stride,
            sub_offs: l.sub_offs,
        };
        let i = classes
            .iter()
            .position(|c| c.key == key)
            .unwrap_or_else(|| {
                classes.push(PoolGroup {
                    key,
                    layers: Vec::new(),
                    slots: 0,
                });
                classes.len() - 1
            });
        let class = &mut classes[i];
        class.layers.push(il);
        class.slots = class.slots.max(step.min(l.n_experts));
        ensure!(
            stride * class.slots as u64 <= range,
            "layer {il} needs {} simultaneous slots, exceeding Vulkan range {range}",
            class.slots
        );
        max_stride = max_stride.max(stride);
        max_experts = max_experts.max(l.n_experts);
    }
    let required: u64 = classes
        .iter()
        .map(|c| c.key.bundle_stride * c.slots as u64)
        .sum();
    let capacity = |c: &PoolGroup| -> u64 {
        let cap = (range / c.key.bundle_stride).min(65535);
        c.layers
            .iter()
            .map(|&il| cap.min(layers[il].n_experts as u64))
            .sum()
    };
    match budget {
        PoolBudget::Minimum => (),
        PoolBudget::SlotsPerClass(n) => {
            for c in &mut classes {
                ensure!(
                    n >= c.slots,
                    "MoE cache needs at least {} slots per class for width {width}, requested {n}",
                    c.slots
                );
                c.slots = u32::try_from(capacity(c).min(n as u64))?;
            }
        }
        PoolBudget::Bytes(bytes) => {
            ensure!(
                bytes >= required,
                "MoE cache needs at least {required} bytes, requested {bytes}"
            );
            let mut free = bytes - required;
            let weights: Vec<u64> = classes
                .iter()
                .map(|c| {
                    c.layers
                        .iter()
                        .map(|&il| layers[il].n_experts as u64 * c.key.bundle_stride)
                        .sum()
                })
                .collect();
            loop {
                let eligible =
                    |c: &PoolGroup| c.key.bundle_stride <= free && (c.slots as u64) < capacity(c);
                let total: u128 = classes
                    .iter()
                    .zip(&weights)
                    .filter(|(c, _)| eligible(c))
                    .map(|(_, w)| *w as u128)
                    .sum();
                if total == 0 {
                    break;
                }
                let before = free;
                for (c, &weight) in classes.iter_mut().zip(&weights) {
                    let stride = c.key.bundle_stride;
                    if stride > before || c.slots as u64 == capacity(c) {
                        continue;
                    }
                    let share = (before as u128 * weight as u128 / total) as u64;
                    let add = (share / stride).min(capacity(c) - c.slots as u64);
                    c.slots = c
                        .slots
                        .checked_add(u32::try_from(add)?)
                        .ok_or_else(|| anyhow::anyhow!("slot overflow"))?;
                    free -= add * stride;
                }
                if free == before {
                    let c = classes
                        .iter_mut()
                        .find(|c| c.key.bundle_stride <= free && (c.slots as u64) < capacity(c))
                        .unwrap();
                    c.slots += 1;
                    free -= c.key.bundle_stride;
                }
            }
        }
    }
    let stage_slots = ((32u64 << 20).min(range) / max_stride).clamp(1, max_experts as u64);
    let mut plan = PoolPlan {
        groups: vec![],
        layer_to_group: vec![0; layers.len()],
        pool_bytes: 0,
        minimum_bytes: 0,
        stage_slots: stage_slots as usize,
        stage_bytes: max_stride * stage_slots,
    };
    for class in classes {
        let stride = class.key.bundle_stride;
        let cap = (range / stride).min(65535) as u32;
        let n = class.layers.len();
        // A short tail can contain fewer experts than the descriptor can address.
        for count in class.slots.div_ceil(cap) as usize..=n {
            let mut groups = Vec::with_capacity(count);
            let mut minimum = 0u64;
            let mut maximum = 0u64;
            for i in 0..count {
                let ids = &class.layers[i * n / count..(i + 1) * n / count];
                let min = ids
                    .iter()
                    .map(|&il| step.min(layers[il].n_experts))
                    .max()
                    .unwrap();
                let max = ids
                    .iter()
                    .map(|&il| layers[il].n_experts as u64)
                    .sum::<u64>()
                    .min(cap as u64) as u32;
                minimum += min as u64;
                maximum += max as u64;
                groups.push((ids, min, max));
            }
            if maximum < class.slots as u64 {
                continue;
            }
            ensure!(
                minimum <= class.slots as u64,
                "cache split requires at least {minimum} slots, got {}",
                class.slots
            );
            plan.minimum_bytes += minimum * stride;
            let mut extra = class.slots as u64 - minimum;
            let mut space = maximum - minimum;
            for (ids, min, max) in groups {
                let room = (max - min) as u64;
                let add = if space == 0 {
                    0
                } else {
                    (extra as u128 * room as u128 / space as u128) as u64
                };
                let slots = min + add as u32;
                extra -= add;
                space -= room;
                for &il in ids {
                    plan.layer_to_group[il] = plan.groups.len();
                }
                plan.groups.push(PoolGroup {
                    key: class.key,
                    layers: ids.to_vec(),
                    slots,
                });
                plan.pool_bytes += slots as u64 * stride;
            }
            break;
        }
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quant::Canonical;
    use sidecar::BundleProjKind;

    const LIMITS: PoolLimits = PoolLimits {
        descriptor: 4095 << 20,
        allocation: 23 << 30,
        alignment: 16384,
    };

    fn layers(n: u32, experts: u32, stride: u64) -> Vec<ExpertBundleGroup> {
        (0..n)
            .map(|layer_idx| ExpertBundleGroup {
                layer_idx,
                n_experts: experts,
                bundle_stride: stride,
                hidden: 1024,
                inter: 1024,
                kind: BundleProjKind::SplitGateUpDown,
                w13_canon: Canonical::Q8,
                up_canon: Canonical::Q8,
                dn_canon: Canonical::Q8,
                params_pinned: true,
                direct_gguf: false,
                file_off: 0,
                sub_offs: [0; 6],
                sub_lens: [0; 6],
                pinned_params_offs: [0; 3],
                pinned_params_lens: [0; 3],
                disk_order: vec![],
            })
            .collect()
    }

    #[test]
    fn moe_pool_boundaries() -> Result<()> {
        let q8 = layers(40, 256, 3 << 20);
        for (mb, used, count) in [
            (512u64, 510u64, 1),
            (4096, 4095, 1),
            (8192, 8190, 2),
            (8196, 8196, 3),
            (16384, 16383, 5),
        ] {
            let p = plan_pools(&q8, 8, 1, PoolBudget::Bytes(mb << 20), LIMITS)?;
            assert_eq!(p.pool_bytes, used << 20);
            assert_eq!(p.groups.len(), count);
            assert_eq!(p.stage_slots, 10);
            assert_eq!(p.stage_bytes, 30 << 20);
            assert_eq!(p.minimum_bytes, count as u64 * (24 << 20));
            assert_eq!(p.layer_to_group.len(), 40);
            let mut seen = [0; 40];
            for (i, group) in p.groups.iter().enumerate() {
                assert!(group.slots <= 1365 && group.slots >= 8);
                assert!(group.layers.len().abs_diff(40 / count) <= 1);
                for &l in &group.layers {
                    assert_eq!(p.layer_to_group[l], i);
                    seen[l] += 1;
                }
            }
            assert_eq!(seen, [1; 40]);
        }
        Ok(())
    }

    #[test]
    fn moe_pool_step_and_mixed_formats() -> Result<()> {
        let mut mixed = layers(5, 16, 16384);
        mixed[1].bundle_stride = 32768;
        let plan = |b| plan_pools(&mixed, 4, 4, b, LIMITS);
        assert!(plan(PoolBudget::SlotsPerClass(15)).is_err());
        assert_eq!(plan(PoolBudget::SlotsPerClass(16))?.pool_bytes, 48 * 16384);
        assert_eq!(plan(PoolBudget::Minimum)?.minimum_bytes, 48 * 16384);
        assert!(plan(PoolBudget::Bytes(48 * 16384 - 1)).is_err());
        assert_eq!(plan(PoolBudget::Bytes(50 * 16384))?.pool_bytes, 50 * 16384);
        let tiny = PoolLimits {
            allocation: 15 * 32768,
            ..LIMITS
        };
        assert!(plan_pools(&mixed, 4, 4, PoolBudget::Minimum, tiny).is_err());
        let p = plan_pools(&mixed, 4, 1, PoolBudget::SlotsPerClass(60), tiny)?;
        assert_eq!(p.groups.len(), 3);
        // The one wide layer is capped at 15 experts by the allocation limit.
        assert_eq!(p.pool_bytes, (60 + 15 * 2) * 16384);
        let ids = plan_pools(
            &layers(2, 65535, 16384),
            8,
            1,
            PoolBudget::SlotsPerClass(65536),
            LIMITS,
        )?;
        assert_eq!(ids.groups.len(), 2);
        assert_eq!(ids.groups.iter().map(|g| g.slots).sum::<u32>(), 65536);
        Ok(())
    }
}
