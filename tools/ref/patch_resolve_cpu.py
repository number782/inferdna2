p=r'crates\inf-engine\src\moe.rs'
t=open(p,encoding='utf-8').read()
a=t.index('    /// Resolve slots for this layer\'s experts')
b=t.index('    /// ERNIE-4.5-MoE token decode:', a)
new = r'''    /// Resolve slots for this layer's experts (per-layer LRU eviction) and stage any
    /// misses from the GGUF mmap into the host staging buffer. Returns the slot per
    /// expert and the staged copy list. (No CPU-share; used by prefill paths.)
    fn resolve_and_stage(
        &mut self,
        layer: u32,
        expert_ids: &[u32],
        weights: &[f32],
    ) -> Result<(Vec<u32>, Vec<StageCopy>), String> {
        let (slots, copies, _) = self.resolve_and_stage_ex(layer, expert_ids, weights, false)?;
        Ok((slots, copies))
    }

    /// `resolve_and_stage` with optional CPU-share of misses (round 25): when
    /// `allow_cpu` and the layer's expert types have CPU kernels, misses are
    /// returned with `slots[i] = u32::MAX`, `cpu_mask[i] = true`, and are NOT
    /// staged/uploaded (the caller computes them on the CPU pool). Hits always
    /// stay on the GPU; CPU-assigned misses are counted as cache misses.
    fn resolve_and_stage_ex(
        &mut self,
        layer: u32,
        expert_ids: &[u32],
        weights: &[f32],
        allow_cpu: bool,
    ) -> Result<(Vec<u32>, Vec<StageCopy>, Vec<bool>), String> {
        let _ = weights;
        let n = expert_ids.len();
        let li = layer as usize;
        let per = self.slots_per_layer as usize;
        let layer_base = layer * self.slots_per_layer;
        let mut slots_used = vec![u32::MAX; n];
        let mut cpu_mask = vec![false; n];
        let mut miss_idx: Vec<usize> = Vec::new();
        for (i, &e) in expert_ids.iter().enumerate() {
            let mut found: Option<usize> = None;
            for s in 0..per {
                if self.layer_owner[li][s] == e {
                    found = Some(s);
                    break;
                }
            }
            if let Some(s) = found {
                self.layer_last[li][s] = self.tick;
                self.tick += 1;
                self.stats.hits += 1;
                slots_used[i] = layer_base + s as u32;
            } else {
                miss_idx.push(i);
            }
        }
        let min_cpu = std::env::var("INF_CPU_SHARE_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2);
        let max_cpu = std::env::var("INF_CPU_SHARE_MAX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8);
        let lw = self.layers[li];
        let layer_cpu_ok = allow_cpu
            && self.cpu_share > 0
            && lw.is_moe
            && crate::cpu_share::expert_supported(lw.gate.ty, lw.up.ty, lw.down.ty)
            && lw.gate.in_dim == self.cfg.hidden
            && lw.up.in_dim == self.cfg.hidden
            && lw.gate.out_dim == self.cfg.moe_ffn
            && lw.up.out_dim == self.cfg.moe_ffn
            && lw.down.in_dim == self.cfg.moe_ffn
            && lw.down.out_dim == self.cfg.hidden;
        let mut cpu_take = 0usize;
        if layer_cpu_ok && miss_idx.len() >= min_cpu {
            cpu_take = miss_idx.len().min(max_cpu);
            for &i in &miss_idx[..cpu_take] {
                cpu_mask[i] = true;
                self.stats.cpu_experts += 1;
                self.stats.misses += 1;
            }
        }
        let mut misses: Vec<(u32, u32)> = Vec::new(); // (expert, slot)
        for &i in &miss_idx[cpu_take..] {
            let e = expert_ids[i];
            // victim: least recently used slot not holding a current-batch expert.
            // With a calibrated profile, non-protected experts are evicted first;
            // protected (hot) experts are evicted only if every candidate is hot.
            let has_hot = !self.hot_rank.is_empty();
            let protect_n = self
                .protect_override
                .unwrap_or((self.slots_per_layer / 8).max(2));
            let mut victim_pref: Option<(usize, u64)> = None;
            let mut victim_any: Option<(usize, u64)> = None;
            for s in 0..per {
                let oe = self.layer_owner[li][s];
                if oe != u32::MAX && expert_ids.contains(&oe) {
                    continue;
                }
                let last = self.layer_last[li][s];
                let protected = has_hot
                    && oe != u32::MAX
                    && self.hot_rank[li][oe as usize] < protect_n;
                if !protected && victim_pref.map(|(_, bl)| last < bl).unwrap_or(true) {
                    victim_pref = Some((s, last));
                }
                if victim_any.map(|(_, bl)| last < bl).unwrap_or(true) {
                    victim_any = Some((s, last));
                }
            }
            let s = victim_pref
                .or(victim_any)
                .ok_or("no evictable expert slot in layer partition")?
                .0;
            self.layer_owner[li][s] = e;
            self.layer_last[li][s] = self.tick;
            self.tick += 1;
            self.stats.misses += 1;
            let slot = layer_base + s as u32;
            slots_used[i] = slot;
            misses.push((e, slot));
        }
        let mut copies = Vec::with_capacity(misses.len() * 3);
        if !misses.is_empty() {
            let lw = self.layers[li];
            let dst_buf = (layer / self.layers_per_buf) as usize;
            let within = (layer % self.layers_per_buf) as u64;
            let mut bytes = 0u64;
            // Group by arena (all gate copies, then up, then down) so each arena
            // buffer needs a single vkCmdCopyBuffer with multiple regions.
            for (loc, sub_off) in [
                (lw.gate, self.slot_gate_off as u64),
                (lw.up, self.slot_up_off as u64),
                (lw.down, self.slot_down_off as u64),
            ] {
                for &(e, slot) in &misses {
                    let local_in_layer = (slot - layer * self.slots_per_layer) as u64;
                    let slot_in_buf = within * self.slots_per_layer as u64 + local_in_layer;
                    let slot_base = slot_in_buf * self.slot_bytes as u64;
                    copies.push(StageCopy {
                        arena: loc.arena_idx,
                        dst_buf,
                        src_off: e as u64 * loc.expert_bytes,
                        dst_off: slot_base + sub_off,
                        size: loc.expert_bytes,
                    });
                    bytes += loc.expert_bytes;
                }
            }
            self.stats.bytes_uploaded += bytes;
        }
        Ok((slots_used, copies, cpu_mask))
    }

'''
t=t[:a]+new+t[b:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('resolve_and_stage_ex inserted')
