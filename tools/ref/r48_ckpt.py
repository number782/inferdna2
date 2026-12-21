p=r'crates\inferdna2-engine\src\qwen35.rs'
t=open(p,encoding='utf-8').read()
start=t.index('    /// Verify a draft block in one batched target forward.')
end=t.index('    pub fn logits(&self) -> Vec<f32> {', start)
new='''    /// Lazily allocate per-token GDN state checkpoints used by verify rollback
    /// (16 slots, GDN layers only; ~840 MiB device memory for dense qwen35).
    /// If allocation fails, rollback falls back to backup + batched replay.
    fn ensure_ckpt(&mut self) {
        if self.ckpt.is_some() || self.gdn_layers.is_empty() {
            return;
        }
        let n_gdn = self.gdn_layers.len();
        let conv_slot = n_gdn as u32 * self.conv_state_stride;
        let delta_slot = n_gdn as u32 * self.delta_state_stride;
        let conv = match alloc_f32(self.vk, 16u64 * conv_slot as u64, false) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[qwen35] checkpoint buffers unavailable ({e}); verify rollback uses replay");
                return;
            }
        };
        let delta = match alloc_f32(self.vk, 16u64 * delta_slot as u64, false) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[qwen35] checkpoint buffers unavailable ({e}); verify rollback uses replay");
                return;
            }
        };
        let set_conv = mk_set(
            self.vk,
            &self.kernels.q35_conv_ck,
            &[
                (&self.weights, 0),
                (&self.batch.bqkv, 0),
                (&self.conv_state, 0),
                (&self.batch.bconv, 0),
                (&conv, 0),
            ],
        );
        let set_delta = mk_set(
            self.vk,
            &self.kernels.q35_delta_ck,
            &[
                (&self.weights, 0),
                (&self.batch.bconv, 0),
                (&self.batch.balpha, 0),
                (&self.batch.bbeta, 0),
                (&self.delta_state, 0),
                (&self.batch.bdelta, 0),
                (&delta, 0),
            ],
        );
        self.ckpt = Some(Ckpt {
            conv,
            delta,
            set_conv,
            set_delta,
        });
    }

    /// Verify a draft block in one batched target forward. Saves the GDN
    /// (conv + delta) state and, when available, records per-token GDN
    /// checkpoints inside the batched GDN shaders so `set_pos` can roll back
    /// without replaying accepted tokens. The caller must call `set_pos` after
    /// computing the accepted prefix.
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        if drafts.is_empty() {
            return Ok(Vec::new());
        }
        if drafts.len() > BATCH_MAX {
            return Err(format!(
                "verify_drafts: {} drafts exceeds batch limit {BATCH_MAX}",
                drafts.len()
            ));
        }
        self.ensure_ckpt();
        let base = self.pos;
        // Save GDN state (conv + delta) and MTP pending at the pre-verify position.
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        unsafe {
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                ..Default::default()
            };
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.conv_state.buffer,
                self.conv_bak.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.conv_state.size,
                }],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.delta_state.buffer,
                self.delta_bak.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.delta_state.size,
                }],
            );
            if let Some(mtp) = self.mtp.as_ref() {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    mtp.pending.buffer,
                    mtp.pending_save.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: mtp.pending.size,
                    }],
                );
            }
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        let use_ckpt = self.ckpt.is_some();
        let logits = self.forward_batch_impl(drafts, 2, use_ckpt)?;
        self.verify = Some(VerifyState {
            base,
            drafts: drafts.to_vec(),
        });
        Ok(logits)
    }

    /// Move the sequence position. After `verify_drafts`, a backward move
    /// restores the GDN state at `pos` without replaying when per-token
    /// checkpoints are available (restoring from slot `keep` and the MTP
    /// pending target hidden from the verified normalized rows); otherwise it
    /// restores the pre-verify backup and replays the accepted prefix.
    pub fn set_pos(&mut self, pos: u32) {
        if let Some(vs) = self.verify.take() {
            if pos < self.pos {
                let keep = pos.saturating_sub(vs.base) as usize;
                let cmd = self.cmd;
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                let used_ckpt = self.ckpt.is_some();
                unsafe {
                    let mb = vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::SHADER_WRITE,
                        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                        ..Default::default()
                    };
                    self.vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[mb], &[], &[],
                    );
                    if let Some(ck) = self.ckpt.as_ref() {
                        if keep == 0 {
                            self.vk.device.cmd_copy_buffer(
                                cmd,
                                self.conv_bak.buffer,
                                self.conv_state.buffer,
                                &[vk::BufferCopy {
                                    src_offset: 0,
                                    dst_offset: 0,
                                    size: self.conv_state.size,
                                }],
                            );
                            self.vk.device.cmd_copy_buffer(
                                cmd,
                                self.delta_bak.buffer,
                                self.delta_state.buffer,
                                &[vk::BufferCopy {
                                    src_offset: 0,
                                    dst_offset: 0,
                                    size: self.delta_state.size,
                                }],
                            );
                        } else {
                            let conv_slot = self.gdn_layers.len() as u32 * self.conv_state_stride;
                            let delta_slot = self.gdn_layers.len() as u32 * self.delta_state_stride;
                            for (gi, &l) in self.gdn_layers.iter().enumerate() {
                                let gi64 = gi as u64;
                                let l64 = l as u64;
                                let cs = self.conv_state_stride as u64;
                                let ds = self.delta_state_stride as u64;
                                self.vk.device.cmd_copy_buffer(
                                    cmd,
                                    ck.conv.buffer,
                                    self.conv_state.buffer,
                                    &[vk::BufferCopy {
                                        src_offset: (keep as u64 * conv_slot as u64 + gi64 * cs) * 4,
                                        dst_offset: l64 * cs * 4,
                                        size: cs * 4,
                                    }],
                                );
                                self.vk.device.cmd_copy_buffer(
                                    cmd,
                                    ck.delta.buffer,
                                    self.delta_state.buffer,
                                    &[vk::BufferCopy {
                                        src_offset: (keep as u64 * delta_slot as u64 + gi64 * ds) * 4,
                                        dst_offset: l64 * ds * 4,
                                        size: ds * 4,
                                    }],
                                );
                            }
                        }
                    } else {
                        // Fallback without checkpoints: restore pre-verify state.
                        self.vk.device.cmd_copy_buffer(
                            cmd,
                            self.conv_bak.buffer,
                            self.conv_state.buffer,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: 0,
                                size: self.conv_state.size,
                            }],
                        );
                        self.vk.device.cmd_copy_buffer(
                            cmd,
                            self.delta_bak.buffer,
                            self.delta_state.buffer,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: 0,
                                size: self.delta_state.size,
                            }],
                        );
                    }
                    if self.mtp_active {
                        if let Some(mtp) = self.mtp.as_ref() {
                            if keep == 0 || !used_ckpt {
                                self.vk.device.cmd_copy_buffer(
                                    cmd,
                                    mtp.pending_save.buffer,
                                    mtp.pending.buffer,
                                    &[vk::BufferCopy {
                                        src_offset: 0,
                                        dst_offset: 0,
                                        size: mtp.pending.size,
                                    }],
                                );
                            } else {
                                // Verified normalized target hidden row keep-1
                                // is the pending h for position base+keep-1.
                                let hbytes = self.p.hidden as u64 * 4;
                                self.vk.device.cmd_copy_buffer(
                                    cmd,
                                    self.batch.bxn.buffer,
                                    mtp.pending.buffer,
                                    &[vk::BufferCopy {
                                        src_offset: (keep - 1) as u64 * hbytes,
                                        dst_offset: 0,
                                        size: hbytes,
                                    }],
                                );
                            }
                        }
                    }
                    let mb = vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                        dst_access_mask: vk::AccessFlags::SHADER_READ,
                        ..Default::default()
                    };
                    self.vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[mb], &[], &[],
                    );
                }
                self.vk.end_cmd(cmd);
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                if !used_ckpt {
                    self.pos = vs.base;
                    if keep > 0 {
                        let n = keep.min(vs.drafts.len());
                        if let Err(e) = self.forward_batch_impl(&vs.drafts[..n], 0, false) {
                            eprintln!("[qwen35] verify rollback replay failed: {e}");
                        }
                    }
                }
            }
            self.pos = pos;
            return;
        }
        self.pos = pos;
    }
'''
t=t[:start]+new+t[end:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('verify/set_pos replaced')
