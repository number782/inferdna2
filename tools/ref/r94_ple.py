p=r'crates/inferdna2-engine/src/qwen4_gpu.rs'
s=open(p,encoding='utf-8').read()
old='''        let key_b = upload_f32_device(&self.vk, key)?;
        let val_b = upload_f32_device(&self.vk, value)?;'''
new='''        // PLE key/value matrices are only read as GEMV weights: store them as
        // BF16 so the fast bf16 GEMV kernel runs at memory speed (half the
        // bytes of the f32 gemv_f32 path).
        let mut key_bytes = vec![0u8; key.len() * 2];
        for (i, v) in key.iter().enumerate() {
            key_bytes[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(*v).to_le_bytes());
        }
        let key_b = alloc_bytes(&self.vk, key_bytes.len() as u64)?;
        upload_bytes(&self.vk, &key_b, &key_bytes)?;
        drop(key_bytes);
        let mut val_bytes = vec![0u8; value.len() * 2];
        for (i, v) in value.iter().enumerate() {
            val_bytes[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(*v).to_le_bytes());
        }
        let val_b = alloc_bytes(&self.vk, val_bytes.len() as u64)?;
        upload_bytes(&self.vk, &val_b, &val_bytes)?;
        drop(val_bytes);'''
assert old in s; s=s.replace(old,new,1)
old='''        let set_key = mk_set(
            &self.vk,
            &self.kernels.gemv_f32,
            &[(&key_b, 0), (&emb_b, 0), (&key_out, 0)],
        );
        let set_val = mk_set(
            &self.vk,
            &self.kernels.gemv_f32,
            &[(&val_b, 0), (&emb_b, 0), (&val_out, 0)],
        );'''
new='''        let set_key = mk_set(
            &self.vk,
            &self.kernels.gemv_bf16,
            &[(&key_b, 0), (&emb_b, 0), (&key_out, 0)],
        );
        let set_val = mk_set(
            &self.vk,
            &self.kernels.gemv_bf16,
            &[(&val_b, 0), (&emb_b, 0), (&val_out, 0)],
        );'''
assert old in s; s=s.replace(old,new,1)
old='''        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            p.set_key,
            &push_u32s(&[0, p.emb_dim as u32, hc_dim as u32]),
            [hc_dim as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            p.set_val,
            &push_u32s(&[0, p.emb_dim as u32, p.hidden as u32]),
            [p.hidden as u32, 1, 1],
        );'''
new='''        {
            let gx = (hc_dim as u32).min(2048).max(1);
            self.kernels.gemv_bf16.dispatch(
                &self.vk,
                self.cmd,
                p.set_key,
                &push_u32s(&[0, p.emb_dim as u32, hc_dim as u32]),
                [gx, (hc_dim as u32).div_ceil(gx), 1],
            );
        }
        barrier(&self.vk, self.cmd);
        {
            let gx = (p.hidden as u32).min(2048).max(1);
            self.kernels.gemv_bf16.dispatch(
                &self.vk,
                self.cmd,
                p.set_val,
                &push_u32s(&[0, p.emb_dim as u32, p.hidden as u32]),
                [gx, (p.hidden as u32).div_ceil(gx), 1],
            );
        }'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('ple bf16 patched')
