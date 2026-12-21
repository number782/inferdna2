p=r'crates\inferdna2-engine\src\lib.rs'
t=open(p,encoding='utf-8').read()
start=t.index('fn snap_dev_to_host(')
end=t.index('fn barrier(vk: &Vulkan, cmd: vk::CommandBuffer) {')
new='''/// Read a list of `(src_off, len)` regions from one device buffer into `out`,
/// packed in list order, batching as many regions per submit as fit in `snap`.
fn snap_read_regions(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    src: &Buffer,
    regions: &[(u64, u64)],
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let mut idx = 0usize;
    while idx < regions.len() {
        let start = idx;
        let mut copies: Vec<vk::BufferCopy> = Vec::new();
        let mut packed = 0u64;
        while idx < regions.len() {
            let (so, len) = regions[idx];
            if len == 0 {
                idx += 1;
                continue;
            }
            if packed + len > snap.size {
                break;
            }
            copies.push(vk::BufferCopy {
                src_offset: so,
                dst_offset: packed,
                size: len,
            });
            packed += len;
            idx += 1;
        }
        if copies.is_empty() {
            if idx == start {
                return Err(format!(
                    "snapshot region {} bytes exceeds staging buffer {} bytes",
                    regions.get(idx).map(|r| r.1).unwrap_or(0),
                    snap.size
                ));
            }
            continue;
        }
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        unsafe {
            vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            vk.device.cmd_copy_buffer(cmd, src.buffer, snap.buffer, &copies);
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
        let old = out.len();
        out.resize(old + packed as usize, 0);
        unsafe {
            let p = vk.map_raw(snap);
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr().add(old), packed as usize);
            vk.unmap(snap);
        }
    }
    Ok(())
}

/// Write a list of `(dst_off, len)` regions from `data[*data_off..]` back to one
/// device buffer; batches as many regions per submit as fit in `snap`.
fn snap_write_regions(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    dst: &Buffer,
    regions: &[(u64, u64)],
    data: &[u8],
    data_off: &mut usize,
) -> Result<(), String> {
    let mut idx = 0usize;
    while idx < regions.len() {
        let start = idx;
        let mut copies: Vec<vk::BufferCopy> = Vec::new();
        let mut packed = 0u64;
        while idx < regions.len() {
            let (doff, len) = regions[idx];
            if len == 0 {
                idx += 1;
                continue;
            }
            if packed + len > snap.size {
                break;
            }
            copies.push(vk::BufferCopy {
                src_offset: packed,
                dst_offset: doff,
                size: len,
            });
            packed += len;
            idx += 1;
        }
        if copies.is_empty() {
            if idx == start {
                return Err(format!(
                    "snapshot region {} bytes exceeds staging buffer {} bytes",
                    regions.get(idx).map(|r| r.1).unwrap_or(0),
                    snap.size
                ));
            }
            continue;
        }
        let seg = packed as usize;
        if *data_off + seg > data.len() {
            return Err("snapshot data truncated".into());
        }
        unsafe {
            let p = vk.map_raw(snap);
            std::ptr::copy_nonoverlapping(data.as_ptr().add(*data_off), p, seg);
            vk.unmap(snap);
        }
        *data_off += seg;
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe {
            vk.device.cmd_copy_buffer(cmd, snap.buffer, dst.buffer, &copies);
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
    }
    Ok(())
}

fn snap_fence_barrier(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence) {
    vk.reset_cmd(cmd);
    vk.begin_cmd(cmd);
    let mb = vk::MemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::SHADER_READ,
        ..Default::default()
    };
    unsafe {
        vk.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[mb], &[], &[],
        );
    }
    vk.end_cmd(cmd);
    vk.submit_wait(vk.compute.handle, cmd, fence);
}

/// Save hybrid engine state (f32 KV of full-attention layers, conv + delta
/// state) into a host byte vector tagged with the current position.
/// Layout: header, K used regions for all slots, V used regions for all slots,
/// conv state, delta state. Regions are packed into batches that fit the
/// staging buffer (4 submits at typical short contexts instead of one per
/// region).
#[allow(clippy::too_many_arguments)]
fn snapshot_state_impl(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    pos: u32,
    max_ctx: u32,
    n_slots: u32,
    kv_n: u32,
    kcache: &Buffer,
    vcache: &Buffer,
    conv_state: &Buffer,
    delta_state: &Buffer,
    conv_elems: u32,
    delta_elems: u32,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for x in [SNAP_MAGIC, pos, n_slots, kv_n, conv_elems, delta_elems] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    let kv_used = pos as u64 * kv_n as u64 * 4;
    let slot_bytes = max_ctx as u64 * kv_n as u64 * 4;
    let regions: Vec<(u64, u64)> = (0..n_slots as u64)
        .map(|s| (s * slot_bytes, kv_used))
        .collect();
    if kv_used > 0 {
        snap_read_regions(vk, cmd, fence, snap, kcache, &regions, &mut out)?;
        snap_read_regions(vk, cmd, fence, snap, vcache, &regions, &mut out)?;
    }
    snap_read_regions(vk, cmd, fence, snap, conv_state, &[(0, conv_elems as u64 * 4)], &mut out)?;
    snap_read_regions(vk, cmd, fence, snap, delta_state, &[(0, delta_elems as u64 * 4)], &mut out)?;
    Ok(out)
}

/// Restore a snapshot produced by `snapshot_state_impl`; returns its position.
#[allow(clippy::too_many_arguments)]
fn restore_state_impl(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    data: &[u8],
    max_ctx: u32,
    n_slots: u32,
    kv_n: u32,
    kcache: &Buffer,
    vcache: &Buffer,
    conv_state: &Buffer,
    delta_state: &Buffer,
    conv_elems: u32,
    delta_elems: u32,
) -> Result<u32, String> {
    if data.len() < 24 {
        return Err("snapshot too short".into());
    }
    let rd = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    if rd(0) != SNAP_MAGIC {
        return Err("snapshot magic mismatch".into());
    }
    let pos = rd(1);
    if rd(2) != n_slots || rd(3) != kv_n || rd(4) != conv_elems || rd(5) != delta_elems {
        return Err("snapshot layout mismatch with this engine".into());
    }
    if pos > max_ctx {
        return Err(format!("snapshot pos {pos} > max_ctx {max_ctx}"));
    }
    let kv_used = pos as u64 * kv_n as u64 * 4;
    let slot_bytes = max_ctx as u64 * kv_n as u64 * 4;
    let conv_bytes = conv_elems as u64 * 4;
    let delta_bytes = delta_elems as u64 * 4;
    let expected = 24 + n_slots as u64 * kv_used * 2 + conv_bytes + delta_bytes;
    if data.len() as u64 != expected {
        return Err(format!("snapshot size {} != expected {expected}", data.len()));
    }
    let mut off = 24usize;
    let regions: Vec<(u64, u64)> = (0..n_slots as u64)
        .map(|s| (s * slot_bytes, kv_used))
        .collect();
    if kv_used > 0 {
        snap_write_regions(vk, cmd, fence, snap, kcache, &regions, data, &mut off)?;
        snap_write_regions(vk, cmd, fence, snap, vcache, &regions, data, &mut off)?;
    }
    snap_write_regions(vk, cmd, fence, snap, conv_state, &[(0, conv_bytes)], data, &mut off)?;
    snap_write_regions(vk, cmd, fence, snap, delta_state, &[(0, delta_bytes)], data, &mut off)?;
    snap_fence_barrier(vk, cmd, fence);
    Ok(pos)
}

'''
t=t[:start]+new+t[end:]
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('batched snapshot helpers installed')
