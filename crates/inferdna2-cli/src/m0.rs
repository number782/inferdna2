//! M0 hardware spike: measure the numbers the architecture depends on.
//!
//! Blocks:
//!   1. subgroup probe (wave32 forcing)
//!   2. 32 KiB workgroup LDS test
//!   3. ALU throughput (fp32 FMA, fp16x2 FMA, int8 dot4)
//!   4. PCIe upload: pinned staging ring -> device (vkCmdCopyBuffer, transfer queue)
//!   5. External-memory-host direct DMA (if VK_EXT_external_memory_host works)
//!   6. Device-local copy bandwidth (reference)
//!   7. Compute/transfer overlap (separate queues vs same queue)
//!   8. Per-layer readback/sync latency (fence, timeline semaphore, device-coherent poll)

#![allow(unsafe_op_in_unsafe_fn)]

use ash::vk;
use inferdna2_vulkan::{shaders, Buffer, Kernel, Vulkan};
use std::ffi::c_void;
use std::ptr;
use std::time::{Duration, Instant};

const THREADS_PER_GROUP: u32 = 64;
const GROUPS: u32 = 256;

pub fn run(vk: &Vulkan) {
    println!("\n================ M0 hardware spike ================");
    let compute_pool = vk.create_command_pool(vk.compute.family);
    let transfer_pool = vk.create_command_pool(vk.transfer.family);
    let compute_cmd = vk.allocate_command_buffers(compute_pool, 1)[0];
    let transfer_cmd = vk.allocate_command_buffers(transfer_pool, 1)[0];
    let compute_fence = vk.create_fence();
    let transfer_fence = vk.create_fence();

    let k_write = vk.create_kernel(shaders::WRITE_VALUE, None, 1, 16).expect("write_value kernel");
    let k_probe_def = vk.create_kernel(shaders::PROBE, None, 1, 16).expect("probe kernel");
    let k_probe32 = vk.create_kernel(shaders::PROBE, Some(32), 1, 16).expect("probe32 kernel");
    let k_busy = vk.create_kernel(shaders::BUSY_FMA, None, 1, 16).expect("busy_fma kernel");
    let k_half2 = vk.create_kernel(shaders::ALU_HALF2, None, 1, 16).expect("alu_half2 kernel");
    let k_dp4 = vk.create_kernel(shaders::ALU_DP4, None, 1, 16).expect("alu_dp4 kernel");
    let k_lds = vk.create_kernel(shaders::LDS_TEST, None, 1, 16).expect("lds_test kernel");

    bench_subgroup(vk, compute_cmd, compute_fence, &k_probe_def, &k_probe32);
    bench_lds(vk, compute_cmd, compute_fence, &k_lds);
    bench_compute(vk, compute_cmd, compute_fence, &k_busy, &k_half2, &k_dp4);
    bench_upload(
        vk,
        transfer_pool,
        transfer_cmd,
        transfer_fence,
        0,
    );
    bench_external_memory(vk, transfer_pool, transfer_cmd, transfer_fence);
    bench_pcie_extra(vk, transfer_pool, transfer_cmd, transfer_fence);
    bench_device_copy(vk, transfer_pool, transfer_cmd, transfer_fence);
    bench_overlap(
        vk,
        compute_pool,
        transfer_pool,
        compute_cmd,
        transfer_cmd,
        compute_fence,
        transfer_fence,
        &k_busy,
    );
    bench_sync(vk, compute_cmd, compute_fence, &k_write);
    println!("\n================ M0 spike complete ================");
}

// ------------------------------------------------------------------ helpers

unsafe fn barrier(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_stage: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
) {
    let mb = vk::MemoryBarrier {
        src_access_mask: src_access,
        dst_access_mask: dst_access,
        ..Default::default()
    };
    vk.device.cmd_pipeline_barrier(
        cmd,
        src_stage,
        dst_stage,
        vk::DependencyFlags::empty(),
        &[mb],
        &[],
        &[],
    );
}

unsafe fn submit_only(vk: &Vulkan, queue: vk::Queue, cmd: vk::CommandBuffer, fence: vk::Fence) {
    let cmds = [cmd];
    let si = vk::SubmitInfo {
        command_buffer_count: 1,
        p_command_buffers: cmds.as_ptr(),
        ..Default::default()
    };
    vk.device
        .queue_submit(queue, &[si], fence)
        .expect("vkQueueSubmit failed");
}

unsafe fn map_host_u8<'a>(vk: &'a Vulkan, b: &'a Buffer) -> &'a mut [u8] {
    let p = vk.map_raw(b);
    std::slice::from_raw_parts_mut(p, b.size as usize)
}

unsafe fn read_u32s(vk: &Vulkan, b: &Buffer, count: usize) -> Vec<u32> {
    let ptr = vk.map_raw(b) as *const u32;
    let out = std::slice::from_raw_parts(ptr, count).to_vec();
    vk.unmap(b);
    out
}

fn host_visible() -> vk::MemoryPropertyFlags {
    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
}

fn fmt_secs(d: Duration) -> String {
    format!("{:>9.3}", d.as_secs_f64() * 1e3)
}

// -------------------------------------------------------------- 1. subgroup

fn bench_subgroup(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    k_def: &Kernel,
    k32: &Kernel,
) {
    println!("\n== 1. Subgroup probe ==");
    let cases: [(&str, &Kernel, u32); 2] = [
        ("default", k_def, vk.subgroup_size),
        ("required 32", k32, 32),
    ];
    for (label, kernel, expected) in cases {
        let groups = 1u32;
        let out_size = (groups * THREADS_PER_GROUP * 4 * 4) as u64;
        let out = vk
            .create_buffer(out_size, vk::BufferUsageFlags::STORAGE_BUFFER, host_visible())
            .expect("probe out buffer");
        let set = vk.allocate_set(kernel, &[(out.buffer, 0, out.size)]);
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        kernel.dispatch(vk, cmd, set, &[], [groups, 1, 1]);
        unsafe {
            barrier(
                vk,
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ,
            );
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
        let data = unsafe { read_u32s(vk, &out, (groups * THREADS_PER_GROUP * 4) as usize) };
        let vals: Vec<u32> = data.chunks_exact(4).map(|c| c[0]).collect();
        let all_sg_ok = vals.iter().all(|&s| s == expected);
        let widths: std::collections::BTreeSet<u32> = vals.iter().copied().collect();
        // subgroupAdd(lid) sums the local invocation index over each subgroup's lanes:
        // for subgroup k with `expected` lanes, sum = expected*k*expected + expected*(expected-1)/2.
        let expected_sum = |sg: u32| -> u32 {
            let base = sg * expected;
            (0..expected).map(|j| base + j).sum()
        };
        let sum_ok = data.chunks_exact(4).enumerate().all(|(i, c)| {
            let gid = i as u32;
            c[2] == expected_sum(gid / expected) && c[1] == gid % expected
        });
        println!(
            "  {label:<12}: gl_SubgroupSize={:?} expected={expected} subgroupAdd_ok={} -> {}",
            widths,
            sum_ok,
            if all_sg_ok && sum_ok { "OK" } else { "MISMATCH" }
        );
        vk.destroy_buffer(out);
    }
    println!(
        "  (driver maxComputeSharedMemorySize={} bytes)",
        vk.props.limits.max_compute_shared_memory_size
    );
}

// ------------------------------------------------------------------- 2. LDS

fn bench_lds(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence, kernel: &Kernel) {
    println!("\n== 2. 32 KiB workgroup shared memory ==");
    let out = vk
        .create_buffer(
            (GROUPS * THREADS_PER_GROUP) as u64 * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            host_visible(),
        )
        .expect("lds out");
    let set = vk.allocate_set(kernel, &[(out.buffer, 0, out.size)]);
    vk.reset_cmd(cmd);
    vk.begin_cmd(cmd);
    kernel.dispatch(vk, cmd, set, &[1, 0, 0, 0], [GROUPS, 1, 1]);
    unsafe {
        barrier(
            vk,
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_READ,
        );
    }
    vk.end_cmd(cmd);
    vk.submit_wait(vk.compute.handle, cmd, fence);
    println!("  pipeline created and ran with shared uint buf[8192] (32768 B): OK");
    vk.destroy_buffer(out);
}

// ------------------------------------------------------------ 3. ALU throughput

fn bench_compute(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    k_busy: &Kernel,
    k_half2: &Kernel,
    k_dp4: &Kernel,
) {
    println!("\n== 3. ALU throughput ({} groups x {} lanes = {} threads) ==", GROUPS, THREADS_PER_GROUP, GROUPS * THREADS_PER_GROUP);
    let threads = (GROUPS * THREADS_PER_GROUP) as u64;
    let out = vk
        .create_buffer(threads * 4, vk::BufferUsageFlags::STORAGE_BUFFER, host_visible())
        .expect("alu out");

    // (label, kernel, iters, ops/iter/thread, unit)
    let cases: [(&str, &Kernel, u32, f64, &str); 3] = [
        ("fp32 FMA      ", k_busy, 200_000, 8.0, "GFLOPS"),
        ("fp16x2 FMA    ", k_half2, 500_000, 32.0, "GFLOPS"),
        ("int8 dot4     ", k_dp4, 500_000, 32.0, "GOPS"),
    ];
    for (label, kernel, iters, ops_per_iter, unit) in cases {
        let set = vk.allocate_set(kernel, &[(out.buffer, 0, out.size)]);
        let push = if label.starts_with("fp32") {
            inferdna2_vulkan::push_u32s(&[iters, 1])
        } else {
            inferdna2_vulkan::push_u32s(&[iters])
        };
        let mut best = Duration::from_secs(999);
        for rep in 0..3 {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            kernel.dispatch(vk, cmd, set, &push, [GROUPS, 1, 1]);
            vk.end_cmd(cmd);
            let t0 = Instant::now();
            vk.submit_wait(vk.compute.handle, cmd, fence);
            let dt = t0.elapsed();
            if rep > 0 && dt < best {
                best = dt;
            }
        }
        let total_ops = ops_per_iter * iters as f64 * threads as f64;
        let rate = total_ops / best.as_secs_f64() / 1e9;
        println!(
            "  {label}: iters={iters:>9}  time={} ms  rate={:>7.2} {unit}",
            fmt_secs(best),
            rate
        );
    }
    vk.destroy_buffer(out);
}

// ---------------------------------------------------------------- 4. upload

fn bench_upload(
    vk: &Vulkan,
    pool: vk::CommandPool,
    _cmd: vk::CommandBuffer,
    fence: vk::Fence,
    _tag: u32,
) {
    println!("\n== 4. PCIe upload: pinned host-visible staging -> device-local (transfer queue) ==");
    let chunks: [(&str, u64); 5] = [
        ("1 MiB", 1 << 20),
        ("2.86 MB (expert)", 2_998_272),
        ("4 MiB", 4 << 20),
        ("8 MiB", 8 << 20),
        ("16 MiB", 16 << 20),
    ];
    for (label, chunk) in chunks {
        let ring = 4u64;
        let staging = vk
            .create_buffer(
                chunk * ring,
                vk::BufferUsageFlags::TRANSFER_SRC,
                host_visible(),
            )
            .expect("staging");
        let device = vk
            .create_buffer(
                chunk * ring,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .expect("device dst");
        unsafe {
            let s = map_host_u8(vk, &staging);
            for (i, b) in s.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(37).wrapping_add(11);
            }
            vk.unmap(&staging);
        }
        let n = ((256u64 << 20) / chunk) as usize;
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let mut best = Duration::from_secs(999);
        for rep in 0..3 {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe {
                barrier(
                    vk,
                    cmd,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::HOST_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                );
            }
            let regions: Vec<vk::BufferCopy> = (0..n)
                .map(|i| {
                    let slot = (i as u64) % ring;
                    vk::BufferCopy {
                        src_offset: slot * chunk,
                        dst_offset: slot * chunk,
                        size: chunk,
                    }
                })
                .collect();
            unsafe {
                vk.device.cmd_copy_buffer(cmd, staging.buffer, device.buffer, &regions);
            }
            vk.end_cmd(cmd);
            let t0 = Instant::now();
            vk.submit_wait(vk.transfer.handle, cmd, fence);
            let dt = t0.elapsed();
            if rep > 0 && dt < best {
                best = dt;
            }
        }
        let bytes = (n as u64) * chunk;
        let gbs = bytes as f64 / best.as_secs_f64() / 1e9;
        println!(
            "  {label:<18}: {n:>4} copies, {bytes:>11} B, time={} ms -> {:>6.2} GB/s",
            fmt_secs(best),
            gbs
        );
        vk.destroy_buffer(staging);
        vk.destroy_buffer(device);
    }
}

// ------------------------------------------- 5. external-memory-host direct DMA

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(lp_address: *mut c_void, dw_size: usize, fl_allocation_type: u32, fl_protect: u32) -> *mut c_void;
        fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        fn VirtualLock(lp_address: *mut c_void, dw_size: usize) -> i32;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 0x04;
    const MEM_RELEASE: u32 = 0x8000;
    pub fn alloc(size: usize) -> *mut u8 {
        unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8 }
    }
    pub fn lock(p: *mut u8, size: usize) -> bool {
        unsafe { VirtualLock(p as *mut c_void, size) != 0 }
    }
    pub fn free(p: *mut u8) {
        unsafe {
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

fn bench_external_memory(
    vk: &Vulkan,
    pool: vk::CommandPool,
    _cmd: vk::CommandBuffer,
    fence: vk::Fence,
) {
    println!("\n== 5. External-memory-host direct DMA ==");
    if !vk.features.external_memory_host || vk.ext_emh.is_none() {
        println!("  VK_EXT_external_memory_host not available; skipped");
        return;
    }
    let align = vk.min_import_alignment.max(64 * 1024);
    if align > 64 * 1024 {
        println!("  min_imported_host_pointer_alignment={align} > 64 KiB; skipped");
        return;
    }
    if align != 0 && (align & (align - 1)) != 0 {
        println!("  non-power-of-two alignment {align}; skipped");
        return;
    }
    for (label, chunk) in [("2.86 MB (expert)", 2_998_272u64), ("8 MiB", 8u64 << 20)] {
        let ring = 4u64;
        let total = chunk * ring;
        let alloc_size = ((total + align - 1) / align) * align;
        #[cfg(windows)]
        let host_ptr = win::alloc(alloc_size as usize);
        #[cfg(not(windows))]
        let host_ptr: *mut u8 = ptr::null_mut();
        if host_ptr.is_null() {
            println!("  VirtualAlloc failed; skipped");
            return;
        }
        #[cfg(windows)]
        let locked = win::lock(host_ptr, alloc_size as usize);
        #[cfg(not(windows))]
        let locked = false;
        unsafe {
            let s = std::slice::from_raw_parts_mut(host_ptr, alloc_size as usize);
            for (i, b) in s.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(41).wrapping_add(7);
            }
        }
        match vk.import_host_buffer(
            host_ptr as *mut c_void,
            alloc_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
        ) {
            Ok(host_buf) => {
                let dev = vk
                    .create_buffer(
                        alloc_size,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )
                    .expect("dev dst");
                let n = ((256u64 << 20) / chunk) as usize;
                let cmd = vk.allocate_command_buffers(pool, 1)[0];
                let mut best = Duration::from_secs(999);
                for rep in 0..3 {
                    vk.reset_cmd(cmd);
                    vk.begin_cmd(cmd);
                    unsafe {
                        barrier(
                            vk,
                            cmd,
                            vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::HOST_WRITE,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_READ,
                        );
                    }
                    let regions: Vec<vk::BufferCopy> = (0..n)
                        .map(|i| {
                            let slot = (i as u64) % ring;
                            vk::BufferCopy {
                                src_offset: slot * chunk,
                                dst_offset: slot * chunk,
                                size: chunk,
                            }
                        })
                        .collect();
                    unsafe {
                        vk.device.cmd_copy_buffer(cmd, host_buf.buffer, dev.buffer, &regions);
                    }
                    vk.end_cmd(cmd);
                    let t0 = Instant::now();
                    vk.submit_wait(vk.transfer.handle, cmd, fence);
                    let dt = t0.elapsed();
                    if rep > 0 && dt < best {
                        best = dt;
                    }
                }
                let bytes = (n as u64) * chunk;
                let gbs = bytes as f64 / best.as_secs_f64() / 1e9;
                println!(
                    "  {label:<18}: imported host buffer, locked={locked}, {n:>4} copies, time={} ms -> {:>6.2} GB/s",
                    fmt_secs(best),
                    gbs
                );
                vk.destroy_buffer(dev);
                vk.destroy_buffer(host_buf);
            }
            Err(e) => println!("  {label}: import failed: {e}"),
        }
        #[cfg(windows)]
        win::free(host_ptr);
    }
    println!("  (min_imported_host_pointer_alignment={})", vk.min_import_alignment);
}

// ------------------------------------ 4b. single large copy / device->host download

fn bench_pcie_extra(
    vk: &Vulkan,
    pool: vk::CommandPool,
    _cmd: vk::CommandBuffer,
    fence: vk::Fence,
) {
    println!("\n== 4b. PCIe: single large copy / device->host download ==");
    let size = 256u64 << 20;
    let staging = vk
        .create_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            host_visible(),
        )
        .expect("staging big");
    let device = vk
        .create_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .expect("device big");
    let cmd = vk.allocate_command_buffers(pool, 1)[0];
    for (label, upload) in [("single 256 MiB upload  ", true), ("single 256 MiB download", false)] {
        let (src, dst) = if upload {
            (staging.buffer, device.buffer)
        } else {
            (device.buffer, staging.buffer)
        };
        let mut best = Duration::from_secs(999);
        for rep in 0..3 {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe {
                if upload {
                    barrier(
                        vk,
                        cmd,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::HOST_WRITE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
                vk.device.cmd_copy_buffer(
                    cmd,
                    src,
                    dst,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size,
                    }],
                );
                if !upload {
                    barrier(
                        vk,
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::HOST_READ,
                    );
                }
            }
            vk.end_cmd(cmd);
            let t0 = Instant::now();
            vk.submit_wait(vk.transfer.handle, cmd, fence);
            let dt = t0.elapsed();
            if rep > 0 && dt < best {
                best = dt;
            }
        }
        let gbs = size as f64 / best.as_secs_f64() / 1e9;
        println!("  {label}: time={} ms -> {:>6.2} GB/s", fmt_secs(best), gbs);
    }
    vk.destroy_buffer(staging);
    vk.destroy_buffer(device);
}

// ---------------------------------------------------------- 6. device-local copy

fn bench_device_copy(
    vk: &Vulkan,
    pool: vk::CommandPool,
    _cmd: vk::CommandBuffer,
    fence: vk::Fence,
) {
    println!("\n== 6. Device-local copy bandwidth (reference, transfer queue) ==");
    let size = 128u64 << 20;
    let a = vk
        .create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .expect("dev a");
    let b = vk
        .create_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .expect("dev b");
    let cmd = vk.allocate_command_buffers(pool, 1)[0];
    let mut best = Duration::from_secs(999);
    for rep in 0..4 {
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size,
        };
        unsafe {
            vk.device.cmd_copy_buffer(cmd, a.buffer, b.buffer, &[region]);
        }
        vk.end_cmd(cmd);
        let t0 = Instant::now();
        vk.submit_wait(vk.transfer.handle, cmd, fence);
        let dt = t0.elapsed();
        if rep > 0 && dt < best {
            best = dt;
        }
    }
    let gbs = (2.0 * size as f64) / best.as_secs_f64() / 1e9; // read + write bytes
    println!(
        "  {} MiB copy: time={} ms -> {:>6.2} GB/s (read+write)",
        size >> 20,
        fmt_secs(best),
        gbs
    );
    vk.destroy_buffer(a);
    vk.destroy_buffer(b);
}

// ---------------------------------------------------------------- 7. overlap

fn bench_overlap(
    vk: &Vulkan,
    _compute_pool: vk::CommandPool,
    _transfer_pool: vk::CommandPool,
    compute_cmd: vk::CommandBuffer,
    transfer_cmd: vk::CommandBuffer,
    compute_fence: vk::Fence,
    transfer_fence: vk::Fence,
    k_busy: &Kernel,
) {
    println!("\n== 7. Compute/transfer overlap ==");
    let threads = (GROUPS * THREADS_PER_GROUP) as u64;
    let out = vk
        .create_buffer(threads * 4, vk::BufferUsageFlags::STORAGE_BUFFER, host_visible())
        .expect("overlap out");
    let set = vk.allocate_set(k_busy, &[(out.buffer, 0, out.size)]);

    // Calibrate busy loop to roughly 10 ms.
    let probe_iters = 200_000u32;
    let push_probe = inferdna2_vulkan::push_u32s(&[probe_iters, 1]);
    vk.reset_cmd(compute_cmd);
    vk.begin_cmd(compute_cmd);
    k_busy.dispatch(vk, compute_cmd, set, &push_probe, [GROUPS, 1, 1]);
    vk.end_cmd(compute_cmd);
    let t0 = Instant::now();
    vk.submit_wait(vk.compute.handle, compute_cmd, compute_fence);
    let probe_dt = t0.elapsed();
    let target = 10.0e-3;
    let scale = (target / probe_dt.as_secs_f64().max(1e-6)).clamp(0.05, 20.0);
    let iters = ((probe_iters as f64 * scale) as u32).max(1_000);
    println!(
        "  busy calibration: {probe_iters} iters -> {:.3} ms; using {iters} iters for ~10 ms",
        probe_dt.as_secs_f64() * 1e3
    );
    let push_busy = inferdna2_vulkan::push_u32s(&[iters, 1]);

    // Copy setup: 64 MiB staging -> device.
    let copy_size = 64u64 << 20;
    let staging = vk
        .create_buffer(copy_size, vk::BufferUsageFlags::TRANSFER_SRC, host_visible())
        .expect("overlap staging");
    let device = vk
        .create_buffer(copy_size, vk::BufferUsageFlags::TRANSFER_DST, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .expect("overlap device");
    unsafe {
        let s = map_host_u8(vk, &staging);
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(13).wrapping_add(5);
        }
        vk.unmap(&staging);
    }
    let region = vk::BufferCopy {
        src_offset: 0,
        dst_offset: 0,
        size: copy_size,
    };

    let record_busy = |cmd: vk::CommandBuffer| {
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        k_busy.dispatch(vk, cmd, set, &push_busy, [GROUPS, 1, 1]);
        vk.end_cmd(cmd);
    };
    let record_copy = |cmd: vk::CommandBuffer| {
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe {
            barrier(
                vk,
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            vk.device.cmd_copy_buffer(cmd, staging.buffer, device.buffer, &[region]);
        }
        vk.end_cmd(cmd);
    };

    // A. busy alone (compute queue)
    let mut busy_best = Duration::from_secs(999);
    for _ in 0..3 {
        record_busy(compute_cmd);
        let t0 = Instant::now();
        vk.submit_wait(vk.compute.handle, compute_cmd, compute_fence);
        let dt = t0.elapsed();
        busy_best = busy_best.min(dt);
    }
    // B. copy alone (transfer queue)
    let mut copy_best = Duration::from_secs(999);
    for _ in 0..3 {
        record_copy(transfer_cmd);
        let t0 = Instant::now();
        vk.submit_wait(vk.transfer.handle, transfer_cmd, transfer_fence);
        let dt = t0.elapsed();
        copy_best = copy_best.min(dt);
    }
    // C. concurrent: compute queue + transfer queue
    let mut conc_best = Duration::from_secs(999);
    for _ in 0..3 {
        record_busy(compute_cmd);
        record_copy(transfer_cmd);
        let t0 = Instant::now();
        unsafe {
            submit_only(vk, vk.compute.handle, compute_cmd, compute_fence);
            submit_only(vk, vk.transfer.handle, transfer_cmd, transfer_fence);
            vk.device
                .wait_for_fences(&[compute_fence, transfer_fence], true, u64::MAX)
                .expect("wait overlap");
            vk.device
                .reset_fences(&[compute_fence, transfer_fence])
                .expect("reset overlap fences");
        }
        let dt = t0.elapsed();
        conc_best = conc_best.min(dt);
    }
    // D. sequential on one (compute) queue: busy then copy in the same command buffer.
    let mut seq_best = Duration::from_secs(999);
    for _ in 0..3 {
        vk.reset_cmd(compute_cmd);
        vk.begin_cmd(compute_cmd);
        k_busy.dispatch(vk, compute_cmd, set, &push_busy, [GROUPS, 1, 1]);
        unsafe {
            barrier(
                vk,
                compute_cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            barrier(
                vk,
                compute_cmd,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            vk.device.cmd_copy_buffer(compute_cmd, staging.buffer, device.buffer, &[region]);
        }
        vk.end_cmd(compute_cmd);
        let t0 = Instant::now();
        vk.submit_wait(vk.compute.handle, compute_cmd, compute_fence);
        let dt = t0.elapsed();
        seq_best = seq_best.min(dt);
    }

    println!("  busy alone (compute queue)      : {}", fmt_secs(busy_best) + " ms");
    println!("  copy alone (64 MiB, transfer q) : {}", fmt_secs(copy_best) + " ms");
    println!("  sequential (same queue)         : {}", fmt_secs(seq_best) + " ms");
    println!("  concurrent (both queues)        : {}", fmt_secs(conc_best) + " ms");
    let saved = seq_best.as_secs_f64() - conc_best.as_secs_f64();
    println!(
        "  overlap: {:.3} ms saved vs sequential ({:.1}% of the shorter task hidden)",
        saved * 1e3,
        100.0 * saved / busy_best.as_secs_f64().min(copy_best.as_secs_f64()).max(1e-9)
    );

    vk.destroy_buffer(out);
    vk.destroy_buffer(staging);
    vk.destroy_buffer(device);
}

// -------------------------------------------------------------- 8. sync latency

fn bench_sync(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence, k_write: &Kernel) {
    println!("\n== 8. Per-layer readback / host sync latency ==");
    let n = 200usize;
    let warm = 10usize;

    // Value written each iteration is unique and monotonically increasing.

    // 8a. fence wait
    {
        let buf = vk
            .create_buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, host_visible())
            .expect("flag buf");
        let set = vk.allocate_set(k_write, &[(buf.buffer, 0, buf.size)]);
        let mut total = 0.0f64;
        let mut ok = true;
        let mut fill = |value: u32, vk: &Vulkan, cmd: vk::CommandBuffer| {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            k_write.dispatch(vk, cmd, set, &inferdna2_vulkan::push_u32s(&[value]), [1, 1, 1]);
            unsafe {
                barrier(
                    vk,
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::HOST_READ,
                );
            }
            vk.end_cmd(cmd);
        };
        // warmup
        for i in 0..warm {
            fill(i as u32 + 1, vk, cmd);
            unsafe { submit_only(vk, vk.compute.handle, cmd, fence) };
            vk.device.device_wait_for_fences_helper(&[fence]);
        }
        for i in 0..n {
            let value = (i + 1 + warm) as u32;
            fill(value, vk, cmd);
            let t0 = Instant::now();
            unsafe { submit_only(vk, vk.compute.handle, cmd, fence) };
            vk.device.device_wait_for_fences_helper(&[fence]);
            let dt = t0.elapsed();
            total += dt.as_secs_f64();
            let got = unsafe { ptr::read_volatile(vk.map_raw(&buf) as *const u32) };
            unsafe { vk.unmap(&buf) };
            if got != value {
                ok = false;
            }
        }
        report_sync("fence wait", total / n as f64, ok);
        vk.destroy_buffer(buf);
    }

    // 8b. timeline semaphore wait
    {
        let sem = vk.create_timeline_semaphore();
        let buf = vk
            .create_buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, host_visible())
            .expect("flag buf");
        let set = vk.allocate_set(k_write, &[(buf.buffer, 0, buf.size)]);
        let fill = |value: u32, vk: &Vulkan, cmd: vk::CommandBuffer| {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            k_write.dispatch(vk, cmd, set, &inferdna2_vulkan::push_u32s(&[value]), [1, 1, 1]);
            unsafe {
                barrier(
                    vk,
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::HOST_READ,
                );
            }
            vk.end_cmd(cmd);
        };
        let mut value = 0u64;
        let mut total = 0.0f64;
        let mut ok = true;
        for _ in 0..warm {
            value += 1;
            fill(value as u32, vk, cmd);
            vk.submit_signal_timeline(vk.compute.handle, cmd, sem, value);
            if !vk.wait_timeline(sem, value, 1_000_000_000) {
                ok = false;
            }
        }
        for _ in 0..n {
            value += 1;
            fill(value as u32, vk, cmd);
            let t0 = Instant::now();
            vk.submit_signal_timeline(vk.compute.handle, cmd, sem, value);
            let w = vk.wait_timeline(sem, value, 1_000_000_000);
            let dt = t0.elapsed();
            total += dt.as_secs_f64();
            let got = unsafe { ptr::read_volatile(vk.map_raw(&buf) as *const u32) };
            unsafe { vk.unmap(&buf) };
            if !w || got != value as u32 {
                ok = false;
            }
        }
        report_sync("timeline semaphore wait", total / n as f64, ok);
        vk.destroy_buffer(buf);
    }

    // 8c. device-coherent memory polling (if available)
    {
        let coherent_flags =
            host_visible() | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD;
        match vk.create_buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, coherent_flags) {
            Ok(buf) => {
                let set = vk.allocate_set(k_write, &[(buf.buffer, 0, buf.size)]);
                let fill = |value: u32, vk: &Vulkan, cmd: vk::CommandBuffer| {
                    vk.reset_cmd(cmd);
                    vk.begin_cmd(cmd);
                    k_write.dispatch(vk, cmd, set, &inferdna2_vulkan::push_u32s(&[value]), [1, 1, 1]);
                    unsafe {
                        barrier(
                            vk,
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::PipelineStageFlags::HOST,
                            vk::AccessFlags::HOST_READ,
                        );
                    }
                    vk.end_cmd(cmd);
                };
                let ptr = unsafe { vk.map_raw(&buf) as *const u32 };
                let mut total = 0.0f64;
                let mut ok = true;
                let mut next = 1u32;
                for _ in 0..warm {
                    fill(next, vk, cmd);
                    unsafe { submit_only(vk, vk.compute.handle, cmd, fence) };
                    vk.device.device_wait_for_fences_helper(&[fence]);
                    next += 1;
                }
                for _ in 0..n {
                    let value = next;
                    next += 1;
                    fill(value, vk, cmd);
                    let t0 = Instant::now();
                    unsafe { submit_only(vk, vk.compute.handle, cmd, fence) };
                    let deadline = t0 + Duration::from_secs(1);
                    let mut got = 0u32;
                    loop {
                        got = unsafe { ptr::read_volatile(ptr) };
                        if got == value || Instant::now() > deadline {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    let dt = t0.elapsed();
                    total += dt.as_secs_f64();
                    unsafe { vk.device.device_wait_for_fences_helper(&[fence]) };
                    if got != value {
                        ok = false;
                    }
                }
                report_sync("device-coherent poll", total / n as f64, ok);
                unsafe { vk.unmap(&buf) };
                vk.destroy_buffer(buf);
            }
            Err(e) => {
                println!("  device-coherent poll: unavailable ({e})");
            }
        }
    }
    println!("  (48 layers at mean latency = per-token sync overhead estimate above)");
}

fn report_sync(label: &str, mean_secs: f64, ok: bool) {
    let us = mean_secs * 1e6;
    let per_token_ms = mean_secs * 48.0 * 1e3;
    println!(
        "  {label:<24}: {:>7.2} us/round-trip  (48 layers -> {:>5.2} ms/token)  checks={}",
        us,
        per_token_ms,
        if ok { "OK" } else { "FAILED" }
    );
}

// Extra helpers used by bench_sync; implemented as free functions on a wrapper type
// to keep the benchmark code readable without changing inferdna2-vulkan's public API.
trait FenceExt {
    fn device_wait_for_fences_helper(&self, fences: &[vk::Fence]);
}

impl FenceExt for ash::Device {
    fn device_wait_for_fences_helper(&self, fences: &[vk::Fence]) {
        unsafe {
            self.wait_for_fences(fences, true, u64::MAX).expect("vkWaitForFences");
            self.reset_fences(fences).expect("vkResetFences");
        }
    }
}
