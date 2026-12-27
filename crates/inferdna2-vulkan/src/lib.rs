//! Minimal Vulkan compute foundation for `inferdna2`.
//!
//! Scope for M0: single device, one compute queue, one transfer queue, buffer
//! allocation/mapping, timeline semaphores, compute pipeline creation with forced
//! wave32, and a handful of helpers the benchmark binary needs.
//!
//! Not yet here (later milestones): descriptor buffers, pipeline cache, BDA shader
//! conventions, allocator/suballocation, async submit rings, validation layers.

#![allow(clippy::too_many_arguments)]

use ash::{vk, Entry, Instance};
use std::ffi::{c_char, c_void};

pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
}

#[derive(Clone, Copy, Debug)]
pub struct QueueInfo {
    pub family: u32,
    pub index: u32,
    pub handle: vk::Queue,
    pub flags: vk::QueueFlags,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FeatureSummary {
    pub timeline_semaphore: bool,
    pub buffer_device_address: bool,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub shader_integer_dot_product: bool,
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub synchronization2: bool,
    pub device_coherent_memory: bool,
    pub external_memory_host: bool,
    pub memory_budget: bool,
    pub cooperative_matrix: bool,
}

#[derive(Clone, Copy)]
pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
}

pub fn cstr_array_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

pub fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
    assert!(bytes.len() % 4 == 0, "SPIR-V byte length must be a multiple of 4");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub struct Vulkan {
    pub entry: Entry,
    pub instance: Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub raw_device: vk::Device,
    pub props: vk::PhysicalDeviceProperties,
    pub memory_props: vk::PhysicalDeviceMemoryProperties,
    pub queue_families: Vec<vk::QueueFamilyProperties>,
    pub compute: QueueInfo,
    pub transfer: QueueInfo,
    pub features: FeatureSummary,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub min_import_alignment: u64,
    pub desc_pool: vk::DescriptorPool,
    pub ext_emh: Option<ash::ext::external_memory_host::Device>,
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl Vulkan {
    pub fn new() -> Result<Self, String> {
        unsafe {
            let entry = Entry::load().map_err(|e| format!("failed to load Vulkan loader: {e}"))?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"inferdna2")
                .application_version(vk::make_api_version(0, 0, 1, 0))
                .engine_name(c"inferdna2")
                .engine_version(vk::make_api_version(0, 0, 1, 0))
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
                .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

            let physical_devices = instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;
            if physical_devices.is_empty() {
                return Err("no Vulkan physical devices found".into());
            }

            // Pick the RX 6600 (XT or M, both gfx1032) if present; otherwise a discrete
            // AMD GPU, otherwise any discrete GPU, otherwise the first device.
            let mut selected = physical_devices[0];
            let mut best = i32::MIN;
            for &pd in &physical_devices {
                let p = instance.get_physical_device_properties(pd);
                let name = cstr_array_to_string(&p.device_name);
                let mut score = 0i32;
                if p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                    score += 10;
                }
                if p.vendor_id == 0x1002 {
                    score += 10;
                }
                if name.contains("6600") || p.device_id == 0x73ff {
                    score += 20;
                }
                if score > best {
                    best = score;
                    selected = pd;
                }
            }
            let pd = selected;
            let props = instance.get_physical_device_properties(pd);
            let memory_props = instance.get_physical_device_memory_properties(pd);
            let queue_families = instance.get_physical_device_queue_family_properties(pd);

            let device_extensions = instance
                .enumerate_device_extension_properties(pd)
                .map_err(|e| format!("enumerate_device_extension_properties failed: {e}"))?;
            let ext_names: Vec<String> = device_extensions
                .iter()
                .map(|e| cstr_array_to_string(&e.extension_name))
                .collect();
            let has_ext = |n: &str| ext_names.iter().any(|e| e == n);
            let has_emh = has_ext("VK_EXT_external_memory_host");
            let has_dcm = has_ext("VK_AMD_device_coherent_memory");
            let has_budget = has_ext("VK_EXT_memory_budget");
            let has_coop = has_ext("VK_KHR_cooperative_matrix");

            // Query feature support.
            let q12;
            let q13;
            let q16;
            let qcoh;
            {
                let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
                let mut coh = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default();
                f16.p_next = &mut coh as *mut _ as *mut c_void;
                f13.p_next = &mut f16 as *mut _ as *mut c_void;
                f12.p_next = &mut f13 as *mut _ as *mut c_void;
                let mut f2 = vk::PhysicalDeviceFeatures2::default();
                f2.p_next = &mut f12 as *mut _ as *mut c_void;
                instance.get_physical_device_features2(pd, &mut f2);
                q12 = f12;
                q13 = f13;
                q16 = f16;
                qcoh = coh;
            }
            let features = FeatureSummary {
                timeline_semaphore: q12.timeline_semaphore == vk::TRUE,
                buffer_device_address: q12.buffer_device_address == vk::TRUE,
                subgroup_size_control: q13.subgroup_size_control == vk::TRUE,
                compute_full_subgroups: q13.compute_full_subgroups == vk::TRUE,
                shader_integer_dot_product: q13.shader_integer_dot_product == vk::TRUE,
                shader_float16: q16.shader_float16 == vk::TRUE,
                shader_int8: q16.shader_int8 == vk::TRUE,
                synchronization2: q13.synchronization2 == vk::TRUE,
                device_coherent_memory: has_dcm && qcoh.device_coherent_memory == vk::TRUE,
                external_memory_host: has_emh,
                memory_budget: has_budget,
                cooperative_matrix: has_coop,
            };

            // Query subgroup properties (reported and controllable sizes).
            let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sgsc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default();
                sg.p_next = &mut sgsc as *mut _ as *mut c_void;
                p2.p_next = &mut sg as *mut _ as *mut c_void;
                instance.get_physical_device_properties2(pd, &mut p2);
            }
            let subgroup_size = sg.subgroup_size;
            let min_subgroup_size = if sgsc.min_subgroup_size != 0 { sgsc.min_subgroup_size } else { sg.subgroup_size };
            let max_subgroup_size = if sgsc.max_subgroup_size != 0 { sgsc.max_subgroup_size } else { sg.subgroup_size };

            let mut min_import_alignment = 0u64;
            if has_emh {
                let mut emh = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default();
                p2.p_next = &mut emh as *mut _ as *mut c_void;
                instance.get_physical_device_properties2(pd, &mut p2);
                min_import_alignment = emh.min_imported_host_pointer_alignment;
            }

            // Hard requirements for this engine (RDNA2 target).
            let mut missing: Vec<&str> = Vec::new();
            if !features.timeline_semaphore { missing.push("timelineSemaphore"); }
            if !features.subgroup_size_control { missing.push("subgroupSizeControl"); }
            if !features.compute_full_subgroups { missing.push("computeFullSubgroups"); }
            if !features.shader_integer_dot_product { missing.push("shaderIntegerDotProduct"); }
            if !features.shader_float16 { missing.push("shaderFloat16"); }
            if !features.shader_int8 { missing.push("shaderInt8"); }
            if !missing.is_empty() {
                return Err(format!("device lacks required features: {}", missing.join(", ")));
            }

            // Queue family selection: prefer compute-only (QF1) and transfer-only (QF2).
            let find_family = |required: vk::QueueFlags, avoid: vk::QueueFlags| -> Option<u32> {
                for (i, f) in queue_families.iter().enumerate() {
                    if f.queue_flags.contains(required) && !f.queue_flags.intersects(avoid) {
                        return Some(i as u32);
                    }
                }
                for (i, f) in queue_families.iter().enumerate() {
                    if f.queue_flags.contains(required) {
                        return Some(i as u32);
                    }
                }
                None
            };
            let compute_family = find_family(vk::QueueFlags::COMPUTE, vk::QueueFlags::GRAPHICS)
                .ok_or("no compute queue family")?;
            let transfer_family = find_family(
                vk::QueueFlags::TRANSFER,
                vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS,
            )
            .ok_or("no transfer queue family")?;
            let transfer_index = if transfer_family == compute_family {
                if queue_families[compute_family as usize].queue_count > 1 { 1u32 } else { 0u32 }
            } else {
                0u32
            };
            let compute_index = 0u32;

            let mut queue_infos: Vec<vk::DeviceQueueCreateInfo> = Vec::new();
            let mut priorities: Vec<Vec<f32>> = Vec::new();
            if compute_family == transfer_family {
                let count = if transfer_index == 1 { 2 } else { 1 };
                priorities.push(vec![1.0f32; count as usize]);
                queue_infos.push(vk::DeviceQueueCreateInfo {
                    queue_family_index: compute_family,
                    queue_count: count,
                    p_queue_priorities: priorities.last().unwrap().as_ptr(),
                    ..Default::default()
                });
            } else {
                priorities.push(vec![1.0f32]);
                queue_infos.push(vk::DeviceQueueCreateInfo {
                    queue_family_index: compute_family,
                    queue_count: 1,
                    p_queue_priorities: priorities.last().unwrap().as_ptr(),
                    ..Default::default()
                });
                priorities.push(vec![1.0f32]);
                queue_infos.push(vk::DeviceQueueCreateInfo {
                    queue_family_index: transfer_family,
                    queue_count: 1,
                    p_queue_priorities: priorities.last().unwrap().as_ptr(),
                    ..Default::default()
                });
            }

            let mut dev_ext_ptrs: Vec<*const c_char> = Vec::new();
            if has_emh {
                dev_ext_ptrs.push(c"VK_EXT_external_memory_host".as_ptr());
            }
            if has_dcm {
                dev_ext_ptrs.push(c"VK_AMD_device_coherent_memory".as_ptr());
            }
            if has_budget {
                dev_ext_ptrs.push(c"VK_EXT_memory_budget".as_ptr());
            }

            let mut e12 = vk::PhysicalDeviceVulkan12Features::default();
            e12.timeline_semaphore = vk::TRUE;
            e12.buffer_device_address = if features.buffer_device_address { vk::TRUE } else { vk::FALSE };
            let mut e13 = vk::PhysicalDeviceVulkan13Features::default();
            e13.subgroup_size_control = vk::TRUE;
            e13.compute_full_subgroups = vk::TRUE;
            e13.shader_integer_dot_product = vk::TRUE;
            e13.synchronization2 = if features.synchronization2 { vk::TRUE } else { vk::FALSE };
            let mut e16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            e16.shader_float16 = vk::TRUE;
            e16.shader_int8 = vk::TRUE;
            let mut ecoh = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default();
            ecoh.device_coherent_memory = if features.device_coherent_memory { vk::TRUE } else { vk::FALSE };

            e16.p_next = &mut ecoh as *mut _ as *mut c_void;
            e13.p_next = &mut e16 as *mut _ as *mut c_void;
            e12.p_next = &mut e13 as *mut _ as *mut c_void;

            let dci = vk::DeviceCreateInfo {
                p_next: &e12 as *const _ as *const c_void,
                queue_create_info_count: queue_infos.len() as u32,
                p_queue_create_infos: queue_infos.as_ptr(),
                enabled_extension_count: dev_ext_ptrs.len() as u32,
                pp_enabled_extension_names: if dev_ext_ptrs.is_empty() {
                    std::ptr::null()
                } else {
                    dev_ext_ptrs.as_ptr()
                },
                ..Default::default()
            };
            let device = instance
                .create_device(pd, &dci, None)
                .map_err(|e| format!("vkCreateDevice failed: {e}"))?;
            let raw_device = device.handle();
            let compute_handle = device.get_device_queue(compute_family, compute_index);
            let transfer_handle = device.get_device_queue(transfer_family, transfer_index);

            let ext_emh = if has_emh {
                Some(ash::ext::external_memory_host::Device::new(&instance, &device))
            } else {
                None
            };

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            // Generous headroom: engines cache one set per (kernel, buffer,
            // offset) combination; Dory batched prefill adds per-token
            // attention/GEMM sets on top of the per-slot GDP sets.
            descriptor_count: 32768,
            ..Default::default()
        }];
        let desc_pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo {
                    max_sets: 4096,
                        pool_size_count: 1,
                        p_pool_sizes: pool_sizes.as_ptr(),
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("vkCreateDescriptorPool failed: {e}"))?;

            let compute = QueueInfo {
                family: compute_family,
                index: compute_index,
                handle: compute_handle,
                flags: queue_families[compute_family as usize].queue_flags,
            };
            let transfer = QueueInfo {
                family: transfer_family,
                index: transfer_index,
                handle: transfer_handle,
                flags: queue_families[transfer_family as usize].queue_flags,
            };

            Ok(Vulkan {
                entry,
                instance,
                physical_device: pd,
                device,
                raw_device,
                props,
                memory_props,
                queue_families,
                compute,
                transfer,
                features,
                subgroup_size,
                min_subgroup_size,
                max_subgroup_size,
                min_import_alignment,
                desc_pool,
                ext_emh,
            })
        }
    }

    pub fn print_info(&self) {
        let name = cstr_array_to_string(&self.props.device_name);
        println!("device: {name}");
        println!(
            "  vendor=0x{:04x} device=0x{:04x} type={:?}",
            self.props.vendor_id, self.props.device_id, self.props.device_type
        );
        println!(
            "  api={}.{}.{}  driver_version=0x{:08x}",
            vk::api_version_major(self.props.api_version),
            vk::api_version_minor(self.props.api_version),
            vk::api_version_patch(self.props.api_version),
            self.props.driver_version
        );
        println!(
            "  subgroup: reported={} range={}..{} (control={})",
            self.subgroup_size, self.min_subgroup_size, self.max_subgroup_size, self.features.subgroup_size_control
        );
        println!("\nqueue families:");
        for (i, f) in self.queue_families.iter().enumerate() {
            let chosen = if i as u32 == self.compute.family {
                if i as u32 == self.transfer.family { " [compute+transfer]" } else { " [compute]" }
            } else if i as u32 == self.transfer.family {
                " [transfer]"
            } else {
                ""
            };
            println!("  [{}] count={} flags={:?}{}", i, f.queue_count, f.queue_flags, chosen);
        }
        println!("  compute: family={} index={}", self.compute.family, self.compute.index);
        println!("  transfer: family={} index={}", self.transfer.family, self.transfer.index);
        println!(
            "  separate transfer queue: {}",
            if self.compute.family != self.transfer.family || self.compute.handle != self.transfer.handle { "yes" } else { "NO (shared)" }
        );

        println!("\nfeatures (required):");
        let f = &self.features;
        println!("  timeline_semaphore              = {}", f.timeline_semaphore);
        println!("  subgroup_size_control           = {}", f.subgroup_size_control);
        println!("  compute_full_subgroups          = {}", f.compute_full_subgroups);
        println!("  shader_integer_dot_product      = {}", f.shader_integer_dot_product);
        println!("  shader_float16                  = {}", f.shader_float16);
        println!("  shader_int8                     = {}", f.shader_int8);
        println!("features (optional):");
        println!("  buffer_device_address           = {}", f.buffer_device_address);
        println!("  synchronization2                = {}", f.synchronization2);
        println!("  device_coherent_memory (AMD)    = {}", f.device_coherent_memory);
        println!("  external_memory_host            = {}", f.external_memory_host);
        println!("  memory_budget                   = {}", f.memory_budget);
        println!("  cooperative_matrix (advertised) = {}", f.cooperative_matrix);
        if self.min_import_alignment != 0 {
            println!("  min_imported_host_pointer_align = {}", self.min_import_alignment);
        }

        println!("\nmemory heaps:");
        for i in 0..self.memory_props.memory_heap_count as usize {
            let h = self.memory_props.memory_heaps[i];
            println!(
                "  heap[{}] size={:.2} GiB flags={:?}",
                i,
                h.size as f64 / (1024.0 * 1024.0 * 1024.0),
                h.flags
            );
        }
        println!("memory types:");
        for i in 0..self.memory_props.memory_type_count as usize {
            let t = self.memory_props.memory_types[i];
            println!(
                "  type[{}] heap={} flags={:?}",
                i, t.heap_index, t.property_flags
            );
        }

        if let Some((budget, usage)) = self.device_memory_budget() {
            println!(
                "\ndevice-local memory budget (VK_EXT_memory_budget): budget={:.2} GiB usage={:.2} GiB free={:.2} GiB",
                budget as f64 / 1073741824.0,
                usage as f64 / 1073741824.0,
                budget.saturating_sub(usage) as f64 / 1073741824.0
            );
        }
        let l = &self.props.limits;
        println!("\nlimits:");
        println!("  maxComputeSharedMemorySize      = {}", l.max_compute_shared_memory_size);
        println!("  maxComputeWorkGroupInvocations  = {}", l.max_compute_work_group_invocations);
        println!("  maxComputeWorkGroupSize         = {:?}", l.max_compute_work_group_size);
        println!("  maxPushConstantsSize            = {}", l.max_push_constants_size);
        println!("  maxStorageBufferRange           = {}", l.max_storage_buffer_range);
    }

    // ------------------------------------------------------------------ memory

    /// Device-local heap (budget, usage) in bytes from VK_EXT_memory_budget, if available.
    pub fn device_memory_budget(&self) -> Option<(u64, u64)> {
        if !self.features.memory_budget {
            return None;
        }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2 {
            p_next: &mut b as *mut _ as *mut std::ffi::c_void,
            ..Default::default()
        };
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut p2);
        }
        let n = self.memory_props.memory_heap_count as usize;
        let hi = (0..n).find(|&i| {
            self.memory_props.memory_heaps[i]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })?;
        Some((b.heap_budget[hi], b.heap_usage[hi]))
    }

    pub fn find_memory_type(&self, type_bits: u32, required: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory_props.memory_type_count).find(|&i| {
            (type_bits & (1 << i)) != 0
                && self.memory_props.memory_types[i as usize].property_flags.contains(required)
        })
    }

    pub fn create_buffer(
        &self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
    ) -> Result<Buffer, String> {
        unsafe {
            let ci = vk::BufferCreateInfo {
                size,
                usage,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                ..Default::default()
            };
            let buffer = self
                .device
                .create_buffer(&ci, None)
                .map_err(|e| format!("vkCreateBuffer failed: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let mt = self.find_memory_type(req.memory_type_bits, mem_flags).ok_or_else(|| {
                format!(
                    "no memory type for buffer (bits={:#x}, required={:?})",
                    req.memory_type_bits, mem_flags
                )
            })?;
            let memory = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo {
                        allocation_size: req.size,
                        memory_type_index: mt,
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| {
                    format!(
                        "vkAllocateMemory failed (size={} bytes = {:.2} GiB, type={mt}): {e}",
                        req.size,
                        req.size as f64 / 1073741824.0
                    )
                })?;
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("vkBindBufferMemory failed: {e}"))?;
            Ok(Buffer { buffer, memory, size })
        }
    }

    pub fn destroy_buffer(&self, b: Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    /// Import a pinned host allocation (VirtualAlloc'd) as a Vulkan buffer via
    /// `VK_EXT_external_memory_host`.
    pub fn import_host_buffer(
        &self,
        host_ptr: *mut c_void,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Buffer, String> {
        let ext = self
            .ext_emh
            .as_ref()
            .ok_or("VK_EXT_external_memory_host not enabled")?;
        unsafe {
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            let res = (ext.fp().get_memory_host_pointer_properties_ext)(
                self.raw_device,
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr as *const c_void,
                &mut props,
            );
            if res != vk::Result::SUCCESS {
                return Err(format!("vkGetMemoryHostPointerPropertiesEXT failed: {res:?}"));
            }
            let mt = self
                .find_memory_type(props.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE)
                .ok_or_else(|| {
                    format!("no host-visible memory type for imported host memory (bits={:#x})", props.memory_type_bits)
                })?;
            let ci = vk::BufferCreateInfo {
                size,
                usage,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                ..Default::default()
            };
            let buffer = self
                .device
                .create_buffer(&ci, None)
                .map_err(|e| format!("vkCreateBuffer (import) failed: {e}"))?;
            let mut import = vk::ImportMemoryHostPointerInfoEXT {
                handle_type: vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                p_host_pointer: host_ptr,
                ..Default::default()
            };
            let mai = vk::MemoryAllocateInfo {
                p_next: &mut import as *mut _ as *const c_void,
                allocation_size: size,
                memory_type_index: mt,
                ..Default::default()
            };
            let memory = self
                .device
                .allocate_memory(&mai, None)
                .map_err(|e| format!("vkAllocateMemory (import host pointer) failed: {e}"))?;
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("vkBindBufferMemory (import) failed: {e}"))?;
            Ok(Buffer { buffer, memory, size })
        }
    }

    /// Map a host-visible buffer for CPU reads/writes. Caller must call `unmap`.
    pub unsafe fn map_raw(&self, b: &Buffer) -> *mut u8 {
        unsafe {
            self.device
                .map_memory(b.memory, 0, b.size, vk::MemoryMapFlags::empty())
                .expect("vkMapMemory failed (buffer must be host-visible)") as *mut u8
        }
    }

    pub unsafe fn unmap(&self, b: &Buffer) {
        unsafe {
            self.device.unmap_memory(b.memory);
        }
    }

    // --------------------------------------------------------------- commands

    pub fn create_command_pool(&self, family: u32) -> vk::CommandPool {
        unsafe {
            self.device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo {
                        flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                        queue_family_index: family,
                        ..Default::default()
                    },
                    None,
                )
                .expect("vkCreateCommandPool failed")
        }
    }

    pub fn allocate_command_buffers(&self, pool: vk::CommandPool, count: u32) -> Vec<vk::CommandBuffer> {
        unsafe {
            self.device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                    command_pool: pool,
                    level: vk::CommandBufferLevel::PRIMARY,
                    command_buffer_count: count,
                    ..Default::default()
                })
                .expect("vkAllocateCommandBuffers failed")
        }
    }

    pub fn create_fence(&self) -> vk::Fence {
        unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .expect("vkCreateFence failed")
        }
    }

    pub fn create_timeline_semaphore(&self) -> vk::Semaphore {
        unsafe {
            let tci = vk::SemaphoreTypeCreateInfo {
                semaphore_type: vk::SemaphoreType::TIMELINE,
                initial_value: 0,
                ..Default::default()
            };
            let ci = vk::SemaphoreCreateInfo {
                p_next: &tci as *const _ as *const c_void,
                ..Default::default()
            };
            self.device
                .create_semaphore(&ci, None)
                .expect("vkCreateSemaphore (timeline) failed")
        }
    }

    pub fn reset_cmd(&self, cmd: vk::CommandBuffer) {
        unsafe {
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .expect("vkResetCommandBuffer failed");
        }
    }

    pub fn begin_cmd(&self, cmd: vk::CommandBuffer) {
        unsafe {
            self.device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .expect("vkBeginCommandBuffer failed");
        }
    }

    pub fn end_cmd(&self, cmd: vk::CommandBuffer) {
        unsafe {
            self.device.end_command_buffer(cmd).expect("vkEndCommandBuffer failed");
        }
    }

    /// Submit one command buffer to `queue` and block on `fence` (not timed).
    pub fn submit_wait(&self, queue: vk::Queue, cmd: vk::CommandBuffer, fence: vk::Fence) {
        unsafe {
            let cmds = [cmd];
            let si = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: cmds.as_ptr(),
                ..Default::default()
            };
            self.device
                .queue_submit(queue, &[si], fence)
                .expect("vkQueueSubmit failed");
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .expect("vkWaitForFences failed");
            self.device.reset_fences(&[fence]).expect("vkResetFences failed");
        }
    }

    /// Submit several command buffers in one queue submission (executed in
    /// order) and block on `fence`. Used by the round-138 decode command-cache
    /// fast path: a tiny dynamic-value update command followed by the
    /// pre-recorded decode command buffer.
    pub fn submit_wait_cmds(&self, queue: vk::Queue, cmds: &[vk::CommandBuffer], fence: vk::Fence) {
        unsafe {
            let si = vk::SubmitInfo {
                command_buffer_count: cmds.len() as u32,
                p_command_buffers: cmds.as_ptr(),
                ..Default::default()
            };
            self.device
                .queue_submit(queue, &[si], fence)
                .expect("vkQueueSubmit (multi) failed");
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .expect("vkWaitForFences failed");
            self.device.reset_fences(&[fence]).expect("vkResetFences failed");
        }
    }

    /// Submit one command buffer to `queue` without waiting; the caller must
    /// `wait_fence(fence)` before reusing `cmd` or resetting the fence (and
    /// before overwriting buffers the command reads).
    pub fn submit_async(&self, queue: vk::Queue, cmd: vk::CommandBuffer, fence: vk::Fence) {
        unsafe {
            let cmds = [cmd];
            let si = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: cmds.as_ptr(),
                ..Default::default()
            };
            self.device
                .queue_submit(queue, &[si], fence)
                .expect("vkQueueSubmit failed");
        }
    }

    /// Submit one command buffer to `queue`, signaling a timeline semaphore value.
    pub fn submit_signal_timeline(
        &self,
        queue: vk::Queue,
        cmd: vk::CommandBuffer,
        sem: vk::Semaphore,
        value: u64,
    ) {
        unsafe {
            let cmds = [cmd];
            let sems = [sem];
            let values = [value];
            let mut tsi = vk::TimelineSemaphoreSubmitInfo {
                signal_semaphore_value_count: 1,
                p_signal_semaphore_values: values.as_ptr(),
                ..Default::default()
            };
            let si = vk::SubmitInfo {
                p_next: &mut tsi as *mut _ as *const c_void,
                command_buffer_count: 1,
                p_command_buffers: cmds.as_ptr(),
                signal_semaphore_count: 1,
                p_signal_semaphores: sems.as_ptr(),
                ..Default::default()
            };
            self.device
                .queue_submit(queue, &[si], vk::Fence::null())
                .expect("vkQueueSubmit (timeline signal) failed");
        }
    }

    /// Host-side wait on a timeline semaphore value; returns false on timeout.
    pub fn wait_timeline(&self, sem: vk::Semaphore, value: u64, timeout_ns: u64) -> bool {
        unsafe {
            let sems = [sem];
            let values = [value];
            let wi = vk::SemaphoreWaitInfo {
                semaphore_count: 1,
                p_semaphores: sems.as_ptr(),
                p_values: values.as_ptr(),
                ..Default::default()
            };
            self.device.wait_semaphores(&wi, timeout_ns).is_ok()
        }
    }

    /// Submit one command buffer with an optional timeline-semaphore wait and signal
    /// (and optional fence). `wait_stage` is the dst stage mask for the wait.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_timeline(
        &self,
        queue: vk::Queue,
        cmd: vk::CommandBuffer,
        wait: Option<(vk::Semaphore, u64, vk::PipelineStageFlags)>,
        signal: Option<(vk::Semaphore, u64)>,
        fence: vk::Fence,
    ) {
        unsafe {
            let cmds = [cmd];
            let mut wait_sems: Vec<vk::Semaphore> = Vec::new();
            let mut wait_vals: Vec<u64> = Vec::new();
            let mut wait_stages: Vec<vk::PipelineStageFlags> = Vec::new();
            if let Some((s, v, st)) = wait {
                wait_sems.push(s);
                wait_vals.push(v);
                wait_stages.push(st);
            }
            let mut sig_sems: Vec<vk::Semaphore> = Vec::new();
            let mut sig_vals: Vec<u64> = Vec::new();
            if let Some((s, v)) = signal {
                sig_sems.push(s);
                sig_vals.push(v);
            }
            let mut tsi = vk::TimelineSemaphoreSubmitInfo {
                wait_semaphore_value_count: wait_vals.len() as u32,
                p_wait_semaphore_values: if wait_vals.is_empty() {
                    std::ptr::null()
                } else {
                    wait_vals.as_ptr()
                },
                signal_semaphore_value_count: sig_vals.len() as u32,
                p_signal_semaphore_values: if sig_vals.is_empty() {
                    std::ptr::null()
                } else {
                    sig_vals.as_ptr()
                },
                ..Default::default()
            };
            let si = vk::SubmitInfo {
                p_next: &mut tsi as *mut _ as *const c_void,
                wait_semaphore_count: wait_sems.len() as u32,
                p_wait_semaphores: if wait_sems.is_empty() {
                    std::ptr::null()
                } else {
                    wait_sems.as_ptr()
                },
                p_wait_dst_stage_mask: if wait_stages.is_empty() {
                    std::ptr::null()
                } else {
                    wait_stages.as_ptr()
                },
                command_buffer_count: 1,
                p_command_buffers: cmds.as_ptr(),
                signal_semaphore_count: sig_sems.len() as u32,
                p_signal_semaphores: if sig_sems.is_empty() {
                    std::ptr::null()
                } else {
                    sig_sems.as_ptr()
                },
                ..Default::default()
            };
            self.device
                .queue_submit(queue, &[si], fence)
                .expect("vkQueueSubmit (timeline) failed");
        }
    }

    /// Wait on a fence and reset it (the submission was made with this fence).
    pub fn wait_fence(&self, fence: vk::Fence) {
        unsafe {
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .expect("vkWaitForFences failed");
            self.device
                .reset_fences(&[fence])
                .expect("vkResetFences failed");
        }
    }

    /// Spin on a device-coherent host-visible marker until it equals `seq`, with
    /// a 2 s safety timeout. Returns true if the marker was observed. Used to
    /// replace the per-layer fence wake latency in decode/token readback.
    pub fn wait_marker(&self, marker: *const u32, seq: u32) -> bool {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let got = unsafe { std::ptr::read_volatile(marker) };
            if got == seq {
                return true;
            }
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::hint::spin_loop();
        }
    }

    /// Submit one command buffer with `fence`, spin until the device-coherent
    /// `marker` equals `seq` (marker written at the end of `cmd`), then wait and
    /// reset the fence so `cmd`/`fence` are reusable. Falls back to the fence
    /// wait on timeout; correctness does not depend on the marker.
    pub fn submit_poll_wait(
        &self,
        queue: vk::Queue,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        marker: *const u32,
        seq: u32,
    ) -> bool {
        unsafe {
            let cmds = [cmd];
            let si = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: cmds.as_ptr(),
                ..Default::default()
            };
            self.device
                .queue_submit(queue, &[si], fence)
                .expect("vkQueueSubmit failed");
        }
        let seen = self.wait_marker(marker, seq);
        self.wait_fence(fence);
        seen
    }

    // -------------------------------------------------------------- pipelines

    pub fn allocate_set(
        &self,
        kernel: &Kernel,
        buffers: &[(vk::Buffer, vk::DeviceSize, vk::DeviceSize)],
    ) -> vk::DescriptorSet {
        unsafe {
            let layouts = [kernel.dsl];
            let sets = self
                .device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
                    descriptor_pool: self.desc_pool,
                    descriptor_set_count: 1,
                    p_set_layouts: layouts.as_ptr(),
                    ..Default::default()
                })
                .expect("vkAllocateDescriptorSets failed");
            let infos: Vec<vk::DescriptorBufferInfo> = buffers
                .iter()
                .map(|&(buffer, offset, range)| vk::DescriptorBufferInfo {
                    buffer,
                    offset,
                    range,
                    ..Default::default()
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| vk::WriteDescriptorSet {
                    dst_set: sets[0],
                    dst_binding: i as u32,
                    descriptor_count: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    p_buffer_info: info as *const _,
                    ..Default::default()
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);
            sets[0]
        }
    }

    pub fn create_kernel(
        &self,
        spv: &[u8],
        subgroup_size: Option<u32>,
        bindings: u32,
        push_size: u32,
    ) -> Result<Kernel, String> {
        unsafe {
            let code = bytes_to_u32s(spv);
            let module = self
                .device
                .create_shader_module(
                    &vk::ShaderModuleCreateInfo {
                        code_size: code.len() * 4,
                        p_code: code.as_ptr(),
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("vkCreateShaderModule failed: {e}"))?;

            let binding_layouts: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings)
                .map(|b| vk::DescriptorSetLayoutBinding {
                    binding: b,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                })
                .collect();
            let dsl = self
                .device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo {
                        binding_count: binding_layouts.len() as u32,
                        p_bindings: binding_layouts.as_ptr(),
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("vkCreateDescriptorSetLayout failed: {e}"))?;

            let push_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: push_size,
            };
            let layout = self
                .device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo {
                        set_layout_count: 1,
                        p_set_layouts: &dsl,
                        push_constant_range_count: if push_size > 0 { 1 } else { 0 },
                        p_push_constant_ranges: if push_size > 0 { &push_range } else { std::ptr::null() },
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| format!("vkCreatePipelineLayout failed: {e}"))?;

            let mut sub = subgroup_size.map(|s| vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo {
                required_subgroup_size: s,
                ..Default::default()
            });
            let stage = vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::COMPUTE,
                module,
                p_name: c"main".as_ptr(),
                p_next: match sub.as_mut() {
                    Some(s) => s as *mut _ as *const c_void,
                    None => std::ptr::null(),
                },
                ..Default::default()
            };
            let ci = vk::ComputePipelineCreateInfo {
                stage,
                layout,
                ..Default::default()
            };
            let pipelines = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
                .map_err(|(_, e)| format!("vkCreateComputePipelines failed: {e}"))?;

            Ok(Kernel {
                pipeline: pipelines[0],
                layout,
                dsl,
                module,
                subgroup_size,
            })
        }
    }
}

pub struct Kernel {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub dsl: vk::DescriptorSetLayout,
    pub module: vk::ShaderModule,
    pub subgroup_size: Option<u32>,
}

impl Kernel {
    pub fn dispatch(
        &self,
        vk: &Vulkan,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        push: &[u8],
        grid: [u32; 3],
    ) {
        unsafe {
            vk.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            vk.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            if !push.is_empty() {
                vk.device
                    .cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            vk.device.cmd_dispatch(cmd, grid[0], grid[1], grid[2]);
        }
    }
}

/// Push-constant helper: encode a list of u32s as little-endian bytes.
pub fn push_u32s(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
