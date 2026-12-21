import re
for p in [r'crates\inferdna2-engine\src\qwen35.rs', r'crates\inferdna2-engine\src\qwen35moe.rs']:
    t=open(p,encoding='utf-8').read()
    old='''        let snap_buf = vk.create_buffer(
            snap_cap,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;'''
    new='''        // Snapshot staging buffer: prefer host-CACHED coherent memory so reading
        // the ~70 MiB state into a host Vec is fast (write-combined host-visible
        // memory makes the map+memcpy ~400 ms); fall back to plain coherent.
        let snap_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let snap_buf = match vk.create_buffer(
            snap_cap,
            snap_usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            Ok(b) => b,
            Err(_) => vk.create_buffer(
                snap_cap,
                snap_usage,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?,
        };'''
    assert old in t, p
    t=t.replace(old,new,1)
    open(p,'w',encoding='utf-8',newline='\n').write(t)
    print('patched',p)
