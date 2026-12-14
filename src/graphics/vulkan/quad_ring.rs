use ash::{vk, Device};
use std::cmp::Reverse;
use std::ptr::NonNull;

use super::MAX_FRAMES_IN_FLIGHT;

pub(super) const CAPACITY: vk::DeviceSize = 64 * 1024 * 1024;
pub(super) const STREAM_CAPACITY: vk::DeviceSize = CAPACITY / 4;

/// Four independent device-local SoA buffers sharing one lifetime allocator.
pub(super) struct QuadStreamRing {
    pub buffers: [vk::Buffer; 4],
    pub mapped: [Option<NonNull<u8>>; 4],
    memory: [vk::DeviceMemory; 4],
    allocator: RingAllocator,
}

impl QuadStreamRing {
    pub fn new(
        device: &Device,
        properties: &vk::PhysicalDeviceMemoryProperties,
    ) -> Result<Self, vk::Result> {
        let info = vk::BufferCreateInfo::builder()
            .size(STREAM_CAPACITY)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let mut buffers = Vec::new();
        let result = (|| unsafe {
            for _ in 0..4 {
                let buffer = device.create_buffer(&info, None)?;
                let requirements = device.get_buffer_memory_requirements(buffer);
                let allocation = match allocate_mapped_memory(device, properties, requirements) {
                    Some((memory, mapped)) => Ok((memory, Some(mapped))),
                    None => allocate_memory(
                        device,
                        properties,
                        requirements,
                        vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )
                    .map(|memory| (memory, None)),
                };
                let (memory, mapped) = match allocation {
                    Ok(allocation) => allocation,
                    Err(error) => {
                        device.destroy_buffer(buffer, None);
                        return Err(error);
                    }
                };
                if let Err(error) = device.bind_buffer_memory(buffer, memory, 0) {
                    device.destroy_buffer(buffer, None);
                    if mapped.is_some() {
                        device.unmap_memory(memory);
                    }
                    device.free_memory(memory, None);
                    return Err(error);
                }
                buffers.push((buffer, memory, mapped));
            }
            Ok(())
        })();
        if let Err(error) = result {
            for (buffer, memory, mapped) in buffers {
                unsafe {
                    device.destroy_buffer(buffer, None);
                    if mapped.is_some() {
                        device.unmap_memory(memory);
                    }
                    device.free_memory(memory, None);
                }
            }
            return Err(error);
        }
        // Use one upload mode for the whole four-stream reservation.
        if buffers.iter().any(|(_, _, mapped)| mapped.is_none()) {
            for (_, memory, mapped) in &mut buffers {
                if mapped.take().is_some() {
                    unsafe { device.unmap_memory(*memory) };
                }
            }
        }
        Ok(Self {
            buffers: std::array::from_fn(|i| buffers[i].0),
            memory: std::array::from_fn(|i| buffers[i].1),
            mapped: std::array::from_fn(|i| buffers[i].2),
            allocator: RingAllocator::new(STREAM_CAPACITY),
        })
    }

    pub fn reserve(
        &mut self,
        slot: usize,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
    ) -> Option<vk::DeviceSize> {
        self.allocator.reserve(slot, size, alignment)
    }

    /// Reclaim after the graphics queue has completed the work recorded for the slot.
    pub fn reclaim(&mut self, slot: usize) {
        self.allocator.reclaim(slot);
    }

    /// The buffer must belong to `device`, with no GPU commands pending that use it.
    pub unsafe fn destroy(self, device: &Device) {
        for i in 0..4 {
            if self.mapped[i].is_some() {
                device.unmap_memory(self.memory[i]);
            }
            device.destroy_buffer(self.buffers[i], None);
            device.free_memory(self.memory[i], None);
        }
    }
}

unsafe fn allocate_mapped_memory(
    device: &Device,
    properties: &vk::PhysicalDeviceMemoryProperties,
    requirements: vk::MemoryRequirements,
) -> Option<(vk::DeviceMemory, NonNull<u8>)> {
    let flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;
    let memory = allocate_memory(device, properties, requirements, flags).ok()?;
    if let Ok(mapped) = device.map_memory(memory, 0, STREAM_CAPACITY, vk::MemoryMapFlags::empty()) {
        if let Some(mapped) = NonNull::new(mapped.cast()) {
            return Some((memory, mapped));
        }
        device.unmap_memory(memory);
    }
    device.free_memory(memory, None);
    None
}

unsafe fn allocate_memory(
    device: &Device,
    properties: &vk::PhysicalDeviceMemoryProperties,
    requirements: vk::MemoryRequirements,
    required: vk::MemoryPropertyFlags,
) -> Result<vk::DeviceMemory, vk::Result> {
    // The buffer is unprotected and the device does not enable AMD's coherent
    // memory feature. Drivers can still advertise those types in their heaps.
    let unsupported = vk::MemoryPropertyFlags::PROTECTED
        | vk::MemoryPropertyFlags::LAZILY_ALLOCATED
        | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
        | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD;
    let mut memory_type_bits = requirements.memory_type_bits;
    loop {
        let memory_type = (0..properties.memory_type_count)
            .filter(|&index| memory_type_bits & (1 << index) != 0)
            .filter_map(|index| {
                let memory_type = properties.memory_types[index as usize];
                let flags = memory_type.property_flags;
                let heap_size = properties.memory_heaps[memory_type.heap_index as usize].size;
                (flags.contains(required)
                    && !flags.intersects(unsupported)
                    && heap_size >= requirements.size)
                    .then_some((
                        index,
                        !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
                        heap_size,
                    ))
            })
            .max_by_key(|&(index, device_only, heap_size)| {
                (device_only, heap_size, Reverse(index))
            });
        let Some((index, _, _)) = memory_type else {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        };
        let info = vk::MemoryAllocateInfo::builder()
            .allocation_size(requirements.size)
            .memory_type_index(index);
        match device.allocate_memory(&info, None) {
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => memory_type_bits &= !(1 << index),
            result => return result,
        }
    }
}

struct RingAllocator {
    capacity: vk::DeviceSize,
    // Logical positions let in-flight slices straddle the wrap point. Their
    // physical positions are the offsets modulo the capacity.
    read: vk::DeviceSize,
    write: vk::DeviceSize,
    frame_ends: [Option<vk::DeviceSize>; MAX_FRAMES_IN_FLIGHT],
}

impl RingAllocator {
    fn new(capacity: vk::DeviceSize) -> Self {
        debug_assert!(capacity.is_power_of_two());
        Self {
            capacity,
            read: 0,
            write: 0,
            frame_ends: [None; MAX_FRAMES_IN_FLIGHT],
        }
    }

    fn reserve(
        &mut self,
        slot: usize,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
    ) -> Option<vk::DeviceSize> {
        debug_assert!(alignment.is_power_of_two() && alignment <= self.capacity);
        if size == 0 || size > self.capacity {
            return None;
        }

        let mask = self.capacity - 1;
        let mut start = (self.write + alignment - 1) & !(alignment - 1);
        let offset = start & mask;
        if offset + size > self.capacity {
            start += self.capacity - offset;
        }
        let end = start + size;
        // An empty ring can skip the entire tail on wrap without spending any
        // space on padding. When busy, count padding until it reaches the head.
        let read = if self.read == self.write {
            start
        } else {
            self.read
        };
        if end - read > self.capacity {
            return None;
        }

        self.read = read;
        self.write = end;
        self.frame_ends[slot] = Some(end);
        Some(start & mask)
    }

    fn reclaim(&mut self, slot: usize) {
        // Allocations and submissions follow the same order on one graphics
        // queue. Completion of a later range also retires older ranges.
        if let Some(end) = self.frame_ends[slot].take() {
            self.read = self.read.max(end);
        }
        // Shift every logical cursor back by whole turns to bound the counters
        // while keeping their physical buffer offsets unchanged.
        let completed_cycles = self.read & !(self.capacity - 1);
        if completed_cycles != 0 {
            self.read -= completed_cycles;
            self.write -= completed_cycles;
            for end in &mut self.frame_ends {
                *end = end.and_then(|end| end.checked_sub(completed_cycles));
            }
        }
    }
}
