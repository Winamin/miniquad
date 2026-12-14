use crate::graphics::{QuadStreams, QuadVector};
use ash::vk;
use std::convert::TryFrom;

use super::{quad_ring, VulkanContext, MAX_FRAMES_IN_FLIGHT, QUAD_STORAGE_BINDINGS};

/// A frozen upload, valid only for the frame in which it was created.
#[derive(Clone, Copy)]
pub struct QuadFrame {
    storage: [Option<vk::DescriptorBufferInfo>; 4],
    uniform: vk::DescriptorBufferInfo,
    epoch: u64,
    count: usize,
}

pub(super) struct FrameConstants {
    bits: [u32; 32],
    binding: vk::DescriptorBufferInfo,
}

impl VulkanContext {
    fn create_quad_ring(&mut self) -> Result<(), vk::Result> {
        let mut limits = vk::PhysicalDeviceMaintenance4Properties::default();
        let mut properties = vk::PhysicalDeviceProperties2::builder().push_next(&mut limits);
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical_device, &mut properties);
        }
        if limits.max_buffer_size < quad_ring::STREAM_CAPACITY {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }

        let ring = quad_ring::QuadStreamRing::new(&self.device, &self.memory_properties)?;
        if ring.mapped[0].is_none() {
            let info = vk::CommandBufferAllocateInfo::builder()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
            match unsafe { self.device.allocate_command_buffers(&info) } {
                Ok(commands) => self.quad_upload_commands.copy_from_slice(&commands),
                Err(error) => {
                    unsafe { ring.destroy(&self.device) };
                    return Err(error);
                }
            }
        }
        self.quad_ring = Some(ring);
        Ok(())
    }

    /// Upload all four streams once before recording any of their draws.
    /// Projection and Model are copied once per distinct frame constant block;
    /// the common chart path has one block per frame. A changed camera/model in
    /// the same frame gets its own immutable block.
    /// Batches must total `count` quads; each texture slot replaces its objects'
    /// second word while the source streams remain unchanged.
    pub fn upload_quad_streams<'a>(
        &mut self,
        count: usize,
        batches: impl Iterator<Item = (u32, &'a QuadStreams)>,
        matrices: &[[f32; 16]; 2],
    ) -> QuadFrame {
        assert!(self.frame_active && count > 0);
        let size = u64::try_from(count).unwrap().checked_mul(16).unwrap();
        assert!(size <= self.max_storage_range);
        let alignment = self.storage_alignment.max(16);
        let stride = (size + alignment - 1) & !(alignment - 1);
        let total = stride.checked_mul(4).unwrap();

        if !self.quad_ring_attempted {
            self.quad_ring_attempted = true;
            if let Err(error) = self.create_quad_ring() {
                crate::warn!("Vulkan quad stream ring unavailable: {}", error);
            }
        }
        let slot = self.current_frame;
        let resident = self.quad_ring.as_mut().and_then(|ring| {
            let offset = ring.reserve(slot, size, alignment.max(64))?;
            Some((ring.buffers, offset, ring.mapped))
        });
        let destinations;
        let mut transfer = None;
        let (buffers, offsets) = match resident {
            Some((buffers, offset, mappings)) if mappings[0].is_some() => {
                destinations =
                    mappings.map(|mapped| unsafe { mapped.unwrap().as_ptr().add(offset as usize) });
                (buffers, [offset; 4])
            }
            resident => {
                let (staging, src, mapped) = self.allocate_stream(total, alignment);
                destinations = std::array::from_fn(|i| unsafe { mapped.add(i * stride as usize) });
                if let Some((buffers, offset, _)) = resident {
                    transfer = Some((staging, src, buffers, offset));
                    (buffers, [offset; 4])
                } else {
                    (
                        [staging; 4],
                        std::array::from_fn(|i| src + i as u64 * stride),
                    )
                }
            }
        };
        let storage = std::array::from_fn(|i| {
            Some(vk::DescriptorBufferInfo {
                buffer: buffers[i],
                offset: offsets[i],
                range: size,
            })
        });
        let mut first = 0;
        for (texture, streams) in batches {
            let length = streams.len();
            assert!(length <= count - first);
            assert_eq!(streams.corners01.len(), length);
            assert_eq!(streams.corners23.len(), length);
            assert_eq!(streams.uv.len(), length);
            let sources = [
                streams.corners01.as_ptr(),
                streams.corners23.as_ptr(),
                streams.uv.as_ptr(),
            ];
            for i in 0..3 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        sources[i],
                        destinations[i].cast::<QuadVector<f32>>().add(first),
                        length,
                    );
                }
            }
            let objects = unsafe { destinations[3].cast::<QuadVector<u32>>().add(first) };
            for (index, mut object) in streams.objects.iter().copied().enumerate() {
                object.0[1] = texture;
                unsafe { objects.add(index).write(object) };
            }
            first += length;
        }
        assert_eq!(first, count);
        if let Some((staging, src, buffers, offset)) = transfer {
            let command = self.quad_upload_commands[slot];
            if !self.quad_upload_recording {
                self.restart_command_buffer(command);
                self.quad_upload_recording = true;
            }
            for i in 0..4 {
                let copy = vk::BufferCopy {
                    src_offset: src + i as u64 * stride,
                    dst_offset: offset,
                    size,
                };
                unsafe {
                    self.device
                        .cmd_copy_buffer(command, staging, buffers[i], &[copy])
                };
            }
            self.cmd_dirty = true;
        }
        let bits = std::array::from_fn(|i| matrices[i / 16][i % 16].to_bits());
        let uniform =
            if let Some(entry) = self.quad_constants.iter().find(|entry| entry.bits == bits) {
                entry.binding
            } else {
                let constants_size = std::mem::size_of_val(matrices);
                let offset = self.allocate_uniforms(constants_size as u64);
                let arena = &self.uniform_arenas[slot];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        matrices.as_ptr().cast::<u8>(),
                        arena.mapped.add(offset as usize),
                        constants_size,
                    )
                };
                let binding = vk::DescriptorBufferInfo {
                    buffer: arena.buffer,
                    offset,
                    range: constants_size as u64,
                };
                self.quad_constants.push(FrameConstants { bits, binding });
                binding
            };
        QuadFrame {
            storage,
            uniform,
            epoch: self.quad_epoch,
            count,
        }
    }

    /// Select an immutable upload and pass its first quad through baseVertex.
    /// The index buffer remains local to each draw, with no per-draw uniform or
    /// storage reservation. The shader uses gl_VertexIndex / 4 as its SoA index.
    pub fn draw_quad_streams(&mut self, frame: &QuadFrame, first: usize, count: usize) {
        assert_eq!(
            frame.epoch, self.quad_epoch,
            "Quad upload belongs to an earlier frame"
        );
        assert!(first
            .checked_add(count)
            .is_some_and(|end| end <= frame.count));
        assert!(
            self.shaders[self.pipelines[self.cur_pipeline.expect("Unset quad pipeline").0].shader]
                .quad_streams
        );
        self.pending.vertex_storage = frame.storage;
        self.pending.frame_uniform = Some(frame.uniform);
        self.draw_with_vertex_offset(
            0,
            i32::try_from(count.checked_mul(6).unwrap()).unwrap(),
            1,
            i32::try_from(first.checked_mul(4).unwrap()).unwrap(),
        );
    }
}

const _: () = assert!(QUAD_STORAGE_BINDINGS.len() == 4);
