use ash::{vk, Device};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc, Arc, Mutex,
};

/// Reuse recording threads only while their primary queue has no work.
/// A helper checks again between fixed-size CPU chunks and never enters a
/// command pool. No additional threads or CPU affinity are introduced.
#[derive(Clone)]
pub struct IdleRecordingWorkers {
    pool: Arc<rayon::ThreadPool>,
    recording: Arc<AtomicUsize>,
    helpers: Arc<AtomicUsize>,
}

struct HelperLease<'a>(&'a AtomicUsize);
impl Drop for HelperLease<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl IdleRecordingWorkers {
    pub fn assist<R>(
        &self,
        limit: usize,
        work: impl Fn() -> bool + Sync,
        owner: impl FnOnce() -> R,
    ) -> R {
        if limit == 0 || self.recording.load(Ordering::Acquire) != 0 {
            return owner();
        }
        self.pool.in_place_scope(|scope| {
            let work = &work;
            for _ in 0..limit {
                if self
                    .helpers
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |active| {
                        (active < self.pool.current_num_threads()).then_some(active + 1)
                    })
                    .is_err()
                {
                    break;
                }
                let lease = HelperLease(&self.helpers);
                scope.spawn(move |_| {
                    let _lease = lease;
                    while self.recording.load(Ordering::Acquire) == 0 && work() {}
                });
            }
            owner()
        })
    }
}

use super::{
    create_descriptor_pool, IMAGE_BINDING_BASE, MAX_FRAMES_IN_FLIGHT, QUAD_STORAGE_BINDINGS,
    UNIFORM_BINDING,
};
use crate::graphics::MAX_SHADERSTAGE_IMAGES;

pub(crate) struct RecordedDraw {
    pub pipeline: vk::Pipeline,
    pub pipeline_layout: vk::PipelineLayout,
    pub descriptor_layout: vk::DescriptorSetLayout,
    pub uniform: Option<vk::DescriptorBufferInfo>,
    pub uniform_offset: Option<u32>,
    pub vertex_storage: [Option<vk::DescriptorBufferInfo>; 4],
    pub texture_layout: vk::DescriptorSetLayout,
    pub quad_streams: bool,
    pub images: SmallVec<[vk::DescriptorImageInfo; MAX_SHADERSTAGE_IMAGES]>,
    pub viewport: vk::Viewport,
    pub scissor: vk::Rect2D,
    pub index_buffer: vk::Buffer,
    pub index_offset: vk::DeviceSize,
    pub index_type: vk::IndexType,
    pub vertex_buffers: SmallVec<[vk::Buffer; 1]>,
    pub vertex_offsets: SmallVec<[vk::DeviceSize; 1]>,
    pub first_index: u32,
    pub index_count: u32,
    pub instance_count: u32,
    pub vertex_offset: i32,
}

type StorageKey = (vk::Buffer, vk::DeviceSize, vk::DeviceSize);
type ImageKey = (vk::Sampler, vk::ImageView, vk::ImageLayout);

impl RecordedDraw {
    fn storage_keys(&self) -> [Option<StorageKey>; 4] {
        self.vertex_storage
            .map(|info| info.map(|info| (info.buffer, info.offset, info.range)))
    }

    pub(super) fn update_descriptors(&self, device: &Device, set: vk::DescriptorSet) {
        unsafe { device.update_descriptor_sets(&descriptor_writes(self, set), &[]) };
    }

    fn image_writes(
        &self,
        set: vk::DescriptorSet,
    ) -> impl Iterator<Item = vk::WriteDescriptorSet> + '_ {
        self.images.iter().enumerate().map(move |(slot, info)| {
            vk::WriteDescriptorSet::builder()
                .dst_set(set)
                .dst_binding(IMAGE_BINDING_BASE + slot as u32)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(info))
                .build()
        })
    }

    pub(super) fn update_texture_descriptors(&self, device: &Device, set: vk::DescriptorSet) {
        let writes: SmallVec<[vk::WriteDescriptorSet; MAX_SHADERSTAGE_IMAGES]> =
            self.image_writes(set).collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    pub(super) fn record_after(
        &self,
        device: &Device,
        command: vk::CommandBuffer,
        set: vk::DescriptorSet,
        textures: Option<vk::DescriptorSet>,
        previous: Option<(&Self, vk::DescriptorSet, Option<vk::DescriptorSet>)>,
    ) {
        let previous = previous.filter(|(draw, _, _)| draw.pipeline == self.pipeline);
        let previous_draw = previous.map(|(draw, _, _)| draw);
        unsafe {
            if previous_draw.is_none() {
                device.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            }
            if previous_draw.map_or(true, |draw| {
                viewport_bits(draw.viewport) != viewport_bits(self.viewport)
            }) {
                device.cmd_set_viewport(command, 0, std::slice::from_ref(&self.viewport));
            }
            if previous_draw.map_or(true, |draw| draw.scissor != self.scissor) {
                device.cmd_set_scissor(command, 0, std::slice::from_ref(&self.scissor));
            }
            if previous.map_or(true, |(draw, old_set, _)| {
                old_set != set || draw.uniform_offset != self.uniform_offset
            }) {
                device.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout,
                    0,
                    &[set],
                    self.uniform_offset.as_slice(),
                );
            }
            if let Some(textures) = textures {
                if previous.map_or(true, |(_, _, old)| old != Some(textures)) {
                    device.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        1,
                        &[textures],
                        &[],
                    );
                }
            }
            if previous_draw.map_or(true, |draw| {
                draw.index_offset != self.index_offset
                    || draw.index_buffer != self.index_buffer
                    || draw.index_type != self.index_type
            }) {
                device.cmd_bind_index_buffer(
                    command,
                    self.index_buffer,
                    self.index_offset,
                    self.index_type,
                );
            }
            if !self.vertex_buffers.is_empty()
                && previous_draw.map_or(true, |draw| {
                    draw.vertex_offsets != self.vertex_offsets
                        || draw.vertex_buffers != self.vertex_buffers
                })
            {
                device.cmd_bind_vertex_buffers(
                    command,
                    0,
                    &self.vertex_buffers,
                    &self.vertex_offsets,
                );
            }
            device.cmd_draw_indexed(
                command,
                self.index_count,
                self.instance_count,
                self.first_index,
                self.vertex_offset,
                0,
            );
        }
    }
}

fn viewport_bits(viewport: vk::Viewport) -> [u32; 6] {
    [
        viewport.x,
        viewport.y,
        viewport.width,
        viewport.height,
        viewport.min_depth,
        viewport.max_depth,
    ]
    .map(f32::to_bits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderingContents {
    Inline,
    Secondary,
}

impl RenderingContents {
    fn flags(self) -> vk::RenderingFlags {
        match self {
            Self::Inline => vk::RenderingFlags::empty(),
            Self::Secondary => vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS,
        }
    }
}

enum PrimaryCommand {
    Begin {
        area: vk::Rect2D,
        color: Vec<vk::RenderingAttachmentInfo>,
        depth: Option<vk::RenderingAttachmentInfo>,
        contents: Option<RenderingContents>,
    },
    End,
    Barrier {
        src: vk::PipelineStageFlags,
        dst: vk::PipelineStageFlags,
        image: vk::ImageMemoryBarrier,
    },
    Draw(usize),
}

struct RecordedBatch {
    data: Option<BatchData>,
    contents: RenderingContents,
}

#[derive(Default)]
struct BatchData {
    draws: Vec<RecordedDraw>,
    commands: Vec<vk::CommandBuffer>,
    color: Vec<vk::Format>,
    depth: Option<vk::Format>,
    samples: u32,
}

type RecordingWave = Vec<(usize, BatchData)>;
type RecordingResult = std::thread::Result<RecordingWave>;

// A descriptor set is immutable after its first update. Uniform contents may
// vary through dynamic offsets without allocating or updating the set again.
#[derive(Default)]
pub(super) struct DescriptorCache {
    pub(super) set: vk::DescriptorSet,
    layout: vk::DescriptorSetLayout,
    uniform: Option<(vk::Buffer, vk::DeviceSize, vk::DeviceSize)>,
    storage: [Option<StorageKey>; 4],
    images: Vec<ImageKey>,
}

pub(super) struct TextureDescriptors {
    pub(super) set: vk::DescriptorSet,
    layout: vk::DescriptorSetLayout,
    images: SmallVec<[ImageKey; MAX_SHADERSTAGE_IMAGES]>,
}

impl TextureDescriptors {
    pub(super) fn new(draw: &RecordedDraw, set: vk::DescriptorSet) -> Self {
        Self {
            set,
            layout: draw.texture_layout,
            images: draw
                .images
                .iter()
                .map(|i| (i.sampler, i.image_view, i.image_layout))
                .collect(),
        }
    }

    pub(super) fn matches(&self, draw: &RecordedDraw) -> bool {
        self.layout == draw.texture_layout
            && self.images.iter().copied().eq(draw
                .images
                .iter()
                .map(|i| (i.sampler, i.image_view, i.image_layout)))
    }
}

impl DescriptorCache {
    pub(super) fn invalidate(&mut self) {
        self.set = vk::DescriptorSet::null();
    }

    pub(super) fn matches(&self, draw: &RecordedDraw) -> bool {
        self.set != vk::DescriptorSet::null()
            && self.layout == draw.descriptor_layout
            && self.uniform
                == draw
                    .uniform
                    .map(|info| (info.buffer, info.offset, info.range))
            && self.storage == draw.storage_keys()
            && (draw.quad_streams
                || self.images.iter().copied().eq(draw
                    .images
                    .iter()
                    .map(|info| (info.sampler, info.image_view, info.image_layout))))
    }

    pub(super) fn remember(&mut self, draw: &RecordedDraw, set: vk::DescriptorSet) {
        self.set = set;
        self.layout = draw.descriptor_layout;
        self.uniform = draw
            .uniform
            .map(|info| (info.buffer, info.offset, info.range));
        self.storage = draw.storage_keys();
        self.images.clear();
        if !draw.quad_streams {
            self.images.extend(
                draw.images
                    .iter()
                    .map(|info| (info.sampler, info.image_view, info.image_layout)),
            );
        }
    }
}

fn descriptor_writes(
    draw: &RecordedDraw,
    set: vk::DescriptorSet,
) -> SmallVec<[vk::WriteDescriptorSet; MAX_SHADERSTAGE_IMAGES + 5]> {
    let mut writes = SmallVec::new();
    if let Some(info) = &draw.uniform {
        writes.push(
            vk::WriteDescriptorSet::builder()
                .dst_set(set)
                .dst_binding(UNIFORM_BINDING)
                .descriptor_type(if draw.quad_streams {
                    vk::DescriptorType::UNIFORM_BUFFER
                } else {
                    vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                })
                .buffer_info(std::slice::from_ref(info))
                .build(),
        );
    }
    for (binding, storage) in QUAD_STORAGE_BINDINGS
        .iter()
        .copied()
        .zip(&draw.vertex_storage)
    {
        if let Some(info) = storage {
            writes.push(
                vk::WriteDescriptorSet::builder()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
                    .build(),
            );
        }
    }
    if !draw.quad_streams {
        writes.extend(draw.image_writes(set));
    }
    writes
}

struct RecordingFrame {
    command_pool: vk::CommandPool,
    command_buffers: Vec<vk::CommandBuffer>,
    used: usize,
    descriptor_pools: Vec<vk::DescriptorPool>,
    descriptor_pool: usize,
    descriptors_used: bool,
    descriptor_cache: DescriptorCache,
    texture_cache: Vec<TextureDescriptors>,
}

impl RecordingFrame {
    fn new(device: &Device, family: u32) -> Self {
        let command_pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::builder()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                    None,
                )
                .expect("Failed to create a recording command pool")
        };
        Self {
            command_pool,
            command_buffers: Vec::new(),
            used: 0,
            descriptor_pools: Vec::new(),
            descriptor_pool: 0,
            descriptors_used: false,
            descriptor_cache: DescriptorCache::default(),
            texture_cache: Vec::new(),
        }
    }

    fn reset(&mut self, device: &Device) {
        if self.used == 0 && !self.descriptors_used {
            return;
        }
        unsafe {
            if self.used != 0 {
                device
                    .reset_command_pool(self.command_pool, vk::CommandPoolResetFlags::empty())
                    .expect("Failed to reset a recording command pool");
            }
            if self.descriptors_used {
                for &pool in &self.descriptor_pools {
                    device
                        .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
                        .expect("Failed to reset a recording descriptor pool");
                }
            }
        }
        self.used = 0;
        self.descriptor_pool = 0;
        self.descriptors_used = false;
        self.descriptor_cache.invalidate();
        self.texture_cache.clear();
    }

    fn command_buffer(&mut self, device: &Device) -> vk::CommandBuffer {
        if self.used == self.command_buffers.len() {
            let info = vk::CommandBufferAllocateInfo::builder()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::SECONDARY)
                .command_buffer_count(1);
            let command_buffer = unsafe {
                device
                    .allocate_command_buffers(&info)
                    .expect("Failed to allocate a secondary command buffer")[0]
            };
            self.command_buffers.push(command_buffer);
        }
        let command_buffer = self.command_buffers[self.used];
        self.used += 1;
        command_buffer
    }

    fn descriptor_set(
        &mut self,
        device: &Device,
        layout: vk::DescriptorSetLayout,
    ) -> vk::DescriptorSet {
        loop {
            if self.descriptor_pool == self.descriptor_pools.len() {
                self.descriptor_pools.push(create_descriptor_pool(
                    device,
                    512,
                    vk::DescriptorPoolCreateFlags::empty(),
                ));
            }
            let info = vk::DescriptorSetAllocateInfo::builder()
                .descriptor_pool(self.descriptor_pools[self.descriptor_pool])
                .set_layouts(std::slice::from_ref(&layout));
            match unsafe { device.allocate_descriptor_sets(&info) } {
                Ok(sets) => {
                    self.descriptors_used = true;
                    return sets[0];
                }
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY)
                | Err(vk::Result::ERROR_FRAGMENTED_POOL) => self.descriptor_pool += 1,
                Err(error) => panic!("Failed to allocate a recording descriptor set: {:?}", error),
            }
        }
    }

    fn record(
        &mut self,
        device: &Device,
        draws: &[RecordedDraw],
        color: &[vk::Format],
        depth: Option<vk::Format>,
        samples: u32,
    ) -> vk::CommandBuffer {
        #[cfg(feature = "tracy")]
        let _span = crate::tracy::span(crate::tracy::span_location!("Vulkan::record_secondary"));
        let command_buffer = self.command_buffer(device);
        let formats = color;
        let mut rendering = vk::CommandBufferInheritanceRenderingInfo::builder()
            .color_attachment_formats(&formats)
            .depth_attachment_format(depth.unwrap_or(vk::Format::UNDEFINED))
            .rasterization_samples(vk::SampleCountFlags::from_raw(samples));
        let inheritance = vk::CommandBufferInheritanceInfo::builder().push_next(&mut rendering);
        let info = vk::CommandBufferBeginInfo::builder()
            .flags(
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
            )
            .inheritance_info(&inheritance);
        unsafe {
            device
                .begin_command_buffer(command_buffer, &info)
                .expect("Failed to begin a secondary command buffer");
        }
        self.record_draws(device, command_buffer, draws);
        unsafe {
            device
                .end_command_buffer(command_buffer)
                .expect("Failed to end a secondary command buffer");
        }
        command_buffer
    }

    fn record_draws(
        &mut self,
        device: &Device,
        command_buffer: vk::CommandBuffer,
        draws: &[RecordedDraw],
    ) {
        // A batch can start a new command buffer or follow secondary commands in the primary.
        let mut previous = None;
        for draw in draws {
            let set = self.descriptors(device, draw);
            let textures = self.texture_descriptors(device, draw);
            draw.record_after(device, command_buffer, set, textures, previous);
            previous = Some((draw, set, textures));
        }
    }

    fn descriptors(&mut self, device: &Device, draw: &RecordedDraw) -> vk::DescriptorSet {
        if self.descriptor_cache.matches(draw) {
            return self.descriptor_cache.set;
        }
        let set = self.descriptor_set(device, draw.descriptor_layout);
        draw.update_descriptors(device, set);
        self.descriptor_cache.remember(draw, set);
        set
    }

    fn texture_descriptors(
        &mut self,
        device: &Device,
        draw: &RecordedDraw,
    ) -> Option<vk::DescriptorSet> {
        if !draw.quad_streams {
            return None;
        }
        if let Some(entry) = self.texture_cache.iter().find(|entry| entry.matches(draw)) {
            return Some(entry.set);
        }
        let set = self.descriptor_set(device, draw.texture_layout);
        draw.update_texture_descriptors(device, set);
        self.texture_cache.push(TextureDescriptors::new(draw, set));
        Some(set)
    }

    fn destroy(self, device: &Device) {
        unsafe {
            for pool in self.descriptor_pools {
                device.destroy_descriptor_pool(pool, None);
            }
            device.destroy_command_pool(self.command_pool, None);
        }
    }
}

pub(crate) struct CommandRecorder {
    pool: Option<Arc<rayon::ThreadPool>>,
    active_recording: Arc<AtomicUsize>,
    active_helpers: Arc<AtomicUsize>,
    #[cfg(feature = "tracy")]
    tracy_registered: bool,
    workers: Arc<Vec<Mutex<Vec<RecordingFrame>>>>,
    pub draws: Vec<RecordedDraw>,
    batches: Vec<RecordedBatch>,
    batch_count: usize,
    prepared_batches: usize,
    draw_count: usize,
    queued_draws: usize,
    spare: Vec<RecordingWave>,
    pending: usize,
    completed: mpsc::Receiver<RecordingResult>,
    sender: mpsc::Sender<RecordingResult>,
    primary: Vec<PrimaryCommand>,
    planned_commands: usize,
    rendering_contents: Option<RenderingContents>,
}

fn recording_chunk_size(draws: usize, workers: usize) -> usize {
    draws.div_ceil(workers * 4).max(16)
}

impl CommandRecorder {
    pub fn new(device: &Device, family: u32, available_threads: usize) -> Self {
        let threads = available_threads;
        let pool = if threads > 1 {
            Some(Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|id| format!("vulkan-record-{id}"))
                    .start_handler(|id| {
                        #[cfg(feature = "tracy")]
                        crate::tracy::register_thread(&format!("vulkan-record-{id}"));
                        #[cfg(not(feature = "tracy"))]
                        let _ = id;
                    })
                    .build()
                    .expect("Failed to create the Vulkan recording pool"),
            ))
        } else {
            None
        };
        let workers = (0..if pool.is_some() { threads } else { 0 })
            .map(|_| {
                Mutex::new(
                    (0..MAX_FRAMES_IN_FLIGHT)
                        .map(|_| RecordingFrame::new(device, family))
                        .collect(),
                )
            })
            .collect();
        let (sender, completed) = mpsc::channel();
        Self {
            pool,
            active_recording: Arc::new(AtomicUsize::new(0)),
            active_helpers: Arc::new(AtomicUsize::new(0)),
            #[cfg(feature = "tracy")]
            tracy_registered: false,
            workers: Arc::new(workers),
            draws: Vec::new(),
            batches: Vec::new(),
            batch_count: 0,
            prepared_batches: 0,
            draw_count: 0,
            queued_draws: 0,
            spare: Vec::new(),
            pending: 0,
            completed,
            sender,
            primary: Vec::new(),
            planned_commands: 0,
            rendering_contents: None,
        }
    }

    pub fn enabled(&self) -> bool {
        self.pool.is_some()
    }

    pub fn idle_workers(&self) -> Option<IdleRecordingWorkers> {
        Some(IdleRecordingWorkers {
            pool: Arc::clone(self.pool.as_ref()?),
            recording: Arc::clone(&self.active_recording),
            helpers: Arc::clone(&self.active_helpers),
        })
    }

    pub fn reset(&mut self, device: &Device, slot: usize) {
        self.finish_pending();
        for worker in self.workers.iter() {
            worker.lock().unwrap()[slot].reset(device);
        }
    }

    pub fn begin(
        &mut self,
        area: vk::Rect2D,
        color: Vec<vk::RenderingAttachmentInfo>,
        depth: Option<vk::RenderingAttachmentInfo>,
    ) {
        self.primary.push(PrimaryCommand::Begin {
            area,
            color,
            depth,
            contents: None,
        });
    }

    pub fn end(&mut self) {
        self.primary.push(PrimaryCommand::End);
    }

    pub fn barrier(
        &mut self,
        src: vk::PipelineStageFlags,
        dst: vk::PipelineStageFlags,
        image: vk::ImageMemoryBarrier,
    ) {
        self.primary
            .push(PrimaryCommand::Barrier { src, dst, image });
    }

    pub fn batch(
        &mut self,
        device: &Device,
        slot: usize,
        color: &[vk::Format],
        depth: Option<vk::Format>,
        samples: u32,
    ) {
        if self.draws.is_empty() {
            return;
        }
        if self.batch_count == self.batches.len() {
            self.batches.push(RecordedBatch {
                data: Some(BatchData::default()),
                contents: RenderingContents::Inline,
            });
        }
        let batch = self.batches[self.batch_count].data.as_mut().unwrap();
        std::mem::swap(&mut batch.draws, &mut self.draws);
        batch.commands.clear();
        batch.color.clear();
        batch.color.extend_from_slice(color);
        batch.depth = depth;
        batch.samples = samples;
        self.draw_count += batch.draws.len();
        self.queued_draws += batch.draws.len();
        self.primary.push(PrimaryCommand::Draw(self.batch_count));
        self.batch_count += 1;
        if self.queued_draws > 16 {
            self.plan_rendering_contents(RenderingContents::Secondary);
            self.start_recording(device, slot);
        }
    }

    // Resolve each command once. A scope can span flushes, but the mode chosen
    // by its first plan remains fixed until vkCmdEndRendering.
    fn plan_rendering_contents(&mut self, preferred: RenderingContents) {
        for command in &mut self.primary[self.planned_commands..] {
            match command {
                PrimaryCommand::Begin { contents, .. } => {
                    *contents = Some(preferred);
                    self.rendering_contents = Some(preferred);
                }
                PrimaryCommand::End => self.rendering_contents = None,
                PrimaryCommand::Draw(id) => {
                    self.batches[*id].contents = self
                        .rendering_contents
                        .expect("Drawing outside a rendering scope");
                }
                PrimaryCommand::Barrier { .. } => {}
            }
        }
        self.planned_commands = self.primary.len();
    }

    fn start_recording(&mut self, device: &Device, slot: usize) {
        let mut wave = self.spare.pop().unwrap_or_default();
        let mut draws = 0;
        for id in self.prepared_batches..self.batch_count {
            let batch = &mut self.batches[id];
            if batch.contents != RenderingContents::Secondary {
                continue;
            }
            let data = batch.data.take().unwrap();
            draws += data.draws.len();
            wave.push((id, data));
        }
        self.prepared_batches = self.batch_count;
        self.queued_draws = 0;
        if wave.is_empty() {
            self.spare.push(wave);
            return;
        }
        if draws <= 16 {
            // A small tail costs less to record directly than to wake a worker.
            // Earlier, larger waves continue recording concurrently.
            self.active_recording.fetch_add(1, Ordering::AcqRel);
            let _recording = HelperLease(&self.active_recording);
            let mut worker = self.workers[0].lock().unwrap();
            for (id, mut data) in wave.drain(..) {
                data.commands.push(worker[slot].record(
                    device,
                    &data.draws,
                    &data.color,
                    data.depth,
                    data.samples,
                ));
                self.batches[id].data = Some(data);
            }
            self.spare.push(wave);
            return;
        }
        let workers = Arc::clone(&self.workers);
        let device = device.clone();
        let sender = self.sender.clone();
        let recording = Arc::clone(&self.active_recording);
        recording.fetch_add(1, Ordering::AcqRel);
        self.pending += 1;
        // The job owns all draw metadata until completion. Each pool thread
        // exclusively records into its own command/descriptor pools.
        self.pool.as_ref().unwrap().spawn(move || {
            let _recording = HelperLease(&recording);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                wave.par_iter_mut().for_each(|(_, data)| {
                    let size = recording_chunk_size(data.draws.len(), workers.len());
                    data.commands
                        .resize(data.draws.len().div_ceil(size), vk::CommandBuffer::null());
                    let BatchData {
                        draws,
                        commands,
                        color,
                        depth,
                        samples,
                    } = data;
                    draws
                        .par_chunks(size)
                        .zip(commands.par_iter_mut())
                        .for_each(|(draws, command)| {
                            let id = rayon::current_thread_index().unwrap();
                            let mut worker = workers[id].lock().unwrap();
                            *command = worker[slot].record(&device, draws, color, *depth, *samples);
                        });
                });
            }));
            // Always return a completion, including a worker panic.
            let _ = sender.send(result.map(|()| wave));
        });
    }

    fn finish_pending(&mut self) {
        while self.pending != 0 {
            self.pending -= 1;
            match self
                .completed
                .recv()
                .expect("Vulkan recording worker disconnected")
            {
                Ok(mut wave) => {
                    for (id, data) in wave.drain(..) {
                        self.batches[id].data = Some(data);
                    }
                    self.spare.push(wave);
                }
                Err(error) => std::panic::resume_unwind(error),
            }
        }
    }

    pub fn execute(&mut self, device: &Device, primary: vk::CommandBuffer, slot: usize) {
        #[cfg(feature = "tracy")]
        let _span = crate::tracy::span_with_callstack(crate::tracy::span_location!(
            "Vulkan::record_execute"
        ));
        #[cfg(feature = "tracy")]
        {
            let connected = tracy_client::Client::is_connected();
            if connected && !self.tracy_registered {
                // On-demand capture may connect after worker startup. Register
                // every worker once, including workers with no recording jobs.
                if let Some(pool) = &self.pool {
                    pool.broadcast(|context| {
                        crate::tracy::register_thread(&format!("vulkan-record-{}", context.index()))
                    });
                }
                self.tracy_registered = true;
            } else if !connected {
                self.tracy_registered = false;
            }
        }
        if self.primary.is_empty() {
            return;
        }
        let preferred = if self.draw_count <= 16 {
            RenderingContents::Inline
        } else {
            RenderingContents::Secondary
        };
        self.plan_rendering_contents(preferred);
        self.start_recording(device, slot);
        self.finish_pending();
        for command in self.primary.drain(..) {
            unsafe {
                match command {
                    PrimaryCommand::Begin {
                        area,
                        color,
                        depth,
                        contents,
                    } => {
                        let info = vk::RenderingInfo::builder()
                            .flags(contents.unwrap().flags())
                            .render_area(area)
                            .layer_count(1)
                            .color_attachments(&color);
                        let info = if let Some(depth) = &depth {
                            info.depth_attachment(depth)
                        } else {
                            info
                        };
                        device.cmd_begin_rendering(primary, &info);
                    }
                    PrimaryCommand::End => device.cmd_end_rendering(primary),
                    PrimaryCommand::Barrier { src, dst, image } => device.cmd_pipeline_barrier(
                        primary,
                        src,
                        dst,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[image],
                    ),
                    PrimaryCommand::Draw(id) => {
                        let batch = &self.batches[id];
                        let data = batch.data.as_ref().unwrap();
                        match batch.contents {
                            RenderingContents::Inline => {
                                self.active_recording.fetch_add(1, Ordering::AcqRel);
                                let _recording = HelperLease(&self.active_recording);
                                self.workers[0].lock().unwrap()[slot].record_draws(
                                    device,
                                    primary,
                                    &data.draws,
                                );
                            }
                            RenderingContents::Secondary => {
                                device.cmd_execute_commands(primary, &data.commands)
                            }
                        }
                    }
                }
            }
        }
        for batch in &mut self.batches[..self.batch_count] {
            batch.data.as_mut().unwrap().draws.clear();
        }
        self.batch_count = 0;
        self.prepared_batches = 0;
        self.planned_commands = 0;
        self.draw_count = 0;
    }

    pub fn destroy(&mut self, device: &Device) {
        self.finish_pending();
        for worker in self.workers.iter() {
            for frame in worker.lock().unwrap().drain(..) {
                frame.destroy(device);
            }
        }
        self.pool.take();
        self.draws.clear();
        self.batches.clear();
        self.batch_count = 0;
        self.draw_count = 0;
        self.primary.clear();
        self.rendering_contents = None;
    }
}
