//! Bringing a run's inputs and parameters to the device and binding
//! them: what is uploaded, what stays resident, and the extent a run
//! covers and writes.

use super::*;

/// The most words written to the device from one copy of them as bytes:
/// a large Field goes up in pieces, never copied whole.
const WRITE_WORDS: usize = 1 << 18;

/// Upload scratch capacity kept warm between dispatches (`256 KiB`).
const KEPT_UPLOAD_BYTES: usize = 256 * 1024;

/// Reusable staging buffers owned by [`GpuBackend`] and used under
/// [`GpuBackend::lock`].
#[derive(Default)]
pub(crate) struct StageScratch {
    context: Vec<u8>,
    params: Vec<u8>,
    words: Vec<u32>,
    upload: Vec<u8>,
}

impl WgpuBackend {
    /// Writes `words` to `buffer` from word `at` on, queued for the next
    /// submission; the queue copies each piece as it is written.
    pub(crate) fn write_words(&self, buffer: &wgpu::Buffer, at: usize, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        let mut scratch = self
            .staging
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (k, piece) in words.chunks(WRITE_WORDS).enumerate() {
            let byte_len = piece.len() * 4;
            scratch.upload.resize(byte_len, 0);
            for (dst, &word) in scratch.upload.as_chunks_mut::<4>().0.iter_mut().zip(piece) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            self.uploaded
                .fetch_add(byte_len as u64, std::sync::atomic::Ordering::Relaxed);
            let offset = (at + k * WRITE_WORDS) as u64 * 4;
            self.queue.write_buffer(buffer, offset, &scratch.upload);
        }
        if scratch.upload.capacity() > KEPT_UPLOAD_BYTES {
            scratch.upload = Vec::new();
        }
    }
}

fn fill_param_bytes(params: &[Value], words: &mut Vec<u32>, bytes: &mut Vec<u8>) {
    // Each parameter's words from a `vec4<u32>` slot of its own, as many
    // slots as they fill (`wgsl::param_slots`).
    bytes.clear();
    bytes.reserve(params.len().max(1) * 16);
    for value in params {
        words.clear();
        value.push_words(words);
        let padded = words.len().div_ceil(4).max(1) * 4;
        words.resize(padded, 0);
        for &word in words.iter() {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    if bytes.is_empty() {
        bytes.resize(16, 0);
    }
}

#[allow(dead_code)]
pub(crate) fn param_bytes(params: &[Value]) -> Vec<u8> {
    let mut words = Vec::new();
    let mut bytes = Vec::new();
    fill_param_bytes(params, &mut words, &mut bytes);
    bytes
}

/// What the map pass leaves ready for the mode's remaining passes.
pub(crate) struct Staged {
    /// Active command encoder when the node needs follow-up passes or was not
    /// coalesced into the batch's shared compute pass; `None` when the main
    /// pass was recorded directly into [`crate::batch::BatchHub::record_compute`].
    pub(crate) encoder: Option<wgpu::CommandEncoder>,
    pub(crate) batched: bool,
    pub(crate) bind_group: wgpu::BindGroup,
    pub(crate) dynamic_offsets: [u32; 3],
    pub(crate) dynamic_offset_len: usize,
    pub(crate) further_slices: Vec<(u32, u32, u32, u32, u32)>,
    pub(crate) context_buffer: wgpu::Buffer,
    pub(crate) context_slice: crate::batch::UniformSlice,
    pub(crate) params_slice: crate::batch::UniformSlice,
    pub(crate) input_buffers: Vec<Option<wgpu::Buffer>>,
    /// What the passes bind for the inputs, by binding: the inputs' own
    /// buffers, and the pack where some are packed.
    pub(crate) bound_inputs: Vec<(u32, wgpu::Buffer)>,
    /// Hardware 2D/3D texture views bound for textured inputs.
    pub(crate) bound_textures: Vec<(u32, wgpu::TextureView)>,
    /// Scratch buffers (e.g. 256-aligned row-padding staging) recycled after submit.
    pub(crate) temp_buffers: Vec<wgpu::Buffer>,
    /// A memory's copy, written by the steps, to adopt as that output.
    pub(crate) memory_outputs: Vec<(usize, wgpu::Buffer, entelechy_abi::Domain)>,
    pub(crate) output_buffer: wgpu::Buffer,
    /// A map's outputs after the first, in the manifest's order.
    pub(crate) further_outputs: Vec<wgpu::Buffer>,
    pub(crate) output_words: usize,
    pub(crate) element_count: usize,
    /// The word the passes record their first failure in, when the module can
    /// fail: either standalone or a slot inside the frame batch's failure slab.
    pub(crate) failure: Option<StagedFailure>,
    /// A scatter's target, ready before the entry when the entry emits.
    pub(crate) target: Option<wgpu::Buffer>,
    /// The high words beside it, where it sums whole
    /// ([`wgsl::sums_whole`]).
    pub(crate) highs: Option<wgpu::Buffer>,
    /// Optional staging or batched failure-slab slot checking whether an
    /// unclamped GPU-driven indirect scatter domain resolved to a non-positive
    /// row count.
    pub(crate) indirect_bad_check: Option<crate::indirect::StagedIndirectBad>,
    /// Indirect dispatch argument buffer `[gx, gy, 1, bad]` for downstream
    /// scatter apply/gather passes when indirect dispatch is active.
    pub(crate) indirect_args: Option<wgpu::Buffer>,
}

/// The domain the entry maps over: a reduction's and a scatter's first
/// input, a scan's rows (checked), else the invocation's.
pub(crate) fn execution_domain(
    module: &Validated,
    invocation: &Invocation,
    scope: &Scope<'_>,
) -> Result<entelechy_abi::Domain, ExecutionError> {
    Ok(match module.manifest.mode {
        Mode::Reduce | Mode::Prefix { .. } => scope.size(invocation.inputs[0])?,
        Mode::Scan => entelechy_rules::check_scan(invocation, scope)?,
        Mode::Scatter { base, .. } => {
            entelechy_rules::check_scatter(invocation, scope, base as usize)?;
            invocation.domain
        }
        Mode::Map | Mode::Group { .. } => invocation.domain,
    })
}

/// Whether the Host budget has room for every output over `domain`, asked
/// before a buffer is made for one.
pub(crate) fn outputs_fit(
    module: &Validated,
    domain: entelechy_abi::Domain,
    scope: &Scope<'_>,
) -> Result<(), ExecutionError> {
    if module.manifest.outputs.len() == 1 && !wgsl::highs_beside(module) {
        return Ok(scope.can_hold(&[(&module.manifest.outputs[0].ty.schema, domain)])?);
    }
    let mut fields: Vec<_> = module
        .manifest
        .outputs
        .iter()
        .map(|port| (&port.ty.schema, domain))
        .collect();
    // A whole sum keeps a high word beside each word of what it totals.
    if wgsl::highs_beside(module) {
        fields.push(fields[0]);
    }
    Ok(scope.can_hold(&fields)?)
}

impl WgpuBackend {
    /// The output and the memories as the scope's resident Fields; on a
    /// failure, whatever was adopted is released.
    pub(crate) fn adopt_outputs(
        &self,
        scope: &mut Scope<'_>,
        module: &Validated,
        output_domain: entelechy_abi::Domain,
        final_buffer: wgpu::Buffer,
        further_outputs: Vec<wgpu::Buffer>,
        memory_outputs: Vec<(usize, wgpu::Buffer, entelechy_abi::Domain)>,
    ) -> Result<Vec<Handle>, ExecutionError> {
        let spare = Some(self.spare.clone());
        let output_port = &module.manifest.outputs[0];
        let device = Box::new(DeviceImage::new(
            self.device_id,
            final_buffer,
            spare.clone(),
            None,
        ));
        let output = scope.adopt_resident(output_port.ty.schema.clone(), output_domain, device)?;
        let mut outputs = vec![output];
        // A map's further outputs over the same domain, then the memories,
        // which is the manifest's order.
        let further = module
            .manifest
            .outputs
            .iter()
            .skip(1)
            .zip(further_outputs)
            .map(|(port, buffer)| (port.ty.schema.clone(), output_domain, buffer));
        let memories = memory_outputs.into_iter().map(|(index, buffer, extent)| {
            (
                module.manifest.inputs[index].ty.schema.clone(),
                extent,
                buffer,
            )
        });
        for (schema, extent, buffer) in further.chain(memories) {
            let adopted = scope.adopt_resident(
                schema,
                extent,
                Box::new(DeviceImage::new(
                    self.device_id,
                    buffer,
                    spare.clone(),
                    None,
                )),
            );
            match adopted {
                Ok(handle) => outputs.push(handle),
                Err(error) => {
                    for handle in outputs {
                        let _ = scope.release(handle);
                    }
                    return Err(error.into());
                }
            }
        }
        Ok(outputs)
    }

    /// Returns the resident storage buffer of `image`, lazily unpacking a
    /// hardware block-compressed texture on the GPU if `image` has no storage
    /// buffer yet.
    pub(crate) fn buffer_of(&self, image: &DeviceImage) -> Result<wgpu::Buffer, ExecutionError> {
        if image.device_id != self.device_id {
            return Err(ExecutionError::Device(
                "image is resident on a different GPU device".to_owned(),
            ));
        }
        if let Some(buffer) = &image.buffer {
            return Ok(buffer.clone());
        }
        let mut unpacked = image.unpacked.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(buffer) = unpacked.as_ref() {
            return Ok(buffer.clone());
        }
        let ct = image.compressed.as_ref().ok_or_else(|| {
            ExecutionError::Device(
                "resident GPU image holds neither storage buffer nor compressed texture".to_owned(),
            )
        })?;
        let buffer = self.decompress_compressed_to_buffer(ct)?;
        *unpacked = Some(buffer.clone());
        Ok(buffer)
    }

    /// Uploads a block-compressed Host Field directly into a native hardware
    /// BC1/BC4/BC5/BC7 `wgpu::Texture` (zero uncompressed storage buffer),
    /// returning its view if compressed hardware residency applies.
    pub(crate) fn upload_compressed(
        &self,
        scope: &mut Scope<'_>,
        handle: Handle,
    ) -> Result<Option<wgpu::TextureView>, ExecutionError> {
        if !self.texture_compression_bc {
            return Ok(None);
        }
        if let Some(view) = scope
            .resident(handle)?
            .and_then(|dev| self.resident_image(dev))
            .and_then(|img| img.compressed.as_ref())
            .map(|ct| ct.view.clone())
        {
            return Ok(Some(view));
        }
        if scope.resident(handle)?.is_some() {
            return Ok(None);
        }
        let ct = if let Some(blocks) = scope.blocks(handle)? {
            let domain = scope.size(handle)?;
            self.create_compressed_texture(domain, blocks)?
        } else if let Some(hint) = scope.block_hint(handle)? {
            let domain = scope.size(handle)?;
            let storage = scope.storage(handle)?;
            self.create_compressed_texture_from_unorm8(domain, storage, hint)?
        } else {
            return Ok(None);
        };
        let view = ct.view.clone();
        let bytes = ct.bytes;
        scope.make_resident_bytes(
            handle,
            bytes,
            Box::new(DeviceImage::compressed(
                self.device_id,
                ct,
                Some(self.spare.clone()),
            )),
        )?;
        Ok(Some(view))
    }

    pub(crate) fn bind_input(
        &self,
        scope: &mut Scope<'_>,
        handle: Handle,
    ) -> Result<wgpu::Buffer, ExecutionError> {
        self.bind_input_meta(scope, handle).map(|(buf, _, _)| buf)
    }

    /// Binds a Host or resident input and returns `(buffer, image_id, created_eval)`.
    pub(crate) fn bind_input_meta(
        &self,
        scope: &mut Scope<'_>,
        handle: Handle,
    ) -> Result<(wgpu::Buffer, u64, u64), ExecutionError> {
        if let Some(image) = scope
            .resident(handle)?
            .and_then(|device| self.resident_image(device))
        {
            let buf = self.buffer_of(image)?;
            return Ok((buf, image.id, image.created_eval));
        }
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let len = scope.storage(handle)?.len();
        let size = (len.max(4) as u64 * 4).div_ceil(16) * 16;
        // A Field made from words a buffer here still holds, or holds but
        // on pages of its own, is brought up from that buffer on the words
        // either may differ on alone; else from a copy of the buffer its
        // base lives in. A write is queued for the next submission, after
        // every command that read the buffer before.
        let made = scope.made_from(handle)?;
        let found = self.spare.take_made(&made, size).or_else(|| {
            made.iter().find_map(|from| {
                self.copied(scope, from.words, size, usage)
                    .map(|buffer| (buffer, from.changed.clone()))
            })
        });
        let (buffer, spans) = match found {
            Some(found) => found,
            None => (
                self.spare.take(&self.device, size, usage),
                std::iter::once(0..len).collect(),
            ),
        };
        let storage = scope.storage(handle)?;
        for span in spans {
            let slice = &storage[span.clone()];
            if self.batch.stage_upload(&buffer, span.start, slice)? {
                self.uploaded.fetch_add(
                    (slice.len() * 4) as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            } else {
                self.write_words(&buffer, span.start, slice);
            }
        }
        let holds = Held {
            words: scope.version(handle)?,
            made,
        };
        let device_image = DeviceImage::new(
            self.device_id,
            buffer.clone(),
            Some(self.spare.clone()),
            Some(holds),
        );
        let image_id = device_image.id;
        let created_eval = device_image.created_eval;
        scope.make_resident(handle, Box::new(device_image))?;
        Ok((buffer, image_id, created_eval))
    }

    /// A copy, on the device, of the buffer a resident Field holding
    /// `words` has, when it holds `size` bytes or more.
    fn copied(
        &self,
        scope: &Scope<'_>,
        words: Version,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Option<wgpu::Buffer> {
        if !scope.holds(words).ok()? {
            return None;
        }
        let from = self
            .resident_image(scope.resident(words.field()).ok()??)?
            .buffer
            .as_ref()?
            .clone();
        if from.size() < size {
            return None;
        }
        let to = self.spare.take(&self.device, size, usage);
        if !self.batch.copy_if_open(&from, &to, size) {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("made from"),
                });
            encoder.copy_buffer_to_buffer(&from, 0, &to, 0, size);
            self.submit(encoder.finish());
        }
        Some(to)
    }

    /// The context and parameter buffers for the execution being staged: the
    /// last ones, written again, while big enough; else new ones.
    pub(crate) fn uniform_buffers(
        &self,
        context: &[u8],
        params: &[u8],
    ) -> (wgpu::Buffer, wgpu::Buffer) {
        let mut held = self
            .uniforms
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let big_enough = held
            .as_ref()
            .is_some_and(|(context_buffer, params_buffer)| {
                context_buffer.size() >= context.len() as u64
                    && params_buffer.size() >= params.len().max(16) as u64
            });
        if !big_enough {
            // The smaller pair goes once the run is given to the device.
            if let Some((context_buffer, params_buffer)) = held.take() {
                self.spare.let_go(context_buffer);
                self.spare.let_go(params_buffer);
            }
            *held = Some((
                self.empty(
                    "context",
                    context.len().max(16),
                    wgpu::BufferUsages::UNIFORM,
                ),
                self.empty("params", params.len().max(16), wgpu::BufferUsages::UNIFORM),
            ));
        }
        let (context_buffer, params_buffer) = held.as_ref().expect("the buffers are held");
        let mut written = self
            .written
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // A new buffer holds nothing of what was written before it.
        if !big_enough {
            written.0.clear();
            written.1.clear();
        }
        if written.0 != context {
            self.queue.write_buffer(context_buffer, 0, context);
            written.0.clear();
            written.0.extend_from_slice(context);
        }
        if !params.is_empty() && written.1 != params {
            self.queue.write_buffer(params_buffer, 0, params);
            written.1.clear();
            written.1.extend_from_slice(params);
        }
        (context_buffer.clone(), params_buffer.clone())
    }

    /// Binds the inputs (memories as copies the steps may write), writes
    /// the context and the parameters, creates the output, and encodes
    /// the map pass over `domain` (sliced across `slice_limit` elements
    /// when a large map run is paced across submissions).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage(
        &self,
        pipeline: &Pipeline,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
        domain: entelechy_abi::Domain,
        timing: Option<&Timing>,
        slice_limit: usize,
        allow_batch: bool,
        allow_coalesce: bool,
    ) -> Result<Staged, ExecutionError> {
        self.stage_with_indirect(
            pipeline,
            module,
            invocation,
            scope,
            domain,
            timing,
            slice_limit,
            allow_batch,
            allow_coalesce,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_with_indirect(
        &self,
        pipeline: &Pipeline,
        module: &Validated,
        invocation: &Invocation,
        scope: &mut Scope<'_>,
        domain: entelechy_abi::Domain,
        timing: Option<&Timing>,
        slice_limit: usize,
        allow_batch: bool,
        allow_coalesce: bool,
        indirect: Option<(
            &crate::indirect::IndirectScatterPipeline,
            entelechy_rules::IndirectCount,
        )>,
    ) -> Result<Staged, ExecutionError> {
        let element_count = domain.count();
        let can_slice = indirect.is_none()
            && slice_limit < usize::MAX
            && module.manifest.mode == Mode::Map
            && module.manifest.memories.is_empty()
            && !pipeline.emits;
        let mut slices = if can_slice {
            wgsl::map_slices_for(module, domain, slice_limit)
        } else {
            let (gx, gy, gz, fold) = match module.manifest.mode {
                Mode::Group { size } => wgsl::group_dispatch(domain, size),
                _ => wgsl::dispatch_for(module, domain),
            };
            vec![(gx, gy, gz, fold, 0)]
        };
        let (groups_x, groups_y, groups_z, fold, slice_at) = slices.remove(0);
        let further_slices = slices;
        // A sliced map spans multiple command encoders and page drains, so it
        // runs unstamped rather than mismatching the single-run timestamp slot
        // or losing WebGPU TDR slicing while F10 is active.
        let timing = if further_slices.is_empty() {
            timing
        } else {
            None
        };
        let batched = allow_batch && further_slices.is_empty();
        if !batched {
            self.batch.flush()?;
        }
        // Inputs: bind resident buffers directly (skipping storage buffers for
        // hardware block-compressed textures bound as sampled textures!); upload
        // the rest once and leave them resident.
        let mut input_buffers: Vec<Option<wgpu::Buffer>> =
            Vec::with_capacity(invocation.inputs.len());
        let mut input_meta: Vec<Option<(u64, u64)>> = Vec::with_capacity(invocation.inputs.len());
        let mut input_extents: Vec<entelechy_abi::Domain> =
            Vec::with_capacity(invocation.inputs.len());
        let mut input_block_mips: Vec<Option<u32>> = Vec::with_capacity(invocation.inputs.len());
        // A memory's steps write it, so the bound buffer is a copy of the
        // input's, and that copy is the memory's output afterwards.
        let mut memory_outputs: Vec<(usize, wgpu::Buffer, entelechy_abi::Domain)> = Vec::new();
        let mut copies: Vec<(wgpu::Buffer, wgpu::Buffer, u64)> = Vec::new();
        for (index, handle) in invocation.inputs.iter().enumerate() {
            let extent = scope.size(*handle)?;
            input_extents.push(extent);
            input_block_mips.push(scope.blocks(*handle).ok().flatten().map(|b| b.mip_count()));
            let port = &module.manifest.inputs[index];
            let is_memory = module.manifest.memories.contains(&port.name);
            if !is_memory
                && pipeline.textured.contains(&index)
                && self.upload_compressed(scope, *handle)?.is_some()
            {
                input_buffers.push(None);
                input_meta.push(None);
                continue;
            }
            let (bound, image_id, created_eval) = self.bind_input_meta(scope, *handle)?;
            if is_memory {
                let size = (port.ty.schema.storage_words(extent.count()) * 4) as u64;
                let copy = self.spare.take(
                    &self.device,
                    size.max(16).div_ceil(16) * 16,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                );
                // Recorded below, into the same encoder as the pass and
                // before it, once the uniforms are settled.
                copies.push((bound, copy.clone(), size));
                memory_outputs.push((index, copy.clone(), extent));
                input_buffers.push(Some(copy));
                input_meta.push(None);
            } else {
                input_buffers.push(Some(bound));
                input_meta.push(Some((image_id, created_eval)));
            }
        }
        let max_binding_bytes = self.device.limits().max_storage_buffer_binding_size;
        let check_binding_size = |bytes: u64, what: &str| -> Result<(), ExecutionError> {
            if bytes > max_binding_bytes {
                return Err(ExecutionError::Device(format!(
                    "`{}` binds {what} of {bytes} bytes, past the device's {max_binding_bytes} byte storage binding limit",
                    module.manifest.id,
                )));
            }
            Ok(())
        };
        // What the pass binds for its inputs: each its own, except packed ones
        // (copied into pack buffers) and textured ones (mirrored to hardware
        // 2D/3D textures).
        let mut bound_inputs: Vec<(u32, wgpu::Buffer)> =
            Vec::with_capacity(input_buffers.len() + pipeline.packed.len());
        for (index, buffer) in input_buffers.iter().enumerate() {
            if !pipeline.packed.iter().any(|group| group.contains(&index))
                && !pipeline.textured.contains(&index)
                && let Some(buffer) = buffer
            {
                if let Err(err) = check_binding_size(
                    buffer.size(),
                    &format!("input `{}`", module.manifest.inputs[index].name),
                ) {
                    for (_, mem_buf, _) in memory_outputs {
                        self.spare.keep(mem_buf, None);
                    }
                    return Err(err);
                }
                bound_inputs.push((wgsl::INPUT_BINDING + index as u32, buffer.clone()));
            }
        }
        // Validate output and scatter target binding sizes before mutating batch
        // uniform/failure slabs or creating bind groups.
        let output_schema_check = &module.manifest.outputs[0].ty.schema;
        let map_bytes_check = if pipeline.emits {
            16u64
        } else if matches!(module.manifest.mode, Mode::Scatter { .. }) {
            (element_count * wgsl::type_words(module, module.entry.result_type()) * 4) as u64
        } else {
            (output_schema_check.storage_words(element_count) * 4) as u64
        };
        if let Err(err) = check_binding_size(
            map_bytes_check,
            &format!("output `{}`", module.manifest.outputs[0].name),
        ) {
            for (_, mem_buf, _) in memory_outputs {
                self.spare.keep(mem_buf, None);
            }
            return Err(err);
        }
        for port in module
            .manifest
            .outputs
            .iter()
            .take(wgsl::written_outputs(module))
            .skip(1)
        {
            let bytes = (port.ty.schema.storage_words(element_count) * 4) as u64;
            if let Err(err) = check_binding_size(bytes, &format!("output `{}`", port.name)) {
                for (_, mem_buf, _) in memory_outputs {
                    self.spare.keep(mem_buf, None);
                }
                return Err(err);
            }
        }
        if let Mode::Scatter { base, .. } = module.manifest.mode
            && pipeline.emits
        {
            let count = scope.size(invocation.inputs[base as usize])?.count();
            let target_bytes = (count * output_schema_check.value_words() * 4).max(16) as u64;
            if let Err(err) = check_binding_size(target_bytes, "scatter target") {
                for (_, mem_buf, _) in memory_outputs {
                    self.spare.keep(mem_buf, None);
                }
                return Err(err);
            }
        }
        let mut bound_textures: Vec<(u32, wgpu::TextureView)> =
            Vec::with_capacity(pipeline.textured.len());
        let mut mirror_plans: Vec<texture::MirrorPlan> = Vec::new();
        if !pipeline.textured.is_empty() {
            let mut handle_wants_mips: Vec<((Handle, wgpu::TextureViewDimension), bool)> =
                Vec::with_capacity(pipeline.textured.len());
            for &index in &pipeline.textured {
                let handle = invocation.inputs[index];
                let force_2d_array = pipeline.grad_volumes.contains(&index);
                if let Some((_, view_dim, _)) =
                    texture::format_for(&module.manifest.inputs[index], force_2d_array)
                {
                    let want = pipeline.mipmapped.contains(&index);
                    if let Some((_, existing)) = handle_wants_mips
                        .iter_mut()
                        .find(|(k, _)| *k == (handle, view_dim))
                    {
                        *existing |= want;
                    } else {
                        handle_wants_mips.push(((handle, view_dim), want));
                    }
                }
            }
            let mut planned_views: Vec<((Handle, wgpu::TextureViewDimension), wgpu::TextureView)> =
                Vec::with_capacity(pipeline.textured.len());
            for &index in &pipeline.textured {
                let handle = invocation.inputs[index];
                let binding = wgsl::INPUT_BINDING + index as u32;
                let force_2d_array = pipeline.grad_volumes.contains(&index);
                let (_, view_dim, _) =
                    texture::format_for(&module.manifest.inputs[index], force_2d_array)
                        .ok_or_else(|| {
                            ExecutionError::Device(format!(
                                "port `{}` has no hardware texture format",
                                module.manifest.inputs[index].name
                            ))
                        })?;
                if let Some((_, view)) =
                    planned_views.iter().find(|(k, _)| *k == (handle, view_dim))
                {
                    bound_textures.push((binding, view.clone()));
                    continue;
                }
                let image = scope
                    .resident(handle)?
                    .and_then(|dev| self.resident_image(dev))
                    .ok_or_else(|| {
                        ExecutionError::Device(
                            "textured input is not resident on this GPU device".to_owned(),
                        )
                    })?;
                let want_mips = handle_wants_mips
                    .iter()
                    .find(|(k, _)| *k == (handle, view_dim))
                    .is_some_and(|(_, w)| *w);
                let blocks_mips = input_block_mips[index];
                let (view, plan) = self.plan_texture_mirror(
                    image,
                    handle,
                    &module.manifest.inputs[index],
                    input_extents[index],
                    index,
                    want_mips,
                    force_2d_array,
                    blocks_mips,
                )?;
                planned_views.push(((handle, view_dim), view.clone()));
                bound_textures.push((binding, view));
                if let Some(plan) = plan {
                    mirror_plans.push(plan);
                }
            }
        }
        type PackSliceCopy = (wgpu::Buffer, u64, u64);
        let now_eval = self.spare.current_eval();
        let mut pack_copies: Vec<(wgpu::Buffer, Vec<PackSliceCopy>)> =
            Vec::with_capacity(pipeline.packed.len());
        let mut pending_cache_packs: Vec<(crate::pool::PackKey, wgpu::Buffer)> = Vec::new();
        let mut transient_packs: Vec<wgpu::Buffer> = Vec::new();
        let mut offsets: Vec<u32> = Vec::new();
        for (pack_idx, group) in pipeline.packed.iter().enumerate() {
            let mut packed_words = 0u64;
            let mut copies_in_group = Vec::with_capacity(group.len());
            let mut pack_key: crate::pool::PackKey = Vec::with_capacity(group.len());
            let mut all_static = now_eval >= 1;
            for &index in group {
                let extent = input_extents[index];
                let words = module.manifest.inputs[index]
                    .ty
                    .schema
                    .storage_words(extent.count()) as u64;
                let offset = u32::try_from(packed_words).map_err(|_| {
                    ExecutionError::Device(
                        "the inputs packed into one buffer pass 2^32 words".to_owned(),
                    )
                })?;
                offsets.push(offset);
                let byte_len = words * 4;
                if let Some((image_id, created_eval)) = input_meta[index] {
                    pack_key.push((image_id, byte_len));
                    if created_eval >= now_eval {
                        all_static = false;
                    }
                } else {
                    all_static = false;
                }
                copies_in_group.push((
                    input_buffers[index]
                        .as_ref()
                        .expect("packed input holds a storage buffer")
                        .clone(),
                    packed_words * 4,
                    byte_len,
                ));
                packed_words += words;
            }
            let byte_size = (packed_words * 4).max(16).div_ceil(16) * 16;
            if byte_size > max_binding_bytes {
                for (prev_pack, _) in pack_copies {
                    self.spare.keep(prev_pack, None);
                }
                return Err(ExecutionError::Device(format!(
                    "`{}` packs {} MiB of inputs into one storage binding, past the device's {} MiB limit",
                    module.manifest.id,
                    byte_size / (1024 * 1024),
                    max_binding_bytes / (1024 * 1024),
                )));
            }
            if pack_key.len() == group.len()
                && let Some(cached) = self.pack_cache.get(&pack_key)
            {
                bound_inputs.push((wgsl::packed_binding(pack_idx), cached));
                continue;
            }
            let pack = self.spare.take(
                &self.device,
                byte_size,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            bound_inputs.push((wgsl::packed_binding(pack_idx), pack.clone()));
            if all_static
                && pack_key.len() == group.len()
                && pack.size() <= crate::pool::MAX_PACK_CACHE_BYTES / 2
            {
                pending_cache_packs.push((pack_key, pack.clone()));
            } else {
                transient_packs.push(pack.clone());
            }
            pack_copies.push((pack, copies_in_group));
        }
        // Context head (see `wgsl::CONTEXT_HEAD`), then one [w, h, d, 0] per
        // input; extents and the fold are the bits of `u32`s. Built after
        // `bind_input` so `write_words` is done with `self.staging`.
        let mut temp_buffers: Vec<wgpu::Buffer> = transient_packs;
        struct IndirectPrep {
            ctx_tmpl: wgpu::Buffer,
            ctx_out: wgpu::Buffer,
            ctx_uniform: wgpu::Buffer,
            indirect_args: wgpu::Buffer,
            spec_slice: crate::batch::UniformSlice,
            ctx_bytes: u64,
        }
        let needs_failure = pipeline.fails || wgsl::sums_whole(module);
        let needs_indirect_bad = indirect.is_some_and(|(_, ic)| ic.min_val == 0);
        let failure_limit = entelechy_rules::Run::new(scope.work()).limit();
        let (context_slice, params_slice, pad_slices, indirect_prep, failure, indirect_bad_check) = {
            let mut scratch = self
                .staging
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let StageScratch {
                context,
                params,
                words,
                ..
            } = &mut *scratch;
            context.clear();
            context.reserve((wgsl::CONTEXT_HEAD + input_extents.len() * 4) * 4);
            let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
            let push_f32 = |buf: &mut Vec<u8>, v: f32| buf.extend_from_slice(&v.to_le_bytes());
            let input = &invocation.context.input;
            push_u32(context, domain.width());
            push_u32(context, domain.height());
            push_f32(context, invocation.context.float_time());
            push_f32(context, input.button_bits() as f32);
            push_f32(context, input.pointer[0]);
            push_f32(context, input.pointer[1]);
            push_u32(context, domain.depth());
            push_f32(context, invocation.context.rate);
            for &word in &input.key_words() {
                push_u32(context, word);
            }
            let window = invocation.context.window;
            push_f32(context, input.wheel[0]);
            push_f32(context, input.wheel[1]);
            push_f32(context, window[0]);
            push_f32(context, window[1]);
            // The third word is a one the shader compiler cannot see through
            // (`wgsl::OPAQUE_ONE`); the fourth is the slice offset.
            push_f32(context, invocation.context.scale);
            push_u32(context, fold);
            push_f32(context, 1.0);
            push_u32(context, slice_at);
            // The pad: two sticks in one vec4, the triggers and how many pads
            // are connected in the next, with the samples the sound device
            // holds, the bits of a `u32`.
            let sticks = input.sticks;
            push_f32(context, sticks[0][0]);
            push_f32(context, sticks[0][1]);
            push_f32(context, sticks[1][0]);
            push_f32(context, sticks[1][1]);
            push_f32(context, sticks[2][0]);
            push_f32(context, sticks[2][1]);
            push_f32(context, input.pads as f32);
            push_u32(context, invocation.context.queued.min(i32::MAX as u32));
            // The characters typed, four a slot.
            for &word in &input.typed_words() {
                push_u32(context, word);
            }
            for extent in &input_extents {
                push_u32(context, extent.width());
                push_u32(context, extent.height());
                push_u32(context, extent.depth());
                push_u32(context, 0);
            }
            fill_param_bytes(&invocation.params, words, params);
            if !offsets.is_empty() {
                // The offsets start at the first slot after the parameters'.
                params.truncate(wgsl::param_slots(module).1 * 16);
                for offset in &offsets {
                    params.extend_from_slice(&offset.to_le_bytes());
                }
                params.resize(params.len().div_ceil(16) * 16, 0);
            }
            let mut fail_limits = Vec::with_capacity(2);
            if needs_failure {
                fail_limits.push(failure_limit);
            }
            if needs_indirect_bad {
                fail_limits.push(0);
            }
            if let Some((_, ic)) = indirect {
                let ctx_bytes = (context.len() as u64).max(16).div_ceil(16) * 16;
                let ctx_tmpl = self.spare.take(
                    &self.device,
                    ctx_bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                );
                self.queue.write_buffer(&ctx_tmpl, 0, context);
                let ctx_out = self.spare.take(
                    &self.device,
                    ctx_bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                );
                let ctx_uniform = self.spare.take(
                    &self.device,
                    ctx_bytes,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                );
                let indirect_args = self.spare.take(
                    &self.device,
                    16,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_SRC,
                );
                temp_buffers.push(ctx_tmpl.clone());
                temp_buffers.push(ctx_out.clone());
                temp_buffers.push(ctx_uniform.clone());
                temp_buffers.push(indirect_args.clone());
                let spec_raw = crate::indirect::spec_bytes(ic, (context.len() / 4) as u32);
                let (par_slice, spec_slice, mirror_slices, failure, indirect_bad) = if batched {
                    let mut all_slices: Vec<&[u8]> = Vec::with_capacity(2 + mirror_plans.len() * 2);
                    all_slices.push(params.as_slice());
                    all_slices.push(&spec_raw);
                    for plan in &mirror_plans {
                        if let Some(pad) = &plan.pad_params {
                            all_slices.push(pad.as_slice());
                        }
                        for mip in &plan.mip_plans {
                            all_slices.push(mip.params.as_slice());
                        }
                    }
                    let (mut allocated, mut f_slots, shared) = self
                        .batch
                        .alloc_uniforms_and_failure(&all_slices, &fail_limits)?;
                    let mut iter = allocated.drain(..);
                    let par = iter.next().expect("params slice");
                    let spec = iter.next().expect("indirect spec slice");
                    let mut f_iter = f_slots.drain(..);
                    let failure = needs_failure.then(|| StagedFailure::Batched {
                        binding: f_iter.next().expect("failure slot"),
                        shared: Arc::clone(shared.as_ref().expect("shared failure readback")),
                    });
                    let indirect_bad =
                        needs_indirect_bad.then(|| crate::indirect::StagedIndirectBad::Batched {
                            binding: f_iter.next().expect("indirect bad slot"),
                            shared: Arc::clone(shared.as_ref().expect("shared failure readback")),
                        });
                    (par, spec, iter.collect(), failure, indirect_bad)
                } else {
                    let (_, p) = self.uniform_buffers(context, params);
                    let spec_buf = self.take_uniform(&spec_raw);
                    temp_buffers.push(spec_buf.clone());
                    let mut mirror_slices = Vec::new();
                    for plan in &mirror_plans {
                        if let Some(pad) = &plan.pad_params {
                            let buf = self.take_uniform(pad);
                            temp_buffers.push(buf.clone());
                            mirror_slices.push(crate::batch::UniformSlice::entire(buf));
                        }
                        for mip in &plan.mip_plans {
                            let buf = self.take_uniform(&mip.params);
                            temp_buffers.push(buf.clone());
                            mirror_slices.push(crate::batch::UniformSlice::entire(buf));
                        }
                    }
                    let failure = needs_failure.then(|| {
                        let (word, back) = self.failure_pair();
                        StagedFailure::Standalone(word, back)
                    });
                    let indirect_bad = needs_indirect_bad.then(|| {
                        crate::indirect::StagedIndirectBad::Standalone(self.spare.take(
                            &self.device,
                            16,
                            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        ))
                    });
                    (
                        crate::batch::UniformSlice::entire(p),
                        crate::batch::UniformSlice::entire(spec_buf),
                        mirror_slices,
                        failure,
                        indirect_bad,
                    )
                };
                (
                    crate::batch::UniformSlice::entire(ctx_uniform.clone()),
                    par_slice,
                    mirror_slices,
                    Some(IndirectPrep {
                        ctx_tmpl,
                        ctx_out,
                        ctx_uniform,
                        indirect_args,
                        spec_slice,
                        ctx_bytes: context.len() as u64,
                    }),
                    failure,
                    indirect_bad,
                )
            } else if batched {
                let mut all_slices: Vec<&[u8]> = Vec::with_capacity(2 + mirror_plans.len() * 2);
                all_slices.push(context.as_slice());
                all_slices.push(params.as_slice());
                for plan in &mirror_plans {
                    if let Some(pad) = &plan.pad_params {
                        all_slices.push(pad.as_slice());
                    }
                    for mip in &plan.mip_plans {
                        all_slices.push(mip.params.as_slice());
                    }
                }
                let (mut allocated, mut f_slots, shared) = self
                    .batch
                    .alloc_uniforms_and_failure(&all_slices, &fail_limits)?;
                let mut iter = allocated.drain(..);
                let ctx_slice = iter.next().expect("context slice");
                let par_slice = iter.next().expect("params slice");
                let mirror_slices: Vec<crate::batch::UniformSlice> = iter.collect();
                let failure = needs_failure.then(|| StagedFailure::Batched {
                    binding: f_slots.remove(0),
                    shared: shared.expect("shared failure readback"),
                });
                (ctx_slice, par_slice, mirror_slices, None, failure, None)
            } else {
                let (c, p) = self.uniform_buffers(context, params);
                let mut mirror_slices = Vec::new();
                for plan in &mirror_plans {
                    if let Some(pad) = &plan.pad_params {
                        let buf = self.take_uniform(pad);
                        temp_buffers.push(buf.clone());
                        mirror_slices.push(crate::batch::UniformSlice::entire(buf));
                    }
                    for mip in &plan.mip_plans {
                        let buf = self.take_uniform(&mip.params);
                        temp_buffers.push(buf.clone());
                        mirror_slices.push(crate::batch::UniformSlice::entire(buf));
                    }
                }
                let failure = needs_failure.then(|| {
                    let (word, back) = self.failure_pair();
                    StagedFailure::Standalone(word, back)
                });
                (
                    crate::batch::UniformSlice::entire(c),
                    crate::batch::UniformSlice::entire(p),
                    mirror_slices,
                    None,
                    failure,
                    None,
                )
            }
        };
        let mut pad_iter = pad_slices.into_iter();
        let mut pending_mirrors: Vec<texture::PendingMirrorCopy> =
            Vec::with_capacity(mirror_plans.len());
        let mut commit_mirrors: Vec<(Handle, texture::TextureMirror)> =
            Vec::with_capacity(mirror_plans.len());
        for plan in mirror_plans {
            let padded = if plan.pad_params.is_some() {
                let pad_slice = pad_iter.next().expect("pad uniform slice");
                let byte_size = (u64::from(plan.padded_row_bytes)
                    * u64::from(plan.height)
                    * u64::from(plan.depth))
                .max(16)
                .div_ceil(16)
                    * 16;
                let scratch_buf = self.spare.take(
                    &self.device,
                    byte_size,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                );
                temp_buffers.push(scratch_buf.clone());
                Some((scratch_buf, pad_slice, plan.padded_row_bytes, plan.fold_x))
            } else {
                None
            };
            let mip_scratch = if plan.mip_scratch_bytes > 0 {
                let scratch_buf = self.spare.take(
                    &self.device,
                    plan.mip_scratch_bytes.max(16),
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                );
                temp_buffers.push(scratch_buf.clone());
                Some(scratch_buf)
            } else {
                None
            };
            let mut mip_levels = Vec::with_capacity(plan.mip_plans.len());
            for mip in plan.mip_plans {
                let params_slice = pad_iter.next().expect("mip uniform slice");
                mip_levels.push(texture::PendingMipLevel {
                    mip: mip.mip,
                    dst_w: mip.dst_w,
                    dst_h: mip.dst_h,
                    dst_d: mip.dst_d,
                    padded_row_bytes: mip.padded_row_bytes,
                    groups_x: mip.groups_x,
                    groups_y: mip.groups_y,
                    groups_z: mip.groups_z,
                    params_slice,
                });
            }
            pending_mirrors.push(texture::PendingMirrorCopy {
                src: input_buffers[plan.input_index]
                    .as_ref()
                    .expect("mirrored input holds a storage buffer")
                    .clone(),
                dst: plan.mirror.texture.clone(),
                view_dim: plan.mirror.view_dim,
                width: plan.width,
                height: plan.height,
                depth: plan.depth,
                row_bytes: plan.row_bytes,
                padded,
                mip_scratch,
                mip_levels,
            });
            commit_mirrors.push((plan.handle, plan.mirror));
        }
        let context_buffer = context_slice.buffer.clone();
        let output_schema = &module.manifest.outputs[0].ty.schema;
        let output_words = output_schema.value_words();
        // A scatter's map pass stores a pair per source element; the
        // rest store elements as the output keeps them.
        let map_bytes = if pipeline.emits {
            // A scatter that emits lands every pair from its entry, the
            // one it returns too: its pairs buffer is never written.
            16
        } else if matches!(module.manifest.mode, Mode::Scatter { .. }) {
            element_count * wgsl::type_words(module, module.entry.result_type()) * 4
        } else {
            output_schema.storage_words(element_count) * 4
        };
        let output_buffer = self.spare.take(
            &self.device,
            map_bytes as u64,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        // A map's further outputs, each a buffer of its own words.
        let further_outputs: Vec<wgpu::Buffer> = module
            .manifest
            .outputs
            .iter()
            .take(wgsl::written_outputs(module))
            .skip(1)
            .map(|port| {
                self.spare.take(
                    &self.device,
                    (port.ty.schema.storage_words(element_count) * 4) as u64,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                )
            })
            .collect();
        // A scatter that emits combines into its target as the entry runs, so
        // the target is made (or stolen in place from a unique unread base)
        // and bound here.
        let mut target_in_place = false;
        let target = match module.manifest.mode {
            Mode::Scatter { base, .. } if pipeline.emits => {
                let count = scope.size(invocation.inputs[base as usize])?.count();
                let base_idx = base as usize;
                let base_direct = !pipeline.packed.iter().any(|g| g.contains(&base_idx))
                    && !pipeline.textured.contains(&base_idx);
                let stolen = if base_direct
                    && !pipeline.reads_scatter_base
                    && let (Some(scatter), Some(base_buffer)) =
                        (pipeline.scatter.as_ref(), input_buffers[base_idx].as_ref())
                {
                    self.try_consume_scatter_base(
                        scope,
                        invocation.inputs[base_idx],
                        base_buffer,
                        scatter,
                        true,
                        false,
                        count,
                        output_words,
                    )
                } else {
                    None
                };
                if let Some(stolen) = stolen {
                    target_in_place = true;
                    // WebGPU forbids binding the same buffer as both read-only
                    // (`INPUT_BINDING + base`) and read-write (`EMIT_BINDING`)
                    // in the same compute pass. Because `!reads_scatter_base`
                    // proves the shader never reads `in{base}`, substitute a
                    // tiny 16-byte placeholder at the unused read slot.
                    let dummy = self
                        .spare
                        .take(&self.device, 16, wgpu::BufferUsages::STORAGE);
                    let base_binding = wgsl::INPUT_BINDING + base;
                    for (binding, buf) in &mut bound_inputs {
                        if *binding == base_binding {
                            *buf = dummy.clone();
                        }
                    }
                    temp_buffers.push(dummy);
                    Some((base, count, stolen))
                } else {
                    Some((base, count, self.target_buffer(count, output_words)))
                }
            }
            _ => None,
        };
        let highs = target
            .as_ref()
            .filter(|_| wgsl::highs_beside(module))
            .map(|(_, count, _)| self.target_buffer(*count, output_words));
        let create_main_bind_group = |label: &str,
                                      layout: &wgpu::BindGroupLayout,
                                      override_failure: Option<&wgpu::Buffer>|
         -> wgpu::BindGroup {
            let mut entries = Vec::with_capacity(
                3 + bound_inputs.len() + bound_textures.len() + 4 + further_outputs.len() + 3,
            );
            entries.push(wgpu::BindGroupEntry {
                binding: wgsl::CONTEXT_BINDING,
                resource: context_slice.dynamic_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: wgsl::PARAMS_BINDING,
                resource: params_slice.dynamic_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: wgsl::OUTPUT_BINDING,
                resource: output_buffer.as_entire_binding(),
            });
            for (binding, buffer) in &bound_inputs {
                entries.push(wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buffer.as_entire_binding(),
                });
            }
            for (binding, view) in &bound_textures {
                entries.push(wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::TextureView(view),
                });
            }
            self.push_sampler_entries(pipeline.samplers, &mut entries);
            if pipeline.fails {
                let resource = if let Some(counted) = override_failure {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: counted,
                        offset: 0,
                        size: std::num::NonZeroU64::new(wgsl::FAILURE_BYTES),
                    })
                } else {
                    failure
                        .as_ref()
                        .expect("failing pipeline holds failure storage")
                        .dynamic_binding()
                        .0
                };
                entries.push(wgpu::BindGroupEntry {
                    binding: wgsl::FAILURE_BINDING,
                    resource,
                });
            }
            for (k, buffer) in further_outputs.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: wgsl::output_binding(module, k + 1),
                    resource: buffer.as_entire_binding(),
                });
            }
            if let Some((_, _, buffer)) = &target {
                entries.push(wgpu::BindGroupEntry {
                    binding: wgsl::EMIT_BINDING,
                    resource: buffer.as_entire_binding(),
                });
            }
            if let Some(highs) = &highs {
                entries.push(wgpu::BindGroupEntry {
                    binding: wgsl::EMIT_HIGHS_BINDING,
                    resource: highs.as_entire_binding(),
                });
            }
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let mut key_buffers = Vec::with_capacity(
            3 + bound_inputs.len() + further_outputs.len() + usize::from(pipeline.fails) + 2,
        );
        key_buffers.push(context_slice.buffer.clone());
        key_buffers.push(params_slice.buffer.clone());
        key_buffers.push(output_buffer.clone());
        for (_, buffer) in &bound_inputs {
            key_buffers.push(buffer.clone());
        }
        if pipeline.fails
            && let Some(failure) = &failure
        {
            key_buffers.push(failure.buffer().clone());
        }
        for buffer in &further_outputs {
            key_buffers.push(buffer.clone());
        }
        if let Some((_, _, buffer)) = &target {
            key_buffers.push(buffer.clone());
        }
        if let Some(highs) = &highs {
            key_buffers.push(highs.clone());
        }
        let key = BindGroupKey {
            pipeline_id: pipeline.id,
            ctx_size: context_slice.size,
            params_size: params_slice.size,
            buffers: key_buffers,
            views: bound_textures.iter().map(|(_, v)| v.clone()).collect(),
        };
        let bind_group = self.bind_groups.get_or_create(key, || {
            create_main_bind_group("entelechy kernel", &pipeline.main.1, None)
        });
        let (dynamic_offsets, dynamic_offset_len) = if pipeline.fails {
            let fail_off = failure
                .as_ref()
                .expect("failing pipeline holds failure storage")
                .dynamic_binding()
                .1;
            (
                [
                    context_slice.offset as u32,
                    params_slice.offset as u32,
                    fail_off,
                ],
                3,
            )
        } else {
            (
                [context_slice.offset as u32, params_slice.offset as u32, 0],
                2,
            )
        };
        let output_needs_clear = std::iter::once(&output_buffer)
            .chain(&further_outputs)
            .enumerate()
            .any(|(k, _)| {
                k < wgsl::written_outputs(module)
                    && wgsl::output_shares_words_for(module, k, self.shader_f16)
            });
        let has_lows = matches!(
            (&target, &pipeline.scatter),
            (
                Some(_),
                Some(Scatter::Parallel {
                    halves: Some(Halves { entry: Some(_), .. }),
                    ..
                })
            )
        );
        let needs_encoder_prepass = !copies.is_empty()
            || !pack_copies.is_empty()
            || !pending_mirrors.is_empty()
            || indirect_prep.is_some()
            || (target.is_some() && pipeline.scatter.is_some())
            || output_needs_clear;
        let coalesce_main = allow_coalesce
            && batched
            && timing.is_none()
            && indirect_prep.is_none()
            && target.is_none()
            && !has_lows
            && !matches!(failure, Some(StagedFailure::Standalone(..)))
            && further_slices.is_empty();

        for (pack_key, pack) in pending_cache_packs {
            self.pack_cache.insert(pack_key, pack, &self.spare);
        }
        // No failure yet, no work taken, and the most the run may take;
        // standalone runs write directly, while batched runs packed their
        // initializers into the shared frame failure slab uploaded at flush.
        if let Some(StagedFailure::Standalone(word, _)) = &failure {
            let mut record = [0u8; 32];
            record[8..12].copy_from_slice(&failure_limit.to_le_bytes());
            self.queue.write_buffer(word, 0, &record);
        }

        let workgroups = if module.manifest.mode == Mode::Scan {
            (1, 1, 1)
        } else {
            (groups_x, groups_y, groups_z)
        };
        let encoder = if coalesce_main && !needs_encoder_prepass {
            self.batch.record_compute(
                None,
                &pipeline.main.0,
                &bind_group,
                &dynamic_offsets[..dynamic_offset_len],
                workgroups,
            );
            None
        } else {
            let mut encoder = if batched {
                self.batch.take_or_open()
            } else {
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("entelechy"),
                    })
            };
            for (from, to, size) in &copies {
                encoder.copy_buffer_to_buffer(from, 0, to, 0, *size);
            }
            for (pack, copies_in_group) in &pack_copies {
                for (from, at, size) in copies_in_group {
                    if *size > 0 {
                        encoder.copy_buffer_to_buffer(from, 0, pack, *at, *size);
                    }
                }
            }
            for copy in &pending_mirrors {
                self.encode_mirror_copy(&mut encoder, copy)?;
            }
            if let (Some((prep, ic)), Some(ip)) = (indirect, &indirect_prep) {
                let count_buf = input_buffers[ic.slot]
                    .as_ref()
                    .expect("indirect scatter count input holds a storage buffer");
                crate::indirect::encode_prepare_indirect(
                    &self.device,
                    prep,
                    &mut encoder,
                    &ip.spec_slice,
                    count_buf,
                    &ip.ctx_tmpl,
                    &ip.ctx_out,
                    &ip.ctx_uniform,
                    &ip.indirect_args,
                    ip.ctx_bytes,
                    timing,
                );
                match &indirect_bad_check {
                    Some(crate::indirect::StagedIndirectBad::Batched { binding, .. }) => {
                        encoder.copy_buffer_to_buffer(
                            &ip.indirect_args,
                            12,
                            &binding.buffer,
                            binding.offset,
                            4,
                        );
                    }
                    Some(crate::indirect::StagedIndirectBad::Standalone(bad_back)) => {
                        encoder.copy_buffer_to_buffer(&ip.indirect_args, 12, bad_back, 0, 4);
                    }
                    None => {}
                }
            }
            if let (Some((base, count, buffer)), Some(scatter)) = (&target, &pipeline.scatter) {
                self.prepare_target(
                    &mut encoder,
                    scatter,
                    buffer,
                    highs.as_ref(),
                    if target_in_place {
                        buffer
                    } else {
                        input_buffers[*base as usize]
                            .as_ref()
                            .expect("scatter base holds a storage buffer")
                    },
                    &context_slice,
                    *count,
                    output_words,
                    target_in_place,
                );
            }
            // A narrow output whose elements share words is stored by atomic
            // or, which needs every word it lands in to start at zero.
            if output_needs_clear {
                for (k, buffer) in std::iter::once(&output_buffer)
                    .chain(&further_outputs)
                    .enumerate()
                {
                    if k < wgsl::written_outputs(module)
                        && wgsl::output_shares_words_for(module, k, self.shader_f16)
                    {
                        encoder.clear_buffer(buffer, 0, None);
                    }
                }
            }
            if coalesce_main {
                self.batch.record_compute(
                    Some(encoder),
                    &pipeline.main.0,
                    &bind_group,
                    &dynamic_offsets[..dynamic_offset_len],
                    workgroups,
                );
                None
            } else {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("entelechy kernel"),
                        timestamp_writes: if indirect_prep.is_some() {
                            timing.map(|timing| timing.compute(None, Some(1)))
                        } else {
                            timing.map(|timing| timing.compute(Some(0), Some(1)))
                        },
                    });
                    pass.set_pipeline(&pipeline.main.0);
                    pass.set_bind_group(0, &bind_group, &dynamic_offsets[..dynamic_offset_len]);
                    // A scan walks its rows in one invocation.
                    if let Some(ip) = &indirect_prep {
                        pass.dispatch_workgroups_indirect(&ip.indirect_args, 0);
                    } else {
                        pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
                    }
                }
                // An emitting scatter of Longs by halves landed the high words: the
                // low ones are landed by the entry run again over the same inputs,
                // emitting the same pairs. Its work is counted on a record of its
                // own, never read, as the first run's counts the run's.
                if let (
                    Some((base, count, buffer)),
                    Some(Scatter::Parallel {
                        halves:
                            Some(Halves {
                                lows,
                                entry: Some(entry),
                                ..
                            }),
                        ..
                    }),
                ) = (&target, &pipeline.scatter)
                {
                    self.lows(
                        &mut encoder,
                        lows,
                        &context_slice,
                        input_buffers[*base as usize]
                            .as_ref()
                            .expect("scatter base holds a storage buffer"),
                        buffer,
                        count * output_words,
                    );
                    let counted = pipeline.fails.then(|| {
                        let counted = self.spare.take(
                            &self.device,
                            wgsl::FAILURE_BYTES,
                            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        );
                        let mut record = [0u8; 32];
                        record[8..12].copy_from_slice(&failure_limit.to_le_bytes());
                        self.queue.write_buffer(&counted, 0, &record);
                        counted
                    });
                    let group =
                        create_main_bind_group("entelechy kernel lows", &entry.1, counted.as_ref());
                    let lows_offsets = [context_slice.offset as u32, params_slice.offset as u32, 0];
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("entelechy kernel lows"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&entry.0);
                    pass.set_bind_group(0, &group, &lows_offsets[..dynamic_offset_len]);
                    if let Some(ip) = &indirect_prep {
                        pass.dispatch_workgroups_indirect(&ip.indirect_args, 0);
                    } else {
                        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
                    }
                    if let Some(counted) = counted {
                        temp_buffers.push(counted);
                    }
                }
                Some(encoder)
            }
        };
        for (handle, mirror) in commit_mirrors {
            if let Ok(Some(dev)) = scope.resident(handle)
                && let Some(image) = self.resident_image(dev)
            {
                *image.mirror.lock().unwrap_or_else(|p| p.into_inner()) = Some(mirror);
            }
        }
        Ok(Staged {
            encoder,
            batched,
            bind_group,
            dynamic_offsets,
            dynamic_offset_len,
            further_slices,
            context_buffer,
            context_slice,
            params_slice,
            input_buffers,
            bound_inputs,
            bound_textures,
            temp_buffers,
            memory_outputs,
            output_buffer,
            further_outputs,
            output_words,
            element_count,
            failure,
            target: target.map(|(_, _, buffer)| buffer),
            highs,
            indirect_bad_check,
            indirect_args: indirect_prep.map(|ip| ip.indirect_args),
        })
    }
}
