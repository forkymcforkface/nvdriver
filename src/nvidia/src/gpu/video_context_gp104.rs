//! GP104 MSENC owner and shared channel-context transaction in 580.178.04.

use crate::rmapi::memory::{OsMemory, OsToken};
use crate::rmapi::slab::{DefaultAlloc, RmAlloc, Slab};
use nv_rs_abi::NvStatus;

const CONTEXT_BYTES: u32 = 0x1000;
const CONTEXT_ALIGNMENT: u32 = 0x100;
const INVALID_CHANNEL: NvStatus = NvStatus(0x21);
const INVALID_OBJECT: NvStatus = NvStatus(0x31);
const INVALID_STATE: NvStatus = NvStatus(0x40);

/// _nv043743rm chooses both a memory-area index and an ordered MEMDESC placement list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContextAperture {
    System,
    Framebuffer,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Gp104ContextLayout {
    FramebufferThenSystem,
    SystemCached,
    SystemUncached,
    Framebuffer,
}

impl Gp104ContextLayout {
    fn from_selector(selector: u8) -> Result<Self, NvStatus> {
        match selector {
            0 => Ok(Self::FramebufferThenSystem),
            1 => Ok(Self::SystemCached),
            2 => Ok(Self::SystemUncached),
            3 => Ok(Self::Framebuffer),
            _ => Err(NvStatus::INVALID_ARGUMENT),
        }
    }

    fn placement(self) -> (u32, &'static [ContextAperture]) {
        use ContextAperture::{Framebuffer, System};
        match self {
            Self::FramebufferThenSystem => (1, &[Framebuffer, System]),
            Self::SystemCached => (0, &[System]),
            Self::SystemUncached => (1, &[System]),
            Self::Framebuffer => (2, &[Framebuffer]),
        }
    }
}

/// Operations supplied by the channel's memory and PFIFO owners. Context lookups
/// and records refer to the shared channel-group context keyed by Falcon engine.
pub trait Gp104VideoContextMemory {
    type Channel: Copy;
    type Descriptor: Copy;

    fn lookup(
        &mut self,
        channel: Self::Channel,
        engine: u32,
    ) -> Result<Option<Self::Descriptor>, NvStatus>;

    fn describe(
        &mut self,
        bytes: u32,
        alignment: u32,
        area: u32,
    ) -> Result<Self::Descriptor, NvStatus>;

    fn attach_gpu(&mut self, descriptor: Self::Descriptor) -> Result<(), NvStatus>;

    /// Allocates the MEMDESC using tag 0x9a, trying the apertures in order.
    fn allocate(
        &mut self,
        descriptor: Self::Descriptor,
        placements: &[ContextAperture],
    ) -> Result<(), NvStatus>;

    /// Maps for CPU, writes zero throughout the context, then unmaps the CPU view.
    fn clear_cpu(&mut self, descriptor: Self::Descriptor, bytes: u32) -> Result<(), NvStatus>;

    /// The failed insertion leaves any existing entry unchanged.
    fn record(
        &mut self,
        channel: Self::Channel,
        engine: u32,
        descriptor: Self::Descriptor,
    ) -> Result<(), NvStatus>;

    /// Existing descriptors are reusable only after confirmed mapping.
    fn reusable(&mut self, descriptor: Self::Descriptor) -> bool;

    fn map_gpu(&mut self, channel: Self::Channel, engine: u32) -> Result<(), ContextMapError>;

    /// Tear down the mapped context before clearing the descriptor record.
    fn detach(&mut self, channel: Self::Channel, engine: u32) -> Result<(), NvStatus>;

    fn forget(&mut self, channel: Self::Channel, engine: u32);

    /// Release partial or complete backing, then destroy its descriptor.
    fn free(&mut self, descriptor: Self::Descriptor);
    fn destroy(&mut self, descriptor: Self::Descriptor);
}

/// FBMEM context pages come from the GPU owner's internal heap, outside
/// the VMAs and framebuffer extents handed to client allocations.
pub trait FramebufferContextPages {
    fn allocate_page(&mut self) -> Result<u64, NvStatus>;
    fn clear_page(&mut self, offset: u64) -> Result<(), NvStatus>;
    fn release_page(&mut self, offset: u64);
}

/// Physical storage of an MSENC MEMDESC before it becomes visible to PFIFO.
pub enum Gp104ContextBacking {
    System { pages: OsToken, cache: u32 },
    Framebuffer { offset: u64 },
}

impl Gp104ContextBacking {
    /// _nv043692rm attempts each aperture from the selected list in order.
    /// This obtains reclaimable backing without creating a client-visible handle.
    pub fn allocate(
        gpu: u32,
        os: &mut dyn OsMemory,
        framebuffer: &mut dyn FramebufferContextPages,
        cache: u32,
        placements: &[ContextAperture],
    ) -> Result<Self, NvStatus> {
        let mut failure = NvStatus::INVALID_ARGUMENT;
        for &aperture in placements {
            let allocation = match aperture {
                ContextAperture::System => os
                    .alloc_pages(gpu, 1, u64::from(CONTEXT_BYTES), true, cache, -1)
                    .map(|pages| Self::System { pages, cache }),
                ContextAperture::Framebuffer => framebuffer
                    .allocate_page()
                    .map(|offset| Self::Framebuffer { offset }),
            };
            match allocation {
                Ok(backing) => return Ok(backing),
                Err(status) => failure = status,
            }
        }
        Err(failure)
    }

    pub fn clear(
        &self,
        gpu: u32,
        os: &mut dyn OsMemory,
        framebuffer: &mut dyn FramebufferContextPages,
    ) -> Result<(), NvStatus> {
        match *self {
            Self::Framebuffer { offset } => framebuffer.clear_page(offset),
            Self::System { pages, .. } => {
                const ZERO: [u8; 256] = [0; 256];
                os.kernel_map(gpu, pages, u64::from(CONTEXT_BYTES))
                    .map_err(|_| NvStatus::INSUFFICIENT_RESOURCES)?;
                let result = (0..u64::from(CONTEXT_BYTES))
                    .step_by(ZERO.len())
                    .try_for_each(|offset| {
                        let status = os.kernel_write(gpu, pages, offset, &ZERO);
                        if status == NvStatus::OK {
                            Ok(())
                        } else {
                            Err(status)
                        }
                    });
                os.kernel_unmap(gpu, pages);
                result
            }
        }
    }

    /// Returns the aperture and device-visible address for the channel VAS mapper.
    pub fn device_address(
        &self,
        gpu: u32,
        os: &mut dyn OsMemory,
    ) -> Result<(ContextAperture, u64), NvStatus> {
        match *self {
            Self::Framebuffer { offset } => Ok((ContextAperture::Framebuffer, offset)),
            Self::System { pages, .. } => os
                .page_dma(gpu, pages, 0)
                .map(|address| (ContextAperture::System, address)),
        }
    }

    /// Call only after the shared VAS and PFIFO owners have detached the context.
    pub fn release(
        self,
        gpu: u32,
        os: &mut dyn OsMemory,
        framebuffer: &mut dyn FramebufferContextPages,
    ) {
        match self {
            Self::Framebuffer { offset } => framebuffer.release_page(offset),
            Self::System { pages, cache } => os.free_pages(gpu, pages, 1, true, cache),
        }
    }
}

/// The kernel channel group's shared context and the VAS in which it is mapped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContextGroup {
    pub client: u32,
    pub group: u32,
    pub va_space: u32,
}

/// The owning VAS retains this reservation if a written PTE cannot be revoked.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContextMapError {
    pub status: NvStatus,
    pub retained_va: Option<u64>,
}

impl From<NvStatus> for ContextMapError {
    fn from(status: NvStatus) -> Self {
        Self {
            status,
            retained_va: None,
        }
    }
}

/// Physical mapping inputs retained until withdrawal of the programmed leaf.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContextPage {
    pub aperture: ContextAperture,
    pub address: u64,
    pub cpu_cache: u32,
}

/// The VAS owner supplies the mapping and retains reservations until TLB
/// invalidation establishes that the page can be reclaimed.
pub trait Gp104ContextMapper {
    fn map_page(
        &mut self,
        gpu: u32,
        group: ContextGroup,
        page: ContextPage,
    ) -> Result<u64, ContextMapError>;

    fn unmap_page(
        &mut self,
        gpu: u32,
        group: ContextGroup,
        va: u64,
        page: ContextPage,
    ) -> Result<(), NvStatus>;
}

impl ContextPage {
    /// Default GP104 group _nv026112rm mapping from the actual MEMDESC.
    /// The physical encoder and decoder use uncompressed PITCH, R/W, unprivileged.
    pub fn leaf(self) -> Result<u64, NvStatus> {
        use crate::mmu::v2_map::{encode_v2_pte, KIND_PITCH, SYSMEM_PHYS_LIMIT, VIDMEM_PHYS_LIMIT};
        let (aperture, limit, volatile) = match self.aperture {
            ContextAperture::Framebuffer => (0, VIDMEM_PHYS_LIMIT, false),
            ContextAperture::System => {
                let aperture = if self.cpu_cache == 0 { 2 } else { 3 };
                (aperture, SYSMEM_PHYS_LIMIT, true)
            }
        };
        if self.address >= limit || self.address & 0xfff != 0 {
            return Err(crate::rmapi::status::INVALID_ADDRESS);
        }
        Ok(encode_v2_pte(
            self.address,
            aperture,
            KIND_PITCH,
            false,
            volatile,
        ))
    }
}

struct ContextMapping {
    instance: u64,
    va: u64,
    page: ContextPage,
}

struct ContextDescriptor {
    record: Option<(ContextGroup, u32)>,
    mapping: Option<ContextMapping>,
    mapping_unconfirmed: bool,
    backing: Option<Gp104ContextBacking>,
    cpu_cache: u32,
}

/// One allocation ledger per GPU, shared by both encoder instances.
pub struct Gp104ContextDescriptors<A: RmAlloc = DefaultAlloc> {
    descriptors: Slab<ContextDescriptor, 0, A>,
}

impl<A: RmAlloc> Gp104ContextDescriptors<A> {
    pub const fn new() -> Self {
        Self {
            descriptors: Slab::new(),
        }
    }

    pub fn hardware<'a>(
        &'a mut self,
        gpu: u32,
        os: &'a mut dyn OsMemory,
        instance: u64,
        framebuffer: &'a mut dyn FramebufferContextPages,
        mapper: &'a mut dyn Gp104ContextMapper,
    ) -> Gp104ContextBackend<'a, A> {
        Gp104ContextBackend {
            gpu,
            descriptors: &mut self.descriptors,
            os,
            framebuffer,
            mapper,
            instance,
        }
    }

    /// Returns the retained first instance when this group owns a context.
    /// A different instance may not reuse its mapping even in the same VAS.
    pub fn mapped_instance(&self, group: ContextGroup, engine: u32) -> Option<u64> {
        self.descriptors.iter().flatten().find_map(|descriptor| {
            if descriptor.record == Some((group, engine)) {
                descriptor.mapping.as_ref().map(|mapping| mapping.instance)
            } else {
                None
            }
        })
    }

    /// Includes a possibly installed leaf whose rollback could not be attested.
    pub fn retained_address(&self, group: ContextGroup, engine: u32, instance: u64) -> Option<u64> {
        self.descriptors.iter().flatten().find_map(|descriptor| {
            if descriptor.record == Some((group, engine)) {
                descriptor
                    .mapping
                    .as_ref()
                    .filter(|mapping| mapping.instance == instance)
                    .map(|mapping| mapping.va)
            } else {
                None
            }
        })
    }

    pub fn mapped_address(&self, group: ContextGroup, engine: u32, instance: u64) -> Option<u64> {
        self.descriptors.iter().flatten().find_map(|descriptor| {
            (descriptor.record == Some((group, engine)) && !descriptor.mapping_unconfirmed)
                .then_some(
                    descriptor
                        .mapping
                        .as_ref()
                        .filter(|m| m.instance == instance)
                        .map(|m| m.va),
                )
                .flatten()
        })
    }
}

impl<A: RmAlloc> Default for Gp104ContextDescriptors<A> {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Gp104ContextBackend<'a, A: RmAlloc> {
    gpu: u32,
    descriptors: &'a mut Slab<ContextDescriptor, 0, A>,
    os: &'a mut dyn OsMemory,
    framebuffer: &'a mut dyn FramebufferContextPages,
    mapper: &'a mut dyn Gp104ContextMapper,
    instance: u64,
}

impl<A: RmAlloc> Gp104ContextBackend<'_, A> {
    fn slot(&mut self, descriptor: usize) -> Result<&mut ContextDescriptor, NvStatus> {
        self.descriptors
            .get_mut(descriptor)
            .and_then(Option::as_mut)
            .ok_or(INVALID_OBJECT)
    }

    fn recorded_slot(&mut self, group: ContextGroup, engine: u32) -> Result<usize, NvStatus> {
        self.lookup(group, engine)?.ok_or(INVALID_OBJECT)
    }
}

impl<A: RmAlloc> Gp104VideoContextMemory for Gp104ContextBackend<'_, A> {
    type Channel = ContextGroup;
    type Descriptor = usize;

    fn lookup(&mut self, group: ContextGroup, engine: u32) -> Result<Option<usize>, NvStatus> {
        Ok(self.descriptors.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|desc| desc.record == Some((group, engine)))
        }))
    }

    fn describe(&mut self, bytes: u32, alignment: u32, cpu_cache: u32) -> Result<usize, NvStatus> {
        if bytes != CONTEXT_BYTES || alignment != CONTEXT_ALIGNMENT {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.descriptors
            .insert(ContextDescriptor {
                record: None,
                mapping: None,
                mapping_unconfirmed: false,
                backing: None,
                cpu_cache,
            })
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)
    }

    fn attach_gpu(&mut self, descriptor: usize) -> Result<(), NvStatus> {
        // The ledger, OS allocation, and framebuffer heap all belong to this GPU.
        self.slot(descriptor).map(|_| ())
    }

    fn allocate(
        &mut self,
        descriptor: usize,
        placements: &[ContextAperture],
    ) -> Result<(), NvStatus> {
        let slot = self
            .descriptors
            .get_mut(descriptor)
            .and_then(Option::as_mut)
            .ok_or(INVALID_OBJECT)?;
        if slot.backing.is_some() {
            return Err(NvStatus::STATE_IN_USE);
        }
        slot.backing = Some(Gp104ContextBacking::allocate(
            self.gpu,
            self.os,
            self.framebuffer,
            slot.cpu_cache,
            placements,
        )?);
        Ok(())
    }

    fn clear_cpu(&mut self, descriptor: usize, bytes: u32) -> Result<(), NvStatus> {
        if bytes != CONTEXT_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let backing = self
            .descriptors
            .as_slice()
            .get(descriptor)
            .and_then(Option::as_ref)
            .and_then(|slot| slot.backing.as_ref())
            .ok_or(INVALID_OBJECT)?;
        backing.clear(self.gpu, self.os, self.framebuffer)
    }

    fn record(
        &mut self,
        group: ContextGroup,
        engine: u32,
        descriptor: usize,
    ) -> Result<(), NvStatus> {
        let existing = self.lookup(group, engine)?;
        let slot = self.slot(descriptor)?;
        if existing.is_some() || slot.record.is_some() {
            return Err(NvStatus::STATE_IN_USE);
        }
        slot.record = Some((group, engine));
        Ok(())
    }

    fn reusable(&mut self, descriptor: usize) -> bool {
        self.slot(descriptor)
            .is_ok_and(|slot| slot.mapping.is_some() && !slot.mapping_unconfirmed)
    }

    fn map_gpu(&mut self, group: ContextGroup, engine: u32) -> Result<(), ContextMapError> {
        let index = self.recorded_slot(group, engine)?;
        let slot = self.descriptors[index].as_mut().ok_or(INVALID_OBJECT)?;
        if slot.mapping.is_none() {
            let backing = slot.backing.as_ref().ok_or(INVALID_OBJECT)?;
            let (aperture, address) = backing.device_address(self.gpu, self.os)?;
            let page = ContextPage {
                aperture,
                address,
                cpu_cache: slot.cpu_cache,
            };
            match self.mapper.map_page(self.gpu, group, page) {
                Ok(va) => {
                    slot.mapping = Some(ContextMapping {
                        instance: self.instance,
                        va,
                        page,
                    })
                }
                Err(error) => {
                    slot.mapping = error.retained_va.map(|va| ContextMapping {
                        instance: self.instance,
                        va,
                        page,
                    });
                    slot.mapping_unconfirmed = error.retained_va.is_some();
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn detach(&mut self, group: ContextGroup, engine: u32) -> Result<(), NvStatus> {
        let index = self.recorded_slot(group, engine)?;
        let slot = self.descriptors[index].as_mut().ok_or(INVALID_OBJECT)?;
        if let Some(mapping) = &slot.mapping {
            if mapping.instance != self.instance {
                return Err(crate::rmapi::status::OBJECT_NOT_FOUND);
            }
            self.mapper
                .unmap_page(self.gpu, group, mapping.va, mapping.page)?;
            slot.mapping = None;
            slot.mapping_unconfirmed = false;
        }
        Ok(())
    }

    fn forget(&mut self, group: ContextGroup, engine: u32) {
        if let Ok(index) = self.recorded_slot(group, engine) {
            if let Ok(slot) = self.slot(index) {
                if slot.mapping.is_none() {
                    slot.record = None;
                }
            }
        }
    }

    fn free(&mut self, descriptor: usize) {
        let backing = self.slot(descriptor).ok().and_then(|slot| {
            if slot.record.is_none() && slot.mapping.is_none() {
                slot.backing.take()
            } else {
                None
            }
        });
        if let Some(backing) = backing {
            backing.release(self.gpu, self.os, self.framebuffer);
        }
    }

    fn destroy(&mut self, descriptor: usize) {
        if self.slot(descriptor).is_ok_and(|slot| {
            slot.backing.is_none() && slot.record.is_none() && slot.mapping.is_none()
        }) {
            let _ = self.descriptors.clear_slot(descriptor);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadState {
    Unloaded,
    ClassesQueried,
    Loaded,
}

/// Authorization emitted only after the selected engine's firmware has finished
/// loading and its retained class list contains the requested class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gp104ReadyMedia {
    descriptor: u32,
    class: u32,
    layout: Gp104ContextLayout,
}

impl Gp104ReadyMedia {
    pub fn descriptor(self) -> u32 {
        self.descriptor
    }

    pub fn class(self) -> u32 {
        self.class
    }

    pub fn contexts(self) -> Gp104MediaContextOwner {
        Gp104MediaContextOwner {
            ready: self,
            active_contexts: 0,
        }
    }
}

/// State of one of GP104's two MSENC Falcons. The caller accounts for Falcon
/// attach, load and unload independently of per-channel contexts.
pub struct Gp104EncoderOwner<B> {
    instance: u8,
    layout: Gp104ContextLayout,
    classes: Option<B>,
    state: LoadState,
    active_contexts: u32,
}

impl<B: AsMut<[u32]> + AsRef<[u32]>> Gp104EncoderOwner<B> {
    /// _nv046276rm and _nv043743rm. The class list is installed once the
    /// original initialization and load prerequisites are satisfied.
    pub fn new(instance: u8, pte_selector: u8) -> Result<Self, NvStatus> {
        if instance >= 2 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(Self {
            instance,
            layout: Gp104ContextLayout::from_selector(pte_selector)?,
            classes: None,
            state: LoadState::Unloaded,
            active_contexts: 0,
        })
    }

    /// Class-list portion of Falcon StateLoad. Both queries see the same
    /// registered rows under the caller's lock. The allocation outlives
    /// individual channels and is released at Falcon unload.
    pub fn load_registered_classes(
        &mut self,
        rows: impl Iterator<Item = (u32, u32)> + Clone,
        suppressed: &[u32],
        allocate_words: impl FnOnce(usize) -> Option<B>,
    ) -> Result<(), NvStatus> {
        use crate::rmapi::providers::class_db::registered_classes;
        if self.state != LoadState::Unloaded {
            return Err(NvStatus::STATE_IN_USE);
        }
        let engine = self.engine_key();
        let count = registered_classes(rows.clone(), engine, suppressed).count();
        if count != 0 {
            let mut buffer = allocate_words(count).ok_or(crate::rmapi::status::NO_MEMORY)?;
            let words = buffer.as_mut();
            if words.len() != count {
                return Err(INVALID_STATE);
            }
            for (slot, class) in words
                .iter_mut()
                .zip(registered_classes(rows, engine, suppressed))
            {
                *slot = class;
            }
            self.classes = Some(buffer);
        }
        self.state = LoadState::ClassesQueried;
        Ok(())
    }

    /// The common loader sets Falcon+0x584 only after the selected boot method
    /// succeeds. A failed start leaves the class allocation owned for unload.
    pub fn finish_load(
        &mut self,
        start: impl FnOnce() -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if self.state != LoadState::ClassesQueried {
            return Err(INVALID_STATE);
        }
        start()?;
        self.state = LoadState::Loaded;
        Ok(())
    }

    pub fn retire(&mut self) -> Result<(), NvStatus> {
        if self.active_contexts != 0 {
            return Err(NvStatus::STATE_IN_USE);
        }
        self.classes = None;
        self.state = LoadState::Unloaded;
        Ok(())
    }

    pub fn engine_key(&self) -> u32 {
        0xe97b_6c00 | u32::from(self.instance)
    }

    /// Produce an admission token tied to the retained original class and layout.
    /// The runtime must drain all channel contexts before unloading this owner.
    pub fn ready_media(&self, class: u32) -> Option<Gp104ReadyMedia> {
        if self.state != LoadState::Loaded
            || !self
                .classes
                .as_ref()
                .is_some_and(|classes| classes.as_ref().contains(&class))
        {
            return None;
        }
        Some(Gp104ReadyMedia {
            descriptor: self.engine_key(),
            class,
            layout: self.layout,
        })
    }

    /// _nv028380rm validates the attached owner and class, then constructs,
    /// clears, records and maps the shared channel-group context as needed.
    pub fn allocate<M: Gp104VideoContextMemory>(
        &mut self,
        memory: &mut M,
        channel: Option<M::Channel>,
        class: u32,
        fixed_context: bool,
    ) -> Result<(), NvStatus> {
        let channel = channel.ok_or(INVALID_CHANNEL)?;
        if self.state != LoadState::Loaded {
            return Err(INVALID_STATE);
        }
        if !self
            .classes
            .as_ref()
            .is_some_and(|classes| classes.as_ref().contains(&class))
        {
            return Err(INVALID_OBJECT);
        }
        let engine = self.engine_key();
        if fixed_context {
            return Ok(());
        }
        allocate_context(
            memory,
            channel,
            engine,
            self.layout,
            &mut self.active_contexts,
        )
    }

    /// _nv028474rm lifetime. Keep the recorded buffer if the device may still
    /// reference it after a failed detach.
    pub fn release<M: Gp104VideoContextMemory>(
        &mut self,
        memory: &mut M,
        channel: M::Channel,
        fixed_context: bool,
    ) -> Result<(), NvStatus> {
        if fixed_context {
            return Ok(());
        }
        let engine = self.engine_key();
        release_context(memory, channel, engine, &mut self.active_contexts)
    }
}

/// Resource lifetime of the client's channels. The signed worker separately
/// retains the class allocation and firmware until these contexts are drained.
pub struct Gp104MediaContextOwner {
    ready: Gp104ReadyMedia,
    active_contexts: u32,
}

impl Gp104MediaContextOwner {
    pub fn ready(&self) -> Gp104ReadyMedia {
        self.ready
    }

    pub fn is_idle(&self) -> bool {
        self.active_contexts == 0
    }

    pub fn allocate<M: Gp104VideoContextMemory>(
        &mut self,
        memory: &mut M,
        channel: M::Channel,
        class: u32,
    ) -> Result<(), NvStatus> {
        if class != self.ready.class {
            return Err(INVALID_OBJECT);
        }
        allocate_context(
            memory,
            channel,
            self.ready.descriptor,
            self.ready.layout,
            &mut self.active_contexts,
        )
    }

    pub fn release<M: Gp104VideoContextMemory>(
        &mut self,
        memory: &mut M,
        channel: M::Channel,
    ) -> Result<(), NvStatus> {
        release_context(
            memory,
            channel,
            self.ready.descriptor,
            &mut self.active_contexts,
        )
    }
}

fn allocate_context<M: Gp104VideoContextMemory>(
    memory: &mut M,
    channel: M::Channel,
    engine: u32,
    layout: Gp104ContextLayout,
    active_contexts: &mut u32,
) -> Result<(), NvStatus> {
    if let Some(descriptor) = memory.lookup(channel, engine)? {
        return if memory.reusable(descriptor) {
            Ok(())
        } else {
            Err(INVALID_STATE)
        };
    }

    let (cpu_cache, placements) = layout.placement();
    let descriptor = memory.describe(CONTEXT_BYTES, CONTEXT_ALIGNMENT, cpu_cache)?;
    let result = memory
        .attach_gpu(descriptor)
        .and_then(|()| memory.allocate(descriptor, placements))
        .and_then(|()| memory.clear_cpu(descriptor, CONTEXT_BYTES))
        .and_then(|()| memory.record(channel, engine, descriptor));
    if let Err(error) = result {
        memory.free(descriptor);
        memory.destroy(descriptor);
        return Err(error);
    }
    if let Err(error) = memory.map_gpu(channel, engine) {
        if error.retained_va.is_some() {
            // Keep the memory descriptor and VA reservation until the VAS
            // owner confirms that a possibly visible mapping has gone.
            *active_contexts += 1;
        } else {
            memory.forget(channel, engine);
            memory.free(descriptor);
            memory.destroy(descriptor);
        }
        return Err(error.status);
    }
    *active_contexts += 1;
    Ok(())
}

fn release_context<M: Gp104VideoContextMemory>(
    memory: &mut M,
    channel: M::Channel,
    engine: u32,
    active_contexts: &mut u32,
) -> Result<(), NvStatus> {
    let Some(descriptor) = memory.lookup(channel, engine)? else {
        return Ok(());
    };
    if *active_contexts == 0 {
        return Err(INVALID_STATE);
    }
    memory.detach(channel, engine)?;
    memory.forget(channel, engine);
    memory.free(descriptor);
    memory.destroy(descriptor);
    *active_contexts -= 1;
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use self::std::vec::Vec;
    use super::*;

    const CLASS: u32 = 0xc2b7;
    const CHANNEL: u32 = 17;
    const ENGINE: u32 = 0xe97b_6c01;
    const DESCRIPTOR: u32 = 19;
    const TIMEOUT: NvStatus = NvStatus(0x65);

    #[derive(Default)]
    struct Memory {
        calls: Vec<&'static str>,
        fail: Option<&'static str>,
        recorded: bool,
    }

    impl Memory {
        fn step(&mut self, operation: &'static str) -> Result<(), NvStatus> {
            self.calls.push(operation);
            if self.fail == Some(operation) {
                Err(TIMEOUT)
            } else {
                Ok(())
            }
        }
    }

    impl Gp104VideoContextMemory for Memory {
        type Channel = u32;
        type Descriptor = u32;

        fn lookup(&mut self, channel: u32, engine: u32) -> Result<Option<u32>, NvStatus> {
            assert_eq!((channel, engine), (CHANNEL, ENGINE));
            self.step("lookup")?;
            Ok(self.recorded.then_some(DESCRIPTOR))
        }

        fn describe(&mut self, bytes: u32, alignment: u32, area: u32) -> Result<u32, NvStatus> {
            assert_eq!((bytes, alignment, area), (0x1000, 0x100, 2));
            self.step("describe")?;
            Ok(DESCRIPTOR)
        }

        fn attach_gpu(&mut self, descriptor: u32) -> Result<(), NvStatus> {
            assert_eq!(descriptor, DESCRIPTOR);
            self.step("attach_gpu")
        }

        fn allocate(
            &mut self,
            descriptor: u32,
            placements: &[ContextAperture],
        ) -> Result<(), NvStatus> {
            assert_eq!(descriptor, DESCRIPTOR);
            assert_eq!(placements, [ContextAperture::Framebuffer]);
            self.step("allocate")
        }

        fn clear_cpu(&mut self, descriptor: u32, bytes: u32) -> Result<(), NvStatus> {
            assert_eq!((descriptor, bytes), (DESCRIPTOR, 0x1000));
            self.step("map_cpu")
                .map_err(|_| NvStatus::INSUFFICIENT_RESOURCES)?;
            self.step("unmap_cpu")
        }

        fn record(&mut self, channel: u32, engine: u32, descriptor: u32) -> Result<(), NvStatus> {
            assert_eq!((channel, engine, descriptor), (CHANNEL, ENGINE, DESCRIPTOR));
            assert!(!self.recorded);
            self.step("record")?;
            self.recorded = true;
            Ok(())
        }

        fn reusable(&mut self, _: u32) -> bool {
            self.recorded
        }

        fn map_gpu(&mut self, channel: u32, engine: u32) -> Result<(), ContextMapError> {
            assert_eq!((channel, engine), (CHANNEL, ENGINE));
            assert!(self.recorded);
            self.step("map_gpu").map_err(ContextMapError::from)
        }

        fn detach(&mut self, channel: u32, engine: u32) -> Result<(), NvStatus> {
            assert_eq!((channel, engine), (CHANNEL, ENGINE));
            assert!(self.recorded);
            self.step("detach")
        }

        fn forget(&mut self, channel: u32, engine: u32) {
            assert_eq!((channel, engine), (CHANNEL, ENGINE));
            assert!(self.recorded);
            self.calls.push("forget");
            self.recorded = false;
        }

        fn free(&mut self, descriptor: u32) {
            assert_eq!(descriptor, DESCRIPTOR);
            assert!(!self.recorded);
            self.calls.push("free");
        }

        fn destroy(&mut self, descriptor: u32) {
            assert_eq!(descriptor, DESCRIPTOR);
            self.calls.push("destroy");
        }
    }

    #[test]
    fn gp104_media_leaf_matches_original_v2_writer() {
        let mut page = ContextPage {
            aperture: ContextAperture::Framebuffer,
            address: 0x7fdf79000,
            cpu_cache: 1,
        };
        assert_eq!(page.leaf(), Ok(0x7fdf7901));
        page.aperture = ContextAperture::System;
        assert_eq!(page.leaf(), Ok(0x7fdf790f));
        page.cpu_cache = 0;
        assert_eq!(page.leaf(), Ok(0x7fdf790d));
    }

    #[test]
    fn gp104_owner_uses_original_placement_order() {
        use ContextAperture::{Framebuffer, System};
        for (selector, area, placements) in [
            (0, 1, &[Framebuffer, System][..]),
            (1, 0, &[System][..]),
            (2, 1, &[System][..]),
            (3, 2, &[Framebuffer][..]),
        ] {
            for instance in 0..=1 {
                let owner = Gp104EncoderOwner::<Vec<u32>>::new(instance, selector).unwrap();
                assert_eq!(owner.engine_key(), 0xe97b_6c00 | u32::from(instance));
                assert_eq!(owner.layout.placement(), (area, placements));
            }
        }
    }

    #[test]
    fn gp104_class_array_is_owned_until_falcon_unload() {
        use crate::rmapi::providers::class_db::{records_for_arch, Stage};
        let records = || records_for_arch([0x130, 4, 0xa1], Stage::Constructed);
        let mut owner = Gp104EncoderOwner::<Vec<u32>>::new(1, 3).unwrap();
        assert_eq!(
            owner.load_registered_classes(records(), &[], |count| {
                assert_eq!(count, 1);
                None
            }),
            Err(crate::rmapi::status::NO_MEMORY)
        );
        assert_eq!(owner.state, LoadState::Unloaded);
        owner
            .load_registered_classes(records(), &[], |count| Some(std::vec![0; count]))
            .unwrap();
        assert_eq!(owner.classes.as_deref(), Some(&[CLASS][..]));
        assert_eq!(owner.finish_load(|| Err(TIMEOUT)), Err(TIMEOUT));
        assert_eq!(
            owner.allocate(&mut Memory::default(), Some(CHANNEL), CLASS, false),
            Err(INVALID_STATE)
        );
        assert_eq!(
            owner.load_registered_classes(records(), &[], |_| panic!()),
            Err(NvStatus::STATE_IN_USE)
        );
        owner.retire().unwrap();
        owner
            .load_registered_classes(records(), &[CLASS], |_| panic!())
            .unwrap();
        assert!(owner.classes.is_none());
        owner.finish_load(|| Ok(())).unwrap();
        assert_eq!(
            owner.allocate(&mut Memory::default(), Some(CHANNEL), CLASS, false),
            Err(INVALID_OBJECT)
        );
    }

    #[test]
    fn gp104_context_owner_matches_original_transaction_order() {
        for failure in [
            None,
            Some("describe"),
            Some("attach_gpu"),
            Some("allocate"),
            Some("map_cpu"),
            Some("record"),
            Some("map_gpu"),
        ] {
            let mut owner = Gp104EncoderOwner::new(1, 3).unwrap();
            let mut memory = Memory {
                fail: failure,
                ..Memory::default()
            };
            assert_eq!(
                owner.allocate(&mut memory, None, CLASS, false),
                Err(INVALID_CHANNEL)
            );
            assert_eq!(
                owner.allocate(&mut memory, Some(CHANNEL), CLASS, false),
                Err(INVALID_STATE)
            );
            owner
                .load_registered_classes([(CLASS, ENGINE)].into_iter(), &[], |count| {
                    Some(std::vec![0u32; count])
                })
                .unwrap();
            owner.finish_load(|| Ok(())).unwrap();
            assert_eq!(
                owner.allocate(&mut memory, Some(CHANNEL), 0xc3b7, false),
                Err(INVALID_OBJECT)
            );
            assert!(memory.calls.is_empty());
            let result = owner.allocate(&mut memory, Some(CHANNEL), CLASS, false);
            let sequence = [
                "lookup",
                "describe",
                "attach_gpu",
                "allocate",
                "map_cpu",
                "unmap_cpu",
                "record",
                "map_gpu",
            ];
            if let Some(failure) = failure {
                let cut = sequence.iter().position(|&step| step == failure).unwrap();
                let mut expected = sequence[..=cut].to_vec();
                if failure == "map_gpu" {
                    expected.push("forget");
                }
                if failure != "describe" {
                    expected.extend(["free", "destroy"]);
                }
                let status = if failure == "map_cpu" {
                    NvStatus::INSUFFICIENT_RESOURCES
                } else {
                    TIMEOUT
                };
                assert_eq!(result, Err(status));
                assert_eq!(memory.calls, expected);
                assert!(!memory.recorded);
                owner.retire().unwrap();
                continue;
            }
            assert_eq!(result, Ok(()));
            assert_eq!(memory.calls, sequence);
            assert_eq!(owner.retire(), Err(NvStatus::STATE_IN_USE));
            memory.calls.clear();
            assert_eq!(
                owner.allocate(&mut memory, Some(CHANNEL), CLASS, false),
                Ok(())
            );
            assert_eq!(memory.calls, ["lookup"]);

            memory.calls.clear();
            memory.fail = Some("detach");
            assert_eq!(owner.release(&mut memory, CHANNEL, false), Err(TIMEOUT));
            assert_eq!(memory.calls, ["lookup", "detach"]);
            assert!(memory.recorded);
            assert_eq!(owner.retire(), Err(NvStatus::STATE_IN_USE));

            memory.calls.clear();
            memory.fail = None;
            assert_eq!(owner.release(&mut memory, CHANNEL, false), Ok(()));
            assert_eq!(
                memory.calls,
                ["lookup", "detach", "forget", "free", "destroy"]
            );
            assert!(!memory.recorded);
            owner.retire().unwrap();
        }
    }
}
