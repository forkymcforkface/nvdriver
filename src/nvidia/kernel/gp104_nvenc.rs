//! Lifetime of the GP104 non-light-secure encoder image in framebuffer memory.
use core::slice;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    clock_gating::{self, FEATURE_BLCG, FEATURE_SLCG},
    clock_gating_providers as clock_providers,
    firmware_pack::{Gp104Nvenc, Record},
    firmware_unpack::{self, Limits, Workspace},
    gp104_nvenc::{EngineRegisters, ImageSegments},
    registers::RegisterIo,
};
use nv_rs_core::rmapi::status::{INVALID_ARGUMENT, INVALID_STATE, NOT_SUPPORTED, NO_MEMORY};

const IMAGE_ALLOCATION: u64 = 0x1b000;
const IMAGE_ALIGNMENT: u64 = 0x1000;

pub(crate) trait FramebufferIo: RegisterIo {
    fn allocate_image(&mut self, bytes: u64, alignment: u64) -> Result<u64, NvStatus>;
    fn write_image(&mut self, offset: u64, bytes: &[u8]) -> Result<(), NvStatus>;
    fn flush_image(&mut self) -> Result<(), NvStatus>;
    fn release_image(&mut self, offset: u64, bytes: u64) -> Result<(), NvStatus>;
    /// Original non-LS _nv028679rm -> _nv028678rm, including the selected reset providers.
    fn reset_encoder(&mut self, instance: u32, needs_stop: &mut bool) -> Result<u8, NvStatus>;
    /// The _nv028391rm interface-enable tail followed by OBJMSENC _nv046424rm.
    fn finish_encoder_load(&mut self, instance: u32) -> Result<(), NvStatus>;
    /// Original _nv046446rm unload through the engine owner. Success attests that
    /// the Falcon cannot access its framebuffer backing again without a new load.
    fn stop_encoder(&mut self, instance: u32) -> Result<(), NvStatus>;
}

#[derive(Clone, Copy)]
struct Image {
    offset: u64,
    phase: Phase,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Copied,
    HardwareAccessPossible,
    Started,
}

pub(crate) struct FirmwareOwner {
    images: [Option<Image>; 2],
    needs_stop: [bool; 2],
}

impl FirmwareOwner {
    pub(crate) const fn empty() -> Self {
        Self {
            images: [None; 2],
            needs_stop: [false; 2],
        }
    }

    pub(crate) fn started(&self, instance: u32) -> bool {
        self.images
            .get(instance as usize)
            .is_some_and(|image| image.is_some_and(|image| image.phase == Phase::Started))
    }

    /// The unpublished runtime worker owns the per-engine class allocation.
    /// Linux requests run in sleepable context before framebuffer providers
    /// take their scoped GPU register and allocation locks.
    pub(crate) fn load(
        &mut self,
        pci: *mut core::ffi::c_void,
        instance: u32,
        io: &mut impl FramebufferIo,
    ) -> Result<(), NvStatus> {
        let registers = EngineRegisters::for_instance(instance).ok_or(INVALID_ARGUMENT)?;
        let slot = &mut self.images[instance as usize];
        if slot.is_some() || self.needs_stop[instance as usize] {
            return Err(INVALID_STATE);
        }
        // The PCI token belongs to the caller's live runtime owner.
        let firmware = unsafe { crate::firmware_pack::LoadedPack::request_gp104_runtime(pci) }
            .map_err(|_| NOT_SUPPORTED)?;
        let pack = firmware.pack().map_err(|_| INVALID_ARGUMENT)?;
        let firmware = Gp104Nvenc::non_light_secure(pack, instance).ok_or(NOT_SUPPORTED)?;
        let workspace = crate::nvdec_bringup::Storage::zeroed(core::mem::size_of::<Workspace>())
            .filter(|storage| storage.aligned_for::<Workspace>())
            .ok_or(NO_MEMORY)?;
        // The workspace's all-zero bit pattern is valid and ownership is exclusive.
        let workspace = unsafe { &mut *workspace.pointer.cast::<Workspace>().as_ptr() };
        let bytes = decode(firmware.image, workspace)?;
        let segments = decode(firmware.segments, workspace)?;
        let image_bytes = firmware.image.header.decoded_size;
        let image = decoded_bytes(&bytes, image_bytes);
        let segments = ImageSegments::parse(
            decoded_bytes(&segments, firmware.segments.header.decoded_size),
            image_bytes,
        )
        .ok_or(INVALID_ARGUMENT)?;
        // Reset can enable the Falcon before the image gets an address. The
        // outer retirement must also stop it after a partial reset or allocation failure.
        let version = io.reset_encoder(instance, &mut self.needs_stop[instance as usize])?;
        let offset = io.allocate_image(IMAGE_ALLOCATION, IMAGE_ALIGNMENT)?;
        let state = slot.insert(Image {
            offset,
            phase: Phase::Copied,
        });
        io.write_image(offset, image)?;
        io.flush_image()?;
        // _nv028391rm's non-LS path. The selected OBJMSENC constructor sets
        // both interrupt mask and destination to 0xfff2.
        unsafe extern "C" {
            fn nv_rs_os_busy_us(microseconds: u32);
        }
        unsafe { nv_rs_os_busy_us(1) };
        io.write32(registers.falcon + 0x10, 0xfff2)?;
        io.write32(registers.falcon + 0x1c, 0xfff2)?;
        state.phase = Phase::HardwareAccessPossible;
        registers.boot_framebuffer(io, offset, &segments, version)?;
        registers.interface_enable(io, true)?;
        io.finish_encoder_load(instance)?;
        state.phase = Phase::Started;
        Ok(())
    }

    pub(crate) fn retire(&mut self, io: &mut impl FramebufferIo) -> Result<(), NvStatus> {
        for (instance, slot) in self.images.iter_mut().enumerate().rev() {
            if self.needs_stop[instance] {
                io.stop_encoder(instance as u32)?;
                self.needs_stop[instance] = false;
            }
            if let Some(image) = slot {
                io.release_image(image.offset, IMAGE_ALLOCATION)?;
                *slot = None;
            }
        }
        Ok(())
    }
}

#[inline(never)]
fn decode(
    record: Record<'_>,
    workspace: &mut Workspace,
) -> Result<crate::nvdec_bringup::Storage, NvStatus> {
    let length = record.header.decoded_size as usize;
    let output = crate::nvdec_bringup::Storage::zeroed(length).ok_or(NO_MEMORY)?;
    // The allocation owns exactly length bytes. No other reference observes the decode.
    let target = unsafe { slice::from_raw_parts_mut(output.pointer.cast::<u8>().as_ptr(), length) };
    let limits = Limits {
        max_output: length,
        max_blocks: u32::MAX,
        max_symbols: length as u64,
    };
    firmware_unpack::unpack(record.header, record.stored, target, workspace, limits)
        .map_err(|_| INVALID_ARGUMENT)?;
    Ok(output)
}

fn decoded_bytes(output: &crate::nvdec_bringup::Storage, length: u32) -> &[u8] {
    // The stored initializer and decode owner use the same declared length.
    unsafe { slice::from_raw_parts(output.pointer.cast::<u8>().as_ptr(), length as usize) }
}

/// _nv046424rm, the normal GP104 power-clock branch with no child owning the
/// static encoder tables. The two tables and +6e8 default were selected from
/// the relocated 580.178.04 GP104 initializers.
pub(crate) fn finish_encoder_load(
    lease: &crate::gpu::GpuLease,
    guard: &mut crate::gpu::LockedGpuRegisters,
    registers: EngineRegisters,
) -> Result<(), NvStatus> {
    let pci = guard.pci_token();
    let overrides = unsafe {
        crate::device_software::with(lease, guard, |view| {
            let mut nbsi = crate::timeout_runtime::InitialNbsi(view.platform);
            let mut registry = crate::nvdec_bringup::Registry {
                complete: crate::registry::CompleteDwordRegistry::new(
                    view.registry,
                    view.parent,
                    &mut nbsi,
                ),
                notes: crate::nvdec_bringup::Notes(pci),
            };
            clock_providers::read_registry_overrides(&mut registry, false, false)
        })
    }
    .map_err(|_| INVALID_STATE)??;

    let mut notes = crate::nvdec_bringup::Notes(pci);
    let mut record = clock_providers::FeatureRecord::default();
    let table = registers.falcon;
    let descriptor = clock_gating::engine_descriptor(table);
    let blcg = clock_providers::feature_state(
        &mut notes,
        &overrides.words,
        &mut record,
        FEATURE_BLCG,
        descriptor,
    )? != 1;
    clock_providers::record_feature(&mut notes, &mut record, FEATURE_BLCG, descriptor, blcg)?;
    for &(offset, value) in clock_gating::blcg_table(table) {
        guard.write32(offset, if blcg { value } else { 0 })?;
    }

    let slcg = clock_providers::feature_state(
        &mut notes,
        &overrides.words,
        &mut record,
        FEATURE_SLCG,
        descriptor,
    )? != 1;
    if slcg {
        clock_providers::record_feature(&mut notes, &mut record, FEATURE_SLCG, descriptor, true)?;
    }
    for &(offset, enabled, disabled) in clock_gating::slcg_table(table) {
        guard.write32(offset, if slcg { enabled } else { disabled })?;
    }
    Ok(())
}

/// The signed ACR cycle owns the top-of-heap encoder pages while RM owns all
/// addresses below `limit()`. Allocation occurs before RM admission. Release
/// follows firmware retirement in reverse instance order.
pub(crate) struct FramebufferReservation {
    cursor: u64,
    floor: u64,
    images: u8,
    aperture_lost: bool,
}

impl FramebufferReservation {
    pub(crate) const fn new(cursor: u64, floor: u64) -> Self {
        Self {
            cursor: cursor & !(IMAGE_ALIGNMENT - 1),
            floor,
            images: 0,
            aperture_lost: false,
        }
    }

    pub(crate) const fn limit(&self) -> u64 {
        self.cursor
    }

    /// If restoring the PRAMIN window failed, preserve this reservation and
    /// its GPU lease with the outer ACR quarantine.
    pub(crate) const fn uncertain(&self) -> bool {
        self.aperture_lost
    }

    fn reserve(&mut self, bytes: u64, alignment: u64) -> Result<u64, NvStatus> {
        if bytes != IMAGE_ALLOCATION || alignment != IMAGE_ALIGNMENT || self.images == 2 {
            return Err(INVALID_ARGUMENT);
        }
        self.cursor = self
            .cursor
            .checked_sub(bytes)
            .filter(|&base| base >= self.floor.max(IMAGE_ALIGNMENT))
            .ok_or(NO_MEMORY)?;
        self.images += 1;
        Ok(self.cursor)
    }

    fn release(&mut self, offset: u64, bytes: u64) -> Result<(), NvStatus> {
        if self.aperture_lost
            || self.images == 0
            || offset != self.cursor
            || bytes != IMAGE_ALLOCATION
        {
            return Err(INVALID_STATE);
        }
        self.cursor += bytes;
        self.images -= 1;
        Ok(())
    }
}

pub(crate) struct SignedIo<'a> {
    lease: &'a crate::gpu::GpuLease,
    reservation: &'a mut FramebufferReservation,
    reset_bits: [Option<u8>; 2],
}

impl<'a> SignedIo<'a> {
    pub(crate) fn new(
        lease: &'a crate::gpu::GpuLease,
        reservation: &'a mut FramebufferReservation,
        reset_bits: [Option<u8>; 2],
    ) -> Self {
        Self {
            lease,
            reservation,
            reset_bits,
        }
    }

    fn lock(&self) -> Result<crate::gpu::LockedGpuRegisters, NvStatus> {
        if self.reservation.uncertain() {
            return Err(INVALID_STATE);
        }
        unsafe { self.lease.lock_register_io() }.map_err(|_| INVALID_STATE)
    }

    fn engine(&self, instance: u32) -> Result<(EngineRegisters, u8), NvStatus> {
        let registers = EngineRegisters::for_instance(instance).ok_or(INVALID_ARGUMENT)?;
        let bit = self.reset_bits[instance as usize].ok_or(NOT_SUPPORTED)?;
        Ok((registers, bit))
    }
}

impl RegisterIo for SignedIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.lock()?.read32(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.lock()?.write32(offset, value)
    }
}

impl FramebufferIo for SignedIo<'_> {
    fn allocate_image(&mut self, bytes: u64, alignment: u64) -> Result<u64, NvStatus> {
        self.reservation.reserve(bytes, alignment)
    }

    fn write_image(&mut self, offset: u64, bytes: &[u8]) -> Result<(), NvStatus> {
        if self.reservation.images == 0
            || offset != self.reservation.limit()
            || bytes.len() != 0x1af00
        {
            return Err(INVALID_ARGUMENT);
        }
        let mut guard = self.lock()?;
        match crate::gp107_firmware::write_nvenc_framebuffer(&mut guard, offset, bytes) {
            Ok(()) => Ok(()),
            Err(crate::gp107_firmware::Gp107RuntimeError::Clean(_)) => Err(INVALID_STATE),
            Err(crate::gp107_firmware::Gp107RuntimeError::Uncertain(_)) => {
                self.reservation.aperture_lost = true;
                Err(INVALID_STATE)
            }
        }
    }

    fn flush_image(&mut self) -> Result<(), NvStatus> {
        // The PRAMIN helper has already flushed its posted writes while
        // restoring the original window.
        crate::pci::flush_write_combining();
        Ok(())
    }

    fn release_image(&mut self, offset: u64, bytes: u64) -> Result<(), NvStatus> {
        self.reservation.release(offset, bytes)
    }

    fn reset_encoder(&mut self, instance: u32, needs_stop: &mut bool) -> Result<u8, NvStatus> {
        let (registers, reset_bit) = self.engine(instance)?;
        crate::adapter_start::p4_bar2::reset_encoder(
            self.lease,
            &mut self.lock()?,
            registers,
            reset_bit,
            needs_stop,
        )
    }

    fn finish_encoder_load(&mut self, instance: u32) -> Result<(), NvStatus> {
        let (registers, _) = self.engine(instance)?;
        finish_encoder_load(self.lease, &mut self.lock()?, registers)
    }

    fn stop_encoder(&mut self, instance: u32) -> Result<(), NvStatus> {
        let (registers, reset_bit) = self.engine(instance)?;
        crate::adapter_start::p4_bar2::stop_encoder(
            self.lease,
            &mut self.lock()?,
            registers,
            reset_bit,
        )
    }
}

/// The stock StateLoad class allocations and both firmware images live as long
/// as the signed ACR cycle. RM receives a copy of each admitted class capability.
pub(crate) struct Runtime {
    classes: [Option<
        nv_rs_core::gpu::video_context_gp104::Gp104EncoderOwner<
            crate::p4_firmware::FalconClassWords,
        >,
    >; 2],
    firmware: FirmwareOwner,
    memory: FramebufferReservation,
    topology: nv_rs_core::rmapi::providers::kernel_ce::Gp104Topology,
    placement: u8,
}

impl Runtime {
    pub(crate) fn new(
        cursor: u64,
        floor: u64,
        topology: nv_rs_core::rmapi::providers::kernel_ce::Gp104Topology,
        placement: u8,
    ) -> Self {
        Self {
            classes: [None, None],
            firmware: FirmwareOwner::empty(),
            memory: FramebufferReservation::new(cursor, floor),
            topology,
            placement,
        }
    }

    fn reset_bits(&self) -> [Option<u8>; 2] {
        [0xe97b_6c00, 0xe97b_6c01].map(|descriptor| {
            self.topology
                .media_engine(descriptor)
                .map(|row| row.reset_bit)
        })
    }

    #[inline(never)]
    pub(crate) fn load(
        &mut self,
        lease: &crate::gpu::GpuLease,
        resources: &mut crate::gp107_firmware::Gp107RuntimeResources,
    ) -> Result<(), crate::gp107_firmware::Gp107RuntimeError> {
        use crate::adapter_start::status_errno;
        use crate::gp107_firmware::Gp107RuntimeError::{Clean, Uncertain};
        use nv_rs_core::gpu::video_context_gp104::Gp104EncoderOwner;
        use nv_rs_core::rmapi::providers::class_db::{records_for_arch, Stage};
        let bits = self.reset_bits();
        let rows = records_for_arch([0x130, 4, 0], Stage::Constructed);
        for (instance, bit) in bits.iter().enumerate() {
            if bit.is_none() {
                continue;
            }
            let owner = Gp104EncoderOwner::new(instance as u8, self.placement)
                .map_err(|error| Clean(status_errno(error)))?;
            let owner = self.classes[instance].insert(owner);
            owner
                .load_registered_classes(
                    rows.clone(),
                    &[],
                    crate::p4_firmware::FalconClassWords::allocate,
                )
                .map_err(|error| Clean(status_errno(error)))?;
            let mut io = SignedIo::new(lease, &mut self.memory, bits);
            if let Err(error) = owner.finish_load(|| {
                self.firmware
                    .load(lease.pci_token(), instance as u32, &mut io)
            }) {
                return Err(if self.memory.uncertain() {
                    Uncertain(status_errno(error))
                } else {
                    Clean(status_errno(error))
                });
            }
            resources.encoders[instance] = owner.ready_media(0xc2b7);
        }
        resources.topology = Some(self.topology);
        resources.vram_limit = self.memory.limit();
        Ok(())
    }

    #[inline(never)]
    pub(crate) fn retire(&mut self, lease: &crate::gpu::GpuLease) -> Result<(), i32> {
        let bits = self.reset_bits();
        let mut io = SignedIo::new(lease, &mut self.memory, bits);
        self.firmware
            .retire(&mut io)
            .map_err(crate::adapter_start::status_errno)?;
        for class in self.classes.iter_mut().rev().flatten() {
            class.retire().map_err(crate::adapter_start::status_errno)?;
        }
        Ok(())
    }
}
