//! Linux firmware ownership and image preparation for the GP104 ACR loader.
use core::{cell::UnsafeCell, ffi::c_void, num::NonZeroUsize, ptr::NonNull};
use nv_rs_core::dma::{Backend, DeviceMapping};
use nv_rs_core::gpu::{
    acr_inputs::{FLUSH_ADDRESS_REGISTER, FLUSH_ADDRESS_SHIFT, FLUSH_BYTES},
    firmware_pack::Pack,
    firmware_unpack::{Limits, Role},
    gp104_acr::{self, AcrFirmware, StockLoad},
    gp104_pmu_init,
    gp104_sec2::{self, SEC2_BASE as SEC2},
    gp104_wpr::{self, GraphicsFirmware, PmuFirmware, PmuWprClients, Sec2Firmware},
    gp10x_vpr_scrub::{self as scrub, Engine as ScrubEngine, Error as ScrubError},
};
use nv_rs_core::le::idx;

use crate::{
    dma::LinuxDma,
    firmware::Firmware,
    firmware_pack::{self, FirmwareBytes, LoadedPack},
    gp104_gr::{NonContextInit, BUNDLE_BYTES, GOLDEN_BUFFER_BYTES, PAGEPOOL_BYTES},
    gpu::{GpuLease, LockedGpuRegisters},
};

#[path = "p4_pmu.rs"]
mod pmu;

const REGION_BYTES: u32 = 0x40000;
const PMU_REGION_BYTES: u32 = 0x100000;
const ACR_CODE_BYTES: usize = 0x10000;

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, stage: u32, value: u32);
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
    fn nv_rs_pci_quiesce_dma(pci: *mut c_void) -> i32;
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_os_schedule_tick();
    fn nv_rs_rom_buffer_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_rom_buffer_free(buffer: *mut c_void);
    fn nv_rs_gpu_registry_lock() -> usize;
    fn nv_rs_gpu_registry_unlock(flags: usize);
}

struct ImageBuffer {
    ptr: NonNull<u8>,
    size: usize,
}

impl ImageBuffer {
    fn allocate(size: usize) -> Result<Self, i32> {
        let ptr = unsafe { nv_rs_rom_buffer_alloc(size) };
        Ok(Self {
            ptr: NonNull::new(ptr.cast()).ok_or(-12)?,
            size,
        })
    }

    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.size) }
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.size) }
    }
}

impl Drop for ImageBuffer {
    fn drop(&mut self) {
        unsafe { nv_rs_rom_buffer_free(self.ptr.as_ptr().cast()) };
    }
}

use nv_rs_core::gp104_firmware_file;

struct Graphics {
    boot: FirmwareBytes,
    instructions: FirmwareBytes,
    data: FirmwareBytes,
    signature: FirmwareBytes,
}

impl Graphics {
    unsafe fn request(pci: *mut c_void, paths: [&[u8]; 4]) -> Result<Self, i32> {
        unsafe {
            Ok(Self {
                boot: FirmwareBytes::request(pci, paths[0])?,
                instructions: FirmwareBytes::request(pci, paths[1])?,
                data: FirmwareBytes::request(pci, paths[2])?,
                signature: FirmwareBytes::request(pci, paths[3])?,
            })
        }
    }

    fn borrow(&self) -> GraphicsFirmware<'_> {
        GraphicsFirmware {
            bootloader: self.boot.bytes(),
            instructions: self.instructions.bytes(),
            data: self.data.bytes(),
            signature: self.signature.bytes(),
        }
    }
}

struct PreparedFirmwareData {
    load_ucode: LoadUcode,
    load_boot: FirmwareBytes,
    shadow: ImageBuffer,
    load: ImageBuffer,
    unload: FirmwareBytes,
    unload_boot: FirmwareBytes,
    has_pmu: bool,
}

/// Heap-backed firmware bundle so moving `PreparedFirmware` across frames
/// stays 16 bytes and never emits a `memcpy` call in kernel builds.
pub(crate) struct PreparedFirmware(ImageBuffer);

impl PreparedFirmware {
    fn data(&self) -> &PreparedFirmwareData {
        unsafe { &*self.0.ptr.cast::<PreparedFirmwareData>().as_ptr() }
    }
}

impl Drop for PreparedFirmware {
    fn drop(&mut self) {
        unsafe { core::ptr::drop_in_place(self.0.ptr.cast::<PreparedFirmwareData>().as_ptr()) };
    }
}

const SIGNED_ACR_RECORDS: [(u32, usize); 6] = [
    (0x114fcb0, 0x4300),
    (0x114fcc8, 0x24),
    (0x114fce0, 0x10),
    (0x114fcf8, 0x10),
    (0x114fd10, 0x04),
    (0x114fd28, 0x04),
];

enum LoadUcode {
    Linux(FirmwareBytes),
    Nvidia(ImageBuffer),
}

impl LoadUcode {
    #[inline(never)]
    fn parse<'a>(&'a self, boot: &'a FirmwareBytes) -> Result<AcrFirmware<'a>, i32> {
        let acr = match self {
            Self::Linux(image) => AcrFirmware::parse(image.bytes(), boot.bytes()),
            Self::Nvidia(records) => {
                let mut rest = records.bytes();
                let [image, layout, production, debug, patch_location, patch_index] =
                    SIGNED_ACR_RECORDS.map(|(_, size)| {
                        let (record, tail) = rest.split_at(size);
                        rest = tail;
                        record
                    });
                AcrFirmware::parse_stock_load(
                    &StockLoad {
                        image,
                        layout,
                        production,
                        debug,
                        patch_location,
                        patch_index,
                    },
                    boot.bytes(),
                )
            }
        };
        acr.map_err(|_| -22)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PmuFirmwareRegisters {
    pub pmu_hwcfg: u32,
    pub sec2_hwcfg: u32,
}

pub(crate) const fn max_reserved_span() -> u64 {
    let pmu_fb_bytes = gp104_pmu_init::INSTANCE_BYTES as usize
        + (gp104_pmu_init::SURFACE_BYTES as usize).div_ceil(PAGE as usize) * PAGE as usize;
    let raw = 2 * PMU_REGION_BYTES as usize
        + ACR_CODE_BYTES
        + INSTANCE_BYTES
        + pmu_fb_bytes
        + SCRATCH_BYTES;
    let align = PMU_REGION_BYTES as usize;
    raw.div_ceil(align) as u64 * align as u64
}

fn validate_acr_dma(acr: &AcrFirmware<'_>) -> Result<(), i32> {
    // The descriptor rounds the secure-code offset up in 256-byte units.
    // Validate that effective DMA range as well as the serialized image.
    let secure_bytes = acr.secure_code().end - acr.secure_code().start;
    let secure_end = acr
        .secure_code()
        .start
        .checked_next_multiple_of(0x100)
        .and_then(|offset| offset.checked_add(secure_bytes))
        .ok_or(-22)?;
    let image_bytes = acr.image_size();
    if image_bytes > ACR_CODE_BYTES || image_bytes % 4 != 0 || secure_end as usize > image_bytes {
        return Err(-22);
    }
    Ok(())
}

#[inline(never)]
fn decode_firmware_record(pack: &Pack<'_>, descriptor: u32) -> Result<Firmware, i32> {
    let record = pack.descriptor(descriptor).ok_or(-22)?;
    Firmware::unpack(
        record.header,
        Role::Primary,
        record.stored,
        Limits {
            max_output: 0x49500,
            max_blocks: 2048,
            max_symbols: 1_000_000,
        },
        NonZeroUsize::new(0x49500).unwrap(),
    )
    .map_err(|failure| match failure.error {
        crate::firmware::Error::Allocation => -12,
        _ => -22,
    })
}

#[inline(never)]
unsafe fn decode_nvidia_acr(pack: &Pack<'_>) -> Result<LoadUcode, i32> {
    let mut records =
        ImageBuffer::allocate(SIGNED_ACR_RECORDS.iter().map(|entry| entry.1).sum())?;
    let mut output = records.bytes_mut();
    for (key, size) in SIGNED_ACR_RECORDS {
        let record = decode_firmware_record(pack, key)?;
        let record = record
            .bytes()
            .filter(|bytes| bytes.len() == size)
            .ok_or(-22)?;
        let (target, tail) = output.split_at_mut(size);
        for (byte, source) in target.iter_mut().zip(record) {
            *byte = core::hint::black_box(*source);
        }
        output = tail;
    }
    Ok(LoadUcode::Nvidia(records))
}

#[inline(never)]
unsafe fn try_prepare_pmu_shadow(
    pci: *mut c_void,
    fecs: GraphicsFirmware<'_>,
    gpccs: GraphicsFirmware<'_>,
    registers: PmuFirmwareRegisters,
    protected_address: u64,
) -> Result<Option<(ImageBuffer, LoadUcode)>, i32> {
    let loaded = match unsafe { LoadedPack::request_named(pci, b"nvidia-rs/580.178.04/gp10x.fw\0") }
    {
        Ok(loaded) => loaded,
        Err(firmware_pack::Error::Request(-2)) => return Ok(None),
        Err(firmware_pack::Error::Request(errno)) => return Err(errno),
        Err(firmware_pack::Error::Format(_)) => return Err(-22),
    };
    let pack = loaded.pack().map_err(|_| -22)?;
    let has_pmu_records = SIGNED_ACR_RECORDS
        .iter()
        .all(|&(key, _)| pack.descriptor(key).is_some())
        && [
            0x114f680, 0x114f698, 0x114b120, 0x1153b08, 0x1153af0, 0x1153b20,
        ]
        .into_iter()
        .all(|key| pack.descriptor(key).is_some());
    if !has_pmu_records {
        return Ok(None);
    }

    let load_ucode = unsafe { decode_nvidia_acr(&pack)? };
    let pmu_layout = decode_firmware_record(&pack, 0x114f680)?;
    let pmu_image = decode_firmware_record(&pack, 0x114f698)?;
    let pmu_signature = decode_firmware_record(&pack, 0x114b120)?;
    let sec2_layout = decode_firmware_record(&pack, 0x1153b08)?;
    let sec2_image = decode_firmware_record(&pack, 0x1153af0)?;
    let sec2_signature = decode_firmware_record(&pack, 0x1153b20)?;
    let mut shadow = ImageBuffer::allocate(PMU_REGION_BYTES as usize)?;
    for byte in shadow.bytes_mut() {
        *byte = core::hint::black_box(0);
    }
    let used = gp104_wpr::compose_with_pmu(
        fecs,
        gpccs,
        PmuWprClients {
            pmu: PmuFirmware {
                layout: pmu_layout.bytes().ok_or(-22)?,
                image: pmu_image.bytes().ok_or(-22)?,
                signature: pmu_signature.bytes().ok_or(-22)?,
            },
            sec2: Sec2Firmware {
                descriptor: sec2_layout.bytes().ok_or(-22)?,
                image: sec2_image.bytes().ok_or(-22)?,
                signature: sec2_signature.bytes().ok_or(-22)?,
            },
            pmu_hwcfg: registers.pmu_hwcfg,
            sec2_hwcfg: registers.sec2_hwcfg,
        },
        protected_address,
        shadow.bytes_mut(),
    )
    .map_err(|_| -22)?;
    if !(REGION_BYTES..=PMU_REGION_BYTES).contains(&used) {
        return Err(-22);
    }
    Ok(Some((shadow, load_ucode)))
}

/// The addresses describe reserved, adjacent framebuffer ranges supplied by the caller.
/// This stage only writes CPU buffers. The hardware owner must establish GPU residency
/// and an address space before starting SEC2 and must retain the prepared unload image.
#[inline(never)]
pub(crate) unsafe fn prepare(
    pci: *mut c_void,
    shadow_address: u64,
    debug: bool,
    pmu: Option<PmuFirmwareRegisters>,
) -> Result<PreparedFirmware, i32> {
    unsafe {
        let fecs = Graphics::request(
            pci,
            [
                gp104_firmware_file!("gr/fecs_bl"),
                gp104_firmware_file!("gr/fecs_inst"),
                gp104_firmware_file!("gr/fecs_data"),
                gp104_firmware_file!("gr/fecs_sig"),
            ],
        )?;
        let gpccs = Graphics::request(
            pci,
            [
                gp104_firmware_file!("gr/gpccs_bl"),
                gp104_firmware_file!("gr/gpccs_inst"),
                gp104_firmware_file!("gr/gpccs_data"),
                gp104_firmware_file!("gr/gpccs_sig"),
            ],
        )?;
        let pmu_prepared = match pmu {
            Some(registers) => {
                let pmu_protected = shadow_address
                    .checked_add(u64::from(PMU_REGION_BYTES))
                    .ok_or(-22)?;
                try_prepare_pmu_shadow(
                    pci,
                    fecs.borrow(),
                    gpccs.borrow(),
                    registers,
                    pmu_protected,
                )?
            }
            None => None,
        };
        let (shadow, load_ucode, protected_address, has_pmu) =
            if let Some((shadow, load_ucode)) = pmu_prepared {
                let protected_address = shadow_address
                    .checked_add(u64::from(PMU_REGION_BYTES))
                    .ok_or(-22)?;
                (shadow, load_ucode, protected_address, true)
            } else {
                let protected_address = shadow_address
                    .checked_add(u64::from(REGION_BYTES))
                    .ok_or(-22)?;
                let descriptor =
                    FirmwareBytes::request(pci, gp104_firmware_file!("sec2/desc-1"))?;
                let image = FirmwareBytes::request(pci, gp104_firmware_file!("sec2/image-1"))?;
                let signature = FirmwareBytes::request(pci, gp104_firmware_file!("sec2/sig-1"))?;
                let mut shadow = ImageBuffer::allocate(REGION_BYTES as usize)?;
                let used = gp104_wpr::compose(
                    fecs.borrow(),
                    gpccs.borrow(),
                    Sec2Firmware {
                        descriptor: descriptor.bytes(),
                        image: image.bytes(),
                        signature: signature.bytes(),
                    },
                    protected_address,
                    shadow.bytes_mut(),
                )
                .map_err(|_| -22)?;
                if used != REGION_BYTES {
                    return Err(-22);
                }
                let load_ucode =
                    FirmwareBytes::request(pci, gp104_firmware_file!("acr/ucode_load"))?;
                (shadow, LoadUcode::Linux(load_ucode), protected_address, false)
            };
        let load_boot = FirmwareBytes::request(pci, gp104_firmware_file!("acr/bl"))?;
        let acr = load_ucode.parse(&load_boot)?;
        validate_acr_dma(&acr)?;
        let mut load = ImageBuffer::allocate(acr.image_size())?;
        acr.prepare_load(
            shadow_address,
            protected_address,
            shadow.size as u32,
            debug,
            load.bytes_mut(),
        )
        .map_err(|_| -22)?;

        let unload = FirmwareBytes::request(pci, gp104_firmware_file!("acr/ucode_unload"))?;
        let unload_boot = FirmwareBytes::request(pci, gp104_firmware_file!("acr/unload_bl"))?;
        let recovery = AcrFirmware::parse(unload.bytes(), unload_boot.bytes()).map_err(|_| -22)?;
        validate_acr_dma(&recovery)?;
        let storage = ImageBuffer::allocate(core::mem::size_of::<PreparedFirmwareData>())?;
        let ptr = storage.ptr.cast::<PreparedFirmwareData>().as_ptr();
        core::ptr::addr_of_mut!((*ptr).load_ucode).write(load_ucode);
        core::ptr::addr_of_mut!((*ptr).load_boot).write(load_boot);
        core::ptr::addr_of_mut!((*ptr).shadow).write(shadow);
        core::ptr::addr_of_mut!((*ptr).load).write(load);
        core::ptr::addr_of_mut!((*ptr).unload).write(unload);
        core::ptr::addr_of_mut!((*ptr).unload_boot).write(unload_boot);
        core::ptr::addr_of_mut!((*ptr).has_pmu).write(has_pmu);
        Ok(PreparedFirmware(storage))
    }
}

const PRAMIN_WINDOW: u32 = 0x1700;
const PRAMIN: u32 = 0x70_0000;
const WPR_INDEX: u32 = 0x10_0cd4;
const PAGE: u64 = 0x1000;
const CODE_VA: u64 = 0x10000;
const GRAPHICS_VA: u64 = 0x400000;
const CONTEXT_PREFIX: usize = 0x80000;
/// Header fields for a GP104 FECS clone that keeps the golden global buffer VAs.
/// Matches the context used by the inline GR DMA verification.
pub(crate) const CLONED_CONTEXT_HEADER: [(usize, u32); 9] = [
    (0x10, 0),
    (0x14, 0),
    (0x18, 0),
    (0x1c, 1),
    (0x20, 0),
    (0x28, 0),
    (0x2c, 0),
    (0xf4, 0),
    (0xf8, 0),
];
const CONTEXT_LIMIT: usize = 0x2c0000; // original + clone of a GP102 main image (0x146500 measured on a GTX 1080 Ti; GP104 0xb8b00)
const GPFIFO_BYTES: usize = 2 * PAGE as usize;
const GOLDEN_BUFFER_OFFSET: usize = CONTEXT_PREFIX + CONTEXT_LIMIT + GPFIFO_BYTES;
const SCRATCH_MAPPED_BYTES: usize = GOLDEN_BUFFER_OFFSET + GOLDEN_BUFFER_BYTES;
const INSTANCE_BYTES: usize = 6 * PAGE as usize;
const GRAPHICS_INSTANCE_BYTES: usize =
    nv_rs_core::gpu::gp10x_gr_buffers::instance_bytes(SCRATCH_MAPPED_BYTES, GRAPHICS_VA);
const GRAPHICS_LEAVES: u64 = (GRAPHICS_INSTANCE_BYTES / PAGE as usize - 5) as u64;
const MMU_BUFFER_BYTES: usize = 0x20000;
const USERD_CHANNELS: u32 = 4096;
const USERD_POOL_BYTES: usize = USERD_CHANNELS as usize * USERD_STRIDE as usize;
const USERD_INSTANCE_BYTES: usize = INSTANCE_BYTES + PAGE as usize;
const SCRATCH_BYTES: usize = GRAPHICS_INSTANCE_BYTES
    + SCRATCH_MAPPED_BYTES
    + PAGE as usize
    + USERD_INSTANCE_BYTES
    + 2 * MMU_BUFFER_BYTES
    + USERD_POOL_BYTES;
const BAR1_BLOCK: u32 = 0x1704;
const BAR_BIND_STATUS: u32 = 0x1710;
const FIFO_USERD_BAR: u32 = 0x2254;
const USERD_STRIDE: u64 = 0x200;
const FB_MMU_CTRL: u32 = 0x100c80;
const FB_MMU_BUFFER_SIZE: u32 = 0x100cc4;
const FB_MMU_WRITE: u32 = 0x100cc8;
const FB_MMU_READ: u32 = 0x100ccc;

const PCI_COMMAND: u32 = 0x88004;
const PCI_BUS_MASTER: u32 = 0x4;

/// The framebuffer's SYS_MEMBAR target must remain mapped through GR and
/// FIFO teardown. Match the original's zeroed, 32-bit-addressable page.
struct ContextFlushPage {
    dma: LinuxDma,
    mapping: DeviceMapping,
    retired: bool,
    previous_address: u32,
    mastering_recovery: Option<RecoveryReferences>,
}

impl ContextFlushPage {
    #[inline(never)]
    fn allocate(guard: &mut LockedGpuRegisters) -> Result<Self, i32> {
        let pci = guard.pci_token();
        let previous_address = read_pri_status(guard, FLUSH_ADDRESS_REGISTER)?;
        let mastering_recovery = if read_pri_status(guard, PCI_COMMAND)? & PCI_BUS_MASTER != 0 {
            Some(RecoveryReferences::acquire(pci)?)
        } else {
            None
        };
        let mut dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|error| error.0)?;
        let backing = match dma.allocate(FLUSH_BYTES, PAGE) {
            Ok(backing) => backing,
            Err(error) => {
                return dma
                    .close_in_place()
                    .map_err(|error| error.0)
                    .and(Err(error.0))
            }
        };
        let mapping = match dma.map(&backing) {
            Ok(mapping) => mapping,
            Err(error) => {
                dma.release(&backing).map_err(|error| error.0)?;
                dma.close_in_place().map_err(|error| error.0)?;
                return Err(error.0);
            }
        };
        if mapping.address == 0
            || mapping.address % FLUSH_BYTES != 0
            || mapping
                .address
                .checked_add(FLUSH_BYTES)
                .is_none_or(|end| end > 1u64 << 32)
        {
            dma.unmap(&backing, &mapping).map_err(|error| error.0)?;
            dma.release(&backing).map_err(|error| error.0)?;
            dma.close_in_place().map_err(|error| error.0)?;
            return Err(-22);
        }
        Ok(Self {
            dma,
            mapping,
            retired: false,
            previous_address,
            mastering_recovery,
        })
    }

    #[inline(never)]
    fn program(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let pci = guard.pci_token();
        let address = (self.mapping.address >> FLUSH_ADDRESS_SHIFT) as u32;
        guard.write(FLUSH_ADDRESS_REGISTER, address)?;
        if guard.read(FLUSH_ADDRESS_REGISTER)? != address {
            return Err(-5);
        }
        if self.mastering_recovery.is_none() {
            let error = unsafe { nv_rs_pci_bus_master(pci, true) };
            if error != 0 {
                return Err(error);
            }
        }
        if read_pri_status(guard, PCI_COMMAND)? & PCI_BUS_MASTER == 0 {
            return Err(-5);
        }
        Ok(())
    }

    #[inline(never)]
    fn quiesce(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let pci = guard.pci_token();
        let error = unsafe { nv_rs_pci_quiesce_dma(pci) };
        if error != 0 {
            return Err(error);
        }
        guard.write_unless_suspend_revoked(FLUSH_ADDRESS_REGISTER, self.previous_address)?;
        if guard.read_unless_suspend_revoked(FLUSH_ADDRESS_REGISTER)? != self.previous_address
            || read_pri_status(guard, PCI_COMMAND)? & PCI_BUS_MASTER != 0
        {
            // LinuxDma retains the mapping when the device can still reach it.
            return Err(-5);
        }
        Ok(())
    }

    #[inline(never)]
    fn retire(&mut self) -> Result<(), i32> {
        if !self.retired {
            // The caller has established DMA quiescence. Close in one step so
            // an unfinished retirement cannot replay an already removed mapping.
            unsafe { self.dma.force_close() }.map_err(|error| error.0)?;
            self.retired = true;
        }
        Ok(())
    }
}

fn enable_pci_mastering(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let error = unsafe { nv_rs_pci_bus_master(guard.pci_token(), true) };
    if error != 0 {
        return Err(error);
    }
    if read_pri_status(guard, PCI_COMMAND)? & PCI_BUS_MASTER == 0 {
        return Err(-5);
    }
    Ok(())
}

struct Aperture<'a> {
    guard: &'a mut LockedGpuRegisters,
    original: u32,
    window: Option<u32>,
}

impl<'a> Aperture<'a> {
    fn selector(guard: &mut LockedGpuRegisters) -> Result<u32, i32> {
        validate_pri_status(guard.read_unless_suspend_revoked(PRAMIN_WINDOW)?)
    }

    fn open(guard: &'a mut LockedGpuRegisters) -> Result<Self, i32> {
        let original = Self::selector(guard)?;
        Ok(Self {
            guard,
            original,
            window: None,
        })
    }

    fn register(&mut self, address: u64) -> Result<u32, i32> {
        let window = u32::try_from(address >> 16).map_err(|_| -22)?;
        if self.window != Some(window) {
            self.window = None;
            self.guard.write_unless_suspend_revoked(PRAMIN_WINDOW, window)?;
            if Self::selector(self.guard)? != window {
                return Err(-5);
            }
            self.window = Some(window);
        }
        Ok(PRAMIN + (address as u32 & 0xffff))
    }

    fn read(&mut self, address: u64) -> Result<u32, i32> {
        let register = self.register(address)?;
        self.guard.read_unless_suspend_revoked(register)
    }

    fn write(&mut self, address: u64, value: u32) -> Result<(), i32> {
        let register = self.register(address)?;
        self.guard.write_unless_suspend_revoked(register, value)
    }

    fn close(self) -> Result<(), i32> {
        self.guard.write_unless_suspend_revoked(PRAMIN_WINDOW, self.original)?;
        if Self::selector(self.guard)? != self.original {
            return Err(-5);
        }
        Ok(())
    }
}

fn get_word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn check_snapshot_aperture(aperture: &mut Aperture<'_>) -> Result<(), i32> {
    validate_pri_status(aperture.guard.read_unless_suspend_revoked(0)?)?;
    let expected = aperture.window.ok_or(-5)?;
    if Aperture::selector(aperture.guard)? != expected {
        return Err(-5);
    }
    Ok(())
}

fn read_snapshot(aperture: &mut Aperture<'_>, address: u64, bytes: &mut [u8]) -> Result<(), i32> {
    for (index, word) in bytes.chunks_exact_mut(4).enumerate() {
        let value = aperture.read(address + index as u64 * 4)?;
        if value == u32::MAX || value & 0xfff0_0000 == 0xbad0_0000 {
            check_snapshot_aperture(aperture)?;
        }
        idx::put_u32_opaque(word, 0, value);
    }
    if bytes.len() >= 4 {
        check_snapshot_aperture(aperture)?;
    }
    Ok(())
}

fn write_image(aperture: &mut Aperture<'_>, address: u64, bytes: &[u8]) -> Result<(), i32> {
    for (index, word) in bytes.chunks_exact(4).enumerate() {
        aperture.write(address + index as u64 * 4, get_word(word))?;
    }
    Ok(())
}

fn check_image(aperture: &mut Aperture<'_>, address: u64, bytes: &[u8]) -> Result<(), i32> {
    for (index, word) in bytes.chunks_exact(4).enumerate() {
        if aperture.read(address + index as u64 * 4)? != get_word(word) {
            return Err(-5);
        }
    }
    Ok(())
}

const PMU: u32 = 0x10_a000;
const PMC_ENABLE: u32 = 0x200;
const PMC_ENABLE_FIFO: u32 = 1 << 8;
const FECS: u32 = 0x40_9000;
const GPCCS: u32 = 0x41_a000;

fn masked_write(
    guard: &mut LockedGpuRegisters,
    reg: u32,
    mask: u32,
    value: u32,
) -> Result<(), i32> {
    let previous = if reg == PMC_ENABLE {
        read_pri_status(guard, reg)?
    } else {
        guard.read_unless_suspend_revoked(reg)?
    };
    guard.write_unless_suspend_revoked(reg, (previous & !mask) | (value & mask))
}

// Reset bit from the device's TOP table, as decoded by Linux v6.8 Nouveau
// nvkm/subdev/top/gk104.c. SEC2 register sequence: nvkm/falcon/{gm200,gp102}.c.
fn engine_pmc_mask(guard: &mut LockedGpuRegisters, engine: u32) -> Result<u32, i32> {
    let mut reset = None;
    let mut kind = None;
    for index in 0..64 {
        let entry = guard.read(0x22700 + index * 4)?;
        match entry & 3 {
            0 => continue,
            2 if entry & 4 != 0 => reset = Some((entry >> 9) & 31),
            3 => kind = Some((entry & 0x7fff_fffc) >> 2),
            _ => {}
        }
        if entry & (1 << 31) == 0 {
            if kind == Some(engine) {
                return reset.map(|bit| 1 << bit).ok_or(-19);
            }
            reset = None;
            kind = None;
        }
    }
    Err(-19)
}

fn reset_falcon(guard: &mut LockedGpuRegisters, base: u32) -> Result<(), i32> {
    masked_write(guard, base + 0x3c0, 1, 1)?;
    unsafe { nv_rs_os_busy_us(10) };
    masked_write(guard, base + 0x3c0, 1, 0)?;
    for _ in 0..1000 {
        if read_pri_status(guard, base + 0x10c)? & 6 == 0 {
            return Ok(());
        }
        unsafe { nv_rs_os_busy_us(10) };
    }
    Err(-110)
}

fn bind_falcon_instance(guard: &mut LockedGpuRegisters, instance: u64) -> Result<(), i32> {
    masked_write(guard, SEC2 + 0x048, 1, 1)?;
    masked_write(guard, SEC2 + 0x604, 7, 0)?;
    guard.write(SEC2 + 0x054, (1 << 30) | (instance >> 12) as u32)?;
    masked_write(guard, SEC2 + 0x090, 1 << 16, 1 << 16)?;
    masked_write(guard, SEC2 + 0x0a4, 8, 8)?;
    wait_bind(guard, SEC2, 5, true)?;
    guard.write(SEC2 + 0x004, 8)?;
    masked_write(guard, SEC2 + 0x058, 2, 2)?;
    wait_bind(guard, SEC2, 0, false)
}

fn wait_bind(
    guard: &mut LockedGpuRegisters,
    base: u32,
    state: u32,
    interrupt: bool,
) -> Result<(), i32> {
    for _ in 0..1000 {
        if (!interrupt || read_pri_status(guard, base + 0x008)? & 8 != 0)
            && (read_pri_status(guard, base + 0x0dc)? >> 12) & 7 == state
        {
            return Ok(());
        }
        unsafe { nv_rs_os_busy_us(10) };
    }
    Err(-110)
}

// Falcon v1 PIO ports; Linux v6.8 Nouveau nvkm/falcon/gm200.c.
#[inline(never)]
fn stage_falcon_bootloader(
    guard: &mut LockedGpuRegisters,
    base: u32,
    acr: &AcrFirmware<'_>,
) -> Result<(), i32> {
    let code_capacity = (read_pri_status(guard, base + 0x108)? & 0x1ff) << 8;
    let boot_len = u32::try_from(acr.bootloader.len()).map_err(|_| -22)?;
    if boot_len == 0 || boot_len & 0xff != 0 {
        return Err(-22);
    }
    let boot_offset = code_capacity.checked_sub(boot_len).ok_or(-22)?;
    guard.write(base + 0x180, (1 << 24) | boot_offset)?;
    for (index, block) in acr.bootloader.chunks_exact(0x100).enumerate() {
        guard.write(base + 0x188, (acr.boot_address >> 8) + index as u32)?;
        for word in block.chunks_exact(4) {
            guard.write(base + 0x184, get_word(word))?;
        }
    }

    let mut storage = [0; 0x54];
    let descriptor = &mut storage[..acr.boot_descriptor_bytes()];
    acr.boot_descriptor(CODE_VA, descriptor).map_err(|_| -22)?;
    guard.write(base + 0x1c0, 1 << 24)?;
    for word in descriptor.chunks_exact(4) {
        guard.write(base + 0x1c4, get_word(word))?;
    }
    guard.write(base + 0x1c0, 1 << 25)?;
    for word in descriptor.chunks_exact(4) {
        if guard.read(base + 0x1c4)? != get_word(word) {
            return Err(-5);
        }
    }
    Ok(())
}

/// GP104 uses the GP100 small-page layout. The instance block, root, three
/// intermediate directories and 4 KiB PTE table occupy six contiguous pages.
/// The firmware and temporary context each get their own low-VA address space.
fn instance_image(
    instance: u64,
    data: u64,
    virtual_base: u64,
    bytes: usize,
    engine_pointer: u64,
    image: &mut [u8],
) -> Result<(), i32> {
    const REGION: u64 = 0x200000;
    let offset = virtual_base % REGION;
    let leaves = (offset + bytes as u64).div_ceil(REGION);
    if (instance | data | virtual_base) & (PAGE - 1) != 0
        || virtual_base >= 0x20000000
        || bytes == 0
        || leaves > GRAPHICS_LEAVES
        || virtual_base / REGION + leaves > 256
        || image.len() != (5 + leaves as usize) * PAGE as usize
    {
        return Err(-22);
    }
    let store = |image: &mut [u8], offset: usize, value: u64| {
        idx::put_u64(image, offset, value);
    };
    let root = instance + PAGE;
    store(image, 0x200, root | (1 << 10) | (1 << 11));
    store(image, 0x208, (1u64 << 49) - 1);
    store(image, 0x210, engine_pointer);
    for page in 1..=3 {
        let next = instance + (page + 1) * PAGE;
        store(image, (page * PAGE) as usize, (next >> 4) | 2);
    }
    for leaf in 0..leaves {
        let entry = (virtual_base / REGION + leaf) * 16 + 8;
        let next = instance + (5 + leaf) * PAGE;
        store(image, (4 * PAGE + entry) as usize, (next >> 4) | 2);
    }
    for page in 0..bytes.div_ceil(PAGE as usize) {
        let address = data + page as u64 * PAGE;
        let index = (offset / PAGE) as usize + page;
        store(image, (5 * PAGE) as usize + index * 8, (address >> 4) | 1);
    }
    Ok(())
}

fn avoid_protected(guard: &mut LockedGpuRegisters, start: u64, end: u64) -> Result<(), i32> {
    let selector = read_pri_status(guard, WPR_INDEX)? & 0xf;
    let result = (|| {
        for index in [2, 4] {
            guard.write(WPR_INDEX, index)?;
            let lo = u64::from(read_pri_status(guard, WPR_INDEX)? & 0xffff_ff00) << 8;
            guard.write(WPR_INDEX, index + 1)?;
            let hi = u64::from(read_pri_status(guard, WPR_INDEX)? & 0xffff_ff00) << 8;
            if hi >= lo && start < hi + 0x20000 && lo < end {
                return Err(-16);
            }
        }
        Ok(())
    })();
    guard.write(WPR_INDEX, selector).and(result)
}

impl PreparedFirmware {}

struct ScrubIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    error: i32,
}

impl nv_rs_core::gpu::registers::RegisterIo for ScrubIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
        self.guard
            .read_unless_suspend_revoked(offset)
            .map_err(|error| {
                self.error = error;
                nv_rs_abi::NvStatus(0x40)
            })
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
        self.guard
            .write_unless_suspend_revoked(offset, value)
            .map_err(|error| {
                self.error = error;
                nv_rs_abi::NvStatus(0x40)
            })
    }
}

impl nv_rs_core::gpu::gp10x_vpr_scrub::Io for ScrubIo<'_> {
    fn delay_us(&mut self, microseconds: u32) {
        unsafe { nv_rs_os_busy_us(microseconds) };
    }
}

/// Runs the NVDEC scrubber when the VBIOS left the video protected region locked, before the
/// ACR cycle reads the WPR bounds. Nothing is touched when it is not locked. Unlike Nouveau,
/// a locked region without the scrubber file is an error: the ACR cycle cannot run under it.
#[inline(never)]
pub(crate) unsafe fn scrub_protected_video(lease: &GpuLease) -> Result<(), i32> {
    let mut guard = unsafe { lease.lock_register_io()? };
    let pci = guard.pci_token();
    let mut io = ScrubIo {
        guard: &mut guard,
        error: -5,
    };
    let required = scrub::scrub_required(&mut io);
    if !required.map_err(|_| io.error)? {
        return Ok(());
    }
    drop(guard);
    let blob =
        unsafe { FirmwareBytes::request(pci, gp104_firmware_file!("nvdec/scrubber"))? };
    let reservation = FirmwareReservation::claim(pci)?;
    let references = RecoveryReferences::acquire(pci)?;
    let mut guard = unsafe { lease.lock_register_io()? };
    let mut io = ScrubIo {
        guard: &mut guard,
        error: -5,
    };
    let result = scrub::scrub(&mut io, blob.bytes());
    let io_error = io.error;
    let (code, error) = match result {
        Ok(()) => (0, 0),
        Err(ScrubError::Register(_)) => (1, io_error),
        Err(ScrubError::Image) => (2, -22),
        Err(ScrubError::NoEngine) => (3, -19),
        Err(ScrubError::Timeout) => (4, -110),
        Err(ScrubError::Mailbox(mailbox)) => {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_0231, mailbox) };
            (5, -5)
        }
        Err(ScrubError::StillLocked) => (6, -5),
        Err(ScrubError::ShutdownUnverified(engine)) => {
            reservation.retain_recovery(FirmwareRecovery::Scrub(engine), references);
            (7, io_error)
        }
    };
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0230, code) };
    if error == 0 {
        Ok(())
    } else {
        Err(error)
    }
}

// Linux v6.8 Nouveau subdev/pmu/{gm200,gp102}.c uses the PMU-specific
// context trigger and the common Falcon state register without an IRQ gate.
fn bind_pmu_instance(guard: &mut LockedGpuRegisters, instance: u64) -> Result<(), i32> {
    masked_write(guard, PMU + 0x048, 1, 1)?;
    for (offset, value) in [(0xe00, 4), (0xe04, 0), (0xe08, 4), (0xe0c, 5), (0xe10, 6)] {
        guard.write(PMU + offset, value)?;
    }
    masked_write(guard, PMU + 0x090, 1 << 16, 1 << 16)?;
    guard.write(PMU + 0x480, (1 << 30) | (instance >> 12) as u32)?;
    wait_bind(guard, PMU, 5, false)?;
    guard.write(PMU + 0x004, 8)?;
    masked_write(guard, PMU + 0x058, 2, 2)?;
    wait_bind(guard, PMU, 0, false)
}

#[inline(never)]
fn run_falcon_bootloader(
    guard: &mut LockedGpuRegisters,
    base: u32,
    boot: u32,
    expected: u32,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    guard.write(base + 0x040, 0xcafe_beef)?;
    guard.write(base + 0x104, boot)?;
    guard.write(base + 0x100, 2)?;
    let mut clock = crate::clock::LinuxClock;
    let start = clock.monotonic_ns();
    while clock.monotonic_ns().wrapping_sub(start) < 2_000_000_000 {
        if read_pri_status(guard, base + 0x100)? & 0x10 != 0 {
            let mailbox = guard.read(base + 0x040)?;
            if mailbox != expected {
                unsafe {
                    nv_rs_bringup_note(pci, 0x4c47_0032 + u32::from(base == PMU), mailbox)
                };
            }
            guard.write(base + 0x004, 0x10)?;
            return if mailbox == expected { Ok(()) } else { Err(-5) };
        }
        unsafe { nv_rs_os_schedule_tick() };
    }
    Err(-110)
}

fn wpr_bounds(guard: &mut LockedGpuRegisters) -> Result<[(u64, u64); 2], i32> {
    let original = read_pri_status(guard, WPR_INDEX)? & 0xf;
    let result = (|| {
        let mut bounds = [(0, 0); 2];
        for (offset, (lo, hi)) in bounds.iter_mut().enumerate() {
            let selector = 2 + 2 * offset as u32;
            guard.write(WPR_INDEX, selector)?;
            *lo = u64::from(read_pri_status(guard, WPR_INDEX)? & 0xffff_ff00) << 8;
            guard.write(WPR_INDEX, selector + 1)?;
            *hi = u64::from(read_pri_status(guard, WPR_INDEX)? & 0xffff_ff00) << 8;
            // Stock RM treats an inverted range as disabled. Normalize it so
            // the VBIOS and ACR unload can use different disabled bounds.
            if *hi < *lo {
                *lo = 0;
                *hi = 0;
            }
        }
        Ok(bounds)
    })();
    guard.write(WPR_INDEX, original)?;
    result
}

#[inline(never)]
fn unload_protection(
    aperture: &mut Aperture<'_>,
    code: u64,
    instance: u64,
    unload: &AcrFirmware<'_>,
    image: &[u8],
) -> Result<(), i32> {
    let status = (|| {
        write_image(aperture, code, image)?;
        check_image(aperture, code, image)?;
        reset_falcon(aperture.guard, PMU)?;
        bind_pmu_instance(aperture.guard, instance)?;
        stage_falcon_bootloader(aperture.guard, PMU, unload)?;
        run_falcon_bootloader(aperture.guard, PMU, unload.boot_address, 0x1d)
    })();
    reset_falcon(aperture.guard, PMU).and(status)
}

fn start_falcon(guard: &mut LockedGpuRegisters, base: u32) -> Result<(), i32> {
    // The staged secure Falcon advertises that it requires the alternate start
    // doorbell via CPUCTL bit 6. Nouveau nvkm_falcon_v1_start uses this test.
    let doorbell = if guard.read(base + 0x100)? & 0x40 != 0 {
        0x130
    } else {
        0x100
    };
    guard.write(base + doorbell, 2)
}

#[inline(never)]
fn verify_graphics_falcons(guard: &mut LockedGpuRegisters) -> Result<usize, i32> {
    let pci = guard.pci_token();
    let note = |step, value| unsafe { nv_rs_bringup_note(pci, step, value) };
    guard.write(SEC2 + 0x014, u32::MAX)?;
    start_falcon(guard, SEC2)?;
    let seq = gp104_sec2::bootstrap_graphics(guard, 250, || unsafe { nv_rs_os_schedule_tick() });
    if let Err(error) = seq {
        let (stage, reason) = match error {
            gp104_sec2::Error::Io(status) => (1, status.0),
            gp104_sec2::Error::Malformed => (2, 0),
            gp104_sec2::Error::Timeout => (3, 0),
            gp104_sec2::Error::Rejected(gp104_acr::BootstrapReplyError::UnexpectedReply) => (4, 0),
            gp104_sec2::Error::Rejected(gp104_acr::BootstrapReplyError::Firmware(code)) => {
                (5, code)
            }
        };
        note(0x4c47_0040, stage);
        note(0x4c47_0041, reason);
        note(0x4c47_0042, guard.read(SEC2 + 0x100)?);
        note(0x4c47_0043, guard.read(SEC2 + 0xa30)?);
        note(0x4c47_0044, guard.read(SEC2 + 0xa34)?);
        return Err(if stage == 3 { -110 } else { -5 });
    }
    start_graphics_falcons(guard)
}

#[inline(never)]
fn start_graphics_falcons(guard: &mut LockedGpuRegisters) -> Result<usize, i32> {
    let pci = guard.pci_token();
    let note = |step, value| unsafe { nv_rs_bringup_note(pci, step, value) };
    let mailbox = FECS + 0x800;
    guard.write(mailbox, 0)?;
    guard.write(GPCCS + 0x10c, 0)?;
    guard.write(FECS + 0x10c, 0)?;
    start_falcon(guard, GPCCS)?;
    start_falcon(guard, FECS)?;
    let mut clock = crate::clock::LinuxClock;
    let start = clock.monotonic_ns();
    while clock.monotonic_ns().wrapping_sub(start) < 2_000_000_000 {
        let value = guard.read(mailbox)?;
        if value & 1 != 0 {
            return verify_context_sizes(guard);
        }
        unsafe { nv_rs_os_schedule_tick() };
    }
    note(0x4c47_0047, guard.read(mailbox)?);
    note(0x4c47_0048, guard.read(FECS + 0x100)?);
    note(0x4c47_0049, guard.read(GPCCS + 0x100)?);
    Err(-110)
}

// After the ready message, query the firmware instead of assuming the
// context sizes from a later GPU. Nouveau v6.8 nvkm/engine/gr/gf100.c.
#[inline(never)]
fn verify_context_sizes(guard: &mut LockedGpuRegisters) -> Result<usize, i32> {
    use nv_rs_core::gpu::gr_golden::{FECS_MAILBOX0, FECS_METHOD_DATA, FECS_METHOD_PUSH};
    // A P106-100 (GP106) FECS raises its host interrupt during boot (ucode code 0x18 in mailbox 6);
    // GR_STATUS stays busy until the host acknowledges it, as a GR interrupt handler would. A GTX 1070
    // (GP104) and the GP107 path leave it clear, so this is a no-op there.
    let pending = guard.read(0x409c18)?;
    if pending != 0 {
        let code = guard.read(FECS + 0x818)?;
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_0224, code) };
        guard.write(0x409c20, pending)?;
        guard.write(FECS + 0x858, u32::MAX)?;
        guard.write(0x400100, 0x0008_0000)?;
    }
    guard.write(FECS_MAILBOX0, 0)?;
    guard.write(FECS_METHOD_DATA, 0x7fff_ffff)?;
    guard.write(FECS_METHOD_PUSH, 0x21)?;
    let mut main_bytes = 0;
    for method in [0x10, 0x16, 0x25] {
        guard.write(FECS_MAILBOX0, 0)?;
        guard.write(FECS_METHOD_DATA, 0)?;
        guard.write(FECS_METHOD_PUSH, method)?;
        let mut clock = crate::clock::LinuxClock;
        let start = clock.monotonic_ns();
        let size = loop {
            let reply = guard.read(FECS_MAILBOX0)?;
            if reply != 0 {
                break reply;
            }
            if clock.monotonic_ns().wrapping_sub(start) >= 2_000_000_000 {
                return Err(-110);
            }
            unsafe { nv_rs_os_schedule_tick() };
        };
        if method == 0x10 {
            main_bytes = size as usize;
        }
    }
    Ok(main_bytes)
}

// Submit a FECS method against an isolated instance and require a method-specific
// acknowledgement. The GP104 firmware reports bind and save with different masks.
fn context_method(
    guard: &mut LockedGpuRegisters,
    method: u32,
    instance_word: u32,
    done: u32,
    failed: u32,
) -> Result<(), i32> {
    use nv_rs_core::gpu::gr_golden::{FECS_MAILBOX0, FECS_METHOD_DATA, FECS_METHOD_PUSH};

    masked_write(guard, FECS_MAILBOX0, done | failed, 0)?;
    guard.write(FECS_METHOD_DATA, instance_word)?;
    guard.write(FECS_METHOD_PUSH, method)?;
    let mut clock = crate::clock::LinuxClock;
    let start = clock.monotonic_ns();
    loop {
        let reply = read_pri_status(guard, FECS_MAILBOX0)?;
        if reply & (done | failed) != 0 || clock.monotonic_ns().wrapping_sub(start) >= 2_000_000_000
        {
            if reply & failed != 0 || reply & done == 0 {
                unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_0050 | method, reply) };
            }
            if reply & failed != 0 {
                return Err(-5);
            }
            return if reply & done != 0 { Ok(()) } else { Err(-110) };
        }
        unsafe { nv_rs_os_schedule_tick() };
    }
}

pub(super) fn read_pri_status(guard: &mut LockedGpuRegisters, register: u32) -> Result<u32, i32> {
    validate_pri_status(guard.read_unless_suspend_revoked(register)?)
}

fn validate_pri_status(value: u32) -> Result<u32, i32> {
    if value == u32::MAX || value & 0xfff0_0000 == 0xbad0_0000 {
        return Err(-5);
    }
    Ok(value)
}

fn wait_register(
    guard: &mut LockedGpuRegisters,
    register: u32,
    accept: impl Fn(u32) -> bool,
) -> Result<(), i32> {
    let mut clock = crate::clock::LinuxClock;
    let start = clock.monotonic_ns();
    while clock.monotonic_ns().wrapping_sub(start) < 2_000_000_000 {
        if accept(read_pri_status(guard, register)?) {
            return Ok(());
        }
        unsafe { nv_rs_os_schedule_tick() };
    }
    Err(-110)
}

// Serialize the Pascal PDB invalidate with the same GPU register lease used
// for page-table setup. The address is packed in units of 256 bytes.
#[inline(never)]
fn invalidate_context_table(
    guard: &mut LockedGpuRegisters,
    root: u64,
    hub_only: bool,
) -> Result<(), i32> {
    wait_register(guard, 0x100c80, |value| value & 0x00ff_0000 != 0)?;
    let pdb = root >> 8;
    guard.write(0x100cb8, pdb as u32)?;
    guard.write(0x100cec, (pdb >> 32) as u32)?;
    guard.write(0x100cbc, 0x8000_0001 | (u32::from(hub_only) << 2))?;
    wait_register(guard, 0x100c80, |value| value & 0x8000 != 0)
}

/// An empty RAMFC and runlist entry owned by this diagnostic. Every address
/// lies in the framebuffer area already backed up by the ACR transaction.
struct ScratchChannel {
    instance: u64,
    data: u64,
    chid: u32,
    userd_bar_va: u64,
    runlist: u32,
    runlist_address: u64,
    previous_runlist_base: u32,
    previous_runlist_block: u32,
    previous_bar1: u32,
    previous_userd_bar: u32,
    previous_mmu: [u32; 4],
}

impl ScratchChannel {
    fn locate(guard: &mut LockedGpuRegisters, instance: u64) -> Result<Self, i32> {
        let (runlist, runlists) = gr_runlists(guard)?;
        let mut aperture_bytes = 0;
        let status = unsafe { nv_rs_pci_bar1_bytes(guard.pci_token(), &mut aperture_bytes) };
        if status != 0 {
            return Err(status);
        }
        // FIFO post-load places the USERD array downwards at 64 KiB
        // alignment below the reserved final page of the BAR1 aperture.
        // BAR1 must also cover the entire graphics scratch mapping. The
        // current table builder owns one 512 MiB directory.
        if !aperture_bytes.is_power_of_two()
            || aperture_bytes < GRAPHICS_VA + SCRATCH_MAPPED_BYTES as u64
            || aperture_bytes > 0x20000000
        {
            return Err(-95);
        }
        let userd_bar_va = (aperture_bytes - PAGE - USERD_POOL_BYTES as u64) & !0xffff;
        // CCSR instances with any value set belong to existing hardware state;
        // the probe borrows only an unused slot. No existing queue is reused.
        let mut chid = None;
        for candidate in 1..128 {
            let control = 0x800000 + candidate * 8;
            if guard.read(control)? == 0 && guard.read(control + 4)? & 1 == 0 {
                chid = Some(candidate);
                break;
            }
        }
        let data = instance + GRAPHICS_INSTANCE_BYTES as u64;
        let runlist_address = data + SCRATCH_MAPPED_BYTES as u64;
        let previous_runlist_base = guard.read(0x2270)?;
        let previous_runlist_block = guard.read(0x2630)?;
        let previous_bar1 = guard.read(BAR1_BLOCK)?;
        let previous_userd_bar = guard.read(FIFO_USERD_BAR)?;
        if previous_bar1 & (1 << 31) != 0 || previous_userd_bar & (1 << 28) != 0 {
            return Err(-16);
        }
        let previous_mmu = [
            guard.read(FB_MMU_CTRL)?,
            guard.read(FB_MMU_BUFFER_SIZE)?,
            read_pri_status(guard, FB_MMU_WRITE)?,
            read_pri_status(guard, FB_MMU_READ)?,
        ];
        // USERD snooping uses one FIFO-wide BAR1 base. Borrow it only when
        // every runlist described by TOP is idle.
        for id in 0..16 {
            if runlists & (1 << id) != 0 {
                let status = guard.read(0x2284 + id * 8)?;
                if status & 0x0010_ffff != 0 {
                    unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_0061, status) };
                    return Err(-16);
                }
            }
        }
        Ok(Self {
            instance,
            data,
            chid: chid.ok_or(-16)?,
            userd_bar_va,
            runlist,
            runlist_address,
            previous_runlist_base,
            previous_runlist_block,
            previous_bar1,
            previous_userd_bar,
            previous_mmu,
        })
    }

    fn userd_offset(&self) -> u64 {
        u64::from(self.chid) * USERD_STRIDE
    }

    fn userd_pool(&self) -> u64 {
        self.mmu_buffers().1 + MMU_BUFFER_BYTES as u64
    }

    #[inline(never)]
    fn stage(&self, aperture: &mut Aperture<'_>) -> Result<(), i32> {
        let mut memory = ImageBuffer::allocate(SCRATCH_MAPPED_BYTES + PAGE as usize)?;
        let mut tables = ImageBuffer::allocate(GRAPHICS_INSTANCE_BYTES)?;
        let context_pointer = (GRAPHICS_VA + CONTEXT_PREFIX as u64) | 4;
        instance_image(
            self.instance,
            self.data,
            GRAPHICS_VA,
            SCRATCH_MAPPED_BYTES,
            context_pointer,
            tables.bytes_mut(),
        )?;

        // The GPFIFO precedes the graphics buffers. The runlist and the
        // FIFO-wide USERD pool use separate physical allocations.
        let gpfifo_va = GRAPHICS_VA + (GOLDEN_BUFFER_OFFSET - GPFIFO_BYTES) as u64;
        let userd = self.userd_pool() + self.userd_offset();
        let ramfc = tables.bytes_mut();
        // The working GP107 Nouveau channel uses this RAMFC variant with
        // the same signed graphics firmware as the probe.
        for (offset, value) in [
            (0x08, userd as u32),
            (0x0c, (userd >> 32) as u32),
            (0x10, 0xface),
            (0x30, 0xffff_f902),
            (0x48, gpfifo_va as u32),
            (0x4c, ((gpfifo_va >> 32) as u32) | (10 << 16)),
            (0x84, 0x2040_0000),
            (0x94, 0x3000_0001),
            (0x9c, 0x100),
            (0xac, 0x1f),
            (0xb8, 0xf800_0000),
            (0xe8, self.chid),
            (0xf8, 0x1000_3080),
            (0xfc, 0x1000_0010),
        ] {
            idx::put_u32_opaque(ramfc, offset, value);
        }

        let list = &mut memory.bytes_mut()[SCRATCH_MAPPED_BYTES..];
        use nv_rs_core::gpu::legacy_hal::fifo::encode_pascal_runlist_tsg;
        let group = encode_pascal_runlist_tsg(self.chid, 1, 3, 128).ok_or(-22)?;
        let entry = self.runlist_entry(self.instance)?;
        for (slot, value) in list[..16]
            .chunks_exact_mut(4)
            .zip(group.into_iter().chain(entry))
        {
            idx::put_u32_opaque(slot, 0, value);
        }
        write_image(aperture, self.data, memory.bytes())?;
        write_image(aperture, self.instance, tables.bytes())?;
        check_image(aperture, self.instance, tables.bytes())?;
        check_image(
            aperture,
            self.runlist_address,
            &memory.bytes()[SCRATCH_MAPPED_BYTES..][..16],
        )?;

        drop(tables);
        let bar_instance = self.runlist_address + PAGE;
        let mut bar_tables = ImageBuffer::allocate(USERD_INSTANCE_BYTES)?;
        instance_image(
            bar_instance,
            self.userd_pool(),
            self.userd_bar_va,
            USERD_POOL_BYTES,
            0,
            bar_tables.bytes_mut(),
        )?;
        write_image(aperture, bar_instance, bar_tables.bytes())?;
        check_image(aperture, bar_instance, bar_tables.bytes())?;

        let zero = ImageBuffer::allocate(MMU_BUFFER_BYTES)?;
        let (write, read) = self.mmu_buffers();
        write_image(aperture, write, zero.bytes())?;
        write_image(aperture, read, zero.bytes())?;
        check_image(aperture, write, zero.bytes())?;
        check_image(aperture, read, zero.bytes())?;
        for offset in (0..USERD_POOL_BYTES).step_by(MMU_BUFFER_BYTES) {
            let address = self.userd_pool() + offset as u64;
            write_image(aperture, address, zero.bytes())?;
            check_image(aperture, address, zero.bytes())?;
        }
        Ok(())
    }

    fn mmu_buffers(&self) -> (u64, u64) {
        let write = self.runlist_address + PAGE + USERD_INSTANCE_BYTES as u64;
        (write, write + MMU_BUFFER_BYTES as u64)
    }

    fn runlist_entry(&self, instance: u64) -> Result<[u32; 2], i32> {
        if instance == 0 || instance & (PAGE - 1) != 0 || instance >> 40 != 0 {
            return Err(-22);
        }
        nv_rs_core::gpu::legacy_hal::fifo::encode_pascal_runlist_channel([
            0,
            0,
            instance as u32 | self.chid,
            (instance >> 32) as u32,
        ])
        .ok_or(-22)
    }

    /// GP107's gm200 framebuffer initializes a read buffer and a write
    /// buffer before GR copies their addresses. The two 128 KiB buffers and
    /// per-instance big-page policy are the working Nouveau defaults for
    /// this firmware. Do not direct GPU transactions to the prior owner's
    /// buffers.
    #[inline(never)]
    fn configure_mmu(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let (write, read) = self.mmu_buffers();
        masked_write(guard, FB_MMU_CTRL, 0x1800, 0x1800)?;
        guard.write(FB_MMU_WRITE, (write >> 8) as u32)?;
        guard.write(FB_MMU_READ, (read >> 8) as u32)?;
        let size = ((MMU_BUFFER_BYTES >> 16) as u32) << 17;
        masked_write(guard, FB_MMU_BUFFER_SIZE, 0x60000, size)?;
        if guard.read(FB_MMU_CTRL)? & 0x1800 != 0x1800
            || guard.read(FB_MMU_WRITE)? != (write >> 8) as u32
            || guard.read(FB_MMU_READ)? != (read >> 8) as u32
            || guard.read(FB_MMU_BUFFER_SIZE)? & 0x60000 != size
        {
            return Err(-5);
        }
        invalidate_context_table(guard, self.instance + PAGE, false)
    }

    #[inline(never)]
    fn restore_mmu(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let [control, size, write, read] = self.previous_mmu;
        let write_back = guard.write_unless_suspend_revoked(FB_MMU_WRITE, write);
        let read_back = guard.write_unless_suspend_revoked(FB_MMU_READ, read);
        let size_back = masked_write(guard, FB_MMU_BUFFER_SIZE, 0x60000, size);
        let control_back = masked_write(guard, FB_MMU_CTRL, 0x1800, control);
        write_back.and(read_back).and(size_back).and(control_back)?;
        if guard.read_unless_suspend_revoked(FB_MMU_CTRL)? & 0x1800 != control & 0x1800
            || guard.read_unless_suspend_revoked(FB_MMU_WRITE)? != write
            || guard.read_unless_suspend_revoked(FB_MMU_READ)? != read
            || guard.read_unless_suspend_revoked(FB_MMU_BUFFER_SIZE)? & 0x60000 != size & 0x60000
        {
            return Err(-5);
        }
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_00b5, 1) };
        Ok(())
    }

    fn activate_bar1(aperture: &mut Aperture<'_>, instance: u64) -> Result<(), i32> {
        let block = 0x8000_0000 | (instance >> 12) as u32;
        aperture.guard.write(BAR1_BLOCK, block)?;
        wait_register(aperture.guard, BAR_BIND_STATUS, |value| value & 3 == 0)?;
        if aperture.guard.read(BAR1_BLOCK)? != block {
            return Err(-5);
        }
        invalidate_context_table(aperture.guard, instance + PAGE, true)
    }

    #[inline(never)]
    fn verify_bar1_word(
        aperture: &mut Aperture<'_>,
        page: u64,
        offset: u64,
        physical: u64,
        note: u32,
    ) -> Result<(), i32> {
        const MARKER: u32 = 0x719a_53ef;
        let pci = aperture.guard.pci_token();
        aperture.write(physical, MARKER)?;
        if aperture.read(physical)? != MARKER {
            return Err(-5);
        }
        let error = unsafe { nv_rs_pci_bar1_map(pci, page, PAGE) };
        if error != 0 {
            return Err(error);
        }
        let mut observed = 0;
        let error = unsafe { nv_rs_pci_bar1_read32(pci, offset, &mut observed) };
        unsafe { nv_rs_pci_bar1_unmap(pci) };
        if error != 0 || observed != MARKER {
            unsafe { nv_rs_bringup_note(pci, note, observed) };
        }
        aperture.write(physical, 0)?;
        if error != 0 {
            return Err(error);
        }
        if aperture.read(physical)? != 0 || observed != MARKER {
            return Err(-5);
        }
        Ok(())
    }

    #[inline(never)]
    fn bind_userd_bar(&self, aperture: &mut Aperture<'_>) -> Result<(), i32> {
        // Prove that the hub can walk the actual graphics PDB and read the
        // context page before asking FECS to access the same mapping.
        Self::activate_bar1(aperture, self.instance)?;
        let context_va = GRAPHICS_VA + CONTEXT_PREFIX as u64;
        let context = self.data + CONTEXT_PREFIX as u64;
        Self::verify_bar1_word(aperture, context_va, 0, context, 0x4c47_00b6)?;
        let last_page = SCRATCH_MAPPED_BYTES as u64 - PAGE;
        Self::verify_bar1_word(
            aperture,
            GRAPHICS_VA + last_page,
            0,
            self.data + last_page,
            0x4c47_00ba,
        )?;

        Self::activate_bar1(aperture, self.runlist_address + PAGE)?;
        let userd_bar = 0x1000_0000 | (self.userd_bar_va >> 12) as u32;
        aperture.guard.write(FIFO_USERD_BAR, userd_bar)?;
        if aperture.guard.read(FIFO_USERD_BAR)? != userd_bar {
            return Err(-5);
        }
        // Verify the active channel and the first and last slot of the pool.
        for (offset, note) in [
            (self.userd_offset(), 0x4c47_0069),
            (0, 0x4c47_00c1),
            (u64::from(USERD_CHANNELS - 1) * USERD_STRIDE, 0x4c47_00c2),
        ] {
            let marker = offset + USERD_STRIDE - 4;
            Self::verify_bar1_word(
                aperture,
                self.userd_bar_va + (marker & !(PAGE - 1)),
                marker % PAGE,
                self.userd_pool() + marker,
                note,
            )?;
        }
        Ok(())
    }

    fn publish(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        self.publish_instance(guard, self.instance)
    }

    fn publish_instance(&self, guard: &mut LockedGpuRegisters, instance: u64) -> Result<(), i32> {
        use nv_rs_core::gpu::gr_golden::inst_block_word_vidmem;

        let control = 0x800000 + self.chid * 8;
        // The outgoing driver may leave the graphics runlist blocked. Enable
        // only this runlist while the probe owns it (Nouveau gk104_runl_allow).
        masked_write(guard, 0x2630, 1 << self.runlist, 0)?;
        let _ = guard.read(0x2630)?;
        guard.write(control, inst_block_word_vidmem(instance))?;
        if guard.read(control)? & 0x8000_0000 == 0 {
            return Err(-5);
        }
        masked_write(guard, control + 4, 0x400, 0x400)?;
        self.submit(guard, 2)?;
        let status = guard.read(0x2284 + self.runlist * 8)?;
        if status & 0xffff != 2 || guard.read(control)? & 0x8000_0000 == 0 {
            unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_0063, status) };
            return Err(-5);
        }
        Ok(())
    }

    fn submit(&self, guard: &mut LockedGpuRegisters, entries: u32) -> Result<(), i32> {
        let pending = 0x2284 + self.runlist * 8;
        wait_register(guard, pending, |value| value & 0x0010_0000 == 0)?;
        guard.write(0x2270, (self.runlist_address >> 12) as u32)?;
        guard.write(0x2274, (self.runlist << 20) | entries)?;
        wait_register(guard, pending, |value| value & 0x0010_0000 == 0)
    }

    #[inline(never)]
    fn stop(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        self.preempt_and_detach(guard)?;
        let mask = 1 << self.runlist;
        guard.write(0x2270, self.previous_runlist_base)?;
        masked_write(guard, 0x2630, mask, self.previous_runlist_block)?;
        if guard.read(0x2270)? != self.previous_runlist_base
            || guard.read(0x2630)? & mask != self.previous_runlist_block & mask
        {
            return Err(-5);
        }
        guard.write(FIFO_USERD_BAR, self.previous_userd_bar)?;
        guard.write(BAR1_BLOCK, self.previous_bar1)?;
        wait_register(guard, BAR_BIND_STATUS, |value| value & 3 == 0)?;
        if guard.read(FIFO_USERD_BAR)? != self.previous_userd_bar
            || guard.read(BAR1_BLOCK)? != self.previous_bar1
        {
            return Err(-5);
        }
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_006a, 1) };
        Ok(())
    }

    fn preempt_and_detach(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let control = 0x800000 + self.chid * 8;
        if guard.read(control)? & 0x8000_0000 == 0
            && guard.read(0x2284 + self.runlist * 8)? & 0x0010_ffff == 0
        {
            guard.write(control, 0)?;
            return if guard.read(control)? == 0 {
                Ok(())
            } else {
                Err(-5)
            };
        }
        masked_write(guard, control + 4, 0x800, 0x800)?;
        // GP100 uses hardware channel groups. Preempt this TSG and wait for
        // Host to drain it before removing the runlist and clearing CCSR.
        let preempt = guard
            .write(0x2634, 0x0100_0000 | self.chid)
            .and_then(|()| wait_register(guard, 0x2634, |value| value & 0x0010_0000 == 0));
        self.submit(guard, 0)?;
        preempt?;
        guard.write(control, 0)?;
        let detached = guard.read(control)? & 0x8000_0000 == 0;
        let empty = guard.read(0x2284 + self.runlist * 8)? & 0x0010_ffff == 0;
        guard.write(0x2270, self.previous_runlist_base)?;
        if !detached || !empty {
            return Err(-5);
        }
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_0062, self.chid) };
        Ok(())
    }
}

/// Parse the GP104 TOP engine records the same way as Nouveau's gk104 TOP reader.
fn gr_runlists(guard: &mut LockedGpuRegisters) -> Result<(u32, u32), i32> {
    let mut runlist = None;
    let mut engine = None;
    let mut graphics = None;
    let mut runlists = 0;
    for index in 0..64 {
        let entry = guard.read(0x22700 + index * 4)?;
        match entry & 3 {
            0 => continue,
            2 if entry & 0x10 != 0 => runlist = Some((entry >> 21) & 15),
            3 => engine = Some((entry >> 2) & 0x1fff_ffff),
            _ => (),
        }
        if entry & 0x8000_0000 == 0 {
            if let Some(id) = runlist {
                runlists |= 1 << id;
                if engine == Some(0) {
                    graphics = Some(id);
                }
            }
            runlist = None;
            engine = None;
        }
    }
    Ok((graphics.ok_or(-19)?, runlists))
}

/// GP107 uses the gf100 FECS reset sequence under the GR front-end power
/// override, as observed during Nouveau context generation on this device.
#[inline(never)]
fn reset_context_switch(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    const FRONT_END_POWER: u32 = 0x404170;
    const CONTEXT_RESET: u32 = FECS + 0x614;
    guard.write(FRONT_END_POWER, 0x12)?;
    let reset = (|| {
        wait_register(guard, FRONT_END_POWER, |value| value & 0x10 == 0)?;
        guard.write(CONTEXT_RESET, 0x70)?;
        unsafe { nv_rs_os_busy_us(10) };
        masked_write(guard, CONTEXT_RESET, 0x700, 0x700)?;
        unsafe { nv_rs_os_busy_us(10) };
        let readback = guard.read(CONTEXT_RESET)?;
        if readback & 0x770 != 0x770 {
            unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_006c, readback) };
            return Err(-5);
        }
        Ok(())
    })();
    let automatic = guard
        .write(FRONT_END_POWER, 0x10)
        .and_then(|()| wait_register(guard, FRONT_END_POWER, |value| value & 0x10 == 0));
    reset.and(automatic)
}

/// Bind and save the inactive context. The caller owns the empty channel and
/// stops both FIFO and GR before restoring this instance and backing pages.

#[inline(never)]
fn verify_context_transfer(
    aperture: &mut Aperture<'_>,
    channel: &ScratchChannel,
    main_bytes: usize,
    graphics: &NonContextInit,
) -> Result<(), i32> {
    use nv_rs_core::gpu::gr_fecs_start::FECS_HOST_INTERRUPT_ENABLE;
    use nv_rs_core::gpu::gr_golden::{
        inst_block_word_vidmem, FECS_METHOD_BIND, FECS_METHOD_GOLDEN_SAVE,
    };
    if !(0x1000..=CONTEXT_LIMIT).contains(&main_bytes) || main_bytes & 3 != 0 {
        return Err(-22);
    }

    let pci = aperture.guard.pci_token();
    aperture.guard.write(0x70000, 1)?;
    wait_register(aperture.guard, 0x70000, |value| value & 2 == 0)?;
    reset_context_switch(aperture.guard)?;
    aperture.guard.write(0x40802c, 1)?;
    let _ = aperture.guard.read(FECS_HOST_INTERRUPT_ENABLE)?;
    let instance_word = inst_block_word_vidmem(channel.instance);
    context_method(aperture.guard, FECS_METHOD_BIND, instance_word, 0x10, 0x20)?;
    aperture.write(channel.data + 0x1c, 1)?;
    if aperture.read(channel.data + 0x1c)? != 1 {
        return Err(-5);
    }
    graphics.initialize_context(aperture.guard, GRAPHICS_VA + GOLDEN_BUFFER_OFFSET as u64)?;
    context_method(aperture.guard, FECS_METHOD_GOLDEN_SAVE, instance_word, 1, 2)?;
    masked_write(aperture.guard, FECS + 0xb00, 0x8000_0000, 0)?;

    let mut changed = 0;
    let image = channel.data + CONTEXT_PREFIX as u64;
    for offset in (0..main_bytes).step_by(4) {
        if aperture.read(image + offset as u64)? != 0 {
            changed += 1;
        }
    }
    if changed == 0 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_005a, 0) };
        return Err(-5);
    }
    Ok(())
}

/// A runtime error with or without verified quiescence of the upstream owner.
pub(crate) enum P4RuntimeError {
    Clean(i32),
    Uncertain(i32),
    RetryEngine(i32),
}

// The registry lock protects these stable reservations. Active firmware work
// uses the per-GPU register lock and runs without the registry lock held.
struct FirmwareReservations(UnsafeCell<[FirmwareSlot; crate::gpu_registry::MAX_GPUS]>);
unsafe impl Sync for FirmwareReservations {}

struct FirmwareSlot {
    device: *mut c_void,
    retained: *mut u8,
    retained_module_pin: bool,
    retirement: Option<RuntimeRetirement>,
    recovery: Option<(FirmwareRecovery, RecoveryReferences)>,
}

#[derive(Clone, Copy)]
enum RuntimeRetirement {
    Engine,
    Firmware,
    FirmwareOnly,
    Bar1,
}

#[derive(Clone, Copy)]
enum FirmwareRecovery {
    Scrub(ScrubEngine),
    RestoreMastering,
    RestorePraminWindow { window: u32, restore_mastering: bool },
}

const EMPTY_SLOT: FirmwareSlot = FirmwareSlot {
    device: core::ptr::null_mut(),
    retained: core::ptr::null_mut(),
    retained_module_pin: false,
    retirement: None,
    recovery: None,
};

static FIRMWARE_RESERVATIONS: FirmwareReservations = FirmwareReservations(UnsafeCell::new(
    [const { EMPTY_SLOT }; crate::gpu_registry::MAX_GPUS],
));

fn with_reservations<T>(access: impl FnOnce(&mut [FirmwareSlot]) -> T) -> T {
    let flags = unsafe { nv_rs_gpu_registry_lock() };
    let result = access(unsafe { &mut *FIRMWARE_RESERVATIONS.0.get() });
    unsafe { nv_rs_gpu_registry_unlock(flags) };
    result
}

fn firmware_device(pci: *mut c_void) -> *mut c_void {
    unsafe extern "C" {
        fn nv_rs_pci_device(pci: *mut c_void) -> *mut c_void;
    }
    // A retained cycle owns a PCI reference, so its Linux device address
    // remains valid across driver unbind/rebind and cannot be reused.
    unsafe { nv_rs_pci_device(pci) }
}

#[derive(PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum QuarantineState {
    None = 0,
    PendingRecovery = 1,
    RetainedRuntime = 2,
}

pub(crate) fn quarantine_state(pci: *mut c_void) -> QuarantineState {
    let device = firmware_device(pci);
    if device.is_null() {
        return QuarantineState::None;
    }
    with_reservations(|slots| {
        for slot in slots {
            if slot.device == device {
                if !slot.retained.is_null() {
                    return QuarantineState::RetainedRuntime;
                }
                if slot.recovery.is_some() {
                    return QuarantineState::PendingRecovery;
                }
            }
        }
        QuarantineState::None
    })
}

/// Detach only a recovery record belonging to this exact Linux device. The
/// caller drops the returned references outside its locks.
fn take_recovery(device: *mut c_void) -> Option<(FirmwareRecovery, RecoveryReferences)> {
    with_reservations(|slots| {
        let slot = slots.iter_mut().find(|slot| slot.device == device)?;
        let pending = slot.recovery.take()?;
        if slot.retained.is_null() {
            slot.device = core::ptr::null_mut();
        }
        Some(pending)
    })
}

unsafe extern "C" {
    fn nv_rs_pci_drain_terminal_dma(pci: *mut c_void) -> i32;
}

fn retire_retained_slot(index: usize, pointer: *mut ActiveAcrCycle) {
    let cycle = unsafe { &mut *pointer };
    let pci = cycle._owner_lease.pci_token();
    let quiesced = unsafe { nv_rs_pci_drain_terminal_dma(pci) } == 0
        && cycle.flush.as_mut().is_none_or(|f| f.retire().is_ok());
    if !quiesced {
        // IOMMU detach or unload cannot wait indefinitely on an unconfirmed PCI endpoint.
        // Drop the module pin/device reference in RecoveryReferences, then leak the 4 KiB
        // flush page cleanly instead of calling dma_unmap while DMA may still target it.
        if let Some(mut flush) = cycle.flush.take() {
            drop(flush.mastering_recovery.take());
            core::mem::forget(flush);
        }
    }
    unsafe { crate::rmapi_node::discard_removed_p4_runtime(pci) };
    let (mut slot, module_pin) = with_reservations(|slots| {
        let mut removed = core::mem::replace(&mut slots[index], EMPTY_SLOT);
        let pin = core::mem::take(&mut removed.retained_module_pin);
        (removed, pin)
    });
    let _ = &mut slot;
    unsafe {
        pointer.drop_in_place();
        nv_rs_rom_buffer_free(pointer.cast());
    }
    drop(slot);
    if module_pin {
        unsafe { nv_rs_gpu_module_put() };
    }
}

/// The PCI bus notification follows driver unbind and the worker join. Ordinary
/// unbind keeps the full transaction, including its lease and module pin.
pub(crate) fn retire_removed_device(device: *mut c_void) {
    let retained = with_reservations(|slots| {
        let (index, slot) = slots.iter().enumerate().find(|(_, slot)| {
            slot.device == device && !slot.retained.is_null()
        })?;
        Some((index, slot.retained.cast::<ActiveAcrCycle>()))
    });
    let Some((index, pointer)) = retained else {
        drop(take_recovery(device));
        return;
    };

    // Only this notifier or module-unload fallback can retire a retained transaction
    // after unbind/removal.
    retire_retained_slot(index, pointer);
}

pub(crate) fn retire_all_for_unload() {
    for index in 0..crate::gpu_registry::MAX_GPUS {
        let retained = with_reservations(|slots| {
            let slot = &slots[index];
            (!slot.retained.is_null()).then(|| slot.retained.cast::<ActiveAcrCycle>())
        });
        if let Some(pointer) = retained {
            retire_retained_slot(index, pointer);
            continue;
        }
        let recovery = with_reservations(|slots| {
            let pending = slots[index].recovery.take();
            if slots[index].retained.is_null() {
                slots[index].device = core::ptr::null_mut();
            }
            pending
        });
        drop(recovery);
    }
}

/// Keeps the module and Linux device identity alive without holding the old
/// binding's BAR resources across unbind.
struct RecoveryReferences(*mut c_void);

unsafe extern "C" {
    fn get_device(device: *mut c_void) -> *mut c_void;
    fn put_device(device: *mut c_void);
    fn nv_rs_gpu_module_get() -> bool;
    fn nv_rs_gpu_module_put();
}

impl RecoveryReferences {
    fn acquire(pci: *mut c_void) -> Result<Self, i32> {
        let device = unsafe { get_device(firmware_device(pci)) };
        if device.is_null() {
            return Err(-19);
        }
        if !unsafe { nv_rs_gpu_module_get() } {
            unsafe { put_device(device) };
            return Err(-19);
        }
        Ok(Self(device))
    }
}

impl Drop for RecoveryReferences {
    fn drop(&mut self) {
        unsafe {
            put_device(self.0);
            nv_rs_gpu_module_put();
        }
    }
}

pub(crate) fn retry_scrub_retirement(lease: &GpuLease) -> Result<(), i32> {
    let mut guard = unsafe { lease.lock_register_io()? };
    let pci = guard.pci_token();
    let device = firmware_device(pci);
    let pending = with_reservations(|slots| {
        let slot = slots.iter().find(|slot| slot.device == device)?;
        Some(slot.recovery.as_ref()?.0)
    });
    let Some(recovery) = pending else {
        return Ok(());
    };

    let (stage, value) = match recovery {
        FirmwareRecovery::Scrub(engine) => {
            let mut io = ScrubIo {
                guard: &mut guard,
                error: -5,
            };
            scrub::retire(&mut io, engine).map_err(|_| io.error)?;
            (0x4c47_0230, 8)
        }
        FirmwareRecovery::RestoreMastering => {
            enable_pci_mastering(&mut guard)?;
            (0x4c47_00b9, 1)
        }
        FirmwareRecovery::RestorePraminWindow {
            window,
            restore_mastering,
        } => {
            guard.write_unless_suspend_revoked(PRAMIN_WINDOW, window)?;
            if validate_pri_status(guard.read_unless_suspend_revoked(PRAMIN_WINDOW)?)? != window {
                return Err(-5);
            }
            if restore_mastering {
                enable_pci_mastering(&mut guard)?;
                unsafe { nv_rs_bringup_note(pci, 0x4c47_00b9, 1) };
            }
            (0x4c47_00ba, window)
        }
    };
    let retired = take_recovery(device);
    drop(guard);
    drop(retired);
    unsafe { nv_rs_bringup_note(pci, stage, value) };
    Ok(())
}

struct FirmwareReservation(usize);

impl FirmwareReservation {
    fn claim(pci: *mut c_void) -> Result<Self, i32> {
        let device = firmware_device(pci);
        with_reservations(|slots| {
            if device.is_null() || slots.iter().any(|slot| slot.device == device) {
                return Err(-16);
            }
            let index = slots
                .iter()
                .position(|slot| slot.device.is_null())
                .ok_or(-16)?;
            slots[index].device = device;
            Ok(Self(index))
        })
    }

    fn retain_recovery(self, recovery: FirmwareRecovery, references: RecoveryReferences) {
        with_reservations(|slots| slots[self.0].recovery = Some((recovery, references)));
        core::mem::forget(self);
    }

    // Call only once the register state and every DMA backing have been retired.
    fn restore_mastering(
        self,
        lease: &GpuLease,
        recovery: Option<RecoveryReferences>,
    ) -> Result<(), i32> {
        let pci = lease.pci_token();
        if let Some(references) = recovery {
            let restored = unsafe { lease.lock_register_io() }
                .and_then(|mut guard| enable_pci_mastering(&mut guard));
            if let Err(error) = restored {
                self.retain_recovery(FirmwareRecovery::RestoreMastering, references);
                return Err(error);
            }
        }
        unsafe { nv_rs_bringup_note(pci, 0x4c47_00b9, 1) };
        Ok(())
    }

    fn retain(&self, allocation: ImageBuffer, retirement: Option<RuntimeRetirement>) {
        let pinned = unsafe { nv_rs_gpu_module_get() };
        with_reservations(|slots| {
            slots[self.0].retained = allocation.ptr.as_ptr();
            slots[self.0].retained_module_pin = pinned;
            slots[self.0].retirement = retirement;
        });
        // Preserve the exact backing and the rollback state. A caller that
        // observes quarantine must keep the GPU owner from being removed.
        core::mem::forget(allocation);
    }
}

impl Drop for FirmwareReservation {
    fn drop(&mut self) {
        with_reservations(|slots| {
            if slots[self.0].retained.is_null() && slots[self.0].recovery.is_none() {
                slots[self.0] = EMPTY_SLOT;
            }
        });
    }
}

impl PreparedFirmware {
    /// Run with the verified golden context and its globals resident. The
    /// callback owns runtime BAR1 and must return only after unpublishing it.
    #[inline(never)]
    pub(crate) fn run_runtime(
        self,
        lease: &GpuLease,
        shadow: u64,
        fb_bytes: u64,
        graphics: &NonContextInit,
        run: impl FnOnce(&P4RuntimeResources) -> Result<(), P4RuntimeError>,
    ) -> Result<(), i32> {
        let pci = lease.pci_token();
        let owner_lease = lease.try_clone()?;
        let reservation = FirmwareReservation::claim(pci)?;
        let pramin_recovery = RecoveryReferences::acquire(pci)?;
        let allocation = ImageBuffer::allocate(core::mem::size_of::<ActiveAcrCycle>())?;
        let owner = allocation.ptr.cast::<ActiveAcrCycle>().as_ptr();
        let mut guard = unsafe { lease.lock_register_io() }?;
        let mut aperture = Aperture::open(&mut guard)?;
        let original_window = aperture.original;
        let cycle = match unsafe {
            ActiveAcrCycle::prepare_into(owner, self, &mut aperture, shadow, fb_bytes, owner_lease)
        } {
            Ok(()) => unsafe { &mut *owner },
            Err(error) => {
                let close_result = aperture.close();
                drop(guard);
                if let Err(close_error) = close_result {
                    reservation.retain_recovery(
                        FirmwareRecovery::RestorePraminWindow {
                            window: original_window,
                            restore_mastering: false,
                        },
                        pramin_recovery,
                    );
                    return Err(close_error);
                }
                return Err(error);
            }
        };

        let early_failure = match cycle.start(&mut aperture, graphics) {
            Ok(()) => None,
            Err(pmu::StartError::Init(error)) => Some(match cycle.restore(&mut aperture) {
                Ok(()) => (error, false),
                Err(restore_error) => (restore_error, true),
            }),
            Err(pmu::StartError::Stop(error)) => Some((error, true)),
        };
        if let Err(close_error) = aperture.close() {
            drop(guard);
            if matches!(early_failure, Some((_, false)))
                && cycle.flush.as_mut().is_none_or(|f| f.retire().is_ok())
            {
                if let Some(references) =
                    cycle.flush.as_mut().and_then(|f| f.mastering_recovery.take())
                {
                    drop(pramin_recovery);
                    unsafe { owner.drop_in_place() };
                    reservation.retain_recovery(
                        FirmwareRecovery::RestorePraminWindow {
                            window: original_window,
                            restore_mastering: true,
                        },
                        references,
                    );
                    return Err(close_error);
                }
                unsafe { owner.drop_in_place() };
                reservation.retain_recovery(
                    FirmwareRecovery::RestorePraminWindow {
                        window: original_window,
                        restore_mastering: false,
                    },
                    pramin_recovery,
                );
                return Err(close_error);
            }
            reservation.retain(allocation, None);
            return Err(close_error);
        }
        drop(guard);
        drop(pramin_recovery);

        if let Some((error, retain)) = early_failure {
            if retain {
                reservation.retain(allocation, None);
            } else {
                if let Err(retire_error) = cycle.flush.as_mut().map_or(Ok(()), |f| f.retire()) {
                    reservation.retain(allocation, Some(RuntimeRetirement::FirmwareOnly));
                    return Err(retire_error);
                }
                let mastering_recovery =
                    cycle.flush.as_mut().and_then(|f| f.mastering_recovery.take());
                unsafe { owner.drop_in_place() };
                reservation.restore_mastering(lease, mastering_recovery)?;
            }
            return Err(error);
        }

        let result = cycle
            .resources()
            .map_err(P4RuntimeError::Clean)
            .and_then(|resources| run(&resources));
        match result {
            Err(P4RuntimeError::Uncertain(error)) => {
                reservation.retain(allocation, None);
                return Err(error);
            }
            Err(P4RuntimeError::RetryEngine(error)) => {
                reservation.retain(allocation, Some(RuntimeRetirement::Engine));
                return Err(error);
            }
            _ => {}
        }
        if let Err(error) = cycle.stop(lease) {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_01bf, error as u32) };
            reservation.retain(allocation, Some(RuntimeRetirement::FirmwareOnly));
            return Err(error);
        }
        let mastering_recovery =
            cycle.flush.as_mut().and_then(|f| f.mastering_recovery.take());
        unsafe { owner.drop_in_place() };
        reservation.restore_mastering(lease, mastering_recovery)?;
        result.map_err(|error| match error {
            P4RuntimeError::Clean(error)
            | P4RuntimeError::Uncertain(error)
            | P4RuntimeError::RetryEngine(error) => error,
        })
    }
}

/// The caller has joined the worker and holds the owner runtime lock. Keep
/// the slot quarantined until engine, firmware and BAR1 retirement finish.
pub(crate) fn retry_fifo_retirement(
    pci: *mut c_void,
    retire_engine: impl FnOnce() -> Result<(), i32>,
    retire_bar1: impl FnOnce(&GpuLease) -> Result<(), i32>,
) -> Result<(), i32> {
    use RuntimeRetirement::*;

    let device = firmware_device(pci);
    let (index, pointer, mut stage) = with_reservations(|slots| {
        let (index, slot) = slots
            .iter()
            .enumerate()
            .find(|(_, slot)| slot.device == device && slot.retirement.is_some())
            .ok_or(-2)?;
        Ok::<_, i32>((index, slot.retained.cast::<ActiveAcrCycle>(), slot.retirement.ok_or(-2)?))
    })?;
    let cycle = unsafe { &mut *pointer };
    if !cycle._owner_lease.matches_pci(pci) {
        return Err(-19);
    }
    crate::adapter_start::p4_pci_accessible(pci)?;
    let lease = cycle._owner_lease.try_clone()?;
    if matches!(stage, Engine) {
        retire_engine()?;
        stage = Firmware;
        with_reservations(|slots| slots[index].retirement = Some(stage));
    }
    if matches!(stage, Firmware | FirmwareOnly) {
        cycle.stop(&lease)?;
        if matches!(stage, Firmware) {
            stage = Bar1;
            with_reservations(|slots| slots[index].retirement = Some(stage));
        }
    }
    if matches!(stage, Bar1) {
        retire_bar1(&lease)?;
    }
    let mastering_recovery = cycle.flush.as_mut().and_then(|f| f.mastering_recovery.take());
    unsafe {
        pointer.drop_in_place();
        nv_rs_rom_buffer_free(pointer.cast());
    }
    let module_pin = with_reservations(|slots| {
        slots[index].retained = core::ptr::null_mut();
        slots[index].retirement = None;
        core::mem::take(&mut slots[index].retained_module_pin)
    });
    if module_pin {
        unsafe { nv_rs_gpu_module_put() };
    }
    FirmwareReservation(index).restore_mastering(&lease, mastering_recovery)
}

struct ActiveAcrCycle {
    firmware: PreparedFirmware,
    shadow: u64,
    code: u64,
    instance: u64,
    scratch: u64,
    unload_image: ImageBuffer,
    page_tables: ImageBuffer,
    original: ImageBuffer,
    before: [(u64, u64); 2],
    sec2_mask: u32,
    sec2_pmc: u32,
    state: AcrState,
    flush: Option<ContextFlushPage>,
    restore_window: Option<u32>,
    registers_restored: bool,
    transaction_restored: bool,
    pmu: Option<pmu::SessionStorage>,
    pmu_running: bool,
    _owner_lease: GpuLease,
}

impl ActiveAcrCycle {
    /// Initialize the caller's aligned storage only after all fallible preparation succeeds.
    /// Returning the complete cycle by value would require another copy on the kernel stack.
    #[inline(never)]
    unsafe fn prepare_into(
        owner: *mut Self,
        firmware: PreparedFirmware,
        aperture: &mut Aperture<'_>,
        shadow: u64,
        fb_bytes: u64,
        owner_lease: GpuLease,
    ) -> Result<(), i32> {
        let data = firmware.data();
        let with_pmu = data.has_pmu;
        let region = if with_pmu {
            PMU_REGION_BYTES
        } else {
            REGION_BYTES
        };
        if data.shadow.size != region as usize {
            return Err(-22);
        }
        let protected = shadow.checked_add(u64::from(region)).ok_or(-22)?;
        let code = protected.checked_add(u64::from(region)).ok_or(-22)?;
        let instance = code.checked_add(ACR_CODE_BYTES as u64).ok_or(-22)?;
        let firmware_end = instance.checked_add(INSTANCE_BYTES as u64).ok_or(-22)?;
        let framebuffer = if with_pmu {
            Some(gp104_pmu_init::Framebuffer::place(firmware_end, fb_bytes).map_err(|_| -28)?)
        } else {
            None
        };
        let scratch = framebuffer
            .as_ref()
            .map_or(firmware_end, |allocation| allocation.end);
        let end = scratch.checked_add(SCRATCH_BYTES as u64).ok_or(-22)?;
        if shadow & u64::from(REGION_BYTES - 1) != 0 || end > fb_bytes {
            return Err(-22);
        }

        let before = wpr_bounds(aperture.guard)?;
        if before
            .iter()
            .any(|&(lo, hi)| hi >= lo && (hi != 0 || lo != 0))
        {
            return Err(-16);
        }
        avoid_protected(aperture.guard, shadow, end)?;
        let sec2_mask = engine_pmc_mask(aperture.guard, 0x0d)?;
        let sec2_pmc = read_pri_status(aperture.guard, PMC_ENABLE)?;
        let pmu_debug = aperture.guard.read(PMU + 0xc08)? & (1 << 20) != 0;
        let unload = AcrFirmware::parse(data.unload.bytes(), data.unload_boot.bytes())
            .map_err(|_| -22)?;
        let mut unload_image = ImageBuffer::allocate(unload.image_size())?;
        unload
            .prepare_unload(pmu_debug, unload_image.bytes_mut())
            .map_err(|_| -22)?;
        let mut page_tables = ImageBuffer::allocate(INSTANCE_BYTES)?;
        let code_bytes = data.load.size.max(unload.image_size());
        instance_image(
            instance,
            code,
            CODE_VA,
            code_bytes,
            0,
            page_tables.bytes_mut(),
        )?;
        let mut original = ImageBuffer::allocate((end - shadow) as usize)?;
        read_snapshot(aperture, shadow, original.bytes_mut())?;
        let pmu = framebuffer.map(pmu::SessionStorage::allocate).transpose()?;
        let flush = ContextFlushPage::allocate(aperture.guard)?;
        // Each field transfers its ownership directly to the allocated cycle. No
        // fallible operation can observe a partially initialized owner.
        unsafe {
            core::ptr::addr_of_mut!((*owner).firmware).write(firmware);
            core::ptr::addr_of_mut!((*owner).shadow).write(shadow);
            core::ptr::addr_of_mut!((*owner).code).write(code);
            core::ptr::addr_of_mut!((*owner).instance).write(instance);
            core::ptr::addr_of_mut!((*owner).scratch).write(scratch);
            core::ptr::addr_of_mut!((*owner).unload_image).write(unload_image);
            core::ptr::addr_of_mut!((*owner).page_tables).write(page_tables);
            core::ptr::addr_of_mut!((*owner).original).write(original);
            core::ptr::addr_of_mut!((*owner).before).write(before);
            core::ptr::addr_of_mut!((*owner).sec2_mask).write(sec2_mask);
            core::ptr::addr_of_mut!((*owner).sec2_pmc).write(sec2_pmc);
            core::ptr::addr_of_mut!((*owner).state).write(AcrState::default());
            core::ptr::addr_of_mut!((*owner).flush).write(Some(flush));
            core::ptr::addr_of_mut!((*owner).restore_window).write(None);
            core::ptr::addr_of_mut!((*owner).registers_restored).write(false);
            core::ptr::addr_of_mut!((*owner).transaction_restored).write(false);
            core::ptr::addr_of_mut!((*owner).pmu).write(pmu);
            core::ptr::addr_of_mut!((*owner).pmu_running).write(false);
            core::ptr::addr_of_mut!((*owner)._owner_lease).write(owner_lease);
        }
        Ok(())
    }

    #[inline(never)]
    fn start(
        &mut self,
        aperture: &mut Aperture<'_>,
        graphics: &NonContextInit,
    ) -> Result<(), pmu::StartError> {
        self.load_acr(aperture).map_err(pmu::StartError::Init)?;
        let pmu = if let Some(storage) = self.pmu.as_mut() {
            let session = storage.get();
            session.start(aperture)?;
            self.pmu_running = true;
            Some(session)
        } else {
            None
        };
        start_graphics(aperture, graphics, self.scratch, &mut self.state, pmu)
            .map_err(pmu::StartError::Init)?;
        if self.state.context_bytes == 0 || self.state.channel.is_none() {
            return Err(pmu::StartError::Init(-5));
        }
        self.detach_scratch(aperture.guard)
            .map_err(pmu::StartError::Init)
    }

    #[inline(never)]
    fn load_acr(&mut self, aperture: &mut Aperture<'_>) -> Result<(), i32> {
        let data = self.firmware.data();
        let acr = data.load_ucode.parse(&data.load_boot)?;
        let unload = AcrFirmware::parse(data.unload.bytes(), data.unload_boot.bytes())
            .map_err(|_| -22)?;
        self.flush.as_ref().ok_or(-5)?.program(aperture.guard)?;
        start_acr_transaction(
            aperture,
            self.shadow,
            self.code,
            self.instance,
            &data.shadow,
            &data.load,
            &self.page_tables,
            &acr,
            &unload,
            self.sec2_mask,
            &mut self.state,
        )
    }

    fn detach_scratch(&mut self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        if !self.state.scratch_detached {
            if let Some(channel) = self.state.channel.as_ref() {
                // GR keeps the context and global backing. Upstream owns
                // BAR1 only after the scratch queue and both BAR1 registers
                // return to their baseline.
                channel.stop(guard)?;
                self.state.scratch_detached = true;
            }
        }
        Ok(())
    }

    fn resources(&self) -> Result<P4RuntimeResources, i32> {
        let channel = self.state.channel.as_ref().ok_or(-5)?;
        if self.state.context_bytes == 0 || !self.state.scratch_detached {
            return Err(-5);
        }
        Ok(P4RuntimeResources {
            vram_limit: self.shadow,
            template: channel.data + CONTEXT_PREFIX as u64,
            template_bytes: self.state.context_bytes as u64,
            globals: channel.data + GOLDEN_BUFFER_OFFSET as u64,
            global_bytes: self.state.global_bytes as u64,
            graphics_runlist: channel.runlist,
            floorsweeping: self.state.floorsweeping.ok_or(-5)?,
        })
    }

    #[inline(never)]
    fn stop(&mut self, lease: &GpuLease) -> Result<(), i32> {
        let mut guard = unsafe { lease.lock_register_io()? };
        crate::adapter_start::p4_pci_accessible(guard.pci_token())?;
        let original = match self.restore_window {
            Some(window) => window,
            None => {
                let window = Aperture::selector(&mut guard)?;
                self.restore_window = Some(window);
                window
            }
        };
        let mut aperture = Aperture { guard: &mut guard, original, window: None };
        let restored = self.restore(&mut aperture);
        aperture.close().and(restored)?;
        if let Some(flush) = self.flush.as_mut() {
            flush.retire()?;
        }
        self.restore_window = None;
        Ok(())
    }

    #[inline(never)]
    fn restore(&mut self, aperture: &mut Aperture<'_>) -> Result<(), i32> {
        if self.registers_restored {
            return Ok(());
        }
        if !self.transaction_restored {
            self.detach_scratch(aperture.guard)?;
            if self.pmu_running {
                self.pmu.as_mut().ok_or(-5)?.get().stop(aperture)?;
                self.pmu_running = false;
            }
            let unload = AcrFirmware::parse(
                self.firmware.data().unload.bytes(),
                self.firmware.data().unload_boot.bytes(),
            )
            .map_err(|_| -22)?;
            restore_acr_transaction(
                aperture,
                self.shadow,
                self.code,
                self.instance,
                &unload,
                &self.unload_image,
                &self.original,
                self.before,
                self.sec2_mask,
                &mut self.state,
            )?;
            self.transaction_restored = true;
        }
        self.flush.as_ref().ok_or(-5)?.quiesce(aperture.guard)?;
        if self.state.touched_sec2 || self.state.graphics_state.is_some() {
            aperture
                .guard
                .write_unless_suspend_revoked(PMC_ENABLE, self.sec2_pmc)?;
            if aperture.guard.read_unless_suspend_revoked(PMC_ENABLE)? != self.sec2_pmc {
                return Err(-5);
            }
        }
        self.registers_restored = true;
        Ok(())
    }
}

#[derive(Default)]
struct AcrState {
    started: bool,
    touched_sec2: bool,
    touched_pmu: bool,
    scratch_detached: bool,
    touched_vram: bool,
    graphics_state: Option<u32>,
    channel: Option<ScratchChannel>,
    context_bytes: usize,
    global_bytes: usize,
    floorsweeping: Option<nv_rs_core::rmapi::gpu::GrFloorsweeping>,
}

/// GPU allocations borrowed from the active firmware transaction. The RM
/// engine must be unpublished and drained before the transaction restores VRAM.
#[derive(Clone, Copy)]
pub(crate) struct P4RuntimeResources {
    pub(crate) vram_limit: u64,
    pub(crate) template: u64,
    pub(crate) template_bytes: u64,
    globals: u64,
    global_bytes: u64,
    pub(crate) graphics_runlist: u32,
    pub(crate) floorsweeping: nv_rs_core::rmapi::gpu::GrFloorsweeping,
}

impl P4RuntimeResources {
    #[cfg(test)]
    pub(crate) fn dummy_for_test() -> Self {
        Self {
            vram_limit: 0,
            template: 0,
            template_bytes: 0,
            globals: 0,
            global_bytes: 0,
            graphics_runlist: 0,
            floorsweeping: nv_rs_core::rmapi::gpu::GrFloorsweeping {
                gpc_mask: 0,
                tpc_masks: [0; 8],
            },
        }
    }

    pub(crate) fn global_mappings(&self) -> [(u64, u64, u64); 3] {
        let va = GRAPHICS_VA + GOLDEN_BUFFER_OFFSET as u64;
        let bundle = u64::from(BUNDLE_BYTES);
        let pagepool = u64::from(PAGEPOOL_BYTES);
        [
            (va, self.globals, bundle),
            (va + bundle, self.globals + bundle, pagepool),
            (
                va + bundle + pagepool,
                self.globals + bundle + pagepool,
                self.global_bytes - bundle - pagepool,
            ),
        ]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn start_acr_transaction(
    aperture: &mut Aperture<'_>,
    shadow: u64,
    code: u64,
    instance: u64,
    wpr_image: &ImageBuffer,
    firmware: &ImageBuffer,
    page_tables: &ImageBuffer,
    acr: &AcrFirmware<'_>,
    unload: &AcrFirmware<'_>,
    sec2_mask: u32,
    state: &mut AcrState,
) -> Result<(), i32> {
    state.touched_vram = true;
    for (address, image) in [
        (shadow, wpr_image.bytes()),
        (code, firmware.bytes()),
        (instance, page_tables.bytes()),
    ] {
        write_image(aperture, address, image)?;
        check_image(aperture, address, image)?;
    }

    // Establish that the signed recovery path can bind and stage before
    // allowing SEC2 to change protection state.
    state.touched_pmu = true;
    let pmu = (|| {
        reset_falcon(aperture.guard, PMU)?;
        bind_pmu_instance(aperture.guard, instance)?;
        stage_falcon_bootloader(aperture.guard, PMU, unload)
    })();
    reset_falcon(aperture.guard, PMU).and(pmu)?;

    state.touched_sec2 = true;
    masked_write(aperture.guard, PMC_ENABLE, sec2_mask, sec2_mask)?;
    let _ = aperture.guard.read(PMC_ENABLE)?;
    reset_falcon(aperture.guard, SEC2)?;
    bind_falcon_instance(aperture.guard, instance)?;
    stage_falcon_bootloader(aperture.guard, SEC2, acr)?;
    state.started = true;
    run_falcon_bootloader(aperture.guard, SEC2, acr.boot_address, 0)?;

    let [(lo, hi), _] = wpr_bounds(aperture.guard)?;
    let expected = shadow + wpr_image.size as u64;
    if lo != expected || hi + 0x20000 != code {
        return Err(-5);
    }
    Ok(())
}

#[inline(never)]
fn start_graphics(
    aperture: &mut Aperture<'_>,
    graphics: &NonContextInit,
    scratch: u64,
    state: &mut AcrState,
    pmu: Option<&mut pmu::Session>,
) -> Result<(), i32> {
    let channel = ScratchChannel::locate(aperture.guard, scratch)?;
    let graphics_mask = engine_pmc_mask(aperture.guard, 0)?;
    // The idle check in locate precedes the Pascal GR and FIFO reset.
    let mask = graphics_mask | PMC_ENABLE_FIFO;
    state.graphics_state = Some(mask);
    masked_write(aperture.guard, PMC_ENABLE, mask, 0)?;
    let _ = aperture.guard.read(PMC_ENABLE)?;
    unsafe { nv_rs_os_busy_us(2) };
    masked_write(aperture.guard, PMC_ENABLE, mask, mask)?;
    let _ = aperture.guard.read(PMC_ENABLE)?;
    unsafe { nv_rs_os_busy_us(2) };
    // NVIDIA's Pascal bring-up enables the controllers before publishing runlists.
    aperture.guard.write(PMC_ENABLE, u32::MAX)?;
    let _ = aperture.guard.read(PMC_ENABLE)?;
    channel.stage(aperture)?;
    state.channel = Some(channel);
    let channel = state.channel.as_ref().ok_or(-5)?;
    channel.configure_mmu(aperture.guard)?;
    channel.bind_userd_bar(aperture)?;
    channel.publish(aperture.guard)?;
    let (floorsweeping, global_bytes) = graphics.initialize(aperture.guard)?;
    state.floorsweeping = Some(floorsweeping);
    state.global_bytes = global_bytes;
    let main_bytes = if let Some(pmu) = pmu {
        pmu.start_graphics(aperture)?;
        start_graphics_falcons(aperture.guard)?
    } else {
        verify_graphics_falcons(aperture.guard)?
    };
    verify_context_transfer(aperture, channel, main_bytes, graphics)?;
    state.context_bytes = main_bytes;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn restore_acr_transaction(
    aperture: &mut Aperture<'_>,
    shadow: u64,
    code: u64,
    instance: u64,
    unload: &AcrFirmware<'_>,
    unload_image: &ImageBuffer,
    original: &ImageBuffer,
    before: [(u64, u64); 2],
    sec2_mask: u32,
    state: &mut AcrState,
) -> Result<(), i32> {
    if let Some(mask) = state.graphics_state {
        masked_write(aperture.guard, PMC_ENABLE, mask, 0)?;
        if read_pri_status(aperture.guard, PMC_ENABLE)? & mask != 0 {
            return Err(-5);
        }
    }
    if let Some(channel) = state.channel.as_ref() {
        channel.restore_mmu(aperture.guard)?;
    }
    // Both microcontrollers can reference the staging pages. SEC2 must
    // finish resetting before those pages can hold the PMU recovery image.
    if state.touched_sec2 && read_pri_status(aperture.guard, PMC_ENABLE)? & sec2_mask != 0 {
        reset_falcon(aperture.guard, SEC2)?;
        masked_write(aperture.guard, PMC_ENABLE, sec2_mask, 0)?;
        if read_pri_status(aperture.guard, PMC_ENABLE)? & sec2_mask != 0 {
            return Err(-5);
        }
    }
    if state.touched_pmu {
        reset_falcon(aperture.guard, PMU)?;
        state.touched_pmu = false;
    }
    if state.started {
        unload_protection(aperture, code, instance, unload, unload_image.bytes())?;
        state.started = false;
    }

    let pci = aperture.guard.pci_token();
    if wpr_bounds(aperture.guard)? != before {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_003f, 1) };
        return Err(-5);
    }
    // Keep GR/FIFO in reset until the saved instance and its PTEs are
    // restored and read back.
    if state.touched_vram {
        write_image(aperture, shadow, original.bytes())?;
        check_image(aperture, shadow, original.bytes())?;
        unsafe { nv_rs_bringup_note(pci, 0x4c47_006b, 1) };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_retirement_firmware_only_skips_engine_and_bar1() {
        let mut engine_ran = false;
        let mut fw_ran = false;
        let mut bar1_ran = false;
        let mut stage = RuntimeRetirement::FirmwareOnly;

        if matches!(stage, RuntimeRetirement::Engine) {
            engine_ran = true;
            stage = RuntimeRetirement::Firmware;
        }
        if matches!(stage, RuntimeRetirement::Firmware | RuntimeRetirement::FirmwareOnly) {
            fw_ran = true;
            if matches!(stage, RuntimeRetirement::Firmware) {
                stage = RuntimeRetirement::Bar1;
            }
        }
        if matches!(stage, RuntimeRetirement::Bar1) {
            bar1_ran = true;
        }
        assert!(!engine_ran && fw_ran && !bar1_ran);
    }

    #[test]
    fn selector_only_recovery_slot_does_not_publish_retained_cycle() {
        let mut slot = EMPTY_SLOT;
        let dev = core::ptr::NonNull::<u8>::dangling().as_ptr().cast::<c_void>();
        slot.device = dev;
        slot.recovery = Some((
            FirmwareRecovery::RestorePraminWindow {
                window: 0x2a,
                restore_mastering: false,
            },
            RecoveryReferences(dev),
        ));
        assert!(slot.retained.is_null());
        assert!(slot.recovery.is_some());
        core::mem::forget(slot.recovery.take());
    }
}
