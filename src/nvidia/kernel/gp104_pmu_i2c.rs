//! GP104 (Tesla P4) Light-Secure PMU I2C session (`RM_PMU_UNIT_I2C`) for
//! board power (`INA3221`) telemetry.
//!
//! On Tesla P4 (`GP104`), PMGR I2C port 2 control/timing/override registers are
//! hardware privilege-protected at Level 2 and silently ignore Level-0 CPU
//! writes. Booting the signed LS PMU via GP104 ACR (`gp104-runtime.fw`) runs
//! `RM_PMU_UNIT_I2C` (`RX_QUEUE`) at Level 2 on the PMU Falcon and cleanly
//! tears down the WPR region on runtime park exit.
use core::{
    ffi::c_void,
    hint::black_box,
    mem,
    ptr::NonNull,
    sync::atomic::{fence, Ordering},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::Backend,
    gpu::{
        acr_unload, acr_wpr_region,
        firmware_pack::Pack,
        firmware_unpack::{self, Limits, Workspace},
        gp106_acr, gp106_acr_verify, gp106_sec2_boot, gp106_sec2_control, gp106_sec2_inputs,
        gp106_sec2_run, gp106_upload, gp106_wpr, nvdec_hs_run as flcn, pmu_bar2,
        pmu_events, pmu_fbq, pmu_i2c, pmu_irq_service, pmu_level, pmu_ls_start, pmu_unload,
        registers::RegisterIo,
        wpr_blob,
    },
    mmu::{bar2_setup, gp106_sec2, pramin, ramin, Aperture, Architecture, Protection, Pte, K4},
    rmapi::nvml_ctrl::VbiosIna3221,
};

use crate::{
    devinit_bringup::{gp104_devinit_inputs, DevinitIo, HeapBuf},
    dma::LinuxDma,
    firmware_pack::LoadedPack,
    gpu::{DevinitProgress, GpuLease, LockedGpuRegisters},
};

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
}

const NOTE_PMU_I2C_STAGE: u32 = 0x5049_0001;
const NOTE_PMU_I2C_DETAIL: u32 = 0x5049_0002;

/// Size carved from the unused top `[vram_bytes - 48 MiB .. vram_bytes)` band.
const CARVE_BYTES: u64 = 0x40_0000;
const WPR_BYTES: u64 = 0x0a_0000;
const SEC2_HS_OFFSET: u64 = 0x14_0000;
const SEC2_PT_OFFSET: u64 = 0x16_0000;
const PMU_SURF_OFFSET: u64 = 0x18_0000;
const PMU_SURF_BYTES: u32 = 0x20_7a00;
const PMU_SURF_ALLOC_BYTES: u64 = 0x20_8000;
const PMU_PT_OFFSET: u64 = 0x38_8000;
const PMU_PT_PAGES: usize = 7;

const PMU_BOOT_VECTOR: u32 = 0x5e00;
const PMU_OS_WORD: u32 = 0x0249_8436;
const PMU_VA_START: u64 = pmu_bar2::VA_START;
const PMU_I2C_SPEED_KHZ: u16 = 100;

/// GP104 ACR Unload HS bundle (`0x11413c0`) and its signatures (`0x11410e8`).
const ACR_UNLOAD_BUNDLE: u32 = 0x0114_13c0;
const ACR_UNLOAD_SIG_BUNDLE: u32 = 0x0114_10e8;
const UNLOAD_SCRATCH_MAX: usize = 0x8000;

const MMU_INVALIDATE_PDB: u32 = 0x10_0cb8;
const MMU_INVALIDATE_PDB_HIGH: u32 = 0x10_0cec;
const MMU_INVALIDATE: u32 = 0x10_0cbc;
const POLL_STEP_US: u32 = 10;
const TIMEOUT_POLLS: u32 = 200_000;
const INIT_TIMEOUT_POLLS: u32 = 100_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CarveLayout {
    base: u64,
    wpr_shadow: u64,
    wpr_primary: u64,
    sec2_hs: u64,
    sec2_pages: [u64; gp106_sec2::PAGES],
    pmu_surface: u64,
    pmu_pages: [u64; PMU_PT_PAGES],
}

impl CarveLayout {
    fn from_vram(probed_vram: Option<u64>, vram_bytes: u64) -> Option<Self> {
        let probed = probed_vram?;
        if probed < vram_bytes || vram_bytes < 512 * 1024 * 1024 {
            return None;
        }
        // Place inside the upper [vram_bytes - 48 MiB .. vram_bytes) tail reserved above the
        // RM `legacy_vram_window` cursor and below `probed`, aligned to 2 MiB (128 KiB WPR safe).
        let aligned_top = vram_bytes & !0x1f_ffff;
        let base = aligned_top.checked_sub(CARVE_BYTES)?;
        if base < vram_bytes.saturating_sub(48 * 1024 * 1024) {
            return None;
        }
        let mut sec2_pages = [0u64; gp106_sec2::PAGES];
        for (i, slot) in sec2_pages.iter_mut().enumerate() {
            *slot = base + SEC2_PT_OFFSET + (i as u64) * K4;
        }
        let mut pmu_pages = [0u64; PMU_PT_PAGES];
        for (i, slot) in pmu_pages.iter_mut().enumerate() {
            *slot = base + PMU_PT_OFFSET + (i as u64) * K4;
        }
        Some(Self {
            base,
            wpr_shadow: base,
            wpr_primary: base + WPR_BYTES,
            sec2_hs: base + SEC2_HS_OFFSET,
            sec2_pages,
            pmu_surface: base + PMU_SURF_OFFSET,
            pmu_pages,
        })
    }
}

struct Bus<'a>(&'a mut LockedGpuRegisters);

impl pramin::Registers for Bus<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write(offset, value).map_err(|_| NvStatus(0xffff))
    }
}

fn pramin_zero_range(
    guard: &mut LockedGpuRegisters,
    win: &mut pramin::Window,
    zero_page: &[u8],
    mut addr: u64,
    mut bytes: u64,
) -> Result<(), NvStatus> {
    let mut bus = Bus(guard);
    while bytes > 0 {
        let chunk = (bytes as usize).min(zero_page.len());
        win.write(&mut bus, addr, &zero_page[..chunk])
            .map_err(|_| NvStatus(0xffff))?;
        addr += chunk as u64;
        bytes -= chunk as u64;
    }
    Ok(())
}

fn invalidate_mmu_space(guard: &mut LockedGpuRegisters, root_pdb: u64, trigger: u32) -> Result<(), NvStatus> {
    let pdb_val = ((root_pdb >> 12) as u32) | 0x4;
    let pdb_hi = (root_pdb >> 44) as u32;
    guard
        .write(MMU_INVALIDATE_PDB, pdb_val)
        .map_err(|_| NvStatus(0xffff))?;
    guard
        .write(MMU_INVALIDATE_PDB_HIGH, pdb_hi)
        .map_err(|_| NvStatus(0xffff))?;
    guard
        .write(MMU_INVALIDATE, trigger)
        .map_err(|_| NvStatus(0xffff))?;
    for _ in 0..50_000 {
        if guard.read(MMU_INVALIDATE).map_err(|_| NvStatus(0xffff))? & 0x8000_0000 == 0 {
            return Ok(());
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    Err(NvStatus(0x65))
}

struct AcrIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    sec2_root: u64,
}

impl RegisterIo for AcrIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

impl gp106_sec2_control::Io for AcrIo<'_> {
    type Timer = u32;
    fn timeout_start(&mut self) -> Result<Self::Timer, NvStatus> {
        Ok(0)
    }
    fn timeout_check(&mut self, timer: &mut Self::Timer, _line: u32) -> Result<NvStatus, NvStatus> {
        *timer = timer.saturating_add(1);
        if *timer > TIMEOUT_POLLS {
            Ok(gp106_sec2_control::TIMEOUT)
        } else {
            unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
            Ok(NvStatus::OK)
        }
    }
    fn delay_us(&mut self, us: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(us) };
        Ok(())
    }
}

impl gp106_sec2_control::Retire for AcrIo<'_> {
    fn unmap_image(&mut self) -> Result<(), NvStatus> {
        invalidate_mmu_space(self.guard, self.sec2_root, pmu_bar2::INVALIDATE_SPACE)
    }
    fn unpin_space(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn destroy_space(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn release_instance(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl gp106_sec2_run::Services for AcrIo<'_> {
    fn create_space(&mut self) -> Result<NvStatus, NvStatus> {
        fence(Ordering::SeqCst);
        let _ = self.guard.read(pmu_level::PRAMIN);
        Ok(NvStatus::OK)
    }
    fn map_image(&mut self) -> Result<NvStatus, NvStatus> {
        fence(Ordering::SeqCst);
        let _ = self.guard.read(pmu_level::PRAMIN);
        invalidate_mmu_space(self.guard, self.sec2_root, pmu_bar2::INVALIDATE_SPACE)?;
        Ok(NvStatus::OK)
    }
}

impl acr_wpr_region::Services for AcrIo<'_> {
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn log_region(&mut self, _module: u32, _location: u32, _region: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

fn encode_pmu_page_tables(pages: &mut [u8], layout: &CarveLayout) -> Result<(), NvStatus> {
    let page_bytes = K4 as usize;
    if pages.len() < PMU_PT_PAGES * page_bytes {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    for b in pages.iter_mut() {
        *b = black_box(0);
    }
    let inst_root = layout.pmu_pages[1];
    let pd2 = layout.pmu_pages[2];
    let pd1 = layout.pmu_pages[3];
    let pd0 = layout.pmu_pages[4];
    let pt0 = layout.pmu_pages[5];
    let pt1 = layout.pmu_pages[6];

    let put64 = |buf: &mut [u8], page_idx: usize, offset: usize, val: u64| {
        let base = page_idx * page_bytes + offset;
        buf[base..base + 8].copy_from_slice(&val.to_le_bytes());
    };

    // Level 0..2 directories covering VA `PMU_VA_START` (`0x400_0000`).
    put64(
        pages,
        1,
        bar2_setup::entry_offset(0, PMU_VA_START) as usize,
        bar2_setup::directory_pointer(pd2),
    );
    put64(
        pages,
        2,
        bar2_setup::entry_offset(1, PMU_VA_START) as usize,
        bar2_setup::directory_pointer(pd1),
    );
    put64(
        pages,
        3,
        bar2_setup::entry_offset(2, PMU_VA_START) as usize,
        bar2_setup::directory_pointer(pd0),
    );
    // PD0 holds dual 8-byte PDEs; small 4K table pointer lives at +8 inside the 16-byte slot.
    let va_pt1 = PMU_VA_START + 512 * K4;
    put64(
        pages,
        4,
        bar2_setup::entry_offset(3, PMU_VA_START) as usize + 8,
        bar2_setup::directory_pointer(pt0),
    );
    put64(
        pages,
        4,
        bar2_setup::entry_offset(3, va_pt1) as usize + 8,
        bar2_setup::directory_pointer(pt1),
    );

    let surf_pages = (u64::from(PMU_SURF_BYTES)).div_ceil(K4);
    for p in 0..surf_pages {
        let va = PMU_VA_START + p * K4;
        let pt_page_idx = if p < 512 { 5 } else { 6 };
        let entry = nv_rs_core::mmu::encode_pte(
            Architecture::Pascal,
            Pte {
                address: layout.pmu_surface + p * K4,
                aperture: Aperture::Video,
                protection: Protection::ReadWriteAtomic,
                cached: true,
                access_counters_disabled: false,
            },
            K4,
        )
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        put64(
            pages,
            pt_page_idx,
            bar2_setup::entry_offset(4, va) as usize,
            entry,
        );
    }

    // Instance block (`pages[0]`) with Pascal GMMU V2 PDB at 0x200..0x208.
    put64(pages, 0, 0x208, pmu_bar2::VA_LIMIT);
    let pdb = ramin::encode_pdb(
        Some(ramin::RootDescriptor {
            dma_address: inst_root,
            aperture: ramin::Aperture::Video,
            volatile: false,
        }),
        ramin::Target::Base,
        false,
        ramin::BaseFeatures {
            version2: true,
            big_page_64k: true,
        },
    )
    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    pdb.apply_unpublished(&mut pages[..page_bytes])
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    Ok(())
}

struct PmuIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    win: &'a mut pramin::Window,
    layout: &'a CarveLayout,
    cmd_buf: &'a mut [u8],
}

impl pmu_ls_start::Io for PmuIo<'_> {
    type Timeout = u32;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
        Ok(0)
    }
    fn timeout_check(
        &mut self,
        timeout: &mut Self::Timeout,
        _line: u32,
    ) -> Result<NvStatus, NvStatus> {
        *timeout = timeout.saturating_add(1);
        if *timeout > TIMEOUT_POLLS {
            Ok(pmu_ls_start::TIMEOUT)
        } else {
            unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
            Ok(NvStatus::OK)
        }
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    fn feature_state(&mut self, _feature: u32, _engine: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn record_feature(&mut self, _feature: u32, _engine: u32, _on: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    fn vbios_slot_238(&mut self, argument: u32) -> Result<u32, NvStatus> {
        self.guard
            .read(0x1580 + argument * 4)
            .map_err(|_| NvStatus(0xffff))
    }
    fn gcx_slot_30(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn page_size(&mut self, _memory: pmu_ls_start::Memory) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn address_space_map(
        &mut self,
        memory: pmu_ls_start::Memory,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        match memory {
            pmu_ls_start::Memory::Surface => Ok(Ok(PMU_VA_START)),
            _ => Ok(Err(NvStatus::NOT_SUPPORTED)),
        }
    }
    fn instance_block_init(&mut self) -> Result<NvStatus, NvStatus> {
        fence(Ordering::SeqCst);
        let _ = self.guard.read(pmu_level::PRAMIN);
        Ok(NvStatus::OK)
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        fence(Ordering::SeqCst);
        let _ = self.guard.read(pmu_level::PRAMIN);
        invalidate_mmu_space(
            self.guard,
            self.layout.pmu_pages[1],
            pmu_bar2::INVALIDATE_SPACE,
        )?;
        Ok(())
    }
    fn surface_store_address(&mut self, address: u64) -> Result<bool, NvStatus> {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&address.to_le_bytes());
        let mut bus = Bus(self.guard);
        self.win
            .write(
                &mut bus,
                self.layout.pmu_surface + pmu_ls_start::SURFACE_ADDRESS_OFFSET,
                &bytes,
            )
            .map_err(|_| NvStatus(0xffff))?;
        fence(Ordering::SeqCst);
        let _ = self.guard.read(pmu_level::PRAMIN);
        Ok(true)
    }
    fn clock_frequency_khz(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
        let mut regs = Bus(self.guard);
        match pmu_level::clock_domain_13_khz(&mut regs, false, false)? {
            Ok(val) if val != 0 => Ok(Ok(val)),
            // Fallback PWRCLK if PLL mux is in an alternate strap state.
            _ => Ok(Ok(pmu_level::CLOCK_SOURCE_KHZ)),
        }
    }
    fn fuse_slot_150(&mut self) -> Result<(NvStatus, bool), NvStatus> {
        Ok((NvStatus::OK, false))
    }
    fn state_dump(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl RegisterIo for Bus<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write(offset, value).map_err(|_| NvStatus(0xffff))
    }
}

impl pmu_fbq::Io for PmuIo<'_> {
    type Timeout = u32;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
    fn surface_read(&mut self, offset: u32, out: &mut [u8]) -> Result<(), NvStatus> {
        if out.is_empty() {
            return Ok(());
        }
        let end = u64::from(offset)
            .checked_add(out.len() as u64)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if end > u64::from(PMU_SURF_BYTES) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut bus = Bus(self.guard);
        let addr = self.layout.pmu_surface + u64::from(offset);
        if addr & 3 == 0 && out.len() & 3 == 0 {
            return self.win.read(&mut bus, addr, out).map_err(|_| NvStatus(0xffff));
        }
        // PRAMIN requires 4-byte aligned addresses and lengths; bounce unaligned spans cleanly.
        let mut pos = 0usize;
        let mut scratch = [0u8; 4];
        while pos < out.len() {
            let cur = addr + pos as u64;
            let aligned = cur & !3;
            let skip = (cur - aligned) as usize;
            self.win
                .read(&mut bus, aligned, &mut scratch)
                .map_err(|_| NvStatus(0xffff))?;
            let take = (4 - skip).min(out.len() - pos);
            for i in 0..take {
                out[pos + i] = black_box(scratch[skip + i]);
            }
            pos += take;
        }
        Ok(())
    }
    fn surface_write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        if u64::from(offset).saturating_add(bytes.len() as u64) > u64::from(PMU_SURF_BYTES) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut bus = Bus(self.guard);
        self.win
            .write(&mut bus, self.layout.pmu_surface + u64::from(offset), bytes)
            .map_err(|_| NvStatus(0xffff))
    }
    fn surface_write_command(
        &mut self,
        offset: u32,
        header: &[u8; pmu_fbq::REQUEST_OFFSET as usize],
        request: &[u8],
    ) -> Result<(), NvStatus> {
        let elem = pmu_fbq::COMMAND_ELEMENT as usize;
        if self.cmd_buf.len() < elem
            || u64::from(offset).saturating_add(elem as u64) > u64::from(PMU_SURF_BYTES)
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let used = header.len() + request.len();
        if used > elem {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        for i in 0..elem {
            self.cmd_buf[i] = if i < header.len() {
                black_box(header[i])
            } else if i < used {
                black_box(request[i - header.len()])
            } else {
                black_box(0)
            };
        }
        let mut bus = Bus(self.guard);
        self.win
            .write(
                &mut bus,
                self.layout.pmu_surface + u64::from(offset),
                &self.cmd_buf[..elem],
            )
            .map_err(|_| NvStatus(0xffff))
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        fence(Ordering::SeqCst);
        let _ = self.guard.read(pmu_level::PRAMIN);
        Ok(())
    }
    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
        Ok(0)
    }
    fn timeout_check(
        &mut self,
        timeout: &mut Self::Timeout,
        _line: u32,
    ) -> Result<NvStatus, NvStatus> {
        *timeout = timeout.saturating_add(1);
        if *timeout > TIMEOUT_POLLS {
            Ok(pmu_fbq::TIMEOUT)
        } else {
            unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
            Ok(NvStatus::OK)
        }
    }
    fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
        let stat = pmu_fbq::Io::read32(self, pmu_irq_service::IRQSTAT)?;
        let mask = pmu_fbq::Io::read32(self, pmu_irq_service::IRQMASK)?;
        let dest = pmu_fbq::Io::read32(self, pmu_irq_service::IRQDEST)?;
        Ok((stat & mask & dest) != 0)
    }
    fn init_done(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    fn falcon_lookup(&mut self, falcon: u32) -> Result<Option<bool>, NvStatus> {
        Ok(match falcon {
            pmu_fbq::FALCON_SEC2 | pmu_fbq::FALCON_FECS | pmu_fbq::FALCON_GPCCS => Some(false),
            _ => None,
        })
    }
    fn event_time(&mut self) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn event(
        &mut self,
        _handler: Option<&'static pmu_events::Handler>,
        _message: &[u8; pmu_fbq::MESSAGE_ELEMENT as usize],
    ) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

impl RegisterIo for PmuIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

impl pmu_level::MemoryIo for PmuIo<'_> {
    type Timeout = u32;
    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
        Ok(0)
    }
    fn timeout_check(
        &mut self,
        timeout: &mut Self::Timeout,
        _line: u32,
    ) -> Result<NvStatus, NvStatus> {
        *timeout = timeout.saturating_add(1);
        if *timeout > TIMEOUT_POLLS {
            Ok(pmu_level::TIMEOUT)
        } else {
            unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
            Ok(NvStatus::OK)
        }
    }
    fn yield_now(&mut self) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
        Ok(())
    }
    fn lpwr_043006(&mut self, _enable: bool) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

impl pmu_unload::Io for PmuIo<'_> {
    fn memory_system_quiesce(&mut self) -> Result<(), NvStatus> {
        let _ = pmu_level::memory_system_044310(self, 0, true)?;
        Ok(())
    }
    fn reset_after_failure(&mut self) -> Result<(), NvStatus> {
        pmu_reset_hold_release(self)
    }
    fn surface_cpu_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn surface_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn buffer_unmap(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

fn is_wpr_unlocked(region: acr_wpr_region::Region) -> bool {
    region.start == 0 && (region.end <= 0x1_ffff || region.end < region.start)
}

pub(crate) fn reconcile_recovery(
    lease: &GpuLease,
    preloaded_fw: Option<&Result<LoadedPack, crate::firmware_pack::Error>>,
) -> Result<(), i32> {
    if !lease.has_gp104_recovery_or_waiting() {
        return Ok(());
    }
    let pci = lease.pci_token();
    let (need_wpr_unload, sec2_root, fuse_word) = {
        let mut guard = unsafe { lease.lock_register_io() }?;
        guard.try_claim_retained_gp104_recovery();
        if guard.devinit_progress().get() == DevinitProgress::DmaRetained {
            return Err(-5);
        }
        reconcile_non_wpr_under_guard(&mut guard)?;
        let mut rec = guard.gp104_pmu_i2c_recovery();
        if !rec.wpr_unresolved() {
            drop(guard);
            lease.release_gp104_recovery_if_clean();
            return Ok(());
        }
        let mut acr_io = AcrIo {
            guard: &mut guard,
            sec2_root: rec.sec2_root,
        };
        match acr_wpr_region::read_region(&mut acr_io, 1) {
            Ok(Ok(r1)) if is_wpr_unlocked(r1) => {
                rec.set_wpr_unresolved(false);
                guard.set_gp104_pmu_i2c_recovery(rec);
                drop(guard);
                lease.release_gp104_recovery_if_clean();
                return Ok(());
            }
            Ok(Ok(_)) => {
                let fuse = guard.read(flcn::REG_10AC08).unwrap_or(0);
                (true, rec.sec2_root, fuse)
            }
            _ => return Err(-5),
        }
    };
    if need_wpr_unload {
        let on_demand_fw;
        let fw_ref = match preloaded_fw {
            Some(fw) => fw,
            None => {
                on_demand_fw = unsafe { LoadedPack::request_gp104_runtime(pci) };
                &on_demand_fw
            }
        };
        let loaded = fw_ref.as_ref().map_err(|e| match e {
            crate::firmware_pack::Error::Request(code) => *code,
            crate::firmware_pack::Error::Format(_) => -22,
        })?;
        let pack = loaded.pack().map_err(|_| -22)?;
        let unload_ok = matches!(
            run_acr_unload(lease, pci, sec2_root, &pack, fuse_word),
            Ok((NvStatus::OK, 0, Some(r1))) if is_wpr_unlocked(r1)
        );
        if let Ok(guard) = unsafe { lease.lock_register_io() } {
            let mut rec = guard.gp104_pmu_i2c_recovery();
            rec.set_wpr_unresolved(!unload_ok);
            guard.set_gp104_pmu_i2c_recovery(rec);
        } else if !unload_ok {
            let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
            rec.set_wpr_unresolved(true);
            lease.retain_gp104_pmu_i2c_recovery(rec);
        }
        if !unload_ok {
            return Err(-5);
        }
    }
    lease.release_gp104_recovery_if_clean();
    Ok(())
}

fn reconcile_non_wpr_under_guard(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let mut rec = guard.gp104_pmu_i2c_recovery();
    if let Some(base) = rec.pramin_restore() {
        let mut win = pramin::Window::new();
        win.set_pending_restore(Some(base));
        let mut bus = Bus(guard);
        if win.recover(&mut bus).is_err() {
            return Err(-5);
        }
        rec.set_pramin_restore(None);
        guard.set_gp104_pmu_i2c_recovery(rec);
    }
    if let Some(mut sec2_state) = rec.sec2_state() {
        let mut acr_io = AcrIo {
            guard,
            sec2_root: rec.sec2_root,
        };
        let fin = sec2_state.finish(&mut acr_io);
        if fin.is_err() || sec2_recovery_pending(&sec2_state) {
            rec.set_sec2_state(Some(&sec2_state));
            guard.set_gp104_pmu_i2c_recovery(rec);
            return Err(-16);
        }
        rec.set_sec2_state(None);
        if sec2_state.submitted {
            rec.set_wpr_unresolved(true);
        }
        guard.set_gp104_pmu_i2c_recovery(rec);
    }
    if rec.pmu_unresolved() {
        let mut bus = Bus(guard);
        if pmu_reset_hold_release(&mut bus).is_err() || !pmu_is_halted_or_reset(guard) {
            return Err(-16);
        }
        rec.set_pmu_unresolved(false);
        guard.set_gp104_pmu_i2c_recovery(rec);
    }
    Ok(())
}

fn sec2_has_live_resources(res: &gp106_sec2_control::RunState) -> bool {
    res.running || res.mapped || res.pinned || res.space || res.instance
}

fn sec2_recovery_pending(state: &gp106_sec2_run::State) -> bool {
    sec2_has_live_resources(&state.resources)
        || (state.saved_irq.is_some() && !state.irq_restored)
}

struct UnloadMeta {
    img_len: usize,
    os_code_off: u32,
    os_code_sz: u32,
    os_data_off: u32,
    os_data_sz: u32,
    app_code_off: u32,
    app_code_sz: u32,
}

fn decode_acr_unload_image(
    pack: &Pack<'_>,
    workspace: &mut Workspace,
    image: &mut [u8],
) -> Result<UnloadMeta, i32> {
    let img_rec = pack.tagged(ACR_UNLOAD_BUNDLE, 0x23).ok_or(-2)?;
    let hdr_rec = pack.tagged(ACR_UNLOAD_BUNDLE, 0x18).ok_or(-2)?;
    let img_len = firmware_unpack::unpack(
        img_rec.header,
        img_rec.stored,
        image,
        workspace,
        Limits {
            max_output: UNLOAD_SCRATCH_MAX,
            max_blocks: 512,
            max_symbols: 1_000_000,
        },
    )
    .map_err(|_| -22)?
    .bytes();
    let mut meta = [0u8; 64];
    let hdr_len = firmware_unpack::unpack(
        hdr_rec.header,
        hdr_rec.stored,
        &mut meta,
        workspace,
        Limits {
            max_output: 64,
            max_blocks: 64,
            max_symbols: 4096,
        },
    )
    .map_err(|_| -22)?
    .bytes();
    if hdr_len < 28 {
        return Err(-22);
    }
    let rd32 = |buf: &[u8], off: usize| -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };
    let os_code_off = rd32(&meta, 0);
    let os_code_sz = rd32(&meta, 4);
    let os_data_off = rd32(&meta, 8);
    let os_data_sz = rd32(&meta, 12);
    let app_code_off = rd32(&meta, 20);
    let app_code_sz = rd32(&meta, 24);
    let span_fits = |off: u32, sz: u32| -> bool {
        (off as usize)
            .checked_add(sz as usize)
            .is_some_and(|end| end <= img_len)
    };
    if !span_fits(os_code_off, os_code_sz)
        || !span_fits(os_data_off, os_data_sz)
        || !span_fits(app_code_off, app_code_sz)
    {
        return Err(-22);
    }
    Ok(UnloadMeta {
        img_len,
        os_code_off,
        os_code_sz,
        os_data_off,
        os_data_sz,
        app_code_off,
        app_code_sz,
    })
}

fn preflight_acr_unload(pack: &Pack<'_>) -> Result<(), i32> {
    let bl_scratch_sz = acr_unload::loader_scratch_bytes(pack).map_err(|_| -2)?;
    let mut ws_buf = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(-12)?;
    let workspace = unsafe { &mut *(ws_buf.as_mut_slice().as_mut_ptr() as *mut Workspace) };
    let mut image = HeapBuf::alloc(UNLOAD_SCRATCH_MAX).ok_or(-12)?;
    let mut bl_scratch = HeapBuf::alloc(bl_scratch_sz).ok_or(-12)?;
    let _meta = decode_acr_unload_image(pack, workspace, image.as_mut_slice())?;
    let inputs = gp104_devinit_inputs();
    match acr_unload::validate_loader(
        pack,
        workspace,
        bl_scratch.as_mut_slice(),
        inputs.max_imem_words,
    ) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(_)) | Err(_) => Err(-22),
    }
}

fn pmu_is_halted_or_reset(guard: &mut LockedGpuRegisters) -> bool {
    let halted = guard
        .read(nv_rs_core::gpu::acr_load::PMU_BASE + flcn::CPUCTL)
        .is_ok_and(|w| w != u32::MAX && w >> 20 != 0xbad && w & flcn::CPUCTL_HALTED != 0);
    let held_in_reset = guard
        .read(pmu_unload::ENGINE_RESET)
        .is_ok_and(|w| w != u32::MAX && w >> 20 != 0xbad && w & 1 != 0);
    halted || held_in_reset
}

fn pmu_reset_hold_release(io: &mut impl RegisterIo) -> Result<(), NvStatus> {
    io.read32(pmu_unload::REG_1221FC)?;
    let allowed = io.read32(pmu_unload::ENGINE_RESET_STATUS)?;
    if allowed == u32::MAX || (allowed >> 4) & 1 == 0 {
        return Err(pmu_unload::NOT_SUPPORTED);
    }
    io.write32(pmu_unload::ENGINE_RESET, 1)?;
    for _ in 0..10 {
        io.read32(pmu_unload::ENGINE_RESET)?;
    }
    io.write32(pmu_unload::ENGINE_RESET, 0)?;
    for _ in 0..10 {
        io.read32(pmu_unload::ENGINE_RESET)?;
    }
    if io.read32(pmu_unload::ENGINE_RESET)? & 1 != 0 {
        return Err(NvStatus(0xffff));
    }
    for _ in 0..10_000 {
        if io.read32(pmu_ls_start::DMACTL)? & 6 == 0 {
            return Ok(());
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    Err(NvStatus(0x65))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartError {
    /// No hardware state was left owned, or rollback confirmed clean release.
    Clean(i32),
    /// Startup or rollback left unresolved SEC2, PMU, WPR1, or DMA state.
    Unresolved(i32),
}

#[repr(C)]
struct SessionInner {
    layout: CarveLayout,
    transport: pmu_fbq::Transport,
    pramin: pramin::Window,
    cmd_buf: HeapBuf,
    sec2_state: Option<gp106_sec2_run::State>,
    pmu_started: bool,
    wpr_loaded: bool,
}

pub struct Session {
    storage: HeapBuf,
}

impl Session {
    fn inner_mut(&mut self) -> &mut SessionInner {
        unsafe { &mut *(self.storage.as_mut_slice().as_mut_ptr() as *mut SessionInner) }
    }

    /// Boots GP104 ACR + LS PMU inside the top VRAM carve and waits for `INIT`.
    #[inline(never)]
    pub fn start(
        lease: &GpuLease,
        fw_pack: &Result<LoadedPack, crate::firmware_pack::Error>,
        probed_vram: Option<u64>,
        vram_bytes: u64,
    ) -> Result<Self, StartError> {
        let pci = lease.pci_token();
        let has_prior_unresolved = !lease.gp104_pmu_i2c_recovery().is_clean()
            || unsafe { lease.lock_register_io() }
                .map(|g| g.devinit_progress().get() == DevinitProgress::DmaRetained)
                .unwrap_or(false);
        let Ok(loaded) = fw_pack else {
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x10) };
            return Err(if has_prior_unresolved {
                StartError::Unresolved(-2)
            } else {
                StartError::Clean(-2)
            });
        };
        let pack = loaded.pack().map_err(|_| {
            if has_prior_unresolved {
                StartError::Unresolved(-22)
            } else {
                StartError::Clean(-22)
            }
        })?;
        if !gp106_acr::records_present(&pack) {
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x11) };
            return Err(if has_prior_unresolved {
                StartError::Unresolved(-2)
            } else {
                StartError::Clean(-2)
            });
        }
        if let Err(err) = preflight_acr_unload(&pack) {
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x13) };
            return Err(if has_prior_unresolved {
                StartError::Unresolved(err)
            } else {
                StartError::Clean(err)
            });
        }
        let Some(layout) = CarveLayout::from_vram(probed_vram, vram_bytes) else {
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x12) };
            return Err(if has_prior_unresolved {
                StartError::Unresolved(-28)
            } else {
                StartError::Clean(-28)
            });
        };

        let mut storage = HeapBuf::alloc(mem::size_of::<SessionInner>()).ok_or(
            if has_prior_unresolved {
                StartError::Unresolved(-12)
            } else {
                StartError::Clean(-12)
            },
        )?;
        let cmd_buf = HeapBuf::alloc(pmu_fbq::COMMAND_ELEMENT as usize).ok_or(
            if has_prior_unresolved {
                StartError::Unresolved(-12)
            } else {
                StartError::Clean(-12)
            },
        )?;
        let inner_ptr = NonNull::new(storage.as_mut_slice().as_mut_ptr()).ok_or(
            if has_prior_unresolved {
                StartError::Unresolved(-12)
            } else {
                StartError::Clean(-12)
            },
        )?;
        unsafe {
            inner_ptr.cast::<SessionInner>().write(SessionInner {
                layout,
                transport: pmu_fbq::Transport::for_pascal(),
                pramin: pramin::Window::new(),
                cmd_buf,
                sec2_state: None,
                pmu_started: false,
                wpr_loaded: false,
            });
        }
        let mut session = Self { storage };
        if let Err(start_err) = session.start_locked(lease, &pack) {
            let had_session_state = {
                let inner = session.inner_mut();
                inner.sec2_state.is_some()
                    || inner.pmu_started
                    || inner.wpr_loaded
                    || inner.pramin.recovery_required()
            };
            if had_session_state {
                if let Err(stop_err) = session.stop(lease, Some(&pack)) {
                    return Err(StartError::Unresolved(stop_err));
                }
            }
            lease.release_gp104_recovery_if_clean();
            return Err(start_err);
        }
        Ok(session)
    }

    #[inline(never)]
    fn start_locked(&mut self, lease: &GpuLease, pack: &Pack<'_>) -> Result<(), StartError> {
        let pci = lease.pci_token();
        let (sec2_root, stale_wpr, fuse_word) = {
            let mut guard = unsafe { lease.lock_register_io() }.map_err(StartError::Clean)?;
            guard.try_claim_retained_gp104_recovery();
            if guard.devinit_progress().get() == DevinitProgress::DmaRetained {
                return Err(StartError::Unresolved(-5));
            }
            reconcile_non_wpr_under_guard(&mut guard).map_err(StartError::Unresolved)?;
            let mut rec = guard.gp104_pmu_i2c_recovery();

            let sec2_root = self.inner_mut().layout.sec2_pages[1];
            let existing_wpr = {
                let mut acr_io = AcrIo {
                    guard: &mut guard,
                    sec2_root,
                };
                acr_wpr_region::read_region(&mut acr_io, 1)
            };
            let existing = match existing_wpr {
                Ok(Ok(region)) => region,
                _ => {
                    return Err(if rec.wpr_unresolved() {
                        StartError::Unresolved(-5)
                    } else {
                        StartError::Clean(-5)
                    });
                }
            };
            let stale = !is_wpr_unlocked(existing);
            if !stale && rec.wpr_unresolved() {
                rec.set_wpr_unresolved(false);
                guard.set_gp104_pmu_i2c_recovery(rec);
            }
            let fuse = if stale {
                guard.read(flcn::REG_10AC08).unwrap_or(0)
            } else {
                0
            };
            guard
                .reserve_gp104_recovery_slot()
                .map_err(|e| if rec.is_clean() { StartError::Clean(e) } else { StartError::Unresolved(e) })?;
            (sec2_root, stale, fuse)
        };
        if stale_wpr {
            let unload_ok = matches!(
                run_acr_unload(lease, pci, sec2_root, pack, fuse_word),
                Ok((NvStatus::OK, 0, Some(r1))) if is_wpr_unlocked(r1)
            );
            if let Ok(guard) = unsafe { lease.lock_register_io() } {
                let mut rec = guard.gp104_pmu_i2c_recovery();
                rec.set_wpr_unresolved(!unload_ok);
                guard.set_gp104_pmu_i2c_recovery(rec);
            } else if !unload_ok {
                let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
                rec.set_wpr_unresolved(true);
                lease.retain_gp104_pmu_i2c_recovery(rec);
            }
            if !unload_ok {
                return Err(StartError::Unresolved(-5));
            }
        }

        let mut ws_buf = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(StartError::Clean(-12))?;
        let ws = unsafe { &mut *(ws_buf.as_mut_slice().as_mut_ptr() as *mut Workspace) };
        let mut guard = unsafe { lease.lock_register_io() }.map_err(StartError::Clean)?;

        let inner = self.inner_mut();
        boot_acr(&mut guard, inner, pack, ws).map_err(StartError::Clean)?;
        boot_pmu(&mut guard, inner).map_err(StartError::Clean)
    }

    /// Reads INA3221 board power in milliwatts through the active LS PMU session.
    #[inline(never)]
    pub fn poll_power_mw(&mut self, lease: &GpuLease, cfg: VbiosIna3221) -> Option<u32> {
        let mut guard = unsafe { lease.lock_register_io() }.ok()?;
        let pci = lease.pci_token();
        let inner = self.inner_mut();
        if !inner.pmu_started || inner.transport.has_failed() {
            return None;
        }
        if inner.pramin.recovery_required() {
            let mut bus = Bus(&mut guard);
            if inner.pramin.recover(&mut bus).is_err() {
                return None;
            }
        }
        let SessionInner {
            layout,
            transport,
            pramin,
            cmd_buf,
            ..
        } = inner;
        let mut pmu_io = PmuIo {
            guard: &mut guard,
            win: pramin,
            layout,
            cmd_buf: cmd_buf.as_mut_slice(),
        };
        let res = pmu_i2c::ina3221_read_board_power_fxp8_8(
            &mut pmu_io,
            transport,
            u32::from(cfg.port),
            cfg.addr_7bit,
            [
                u32::from(cfg.shunts_fxp8_8[0]),
                u32::from(cfg.shunts_fxp8_8[1]),
                u32::from(cfg.shunts_fxp8_8[2]),
            ],
            PMU_I2C_SPEED_KHZ,
        );
        if inner.pramin.recovery_required() {
            let mut bus = Bus(&mut guard);
            let _ = inner.pramin.recover(&mut bus);
        }
        match res {
            Ok(reading) => {
                use nv_rs_core::gpu::pmgr_i2c::{INA3221_DIE_ID_3221, INA3221_MFG_ID_TI};
                if reading.mfg_id != INA3221_MFG_ID_TI || reading.die_id != INA3221_DIE_ID_3221 {
                    unsafe {
                        nv_rs_bringup_note(
                            pci,
                            NOTE_PMU_I2C_DETAIL,
                            0x6000_0000 | (u32::from(reading.mfg_id) << 16) | u32::from(reading.die_id),
                        );
                    }
                    return None;
                }
                (100..=450_000)
                    .contains(&reading.total_mw)
                    .then_some(reading.total_mw)
            }
            Err(err) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, i2c_err_code(err)) };
                None
            }
        }
    }

    /// Halts the LS PMU and runs GP104 ACR Unload (`0x11413c0`) via the PMU
    /// generic bootloader (`0x11432e0`) so WPR1 is released cleanly.
    #[inline(never)]
    pub fn stop(mut self, lease: &GpuLease, fw_pack: Option<&Pack<'_>>) -> Result<(), i32> {
        let pci = lease.pci_token();
        let mut stop_err: Option<i32> = None;
        let mut guard = match unsafe { lease.lock_register_io() } {
            Ok(g) => g,
            Err(err) => {
                let inner = self.inner_mut();
                let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
                let sec2 = inner.sec2_state.take();
                rec.set_sec2_state(sec2.as_ref());
                rec.sec2_root = inner.layout.sec2_pages[1];
                rec.set_wpr_unresolved(inner.wpr_loaded);
                rec.set_pmu_unresolved(inner.pmu_started);
                rec.set_pramin_restore(inner.pramin.pending_restore());
                lease.retain_gp104_pmu_i2c_recovery(rec);
                return Err(err);
            }
        };
        if self.inner_mut().pramin.recovery_required() {
            let mut bus = Bus(&mut guard);
            if self.inner_mut().pramin.recover(&mut bus).is_err() {
                stop_err = Some(-5);
                let mut rec = guard.gp104_pmu_i2c_recovery();
                if rec.pramin_restore().is_none() {
                    rec.set_pramin_restore(self.inner_mut().pramin.pending_restore());
                    guard.set_gp104_pmu_i2c_recovery(rec);
                }
            }
        }
        let (wpr_loaded, pmu_unresolved, sec2_root, fuse_word) = {
            let SessionInner {
                layout,
                transport,
                pramin,
                cmd_buf,
                sec2_state,
                pmu_started,
                wpr_loaded,
            } = self.inner_mut();
            if let Some(mut st) = sec2_state.take() {
                let mut acr_io = AcrIo {
                    guard: &mut guard,
                    sec2_root: layout.sec2_pages[1],
                };
                let fin = st.finish(&mut acr_io);
                if fin.is_err() || sec2_recovery_pending(&st) {
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    rec.set_sec2_state(Some(&st));
                    rec.sec2_root = layout.sec2_pages[1];
                    rec.set_wpr_unresolved(rec.wpr_unresolved() || *wpr_loaded);
                    rec.set_pmu_unresolved(rec.pmu_unresolved() || *pmu_started);
                    if rec.pramin_restore().is_none() {
                        rec.set_pramin_restore(pramin.pending_restore());
                    }
                    guard.set_gp104_pmu_i2c_recovery(rec);
                    return Err(-5);
                }
            }
            let mut pmu_unresolved = false;
            if *pmu_started {
                let was_ready = transport.is_ready();
                let kernel_state = if was_ready {
                    pmu_irq_service::STATE_INIT_DONE
                } else {
                    pmu_irq_service::STATE_STARTED
                };
                let unload_res = {
                    let mut pmu_io = PmuIo {
                        guard: &mut guard,
                        win: pramin,
                        layout,
                        cmd_buf: cmd_buf.as_mut_slice(),
                    };
                    pmu_unload::unload(
                        &mut pmu_io,
                        transport,
                        &pmu_unload::Inputs {
                            kernel_state,
                            pmu_9a2: false,
                            buffer_mapped: false,
                        },
                    )
                };
                if let Err(st) = unload_res {
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, 0x8000_0000 | st.0);
                    }
                } else if let Ok(out) = unload_res {
                    if !out.detached && was_ready {
                        unsafe {
                            nv_rs_bringup_note(
                                pci,
                                NOTE_PMU_I2C_DETAIL,
                                0x8100_0000 | out.status.0,
                            );
                        }
                    }
                }
                transport.shut_down();
                let _ = guard.write(pmu_ls_start::IRQMCLR, pmu_ls_start::IRQMCLR_ALL);
                *pmu_started = false;

                let confirmed = match unload_res {
                    Ok(out)
                        if out.status == NvStatus::OK
                            && (out.detached || out.reset || !was_ready) =>
                    {
                        let reset_unlocked = guard
                            .read(pmu_unload::ENGINE_RESET_STATUS)
                            .is_ok_and(|w| w != u32::MAX && (w >> 4) & 1 != 0);
                        reset_unlocked || pmu_is_halted_or_reset(&mut guard)
                    }
                    _ => {
                        let mut bus = Bus(&mut guard);
                        pmu_reset_hold_release(&mut bus).is_ok()
                            && pmu_is_halted_or_reset(&mut guard)
                    }
                };
                if !confirmed {
                    pmu_unresolved = true;
                    stop_err = Some(-5);
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    rec.set_pmu_unresolved(true);
                    rec.set_wpr_unresolved(rec.wpr_unresolved() || *wpr_loaded);
                    guard.set_gp104_pmu_i2c_recovery(rec);
                }
            } else {
                transport.shut_down();
            }
            let fuse = if *wpr_loaded && !pmu_unresolved {
                guard.read(flcn::REG_10AC08).unwrap_or(0)
            } else {
                0
            };
            (*wpr_loaded, pmu_unresolved, layout.sec2_pages[1], fuse)
        };
        drop(guard);

        if wpr_loaded {
            let mut wpr_released = false;
            if !pmu_unresolved {
                if let Some(pack) = fw_pack {
                    match run_acr_unload(lease, pci, sec2_root, pack, fuse_word) {
                        Ok((status, mb, r1_opt)) => {
                            let unlocked = r1_opt.is_some_and(is_wpr_unlocked);
                            unsafe {
                                if status == NvStatus::OK && mb == 0 && unlocked {
                                    nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x90);
                                    wpr_released = true;
                                } else {
                                    nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x91);
                                    nv_rs_bringup_note(
                                        pci,
                                        NOTE_PMU_I2C_DETAIL,
                                        (status.0 << 16) | (mb & 0xffff),
                                    );
                                    if let Some(r1) = r1_opt {
                                        nv_rs_bringup_note(
                                            pci,
                                            NOTE_PMU_I2C_DETAIL,
                                            (r1.start >> 12) as u32,
                                        );
                                        nv_rs_bringup_note(
                                            pci,
                                            NOTE_PMU_I2C_DETAIL,
                                            (r1.end >> 12) as u32,
                                        );
                                        nv_rs_bringup_note(
                                            pci,
                                            NOTE_PMU_I2C_DETAIL,
                                            r1.fourth | (r1.third << 4),
                                        );
                                    }
                                }
                            }
                        }
                        Err(e) => unsafe {
                            nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x92);
                            nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, (-e) as u32);
                        },
                    }
                }
            }
            if wpr_released {
                self.inner_mut().wpr_loaded = false;
                if let Ok(guard) = unsafe { lease.lock_register_io() } {
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    rec.set_wpr_unresolved(false);
                    guard.set_gp104_pmu_i2c_recovery(rec);
                }
            } else {
                stop_err.get_or_insert(-5);
                if let Ok(guard) = unsafe { lease.lock_register_io() } {
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    rec.set_wpr_unresolved(true);
                    guard.set_gp104_pmu_i2c_recovery(rec);
                } else {
                    let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
                    rec.set_wpr_unresolved(true);
                    lease.retain_gp104_pmu_i2c_recovery(rec);
                }
            }
        }

        if self.inner_mut().pramin.recovery_required() {
            if let Ok(mut guard) = unsafe { lease.lock_register_io() } {
                let mut bus = Bus(&mut guard);
                if self.inner_mut().pramin.recover(&mut bus).is_err() {
                    stop_err.get_or_insert(-5);
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    if rec.pramin_restore().is_none() {
                        rec.set_pramin_restore(self.inner_mut().pramin.pending_restore());
                        guard.set_gp104_pmu_i2c_recovery(rec);
                    }
                }
            } else {
                stop_err.get_or_insert(-5);
                let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
                rec.set_pramin_restore(self.inner_mut().pramin.pending_restore());
                lease.retain_gp104_pmu_i2c_recovery(rec);
            }
        }
        if stop_err.is_none() {
            lease.release_gp104_recovery_if_clean();
        }
        stop_err.map_or(Ok(()), Err)
    }
}

#[inline(never)]
fn prepare_wpr_and_upload(
    guard: &mut LockedGpuRegisters,
    layout: &CarveLayout,
    pack: &Pack<'_>,
    ws: &mut Workspace,
    win: &mut pramin::Window,
    descriptor: &mut [u8; 0x54],
) -> Result<(u32, u32, u32), i32> {
    let pci = guard.pci_token();
    let req_scratch_sz = gp106_wpr::scratch_bytes(pack).map_err(|_| -22)?;
    let mut req_scratch = HeapBuf::alloc(req_scratch_sz).ok_or(-12)?;
    let wpr_req = gp106_wpr::request(pack, ws, req_scratch.as_mut_slice()).map_err(|_| -22)?;
    if u64::from(wpr_req.allocation_bytes) > WPR_BYTES {
        return Err(-22);
    }
    let mut wpr_buf = HeapBuf::alloc(wpr_req.allocation_bytes as usize).ok_or(-12)?;
    let acr_scratch_sz = gp106_acr::scratch_bytes(pack).map_err(|_| -22)?;
    let mut acr_scratch = HeapBuf::alloc(acr_scratch_sz).ok_or(-12)?;
    let mut sec2_pages = HeapBuf::alloc(gp106_sec2::STORAGE_BYTES).ok_or(-12)?;
    let mut pmu_pages = HeapBuf::alloc(PMU_PT_PAGES * K4 as usize).ok_or(-12)?;
    let zero_page = HeapBuf::alloc(K4 as usize).ok_or(-12)?;

    let debug_word = guard.read(flcn::REG_10AC08)?;
    let pmu_hwcfg = guard.read(pmu_ls_start::HWCFG)?;
    let sec2_hwcfg = guard.read(gp106_sec2_boot::BASE + 0x108)?;

    let mut composed_buf = HeapBuf::alloc(mem::size_of::<wpr_blob::Composed>()).ok_or(-12)?;
    let composed = unsafe {
        let ptr = composed_buf.as_mut_slice().as_mut_ptr() as *mut wpr_blob::Composed;
        (&raw mut (*ptr).total_bytes).write(0);
        (&raw mut (*ptr).count).write(0);
        (&raw mut (*ptr).request.logical_bytes).write(0);
        (&raw mut (*ptr).request.allocation_bytes).write(0);
        (&raw mut (*ptr).request.alignment).write(0);
        (&raw mut (*ptr).request.attributes).write([0, 0]);
        for i in 0..wpr_blob::MAX_CLIENTS {
            (&raw mut (*ptr).clients[i]).write(black_box(None));
        }
        &mut *ptr
    };
    gp106_wpr::compose_into(
        pack,
        &gp106_wpr::Inputs {
            region_base: layout.wpr_primary,
            debug_word,
            pmu_hwcfg,
            sec2_hwcfg,
        },
        ws,
        req_scratch.as_mut_slice(),
        &mut wpr_buf.as_mut_slice()[..wpr_req.logical_bytes as usize],
        composed,
    )
    .map_err(|_| {
        unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x20) };
        -22
    })?;

    let hs = {
        let mut acr_io = AcrIo {
            guard,
            sec2_root: layout.sec2_pages[1],
        };
        match gp106_acr::prepare(&mut acr_io, pack, ws, acr_scratch.as_mut_slice()) {
            Ok(Ok(img)) => img,
            Ok(Err(st)) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0) };
                return Err(-5);
            }
            Err(_) => return Err(-22),
        }
    };
    let wpr_region = gp106_acr::WprRegion {
        primary: layout.wpr_primary,
        shadow: layout.wpr_shadow,
        bytes: wpr_req.allocation_bytes,
        attributes: wpr_req.attributes,
    };
    gp106_acr::patch_wpr(hs.bytes, hs.layout, wpr_region).map_err(|_| -22)?;

    let hs_len = hs.bytes.len() as u32;
    let mapping = gp106_sec2::Mapping::new(
        [
            black_box(layout.sec2_pages[0]),
            black_box(layout.sec2_pages[1]),
            black_box(layout.sec2_pages[2]),
            black_box(layout.sec2_pages[3]),
            black_box(layout.sec2_pages[4]),
            black_box(layout.sec2_pages[5]),
        ],
        layout.sec2_hs,
        hs_len,
    )
    .map_err(|_| -22)?;
    mapping
        .prepare(sec2_pages.as_mut_slice())
        .map_err(|_| -22)?;
    mapping
        .write_dma_descriptor(hs.layout, descriptor)
        .map_err(|_| -22)?;

    encode_pmu_page_tables(pmu_pages.as_mut_slice(), layout).map_err(|_| -22)?;
    pramin_zero_range(
        guard,
        win,
        zero_page.as_slice(),
        layout.pmu_surface,
        PMU_SURF_ALLOC_BYTES,
    )
    .map_err(|_| -5)?;
    {
        let mut bus = Bus(guard);
        win.write(&mut bus, layout.pmu_pages[0], pmu_pages.as_slice())
            .map_err(|_| -5)?;
    }

    let upload_res = gp106_upload::upload(
        guard,
        win,
        &mapping,
        wpr_region,
        gp106_upload::Images {
            hs: hs.bytes,
            wpr: wpr_buf.as_mut_slice(),
            logical_bytes: composed.total_bytes,
            pages: sec2_pages.as_slice(),
        },
    );
    if upload_res.is_err() {
        let _ = gp106_upload::recover(guard, win);
        unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x25) };
        return Err(-5);
    }
    Ok((hs_len, wpr_region.bytes, wpr_region.attributes[1]))
}

#[inline(never)]
fn boot_acr(
    guard: &mut LockedGpuRegisters,
    inner: &mut SessionInner,
    pack: &Pack<'_>,
    ws: &mut Workspace,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let layout = &inner.layout;
    let win = &mut inner.pramin;

    let sec2 = {
        let mut acr_io = AcrIo {
            guard,
            sec2_root: layout.sec2_pages[1],
        };
        gp106_sec2_inputs::read(&mut acr_io).map_err(|e| {
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, e_code(&e)) };
            -5
        })?
    };
    let boot0 = guard.read(0)?;

    let mut desc_buf = HeapBuf::alloc(0x54).ok_or(-12)?;
    let descriptor: &mut [u8; 0x54] = desc_buf
        .as_mut_slice()
        .try_into()
        .map_err(|_| -22)?;
    let (hs_len, wpr_bytes, wpr_attr1) =
        prepare_wpr_and_upload(guard, layout, pack, ws, win, descriptor)?;
    let mapping = gp106_sec2::Mapping::new(
        [
            black_box(layout.sec2_pages[0]),
            black_box(layout.sec2_pages[1]),
            black_box(layout.sec2_pages[2]),
            black_box(layout.sec2_pages[3]),
            black_box(layout.sec2_pages[4]),
            black_box(layout.sec2_pages[5]),
        ],
        layout.sec2_hs,
        hs_len,
    )
    .map_err(|_| -22)?;

    let loader_scratch_sz = gp106_acr::loader_scratch_bytes(pack).map_err(|_| -22)?;
    let mut loader_scratch = HeapBuf::alloc(loader_scratch_sz).ok_or(-12)?;
    let sec2_loader = match gp106_acr::prepare_loader(
        pack,
        ws,
        loader_scratch.as_mut_slice(),
        0x4000,
    ) {
        Ok(Ok(loader)) => loader,
        _ => return Err(-22),
    };
    let loader = gp106_sec2_boot::Loader::new(sec2_loader.code, sec2_loader.entry, 0x4000)
        .map_err(|_| -22)?;

    let mut acr_io = AcrIo {
        guard,
        sec2_root: layout.sec2_pages[1],
    };
    let mut run_state = gp106_sec2_run::State::new();
    let mut reset_fields = gp106_sec2_control::ResetFields::default();
    let reset_inputs = gp106_sec2_control::ResetInputs {
        enable_mask: sec2.enable_mask,
        boot0,
        interrupt_managed: false,
    };
    let run_res = gp106_sec2_run::run(
        &mut acr_io,
        &mut run_state,
        &mut reset_fields,
        reset_inputs,
        &mapping,
        descriptor,
        &loader,
    );
    match run_res {
        Ok(NvStatus::OK) => {
            inner.wpr_loaded = true;
            if sec2_recovery_pending(&run_state) {
                let _ = run_state.finish(&mut acr_io);
                if sec2_recovery_pending(&run_state) {
                    inner.sec2_state = Some(run_state);
                    return Err(-5);
                }
            }
        }
        Ok(st) => {
            unsafe {
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x30);
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0);
            }
            if sec2_recovery_pending(&run_state) {
                let _ = run_state.finish(&mut acr_io);
                if sec2_recovery_pending(&run_state) {
                    inner.sec2_state = Some(run_state);
                }
            }
            if run_state.submitted
                && !matches!(
                    acr_wpr_region::read_region(&mut acr_io, 1),
                    Ok(Ok(r1)) if is_wpr_unlocked(r1)
                )
            {
                inner.wpr_loaded = true;
            }
            return Err(-5);
        }
        Err(err) => {
            unsafe {
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x31);
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, sec2_err_code(err));
            }
            if sec2_recovery_pending(&run_state) {
                let _ = run_state.finish(&mut acr_io);
                if sec2_recovery_pending(&run_state) {
                    inner.sec2_state = Some(run_state);
                }
            }
            if run_state.submitted
                && !matches!(
                    acr_wpr_region::read_region(&mut acr_io, 1),
                    Ok(Ok(r1)) if is_wpr_unlocked(r1)
                )
            {
                inner.wpr_loaded = true;
            }
            return Err(-5);
        }
    }

    let Ok((mb_status, mb)) = gp106_acr_verify::check_mailbox(&mut acr_io) else {
        return Err(-5);
    };
    if mb_status != NvStatus::OK {
        unsafe {
            nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x32);
            nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, mb.first);
        }
        return Err(-5);
    }
    let expect = gp106_acr_verify::WprExpectation {
        primary: layout.wpr_primary,
        allocation_bytes: wpr_bytes,
        write_mask: wpr_attr1,
    };
    if let Ok(st) = gp106_acr_verify::check_regions(&mut acr_io, expect) {
        if st != NvStatus::OK {
            let r1 = acr_wpr_region::read_region(&mut acr_io, 1)
                .map_err(|_| -5)?
                .map_err(|_| -5)?;
            let r1_ok = r1.start == layout.wpr_primary
                && r1.end == layout.wpr_primary + u64::from(wpr_bytes) - 1
                && r1.fourth == wpr_attr1;
            if !r1_ok {
                unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x33) };
                return Err(-5);
            }
        }
    } else {
        unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x34) };
        return Err(-5);
    }
    Ok(())
}

#[inline(never)]
fn boot_pmu(guard: &mut LockedGpuRegisters, inner: &mut SessionInner) -> Result<(), i32> {
    let pci = guard.pci_token();
    let SessionInner {
        layout,
        transport,
        pramin,
        cmd_buf,
        pmu_started,
        ..
    } = inner;

    let load_outcome = match {
        let mut pmu_io = PmuIo {
            guard,
            win: pramin,
            layout,
            cmd_buf: cmd_buf.as_mut_slice(),
        };
        pmu_ls_start::load(
            &mut pmu_io,
            &pmu_ls_start::Inputs {
                instance_address: layout.pmu_pages[0],
                surface_address: layout.pmu_surface,
                surface_bytes: PMU_SURF_BYTES,
                buffer: false,
                boot_vector: PMU_BOOT_VECTOR,
                os_version: PMU_OS_WORD,
                gpu_90c: false,
                gpu_916: false,
                gpu_6d59: false,
                argument_cb0: 0,
                gcx: false,
                lpwr_gating: false,
                second_surface: false,
            },
        )
    } {
        Ok(outcome) => outcome,
        Err(st) => {
            if !pmu_is_halted_or_reset(guard) {
                *pmu_started = true;
            }
            unsafe {
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x40);
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0);
            }
            return Err(-5);
        }
    };
    if load_outcome.status != NvStatus::OK || load_outcome.state != pmu_irq_service::STATE_STARTED
    {
        unsafe {
            nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x41);
            nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, load_outcome.status.0);
        }
        *pmu_started =
            load_outcome.state != pmu_irq_service::STATE_NONE || !pmu_is_halted_or_reset(guard);
        return Err(-5);
    }
    *pmu_started = true;

    let mut pmu_io = PmuIo {
        guard,
        win: pramin,
        layout,
        cmd_buf: cmd_buf.as_mut_slice(),
    };
    let gate = pmu_irq_service::Gate::running(pmu_irq_service::STATE_STARTED);
    let mut scratch = [0u8; 0x18];
    let mut init_ok = false;
    for _ in 0..INIT_TIMEOUT_POLLS {
        if pmu_fbq::Io::interrupt_pass(&mut pmu_io).map_err(|_| -5)? {
            match pmu_irq_service::service(&mut pmu_io, transport, &gate, &mut scratch) {
                Ok(pass) => {
                    if let Some(st) = pass.init {
                        init_ok = st == NvStatus::OK;
                        if !init_ok {
                            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0) };
                        }
                        break;
                    }
                }
                Err(st) => {
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x43);
                        nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0);
                    }
                    return Err(-5);
                }
            }
        }
        unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
    }
    if !init_ok {
        unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x42) };
        return Err(-110);
    }
    transport.interrupt_entry = Some(pmu_irq_service::Gate::running(
        pmu_irq_service::STATE_INIT_DONE,
    ));
    unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x01) };
    Ok(())
}

impl Drop for Session {
    fn drop(&mut self) {
        // Drop inner HeapBuf (`cmd_buf`) before freeing `storage`.
        unsafe {
            core::ptr::drop_in_place(self.storage.as_mut_slice().as_mut_ptr() as *mut SessionInner);
        }
    }
}

#[inline(never)]
fn run_acr_unload(
    lease: &GpuLease,
    pci: *mut c_void,
    sec2_root: u64,
    pack: &Pack<'_>,
    fuse_word: u32,
) -> Result<(NvStatus, u32, Option<acr_wpr_region::Region>), i32> {
    let mut guard = unsafe { lease.lock_register_io() }?;
    // Match OBJACR Unload (_nv016972rm -> _nv016925rm / acr_unload::unlock): never
    // launch the HS unload image when WPR1 is already unlocked or unreadable.
    let initial_wpr = {
        let mut acr_io = AcrIo {
            guard: &mut guard,
            sec2_root,
        };
        acr_wpr_region::read_region(&mut acr_io, 1)
    };
    match initial_wpr {
        Ok(Ok(r1)) if is_wpr_unlocked(r1) => return Ok((NvStatus::OK, 0, Some(r1))),
        Ok(Ok(_)) => {}
        _ => return Err(-5),
    }

    let mut ws_buf = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(-12)?;
    let workspace = unsafe { &mut *(ws_buf.as_mut_slice().as_mut_ptr() as *mut Workspace) };
    let mut image = HeapBuf::alloc(UNLOAD_SCRATCH_MAX).ok_or(-12)?;
    let meta = decode_acr_unload_image(pack, workspace, image.as_mut_slice())?;

    let rd32 = |buf: &[u8], off: usize| -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };
    let img = image.as_mut_slice();
    if let Some(loc_rec) = pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x3b) {
        if loc_rec.stored.len() >= 4 {
            let patch_loc = rd32(loc_rec.stored, 0) as usize;
            let is_debug = (fuse_word >> 20) & 1 != 0;
            let sig_rec = if is_debug {
                pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x39)
                    .or_else(|| pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x3d))
            } else {
                pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x3d)
                    .or_else(|| pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x39))
            };
            if let Some(sig) = sig_rec {
                if sig.stored.len() >= 16
                    && patch_loc.checked_add(16).is_some_and(|end| end <= meta.img_len)
                {
                    for i in 0..16 {
                        img[patch_loc + i] = sig.stored[i];
                    }
                }
            }
        }
    }

    let bl_scratch_sz = acr_unload::loader_scratch_bytes(pack).map_err(|_| -22)?;
    let mut bl_scratch = HeapBuf::alloc(bl_scratch_sz).ok_or(-12)?;

    let dma_bytes = meta.img_len.next_multiple_of(4096) as u64;
    let mut dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|e| e.0)?;
    let backing = match dma.allocate(dma_bytes, 0x1000) {
        Ok(b) => b,
        Err(e) => {
            let _ = dma.close();
            return Err(e.0);
        }
    };
    let mapping = match dma.map(&backing) {
        Ok(m) => m,
        Err(e) => {
            let _ = dma.release(&backing);
            let _ = dma.close();
            return Err(e.0);
        }
    };
    let staged = unsafe { dma.write_backing(&backing, 0, &img[..meta.img_len]) }.is_ok()
        && dma.sync_for_device(&backing, &mapping, 0, dma_bytes).is_ok();
    if !staged {
        let _ = dma.unmap(&backing, &mapping);
        let _ = dma.release(&backing);
        let _ = dma.close();
        return Err(-5);
    }

    let mut desc = [0u8; 0x54];
    let data_dma = mapping.address.saturating_add(u64::from(meta.os_data_off));
    desc[0x20..0x24].copy_from_slice(&4u32.to_le_bytes());
    desc[0x24..0x2c].copy_from_slice(&mapping.address.to_le_bytes());
    desc[0x2c..0x30].copy_from_slice(&meta.os_code_off.to_le_bytes());
    desc[0x30..0x34].copy_from_slice(&meta.os_code_sz.to_le_bytes());
    desc[0x34..0x38].copy_from_slice(&meta.app_code_off.to_le_bytes());
    desc[0x38..0x3c].copy_from_slice(&meta.app_code_sz.to_le_bytes());
    desc[0x40..0x48].copy_from_slice(&data_dma.to_le_bytes());
    desc[0x48..0x4c].copy_from_slice(&meta.os_data_sz.to_le_bytes());

    let mut pmu_state = acr_unload::PmuState {
        word_f60: acr_unload::NO_IMAGE,
        ..acr_unload::PmuState::default()
    };
    let exec_res = (|| {
        const PCI_COMMAND: u32 = 0x8_8004;
        const PCI_BUS_MASTER: u32 = 0x4;
        let pci_cmd = guard.read(PCI_COMMAND).unwrap_or(u32::MAX);
        if pci_cmd == u32::MAX {
            return Err(-5);
        }
        let master_was_on = pci_cmd & PCI_BUS_MASTER != 0;
        if !master_was_on && unsafe { nv_rs_pci_bus_master(pci, true) } != 0 {
            return Err(-5);
        }

        let mut io = DevinitIo {
            guard: &mut guard,
            monotonic_timeout: true,
        };
        let mut flcn_state = acr_unload::PmuFalcon {
            byte_3aa: true,
            byte_3bb: true,
            ..acr_unload::PmuFalcon::default()
        };
        let inputs = gp104_devinit_inputs();
        let launch_res = acr_unload::launch_hs(
            &mut io,
            pack,
            workspace,
            bl_scratch.as_mut_slice(),
            &mut flcn_state,
            &mut pmu_state,
            &inputs,
            &desc,
        );
        let master_restored = if !master_was_on {
            unsafe { nv_rs_pci_bus_master(pci, false) == 0 }
        } else {
            true
        };
        let status = launch_res.map_err(|_| -5)?;
        if !master_restored {
            return Err(-5);
        }
        let mb = guard.read(pmu_ls_start::PMU_BASE + 0x040).unwrap_or(u32::MAX);
        let mut acr_io = AcrIo {
            guard: &mut guard,
            sec2_root,
        };
        let r1_opt = acr_wpr_region::read_region(&mut acr_io, 1)
            .ok()
            .and_then(Result::ok);
        Ok((status, mb, r1_opt))
    })();

    let halted_or_reset = pmu_is_halted_or_reset(&mut guard);
    let dma_can_release = !pmu_state.descriptor_written
        || halted_or_reset
        || (exec_res.is_ok()
            && !pmu_state.byte_42f
            && pmu_state.word_f60 == acr_unload::NO_IMAGE);
    if dma_can_release {
        if dma.unmap(&backing, &mapping).is_ok() {
            let _ = dma.release(&backing);
        }
        if dma.close_in_place().is_ok() {
            return exec_res;
        }
    }
    guard.retain_devinit_dma(dma);
    Err(-5)
}

fn e_code(e: &gp106_sec2_inputs::Error) -> u32 {
    match e {
        gp106_sec2_inputs::Error::Register(s) => 0x1000 | s.0,
        gp106_sec2_inputs::Error::Pbdma => 0x2001,
        gp106_sec2_inputs::Error::Format => 0x2002,
        gp106_sec2_inputs::Error::Absent => 0x2003,
        gp106_sec2_inputs::Error::Changed => 0x2004,
    }
}

fn sec2_err_code(e: gp106_sec2_run::Error) -> u32 {
    match e {
        gp106_sec2_run::Error::State => 0x3001,
        gp106_sec2_run::Error::EnableMask => 0x3002,
        gp106_sec2_run::Error::Service(s) => 0x3100 | s.0,
        gp106_sec2_run::Error::Executed(s) => 0x3200 | s.0,
        gp106_sec2_run::Error::Loader(_) => 0x3003,
    }
}

fn i2c_err_code(e: nv_rs_core::gpu::pmgr_i2c::I2cError) -> u32 {
    use nv_rs_core::gpu::pmgr_i2c::I2cError;
    match e {
        I2cError::InvalidPort => 0x4001,
        I2cError::BusError => 0x4002,
        I2cError::NoAck => 0x4003,
        I2cError::Timeout => 0x4004,
        I2cError::BusBusy => 0x4005,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carve_layout_is_aligned_and_disjoint_inside_top_band() {
        let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();
        assert_eq!(layout.base, 0x1_ffc0_0000);
        assert_eq!(layout.wpr_shadow & 0x1_ffff, 0);
        assert_eq!(layout.wpr_primary & 0x1_ffff, 0);
        assert_eq!(layout.wpr_primary - layout.wpr_shadow, WPR_BYTES);
        assert!(layout.pmu_pages[PMU_PT_PAGES - 1] + K4 <= layout.base + CARVE_BYTES);
        assert!(CarveLayout::from_vram(None, 8u64 << 30).is_none());
        assert!(CarveLayout::from_vram(Some(256 << 20), 256 << 20).is_none());
    }

    #[test]
    fn encode_pmu_page_tables_populates_pascal_pdb_and_ptes() {
        extern crate std;
        let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();
        let mut buf = std::vec![0u8; PMU_PT_PAGES * K4 as usize];
        encode_pmu_page_tables(&mut buf, &layout).unwrap();
        let slice = buf.as_slice();
        let va_lim = u64::from_le_bytes(slice[0x208..0x210].try_into().unwrap());
        assert_eq!(va_lim, pmu_bar2::VA_LIMIT);
        let pde0 = u64::from_le_bytes(slice[4 * K4 as usize + 512 + 8..4 * K4 as usize + 512 + 16].try_into().unwrap());
        assert_eq!(pde0 & 3, 2);
        assert_eq!((pde0 >> 8) << 12, layout.pmu_pages[5]);
        let pte0 = u64::from_le_bytes(slice[5 * K4 as usize..5 * K4 as usize + 8].try_into().unwrap());
        assert_eq!(pte0 & 1, 1);
        assert_eq!((pte0 >> 8) << 12, layout.pmu_surface);
    }

    #[test]
    fn wpr_unlocked_predicate_accepts_zero_raw_fields_and_rejects_live_region() {
        assert!(is_wpr_unlocked(acr_wpr_region::Region {
            start: 0,
            end: 0,
            third: 0,
            fourth: 0,
        }));
        assert!(is_wpr_unlocked(acr_wpr_region::Region {
            start: 0,
            end: 0x1_ffff,
            third: 0,
            fourth: 0,
        }));
        assert!(!is_wpr_unlocked(acr_wpr_region::Region {
            start: 0x1_ffd0_0000,
            end: 0x1_ffd9_ffff,
            third: 0,
            fourth: 0x5,
        }));
    }

    #[test]
    fn sec2_recovery_pending_tracks_unrestored_irq_and_pre_launch_resources() {
        let mut st = gp106_sec2_run::State::new();
        assert!(!sec2_recovery_pending(&st));

        // All resources retired, but saved IRQ mask still needs restore.
        st.saved_irq = Some(0x200);
        st.irq_restored = false;
        st.completion = Some(NvStatus::OK);
        assert!(sec2_recovery_pending(&st));

        st.irq_restored = true;
        assert!(!sec2_recovery_pending(&st));

        // Pre-launch failure after create_space leaves pinned/space/instance without running.
        st.resources.instance = true;
        st.resources.space = true;
        st.resources.pinned = true;
        assert!(sec2_recovery_pending(&st));
    }
}
