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
        // stock divergence SD-153: fixed 4 MiB carve (aligned to 2 MiB) inside the upper
        // [vram_bytes - 48 MiB .. vram_bytes) tail reserved above the RM `legacy_vram_window`
        // cursor and below `probed` (128 KiB WPR safe).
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

fn is_pri_fault(word: u32) -> bool {
    nv_rs_core::gpu::bar0_poll::is_pri_fault_word(word)
}

fn refresh_pramin_window(
    guard: &mut LockedGpuRegisters,
    win: &mut pramin::Window,
) -> Result<(), ()> {
    const NV_PBUS_BAR0_WINDOW: u32 = 0x1700;
    let raw_win = guard.read(NV_PBUS_BAR0_WINDOW).map_err(|_| ())?;
    win.observe_window(raw_win).map_err(|_| ())
}

struct Bus<'a>(&'a mut LockedGpuRegisters);

impl Bus<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write(offset, value).map_err(|_| NvStatus(0xffff))
    }
}

impl pramin::Registers for Bus<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Bus::read32(self, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        Bus::write32(self, offset, value)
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
    let mut bus = Bus(guard);
    let pdb_val = ((root_pdb >> 12) as u32) | 0x4;
    let pdb_hi = (root_pdb >> 44) as u32;
    bus.write32(MMU_INVALIDATE_PDB, pdb_val)?;
    bus.write32(MMU_INVALIDATE_PDB_HIGH, pdb_hi)?;
    bus.write32(MMU_INVALIDATE, trigger)?;
    for _ in 0..50_000 {
        if bus.read32(MMU_INVALIDATE)? & 0x8000_0000 == 0 {
            return Ok(());
        }
        // SAFETY: thread-safe busy-wait delay helper.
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
        let value = Bus(self.guard).read32(offset)?;
        if offset == acr_wpr_region::INDEXED_REGISTER && is_pri_fault(value) {
            return Err(NvStatus(0xffff));
        }
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        Bus(self.guard).write32(offset, value)
    }
}

impl gp106_sec2_control::Io for AcrIo<'_> {
    type Timer = u32;
    fn timeout_start(&mut self) -> Result<Self::Timer, NvStatus> {
        Ok(0)
    }
    fn timeout_check(&mut self, timer: &mut Self::Timer, _line: u32) -> Result<NvStatus, NvStatus> {
        Ok(step_poll_timeout(timer, gp106_sec2_control::TIMEOUT))
    }
    fn delay_us(&mut self, us: u32) -> Result<(), NvStatus> {
        // SAFETY: thread-safe busy-wait delay helper.
        unsafe { nv_rs_os_busy_us(us) };
        Ok(())
    }
}

impl gp106_sec2_control::Retire for AcrIo<'_> {
    fn unmap_image(&mut self) -> Result<(), NvStatus> {
        invalidate_mmu_space(self.guard, self.sec2_root, pmu_bar2::INVALIDATE_SPACE)
    }
    fn unpin_space(&mut self) -> Result<(), NvStatus> {
        // Intentional no-op on static carved-VRAM layout: SEC2 page tables live in the
        // pre-carved top-of-VRAM `CarveLayout` rather than dynamically pinned `MemoryDesc`
        // allocations, so no separate unpin operation exists after `unmap_image` TLB flush.
        Ok(())
    }
    fn destroy_space(&mut self) -> Result<(), NvStatus> {
        // Intentional no-op on static carved-VRAM layout: the SEC2 address space uses
        // pre-carved fixed VRAM pages owned by the session rather than a heap-allocated MMU pool.
        Ok(())
    }
    fn release_instance(&mut self) -> Result<(), NvStatus> {
        // Intentional no-op on static carved-VRAM layout: the SEC2 instance block resides in
        // the fixed `CarveLayout` carveout rather than a dynamically allocated instance object.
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
        // stock divergence SD-153: stock `_nv031156rm` checks optional ACR region-policy
        // overrides; GP104 single-WPR1 bring-up validates the carved WPR1 geometry upfront in
        // `verify_acr_wpr_regions`, so returning `OK` proceeds directly to WPR1 programming.
        Ok(NvStatus::OK)
    }
    fn log_region(&mut self, _module: u32, _location: u32, _region: u32) -> Result<(), NvStatus> {
        // stock divergence SD-153: stock diagnostic trace hook for WPR region bounds;
        // non-functional logging is omitted in kernel-object code.
        Ok(())
    }
}

fn encode_pmu_page_tables(pages: &mut [u8], layout: &CarveLayout) -> Result<(), NvStatus> {
    let page_bytes = K4 as usize;
    if pages.len() < PMU_PT_PAGES * page_bytes {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    nv_rs_core::le::idx::zero(&mut pages[..PMU_PT_PAGES * page_bytes]);
    let inst_root = layout.pmu_pages[1];
    let pd2 = layout.pmu_pages[2];
    let pd1 = layout.pmu_pages[3];
    let pd0 = layout.pmu_pages[4];
    let pt0 = layout.pmu_pages[5];
    let pt1 = layout.pmu_pages[6];

    let put64 = |buf: &mut [u8], page_idx: usize, offset: usize, val: u64| {
        let base = page_idx * page_bytes + offset;
        nv_rs_core::le::idx::put_u64(buf, base, val);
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

fn step_poll_timeout(timeout: &mut u32, expired: NvStatus) -> NvStatus {
    *timeout = timeout.saturating_add(1);
    if *timeout > TIMEOUT_POLLS {
        expired
    } else {
        // SAFETY: thread-safe busy-wait delay helper.
        unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
        NvStatus::OK
    }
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
        Bus(self.guard).read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        Bus(self.guard).write32(offset, value)
    }
    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
        Ok(0)
    }
    fn timeout_check(
        &mut self,
        timeout: &mut Self::Timeout,
        _line: u32,
    ) -> Result<NvStatus, NvStatus> {
        Ok(step_poll_timeout(timeout, pmu_ls_start::TIMEOUT))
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
        nv_rs_core::le::idx::put_u64(&mut bytes, 0, address);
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
        gp104_clock_domain_13_khz(&mut regs)
    }
    fn fuse_slot_150(&mut self) -> Result<(NvStatus, bool), NvStatus> {
        Ok((NvStatus::OK, false))
    }
    fn state_dump(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

const NV_PEXTDEV_BOOT_0: u32 = 0x10_1000;
const NV_PEXTDEV_BOOT_0_XTAL_25MHZ: u32 = 1 << 6;
const PWRCLK_MUX_INPUT_XTAL16X: usize = 3;
const PWRCLK_MUX_INPUT_XTAL4X: usize = 11;

fn gp104_crystal_khz(io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
    let strap = io.read32(NV_PEXTDEV_BOOT_0)?;
    Ok(if (strap & NV_PEXTDEV_BOOT_0_XTAL_25MHZ) == 0 {
        27_000
    } else {
        25_000
    })
}

/// Evaluates clock domain `0x13` (`PWRCLK`) for Pascal `GP104` matching 580.178.04
/// `nv-kernel.o_binary` (`_nv020152rm` + `_nv020712rm` + `_nv021051rm` + `_nv021004rm`):
/// handles the cold-POST/bypass XTAL multipliers (input `3` = `16x`, input `0xb` = `4x`)
/// before delegating direct XTAL / `SPPLL0` divider paths to `pmu_level::clock_domain_13_khz`.
fn gp104_clock_domain_13_khz(io: &mut impl RegisterIo) -> Result<Result<u32, NvStatus>, NvStatus> {
    let mux = io.read32(pmu_level::CLOCK_MUX)?;
    let mult = match pmu_level::CLOCK_MUX_TABLE
        .iter()
        .position(|&(mask, value)| mux & mask == value)
    {
        Some(PWRCLK_MUX_INPUT_XTAL16X) => 16,
        Some(PWRCLK_MUX_INPUT_XTAL4X) => 4,
        _ => return pmu_level::clock_domain_13_khz(io, false, false),
    };
    Ok(Ok(gp104_crystal_khz(io)?.saturating_mul(mult)))
}

impl RegisterIo for Bus<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Bus::read32(self, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        Bus::write32(self, offset, value)
    }
}

impl pmu_fbq::Io for PmuIo<'_> {
    type Timeout = u32;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Bus(self.guard).read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        Bus(self.guard).write32(offset, value)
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
            nv_rs_core::le::idx::copy(&mut out[pos..pos + take], &scratch[skip..skip + take]);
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
        nv_rs_core::le::idx::copy(&mut self.cmd_buf[..header.len()], header);
        nv_rs_core::le::idx::copy(&mut self.cmd_buf[header.len()..used], request);
        nv_rs_core::le::idx::zero(&mut self.cmd_buf[used..elem]);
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
        Ok(step_poll_timeout(timeout, pmu_fbq::TIMEOUT))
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
        Bus(self.guard).read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        Bus(self.guard).write32(offset, value)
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
        Ok(step_poll_timeout(timeout, pmu_level::TIMEOUT))
    }
    fn yield_now(&mut self) -> Result<(), NvStatus> {
        // SAFETY: thread-safe busy-wait delay helper.
        unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
        Ok(())
    }
    fn lpwr_043006(&mut self, _enable: bool) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

impl pmu_unload::Io for PmuIo<'_> {
    /// `_nv044310rm(gpu, MemorySystem, 0)`: stock `_nv052000rm` (`0x9f49cc..0x9f49d1`)
    /// ignores its wait `NvStatus` and proceeds to `DETACH` (cf. `pmu_bringup.rs`).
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
    // SAFETY: called in sleepable first-open/worker context with no register lock held.
    if !unsafe { lease.has_gp104_recovery_or_waiting() } {
        return Ok(());
    }
    let pci = lease.pci_token();
    let (need_wpr_unload, sec2_root) = {
        // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
        let mut guard = unsafe { lease.lock_register_io() }?;
        guard.check_or_claim_gp104_recovery()?;
        // If ACR unload failed to halt SEC2 and retained its DMA context (`DmaRetained`), warm
        // reopen must fail closed until PCI removal/cold reset drains `retained_unload_dma`,
        // because SEC2 may still access those pages.
        if guard.devinit_progress().get() == DevinitProgress::DmaRetained {
            return Err(-5);
        }
        if guard.gp104_pmu_i2c_recovery().is_clean() {
            return Ok(());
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
            Ok(Ok(_)) => (true, rec.sec2_root),
            _ => return Err(-5),
        }
    };
    if need_wpr_unload {
        let on_demand_fw;
        let fw_ref = match preloaded_fw {
            Some(fw) => fw,
            None => {
                // SAFETY: called in sleepable first-open context with no register lock held and a valid `pci` token.
                on_demand_fw = unsafe { LoadedPack::request_gp104_runtime(pci) };
                &on_demand_fw
            }
        };
        let loaded = fw_ref.as_ref().map_err(|e| match e {
            crate::firmware_pack::Error::Request(code) => *code,
            crate::firmware_pack::Error::Format(_) => -22,
        })?;
        let pack = loaded.pack().map_err(|_| -22)?;
        if !run_and_record_acr_unload(lease, pci, sec2_root, &pack, None) {
            return Err(-5);
        }
    }
    lease.release_gp104_recovery_if_clean();
    Ok(())
}

/// Runs HS ACR unload for a stale WPR1 and updates (or retains on lock failure) the GPU's
/// `wpr_unresolved` recovery bit. Shared between `reconcile_recovery` and `start` (AGENTS.md §4).
fn run_and_record_acr_unload(
    lease: &GpuLease,
    pci: *mut c_void,
    sec2_root: u64,
    pack: &Pack<'_>,
    debug_fused_override: Option<bool>,
) -> bool {
    let unload_ok = matches!(
        run_acr_unload(lease, pci, sec2_root, pack, debug_fused_override),
        Ok((NvStatus::OK, 0, Some(r1))) if is_wpr_unlocked(r1)
    );
    // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
    if let Ok(guard) = unsafe { lease.lock_register_io() } {
        let mut rec = guard.gp104_pmu_i2c_recovery();
        rec.set_wpr_unresolved(!unload_ok);
        guard.set_gp104_pmu_i2c_recovery(rec);
    } else if !unload_ok {
        let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
        rec.set_wpr_unresolved(true);
        lease.retain_gp104_pmu_i2c_recovery(rec);
    }
    unload_ok
}

/// Enables PCI bus mastering under `guard` and, when `nv_rs_pci_bus_master(pci, true)` fails after
/// observing bus mastering disabled (excluding `-ENODEV`/`-EACCES`), restores MASTER off or
/// records `pci_master_restore` so a later reopen/teardown clears it. Returns `Ok(master_was_on)`.
pub(crate) fn enable_pci_bus_master_with_recovery(
    guard: &mut LockedGpuRegisters,
    pci: *mut c_void,
    skip_if_already_on: bool,
) -> Result<bool, i32> {
    const PCI_COMMAND: u32 = 0x8_8004;
    const PCI_BUS_MASTER: u32 = 0x4;
    const ENODEV: i32 = -19;
    const EACCES: i32 = -13;
    let pci_cmd = guard.read(PCI_COMMAND).unwrap_or(u32::MAX);
    if is_pri_fault(pci_cmd) {
        return Err(-5);
    }
    let mut rec = guard.gp104_pmu_i2c_recovery();
    let master_was_on = (pci_cmd & PCI_BUS_MASTER != 0) && !rec.pci_master_restore();
    if skip_if_already_on && (pci_cmd & PCI_BUS_MASTER != 0) {
        return Ok(master_was_on);
    }
    // Secure a retained GP104 recovery slot before enabling MASTER when MASTER was observed off,
    // so an enable + rollback failure can never strand MASTER enabled without durable recovery.
    let mut reserved_here = false;
    if !master_was_on && !guard.gp104_slot_owned() {
        let _ = guard.reserve_gp104_recovery_slot()?;
        reserved_here = true;
        rec = guard.gp104_pmu_i2c_recovery();
    }
    // SAFETY: `pci` is valid and `guard` serializes config/register modifications on this GPU.
    let enable_err = unsafe { nv_rs_pci_bus_master(pci, true) };
    if enable_err != 0 {
        if !master_was_on && enable_err != ENODEV && enable_err != EACCES {
            // SAFETY: `pci` is valid and `guard` serializes config/register modifications on this GPU.
            let restored = unsafe { nv_rs_pci_bus_master(pci, false) == 0 };
            rec.set_pci_master_restore(!restored);
            guard.set_gp104_pmu_i2c_recovery(rec);
        }
        if reserved_here {
            guard.release_gp104_recovery_if_clean();
        }
        return Err(enable_err);
    }
    if reserved_here {
        guard.release_gp104_recovery_if_clean();
    }
    Ok(master_was_on)
}

fn reconcile_non_wpr_under_guard(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let mut rec = guard.gp104_pmu_i2c_recovery();
    if rec.pci_master_restore() {
        let pci = guard.pci_token();
        // SAFETY: `pci` is valid and `guard` serializes config/register modifications on this GPU.
        if unsafe { nv_rs_pci_bus_master(pci, false) } != 0 {
            return Err(-5);
        }
        rec.set_pci_master_restore(false);
        guard.set_gp104_pmu_i2c_recovery(rec);
    }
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
    if hdr_len < 36 {
        return Err(-22);
    }
    let os_code_off = nv_rs_core::le::idx::u32(&meta, 0);
    let os_code_sz = nv_rs_core::le::idx::u32(&meta, 4);
    let os_data_off = nv_rs_core::le::idx::u32(&meta, 8);
    let os_data_sz = nv_rs_core::le::idx::u32(&meta, 12);
    let app_code_off = nv_rs_core::le::idx::u32(&meta, 20);
    let app_code_sz = nv_rs_core::le::idx::u32(&meta, 24);
    let inputs = gp104_devinit_inputs();
    let span_valid = |off: u32, sz: u32| -> bool {
        sz > 0
            && (off & 3) == 0
            && (sz & 3) == 0
            && (off as usize)
                .checked_add(sz as usize)
                .is_some_and(|end| end <= img_len)
    };
    if !span_valid(os_code_off, os_code_sz)
        || !span_valid(os_data_off, os_data_sz)
        || !span_valid(app_code_off, app_code_sz)
        || (os_code_sz >> 2) > inputs.max_imem_words
        || (app_code_sz >> 2) > inputs.max_imem_words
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

/// Validate the GP104 ACR unload signature patch metadata (`0x3b` patch offset,
/// `0x3d` prod / `0x39` dbg 16-byte signature) and return `(patch_loc, sig_bytes)`.
fn acr_unload_sig_patch<'a>(
    pack: &'a Pack<'a>,
    img_len: usize,
    debug_fused: Option<bool>,
) -> Result<(usize, &'a [u8]), i32> {
    let loc_rec = pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x3b).ok_or(-22)?;
    if loc_rec.stored.len() < 4 {
        return Err(-22);
    }
    let patch_loc = nv_rs_core::le::idx::u32(loc_rec.stored, 0) as usize;
    if !patch_loc.checked_add(16).is_some_and(|end| end <= img_len) {
        return Err(-22);
    }
    let prod = pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x3d);
    let dbg = pack.tagged(ACR_UNLOAD_SIG_BUNDLE, 0x39);
    let sig = match debug_fused {
        Some(true) => dbg,
        Some(false) => prod,
        None => {
            if prod.is_some_and(|r| r.stored.len() < 16) || dbg.is_some_and(|r| r.stored.len() < 16)
            {
                return Err(-22);
            }
            prod.or(dbg)
        }
    }
    .ok_or(-22)?;
    if sig.stored.len() < 16 {
        return Err(-22);
    }
    Ok((patch_loc, &sig.stored[..16]))
}

fn validate_acr_unload_loader(
    pack: &Pack<'_>,
    workspace: &mut Workspace,
    bl_scratch: &mut [u8],
) -> Result<(), i32> {
    let inputs = gp104_devinit_inputs();
    match acr_unload::validate_loader(pack, workspace, bl_scratch, inputs.max_imem_words) {
        Ok(Ok((_, _, bytes))) if bytes > 0 => Ok(()),
        Ok(Ok(_)) | Ok(Err(_)) | Err(_) => Err(-22),
    }
}

fn preflight_acr_unload(pack: &Pack<'_>, debug_fused: Option<bool>) -> Result<(), i32> {
    let bl_scratch_sz = acr_unload::loader_scratch_bytes(pack).map_err(|_| -2)?;
    let mut ws_buf = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(-12)?;
    // SAFETY: `HeapBuf::alloc` provides page-aligned zeroed storage of at least `size_of::<Workspace>()` bytes with exclusive access.
    let workspace = unsafe { &mut *(ws_buf.as_mut_slice().as_mut_ptr() as *mut Workspace) };
    let mut image = HeapBuf::alloc(UNLOAD_SCRATCH_MAX).ok_or(-12)?;
    let mut bl_scratch = HeapBuf::alloc(bl_scratch_sz).ok_or(-12)?;
    let meta = decode_acr_unload_image(pack, workspace, image.as_mut_slice())?;
    let _ = acr_unload_sig_patch(pack, meta.img_len, debug_fused)?;
    validate_acr_unload_loader(pack, workspace, bl_scratch.as_mut_slice())
}

fn pmu_is_halted_or_reset_io(io: &mut impl RegisterIo) -> bool {
    let halted = io
        .read32(nv_rs_core::gpu::acr_load::PMU_BASE + flcn::CPUCTL)
        .is_ok_and(|w| !is_pri_fault(w) && w & flcn::CPUCTL_HALTED != 0);
    let held_in_reset = io
        .read32(pmu_unload::ENGINE_RESET)
        .is_ok_and(|w| !is_pri_fault(w) && w & 1 != 0);
    halted || held_in_reset
}

fn confirm_pmu_stopped_io(
    io: &mut impl RegisterIo,
    unload_res: Result<pmu_unload::Outcome, NvStatus>,
) -> bool {
    let clean_unload = matches!(
        unload_res,
        Ok(out) if out.status == NvStatus::OK && (out.detached || out.reset)
    );
    if clean_unload && pmu_is_halted_or_reset_io(io) {
        return true;
    }
    pmu_reset_hold_release(io).is_ok() && pmu_is_halted_or_reset_io(io)
}

fn pmu_is_halted_or_reset(guard: &mut LockedGpuRegisters) -> bool {
    let mut bus = Bus(guard);
    pmu_is_halted_or_reset_io(&mut bus)
}

fn pmu_reset_hold_release(io: &mut impl RegisterIo) -> Result<(), NvStatus> {
    io.read32(pmu_unload::REG_1221FC)?;
    let allowed = io.read32(pmu_unload::ENGINE_RESET_STATUS)?;
    if is_pri_fault(allowed) || (allowed >> 4) & 1 == 0 {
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
    let reset_word = io.read32(pmu_unload::ENGINE_RESET)?;
    if is_pri_fault(reset_word) || reset_word & 1 != 0 {
        return Err(NvStatus(0xffff));
    }
    for _ in 0..10_000 {
        let dmactl = io.read32(pmu_ls_start::DMACTL)?;
        if !is_pri_fault(dmactl) && dmactl & 6 == 0 {
            return Ok(());
        }
        // SAFETY: thread-safe busy-wait delay helper.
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

fn has_prior_unresolved(lease: &GpuLease) -> bool {
    !lease.gp104_pmu_i2c_recovery().is_clean()
        // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
        || unsafe { lease.lock_register_io() }
            .map(|g| g.devinit_progress().get() == DevinitProgress::DmaRetained)
            .unwrap_or(true)
}

impl Session {
    fn inner_mut(&mut self) -> &mut SessionInner {
        // SAFETY: `Session::storage` is exclusively owned, aligned via `HeapBuf`, and initialized to a valid `SessionInner`.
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
        let prior_unresolved = has_prior_unresolved(lease);
        let Ok(loaded) = fw_pack else {
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x10) };
            return Err(if prior_unresolved {
                StartError::Unresolved(-2)
            } else {
                StartError::Clean(-2)
            });
        };
        let pack = loaded.pack().map_err(|_| {
            if prior_unresolved {
                StartError::Unresolved(-22)
            } else {
                StartError::Clean(-22)
            }
        })?;
        Self::start_with_pack(lease, &pack, probed_vram, vram_bytes)
    }

    #[inline(never)]
    fn start_with_pack(
        lease: &GpuLease,
        pack: &Pack<'_>,
        probed_vram: Option<u64>,
        vram_bytes: u64,
    ) -> Result<Self, StartError> {
        Self::start_with_pack_and_fuse_override(lease, pack, probed_vram, vram_bytes, None)
    }

    #[inline(never)]
    fn start_with_pack_and_fuse_override(
        lease: &GpuLease,
        pack: &Pack<'_>,
        probed_vram: Option<u64>,
        vram_bytes: u64,
        debug_fused_override: Option<bool>,
    ) -> Result<Self, StartError> {
        let pci = lease.pci_token();
        let prior_unresolved = has_prior_unresolved(lease);
        if !gp106_acr::records_present(pack) {
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x11) };
            return Err(if prior_unresolved {
                StartError::Unresolved(-2)
            } else {
                StartError::Clean(-2)
            });
        }
        if let Err(err) = preflight_acr_unload(pack, debug_fused_override) {
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x13) };
            return Err(if prior_unresolved {
                StartError::Unresolved(err)
            } else {
                StartError::Clean(err)
            });
        }
        let Some(layout) = CarveLayout::from_vram(probed_vram, vram_bytes) else {
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x12) };
            return Err(if prior_unresolved {
                StartError::Unresolved(-28)
            } else {
                StartError::Clean(-28)
            });
        };

        let mut storage = HeapBuf::alloc(mem::size_of::<SessionInner>()).ok_or(
            if prior_unresolved {
                StartError::Unresolved(-12)
            } else {
                StartError::Clean(-12)
            },
        )?;
        let cmd_buf = HeapBuf::alloc(pmu_fbq::COMMAND_ELEMENT as usize).ok_or(
            if prior_unresolved {
                StartError::Unresolved(-12)
            } else {
                StartError::Clean(-12)
            },
        )?;
        let inner_ptr = NonNull::new(storage.as_mut_slice().as_mut_ptr()).ok_or(
            if prior_unresolved {
                StartError::Unresolved(-12)
            } else {
                StartError::Clean(-12)
            },
        )?;
        let inner = inner_ptr.cast::<SessionInner>().as_ptr();
        // SAFETY: `storage` is an exclusively owned `HeapBuf` of `size_of::<SessionInner>()` bytes;
        // writing every field individually initializes `SessionInner` in place without stack-copy `memcpy`.
        unsafe {
            (&raw mut (*inner).layout).write(layout);
            (&raw mut (*inner).transport).write(pmu_fbq::Transport::default());
            (*inner).transport.set_pascal_command_heads();
            (&raw mut (*inner).pramin).write(pramin::Window::new());
            (&raw mut (*inner).cmd_buf).write(cmd_buf);
            (&raw mut (*inner).sec2_state).write(None);
            (&raw mut (*inner).pmu_started).write(false);
            (&raw mut (*inner).wpr_loaded).write(false);
        }
        let mut session = Self { storage };
        if let Err(start_err) =
            session.start_locked(lease, pack, prior_unresolved, debug_fused_override)
        {
            let had_session_state = {
                let inner = session.inner_mut();
                inner.sec2_state.is_some()
                    || inner.pmu_started
                    || inner.wpr_loaded
                    || inner.pramin.recovery_required()
            };
            if had_session_state {
                if let Err(stop_err) = session.stop(lease, Some(pack)) {
                    return Err(StartError::Unresolved(stop_err));
                }
            }
            lease.release_gp104_recovery_if_clean();
            return Err(start_err);
        }
        Ok(session)
    }

    #[inline(never)]
    fn start_locked(
        &mut self,
        lease: &GpuLease,
        pack: &Pack<'_>,
        prior_unresolved: bool,
        debug_fused_override: Option<bool>,
    ) -> Result<(), StartError> {
        let pci = lease.pci_token();
        let (sec2_root, stale_wpr) = {
            // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
            let mut guard = unsafe { lease.lock_register_io() }.map_err(|e| {
                if prior_unresolved || !lease.gp104_pmu_i2c_recovery().is_clean() {
                    StartError::Unresolved(e)
                } else {
                    StartError::Clean(e)
                }
            })?;
            guard
                .check_or_claim_gp104_recovery()
                .map_err(StartError::Unresolved)?;
            // Fail closed across warm reopen while `retained_unload_dma` keeps SEC2 unload pages
            // pinned until PCI removal/cold reset drains them.
            if guard.devinit_progress().get() == DevinitProgress::DmaRetained {
                return Err(StartError::Unresolved(-5));
            }
            reconcile_non_wpr_under_guard(&mut guard).map_err(StartError::Unresolved)?;
            let debug_fused = match debug_fused_override {
                Some(dbg) => dbg,
                None => read_debug_fused(&mut guard).map_err(|e| {
                    if !guard.gp104_pmu_i2c_recovery().is_clean() {
                        StartError::Unresolved(e)
                    } else {
                        StartError::Clean(e)
                    }
                })?,
            };
            if let Err(err) = preflight_acr_unload(pack, Some(debug_fused)) {
                // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
                unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x13) };
                return Err(if !guard.gp104_pmu_i2c_recovery().is_clean() {
                    StartError::Unresolved(err)
                } else {
                    StartError::Clean(err)
                });
            }
            let sec2_root = self.inner_mut().layout.sec2_pages[1];
            let mut rec = guard.gp104_pmu_i2c_recovery();
            let imported = guard.reserve_gp104_recovery_slot().map_err(|e| {
                if !rec.is_clean() || (e == -16 && guard.gp104_slot_busy_for_same_die()) {
                    StartError::Unresolved(e)
                } else {
                    StartError::Clean(e)
                }
            })?;
            if imported || !rec.is_clean() {
                reconcile_non_wpr_under_guard(&mut guard).map_err(StartError::Unresolved)?;
                rec = guard.gp104_pmu_i2c_recovery();
            }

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
            if stale && !rec.wpr_unresolved() {
                // WPR1 is locked without an inherited recovery record from this driver's
                // telemetry session; refuse rather than tearing down another session's WPR1.
                return Err(StartError::Clean(-16));
            }
            (sec2_root, stale)
        };
        if stale_wpr
            && !run_and_record_acr_unload(lease, pci, sec2_root, pack, debug_fused_override)
        {
            return Err(StartError::Unresolved(-5));
        }

        let late_err = |e: i32| {
            if !lease.gp104_pmu_i2c_recovery().is_clean() {
                StartError::Unresolved(e)
            } else {
                StartError::Clean(e)
            }
        };
        let mut ws_buf =
            HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or_else(|| late_err(-12))?;
        let ws_ptr = ws_buf.as_mut_slice().as_mut_ptr();
        if (ws_ptr as usize) % mem::align_of::<Workspace>() != 0 {
            return Err(late_err(-12));
        }
        // SAFETY: `ws_buf` is exclusively owned, zero-initialized, `size_of::<Workspace>()` bytes,
        // and verified aligned to `align_of::<Workspace>()` above (`Workspace` is POD zero-valid).
        let ws = unsafe { &mut *(ws_ptr as *mut Workspace) };
        // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
        let mut guard = unsafe { lease.lock_register_io() }.map_err(late_err)?;

        let inner = self.inner_mut();
        boot_acr(&mut guard, inner, pack, ws).map_err(StartError::Clean)?;
        boot_pmu(&mut guard, inner).map_err(StartError::Clean)
    }

    /// Reads INA3221 board power in milliwatts through the active LS PMU session.
    #[inline(never)]
    pub fn poll_power_mw(&mut self, lease: &GpuLease, cfg: VbiosIna3221) -> Option<u32> {
        // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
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
        // Refresh cached 0x1700 PRAMIN window from hardware after acquiring the register lock
        // in case another register owner moved the window between polls.
        refresh_pramin_window(&mut guard, &mut inner.pramin).ok()?;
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
                    // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
                // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
        // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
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
        // Refresh cached 0x1700 PRAMIN window from hardware after reacquiring the register lock
        // in case another register owner moved the window since the last poll (skip when a prior
        // PRAMIN restore is still pending so `stop` proceeds to its final recovery retry).
        if !self.inner_mut().pramin.recovery_required()
            && refresh_pramin_window(&mut guard, &mut self.inner_mut().pramin).is_err()
        {
            let inner = self.inner_mut();
            let mut rec = guard.gp104_pmu_i2c_recovery();
            let sec2 = inner.sec2_state.take();
            if sec2.is_some() {
                rec.set_sec2_state(sec2.as_ref());
                rec.sec2_root = inner.layout.sec2_pages[1];
            }
            rec.set_wpr_unresolved(rec.wpr_unresolved() || inner.wpr_loaded);
            rec.set_pmu_unresolved(rec.pmu_unresolved() || inner.pmu_started);
            if rec.pramin_restore().is_none() {
                rec.set_pramin_restore(inner.pramin.pending_restore());
            }
            guard.set_gp104_pmu_i2c_recovery(rec);
            return Err(-5);
        }
        let (wpr_loaded, pmu_unresolved, sec2_root) = {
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
                if st.submitted {
                    *wpr_loaded = true;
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
                    // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, 0x8000_0000 | st.0);
                    }
                } else if let Ok(out) = unload_res {
                    if !out.detached && was_ready {
                        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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

                let confirmed = {
                    let mut bus = Bus(&mut guard);
                    confirm_pmu_stopped_io(&mut bus, unload_res)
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
            (*wpr_loaded, pmu_unresolved, layout.sec2_pages[1])
        };
        drop(guard);

        if wpr_loaded {
            let mut wpr_released = false;
            if !pmu_unresolved {
                if let Some(pack) = fw_pack {
                    match run_acr_unload(lease, pci, sec2_root, pack, None) {
                        Ok((status, mb, r1_opt)) => {
                            let unlocked = r1_opt.is_some_and(is_wpr_unlocked);
                            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
                        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
                        Err(e) => unsafe {
                            nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x92);
                            nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, (-e) as u32);
                        },
                    }
                }
            }
            if wpr_released {
                self.inner_mut().wpr_loaded = false;
                // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
                if let Ok(guard) = unsafe { lease.lock_register_io() } {
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    rec.set_wpr_unresolved(false);
                    guard.set_gp104_pmu_i2c_recovery(rec);
                }
            } else {
                stop_err.get_or_insert(-5);
                // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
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
            // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
            if let Ok(mut guard) = unsafe { lease.lock_register_io() } {
                let target = self.inner_mut().pramin.pending_restore();
                let mut bus = Bus(&mut guard);
                if self.inner_mut().pramin.recover(&mut bus).is_err() {
                    stop_err.get_or_insert(-5);
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    if rec.pramin_restore().is_none() {
                        rec.set_pramin_restore(target);
                        guard.set_gp104_pmu_i2c_recovery(rec);
                    }
                } else {
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    if rec.pramin_restore() == target {
                        rec.set_pramin_restore(None);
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
        lease.release_gp104_recovery_if_clean();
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
    // SAFETY: `composed_buf` is exclusively owned `HeapBuf` of `size_of::<wpr_blob::Composed>()` bytes; every field is initialized before forming `&mut *ptr`.
    let composed = unsafe {
        let ptr = composed_buf.as_mut_slice().as_mut_ptr() as *mut wpr_blob::Composed;
        (&raw mut (*ptr).total_bytes).write(0);
        (&raw mut (*ptr).count).write(0);
        (&raw mut (*ptr).request.logical_bytes).write(0);
        (&raw mut (*ptr).request.allocation_bytes).write(0);
        (&raw mut (*ptr).request.alignment).write(0);
        (&raw mut (*ptr).request.attributes).write([0, 0]);
        for i in 0..wpr_blob::MAX_CLIENTS {
            core::ptr::write_volatile(&raw mut (*ptr).clients[i], None);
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
        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
                // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
    let mapping = gp106_sec2::Mapping::new(layout.sec2_pages, layout.sec2_hs, hs_len)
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
        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
    let mapping = gp106_sec2::Mapping::new(layout.sec2_pages, layout.sec2_hs, hs_len)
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
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
            unsafe {
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x30);
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0);
            }
            record_sec2_failure_state(&mut acr_io, inner, run_state);
            return Err(-5);
        }
        Err(err) => {
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
            unsafe {
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x31);
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, sec2_err_code(err));
            }
            record_sec2_failure_state(&mut acr_io, inner, run_state);
            return Err(-5);
        }
    }

    let Ok((mb_status, mb)) = gp106_acr_verify::check_mailbox(&mut acr_io) else {
        return Err(-5);
    };
    if mb_status != NvStatus::OK {
        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
    if let Err(stage) = verify_acr_wpr_regions(&mut acr_io, expect) {
        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
        unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, stage) };
        return Err(-5);
    }
    Ok(())
}

/// Verifies WPR1 bounds and write mask directly via `acr_wpr_region::read_region(io, 1)`.
///
/// Stock 580.178.04 `_nv016974rm` (`0xa3c72f`) loops `1..=acr->noOfRegions` (`0x394(%rbx)`).
/// For our single-WPR1 GP104 ACR boot (`noOfRegions == 1`), region 2 is unallocated and on
/// physical Tesla P4 (`GP104`) reads back `(start_raw=0, end_raw=0)` -> `end = 0x1_ffff` from
/// `acr_wpr_region::read_region(io, 2)` (causing `gp106_acr_verify::check_regions`'s hardcoded
/// `r2 == (0, 0, 0)` check to reject GP104 with stage `0x33`). Verifying region 1 directly
/// matches stock `_nv016974rm` for `noOfRegions == 1` and propagates every status, bound,
/// write-mask, and transport failure without overriding any verifier result.
fn verify_acr_wpr_regions<S: acr_wpr_region::Services>(
    io: &mut S,
    expect: gp106_acr_verify::WprExpectation,
) -> Result<(), u32> {
    let Some(expected_end) = expect.end() else {
        return Err(0x33);
    };
    let r1 = match acr_wpr_region::read_region(io, 1) {
        Ok(Ok(r)) => r,
        Ok(Err(_)) => return Err(0x33),
        Err(_) => return Err(0x34),
    };
    if r1.start != expect.primary || r1.end != expected_end || r1.fourth != expect.write_mask {
        return Err(0x33);
    }
    Ok(())
}

#[inline(never)]
fn record_sec2_failure_state(
    acr_io: &mut AcrIo<'_>,
    inner: &mut SessionInner,
    mut run_state: gp106_sec2_run::State,
) {
    if sec2_recovery_pending(&run_state) {
        let _ = run_state.finish(acr_io);
        if sec2_recovery_pending(&run_state) {
            inner.sec2_state = Some(run_state);
        }
    }
    if run_state.submitted
        && !matches!(
            acr_wpr_region::read_region(acr_io, 1),
            Ok(Ok(r1)) if is_wpr_unlocked(r1)
        )
    {
        inner.wpr_loaded = true;
    }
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
            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
            unsafe {
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x40);
                nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0);
            }
            return Err(-5);
        }
    };
    if load_outcome.status != NvStatus::OK || load_outcome.state != pmu_irq_service::STATE_STARTED
    {
        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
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
                            // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
                            unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0) };
                        }
                        break;
                    }
                }
                Err(st) => {
                    // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x43);
                        nv_rs_bringup_note(pci, NOTE_PMU_I2C_DETAIL, st.0);
                    }
                    return Err(-5);
                }
            }
        }
        // SAFETY: thread-safe busy-wait delay helper.
        unsafe { nv_rs_os_busy_us(POLL_STEP_US) };
    }
    if !init_ok {
        // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
        unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x42) };
        return Err(-110);
    }
    transport.interrupt_entry = Some(pmu_irq_service::Gate::running(
        pmu_irq_service::STATE_INIT_DONE,
    ));
    // SAFETY: `pci` is valid for this GPU lease; `nv_rs_bringup_note` copies immediate diagnostic words.
    unsafe { nv_rs_bringup_note(pci, NOTE_PMU_I2C_STAGE, 0x01) };
    Ok(())
}

impl Drop for Session {
    fn drop(&mut self) {
        // Drop inner HeapBuf (`cmd_buf`) before freeing `storage`.
        // SAFETY: `Session::storage` is exclusively owned, aligned via `HeapBuf`, and initialized to a valid `SessionInner`.
        unsafe {
            core::ptr::drop_in_place(self.storage.as_mut_slice().as_mut_ptr() as *mut SessionInner);
        }
    }
}

const fn classify_debug_fused_word(w: u32) -> Result<bool, i32> {
    if w == u32::MAX || (w >> 20) == 0xbad {
        Err(-5)
    } else {
        Ok(((w >> 20) & 1) != 0)
    }
}

fn read_debug_fused(guard: &mut LockedGpuRegisters) -> Result<bool, i32> {
    let word = guard.read(flcn::REG_10AC08)?;
    classify_debug_fused_word(word)
}

#[inline(never)]
fn run_acr_unload(
    lease: &GpuLease,
    pci: *mut c_void,
    sec2_root: u64,
    pack: &Pack<'_>,
    debug_fused_override: Option<bool>,
) -> Result<(NvStatus, u32, Option<acr_wpr_region::Region>), i32> {
    run_acr_unload_with_fuse(lease, pci, sec2_root, pack, |guard| {
        match debug_fused_override {
            Some(dbg) => Ok(dbg),
            None => read_debug_fused(guard),
        }
    })
}

fn run_acr_unload_with_fuse(
    lease: &GpuLease,
    pci: *mut c_void,
    sec2_root: u64,
    pack: &Pack<'_>,
    read_fuse: impl FnOnce(&mut LockedGpuRegisters) -> Result<bool, i32>,
) -> Result<(NvStatus, u32, Option<acr_wpr_region::Region>), i32> {
    // SAFETY: called in sleepable worker/runtime context with a valid `GpuLease` and no recursive lock.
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
    let debug_fused = read_fuse(&mut guard)?;

    let mut ws_buf = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(-12)?;
    // SAFETY: `HeapBuf::alloc` provides page-aligned zeroed storage of at least `size_of::<Workspace>()` bytes with exclusive access.
    let workspace = unsafe { &mut *(ws_buf.as_mut_slice().as_mut_ptr() as *mut Workspace) };
    let mut image = HeapBuf::alloc(UNLOAD_SCRATCH_MAX).ok_or(-12)?;
    let meta = decode_acr_unload_image(pack, workspace, image.as_mut_slice())?;

    let img = image.as_mut_slice();
    let (patch_loc, sig_bytes) = acr_unload_sig_patch(pack, meta.img_len, Some(debug_fused))?;
    nv_rs_core::le::idx::copy(&mut img[patch_loc..patch_loc + 16], sig_bytes);

    let bl_scratch_sz = acr_unload::loader_scratch_bytes(pack).map_err(|_| -22)?;
    let mut bl_scratch = HeapBuf::alloc(bl_scratch_sz).ok_or(-12)?;
    validate_acr_unload_loader(pack, workspace, bl_scratch.as_mut_slice())?;

    if !guard.has_retained_dma_capacity() {
        return Err(-16);
    }
    let dma_bytes = meta.img_len.next_multiple_of(4096) as u64;
    // SAFETY: `pci` is a live bus-master-capable PCI device token owned by `lease` for the duration of `guard`.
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
    // SAFETY: `backing` is a newly allocated coherent DMA buffer of at least `meta.img_len` bytes.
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
    nv_rs_core::le::idx::put_u32(&mut desc, 0x20, 4);
    nv_rs_core::le::idx::put_u64(&mut desc, 0x24, mapping.address);
    nv_rs_core::le::idx::put_u32(&mut desc, 0x2c, meta.os_code_off);
    nv_rs_core::le::idx::put_u32(&mut desc, 0x30, meta.os_code_sz);
    nv_rs_core::le::idx::put_u32(&mut desc, 0x34, meta.app_code_off);
    nv_rs_core::le::idx::put_u32(&mut desc, 0x38, meta.app_code_sz);
    nv_rs_core::le::idx::put_u64(&mut desc, 0x40, data_dma);
    nv_rs_core::le::idx::put_u32(&mut desc, 0x48, meta.os_data_sz);

    let mut pmu_state = acr_unload::PmuState {
        word_f60: acr_unload::NO_IMAGE,
        ..acr_unload::PmuState::default()
    };
    let exec_res = (|| {
        let master_was_on =
            enable_pci_bus_master_with_recovery(&mut guard, pci, true).map_err(|_| -5)?;
        let mut rec = guard.gp104_pmu_i2c_recovery();

        let mut io = DevinitIo { guard: &mut guard };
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
            // SAFETY: `pci` is valid and `guard` serializes config/register modifications on this GPU.
            let restored = unsafe { nv_rs_pci_bus_master(pci, false) == 0 };
            rec.set_pci_master_restore(!restored);
            guard.set_gp104_pmu_i2c_recovery(rec);
            restored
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
    let dma_can_release = !pmu_state.dma_addresses_published
        || halted_or_reset
        || (exec_res.is_ok()
            && !pmu_state.byte_42f
            && pmu_state.word_f60 == acr_unload::NO_IMAGE);
    let dma_closed = if dma_can_release {
        if dma.unmap(&backing, &mapping).is_ok() {
            let _ = dma.release(&backing);
        }
        if dma.close_in_place().is_ok() {
            true
        } else {
            let _ = guard.retain_devinit_dma(dma);
            false
        }
    } else {
        let _ = guard.retain_devinit_dma(dma);
        false
    };
    let pending_master_rec = {
        let rec = guard.gp104_pmu_i2c_recovery();
        rec.pci_master_restore().then_some(rec)
    };
    if let Some(master_rec) = pending_master_rec {
        lease.retain_gp104_pmu_i2c_recovery(master_rec);
    }
    drop(guard);
    if dma_closed {
        exec_res
    } else {
        Err(-5)
    }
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

    #[cfg(all(not(nv_rs_edu_guest), feature = "host"))]
    mod host_fault_tests {
        use super::*;
        use crate::gpu::{
            ProbeInfo, nv_rs_gpu_prepare_owned, nv_rs_gpu_release_driver,
            nv_rs_gpu_set_probe_identity,
        };
        use core::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
        extern crate std;
        use std::vec::Vec;

        unsafe extern "C" {
            fn fixture_pci_create() -> *mut c_void;
            fn fixture_pci_remove(pci: *mut c_void);
            fn fixture_pci_close(pci: *mut c_void) -> i32;
            fn fixture_set_dma_pending(pending: bool);
            fn fixture_module_pins() -> u32;
            fn fixture_gp104_enable(boot0: u32, devinit_word: u32, fuse_seed: u32, sec2_halted: bool);
            fn fixture_gp104_disable();
            fn fixture_gp104_set_fail_uuid(fail: bool);
            fn fixture_gp104_set_fail_devinit(fail: bool);
            fn fixture_gp104_set_devinit(word: u32);
            fn fixture_gp104_set_sec2_halted(halted: bool);
            fn fixture_gp104_set_pramin_window(win: u32, fail_write: bool, fail_at: u32);
            fn fixture_gp104_pramin_window() -> u32;
            fn fixture_gp104_set_wpr_words(i0: u32, i1: u32, i2: u32, i3: u32);
            fn fixture_gp104_reset_counters();
            fn fixture_gp104_carve_writes_count() -> u32;
            fn fixture_gp104_pramin_writes_count() -> u32;
            fn fixture_gp104_unmaps_count() -> u32;
            fn fixture_gp104_mmu_pdb_lo_value() -> u32;
            fn fixture_gp104_mmu_pdb_hi_value() -> u32;
            fn fixture_gp104_sec2_irq_value() -> u32;
            fn fixture_bus_master_set_failures(
                fail_enable_leave_on: bool,
                fail_disable_count: u32,
            );
            fn fixture_pci_bus_master(pci: *mut c_void) -> bool;
            fn fixture_dma_counts_reset();
            fn fixture_dma_unmap_count() -> u32;
            fn fixture_dma_release_count() -> u32;
            fn fixture_dma_close_count() -> u32;
            fn fixture_pci_cmd_set_override(value: u32);
        }

        static LOCK_HELD: AtomicBool = AtomicBool::new(false);
        static FAIL_NEXT_LOCK: AtomicBool = AtomicBool::new(false);
        static FAIL_SECOND_LOCK: AtomicBool = AtomicBool::new(false);
        static LOCK_CALLS: core::sync::atomic::AtomicU32 =
            core::sync::atomic::AtomicU32::new(0);

        unsafe extern "C" fn test_lock(_: *mut c_void) -> i32 {
            let call = LOCK_CALLS.fetch_add(1, AtomicOrdering::AcqRel) + 1;
            if FAIL_NEXT_LOCK.load(AtomicOrdering::Acquire) {
                return -16;
            }
            if FAIL_SECOND_LOCK.load(AtomicOrdering::Acquire) && call >= 2 {
                return -16;
            }
            if LOCK_HELD.swap(true, AtomicOrdering::AcqRel) {
                -16
            } else {
                0
            }
        }

        unsafe extern "C" fn test_unlock(_: *mut c_void) {
            LOCK_HELD.store(false, AtomicOrdering::Release);
        }

        unsafe extern "C" fn test_destroy(_: *mut c_void) {}
        unsafe extern "C" fn test_retry(_: *mut c_void) {
            std::process::abort();
        }

        fn make_test_gp104_pack_with_header_and_sig(
            loader_transfer_bytes: u32,
            hdr_bytes: &[u8],
            patch_loc: Option<&[u8]>,
            prod_sig: Option<&[u8]>,
            dbg_sig: Option<&[u8]>,
        ) -> Vec<u8> {
            let mut rows: Vec<(u32, u32, u32, Vec<u8>)> = Vec::new();
            let mut desc = 0x9000_0000u32;
            for tag in [0x23u32, 0x18, 0x3d, 0x39, 0x3b, 0x3a] {
                rows.push((desc, gp106_acr::BUNDLE, tag, std::vec![0u8; 32]));
                desc += 1;
            }
            rows.push((desc, ACR_UNLOAD_BUNDLE, 0x23, std::vec![0u8; 256]));
            desc += 1;
            rows.push((desc, ACR_UNLOAD_BUNDLE, 0x18, hdr_bytes.to_vec()));
            desc += 1;
            if let Some(bytes) = patch_loc {
                rows.push((desc, ACR_UNLOAD_SIG_BUNDLE, 0x3b, bytes.to_vec()));
                desc += 1;
            }
            if let Some(bytes) = prod_sig {
                rows.push((desc, ACR_UNLOAD_SIG_BUNDLE, 0x3d, bytes.to_vec()));
                desc += 1;
            }
            if let Some(bytes) = dbg_sig {
                rows.push((desc, ACR_UNLOAD_SIG_BUNDLE, 0x39, bytes.to_vec()));
            }
            let mut hdr = std::vec![0u8; 16];
            hdr[12..16].copy_from_slice(&loader_transfer_bytes.to_le_bytes());
            rows.push((acr_unload::LOADER_HEADER, 0, 0, hdr));
            rows.push((acr_unload::LOADER_CODE, 0, 0, std::vec![0u8; 256]));

            let table_end = 48 + 64 * rows.len();
            let mut out = b"NVRSFW01".to_vec();
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            out.extend_from_slice(&[0u8; 32]);
            let mut payload = Vec::new();
            for (d, b, t, data) in &rows {
                let off = (table_end + payload.len()) as u32;
                for w in [*d, *b, *t, data.len() as u32, data.len() as u32, 0u32, off, 0u32] {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out.extend_from_slice(&[0u8; 32]);
                payload.extend_from_slice(data);
            }
            out.extend_from_slice(&payload);
            out
        }

        fn make_valid_unload_hdr_36() -> Vec<u8> {
            let mut hdr = std::vec![0u8; 36];
            hdr[0..4].copy_from_slice(&0x0u32.to_le_bytes());
            hdr[4..8].copy_from_slice(&0x40u32.to_le_bytes());
            hdr[8..12].copy_from_slice(&0x80u32.to_le_bytes());
            hdr[12..16].copy_from_slice(&0x80u32.to_le_bytes());
            hdr[16..20].copy_from_slice(&1u32.to_le_bytes());
            hdr[20..24].copy_from_slice(&0x40u32.to_le_bytes());
            hdr[24..28].copy_from_slice(&0x40u32.to_le_bytes());
            hdr
        }

        fn make_test_gp104_pack_with_sig(
            loader_transfer_bytes: u32,
            patch_loc: Option<&[u8]>,
            prod_sig: Option<&[u8]>,
            dbg_sig: Option<&[u8]>,
        ) -> Vec<u8> {
            make_test_gp104_pack_with_header_and_sig(
                loader_transfer_bytes,
                &make_valid_unload_hdr_36(),
                patch_loc,
                prod_sig,
                dbg_sig,
            )
        }

        fn make_test_gp104_pack(loader_transfer_bytes: u32) -> Vec<u8> {
            make_test_gp104_pack_with_sig(
                loader_transfer_bytes,
                Some(&0u32.to_le_bytes()),
                Some(&[0xaa; 16]),
                Some(&[0x55; 16]),
            )
        }

        fn gp104_probe_info() -> ProbeInfo {
            ProbeInfo {
                vendor: 0x10de,
                device: 0x1bb3,
                subvendor: 0x10de,
                subdevice: 0x11d8,
                boot0: 0x1340_00a1,
                boot1: 0,
                boot42: 0x1340_0000,
            }
        }

        fn make_session_for_test(
            layout: CarveLayout,
            sec2_state: Option<gp106_sec2_run::State>,
            wpr_loaded: bool,
            pramin_pending: Option<u64>,
        ) -> Session {
            let mut storage = HeapBuf::alloc(mem::size_of::<SessionInner>()).unwrap();
            let cmd_buf = HeapBuf::alloc(pmu_fbq::COMMAND_ELEMENT as usize).unwrap();
            let mut pramin = pramin::Window::new();
            pramin.set_pending_restore(pramin_pending);
            let inner_ptr = NonNull::new(storage.as_mut_slice().as_mut_ptr()).unwrap();
            // SAFETY: `storage` is an exclusively owned `HeapBuf` of `size_of::<SessionInner>()` bytes; writing `SessionInner` initializes it in place.
            unsafe {
                inner_ptr.cast::<SessionInner>().write(SessionInner {
                    layout,
                    transport: pmu_fbq::Transport::for_pascal(),
                    pramin,
                    cmd_buf,
                    sec2_state,
                    pmu_started: false,
                    wpr_loaded,
                });
            }
            Session { storage }
        }

        #[test]
        fn preflight_rejects_zero_byte_unload_loader() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let zero_bytes = make_test_gp104_pack(0);
            let zero_pack = Pack::parse(&zero_bytes).unwrap();
            assert_eq!(preflight_acr_unload(&zero_pack, Some(false)), Err(-22));

            let nonzero_bytes = make_test_gp104_pack(0x100);
            let nonzero_pack = Pack::parse(&nonzero_bytes).unwrap();
            assert_eq!(preflight_acr_unload(&nonzero_pack, Some(false)), Ok(()));
            assert_eq!(preflight_acr_unload(&nonzero_pack, Some(true)), Ok(()));

            for bad in [
                make_test_gp104_pack_with_sig(0x100, None, Some(&[0xaa; 16]), Some(&[0x55; 16])),
                make_test_gp104_pack_with_sig(0x100, Some(&[0, 1]), Some(&[0xaa; 16]), None),
                make_test_gp104_pack_with_sig(
                    0x100,
                    Some(&241u32.to_le_bytes()),
                    Some(&[0xaa; 16]),
                    None,
                ),
                make_test_gp104_pack_with_sig(0x100, Some(&0u32.to_le_bytes()), None, None),
                make_test_gp104_pack_with_sig(
                    0x100,
                    Some(&0u32.to_le_bytes()),
                    Some(&[0xaa; 15]),
                    Some(&[0x55; 16]),
                ),
            ] {
                let p = Pack::parse(&bad).unwrap();
                assert_eq!(preflight_acr_unload(&p, Some(false)), Err(-22));
                assert_eq!(acr_unload_sig_patch(&p, 256, Some(false)), Err(-22));
            }

            // Malformed ACR unload headers (short < 36, all-zero, zero os/app/data spans, unaligned, overflow).
            let mut zero_os = make_valid_unload_hdr_36();
            zero_os[4..8].copy_from_slice(&0u32.to_le_bytes());
            let mut zero_app = make_valid_unload_hdr_36();
            zero_app[24..28].copy_from_slice(&0u32.to_le_bytes());
            let mut zero_data = make_valid_unload_hdr_36();
            zero_data[12..16].copy_from_slice(&0u32.to_le_bytes());
            let mut unaligned = make_valid_unload_hdr_36();
            unaligned[4..8].copy_from_slice(&0x41u32.to_le_bytes());
            let mut too_big = make_valid_unload_hdr_36();
            too_big[20..24].copy_from_slice(&0xf0u32.to_le_bytes());
            for bad_hdr in [
                std::vec![0u8; 28],
                std::vec![0u8; 36],
                zero_os,
                zero_app,
                zero_data,
                unaligned,
                too_big,
            ] {
                let bytes = make_test_gp104_pack_with_header_and_sig(
                    0x100,
                    &bad_hdr,
                    Some(&0u32.to_le_bytes()),
                    Some(&[0xaa; 16]),
                    Some(&[0x55; 16]),
                );
                let p = Pack::parse(&bytes).unwrap();
                assert_eq!(preflight_acr_unload(&p, Some(false)), Err(-22));
            }

            // Opposite fuse-mode signatures must be rejected in BOTH directions before WPR activation.
            let dbg_only_bytes = make_test_gp104_pack_with_sig(
                0x100,
                Some(&0u32.to_le_bytes()),
                None,
                Some(&[0x55; 16]),
            );
            let dbg_only_pack = Pack::parse(&dbg_only_bytes).unwrap();
            assert_eq!(preflight_acr_unload(&dbg_only_pack, Some(false)), Err(-22));
            assert_eq!(preflight_acr_unload(&dbg_only_pack, Some(true)), Ok(()));
            assert_eq!(
                acr_unload_sig_patch(&dbg_only_pack, 256, Some(false)),
                Err(-22)
            );

            let prod_only_bytes = make_test_gp104_pack_with_sig(
                0x100,
                Some(&0u32.to_le_bytes()),
                Some(&[0xaa; 16]),
                None,
            );
            let prod_only_pack = Pack::parse(&prod_only_bytes).unwrap();
            assert_eq!(preflight_acr_unload(&prod_only_pack, Some(true)), Err(-22));
            assert_eq!(preflight_acr_unload(&prod_only_pack, Some(false)), Ok(()));
            assert_eq!(
                acr_unload_sig_patch(&prod_only_pack, 256, Some(true)),
                Err(-22)
            );
        }

        #[test]
        fn start_rejects_opposite_fuse_signature_before_activating_wpr() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let dbg_only_bytes = make_test_gp104_pack_with_sig(
                0x100,
                Some(&0u32.to_le_bytes()),
                None,
                Some(&[0x55; 16]),
            );
            let dbg_only_pack = Pack::parse(&dbg_only_bytes).unwrap();
            let prod_only_bytes = make_test_gp104_pack_with_sig(
                0x100,
                Some(&0u32.to_le_bytes()),
                Some(&[0xaa; 16]),
                None,
            );
            let prod_only_pack = Pack::parse(&prod_only_bytes).unwrap();
            let info = gp104_probe_info();

            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x510, true);
                let mut storage = core::mem::MaybeUninit::uninit();
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu, 0, 1, 0, 0, 0), 0);
                let lease = GpuLease::acquire_pinned(gpu).unwrap();

                // Production fuse (`0x10ac08 == 0` in fixture) rejects dbg-only pack before carving/WPR.
                fixture_gp104_reset_counters();
                assert_eq!(
                    Session::start_with_pack(&lease, &dbg_only_pack, Some(8u64 << 30), 8u64 << 30)
                        .err(),
                    Some(StartError::Clean(-22))
                );
                assert_eq!(fixture_gp104_carve_writes_count(), 0);

                // Debug fuse mode rejects prod-only pack before carving/WPR.
                fixture_gp104_reset_counters();
                assert_eq!(
                    Session::start_with_pack_and_fuse_override(
                        &lease,
                        &prod_only_pack,
                        Some(8u64 << 30),
                        8u64 << 30,
                        Some(true),
                    )
                    .err(),
                    Some(StartError::Clean(-22))
                );
                assert_eq!(fixture_gp104_carve_writes_count(), 0);

                drop(lease);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn pmu_stop_confirmation_requires_verified_halt_or_reset() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            struct MockPmuStopIo {
                cpuctl: u32,
                reset: u32,
                reset_status: u32,
                allow_reset_hold: bool,
                reset_writes: u32,
            }
            impl RegisterIo for MockPmuStopIo {
                fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                    Ok(match offset {
                        x if x == nv_rs_core::gpu::acr_load::PMU_BASE + flcn::CPUCTL => self.cpuctl,
                        x if x == pmu_unload::ENGINE_RESET => self.reset,
                        x if x == pmu_unload::ENGINE_RESET_STATUS => self.reset_status,
                        x if x == pmu_ls_start::DMACTL => 0,
                        _ => 0,
                    })
                }
                fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                    if offset == pmu_unload::ENGINE_RESET {
                        self.reset_writes += 1;
                        self.reset = value;
                        if value == 0 && self.allow_reset_hold {
                            self.cpuctl |= flcn::CPUCTL_HALTED;
                        }
                    }
                    Ok(())
                }
            }

            // 1. reset_unlocked bit alone without HALTED/RESET and failing reset permission -> false.
            let mut running = MockPmuStopIo {
                cpuctl: 0,
                reset: 0,
                reset_status: 0, // ENGINE_RESET_STATUS bit 4 clear
                allow_reset_hold: false,
                reset_writes: 0,
            };
            assert!(!confirm_pmu_stopped_io(
                &mut running,
                Ok(pmu_unload::Outcome {
                    status: NvStatus::OK,
                    kernel_state: 0,
                    detached: true,
                    reset: false,
                }),
            ));

            // 2. Detached=false, reset=false (!was_ready) with reset_unlocked=true (bit 4 set) but still running
            //    without halting unless reset executes & halts -> blocked if reset fails, passes only once halted.
            let mut unlocked_but_not_halted = MockPmuStopIo {
                cpuctl: 0,
                reset: 0,
                reset_status: 1 << 4,
                allow_reset_hold: false,
                reset_writes: 0,
            };
            assert!(!confirm_pmu_stopped_io(
                &mut unlocked_but_not_halted,
                Ok(pmu_unload::Outcome {
                    status: NvStatus::OK,
                    kernel_state: 0,
                    detached: false,
                    reset: false,
                }),
            ));
            assert_eq!(unlocked_but_not_halted.reset_writes, 2);

            let mut resets_cleanly = MockPmuStopIo {
                cpuctl: 0,
                reset: 0,
                reset_status: 1 << 4,
                allow_reset_hold: true,
                reset_writes: 0,
            };
            assert!(confirm_pmu_stopped_io(
                &mut resets_cleanly,
                Ok(pmu_unload::Outcome {
                    status: NvStatus::OK,
                    kernel_state: 0,
                    detached: false,
                    reset: false,
                }),
            ));
            assert_eq!(resets_cleanly.reset_writes, 2);

            // 3. PRI-fault word `0xbadf_5010` with bit 4 set must be rejected without writing ENGINE_RESET.
            let mut pri_fault_status = MockPmuStopIo {
                cpuctl: 0,
                reset: 0,
                reset_status: 0xbadf_5010,
                allow_reset_hold: true,
                reset_writes: 0,
            };
            assert_eq!(
                pmu_reset_hold_release(&mut pri_fault_status),
                Err(pmu_unload::NOT_SUPPORTED)
            );
            assert_eq!(pri_fault_status.reset_writes, 0);
            assert!(!confirm_pmu_stopped_io(
                &mut pri_fault_status,
                Ok(pmu_unload::Outcome {
                    status: NvStatus::OK,
                    kernel_state: 0,
                    detached: false,
                    reset: false,
                }),
            ));
            assert_eq!(pri_fault_status.reset_writes, 0);
        }

        #[test]
        fn wpr1_indexed_register_rejects_all_ones_fault_word() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let pack_bytes = make_test_gp104_pack(0x100);
            let pack = Pack::parse(&pack_bytes).unwrap();
            let mut storage = core::mem::MaybeUninit::uninit();
            let info = gp104_probe_info();
            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x100, true);
                fixture_gp104_set_wpr_words(u32::MAX, u32::MAX, u32::MAX, u32::MAX);
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(
                    nv_rs_gpu_set_probe_identity(gpu, 0, 1, 0, 0, 0),
                    0
                );
                let lease = GpuLease::acquire_pinned(gpu).unwrap();
                let mut guard = lease.lock_register_io().unwrap();
                let mut acr_io = AcrIo {
                    guard: &mut guard,
                    sec2_root: 0x1_ffe0_0000,
                };
                assert!(acr_wpr_region::read_region(&mut acr_io, 1).is_err());
                fixture_gp104_set_wpr_words(0xbadf_5040, 0xbadf_5040, 0xbadf_5040, 0xbadf_5040);
                assert!(acr_wpr_region::read_region(&mut acr_io, 1).is_err());
                drop(acr_io);
                drop(guard);
                assert!(matches!(
                    Session::start_with_pack(&lease, &pack, Some(8u64 << 30), 8u64 << 30),
                    Err(StartError::Clean(-5))
                ));
                drop(lease);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn start_returns_unresolved_on_lock_failure_when_recovery_pending() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let pack_bytes = make_test_gp104_pack(0x100);
            let pack = Pack::parse(&pack_bytes).unwrap();
            let mut storage = core::mem::MaybeUninit::uninit();
            let info = gp104_probe_info();
            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x200, true);
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                let lease = GpuLease::acquire_pinned(gpu).unwrap();

                let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
                rec.set_pramin_restore(Some(0x0010_0000));
                lease.retain_gp104_pmu_i2c_recovery(rec);

                LOCK_CALLS.store(0, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(true, AtomicOrdering::Release);
                assert_eq!(
                    Session::start_with_pack(&lease, &pack, Some(8u64 << 30), 8u64 << 30).err(),
                    Some(StartError::Unresolved(-16))
                );
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);

                // Clean up retained PRAMIN target before release.
                {
                    let guard = lease.lock_register_io().unwrap();
                    guard.set_gp104_pmu_i2c_recovery(crate::gpu::Gp104PmuI2cRecovery::default());
                }
                lease.release_gp104_recovery_if_clean();
                drop(lease);
                assert_eq!(fixture_module_pins(), 0);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn stop_final_pramin_retry_clears_retained_pramin_target_only() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let mut storage = core::mem::MaybeUninit::uninit();
            let info = gp104_probe_info();
            let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();
            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x300, true);
                // First PRAMIN restore write in stop fails; second (final retry) succeeds.
                fixture_gp104_set_pramin_window(0x0000_0070, true, 1);
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                let lease = GpuLease::acquire_pinned(gpu).unwrap();
                {
                    let mut guard = lease.lock_register_io().unwrap();
                    let _ = guard.reserve_gp104_recovery_slot().unwrap();
                    let mut rec = guard.gp104_pmu_i2c_recovery();
                    rec.set_wpr_unresolved(true);
                    guard.set_gp104_pmu_i2c_recovery(rec);
                }

                let session = make_session_for_test(layout, None, false, Some(0x0010_0000));
                // First write fails (-5), then final retry recovers PRAMIN and clears pramin_restore
                // while preserving unrelated wpr_unresolved and returning Err(-5).
                assert_eq!(session.stop(&lease, None), Err(-5));
                assert_eq!(fixture_gp104_pramin_window(), 0x10);
                let rec = lease.gp104_pmu_i2c_recovery();
                assert_eq!(rec.pramin_restore(), None);
                assert!(rec.wpr_unresolved());

                {
                    let guard = lease.lock_register_io().unwrap();
                    guard.set_gp104_pmu_i2c_recovery(crate::gpu::Gp104PmuI2cRecovery::default());
                }
                lease.release_gp104_recovery_if_clean();
                drop(lease);
                assert_eq!(fixture_module_pins(), 0);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn stop_final_pramin_retry_releases_clean_slot_even_with_stop_err() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let mut storage = core::mem::MaybeUninit::uninit();
            let info = gp104_probe_info();
            let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();
            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x350, true);
                fixture_gp104_set_pramin_window(0x0000_0070, true, 1);
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                let lease = GpuLease::acquire_pinned(gpu).unwrap();
                assert_eq!(fixture_module_pins(), 1);
                {
                    let mut guard = lease.lock_register_io().unwrap();
                    let _ = guard.reserve_gp104_recovery_slot().unwrap();
                }
                assert_eq!(fixture_module_pins(), 2);

                let session = make_session_for_test(layout, None, false, Some(0x0010_0000));
                assert_eq!(session.stop(&lease, None), Err(-5));
                assert_eq!(fixture_gp104_pramin_window(), 0x10);
                assert!(lease.gp104_pmu_i2c_recovery().is_clean());
                assert_eq!(fixture_module_pins(), 1);
                drop(lease);
                assert_eq!(fixture_module_pins(), 0);

                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn stop_submitted_sec2_finish_retains_wpr_cleanup_obligation() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let mut storage = core::mem::MaybeUninit::uninit();
            let info = gp104_probe_info();
            let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();
            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x350, true);
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                let lease = GpuLease::acquire_pinned(gpu).unwrap();
                {
                    let mut guard = lease.lock_register_io().unwrap();
                    let _ = guard.reserve_gp104_recovery_slot().unwrap();
                }
                assert_eq!(fixture_module_pins(), 2);

                let mut sec2_state = gp106_sec2_run::State::new();
                sec2_state.submitted = true;
                sec2_state.resources.running = true;
                let session = make_session_for_test(layout, Some(sec2_state), false, None);
                assert_eq!(session.stop(&lease, None), Err(-5));
                assert!(lease.gp104_pmu_i2c_recovery().wpr_unresolved());
                assert!(!lease.gp104_pmu_i2c_recovery().has_sec2_state());
                assert_eq!(fixture_module_pins(), 2);

                let guard = lease.lock_register_io().unwrap();
                let mut clean = guard.gp104_pmu_i2c_recovery();
                clean.set_wpr_unresolved(false);
                guard.set_gp104_pmu_i2c_recovery(clean);
                drop(guard);
                lease.release_gp104_recovery_if_clean();
                drop(lease);

                nv_rs_gpu_release_driver(gpu);
                assert_eq!(fixture_module_pins(), 0);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn gp104_halt_timeout_stop_close_rebind_blocks_carve_reuse() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let pack_bytes = make_test_gp104_pack(0x100);
            let pack = Pack::parse(&pack_bytes).unwrap();
            let info = gp104_probe_info();
            let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();

            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x400, false);

                // 1) Active session hits SEC2 halt timeout in Session::stop, then GPU is removed
                //    (close_resources hands off unresolved SEC2 + WPR state, keeping module pinned).
                let mut storage_a = core::mem::MaybeUninit::uninit();
                let pci_a = fixture_pci_create();
                let gpu_a = storage_a.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_a,
                        &info,
                        gpu_a,
                        pci_a,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_a, 0, 1, 0, 0, 0), 0);
                let lease_a = GpuLease::acquire_pinned(gpu_a).unwrap();
                {
                    let mut guard = lease_a.lock_register_io().unwrap();
                    assert!(!guard.reserve_gp104_recovery_slot().unwrap());
                }
                assert_eq!(fixture_module_pins(), 2);

                let mut timed_out_sec2 = gp106_sec2_run::State::new();
                timed_out_sec2.submitted = true;
                timed_out_sec2.resources.running = true;
                timed_out_sec2.resources.mapped = true;
                timed_out_sec2.resources.pinned = true;
                timed_out_sec2.resources.space = true;
                timed_out_sec2.resources.instance = true;
                timed_out_sec2.saved_irq = Some(0x200);

                let session = make_session_for_test(layout, Some(timed_out_sec2), true, None);
                assert_eq!(session.stop(&lease_a, Some(&pack)), Err(-5));
                assert!(lease_a.gp104_pmu_i2c_recovery().has_sec2_state());
                drop(lease_a);
                nv_rs_gpu_release_driver(gpu_a);
                fixture_pci_remove(pci_a);
                assert_eq!(fixture_pci_close(pci_a), 0);
                assert_eq!(fixture_module_pins(), 1);

                // 2) An unrelated GP104 die (different fuse seed) with an unreadable UUID fails
                //    closed before legacy setup instead of falsely matching non-match.
                fixture_gp104_enable(info.boot0, 0x2, 0x999, false);
                fixture_gp104_set_fail_uuid(true);
                let mut storage_other = core::mem::MaybeUninit::uninit();
                let pci_other = fixture_pci_create();
                let gpu_other = storage_other.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_other,
                        &info,
                        gpu_other,
                        pci_other,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_other, 0, 2, 0, 0, 0), 0);
                let lease_other = GpuLease::acquire_pinned(gpu_other).unwrap();
                assert_eq!(reconcile_recovery(&lease_other, None), Err(-5));
                // Once UUID is readable, the different die is a confirmed non-match and proceeds.
                fixture_gp104_set_fail_uuid(false);
                assert_eq!(reconcile_recovery(&lease_other, None), Ok(()));
                drop(lease_other);
                nv_rs_gpu_release_driver(gpu_other);
                fixture_pci_remove(pci_other);
                assert_eq!(fixture_pci_close(pci_other), 0);
                assert_eq!(fixture_module_pins(), 1);

                // 3) Warm rebind of the original die claims retained recovery, blocks carve reuse
                //    while SEC2 remains unhalted, and retires cleanly once SEC2 halts.
                fixture_gp104_enable(info.boot0, 0x2, 0x400, false);
                let mut storage_b = core::mem::MaybeUninit::uninit();
                let pci_b = fixture_pci_create();
                let gpu_b = storage_b.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_b,
                        &info,
                        gpu_b,
                        pci_b,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_b, 0, 1, 0, 0, 0), 0);
                let lease_b = GpuLease::acquire_pinned(gpu_b).unwrap();
                assert!(lease_b.gp104_pmu_i2c_recovery().has_sec2_state());

                fixture_gp104_reset_counters();
                assert_eq!(reconcile_recovery(&lease_b, None), Err(-16));
                assert_eq!(
                    Session::start_with_pack(&lease_b, &pack, Some(8u64 << 30), 8u64 << 30).err(),
                    Some(StartError::Unresolved(-16))
                );
                assert_eq!(fixture_gp104_carve_writes_count(), 0);

                // Once SEC2 halts and WPR1 reads unlocked, reconciliation retires SEC2, restores
                // the saved IRQ mask, unmaps the SEC2 image, and clears the module pin.
                fixture_gp104_set_sec2_halted(true);
                assert_eq!(reconcile_recovery(&lease_b, None), Ok(()));
                assert_eq!(fixture_gp104_unmaps_count(), 1);
                assert_eq!(
                    fixture_gp104_mmu_pdb_lo_value(),
                    ((layout.sec2_pages[1] >> 12) as u32) | 0x4
                );
                assert_eq!(
                    fixture_gp104_mmu_pdb_hi_value(),
                    (layout.sec2_pages[1] >> 44) as u32
                );
                assert_eq!(fixture_gp104_sec2_irq_value(), 0x200);
                assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());

                // 4) Second halt timeout + removal where probe Devinit read fails, followed by a
                //    verified cold reset (0x2240c == 0) observed at first open: retires waiting
                //    recovery without replaying stale state and releases the module pin.
                let mut guard_b = lease_b.lock_register_io().unwrap();
                assert!(!guard_b.reserve_gp104_recovery_slot().unwrap());
                drop(guard_b);
                fixture_gp104_set_sec2_halted(false);
                let session2 = make_session_for_test(layout, Some(timed_out_sec2), true, Some(0x10_0000));
                assert_eq!(session2.stop(&lease_b, Some(&pack)), Err(-5));
                drop(lease_b);
                nv_rs_gpu_release_driver(gpu_b);
                fixture_pci_remove(pci_b);
                assert_eq!(fixture_pci_close(pci_b), 0);
                assert_eq!(fixture_module_pins(), 1);

                fixture_gp104_enable(info.boot0, 0x0, 0x400, false);
                fixture_gp104_set_fail_devinit(true);
                let mut storage_c = core::mem::MaybeUninit::uninit();
                let pci_c = fixture_pci_create();
                let gpu_c = storage_c.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_c,
                        &info,
                        gpu_c,
                        pci_c,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_c, 0, 1, 0, 0, 0), 0);
                let lease_c = GpuLease::acquire_pinned(gpu_c).unwrap();
                // Unreadable Devinit fails closed instead of replaying or assuming reset.
                assert_eq!(reconcile_recovery(&lease_c, None), Err(-5));
                // Once Devinit reads 0 (cold reset), waiting recovery is retired cleanly.
                fixture_gp104_set_fail_devinit(false);
                fixture_gp104_set_devinit(0x0);
                assert_eq!(reconcile_recovery(&lease_c, None), Ok(()));
                assert_eq!(fixture_gp104_pramin_window(), 0);

                drop(lease_c);
                assert_eq!(fixture_module_pins(), 0);
                nv_rs_gpu_release_driver(gpu_c);
                fixture_pci_remove(pci_c);
                assert_eq!(fixture_pci_close(pci_c), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn gp104_cold_reset_retires_after_probe_and_open_uuid_read_failures() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let info = gp104_probe_info();

            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);

                for (seed, fail_open_once) in [(0x450u32, false), (0x460u32, true)] {
                    fixture_gp104_enable(info.boot0, 0x2, seed, true);
                    let mut storage_a = core::mem::MaybeUninit::uninit();
                    let pci_a = fixture_pci_create();
                    let gpu_a = storage_a.as_mut_ptr();
                    assert_eq!(
                        nv_rs_gpu_prepare_owned(
                            pci_a,
                            &info,
                            gpu_a,
                            pci_a,
                            Some(test_destroy),
                            Some(test_retry),
                            Some(test_lock),
                            Some(test_unlock),
                        ),
                        0
                    );
                    assert_eq!(nv_rs_gpu_set_probe_identity(gpu_a, 0, 1, 0, 0, 0), 0);
                    let lease_a = GpuLease::acquire_pinned(gpu_a).unwrap();
                    {
                        let mut guard = lease_a.lock_register_io().unwrap();
                        assert!(!guard.reserve_gp104_recovery_slot().unwrap());
                        let mut rec = guard.gp104_pmu_i2c_recovery();
                        rec.set_pramin_restore(Some(0x0010_0000));
                        guard.set_gp104_pmu_i2c_recovery(rec);
                    }
                    drop(lease_a);
                    nv_rs_gpu_release_driver(gpu_a);
                    fixture_pci_remove(pci_a);
                    assert_eq!(fixture_pci_close(pci_a), 0);
                    assert_eq!(fixture_module_pins(), 1);

                    // Cold-reset probe with unreadable UUID must keep reset retirement retryable.
                    fixture_gp104_enable(info.boot0, 0x0, seed, true);
                    fixture_gp104_set_fail_uuid(true);
                    let mut storage_b = core::mem::MaybeUninit::uninit();
                    let pci_b = fixture_pci_create();
                    let gpu_b = storage_b.as_mut_ptr();
                    assert_eq!(
                        nv_rs_gpu_prepare_owned(
                            pci_b,
                            &info,
                            gpu_b,
                            pci_b,
                            Some(test_destroy),
                            Some(test_retry),
                            Some(test_lock),
                            Some(test_unlock),
                        ),
                        0
                    );
                    assert_eq!(nv_rs_gpu_set_probe_identity(gpu_b, 0, 1, 0, 0, 0), 0);
                    let lease_b = GpuLease::acquire_pinned(gpu_b).unwrap();
                    if fail_open_once {
                        assert_eq!(reconcile_recovery(&lease_b, None), Err(-5));
                    }
                    fixture_gp104_set_fail_uuid(false);
                    assert_eq!(reconcile_recovery(&lease_b, None), Ok(()));
                    assert_eq!(fixture_gp104_pramin_window(), 0);
                    assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());

                    drop(lease_b);
                    assert_eq!(fixture_module_pins(), 0);
                    nv_rs_gpu_release_driver(gpu_b);
                    fixture_pci_remove(pci_b);
                    assert_eq!(fixture_pci_close(pci_b), 0);
                    fixture_gp104_disable();
                }
            }
        }

        #[test]
        fn gp104_successor_blocked_until_removed_owner_releases_dirty_slot() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let pack_bytes = make_test_gp104_pack(0x100);
            let pack = Pack::parse(&pack_bytes).unwrap();
            let info = gp104_probe_info();
            let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();

            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_gp104_enable(info.boot0, 0x2, 0x470, false);

                // Owner A leaves dirty recovery and is PCI-removed while an open lease/fd still
                // defers `nv_rs_gpu_release_driver` (slot remains `reserved` under Owner A).
                let mut storage_a = core::mem::MaybeUninit::uninit();
                let pci_a = fixture_pci_create();
                let gpu_a = storage_a.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_a,
                        &info,
                        gpu_a,
                        pci_a,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_a, 0, 1, 0, 0, 0), 0);
                let lease_a = GpuLease::acquire_pinned(gpu_a).unwrap();
                {
                    let mut guard = lease_a.lock_register_io().unwrap();
                    assert!(!guard.reserve_gp104_recovery_slot().unwrap());
                }
                assert_eq!(fixture_module_pins(), 2);
                let mut timed_out_sec2 = gp106_sec2_run::State::new();
                timed_out_sec2.submitted = true;
                timed_out_sec2.resources.running = true;
                timed_out_sec2.resources.mapped = true;
                timed_out_sec2.resources.pinned = true;
                timed_out_sec2.resources.space = true;
                timed_out_sec2.resources.instance = true;
                timed_out_sec2.saved_irq = Some(0x200);
                let session = make_session_for_test(layout, Some(timed_out_sec2), true, None);
                assert_eq!(session.stop(&lease_a, Some(&pack)), Err(-5));
                drop(lease_a);
                fixture_pci_remove(pci_a);
                assert_eq!(fixture_module_pins(), 1);

                // Successor Owner B on the same die (even across a cold reset) must be gated
                // before legacy programming and never fall back cleanly while Owner A owns it.
                fixture_gp104_enable(info.boot0, 0x0, 0x470, false);
                let mut storage_b = core::mem::MaybeUninit::uninit();
                let pci_b = fixture_pci_create();
                let gpu_b = storage_b.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_b,
                        &info,
                        gpu_b,
                        pci_b,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_b, 0, 1, 0, 0, 0), 0);
                let lease_b = GpuLease::acquire_pinned(gpu_b).unwrap();
                assert_eq!(reconcile_recovery(&lease_b, None), Err(-16));
                assert_eq!(
                    Session::start_with_pack(&lease_b, &pack, Some(8u64 << 30), 8u64 << 30).err(),
                    Some(StartError::Unresolved(-16))
                );

                // Once Owner A's final close runs and hands off the waiting slot, Owner B
                // observes the cold reset (`gp104_reset_checked` stayed false) and retires it.
                nv_rs_gpu_release_driver(gpu_a);
                assert_eq!(fixture_pci_close(pci_a), 0);
                assert_eq!(reconcile_recovery(&lease_b, None), Ok(()));
                assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());

                // Invalid fuse reads (`u32::MAX`, `0xbadxxxxx`) must fail closed rather than defaulting
                // to prod (`0`) or dbg (`1`) when WPR1 is locked in an unload path.
                assert_eq!(classify_debug_fused_word(0), Ok(false));
                assert_eq!(classify_debug_fused_word(0x0010_0000), Ok(true));
                assert_eq!(classify_debug_fused_word(u32::MAX), Err(-5));
                assert_eq!(classify_debug_fused_word(0xbad0_0000), Err(-5));
                assert_eq!(classify_debug_fused_word(0xbadf_0001), Err(-5));
                fixture_gp104_reset_counters();
                fixture_gp104_set_wpr_words(0x11, 0, 0x100, 0x200);
                assert_eq!(
                    run_acr_unload_with_fuse(&lease_b, pci_b, 0, &pack, |_| {
                        classify_debug_fused_word(u32::MAX)
                    }),
                    Err(-5)
                );
                assert_eq!(
                    run_acr_unload_with_fuse(&lease_b, pci_b, 0, &pack, |_| {
                        classify_debug_fused_word(0xbad0_0000)
                    }),
                    Err(-5)
                );
                assert_eq!(fixture_gp104_carve_writes_count(), 0);

                // Interrupted bus-master enable (`enable` leaves MASTER=1 and fails) restores
                // MASTER immediately when disable succeeds, or retains pending restore until warm
                // retry reconciles it.
                fixture_bus_master_set_failures(true, 0);
                assert!(!fixture_pci_bus_master(pci_b));
                assert_eq!(
                    run_acr_unload_with_fuse(&lease_b, pci_b, 0, &pack, |_| Ok(false)),
                    Err(-5)
                );
                assert!(!fixture_pci_bus_master(pci_b));
                assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());

                fixture_bus_master_set_failures(true, 1);
                assert_eq!(
                    run_acr_unload_with_fuse(&lease_b, pci_b, 0, &pack, |_| Ok(false)),
                    Err(-5)
                );
                assert!(fixture_pci_bus_master(pci_b));
                let rec = lease_b.gp104_pmu_i2c_recovery();
                assert!(rec.pci_master_restore());
                assert!(!rec.is_clean());
                fixture_gp104_set_wpr_words(0, 0, 0, 0);
                // If MASTER disable fails during warm reopen, preserve the pending flag and fail closed.
                fixture_bus_master_set_failures(false, 1);
                assert_eq!(reconcile_recovery(&lease_b, None), Err(-5));
                assert!(fixture_pci_bus_master(pci_b));
                assert!(lease_b.gp104_pmu_i2c_recovery().pci_master_restore());
                // Once MASTER disable succeeds, reconciliation discharges the flag before startup enables MASTER.
                assert_eq!(reconcile_recovery(&lease_b, None), Ok(()));
                assert!(!fixture_pci_bus_master(pci_b));
                assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());
                assert_eq!(nv_rs_pci_bus_master(pci_b, true), 0);
                assert!(fixture_pci_bus_master(pci_b));
                assert_eq!(nv_rs_pci_bus_master(pci_b, false), 0);

                fixture_gp104_set_wpr_words(0, 0, 0, 0);

                // Unowned locked WPR1 (no inherited `wpr_unresolved` record) must be refused
                // cleanly with `-EBUSY` (`StartError::Clean(-16)`) without running ACR unload.
                fixture_gp104_reset_counters();
                fixture_gp104_set_wpr_words(0x11, 0, 0x100, 0x200);
                assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());
                assert!(matches!(
                    Session::start_with_pack(&lease_b, &pack, Some(8u64 << 30), 8u64 << 30),
                    Err(StartError::Clean(-16))
                ));
                assert_eq!(fixture_gp104_carve_writes_count(), 0);
                assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());

                // Recovery unload must also reject a 0-byte loader before allocating DMA or
                // touching PCI bus mastering.
                let zero_loader_pack_bytes = make_test_gp104_pack(0);
                let zero_loader_pack = Pack::parse(&zero_loader_pack_bytes).unwrap();
                fixture_dma_counts_reset();
                assert_eq!(
                    run_acr_unload_with_fuse(&lease_b, pci_b, 0, &zero_loader_pack, |_| Ok(false)),
                    Err(-22)
                );
                assert_eq!(fixture_dma_unmap_count(), 0);
                assert_eq!(fixture_dma_release_count(), 0);
                assert_eq!(fixture_dma_close_count(), 0);
                assert!(!fixture_pci_bus_master(pci_b));
                fixture_gp104_set_wpr_words(0, 0, 0, 0);

                drop(lease_b);
                assert_eq!(fixture_module_pins(), 0);
                nv_rs_gpu_release_driver(gpu_b);
                fixture_pci_remove(pci_b);
                assert_eq!(fixture_pci_close(pci_b), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn gp104_pwrclk_decodes_xtal_bypass_multipliers_and_delegates_sppll0() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            struct FakeClkIo {
                mux: u32,
                boot0: u32,
                div: u32,
                cfg: u32,
                coeff: u32,
            }
            impl RegisterIo for FakeClkIo {
                fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                    Ok(match offset {
                        pmu_level::CLOCK_MUX => self.mux,
                        NV_PEXTDEV_BOOT_0 => self.boot0,
                        pmu_level::CLOCK_DIVIDER => self.div,
                        pmu_level::CLOCK_PLL_CONFIG => self.cfg,
                        pmu_level::CLOCK_PLL_COEFFICIENT => self.coeff,
                        _ => 0,
                    })
                }
                fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
                    Ok(())
                }
            }

            // Cold-POST GP104 mux `0x0300_0002` (input 3 = 16x XTAL) and `0x0003_0000` (0xb = 4x XTAL).
            for (mux, expected_27m, expected_25m) in [
                (0x0300_0002, 432_000, 400_000),
                (0x0003_0000, 108_000, 100_000),
            ] {
                let mut io27 = FakeClkIo {
                    mux,
                    boot0: 0x0040_0000,
                    div: 0,
                    cfg: 0,
                    coeff: 0,
                };
                assert_eq!(gp104_clock_domain_13_khz(&mut io27), Ok(Ok(expected_27m)));
                let mut io25 = FakeClkIo {
                    mux,
                    boot0: 0x0040_0040,
                    div: 0,
                    cfg: 0,
                    coeff: 0,
                };
                assert_eq!(gp104_clock_domain_13_khz(&mut io25), Ok(Ok(expected_25m)));
            }

            // Stock-initialized SPPLL0 divider (`0x0000_0003`) -> 540 MHz; unmodeled input 0xd -> NOT_SUPPORTED.
            let mut io_sppll = FakeClkIo {
                mux: 0x0000_0003,
                boot0: 0,
                div: 0x8710_0004,
                cfg: 0x0202_0015,
                coeff: 0x0006_3c01,
            };
            assert_eq!(gp104_clock_domain_13_khz(&mut io_sppll), Ok(Ok(540_000)));
            let mut io_sppll1 = FakeClkIo {
                mux: 0x0000_0103,
                boot0: 0,
                div: 0,
                cfg: 0,
                coeff: 0,
            };
            assert_eq!(
                gp104_clock_domain_13_khz(&mut io_sppll1),
                Err(NvStatus::NOT_SUPPORTED)
            );
        }

        #[test]
        fn gp104_failed_dma_drain_keeps_recovery_slot_reserved_across_rebind() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            static RETRY_SCHEDULED: core::sync::atomic::AtomicU32 =
                core::sync::atomic::AtomicU32::new(0);
            unsafe extern "C" fn record_retry(_: *mut c_void) {
                RETRY_SCHEDULED.fetch_add(1, AtomicOrdering::AcqRel);
            }

            let info = gp104_probe_info();

            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                RETRY_SCHEDULED.store(0, AtomicOrdering::Release);
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_set_dma_pending(false);
                fixture_gp104_enable(info.boot0, 0x2, 0x471, false);

                // Owner A reserves a GP104 recovery slot and retains a devinit DMA context.
                let mut storage_a = core::mem::MaybeUninit::uninit();
                let pci_a = fixture_pci_create();
                let gpu_a = storage_a.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_a,
                        &info,
                        gpu_a,
                        pci_a,
                        Some(test_destroy),
                        Some(record_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_a, 0, 1, 0, 0, 0), 0);
                let lease_a = GpuLease::acquire_pinned(gpu_a).unwrap();
                {
                    let mut guard = lease_a.lock_register_io().unwrap();
                    assert!(!guard.reserve_gp104_recovery_slot().unwrap());
                    assert!(guard.has_retained_dma_capacity());
                    let dma = LinuxDma::from_owned_pci(pci_a, 32).unwrap();
                    assert!(guard.retain_devinit_dma(dma).is_ok());
                    // Second retained DMA slot succeeds; third is refused without leaking.
                    assert!(guard.has_retained_dma_capacity());
                    let dma2 = LinuxDma::from_owned_pci(pci_a, 32).unwrap();
                    assert!(guard.retain_devinit_dma(dma2).is_ok());
                    assert!(!guard.has_retained_dma_capacity());
                    let dma3 = LinuxDma::from_owned_pci(pci_a, 32).unwrap();
                    let mut rejected = guard.retain_devinit_dma(dma3).unwrap_err();
                    assert!(rejected.close_in_place().is_ok());
                }
                // Register-lock failure in `has_prior_unresolved` must fail closed (`true`).
                FAIL_NEXT_LOCK.store(true, AtomicOrdering::Release);
                assert!(has_prior_unresolved(&lease_a));
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);

                // Removal runs while DMA drain is still busy (`fixture_set_dma_pending(true)`).
                // `close_dma()` fails, so `KernelGpu::close()` must NOT hand off the GP104
                // recovery slot yet.
                drop(lease_a);
                fixture_pci_remove(pci_a);
                fixture_set_dma_pending(true);
                nv_rs_gpu_release_driver(gpu_a);
                assert_eq!(RETRY_SCHEDULED.load(AtomicOrdering::Acquire), 1);

                // Successor Owner B on the same die must be rejected with `-EBUSY` (`-16`)
                // even across a cold reset while Owner A's DMA drain has not succeeded.
                fixture_gp104_enable(info.boot0, 0x0, 0x471, false);
                let mut storage_b = core::mem::MaybeUninit::uninit();
                let pci_b = fixture_pci_create();
                let gpu_b = storage_b.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci_b,
                        &info,
                        gpu_b,
                        pci_b,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu_b, 0, 1, 0, 0, 0), 0);
                let lease_b = GpuLease::acquire_pinned(gpu_b).unwrap();
                assert_eq!(reconcile_recovery(&lease_b, None), Err(-16));

                // Once DMA drain succeeds on cleanup retry, Owner A hands off the slot and
                // Owner B can reconcile cleanly.
                fixture_set_dma_pending(false);
                crate::gpu::nv_rs_gpu_retry_cleanup(gpu_a);
                assert_eq!(fixture_pci_close(pci_a), 0);
                assert_eq!(reconcile_recovery(&lease_b, None), Ok(()));
                assert!(lease_b.gp104_pmu_i2c_recovery().is_clean());

                drop(lease_b);
                assert_eq!(fixture_module_pins(), 0);
                nv_rs_gpu_release_driver(gpu_b);
                fixture_pci_remove(pci_b);
                assert_eq!(fixture_pci_close(pci_b), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn gp104_same_owner_warm_reopen_keeps_own_recovery_obligations() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let info = gp104_probe_info();
            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_set_dma_pending(false);
                // First open has Devinit == 0 (cold boot) and no prior waiting slot.
                fixture_gp104_enable(info.boot0, 0x0, 0x471, false);
                let mut storage = core::mem::MaybeUninit::uninit();
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu, 0, 1, 0, 0, 0), 0);
                let lease = GpuLease::acquire_pinned(gpu).unwrap();
                // Owner records its own pending recovery obligation (e.g. failed session stop).
                let mut rec = crate::gpu::Gp104PmuI2cRecovery::default();
                rec.set_pmu_unresolved(true);
                {
                    let mut guard = lease.lock_register_io().unwrap();
                    assert!(!guard.reserve_gp104_recovery_slot().unwrap());
                    guard.set_gp104_pmu_i2c_recovery(rec);
                    // Warm reopen on the same owner with Devinit reading 0 must NOT discard the
                    // owner's own pending recovery obligations.
                    assert_eq!(guard.check_or_claim_gp104_recovery(), Ok(()));
                }
                assert!(!lease.gp104_pmu_i2c_recovery().is_clean());

                // Clean up.
                {
                    let guard = lease.lock_register_io().unwrap();
                    guard.set_gp104_pmu_i2c_recovery(crate::gpu::Gp104PmuI2cRecovery::default());
                }
                lease.release_gp104_recovery_if_clean();
                drop(lease);
                assert_eq!(fixture_module_pins(), 0);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn verify_acr_wpr_regions_checks_wpr1_and_propagates_errors() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            struct MockWpr1Io {
                cmd: u32,
                expect: gp106_acr_verify::WprExpectation,
                mask_override: Option<u32>,
                nv031156_status: NvStatus,
            }
            impl nv_rs_core::gpu::registers::RegisterIo for MockWpr1Io {
                fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                    if offset == acr_wpr_region::INDEXED_REGISTER {
                        let idx = self.cmd & 0xf;
                        let data = match idx {
                            0x0 => 0,
                            0x1 => self.mask_override.unwrap_or(self.expect.write_mask) & 0xf,
                            0x2 => (self.expect.primary >> 12) as u32,
                            0x3 => {
                                let end = self.expect.primary
                                    + u64::from(self.expect.allocation_bytes)
                                    - 1;
                                ((end - 0x1_ffff) >> 12) as u32
                            }
                            _ => 0,
                        };
                        return Ok((data << 4) | idx);
                    }
                    Ok(self.cmd)
                }
                fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                    if offset == acr_wpr_region::INDEXED_REGISTER {
                        self.cmd = value;
                    }
                    Ok(())
                }
            }
            impl acr_wpr_region::Services for MockWpr1Io {
                fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
                    Ok(self.nv031156_status)
                }
                fn log_region(
                    &mut self,
                    _module: u32,
                    _location: u32,
                    _region: u32,
                ) -> Result<(), NvStatus> {
                    Ok(())
                }
            }
            let expect = gp106_acr_verify::WprExpectation {
                primary: 0x1_d000_0000,
                allocation_bytes: 0x20_0000,
                write_mask: 0x0000_000f,
            };
            let mut ok_io = MockWpr1Io {
                cmd: 0,
                expect,
                mask_override: None,
                nv031156_status: NvStatus::OK,
            };
            assert_eq!(verify_acr_wpr_regions(&mut ok_io, expect), Ok(()));

            let mut bad_mask_io = MockWpr1Io {
                cmd: 0,
                expect,
                mask_override: Some(0x3),
                nv031156_status: NvStatus::OK,
            };
            assert_eq!(verify_acr_wpr_regions(&mut bad_mask_io, expect), Err(0x33));

            let mut bad_status_io = MockWpr1Io {
                cmd: 0,
                expect,
                mask_override: None,
                nv031156_status: NvStatus(0xffff),
            };
            assert_eq!(
                verify_acr_wpr_regions(&mut bad_status_io, expect),
                Err(0x33)
            );
        }

        #[test]
        fn gp104_reconcile_recovery_fails_closed_on_same_owner_dma_retained() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let info = gp104_probe_info();
            // SAFETY: serialized host test fixture manipulating thread-safe C mock globals and heap-allocated mock `KernelGpu` storage.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_set_dma_pending(false);
                fixture_gp104_enable(info.boot0, 0x0, 0x471, false);
                let mut storage = core::mem::MaybeUninit::uninit();
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu, 0, 1, 0, 0, 0), 0);
                let lease = GpuLease::acquire_pinned(gpu).unwrap();

                // Same owner with clean GP104 recovery flags and no waiting slots,
                // but `DevinitProgress::DmaRetained`: both `has_gp104_recovery_or_waiting`
                // and `reconcile_recovery` must fail closed (`true` / `Err(-5)`).
                {
                    let guard = lease.lock_register_io().unwrap();
                    guard.devinit_progress().set(DevinitProgress::DmaRetained);
                }
                assert!(lease.gp104_pmu_i2c_recovery().is_clean());
                assert!(lease.has_gp104_recovery_or_waiting());
                assert_eq!(reconcile_recovery(&lease, None), Err(-5));

                drop(lease);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn gp104_poll_power_mw_refreshes_moved_pramin_window_between_polls() {
            struct InitMockIo;
            impl pmu_fbq::Io for InitMockIo {
                type Timeout = u64;
                fn read32(&mut self, _register: u32) -> Result<u32, NvStatus> {
                    Ok(0)
                }
                fn write32(&mut self, _register: u32, _value: u32) -> Result<(), NvStatus> {
                    Ok(())
                }
                fn surface_read(
                    &mut self,
                    offset: u32,
                    bytes: &mut [u8],
                ) -> Result<(), NvStatus> {
                    bytes.fill(0);
                    if offset == pmu_fbq::MSGQ_OFFSET && bytes.len() >= pmu_fbq::INIT_MESSAGE_BYTES
                    {
                        bytes[0] = pmu_fbq::UNIT_INIT;
                        bytes[0x20..0x22].copy_from_slice(&0x0100u16.to_le_bytes());
                        bytes[0x22..0x24].copy_from_slice(&0x0400u16.to_le_bytes());
                    }
                    Ok(())
                }
                fn surface_write(&mut self, _offset: u32, _bytes: &[u8]) -> Result<(), NvStatus> {
                    Ok(())
                }
                fn bus_flush(&mut self) -> Result<(), NvStatus> {
                    Ok(())
                }
                fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
                    Ok(0)
                }
                fn timeout_check(
                    &mut self,
                    _timeout: &mut Self::Timeout,
                    _line: u32,
                ) -> Result<NvStatus, NvStatus> {
                    Ok(NvStatus::OK)
                }
                fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
                    Ok(false)
                }
                fn init_done(&mut self) -> Result<(), NvStatus> {
                    Ok(())
                }
                fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
                    Ok(())
                }
                fn falcon_lookup(&mut self, _falcon: u32) -> Result<Option<bool>, NvStatus> {
                    Ok(Some(false))
                }
            }
            let make_ready_transport = || {
                let mut t = pmu_fbq::Transport::for_pascal();
                let mut mock_io = InitMockIo;
                assert_eq!(t.receive_init(&mut mock_io), Ok(NvStatus::OK));
                assert!(t.is_ready());
                t
            };

            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let info = gp104_probe_info();
            // SAFETY: serialized under `FIXTURE_LOCK` against shared C mock globals.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_set_dma_pending(false);
                fixture_gp104_enable(info.boot0, 0x0, 0x471, false);
                let mut storage = core::mem::MaybeUninit::uninit();
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu, 0, 1, 0, 0, 0), 0);
                let lease = GpuLease::acquire_pinned(gpu).unwrap();

                let layout = CarveLayout::from_vram(Some(8u64 << 30), 8u64 << 30).unwrap();
                let mut storage_sess = HeapBuf::alloc(mem::size_of::<SessionInner>()).unwrap();
                let cmd_buf = HeapBuf::alloc(pmu_fbq::COMMAND_ELEMENT as usize).unwrap();
                let inner_ptr = storage_sess.as_mut_slice().as_mut_ptr() as *mut SessionInner;
                (&raw mut (*inner_ptr).layout).write(layout);
                (&raw mut (*inner_ptr).transport).write(make_ready_transport());
                (&raw mut (*inner_ptr).pramin).write(pramin::Window::new());
                (&raw mut (*inner_ptr).cmd_buf).write(cmd_buf);
                (&raw mut (*inner_ptr).sec2_state).write(None);
                (&raw mut (*inner_ptr).pmu_started).write(true);
                (&raw mut (*inner_ptr).wpr_loaded).write(false);
                let mut session = Session {
                    storage: storage_sess,
                };
                // Cache an old PRAMIN window base (`0x1_0000_0000`) from a prior poll.
                assert_eq!(session.inner_mut().pramin.observe_window(0x0001_0000), Ok(()));

                // Simulate another register owner moving hardware `0x1700` to `0x2_0000_0000`
                // between polls. `poll_power_mw` must refresh from `0x1700` after acquiring the
                // register lock, move `0x1700` to access the FBQ surface, and restore the NEW
                // `0x0002_0000` window rather than overwriting `0x1700` with stale `0x0001_0000`.
                fixture_gp104_set_pramin_window(0x0002_0000, false, 0);
                fixture_gp104_reset_counters();
                let cfg = VbiosIna3221 {
                    port: 1,
                    addr_7bit: 0x40,
                    shunts_fxp8_8: [0x0500, 0, 0],
                };
                let _ = session.poll_power_mw(&lease, cfg);
                assert!(fixture_gp104_pramin_writes_count() >= 2);
                assert!(fixture_gp104_carve_writes_count() > 0);
                assert_eq!(fixture_gp104_pramin_window() & 0x00ff_ffff, 0x0002_0000);

                // If another owner left a non-VID window (target bits 25:24 != 0) in `0x1700`,
                // `poll_power_mw` must fail closed without moving or clobbering `0x1700`.
                session.inner_mut().transport = make_ready_transport();
                fixture_gp104_set_pramin_window(0x0100_0005, false, 0);
                fixture_gp104_reset_counters();
                assert_eq!(session.poll_power_mw(&lease, cfg), None);
                assert_eq!(fixture_gp104_pramin_writes_count(), 0);
                assert_eq!(fixture_gp104_carve_writes_count(), 0);
                assert_eq!(fixture_gp104_pramin_window(), 0x0100_0005);

                // Move `0x1700` to a new VID window (`0x0003_0000`) between poll and `Session::stop`:
                // `stop` must refresh from hardware, touch FBQ during unload, and restore `0x0003_0000`
                // rather than clobbering `0x1700` with stale `0x0002_0000`.
                session.inner_mut().transport = make_ready_transport();
                fixture_gp104_set_pramin_window(0x0003_0000, false, 0);
                fixture_gp104_reset_counters();
                let _ = session.stop(&lease, None);
                assert!(fixture_gp104_pramin_writes_count() >= 2);
                assert_eq!(fixture_gp104_pramin_window() & 0x00ff_ffff, 0x0003_0000);

                // Clear prior recovery state from `session.stop` above so the non-VID stop-path
                // assertion below proves `session2.stop` itself sets `pmu_unresolved`.
                {
                    let guard = lease.lock_register_io().unwrap();
                    guard.set_gp104_pmu_i2c_recovery(crate::gpu::Gp104PmuI2cRecovery::default());
                }
                assert!(!lease.gp104_pmu_i2c_recovery().pmu_unresolved());

                // Also verify `Session::stop` fails closed when another owner left a non-VID
                // window in `0x1700` without clobbering `0x1700`, retaining `pmu_unresolved`.
                let mut storage_sess2 = HeapBuf::alloc(mem::size_of::<SessionInner>()).unwrap();
                let cmd_buf2 = HeapBuf::alloc(pmu_fbq::COMMAND_ELEMENT as usize).unwrap();
                let inner_ptr2 = storage_sess2.as_mut_slice().as_mut_ptr() as *mut SessionInner;
                (&raw mut (*inner_ptr2).layout).write(layout);
                (&raw mut (*inner_ptr2).transport).write(make_ready_transport());
                (&raw mut (*inner_ptr2).pramin).write(pramin::Window::new());
                (&raw mut (*inner_ptr2).cmd_buf).write(cmd_buf2);
                (&raw mut (*inner_ptr2).sec2_state).write(None);
                (&raw mut (*inner_ptr2).pmu_started).write(true);
                (&raw mut (*inner_ptr2).wpr_loaded).write(false);
                let session2 = Session {
                    storage: storage_sess2,
                };
                fixture_gp104_set_pramin_window(0x0100_0005, false, 0);
                fixture_gp104_reset_counters();
                assert_eq!(session2.stop(&lease, None), Err(-5));
                assert_eq!(fixture_gp104_pramin_writes_count(), 0);
                assert_eq!(fixture_gp104_pramin_window(), 0x0100_0005);
                assert!(lease.gp104_pmu_i2c_recovery().pmu_unresolved());
                {
                    let guard = lease.lock_register_io().unwrap();
                    guard.set_gp104_pmu_i2c_recovery(crate::gpu::Gp104PmuI2cRecovery::default());
                }

                drop(lease);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);
                fixture_gp104_disable();
            }
        }

        #[test]
        fn gp104_startup_bus_master_enable_failure_restores_or_records_recovery() {
            let _fixture_guard = crate::gpu::pm_tests::lock_gp104_test_table();
            let info = gp104_probe_info();
            // SAFETY: serialized under `FIXTURE_LOCK` against shared C mock globals.
            unsafe {
                LOCK_HELD.store(false, AtomicOrdering::Release);
                FAIL_NEXT_LOCK.store(false, AtomicOrdering::Release);
                FAIL_SECOND_LOCK.store(false, AtomicOrdering::Release);
                fixture_set_dma_pending(false);
                fixture_gp104_enable(info.boot0, 0x2, 0x471, false);
                let mut storage = core::mem::MaybeUninit::uninit();
                let pci = fixture_pci_create();
                let gpu = storage.as_mut_ptr();
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci,
                        &info,
                        gpu,
                        pci,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu, 0, 1, 0, 0, 0), 0);
                let lease = GpuLease::acquire_pinned(gpu).unwrap();

                // Case 1: startup `nv_rs_pci_bus_master(pci, true)` sets MASTER and returns -EIO,
                // while immediate rollback disable succeeds -> MASTER cleared, recovery stays clean,
                // and the pre-reserved slot is released.
                fixture_bus_master_set_failures(true, 0);
                {
                    let mut guard = lease.lock_register_io().unwrap();
                    assert_eq!(
                        enable_pci_bus_master_with_recovery(&mut guard, pci, false),
                        Err(-5)
                    );
                    assert!(!guard.gp104_slot_owned());
                }
                assert!(!fixture_pci_bus_master(pci));
                assert!(!lease.gp104_pmu_i2c_recovery().pci_master_restore());

                // Case 1b: if recovery-slot reservation fails (e.g., unreadable silicon UUID ->
                // -EIO), `enable_pci_bus_master_with_recovery` returns before enabling MASTER.
                fixture_bus_master_set_failures(false, 0);
                fixture_gp104_disable();
                {
                    let mut storage_bad = core::mem::MaybeUninit::uninit();
                    let pci_bad = fixture_pci_create();
                    let gpu_bad = storage_bad.as_mut_ptr();
                    assert_eq!(
                        nv_rs_gpu_prepare_owned(
                            pci_bad,
                            &info,
                            gpu_bad,
                            pci_bad,
                            Some(test_destroy),
                            Some(test_retry),
                            Some(test_lock),
                            Some(test_unlock),
                        ),
                        0
                    );
                    assert_eq!(nv_rs_gpu_set_probe_identity(gpu_bad, 0, 2, 0, 0, 0), 0);
                    let lease_bad = GpuLease::acquire_pinned(gpu_bad).unwrap();
                    {
                        let mut guard_bad = lease_bad.lock_register_io().unwrap();
                        assert_eq!(
                            enable_pci_bus_master_with_recovery(&mut guard_bad, pci_bad, false),
                            Err(-5)
                        );
                        assert!(!guard_bad.gp104_slot_owned());
                    }
                    assert!(!fixture_pci_bus_master(pci_bad));
                    drop(lease_bad);
                    nv_rs_gpu_release_driver(gpu_bad);
                    fixture_pci_remove(pci_bad);
                    assert_eq!(fixture_pci_close(pci_bad), 0);
                }
                fixture_gp104_enable(info.boot0, 0x2, 0x471, false);

                // Case 2: startup `nv_rs_pci_bus_master(pci, true)` sets MASTER and returns -EIO,
                // and immediate rollback disable also fails once while no slot was previously
                // owned -> recovery reserves a retained slot so the pending MASTER restore
                // survives removal/rebind and a fresh bind's `reconcile_recovery` clears MASTER.
                fixture_bus_master_set_failures(true, 1);
                {
                    let mut guard = lease.lock_register_io().unwrap();
                    assert_eq!(
                        enable_pci_bus_master_with_recovery(&mut guard, pci, false),
                        Err(-5)
                    );
                }
                assert!(fixture_pci_bus_master(pci));
                assert!(lease.gp104_pmu_i2c_recovery().pci_master_restore());
                drop(lease);
                nv_rs_gpu_release_driver(gpu);
                fixture_pci_remove(pci);
                assert_eq!(fixture_pci_close(pci), 0);

                let mut storage2 = core::mem::MaybeUninit::uninit();
                let pci2 = fixture_pci_create();
                let gpu2 = storage2.as_mut_ptr();
                // Simulate PCI MASTER still set across rebind.
                fixture_bus_master_set_failures(false, 0);
                assert_eq!(nv_rs_pci_bus_master(pci2, true), 0);
                assert_eq!(
                    nv_rs_gpu_prepare_owned(
                        pci2,
                        &info,
                        gpu2,
                        pci2,
                        Some(test_destroy),
                        Some(test_retry),
                        Some(test_lock),
                        Some(test_unlock),
                    ),
                    0
                );
                assert_eq!(nv_rs_gpu_set_probe_identity(gpu2, 0, 1, 0, 0, 0), 0);
                let lease2 = GpuLease::acquire_pinned(gpu2).unwrap();
                assert!(fixture_pci_bus_master(pci2));
                assert_eq!(reconcile_recovery(&lease2, None), Ok(()));
                assert!(!fixture_pci_bus_master(pci2));
                assert!(!lease2.gp104_pmu_i2c_recovery().pci_master_restore());

                fixture_bus_master_set_failures(false, 0);

                // Case 3: PRI fault word (`0xbadf_5004`, which has PCI_BUS_MASTER bit 2 set)
                // returned from `0x88004` must be rejected with `-EIO` without toggling MASTER
                // or treating MASTER as already enabled.
                fixture_pci_cmd_set_override(0xbadf_5004);
                {
                    let mut guard = lease2.lock_register_io().unwrap();
                    assert_eq!(
                        enable_pci_bus_master_with_recovery(&mut guard, pci2, true),
                        Err(-5)
                    );
                    assert_eq!(
                        enable_pci_bus_master_with_recovery(&mut guard, pci2, false),
                        Err(-5)
                    );
                }
                assert!(!fixture_pci_bus_master(pci2));
                fixture_pci_cmd_set_override(0);

                drop(lease2);
                nv_rs_gpu_release_driver(gpu2);
                fixture_pci_remove(pci2);
                assert_eq!(fixture_pci_close(pci2), 0);
                fixture_gp104_disable();
            }
        }
    }
}
