//! GP104 Stage-1 PMU startup and shutdown on the authenticated 580.178.04 image.
//!
//! The caller owns the saved framebuffer range, the exclusive register lease,
//! and the ACR rollback. Stage 1 brings up the signed PMU RTOS (`INIT`),
//! registers the ACR WPR region, and bootstraps SEC2/FECS/GPCCS over FBQ
//! without modifying clock, voltage, FLL, or boost hardware state.

use core::{
    ffi::c_void,
    sync::atomic::{fence, Ordering},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::gp104_pmu_init::{self, Framebuffer};
use nv_rs_core::gpu::{
    gr_level, pmu_bar2, pmu_events, pmu_fbq, pmu_irq_service, pmu_level, pmu_ls_start, pmu_unload,
};

use super::{
    instance_image, invalidate_context_table, nv_rs_bringup_note, nv_rs_os_schedule_tick,
    read_pri_status, reset_falcon, validate_pri_status, wait_register, write_image, Aperture,
    ImageBuffer, PAGE, PMU, SEC2,
};
use crate::{clock::LinuxClock, gpu::LockedGpuRegisters};

const DEADLINE_NS: u64 = 2_000_000_000;
const INVALID_STATE: NvStatus = NvStatus(0x40);
const IO_ERROR: NvStatus = NvStatus(0xffff);
const BOOT_VECTOR: u32 = 0x5e00;
const OS_WORD: u32 = 0x0249_8436;
const BUILD_MAGIC_OFFSET: u64 = 0x1_0610;
const BUS_FLUSH: u32 = 0x7_0000;
const LTC_FLUSH: u32 = 0x7_0010;

const GATING_REGISTERS: [u32; 4] = [
    pmu_ls_start::GATING_FIRST[0].0,
    pmu_ls_start::GATING_FIRST[1].0,
    pmu_ls_start::GATING_FIRST[2].0,
    pmu_ls_start::GATING_SECOND.0,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum StartError {
    Init(i32),
    Stop(i32),
}

pub(super) fn errno(status: NvStatus) -> i32 {
    match status {
        pmu_ls_start::TIMEOUT => -110,
        NvStatus::NOT_SUPPORTED => -95,
        NvStatus::INVALID_ARGUMENT => -22,
        NvStatus::INSUFFICIENT_RESOURCES => -12,
        _ => -5,
    }
}

fn read_pri_unless_revoked(guard: &mut LockedGpuRegisters, offset: u32) -> Result<u32, i32> {
    validate_pri_status(guard.read_unless_suspend_revoked(offset)?)
}

fn prepare(
    aperture: &mut Aperture<'_>,
    framebuffer: Framebuffer,
    saved_gating: &mut [u32; GATING_REGISTERS.len()],
) -> Result<ImageBuffer, StartError> {
    if Framebuffer::place(framebuffer.instance, framebuffer.end) != Ok(framebuffer) {
        return Err(StartError::Init(-22));
    }

    let mut tables =
        ImageBuffer::allocate(gp104_pmu_init::INSTANCE_BYTES as usize).map_err(StartError::Init)?;
    instance_image(
        framebuffer.instance,
        framebuffer.surface,
        gp104_pmu_init::SURFACE_VA,
        gp104_pmu_init::SURFACE_BYTES as usize,
        0,
        tables.bytes_mut(),
    )
    .map_err(StartError::Init)?;
    // NVIDIA's _nv052304rm programs an inclusive 0x23ff_ffff limit for the PMU
    // instance; the shared image builder uses the GR VA limit.
    tables.bytes_mut()[0x208..0x210].copy_from_slice(&pmu_bar2::VA_LIMIT.to_le_bytes());

    // Zero all PMU instance, table, and surface pages before binding the Falcon.
    for address in (framebuffer.instance..framebuffer.end).step_by(4) {
        aperture.write(address, 0).map_err(StartError::Init)?;
    }
    for (register, value) in GATING_REGISTERS.into_iter().zip(saved_gating) {
        *value = read_pri_status(aperture.guard, register).map_err(StartError::Init)?;
    }
    Ok(tables)
}

fn inputs(framebuffer: Framebuffer) -> pmu_ls_start::Inputs {
    pmu_ls_start::Inputs {
        instance_address: framebuffer.instance,
        surface_address: framebuffer.surface,
        surface_bytes: gp104_pmu_init::SURFACE_BYTES,
        buffer: false,
        boot_vector: BOOT_VECTOR,
        os_version: OS_WORD,
        gpu_90c: false,
        gpu_916: false,
        gpu_6d59: false,
        argument_cb0: 0,
        gcx: false,
        lpwr_gating: true,
        second_surface: false,
    }
}

pub(super) struct Session {
    framebuffer: Framebuffer,
    transport: pmu_fbq::Transport,
    gating: [u32; GATING_REGISTERS.len()],
}

/// Heap-owned wrapper for `Session` so the ~1 KiB transport stays off the
/// Linux kernel stack and copies without emitting a `memcpy` symbol.
pub(super) struct SessionStorage(ImageBuffer);

impl SessionStorage {
    #[inline(never)]
    pub(super) fn allocate(framebuffer: Framebuffer) -> Result<Self, i32> {
        let storage = ImageBuffer::allocate(core::mem::size_of::<Session>())?;
        let session = core::mem::ManuallyDrop::new(Session::new(framebuffer));
        unsafe {
            unsafe extern "C" {
                fn nv_rs_copy_owned(destination: *mut c_void, source: *const c_void, bytes: usize);
            }
            nv_rs_copy_owned(
                storage.ptr.as_ptr().cast(),
                (&*session as *const Session).cast(),
                core::mem::size_of::<Session>(),
            );
        }
        Ok(Self(storage))
    }

    pub(super) fn get(&mut self) -> &mut Session {
        unsafe { &mut *self.0.ptr.cast::<Session>().as_ptr() }
    }
}

impl Drop for SessionStorage {
    fn drop(&mut self) {
        unsafe { core::ptr::drop_in_place(self.get()) };
    }
}

impl Session {
    pub(super) fn new(framebuffer: Framebuffer) -> Self {
        Self {
            framebuffer,
            transport: pmu_fbq::Transport::for_pascal(),
            gating: [0; GATING_REGISTERS.len()],
        }
    }

    #[inline(never)]
    pub(super) fn start(&mut self, aperture: &mut Aperture<'_>) -> Result<(), StartError> {
        let tables = prepare(aperture, self.framebuffer, &mut self.gating)?;
        let mut io = PmuIo {
            aperture,
            framebuffer: self.framebuffer,
            tables: tables.bytes(),
            saved_gating: self.gating,
            clock: LinuxClock,
        };
        let result = gp104_pmu_init::start(
            &mut io,
            &inputs(self.framebuffer),
            &mut self.transport,
            || unsafe { nv_rs_os_schedule_tick() },
        );
        let result = match &result {
            Ok(receipt) => {
                io.note(0x4c47_00d1, u32::from(receipt.falcon_value));
                io.register_acr_region(&mut self.transport)
                    .and_then(|()| io.bootstrap_sec2(&mut self.transport))
            }
            Err(error) => Err(*error),
        };
        match result {
            Ok(()) => Ok(()),
            Err(error) => {
                io.note(0x4c47_00d2, error.0);
                io.stop(&mut self.transport, false).map_err(|status| {
                    io.note(0x4c47_00d3, status.0);
                    StartError::Stop(errno(status))
                })?;
                self.transport.shut_down();
                Err(StartError::Init(errno(error)))
            }
        }
    }

    #[inline(never)]
    pub(super) fn start_graphics(&mut self, aperture: &mut Aperture<'_>) -> Result<(), i32> {
        if !self.transport.region_sent() {
            return Err(-5);
        }
        let mut io = PmuIo {
            aperture,
            framebuffer: self.framebuffer,
            tables: &[],
            saved_gating: self.gating,
            clock: LinuxClock,
        };
        for (index, falcon) in [pmu_fbq::FALCON_FECS, pmu_fbq::FALCON_GPCCS]
            .into_iter()
            .enumerate()
        {
            let mut request = pmu_fbq::bootstrap_request(falcon, true);
            let status = self
                .transport
                .execute(&mut io, &mut request)
                .map_err(errno)?;
            io.note(0x4c47_0189 + index as u32, status.0);
            if status != NvStatus::OK {
                return Err(errno(status));
            }
        }
        Ok(())
    }

    #[inline(never)]
    pub(super) fn stop(&mut self, aperture: &mut Aperture<'_>) -> Result<(), i32> {
        let mut io = PmuIo {
            aperture,
            framebuffer: self.framebuffer,
            tables: &[],
            saved_gating: self.gating,
            clock: LinuxClock,
        };
        io.stop(&mut self.transport, false).map_err(|status| {
            io.note(0x4c47_00d3, status.0);
            errno(status)
        })?;
        self.transport.shut_down();
        Ok(())
    }
}

struct PmuIo<'a, 'b> {
    aperture: &'a mut Aperture<'b>,
    framebuffer: Framebuffer,
    tables: &'a [u8],
    saved_gating: [u32; GATING_REGISTERS.len()],
    clock: LinuxClock,
}

impl PmuIo<'_, '_> {
    fn note(&self, stage: u32, value: u32) {
        unsafe { nv_rs_bringup_note(self.aperture.guard.pci_token(), stage, value) }
    }

    fn register(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.aperture
            .guard
            .read_unless_suspend_revoked(offset)
            .map_err(|_| IO_ERROR)
    }

    fn register_pri(&mut self, offset: u32) -> Result<u32, NvStatus> {
        read_pri_unless_revoked(self.aperture.guard, offset).map_err(|_| IO_ERROR)
    }

    fn write_register(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.aperture
            .guard
            .write_unless_suspend_revoked(offset, value)
            .map_err(|_| IO_ERROR)
    }

    fn now(&mut self) -> Result<u64, NvStatus> {
        Ok(self.clock.monotonic_ns())
    }

    fn timeout(&mut self, started: u64) -> Result<NvStatus, NvStatus> {
        if self.clock.monotonic_ns().wrapping_sub(started) >= DEADLINE_NS {
            Ok(pmu_ls_start::TIMEOUT)
        } else {
            Ok(NvStatus::OK)
        }
    }

    fn stop(&mut self, transport: &mut pmu_fbq::Transport, reset: bool) -> Result<(), NvStatus> {
        if transport.is_ready() && !transport.has_failed() && !reset {
            self.detach(transport)?;
        } else {
            self.stop_partial_start()?;
        }
        for (register, value) in GATING_REGISTERS.into_iter().zip(self.saved_gating) {
            self.write_register(register, value)?;
            if self.register_pri(register)? != value {
                return Err(IO_ERROR);
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn register_acr_region(&mut self, transport: &mut pmu_fbq::Transport) -> Result<(), NvStatus> {
        // _nv016743rm registers the WPR header at region 1, offset 0 before
        // issuing the first Falcon bootstrap request.
        let status = transport.register_region(self, (1, 0))?;
        self.note(0x4c47_0185, status.0);
        if status == NvStatus::OK {
            Ok(())
        } else {
            Err(status)
        }
    }

    #[inline(never)]
    fn bootstrap_sec2(&mut self, transport: &mut pmu_fbq::Transport) -> Result<(), NvStatus> {
        let mut request = pmu_fbq::bootstrap_request(pmu_fbq::FALCON_SEC2, true);
        let status = transport.execute(self, &mut request)?;
        self.note(0x4c47_0186, status.0);
        if status != NvStatus::OK {
            return Err(status);
        }
        let cpuctl = self.register_pri(SEC2 + 0x100)?;
        let sctl = self.register_pri(SEC2 + 0x240)?;
        self.note(0x4c47_0187, cpuctl);
        self.note(0x4c47_0188, sctl);
        if sctl & 3 != 1 {
            return Err(INVALID_STATE);
        }
        Ok(())
    }

    #[inline(never)]
    fn wait_for_ltc_slices(&mut self) -> Result<(), NvStatus> {
        use nv_rs_core::gpu::pmu_level::{
            LTC_BASE, LTC_BROADCAST, LTC_COMMAND, LTC_COUNT, LTC_OBJECTS, LTC_SLICES,
            LTC_SLICE_STATUS, LTC_SLICE_STRIDE, LTC_STRIDE,
        };

        let guard = &mut *self.aperture.guard;
        let count = read_pri_unless_revoked(guard, LTC_COUNT).map_err(|_| IO_ERROR)? & 0x1f;
        if count == 0 || count > LTC_OBJECTS {
            return Err(INVALID_STATE);
        }
        const CLEAN: u32 = 1;
        guard
            .write_unless_suspend_revoked(LTC_BROADCAST + LTC_COMMAND, CLEAN)
            .map_err(|_| IO_ERROR)?;
        for ltc in 0..count {
            let base = LTC_BASE + ltc * LTC_STRIDE;
            let slices =
                read_pri_unless_revoked(guard, base + LTC_SLICES).map_err(|_| IO_ERROR)? >> 28;
            for slice in 0..slices {
                wait_register(
                    guard,
                    base + LTC_SLICE_STATUS + slice * LTC_SLICE_STRIDE,
                    |value| value & CLEAN == 0,
                )
                .map_err(|error| {
                    if error == -110 {
                        pmu_ls_start::TIMEOUT
                    } else {
                        IO_ERROR
                    }
                })?;
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn detach(&mut self, transport: &mut pmu_fbq::Transport) -> Result<(), NvStatus> {
        self.flush_instance()?;
        self.write_register(LTC_FLUSH, 1)?;
        wait_register(self.aperture.guard, LTC_FLUSH, |value| value & 3 == 0).map_err(
            |error| {
                if error == -110 {
                    pmu_ls_start::TIMEOUT
                } else {
                    IO_ERROR
                }
            },
        )?;
        self.wait_for_ltc_slices()?;
        if !pmu_unload::detach(self, transport)? {
            return Err(INVALID_STATE);
        }
        self.note(0x4c47_0182, 1);
        self.write_register(pmu_ls_start::IRQMCLR, pmu_unload::MESSAGE_INTERRUPT)?;
        for (register, mask) in [
            (pmu_irq_service::IRQMASK, pmu_unload::MESSAGE_INTERRUPT),
            (pmu_ls_start::IDLESTATE, 0xffff),
        ] {
            wait_register(self.aperture.guard, register, |value| value & mask == 0).map_err(
                |error| {
                    if error == -110 {
                        pmu_ls_start::TIMEOUT
                    } else {
                        IO_ERROR
                    }
                },
            )?;
        }
        let status = pmu_ls_start::unbind(
            self,
            &pmu_ls_start::UnbindInputs {
                gpu_917: false,
                gpu_918: 0,
                gpu_926: false,
                falcon_3af: false,
                mode: 1,
            },
        )?;
        if status != NvStatus::OK {
            return Err(status);
        }
        if self.register_pri(pmu_ls_start::REG_10A050)? != 0 {
            return Err(INVALID_STATE);
        }
        self.note(0x4c47_0183, 1);
        Ok(())
    }

    fn stop_partial_start(&mut self) -> Result<(), NvStatus> {
        let masked = self.write_register(pmu_ls_start::IRQMCLR, pmu_ls_start::IRQMCLR_ALL);
        let reset = reset_falcon(self.aperture.guard, PMU).map_err(|error| {
            if error == -110 {
                pmu_ls_start::TIMEOUT
            } else {
                IO_ERROR
            }
        });
        masked.and(reset)?;
        self.write_register(pmu_ls_start::IRQMCLR, pmu_ls_start::IRQMCLR_ALL)?;
        let irq_mask =
            read_pri_unless_revoked(self.aperture.guard, pmu_irq_service::IRQMASK).map_err(|_| IO_ERROR)?;
        let idle =
            read_pri_unless_revoked(self.aperture.guard, pmu_ls_start::IDLESTATE).map_err(|_| IO_ERROR)?;
        if irq_mask & pmu_ls_start::IRQMCLR_ALL != 0 || idle & 0xffff != 0 {
            return Err(INVALID_STATE);
        }
        Ok(())
    }

    fn flush_instance(&mut self) -> Result<(), NvStatus> {
        fence(Ordering::SeqCst);
        self.aperture
            .read(self.framebuffer.instance + 0x200)
            .map_err(|_| IO_ERROR)?;
        self.write_register(BUS_FLUSH, 1)?;
        wait_register(self.aperture.guard, BUS_FLUSH, |value| value & 3 == 0).map_err(
            |error| {
                if error == -110 {
                    pmu_ls_start::TIMEOUT
                } else {
                    IO_ERROR
                }
            },
        )?;
        Ok(())
    }
}

impl nv_rs_core::gpu::registers::RegisterIo for PmuIo<'_, '_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.register(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write_register(offset, value)
    }
}

impl gr_level::FuseDiagnostics for PmuIo<'_, '_> {
    fn jtag_asserted(&mut self) -> Result<(), NvStatus> {
        self.note(0x4c47_00d9, 1);
        Ok(())
    }
}

impl pmu_ls_start::Io for PmuIo<'_, '_> {
    type Timeout = u64;

    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.register(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write_register(offset, value)
    }

    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
        self.now()
    }

    fn timeout_check(&mut self, started: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        self.timeout(*started)
    }

    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        Ok(())
    }

    fn feature_state(&mut self, feature: u32, engine: u32) -> Result<u32, NvStatus> {
        if engine != pmu_ls_start::PMU_ENGINE {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        if matches!(
            feature,
            pmu_ls_start::FEATURE_FIRST | pmu_ls_start::FEATURE_SECOND
        ) {
            Ok(0)
        } else {
            Err(NvStatus::NOT_SUPPORTED)
        }
    }

    fn record_feature(&mut self, feature: u32, engine: u32, enabled: bool) -> Result<(), NvStatus> {
        if engine == pmu_ls_start::PMU_ENGINE
            && matches!(
                feature,
                pmu_ls_start::FEATURE_FIRST | pmu_ls_start::FEATURE_SECOND
            )
            && enabled
        {
            Ok(())
        } else {
            Err(NvStatus::NOT_SUPPORTED)
        }
    }

    fn vbios_slot_238(&mut self, _argument: u32) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn gcx_slot_30(&mut self) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn page_size(&mut self, memory: pmu_ls_start::Memory) -> Result<NvStatus, NvStatus> {
        Ok(if memory == pmu_ls_start::Memory::Surface {
            NvStatus::OK
        } else {
            NvStatus::NOT_SUPPORTED
        })
    }

    fn address_space_map(
        &mut self,
        memory: pmu_ls_start::Memory,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        if memory != pmu_ls_start::Memory::Surface {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        write_image(
            self.aperture,
            self.framebuffer.instance + PAGE,
            self.tables
                .get(PAGE as usize..(2 * PAGE) as usize)
                .ok_or(INVALID_STATE)?,
        )
        .map_err(|_| IO_ERROR)?;
        Ok(Ok(gp104_pmu_init::SURFACE_VA))
    }

    fn instance_block_init(&mut self) -> Result<NvStatus, NvStatus> {
        write_image(
            self.aperture,
            self.framebuffer.instance,
            self.tables.get(..PAGE as usize).ok_or(INVALID_STATE)?,
        )
        .map_err(|_| IO_ERROR)?;
        Ok(NvStatus::OK)
    }

    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        self.flush_instance()
    }

    fn surface_store_address(&mut self, address: u64) -> Result<bool, NvStatus> {
        if address != self.framebuffer.surface {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        write_image(
            self.aperture,
            self.framebuffer.instance + 2 * PAGE,
            self.tables
                .get((2 * PAGE) as usize..)
                .filter(|bytes| !bytes.is_empty())
                .ok_or(INVALID_STATE)?,
        )
        .map_err(|_| IO_ERROR)?;
        // Flush PRAMIN writes and invalidate the GP104 PDB before the PMU fetches
        // or DMAs through the newly installed surface mapping.
        self.flush_instance()?;
        invalidate_context_table(self.aperture.guard, self.framebuffer.instance + PAGE, false)
            .map_err(|error| {
                if error == -110 {
                    pmu_ls_start::TIMEOUT
                } else {
                    IO_ERROR
                }
            })?;
        write_image(
            self.aperture,
            address + pmu_ls_start::SURFACE_ADDRESS_OFFSET,
            &address.to_le_bytes(),
        )
        .map_err(|_| IO_ERROR)?;
        self.flush_instance()?;
        Ok(true)
    }

    fn clock_frequency_khz(&mut self) -> Result<Result<u32, NvStatus>, NvStatus> {
        pmu_level::clock_domain_13_khz(self, false, false)
    }

    fn fuse_slot_150(&mut self) -> Result<(NvStatus, bool), NvStatus> {
        pmu_level::fuse_slot_150(self, false, false, true)
    }

    fn state_dump(&mut self) -> Result<(), NvStatus> {
        self.note(0x4c47_00da, 1);
        Ok(())
    }
}

impl pmu_fbq::Io for PmuIo<'_, '_> {
    type Timeout = u64;

    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.register(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write_register(offset, value)
    }

    fn surface_read(&mut self, offset: u32, out: &mut [u8]) -> Result<(), NvStatus> {
        if offset % 4 != 0
            || out.len() % 4 != 0
            || u64::from(offset) + out.len() as u64 > u64::from(gp104_pmu_init::SURFACE_BYTES)
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        super::read_snapshot(
            self.aperture,
            self.framebuffer.surface + u64::from(offset),
            out,
        )
        .map_err(|_| IO_ERROR)
    }

    fn surface_write(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        if offset % 4 != 0
            || bytes.len() % 4 != 0
            || u64::from(offset) + bytes.len() as u64 > u64::from(gp104_pmu_init::SURFACE_BYTES)
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        write_image(
            self.aperture,
            self.framebuffer.surface + u64::from(offset),
            bytes,
        )
        .map_err(|_| IO_ERROR)
    }

    fn surface_write_command(
        &mut self,
        offset: u32,
        header: &[u8; pmu_fbq::REQUEST_OFFSET as usize],
        request: &[u8],
    ) -> Result<(), NvStatus> {
        let length = header.len() + request.len();
        if length > pmu_fbq::COMMAND_ELEMENT as usize
            || request.len() % 4 != 0
            || u64::from(offset) + u64::from(pmu_fbq::COMMAND_ELEMENT)
                > u64::from(gp104_pmu_init::SURFACE_BYTES)
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.surface_write(offset, header)?;
        self.surface_write(offset + header.len() as u32, request)?;
        for remaining in (length as u32..pmu_fbq::COMMAND_ELEMENT).step_by(4) {
            let address = self.framebuffer.surface + u64::from(offset + remaining);
            self.aperture.write(address, 0).map_err(|_| IO_ERROR)?;
        }
        Ok(())
    }

    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        self.flush_instance()
    }

    fn timeout_start(&mut self) -> Result<Self::Timeout, NvStatus> {
        self.now()
    }

    fn timeout_check(&mut self, started: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        self.timeout(*started)
    }

    fn interrupt_pass(&mut self) -> Result<bool, NvStatus> {
        Ok(self.register(pmu_irq_service::IRQSTAT)?
            & (pmu_irq_service::BIT_MESSAGE
                | pmu_irq_service::BIT_HALT
                | pmu_irq_service::BIT_EXTERNAL_ERROR)
            != 0)
    }

    fn init_done(&mut self) -> Result<(), NvStatus> {
        let magic = self
            .aperture
            .read(self.framebuffer.surface + BUILD_MAGIC_OFFSET)
            .map_err(|_| IO_ERROR)?;
        self.note(0x4c47_00db, magic);
        Ok(())
    }

    fn gpu_section(&mut self, _begin: bool) -> Result<(), NvStatus> {
        Ok(())
    }

    fn falcon_lookup(&mut self, _falcon: u32) -> Result<Option<bool>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn event_time(&mut self) -> Result<u32, NvStatus> {
        Ok(self.clock.monotonic_ns() as u32)
    }

    fn event(
        &mut self,
        _handler: Option<&'static pmu_events::Handler>,
        message: &[u8; pmu_fbq::MESSAGE_ELEMENT as usize],
    ) -> Result<NvStatus, NvStatus> {
        self.note(
            0x4c47_0184,
            u32::from(message[5]) << 8 | u32::from(message[6]),
        );
        Ok(NvStatus::OK)
    }

    fn state_dump(&mut self, _kind: u32) -> Result<(), NvStatus> {
        Err(IO_ERROR)
    }

    fn halted(&mut self) -> Result<(), NvStatus> {
        Err(INVALID_STATE)
    }
}

impl pmu_unload::Io for PmuIo<'_, '_> {
    fn memory_system_quiesce(&mut self) -> Result<(), NvStatus> {
        self.wait_for_ltc_slices()
    }

    fn reset_after_failure(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn surface_cpu_unmap(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn surface_unmap(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn buffer_unmap(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}
