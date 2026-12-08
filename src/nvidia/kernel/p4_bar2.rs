//! Cold GP104 framebuffer BAR2 and its per-adapter CPU mapping.
use super::{
    configure_timeout_with, initialize_timeout, nv_rs_bringup_note, nv_rs_gpu_first_open,
    nv_rs_pci_bar2_map, nv_rs_pci_bar2_read32, nv_rs_pci_bar2_unmap, nv_rs_pci_bar2_write32,
    status_errno, UnavailableDiagnostics, PRAMIN_WINDOW_REGISTER,
};
use crate::{
    clock::LinuxClock,
    device_software,
    gpu::{GpuLease, LockedGpuRegisters, P4Bar2Owner},
    gpu_registry,
    kernel_vec::KernelVec,
    runtime_threads,
    scheduling::{Diagnostics, LinuxScheduling, ThreadServices},
    thread_state::Entry,
};
use core::{
    ffi::c_void,
    mem,
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};

use nv_rs_abi::NvStatus;
use nv_rs_core::{
    gpu::{registers::RegisterIo, thread_timeout, timeout},
    mmu::{
        bar2_setup::{self, Plan},
        gp106::Layout,
        placement, pramin,
    },
};

static NEXT_BINDING: AtomicU64 = AtomicU64::new(1);

unsafe extern "C" {
    fn nv_rs_uvm_kvzalloc(bytes: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(pointer: *mut c_void);
}

/// Lowest free aligned BAR2 address below the permanently mapped page levels.
/// All clients of this PCI function use this same set of live extents.
pub(crate) struct Aperture {
    end: u32,
    ranges: KernelVec<Option<(u32, u32)>>,
}
impl Aperture {
    pub(crate) fn reserve(&mut self, bytes: u32, alignment: u32) -> Result<u32, NvStatus> {
        if bytes == 0 || bytes & 0xfff != 0 || alignment < 4096 || !alignment.is_power_of_two() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut base = 0u32;
        loop {
            base = base
                .checked_next_multiple_of(alignment)
                .ok_or(NvStatus(0x51))?;
            let end = base
                .checked_add(bytes)
                .filter(|end| *end <= self.end)
                .ok_or(NvStatus(0x51))?;
            let next = self
                .ranges
                .iter()
                .flatten()
                .filter(|&&(start, limit)| base < limit && start < end)
                .map(|&(_, limit)| limit)
                .max();
            if let Some(limit) = next {
                base = limit;
                continue;
            }
            if let Some(slot) = self.ranges.iter_mut().find(|s| s.is_none()) {
                *slot = Some((base, end));
            } else {
                self.ranges.push(Some((base, end))).ok_or(NvStatus(0x51))?;
            }
            return Ok(base);
        }
    }
    pub(crate) fn release(&mut self, base: u32, bytes: u32) -> Result<(), NvStatus> {
        let end = base.checked_add(bytes).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let entry = self
            .ranges
            .iter_mut()
            .find(|s| **s == Some((base, end)))
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        *entry = None;
        Ok(())
    }
    fn empty(&self) -> bool {
        self.ranges.iter().all(Option::is_none)
    }
}
impl Drop for Aperture {
    fn drop(&mut self) {
        self.ranges.clear_and_free();
    }
}

#[derive(PartialEq, Eq)]
enum State {
    WindowOnly,
    CpuMapped,
    BindAttempted,
    Ready,
    RestoreWindow,
}

/// The GPU's operation mutex serializes this allocation against all clients.
/// It carries no reference back to the containing GPU.
pub(crate) struct Space {
    generation: u64,
    plan: Plan,
    aperture: Aperture,
    bar1: Option<super::p4_bar1::Owner>,
    heap: Option<crate::p4_framebuffer::Heap>,
    fifo_published: bool,
    fifo: Option<crate::p4_fifo::Fifo>,
    window: pramin::Window,
    saved_window: u32,
    state: State,
}
impl Space {
    fn initialize(&mut self, io: &mut Io<'_, '_>) -> Result<(), i32> {
        // KernelBus+3e0 selects the default PRAMIN window before KernelBus+1d0 maps BAR2.
        bar2_setup::set_default_window(io, &mut self.window, &self.plan).map_err(bus_errno)?;
        let result =
            unsafe { nv_rs_pci_bar2_map(io.registers.pci_token(), self.plan.bar2_mapping_bytes()) };
        if result != 0 {
            return Err(result);
        }
        self.state = State::CpuMapped;
        bar2_setup::setup_gpu_va_space(io, &mut self.window, &self.plan).map_err(bus_errno)?;
        self.state = State::BindAttempted;
        bar2_setup::commit(io, &mut self.window, &self.plan).map_err(bus_errno)?;
        bar2_setup::verify(io, &mut self.window, &self.plan).map_err(bus_errno)?;
        self.state = State::Ready;
        Ok(())
    }

    unsafe fn close_removed(storage: NonNull<c_void>, pci: *mut c_void) -> Result<(), i32> {
        let mut space = storage.cast::<Self>();
        if unsafe { space.as_ref().state != State::WindowOnly } {
            let status = unsafe { crate::gpu::nv_rs_pci_drain_removed_dma(pci) };
            if status != 0 {
                return Err(status);
            }
        }
        if let Some(fifo) = unsafe { space.as_mut() }.fifo.as_mut() {
            fifo.close()?;
        }
        if let Some(child) = unsafe { space.as_mut() }.bar1.as_mut() {
            child.removed(pci);
        }
        unsafe { Self::release(space, pci) };
        Ok(())
    }
    /// # Safety
    /// The caller exclusively owns this allocation. All GPU access has stopped,
    /// or its original BAR2 binding and every client alias have been released.
    pub(crate) unsafe fn release(space: NonNull<Self>, pci: *mut c_void) {
        unsafe {
            if space.as_ref().state != State::WindowOnly {
                nv_rs_pci_bar2_unmap(pci);
            }
            space.as_ptr().drop_in_place();
            nv_rs_uvm_kvfree(space.as_ptr().cast());
        }
    }
}

pub(crate) struct Bar2 {
    plan: Plan,
    test: placement::Allocation,
}
pub(crate) struct Bound {
    generation: u64,
    storage: Option<NonNull<Space>>,
    key: gpu_registry::Key,
    test: placement::Allocation,
}
impl Bar2 {
    pub(crate) fn open(
        layout: &Layout,
        test: placement::Allocation,
        lease: &GpuLease,
        guard: &mut LockedGpuRegisters,
    ) -> Result<Bound, i32> {
        match Self::new(layout, test) {
            Ok(ref builder) => builder.bind(lease, guard),
            Err(error) => Err(error),
        }
    }

    fn new(layout: &Layout, test: placement::Allocation) -> Result<Self, i32> {
        let r = layout.reserved;
        let base = layout.reserved_base;
        let window = layout
            .megabytes
            .checked_sub(1)
            .and_then(|mb| mb.checked_mul(1 << 20))
            .ok_or(-22)?;
        let plan = Plan::build(
            bar2_setup::Inputs {
                visible_limit: layout.ranges.visible_limit,
                hidden_base: layout.ranges.hidden_base,
                hidden_limit: layout.ranges.hidden_limit,
                // GP104 _nv039557rm writes both limits for a valid registry override.
                rm_aperture_limit: layout
                    .ranges
                    .visible_limit
                    .min(placement::DEFAULT_RM_APERTURE_LIMIT),
                reserved_base: base.checked_add(r.bar1_instance).ok_or(-22)?,
                default_window: window,
                flush_page: 0,
                verify_page: test.address,
            },
            bar2_setup::FlushPointer::Absent,
        )
        .map_err(|_| -22)?;
        if test.bytes != 4096
            || test.address < layout.internal_base
            || test
                .address
                .checked_add(test.bytes)
                .is_none_or(|end| end > layout.internal_end)
            || base.checked_add(r.bar2_instance) != Some(plan.instance_block())
            || base.checked_add(r.page_directory) != Some(plan.page_directory())
            || base.checked_add(r.page_tables) != Some(plan.page_tables())
            || r.bar1_instance.checked_add(plan.reserved_end_offset()) != Some(r.size)
        {
            return Err(-22);
        }
        Ok(Self { plan, test })
    }

    fn bind(&self, lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<Bound, i32> {
        if !guard.matches_gpu(lease) || lease.identity()? != (0x13, 4) || lease.device()? != 0x1bb3
        {
            return Err(-19);
        }
        if guard.p4_bar2().is_some() {
            return Err(-16);
        }
        let key = gpu_registry::key_for(lease)?;
        let generation = NEXT_BINDING
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| -75)?;
        let end = u32::try_from(self.plan.page_levels_va()).map_err(|_| -22)?;
        with_io(lease, guard, true, |io| {
            if io.registers.read(bar2_setup::BAR2_BLOCK)? & bar2_setup::BAR2_VIRTUAL != 0 {
                return Err(-16);
            }
            let saved_window = io.registers.read(PRAMIN_WINDOW_REGISTER)?;
            if saved_window == u32::MAX {
                return Err(-19);
            }
            let storage = NonNull::new(unsafe { nv_rs_uvm_kvzalloc(mem::size_of::<Space>()) })
                .ok_or(-12)?
                .cast::<Space>();
            unsafe {
                storage.as_ptr().write(Space {
                    generation,
                    plan: self.plan,
                    aperture: Aperture {
                        end,
                        ranges: KernelVec::new(),
                    },
                    fifo_published: false,
                    fifo: None,
                    bar1: None,
                    heap: None,
                    window: pramin::Window::new(),
                    saved_window,
                    state: State::WindowOnly,
                });
                io.registers.set_p4_bar2(Some(P4Bar2Owner {
                    storage: storage.cast(),
                    close_removed: Space::close_removed,
                }));
            }
            let space = unsafe { &mut *storage.as_ptr() };
            if let Err(setup) = space.initialize(io) {
                close_locked(io, storage)?;
                return Err(setup);
            }
            Ok(Bound {
                generation,
                storage: Some(storage),
                key,
                test: self.test,
            })
        })
    }
}

fn bus_errno(error: bar2_setup::Error) -> i32 {
    match error {
        bar2_setup::Error::Register(s)
        | bar2_setup::Error::Wait(_, s)
        | bar2_setup::Error::Cache(s) => status_errno(s),
        bar2_setup::Error::Timeout(_) => -110,
        _ => -5,
    }
}
fn close_locked(io: &mut Io<'_, '_>, storage: NonNull<Space>) -> Result<(), i32> {
    let space = unsafe { &mut *storage.as_ptr() };
    if space.fifo_published {
        return Err(-16);
    }
    if let Some(child) = &mut space.bar1 {
        if let Some(heap) = &mut space.heap {
            child.fifo_pre_unload(io, &space.plan, &mut space.aperture, heap.get())?;
            child.bus_pre_unload(io, &space.plan, &mut space.aperture, heap.get())?;
        } else {
            child.release_init_locked(&mut space.aperture)?;
        }
        space.bar1 = None;
    }
    if let Some(fifo) = &mut space.fifo {
        fifo.close()?;
        space.fifo = None;
    }
    if !space.aperture.empty() {
        return Err(-16);
    }
    if matches!(space.state, State::BindAttempted | State::Ready) {
        bar2_setup::teardown_owned(io, &mut space.window, &space.plan).map_err(bus_errno)?;
        space.state = State::RestoreWindow;
    }
    io.registers
        .write(PRAMIN_WINDOW_REGISTER, space.saved_window)?;
    let window = io.registers.read(PRAMIN_WINDOW_REGISTER)?;
    if window == u32::MAX || (window ^ space.saved_window) & 0x03ff_ffff != 0 {
        return Err(-5);
    }
    unsafe {
        io.registers.set_p4_bar2(None);
        Space::release(storage, io.registers.pci_token());
    }
    Ok(())
}
/// The adapter calls this after its hardware children have retired, including
/// an abort which consumed the ready handle before publishing an RM runtime.
pub(crate) fn close_retained(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    if !guard.matches_gpu(lease) {
        return Err(-19);
    }
    let Some(storage) = guard.p4_bar2() else {
        return Ok(());
    };
    with_io(lease, guard, false, |io| close_locked(io, storage.cast()))
}
impl Bound {
    pub(crate) fn test_page(&self) -> placement::Allocation {
        self.test
    }
    pub(crate) fn lease(&self) -> Result<GpuLease, i32> {
        unsafe { gpu_registry::acquire(self.key) }
    }

    fn ready(&self, lease: &GpuLease, guard: &LockedGpuRegisters) -> Result<NonNull<Space>, i32> {
        let storage = self.storage.ok_or(-19)?;
        if !guard.matches_gpu(lease)
            || guard.p4_bar2() != Some(storage.cast())
            || unsafe { storage.as_ref().generation } != self.generation
        {
            return Err(-19);
        }
        if unsafe { storage.as_ref().state != State::Ready } {
            return Err(-16);
        }
        Ok(storage)
    }

    pub(crate) fn init_bar1(
        &mut self,
        lease: &GpuLease,
        guard: &mut LockedGpuRegisters,
        registry_mb: Option<u32>,
        mailbox: bool,
        heap: &mut placement::InternalHeap<8>,
    ) -> Result<(), i32> {
        let mut storage = self.ready(lease, guard)?;
        let space = unsafe { storage.as_mut() };
        if space.bar1.is_some() {
            return Err(-16);
        }
        let owner =
            super::p4_bar1::Owner::new(guard.pci_token(), &space.plan, registry_mb, mailbox)?;
        let child = space.bar1.insert(owner);
        // InitLocked zeroes the fixed instance block. The BAR2 alias survives a failed write.
        with_io(lease, guard, false, |io| {
            child.init_locked(io, &space.plan, &mut space.aperture, heap)
        })
    }

    pub(crate) fn init_fifo(
        &mut self,
        lease: &GpuLease,
        guard: &mut LockedGpuRegisters,
        heap: &mut placement::InternalHeap<8>,
        aperture: nv_rs_core::mmu::ramin::Aperture,
        limit: Option<u32>,
    ) -> Result<(u32, nv_rs_core::gpu::gp104_nonstall::Sources), i32> {
        let mut storage = self.ready(lease, guard)?;
        let space = unsafe { storage.as_mut() };
        if space.fifo.is_some() {
            return Err(-16);
        }
        let fifo = crate::p4_fifo::Fifo::discover(lease, guard, aperture, limit)?;
        let fifo = space.fifo.insert(fifo);
        fifo.reserve(lease.pci_token(), heap)?;
        Ok((fifo.channels, fifo.notifications()?))
    }

    pub(crate) fn adopt_heap(
        &mut self,
        lease: &GpuLease,
        guard: &mut LockedGpuRegisters,
        heap: crate::p4_framebuffer::Heap,
    ) -> Result<(), i32> {
        let mut storage = self.ready(lease, guard)?;
        let space = unsafe { storage.as_mut() };
        if space.heap.is_some() {
            return Err(-16);
        }
        space.heap = Some(heap);
        Ok(())
    }

    pub(crate) fn post_load(
        &mut self,
        lease: &GpuLease,
        guard: &mut LockedGpuRegisters,
        channels: u32,
    ) -> Result<super::p4_bar1::Binding, i32> {
        let mut storage = self.ready(lease, guard)?;
        let space = unsafe { storage.as_mut() };
        let child = space.bar1.as_mut().ok_or(-19)?;
        let heap = space.heap.as_mut().ok_or(-19)?.get();
        with_io(lease, guard, false, |io| {
            child.bus_post_load(io, &space.plan, &mut space.aperture, heap)?;
            child.fifo_post_load(io, &space.plan, &mut space.aperture, heap, channels)
        })
    }

    fn with_space<R>(&mut self, body: impl FnOnce(&mut Space) -> R) -> Result<R, i32> {
        let lease = self.lease()?;
        let guard = unsafe { lease.lock_register_io() }?;
        let mut storage = self.ready(&lease, &guard)?;
        Ok(body(unsafe { storage.as_mut() }))
    }

    pub(crate) fn set_fifo_published(&mut self, published: bool) -> Result<(), i32> {
        self.with_space(|space| space.fifo_published = published)
    }

    pub(crate) fn allocate(
        &mut self,
        request: placement::Request,
    ) -> Option<placement::Allocation> {
        self.with_space(|space| space.heap.as_mut()?.get().allocate(request).ok())
            .ok()?
    }

    pub(crate) fn release_allocation(
        &mut self,
        allocation: placement::Allocation,
    ) -> Result<(), i32> {
        self.with_space(|space| {
            space
                .heap
                .as_mut()
                .ok_or(-19)?
                .get()
                .release(allocation)
                .map_err(|_| -22)
        })?
    }

    pub(crate) fn close(
        &mut self,
        lease: &GpuLease,
        guard: &mut LockedGpuRegisters,
    ) -> Result<(), i32> {
        let Some(storage) = self.storage else {
            return Ok(());
        };
        if !guard.matches_gpu(lease)
            || guard.p4_bar2() != Some(storage.cast())
            || unsafe { storage.as_ref().generation } != self.generation
        {
            return Err(-19);
        }
        with_io(lease, guard, false, |io| close_locked(io, storage))?;
        self.storage = None;
        Ok(())
    }
}
struct WaitDiagnostics(*mut c_void);
impl WaitDiagnostics {
    fn unavailable<T>(&self, note: u32, value: u32) -> Result<T, NvStatus> {
        unsafe { nv_rs_bringup_note(self.0, note, value) };
        Err(NvStatus::NOT_SUPPORTED)
    }
}
impl Diagnostics for WaitDiagnostics {
    fn print_node(&mut self, node: &thread_timeout::Node) -> Result<(), NvStatus> {
        self.unavailable(0x4232_0060, node.flags)
    }
    fn configured_timeout(&mut self, ms: u64) -> Result<(), NvStatus> {
        unsafe { nv_rs_bringup_note(self.0, 0x4232_0031, ms as u32) };
        Ok(())
    }
    fn assert_timeout(&mut self) -> Result<(), NvStatus> {
        self.unavailable(0x4232_0061, 0)
    }
    fn log_yield(&mut self) -> Result<(), NvStatus> {
        unsafe { nv_rs_bringup_note(self.0, 0x4232_0032, 0) };
        Ok(())
    }
}

struct Timing<'a, 'thread> {
    current: &'a mut Entry<'thread>,
    gpu: thread_timeout::Gpu,
    state: timeout::GpuState,
    services: ThreadServices<WaitDiagnostics>,
}
impl timeout::Io for Timing<'_, '_> {
    fn monotonic_ns(&mut self) -> Result<u64, NvStatus> {
        Ok(LinuxClock.monotonic_ns())
    }
    fn tick_resolution_ns(&mut self) -> Result<u64, NvStatus> {
        Ok(LinuxClock.tick_resolution_ns())
    }
    fn gpu_state(&mut self, gpu: timeout::GpuId) -> Result<timeout::GpuState, NvStatus> {
        if gpu != self.gpu.id {
            return Err(timeout::INVALID_STATE);
        }
        Ok(self.state)
    }
    fn timer_candidates(
        &mut self,
        gpu: timeout::GpuId,
    ) -> Result<timeout::TimerCandidates, NvStatus> {
        self.services.diagnostics.unavailable(0x4232_0062, gpu.0)
    }
    fn gpu_time_ns(&mut self, gpu: timeout::GpuId) -> Result<u64, NvStatus> {
        self.services.diagnostics.unavailable(0x4232_0063, gpu.0)
    }
    fn gpu_delay_ns(&mut self, _: timeout::GpuId, ns: u64) -> Result<(), NvStatus> {
        self.services
            .diagnostics
            .unavailable(0x4232_0064, ns as u32)
    }
    fn os_delay_us(&mut self, duration: u32) -> Result<(), NvStatus> {
        LinuxScheduling.delay_us(duration).map(|_| ())
    }
    fn yield_cpu(&mut self, gpu: Option<timeout::GpuId>, quiet: bool) -> Result<(), NvStatus> {
        if gpu != Some(self.gpu.id) {
            return Err(timeout::INVALID_STATE);
        }
        self.current.yield_cpu(&mut self.services, quiet)
    }
    fn thread_timeout(&mut self, gpu: Option<timeout::GpuId>) -> Result<NvStatus, NvStatus> {
        if gpu != Some(self.gpu.id) {
            return Err(timeout::INVALID_STATE);
        }
        self.current
            .check_timeout(&mut self.services, Some(self.gpu), None)
    }
    fn journal_timeout(&mut self, gpu: Option<timeout::GpuId>, line: u32) -> Result<(), NvStatus> {
        if gpu != Some(self.gpu.id) {
            return Err(timeout::INVALID_STATE);
        }
        unsafe { nv_rs_bringup_note(self.services.diagnostics.0, 0x4232_0030, line) };
        Ok(())
    }
    fn log_gpu_deadline(&mut self, current: u64, deadline: u64) -> Result<(), NvStatus> {
        self.services
            .diagnostics
            .unavailable(0x4232_0065, current.wrapping_sub(deadline) as u32)
    }
}

/// The caller keeps one timeout across all register or aperture accesses of a poll.
pub(crate) struct Io<'a, 'thread> {
    registers: &'a mut LockedGpuRegisters,
    timing: Timing<'a, 'thread>,
    data: timeout::Data,
    token: Option<timeout::Token>,
}
impl Io<'_, '_> {
    pub(crate) fn pci_token(&self) -> *mut c_void {
        self.registers.pci_token()
    }
    pub(crate) fn start_timeout(&mut self, duration_us: u32, flags: u32) -> Result<(), NvStatus> {
        self.token = None;
        self.token = Some(timeout::Token::start(
            &mut self.timing,
            &self.data,
            duration_us,
            flags,
        )?);
        Ok(())
    }
    pub(crate) fn check_timeout(&mut self, line: u32) -> Result<NvStatus, NvStatus> {
        self.token
            .as_mut()
            .ok_or(timeout::INVALID_STATE)?
            .check(&mut self.timing, &self.data, line)
    }
}
/// Encoder reset uses the same live thread/GPU timeout as BAR2. The caller
/// owns the register guard for this phase only, outside framebuffer allocation.
pub(crate) fn reset_encoder(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    registers: nv_rs_core::gpu::gp104_nvenc::EngineRegisters,
    reset_bit: u8,
    needs_stop: &mut bool,
) -> Result<u8, NvStatus> {
    // The signed graphics route has no Bound aperture to prepare this
    // timer. with_io's initial configuration is idempotent.
    with_io(lease, guard, true, |io| {
        let (gpu_de0, skip_scrub) = unsafe {
            device_software::with(lease, io.registers, |view| {
                view.parent.with_image(|image| {
                    let gpu_de0 = u32::from_le_bytes(image[0xde0..0xde4].try_into().unwrap());
                    let skip_scrub = [0x917, 0x918, 0x919, 0x926]
                        .iter()
                        .any(|&offset| image[offset] != 0);
                    (gpu_de0, skip_scrub)
                })
            })
        }
        .map_err(|error| error.kernel)??;
        // Only this call can change the Falcon state. Earlier setup failures
        // leave no hardware to stop. A partially completed reset must be retired.
        *needs_stop = true;
        Ok(registers.reset_for_boot(&mut EncoderReset(io), reset_bit, gpu_de0, skip_scrub))
    })
    .map_err(|_| timeout::INVALID_STATE)?
}

pub(crate) fn stop_encoder(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    registers: nv_rs_core::gpu::gp104_nvenc::EngineRegisters,
    reset_bit: u8,
) -> Result<(), NvStatus> {
    with_io(lease, guard, false, |io| {
        Ok(registers.hold_reset(&mut EncoderReset(io), reset_bit))
    })
    .map_err(|_| timeout::INVALID_STATE)?
}

struct EncoderReset<'a, 'gpu, 'thread>(&'a mut Io<'gpu, 'thread>);

impl RegisterIo for EncoderReset<'_, '_, '_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.registers.read32(offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.registers.write32(offset, value)
    }
}

impl nv_rs_core::gpu::gp104_nvenc::ResetIo for EncoderReset<'_, '_, '_> {
    fn delay_us(&mut self, usec: u32) {
        unsafe extern "C" {
            fn nv_rs_os_busy_us(microseconds: u32);
        }
        unsafe { nv_rs_os_busy_us(usec) };
    }

    fn scrub_timeout_start(&mut self) -> Result<(), NvStatus> {
        self.0.start_timeout(0, 0)
    }

    fn scrub_timeout_check(&mut self, line: u32) -> Result<NvStatus, NvStatus> {
        self.0.check_timeout(line)
    }
}

impl bar2_setup::Io for Io<'_, '_> {
    const CONTINUE_BUS_DIAGNOSTICS: bool = true;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.registers.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut value = 0;
        match unsafe {
            nv_rs_pci_bar2_read32(self.registers.pci_token(), offset.into(), &mut value)
        } {
            0 => Ok(value),
            _ => Err(timeout::INVALID_STATE),
        }
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        match unsafe { nv_rs_pci_bar2_write32(self.registers.pci_token(), offset.into(), value) } {
            0 => Ok(()),
            _ => Err(timeout::INVALID_STATE),
        }
    }
    fn write_combine_flush(&mut self) {
        crate::pci::flush_write_combining();
    }
    fn timeout_start(&mut self, wait: bar2_setup::Wait) -> Result<(), NvStatus> {
        use bar2_setup::Wait;
        let flags = match wait {
            Wait::Bind => 0,
            Wait::Flush => {
                let _ = self
                    .timing
                    .current
                    .reset_timeout(&mut self.timing.services)?;
                0
            }
            Wait::InvalidateQueue => {
                timeout::DEFAULT | timeout::BYPASS_THREAD_STATE | timeout::BYPASS_CPU_YIELD
            }
            Wait::InvalidateAck => return Err(timeout::INVALID_STATE),
        };
        self.start_timeout(0, flags)
    }
    fn timeout_check(&mut self, wait: bar2_setup::Wait) -> Result<NvStatus, NvStatus> {
        self.check_timeout(wait.line())
    }
    fn l2_invalidate_evict(&mut self, flags: u32) -> Result<(), NvStatus> {
        if flags != bar2_setup::L2_FLAGS {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        bar2_setup::gp104_first_open_cache(self)
    }
}
impl bar2_setup::Gp104CacheIo for Io<'_, '_> {
    fn l2_timeout_start(&mut self) -> Result<(), NvStatus> {
        self.start_timeout(0, 0)
    }
    fn l2_timeout_check(&mut self, line: u32) -> Result<NvStatus, NvStatus> {
        self.check_timeout(line)
    }
}

fn with_io<R>(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    initialize: bool,
    body: impl FnOnce(&mut Io<'_, '_>) -> Result<R, i32>,
) -> Result<R, i32> {
    runtime_threads::with(|registry| {
        let mut services = ThreadServices::new(UnavailableDiagnostics);
        let mut current = unsafe {
            registry.enter(
                if initialize {
                    thread_timeout::NODE_DEVICE_INIT
                } else {
                    0
                },
                nv_rs_gpu_first_open as *const () as u64,
                &mut services,
            )
        }
        .map_err(status_errno)?
        .ok_or(-95)?;
        if initialize {
            unsafe { device_software::prepare(lease, guard) }.map_err(|error| error.kernel)?;
            unsafe {
                configure_timeout_with(lease, guard, |owner, view| {
                    if !core::ptr::eq(owner, current.registry()) {
                        return Err(-19);
                    }
                    initialize_timeout(view, &mut current, &mut services)
                })
            }?;
        }
        let (data, gpu, state) = unsafe {
            device_software::with(lease, guard, |mut view| {
                let data = view
                    .with_timeout_data(|data| timeout::Data {
                        default_us: data.default_us,
                        default_flags: data.default_flags,
                        gpu: data.gpu,
                    })
                    .map_err(|_| -95)?;
                let state = view.parent.timeout_gpu_state()?;
                let gpu = thread_timeout::Gpu {
                    id: data.gpu.ok_or(-95)?,
                    instance: view.parent.timeout_fields()?.instance,
                    attached_915: state.attached_915,
                    reset_918: state.reset_918 as u8,
                };
                Ok::<_, i32>((data, gpu, state))
            })
        }
        .map_err(|error| error.kernel)??;
        let timing = Timing {
            current: &mut current,
            gpu,
            state,
            services: ThreadServices::new(WaitDiagnostics(guard.pci_token())),
        };
        body(&mut Io {
            registers: guard,
            timing,
            data,
            token: None,
        })
    })?
}
