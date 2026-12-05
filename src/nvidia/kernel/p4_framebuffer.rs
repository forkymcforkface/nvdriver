//! Per-physical-function framebuffer ownership established before publishing RM.
use crate::{
    adapter_start::p4_bar2::Bound,
    firmware_pack::LoadedPack,
    nvdec_bringup::Storage,
    p4_firmware::{Staged, WprInputs},
};
use nv_rs_core::{
    mmu::{gp106::gp104, placement, vram::Range},
    rmapi::memory::{Extent, VideoRegion},
};

pub(crate) struct Heap(Storage);

impl Heap {
    pub(crate) fn new() -> Result<Self, i32> {
        Storage::zeroed(core::mem::size_of::<placement::InternalHeap<8>>())
            .filter(|s| s.aligned_for::<placement::InternalHeap<8>>())
            .map(Self)
            .ok_or(-12)
    }

    pub(crate) fn get(&mut self) -> &mut placement::InternalHeap<8> {
        // Zero count and empty ranges are the empty heap until the layout initializes it.
        unsafe { self.0.pointer.cast::<placement::InternalHeap<8>>().as_mut() }
    }
}

pub(crate) struct Framebuffer(Storage);

pub(crate) struct State {
    pub(crate) channels: u32,
    pub(crate) notifications: nv_rs_core::gpu::gp104_nonstall::Sources,
    pub(crate) userd: Option<crate::adapter_start::p4_bar1::Binding>,
    pub(crate) bar2: Bound,
    pub(crate) client: Option<VideoRegion>,
    pub(crate) protected: [Option<Extent>; 2],
    /// The signed-client image and the two reservations in this heap.
    pub(crate) firmware: Staged,
    pub(crate) pmu: placement::InitLockedPlacement,
}

impl core::ops::Deref for Framebuffer {
    type Target = State;
    fn deref(&self) -> &State {
        unsafe { self.0.pointer.cast::<State>().as_ref() }
    }
}
impl core::ops::DerefMut for Framebuffer {
    fn deref_mut(&mut self) -> &mut State {
        unsafe { self.0.pointer.cast::<State>().as_mut() }
    }
}
impl Drop for Framebuffer {
    fn drop(&mut self) {
        unsafe { self.0.pointer.cast::<State>().as_ptr().drop_in_place() };
    }
}

impl Framebuffer {
    /// Called outside the register lock in the adapter's process context.
    #[inline(never)]
    pub(crate) fn stage(
        layout: &gp104::Cold,
        heap: &mut placement::InternalHeap<8>,
        mut bound: Bound,
        pack: &LoadedPack,
        inputs: WprInputs,
        lease: &crate::gpu::GpuLease,
        channel_limit: Option<u32>,
    ) -> Result<(crate::gpu::LockedGpuRegisters, Self), i32> {
        let storage = Storage::zeroed(core::mem::size_of::<State>())
            .filter(|s| s.aligned_for::<State>())
            .ok_or(-12)?;
        // Only the original test-page transaction can construct Bound.
        heap.release(bound.test_page()).map_err(|_| -28)?;
        let firmware = Staged::new(pack, heap, inputs)?;
        let pmu = gp104::reserve_pmu(heap).map_err(|_| -28)?;
        let mut guard = unsafe { lease.lock_register_io() }?;
        let (channels, notifications) = bound.init_fifo(
            lease,
            &mut guard,
            heap,
            layout.runlist_aperture,
            channel_limit,
        )?;
        let state = storage.pointer.cast::<State>().as_ptr();
        // State owns both allocations in Staged. Install every field before a reference or
        // destructor can observe this storage. Allocation and staging have already succeeded.
        unsafe {
            core::ptr::addr_of_mut!((*state).channels).write(channels);
            core::ptr::addr_of_mut!((*state).notifications).write(notifications);
            core::ptr::addr_of_mut!((*state).bar2).write(bound);
            core::ptr::addr_of_mut!((*state).firmware).write(firmware);
            core::ptr::addr_of_mut!((*state).pmu).write(pmu);
            core::ptr::addr_of_mut!((*state).userd).write(None);
            core::ptr::addr_of_mut!((*state).client).write(layout.client.map(
                |Range { start, end }| VideoRegion {
                    base: start,
                    last: end - 1,
                },
            ));
            core::ptr::addr_of_mut!((*state).protected).write(layout.protected.map(|range| {
                range.map(|r| Extent {
                    base: r.start,
                    last: r.end - 1,
                })
            }));
        }
        Ok((guard, Self(storage)))
    }
}
