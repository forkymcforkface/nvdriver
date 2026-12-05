//! The KernelBus BAR1 space retained from InitLocked through PreUnload.
use crate::{
    adapter_start::p4_bar2,
    nvdec_bringup::Storage,
    p4_bar1_io::{Access, Pages},
};
use core::{ffi::c_void, mem};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    fifo::{load, USERD_BYTES},
    mmu::{
        bar1_setup as bar1,
        bar2_setup::{self, Io as _},
        placement,
    },
};

unsafe extern "C" {
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
}

type Heap = placement::InternalHeap<8>;

#[derive(Clone, Copy)]
pub(crate) struct Binding {
    pub(crate) data: placement::Allocation,
    pub(crate) block: u32,
    pub(crate) userd: u32,
}

pub(crate) struct Owner(Storage);

// Zero is the empty representation of Space, Pages, allocations and the flags.
struct State {
    space: bar1::Space,
    pages: Pages,
    data: placement::Allocation,
    va: u64,
    mapped: bool,
    map_pending: bool,
    cpu: bool,
    programmed: bool,
}

impl Owner {
    pub(crate) fn new(
        pci: *mut c_void,
        plan: &bar2_setup::Plan,
        registry_mb: Option<u32>,
        mailbox: bool,
    ) -> Result<Self, i32> {
        let mut bytes = 0;
        let errno = unsafe { nv_rs_pci_bar1_bytes(pci, &mut bytes) };
        if errno != 0 {
            return Err(errno);
        }
        let mut owner = Self(Storage::zeroed(mem::size_of::<State>()).ok_or(-12)?);
        if !owner.0.aligned_for::<State>() {
            return Err(-22);
        }
        owner
            .state()
            .space
            .set_inputs(bar1::Inputs {
                aperture: bar1::aperture_bytes(bytes, registry_mb),
                instance_block: plan.bar1_instance_block(),
                mailbox,
                invalidate_membar: bar1::InvalidateMembar::Gp104,
            })
            .map_err(super::status_errno)?;
        Ok(owner)
    }

    fn state(&mut self) -> &mut State {
        // The enclosing per-GPU BAR2 owner serializes access and retains storage.
        unsafe { self.0.pointer.cast::<State>().as_mut() }
    }

    pub(crate) fn init_locked(
        &mut self,
        io: &mut p4_bar2::Io<'_, '_>,
        plan: &bar2_setup::Plan,
        va: &mut p4_bar2::Aperture,
        heap: &mut Heap,
    ) -> Result<(), i32> {
        let s = self.state();
        let mut access = Access::new(io, va, heap, &mut s.pages);
        s.space
            .instance_block_zero(&mut access, plan)
            .map_err(super::status_errno)
    }

    // InitLocked can acquire only the fixed instance block's BAR2 alias.
    pub(crate) fn release_init_locked(&mut self, va: &mut p4_bar2::Aperture) -> Result<(), i32> {
        self.state()
            .pages
            .release_aliases(va)
            .map_err(super::status_errno)
    }

    pub(crate) fn bus_post_load(
        &mut self,
        io: &mut p4_bar2::Io<'_, '_>,
        plan: &bar2_setup::Plan,
        va: &mut p4_bar2::Aperture,
        heap: &mut Heap,
    ) -> Result<(), i32> {
        let s = self.state();
        let mut access = Access::new(io, va, heap, &mut s.pages);
        let status = s
            .space
            .init(&mut access, plan)
            .map_err(super::status_errno)?;
        if status != NvStatus::OK {
            return Err(super::status_errno(status));
        }
        Ok(())
    }

    pub(crate) fn fifo_post_load(
        &mut self,
        io: &mut p4_bar2::Io<'_, '_>,
        plan: &bar2_setup::Plan,
        va: &mut p4_bar2::Aperture,
        heap: &mut Heap,
        channels: u32,
    ) -> Result<Binding, i32> {
        let s = self.state();
        if !s.space.is_bound() || s.data.bytes != 0 {
            return Err(-16);
        }
        s.data = heap
            .allocate(placement::Request {
                size: u64::from(channels) * USERD_BYTES as u64,
                alignment: USERD_BYTES as u64,
                small_pages: false,
            })
            .map_err(|_| -12)?;
        let mut access = Access::new(io, va, heap, &mut s.pages);
        s.map_pending = true;
        let result = s
            .space
            .map(
                &mut access,
                plan,
                bar1::Mapping {
                    address: s.data.address,
                    bytes: s.data.bytes,
                    page: bar1::PageSize::Small,
                    downward: true,
                    read_only: false,
                },
            )
            .map_err(super::status_errno)?;
        s.va = match result {
            Ok(va) => va,
            Err(status) => {
                s.map_pending = s.space.usable().is_err();
                return Err(super::status_errno(status));
            }
        };
        s.mapped = true;
        s.map_pending = false;
        let errno = unsafe { nv_rs_pci_bar1_map(io.pci_token(), s.va, s.data.bytes) };
        if errno != 0 {
            return Err(errno);
        }
        s.cpu = true;
        // A failed transport or readback leaves register ownership uncertain.
        s.programmed = true;
        let block = bar1::bind_word(plan.bar1_instance_block());
        let userd = (1 << 28) | ((s.va >> 12) as u32 & 0x0fff_ffff);
        io.write32(load::BAR1_USERD_BASE, userd)
            .map_err(super::status_errno)?;
        if io.read32(bar1::BAR1_BLOCK).map_err(super::status_errno)? != block
            || io
                .read32(load::BAR1_USERD_BASE)
                .map_err(super::status_errno)?
                != userd
        {
            return Err(-5);
        }
        Ok(Binding {
            data: s.data,
            block,
            userd,
        })
    }

    // Caller revoked userspace mappings and stopped engines that can consume USERD.
    pub(crate) fn fifo_pre_unload(
        &mut self,
        io: &mut p4_bar2::Io<'_, '_>,
        plan: &bar2_setup::Plan,
        va: &mut p4_bar2::Aperture,
        heap: &mut Heap,
    ) -> Result<(), i32> {
        let s = self.state();
        if s.programmed {
            let expected = (1 << 28) | ((s.va >> 12) as u32 & 0x0fff_ffff);
            match io
                .read32(load::BAR1_USERD_BASE)
                .map_err(super::status_errno)?
            {
                0 => {}
                current if current == expected => {
                    io.write32(load::BAR1_USERD_BASE, 0)
                        .map_err(super::status_errno)?;
                    if io
                        .read32(load::BAR1_USERD_BASE)
                        .map_err(super::status_errno)?
                        != 0
                    {
                        return Err(-5);
                    }
                }
                _ => return Err(-16),
            }
            s.programmed = false;
        }
        if s.cpu {
            unsafe { nv_rs_pci_bar1_unmap(io.pci_token()) };
            s.cpu = false;
        }
        if s.map_pending {
            return Err(-5);
        }
        if s.mapped {
            let mut access = Access::new(io, va, heap, &mut s.pages);
            let status = s
                .space
                .unmap(&mut access, plan, s.va)
                .map_err(super::status_errno)?;
            if status != NvStatus::OK {
                return Err(super::status_errno(status));
            }
            s.mapped = false;
        }
        if s.data.bytes != 0 {
            heap.release(s.data).map_err(|_| -5)?;
            s.data.bytes = 0;
        }
        Ok(())
    }

    pub(crate) fn bus_pre_unload(
        &mut self,
        io: &mut p4_bar2::Io<'_, '_>,
        plan: &bar2_setup::Plan,
        va: &mut p4_bar2::Aperture,
        heap: &mut Heap,
    ) -> Result<(), i32> {
        let s = self.state();
        if s.map_pending || s.mapped || s.programmed || s.cpu || s.data.bytes != 0 {
            return Err(-16);
        }
        let mut bound = false;
        if s.pages.bind_attempted {
            let current = io.read32(bar1::BAR1_BLOCK).map_err(super::status_errno)?;
            if current == u32::MAX || current >> 20 == 0xbad {
                return Err(-5);
            }
            bound = current & (1 << 31) != 0;
            if bound && current != bar1::bind_word(plan.bar1_instance_block()) {
                return Err(-16);
            }
        }
        let mut access = Access::new(io, va, heap, &mut s.pages);
        if s.space.root().is_some() {
            s.space
                .destroy(&mut access, plan)
                .map_err(super::status_errno)?;
        }
        if bound {
            bar1::unbind(&mut access).map_err(super::status_errno)?;
            let current = access
                .read32(bar1::BAR1_BLOCK)
                .map_err(super::status_errno)?;
            if current == u32::MAX || current >> 20 == 0xbad || current & (1 << 31) != 0 {
                return Err(-5);
            }
        }
        s.space.unbound();
        s.pages
            .release_after_unbind(va, heap)
            .map_err(super::status_errno)
    }

    // Linux has drained DMA and removed the device. Release only its kernel CPU alias.
    pub(crate) fn removed(&mut self, pci: *mut c_void) {
        if self.state().cpu {
            unsafe { nv_rs_pci_bar1_unmap(pci) };
            self.state().cpu = false;
        }
    }
}
