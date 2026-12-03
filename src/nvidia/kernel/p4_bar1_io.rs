//! GP104 BAR1 page-level and BAR2 aperture access under the device register guard.
use crate::adapter_start::p4_bar2;
use core::ffi::c_void;
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    mmu::{bar1_setup, bar2_setup, placement},
    rmapi::status,
};

const PAGE: u32 = 4096;
const FULL_LEVELS: usize = 3 + bar1_setup::DIRECTORIES + bar1_setup::TABLES;
// A pieces request asks for a fresh page even when the existing page has a free piece.
const LEVELS: usize = FULL_LEVELS + 2;
// The instance block, full levels and up to 16 separately mapped pieces.
const ALIASES: usize = 1 + FULL_LEVELS + 16;

unsafe extern "C" {
    fn nv_rs_pci_bar2_write64(pci: *mut c_void, offset: u64, value: u64) -> i32;
    fn nv_rs_pci_bar2_copy_to(pci: *mut c_void, offset: u64, src: *const u8, bytes: u32) -> i32;
    fn nv_rs_pci_bar2_fill(pci: *mut c_void, offset: u64, value: u8, bytes: u32) -> i32;
}

/// Each token is recorded before its address is returned to the walker.
/// Zero-initialized storage has no owned pages or aliases.
pub(crate) struct Pages {
    pub(crate) bind_attempted: bool,
    levels: [placement::Allocation; LEVELS],
    // Page-aligned BAR2 offsets with bit 0 set, including offset zero.
    aliases: [u32; ALIASES],
}

impl Pages {
    pub(crate) fn release_aliases(
        &mut self,
        aperture: &mut p4_bar2::Aperture,
    ) -> Result<(), NvStatus> {
        for entry in &mut self.aliases {
            if *entry != 0 {
                aperture.release(*entry & !1, PAGE)?;
                *entry = 0;
            }
        }
        Ok(())
    }

    /// Only after hardware has been detached. Includes the instance-block alias
    /// kept by Space::destroy and callbacks interrupted before Space recorded a level.
    pub(crate) fn release_after_unbind(
        &mut self,
        aperture: &mut p4_bar2::Aperture,
        heap: &mut placement::InternalHeap<8>,
    ) -> Result<(), NvStatus> {
        self.release_aliases(aperture)?;
        // A full heap free-range table may need an adjacent page returned
        // before it can accept a disjoint page.
        loop {
            let mut released = false;
            let mut deferred = false;
            for entry in &mut self.levels {
                if entry.bytes != 0 {
                    match heap.release(*entry) {
                        Ok(()) => {
                            entry.bytes = 0;
                            released = true;
                        }
                        Err(placement::Error::Capacity) => deferred = true,
                        Err(_) => return Err(status::INVALID_STATE),
                    }
                }
            }
            if !deferred {
                return Ok(());
            }
            if !released {
                return Err(status::NO_MEMORY);
            }
        }
    }
}

pub(crate) struct Access<'a, 'guard, 'thread> {
    io: &'a mut p4_bar2::Io<'guard, 'thread>,
    aperture: &'a mut p4_bar2::Aperture,
    heap: &'a mut placement::InternalHeap<8>,
    pages: &'a mut Pages,
}

impl<'a, 'guard, 'thread> Access<'a, 'guard, 'thread> {
    pub(crate) fn new(
        io: &'a mut p4_bar2::Io<'guard, 'thread>,
        aperture: &'a mut p4_bar2::Aperture,
        heap: &'a mut placement::InternalHeap<8>,
        pages: &'a mut Pages,
    ) -> Self {
        Self {
            io,
            aperture,
            heap,
            pages,
        }
    }
}

impl bar2_setup::Io for Access<'_, '_, '_> {
    const CONTINUE_BUS_DIAGNOSTICS: bool = true;
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.io.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if offset == bar1_setup::BAR1_BLOCK && value & (1 << 31) != 0 {
            // A failed transport can still have delivered the bind.
            self.pages.bind_attempted = true;
        }
        self.io.write32(offset, value)
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.io.bar2_read32(offset)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.io.bar2_write32(offset, value)
    }
    fn write_combine_flush(&mut self) {
        self.io.write_combine_flush()
    }
    fn timeout_start(&mut self, wait: bar2_setup::Wait) -> Result<(), NvStatus> {
        self.io.timeout_start(wait)
    }
    fn timeout_check(&mut self, wait: bar2_setup::Wait) -> Result<NvStatus, NvStatus> {
        self.io.timeout_check(wait)
    }
    fn l2_invalidate_evict(&mut self, flags: u32) -> Result<(), NvStatus> {
        self.io.l2_invalidate_evict(flags)
    }
}

fn mmio_result(error: i32) -> Result<(), NvStatus> {
    if error == 0 {
        Ok(())
    } else {
        Err(status::INVALID_STATE)
    }
}

impl bar1_setup::Io for Access<'_, '_, '_> {
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        let count = u32::try_from(bytes.len()).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        mmio_result(unsafe {
            nv_rs_pci_bar2_copy_to(self.io.pci_token(), offset.into(), bytes.as_ptr(), count)
        })
    }
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus> {
        mmio_result(unsafe {
            nv_rs_pci_bar2_fill(self.io.pci_token(), offset.into(), value, bytes)
        })
    }
    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus> {
        mmio_result(unsafe { nv_rs_pci_bar2_write64(self.io.pci_token(), offset.into(), value) })
    }
    fn allocate_level(
        &mut self,
        kind: bar1_setup::LevelRequest,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        let slot = self
            .pages
            .levels
            .iter_mut()
            .find(|entry| entry.bytes == 0)
            .ok_or(status::INVALID_STATE)?;
        let mut request = placement::PAGE_LEVEL_REQUEST;
        if kind == bar1_setup::LevelRequest::Pieces {
            request.alignment = 0x100;
        }
        match self.heap.allocate(request) {
            Ok(allocation) => {
                *slot = allocation;
                Ok(Ok(allocation.address))
            }
            Err(placement::Error::NoSpace | placement::Error::Capacity) => {
                Ok(Err(status::NO_MEMORY))
            }
            Err(placement::Error::Status(code)) => Ok(Err(NvStatus(code))),
            Err(_) => Err(status::INVALID_STATE),
        }
    }
    fn release_level(&mut self, address: u64) -> Result<(), NvStatus> {
        let entry = self
            .pages
            .levels
            .iter_mut()
            .find(|entry| entry.bytes != 0 && entry.address == address)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        self.heap
            .release(*entry)
            .map_err(|_| status::INVALID_STATE)?;
        entry.bytes = 0;
        Ok(())
    }
    fn bar2_place(&mut self, bytes: u32) -> Result<u32, NvStatus> {
        if bytes != PAGE {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let entry = self
            .pages
            .aliases
            .iter_mut()
            .find(|entry| **entry == 0)
            .ok_or(status::INVALID_STATE)?;
        let offset = self.aperture.reserve(bytes, PAGE)?;
        *entry = offset | 1;
        Ok(offset)
    }
    fn bar2_drop(&mut self, offset: u32, bytes: u32) -> Result<(), NvStatus> {
        if bytes != PAGE || offset & (PAGE - 1) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let entry = self
            .pages
            .aliases
            .iter_mut()
            .find(|entry| **entry == (offset | 1))
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        self.aperture.release(offset, bytes)?;
        *entry = 0;
        Ok(())
    }
    fn bind_timeout_start(&mut self) -> Result<(), NvStatus> {
        self.io.start_timeout(0, 0)
    }
    fn bind_timeout_check(&mut self) -> Result<NvStatus, NvStatus> {
        self.io.check_timeout(bar1_setup::BIND_LINE)
    }
}
