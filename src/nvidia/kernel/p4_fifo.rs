//! GP104 PFIFO InitLocked, owned by the same physical function as its BARs.
use crate::{
    device_software,
    gpu::{GpuLease, LockedGpuRegisters},
    nvdec_bringup::Storage,
};
use core::{
    ffi::c_void,
    mem::{size_of, MaybeUninit},
    ptr::NonNull,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    fifo::load,
    mmu::{
        engine_cache::EngineCache,
        engine_discovery::{Error as DiscoveryError, Topology},
        placement,
        ramin::Aperture,
    },
};

// The device-info array has 64 dwords and a trailing SOFTWARE record.
// RUNLIST is the four-bit field of the hardware enumeration record.
type Cache = EngineCache<65>;
type Owners = [MaybeUninit<Option<load::Owner>>; 16];

unsafe extern "C" {
    fn nv_rs_p4_host_runlist_alloc(
        pci: *mut c_void,
        size: u64,
        cache: u32,
        out: *mut Option<NonNull<c_void>>,
        dma: *mut u64,
    ) -> i32;
    fn nv_rs_p4_host_runlist_free(context: NonNull<c_void>) -> i32;
}

struct Tables {
    cache: Cache,
    owners: Owners,
    host: [Option<NonNull<c_void>>; 32],
}

pub(crate) struct Fifo {
    tables: Storage,
    pub(crate) channels: u32,
    pub(crate) pbdma_count: u8,
    pub(crate) runlists: usize,
    pub(crate) aperture: Aperture,
}

impl Fifo {
    #[inline(never)]
    pub(crate) fn discover(
        lease: &GpuLease,
        guard: &mut LockedGpuRegisters,
        aperture: Aperture,
        channel_limit: Option<u32>,
    ) -> Result<Self, i32> {
        let gpu = unsafe { device_software::with(lease, guard, |view| view.timeout_key()) }
            .map_err(|error| error.kernel)?;
        let tables = Storage::zeroed(size_of::<Tables>())
            .filter(|s| s.aligned_for::<Tables>())
            .ok_or(-12)?;
        let scratch = Storage::zeroed(size_of::<Topology>())
            .filter(|s| s.aligned_for::<Topology>())
            .ok_or(-12)?;
        // EngineCache accepts a zeroed allocation before adopt. The separate
        // MaybeUninit slots are written before borrowing any scheduler owner.
        let table = unsafe { tables.pointer.cast::<Tables>().as_mut() };
        let topology = unsafe { scratch.pointer.cast::<Topology>().as_mut() };
        let owner = table.cache.adopt(gpu).map_err(|_| -12)?;
        table
            .cache
            .discover_gp104(owner, guard, topology)
            .map_err(|failure| match failure.error {
                nv_rs_core::mmu::engine_cache::Error::Discovery(DiscoveryError::Backend(
                    status,
                )) => crate::adapter_start::status_errno(status),
                _ => -5,
            })?;
        let channels = nv_rs_core::fifo::init::read_capacity(guard, channel_limit)
            .map_err(crate::adapter_start::status_errno)?
            .channels;
        Ok(Self {
            tables,
            channels,
            pbdma_count: topology.pbdma_count,
            runlists: 0,
            aperture,
        })
    }

    pub(crate) fn notifications(&self) -> Result<nv_rs_core::gpu::gp104_nonstall::Sources, i32> {
        let table = unsafe { self.tables.pointer.cast::<Tables>().as_ref() };
        let cache = table.cache.published(table.cache.owner()).map_err(|_| -5)?;
        nv_rs_core::gpu::gp104_nonstall::Sources::from_fifo(&cache)
            .map_err(crate::adapter_start::status_errno)
    }

    /// Already attached to the generation-checked BAR2 Space. On a host
    /// allocation error its partially initialized Linux owner stays reachable.
    #[inline(never)]
    pub(crate) fn reserve(
        &mut self,
        pci: *mut c_void,
        heap: &mut placement::InternalHeap<8>,
    ) -> Result<(), i32> {
        let table = unsafe { self.tables.pointer.cast::<Tables>().as_mut() };
        let records = table
            .cache
            .published(table.cache.owner())
            .map_err(|_| -5)?
            .into_records();
        for slot in &mut table.owners {
            slot.write(None);
        }
        // Every slot now holds a valid Option and the table is exclusively owned.
        let owners = unsafe {
            core::slice::from_raw_parts_mut(table.owners.as_mut_ptr().cast(), table.owners.len())
        };
        let mut host = table.host.iter_mut();
        self.runlists = nv_rs_core::fifo::init::gp104_init_runlists(
            records,
            self.channels,
            owners,
            |request| {
                let cache = match self.aperture {
                    Aperture::Video => {
                        return heap
                            .allocate(request)
                            .map(|a| a.address)
                            .map_err(|_| NvStatus(0x51))
                    }
                    Aperture::SystemCoherent => 0,
                    Aperture::SystemNoncoherent => 1,
                };
                let slot = host.next().ok_or(NvStatus(0x40))?;
                let mut dma = 0;
                let code = unsafe {
                    nv_rs_p4_host_runlist_alloc(pci, request.size, cache, slot, &mut dma)
                };
                match code {
                    0 => Ok(dma),
                    -12 => Err(NvStatus(0x51)),
                    _ => Err(NvStatus(0x40)),
                }
            },
        )
        .map_err(crate::adapter_start::status_errno)?;
        // Framebuffer::stage alone owns this heap until adoption. A failed
        // first open discards it in full before any runlist is submitted.
        Ok(())
    }

    pub(crate) fn close(&mut self) -> Result<(), i32> {
        let table = unsafe { self.tables.pointer.cast::<Tables>().as_mut() };
        for slot in table.host.iter_mut().rev() {
            if let Some(context) = *slot {
                let code = unsafe { nv_rs_p4_host_runlist_free(context) };
                if code != 0 {
                    return Err(code);
                }
                *slot = None;
            }
        }
        Ok(())
    }
}
