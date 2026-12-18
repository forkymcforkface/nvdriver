//! Cold P4 framebuffer placement before RM publishes the physical heap.
use super::{
    gp104_cold_attribute_buffer_bytes, HeapSizes, HiddenConfig, Inputs, Layout, RegionPolicy,
};
use crate::gpu::{acr_wpr_region, gr_init, gr_level, registers::RegisterIo};
use crate::mmu::{placement as p, vram};
use crate::rmapi::status;
use core::mem::MaybeUninit;
use nv_rs_abi::NvStatus;

pub struct Cold {
    pub layout: Layout,
    pub client: Option<vram::Range>,
    pub dummy_page_bytes: u64,
    pub runlist_aperture: crate::mmu::ramin::Aperture,
    pub userd_aperture: crate::mmu::ramin::Aperture,
    pub protected: [Option<vram::Range>; 2],
}

/// FIFO USERD and replayable-fault placement on the posted P4 physical function.
pub struct InstanceLocations {
    pub runlist: crate::mmu::ramin::Aperture,
    pub userd: crate::mmu::ramin::Aperture,
    pub replayable_fault_in_video: bool,
    /// GPU+0x5308[23:22]. Zero preserves the Falcon placement defaults.
    pub falcon_instance: u8,
}

/// Resolve the fields used by KernelFifo and KernelGmmu from _nv030827rm.
pub fn instance_locations(mut registry: impl FnMut(&[u8]) -> Option<u32>) -> InstanceLocations {
    let mut first = registry(b"RMInstLoc").unwrap_or(0);
    let mut second = registry(b"RMInstLoc2").unwrap_or(0);
    let mut third = registry(b"RMInstLoc3").unwrap_or(0);
    let mut fourth = registry(b"RMInstLoc4").unwrap_or(0);
    if first | second | third | fourth == 0 {
        first = 0x3003_3030;
        third = 0x00c0_0000;
    } else if let Some(placement) = registry(b"GlobalSurfaceOverrides").filter(|v| v & 8 != 0) {
        first = (placement & 3) * 0x5555_5555;
        second = first;
        third = first;
        fourth = first;
    }
    match (first, second, third) {
        (0x5555_5555 | 0x9555_5555, 0x5555_5555, 0x5555_5555) => fourth = 0x1000,
        (0xaaaa_aaaa | 0x9aaa_aaaa, 0xaaaa_aaaa, 0xaaaa_aaaa) => fourth = 0x2000,
        _ => {}
    }
    InstanceLocations {
        // _nv040405rm applies _nv043742rm to RMInstLoc bits 13:12.
        runlist: crate::fifo::init::instance_aperture(first >> 12),
        userd: crate::fifo::init::userd_aperture(first),
        replayable_fault_in_video: (fourth >> 10) & 3 == 3,
        falcon_instance: ((third >> 22) & 3) as u8,
    }
}

/// Values that the cold memory region setup uses after POST, before creating
/// firmware and FIFO buffers. Registry values come from this PCI function.
pub fn cold_into<'a>(
    io: &mut (impl RegisterIo + gr_level::FuseDiagnostics),
    ram_type: u32,
    memory_units: u32,
    client_limit_mb: u32,
    mut registry: impl FnMut(&[u8]) -> Option<u32>,
    output: &'a mut MaybeUninit<Cold>,
) -> Result<&'a mut Cold, NvStatus> {
    let bus = gr_init::read_bus_geometry(|address| io.read32(address))?;
    let attribute = gp104_cold_attribute_buffer_bytes(&bus, &mut registry);
    let locations = instance_locations(&mut registry);
    let pma = registry(b"RMEnablePMA").unwrap_or(1) == 1;

    let ltc_count = io.read32(p::LTC_COUNT)? & 31;
    let framebuffer_range = io.read32(p::FRAMEBUFFER_RANGE)?;
    // The headless Linux PF has no OS console descriptor to insert.
    // _nv043995rm queries this fuse before its OS console service.
    gr_level::fuse_read(io, false, true, 0x67c)?;
    let ltc_geometry = io.read32(p::LTC_GEOMETRY)?;
    let geometry = p::comptag_geometry(ltc_geometry).map_err(|_| status::INVALID_STATE)?;
    let bar2 = registry(b"RMBar2ApertureSizeMB").unwrap_or(0);
    let workaround = registry(b"RMBug1848110War") == Some(1);
    let hidden_bytes = super::hidden_aperture_bytes(|reg| io.read32(reg), HiddenConfig::PHYSICAL)?;
    let memory_extra = if ram_type == 7 {
        super::read_memory_extra(|reg| io.read32(reg), memory_units)?.ok()
    } else {
        None
    };
    let comptag = p::comptag_store_from_hal(
        geometry,
        io.read32(p::LTC_COUNT)?,
        vram::usable_bytes(framebuffer_range),
        0x800,
        0x10000,
        || io.read32(p::LTC_COUNT).map_err(|s| p::Error::Status(s.0)),
    )
    .map_err(|e| match e {
        p::Error::Status(code) => NvStatus(code),
        _ => status::INVALID_STATE,
    })?;
    let policy = RegionPolicy {
        comptag: Some(comptag),
        // GP104 OBJBUS+acbf = 0. _nv039557rm accepts 1..16 MiB.
        visible_limit: if (1..=16).contains(&bar2) {
            (u64::from(bar2) << 20) - 1
        } else {
            p::DEFAULT_VISIBLE_LIMIT
        },
        fb_limit_mb: registry(b"OverrideFbSize").unwrap_or(0),
        // GPU+878 _nv030768rm supplies the host register-access map size.
        // The P4 Graphics property +1b1 enables this _nv043815rm reservation.
        register_access_bytes: 0x80000,
    };
    let inputs = Inputs {
        framebuffer_range,
        ltc_count,
        ltc_geometry,
        hidden_bytes,
        workaround,
        display: None,
        memory_extra,
        heap: HeapSizes::from_state(
            attribute,
            pma,
            true,
            super::read_fault_heap_bytes(
                |a| io.read32(a),
                false,
                if locations.replayable_fault_in_video {
                    2
                } else {
                    1
                },
            )?,
        ),
    };
    let mut table = p::RegionTable::<4>::new();
    let cold = super::prepare_table_with(inputs, &mut table, true, policy, |layout| {
        output.write(Cold {
            layout,
            client: None,
            dummy_page_bytes: 0,
            userd_aperture: locations.userd,
            runlist_aperture: locations.runlist,
            protected: [None; 2],
        })
    })
    .map_err(|_| status::INVALID_STATE)?;
    let region = table.regions().first().ok_or(status::INVALID_STATE)?;
    if region.reserved || region.protected || region.internal_heap {
        return Err(status::INVALID_STATE);
    }
    let bottom = u64::from(registry(b"OverrideFbStartKB").unwrap_or(0)) << 10;
    let base = region.base.max((bottom + 0xffff) & !0xffff);
    let client =
        vram::clamp_client_heap_last(base, region.limit, client_limit_mb).map(|last| vram::Range {
            start: base,
            end: last + 1,
        });
    let dummy_page_bytes = match registry(b"RMSetMmuDummyPageSize") {
        Some(0) => 0x1000,
        Some(2) => 0x20000,
        _ => p::DUMMY_PAGE_BYTES,
    };
    // GP104 binds OBJACR+148/+150 to _nv016916rm and _nv016745rm.
    // Retained write protection is independent of the new firmware image.
    let mut protected = [None; 2];
    for (index, slot) in protected.iter_mut().enumerate() {
        let r = acr_wpr_region::read_registered_region(io, index as u32 + 1)?;
        if r.end != 0 && r.end >= r.start {
            *slot = Some(vram::Range {
                start: r.start,
                end: r.end + 1,
            });
        }
    }
    cold.client = client;
    cold.dummy_page_bytes = dummy_page_bytes;
    cold.protected = protected;
    Ok(cold)
}

impl Cold {
    /// _nv044447rm allocates the comptag store before the two _nv029562rm
    /// dummy pages. GP104's KernelBus+1c0 _nv039578rm needs no flush page.
    /// The BAR2 test page is released before the first WPR request.
    pub fn initialize_heap_with_bar2_test<const N: usize>(
        &self,
        heap: &mut p::InternalHeap<N>,
    ) -> Result<p::Allocation, p::Error> {
        heap.initialize(self.layout.internal_base, self.layout.internal_end)?;
        for excluded in self.protected.iter().flatten() {
            heap.exclude(excluded.start, excluded.end)?;
        }
        if let Some(store) = self.layout.comptag {
            heap.allocate(store.request)?;
        }
        let dummy = p::Request {
            size: self.dummy_page_bytes,
            alignment: self.dummy_page_bytes,
            small_pages: false,
        };
        heap.allocate(dummy)?;
        heap.allocate(dummy)?;
        let test = heap.allocate(p::Request {
            size: 0x10,
            alignment: 0x1000,
            small_pages: false,
        })?;
        Ok(test)
    }
}

/// PMU InitLocked follows the two ACR reservations. The P4's PMU Falcon is
/// a managed subdescriptor of the WPR. Its optional plain surface is absent.
pub fn reserve_pmu<const N: usize>(
    heap: &mut p::InternalHeap<N>,
) -> Result<p::InitLockedPlacement, p::Error> {
    use crate::gpu::{legacy_hal::chip, pmu_surface_size};
    let profile = chip::profile_for_chip(chip::ChipId::Gp104);
    // The GP104 dispatcher selects _nv052177rm without consulting its predicate.
    let surface = pmu_surface_size::super_surface(profile.hal_index as u16, || false);
    p::init_locked(
        heap,
        p::InitLockedRequests {
            wpr: None,
            wpr_shadow: false,
            pmu_instance_block: true,
            pmu_surface_bytes: Some(surface.bytes),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::instance_locations;

    #[test]
    fn falcon_instance_uses_gp104_registry_precedence() {
        let resolve = |registry: &[(&[u8], u32)]| {
            instance_locations(|key| {
                registry
                    .iter()
                    .find_map(|&(name, value)| (name == key).then_some(value))
            })
            .falcon_instance
        };

        assert_eq!(resolve(&[]), 3);
        assert_eq!(resolve(&[(b"GlobalSurfaceOverrides", 9)]), 3);
        for selector in 0..=3 {
            assert_eq!(
                resolve(&[(b"RMInstLoc", 1), (b"RMInstLoc3", selector << 22)]),
                selector as u8,
            );
            assert_eq!(
                resolve(&[
                    (b"RMInstLoc3", 3 << 22),
                    (b"GlobalSurfaceOverrides", 8 | selector),
                ]),
                selector as u8,
            );
        }
        assert_eq!(
            resolve(&[(b"RMInstLoc3", 3 << 22), (b"GlobalSurfaceOverrides", 3)]),
            3,
        );
    }

    #[test]
    fn tesla_p4_cold_client_matches_stock_7599_mib() {
        use crate::gpu::{gr_level, registers::RegisterIo};
        use crate::mmu::vram::{self, GP104_SIGNED_SHADOW_RESERVE_BYTES};
        use core::mem::MaybeUninit;
        use nv_rs_abi::NvStatus;

        struct P4Io;
        impl RegisterIo for P4Io {
            fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
                Ok(match address {
                    0x0000_2008 => 0x0000_1000,
                    0x0000_2a78 => 0x0000_1200,
                    0x0002_2430 => 0x0000_0004,
                    0x0002_2434 => 0x0000_0005,
                    0x0002_2438 => 0x0000_0004,
                    0x0010_0a0c => 0x0000_1000,
                    0x0010_0cd4 => 0,
                    0x0010_0ce0 => 0x4000_0208,
                    0x0010_0e34 => 0x6000_2061,
                    0x0010_0e48 => 0x4000_1800,
                    0x0010_4028 => 0x0000_01ff,
                    0x0012_006c => 0x0000_0008,
                    0x0012_0070 => 0x0000_0001,
                    0x0012_0078 => 0x0000_0004,
                    0x0017_e3f4 => 0x221b_0008,
                    _ => 0,
                })
            }
            fn write32(&mut self, _address: u32, _value: u32) -> Result<(), NvStatus> {
                Ok(())
            }
        }
        impl gr_level::FuseDiagnostics for P4Io {
            fn jtag_asserted(&mut self) -> Result<(), NvStatus> {
                Ok(())
            }
        }

        let mut io = P4Io;
        let mut storage = MaybeUninit::uninit();
        let cold = super::cold_into(&mut io, 8, 8, 0, |_| None, &mut storage).unwrap();
        // Stock 580.178.04 P4 total_mem = 7,968,522,240 bytes (7,599 MiB).
        assert_eq!(
            cold.client,
            Some(vram::Range {
                start: 0,
                end: 0x1_daf6_0000,
            })
        );
        let usable = vram::usable_bytes(0x4000_0208);
        assert_eq!(usable, 7680 << 20);
        let placement = vram::gp104_signed_vram_placement(usable, usable, cold.client)
            .unwrap()
            .unwrap();
        assert_eq!(placement.runtime_floor, 0x1_daf6_0000);
        assert_eq!(placement.shadow, usable - GP104_SIGNED_SHADOW_RESERVE_BYTES);
        assert_eq!(placement.client.unwrap().last + 1, 7_968_522_240);
    }
}
