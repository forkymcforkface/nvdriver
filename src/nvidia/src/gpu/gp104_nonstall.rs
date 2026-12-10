//! Linux GP104 PF notification services selected by Intr.PreInitLocked on the Tesla P4.
use crate::gpu::{
    gv100::stall_routes::{Engine, Route, StallRoutes},
    registers::RegisterIo,
};
use crate::mmu::engine_cache::Published;
use nv_rs_abi::NvStatus;

/// The staged P4 can expose one GR, four CEs, two encoders, one decoder and SEC2.
/// The vector and service order belong to the PFIFO table of this device.
#[derive(Clone, Copy)]
pub struct Sources {
    entries: [(Engine, u8); 9],
    count: u8,
}

impl Sources {
    pub fn from_fifo(cache: &Published<'_>) -> Result<Self, NvStatus> {
        let mut entries = [Route::EMPTY; 9];
        let count = cache.hardware_count();
        StallRoutes::from_fifo(cache, &mut entries, |descriptor| Ok(Some(descriptor)))?;
        let mut sources = Self {
            entries: [(Route::EMPTY.engine, 0); 9],
            count: count as u8,
        };
        for (dst, route) in sources.entries.iter_mut().zip(&entries[..count]) {
            let engine = route.engine.index();
            if !matches!(engine, 15..=18 | 38 | 39 | 47 | 65 | 84) {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            *dst = (route.engine, route.pmc.trailing_zeros() as u8);
        }
        Ok(sources)
    }

    pub fn with_routes<R>(&self, visit: impl FnOnce(&StallRoutes<'_>) -> R) -> R {
        let mut routes = [Route::EMPTY; 9];
        let count = usize::from(self.count);
        for (dst, &(index, bit)) in routes[..count].iter_mut().zip(&self.entries) {
            *dst = Route::device(
                index,
                if bit == 32 { u32::MAX } else { u32::from(bit) },
                false,
            );
        }
        visit(&StallRoutes::gp104(&routes[..count]))
    }
}

/// GP104 notification indices from cl2080_notification.h and their deferred event bits.
pub fn event_slot(index: u32) -> Option<u32> {
    match index {
        0x0c => Some(0),                       // GR0
        0x17..=0x1a => Some(1 + index - 0x17), // CE0..3
        35 => Some(11),                        // FIFO method
        38 => Some(12),                        // NVENC0
        39 => Some(13),                        // NVENC1
        115 => Some(14),                       // SEC2
        14 => Some(15),                        // NVDEC0
        _ => None,
    }
}

/// _nv037736rm through each P4 IntrService+30. The engine notification follows
/// the leaf callback even when another consumer has already cleared the status.
pub fn dispatch(
    io: &mut impl RegisterIo,
    engine: Engine,
    events: &mut u32,
) -> Result<(), NvStatus> {
    let index = engine.index();
    let slot = match index {
        4 => {
            // _nv028247rm. GP104 has no per-runlist notification (+93b = 0).
            if io.read32(0x2100)? & (1 << 31) == 0 {
                return Ok(());
            }
            io.write32(0x2100, 1 << 31)?;
            11
        }
        46 => return Ok(()), // _nv040918rm
        84 => {
            if io.read32(0x400120)? & 2 != 0 {
                io.write32(0x400120, 2)?;
            }
            0
        }
        15..=18 => {
            let instance = u32::from(index - 15);
            let status_reg = 0x104410 + 0x80 * instance;
            let status = io.read32(status_reg)?;
            let enable = io.read32(status_reg - 4)?;
            if status & enable & 2 != 0 {
                io.write32(status_reg, 2)?;
            } else {
                io.read32(0x104)?; // original's diagnostic includes PMC1
            }
            1 + instance
        }
        38 | 39 | 47 | 65 => {
            let (base, slot) = match index {
                38 => (0x1c8000, 12),
                39 => (0x1cc000, 13),
                47 => (0x87000, 14),
                _ => (0x84000, 15),
            };
            if io.read32(base + 8)? & 0x80 != 0 {
                io.write32(base + 4, 0x80)?;
            }
            slot
        }
        // IntrService table entry is null for the other fixed GP104 rows.
        _ => return Err(NvStatus(0xffff)),
    };
    *events |= 1 << slot;
    Ok(())
}

const ARMED_PF: crate::gpu::gv100::nonstall::DeviceState =
    crate::gpu::gv100::nonstall::DeviceState {
        reporting_enabled: true,
        connected: true,
        lost: false,
        access_blocked: false,
        rail_gated: false,
    };

/// The owner holds the PF in D0, with accessible registers and hardware reporting enabled.
pub fn pending(io: &mut impl RegisterIo, sources: &Sources) -> Result<bool, NvStatus> {
    sources.with_routes(|routes| {
        crate::gpu::gv100::nonstall::pending(io, &ARMED_PF, Some(routes))
            .map(|engines| !engines.is_empty())
    })
}

/// Take a fresh PMC1 sample as Intr+120 does, either in the ISR or in its locked bottom half.
/// Returns the aggregated dispatch status (`NvStatus::OK` or `0xffff` when any leaf failed)
/// while preserving succeeded events from unaffected routes.
pub fn service(
    io: &mut impl RegisterIo,
    sources: &Sources,
    events: &mut u32,
) -> Result<NvStatus, NvStatus> {
    sources.with_routes(|routes| {
        crate::gpu::gv100::nonstall::service(io, &ARMED_PF, Some(routes), |io, engine| {
            dispatch(io, engine, events).err().unwrap_or(NvStatus::OK)
        })
        .map(|result| result.status)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockIo {
        fail_ce: bool,
    }

    impl RegisterIo for MockIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                0x104 => Ok((1 << 12) | (1 << 16)),
                0x40_0120 => Ok(2),
                0x10_4410 => {
                    if self.fail_ce {
                        Err(NvStatus(0xffff))
                    } else {
                        Ok(2)
                    }
                }
                0x10_440c => Ok(2),
                _ => Ok(0),
            }
        }

        fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
            Ok(())
        }
    }

    #[test]
    fn service_reports_leaf_failure_while_preserving_other_events() {
        let mut sources = Sources {
            entries: [(Engine::new(84).unwrap(), 12); 9],
            count: 2,
        };
        sources.entries[1] = (Engine::new(15).unwrap(), 16);

        let mut events = 0;
        let mut ok_io = MockIo { fail_ce: false };
        assert_eq!(service(&mut ok_io, &sources, &mut events), Ok(NvStatus::OK));
        assert_eq!(events, (1 << 0) | (1 << 1));

        let mut events = 0;
        let mut partial_io = MockIo { fail_ce: true };
        assert_eq!(
            service(&mut partial_io, &sources, &mut events),
            Ok(NvStatus(0xffff))
        );
        assert_eq!(events, 1 << 0);
    }
}
