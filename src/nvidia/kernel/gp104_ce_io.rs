// SPDX-License-Identifier: MIT
//! GP104 (`chip HAL 0x1f`, arch `0x130`) pure-I/O kernel bridge for
//! [`nv_rs_core::gpu::gp104_ce::Gp104CeEngine`].
//!
//! Purely generic over [`Gp104CeBus`] so all `NV_PMC_ENABLE` (`0x200`) reset-bit
//! gating, PRI-fault/bus-loss rejection, `clock_gating_providers` delegation, and
//! `Gp104CeEngine` lifecycle/rollback sequences are unit-testable with zero raw
//! PCI pointers and zero `unsafe`. Unwired standalone building block.
//!
//! `[A]` Stock `580.178.04` (`nv-kernel.o_binary`, GP104 HAL `0x1f`):
//! - `_nv019113rm` (`0x168480..0x1685f2`, `OBJCE` StateLoad) calls
//!   `_nv037825rm(gpu, objce+0x188)` (`0xa5e570..0xa5e593`), then `_nv019098rm`
//!   (`0x16a830..0x16aa99`) when `flags & 1 != 0`, then GP104 `0x10_4000` SLCG
//!   (`GPU+0x5c8`) + BLCG (`_nv030976rm`), then `_nv019112rm`.
//! - `_nv019115rm` (`0x168e80..0x168f30`, `OBJCE+0x388`, called by `_nv019098rm`
//!   with `enable = true` on load and `enable = false` on unload) builds a
//!   `0xb3`-bit `EngineList` containing only `mc_engine_id = public_id + 0x0f`
//!   (`0x0f..=0x14`) and invokes `OBJMC+0x150` (`_nv043634rm`, `0x7ae050..0x7ae15a`).
//! - `_nv043634rm` invokes GP104 `OBJMC+0x158` (`_nv043618rm`, `0x7ae930..0x7aed21`,
//!   bound in `_nv006001rm` at `0xc4d332..0xc4d356`) with `flags = 1`, which
//!   resolves CE `0x0f..=0x14` via `FIFO+0x1b8(8, idx, 6, &reset_bit)` into
//!   `1 << (reset_bit & 0x1f)` (logging and skipping on FIFO error). It then
//!   invokes `OBJMC+0x190` (`_nv041568rm`, `0x7b2090..0x7b20fd`), which reads
//!   `NV_PMC_ENABLE` (`0x200`), sets or clears that bit, unconditionally writes
//!   `0x200`, and calls `_nv049598rm(2)` (`2 us` settle delay). See `SD-5649` for
//!   the deliberate fail-closed divergence on `Ok(None)` and `reset_bit >= 32`.
//! - Neither `_nv019115rm` nor `_nv019098rm` touches `NV_PMC_INTR_EN_0` (`0x140`)
//!   or `NV_PMC_INTR_EN_SET`/`CLEAR` (`0x160`/`0x180`).
//!
//! Note on `Gp104CeEngine` follow-ups before live wiring: `gp104_ce.rs` calls
//! `enable_pmc` and then `set_mc_irq_enable(mc_id, true)` during `state_load`,
//! unconditionally clears via `set_mc_irq_enable(mc_id, false)` on rollback/unload
//! even if the PMC bit was pre-set, does not roll back `enable_pmc` if
//! `set_mc_irq_enable(true)` fails, and leaves `is_in_reset()` `false` after
//! `state_unload`.

use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    bar0_poll::checked_read,
    clock_gating,
    clock_gating_providers::{self, Diagnostics, FeatureRecord, FeatureWords},
    gp104_ce::{mc_engine_idx, Gp104CeServices, GP104_MAX_LCES, MC_ENGINE_IDX_CE0},
    mc_reset::{self, EngineList, McChip, PMC_ENABLE},
    registers::RegisterIo,
};
use nv_rs_core::rmapi::status::INVALID_STATE;

/// Post-write settle delay matching stock `_nv041568rm` -> `_nv049598rm(2)`.
pub(crate) const CE_PMC_SETTLE_US: u32 = 2;

/// Default registry feature words matching `clock_gating_providers::read_registry_overrides`.
pub(crate) const fn default_cg_words() -> FeatureWords {
    FeatureWords {
        power_feature: 0,
        power_feature2: 0,
        clk_slow_down: 0,
        elcg: 0,
        blcg: u32::MAX,
        fspg: 0,
        slcg: u32::MAX,
        gpu_6d62: false,
    }
}

/// Minimal BAR0/delay/PTOP bus contract required by [`Gp104CeIo`].
pub(crate) trait Gp104CeBus {
    /// True when the GPU's MMIO path is live and safe to touch.
    fn hw_live(&self) -> bool;
    /// Reads one 32-bit BAR0 register, failing closed on transport/bus errors.
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
    /// Writes one 32-bit BAR0 register, failing closed on transport/bus errors.
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus>;
    /// Microsecond settle delay (`_nv049598rm(2)` after `NV_PMC_ENABLE` writes).
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus>;
    /// Resolves the `NV_PMC_ENABLE` (`0x200`) reset bit for CE `mc_engine_id`
    /// (`0x0f..=0x14`), matching GP104 `_nv043618rm` -> `FIFO+0x1b8(8, idx, 6)`.
    ///
    /// Returns `Ok(None)` when absent/unmapped so callers fail closed instead of
    /// guessing a bit position.
    fn ce_reset_bit(&mut self, mc_engine_id: u32) -> Result<Option<u32>, NvStatus>;
}

struct CeCgDiagnostics;

impl Diagnostics for CeCgDiagnostics {
    // GP104 CE BLCG (7) and SLCG (0x13) never invoke `log()`; unexpected asserts fail closed.
    fn log(&mut self, _module: u32, _location: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn assert_failed(&mut self, _line: u32) -> Result<(), NvStatus> {
        Err(INVALID_STATE)
    }
    fn assert_status(&mut self, status: NvStatus, _line: u32) -> Result<(), NvStatus> {
        Err(status)
    }
}

/// Pure-I/O kernel runtime bridge implementing [`RegisterIo`],
/// [`clock_gating::Services`], and [`Gp104CeServices`] for GP104 `OBJCE`.
pub(crate) struct Gp104CeIo<B> {
    bus: B,
    cg_words: FeatureWords,
    cg_record: FeatureRecord,
}

impl<B: Gp104CeBus> Gp104CeIo<B> {
    pub(crate) const fn new(bus: B, cg_words: FeatureWords) -> Self {
        Self {
            bus,
            cg_words,
            cg_record: FeatureRecord {
                words: [0; 13],
                engine_field_read: [false; 8],
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn bus(&self) -> &B {
        &self.bus
    }

    #[cfg(test)]
    pub(crate) fn bus_mut(&mut self) -> &mut B {
        &mut self.bus
    }

    pub(crate) fn cg_record(&self) -> &FeatureRecord {
        &self.cg_record
    }

    fn require_live(&self) -> Result<(), NvStatus> {
        if self.bus.hw_live() { Ok(()) } else { Err(INVALID_STATE) }
    }

    /// Stock `_nv043634rm` -> GP104 `_nv043618rm` -> `_nv041568rm` for a single CE engine.
    fn set_ce_pmc_enable(&mut self, mc_engine_id: u32, enable: bool) -> Result<(), NvStatus> {
        self.require_live()?;
        if !(MC_ENGINE_IDX_CE0..MC_ENGINE_IDX_CE0 + GP104_MAX_LCES).contains(&mc_engine_id) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        // stock divergence SD-5649: fail closed on unmapped (`Ok(None)` -> `NOT_SUPPORTED`)
        // or out-of-range (`>= 32` -> `INVALID_ARGUMENT`) reset bits instead of stock
        // `_nv043618rm`'s log+skip (`0x7aed08`) and `reset_bit & 0x1f` wrap (`0x7aeac8`).
        let reset_bit = self
            .bus
            .ce_reset_bit(mc_engine_id)?
            .ok_or(NvStatus::NOT_SUPPORTED)?;
        if reset_bit >= 32 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }

        // `self.read32` enforces `require_live()` and `checked_read` (PRI fault/bus-loss).
        let current = self.read32(PMC_ENABLE)?;
        let mut next = current;
        let engines = EngineList([1u64 << mc_engine_id, 0, 0]);
        mc_reset::translate_pmc_enable_for(McChip::Gp104, engines, enable, &mut next, |idx| {
            if idx == mc_engine_id {
                Ok(Some(reset_bit))
            } else {
                Err(NvStatus::INVALID_ARGUMENT)
            }
        })?;
        // Match stock `_nv041568rm` (`0x7b20e6..0x7b20f0`): unconditionally write `PMC_ENABLE`
        // and settle for 2 us (avoiding skipping settle after a prior failed `delay_us`).
        // Route through `self.write32` so `require_live()` is checked after the read.
        self.write32(PMC_ENABLE, next)?;
        self.bus.delay_us(CE_PMC_SETTLE_US)?;
        Ok(())
    }
}

impl<B: Gp104CeBus> RegisterIo for Gp104CeIo<B> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.require_live()?;
        checked_read(|| self.bus.read32(offset))
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.require_live()?;
        self.bus.write32(offset, value)
    }
}

impl<B: Gp104CeBus> clock_gating::Services for Gp104CeIo<B> {
    fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
        self.require_live()?;
        clock_gating_providers::feature_state(
            &mut CeCgDiagnostics,
            &self.cg_words,
            &mut self.cg_record,
            feature,
            descriptor,
        )
    }

    fn record_feature(
        &mut self,
        feature: u32,
        descriptor: u32,
        flag: bool,
    ) -> Result<(), NvStatus> {
        self.require_live()?;
        clock_gating_providers::record_feature(
            &mut CeCgDiagnostics,
            &mut self.cg_record,
            feature,
            descriptor,
            flag,
        )
    }

    // Table 0x10_4000 is not a Graphics table and matches neither GV100 slot 0x758
    // nor slot 0x760; none of the callbacks below is reachable on GP104 OBJCE.
    fn graphics_select(&mut self) -> Result<(), NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn graphics_write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn nv042890(&mut self) -> Result<bool, NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn nv042924(&mut self) -> Result<(), NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn nv042925(&mut self) -> Result<(), NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn child_slot_118(&mut self, _flag: bool) -> Result<(), NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn child_slot_178(&mut self, _offset: u32) -> Result<bool, NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> { Err(NvStatus::NOT_SUPPORTED) }
}

impl<B: Gp104CeBus> Gp104CeServices for Gp104CeIo<B> {
    fn enable_pmc(&mut self, public_id: u32) -> Result<(), NvStatus> {
        self.require_live()?;
        let mc_id = mc_engine_idx(public_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
        self.set_ce_pmc_enable(mc_id, true)
    }

    /// Stock GP104 `_nv019115rm` (`OBJCE+0x388`): routes through `OBJMC+0x150`
    /// (`_nv043634rm` -> `_nv043618rm` -> `_nv041568rm`), toggling the CE bit in
    /// `NV_PMC_ENABLE` (`0x200`) with a 2 us settle (not `NV_PMC_INTR_EN`).
    fn set_mc_irq_enable(&mut self, mc_engine_id: u32, enable: bool) -> Result<(), NvStatus> {
        self.set_ce_pmc_enable(mc_engine_id, enable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::{
        clock_gating::{self, Inputs as ClockGatingInputs},
        gp104_ce::{
            self, lce_intr_ctrl_reg, lce_intr_en_reg, lce_intr_status_reg, lce_launcherr_reg,
            nonstall_notifier_id, rc_error_id, Gp104CeEngine, CE_STATE_FLAG_IRQ,
            GP104_CE_ENGINE_DESC, LCE_INTR_BLOCKPIPE, LCE_INTR_CTRL_NONSTALL_EN,
            LCE_INTR_LAUNCHERR, LCE_INTR_NONBLOCKPIPE,
        },
    };
    use nv_rs_core::rmapi::status::GENERIC;
    use std::collections::BTreeMap;
    use std::vec;
    use std::vec::Vec;

    const GP104_CE_BLCG_REG: u32 = 0x10_4200;
    const GP104_CE_BLCG_VAL: u32 = 0xc242;
    const GP104_CE_SLCG_REG: u32 = 0x10_4204;
    const GP104_CE_SLCG_PROD: u32 = 0x40;
    const GP104_CE_SLCG_DISABLE: u32 = 0x7fe;
    const DEFAULT_CG_INPUTS: ClockGatingInputs = ClockGatingInputs {
        gpu_22c8: None,
        gpu_6d41: false,
    };

    struct MockBus {
        live: bool,
        regs: BTreeMap<u32, u32>,
        reset_bits: BTreeMap<u32, u32>,
        reads: Vec<u32>,
        writes: Vec<(u32, u32)>,
        delays: Vec<u32>,
        reset_lookups: Vec<u32>,
        fail_write_at: Option<u32>,
        fail_write_values: Vec<(u32, u32)>,
        fail_delay: Option<NvStatus>,
        fail_reset_lookup: Option<NvStatus>,
        fail_reset_lookup_after: Option<usize>,
        drop_live_after_read_of: Option<u32>,
    }

    impl MockBus {
        fn new() -> Self {
            let mut reset_bits = BTreeMap::new();
            for pub_id in 0..GP104_MAX_LCES {
                reset_bits.insert(MC_ENGINE_IDX_CE0 + pub_id, 6 + pub_id);
            }
            Self {
                live: true,
                regs: BTreeMap::new(),
                reset_bits,
                reads: Vec::new(),
                writes: Vec::new(),
                delays: Vec::new(),
                reset_lookups: Vec::new(),
                fail_write_at: None,
                fail_write_values: Vec::new(),
                fail_delay: None,
                fail_reset_lookup: None,
                fail_reset_lookup_after: None,
                drop_live_after_read_of: None,
            }
        }
    }

    impl Gp104CeBus for MockBus {
        fn hw_live(&self) -> bool {
            self.live
        }

        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.reads.push(offset);
            if self.drop_live_after_read_of == Some(offset) {
                self.live = false;
            }
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if self.fail_write_at == Some(offset) || self.fail_write_values.contains(&(offset, value))
            {
                return Err(GENERIC);
            }
            self.writes.push((offset, value));
            // Model W1C semantics on NV_PCE_LCE_INTR_STATUS(lce) (`0x10_4410 + lce * 0x80`).
            if (gp104_ce::NV_PCE_LCE_BASE
                ..gp104_ce::NV_PCE_LCE_BASE + GP104_MAX_LCES * gp104_ce::NV_PCE_LCE_STRIDE)
                .contains(&offset)
                && (offset - gp104_ce::NV_PCE_LCE_BASE) % gp104_ce::NV_PCE_LCE_STRIDE == 0x10
            {
                let cur = *self.regs.get(&offset).unwrap_or(&0);
                self.regs.insert(offset, cur & !value);
            } else {
                self.regs.insert(offset, value);
            }
            Ok(())
        }

        fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
            if let Some(err) = self.fail_delay {
                return Err(err);
            }
            self.delays.push(microseconds);
            Ok(())
        }

        fn ce_reset_bit(&mut self, mc_engine_id: u32) -> Result<Option<u32>, NvStatus> {
            let idx = self.reset_lookups.len();
            self.reset_lookups.push(mc_engine_id);
            if let Some(err) = self.fail_reset_lookup {
                if self.fail_reset_lookup_after.is_none_or(|after| idx >= after) {
                    return Err(err);
                }
            }
            Ok(self.reset_bits.get(&mc_engine_id).copied())
        }
    }

    #[test]
    fn enable_pmc_and_set_mc_irq_enable_toggle_pmc_enable_and_settle() {
        let mut bus = MockBus::new();
        bus.regs.insert(PMC_ENABLE, 0x0000_1001);
        let mut io = Gp104CeIo::new(bus, default_cg_words());

        assert_eq!(io.enable_pmc(0), Ok(()));
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0x0000_1041);
        assert_eq!(io.bus().writes, vec![(PMC_ENABLE, 0x0000_1041)]);
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US]);

        // Repeated enable unconditionally re-writes and settles (stock _nv041568rm).
        assert_eq!(io.enable_pmc(0), Ok(()));
        assert_eq!(io.bus().writes, vec![(PMC_ENABLE, 0x0000_1041); 2]);
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 2]);

        // CE5 (mc_id=0x14, bit=11) enable then disable preserves unrelated bits.
        assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0 + 5, true), Ok(()));
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0x0000_1841);
        assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0 + 5, false), Ok(()));
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0x0000_1041);
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 4]);

        // Repeated disable still writes and settles (stock _nv041568rm).
        assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0 + 5, false), Ok(()));
        assert_eq!(io.bus().writes.len(), 5);
        assert_eq!(io.bus().writes.last(), Some(&(PMC_ENABLE, 0x0000_1041)));
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 5]);
    }

    #[test]
    fn invalid_ids_unmapped_or_out_of_range_reset_bits_fail_closed() {
        let mut bus = MockBus::new();
        bus.reset_bits.remove(&(MC_ENGINE_IDX_CE0 + 2));
        bus.reset_bits.insert(MC_ENGINE_IDX_CE0 + 3, 32);
        let mut io = Gp104CeIo::new(bus, default_cg_words());

        assert_eq!(io.enable_pmc(GP104_MAX_LCES), Err(NvStatus::INVALID_ARGUMENT));
        assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0 - 1, true), Err(NvStatus::INVALID_ARGUMENT));
        assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0 + GP104_MAX_LCES, false), Err(NvStatus::INVALID_ARGUMENT));
        assert!(io.bus().reset_lookups.is_empty());

        // Unmapped CE reset bit fails closed with NOT_SUPPORTED; >= 32 fails INVALID_ARGUMENT.
        assert_eq!(io.enable_pmc(2), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0 + 2, false), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(io.enable_pmc(3), Err(NvStatus::INVALID_ARGUMENT));
        assert!(io.bus().reads.is_empty() && io.bus().writes.is_empty() && io.bus().delays.is_empty());

        io.bus_mut().fail_reset_lookup = Some(GENERIC);
        assert_eq!(io.enable_pmc(0), Err(GENERIC));
        assert!(io.bus().reads.is_empty() && io.bus().writes.is_empty());
    }

    #[test]
    fn bus_loss_pri_faults_and_pmc_errors_fail_closed() {
        let mut bus = MockBus::new();
        bus.live = false;
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        assert_eq!(io.read32(PMC_ENABLE), Err(INVALID_STATE));
        assert_eq!(io.write32(PMC_ENABLE, 1), Err(INVALID_STATE));
        assert_eq!(io.enable_pmc(0), Err(INVALID_STATE));
        assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0, true), Err(INVALID_STATE));
        assert_eq!(clock_gating::Services::feature_state(&mut io, clock_gating::FEATURE_SLCG, GP104_CE_ENGINE_DESC), Err(INVALID_STATE));
        assert_eq!(clock_gating::Services::record_feature(&mut io, clock_gating::FEATURE_SLCG, GP104_CE_ENGINE_DESC, true), Err(INVALID_STATE));
        assert!(io.bus().reads.is_empty() && io.bus().writes.is_empty() && io.bus().delays.is_empty());
        assert!(io.bus().reset_lookups.is_empty());
        assert_eq!(io.cg_record().words, [0; 13]);

        for bad in [0xbad0_0000, 0xbadf_5040, u32::MAX] {
            let mut bus = MockBus::new();
            bus.regs.insert(PMC_ENABLE, bad);
            let mut io = Gp104CeIo::new(bus, default_cg_words());
            assert_eq!(io.read32(PMC_ENABLE), Err(INVALID_STATE));
            assert_eq!(io.enable_pmc(0), Err(INVALID_STATE));
            assert_eq!(io.set_mc_irq_enable(MC_ENGINE_IDX_CE0, false), Err(INVALID_STATE));
            assert!(io.bus().writes.is_empty() && io.bus().delays.is_empty());
        }

        // PMC_ENABLE write failure stops before delay_us.
        let mut bus = MockBus::new();
        bus.fail_write_at = Some(PMC_ENABLE);
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        assert_eq!(io.enable_pmc(0), Err(GENERIC));
        assert!(io.bus().writes.is_empty() && io.bus().delays.is_empty());

        // Delay error after PMC_ENABLE write propagates with the write visible.
        let mut bus = MockBus::new();
        bus.fail_delay = Some(GENERIC);
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        assert_eq!(io.enable_pmc(0), Err(GENERIC));
        assert_eq!(io.bus().writes, vec![(PMC_ENABLE, 1 << 6)]);
        assert!(io.bus().delays.is_empty());
    }

    #[test]
    fn set_ce_pmc_enable_checks_hw_live_after_read() {
        let mut bus = MockBus::new();
        bus.drop_live_after_read_of = Some(PMC_ENABLE);
        let mut io = Gp104CeIo::new(bus, default_cg_words());

        assert_eq!(io.enable_pmc(0), Err(INVALID_STATE));
        assert_eq!(io.bus().reads, vec![PMC_ENABLE]);
        assert!(io.bus().writes.is_empty() && io.bus().delays.is_empty());
    }

    #[test]
    fn set_ce_pmc_enable_retry_after_delay_failure_rewrites_and_settles() {
        let mut bus = MockBus::new();
        bus.fail_delay = Some(GENERIC);
        let mut io = Gp104CeIo::new(bus, default_cg_words());

        assert_eq!(io.enable_pmc(0), Err(GENERIC));
        assert_eq!(io.bus().regs[&PMC_ENABLE], 1 << 6);
        assert_eq!(io.bus().writes, vec![(PMC_ENABLE, 1 << 6)]);
        assert!(io.bus().delays.is_empty());

        // Retry with PMC_ENABLE already updated still writes + calls delay_us and fails.
        assert_eq!(io.enable_pmc(0), Err(GENERIC));
        assert_eq!(io.bus().writes, vec![(PMC_ENABLE, 1 << 6); 2]);
        assert!(io.bus().delays.is_empty());

        io.bus_mut().fail_delay = None;
        assert_eq!(io.enable_pmc(0), Ok(()));
        assert_eq!(io.bus().writes, vec![(PMC_ENABLE, 1 << 6); 3]);
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US]);
    }

    #[test]
    fn clock_gating_services_delegate_and_reject_unreachable_callbacks() {
        let mut io = Gp104CeIo::new(MockBus::new(), default_cg_words());
        assert_eq!(gp104_ce::load_gp104_ce_clock_gating(&mut io, DEFAULT_CG_INPUTS), Ok(()));
        assert_eq!(io.bus().writes, vec![(GP104_CE_SLCG_REG, GP104_CE_SLCG_PROD), (GP104_CE_BLCG_REG, GP104_CE_BLCG_VAL)]);
        // Exact recorded words for GP104 CE (0x793ceb00): BLCG (0x7) and SLCG (0x13) enabled.
        let mut expected = [0u32; 13];
        expected[0] = 2 << 0x12;
        expected[1] = 2 << 0x6;
        expected[5] = 3 << 0x18;
        expected[7] = 1 << 1;
        assert_eq!(io.cg_record().words, expected);

        // Global disable via power_feature / power_feature2.
        let mut disabled = default_cg_words();
        disabled.power_feature = 1 << 0x12;
        disabled.power_feature2 = 1 << 0x6;
        let mut io = Gp104CeIo::new(MockBus::new(), disabled);
        assert_eq!(gp104_ce::load_gp104_ce_clock_gating(&mut io, DEFAULT_CG_INPUTS), Ok(()));
        assert_eq!(io.bus().writes, vec![(GP104_CE_SLCG_REG, GP104_CE_SLCG_DISABLE), (GP104_CE_BLCG_REG, 0)]);

        // Per-engine override (state=2) for 0x793ceb00: BLCG shift 0x18, SLCG bit 1.
        let mut per_engine = default_cg_words();
        per_engine.power_feature = 2 << 0x12;
        per_engine.blcg = 1 << 0x18;
        per_engine.power_feature2 = 2 << 0x6;
        let mut io = Gp104CeIo::new(MockBus::new(), per_engine);
        assert_eq!(gp104_ce::load_gp104_ce_clock_gating(&mut io, DEFAULT_CG_INPUTS), Ok(()));
        assert_eq!(io.bus().writes, vec![(GP104_CE_SLCG_REG, GP104_CE_SLCG_DISABLE), (GP104_CE_BLCG_REG, 0)]);

        assert_eq!(clock_gating::Services::graphics_select(&mut io), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::graphics_write32(&mut io, 0, 0), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::nv042890(&mut io), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::nv042924(&mut io), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::nv042925(&mut io), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::child_slot_118(&mut io, false), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::child_slot_178(&mut io, 0), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::graphics_slot_c78(&mut io), Err(NvStatus::NOT_SUPPORTED));
        assert_eq!(clock_gating::Services::graphics_slot_1038(&mut io), Err(NvStatus::NOT_SUPPORTED));
    }

    #[test]
    fn engine_state_load_service_interrupt_and_state_unload_end_to_end() {
        let lce = 1u32;
        let mc_id = MC_ENGINE_IDX_CE0 + lce;
        let ctrl_reg = lce_intr_ctrl_reg(lce).unwrap();
        let status_reg = lce_intr_status_reg(lce).unwrap();
        let en_reg = lce_intr_en_reg(lce).unwrap();
        let launch_reg = lce_launcherr_reg(lce).unwrap();

        let mut bus = MockBus::new();
        bus.regs.insert(PMC_ENABLE, 0);
        bus.regs.insert(ctrl_reg, 0x10);
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        let mut engine = Gp104CeEngine::new(lce, lce).unwrap();

        assert_eq!(engine.state_load(&mut io, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS), Ok(()));
        assert!(engine.is_loaded() && !engine.is_in_reset());
        assert_eq!(
            io.bus().writes,
            vec![
                (PMC_ENABLE, 1 << 7),
                (PMC_ENABLE, 1 << 7),
                (ctrl_reg, 0x10 | LCE_INTR_CTRL_NONSTALL_EN),
                (GP104_CE_SLCG_REG, GP104_CE_SLCG_PROD),
                (GP104_CE_BLCG_REG, GP104_CE_BLCG_VAL),
            ]
        );
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 2]);

        let pending = LCE_INTR_NONBLOCKPIPE | LCE_INTR_BLOCKPIPE | LCE_INTR_LAUNCHERR;
        io.bus_mut().regs.insert(status_reg, pending);
        io.bus_mut().regs.insert(en_reg, pending);
        io.bus_mut().regs.insert(launch_reg, 0x1a);
        let outcome = engine.service_interrupt(&mut io, mc_id).unwrap();
        assert_eq!(outcome.initial_pending, pending);
        assert_eq!(outcome.nonstall_notifier, nonstall_notifier_id(lce));
        assert!(outcome.blockpipe_acked);
        assert_eq!(outcome.launch_error, Some((0xa, rc_error_id(lce).unwrap())));
        assert_eq!(outcome.remaining_pending, Some(0));

        assert_eq!(engine.state_unload(&mut io, CE_STATE_FLAG_IRQ), Ok(()));
        assert!(!engine.is_loaded());
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0);
        assert_eq!(io.bus().writes.last(), Some(&(PMC_ENABLE, 0)));
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 3]);
        // Stock GP104 _nv019115rm never touches NV_PMC_INTR_EN (0x140/0x160/0x180).
        for reg in [0x140, 0x160, 0x180] {
            assert!(!io.bus().reads.contains(&reg) && io.bus().writes.iter().all(|&(r, _)| r != reg));
        }
    }

    #[test]
    fn engine_state_load_rollback_and_pending_cleanup_retry() {
        let lce = 0u32;
        let ctrl_reg = lce_intr_ctrl_reg(lce).unwrap();

        // PRI fault on INTR_CTRL read rolls back PMC_ENABLE bit 6.
        let mut bus = MockBus::new();
        bus.regs.insert(ctrl_reg, 0xbadf_1100);
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        let mut engine = Gp104CeEngine::new(lce, lce).unwrap();
        assert_eq!(engine.state_load(&mut io, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS), Err(INVALID_STATE));
        assert!(!engine.is_loaded() && !engine.has_pending_cleanup());
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0);
        assert_eq!(
            io.bus().writes,
            vec![(PMC_ENABLE, 1 << 6), (PMC_ENABLE, 1 << 6), (PMC_ENABLE, 0)]
        );
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 3]);

        // BLCG write failure restores INTR_CTRL and clears PMC_ENABLE bit 6.
        let mut bus = MockBus::new();
        bus.regs.insert(ctrl_reg, 0x20);
        bus.fail_write_at = Some(GP104_CE_BLCG_REG);
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        let mut engine = Gp104CeEngine::new(lce, lce).unwrap();
        assert_eq!(engine.state_load(&mut io, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS), Err(GENERIC));
        assert!(!engine.is_loaded() && !engine.has_pending_cleanup());
        assert_eq!(io.bus().regs[&ctrl_reg], 0x20);
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0);
        assert_eq!(
            io.bus().writes,
            vec![
                (PMC_ENABLE, 1 << 6),
                (PMC_ENABLE, 1 << 6),
                (ctrl_reg, 0x20 | LCE_INTR_CTRL_NONSTALL_EN),
                (GP104_CE_SLCG_REG, GP104_CE_SLCG_PROD),
                (ctrl_reg, 0x20),
                (PMC_ENABLE, 0),
            ]
        );
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 3]);

        // Rollback when CE bit was pre-enabled clears bit 6 while preserving unrelated bits.
        let mut bus = MockBus::new();
        bus.regs.insert(PMC_ENABLE, 0x0000_1001 | (1 << 6));
        bus.regs.insert(ctrl_reg, 0xbadf_1100);
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        let mut engine = Gp104CeEngine::new(lce, lce).unwrap();
        assert_eq!(engine.state_load(&mut io, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS), Err(INVALID_STATE));
        assert!(!engine.is_loaded() && !engine.has_pending_cleanup());
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0x0000_1001);
        assert_eq!(
            io.bus().writes,
            vec![
                (PMC_ENABLE, 0x0000_1041),
                (PMC_ENABLE, 0x0000_1041),
                (PMC_ENABLE, 0x0000_1001),
            ]
        );
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US; 3]);

        // Second reset-bit lookup failure (inside set_mc_irq_enable) after enable_pmc succeeds.
        // Current gp104_ce.rs propagates the error without rolling back enable_pmc.
        let mut bus = MockBus::new();
        bus.fail_reset_lookup = Some(GENERIC);
        bus.fail_reset_lookup_after = Some(1);
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        let mut engine = Gp104CeEngine::new(lce, lce).unwrap();
        assert_eq!(engine.state_load(&mut io, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS), Err(GENERIC));
        assert!(!engine.is_loaded() && !engine.has_pending_cleanup());
        assert_eq!(io.bus().reset_lookups, vec![MC_ENGINE_IDX_CE0; 2]);
        assert_eq!(io.bus().regs[&PMC_ENABLE], 1 << 6);
        assert_eq!(io.bus().writes, vec![(PMC_ENABLE, 1 << 6)]);
        assert_eq!(io.bus().delays, vec![CE_PMC_SETTLE_US]);

        // Failed rollback disable retains pending cleanup, cleared by subsequent state_unload.
        let mut bus = MockBus::new();
        bus.regs.insert(ctrl_reg, 0x20);
        bus.fail_write_at = Some(GP104_CE_BLCG_REG);
        bus.fail_write_values.push((PMC_ENABLE, 0));
        let mut io = Gp104CeIo::new(bus, default_cg_words());
        let mut engine = Gp104CeEngine::new(lce, lce).unwrap();
        assert_eq!(engine.state_load(&mut io, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS), Err(GENERIC));
        assert!(engine.has_pending_cleanup());
        assert_eq!(io.bus().regs[&PMC_ENABLE], 1 << 6);

        io.bus_mut().fail_write_values.clear();
        assert_eq!(engine.state_unload(&mut io, 0), Ok(()));
        assert!(!engine.has_pending_cleanup());
        assert_eq!(io.bus().regs[&PMC_ENABLE], 0);
    }
}
