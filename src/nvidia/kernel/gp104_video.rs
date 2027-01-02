// SPDX-License-Identifier: LicenseRef-MITNC-1.1
//! GP104 (`chip HAL 0x1f`, arch `0x130`) runtime video-engine lifecycle coordinator
//! for `OBJBSP` (`NVDEC0`, `0xc2b0`) and dual `OBJMSENC0/1` (`0xc2b7`).
//!
//! Pure `RegisterIo` / `ResetIo` / `clock_gating::Services` coordinator for Milestone 3 A4
//! wiring (not yet wired into `adapter_start.rs` or `rmapi_engine.rs`). Reuses
//! `gp104_video_fw` (`load_video_clock_gating`, firmware validation),
//! `nvdec_gp104`, `gp104_nvenc`, `video_context_gp104`, and `clock_gating::ChipTable::Gp104`
//! (`_nv046984rm` for `0x8_4000`, `_nv046424rm` for `0x1c_8000`/`0x1c_c000`).

use crate::gp104_video_fw::load_video_clock_gating;
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    bar0_poll::is_pri_fault_word,
    clock_gating::{self, ChipTable, Inputs as ClockGatingInputs, Services as ClockGatingServices},
    gp104_nvenc::{
        self, Gp104NvencEngine, Gp104NvencLoadConfig, Gp104NvencPresence, ImageSegments,
        NvencInterruptError, NvencInterruptOutcome, ResetIo, GP104_NVENC_INSTANCE_COUNT,
    },
    nvdec_gp104::{
        self, Gp104NvdecAllocConfig, Gp104NvdecEngine, NvdecInterruptError, NvdecInterruptOutcome,
    },
    nvdec_hs_run::{NVDEC_TABLE, PMC_ENABLE},
    registers::RegisterIo,
    video_context_gp104::{Gp104EncoderOwner, Gp104MediaContextOwner, Gp104ReadyMedia},
};
use nv_rs_core::rmapi::status::{INVALID_CLASS, INVALID_STATE};

const NVENC_COUNT: usize = GP104_NVENC_INSTANCE_COUNT as usize;

/// Authoritative GP104 `NV_PMC_ENABLE` (`0x200`) reset bits for `OBJMSENC0/1`,
/// decoded from `NV_PTOP_DEVICE_INFO` (`0x22754 = 0x8848_243e`, `0x22760 = 0x9080_a63e`;
/// `(word >> 9) & 31` in `mmu::engine_discovery`).
pub const GP104_NVENC_RESET_BITS: [u8; NVENC_COUNT] = [18, 19];

/// Per-instance load configuration for GP104 `OBJMSENC0/1` (`0xc2b7`).
///
/// `reset_bit` must match [`GP104_NVENC_RESET_BITS`] for that slot's instance
/// (`18` for `NVENC0`, `19` for `NVENC1`).
#[derive(Clone, Copy, Debug)]
pub struct Gp104NvencSlotConfig<'a> {
    pub reset_bit: u8,
    pub gpu_de0: u32,
    pub skip_scrub: bool,
    pub image_address: u64,
    pub segments: &'a ImageSegments,
    pub version: u8,
    pub pte_selector: u8,
    pub suppressed_classes: &'a [u32],
}

impl<'a> Gp104NvencSlotConfig<'a> {
    fn engine_load_config(&self) -> Gp104NvencLoadConfig<'a> {
        Gp104NvencLoadConfig {
            reset_bit: self.reset_bit,
            gpu_de0: self.gpu_de0,
            skip_scrub: self.skip_scrub,
            image_address: self.image_address,
            segments: self.segments,
            version: self.version,
        }
    }
}

/// Load configuration for [`Gp104VideoRuntime::state_load`].
#[derive(Clone, Copy, Debug)]
pub struct Gp104VideoLoadConfig<'a> {
    pub enable_nvdec: bool,
    pub nvdec_ls_mode: bool,
    pub nvdec_scrubbing: bool,
    pub cg_inputs: ClockGatingInputs,
    pub nvenc: [Option<Gp104NvencSlotConfig<'a>>; NVENC_COUNT],
}

/// Pure-I/O lifecycle coordinator for GP104 `NVDEC0` (`0xc2b0`) and dual `NVENC0/1` (`0xc2b7`),
/// including GP104 clock gating and `video_context_gp104` channel-context owners.
pub struct Gp104VideoRuntime<B> {
    loaded: bool,
    presence: Option<Gp104NvencPresence>,
    nvdec: Option<Gp104NvdecEngine>,
    nvdec_cg_loaded: bool,
    nvenc: [Option<Gp104NvencEngine>; NVENC_COUNT],
    nvenc_owners: [Option<Gp104EncoderOwner<B>>; NVENC_COUNT],
    nvenc_cg_loaded: [bool; NVENC_COUNT],
    nvenc_reset_bits: [Option<u8>; NVENC_COUNT],
    nvenc_rehold_pending: [bool; NVENC_COUNT],
    nvenc_isolated: [bool; NVENC_COUNT],
}

impl<B: AsMut<[u32]> + AsRef<[u32]>> Gp104VideoRuntime<B> {
    pub const fn new() -> Self {
        Self {
            loaded: false,
            presence: None,
            nvdec: None,
            nvdec_cg_loaded: false,
            nvenc: [None, None],
            nvenc_owners: [None, None],
            nvenc_cg_loaded: [false, false],
            nvenc_reset_bits: [None, None],
            nvenc_rehold_pending: [false, false],
            nvenc_isolated: [false, false],
        }
    }

    pub const fn is_loaded(&self) -> bool { self.loaded }
    pub const fn presence(&self) -> Option<Gp104NvencPresence> { self.presence }
    pub const fn nvdec(&self) -> Option<&Gp104NvdecEngine> { self.nvdec.as_ref() }
    pub fn nvenc(&self, instance: u32) -> Option<&Gp104NvencEngine> {
        self.nvenc.get(instance as usize)?.as_ref()
    }
    pub const fn nvdec_cg_loaded(&self) -> bool { self.nvdec_cg_loaded }
    pub fn nvenc_cg_loaded(&self, instance: u32) -> bool {
        self.nvenc_cg_loaded.get(instance as usize).copied().unwrap_or(false)
    }
    /// Returns whether `instance` has been isolated by [`Self::rc_reset_nvenc`].
    ///
    /// Out-of-range indices return `false` to match [`Self::nvenc_cg_loaded`] because no such
    /// slot exists or can be latched; internal access guards (`alloc_nvenc_channel`,
    /// `ready_nvenc_media`, `ready_nvenc_regs`) fail closed independently.
    pub fn nvenc_isolated(&self, instance: u32) -> bool {
        self.nvenc_isolated.get(instance as usize).copied().unwrap_or(false)
    }

    /// Returns `true` if any engine, owner, BLCG rollback, isolation, or reset-rehold obligation remains active.
    pub fn needs_cleanup(&self) -> bool {
        self.nvdec.is_some()
            || self.nvdec_cg_loaded
            || self.nvenc.iter().any(Option::is_some)
            || self.nvenc_owners.iter().any(Option::is_some)
            || self.nvenc_cg_loaded.iter().any(|&v| v)
            || self.nvenc_reset_bits.iter().any(Option::is_some)
            || self.nvenc_rehold_pending.iter().any(|&v| v)
            || self.nvenc_isolated.iter().any(|&v| v)
    }

    fn record_nvenc_slot(
        &mut self,
        idx: usize,
        engine: Gp104NvencEngine,
        cg_loaded: bool,
        reset_bit: u8,
    ) {
        self.nvenc[idx] = Some(engine);
        self.nvenc_cg_loaded[idx] = cg_loaded;
        self.nvenc_reset_bits[idx] = Some(reset_bit);
    }

    fn validate_load_config(cfg: &Gp104VideoLoadConfig<'_>) -> Result<(), NvStatus> {
        // Same validator the engine runs at the start of `state_load`. With `version == 0`
        // it checks the 49-bit DMA ceiling, because the hardware version is only known
        // after HWCFG1 is read; `state_load` then enforces the resolved ceiling.
        for (idx, slot) in cfg.nvenc.iter().enumerate() {
            let Some(slot) = slot else { continue };
            if slot.reset_bit != GP104_NVENC_RESET_BITS[idx] || slot.pte_selector > 3 {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            Gp104NvencEngine::validate_load_args(slot.engine_load_config())?;
        }
        Ok(())
    }

    fn nvenc_slot_blocked(&self, idx: usize) -> bool {
        !self.loaded || self.nvenc_isolated.get(idx).copied().unwrap_or(true)
    }

    fn has_active_channels(&self) -> bool {
        self.nvdec.as_ref().is_some_and(|e| e.alloc_count() != 0)
            || self.nvenc.iter().flatten().any(|e| e.alloc_count() != 0)
    }

    /// Loads `NVDEC0` (if enabled) and fuse-present `NVENC0/1` instances with GP104 BLCG/SLCG
    /// and `Gp104EncoderOwner` class registration. Validates arguments before any BAR0 access.
    /// `FALCON_SCTL.LSMODE` verification is deferred to `alloc_nvdec_channel` after optional
    /// scrub completion and lazy ACR bootstrap (matching `Gp104NvdecEngine`), so cold loads and
    /// reloads after ACR teardown succeed without requiring `LSMODE` up front. Unwinds started
    /// engines in reverse order on error and retains pending cleanup flags if rollback fails so
    /// [`Self::state_unload`] retries cleanly.
    pub fn state_load<S, F>(
        &mut self,
        io: &mut S,
        cfg: Gp104VideoLoadConfig<'_>,
        class_rows: impl Iterator<Item = (u32, u32)> + Clone,
        mut allocate_words: F,
    ) -> Result<Gp104NvencPresence, NvStatus>
    where
        S: ResetIo + ClockGatingServices,
        F: FnMut(u32, usize) -> Option<B>,
    {
        if self.loaded || self.needs_cleanup() {
            return Err(NvStatus::STATE_IN_USE);
        }
        Self::validate_load_config(&cfg)?;
        let presence = gp104_nvenc::probe_present_engines(io)?;
        self.presence = Some(presence);

        let load_res = (|| -> Result<(), NvStatus> {
            if cfg.enable_nvdec {
                let mut blcg = false;
                let cg = load_video_clock_gating(io, cfg.cg_inputs, NVDEC_TABLE, &mut blcg);
                self.nvdec_cg_loaded = blcg;
                cg?;
                self.nvdec = Gp104NvdecEngine::new(0, cfg.nvdec_ls_mode, cfg.nvdec_scrubbing);
            }
            for idx in 0..NVENC_COUNT {
                let instance = idx as u32;
                let Some(slot) = cfg.nvenc[idx] else { continue };
                if !presence.is_present(instance) {
                    continue;
                }
                let mut engine = Gp104NvencEngine::new(instance).ok_or(INVALID_STATE)?;
                let mut owner = Gp104EncoderOwner::new(instance as u8, slot.pte_selector)?;
                owner.load_registered_classes(
                    class_rows.clone(),
                    slot.suppressed_classes,
                    |n| allocate_words(instance, n),
                )?;
                let mut cg_loaded = false;
                let engine_res = engine.state_load(io, slot.engine_load_config(), |s, tbl| {
                    load_video_clock_gating(s, cfg.cg_inputs, tbl, &mut cg_loaded)
                });
                if let Err(err) = engine_res {
                    // Latch rollback if the engine is still out of reset or BLCG could not be
                    // cleared; retain the load-time reset bit until both engine and BLCG cleanup
                    // finish so `state_unload` validates caller bits before any MMIO.
                    if engine.needs_cleanup() || cg_loaded {
                        self.record_nvenc_slot(idx, engine, cg_loaded, slot.reset_bit);
                    }
                    return Err(err);
                }
                self.record_nvenc_slot(idx, engine, cg_loaded, slot.reset_bit);
                owner.finish_load(|| Ok(()))?;
                self.nvenc_owners[idx] = Some(owner);
            }
            Ok(())
        })();

        if let Err(err) = load_res {
            let _ = self.unwind_locked(io, self.nvenc_reset_bits, |_| Ok(()));
            if !self.needs_cleanup() {
                self.presence = None;
            }
            return Err(err);
        }
        self.loaded = true;
        Ok(presence)
    }

    pub fn alloc_nvdec_channel<R, D, A>(
        &mut self,
        io: &mut R,
        delay: D,
        cfg: Gp104NvdecAllocConfig,
        acr_bootstrap: A,
    ) -> Result<u32, NvStatus>
    where
        R: RegisterIo,
        D: FnMut(u32),
        A: FnMut(&mut R) -> Result<(), NvStatus>,
    {
        if !self.loaded {
            return Err(INVALID_STATE);
        }
        self.nvdec.as_mut().ok_or(INVALID_STATE)?.alloc_channel(io, delay, cfg, acr_bootstrap)
    }

    pub fn free_nvdec_channel(&mut self, class_id: u32) -> Result<u32, NvStatus> {
        self.nvdec.as_mut().ok_or(INVALID_STATE)?.free_channel(class_id)
    }

    pub fn alloc_nvenc_channel(
        &mut self,
        instance: u32,
        class_id: u32,
        param_bytes: u32,
    ) -> Result<u32, NvStatus> {
        let idx = usize::try_from(instance).map_err(|_| INVALID_STATE)?;
        if self.nvenc_slot_blocked(idx)
            || self.nvenc_owners.get(idx).and_then(Option::as_ref).is_none()
        {
            return Err(INVALID_STATE);
        }
        // Preserve parameter-size error precedence (`INVALID_ARGUMENT`) before checking
        // the owner's retained class list (`INVALID_CLASS`) and before mutating alloc_count.
        let _ = gp104_nvenc::resolve_class_engine_desc(class_id, param_bytes, instance)?;
        // The owner's retained class list is the gate; the engine only checks the hardware class.
        if self.ready_nvenc_media(instance, class_id).is_none() {
            return Err(INVALID_CLASS);
        }
        self.nvenc
            .get_mut(idx)
            .and_then(Option::as_mut)
            .ok_or(INVALID_STATE)?
            .alloc_channel(class_id, param_bytes, instance)
    }

    pub fn free_nvenc_channel(&mut self, instance: u32) -> Result<u32, NvStatus> {
        self.nvenc
            .get_mut(instance as usize)
            .and_then(Option::as_mut)
            .ok_or(INVALID_STATE)?
            .free_channel()
    }

    pub fn ready_nvenc_media(&self, instance: u32, class_id: u32) -> Option<Gp104ReadyMedia> {
        let idx = usize::try_from(instance).ok()?;
        if self.nvenc_slot_blocked(idx) {
            return None;
        }
        self.nvenc_owners.get(idx)?.as_ref()?.ready_media(class_id)
    }

    pub fn nvenc_media_contexts(
        &mut self,
        instance: u32,
        ready: Gp104ReadyMedia,
    ) -> Result<Gp104MediaContextOwner<'_, B>, NvStatus> {
        self.nvenc_owners
            .get_mut(instance as usize)
            .and_then(Option::as_mut)
            .ok_or(INVALID_STATE)?
            .media_contexts(ready)
    }

    fn ready_nvdec_regs(&self) -> Result<nvdec_gp104::Gp104NvdecRegisters, NvStatus> {
        if !self.loaded {
            return Err(INVALID_STATE);
        }
        Ok(self.nvdec.as_ref().ok_or(INVALID_STATE)?.regs())
    }

    /// Returns `(IRQSTAT & IRQMASK) != 0` for GP104 `NVDEC0` (`_nv028543rm`), failing closed
    /// when the runtime is unloaded, `NVDEC0` is absent, or a PRI fault occurs.
    pub fn is_nvdec_interrupt_pending<R: RegisterIo>(&self, io: &mut R) -> Result<bool, NvStatus> {
        nvdec_gp104::is_interrupt_pending(self.ready_nvdec_regs()?, io)
    }

    /// Services host-routed Falcon interrupts for GP104 `OBJBSP` (`NVDEC0`,
    /// `_nv046983rm` -> `_nv028741rm` -> `_nv028663rm`). Validates `mc_engine_idx` (`0x41` ->
    /// `ROBUST_CHANNEL_NVDEC0_ERROR` `0x44`) before touching BAR0.
    pub fn service_nvdec_interrupt<R: RegisterIo>(
        &self,
        io: &mut R,
        mc_engine_idx: u16,
    ) -> Result<NvdecInterruptOutcome, NvdecInterruptError> {
        let regs = self.ready_nvdec_regs().map_err(|status| NvdecInterruptError {
            status,
            partial: NvdecInterruptOutcome::empty(),
        })?;
        nvdec_gp104::service_interrupt(regs, io, mc_engine_idx)
    }

    /// Polls `NVDEC0` `FALCON_IDLESTATE` (`0x8_404c`) until zero, failing closed on PRI faults.
    pub fn wait_nvdec_idle<R: RegisterIo, D: FnMut(u32)>(
        &self,
        io: &mut R,
        max_polls: u32,
        delay_us: u32,
        delay: D,
    ) -> Result<u32, NvStatus> {
        nvdec_gp104::wait_idle(self.ready_nvdec_regs()?, io, max_polls, delay_us, delay)
    }

    fn ready_nvenc_regs(&self, instance: u32) -> Result<gp104_nvenc::EngineRegisters, NvStatus> {
        let idx = usize::try_from(instance).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let slot = self.nvenc.get(idx).ok_or(NvStatus::INVALID_ARGUMENT)?;
        if self.nvenc_slot_blocked(idx) {
            return Err(INVALID_STATE);
        }
        let engine = slot.as_ref().ok_or(INVALID_STATE)?;
        if !engine.is_loaded() {
            return Err(INVALID_STATE);
        }
        Ok(engine.regs())
    }

    /// Returns `(IRQSTAT & IRQMASK) != 0` for GP104 `OBJMSENC{0,1}` (`_nv046407rm` ->
    /// `_nv028543rm`), failing closed on out-of-range instance, unloaded/isolated engine, or
    /// PRI faults.
    pub fn is_nvenc_interrupt_pending<R: RegisterIo>(
        &self,
        io: &mut R,
        instance: u32,
    ) -> Result<bool, NvStatus> {
        self.ready_nvenc_regs(instance)?.is_interrupt_pending(io)
    }

    /// Services host-routed Falcon interrupts for GP104 `OBJMSENC{0,1}` (`_nv046422rm` ->
    /// `_nv028741rm` -> `_nv028663rm`). Validates `instance` and `mc_engine_idx`
    /// (`0x26 -> 0x2f` for `NVENC0`, `0x27 -> 0x41` for `NVENC1`) before touching BAR0.
    pub fn service_nvenc_interrupt<R: RegisterIo>(
        &self,
        io: &mut R,
        instance: u32,
        mc_engine_idx: u16,
    ) -> Result<NvencInterruptOutcome, NvencInterruptError> {
        let regs = self.ready_nvenc_regs(instance).map_err(|status| NvencInterruptError {
            status,
            partial: NvencInterruptOutcome {
                initial_pending: 0,
                acked: 0,
                rc_error: None,
                swgen0: false,
                swgen1: false,
                remaining_pending: None,
            },
        })?;
        regs.service_interrupt(io, mc_engine_idx)
    }

    /// Polls `OBJMSENC{0,1}` `FALCON_IDLESTATE` until zero, failing closed on PRI faults.
    pub fn wait_nvenc_idle<R: RegisterIo, D: FnMut(u32)>(
        &self,
        io: &mut R,
        instance: u32,
        max_polls: u32,
        delay_us: u32,
        delay: D,
    ) -> Result<u32, NvStatus> {
        self.ready_nvenc_regs(instance)?.wait_idle(io, max_polls, delay_us, delay)
    }

    /// Isolates and resets a single wedged `OBJMSENC{0,1}` slot without disturbing the healthy
    /// sibling encoder or `NVDEC0`.
    ///
    /// Validates `instance` and `reset_bit` before touching BAR0, latches the slot as isolated
    /// so new channel allocations, media-context allocations (including via saved tokens), IRQ
    /// servicing, and idle waits fail closed with `INVALID_STATE` even if reset fails mid-way,
    /// retires the class owner when no active channel or retained VA mapping blocks retirement
    /// (otherwise keeping it release-only for saved tokens), clears BLCG when the engine is still out of reset, and holds the
    /// slot in `PMC_ENABLE` reset. If `PMC_ENABLE` already shows the slot in reset while BLCG
    /// stays latched, keeps the engine in reset and defers BLCG clearing to [`Self::state_unload`]
    /// instead of transiently releasing reset on a wedged engine. If `alloc_count != 0`, retains
    /// the engine handle so callers can drain channels via [`Self::free_nvenc_channel`] before
    /// [`Self::state_unload`].
    pub fn rc_reset_nvenc<S: ResetIo + ClockGatingServices>(
        &mut self,
        io: &mut S,
        instance: u32,
        reset_bit: u8,
    ) -> Result<(), NvStatus> {
        let idx = usize::try_from(instance).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let slot = self.nvenc.get(idx).ok_or(NvStatus::INVALID_ARGUMENT)?;
        if !self.loaded {
            return Err(INVALID_STATE);
        }
        let engine = slot.as_ref().ok_or(INVALID_STATE)?;
        let expected_bit = self.nvenc_reset_bits[idx]
            .or_else(|| engine.active_reset_bit())
            .ok_or(INVALID_STATE)?;
        if reset_bit != expected_bit || 1u32.checked_shl(reset_bit.into()).is_none() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let table = engine.regs().clock_gating_table();
        let has_channels = engine.alloc_count() != 0;

        // stock divergence SD-5647: single-engine fail-closed RC reset/isolation policy;
        // latches isolation before reset MMIO and keeps owner release-only when contexts remain.
        self.nvenc_isolated[idx] = true;
        if let Some(owner) = self.nvenc_owners[idx].as_mut() {
            owner.isolate();
        }
        let mut first_err: Option<NvStatus> = None;
        let mut record = |e: NvStatus| { first_err.get_or_insert(e); };

        if !has_channels
            && self.nvenc_owners[idx].as_ref().is_some_and(|o| o.can_retire())
            && let Err(e) = self.retire_nvenc_owner(idx)
        {
            record(e);
        }

        if self.nvenc_cg_loaded[idx] {
            let Some((bit, mask, pmc)) =
                Self::read_nvenc_reset_state(io, Some(expected_bit), &mut record)
            else {
                return first_err.map_or(Ok(()), Err);
            };
            // stock divergence SD-5361: slot is already in PMC_ENABLE reset; never write BLCG
            // while in reset. Keep nvenc_cg_loaded latched and defer BLCG clear to
            // state_unload/unwind_locked instead of transiently releasing reset on a wedged engine.
            if pmc & mask == 0 {
                self.nvenc_rehold_pending[idx] = false;
                return first_err.map_or(Ok(()), Err);
            }
            self.nvenc_rehold_pending[idx] = true;
            if !self.clear_nvenc_blcg(io, idx, table, Some(bit), &mut record) {
                return first_err.map_or(Ok(()), Err);
            }
        }

        self.reset_nvenc_slot_engine(io, idx, Some(expected_bit), false, &mut record);
        self.clear_nvenc_slot_cleanup_if_done(idx);
        first_err.map_or(Ok(()), Err)
    }

    fn retire_nvenc_owner(&mut self, idx: usize) -> Result<(), NvStatus> {
        if let Some(owner) = self.nvenc_owners[idx].as_mut() {
            owner.retire()?;
            self.nvenc_owners[idx] = None;
        }
        Ok(())
    }

    /// Unloads active GP104 video engines in reverse order (`NVENC1` -> `NVENC0` -> `NVDEC0`),
    /// clearing BLCG before resetting each engine. Pre-validates active channel counts,
    /// reset bits, and all owner retirement preconditions non-destructively before retiring
    /// any owner or performing any BAR0 access, so a `STATE_IN_USE` refusal (e.g. a retained
    /// VA mapping on `NVENC0`) leaves both encoders loaded and usable. On a mid-teardown
    /// error, keeps the failed step latched for retry and unwinds remaining engines,
    /// returning the first error observed.
    pub fn state_unload<S, T>(
        &mut self,
        io: &mut S,
        nvenc_reset_bits: [Option<u8>; NVENC_COUNT],
        acr_teardown: T,
    ) -> Result<(), NvStatus>
    where
        S: ResetIo + ClockGatingServices,
        T: FnMut(&mut S) -> Result<(), NvStatus>,
    {
        if self.has_active_channels() {
            return Err(NvStatus::STATE_IN_USE);
        }
        for idx in 0..NVENC_COUNT {
            if let Some(expected) = self.nvenc_reset_bits[idx]
                .or_else(|| self.nvenc[idx].as_ref().and_then(Gp104NvencEngine::active_reset_bit))
            {
                match nvenc_reset_bits[idx] {
                    Some(bit) if bit == expected => {}
                    _ => return Err(NvStatus::INVALID_ARGUMENT),
                }
            }
        }
        for idx in 0..NVENC_COUNT {
            if let Some(owner) = self.nvenc_owners[idx].as_ref()
                && !owner.can_retire()
            {
                return Err(NvStatus::STATE_IN_USE);
            }
        }
        for idx in (0..NVENC_COUNT).rev() {
            self.retire_nvenc_owner(idx)?;
        }
        self.loaded = false;
        let res = self.unwind_locked(io, nvenc_reset_bits, acr_teardown);
        if !self.needs_cleanup() {
            self.presence = None;
        }
        res
    }

    /// Releases `mask` in `PMC_ENABLE` from a previously verified `pmc` word with `pmc & mask == 0`.
    /// Returns `Err((status, maybe_enabled))`: `maybe_enabled` is `true` when the enable write
    /// succeeded and readback failed or returned a PRI fault, so teardown restores reset when safe
    /// while keeping cleanup and the reset-rehold obligation latched.
    ///
    /// stock divergence SD-5361: 580.178.04 `_nv046446rm` does not clear BLCG or temporarily
    /// release `PMC_ENABLE` with a 2 us delay and verified readback during failed-load rollback.
    fn release_reset<S: ResetIo>(io: &mut S, pmc: u32, mask: u32) -> Result<(), (NvStatus, bool)> {
        io.write32(PMC_ENABLE, pmc | mask).map_err(|e| (e, false))?;
        io.delay_us(2);
        let check = match io.read32(PMC_ENABLE) {
            Ok(word) => word,
            Err(e) => return Err((e, true)),
        };
        if is_pri_fault_word(check) {
            return Err((INVALID_STATE, true));
        }
        if check & mask == 0 {
            return Err((INVALID_STATE, false));
        }
        Ok(())
    }

    fn rehold_nvenc_reset<S: ResetIo>(&mut self, io: &mut S, idx: usize, bit: u8) {
        if let Some(engine) = self.nvenc[idx].as_ref()
            && engine.regs().hold_reset(io, bit).is_ok()
        {
            self.nvenc_rehold_pending[idx] = false;
        }
    }

    fn clear_nvenc_blcg<S: ResetIo + ClockGatingServices>(
        &mut self,
        io: &mut S,
        idx: usize,
        table: u32,
        rehold_bit: Option<u8>,
        record: &mut impl FnMut(NvStatus),
    ) -> bool {
        match clock_gating::clear_blcg_for(io, ChipTable::Gp104, table) {
            Ok(()) => {
                self.nvenc_cg_loaded[idx] = false;
                true
            }
            Err(e) => {
                record(e);
                if let Some(bit) = rehold_bit {
                    self.rehold_nvenc_reset(io, idx, bit);
                }
                false
            }
        }
    }

    fn read_nvenc_reset_state<S: ResetIo>(
        io: &mut S,
        effective_bit: Option<u8>,
        record: &mut impl FnMut(NvStatus),
    ) -> Option<(u8, u32, u32)> {
        match effective_bit.and_then(|bit| 1u32.checked_shl(bit.into()).map(|mask| (bit, mask))) {
            Some((bit, mask)) => match io.read32(PMC_ENABLE) {
                Ok(pmc) if !is_pri_fault_word(pmc) => Some((bit, mask, pmc)),
                Ok(_) => { record(INVALID_STATE); None }
                Err(e) => { record(e); None }
            },
            None => { record(INVALID_STATE); None }
        }
    }

    fn reset_nvenc_slot_engine<S: ResetIo>(
        &mut self,
        io: &mut S,
        idx: usize,
        effective_bit: Option<u8>,
        allow_take: bool,
        record: &mut impl FnMut(NvStatus),
    ) {
        let Some(mut engine) = self.nvenc[idx].take() else {
            return;
        };
        let keep_for_channels = !allow_take && engine.alloc_count() != 0;
        let unload_res = match effective_bit {
            Some(bit) if !keep_for_channels && engine.active_reset_bit().is_some() => {
                engine.state_unload(io, bit)
            }
            Some(bit) => engine.regs().hold_reset(io, bit),
            None => Err(INVALID_STATE),
        };
        if let Err(e) = unload_res {
            record(e);
            if !allow_take {
                self.nvenc_rehold_pending[idx] = true;
            }
            self.nvenc[idx] = Some(engine);
        } else {
            self.nvenc_rehold_pending[idx] = false;
            if keep_for_channels {
                self.nvenc[idx] = Some(engine);
            }
        }
    }

    fn clear_nvenc_slot_cleanup_if_done(&mut self, idx: usize) {
        if !self.nvenc_cg_loaded[idx] && self.nvenc[idx].is_none() {
            self.nvenc_reset_bits[idx] = None;
            self.nvenc_rehold_pending[idx] = false;
            if self.nvenc_owners[idx].is_none() {
                self.nvenc_isolated[idx] = false;
            }
        }
    }

    fn unwind_locked<S, T>(
        &mut self,
        io: &mut S,
        nvenc_reset_bits: [Option<u8>; NVENC_COUNT],
        mut acr_teardown: T,
    ) -> Result<(), NvStatus>
    where
        S: ResetIo + ClockGatingServices,
        T: FnMut(&mut S) -> Result<(), NvStatus>,
    {
        let mut first_err: Option<NvStatus> = None;
        let mut record = |e: NvStatus| { first_err.get_or_insert(e); };

        for idx in (0..NVENC_COUNT).rev() {
            if let Err(e) = self.retire_nvenc_owner(idx) {
                record(e);
                continue;
            }
            let effective_bit = self.nvenc_reset_bits[idx]
                .or(nvenc_reset_bits[idx])
                .or_else(|| self.nvenc[idx].as_ref().and_then(Gp104NvencEngine::active_reset_bit));
            if self.nvenc_cg_loaded[idx] {
                let Some(table) = self.nvenc[idx].as_ref().map(|e| e.regs().clock_gating_table()) else {
                    self.nvenc_cg_loaded[idx] = false;
                    self.nvenc_reset_bits[idx] = None;
                    self.nvenc_rehold_pending[idx] = false;
                    self.nvenc_isolated[idx] = false;
                    continue;
                };
                // Check PMC_ENABLE before any BLCG write so teardown never writes BLCG to an
                // engine that is already in reset (e.g. hold_reset cleared PMC_ENABLE and then
                // failed its final read) and keeps the latch when reset state is unreadable.
                let reset_state = Self::read_nvenc_reset_state(io, effective_bit, &mut record);
                let rehold_bit = match reset_state {
                    None => continue,
                    // stock divergence SD-5361: engine is already in reset; never write BLCG while
                    // in reset. Perform a controlled recovery using the load-time reset bit:
                    // release reset, persist the rehold obligation until hold_reset is confirmed,
                    // clear BLCG, then fall through to re-assert reset via `hold_reset`/`state_unload`.
                    Some((bit, mask, pmc)) if pmc & mask == 0 => {
                        if let Err((e, maybe_enabled)) = Self::release_reset(io, pmc, mask) {
                            record(e);
                            if maybe_enabled {
                                self.nvenc_rehold_pending[idx] = true;
                                self.rehold_nvenc_reset(io, idx, bit);
                            }
                            continue;
                        }
                        self.nvenc_rehold_pending[idx] = true;
                        Some(bit)
                    }
                    // Keep a load-enabled engine out of reset so a retry can clear BLCG without
                    // PRI-faulting, unless an earlier recovery attempt still owes reset reassertion.
                    Some((bit, _, _)) => self.nvenc_rehold_pending[idx].then_some(bit),
                };
                if !self.clear_nvenc_blcg(io, idx, table, rehold_bit, &mut record) {
                    continue;
                }
            }
            self.reset_nvenc_slot_engine(io, idx, effective_bit, true, &mut record);
            self.clear_nvenc_slot_cleanup_if_done(idx);
        }
        // Clear NVDEC0 BLCG before unloading/tearing down ACR (strict reverse of state_load).
        if self.nvdec_cg_loaded {
            match clock_gating::clear_blcg_for(io, ChipTable::Gp104, NVDEC_TABLE) {
                Ok(()) => self.nvdec_cg_loaded = false,
                Err(e) => {
                    record(e);
                    return first_err.map_or(Ok(()), Err);
                }
            }
        }
        if let Some(mut nvdec) = self.nvdec.take()
            && let Err(e) = nvdec.unload(io, &mut acr_teardown)
        {
            record(e);
            self.nvdec = Some(nvdec);
        }
        first_err.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_core::gpu::{
        gp104_nvenc::{GP104_NVENC_ALLOC_PARAM_BYTES, GP104_NVENC_CLASS, GP104_NVENC_FUSE_REG},
        nvdec_gp104::GP104_NVDEC_CLASS,
        nvdec_hs_run::{CPUCTL, DMACTL, HWCFG1, PMC_ENABLE},
        video_falcon::{FALCON_IDLESTATE, FALCON_SCTL_LSMODE},
    };
    use nv_rs_core::le;
    use std::collections::BTreeMap;
    use std::vec::Vec;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MockOp {
        Read(u32),
        Write(u32, u32),
        Delay(u32),
    }

    #[derive(Default)]
    struct MockIo {
        regs: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        reads: Vec<u32>,
        ops: Vec<MockOp>,
        fail_w: Vec<(u32, Option<u32>)>,
        fail_r: Vec<(u32, Result<u32, NvStatus>)>,
        sticky_pmc: u32,
        unlatched_pmc: u32,
    }

    impl MockIo {
        fn gp104(fuse: u32) -> Self {
            let mut m = Self::default();
            m.regs.insert(GP104_NVENC_FUSE_REG, fuse);
            m.regs.insert(0x8_4240, FALCON_SCTL_LSMODE);
            for b in [0x1c_8000u32, 0x1c_c000] {
                for (o, v) in [(HWCFG1, 4), (0x108, 0x100), (0x118, 0x2), (0x294, 0x11)] { m.regs.insert(b + o, v); }
            }
            m
        }
    }

    impl RegisterIo for MockIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.reads.push(offset);
            self.ops.push(MockOp::Read(offset));
            if let Some(pos) = self.fail_r.iter().position(|(r, _)| *r == offset) {
                return self.fail_r.remove(pos).1;
            }
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if self.fail_w.iter().any(|&(r, v)| r == offset && v.is_none_or(|x| x == value)) { return Err(INVALID_STATE); }
            self.writes.push((offset, value));
            self.ops.push(MockOp::Write(offset, value));
            self.regs.insert(
                offset,
                if offset == PMC_ENABLE {
                    (value & !self.unlatched_pmc) | self.sticky_pmc
                } else if matches!(offset, 0x1c_8118 | 0x1c_c118) {
                    value | 2
                } else {
                    value
                },
            );
            Ok(())
        }
    }
    impl ResetIo for MockIo {
        fn delay_us(&mut self, us: u32) {
            self.ops.push(MockOp::Delay(us));
        }
        fn timeout_start(&mut self) -> Result<(), NvStatus> { Ok(()) }
        fn timeout_check(&mut self, _: u32) -> Result<NvStatus, NvStatus> { Ok(NvStatus::OK) }
    }
    impl ClockGatingServices for MockIo {
        fn feature_state(&mut self, _: u32, _: u32) -> Result<u32, NvStatus> { Ok(0) }
        fn record_feature(&mut self, _: u32, _: u32, _: bool) -> Result<(), NvStatus> { Ok(()) }
        fn graphics_select(&mut self) -> Result<(), NvStatus> { Ok(()) }
        fn graphics_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
        fn nv042890(&mut self) -> Result<bool, NvStatus> { Ok(false) }
        fn nv042924(&mut self) -> Result<(), NvStatus> { Ok(()) }
        fn nv042925(&mut self) -> Result<(), NvStatus> { Ok(()) }
        fn child_slot_118(&mut self, _: bool) -> Result<(), NvStatus> { Ok(()) }
        fn child_slot_178(&mut self, _: u32) -> Result<bool, NvStatus> { Ok(false) }
        fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> { Ok(0) }
        fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> { Ok(()) }
    }

    fn seg() -> ImageSegments {
        let mut raw = [0u8; 16];
        for (o, v) in [(0, 0), (4, 256), (8, 256), (12, 256)] { le::idx::put_u32(&mut raw, o, v); }
        ImageSegments::parse(&raw, 1024).unwrap()
    }
    fn slot(reset_bit: u8, addr: u64, segments: &ImageSegments) -> Gp104NvencSlotConfig<'_> {
        Gp104NvencSlotConfig { reset_bit, gpu_de0: 0x1340_00a1, skip_scrub: true, image_address: addr, segments, version: 0, pte_selector: 3, suppressed_classes: &[] }
    }
    fn classes() -> impl Iterator<Item = (u32, u32)> + Clone {
        [(GP104_NVENC_CLASS, 0xe97b_6c00), (GP104_NVENC_CLASS, 0xe97b_6c01)].into_iter()
    }
    const CG_IN: ClockGatingInputs = ClockGatingInputs { gpu_22c8: None, gpu_6d41: false };

    fn setup_nvenc1_in_reset() -> (MockIo, Gp104VideoRuntime<Vec<u32>>) {
        let s = seg();
        let cfg = Gp104VideoLoadConfig {
            enable_nvdec: false,
            nvdec_ls_mode: false,
            nvdec_scrubbing: false,
            cg_inputs: CG_IN,
            nvenc: [None, Some(slot(19, 0x20_0000, &s))],
        };
        let mut io = MockIo::gp104(0x1); // fuse enables only NVENC1
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        io.fail_w = vec![(0x1c_c134, None), (0x1c_cf20, Some(0))];
        assert_eq!(rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && !rt.nvenc_rehold_pending[1]);
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        io.fail_w.clear();
        io.writes.clear();
        io.reads.clear();
        io.ops.clear();
        (io, rt)
    }

    fn assert_nvenc1_reset_recovery_retry(
        rt: &mut Gp104VideoRuntime<Vec<u32>>,
        io: &mut MockIo,
    ) {
        let bit1 = GP104_NVENC_RESET_BITS[1];
        let mask1 = 1u32 << bit1;
        io.writes.clear();
        io.ops.clear();
        rt.state_unload(io, [None, Some(bit1)], |_| Ok(())).unwrap();
        assert!(
            !rt.needs_cleanup()
                && rt.nvenc(1).is_none()
                && !rt.nvenc_cg_loaded(1)
                && !rt.nvenc_rehold_pending[1]
        );
        assert_eq!(
            &io.ops[..4],
            &[
                MockOp::Read(PMC_ENABLE),
                MockOp::Write(PMC_ENABLE, mask1),
                MockOp::Delay(2),
                MockOp::Read(PMC_ENABLE),
            ]
        );
        let blcg_op = io.ops.iter().position(|op| *op == MockOp::Write(0x1c_cf20, 0)).unwrap();
        let hold_op = io.ops.iter().position(|op| *op == MockOp::Write(PMC_ENABLE, 0)).unwrap();
        assert!(3 < blcg_op && blcg_op < hold_op);
        assert_eq!(io.regs.get(&0x1c_cf20), Some(&0));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & mask1, 0);
    }

    #[test]
    fn runtime_full_load_cg_order_guards_and_reverse_unload() {
        let s = seg();
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();

        let bad_pte = Gp104NvencSlotConfig { pte_selector: 4, ..slot(18, 0x10_0000, &s) };
        for pair in [
            (Some(slot(32, 0x10_0000, &s)), None),
            (Some(slot(18, 0x10_0000, &s)), Some(slot(18, 0x20_0000, &s))),
            (Some(slot(19, 0x10_0000, &s)), Some(slot(18, 0x20_0000, &s))), // swapped instance bits
            (Some(slot(19, 0x10_0000, &s)), None), // NVENC0 with NVENC1's bit
            (None, Some(slot(18, 0x20_0000, &s))), // NVENC1 with NVENC0's bit
            (Some(slot(18, 0, &s)), None),
            (Some(slot(18, 0x10_0001, &s)), None),
            (Some(bad_pte), None),
            (Some(Gp104NvencSlotConfig { version: 0x40, ..slot(18, 1u64 << 40, &s) }), None),
        ] {
            let cfg = Gp104VideoLoadConfig { enable_nvdec: true, nvdec_ls_mode: true, nvdec_scrubbing: false, cg_inputs: CG_IN, nvenc: [pair.0, pair.1] };
            assert_eq!(rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])), Err(NvStatus::INVALID_ARGUMENT));
        }
        assert!(io.reads.is_empty() && io.writes.is_empty());

        let cfg = Gp104VideoLoadConfig { enable_nvdec: true, nvdec_ls_mode: true, nvdec_scrubbing: false, cg_inputs: CG_IN, nvenc: [Some(slot(18, 0x10_0000, &s)), Some(slot(19, 0x20_0000, &s))] };
        let pres = rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        assert!(pres.nvenc0 && pres.nvenc1 && rt.is_loaded() && rt.nvdec_cg_loaded() && rt.nvenc_cg_loaded(0) && rt.nvenc_cg_loaded(1));
        for (blcg, slcg) in [(0x8_5320u32, 0x8_4134u32), (0x1c_8f20, 0x1c_8134), (0x1c_cf20, 0x1c_c134)] {
            assert!(io.writes.iter().position(|w| w.0 == blcg).unwrap() < io.writes.iter().position(|w| w.0 == slcg).unwrap());
        }

        assert_eq!(rt.alloc_nvenc_channel(0, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Ok(1));
        assert_eq!(rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())), Err(NvStatus::STATE_IN_USE));
        assert_eq!(rt.free_nvenc_channel(0), Ok(0));
        let ops_before = io.writes.len();
        assert_eq!(rt.state_unload(&mut io, [Some(19), Some(18)], |_| Ok(())), Err(NvStatus::INVALID_ARGUMENT));
        assert_eq!(io.writes.len(), ops_before);
        let ready = rt.ready_nvenc_media(1, GP104_NVENC_CLASS).expect("ready token");
        assert!(rt.nvenc_media_contexts(1, ready).is_ok());

        // Failed NVENC1 BLCG clear latches nvenc_cg_loaded(1) and keeps PMC bit 19 out of reset.
        io.writes.clear();
        io.fail_w = vec![(0x1c_cf20, Some(0))];
        assert_eq!(rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(!rt.is_loaded() && rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && !rt.nvenc_cg_loaded(0) && !rt.nvdec_cg_loaded());
        assert_ne!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert_eq!(rt.alloc_nvenc_channel(1, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Err(INVALID_STATE));
        // Retry clears 0x1c_cf20 before resetting NVENC1 in PMC_ENABLE.
        io.fail_w.clear();
        io.writes.clear();
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1));
        let blcg_pos = io.writes.iter().position(|w| *w == (0x1c_cf20, 0)).unwrap();
        let pmc_pos = io.writes.iter().position(|w| w.0 == PMC_ENABLE && (w.1 & (1 << 19)) == 0).unwrap();
        assert!(blcg_pos < pmc_pos);
        assert_eq!((io.regs.get(&0x8_5320), io.regs.get(&0x1c_8f20), io.regs.get(&0x1c_cf20)), (Some(&0), Some(&0), Some(&0)));

        // Reload and verify reverse unload order (NVENC1 -> NVENC0 -> NVDEC0).
        rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        io.writes.clear();
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        let i1 = io.writes.iter().position(|w| *w == (0x1c_cf20, 0)).unwrap();
        let i0 = io.writes.iter().position(|w| *w == (0x1c_8f20, 0)).unwrap();
        let id = io.writes.iter().position(|w| *w == (0x8_5320, 0)).unwrap();
        assert!(i1 < i0 && i0 < id);
    }

    #[test]
    fn runtime_nvenc_alloc_requires_registered_owner_class() {
        let s = seg();
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        let suppressed = [GP104_NVENC_CLASS];
        let nv0 = Gp104NvencSlotConfig { suppressed_classes: &suppressed, ..slot(18, 0x10_0000, &s) };
        let cfg = Gp104VideoLoadConfig { enable_nvdec: false, nvdec_ls_mode: false, nvdec_scrubbing: false, cg_inputs: CG_IN, nvenc: [Some(nv0), Some(slot(19, 0x20_0000, &s))] };
        rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();

        // NVENC0 suppresses the class: invalid parameter size still returns INVALID_ARGUMENT first,
        // then the valid-sized request is rejected with INVALID_CLASS before incrementing alloc_count.
        assert_eq!(rt.alloc_nvenc_channel(0, 0, 0), Err(NvStatus::INVALID_ARGUMENT));
        assert_eq!(rt.alloc_nvenc_channel(0, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Err(INVALID_CLASS));
        assert_eq!(rt.nvenc(0).map(Gp104NvencEngine::alloc_count), Some(0));
        assert_eq!(rt.alloc_nvenc_channel(1, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Ok(1));
        assert_eq!(rt.free_nvenc_channel(1), Ok(0));
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup());
    }

    #[test]
    fn runtime_partial_fuse_ls_gate_and_rollback_symmetry() {
        let s = seg();
        let mut io = MockIo::gp104(0x1); // fuse enables only NVENC1
        let cfg = Gp104VideoLoadConfig { enable_nvdec: true, nvdec_ls_mode: true, nvdec_scrubbing: false, cg_inputs: CG_IN, nvenc: [Some(slot(18, 0x10_0000, &s)), Some(slot(19, 0x20_0000, &s))] };
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();

        // LSMODE verification is deferred to `alloc_nvdec_channel` regardless of `nvdec_scrubbing`.
        io.regs.insert(0x8_4240, 0);
        io.reads.clear();
        for scrubbing in [false, true] {
            let load_cfg = Gp104VideoLoadConfig { nvdec_scrubbing: scrubbing, ..cfg };
            rt.state_load(&mut io, load_cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
            assert!(rt.is_loaded() && rt.nvdec_cg_loaded() && rt.nvenc_cg_loaded(1));
            rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
            assert!(!rt.needs_cleanup());
        }
        assert!(!io.reads.contains(&0x8_4240));
        io.regs.insert(0x8_4240, FALCON_SCTL_LSMODE);

        // NVENC1 SLCG fault rolls back BOTH NVDEC0 (0x8_5320) and NVENC1 (0x1c_cf20) BLCG.
        io.fail_w = vec![(0x1c_c134, None)];
        assert_eq!(rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])), Err(INVALID_STATE));
        assert!(!rt.is_loaded() && !rt.needs_cleanup());
        assert_eq!((io.regs.get(&0x8_5320), io.regs.get(&0x1c_cf20)), (Some(&0), Some(&0)));

        // When SLCG and BLCG clear both fail while hold_reset succeeds, preserve
        // nvenc_cg_loaded(1) and keep the engine in reset after recovery attempt fails.
        io.fail_w = vec![(0x1c_c134, None), (0x1c_cf20, Some(0))];
        io.writes.clear();
        assert_eq!(rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])), Err(INVALID_STATE));
        assert!(!rt.is_loaded() && rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && !rt.nvdec_cg_loaded());
        assert_eq!(rt.nvenc(1).and_then(Gp104NvencEngine::active_reset_bit), None);
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert_eq!(io.regs.get(&0x1c_cf20), Some(&0xc042));
        assert!(io.writes.contains(&(0x1c_cf20, 0xc042)));
        // Retrying unload after faults clear recovers without manually modifying PMC_ENABLE:
        // release reset, clear BLCG, then re-assert reset.
        io.fail_w.clear();
        io.writes.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1));
        let rel_pos = io.writes.iter().position(|w| w.0 == PMC_ENABLE && (w.1 & (1 << 19)) != 0).unwrap();
        let blcg_pos = io.writes.iter().position(|w| *w == (0x1c_cf20, 0)).unwrap();
        let hold_pos = io.writes.iter().position(|w| w.0 == PMC_ENABLE && (w.1 & (1 << 19)) == 0).unwrap();
        assert!(rel_pos < blcg_pos && blcg_pos < hold_pos);
        assert_eq!(io.regs.get(&0x1c_cf20), Some(&0));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);

        // Sticky PMC_ENABLE keeps cleanup latched; retry unload clears PMC and BLCG.
        io.sticky_pmc = 1 << 19;
        io.fail_w = vec![(0x1c_c134, None)];
        assert_eq!(rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])), Err(INVALID_STATE));
        assert!(!rt.is_loaded() && rt.needs_cleanup());
        assert_eq!(rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])), Err(NvStatus::STATE_IN_USE));
        io.sticky_pmc = 0;
        io.fail_w.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1) && !rt.nvdec_cg_loaded());
        assert_eq!((io.regs.get(&0x8_5320), io.regs.get(&0x1c_cf20)), (Some(&0), Some(&0)));

        // If PMC_ENABLE reads back as a PRI fault, keep BLCG latched and skip BLCG writes.
        // Once readable again (even if 0 / in reset), retry recovers cleanly without manual edits.
        io.sticky_pmc = 1 << 19;
        io.fail_w = vec![(0x1c_c134, None), (0x1c_cf20, Some(0))];
        assert_eq!(rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1));
        io.sticky_pmc = 0;
        io.fail_w.clear();
        io.regs.insert(PMC_ENABLE, 0xbadf_5044);
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1));
        assert!(!io.writes.iter().any(|w| w.0 == 0x1c_cf20));
        io.regs.insert(PMC_ENABLE, 0);
        io.writes.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1));
        assert_eq!(io.regs.get(&0x1c_cf20), Some(&0));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
    }

    #[test]
    fn runtime_nvdec_channel_lifecycle_blcg_defer_and_pri_fault() {
        let mut io = MockIo::gp104(0x3); // fuse disables both NVENC instances
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        let cfg = Gp104VideoLoadConfig { enable_nvdec: true, nvdec_ls_mode: true, nvdec_scrubbing: false, cg_inputs: CG_IN, nvenc: [None, None] };

        // A PRI fault on FALCON_SCTL does not block state_load; alloc_nvdec_channel fails closed
        // after lazy ACR bootstrap before touching ITFEN or CPUCTL.
        let alloc_cfg = nv_rs_core::gpu::nvdec_gp104::Gp104NvdecAllocConfig { class_id: GP104_NVDEC_CLASS, bootvec: 0, max_polls: 4, delay_us: 1 };
        io.regs.insert(0x8_4240, 0xbadf_5044);
        io.reads.clear();
        let pres = rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        assert!(!pres.any_present() && rt.is_loaded() && rt.nvdec_cg_loaded());
        assert!(!io.reads.contains(&0x8_4240));
        io.writes.clear();
        let (mut pri_booted, mut pri_torn_down) = (false, false);
        assert_eq!(
            rt.alloc_nvdec_channel(&mut io, |_| {}, alloc_cfg, |_| { pri_booted = true; Ok(()) }),
            Err(INVALID_STATE)
        );
        assert!(pri_booted && rt.nvdec().map(Gp104NvdecEngine::alloc_count) == Some(0));
        assert!(!io.writes.iter().any(|&(r, _)| matches!(r, 0x8_4048 | 0x8_4100)));
        rt.state_unload(&mut io, [None, None], |_| { pri_torn_down = true; Ok(()) }).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvdec_cg_loaded() && pri_torn_down);

        io.regs.insert(0x8_4240, FALCON_SCTL_LSMODE);
        io.regs.insert(0x8_4000 + DMACTL, 1);
        io.regs.insert(0x8_4000 + CPUCTL, 0);
        io.regs.insert(0x8_4000 + FALCON_IDLESTATE, 0);
        let pres = rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        assert!(!pres.any_present() && rt.is_loaded() && rt.nvdec_cg_loaded());

        let (mut acr_booted, mut acr_torn_down) = (false, false);
        assert_eq!(rt.alloc_nvdec_channel(&mut io, |_| {}, alloc_cfg, |_| { acr_booted = true; Ok(()) }), Ok(1));
        assert!(acr_booted);
        assert_eq!(rt.state_unload(&mut io, [None, None], |_| { acr_torn_down = true; Ok(()) }), Err(NvStatus::STATE_IN_USE));
        assert!(!acr_torn_down);
        assert_eq!(rt.free_nvdec_channel(GP104_NVDEC_CLASS), Ok(0));

        io.fail_w = vec![(0x8_5320, Some(0))];
        assert_eq!(rt.state_unload(&mut io, [None, None], |_| { acr_torn_down = true; Ok(()) }), Err(INVALID_STATE));
        assert!(!rt.is_loaded() && rt.needs_cleanup() && rt.nvdec_cg_loaded() && !acr_torn_down);

        io.fail_w.clear();
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, None], |_| Err(INVALID_STATE)), Err(INVALID_STATE));
        assert!(!rt.is_loaded() && rt.needs_cleanup() && !rt.nvdec_cg_loaded() && rt.nvdec().is_some() && !acr_torn_down);
        assert!(io.writes.contains(&(0x8_5320, 0)));

        // Retrying after ACR teardown recovers completes cleanup without repeating BLCG clear.
        io.writes.clear();
        rt.state_unload(&mut io, [None, None], |_| { acr_torn_down = true; Ok(()) }).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvdec_cg_loaded() && rt.nvdec().is_none() && acr_torn_down);
        assert!(!io.writes.iter().any(|&(r, _)| r == 0x8_5320));
    }

    #[test]
    fn runtime_nvdec_cold_load_defers_lsmode_until_acr_bootstrap() {
        let s = seg();
        let mut io = MockIo::gp104(0);
        io.regs.insert(0x8_4240, 0); // cold boot: LSMODE clear before ACR bootstrap
        io.regs.insert(0x8_4000 + DMACTL, 1);
        io.regs.insert(0x8_4000 + CPUCTL, 0);
        io.regs.insert(0x8_4000 + FALCON_IDLESTATE, 0);
        let cfg = Gp104VideoLoadConfig {
            enable_nvdec: true,
            nvdec_ls_mode: true,
            nvdec_scrubbing: false,
            cg_inputs: CG_IN,
            nvenc: [Some(slot(18, 0x10_0000, &s)), Some(slot(19, 0x20_0000, &s))],
        };
        let alloc_cfg = nv_rs_core::gpu::nvdec_gp104::Gp104NvdecAllocConfig {
            class_id: GP104_NVDEC_CLASS,
            bootvec: 0,
            max_polls: 4,
            delay_us: 1,
        };
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();

        // Cold load succeeds with LSMODE clear and brings up both NVENC instances.
        let pres = rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        assert!(pres.nvenc0 && pres.nvenc1 && rt.is_loaded());
        assert!(rt.nvdec_cg_loaded() && rt.nvenc_cg_loaded(0) && rt.nvenc_cg_loaded(1));
        assert!(!io.reads.contains(&0x8_4240));

        // If ACR bootstrap leaves LSMODE clear, alloc_nvdec_channel still fails closed.
        io.writes.clear();
        assert_eq!(
            rt.alloc_nvdec_channel(&mut io, |_| {}, alloc_cfg, |_| Ok(())),
            Err(INVALID_STATE)
        );
        assert_eq!(rt.nvdec().map(Gp104NvdecEngine::alloc_count), Some(0));
        assert!(!io.writes.iter().any(|&(r, _)| matches!(r, 0x8_4048 | 0x8_4100)));
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();

        // When ACR bootstrap establishes LSMODE, cold load -> alloc -> teardown (clearing LSMODE)
        // -> reload -> alloc succeeds cleanly.
        let mut boots = 0u32;
        let mut teardowns = 0u32;
        for _ in 0..2 {
            assert_eq!(io.regs.get(&0x8_4240).copied(), Some(0));
            io.reads.clear();
            rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
            assert!(!io.reads.contains(&0x8_4240));
            assert_eq!(
                rt.alloc_nvdec_channel(&mut io, |_| {}, alloc_cfg, |m| {
                    boots += 1;
                    m.regs.insert(0x8_4240, FALCON_SCTL_LSMODE);
                    Ok(())
                }),
                Ok(1)
            );
            assert_eq!(rt.free_nvdec_channel(GP104_NVDEC_CLASS), Ok(0));
            rt.state_unload(&mut io, [Some(18), Some(19)], |m| {
                teardowns += 1;
                m.regs.insert(0x8_4240, 0);
                Ok(())
            })
            .unwrap();
            assert!(!rt.needs_cleanup());
        }
        assert_eq!((boots, teardowns), (2, 2));
    }

    #[test]
    fn runtime_reset_bit_retained_and_blcg_reset_recovery() {
        // SLCG and BLCG clear fail while hold_reset succeeds: engine.active_reset_bit() is None,
        // NVENC1 is in reset, and the runtime retains bit 19 with the pending BLCG latch.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        assert_eq!(rt.nvenc(1).and_then(Gp104NvencEngine::active_reset_bit), None);

        // Mismatched or missing reset bit is rejected BEFORE any MMIO even when active_reset_bit is None.
        io.reads.clear();
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, Some(18)], |_| Ok(())), Err(NvStatus::INVALID_ARGUMENT));
        assert_eq!(rt.state_unload(&mut io, [None, None], |_| Ok(())), Err(NvStatus::INVALID_ARGUMENT));
        assert!(io.reads.is_empty() && io.writes.is_empty());

        // Recovery releases reset and clears BLCG, then fails re-asserting reset: BLCG latch clears
        // while engine and retained reset bit stay latched so retry finishes hold_reset.
        io.fail_w = vec![(PMC_ENABLE, Some(0))];
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(!rt.nvenc_cg_loaded(1) && rt.nvenc(1).is_some() && rt.needs_cleanup());
        assert_eq!(io.regs.get(&0x1c_cf20), Some(&0));
        let rel_pos = io.writes.iter().position(|w| w.0 == PMC_ENABLE && (w.1 & (1 << 19)) != 0).unwrap();
        let blcg_pos = io.writes.iter().position(|w| *w == (0x1c_cf20, 0)).unwrap();
        assert!(rel_pos < blcg_pos);

        // Retained reset bit is still enforced before MMIO while only hold_reset remains pending.
        io.reads.clear();
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, Some(18)], |_| Ok(())), Err(NvStatus::INVALID_ARGUMENT));
        assert!(io.reads.is_empty() && io.writes.is_empty());

        // Retry completes hold_reset cleanly and clears all retained state.
        io.fail_w.clear();
        io.writes.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && rt.nvenc(1).is_none() && !rt.nvenc_cg_loaded(1));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
    }

    #[test]
    fn runtime_reset_readback_failure_restores_reset_when_safe() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        // 1. Transient readback error after successful PMC enable write restores reset via
        //    hold_reset, keeps cleanup latched, and preserves the readback error.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.fail_r = vec![(PMC_ENABLE, Ok(0)), (PMC_ENABLE, Err(TIMEOUT))];
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(TIMEOUT));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc(1).is_some());
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert!(!io.writes.iter().any(|w| w.0 == 0x1c_cf20));
        let rel_pos = io.writes.iter().position(|w| *w == (PMC_ENABLE, 1 << 19)).unwrap();
        let hold_pos = io.writes.iter().position(|w| *w == (PMC_ENABLE, 0)).unwrap();
        assert!(rel_pos < hold_pos);
        assert_nvenc1_reset_recovery_retry(&mut rt, &mut io);

        // 2. Transient PRI fault on PMC enable readback also restores reset safely.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.fail_r = vec![(PMC_ENABLE, Ok(0)), (PMC_ENABLE, Ok(0xbadf_5044))];
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc(1).is_some());
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert!(!io.writes.iter().any(|w| w.0 == 0x1c_cf20));
        let rel_pos = io.writes.iter().position(|w| *w == (PMC_ENABLE, 1 << 19)).unwrap();
        let hold_pos = io.writes.iter().position(|w| *w == (PMC_ENABLE, 0)).unwrap();
        assert!(rel_pos < hold_pos);
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1));

        // 3. Persistent PMC_ENABLE read failure prevents unsafe blind writes in hold_reset;
        //    cleanup stays latched and retry clears BLCG directly when PMC is readable again.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.fail_r = vec![
            (PMC_ENABLE, Ok(0)),
            (PMC_ENABLE, Err(TIMEOUT)),
            (PMC_ENABLE, Err(TIMEOUT)),
        ];
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(TIMEOUT));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc(1).is_some());
        assert_eq!(io.writes, vec![(PMC_ENABLE, 1 << 19)]);
        assert_eq!(io.reads, vec![PMC_ENABLE, PMC_ENABLE, PMC_ENABLE]);
        assert_ne!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        io.writes.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1));
        let blcg_pos = io.writes.iter().position(|w| *w == (0x1c_cf20, 0)).unwrap();
        let hold_pos = io.writes.iter().position(|w| *w == (PMC_ENABLE, 0)).unwrap();
        assert!(blcg_pos < hold_pos);

        // 4. Transient readback error where hold_reset write fails keeps cleanup latched
        //    and preserves the initial readback error until retry clears both.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.fail_r = vec![(PMC_ENABLE, Ok(0)), (PMC_ENABLE, Err(TIMEOUT))];
        io.fail_w = vec![(PMC_ENABLE, Some(0))];
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(TIMEOUT));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc(1).is_some());
        assert_ne!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert!(io.writes.contains(&(PMC_ENABLE, 1 << 19)));
        assert!(io.writes.contains(&(0x1c_c014, u32::MAX))); // hold_reset ran before PMC write failed
        assert!(!io.writes.iter().any(|w| w.0 == 0x1c_cf20));
        io.fail_w.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);

        // 5. Enable write that does not latch into PMC_ENABLE (readable non-fault readback with
        //    bit clear) skips hold_reset, leaves no rehold obligation, keeps cleanup latched, and
        //    recovers on retry once writes latch.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.unlatched_pmc = 1 << 19;
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && !rt.nvenc_rehold_pending[1] && rt.nvenc(1).is_some());
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert_eq!(io.writes, vec![(PMC_ENABLE, 1 << 19)]);
        assert_eq!(io.reads, vec![PMC_ENABLE, PMC_ENABLE]);
        assert_eq!(
            io.ops,
            vec![
                MockOp::Read(PMC_ENABLE),
                MockOp::Write(PMC_ENABLE, 1 << 19),
                MockOp::Delay(2),
                MockOp::Read(PMC_ENABLE),
            ]
        );
        io.unlatched_pmc = 0;
        assert_nvenc1_reset_recovery_retry(&mut rt, &mut io);

        // 6. PMC enable write error skips hold_reset and extra reads, keeps cleanup latched,
        //    and retry recovers cleanly once writes succeed.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.fail_w = vec![(PMC_ENABLE, Some(1 << 19))];
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc(1).is_some());
        assert!(io.writes.is_empty());
        assert_eq!(io.reads, vec![PMC_ENABLE]);
        assert_eq!(io.ops, vec![MockOp::Read(PMC_ENABLE)]);
        io.fail_w.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1));
        assert_eq!(io.regs.get(&0x1c_cf20), Some(&0));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
    }

    #[test]
    fn runtime_recovery_persists_rehold_obligation_across_chained_failures() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        // 1. Recovery releases reset, clear_blcg_for fails, AND hold_reset fails: obligation stays
        //    persisted even though PMC_ENABLE now reads enabled.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.fail_w = vec![(0x1c_cf20, Some(0)), (PMC_ENABLE, Some(0))];
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc_rehold_pending[1]);
        assert_ne!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert!(io.writes.contains(&(PMC_ENABLE, 1 << 19)));
        assert!(io.writes.contains(&(0x1c_c014, u32::MAX))); // hold_reset ran before PMC write failed

        // 2. Retry while PMC_ENABLE still reads enabled and clear_blcg_for fails again:
        //    hold_reset IS attempted again and the obligation stays persisted while failing.
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc_rehold_pending[1]);
        assert_ne!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert!(io.writes.contains(&(0x1c_c014, u32::MAX)));

        // 3. Retry where clear_blcg_for still fails, now hold_reset succeeds:
        //    reset is restored and the rehold obligation clears while BLCG stays latched.
        io.fail_w = vec![(0x1c_cf20, Some(0))];
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && !rt.nvenc_rehold_pending[1]);
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert!(io.writes.contains(&(PMC_ENABLE, 0)));

        // 4. Final retry after faults clear releases reset, clears BLCG, and re-holds reset cleanly.
        io.fail_w.clear();
        io.writes.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1) && !rt.nvenc_rehold_pending[1]);
        assert!(rt.nvenc(1).is_none());
        let rel_pos = io.writes.iter().position(|w| w.0 == PMC_ENABLE && (w.1 & (1 << 19)) != 0).unwrap();
        let blcg_pos = io.writes.iter().position(|w| *w == (0x1c_cf20, 0)).unwrap();
        let hold_pos = io.writes.iter().position(|w| w.0 == PMC_ENABLE && (w.1 & (1 << 19)) == 0).unwrap();
        assert!(rel_pos < blcg_pos && blcg_pos < hold_pos);
        assert_eq!(io.regs.get(&0x1c_cf20), Some(&0));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);

        // 5. Same persistence when release_reset readback fails AND hold_reset fails:
        //    next retry sees PMC_ENABLE enabled, fails BLCG clear, and still retries hold_reset.
        let (mut io, mut rt) = setup_nvenc1_in_reset();
        io.fail_r = vec![(PMC_ENABLE, Ok(0)), (PMC_ENABLE, Err(TIMEOUT))];
        io.fail_w = vec![(PMC_ENABLE, Some(0))];
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(TIMEOUT));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && rt.nvenc_rehold_pending[1]);
        assert_ne!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        io.fail_w = vec![(0x1c_cf20, Some(0))];
        io.writes.clear();
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(INVALID_STATE));
        assert!(rt.needs_cleanup() && rt.nvenc_cg_loaded(1) && !rt.nvenc_rehold_pending[1]);
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        assert!(io.writes.contains(&(0x1c_c014, u32::MAX)));
        io.fail_w.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_cg_loaded(1) && !rt.nvenc_rehold_pending[1]);
    }

    #[test]
    fn runtime_unload_refused_by_nvenc0_retained_va_keeps_both_encoders_usable() {
        use nv_rs_core::gpu::video_context_gp104::{
            ContextAperture, ContextMapError, Gp104VideoContextMemory, RecordedContext,
        };

        #[derive(Default)]
        struct RetainedVaMem {
            recorded: Option<(u32, u32, RecordedContext<u32>)>,
        }
        impl Gp104VideoContextMemory for RetainedVaMem {
            type Channel = u32;
            type Descriptor = u32;

            fn lookup(
                &mut self,
                ch: u32,
                eng: u32,
            ) -> Result<Option<RecordedContext<u32>>, NvStatus> {
                Ok(self
                    .recorded
                    .filter(|&(c, e, _)| c == ch && e == eng)
                    .map(|(_, _, r)| r))
            }
            fn describe(&mut self, _: u32, _: u32, _: u32) -> Result<u32, NvStatus> {
                Ok(0x42)
            }
            fn attach_gpu(&mut self, _: u32) -> Result<(), NvStatus> {
                Ok(())
            }
            fn allocate(&mut self, _: u32, _: &[ContextAperture]) -> Result<(), NvStatus> {
                Ok(())
            }
            fn clear_cpu(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
                Ok(())
            }
            fn record(
                &mut self,
                ch: u32,
                eng: u32,
                record: RecordedContext<u32>,
            ) -> Result<(), NvStatus> {
                self.recorded = Some((ch, eng, record));
                Ok(())
            }
            fn reusable(&mut self, _: u32) -> bool {
                false
            }
            fn map_gpu(&mut self, _: u32, _: u32) -> Result<(), ContextMapError> {
                Err(ContextMapError {
                    status: INVALID_STATE,
                    retained_va: Some(0x1000_0000),
                })
            }
            fn detach(&mut self, ch: u32, eng: u32) -> Result<(), NvStatus> {
                if self.recorded.is_some_and(|(c, e, _)| c == ch && e == eng) {
                    Ok(())
                } else {
                    Err(INVALID_STATE)
                }
            }
            fn forget(&mut self, ch: u32, eng: u32) {
                if self.recorded.is_some_and(|(c, e, _)| c == ch && e == eng) {
                    self.recorded = None;
                }
            }
            fn free(&mut self, _: u32) {}
            fn destroy(&mut self, _: u32) {}
        }

        let s = seg();
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        let cfg = Gp104VideoLoadConfig {
            enable_nvdec: false,
            nvdec_ls_mode: false,
            nvdec_scrubbing: false,
            cg_inputs: CG_IN,
            nvenc: [Some(slot(18, 0x10_0000, &s)), Some(slot(19, 0x20_0000, &s))],
        };
        let pres = rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        assert!(pres.nvenc0 && pres.nvenc1 && rt.is_loaded());

        // Retain a VA mapping on NVENC0 while NVENC1 remains completely idle (0 channels).
        let ready0 = rt.ready_nvenc_media(0, GP104_NVENC_CLASS).expect("nvenc0 ready");
        let mut mem = RetainedVaMem::default();
        assert_eq!(
            rt.nvenc_media_contexts(0, ready0)
                .unwrap()
                .allocate(&mut mem, 7, GP104_NVENC_CLASS),
            Err(INVALID_STATE)
        );
        assert!(mem.recorded.is_some());

        // Refused unload performs zero MMIO and leaves both encoders loaded and usable.
        io.reads.clear();
        io.writes.clear();
        assert_eq!(
            rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())),
            Err(NvStatus::STATE_IN_USE)
        );
        assert!(io.reads.is_empty() && io.writes.is_empty());
        assert!(rt.is_loaded());
        let ready1 = rt.ready_nvenc_media(1, GP104_NVENC_CLASS).expect("nvenc1 still ready");
        assert!(rt.nvenc_media_contexts(1, ready1).is_ok());
        assert!(rt.nvenc_media_contexts(0, ready0).is_ok());
        assert_eq!(
            rt.alloc_nvenc_channel(1, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES),
            Ok(1)
        );
        assert_eq!(rt.free_nvenc_channel(1), Ok(0));

        // Releasing the retained mapping on NVENC0 allows a clean unload.
        rt.nvenc_media_contexts(0, ready0)
            .unwrap()
            .release(&mut mem, 7)
            .unwrap();
        assert!(mem.recorded.is_none());
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.is_loaded() && !rt.needs_cleanup());
    }

    #[test]
    fn runtime_nvenc1_alloc_failure_rolls_back_loaded_engines_and_reloads() {
        let s = seg();
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        let cfg = Gp104VideoLoadConfig {
            enable_nvdec: true,
            nvdec_ls_mode: true,
            nvdec_scrubbing: false,
            cg_inputs: CG_IN,
            nvenc: [Some(slot(18, 0x10_0000, &s)), Some(slot(19, 0x20_0000, &s))],
        };

        // Fail NVENC1 class-list allocation after NVDEC0 and NVENC0 have loaded.
        let res = rt.state_load(&mut io, cfg, classes(), |inst, n| {
            (inst != 1).then(|| vec![0; n])
        });
        assert_eq!(res, Err(nv_rs_core::rmapi::status::NO_MEMORY));
        assert!(
            !rt.is_loaded()
                && !rt.needs_cleanup()
                && rt.presence().is_none()
                && rt.nvdec().is_none()
                && rt.nvenc(0).is_none()
                && rt.nvenc(1).is_none()
                && rt.nvenc_owners[0].is_none()
                && rt.nvenc_owners[1].is_none()
                && !rt.nvdec_cg_loaded()
                && !rt.nvenc_cg_loaded(0)
                && !rt.nvenc_cg_loaded(1)
                && rt.ready_nvenc_media(0, GP104_NVENC_CLASS).is_none()
                && rt.ready_nvenc_media(1, GP104_NVENC_CLASS).is_none()
        );
        // Rollback clears NVENC0 BLCG before NVDEC0 BLCG and never touches NVENC1 BLCG or reset.
        let nv0_blcg = io.writes.iter().position(|w| *w == (0x1c_8f20, 0)).unwrap();
        let dec_blcg = io.writes.iter().position(|w| *w == (0x8_5320, 0)).unwrap();
        assert!(nv0_blcg < dec_blcg);
        assert!(!io.writes.iter().any(|w| w.0 == 0x1c_cf20));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & ((1 << 18) | (1 << 19)), 0);
        assert_eq!((io.regs.get(&0x8_5320), io.regs.get(&0x1c_8f20)), (Some(&0), Some(&0)));

        // Subsequent reload with allocation succeeding brings up all three engines cleanly.
        let pres = rt.state_load(&mut io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        assert!(pres.nvenc0 && pres.nvenc1 && rt.is_loaded());
        assert!(rt.nvdec_cg_loaded() && rt.nvenc_cg_loaded(0) && rt.nvenc_cg_loaded(1));
        assert!(rt.ready_nvenc_media(0, GP104_NVENC_CLASS).is_some());
        assert!(rt.ready_nvenc_media(1, GP104_NVENC_CLASS).is_some());
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.is_loaded() && !rt.needs_cleanup());
    }

    fn full_load_all(io: &mut MockIo, rt: &mut Gp104VideoRuntime<Vec<u32>>, s: &ImageSegments) {
        let cfg = Gp104VideoLoadConfig {
            enable_nvdec: true,
            nvdec_ls_mode: true,
            nvdec_scrubbing: false,
            cg_inputs: CG_IN,
            nvenc: [Some(slot(18, 0x10_0000, s)), Some(slot(19, 0x20_0000, s))],
        };
        let pres = rt.state_load(io, cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        assert!(pres.nvenc0 && pres.nvenc1 && rt.is_loaded());
    }

    #[test]
    fn runtime_irq_pending_service_and_wait_idle_happy_and_guards() {
        use nv_rs_core::gpu::gp104_nvenc::{
            GP104_NVENC0_MC_ENGINE_IDX, GP104_NVENC0_RC_ERROR_ID, GP104_NVENC1_MC_ENGINE_IDX,
            GP104_NVENC1_RC_ERROR_ID,
        };
        use nv_rs_core::gpu::nvdec_gp104::GP104_NVDEC_MC_ENGINE_IDX;
        use nv_rs_core::gpu::video_falcon::{
            FALCON_IRQDEST, FALCON_IRQMASK, FALCON_IRQSCLR, FALCON_IRQSTAT, FALCON_IRQ_EXTERR,
            FALCON_IRQ_HALT, FALCON_IRQ_SWGEN0, FALCON_IRQ_SWGEN1,
        };
        let empty_enc = NvencInterruptOutcome {
            initial_pending: 0, acked: 0, rc_error: None, swgen0: false, swgen1: false, remaining_pending: None,
        };
        let s = seg();
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();

        // Unloaded runtime refuses IRQ/idle entry points with zero MMIO; invalid instances return INVALID_ARGUMENT.
        assert_eq!(rt.is_nvdec_interrupt_pending(&mut io), Err(INVALID_STATE));
        let e = rt.service_nvdec_interrupt(&mut io, GP104_NVDEC_MC_ENGINE_IDX).unwrap_err();
        assert_eq!((e.status, e.partial), (INVALID_STATE, NvdecInterruptOutcome::empty()));
        assert_eq!(rt.wait_nvdec_idle(&mut io, 2, 1, |_| {}), Err(INVALID_STATE));
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 0), Err(INVALID_STATE));
        let e = rt.service_nvenc_interrupt(&mut io, 1, GP104_NVENC1_MC_ENGINE_IDX).unwrap_err();
        assert_eq!((e.status, e.partial), (INVALID_STATE, empty_enc));
        assert_eq!(rt.wait_nvenc_idle(&mut io, 0, 2, 1, |_| {}), Err(INVALID_STATE));
        for bad in [2u32, u32::MAX] {
            assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, bad), Err(NvStatus::INVALID_ARGUMENT));
            let e = rt.service_nvenc_interrupt(&mut io, bad, 0x26).unwrap_err();
            assert_eq!((e.status, e.partial), (NvStatus::INVALID_ARGUMENT, empty_enc));
            assert_eq!(rt.wait_nvenc_idle(&mut io, bad, 2, 1, |_| {}), Err(NvStatus::INVALID_ARGUMENT));
        }
        assert!(io.reads.is_empty() && io.writes.is_empty());

        // Partial fuse (only NVENC1 present, NVDEC disabled): absent engines fail closed with zero MMIO.
        let mut p_io = MockIo::gp104(0x1);
        let mut p_rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        let p_cfg = Gp104VideoLoadConfig {
            enable_nvdec: false, nvdec_ls_mode: false, nvdec_scrubbing: false, cg_inputs: CG_IN,
            nvenc: [Some(slot(18, 0x10_0000, &s)), Some(slot(19, 0x20_0000, &s))],
        };
        p_rt.state_load(&mut p_io, p_cfg, classes(), |_, n| Some(vec![0; n])).unwrap();
        p_io.reads.clear();
        p_io.writes.clear();
        assert_eq!(p_rt.is_nvdec_interrupt_pending(&mut p_io), Err(INVALID_STATE));
        assert_eq!(p_rt.service_nvdec_interrupt(&mut p_io, GP104_NVDEC_MC_ENGINE_IDX).unwrap_err().status, INVALID_STATE);
        assert_eq!(p_rt.wait_nvdec_idle(&mut p_io, 2, 1, |_| {}), Err(INVALID_STATE));
        assert_eq!(p_rt.is_nvenc_interrupt_pending(&mut p_io, 0), Err(INVALID_STATE));
        assert_eq!(p_rt.service_nvenc_interrupt(&mut p_io, 0, GP104_NVENC0_MC_ENGINE_IDX).unwrap_err().status, INVALID_STATE);
        assert_eq!(p_rt.wait_nvenc_idle(&mut p_io, 0, 2, 1, |_| {}), Err(INVALID_STATE));
        assert!(p_io.reads.is_empty() && p_io.writes.is_empty());
        assert_eq!(p_rt.is_nvenc_interrupt_pending(&mut p_io, 1), Ok(false));
        let idle = p_rt.service_nvenc_interrupt(&mut p_io, 1, GP104_NVENC1_MC_ENGINE_IDX).unwrap();
        assert_eq!((idle.initial_pending, idle.acked, idle.remaining_pending), (0, 0, Some(0)));
        p_rt.state_unload(&mut p_io, [None, Some(19)], |_| Ok(())).unwrap();

        // Full load: verify IRQ pending, host-routed service (0x41->0x44, 0x26->0x2f, 0x27->0x41), and idle wait.
        full_load_all(&mut io, &mut rt, &s);
        io.reads.clear();
        io.writes.clear();
        assert_eq!(rt.service_nvdec_interrupt(&mut io, 0x42).unwrap_err().status, NvStatus::INVALID_ARGUMENT);
        assert_eq!(rt.service_nvenc_interrupt(&mut io, 0, GP104_NVENC1_MC_ENGINE_IDX).unwrap_err().status, NvStatus::INVALID_ARGUMENT);
        assert_eq!(rt.service_nvenc_interrupt(&mut io, 1, GP104_NVENC0_MC_ENGINE_IDX).unwrap_err().status, NvStatus::INVALID_ARGUMENT);
        assert!(io.reads.is_empty() && io.writes.is_empty());

        for (base, irq, mc, rc, sw0, sw1) in [
            (0x8_4000u32, FALCON_IRQ_HALT | FALCON_IRQ_SWGEN0, GP104_NVDEC_MC_ENGINE_IDX, 0x44u32, true, false),
            (0x1c_8000, FALCON_IRQ_EXTERR | FALCON_IRQ_SWGEN1, GP104_NVENC0_MC_ENGINE_IDX, GP104_NVENC0_RC_ERROR_ID, false, true),
            (0x1c_c000, FALCON_IRQ_HALT, GP104_NVENC1_MC_ENGINE_IDX, GP104_NVENC1_RC_ERROR_ID, false, false),
        ] {
            io.regs.insert(base + FALCON_IRQSTAT, irq | 1);
            io.regs.insert(base + FALCON_IRQMASK, irq | 1);
            io.regs.insert(base + FALCON_IRQDEST, irq);
            io.regs.insert(base + FALCON_IDLESTATE, 0);
            io.writes.clear();
            if base == 0x8_4000 {
                assert_eq!(rt.is_nvdec_interrupt_pending(&mut io), Ok(true));
                let out = rt.service_nvdec_interrupt(&mut io, mc).unwrap();
                assert_eq!((out.initial_pending, out.acked, out.rc_error_id, out.swgen0, out.swgen1), (irq, irq, Some(rc), sw0, sw1));
                assert_eq!(rt.wait_nvdec_idle(&mut io, 2, 1, |_| {}), Ok(0));
                assert_eq!(rt.wait_nvdec_idle(&mut io, 0, 1, |_| {}), Err(NvStatus::INVALID_ARGUMENT));
            } else {
                let inst = u32::from(base == 0x1c_c000);
                assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, inst), Ok(true));
                let out = rt.service_nvenc_interrupt(&mut io, inst, mc).unwrap();
                assert_eq!((out.initial_pending, out.acked, out.rc_error, out.swgen0, out.swgen1), (irq, irq, Some(rc), sw0, sw1));
                assert_eq!(rt.wait_nvenc_idle(&mut io, inst, 2, 1, |_| {}), Ok(0));
                assert_eq!(rt.wait_nvenc_idle(&mut io, inst, 0, 1, |_| {}), Err(NvStatus::INVALID_ARGUMENT));
            }
            assert!(io.writes.contains(&(base + FALCON_IRQSCLR, irq)));
        }

        // Partial BAR0 failures preserve committed state: IRQSCLR write failure vs post-clear re-read failure.
        for (base, is_dec) in [(0x8_4000u32, true), (0x1c_8000, false)] {
            let irq = FALCON_IRQ_HALT;
            io.regs.insert(base + FALCON_IRQSTAT, irq);
            io.regs.insert(base + FALCON_IRQMASK, irq);
            io.regs.insert(base + FALCON_IRQDEST, irq);
            io.fail_w = vec![(base + FALCON_IRQSCLR, Some(irq))];
            if is_dec {
                let e = rt.service_nvdec_interrupt(&mut io, GP104_NVDEC_MC_ENGINE_IDX).unwrap_err();
                assert_eq!((e.status, e.partial.initial_pending, e.partial.acked, e.partial.rc_error_id, e.partial.remaining_pending), (INVALID_STATE, irq, 0, None, None));
            } else {
                let e = rt.service_nvenc_interrupt(&mut io, 0, GP104_NVENC0_MC_ENGINE_IDX).unwrap_err();
                assert_eq!((e.status, e.partial.initial_pending, e.partial.acked, e.partial.rc_error, e.partial.remaining_pending), (INVALID_STATE, irq, 0, None, None));
            }
            io.fail_w.clear();
            io.fail_r = vec![(base + FALCON_IRQSTAT, Ok(irq)), (base + FALCON_IRQSTAT, Err(nv_rs_core::rmapi::status::TIMEOUT))];
            if is_dec {
                let e = rt.service_nvdec_interrupt(&mut io, GP104_NVDEC_MC_ENGINE_IDX).unwrap_err();
                assert_eq!((e.status, e.partial.initial_pending, e.partial.acked, e.partial.rc_error_id, e.partial.remaining_pending), (nv_rs_core::rmapi::status::TIMEOUT, irq, irq, Some(0x44), None));
            } else {
                let e = rt.service_nvenc_interrupt(&mut io, 0, GP104_NVENC0_MC_ENGINE_IDX).unwrap_err();
                assert_eq!((e.status, e.partial.initial_pending, e.partial.acked, e.partial.rc_error, e.partial.remaining_pending), (nv_rs_core::rmapi::status::TIMEOUT, irq, irq, Some(GP104_NVENC0_RC_ERROR_ID), None));
            }
            io.fail_r.clear();
        }

        // PRI fault and bus-loss (u32::MAX) on IRQSTAT/IDLESTATE fail closed.
        for bad in [0xbadf_5044u32, u32::MAX] {
            io.regs.insert(0x8_4000 + FALCON_IRQSTAT, bad);
            io.regs.insert(0x8_4000 + FALCON_IDLESTATE, bad);
            io.regs.insert(0x1c_8000 + FALCON_IRQSTAT, bad);
            io.regs.insert(0x1c_8000 + FALCON_IDLESTATE, bad);
            assert_eq!(rt.is_nvdec_interrupt_pending(&mut io), Err(INVALID_STATE));
            assert_eq!(rt.service_nvdec_interrupt(&mut io, GP104_NVDEC_MC_ENGINE_IDX).unwrap_err().status, INVALID_STATE);
            assert_eq!(rt.wait_nvdec_idle(&mut io, 2, 1, |_| {}), Err(INVALID_STATE));
            assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 0), Err(INVALID_STATE));
            assert_eq!(rt.service_nvenc_interrupt(&mut io, 0, GP104_NVENC0_MC_ENGINE_IDX).unwrap_err().status, INVALID_STATE);
            assert_eq!(rt.wait_nvenc_idle(&mut io, 0, 2, 1, |_| {}), Err(INVALID_STATE));
        }
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
    }

    #[test]
    fn runtime_rc_reset_nvenc_isolates_slot_and_preserves_siblings() {
        use nv_rs_core::gpu::gp104_nvenc::GP104_NVENC1_MC_ENGINE_IDX;
        let s = seg();
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        // Unloaded runtime rejects rc_reset_nvenc with zero MMIO; invalid instance still returns INVALID_ARGUMENT.
        assert_eq!(rt.rc_reset_nvenc(&mut io, 2, 18), Err(NvStatus::INVALID_ARGUMENT));
        assert_eq!(rt.rc_reset_nvenc(&mut io, 0, 18), Err(INVALID_STATE));
        assert!(io.reads.is_empty() && io.writes.is_empty());

        full_load_all(&mut io, &mut rt, &s);

        // Out-of-range instance / mismatched reset_bit fail closed with zero MMIO and no isolation.
        io.reads.clear();
        io.writes.clear();
        for (inst, bit) in [(2, 18), (u32::MAX, 18), (0, 19), (1, 18), (0, 32)] {
            assert_eq!(rt.rc_reset_nvenc(&mut io, inst, bit), Err(NvStatus::INVALID_ARGUMENT));
        }
        assert!(io.reads.is_empty() && io.writes.is_empty());
        assert!(!rt.nvenc_isolated(0) && !rt.nvenc_isolated(1));
        assert!(!rt.nvenc_isolated(2) && !rt.nvenc_isolated(u32::MAX));

        // Reset idle wedged NVENC0: clears 0x1c_8f20 before PMC bit 18, leaves NVENC1 and NVDEC0 untouched.
        rt.rc_reset_nvenc(&mut io, 0, 18).unwrap();
        let blcg0 = io.writes.iter().position(|w| *w == (0x1c_8f20, 0)).unwrap();
        let pmc0 = io.writes.iter().position(|w| w.0 == PMC_ENABLE && (w.1 & (1 << 18)) == 0).unwrap();
        assert!(blcg0 < pmc0);
        assert!(io.writes.contains(&(0x1c_8014, u32::MAX)));
        assert!(!io.writes.iter().any(|w| matches!(w.0, 0x1c_cf20 | 0x8_5320 | 0x1c_c014 | 0x8_4014)));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & ((1 << 18) | (1 << 19)), 1 << 19);
        assert!(rt.is_loaded() && rt.nvenc(0).is_none() && !rt.nvenc_cg_loaded(0) && !rt.nvenc_isolated(0));

        // Slot 0 is gone; NVENC1 and NVDEC0 remain fully usable.
        io.reads.clear();
        io.writes.clear();
        assert_eq!(rt.rc_reset_nvenc(&mut io, 0, 18), Err(INVALID_STATE));
        assert_eq!(rt.alloc_nvenc_channel(0, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Err(INVALID_STATE));
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 0), Err(INVALID_STATE));
        assert_eq!(rt.service_nvenc_interrupt(&mut io, 0, 0x26).unwrap_err().status, INVALID_STATE);
        assert!(io.reads.is_empty() && io.writes.is_empty());
        assert_eq!(rt.alloc_nvenc_channel(1, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Ok(1));
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 1), Ok(false));
        assert!(rt.service_nvenc_interrupt(&mut io, 1, GP104_NVENC1_MC_ENGINE_IDX).is_ok());
        assert_eq!(rt.wait_nvenc_idle(&mut io, 1, 2, 1, |_| {}), Ok(0));
        assert_eq!(rt.is_nvdec_interrupt_pending(&mut io), Ok(false));
        assert_eq!(rt.wait_nvdec_idle(&mut io, 2, 1, |_| {}), Ok(0));

        // RC reset of NVENC1 with an active channel holds HW in reset while retaining handle for drain.
        rt.rc_reset_nvenc(&mut io, 1, 19).unwrap();
        assert!(rt.nvenc_isolated(1) && rt.nvenc(1).is_some() && !rt.nvenc_cg_loaded(1));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 19), 0);
        io.reads.clear();
        io.writes.clear();
        assert_eq!(rt.alloc_nvenc_channel(1, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Err(INVALID_STATE));
        assert_eq!(rt.ready_nvenc_media(1, GP104_NVENC_CLASS), None);
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 1), Err(INVALID_STATE));
        assert_eq!(rt.service_nvenc_interrupt(&mut io, 1, GP104_NVENC1_MC_ENGINE_IDX).unwrap_err().status, INVALID_STATE);
        assert_eq!(rt.wait_nvenc_idle(&mut io, 1, 2, 1, |_| {}), Err(INVALID_STATE));
        assert!(io.reads.is_empty() && io.writes.is_empty());
        let reload_cfg = Gp104VideoLoadConfig { enable_nvdec: false, nvdec_ls_mode: false, nvdec_scrubbing: false, cg_inputs: CG_IN, nvenc: [None, None] };
        assert_eq!(rt.state_load(&mut io, reload_cfg, classes(), |_, n| Some(vec![0; n])), Err(NvStatus::STATE_IN_USE));
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(NvStatus::STATE_IN_USE));
        assert_eq!(rt.free_nvenc_channel(1), Ok(0));
        io.reads.clear();
        io.writes.clear();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(io.reads.iter().all(|&r| !(0x1c_c000..0x1c_d000).contains(&r)));
        assert!(io.writes.iter().all(|&(r, _)| !(0x1c_c000..0x1c_d000).contains(&r)));
        assert!(!rt.is_loaded() && !rt.needs_cleanup() && !rt.nvenc_isolated(1));
    }

    #[test]
    fn runtime_rc_reset_nvenc_failure_rollback_and_retained_va() {
        use nv_rs_core::gpu::video_context_gp104::{
            ContextAperture, ContextMapError, Gp104VideoContextMemory, RecordedContext,
        };
        #[derive(Default)]
        struct OneVa(Option<(u32, u32, RecordedContext<u32>)>);
        impl Gp104VideoContextMemory for OneVa {
            type Channel = u32;
            type Descriptor = u32;
            fn lookup(&mut self, ch: u32, eng: u32) -> Result<Option<RecordedContext<u32>>, NvStatus> {
                Ok(self.0.filter(|&(c, e, _)| c == ch && e == eng).map(|(_, _, r)| r))
            }
            fn describe(&mut self, _: u32, _: u32, _: u32) -> Result<u32, NvStatus> { Ok(1) }
            fn attach_gpu(&mut self, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn allocate(&mut self, _: u32, _: &[ContextAperture]) -> Result<(), NvStatus> { Ok(()) }
            fn clear_cpu(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn record(&mut self, ch: u32, eng: u32, r: RecordedContext<u32>) -> Result<(), NvStatus> { self.0 = Some((ch, eng, r)); Ok(()) }
            fn reusable(&mut self, _: u32) -> bool { false }
            fn map_gpu(&mut self, _: u32, _: u32) -> Result<(), ContextMapError> { Err(ContextMapError { status: INVALID_STATE, retained_va: Some(0x1000_0000) }) }
            fn detach(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn forget(&mut self, _: u32, _: u32) { self.0 = None; }
            fn free(&mut self, _: u32) {}
            fn destroy(&mut self, _: u32) {}
        }
        let s = seg();

        // 1. BLCG clear fails: slot 0 isolated and held in reset; retry never un-resets; unload recovers.
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        full_load_all(&mut io, &mut rt, &s);
        io.fail_w = vec![(0x1c_8f20, Some(0))];
        io.writes.clear();
        assert_eq!(rt.rc_reset_nvenc(&mut io, 0, 18), Err(INVALID_STATE));
        assert!(rt.nvenc_isolated(0) && rt.nvenc_cg_loaded(0) && !rt.nvenc_rehold_pending[0]);
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & ((1 << 18) | (1 << 19)), 1 << 19);
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 0), Err(INVALID_STATE));
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 1), Ok(false));
        io.fail_w.clear();
        io.writes.clear();
        assert_eq!(rt.rc_reset_nvenc(&mut io, 0, 18), Ok(()));
        assert!(io.writes.is_empty() && rt.nvenc_cg_loaded(0));
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 18), 0);
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_isolated(0));

        // 2. PMC_ENABLE PRI fault skips both BLCG and PMC writes while isolating slot 0 and preserving NVENC1.
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        full_load_all(&mut io, &mut rt, &s);
        io.fail_r = vec![(PMC_ENABLE, Ok(0xbadf_5044))];
        io.writes.clear();
        assert_eq!(rt.rc_reset_nvenc(&mut io, 0, 18), Err(INVALID_STATE));
        assert!(rt.nvenc_isolated(0) && rt.nvenc_cg_loaded(0));
        assert!(io.writes.is_empty());
        io.reads.clear();
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 0), Err(INVALID_STATE));
        assert!(io.reads.is_empty());
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 1), Ok(false));
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_isolated(0));

        // 3. BLCG clear succeeds then hold_reset fails (sticky PMC_ENABLE): cg_loaded cleared, rehold latched.
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        full_load_all(&mut io, &mut rt, &s);
        io.sticky_pmc = 1 << 18;
        assert_eq!(rt.rc_reset_nvenc(&mut io, 0, 18), Err(INVALID_STATE));
        assert!(rt.nvenc_isolated(0) && !rt.nvenc_cg_loaded(0) && rt.nvenc_rehold_pending[0]);
        assert_eq!(rt.is_nvenc_interrupt_pending(&mut io, 1), Ok(false));
        io.sticky_pmc = 0;
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_isolated(0) && !rt.nvenc_rehold_pending[0]);

        // 4. BLCG clear fails with active channel: engine handle stays retained for free_nvenc_channel drain.
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        full_load_all(&mut io, &mut rt, &s);
        assert_eq!(rt.alloc_nvenc_channel(0, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Ok(1));
        io.fail_w = vec![(0x1c_8f20, Some(0))];
        assert_eq!(rt.rc_reset_nvenc(&mut io, 0, 18), Err(INVALID_STATE));
        assert!(rt.nvenc_isolated(0) && rt.nvenc_cg_loaded(0) && rt.nvenc(0).is_some());
        assert_eq!(io.regs.get(&PMC_ENABLE).copied().unwrap_or(0) & (1 << 18), 0);
        assert_eq!(rt.free_nvenc_channel(0), Ok(0));
        io.fail_w.clear();
        rt.state_unload(&mut io, [Some(18), Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_isolated(0));

        // 5. Retained VA mapping during rc_reset_nvenc drops HW handle, blocks fresh ready_nvenc_media token,
        //    and lets caller release the mapping via the existing token before state_unload clears cleanup.
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        full_load_all(&mut io, &mut rt, &s);
        let ready0 = rt.ready_nvenc_media(0, GP104_NVENC_CLASS).expect("ready0");
        let mut mem = OneVa::default();
        assert_eq!(rt.nvenc_media_contexts(0, ready0).unwrap().allocate(&mut mem, 9, GP104_NVENC_CLASS), Err(INVALID_STATE));
        rt.rc_reset_nvenc(&mut io, 0, 18).unwrap();
        assert!(rt.nvenc(0).is_none() && rt.nvenc_owners[0].is_some() && rt.nvenc_isolated(0) && rt.needs_cleanup());
        assert_eq!(rt.ready_nvenc_media(0, GP104_NVENC_CLASS), None);
        assert_eq!(rt.alloc_nvenc_channel(0, GP104_NVENC_CLASS, GP104_NVENC_ALLOC_PARAM_BYTES), Err(INVALID_STATE));
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(NvStatus::STATE_IN_USE));
        rt.nvenc_media_contexts(0, ready0).unwrap().release(&mut mem, 9).unwrap();
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.needs_cleanup() && !rt.nvenc_isolated(0));
    }

    #[test]
    fn runtime_rc_reset_nvenc_blocks_existing_token_alloc_allows_release() {
        use nv_rs_core::gpu::video_context_gp104::{
            ContextAperture, ContextMapError, Gp104VideoContextMemory, RecordedContext,
        };
        #[derive(Default)]
        struct TrackingMem {
            entries: BTreeMap<(u32, u32), RecordedContext<u32>>,
            lookup_calls: u32,
            describe_calls: u32,
            map_calls: u32,
        }
        impl Gp104VideoContextMemory for TrackingMem {
            type Channel = u32;
            type Descriptor = u32;
            fn lookup(&mut self, ch: u32, eng: u32) -> Result<Option<RecordedContext<u32>>, NvStatus> {
                self.lookup_calls += 1;
                Ok(self.entries.get(&(ch, eng)).copied())
            }
            fn describe(&mut self, _: u32, _: u32, _: u32) -> Result<u32, NvStatus> {
                self.describe_calls += 1;
                Ok(self.describe_calls)
            }
            fn attach_gpu(&mut self, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn allocate(&mut self, _: u32, _: &[ContextAperture]) -> Result<(), NvStatus> { Ok(()) }
            fn clear_cpu(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn record(&mut self, ch: u32, eng: u32, r: RecordedContext<u32>) -> Result<(), NvStatus> {
                self.entries.insert((ch, eng), r);
                Ok(())
            }
            fn reusable(&mut self, _: u32) -> bool { true }
            fn map_gpu(&mut self, _: u32, _: u32) -> Result<(), ContextMapError> {
                self.map_calls += 1;
                Ok(())
            }
            fn detach(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn forget(&mut self, ch: u32, eng: u32) { self.entries.remove(&(ch, eng)); }
            fn free(&mut self, _: u32) {}
            fn destroy(&mut self, _: u32) {}
        }

        let s = seg();
        let mut io = MockIo::gp104(0);
        let mut rt: Gp104VideoRuntime<Vec<u32>> = Gp104VideoRuntime::new();
        full_load_all(&mut io, &mut rt, &s);

        let ready0 = rt.ready_nvenc_media(0, GP104_NVENC_CLASS).expect("ready0");
        let mut mem = TrackingMem::default();
        rt.nvenc_media_contexts(0, ready0).unwrap().allocate(&mut mem, 9, GP104_NVENC_CLASS).unwrap();
        assert_eq!((mem.describe_calls, mem.map_calls, mem.entries.len()), (1, 1, 1));
        assert!(!rt.nvenc_media_contexts(0, ready0).unwrap().is_idle());

        // Isolate slot 0 while active context prevents owner retirement.
        rt.rc_reset_nvenc(&mut io, 0, 18).unwrap();
        assert!(rt.nvenc_isolated(0) && rt.nvenc(0).is_none() && rt.nvenc_owners[0].is_some());
        assert!(rt.nvenc_owners[0].as_ref().unwrap().is_isolated());
        assert_eq!(rt.ready_nvenc_media(0, GP104_NVENC_CLASS), None);

        // Existing saved token cannot allocate another mapping or touch memory on the isolated slot.
        let lookups_before = mem.lookup_calls;
        assert_eq!(
            rt.nvenc_media_contexts(0, ready0).unwrap().allocate(&mut mem, 10, GP104_NVENC_CLASS),
            Err(INVALID_STATE)
        );
        assert_eq!(
            rt.nvenc_media_contexts(0, ready0).unwrap().allocate(&mut mem, 9, GP104_NVENC_CLASS),
            Err(INVALID_STATE)
        );
        assert_eq!((mem.lookup_calls, mem.describe_calls, mem.map_calls, mem.entries.len()), (lookups_before, 1, 1, 1));
        assert!(!rt.nvenc_media_contexts(0, ready0).unwrap().is_idle());
        assert_eq!(rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())), Err(NvStatus::STATE_IN_USE));

        // Existing saved token still permits release, draining active_contexts so state_unload succeeds.
        rt.nvenc_media_contexts(0, ready0).unwrap().release(&mut mem, 9).unwrap();
        assert!(mem.entries.is_empty());
        assert!(rt.nvenc_media_contexts(0, ready0).unwrap().is_idle());
        rt.state_unload(&mut io, [None, Some(19)], |_| Ok(())).unwrap();
        assert!(!rt.is_loaded() && !rt.needs_cleanup() && !rt.nvenc_isolated(0));
    }
}
