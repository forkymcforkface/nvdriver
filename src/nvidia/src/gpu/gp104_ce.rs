// SPDX-License-Identifier: MIT
//! Stock `580.178.04` GP104 (`chip HAL 0x1f`, `_nv005954rm`) `OBJCE` copy-engine
//! (`LCE0`..`LCE5`, `0xc0b5` on `CE0..=CE5`, `0xc1b5` on `CE0..=CE3` per
//! `class_db_gp104`) hardware lifecycle, interrupt service, idle polling, and
//! PCE/GRCE queries.
//!
//! `[A]` Derived from `nv-kernel.o_binary` (`580.178.04`, GP104 HAL `0x1f`):
//! - `_nv018987rm` (`+0x318`): `NV_PCE` register aperture `0x10_4000`, size `0x1000`.
//! - `_nv018880rm`/`_nv018886rm`/`_nv019053rm`: GP104 PCE map `read(0x10_4028) & 0xffff`
//!   plus `NV_PCE_PCE2LCE_CONFIG0` (`0x10_402c`, 3-bit LCE field per nibble with stock
//!   `& 0x1c` shift wrap for PCEs `>= 8`), GRCE peer fallback (`gpu+0x2130`, slots `0..=19`),
//!   and `0x10_4034 = 0 -> 0x10_402c -> 0x10_4034` write order (Ampere+
//!   `0x10_40d0`/`0x10_4460` do not exist on GP104; `+0x2e0 = _nv018894rm`,
//!   `+0x2e8 = _nv018937rm`).
//! - `_nv019004rm` (`+0x2a0`): GP104 dual-GRCE sharing check on `0x10_4034`
//!   (GRCE0 bits `3:0`, GRCE1 bits `11:8`).
//! - `_nv019128rm` (`+0x1e8`): `wait_for_idle` polling `0x10_4400 + lce * 0x80` bit 0
//!   (`BUSY`), returning `TIMEOUT` (`0x65`) on expiry.
//! - `_nv019080rm` (`+0x1a0`) + `_nv018829rm` (`+0x1d8`) + `_nv019083rm` (`+0x1e0`):
//!   interrupt service on `0x10_440c`/`0x10_4410`/`0x10_4418 + lce * 0x80`, nonstall
//!   notifier (`0x17 + public_id`), RC error ID (`0..=2 -> +0x27`, `3..=5 -> +0x43`),
//!   and GP104 no-op slots (`+0x1b0 = _nv018978rm`, `+0x1c8 = _nv018929rm`,
//!   `+0x368 = _nv018997rm` — does NOT write Volta+ `0x10_4434`).
//! - `_nv019113rm` + `_nv019098rm` (`+0x250`) + `_nv019115rm` (`+0x388`) +
//!   `_nv019112rm` (`+0x398`) + `_nv019108rm`: `StateLoad` (`_nv037825rm` eng enable,
//!   `_nv019115rm` -> `OBJMC+0x150` `_nv043634rm` -> `_nv043618rm` -> `_nv043639rm` ->
//!   `_nv041568rm` toggling `NV_PMC_ENABLE` at `0x200` with a 2 us settle delay — NOT
//!   `NV_PMC_INTR_EN` at `0x140`/`0x160`/`0x180` — plus per-LCE `0x10_4414 + lce * 0x80`
//!   bit 0 nonstall control and GP104 `0x10_4000` SLCG/BLCG tables from
//!   `clock_gating::ChipTable::Gp104`) and symmetric `StateUnload` (GP104 no-ops
//!   `_nv018992rm`/`_nv018990rm`/`_nv018863rm`/`_nv018852rm`).

use super::bar0_poll::read32_checked;
use super::clock_gating::{self, ChipTable, Inputs as ClockGatingInputs};
use super::registers::RegisterIo;
use crate::rmapi::status::{INVALID_STATE, TIMEOUT};
use nv_rs_abi::NvStatus;

/// `PASCAL_DMA_COPY_A` class ID attached to GP104 `CE0..=CE5` (`class_db_gp104`).
pub const GP104_CE_CLASS_A_ID: u32 = 0xc0b5;
/// `PASCAL_DMA_COPY_B` class ID attached to GP104 `CE0..=CE3` (`class_db_gp104`).
pub const GP104_CE_CLASS_B_ID: u32 = 0xc1b5;
/// Stock GP104 `OBJCE` engine descriptor (`clock_gating_gp104_tables::ENGINE_DESCRIPTORS`).
pub const GP104_CE_ENGINE_DESC: u32 = 0x793c_eb00;
/// Maximum logical copy engines on GP104 (`LCE0`..`LCE5`).
pub const GP104_MAX_LCES: u32 = 6;
/// Number of GRCE slots in `NV_PCE_GRCE_CONFIG` (`GRCE0` and `GRCE1`, `_nv019004rm`).
pub const GP104_GRCE_SLOTS: u32 = 2;
/// Maximum `OBJCE` peer table slots (`gpu+0x2130`, slots `0..=19`) scanned by
/// `_nv018886rm` and `_nv019053rm`.
pub const GP104_GRCE_PEER_SLOTS: usize = 20;
/// Number of per-PCE override entries (`OBJCE+0x48c`) indexed by `NV_PCE_PCE_MAP & 0xffff`.
pub const GP104_PCE2LCE_OVERRIDES: usize = 16;

/// `NV_PCE` BAR0 register base and aperture size (`_nv018987rm`).
pub const NV_PCE_BASE: u32 = 0x0010_4000;
pub const NV_PCE_APERTURE_SIZE: u32 = 0x0000_1000;

/// `NV_PCE_PCE_MAP` (`0x10_4028`, low 16 bits active PCE bitmask on GP104).
pub const NV_PCE_PCE_MAP: u32 = NV_PCE_BASE + 0x0028;
pub const PCE_MAP_MASK: u32 = 0x0000_ffff;
/// `NV_PCE_PCE2LCE_CONFIG0` (`0x10_402c`, 3-bit assigned LCE per 4-bit nibble;
/// `_nv018886rm` and `_nv019053rm` mask the nibble shift by `0x1c`).
pub const NV_PCE_PCE2LCE_CONFIG0: u32 = NV_PCE_BASE + 0x002c;
/// 3-bit assigned LCE mask inside each nibble of `NV_PCE_PCE2LCE_CONFIG0` (`0x10_402c`).
pub const PCE2LCE_LCE_MASK: u32 = 0x7;
/// Override nibble sentinel in `OBJCE+0x50c` that clears `SHARED` without updating
/// the GRCE slot's peer LCE index (`_nv019053rm`).
pub const PCE2LCE_LCE_NONE: u32 = 0xf;
/// `NV_PCE_GRCE_CONFIG` (`0x10_4034`, `_nv019004rm`: GRCE0 bits `3:0`, GRCE1 bits `11:8`).
pub const NV_PCE_GRCE_CONFIG: u32 = NV_PCE_BASE + 0x0034;
/// 3-bit peer LCE selector mask inside each 8-bit slot of `NV_PCE_GRCE_CONFIG` (`0x10_4034`).
pub const GRCE_CONFIG_LCE_MASK: u32 = 0x7;

/// Per-LCE register block base and stride (`_nv019080rm`, `_nv019098rm`, `_nv019128rm`).
pub const NV_PCE_LCE_BASE: u32 = NV_PCE_BASE + 0x0400;
pub const NV_PCE_LCE_STRIDE: u32 = 0x0080;

/// `NV_PCE_LCE_STATUS(lce)` bit 0 (`BUSY`, `_nv019128rm`).
pub const LCE_STATUS_BUSY: u32 = 1 << 0;
/// `NV_PCE_LCE_INTR_STATUS(lce)` / `INTR_EN(lce)` bits (`_nv019080rm`).
pub const LCE_INTR_BLOCKPIPE: u32 = 1 << 0;
pub const LCE_INTR_NONBLOCKPIPE: u32 = 1 << 1;
pub const LCE_INTR_LAUNCHERR: u32 = 1 << 2;
/// `NV_PCE_LCE_INTR_CTRL(lce)` (`+0x414 + lce * 0x80`) bit 0 (`_nv019098rm`).
pub const LCE_INTR_CTRL_NONSTALL_EN: u32 = 1 << 0;
/// `NV_PCE_LCE_LAUNCHERR(lce)` low 4-bit code mask (`_nv019080rm`).
pub const LCE_LAUNCHERR_CODE_MASK: u32 = 0xf;

/// `MC_ENGINE_IDX_CE0`, `NV2080_NOTIFIERS_CE0`, and `ROBUST_CHANNEL_CE*_ERROR` bases.
pub const MC_ENGINE_IDX_CE0: u32 = 0x0f;
pub const NOTIFIER_CE0: u32 = 0x17;
pub const RC_CE0_ERROR: u32 = 0x27;
pub const RC_CE3_BASE_OFFSET: u32 = 0x43;

/// `StateLoad` / `StateUnload` flag bit 0 controlling `_nv019098rm` (`_nv019115rm`
/// `NV_PMC_ENABLE` toggle + per-LCE `INTR_CTRL` programming on load; `_nv019113rm`, `_nv019108rm`).
pub const CE_STATE_FLAG_IRQ: u32 = 1 << 0;

const fn lce_reg(lce: u32, offset: u32) -> Option<u32> {
    if lce < GP104_MAX_LCES {
        Some(NV_PCE_LCE_BASE + lce * NV_PCE_LCE_STRIDE + offset)
    } else {
        None
    }
}

/// Per-LCE `NV_PCE_LCE_STATUS(lce)` (`0x10_4400 + lce * 0x80`).
pub const fn lce_status_reg(lce: u32) -> Option<u32> {
    lce_reg(lce, 0x00)
}

/// Per-LCE `NV_PCE_LCE_INTR_EN(lce)` (`0x10_440c + lce * 0x80`).
pub const fn lce_intr_en_reg(lce: u32) -> Option<u32> {
    lce_reg(lce, 0x0c)
}

/// Per-LCE `NV_PCE_LCE_INTR_STATUS(lce)` (`0x10_4410 + lce * 0x80`).
pub const fn lce_intr_status_reg(lce: u32) -> Option<u32> {
    lce_reg(lce, 0x10)
}

/// Per-LCE `NV_PCE_LCE_INTR_CTRL(lce)` (`0x10_4414 + lce * 0x80`, `_nv019098rm`).
pub const fn lce_intr_ctrl_reg(lce: u32) -> Option<u32> {
    lce_reg(lce, 0x14)
}

/// Per-LCE `NV_PCE_LCE_LAUNCHERR(lce)` (`0x10_4418 + lce * 0x80`).
pub const fn lce_launcherr_reg(lce: u32) -> Option<u32> {
    lce_reg(lce, 0x18)
}

/// Stock `MC_ENGINE_IDX_CE(public_id)` (`public_id + 0x0f`).
pub const fn mc_engine_idx(public_id: u32) -> Option<u32> {
    if public_id < GP104_MAX_LCES {
        Some(MC_ENGINE_IDX_CE0 + public_id)
    } else {
        None
    }
}

/// Stock `NV2080_NOTIFIERS_CE(public_id)` (`public_id + 0x17`).
pub const fn nonstall_notifier_id(public_id: u32) -> Option<u32> {
    if public_id < GP104_MAX_LCES {
        Some(NOTIFIER_CE0 + public_id)
    } else {
        None
    }
}

/// Stock `ROBUST_CHANNEL_CE*_ERROR` (`_nv019083rm`: `0..=2 -> +0x27`, `3..=5 -> +0x43`).
pub const fn rc_error_id(public_id: u32) -> Option<u32> {
    match public_id {
        0..=2 => Some(RC_CE0_ERROR + public_id),
        3..=5 => Some(RC_CE3_BASE_OFFSET + public_id),
        _ => None,
    }
}

/// GP104 active PCE bitmask from `NV_PCE_PCE_MAP` (`0x10_4028 & 0xffff`).
pub fn active_pce_map(io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
    Ok(read32_checked(io, NV_PCE_PCE_MAP)? & PCE_MAP_MASK)
}

/// GP104 `_nv019004rm` (`OBJCE+0x2a0`): returns whether `lce` shares a PCE with GR
/// using `NV_PCE_GRCE_CONFIG` (`0x10_4034`, two 8-bit slots: GRCE0 `bits 3:0`, GRCE1 `bits 11:8`).
pub fn is_shared_with_gr(
    io: &mut impl RegisterIo,
    lce: u32,
    is_grce: bool,
) -> Result<bool, NvStatus> {
    if lce >= GP104_MAX_LCES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let cfg = read32_checked(io, NV_PCE_GRCE_CONFIG)?;
    if is_grce && lce < GP104_GRCE_SLOTS && ((cfg >> (3 + lce * 8)) & 1) != 0 {
        return Ok(true);
    }
    Ok((cfg & 0x7) == lce || ((cfg >> 8) & 0x7) == lce)
}

/// Peer descriptor in `gpu+0x2130` (slots `0..=19`) consulted by `_nv019053rm`
/// when GRCE overrides (`OBJCE+0x511`) are enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrcePeerEntry {
    /// Peer `OBJCE+0x468` group ID compared against the calling engine's `group_id`.
    pub group_id: u32,
    /// Whether `_nv018998rm(gpu, peer.public_id + 9)` reports this peer as a GRCE.
    pub is_grce: bool,
}

/// GRCE override word (`OBJCE+0x50c`) and peer table (`gpu+0x2130`, bounded by
/// `gpu+0xdf4` and capped at [`GP104_GRCE_PEER_SLOTS`]) for
/// [`program_pce2lce_and_grce_config`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrceOverrideConfig<'a> {
    /// Packed 4-bit override nibbles (`OBJCE+0x50c`); [`PCE2LCE_LCE_NONE`] (`0xf`)
    /// clears the slot's `SHARED` bit without rewriting its LCE selector.
    pub grce_config_override: u32,
    /// Peer table entries (`gpu+0x2130`); only slots `0..=19` are inspected.
    pub peers: &'a [Option<GrcePeerEntry>],
}

/// Yields ascending active `(pce, shift)` pairs from `NV_PCE_PCE_MAP & 0xffff`.
///
/// Ascending order matches stock `_nv018886rm` / `_nv019053rm`: because the
/// nibble shift is masked by `0x1c`, PCEs `8..=15` alias nibbles `0..=7` and a
/// later override wins.
fn active_pce_nibbles(pce_map: u32) -> impl Iterator<Item = (u32, u32)> {
    let mut remaining = pce_map & PCE_MAP_MASK;
    core::iter::from_fn(move || {
        if remaining == 0 {
            return None;
        }
        let pce = remaining.trailing_zeros();
        remaining &= remaining - 1;
        let shift = (pce * 4) & 0x1c;
        Some((pce, shift))
    })
}

/// GP104 `_nv018886rm` (`0x16c5f0`, 392 B): resolves the active PCE bitmask mapped
/// to `lce` from `NV_PCE_PCE_MAP` (`0x10_4028`) and `NV_PCE_PCE2LCE_CONFIG0`
/// (`0x10_402c`), falling back to the shared GRCE peer (`[peer+0x300]`) when no PCE
/// maps directly.
///
/// Follows stock read ordering and bit-masking quirks (with upfront GP104 ID bounds
/// checks and fail-closed PRI-fault rejection via [`read32_checked`]):
/// - Always reads `0x10_4028` then `0x10_402c` via [`read32_checked`] (PRI faults
///   fail closed).
/// - Masks the PCE nibble shift by `0x1c` so PCEs `8..=15` alias nibbles `0..=7`
///   and compares only the low 3 bits ([`PCE2LCE_LCE_MASK`]).
/// - When no PCE matches and `is_grce` is `false`, returns `Ok(0)` without reading
///   `0x10_4034`.
/// - When `is_grce` is `true`, reads `0x10_4034`, checks `SHARED` at
///   `(public_id * 8 + 3) & 0x1f`, extracts peer slot at `(public_id * 8) & 0x18`
///   masked by [`GRCE_CONFIG_LCE_MASK`], bounds-checks against
///   [`GP104_GRCE_PEER_SLOTS`], and invokes `peer_pce_mask(io, peer_id)`.
pub fn pce_mask_for_lce<I: RegisterIo>(
    io: &mut I,
    public_id: u32,
    lce: u32,
    is_grce: bool,
    mut peer_pce_mask: impl FnMut(&mut I, u32) -> Result<Option<u32>, NvStatus>,
) -> Result<u32, NvStatus> {
    if public_id >= GP104_MAX_LCES || lce >= GP104_MAX_LCES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let pce_map = read32_checked(io, NV_PCE_PCE_MAP)? & PCE_MAP_MASK;
    let pce2lce = read32_checked(io, NV_PCE_PCE2LCE_CONFIG0)?;

    let mut mask = 0u32;
    for (pce, shift) in active_pce_nibbles(pce_map) {
        if ((pce2lce >> shift) & PCE2LCE_LCE_MASK) == lce {
            mask |= 1 << pce;
        }
    }
    if mask != 0 {
        return Ok(mask);
    }
    if !is_grce {
        return Ok(0);
    }

    let grce_cfg = read32_checked(io, NV_PCE_GRCE_CONFIG)?;
    let shared_shift = (public_id * 8 + 3) & 0x1f;
    if ((grce_cfg >> shared_shift) & 1) == 0 {
        return Ok(0);
    }
    let peer_shift = (public_id * 8) & 0x18;
    let peer_id = (grce_cfg >> peer_shift) & GRCE_CONFIG_LCE_MASK;
    // Mirrors stock `cmp $0x13, %edx; ja` before indexing `gpu+0x2130` (already <= 7 here).
    if peer_id as usize >= GP104_GRCE_PEER_SLOTS {
        return Ok(0);
    }
    Ok(peer_pce_mask(io, peer_id)?.unwrap_or(0))
}

/// GP104 `_nv019053rm` (`0x16a380`, 682 B): reads `NV_PCE_PCE2LCE_CONFIG0`
/// (`0x10_402c`), `NV_PCE_GRCE_CONFIG` (`0x10_4034`), and `NV_PCE_PCE_MAP`
/// (`0x10_4028`) in exact stock order, applies optional PCE2LCE (`+0x510`) and GRCE
/// (`+0x511`) overrides, and programs `0x10_4034 = 0 -> 0x10_402c -> 0x10_4034`.
///
/// Returns the final `(pce2lce, grce_cfg)` words written to hardware. All three
/// reads use [`read32_checked`] and finish before any BAR0 write occurs. If writing
/// `0x10_402c` fails after `0x10_4034` was cleared to `0`, or if the final
/// `0x10_4034` write fails, returns `Err(status)` immediately without extra
/// recovery writes; the caller owns handling the partial register state.
pub fn program_pce2lce_and_grce_config(
    io: &mut impl RegisterIo,
    group_id: u32,
    pce2lce_overrides: Option<&[u32; GP104_PCE2LCE_OVERRIDES]>,
    grce_overrides: Option<GrceOverrideConfig<'_>>,
) -> Result<(u32, u32), NvStatus> {
    let mut pce2lce = read32_checked(io, NV_PCE_PCE2LCE_CONFIG0)?;
    let mut grce_cfg = read32_checked(io, NV_PCE_GRCE_CONFIG)?;
    let pce_map = read32_checked(io, NV_PCE_PCE_MAP)? & PCE_MAP_MASK;

    if let Some(overrides) = pce2lce_overrides {
        for (pce, shift) in active_pce_nibbles(pce_map) {
            if let Some(&override_val) = overrides.get(pce as usize) {
                // Stock masks the nibble shift by `0x1c` and replaces only bits 2:0.
                let field_mask = PCE2LCE_LCE_MASK << shift;
                pce2lce = (pce2lce & !field_mask) | ((override_val & PCE2LCE_LCE_MASK) << shift);
            }
        }
    }

    if let Some(grce) = grce_overrides {
        let mut grce_count = 0u32;
        for entry in grce.peers.iter().take(GP104_GRCE_PEER_SLOTS).flatten() {
            if entry.group_id == group_id && entry.is_grce {
                grce_count += 1;
            }
        }
        for i in 0..grce_count {
            let nibble_shift = (i * 4) & 0x1c;
            let nibble = (grce.grce_config_override >> nibble_shift) & 0xf;
            let shared_shift = (3 + i * 8) & 0x1f;
            grce_cfg &= !(1 << shared_shift);
            if nibble != PCE2LCE_LCE_NONE {
                let byte_shift = (i * 8) & 0x18;
                grce_cfg |= 1 << shared_shift;
                grce_cfg &= !(GRCE_CONFIG_LCE_MASK << byte_shift);
                grce_cfg |= (nibble & GRCE_CONFIG_LCE_MASK) << byte_shift;
            }
        }
    }

    io.write32(NV_PCE_GRCE_CONFIG, 0)?;
    io.write32(NV_PCE_PCE2LCE_CONFIG0, pce2lce)?;
    io.write32(NV_PCE_GRCE_CONFIG, grce_cfg)?;
    // stock divergence SD-5610: omits stock's `_nv047869rm` diagnostic tail-call at `0x16a625`
    // (tag `0x01841100` with `pce2lce`/`grce_cfg`); returns both programmed words directly.
    Ok((pce2lce, grce_cfg))
}

/// Bounded `_nv019128rm` idle wait on `NV_PCE_LCE_STATUS(lce)` bit 0 (`BUSY`).
pub fn wait_for_idle<I: RegisterIo>(
    io: &mut I,
    lce: u32,
    max_polls: u32,
    mut delay_step: impl FnMut() -> Result<(), NvStatus>,
) -> Result<(), NvStatus> {
    let reg = lce_status_reg(lce).ok_or(NvStatus::INVALID_ARGUMENT)?;
    if max_polls == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    for poll in 0..max_polls {
        let status = read32_checked(io, reg)?;
        if status & LCE_STATUS_BUSY == 0 {
            return Ok(());
        }
        if poll + 1 < max_polls {
            delay_step()?;
        }
    }
    Err(TIMEOUT)
}

/// `_nv018829rm`: acknowledges `LCE_INTR_LAUNCHERR` (`0x4`) in `NV_PCE_LCE_INTR_STATUS(lce)`.
/// Returns `INVALID_STATE` (`0x40`) without touching BAR0 when `pending_intr & 0x4 == 0`.
pub fn clear_launch_error(
    io: &mut impl RegisterIo,
    lce: u32,
    pending_intr: u32,
) -> Result<(), NvStatus> {
    let reg = lce_intr_status_reg(lce).ok_or(NvStatus::INVALID_ARGUMENT)?;
    if pending_intr & LCE_INTR_LAUNCHERR == 0 {
        return Err(INVALID_STATE);
    }
    io.write32(reg, LCE_INTR_LAUNCHERR)
}

/// Platform services needed by [`Gp104CeEngine`] outside raw `NV_PCE` BAR0 MMIO.
pub trait Gp104CeServices: clock_gating::Services {
    /// `OBJCE+0x188` subobject enable call during `_nv019113rm` (`_nv037825rm`,
    /// dispatching vtable slot `+0x50` when `*(u32*)(subobj+0x38) != -1`).
    ///
    /// On `Ok(())`, guarantees the CE's `NV_PMC_ENABLE` bit is enabled (implementations
    /// must return `Err` rather than silently succeeding when unavailable or unmapped).
    /// Stock `_nv019113rm` has no symmetric disable call when `_nv019098rm` fails.
    fn enable_pmc(&mut self, public_id: u32) -> Result<(), NvStatus>;
    /// GP104 `_nv019115rm` (`OBJCE+0x388`): toggles the CE's `NV_PMC_ENABLE` (`0x200`)
    /// reset/enable bit via `OBJMC+0x150` (`_nv043634rm` -> `_nv043618rm` -> `_nv043639rm`
    /// -> `_nv041568rm`) with a 2 us settle delay. Does **not** touch `NV_PMC_INTR_EN`
    /// (`0x140`/`0x160`/`0x180`); the method name is kept for trait compatibility.
    fn set_mc_irq_enable(&mut self, mc_engine_id: u32, enable: bool) -> Result<(), NvStatus>;
}

/// Structured outcome of servicing one GP104 `OBJCE` interrupt (`_nv019080rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeInterruptOutcome {
    pub initial_pending: u32,
    pub nonstall_notifier: Option<u32>,
    pub blockpipe_acked: bool,
    pub launch_error: Option<(u32, u32)>,
    /// Masked pending interrupt bits from the final `INTR_STATUS & INTR_EN` reread,
    /// or `None` when [`Gp104CeEngine::service_interrupt`] aborted before that reread completed.
    pub remaining_pending: Option<u32>,
}

/// Error returned by [`Gp104CeEngine::service_interrupt`], preserving any interrupt
/// outcomes already acknowledged in hardware before a later BAR0 read or write failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeInterruptError {
    pub status: NvStatus,
    pub partial: CeInterruptOutcome,
}

/// Stock `580.178.04` GP104 (`HAL 0x1f`) `OBJCE` runtime state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gp104CeEngine {
    public_id: u32,
    lce_index: u32,
    loaded: bool,
    in_reset: bool,
    /// Tracks whether `NV_PMC_ENABLE` is currently known enabled for this CE.
    /// Currently the exact complement of `in_reset` because `nvdriver` couples
    /// `in_reset` to `NV_PMC_ENABLE`, kept distinct because stock `OBJCE+0x484`
    /// (`in_reset`) is independent of `NV_PMC_ENABLE` on unload.
    mc_enabled: bool,
    nonstall_disabled: bool,
    clock_gating_owner: bool,
    pending_ctrl_restore: Option<u32>,
    pending_mc_irq_disable: bool,
}

impl Gp104CeEngine {
    /// Constructs a GP104 `OBJCE` instance (`in_reset = true` per `_nv018837rm`).
    pub const fn new(public_id: u32, lce_index: u32) -> Result<Self, NvStatus> {
        if public_id >= GP104_MAX_LCES || lce_index >= GP104_MAX_LCES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(Self {
            public_id,
            lce_index,
            loaded: false,
            in_reset: true,
            mc_enabled: false,
            nonstall_disabled: false,
            clock_gating_owner: false,
            pending_ctrl_restore: None,
            pending_mc_irq_disable: false,
        })
    }

    pub const fn public_id(&self) -> u32 {
        self.public_id
    }

    pub const fn lce_index(&self) -> u32 {
        self.lce_index
    }

    pub const fn is_loaded(&self) -> bool {
        self.loaded
    }

    pub const fn is_in_reset(&self) -> bool {
        self.in_reset
    }

    pub const fn is_clock_gating_owner(&self) -> bool {
        self.clock_gating_owner
    }

    pub const fn nonstall_disabled(&self) -> bool {
        self.nonstall_disabled
    }

    /// Returns `true` when deferred `INTR_CTRL` restoration or `set_mc_irq_enable(false)`
    /// cleanup is still latched. May remain `true` after [`Self::state_unload`] while
    /// `in_reset` is `true` so `INTR_CTRL` is not written while the CE is in reset.
    pub const fn has_pending_cleanup(&self) -> bool {
        self.pending_ctrl_restore.is_some() || self.pending_mc_irq_disable
    }

    fn retry_ctrl_restore<S: Gp104CeServices>(
        &mut self,
        services: &mut S,
        ctrl_reg: u32,
    ) -> Result<(), NvStatus> {
        if let Some(prev) = self.pending_ctrl_restore {
            services.write32(ctrl_reg, prev)?;
            self.pending_ctrl_restore = None;
        }
        Ok(())
    }

    // stock divergence SD-5650: updates `mc_enabled`/`in_reset` to match `NV_PMC_ENABLE`.
    fn disable_mc_irq_or_latch<S: Gp104CeServices>(
        &mut self,
        services: &mut S,
        mc_id: u32,
    ) -> Result<(), NvStatus> {
        match services.set_mc_irq_enable(mc_id, false) {
            Ok(()) => {
                self.pending_mc_irq_disable = false;
                self.mc_enabled = false;
                self.in_reset = true;
                Ok(())
            }
            Err(err) => {
                self.pending_mc_irq_disable = true;
                Err(err)
            }
        }
    }

    fn retry_pending_cleanup<S: Gp104CeServices>(
        &mut self,
        services: &mut S,
        mc_id: u32,
        ctrl_reg: u32,
        force_mc_disable: bool,
    ) -> Result<(), NvStatus> {
        let mut first_err = if self.in_reset {
            None
        } else {
            self.retry_ctrl_restore(services, ctrl_reg).err()
        };
        if self.pending_mc_irq_disable || force_mc_disable {
            if let Err(err) = self.disable_mc_irq_or_latch(services, mc_id) {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// `_nv019113rm` -> `_nv019098rm` (`_nv019115rm` `NV_PMC_ENABLE` + `0x10_4414 + lce * 0x80`)
    /// -> GP104 `0x10_4000` SLCG+BLCG -> `_nv019112rm`.
    ///
    /// - If `set_mc_irq_enable(mc_id, true)` fails after `enable_pmc` succeeded, returns
    ///   that error immediately without calling `set_mc_irq_enable(mc_id, false)` (matching
    ///   stock `_nv019113rm` / `_nv019098rm` / `_nv019115rm`; [`Gp104CeServices`] has no
    ///   separate `disable_pmc` callback).
    /// - On mid-load `INTR_CTRL` or clock-gating failure during an IRQ load
    ///   (`flags & CE_STATE_FLAG_IRQ != 0`), clock-gating failure restores
    ///   `NV_PCE_LCE_INTR_CTRL(lce)` (an `INTR_CTRL` read/write failure does not write
    ///   `INTR_CTRL`), and either failure calls `set_mc_irq_enable(mc_id, false)` only
    ///   when this load actually enabled the CE in `NV_PMC_ENABLE` (or a prior failed
    ///   rollback left disable pending), preserving pre-existing `NV_PMC_ENABLE` state
    ///   otherwise. A fresh `flags = 0` clock-gating failure never rolls back PMC.
    /// - Marks `mc_enabled = true` and `in_reset = false` after each successful
    ///   `enable_pmc` (and `set_mc_irq_enable(mc_id, true)`), and `mc_enabled = false` /
    ///   `in_reset = true` whenever `set_mc_irq_enable(mc_id, false)` succeeds; if
    ///   either rollback step fails, retains it as pending cleanup to be retried on
    ///   [`Self::state_unload`] (or a subsequent load). On `flags = 0` with pending
    ///   cleanup (stock divergence SD-5650), when `pending_mc_irq_disable` is set and
    ///   `pending_ctrl_restore` is `None`, a checked pre-pulse read of `INTR_CTRL`
    ///   latches any valid value (read errors/PRI faults skip saving and proceed with
    ///   disable); any pending `set_mc_irq_enable(mc_id, false)` and its second `enable_pmc`
    ///   re-enable run *before* `INTR_CTRL` restoration so the `NV_PMC_ENABLE` (`0x200`)
    ///   reset pulse cannot wipe the restored value and `pending_ctrl_restore` stays
    ///   latched if either step fails. If a subsequent IRQ load follows a failed
    ///   post-disable re-enable, `INTR_CTRL` bit 0 is updated on top of the preserved
    ///   `pending_ctrl_restore` value rather than the wiped register.
    pub fn state_load<S: Gp104CeServices>(
        &mut self,
        services: &mut S,
        flags: u32,
        is_clock_gating_owner: bool,
        nonstall_disabled: bool,
        clock_gating_inputs: ClockGatingInputs,
    ) -> Result<(), NvStatus> {
        if self.loaded {
            return Ok(());
        }
        let mc_id = mc_engine_idx(self.public_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let ctrl_reg = lce_intr_ctrl_reg(self.lce_index).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let enable_irq = flags & CE_STATE_FLAG_IRQ != 0;

        let was_mc_enabled = self.mc_enabled;
        let had_pending_disable = self.pending_mc_irq_disable;

        services.enable_pmc(self.public_id)?;
        self.mc_enabled = true;
        self.in_reset = false;

        // stock divergence SD-5650: stock `_nv019113rm` never retries pending cleanup on
        // `flags == 0` loads or re-enables PMC after `_nv019115rm(false)`.
        if !enable_irq && self.has_pending_cleanup() {
            if self.pending_mc_irq_disable {
                // On GP104, `_nv019115rm(false)` clears the same `NV_PMC_ENABLE` (`0x200`) bit
                // that `enable_pmc` sets, so capture `INTR_CTRL` (when not already latched and
                // the read succeeds without a PRI fault), finish the disable, and re-enable PMC
                // before restoring `INTR_CTRL` (otherwise the reset pulse can wipe `INTR_CTRL`).
                // Keep `pending_ctrl_restore` latched if either step fails.
                if self.pending_ctrl_restore.is_none() {
                    if let Ok(prev) = read32_checked(services, ctrl_reg) {
                        self.pending_ctrl_restore = Some(prev);
                    }
                }
                self.disable_mc_irq_or_latch(services, mc_id)?;
                services.enable_pmc(self.public_id)?;
                self.mc_enabled = true;
                self.in_reset = false;
            }
            self.retry_ctrl_restore(services, ctrl_reg)?;
        }

        let mut saved_ctrl: Option<u32> = None;
        let mut should_rollback_mc = false;
        if enable_irq {
            services.set_mc_irq_enable(mc_id, true)?;
            self.pending_mc_irq_disable = false;
            should_rollback_mc = !was_mc_enabled || had_pending_disable;
            let ctrl_res = (|| -> Result<u32, NvStatus> {
                let prev = read32_checked(services, ctrl_reg)?;
                let restore_val = self.pending_ctrl_restore.unwrap_or(prev);
                let next = if nonstall_disabled {
                    restore_val & !LCE_INTR_CTRL_NONSTALL_EN
                } else {
                    restore_val | LCE_INTR_CTRL_NONSTALL_EN
                };
                services.write32(ctrl_reg, next)?;
                Ok(restore_val)
            })();
            match ctrl_res {
                Ok(restore_val) => saved_ctrl = Some(restore_val),
                Err(err) => {
                    if should_rollback_mc {
                        // stock divergence SD-5650: roll back PMC enable on mid-load failure.
                        let _ = self.disable_mc_irq_or_latch(services, mc_id);
                    }
                    return Err(err);
                }
            }
        }

        if is_clock_gating_owner {
            if let Err(err) = load_gp104_ce_clock_gating(services, clock_gating_inputs) {
                if let Some(prev) = saved_ctrl {
                    if services.write32(ctrl_reg, prev).is_ok() {
                        self.pending_ctrl_restore = None;
                    } else {
                        self.pending_ctrl_restore = Some(prev);
                    }
                    if should_rollback_mc {
                        // stock divergence SD-5650: roll back PMC enable on mid-load failure.
                        let _ = self.disable_mc_irq_or_latch(services, mc_id);
                    }
                }
                return Err(err);
            }
        }

        // GP104 `_nv019112rm`: `+0x358`/`+0x360`/`+0x380` are no-ops; clear `in_reset`.
        self.pending_ctrl_restore = None;
        self.pending_mc_irq_disable = false;
        self.in_reset = false;
        if enable_irq {
            self.nonstall_disabled = nonstall_disabled;
        }
        self.clock_gating_owner = is_clock_gating_owner;
        self.loaded = true;
        Ok(())
    }

    /// `_nv019108rm`: clears `loaded`, retries any pending rollback cleanup (`INTR_CTRL`
    /// restoration and `_nv019115rm(enable = false)`), runs GP104 no-op `_nv018852rm`,
    /// and invokes `_nv019098rm(enable = false)` -> `_nv019115rm(enable = false)` when
    /// `flags & CE_STATE_FLAG_IRQ != 0`.
    ///
    /// Whenever `set_mc_irq_enable(mc_id, false)` succeeds, sets `in_reset = true` to
    /// reflect the GP104 `NV_PMC_ENABLE` reset asserted by `_nv019115rm(false)`
    /// (stock divergence SD-5650: stock `_nv019108rm` clears `OBJCE+0x487`/`+0x485` and
    /// leaves `OBJCE+0x484` untouched). While `in_reset` is `true`, `INTR_CTRL`
    /// restoration is skipped so [`Self::has_pending_cleanup`] may remain `true` after
    /// this call until a subsequent [`Self::state_load`] enables PMC and restores it.
    pub fn state_unload<S: Gp104CeServices>(
        &mut self,
        services: &mut S,
        flags: u32,
    ) -> Result<(), NvStatus> {
        let mc_id = mc_engine_idx(self.public_id).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let ctrl_reg = lce_intr_ctrl_reg(self.lce_index).ok_or(NvStatus::INVALID_ARGUMENT)?;
        self.loaded = false;
        self.retry_pending_cleanup(services, mc_id, ctrl_reg, flags & CE_STATE_FLAG_IRQ != 0)
    }

    /// `_nv019080rm` for GP104 (`HAL 0x1f`): validates `mc_engine_id`, services
    /// `NONBLOCKPIPE` / `BLOCKPIPE` / `LAUNCHERR`, skips Volta+ `0x10_4434` (`_nv018997rm`),
    /// and re-reads the masked pending interrupt word.
    ///
    /// On a mid-service BAR0 failure, returns [`CeInterruptError`] containing all outcomes
    /// already acknowledged in hardware so callers never lose cleared notifiers or RC reports.
    pub fn service_interrupt(
        &self,
        io: &mut impl RegisterIo,
        mc_engine_id: u32,
    ) -> Result<CeInterruptOutcome, CeInterruptError> {
        let mut outcome = CeInterruptOutcome {
            initial_pending: 0,
            nonstall_notifier: None,
            blockpipe_acked: false,
            launch_error: None,
            remaining_pending: None,
        };
        let fail = |status, partial| CeInterruptError { status, partial };

        let expected_mc = mc_engine_idx(self.public_id)
            .ok_or_else(|| fail(NvStatus::INVALID_ARGUMENT, outcome))?;
        if mc_engine_id != expected_mc {
            return Err(fail(NvStatus::INVALID_ARGUMENT, outcome));
        }
        let status_reg = lce_intr_status_reg(self.lce_index)
            .ok_or_else(|| fail(NvStatus::INVALID_ARGUMENT, outcome))?;
        let en_reg = lce_intr_en_reg(self.lce_index)
            .ok_or_else(|| fail(NvStatus::INVALID_ARGUMENT, outcome))?;
        let launch_reg = lce_launcherr_reg(self.lce_index)
            .ok_or_else(|| fail(NvStatus::INVALID_ARGUMENT, outcome))?;

        let raw_status = read32_checked(io, status_reg).map_err(|s| fail(s, outcome))?;
        let raw_en = read32_checked(io, en_reg).map_err(|s| fail(s, outcome))?;
        outcome.initial_pending = raw_status & raw_en;

        if !self.nonstall_disabled && (outcome.initial_pending & LCE_INTR_NONBLOCKPIPE != 0) {
            io.write32(status_reg, LCE_INTR_NONBLOCKPIPE)
                .map_err(|s| fail(s, outcome))?;
            outcome.nonstall_notifier = nonstall_notifier_id(self.public_id);
        }

        if outcome.initial_pending & LCE_INTR_BLOCKPIPE != 0 {
            io.write32(status_reg, LCE_INTR_BLOCKPIPE)
                .map_err(|s| fail(s, outcome))?;
            outcome.blockpipe_acked = true;
        }

        if outcome.initial_pending & LCE_INTR_LAUNCHERR != 0 {
            let code = read32_checked(io, launch_reg).map_err(|s| fail(s, outcome))?
                & LCE_LAUNCHERR_CODE_MASK;
            let rc_id = rc_error_id(self.public_id)
                .ok_or_else(|| fail(NvStatus::INVALID_ARGUMENT, outcome))?;
            clear_launch_error(io, self.lce_index, outcome.initial_pending)
                .map_err(|s| fail(s, outcome))?;
            outcome.launch_error = Some((code, rc_id));
        }

        let rem_status = read32_checked(io, status_reg).map_err(|s| fail(s, outcome))?;
        let rem_en = read32_checked(io, en_reg).map_err(|s| fail(s, outcome))?;
        outcome.remaining_pending = Some(rem_status & rem_en);
        Ok(outcome)
    }
}

/// Programs GP104 `OBJCE` (`0x10_4000`) SLCG (`GPU+0x5c8`) then BLCG (`_nv030976rm`)
/// in `_nv019113rm` order via `clock_gating::{load_slcg_for, load_blcg_for}`, honoring
/// feature-state policy, skip guards, and feature-state recording.
pub fn load_gp104_ce_clock_gating<S: clock_gating::Services>(
    services: &mut S,
    inputs: ClockGatingInputs,
) -> Result<(), NvStatus> {
    clock_gating::load_slcg_for(services, ChipTable::Gp104, inputs, NV_PCE_BASE)?;
    clock_gating::load_blcg_for(services, ChipTable::Gp104, inputs, NV_PCE_BASE)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::clock_gating::{Child11d8, Object22c8, FEATURE_BLCG, FEATURE_SLCG};
    use super::*;
    use crate::rmapi::status::GENERIC;
    use std::vec::Vec;

    const DEFAULT_CG_INPUTS: ClockGatingInputs = ClockGatingInputs {
        gpu_22c8: None,
        gpu_6d41: false,
    };

    struct MockCeBus {
        regs: Vec<(u32, u32)>,
        reads: Vec<u32>,
        writes: Vec<(u32, u32)>,
        pmc_enables: Vec<u32>,
        mc_irqs: Vec<(u32, bool)>,
        feature_states: Vec<(u32, u32, u32)>,
        recorded_features: Vec<(u32, u32, bool)>,
        poll_reg: Option<u32>,
        status_polls: Vec<u32>,
        poll_idx: usize,
        fail_read_at_call: Option<(u32, usize)>,
        read_counts: Vec<(u32, usize)>,
        fail_write_at: Option<u32>,
        fail_write_values: Vec<(u32, u32)>,
        fail_pmc: bool,
        fail_irq_enable: bool,
        fail_irq_disable: bool,
    }

    impl MockCeBus {
        fn new() -> Self {
            Self {
                regs: Vec::new(),
                reads: Vec::new(),
                writes: Vec::new(),
                pmc_enables: Vec::new(),
                mc_irqs: Vec::new(),
                feature_states: Vec::new(),
                recorded_features: Vec::new(),
                poll_reg: None,
                status_polls: Vec::new(),
                poll_idx: 0,
                fail_read_at_call: None,
                read_counts: Vec::new(),
                fail_write_at: None,
                fail_write_values: Vec::new(),
                fail_pmc: false,
                fail_irq_enable: false,
                fail_irq_disable: false,
            }
        }

        fn set(&mut self, reg: u32, val: u32) {
            if let Some((_, cur)) = self.regs.iter_mut().find(|(r, _)| *r == reg) {
                *cur = val;
            } else {
                self.regs.push((reg, val));
            }
        }

        fn get(&self, reg: u32) -> u32 {
            self.regs
                .iter()
                .find(|(r, _)| *r == reg)
                .map_or(0, |(_, v)| *v)
        }
    }

    impl RegisterIo for MockCeBus {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.reads.push(offset);
            let count =
                if let Some((_, c)) = self.read_counts.iter_mut().find(|(r, _)| *r == offset) {
                    *c += 1;
                    *c
                } else {
                    self.read_counts.push((offset, 1));
                    1
                };
            if self.fail_read_at_call == Some((offset, count)) {
                return Err(INVALID_STATE);
            }
            if self.poll_reg == Some(offset) && !self.status_polls.is_empty() {
                let idx = self.poll_idx.min(self.status_polls.len() - 1);
                self.poll_idx += 1;
                return Ok(self.status_polls[idx]);
            }
            Ok(self.get(offset))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if self.fail_write_at == Some(offset)
                || self.fail_write_values.contains(&(offset, value))
            {
                return Err(INVALID_STATE);
            }
            self.writes.push((offset, value));
            if (NV_PCE_LCE_BASE..NV_PCE_LCE_BASE + GP104_MAX_LCES * NV_PCE_LCE_STRIDE)
                .contains(&offset)
                && (offset - NV_PCE_LCE_BASE) % NV_PCE_LCE_STRIDE == 0x10
            {
                let cur = self.get(offset);
                self.set(offset, cur & !value);
            } else {
                self.set(offset, value);
            }
            Ok(())
        }
    }

    impl clock_gating::Services for MockCeBus {
        fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
            Ok(self
                .feature_states
                .iter()
                .find(|&&(f, d, _)| f == feature && d == descriptor)
                .map_or(0, |&(_, _, s)| s))
        }

        fn record_feature(
            &mut self,
            feature: u32,
            descriptor: u32,
            flag: bool,
        ) -> Result<(), NvStatus> {
            self.recorded_features.push((feature, descriptor, flag));
            Ok(())
        }

        fn graphics_select(&mut self) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }

        fn graphics_write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }

        fn nv042890(&mut self) -> Result<bool, NvStatus> {
            Ok(false)
        }

        fn nv042924(&mut self) -> Result<(), NvStatus> {
            Ok(())
        }

        fn nv042925(&mut self) -> Result<(), NvStatus> {
            Ok(())
        }

        fn child_slot_118(&mut self, _flag: bool) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }

        fn child_slot_178(&mut self, _offset: u32) -> Result<bool, NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }

        fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }

        fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
            Err(NvStatus::NOT_SUPPORTED)
        }
    }

    impl Gp104CeServices for MockCeBus {
        fn enable_pmc(&mut self, public_id: u32) -> Result<(), NvStatus> {
            if self.fail_pmc {
                return Err(GENERIC);
            }
            self.pmc_enables.push(public_id);
            Ok(())
        }

        fn set_mc_irq_enable(&mut self, mc_engine_id: u32, enable: bool) -> Result<(), NvStatus> {
            if enable && self.fail_irq_enable {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            if !enable && self.fail_irq_disable {
                return Err(INVALID_STATE);
            }
            self.mc_irqs.push((mc_engine_id, enable));
            Ok(())
        }
    }

    #[test]
    fn gp104_ce_offsets_ids_pce_map_and_dual_grce_sharing() {
        assert_eq!(lce_status_reg(0), Some(0x10_4400));
        assert_eq!(lce_intr_en_reg(0), Some(0x10_440c));
        assert_eq!(lce_intr_status_reg(0), Some(0x10_4410));
        assert_eq!(lce_intr_ctrl_reg(2), Some(0x10_4514));
        assert_eq!(lce_launcherr_reg(0), Some(0x10_4418));
        assert_eq!(lce_status_reg(GP104_MAX_LCES), None);

        assert_eq!(
            (mc_engine_idx(0), mc_engine_idx(5), mc_engine_idx(6)),
            (Some(0x0f), Some(0x14), None)
        );
        assert_eq!(
            (
                nonstall_notifier_id(0),
                nonstall_notifier_id(5),
                nonstall_notifier_id(6)
            ),
            (Some(0x17), Some(0x1c), None)
        );
        assert_eq!(
            (
                rc_error_id(0),
                rc_error_id(2),
                rc_error_id(3),
                rc_error_id(5),
                rc_error_id(6)
            ),
            (Some(0x27), Some(0x29), Some(0x46), Some(0x48), None)
        );

        let mut bus = MockCeBus::new();
        bus.set(NV_PCE_PCE_MAP, 0xffff_000f);
        assert_eq!(active_pce_map(&mut bus), Ok(0x000f));

        // Dual GRCE slots in 0x10_4034: GRCE0 shared with LCE2 (0x0a), GRCE1 shared with LCE3 (0x0b << 8).
        bus.set(NV_PCE_GRCE_CONFIG, 0x0b0a);
        assert_eq!(is_shared_with_gr(&mut bus, 0, true), Ok(true));
        assert_eq!(is_shared_with_gr(&mut bus, 1, true), Ok(true));
        assert_eq!(is_shared_with_gr(&mut bus, 2, false), Ok(true));
        assert_eq!(is_shared_with_gr(&mut bus, 3, false), Ok(true));
        assert_eq!(is_shared_with_gr(&mut bus, 4, false), Ok(false));
        assert_eq!(
            is_shared_with_gr(&mut bus, 6, false),
            Err(NvStatus::INVALID_ARGUMENT)
        );

        // SHARED bits clear (0x0302): GRCE0/GRCE1 are not shared with another LCE,
        // while selector comparisons match LCE2/LCE3 per `_nv019004rm`.
        bus.set(NV_PCE_GRCE_CONFIG, 0x0302);
        assert_eq!(is_shared_with_gr(&mut bus, 0, true), Ok(false));
        assert_eq!(is_shared_with_gr(&mut bus, 1, true), Ok(false));
        assert_eq!(is_shared_with_gr(&mut bus, 2, false), Ok(true));

        // PRI faults fail closed.
        bus.set(NV_PCE_PCE_MAP, 0xbadf_0100);
        assert!(active_pce_map(&mut bus).is_err());
        bus.set(NV_PCE_GRCE_CONFIG, 0xffff_ffff);
        assert!(is_shared_with_gr(&mut bus, 0, true).is_err());
    }

    #[test]
    fn gp104_ce_pce_mask_for_lce_matches_nv018886rm() {
        // Multi-PCE direct lookup from 0x10_4028 and 0x10_402c (exact read order [0x28, 0x2c]);
        // even with is_grce=true, a direct hit skips 0x10_4034 and never invokes the peer callback.
        let mut bus = MockCeBus::new();
        bus.set(NV_PCE_PCE_MAP, 0xffff_0025);
        bus.set(NV_PCE_PCE2LCE_CONFIG0, 0x0021_000a);
        let got = pce_mask_for_lce(&mut bus, 2, 2, true, |_, _| {
            panic!("unexpected peer lookup")
        });
        assert_eq!(got, Ok(0x21));
        assert_eq!(bus.reads, std::vec![NV_PCE_PCE_MAP, NV_PCE_PCE2LCE_CONFIG0]);

        // PCE bit 8 aliases nibble 0 because stock masks shift by 0x1c.
        let mut wrap = MockCeBus::new();
        wrap.set(NV_PCE_PCE_MAP, 0x0101);
        wrap.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_0002);
        let got = pce_mask_for_lce(&mut wrap, 2, 2, false, |_, _| {
            panic!("unexpected peer lookup")
        });
        assert_eq!(got, Ok(0x0101));
        assert_eq!(
            wrap.reads,
            std::vec![NV_PCE_PCE_MAP, NV_PCE_PCE2LCE_CONFIG0]
        );

        // Non-GRCE empty lookup still reads 0x28 then 0x2c and skips 0x34.
        let mut non_grce = MockCeBus::new();
        non_grce.set(NV_PCE_PCE_MAP, 0);
        non_grce.set(NV_PCE_GRCE_CONFIG, 0x0b00);
        let got = pce_mask_for_lce(&mut non_grce, 1, 5, false, |_, _| {
            panic!("unexpected peer lookup")
        });
        assert_eq!(got, Ok(0));
        assert_eq!(
            non_grce.reads,
            std::vec![NV_PCE_PCE_MAP, NV_PCE_PCE2LCE_CONFIG0]
        );

        // GRCE with SHARED=0 reads 0x34 and returns 0 without consulting peers.
        let mut unshared = MockCeBus::new();
        unshared.set(NV_PCE_PCE_MAP, 0);
        unshared.set(NV_PCE_GRCE_CONFIG, 0x0300);
        let got = pce_mask_for_lce(&mut unshared, 1, 5, true, |_, _| {
            panic!("unexpected peer lookup")
        });
        assert_eq!(got, Ok(0));
        assert_eq!(
            unshared.reads,
            std::vec![NV_PCE_PCE_MAP, NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG]
        );

        // GRCE1 with SHARED=1 delegates to peer slot 3 (returning 0 when peer is absent).
        let mut peer_hit = MockCeBus::new();
        peer_hit.set(NV_PCE_PCE_MAP, 0);
        peer_hit.set(NV_PCE_GRCE_CONFIG, 0x0b00);
        let mut seen_peer = None;
        let got = pce_mask_for_lce(&mut peer_hit, 1, 5, true, |_, slot| {
            seen_peer = Some(slot);
            Ok(Some(0xc))
        });
        assert_eq!((got, seen_peer), (Ok(0xc), Some(3)));
        assert_eq!(
            peer_hit.reads,
            std::vec![NV_PCE_PCE_MAP, NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG]
        );

        let mut peer_null = MockCeBus::new();
        peer_null.set(NV_PCE_PCE_MAP, 0);
        peer_null.set(NV_PCE_GRCE_CONFIG, 0x0b00);
        assert_eq!(
            pce_mask_for_lce(&mut peer_null, 1, 5, true, |_, _| Ok(None)),
            Ok(0)
        );

        // public_id >= 4 wraps GRCE slot bit position mod 32 per `_nv018886rm` (`0x16c701..0x16c73a`:
        // `(id*8 + 3) & 0x1f`, `(id*8) & 0x18`), aliasing public_id=5 to GRCE1 (bit 11, bits 10:8).
        let mut id_wrap = MockCeBus::new();
        id_wrap.set(NV_PCE_PCE_MAP, 0);
        id_wrap.set(NV_PCE_GRCE_CONFIG, 0x0b00);
        assert_eq!(
            pce_mask_for_lce(&mut id_wrap, 5, 5, true, |_, slot| Ok(Some(slot + 0x10))),
            Ok(0x13)
        );

        // Invalid IDs reject before touching BAR0; peer callback errors and PRI faults fail closed.
        bus.reads.clear();
        assert_eq!(
            pce_mask_for_lce(&mut bus, 6, 0, false, |_, _| Ok(None)),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            pce_mask_for_lce(&mut bus, 0, 6, false, |_, _| Ok(None)),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert!(bus.reads.is_empty());
        assert_eq!(
            pce_mask_for_lce(&mut peer_null, 1, 5, true, |_, _| Err(INVALID_STATE)),
            Err(INVALID_STATE)
        );
        for (reg, bad, exp_reads) in [
            (NV_PCE_PCE_MAP, 0xbadf_0001, std::vec![NV_PCE_PCE_MAP]),
            (
                NV_PCE_PCE2LCE_CONFIG0,
                0xffff_ffff,
                std::vec![NV_PCE_PCE_MAP, NV_PCE_PCE2LCE_CONFIG0],
            ),
            (
                NV_PCE_GRCE_CONFIG,
                0xbadf_5040,
                std::vec![NV_PCE_PCE_MAP, NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG],
            ),
        ] {
            let mut fault = MockCeBus::new();
            fault.set(NV_PCE_PCE_MAP, 0);
            fault.set(NV_PCE_PCE2LCE_CONFIG0, 0);
            fault.set(NV_PCE_GRCE_CONFIG, 0x0b00);
            fault.set(reg, bad);
            let res = pce_mask_for_lce(&mut fault, 1, 5, true, |_, _| {
                panic!("unexpected peer lookup")
            });
            assert_eq!(res, Err(INVALID_STATE));
            assert_eq!(fault.reads, exp_reads);
        }
    }

    #[test]
    fn gp104_ce_program_pce2lce_and_grce_config_matches_nv019053rm() {
        // No overrides: exact read order [0x2c, 0x34, 0x28] and write order 0x34=0 -> 0x2c -> 0x34.
        let mut plain = MockCeBus::new();
        plain.set(NV_PCE_PCE_MAP, 0x000f);
        plain.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210);
        plain.set(NV_PCE_GRCE_CONFIG, 0x0a0b);
        assert_eq!(
            program_pce2lce_and_grce_config(&mut plain, 0, None, None),
            Ok((0x0000_3210, 0x0a0b))
        );
        assert_eq!(
            plain.reads,
            std::vec![NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG, NV_PCE_PCE_MAP]
        );
        assert_eq!(
            plain.writes,
            std::vec![
                (NV_PCE_GRCE_CONFIG, 0),
                (NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210),
                (NV_PCE_GRCE_CONFIG, 0x0a0b),
            ]
        );

        // +0x510 PCE2LCE override masks values to 3 bits (0xd -> 5) and preserves bit 3.
        let mut pce_ovr = MockCeBus::new();
        pce_ovr.set(NV_PCE_PCE_MAP, 0x0005);
        pce_ovr.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_3218);
        pce_ovr.set(NV_PCE_GRCE_CONFIG, 0x0a0b);
        let mut overrides = [0u32; GP104_PCE2LCE_OVERRIDES];
        overrides[0] = 0xd;
        overrides[2] = 0x6;
        assert_eq!(
            program_pce2lce_and_grce_config(&mut pce_ovr, 0, Some(&overrides), None),
            Ok((0x0000_361d, 0x0a0b))
        );
        assert_eq!(
            pce_ovr.writes,
            std::vec![
                (NV_PCE_GRCE_CONFIG, 0),
                (NV_PCE_PCE2LCE_CONFIG0, 0x0000_361d),
                (NV_PCE_GRCE_CONFIG, 0x0a0b),
            ]
        );

        // +0x510 nibble wrap quirk: PCE bit 8 overrides nibble 0 (bits 2:0).
        let mut pce_wrap = MockCeBus::new();
        pce_wrap.set(NV_PCE_PCE_MAP, 0x0100);
        pce_wrap.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210);
        pce_wrap.set(NV_PCE_GRCE_CONFIG, 0x0a0b);
        let mut wrap_ovr = [0u32; GP104_PCE2LCE_OVERRIDES];
        wrap_ovr[8] = 0x5;
        assert_eq!(
            program_pce2lce_and_grce_config(&mut pce_wrap, 0, Some(&wrap_ovr), None),
            Ok((0x0000_3215, 0x0a0b))
        );

        // +0x510 ascending traversal precedence on nibble wrap: with both PCE 0 and PCE 8
        // active and conflicting overrides, PCE 8 is applied last and wins on nibble 0.
        let mut pce_wrap_conflict = MockCeBus::new();
        pce_wrap_conflict.set(NV_PCE_PCE_MAP, 0x0101);
        pce_wrap_conflict.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210);
        pce_wrap_conflict.set(NV_PCE_GRCE_CONFIG, 0x0a0b);
        let mut conflict_ovr = [0u32; GP104_PCE2LCE_OVERRIDES];
        conflict_ovr[0] = 0x2;
        conflict_ovr[8] = 0x5;
        assert_eq!(
            program_pce2lce_and_grce_config(&mut pce_wrap_conflict, 0, Some(&conflict_ovr), None),
            Ok((0x0000_3215, 0x0a0b))
        );

        // +0x511 GRCE override: only peer slots 0..=19 count (20/21 ignored); nibble 0xf clears SHARED only.
        let mut grce_ovr = MockCeBus::new();
        grce_ovr.set(NV_PCE_PCE_MAP, 0);
        grce_ovr.set(NV_PCE_PCE2LCE_CONFIG0, 0x1111);
        grce_ovr.set(NV_PCE_GRCE_CONFIG, 0x0902);
        let mut peers = [None; 22];
        peers[0] = Some(GrcePeerEntry {
            group_id: 0,
            is_grce: true,
        });
        peers[2] = Some(GrcePeerEntry {
            group_id: 9,
            is_grce: true,
        });
        peers[3] = Some(GrcePeerEntry {
            group_id: 0,
            is_grce: false,
        });
        peers[4] = Some(GrcePeerEntry {
            group_id: 0,
            is_grce: true,
        });
        peers[20] = Some(GrcePeerEntry {
            group_id: 0,
            is_grce: true,
        });
        peers[21] = Some(GrcePeerEntry {
            group_id: 0,
            is_grce: true,
        });
        let grce_cfg = GrceOverrideConfig {
            grce_config_override: 0x0000_05f4,
            peers: &peers,
        };
        assert_eq!(
            program_pce2lce_and_grce_config(&mut grce_ovr, 0, Some(&overrides), Some(grce_cfg)),
            Ok((0x1111, 0x010c))
        );
        assert_eq!(
            grce_ovr.reads,
            std::vec![NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG, NV_PCE_PCE_MAP]
        );
        assert_eq!(
            grce_ovr.writes,
            std::vec![
                (NV_PCE_GRCE_CONFIG, 0),
                (NV_PCE_PCE2LCE_CONFIG0, 0x1111),
                (NV_PCE_GRCE_CONFIG, 0x010c),
            ]
        );

        // Both +0x510 and +0x511 active with a nonzero PCE map: both register words change in one call.
        let mut both_ovr = MockCeBus::new();
        both_ovr.set(NV_PCE_PCE_MAP, 0x0005);
        both_ovr.set(NV_PCE_PCE2LCE_CONFIG0, 0x1111);
        both_ovr.set(NV_PCE_GRCE_CONFIG, 0x0902);
        assert_eq!(
            program_pce2lce_and_grce_config(&mut both_ovr, 0, Some(&overrides), Some(grce_cfg)),
            Ok((0x1615, 0x010c))
        );
        assert_eq!(
            both_ovr.reads,
            std::vec![NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG, NV_PCE_PCE_MAP]
        );
        assert_eq!(
            both_ovr.writes,
            std::vec![
                (NV_PCE_GRCE_CONFIG, 0),
                (NV_PCE_PCE2LCE_CONFIG0, 0x1615),
                (NV_PCE_GRCE_CONFIG, 0x010c),
            ]
        );

        // +0x511 independent of +0x510: grce_count=0 leaves 0x10_4034 unchanged; nibble 0xb
        // (!= 0xf) still sets SHARED and masks peer LCE to 0x3.
        let mut grce_empty = MockCeBus::new();
        grce_empty.set(NV_PCE_PCE_MAP, 0x0001);
        grce_empty.set(NV_PCE_PCE2LCE_CONFIG0, 0x2222);
        grce_empty.set(NV_PCE_GRCE_CONFIG, 0x0a02);
        let empty_cfg = GrceOverrideConfig {
            grce_config_override: 0x0000_000b,
            peers: &[],
        };
        assert_eq!(
            program_pce2lce_and_grce_config(&mut grce_empty, 0, None, Some(empty_cfg)),
            Ok((0x2222, 0x0a02))
        );
        let mut grce_b = MockCeBus::new();
        grce_b.set(NV_PCE_PCE_MAP, 0x0001);
        grce_b.set(NV_PCE_PCE2LCE_CONFIG0, 0x2222);
        grce_b.set(NV_PCE_GRCE_CONFIG, 0x0a02);
        let one_peer = [Some(GrcePeerEntry {
            group_id: 0,
            is_grce: true,
        })];
        let b_cfg = GrceOverrideConfig {
            grce_config_override: 0x0000_000b,
            peers: &one_peer,
        };
        assert_eq!(
            program_pce2lce_and_grce_config(&mut grce_b, 0, None, Some(b_cfg)),
            Ok((0x2222, 0x0a0b))
        );

        // PRI / bus-loss fault on any of the three reads fails closed with zero BAR0 writes.
        for (reg, bad, exp_reads) in [
            (
                NV_PCE_PCE2LCE_CONFIG0,
                0xbadf_0000,
                std::vec![NV_PCE_PCE2LCE_CONFIG0],
            ),
            (
                NV_PCE_GRCE_CONFIG,
                0xffff_ffff,
                std::vec![NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG],
            ),
            (
                NV_PCE_PCE_MAP,
                0xbadf_5040,
                std::vec![NV_PCE_PCE2LCE_CONFIG0, NV_PCE_GRCE_CONFIG, NV_PCE_PCE_MAP],
            ),
        ] {
            let mut fault = MockCeBus::new();
            fault.set(reg, bad);
            assert_eq!(
                program_pce2lce_and_grce_config(&mut fault, 0, Some(&overrides), Some(grce_cfg)),
                Err(INVALID_STATE)
            );
            assert_eq!(fault.reads, exp_reads);
            assert!(fault.writes.is_empty());
        }

        // Write failure on each step of 0x34=0 -> 0x2c -> 0x34 stops immediately with no extra writes.
        let mut wr_fail_0 = MockCeBus::new();
        wr_fail_0.set(NV_PCE_PCE_MAP, 0x000f);
        wr_fail_0.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210);
        wr_fail_0.set(NV_PCE_GRCE_CONFIG, 0x0a0b);
        wr_fail_0.fail_write_values = std::vec![(NV_PCE_GRCE_CONFIG, 0)];
        assert_eq!(
            program_pce2lce_and_grce_config(&mut wr_fail_0, 0, None, None),
            Err(INVALID_STATE)
        );
        assert!(wr_fail_0.writes.is_empty());

        let mut wr_fail = MockCeBus::new();
        wr_fail.set(NV_PCE_PCE_MAP, 0x000f);
        wr_fail.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210);
        wr_fail.set(NV_PCE_GRCE_CONFIG, 0x0a0b);
        wr_fail.fail_write_at = Some(NV_PCE_PCE2LCE_CONFIG0);
        assert_eq!(
            program_pce2lce_and_grce_config(&mut wr_fail, 0, None, None),
            Err(INVALID_STATE)
        );
        assert_eq!(wr_fail.writes, std::vec![(NV_PCE_GRCE_CONFIG, 0)]);

        let mut wr_fail_tail = MockCeBus::new();
        wr_fail_tail.set(NV_PCE_PCE_MAP, 0x000f);
        wr_fail_tail.set(NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210);
        wr_fail_tail.set(NV_PCE_GRCE_CONFIG, 0x0a0b);
        wr_fail_tail.fail_write_values = std::vec![(NV_PCE_GRCE_CONFIG, 0x0a0b)];
        assert_eq!(
            program_pce2lce_and_grce_config(&mut wr_fail_tail, 0, None, None),
            Err(INVALID_STATE)
        );
        assert_eq!(
            wr_fail_tail.writes,
            std::vec![
                (NV_PCE_GRCE_CONFIG, 0),
                (NV_PCE_PCE2LCE_CONFIG0, 0x0000_3210),
            ]
        );
    }

    #[test]
    fn gp104_ce_load_unload_rollback_and_flag_paths() {
        assert_eq!(Gp104CeEngine::new(6, 0), Err(NvStatus::INVALID_ARGUMENT));
        assert_eq!(Gp104CeEngine::new(0, 6), Err(NvStatus::INVALID_ARGUMENT));

        let mut bus = MockCeBus::new();
        let ctrl_reg = lce_intr_ctrl_reg(2).unwrap();
        bus.set(ctrl_reg, 0x10);
        let mut ce = Gp104CeEngine::new(2, 2).unwrap();
        assert!(ce.is_in_reset());

        ce.state_load(&mut bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(
            ce.is_loaded()
                && !ce.is_in_reset()
                && ce.is_clock_gating_owner()
                && !ce.nonstall_disabled()
                && !ce.has_pending_cleanup()
        );
        assert_eq!(bus.pmc_enables, std::vec![2]);
        assert_eq!(bus.mc_irqs, std::vec![(0x11, true)]);
        assert_eq!(
            bus.writes,
            std::vec![(ctrl_reg, 0x11), (0x10_4204, 0x40), (0x10_4200, 0xc242)]
        );
        assert_eq!(
            bus.recorded_features,
            std::vec![
                (FEATURE_SLCG, GP104_CE_ENGINE_DESC, true),
                (FEATURE_BLCG, GP104_CE_ENGINE_DESC, true)
            ]
        );

        // Clock-gating policy honors feature_state == 1 (disabled SLCG 0x7fe, BLCG 0) and skip guards.
        let mut policy_disabled = MockCeBus::new();
        policy_disabled.feature_states = std::vec![
            (FEATURE_SLCG, GP104_CE_ENGINE_DESC, 1),
            (FEATURE_BLCG, GP104_CE_ENGINE_DESC, 1),
        ];
        load_gp104_ce_clock_gating(&mut policy_disabled, DEFAULT_CG_INPUTS).unwrap();
        assert_eq!(
            policy_disabled.writes,
            std::vec![(0x10_4204, 0x7fe), (0x10_4200, 0)]
        );
        assert_eq!(
            policy_disabled.recorded_features,
            std::vec![(FEATURE_BLCG, GP104_CE_ENGINE_DESC, false)]
        );

        let mut policy_skipped = MockCeBus::new();
        let skipped_inputs = ClockGatingInputs {
            gpu_22c8: Some(Object22c8 {
                ptr_11c0: false,
                byte_269: false,
                byte_280: false,
                child_11d8: Some(Child11d8 {
                    byte_183: true,
                    byte_184: true,
                    byte_189: false,
                    byte_18b: false,
                }),
            }),
            gpu_6d41: false,
        };
        load_gp104_ce_clock_gating(&mut policy_skipped, skipped_inputs).unwrap();
        assert!(policy_skipped.writes.is_empty() && policy_skipped.recorded_features.is_empty());

        // Idempotent second load and unload with IRQ flag.
        bus.writes.clear();
        ce.state_load(&mut bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(bus.writes.is_empty());
        ce.state_unload(&mut bus, CE_STATE_FLAG_IRQ).unwrap();
        assert!(!ce.is_loaded() && ce.is_in_reset());
        assert!(bus.writes.is_empty());
        assert_eq!(bus.mc_irqs, std::vec![(0x11, true), (0x11, false)]);

        // nonstall_disabled=true clears bit 0 of per-LCE INTR_CTRL; CG owner=false skips CG.
        bus.set(ctrl_reg, 0x11);
        bus.writes.clear();
        bus.mc_irqs.clear();
        ce.state_load(&mut bus, CE_STATE_FLAG_IRQ, false, true, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce.nonstall_disabled() && !ce.is_clock_gating_owner());
        assert_eq!(bus.writes, std::vec![(ctrl_reg, 0x10)]);

        // Unload with flags=0 skips _nv019115rm(false) (leaves in_reset=false); reload with flags=0 preserves nonstall_disabled.
        ce.state_unload(&mut bus, 0).unwrap();
        assert!(!ce.is_loaded() && !ce.is_in_reset());
        assert_eq!(bus.mc_irqs, std::vec![(0x11, true)]);
        bus.writes.clear();
        ce.state_load(&mut bus, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce.nonstall_disabled() && !ce.is_in_reset());
        assert!(bus.writes.is_empty());

        // Unload propagates _nv019115rm(false) error (leaves in_reset=false until retry succeeds).
        bus.fail_irq_disable = true;
        assert_eq!(
            ce.state_unload(&mut bus, CE_STATE_FLAG_IRQ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());
        bus.fail_irq_disable = false;
        ce.state_unload(&mut bus, 0).unwrap();
        assert!(!ce.has_pending_cleanup() && ce.is_in_reset());
        assert_eq!(bus.mc_irqs, std::vec![(0x11, true), (0x11, false)]);

        // PMC failure and IRQ-enable failure leave unloaded with no BAR0 writes.
        let mut pmc_fail = MockCeBus::new();
        pmc_fail.fail_pmc = true;
        assert_eq!(
            ce.state_load(
                &mut pmc_fail,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(GENERIC)
        );
        assert!(!ce.is_loaded() && pmc_fail.writes.is_empty());

        let mut irq_fail = MockCeBus::new();
        irq_fail.fail_irq_enable = true;
        assert_eq!(
            ce.state_load(
                &mut irq_fail,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(NvStatus::NOT_SUPPORTED)
        );
        // Stock _nv019113rm / _nv019098rm does not call _nv019115rm(false) when _nv019115rm(true) fails,
        // so PMC stays enabled (in_reset=false) from the preceding enable_pmc call.
        assert!(!ce.is_loaded() && !ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(irq_fail.pmc_enables, std::vec![2]);
        assert!(irq_fail.mc_irqs.is_empty() && irq_fail.writes.is_empty());

        // Start from a disabled CE for the independent rollback sub-cases below.
        let mut ce = Gp104CeEngine::new(2, 2).unwrap();

        // PRI fault on INTR_CTRL rolls back MC IRQ (and retains pending disable if rollback fails).
        let mut pri_fail = MockCeBus::new();
        pri_fail.set(ctrl_reg, 0xbadf_0000);
        pri_fail.fail_irq_disable = true;
        assert!(ce
            .state_load(
                &mut pri_fail,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            )
            .is_err());
        assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());
        pri_fail.fail_irq_disable = false;
        ce.state_unload(&mut pri_fail, 0).unwrap();
        assert!(!ce.has_pending_cleanup());
        assert_eq!(pri_fail.mc_irqs, std::vec![(0x11, true), (0x11, false)]);

        // Clock-gating failure with clean rollback clears pending cleanup immediately.
        let mut cg_clean = MockCeBus::new();
        cg_clean.set(ctrl_reg, 0x0);
        cg_clean.fail_write_at = Some(0x10_4200);
        assert_eq!(
            ce.state_load(
                &mut cg_clean,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.has_pending_cleanup() && ce.is_in_reset());
        assert_eq!(cg_clean.get(ctrl_reg), 0x0);
        assert_eq!(cg_clean.mc_irqs, std::vec![(0x11, true), (0x11, false)]);

        // Clock-gating failure with failed INTR_CTRL restore + failed MC disable retains both
        // pending operations; repeated IRQ load preserves the original saved value (0x0),
        // flags=0 load retries cleanup, partial retry does not repeat succeeded steps, and
        // state_unload(flags=0) completes remaining pending MC IRQ disable.
        let mut cg_fail = MockCeBus::new();
        cg_fail.set(ctrl_reg, 0x0);
        cg_fail.fail_write_at = Some(0x10_4200);
        cg_fail.fail_write_values = std::vec![(ctrl_reg, 0x0)];
        cg_fail.fail_irq_disable = true;
        assert_eq!(
            ce.state_load(
                &mut cg_fail,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());
        assert_eq!(cg_fail.get(ctrl_reg), 0x1);

        // Second IRQ load while INTR_CTRL is already 0x1 still preserves original 0x0 on rollback.
        assert_eq!(
            ce.state_load(
                &mut cg_fail,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());

        // flags=0 retry while MC disable still fails must NOT restore/clear pending_ctrl_restore
        // before the pending NV_PMC_ENABLE reset pulse completes; state_unload(0) completes both.
        cg_fail.fail_write_values.clear();
        cg_fail.writes.clear();
        assert_eq!(
            ce.state_load(&mut cg_fail, 0, false, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && ce.has_pending_cleanup());
        assert_eq!(cg_fail.get(ctrl_reg), 0x1);
        assert!(cg_fail.writes.is_empty());

        cg_fail.writes.clear();
        cg_fail.mc_irqs.clear();
        cg_fail.fail_irq_disable = false;
        ce.state_unload(&mut cg_fail, 0).unwrap();
        assert!(!ce.has_pending_cleanup() && ce.is_in_reset());
        assert_eq!(cg_fail.get(ctrl_reg), 0x0);
        assert_eq!(cg_fail.writes, std::vec![(ctrl_reg, 0x0)]);
        assert_eq!(cg_fail.mc_irqs, std::vec![(0x11, false)]);

        // flags=0 state_load succeeds once pending cleanup succeeds.
        let mut load_retry = MockCeBus::new();
        load_retry.set(ctrl_reg, 0x0);
        load_retry.fail_write_at = Some(0x10_4200);
        load_retry.fail_irq_disable = true;
        assert_eq!(
            ce.state_load(
                &mut load_retry,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(ce.has_pending_cleanup());
        load_retry.fail_irq_disable = false;
        load_retry.pmc_enables.clear();
        load_retry.mc_irqs.clear();
        ce.state_load(&mut load_retry, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce.is_loaded() && !ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(load_retry.mc_irqs, std::vec![(0x11, false)]);
        assert_eq!(load_retry.pmc_enables, std::vec![2, 2]);
        ce.state_unload(&mut load_retry, 0).unwrap();
    }

    #[test]
    fn gp104_ce_retry_flags0_load_reenables_shared_pmc_enable_bit() {
        const NV_PMC_ENABLE: u32 = 0x0000_0200;
        struct SharedPmcBus {
            inner: MockCeBus,
            ce_bit: u32,
            fail_reenable_after_disable: bool,
            wipe_ctrl_on_disable: Option<u32>,
        }
        impl RegisterIo for SharedPmcBus {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        impl clock_gating::Services for SharedPmcBus {
            fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
                self.inner.feature_state(feature, descriptor)
            }
            fn record_feature(
                &mut self,
                feature: u32,
                descriptor: u32,
                flag: bool,
            ) -> Result<(), NvStatus> {
                self.inner.record_feature(feature, descriptor, flag)
            }
            fn graphics_select(&mut self) -> Result<(), NvStatus> {
                self.inner.graphics_select()
            }
            fn graphics_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.graphics_write32(offset, value)
            }
            fn nv042890(&mut self) -> Result<bool, NvStatus> {
                self.inner.nv042890()
            }
            fn nv042924(&mut self) -> Result<(), NvStatus> {
                self.inner.nv042924()
            }
            fn nv042925(&mut self) -> Result<(), NvStatus> {
                self.inner.nv042925()
            }
            fn child_slot_118(&mut self, flag: bool) -> Result<(), NvStatus> {
                self.inner.child_slot_118(flag)
            }
            fn child_slot_178(&mut self, offset: u32) -> Result<bool, NvStatus> {
                self.inner.child_slot_178(offset)
            }
            fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
                self.inner.graphics_slot_c78()
            }
            fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
                self.inner.graphics_slot_1038()
            }
        }
        impl Gp104CeServices for SharedPmcBus {
            fn enable_pmc(&mut self, public_id: u32) -> Result<(), NvStatus> {
                if self.fail_reenable_after_disable
                    && self.inner.get(NV_PMC_ENABLE) & self.ce_bit == 0
                {
                    return Err(GENERIC);
                }
                let next = self.inner.get(NV_PMC_ENABLE) | self.ce_bit;
                self.inner.set(NV_PMC_ENABLE, next);
                self.inner.enable_pmc(public_id)
            }
            fn set_mc_irq_enable(
                &mut self,
                mc_engine_id: u32,
                enable: bool,
            ) -> Result<(), NvStatus> {
                self.inner.set_mc_irq_enable(mc_engine_id, enable)?;
                let cur = self.inner.get(NV_PMC_ENABLE);
                let next = if enable {
                    cur | self.ce_bit
                } else {
                    cur & !self.ce_bit
                };
                self.inner.set(NV_PMC_ENABLE, next);
                if !enable {
                    if let Some(reg) = self.wipe_ctrl_on_disable {
                        self.inner.set(reg, 0xdeaf_0000);
                    }
                }
                Ok(())
            }
        }

        let ctrl_reg = lce_intr_ctrl_reg(2).unwrap();
        let mut bus = SharedPmcBus {
            inner: MockCeBus::new(),
            ce_bit: 1 << 21,
            fail_reenable_after_disable: false,
            wipe_ctrl_on_disable: None,
        };
        bus.inner.set(ctrl_reg, 0x0);
        bus.inner.fail_write_at = Some(0x10_4200);
        bus.inner.fail_irq_disable = true;

        // 1. BLCG write fails and rollback set_mc_irq_enable(false) fails -> pending_mc_irq_disable=true.
        let mut ce = Gp104CeEngine::new(2, 2).unwrap();
        assert_eq!(
            ce.state_load(&mut bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());

        // 2. Retry with flags=0 clears the shared NV_PMC_ENABLE bit during cleanup, then re-enables it
        //    before returning Ok(()) so the CE is never left disabled while loaded=true.
        bus.inner.fail_irq_disable = false;
        bus.inner.pmc_enables.clear();
        bus.inner.mc_irqs.clear();
        ce.state_load(&mut bus, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce.is_loaded() && !ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(bus.inner.get(NV_PMC_ENABLE) & bus.ce_bit, bus.ce_bit);
        assert_eq!(bus.inner.mc_irqs, std::vec![(0x11, false)]);
        assert_eq!(bus.inner.pmc_enables, std::vec![2, 2]);

        // 3. If the post-cleanup enable_pmc fails, state_load returns Err with loaded=false,
        //    in_reset=true, and pending_ctrl_restore latched (captured before the reset pulse).
        let mut ce2 = Gp104CeEngine::new(2, 2).unwrap();
        bus.inner.set(NV_PMC_ENABLE, 0);
        bus.inner.fail_irq_disable = true;
        assert_eq!(
            ce2.state_load(&mut bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce2.is_loaded() && !ce2.is_in_reset() && ce2.has_pending_cleanup());
        bus.inner.fail_irq_disable = false;
        bus.inner.pmc_enables.clear();
        bus.fail_reenable_after_disable = true;
        assert_eq!(
            ce2.state_load(&mut bus, 0, false, false, DEFAULT_CG_INPUTS),
            Err(GENERIC)
        );
        assert_eq!(bus.inner.pmc_enables, std::vec![2]);
        assert!(!ce2.is_loaded() && ce2.is_in_reset() && ce2.has_pending_cleanup());
        assert_eq!(bus.inner.get(NV_PMC_ENABLE) & bus.ce_bit, 0);

        // 4. If clock gating fails on a flags=0 retry after post-cleanup enable_pmc re-enabled
        //    the shared NV_PMC_ENABLE bit, in_reset stays false and mc_enabled stays true so a
        //    subsequent failed IRQ load does not clear that pre-existing enable bit.
        let mut ce3 = Gp104CeEngine::new(2, 2).unwrap();
        bus.fail_reenable_after_disable = false;
        bus.inner.set(NV_PMC_ENABLE, 0);
        bus.inner.set(ctrl_reg, 0x0);
        bus.inner.fail_write_at = Some(0x10_4200);
        bus.inner.fail_irq_disable = true;
        assert_eq!(
            ce3.state_load(&mut bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce3.is_loaded() && !ce3.is_in_reset() && ce3.has_pending_cleanup());
        bus.inner.fail_irq_disable = false;
        bus.inner.pmc_enables.clear();
        bus.inner.mc_irqs.clear();
        assert_eq!(
            ce3.state_load(&mut bus, 0, true, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce3.is_loaded() && !ce3.is_in_reset() && !ce3.has_pending_cleanup());
        assert_eq!(bus.inner.get(NV_PMC_ENABLE) & bus.ce_bit, bus.ce_bit);
        assert_eq!(bus.inner.mc_irqs, std::vec![(0x11, false)]);
        assert_eq!(bus.inner.pmc_enables, std::vec![2, 2]);
        bus.inner.mc_irqs.clear();
        assert_eq!(
            ce3.state_load(&mut bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce3.is_loaded() && !ce3.is_in_reset() && !ce3.has_pending_cleanup());
        assert_eq!(bus.inner.get(NV_PMC_ENABLE) & bus.ce_bit, bus.ce_bit);
        assert_eq!(bus.inner.mc_irqs, std::vec![(0x11, true)]);

        // 5. A fresh flags=0 load whose clock gating fails after enable_pmc also leaves in_reset=false.
        let mut ce4 = Gp104CeEngine::new(2, 2).unwrap();
        bus.inner.set(NV_PMC_ENABLE, 0);
        bus.inner.pmc_enables.clear();
        bus.inner.mc_irqs.clear();
        assert_eq!(
            ce4.state_load(&mut bus, 0, true, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce4.is_loaded() && !ce4.is_in_reset() && !ce4.has_pending_cleanup());
        assert_eq!(bus.inner.get(NV_PMC_ENABLE) & bus.ce_bit, bus.ce_bit);
        assert_eq!(bus.inner.pmc_enables, std::vec![2]);
        assert!(bus.inner.mc_irqs.is_empty());

        // 6. When both pending_ctrl_restore and pending_mc_irq_disable are set on a flags=0 retry,
        //    clearing NV_PMC_ENABLE may reset INTR_CTRL on real silicon, so INTR_CTRL is restored
        //    after the disable + re-enable pulse (and stays preserved across failed disable,
        //    failed post-disable enable_pmc, and a subsequent IRQ load).
        let setup_pending_both = |ce: &mut Gp104CeEngine, wipe_bus: &mut SharedPmcBus| {
            wipe_bus.fail_reenable_after_disable = false;
            wipe_bus.inner.set(NV_PMC_ENABLE, 0);
            wipe_bus.inner.set(ctrl_reg, 0x10);
            wipe_bus.inner.fail_write_at = Some(0x10_4200);
            wipe_bus.inner.fail_write_values = std::vec![(ctrl_reg, 0x10)];
            wipe_bus.inner.fail_irq_disable = true;
            assert_eq!(
                ce.state_load(wipe_bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS),
                Err(INVALID_STATE)
            );
            assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());
            assert_eq!(wipe_bus.inner.get(ctrl_reg), 0x11);
            wipe_bus.inner.fail_write_values.clear();
            wipe_bus.inner.fail_irq_disable = false;
            wipe_bus.inner.fail_write_at = None;
            wipe_bus.inner.writes.clear();
            wipe_bus.inner.pmc_enables.clear();
            wipe_bus.inner.mc_irqs.clear();
        };

        // 6a. Failed post-disable enable_pmc leaves pending_ctrl_restore latched and writes nothing.
        let mut ce5 = Gp104CeEngine::new(2, 2).unwrap();
        let mut wipe_bus = SharedPmcBus {
            inner: MockCeBus::new(),
            ce_bit: 1 << 21,
            fail_reenable_after_disable: false,
            wipe_ctrl_on_disable: Some(ctrl_reg),
        };
        setup_pending_both(&mut ce5, &mut wipe_bus);
        wipe_bus.fail_reenable_after_disable = true;
        assert_eq!(
            ce5.state_load(&mut wipe_bus, 0, false, false, DEFAULT_CG_INPUTS),
            Err(GENERIC)
        );
        assert!(!ce5.is_loaded() && ce5.is_in_reset() && ce5.has_pending_cleanup());
        assert_eq!(wipe_bus.inner.get(NV_PMC_ENABLE) & wipe_bus.ce_bit, 0);
        assert_eq!(wipe_bus.inner.pmc_enables, std::vec![2]);
        assert_eq!(wipe_bus.inner.mc_irqs, std::vec![(0x11, false)]);
        assert_eq!(wipe_bus.inner.get(ctrl_reg), 0xdeaf_0000);
        assert!(wipe_bus.inner.writes.is_empty());

        // Following flags=0 retry re-enables PMC and restores the preserved INTR_CTRL value.
        wipe_bus.fail_reenable_after_disable = false;
        wipe_bus.inner.pmc_enables.clear();
        wipe_bus.inner.mc_irqs.clear();
        ce5.state_load(&mut wipe_bus, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce5.is_loaded() && !ce5.is_in_reset() && !ce5.has_pending_cleanup());
        assert_eq!(wipe_bus.inner.get(ctrl_reg), 0x10);
        assert_eq!(wipe_bus.inner.writes, std::vec![(ctrl_reg, 0x10)]);
        assert_eq!(wipe_bus.inner.pmc_enables, std::vec![2]);
        assert!(wipe_bus.inner.mc_irqs.is_empty());

        // 6b. Single-call flags=0 happy path restores INTR_CTRL after disable + re-enable wipe.
        let mut ce6 = Gp104CeEngine::new(2, 2).unwrap();
        setup_pending_both(&mut ce6, &mut wipe_bus);
        ce6.state_load(&mut wipe_bus, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce6.is_loaded() && !ce6.is_in_reset() && !ce6.has_pending_cleanup());
        assert_eq!(wipe_bus.inner.pmc_enables, std::vec![2, 2]);
        assert_eq!(wipe_bus.inner.mc_irqs, std::vec![(0x11, false)]);
        assert_eq!(wipe_bus.inner.get(ctrl_reg), 0x10);
        assert_eq!(wipe_bus.inner.writes, std::vec![(ctrl_reg, 0x10)]);

        // 6c. Failed post-disable enable_pmc followed by IRQ load computes next from restore_val (0x10 -> 0x11).
        let mut ce7 = Gp104CeEngine::new(2, 2).unwrap();
        setup_pending_both(&mut ce7, &mut wipe_bus);
        wipe_bus.fail_reenable_after_disable = true;
        assert_eq!(
            ce7.state_load(&mut wipe_bus, 0, false, false, DEFAULT_CG_INPUTS),
            Err(GENERIC)
        );
        assert_eq!(wipe_bus.inner.get(ctrl_reg), 0xdeaf_0000);
        wipe_bus.fail_reenable_after_disable = false;
        ce7.state_load(
            &mut wipe_bus,
            CE_STATE_FLAG_IRQ,
            false,
            false,
            DEFAULT_CG_INPUTS,
        )
        .unwrap();
        assert!(ce7.is_loaded() && !ce7.is_in_reset() && !ce7.has_pending_cleanup());
        assert_eq!(wipe_bus.inner.get(ctrl_reg), 0x11);
        assert_eq!(wipe_bus.inner.writes, std::vec![(ctrl_reg, 0x11)]);

        // 6d. Failed disable on flags=0 keeps pending_ctrl_restore latched for the next flags=0 retry.
        let mut ce8 = Gp104CeEngine::new(2, 2).unwrap();
        setup_pending_both(&mut ce8, &mut wipe_bus);
        wipe_bus.inner.fail_irq_disable = true;
        assert_eq!(
            ce8.state_load(&mut wipe_bus, 0, false, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce8.is_loaded() && ce8.has_pending_cleanup());
        assert!(wipe_bus.inner.writes.is_empty());
        wipe_bus.inner.fail_irq_disable = false;
        ce8.state_load(&mut wipe_bus, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce8.is_loaded() && !ce8.is_in_reset() && !ce8.has_pending_cleanup());
        assert_eq!(wipe_bus.inner.get(ctrl_reg), 0x10);
        assert_eq!(wipe_bus.inner.writes, std::vec![(ctrl_reg, 0x10)]);
    }

    #[test]
    fn gp104_ce_unload_in_reset_keeps_pending_ctrl_and_prepulseread_preserves_intr_ctrl() {
        const NV_PMC_ENABLE: u32 = 0x0000_0200;
        struct PulseOrderBus {
            inner: MockCeBus,
            ce_bit: u32,
            fail_reenable_after_disable: bool,
            wipe_ctrl_on_disable: Option<u32>,
            events: std::vec::Vec<&'static str>,
        }
        impl RegisterIo for PulseOrderBus {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                let res = self.inner.write32(offset, value);
                if res.is_ok() {
                    self.events.push("write");
                }
                res
            }
        }
        impl clock_gating::Services for PulseOrderBus {
            fn feature_state(&mut self, feature: u32, descriptor: u32) -> Result<u32, NvStatus> {
                self.inner.feature_state(feature, descriptor)
            }
            fn record_feature(
                &mut self,
                feature: u32,
                descriptor: u32,
                flag: bool,
            ) -> Result<(), NvStatus> {
                self.inner.record_feature(feature, descriptor, flag)
            }
            fn graphics_select(&mut self) -> Result<(), NvStatus> {
                self.inner.graphics_select()
            }
            fn graphics_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.graphics_write32(offset, value)
            }
            fn nv042890(&mut self) -> Result<bool, NvStatus> {
                self.inner.nv042890()
            }
            fn nv042924(&mut self) -> Result<(), NvStatus> {
                self.inner.nv042924()
            }
            fn nv042925(&mut self) -> Result<(), NvStatus> {
                self.inner.nv042925()
            }
            fn child_slot_118(&mut self, flag: bool) -> Result<(), NvStatus> {
                self.inner.child_slot_118(flag)
            }
            fn child_slot_178(&mut self, offset: u32) -> Result<bool, NvStatus> {
                self.inner.child_slot_178(offset)
            }
            fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
                self.inner.graphics_slot_c78()
            }
            fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
                self.inner.graphics_slot_1038()
            }
        }
        impl Gp104CeServices for PulseOrderBus {
            fn enable_pmc(&mut self, public_id: u32) -> Result<(), NvStatus> {
                if self.fail_reenable_after_disable
                    && self.inner.get(NV_PMC_ENABLE) & self.ce_bit == 0
                {
                    return Err(GENERIC);
                }
                self.events.push("enable_pmc");
                let next = self.inner.get(NV_PMC_ENABLE) | self.ce_bit;
                self.inner.set(NV_PMC_ENABLE, next);
                self.inner.enable_pmc(public_id)
            }
            fn set_mc_irq_enable(
                &mut self,
                mc_engine_id: u32,
                enable: bool,
            ) -> Result<(), NvStatus> {
                self.inner.set_mc_irq_enable(mc_engine_id, enable)?;
                self.events
                    .push(if enable { "irq_enable" } else { "irq_disable" });
                let cur = self.inner.get(NV_PMC_ENABLE);
                let next = if enable {
                    cur | self.ce_bit
                } else {
                    cur & !self.ce_bit
                };
                self.inner.set(NV_PMC_ENABLE, next);
                if !enable {
                    if let Some(reg) = self.wipe_ctrl_on_disable {
                        self.inner.set(reg, 0xdeaf_0000);
                    }
                }
                Ok(())
            }
        }

        let ctrl_reg = lce_intr_ctrl_reg(2).unwrap();
        let make_bus = || PulseOrderBus {
            inner: MockCeBus::new(),
            ce_bit: 1 << 21,
            fail_reenable_after_disable: false,
            wipe_ctrl_on_disable: Some(ctrl_reg),
            events: std::vec::Vec::new(),
        };

        // 1. Failed post-disable enable_pmc -> state_unload(0) must NOT write INTR_CTRL while in_reset
        //    and must leave pending_ctrl_restore latched until the next state_load(0) enables PMC first.
        let mut ce = Gp104CeEngine::new(2, 2).unwrap();
        let mut bus = make_bus();
        bus.inner.set(ctrl_reg, 0x10);
        bus.inner.fail_write_at = Some(0x10_4200);
        bus.inner.fail_write_values = std::vec![(ctrl_reg, 0x10)];
        bus.inner.fail_irq_disable = true;
        assert_eq!(
            ce.state_load(&mut bus, CE_STATE_FLAG_IRQ, true, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        bus.inner.fail_write_values.clear();
        bus.inner.fail_write_at = None;
        bus.inner.fail_irq_disable = false;
        bus.fail_reenable_after_disable = true;
        assert_eq!(
            ce.state_load(&mut bus, 0, false, false, DEFAULT_CG_INPUTS),
            Err(GENERIC)
        );
        assert!(!ce.is_loaded() && ce.is_in_reset() && ce.has_pending_cleanup());
        assert_eq!(bus.inner.get(ctrl_reg), 0xdeaf_0000);

        bus.inner.writes.clear();
        bus.events.clear();
        ce.state_unload(&mut bus, 0).unwrap();
        assert!(!ce.is_loaded() && ce.is_in_reset() && ce.has_pending_cleanup());
        assert!(bus.inner.writes.is_empty() && bus.events.is_empty());

        bus.fail_reenable_after_disable = false;
        ce.state_load(&mut bus, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce.is_loaded() && !ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(bus.events, std::vec!["enable_pmc", "write"]);
        assert_eq!(bus.inner.get(ctrl_reg), 0x10);
        assert_eq!(bus.inner.writes, std::vec![(ctrl_reg, 0x10)]);

        // Helper: leave pending_mc_irq_disable=true with pending_ctrl_restore=None via failed unload(IRQ).
        let setup_pending_disable_only =
            |ce: &mut Gp104CeEngine, b: &mut PulseOrderBus, val: u32| {
                b.fail_reenable_after_disable = false;
                b.inner.fail_irq_disable = false;
                b.inner.set(NV_PMC_ENABLE, 0);
                b.inner.set(ctrl_reg, val);
                ce.state_load(b, CE_STATE_FLAG_IRQ, false, false, DEFAULT_CG_INPUTS)
                    .unwrap();
                b.inner.set(ctrl_reg, val);
                b.inner.fail_irq_disable = true;
                assert_eq!(ce.state_unload(b, CE_STATE_FLAG_IRQ), Err(INVALID_STATE));
                assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());
                b.inner.fail_irq_disable = false;
                b.inner.reads.clear();
                b.inner.read_counts.clear();
                b.inner.writes.clear();
                b.inner.pmc_enables.clear();
                b.inner.mc_irqs.clear();
                b.events.clear();
            };

        // 2a. Pre-pulse read captures INTR_CTRL when pending_ctrl_restore is None and retains it across disable failure.
        let mut ce_dis = Gp104CeEngine::new(2, 2).unwrap();
        let mut bus_dis = make_bus();
        setup_pending_disable_only(&mut ce_dis, &mut bus_dis, 0x10);
        bus_dis.inner.fail_irq_disable = true;
        assert_eq!(
            ce_dis.state_load(&mut bus_dis, 0, false, false, DEFAULT_CG_INPUTS),
            Err(INVALID_STATE)
        );
        assert!(!ce_dis.is_loaded() && ce_dis.has_pending_cleanup());
        assert_eq!(bus_dis.inner.reads, std::vec![ctrl_reg]);
        assert!(bus_dis.inner.writes.is_empty());
        // Mutate live INTR_CTRL to confirm the next retry keeps the earlier captured 0x10 without re-reading.
        bus_dis.inner.set(ctrl_reg, 0x55);
        bus_dis.inner.fail_irq_disable = false;
        ce_dis
            .state_load(&mut bus_dis, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce_dis.is_loaded() && !ce_dis.is_in_reset() && !ce_dis.has_pending_cleanup());
        assert_eq!(bus_dis.inner.reads, std::vec![ctrl_reg]);
        assert_eq!(bus_dis.inner.get(ctrl_reg), 0x10);
        assert_eq!(bus_dis.inner.writes, std::vec![(ctrl_reg, 0x10)]);

        // 2b. Pre-pulse captured INTR_CTRL is retained across post-disable enable_pmc failure and restored later.
        let mut ce_re = Gp104CeEngine::new(2, 2).unwrap();
        let mut bus_re = make_bus();
        setup_pending_disable_only(&mut ce_re, &mut bus_re, 0x14);
        bus_re.fail_reenable_after_disable = true;
        assert_eq!(
            ce_re.state_load(&mut bus_re, 0, false, false, DEFAULT_CG_INPUTS),
            Err(GENERIC)
        );
        assert!(!ce_re.is_loaded() && ce_re.is_in_reset() && ce_re.has_pending_cleanup());
        assert_eq!(bus_re.inner.get(ctrl_reg), 0xdeaf_0000);
        assert!(bus_re.inner.writes.is_empty());
        bus_re.fail_reenable_after_disable = false;
        bus_re.events.clear();
        ce_re
            .state_load(&mut bus_re, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce_re.is_loaded() && !ce_re.is_in_reset() && !ce_re.has_pending_cleanup());
        assert_eq!(bus_re.events, std::vec!["enable_pmc", "write"]);
        assert_eq!(bus_re.inner.get(ctrl_reg), 0x14);
        assert_eq!(bus_re.inner.writes, std::vec![(ctrl_reg, 0x14)]);

        // 2c. Faulted pre-pulse INTR_CTRL read (PRI fault) skips saving but still completes pending disable + re-enable.
        let mut ce_pri = Gp104CeEngine::new(2, 2).unwrap();
        let mut bus_pri = make_bus();
        setup_pending_disable_only(&mut ce_pri, &mut bus_pri, 0x10);
        bus_pri.inner.set(ctrl_reg, 0xbadf_0000);
        ce_pri
            .state_load(&mut bus_pri, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce_pri.is_loaded() && !ce_pri.is_in_reset() && !ce_pri.has_pending_cleanup());
        assert_eq!(bus_pri.inner.reads, std::vec![ctrl_reg]);
        assert_eq!(bus_pri.inner.get(ctrl_reg), 0xdeaf_0000);
        assert_eq!(bus_pri.inner.mc_irqs, std::vec![(0x11, false)]);
        assert_eq!(bus_pri.inner.pmc_enables, std::vec![2, 2]);
        assert!(bus_pri.inner.writes.is_empty());

        // 2d. IO error on pre-pulse INTR_CTRL read skips saving but still completes pending disable + re-enable.
        let mut ce_io = Gp104CeEngine::new(2, 2).unwrap();
        let mut bus_io = make_bus();
        setup_pending_disable_only(&mut ce_io, &mut bus_io, 0x10);
        bus_io.inner.fail_read_at_call = Some((ctrl_reg, 1));
        ce_io
            .state_load(&mut bus_io, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce_io.is_loaded() && !ce_io.is_in_reset() && !ce_io.has_pending_cleanup());
        assert_eq!(bus_io.inner.reads, std::vec![ctrl_reg]);
        assert_eq!(bus_io.inner.get(ctrl_reg), 0xdeaf_0000);
        assert_eq!(bus_io.inner.mc_irqs, std::vec![(0x11, false)]);
        assert_eq!(bus_io.inner.pmc_enables, std::vec![2, 2]);
        assert!(bus_io.inner.writes.is_empty());
    }

    #[test]
    fn gp104_ce_preserves_preexisting_pmc_enable_on_rollback_and_tracks_in_reset() {
        let ctrl_reg = lce_intr_ctrl_reg(2).unwrap();
        let mut bus = MockCeBus::new();
        bus.set(ctrl_reg, 0x0);
        let mut ce = Gp104CeEngine::new(2, 2).unwrap();

        // Initial IRQ load enables NV_PMC_ENABLE; flags=0 unload leaves it enabled (in_reset=false).
        ce.state_load(&mut bus, CE_STATE_FLAG_IRQ, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        assert!(ce.is_loaded() && !ce.is_in_reset());
        ce.state_unload(&mut bus, 0).unwrap();
        assert!(!ce.is_loaded() && !ce.is_in_reset());

        // Subsequent IRQ load failing on INTR_CTRL PRI fault must NOT clear pre-existing NV_PMC_ENABLE.
        let mut pri_fail = MockCeBus::new();
        pri_fail.set(ctrl_reg, 0xbadf_0000);
        assert!(ce
            .state_load(
                &mut pri_fail,
                CE_STATE_FLAG_IRQ,
                false,
                false,
                DEFAULT_CG_INPUTS
            )
            .is_err());
        assert!(!ce.is_loaded() && !ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(pri_fail.mc_irqs, std::vec![(0x11, true)]);

        // Subsequent IRQ load failing on clock gating restores INTR_CTRL without clearing NV_PMC_ENABLE.
        let mut cg_fail = MockCeBus::new();
        cg_fail.set(ctrl_reg, 0x0);
        cg_fail.fail_write_at = Some(0x10_4200);
        assert_eq!(
            ce.state_load(
                &mut cg_fail,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(cg_fail.get(ctrl_reg), 0x0);
        assert_eq!(cg_fail.mc_irqs, std::vec![(0x11, true)]);

        // Explicit flags=0 state_load enables NV_PMC_ENABLE; state_unload(0) leaves it enabled,
        // so a subsequent failed IRQ load preserves that pre-existing enable bit (in_reset=false).
        let mut fresh = Gp104CeEngine::new(2, 2).unwrap();
        let mut fresh_bus = MockCeBus::new();
        fresh_bus.set(ctrl_reg, 0x0);
        fresh
            .state_load(&mut fresh_bus, 0, false, false, DEFAULT_CG_INPUTS)
            .unwrap();
        fresh.state_unload(&mut fresh_bus, 0).unwrap();
        assert!(!fresh.is_in_reset());
        fresh_bus.fail_write_at = Some(0x10_4200);
        assert_eq!(
            fresh.state_load(
                &mut fresh_bus,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(!fresh.is_loaded() && !fresh.is_in_reset() && !fresh.has_pending_cleanup());
        assert_eq!(fresh_bus.mc_irqs, std::vec![(0x11, true)]);
        assert_eq!(fresh_bus.get(ctrl_reg), 0x0);

        // Explicit unload(CE_STATE_FLAG_IRQ) asserts NV_PMC_ENABLE reset and sets in_reset=true.
        let mut unload_bus = MockCeBus::new();
        ce.state_unload(&mut unload_bus, CE_STATE_FLAG_IRQ).unwrap();
        assert!(!ce.is_loaded() && ce.is_in_reset());
        assert_eq!(unload_bus.mc_irqs, std::vec![(0x11, false)]);

        // Pending disable left by a failed rollback must still be retried on a later failed IRQ load.
        let mut sticky_bus = MockCeBus::new();
        sticky_bus.set(ctrl_reg, 0x0);
        sticky_bus.fail_write_at = Some(0x10_4200);
        sticky_bus.fail_irq_disable = true;
        assert_eq!(
            ce.state_load(
                &mut sticky_bus,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());
        sticky_bus.fail_irq_disable = false;
        sticky_bus.mc_irqs.clear();
        sticky_bus.set(ctrl_reg, 0xbadf_0000);
        assert!(ce
            .state_load(
                &mut sticky_bus,
                CE_STATE_FLAG_IRQ,
                false,
                false,
                DEFAULT_CG_INPUTS
            )
            .is_err());
        assert!(!ce.is_loaded() && ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(sticky_bus.mc_irqs, std::vec![(0x11, true), (0x11, false)]);

        // Pending disable left by a failed state_unload(IRQ) is also retried on a later CG failure.
        let mut unload_retry = MockCeBus::new();
        unload_retry.set(ctrl_reg, 0x0);
        ce.state_load(
            &mut unload_retry,
            CE_STATE_FLAG_IRQ,
            false,
            false,
            DEFAULT_CG_INPUTS,
        )
        .unwrap();
        unload_retry.fail_irq_disable = true;
        assert_eq!(
            ce.state_unload(&mut unload_retry, CE_STATE_FLAG_IRQ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && !ce.is_in_reset() && ce.has_pending_cleanup());
        unload_retry.fail_irq_disable = false;
        unload_retry.fail_write_at = Some(0x10_4200);
        unload_retry.mc_irqs.clear();
        assert_eq!(
            ce.state_load(
                &mut unload_retry,
                CE_STATE_FLAG_IRQ,
                true,
                false,
                DEFAULT_CG_INPUTS
            ),
            Err(INVALID_STATE)
        );
        assert!(!ce.is_loaded() && ce.is_in_reset() && !ce.has_pending_cleanup());
        assert_eq!(unload_retry.mc_irqs, std::vec![(0x11, true), (0x11, false)]);
        // First state_load(IRQ) succeeded with INTR_CTRL=0x1, so the second load's rollback restores 0x1.
        assert_eq!(unload_retry.get(ctrl_reg), 0x1);
    }

    #[test]
    fn gp104_ce_interrupt_service_and_wait_idle_paths() {
        let mut bus = MockCeBus::new();
        let mut ce = Gp104CeEngine::new(3, 1).unwrap();
        let status_reg = lce_intr_status_reg(1).unwrap();
        let en_reg = lce_intr_en_reg(1).unwrap();
        let launch_reg = lce_launcherr_reg(1).unwrap();

        let empty_outcome = CeInterruptOutcome {
            initial_pending: 0,
            nonstall_notifier: None,
            blockpipe_acked: false,
            launch_error: None,
            remaining_pending: None,
        };
        assert_eq!(
            ce.service_interrupt(&mut bus, MC_ENGINE_IDX_CE0),
            Err(CeInterruptError {
                status: NvStatus::INVALID_ARGUMENT,
                partial: empty_outcome,
            })
        );
        assert!(bus.writes.is_empty());

        // Fire NONBLOCKPIPE + BLOCKPIPE + LAUNCHERR(0xa); GP104 +0x368 never writes 0x434.
        let all = LCE_INTR_NONBLOCKPIPE | LCE_INTR_BLOCKPIPE | LCE_INTR_LAUNCHERR;
        bus.set(status_reg, all);
        bus.set(en_reg, all);
        bus.set(launch_reg, 0x0000_00ba);
        assert_eq!(
            ce.service_interrupt(&mut bus, mc_engine_idx(3).unwrap())
                .unwrap(),
            CeInterruptOutcome {
                initial_pending: all,
                nonstall_notifier: Some(0x1a),
                blockpipe_acked: true,
                launch_error: Some((0x0a, 0x46)),
                remaining_pending: Some(0),
            }
        );
        assert_eq!(
            bus.writes,
            std::vec![
                (status_reg, LCE_INTR_NONBLOCKPIPE),
                (status_reg, LCE_INTR_BLOCKPIPE),
                (status_reg, LCE_INTR_LAUNCHERR)
            ]
        );

        // Final remaining_pending read failure preserves all already-acknowledged outcomes
        // and reports `remaining_pending: None` because the final reread did not complete.
        let mut tail_fail = MockCeBus::new();
        tail_fail.set(status_reg, all);
        tail_fail.set(en_reg, all);
        tail_fail.set(launch_reg, 0x0000_00ba);
        tail_fail.fail_read_at_call = Some((status_reg, 2));
        assert_eq!(
            ce.service_interrupt(&mut tail_fail, mc_engine_idx(3).unwrap()),
            Err(CeInterruptError {
                status: INVALID_STATE,
                partial: CeInterruptOutcome {
                    initial_pending: all,
                    nonstall_notifier: Some(0x1a),
                    blockpipe_acked: true,
                    launch_error: Some((0x0a, 0x46)),
                    remaining_pending: None,
                },
            })
        );

        // Mid-service BLOCKPIPE ack-write failure preserves NONBLOCKPIPE while leaving
        // blockpipe_acked false, launch_error unset, and remaining_pending None.
        let mut ack_fail = MockCeBus::new();
        ack_fail.set(status_reg, all);
        ack_fail.set(en_reg, all);
        ack_fail.set(launch_reg, 0x0000_00ba);
        ack_fail.fail_write_values = std::vec![(status_reg, LCE_INTR_BLOCKPIPE)];
        assert_eq!(
            ce.service_interrupt(&mut ack_fail, mc_engine_idx(3).unwrap()),
            Err(CeInterruptError {
                status: INVALID_STATE,
                partial: CeInterruptOutcome {
                    initial_pending: all,
                    nonstall_notifier: Some(0x1a),
                    blockpipe_acked: false,
                    launch_error: None,
                    remaining_pending: None,
                },
            })
        );

        // Mid-service LAUNCHERR read failure preserves already-acked nonstall + blockpipe outcomes
        // and reports remaining_pending None.
        let mut mid_fail = MockCeBus::new();
        mid_fail.set(status_reg, all);
        mid_fail.set(en_reg, all);
        mid_fail.set(launch_reg, 0xbadf_0000);
        let mid_err = ce
            .service_interrupt(&mut mid_fail, mc_engine_idx(3).unwrap())
            .unwrap_err();
        assert_eq!(
            mid_err.partial,
            CeInterruptOutcome {
                initial_pending: all,
                nonstall_notifier: Some(0x1a),
                blockpipe_acked: true,
                launch_error: None,
                remaining_pending: None,
            }
        );

        // nonstall_disabled=true leaves NONBLOCKPIPE unacked and unnotified.
        ce.state_load(&mut bus, CE_STATE_FLAG_IRQ, false, true, DEFAULT_CG_INPUTS)
            .unwrap();
        bus.writes.clear();
        bus.set(status_reg, LCE_INTR_NONBLOCKPIPE);
        bus.set(en_reg, LCE_INTR_NONBLOCKPIPE);
        let ns_out = ce
            .service_interrupt(&mut bus, mc_engine_idx(3).unwrap())
            .unwrap();
        assert_eq!(
            (ns_out.nonstall_notifier, ns_out.remaining_pending),
            (None, Some(LCE_INTR_NONBLOCKPIPE))
        );
        assert!(bus.writes.is_empty());

        // PRI fault on INTR_STATUS / LAUNCHERR fails closed.
        bus.set(status_reg, 0xbadf_0000);
        assert!(ce
            .service_interrupt(&mut bus, mc_engine_idx(3).unwrap())
            .is_err());

        // clear_launch_error rejects missing bit 2 without BAR0 writes.
        assert_eq!(clear_launch_error(&mut bus, 1, 0x3), Err(INVALID_STATE));
        assert!(bus.writes.is_empty());

        // wait_for_idle on LCE 1: BUSY -> IDLE, timeout (0x65), max_polls=0, and PRI fault with bit 0 clear.
        bus.poll_reg = lce_status_reg(1);
        bus.status_polls = std::vec![LCE_STATUS_BUSY, LCE_STATUS_BUSY, 0];
        let mut delays = 0u32;
        wait_for_idle(&mut bus, 1, 4, || {
            delays += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(delays, 2);

        let mut stuck = MockCeBus::new();
        stuck.poll_reg = lce_status_reg(1);
        stuck.status_polls = std::vec![LCE_STATUS_BUSY; 3];
        assert_eq!(wait_for_idle(&mut stuck, 1, 3, || Ok(())), Err(TIMEOUT));
        assert_eq!(
            wait_for_idle(&mut stuck, 1, 0, || Ok(())),
            Err(NvStatus::INVALID_ARGUMENT)
        );

        let mut pri_idle = MockCeBus::new();
        pri_idle.set(lce_status_reg(1).unwrap(), 0xbadf_0000);
        assert!(wait_for_idle(&mut pri_idle, 1, 2, || Ok(())).is_err());
    }
}
