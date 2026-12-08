//! Post-Devinit GP104 memory placement inputs for opt-in guest diagnostics.
use crate::{
    devinit_bringup::P4FramebufferFacts, gp107_firmware::read_pri_status, gpu::LockedGpuRegisters,
};
use nv_rs_core::gpu::{acr_wpr_region::INDEXED_REGISTER as WPR_INFO, gp10x_vpr_scrub::VPR_INFO};

/// Query indexed status with the same selectors as the GP104 WPR and VPR
/// readers. Only selector bits may be written. Restore the original selector
/// even when selection or data access fails and verify it under the same lock.
fn indexed_status(
    guard: &mut LockedGpuRegisters,
    reg: u32,
    mask: u32,
    selectors: &[u32],
    note: u32,
) -> Result<(), i32> {
    let original = read_pri_status(guard, reg)? & mask;
    let pci = guard.pci_token();
    unsafe { super::nv_rs_bringup_note(pci, note, original) };
    let result = (|| {
        for &selector in selectors {
            guard.write(reg, selector)?;
            let raw = read_pri_status(guard, reg)?;
            if raw & mask != selector {
                return Err(-5);
            }
            unsafe { super::nv_rs_bringup_note(pci, note + 1 + selector, raw) };
        }
        Ok(())
    })();
    guard.write(reg, original)?;
    let restored = read_pri_status(guard, reg)? & mask;
    if restored != original {
        return Err(-5);
    }
    unsafe { super::nv_rs_bringup_note(pci, note + 0xf, restored) };
    result
}

/// Emit raw indexed words and raw registers before signed ACR or VPR scrub.
/// No hardware allocation, firmware operation, or non-selector write occurs.
#[inline(never)]
pub(super) fn capture(
    guard: &mut LockedGpuRegisters,
    facts: &P4FramebufferFacts,
    registry: impl Fn(&[u8]) -> Option<u32>,
    limit_mb: u32,
) -> Result<(), i32> {
    const READS: [u32; 10] = [
        0x100ce0, 0x12006c, 0x17e3f4, 0x2a78, 0x120070, 0x120078, 0x22430, 0x22438, 0x22434,
        0x2167c,
    ];
    let pci = guard.pci_token();
    for (index, register) in READS.into_iter().enumerate() {
        let value = read_pri_status(guard, register)?;
        unsafe { super::nv_rs_bringup_note(pci, 0x4c47_0300 + index as u32, value) };
    }
    unsafe {
        super::nv_rs_bringup_note(pci, 0x4c47_030a, facts.ram_type);
        super::nv_rs_bringup_note(pci, 0x4c47_030b, facts.geometry.fbio_count);
    }
    if facts.ram_type == 7 {
        for (index, register) in [0x9a0200, 0x9a0204].into_iter().enumerate() {
            let value = read_pri_status(guard, register)?;
            unsafe { super::nv_rs_bringup_note(pci, 0x4c47_030c + index as u32, value) };
        }
    }
    let jtag = read_pri_status(guard, nv_rs_core::gpu::gr_level::JTAG_REGISTER)?;
    unsafe { super::nv_rs_bringup_note(pci, 0x4c47_030e, jtag) };
    const KEYS: &[&[u8]] = &[
        b"RMInstLoc",
        b"RMInstLoc2",
        b"RMInstLoc3",
        b"RMInstLoc4",
        b"GlobalSurfaceOverrides",
        b"RMEnablePMA",
        b"RMBar2ApertureSizeMB",
        b"RMBug1848110War",
        b"OverrideFbSize",
        b"OverrideFbStartKB",
        b"RMSetMmuDummyPageSize",
        b"RMFermiCBSize",
        b"RMFermiAlphaCBSize",
        b"RMGfxpCBSize",
        b"RMSetupBetaAsTpcPerPpcMax",
    ];
    let mut present = 0;
    for (index, key) in KEYS.iter().enumerate() {
        if let Some(value) = registry(key) {
            present |= 1 << index;
            unsafe { super::nv_rs_bringup_note(pci, 0x4c47_0340 + index as u32, value) };
        }
    }
    unsafe {
        super::nv_rs_bringup_note(pci, 0x4c47_034f, present);
        super::nv_rs_bringup_note(pci, 0x4c47_0350, limit_mb);
    }

    // VPR selector bits are [1:0]. Status bit 4 of selector 2 is the
    // scrub requirement. WPR selectors [3:0] expose bounds and permissions.
    indexed_status(guard, VPR_INFO, 3, &[2], 0x4c47_0310)?;
    indexed_status(guard, WPR_INFO, 15, &[0, 1, 2, 3, 4, 5], 0x4c47_0320)
}
