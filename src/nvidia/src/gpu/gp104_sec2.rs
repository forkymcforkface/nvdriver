// SPDX-License-Identifier: LicenseRef-MITNC-1.1
//! GP104 SEC2 EMEM command/message queue transport for signed FECS/GPCCS bootstrap.
//! Stock `580.178.04` `nv-kernel.o_binary` offsets:
//! - `_nv055749rm`/`_nv055594rm`: queue head/tail (`0x87a00`/`0x87a04`/`0x87a30`/`0x87a34`)
//! - `_nv055648rm`: `EMEM_CTRL`/`EMEM_DATA` (`0x87ac0`/`0x87ac4`; `_nv034127rm` masks offset `& 0xfffc`, bit 24 write / bit 25 read auto-inc)
//! - `_nv055741rm`: `HWCFG1` (`0x8712c`), EMEM base `1 << (((val >> 21) & 0x1f) + 8)` (`0x100_0000` on `0xca0e1136`)
//! - `_nv055738rm`: `EMEM_CFG` (`0x87abc`), EMEM byte size `(val & 0x1ff) << 8` (`0x2000` on `0x20`)

use super::{
    bar0_poll::read32_checked, gp106_sec2_boot, gr_golden::is_pri_error, registers::RegisterIo,
};
use crate::le;
use nv_rs_abi::NvStatus;

const MAX_EMEM_BYTES: u32 = 0x1_0000;
const EMEM_CTRL_OFFSET_MASK: u32 = 0xfffc;
const EMEM_CTRL_AINCW: u32 = 1 << 24;
const EMEM_CTRL_AINCR: u32 = 1 << 25;
const MIN_RING_BYTES: u32 = 36;
pub const SEC2_BASE: u32 = gp106_sec2_boot::BASE;
const HWCFG1: u32 = SEC2_BASE + 0x12c;
const CMD_HEAD: u32 = SEC2_BASE + 0xa00;
const CMD_TAIL: u32 = SEC2_BASE + 0xa04;
const MSG_HEAD: u32 = SEC2_BASE + 0xa30;
const MSG_TAIL: u32 = SEC2_BASE + 0xa34;
const EMEM_CFG: u32 = SEC2_BASE + 0xabc;
const EMEM_CTRL: u32 = SEC2_BASE + 0xac0;
const EMEM_DATA: u32 = SEC2_BASE + 0xac4;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GraphicsFalcon {
    Fecs = 2,
    Gpccs = 3,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootstrapReplyError {
    UnexpectedReply,
    Firmware(u32),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io(NvStatus),
    Malformed,
    Timeout,
    Rejected(BootstrapReplyError),
}
impl From<NvStatus> for Error {
    fn from(s: NvStatus) -> Self {
        Self::Io(s)
    }
}
/// Build an `RM_SEC2_UNIT_ACR` `BOOTSTRAP_FALCON` command (16 bytes).
pub fn bootstrap_command(falcon: GraphicsFalcon, seq: u8) -> [u8; 16] {
    let mut cmd = [8, 16, 3, seq, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    le::idx::put_u32(&mut cmd, 12, falcon as u32);
    cmd
}
/// Validate a 16-byte `RM_SEC2_UNIT_ACR` bootstrap reply for `falcon` and `seq`.
pub fn check_bootstrap_reply(
    r: &[u8],
    f: GraphicsFalcon,
    s: u8,
) -> Result<(), BootstrapReplyError> {
    let bad = r.len() != 16 || r[0] != 8 || r[1] != 16 || r[3] != s || r[4] != 0;
    if bad || le::idx::u32(r, 12) != f as u32 {
        return Err(BootstrapReplyError::UnexpectedReply);
    }
    match le::idx::u32(r, 8) {
        0 => Ok(()),
        status => Err(BootstrapReplyError::Firmware(status)),
    }
}
#[derive(Clone, Copy)]
struct Ring(u32, u32);
impl Ring {
    fn from_desc(entry: &[u8], emem: Ring) -> Result<Self, Error> {
        let (start, size) = (le::idx::u32(entry, 0), u32::from(le::idx::u16(entry, 4)));
        let end = start.checked_add(size).ok_or(Error::Malformed)?;
        if entry[6] != 0
            || start < emem.0
            || end > emem.1
            || size < MIN_RING_BYTES
            || (start | size) & 3 != 0
        {
            return Err(Error::Malformed);
        }
        Ok(Self(start, end))
    }
    fn contains(self, pos: u32) -> bool {
        pos >= self.0 && pos < self.1 && pos & 3 == 0
    }
    fn emem_ctrl_offset(self, addr: u32, len: usize) -> Result<u32, Error> {
        let len_u32 = u32::try_from(len).map_err(|_| Error::Malformed)?;
        let end = addr.checked_add(len_u32).ok_or(Error::Malformed)?;
        if addr < self.0 || end > self.1 || (addr | len_u32) & 3 != 0 {
            return Err(Error::Malformed);
        }
        let off = addr - self.0;
        if off.checked_add(len_u32).is_none_or(|e| e > MAX_EMEM_BYTES) {
            return Err(Error::Malformed);
        }
        Ok(off & EMEM_CTRL_OFFSET_MASK)
    }
}
struct Bus<'a, R, W> {
    io: &'a mut R,
    polls: usize,
    wait: W,
}
impl<R: RegisterIo, W: FnMut()> Bus<'_, R, W> {
    /// Query SEC2 EMEM base (`_nv055741rm`, `0x8712c`) and byte size (`_nv055738rm`, `0x87abc`).
    fn emem_bounds(&mut self) -> Result<Ring, Error> {
        let hwcfg1 = read32_checked(self.io, HWCFG1)?;
        let exp = ((hwcfg1 >> 21) & 0x1f) + 8;
        let base = 1u32.checked_shl(exp).ok_or(Error::Malformed)?;
        let cfg = read32_checked(self.io, EMEM_CFG)?;
        let size = (cfg & 0x1ff) << 8;
        if !(MIN_RING_BYTES..=MAX_EMEM_BYTES).contains(&size) {
            return Err(Error::Malformed);
        }
        let end = base.checked_add(size).ok_or(Error::Malformed)?;
        Ok(Ring(base, end))
    }
    fn read_emem(&mut self, emem: Ring, addr: u32, buf: &mut [u8]) -> Result<(), Error> {
        let off = emem.emem_ctrl_offset(addr, buf.len())?;
        self.io.write32(EMEM_CTRL, EMEM_CTRL_AINCR | off)?;
        // EMEM_DATA is a payload window where 0xffff_ffff / 0xbad0_xxxx can be legal
        // firmware status or uninitialized init fill; callers validate constrained fields.
        for w in buf.as_chunks_mut::<4>().0 {
            le::idx::put_u32(w, 0, self.io.read32(EMEM_DATA)?);
        }
        Ok(())
    }
    fn write_emem(&mut self, emem: Ring, addr: u32, buf: &[u8]) -> Result<(), Error> {
        let off = emem.emem_ctrl_offset(addr, buf.len())?;
        self.io.write32(EMEM_CTRL, EMEM_CTRL_AINCW | off)?;
        for w in buf.as_chunks::<4>().0 {
            self.io.write32(EMEM_DATA, le::idx::u32(w, 0))?;
        }
        Ok(())
    }
    fn cursors(&mut self, head_reg: u32, tail_reg: u32, ring: Ring) -> Result<(u32, u32), Error> {
        let (h, t) = (self.io.read32(head_reg)?, self.io.read32(tail_reg)?);
        if !ring.contains(h) || !ring.contains(t) {
            return Err(Error::Malformed);
        }
        Ok((h, t))
    }

    fn init_queues(&mut self) -> Result<(Ring, Ring, Ring), Error> {
        for _ in 0..self.polls {
            let h = self.io.read32(MSG_HEAD)?;
            if is_pri_error(h) {
                return Err(Error::Malformed);
            }
            let t = self.io.read32(MSG_TAIL)?;
            if is_pri_error(t) {
                return Err(Error::Malformed);
            }
            if h == t {
                (self.wait)();
                continue;
            }
            let emem = self.emem_bounds()?;
            if t < emem.0 || t & 3 != 0 || t.checked_add(32) != Some(h) || h > emem.1 {
                return Err(Error::Malformed);
            }
            let mut init = [0u8; 32];
            self.read_emem(emem, t, &mut init)?;
            if init[0] != 1 || init[1] != 32 || init[4] != 0 || init[5] != 2 {
                return Err(Error::Malformed);
            }
            let a = Ring::from_desc(&init[8..16], emem)?;
            let b = Ring::from_desc(&init[16..24], emem)?;
            let (cmd, msg) = match (init[15], init[23]) {
                (0, 1) => (a, b),
                (1, 0) => (b, a),
                _ => return Err(Error::Malformed),
            };
            if (cmd.0 < msg.1 && msg.0 < cmd.1) || !msg.contains(t) || !msg.contains(h) {
                return Err(Error::Malformed);
            }
            self.io.write32(MSG_TAIL, h)?;
            return Ok((emem, cmd, msg));
        }
        Err(Error::Timeout)
    }
    fn send(&mut self, emem: Ring, ring: Ring, cmd: &[u8; 16]) -> Result<(), Error> {
        for _ in 0..self.polls {
            let (h, t) = self.cursors(CMD_HEAD, CMD_TAIL, ring)?;
            let addr = if (h < t && t - h > 16) || (h >= t && ring.1 - h >= 20) {
                h
            } else if h >= t && t - ring.0 > 16 {
                self.write_emem(emem, h, &[0, 4, 0, 0])?;
                ring.0
            } else {
                (self.wait)();
                continue;
            };
            self.write_emem(emem, addr, cmd)?;
            self.io.write32(CMD_HEAD, addr + 16)?;
            return Ok(());
        }
        Err(Error::Timeout)
    }
    fn recv(
        &mut self,
        emem: Ring,
        ring: Ring,
        falcon: GraphicsFalcon,
        seq: u8,
    ) -> Result<(), Error> {
        for _ in 0..self.polls {
            let (h, t) = self.cursors(MSG_HEAD, MSG_TAIL, ring)?;
            let pos = if h < t { ring.0 } else { t };
            if h == pos {
                (self.wait)();
                continue;
            }
            if h - pos < 16 {
                return Err(Error::Malformed);
            }
            let mut reply = [0u8; 16];
            self.read_emem(emem, pos, &mut reply)?;
            check_bootstrap_reply(&reply, falcon, seq).map_err(Error::Rejected)?;
            self.io.write32(MSG_TAIL, pos + 16)?;
            return Ok(());
        }
        Err(Error::Timeout)
    }
}

/// Requires exclusive access to SEC2 after ACR has installed the GP104 WPR.
/// After an error the caller must stop SEC2 before using the queues again.
pub fn bootstrap_graphics(
    io: &mut impl RegisterIo,
    polls: usize,
    wait: impl FnMut(),
) -> Result<(), Error> {
    let mut bus = Bus { io, polls, wait };
    let (emem, cmd, msg) = bus.init_queues()?;
    for (seq, f) in [(0, GraphicsFalcon::Fecs), (1, GraphicsFalcon::Gpccs)] {
        bus.send(emem, cmd, &bootstrap_command(f, seq))?;
        bus.recv(emem, msg, f, seq)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{BootstrapReplyError::*, Error::*, GraphicsFalcon::*, *};
    use crate::rmapi::status::INVALID_STATE;
    const TEST_EMEM_BASE: u32 = 0x100_0000;
    const TEST_HWCFG1: u32 = 0xca0e_1136;
    const TEST_EMEM_CFG: u32 = 0x20;
    fn pkt(flags: u8, seq: u8, status: u32, id: u8) -> [u8; 16] {
        let mut p = [8, 16, flags, seq, 0, 0, 0, 0, 0, 0, 0, 0, id, 0, 0, 0];
        le::idx::put_u32(&mut p, 8, status);
        p
    }
    struct Sec2 {
        mem: [u8; 256],
        pos: usize,
        r: [u32; 4],
        emem_base: u32,
        hwcfg1: u32,
        emem_cfg: u32,
        hwcfg1_reads: usize,
        emem_cfg_reads: usize,
        emem_data_reads: usize,
        emem_data_fault: Option<(usize, u32)>,
        status: u32,
        started: u8,
        wrap_reply: bool,
        short_wrap_reply: bool,
    }
    impl Sec2 {
        fn run(polls: usize, setup: impl FnOnce(&mut Self)) -> (Result<(), Error>, Self, usize) {
            let mut c = Self {
                mem: [0; 256],
                pos: 0,
                r: [
                    TEST_EMEM_BASE,
                    TEST_EMEM_BASE,
                    TEST_EMEM_BASE + 0xa0,
                    TEST_EMEM_BASE + 0x80,
                ],
                emem_base: TEST_EMEM_BASE,
                hwcfg1: TEST_HWCFG1,
                emem_cfg: TEST_EMEM_CFG,
                hwcfg1_reads: 0,
                emem_cfg_reads: 0,
                emem_data_reads: 0,
                emem_data_fault: None,
                status: 0,
                started: 0,
                wrap_reply: false,
                short_wrap_reply: false,
            };
            c.mem[0x80..0x98].copy_from_slice(&[
                1, 32, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0x80, 0, 0, 0, 0x80, 0, 0, 1, 0x80, 0, 0, 1,
            ]);
            let mut waits = 0;
            setup(&mut c);
            (bootstrap_graphics(&mut c, polls, || waits += 1), c, waits)
        }
        fn set_desc_range(&mut self, desc_off: usize, start: u32, size: u16) {
            le::idx::put_u32(&mut self.mem, desc_off, start);
            le::idx::put_u16(&mut self.mem, desc_off + 4, size);
        }
    }
    impl RegisterIo for Sec2 {
        fn read32(&mut self, off: u32) -> Result<u32, NvStatus> {
            Ok(match off {
                HWCFG1 => {
                    self.hwcfg1_reads += 1;
                    self.hwcfg1
                }
                EMEM_CFG => {
                    self.emem_cfg_reads += 1;
                    self.emem_cfg
                }
                CMD_HEAD => self.r[0],
                CMD_TAIL => self.r[1],
                MSG_HEAD => self.r[2],
                MSG_TAIL => self.r[3],
                EMEM_DATA => {
                    let idx = self.emem_data_reads;
                    self.emem_data_reads += 1;
                    if let Some((fault_idx, word)) = self.emem_data_fault {
                        if idx == fault_idx {
                            return Ok(word);
                        }
                    }
                    self.pos += 4;
                    le::idx::u32(&self.mem, self.pos - 4)
                }
                _ => return Err(NvStatus::INVALID_ARGUMENT),
            })
        }
        fn write32(&mut self, off: u32, val: u32) -> Result<(), NvStatus> {
            match off {
                MSG_TAIL => self.r[3] = val,
                EMEM_CTRL => self.pos = (val & 0xffff) as usize,
                EMEM_DATA => {
                    le::idx::put_u32(&mut self.mem, self.pos, val);
                    self.pos += 4;
                }
                CMD_HEAD => {
                    let start = (val - 16)
                        .checked_sub(self.emem_base)
                        .expect("CMD_HEAD below emem_base")
                        as usize;
                    let id = 2 + self.started;
                    assert_eq!(&self.mem[start..start + 16], &pkt(3, self.started, 0, id));
                    let (m, msg_h, msg_t) = if self.wrap_reply {
                        let m = 0x80usize;
                        let head_delta = if self.short_wrap_reply { 12 } else { 16 };
                        (
                            m,
                            self.emem_base + m as u32 + head_delta,
                            self.emem_base + 0xe0,
                        )
                    } else {
                        let m = self.r[2]
                            .checked_sub(self.emem_base)
                            .expect("MSG_HEAD below emem_base")
                            as usize;
                        (m, self.r[2] + 16, self.r[3])
                    };
                    le::idx::copy(
                        &mut self.mem[m..m + 16],
                        &pkt(0, self.started, self.status, id),
                    );
                    self.started += 1;
                    self.r = [val, val, msg_h, msg_t];
                }
                _ => return Err(NvStatus::INVALID_ARGUMENT),
            }
            Ok(())
        }
    }
    #[test]
    fn command_and_reply_validate_fields() {
        for (f, id) in [(Fecs, 2), (Gpccs, 3)] {
            assert_eq!(bootstrap_command(f, 11), pkt(3, 11, 0, id));
            let mut r = pkt(0, 11, 0, id);
            assert_eq!(check_bootstrap_reply(&r, f, 11), Ok(()));
            assert_eq!(check_bootstrap_reply(&r, f, 12), Err(UnexpectedReply));
            r[8] = 5;
            assert_eq!(check_bootstrap_reply(&r, f, 11), Err(Firmware(5)));
            r[12] ^= 1;
            assert_eq!(check_bootstrap_reply(&r, f, 11), Err(UnexpectedReply));
        }
    }
    #[test]
    fn sec2_bootstrap_wrap_and_error_paths() {
        const B: u32 = TEST_EMEM_BASE;
        let (r, c, _) = Sec2::run(10, |_| {});
        assert_eq!(
            (r, c.started, c.r[3], c.hwcfg1_reads, c.emem_cfg_reads),
            (Ok(()), 2, c.r[2], 1, 1)
        );
        let (r, c, _) = Sec2::run(10, |c| c.mem[0x85] = 3);
        assert_eq!((r, c.started, c.r[3]), (Err(Malformed), 0, B + 0x80));
        let (r, c, _) = Sec2::run(2, |c| c.r[2] = c.r[3]);
        assert_eq!((r, c.hwcfg1_reads, c.emem_cfg_reads), (Err(Timeout), 0, 0));
        for bad in [u32::MAX, 0xbad0_0000] {
            let (r, c, w) = Sec2::run(2, |c| (c.r[2], c.r[3]) = (bad, bad));
            assert_eq!(
                (r, w, c.hwcfg1_reads, c.emem_cfg_reads),
                (Err(Malformed), 0, 0, 0)
            );
        }
        for (sz, want) in [(32, Err(Malformed)), (36, Ok(()))] {
            assert_eq!(Sec2::run(10, |c| c.mem[0x8c] = sz).0, want);
        }
        let (r, c, _) = Sec2::run(10, |c| (c.mem[0x8c], c.r[0], c.r[1]) = (52, B + 36, B + 36));
        assert_eq!((r, c.started, le::idx::u32(&c.mem, 36)), (Ok(()), 2, 0x400));
        let (r, c, _) = Sec2::run(10, |c| c.status = 7);
        assert_eq!((r, c.r[3]), (Err(Rejected(Firmware(7))), B + 0xa0));
    }
    #[test]
    fn sec2_emem_bounds_from_hwcfg1_and_cfg() {
        const B: u32 = TEST_EMEM_BASE;
        // PRI faults and bus loss on HWCFG1 (0x8712c) and EMEM_CFG (0x87abc) fail closed.
        for bad in [u32::MAX, 0xbad0_0000, 0xbadf_1234] {
            let (r, c, _) = Sec2::run(10, |c| c.hwcfg1 = bad);
            assert_eq!(
                (r, c.emem_cfg_reads, c.r[3]),
                (Err(Io(INVALID_STATE)), 0, B + 0x80)
            );
            let (r, c, _) = Sec2::run(10, |c| c.emem_cfg = bad);
            assert_eq!(
                (r, c.hwcfg1_reads, c.emem_cfg_reads, c.r[3]),
                (Err(Io(INVALID_STATE)), 1, 1, B + 0x80)
            );
        }
        // HWCFG1 shift exponent >= 32 (bits[25:21] = 24..=31) must not wrap.
        for field in [24u32, 31] {
            let (r, c, _) = Sec2::run(10, |c| c.hwcfg1 = field << 21);
            assert_eq!((r, c.emem_cfg_reads, c.r[3]), (Err(Malformed), 0, B + 0x80));
        }
        // Zero, masked-zero, and oversize EMEM_CFG (> 64 KiB EMEM_CTRL window) fail closed.
        for bad_cfg in [0u32, 0x200, 0x101, 0x1ff] {
            let (r, c, _) = Sec2::run(10, |c| c.emem_cfg = bad_cfg);
            assert_eq!((r, c.started, c.r[3]), (Err(Malformed), 0, B + 0x80));
        }
        // Upper bits above bit 8 are masked off matching stock _nv055738rm.
        assert_eq!(Sec2::run(10, |c| c.emem_cfg = 0x220).0, Ok(()));
        // Ring exceeding dynamic emem_end is rejected even when below 0x101_0000.
        let (r, c, _) = Sec2::run(10, |c| {
            c.emem_cfg = 0x01; // 256 B -> emem_end = B + 0x100
            c.set_desc_range(0x88, B, 0x80);
            c.set_desc_range(0x90, B + 0x80, 0x84);
        });
        assert_eq!((r, c.started, c.r[3]), (Err(Malformed), 0, B + 0x80));
        // Exact dynamic emem_end (256 B) and max 16-bit window (64 KiB) succeed.
        assert_eq!(Sec2::run(10, |c| c.emem_cfg = 0x01).0, Ok(()));
        assert_eq!(Sec2::run(10, |c| c.emem_cfg = 0x100).0, Ok(()));
        // Default 8 KiB EMEM (0x20) rejects ring ending at B + 0x2080 and init ending past B + 0x2000.
        let (r, _, _) = Sec2::run(10, |c| c.set_desc_range(0x88, B + 0x2000, 0x80));
        assert_eq!(r, Err(Malformed));
        let (r, _, _) = Sec2::run(10, |c| (c.r[2], c.r[3]) = (B + 0x2020, B + 0x2000));
        assert_eq!(r, Err(Malformed));
        // Highest valid HWCFG1 exponent (field = 23 -> exp = 31 -> 0x8000_0000) succeeds.
        const MAX_BASE: u32 = 0x8000_0000;
        let (r, c, _) = Sec2::run(10, |c| {
            c.emem_base = MAX_BASE;
            c.hwcfg1 = 23 << 21;
            c.r = [MAX_BASE, MAX_BASE, MAX_BASE + 0xa0, MAX_BASE + 0x80];
            c.set_desc_range(0x88, MAX_BASE, 0x80);
            c.set_desc_range(0x90, MAX_BASE + 0x80, 0x80);
        });
        assert_eq!((r, c.started, c.r[3]), (Ok(()), 2, c.r[2]));
        // Non-default HWCFG1 base (exp = 25 -> 0x200_0000) governs queue bounds.
        const ALT: u32 = 0x200_0000;
        let (r, c, _) = Sec2::run(10, |c| {
            c.emem_base = ALT;
            c.hwcfg1 = 17 << 21;
            c.r = [ALT, ALT, ALT + 0xa0, ALT + 0x80];
            c.set_desc_range(0x88, ALT, 0x80);
            c.set_desc_range(0x90, ALT + 0x80, 0x80);
        });
        assert_eq!((r, c.started, c.r[3]), (Ok(()), 2, c.r[2]));
        let (r, _, _) = Sec2::run(10, |c| c.hwcfg1 = 17 << 21);
        assert_eq!(r, Err(Malformed));
        // Direct emem_ctrl_offset guards bounds, alignment, overflow, and 16-bit window end.
        let emem = Ring(B, B + MAX_EMEM_BYTES);
        assert_eq!(emem.emem_ctrl_offset(B + 0xfff0, 16), Ok(0xfff0));
        assert_eq!(emem.emem_ctrl_offset(B - 4, 4), Err(Malformed));
        assert_eq!(emem.emem_ctrl_offset(B + 2, 4), Err(Malformed));
        assert_eq!(emem.emem_ctrl_offset(B, 2), Err(Malformed));
        assert_eq!(emem.emem_ctrl_offset(B + 0xfff4, 16), Err(Malformed));
        assert_eq!(emem.emem_ctrl_offset(u32::MAX - 3, 8), Err(Malformed));
        assert_eq!(
            Ring(B, B + MAX_EMEM_BYTES + 4).emem_ctrl_offset(B + 0xfffc, 8),
            Err(Malformed)
        );
    }
    #[test]
    fn sec2_emem_data_payload_and_wrap_bounds() {
        const B: u32 = TEST_EMEM_BASE;
        // EMEM_DATA words 0xffff_ffff / 0xbad0_0000 in unvalidated init fill (word 7)
        // and firmware reply status (reply[8..12]) must pass through untouched, while
        // a corrupted descriptor start word (init word 2) is rejected as Malformed.
        for val in [u32::MAX, 0xbad0_0000] {
            let (r, c, _) = Sec2::run(10, |c| c.emem_data_fault = Some((7, val)));
            assert_eq!((r, c.started, c.r[3]), (Ok(()), 2, c.r[2]));
            let (r, c, _) = Sec2::run(10, |c| c.emem_data_fault = Some((2, val)));
            assert_eq!((r, c.started, c.r[3]), (Err(Malformed), 0, B + 0x80));
            let (r, c, _) = Sec2::run(10, |c| c.status = val);
            assert_eq!(
                (r, c.started, c.r[3]),
                (Err(Rejected(Firmware(val))), 1, B + 0xa0)
            );
        }
        // recv wrap-around (h < t) consumes reply from msg.0 and advances MSG_TAIL to msg.0 + 16.
        let (r, c, _) = Sec2::run(10, |c| c.wrap_reply = true);
        assert_eq!((r, c.started, c.r[3]), (Ok(()), 2, B + 0x90));
        // Short wrapped reply (h - msg.0 < 16) is rejected as Malformed.
        let (r, c, _) = Sec2::run(10, |c| {
            c.wrap_reply = true;
            c.short_wrap_reply = true;
        });
        assert_eq!((r, c.started, c.r[3]), (Err(Malformed), 1, B + 0xe0));
        // send wrap-around stalls cleanly when ring.1 - h < 20 and t - ring.0 == 16.
        let (r, c, w) = Sec2::run(3, |c| (c.mem[0x8c], c.r[0], c.r[1]) = (52, B + 48, B + 16));
        assert_eq!((r, c.started, w), (Err(Timeout), 0, 3));
        // send wraps cleanly at exact boundary ring.1 - h == 4 and t - ring.0 == 20.
        let (r, c, _) = Sec2::run(10, |c| (c.mem[0x8c], c.r[0], c.r[1]) = (52, B + 48, B + 20));
        assert_eq!((r, c.started, le::idx::u32(&c.mem, 48)), (Ok(()), 2, 0x400));
    }
}
