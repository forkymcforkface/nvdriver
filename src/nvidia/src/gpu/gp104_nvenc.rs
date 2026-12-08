//! GP104 non-light-secure NVENC Falcon framebuffer DMA bootstrap.
use super::nvdec_hs_run as falcon;
use super::registers::RegisterIo;
use crate::rmapi::status::{INVALID_ARGUMENT, INVALID_STATE, OUT_OF_RANGE};
use nv_rs_abi::NvStatus;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineRegisters {
    pub falcon: u32,
    pub dma_aperture: u32,
}

impl EngineRegisters {
    /// OBJMSENC interface +0x60 dispatches to _nv046358rm.
    pub const fn for_instance(instance: u32) -> Option<Self> {
        match instance {
            0 => Some(Self {
                falcon: 0x1c8000,
                dma_aperture: 0x1c8800,
            }),
            1 => Some(Self {
                falcon: 0x1cc000,
                dma_aperture: 0x1cc800,
            }),
            _ => None,
        }
    }
}

pub struct ImageSegments {
    code_offset: u32,
    code_bytes: u32,
    data_offset: u32,
}

impl ImageSegments {
    /// _nv028533rm supplies the 0, 1, 2 indices used in _nv028400rm.
    pub fn parse(bytes: &[u8], image_bytes: u32) -> Option<Self> {
        let word = |offset| {
            bytes
                .get(offset..offset + 4)
                .and_then(|value| value.try_into().ok())
                .map(u32::from_le_bytes)
        };
        let code_offset = word(0)?;
        let code_bytes = word(4)?.checked_add(255)? & !255;
        let data_offset = word(8)?;
        let data_bytes = word(12)?;
        if code_offset & 255 != 0
            || data_offset & 255 != 0
            || code_offset.checked_add(code_bytes)? > image_bytes
            || data_offset.checked_add(data_bytes)? > image_bytes
        {
            return None;
        }
        Some(Self {
            code_offset,
            code_bytes,
            data_offset,
        })
    }
}

impl EngineRegisters {
    /// _nv028400rm using the non-virtual framebuffer aperture. The caller owns
    /// the copied image and has already applied reset and interrupt setup.
    pub fn boot_framebuffer<S: RegisterIo>(
        self,
        io: &mut S,
        image_address: u64,
        segments: &ImageSegments,
        version: u8,
    ) -> Result<(), NvStatus> {
        if image_address == 0 || image_address & 0xfff != 0 || image_address >> 40 != 0 {
            return Err(INVALID_ARGUMENT);
        }
        let base = self.falcon;
        // _nv028747rm, DMA index 6, framebuffer memory type 2.
        let config = io.read32(self.dma_aperture + 24)?;
        io.write32(self.dma_aperture + 24, config & !3 | 4)?;
        io.write32(base + 0x10c, 1)?;
        io.write32(base + 0x110, (image_address >> 8) as u32)?;
        // _nv028623rm -> _nv028416rm / _nv028484rm -> _nv028662rm,
        // consulted at first boot. A capability with >40-bit DMA support
        // requires the original upper-address register write.
        let version = if version == 0 {
            let _ = io.read32(base + falcon::HWCFG1)?;
            let word = io.read32(base + falcon::HWCFG1)? as u8;
            word << 4 | word >> 6
        } else {
            version
        };
        if version > 0x5f {
            io.write32(base + 0x128, 0)?;
        }
        io.write32(base + 0x114, 0)?;
        io.write32(base + 0x11c, segments.data_offset)?;
        io.write32(base + 0x118, 0x6600)?;
        let imem_bytes = (io.read32(base + 0x108)? & 0x1ff) << 8;
        if segments.code_bytes > imem_bytes {
            return Err(OUT_OF_RANGE);
        }
        for offset in (0..segments.code_bytes).step_by(256) {
            io.write32(base + 0x114, offset)?;
            io.write32(base + 0x11c, segments.code_offset + offset)?;
            io.write32(base + 0x118, 0x6610)?;
        }
        io.write32(base + 0x104, 0)?;
        // _nv028764rm with the selected +0x1d0 _nv028761rm.
        let cpu_control = io.read32(base + 0x100)?;
        let start = if cpu_control & 0x40 == 0 {
            0x100
        } else {
            0x130
        };
        io.write32(base + start, 2)
    }
}

/// Services used by the GP104 OBJMC reset path. The owning GPU supplies the
/// reset bit from its FIFO/PTOP engine record and the existing GPU timeout.
pub trait ResetIo: RegisterIo {
    fn delay_us(&mut self, usec: u32);
    fn scrub_timeout_start(&mut self) -> Result<(), NvStatus>;
    fn scrub_timeout_check(&mut self, line: u32) -> Result<NvStatus, NvStatus>;
}

impl EngineRegisters {
    fn change_enable<S: ResetIo>(
        self,
        io: &mut S,
        mask: u32,
        enable: bool,
    ) -> Result<(), NvStatus> {
        let old = io.read32(falcon::PMC_ENABLE)?;
        let value = if enable { old | mask } else { old & !mask };
        io.write32(falcon::PMC_ENABLE, value)?;
        io.delay_us(2);
        Ok(())
    }

    /// _nv046446rm -> _nv028773rm -> _nv028772rm -> _nv028467rm(false).
    /// The caller keeps the image allocated unless reset is observed.
    pub fn hold_reset<S: ResetIo>(self, io: &mut S, reset_bit: u8) -> Result<(), NvStatus> {
        let mask = 1u32.checked_shl(reset_bit.into()).ok_or(INVALID_ARGUMENT)?;
        if io.read32(falcon::PMC_ENABLE)? & mask == 0 {
            return Ok(());
        }
        self.interface_enable(io, false)?;
        io.delay_us(1);
        io.write32(self.falcon + falcon::IRQMCLR, u32::MAX)?;
        self.change_enable(io, mask, false)?;
        if io.read32(falcon::PMC_ENABLE)? & mask != 0 {
            return Err(INVALID_STATE);
        }
        Ok(())
    }

    /// _nv028678rm -> _nv028467rm(false, true), on the selected GP104
    /// OBJMC path, returning the cached _nv028484rm version field.
    pub fn reset_for_boot<S: ResetIo>(
        self,
        io: &mut S,
        reset_bit: u8,
        gpu_de0: u32,
        skip_scrub: bool,
    ) -> Result<u8, NvStatus> {
        self.hold_reset(io, reset_bit)?;
        let mask = 1u32.checked_shl(reset_bit.into()).ok_or(INVALID_ARGUMENT)?;
        self.change_enable(io, mask, true)?;
        let _ = io.read32(self.falcon + falcon::HWCFG1)?;
        let word = io.read32(self.falcon + falcon::HWCFG1)? as u8;
        if !skip_scrub {
            let mailbox = io.read32(self.falcon + falcon::MAILBOX0)?;
            io.write32(self.falcon + falcon::MAILBOX0, mailbox)?;
            io.scrub_timeout_start()?;
            while io.read32(self.falcon + falcon::DMACTL)? & 6 != 0 {
                let status = io.scrub_timeout_check(falcon::SCRUB_CHECK_LINE)?;
                if status != NvStatus::OK {
                    if status == falcon::TIMEOUT {
                        let _ = io.read32(self.falcon + falcon::DMACTL)?;
                    }
                    break;
                }
            }
        }
        let _ = io.read32(falcon::PMC_ENABLE)?;
        io.write32(self.falcon + falcon::REG_84, gpu_de0)?;
        Ok(word << 4 | word >> 6)
    }

    /// _nv028391rm invokes _nv028539rm after the selected Falcon+0x120
    /// (_nv028554rm) returns false. A clear ready bit suppresses only ITFEN.
    pub fn enable_ready_interface<S: RegisterIo>(self, io: &mut S) -> Result<(), NvStatus> {
        if io.read32(self.falcon + 0x294)? & 0x11 == 0x11 {
            self.interface_enable(io, true)?;
        }
        Ok(())
    }

    /// _nv028539rm on the GP104 engine with Falcon+0x3a6 set.
    pub fn interface_enable<S: RegisterIo>(self, io: &mut S, enable: bool) -> Result<(), NvStatus> {
        let address = self.falcon + falcon::ITFEN;
        let old = io.read32(address)?;
        let value = if enable { old | 3 } else { old & !3 };
        if value != old {
            io.write32(address, value)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use self::std::vec::Vec;
    use super::*;

    #[derive(Default)]
    struct Trace(Vec<(bool, u32, u32)>, u32);

    impl RegisterIo for Trace {
        fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
            let value = match register {
                0x1c8108 => 0x1010,
                0x1c812c => 4,
                0x1c8294 => self.1,
                _ => 0,
            };
            self.0.push((false, register, value));
            Ok(value)
        }

        fn write32(&mut self, register: u32, value: u32) -> Result<(), NvStatus> {
            self.0.push((true, register, value));
            Ok(())
        }
    }

    #[test]
    fn gp104_encoder_framebuffer_trace_matches_original() {
        // Relocated 580.178.04 _nv028400rm; real GP104 non-LS segment record
        // with stock selected engine interfaces, modeled framebuffer 0x3f000000.
        let words = [0u32, 0x500, 0x1ab00, 0x400].map(u32::to_le_bytes);
        let segments = ImageSegments::parse(words.as_flattened(), 0x1af00).unwrap();
        let mut trace = Trace::default();
        let encoder = EngineRegisters::for_instance(0).unwrap();
        encoder
            .boot_framebuffer(&mut trace, 0x3f000000, &segments, 0)
            .unwrap();
        let mut expected = Vec::from([
            (false, 0x1c8818, 0),
            (true, 0x1c8818, 4),
            (true, 0x1c810c, 1),
            (true, 0x1c8110, 0x3f0000),
            (false, 0x1c812c, 4),
            (false, 0x1c812c, 4),
            (true, 0x1c8114, 0),
            (true, 0x1c811c, 0x1ab00),
            (true, 0x1c8118, 0x6600),
            (false, 0x1c8108, 0x1010),
        ]);
        for offset in [0, 0x100, 0x200, 0x300, 0x400] {
            expected.extend([
                (true, 0x1c8114, offset),
                (true, 0x1c811c, offset),
                (true, 0x1c8118, 0x6610),
            ]);
        }
        expected.extend([
            (true, 0x1c8104, 0),
            (false, 0x1c8100, 0),
            (true, 0x1c8100, 2),
        ]);
        assert_eq!(trace.0, expected);
    }

    #[test]
    fn gp104_encoder_interface_enable_requires_both_stock_ready_bits() {
        let encoder = EngineRegisters::for_instance(0).unwrap();
        for bits in [0, 1, 0x10, 0x11] {
            let mut io = Trace(Vec::new(), bits);
            encoder.enable_ready_interface(&mut io).unwrap();
            let mut expected = Vec::from([(false, 0x1c8294, bits)]);
            if bits == 0x11 {
                expected.extend([(false, 0x1c8048, 0), (true, 0x1c8048, 3)]);
            }
            assert_eq!(io.0, expected);
        }
    }
}
