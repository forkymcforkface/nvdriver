//! GP104 non-light-secure NVENC Falcon framebuffer DMA bootstrap.
use super::registers::RegisterIo;
use crate::rmapi::status::{INVALID_ARGUMENT, INVALID_STATE};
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
        let _ = io.read32(base + 0x12c)?;
        let version_word = io.read32(base + 0x12c)?;
        let version = (version_word as u8) << 4 | (version_word as u8) >> 6;
        if version > 0x5f {
            io.write32(base + 0x128, 0)?;
        }
        io.write32(base + 0x114, 0)?;
        io.write32(base + 0x11c, segments.data_offset)?;
        io.write32(base + 0x118, 0x6600)?;
        let imem_bytes = (io.read32(base + 0x108)? & 0x1ff) << 8;
        if segments.code_bytes > imem_bytes {
            return Err(INVALID_STATE);
        }
        for offset in (0..segments.code_bytes).step_by(256) {
            io.write32(base + 0x114, offset)?;
            io.write32(base + 0x11c, segments.code_offset + offset)?;
            io.write32(base + 0x118, 0x6610)?;
        }
        io.write32(base + 0x104, 0)?;
        // _nv028764rm with the selected +0x1d0 _nv028761rm.
        let cpu_control = io.read32(base + 0x100)?;
        let start = if cpu_control & 0x40 == 0 { 0x100 } else { 0x130 };
        io.write32(base + start, 2)
    }
}
