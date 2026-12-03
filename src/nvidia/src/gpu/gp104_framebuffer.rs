//! GP104 physical framebuffer topology from the MemorySystem and OBJBUS providers.
use super::{clock_inputs::active_partition_mask, gr_level, registers::RegisterIo};
use nv_rs_abi::NvStatus;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gp104FramebufferGeometry {
    pub bus_width_bits: u32,
    pub fbio_count: u32,
    pub fbp_count: u32,
    pub fbp_mask: u32,
    pub l2_bytes: u32,
    pub ltc_count: u32,
    pub lts_count: u32,
}

impl Gp104FramebufferGeometry {
    /// Read the posted physical function with the same unit-zero and fuse
    /// apertures used by _nv041602rm and the static configuration _nv041632rm.
    pub fn read<R: RegisterIo + gr_level::FuseDiagnostics>(
        io: &mut R,
        ram_type: u32,
        l2_mode: u32,
    ) -> Result<Self, NvStatus> {
        // GP104 OBJFUSE+118 returns the low 16 bits for these disable masks.
        let max_fbios = io.read32(0x2_243c)?;
        let disabled_fbios = gr_level::fuse_read(io, false, true, 0xc14)? & 0xffff;
        let active_fbios = if max_fbios >= u32::BITS {
            !disabled_fbios
        } else {
            active_partition_mask(max_fbios, disabled_fbios)
        };
        let active = active_fbios.count_ones();
        let half = if active == 0 {
            0
        } else {
            (gr_level::fuse_read(io, false, true, 0xc00)? & active_fbios).count_ones()
        };
        // _nv044800rm uses 32-bit channels when any active FBIO is half-width.
        let bus_width_bits = if half != 0 {
            (2 * active - half) * 32
        } else if matches!(ram_type, 14 | 15) {
            active * 2 * 128
        } else {
            active * 2 * 32
        };
        let fbp_count = io.read32(0x12_0074)? & 31;
        let disabled_fbps = gr_level::fuse_read(io, false, true, 0xd38)? & 0xffff;
        let max_fbps = io.read32(0x2_2438)? & 31;
        let ltc_count = io.read32(crate::mmu::placement::LTC_COUNT)? & 31;
        let lts_count = ltc_count * (io.read32(0x14_0480)? >> 28);
        let cache = io.read32(0x14_058c)?;
        let slice_size_kib = cache & 0xffff;
        let slices_per_ltc = (cache >> 16) & 31;
        // _nv044942rm completes the calculation in 32-bit registers.
        let l2_bytes = slice_size_kib
            .wrapping_mul(ltc_count)
            .wrapping_mul(slices_per_ltc)
            << 10;
        Ok(Self {
            bus_width_bits,
            fbio_count: active,
            fbp_count,
            fbp_mask: active_partition_mask(max_fbps, disabled_fbps),
            l2_bytes: if l2_mode == 7 {
                l2_bytes >> 1
            } else {
                l2_bytes
            },
            ltc_count,
            lts_count,
        })
    }
}
