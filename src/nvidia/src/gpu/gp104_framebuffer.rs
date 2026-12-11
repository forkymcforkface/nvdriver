//! GP104 physical framebuffer topology from the MemorySystem and OBJBUS providers.
use super::{gr_golden::is_pri_error, gr_level, registers::RegisterIo};
use nv_rs_abi::NvStatus;

fn active_partition_mask(count: u32, disabled: u32) -> u32 {
    !disabled & 1_u32.wrapping_shl(count & 31).wrapping_sub(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gp104FramebufferGeometry {
    pub bus_width_bits: u32,
    pub fbp_count: u32,
    pub fbp_mask: u32,
    pub l2_bytes: u32,
    pub ltc_count: u32,
    pub lts_count: u32,
}

fn read_checked<R: RegisterIo>(io: &mut R, reg: u32) -> Result<u32, NvStatus> {
    let value = io.read32(reg)?;
    if is_pri_error(value) {
        return Err(crate::rmapi::status::INVALID_STATE);
    }
    Ok(value)
}

fn fuse_checked<R: RegisterIo + gr_level::FuseDiagnostics>(
    io: &mut R,
    reg: u32,
) -> Result<u32, NvStatus> {
    let value = gr_level::fuse_read(io, false, true, reg)?;
    if is_pri_error(value) {
        return Err(crate::rmapi::status::INVALID_STATE);
    }
    Ok(value)
}

impl Gp104FramebufferGeometry {
    /// Read the posted physical function with the same unit-zero and fuse
    /// apertures used by _nv041602rm and the static configuration _nv041632rm.
    pub fn read<R: RegisterIo + gr_level::FuseDiagnostics>(
        io: &mut R,
        ram_type: u32,
    ) -> Result<Self, NvStatus> {
        // GP104 OBJFUSE+118 returns the low 16 bits for these disable masks.
        let max_fbios = read_checked(io, 0x2_243c)?;
        let disabled_fbios = fuse_checked(io, 0xc14)? & 0xffff;
        let active_fbios = if max_fbios >= u32::BITS {
            !disabled_fbios
        } else {
            active_partition_mask(max_fbios, disabled_fbios)
        };
        let active = active_fbios.count_ones();
        let half = if active == 0 {
            0
        } else {
            (fuse_checked(io, 0xc00)? & active_fbios).count_ones()
        };
        // _nv044800rm uses 32-bit channels when any active FBIO is half-width.
        let bus_width_bits = if half != 0 {
            (2 * active - half) * 32
        } else if matches!(ram_type, 14 | 15) {
            active * 2 * 128
        } else {
            active * 2 * 32
        };
        let fbp_count = read_checked(io, 0x12_0074)? & 31;
        let disabled_fbps = fuse_checked(io, 0xd38)? & 0xffff;
        let max_fbps = read_checked(io, 0x2_2438)? & 31;
        let ltc_count = read_checked(io, crate::mmu::placement::LTC_COUNT)? & 31;
        let lts_per_ltc = read_checked(io, 0x14_0480)?;
        let lts_count = ltc_count * (lts_per_ltc >> 28);
        let cache = read_checked(io, 0x14_058c)?;
        let slice_size_kib = cache & 0xffff;
        let slices_per_ltc = (cache >> 16) & 31;
        // _nv044942rm completes the calculation in 32-bit registers.
        let l2_bytes = slice_size_kib
            .wrapping_mul(ltc_count)
            .wrapping_mul(slices_per_ltc)
            << 10;
        Ok(Self {
            bus_width_bits,
            fbp_count,
            fbp_mask: active_partition_mask(max_fbps, disabled_fbps),
            l2_bytes,
            ltc_count,
            lts_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct GeometryIo {
        ltc: u32,
        max_fbios: u32,
        fault: Option<(u32, u32)>,
    }

    impl RegisterIo for GeometryIo {
        fn read32(&mut self, register: u32) -> Result<u32, NvStatus> {
            if let Some((fault_reg, val)) = self.fault
                && register == fault_reg
            {
                return Ok(val);
            }
            Ok(match register {
                0x2_243c => self.max_fbios,
                0x14_0480 => self.ltc,
                crate::mmu::placement::LTC_COUNT => 4,
                gr_level::JTAG_REGISTER => 8,
                _ => 0,
            })
        }

        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            unreachable!()
        }
    }

    impl gr_level::FuseDiagnostics for GeometryIo {
        fn jtag_asserted(&mut self) -> Result<(), NvStatus> {
            unreachable!()
        }
    }

    #[test]
    fn gp104_framebuffer_rejects_invalid_ltc_slice_geometry() {
        for invalid in [0xbad0_1234, u32::MAX] {
            assert_eq!(
                Gp104FramebufferGeometry::read(
                    &mut GeometryIo {
                        ltc: invalid,
                        max_fbios: 0,
                        fault: None,
                    },
                    0,
                ),
                Err(crate::rmapi::status::INVALID_STATE)
            );
        }

        for reg in [
            0x2_243c,
            gr_level::FUSE_BLOCK + 0xc14,
            0x12_0074,
            gr_level::FUSE_BLOCK + 0xd38,
            0x2_2438,
            crate::mmu::placement::LTC_COUNT,
            0x14_058c,
        ] {
            for invalid in [0xbad0_1234, u32::MAX] {
                assert_eq!(
                    Gp104FramebufferGeometry::read(
                        &mut GeometryIo {
                            ltc: 0x401c_0062,
                            max_fbios: 0,
                            fault: Some((reg, invalid)),
                        },
                        0,
                    ),
                    Err(crate::rmapi::status::INVALID_STATE),
                    "reg={reg:#x} invalid={invalid:#x}"
                );
            }
        }
        for invalid in [0xbad0_1234, u32::MAX] {
            assert_eq!(
                Gp104FramebufferGeometry::read(
                    &mut GeometryIo {
                        ltc: 0x401c_0062,
                        max_fbios: 2,
                        fault: Some((gr_level::FUSE_BLOCK + 0xc00, invalid)),
                    },
                    0,
                ),
                Err(crate::rmapi::status::INVALID_STATE)
            );
        }

        let geometry = Gp104FramebufferGeometry::read(
            &mut GeometryIo {
                ltc: 0x401c_0062,
                max_fbios: 0,
                fault: None,
            },
            0,
        )
        .unwrap();
        assert_eq!(geometry.lts_count, 16);
    }
}
