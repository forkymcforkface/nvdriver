//! GP104 posted physical function, single memory group (580.178.04).
use super::{find_bit_token, locate, BitTokenEntry, BitTokenId};
use crate::gpu::{
    display::REG_PDISP_FUSE_1373A0,
    gddr5x_timings::{DramType, FBPA_FBIO_BROADCAST},
    gr_golden::is_pri_error,
    registers::RegisterIo,
};
use nv_rs_abi::NvStatus;

const STRAP: u32 = 0x10ebb0;
const BOUNDS: NvStatus = NvStatus(0x37);

fn token_data(rom: &[u8], token: BitTokenEntry, packed_bytes: usize) -> Option<&[u8]> {
    rom.get(token.data_ptr as usize..)?.get(..packed_bytes)
}

struct VirtualFields<'a> {
    records: &'a [u8],
    stride: usize,
    count: usize,
}

impl<'a> VirtualFields<'a> {
    fn at(rom: &'a [u8], pointer: u32) -> Option<Self> {
        let data = rom.get(pointer as usize..)?;
        let header = data.get(..3)?;
        (pointer != 0).then_some(Self {
            records: &data[3..],
            stride: usize::from(header[1]),
            count: usize::from(header[2]),
        })
    }

    // Packed read size is independent of the VBIOS-supplied stride.
    fn record(&self, index: usize, width: usize) -> Option<&[u8]> {
        self.records.get(index * self.stride..)?.get(..width)
    }
}

fn read_register(io: &mut impl RegisterIo, address: u32) -> Result<u32, NvStatus> {
    let value = io.read32(address)?;
    if is_pri_error(value) {
        return Err(crate::rmapi::status::INVALID_STATE);
    }
    Ok(value)
}

// _nv000354rm reads the V1 Virtual Fields token. With no decoded selector 5,
// the GP104 HAL _nv060177rm returns the low five bits of the memory strap.
fn read_strap(
    rom: &[u8],
    token: Option<BitTokenEntry>,
    io: &mut impl RegisterIo,
) -> Result<u32, NvStatus> {
    let direct = |io: &mut _| read_register(io, STRAP).map(|word| word & 31);
    // _nv037435rm reads the packed payload even when V1 declares fewer bytes.
    let pointers = token.and_then(|token| match (token.data_version, token.data_size) {
        (1, _) => {
            let data = token_data(rom, token, 6)?;
            Some((
                u32::from(u16::from_le_bytes([data[0], data[1]])),
                u32::from(u16::from_le_bytes([data[2], data[3]])),
            ))
        }
        (2, 12..) => {
            let data = token_data(rom, token, 12)?;
            Some((
                u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
                u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
            ))
        }
        _ => None,
    });
    let Some((field_ptr, register_ptr)) = pointers else {
        return direct(io);
    };
    let (Some(fields), Some(registers)) = (
        VirtualFields::at(rom, field_ptr),
        VirtualFields::at(rom, register_ptr),
    ) else {
        return direct(io);
    };
    let mut value: Option<u32> = None;
    for i in 0..fields.count {
        let Some(field) = fields.record(i, 3) else {
            break;
        };
        let bits = u16::from_le_bytes([field[1], field[2]]);
        let Some(reg) = registers.record(usize::from(bits >> 10), 13) else {
            break;
        };
        if field[0] != 5 {
            continue;
        }
        let low = u32::from(bits & 31);
        let high = u32::from((bits >> 5) & 31);
        let class = reg[0] >> 5;
        let access_width = (reg[0] >> 3) & 3;
        let word = match (class, access_width) {
            (1, 2) => {
                let address = u32::from_le_bytes([reg[1], reg[2], reg[3], reg[4]]);
                // _nv029027rm selects the FUSE aperture. On the posted P4 PF,
                // _nv029045rm checks JTAG status before reading the fuse word.
                if (0x21001..0x22000).contains(&address) {
                    read_register(io, REG_PDISP_FUSE_1373A0)?;
                }
                read_register(io, address)?
            }
            // These selectors reach the zero result in _nv000919rm.
            (0 | 3 | 6 | 7, _) | (_, 3) | (4 | 5, 1 | 2) => 0,
            // Other descriptors require narrow, indexed or VGA register access.
            _ => return Err(NvStatus::NOT_SUPPORTED),
        };
        let width = high.wrapping_sub(low).wrapping_add(1);
        let mask = 1u64.wrapping_shl(width).wrapping_sub(1) as u32;
        let field_value = (word >> low) & mask;
        value = Some(value.unwrap_or(0).wrapping_shl(width) | field_value);
    }
    match value {
        Some(v) => Ok(v),
        None => direct(io),
    }
}

/// RAM technology cached by MemorySystem PreInitLocked for the posted P4.
///
/// Reads the FBIO mode first. The selected memory information record takes
/// precedence; a missing table falls back to GP104's FBIO decoder. A decoded
/// unknown is zero, as reported by FB_GET_INFO_V2 index 0xd.
pub fn gp104_ram_type(rom: &[u8], io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
    let location = locate(rom, 0).map_err(|_| BOUNDS)?;
    if location.status != NvStatus::OK {
        return Err(location.status);
    }
    let virtual_token = find_bit_token(rom, location.offset, BitTokenId::Virtual)?;
    let memory_token = find_bit_token(rom, location.offset, BitTokenId::Memory)?;
    // On first software initialization _nv060116rm propagates these
    // _nv037435rm token errors before the MemorySystem RAM probe.
    if memory_token.is_some_and(|t| t.data_version == 3 && t.data_size < 33)
        || virtual_token.is_some_and(|t| t.data_version == 2 && t.data_size < 12)
    {
        return Err(NvStatus(0x40));
    }

    let mode = (read_register(io, FBPA_FBIO_BROADCAST)? & 15) as u8;
    // The GP104 binder stops at _nv045288rm; later chips add modes 12..15.
    let fallback = if mode < 12 {
        DramType::from_fbio_ddr_mode(mode).nv2080_ram_type()
    } else {
        0
    };
    let strap = read_strap(rom, virtual_token, io)?;
    let Some(memory) = memory_token else {
        return Ok(fallback);
    };
    // _nv037435rm chooses the packed reader from the token version and length.
    let packed_bytes = match (memory.data_version, memory.data_size) {
        (2, 13..15) => 13,
        (2, 15..29) => 15,
        (2, 29..) => 29,
        (3, 33..) => 45,
        _ => return Ok(fallback),
    };
    let Some(data) = token_data(rom, memory, packed_bytes) else {
        return Ok(fallback);
    };
    let pointer = if memory.data_version == 2 {
        u32::from(u16::from_le_bytes([data[3], data[4]]))
    } else {
        u32::from_le_bytes([data[5], data[6], data[7], data[8]])
    };
    if pointer == 0 {
        return Ok(fallback);
    }
    Ok(rom
        .get(pointer as usize..)
        .and_then(|table| group_zero_ram_type(table, strap))
        .unwrap_or(fallback))
}

// _nv000180rm's packed format selection. A failed memory-table read requests
// the FBIO fallback. A decoded table without a match leaves the group at zero.
fn group_zero_ram_type(table: &[u8], strap: u32) -> Option<u32> {
    let h = table.get(..5)?;
    if h[0] != 0x10 || h[1] < 5 || !matches!(h[2], 4 | 5 | 7..=12 | 14) {
        return None;
    }
    let start = usize::from(h[1]);
    let stride = usize::from(h[2]);
    let entries = table.get(start..start + usize::from(h[3]) * stride)?;
    const TYPES: [u32; 16] = [3, 7, 11, 8, 12, 14, 15, 13, 16, 17, 18, 22, 20, 21, 0, 0];
    let mut populated = false;
    let mut selected = 0;
    for record in entries.chunks_exact(stride) {
        let kind = usize::from(record[0] & 15);
        if kind == 15 {
            continue;
        }
        populated = true;
        let group_and_strap = record.get(4).copied().unwrap_or(0);
        let number = record[0] >> 4 | group_and_strap & 16;
        if group_and_strap & 15 == 0 && u32::from(number) == strap {
            selected = TYPES[kind];
        }
    }
    populated.then_some(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StrapRegister {
        address: u32,
        value: u32,
    }

    impl RegisterIo for StrapRegister {
        fn read32(&mut self, address: u32) -> Result<u32, NvStatus> {
            assert_eq!(address, self.address);
            Ok(self.value)
        }

        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            panic!("strap discovery must not write registers");
        }
    }

    #[test]
    fn direct_and_virtual_straps_reject_faults_before_decoding() {
        const VIRTUAL_REGISTER: u32 = 0x1234;
        let mut rom = [0u8; 48];
        let token = BitTokenEntry {
            id: b'V',
            data_version: 1,
            data_size: 6,
            data_ptr: 1,
        };
        rom[1..5].copy_from_slice(&[8, 0, 24, 0]);
        rom[8..14].copy_from_slice(&[1, 3, 1, 5, 0x80, 0]);
        rom[24..28].copy_from_slice(&[1, 13, 1, 0x30]);
        rom[28..32].copy_from_slice(&VIRTUAL_REGISTER.to_le_bytes());

        for (token, address) in [(None, STRAP), (Some(token), VIRTUAL_REGISTER)] {
            let mut io = StrapRegister {
                address,
                value: 0xbad0_0103,
            };
            assert_eq!(
                read_strap(&rom, token, &mut io),
                Err(crate::rmapi::status::INVALID_STATE)
            );
            io.value = u32::MAX;
            assert_eq!(
                read_strap(&rom, token, &mut io),
                Err(crate::rmapi::status::INVALID_STATE)
            );
            io.value = 3;
            assert_eq!(read_strap(&rom, token, &mut io), Ok(3));
        }
    }
}
