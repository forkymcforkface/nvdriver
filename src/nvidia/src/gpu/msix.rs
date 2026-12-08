//! Closed 580 PCI MSI-X admission before the GPU object is constructed.
use crate::hypervisor::HypervisorType;
use crate::{gpu::gv100::load::access::PciAddress, hardware::BootRegisters};
use nv_rs_abi::NvStatus;

const KEY: &[u8] = b"EnableMSI";

fn bytes(input: &[u8]) -> impl Iterator<Item = u8> + Clone + '_ {
    input
        .iter()
        .copied()
        .filter(|byte| !matches!(byte, b' ' | b'\t'..=b'\r'))
}

fn assignments(input: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    input.split(|&byte| byte == b';').filter_map(|token| {
        let mut parts = token.split(|&byte| byte == b'=');
        let name = parts.next()?;
        let value = parts.next()?;
        if bytes(name).next().is_none() || bytes(value).next().is_none() || parts.next().is_some() {
            return None;
        }
        Some((name, value))
    })
}

fn digit(byte: u8) -> Option<u32> {
    let byte = byte.to_ascii_lowercase();
    match byte {
        b'0'..=b'9' => Some(u32::from(byte - b'0')),
        b'a'..=b'f' => Some(u32::from(byte - b'a') + 10),
        _ => None,
    }
}

fn number<I: Iterator<Item = u8> + Clone>(
    input: &mut core::iter::Peekable<I>,
    mut base: u32,
) -> (u32, bool) {
    let mut consumed = false;
    if input.peek() == Some(&b'0') {
        let mut prefix = input.clone();
        prefix.next();
        if matches!(base, 0 | 16)
            && matches!(prefix.next(), Some(b'x' | b'X'))
            && (base == 16 || prefix.peek().is_some_and(u8::is_ascii_hexdigit))
        {
            *input = prefix;
            base = 16;
            consumed = true;
        } else if base == 0 {
            base = 8;
        }
    }
    if base == 0 {
        base = 10;
    }
    let mut value = 0u32;
    while let Some(next) = input.peek().copied().and_then(digit).filter(|&d| d < base) {
        input.next();
        value = value.wrapping_mul(base).wrapping_add(next);
        consumed = true;
    }
    (value, consumed)
}

fn pci_address(input: &[u8]) -> Option<PciAddress> {
    let mut parts = input.splitn(2, |&byte| byte == b'.');
    let mut bdf = bytes(parts.next()?).peekable();
    let function = match parts.next().map(bytes) {
        None => 0,
        Some(mut index) => match (index.next(), index.next()) {
            (Some(value @ b'0'..=b'7'), None) => value - b'0',
            _ => return None,
        },
    };
    let (first, _) = number(&mut bdf, 16);
    if bdf.next() != Some(b':') || bdf.peek().is_none() {
        return None;
    }
    let (second, _) = number(&mut bdf, 16);
    let (domain, bus, slot) = match bdf.next() {
        None => (0, first, second),
        Some(b':') => {
            // The packaged parser accepts a numerical slot prefix.
            let (third, consumed) = number(&mut bdf, 16);
            if !consumed {
                return None;
            }
            (first, second, third)
        }
        _ => return None,
    };
    // The original narrows bus and slot at the find_pci call.
    Some(PciAddress {
        domain,
        bus: bus as u8,
        slot: slot as u8,
        function,
    })
}

/// Effective load-time EnableMSI for the retained PCI function. The global
/// option parser updates the named module parameter before writing it to RM.
/// The per-device parser writes registry keys whose lookup folds ASCII case.
pub fn startup_msi(parameter: u32, global: &[u8], per_device: &[u8], device: PciAddress) -> u32 {
    let mut value = parameter;
    for (name, option) in assignments(global) {
        if bytes(name).eq(KEY.iter().copied()) {
            value = number(&mut bytes(option).peekable(), 0).0;
        }
    }
    device_dword(KEY, per_device, device).unwrap_or(value)
}

fn device_dword(key: &[u8], options: &[u8], device: PciAddress) -> Option<u32> {
    let mut matches_device = false;
    let mut value = None;
    for (name, option) in assignments(options) {
        if bytes(name).eq(b"pci".iter().copied()) {
            matches_device = pci_address(option) == Some(device);
        } else if matches_device && matches_key(name, key) {
            value = Some(number(&mut bytes(option).peekable(), 0).0);
        }
    }
    value
}

fn matches_key(name: &[u8], key: &[u8]) -> bool {
    bytes(name)
        .map(|b| b.to_ascii_lowercase())
        .eq(key.iter().map(u8::to_ascii_lowercase))
}

pub fn registry_dword(
    key: &[u8],
    global: &[u8],
    per_device: &[u8],
    device: PciAddress,
) -> Option<u32> {
    device_dword(key, per_device, device).or_else(|| {
        assignments(global)
            .filter(|(name, _)| matches_key(name, key))
            .map(|(_, value)| number(&mut bytes(value).peekable(), 0).0)
            .last()
    })
}

pub trait Io {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
    fn delay_1ms(&mut self) -> Result<(), NvStatus>;
    fn boot_timeout(&mut self, last_progress: u8) -> Result<(), NvStatus>;
}

/// Original _nv031457rm and _nv030942rm. The caller supplies the actual
/// hypervisor classification.
pub fn admit<I: Io>(
    io: &mut I,
    boot: BootRegisters,
    hypervisor_type: HypervisorType,
) -> Result<bool, NvStatus> {
    let architecture = (boot.boot42 >> 24) & 0x3f;
    let vgpu = (boot.boot1 >> 16) & 3;
    if hypervisor_type == HypervisorType::Unknown
        || vgpu != 0
        || !matches!(architecture, 0x17 | 0x19)
    {
        return Ok(true);
    }

    let mut progress = 0;
    for _ in 0..0x802 {
        progress = if io.read32(0x118128)? & 1 != 0 {
            io.read32(0x118234)? as u8
        } else {
            0
        };
        if progress == u8::MAX {
            return Ok(io.read32(0x8841c)? & (1 << 29) == 0);
        }
        io.delay_1ms()?;
    }
    io.boot_timeout(progress)?;
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEVICE: PciAddress = PciAddress {
        domain: 0,
        bus: 0x1a,
        slot: 0,
        function: 0,
    };

    #[test]
    fn uppercase_registry_hex_matches_its_lowercase_form() {
        for value in [b"RmNumFifos=0xA", b"RmNumFifos=0xa"] {
            assert_eq!(registry_dword(b"RmNumFifos", value, b"", DEVICE), Some(10));
        }
        assert_eq!(
            startup_msi(0, b"", b"pci=0000:1A:00.0;EnableMSI=0XCD", DEVICE),
            0xcd
        );
    }

    #[test]
    fn global_named_parameter_and_pci_registry_have_original_precedence() {
        assert_eq!(startup_msi(1, b"", b"", DEVICE), 1);
        assert_eq!(startup_msi(0, b"enablemsi=1", b"", DEVICE), 0);
        assert_eq!(
            startup_msi(0, b"EnableMSI=2;Enable MSI=0x100000001", b"", DEVICE),
            1
        );
        assert_eq!(
            startup_msi(
                1,
                b"EnableMSI=0",
                b"EnableMSI=6; pci = 1a:0; enablemsi=010; pci=0000:1a:00.1;EnableMSI=3",
                DEVICE,
            ),
            8
        );
        assert_eq!(
            startup_msi(
                0,
                b"",
                b"pci=1a:0;enablemsi=2;pci=1a:00.7;EnableMSI=5;pci=0000:1a:00.0;EnableMSI=1x",
                DEVICE,
            ),
            1
        );
    }

    #[test]
    fn invalid_selectors_reset_matching_and_malformed_assignments_are_skipped() {
        for selector in [b"pci=bad".as_slice(), b"pci=1a:00.8", b"pci=1a:00.00"] {
            assert_eq!(startup_msi(3, b"", selector, DEVICE), 3);
        }
        assert_eq!(
            startup_msi(
                3,
                b"EnableMSI=7=8; EnableMSI=\x0b",
                b"pci=1a:0;EnableMSI=2;pci=1a:00.8;EnableMSI=0",
                DEVICE
            ),
            2
        );
        assert_eq!(startup_msi(3, b"", b"pci=1a:0;pci=;EnableMSI=0", DEVICE), 0);
        // Prefix parsing and narrowed bus/slot arguments match the original.
        assert_eq!(
            startup_msi(3, b"", b"pci=0:11a:100suffix.0;EnableMSI=0", DEVICE),
            0
        );
    }

    struct Fixture {
        reads: [u32; 8],
        count: usize,
        delays: u32,
        never_ready: bool,
        hidden: bool,
        timeout: Option<u8>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                reads: [0; 8],
                count: 0,
                delays: 0,
                never_ready: false,
                hidden: false,
                timeout: None,
            }
        }
    }

    impl Io for Fixture {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if self.count < self.reads.len() {
                self.reads[self.count] = offset;
            }
            self.count += 1;
            match offset {
                0x118128 => Ok(u32::from(self.delays != 0)),
                0x118234 => Ok(if self.never_ready { 0x55 } else { 0x10ff }),
                0x8841c => Ok(u32::from(self.hidden) << 29),
                _ => panic!("unexpected offset"),
            }
        }

        fn delay_1ms(&mut self) -> Result<(), NvStatus> {
            self.delays += 1;
            Ok(())
        }

        fn boot_timeout(&mut self, last_progress: u8) -> Result<(), NvStatus> {
            self.timeout = Some(last_progress);
            Ok(())
        }
    }

    fn boot(arch: u32, vgpu: u32) -> BootRegisters {
        BootRegisters {
            boot0: 0,
            boot1: vgpu << 16,
            boot42: arch << 24,
        }
    }

    #[test]
    fn checks_only_real_ga100_and_ad100_in_a_detected_guest() {
        let mut io = Fixture::new();
        for (registers, hypervisor) in [
            (boot(0x17, 0), HypervisorType::Unknown),
            (boot(0x17, 2), HypervisorType::Xen),
            (boot(0x14, 0), HypervisorType::Xen),
        ] {
            assert_eq!(admit(&mut io, registers, hypervisor), Ok(true));
        }
        assert_eq!(io.count, 0);

        for (arch, hidden) in [(0x17, false), (0x19, true)] {
            let mut io = Fixture::new();
            io.hidden = hidden;
            assert_eq!(
                admit(&mut io, boot(arch, 0), HypervisorType::Xen),
                Ok(!hidden)
            );
            assert_eq!(
                &io.reads[..io.count],
                &[0x118128, 0x118128, 0x118234, 0x8841c]
            );
            assert_eq!(io.delays, 1);
        }
    }

    #[test]
    fn timeout_exhausts_exact_original_poll_budget_and_reports_last_progress() {
        let mut io = Fixture::new();
        io.never_ready = true;
        assert_eq!(
            admit(&mut io, boot(0x17, 0), HypervisorType::Xen),
            Ok(false)
        );
        assert_eq!(io.delays, 0x802);
        assert_eq!(io.count, 0x802 * 2 - 1);
        assert_eq!(io.timeout, Some(0x55));
    }
}
