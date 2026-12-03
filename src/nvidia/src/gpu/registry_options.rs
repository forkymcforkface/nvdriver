//! Load-time Linux registry DWORDs and per-device PCI selectors.
use super::gv100::load::access::PciAddress;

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
    match byte.to_ascii_lowercase() {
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

pub fn dword(key: &[u8], global: &[u8], per_device: &[u8], device: PciAddress) -> Option<u32> {
    device_dword(key, per_device, device).or_else(|| {
        assignments(global)
            .filter(|(name, _)| matches_key(name, key))
            .map(|(_, value)| number(&mut bytes(value).peekable(), 0).0)
            .last()
    })
}

/// EnableMSI is also a named Linux parameter, whose global spelling is case-sensitive.
pub fn startup_msi(parameter: u32, global: &[u8], per_device: &[u8], device: PciAddress) -> u32 {
    device_dword(b"EnableMSI", per_device, device).unwrap_or_else(|| {
        assignments(global)
            .filter(|(name, _)| bytes(name).eq(b"EnableMSI".iter().copied()))
            .map(|(_, value)| number(&mut bytes(value).peekable(), 0).0)
            .last()
            .unwrap_or(parameter)
    })
}
