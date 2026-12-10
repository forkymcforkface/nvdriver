// SPDX-License-Identifier: MIT
//
// GP104 protected-memory image layout reference: Linux v6.8 Nouveau
// nvkm/subdev/acr/gp102.c, nvkm/subdev/acr/lsfw.c,
// nvkm/engine/gr/gm200.c, and nvkm/engine/sec2/gp102.c.
// Copyright 2015 Red Hat Inc.
// Copyright 2019 Red Hat Inc.
// Copyright (c) 2017, NVIDIA CORPORATION. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included
// in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE COPYRIGHT HOLDER(S) OR AUTHOR(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
// OTHER DEALINGS IN THE SOFTWARE.

use super::lsf_entry::{BootstrapOwner, Entry, Loader, Placement, Policy};
use super::lsf_image::Signature;
use super::pmu_ls_start::ARGUMENT_BYTES;
use super::wpr_blob::{
    dmem_bytes, BOOT_DESCRIPTOR_BYTES, FALCON_FECS, FALCON_GPCCS, FALCON_PMU, FALCON_SEC2,
    LSB_HEADER_BYTES, WPR_HEADER_BYTES,
};

const FIRST_LSB: u32 = 0x300;
const WPR_ALIGNMENT: u32 = 0x4_0000;
const SEC2_EMEM_ARGUMENT: u32 = 0x100_0000;
const SEC2_UCODE_DMA: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Firmware,
    Placement,
    Output,
}

#[derive(Clone, Copy)]
pub struct GraphicsFirmware<'a> {
    pub bootloader: &'a [u8],
    pub instructions: &'a [u8],
    pub data: &'a [u8],
    pub signature: &'a [u8],
}

#[derive(Clone, Copy)]
pub struct Sec2Firmware<'a> {
    pub descriptor: &'a [u8],
    pub image: &'a [u8],
    pub signature: &'a [u8],
}

/// The Falcon 0 records selected from the GP10x PMU firmware pack.
#[derive(Clone, Copy)]
pub struct PmuFirmware<'a> {
    pub layout: &'a [u8],
    pub image: &'a [u8],
    pub signature: &'a [u8],
}

/// The version-matched controllers and their Falcon HWCFG register values.
#[derive(Clone, Copy)]
pub struct PmuWprClients<'a> {
    pub pmu: PmuFirmware<'a>,
    pub sec2: Sec2Firmware<'a>,
    pub pmu_hwcfg: u32,
    pub sec2_hwcfg: u32,
}

struct Client<'a> {
    signature: Signature<'a>,
    loader: Loader,
    parts: [&'a [u8]; 3],
    image_bytes: u32,
}

#[derive(Clone, Copy)]
struct Bootstrap {
    lazy: bool,
    dma_context: u32,
    arguments: Option<u32>,
}

const GRAPHICS_BOOT: Bootstrap = Bootstrap {
    lazy: true,
    dma_context: 0,
    arguments: None,
};

fn aligned(value: u32, alignment: u32) -> Result<u32, Error> {
    Ok(value.checked_add(alignment - 1).ok_or(Error::Placement)? & !(alignment - 1))
}

fn word(input: &[u8], offset: usize) -> Result<u32, Error> {
    let field = input
        .get(offset..offset.checked_add(4).ok_or(Error::Firmware)?)
        .ok_or(Error::Firmware)?;
    Ok(u32::from_le_bytes(
        field.try_into().map_err(|_| Error::Firmware)?,
    ))
}

fn signed_for(signature: &[u8], id: u32) -> Result<Signature<'_>, Error> {
    let parsed = Signature::parse(signature).map_err(|_| Error::Firmware)?;
    if parsed.falcon_id() != id || parsed.supports_versioning() == 0 {
        return Err(Error::Firmware);
    }
    Ok(parsed)
}

#[inline(always)]
fn graphics(input: GraphicsFirmware<'_>, id: u32) -> Result<Client<'_>, Error> {
    let descriptor = word(input.bootloader, 12)? as usize;
    let image_start = word(input.bootloader, 16)? as usize;
    let Some(descriptor) = input
        .bootloader
        .get(descriptor..)
        .and_then(|bytes| bytes.get(..24))
    else {
        return Err(Error::Firmware);
    };
    let bootloader_size = aligned(word(descriptor, 12)?, 256)?;
    let available = word(input.bootloader, 20)?;
    if bootloader_size == 0
        || bootloader_size > available
        || input.instructions.is_empty()
        || input.data.is_empty()
    {
        return Err(Error::Firmware);
    }
    let bootloader_end = image_start
        .checked_add(bootloader_size as usize)
        .ok_or(Error::Firmware)?;
    let bootloader = input
        .bootloader
        .get(image_start..bootloader_end)
        .ok_or(Error::Firmware)?;
    let bootloader_imem_offset = word(descriptor, 0)?
        .checked_mul(256)
        .ok_or(Error::Firmware)?;
    let code_size = aligned(
        u32::try_from(input.instructions.len()).map_err(|_| Error::Firmware)?,
        256,
    )?;
    let data_size = aligned(
        u32::try_from(input.data.len()).map_err(|_| Error::Firmware)?,
        256,
    )?;
    let app_size = code_size.checked_add(data_size).ok_or(Error::Firmware)?;
    Ok(Client {
        signature: signed_for(input.signature, id)?,
        loader: Loader {
            bootloader_size,
            bootloader_imem_offset,
            app_start: bootloader_size,
            app_size,
            app_entry: 0,
            code_offset: 0,
            code_size,
            data_offset: code_size,
            data_size,
        },
        parts: [bootloader, input.instructions, input.data],
        image_bytes: bootloader_size
            .checked_add(app_size)
            .ok_or(Error::Firmware)?,
    })
}

#[inline(always)]
fn sec2(input: Sec2Firmware<'_>) -> Result<Client<'_>, Error> {
    let desc = input.descriptor;
    if desc.len() != word(desc, 0)? as usize || word(desc, 80)? != 0 {
        return Err(Error::Firmware);
    }
    let loader = Loader {
        bootloader_size: aligned(word(desc, 84)?, 256)?,
        bootloader_imem_offset: word(desc, 88)?,
        app_start: word(desc, 96)?,
        app_size: aligned(word(desc, 100)?, 256)?,
        app_entry: word(desc, 108)?,
        code_offset: word(desc, 116)?,
        code_size: word(desc, 120)?,
        data_offset: word(desc, 124)?,
        data_size: word(desc, 128)?,
    };
    let image_bytes = loader
        .app_start
        .checked_add(loader.app_size)
        .ok_or(Error::Firmware)?;
    let code_end = loader
        .code_offset
        .checked_add(loader.code_size)
        .ok_or(Error::Firmware)?;
    let data_end = loader
        .data_offset
        .checked_add(loader.data_size)
        .ok_or(Error::Firmware)?;
    if loader.bootloader_size == 0
        || loader.app_size == 0
        || loader.code_size == 0
        || image_bytes as usize != input.image.len()
        || loader.app_start < loader.bootloader_size
        || (loader.app_start | loader.code_offset | loader.data_offset) & 255 != 0
        || code_end > loader.data_offset
        || data_end > loader.app_size
    {
        return Err(Error::Firmware);
    }
    Ok(Client {
        signature: signed_for(input.signature, FALCON_SEC2)?,
        loader,
        parts: [input.image, &[], &[]],
        image_bytes,
    })
}

fn next_entry(cursor: u32, bytes: u32) -> Result<u32, Error> {
    let lsb = aligned(cursor, 256)?;
    let image = aligned(lsb.checked_add(240).ok_or(Error::Placement)?, 4096)?;
    let end = image.checked_add(bytes).ok_or(Error::Placement)?;
    aligned(end, 256)?.checked_add(256).ok_or(Error::Placement)
}

#[inline(never)]
fn write_entry(
    client: &Client<'_>,
    cursor: u32,
    index: usize,
    wpr_address: u64,
    output: &mut [u8],
    boot: Bootstrap,
) -> Result<u32, Error> {
    let mut entry = Entry::from_loader(
        client.signature,
        client.loader,
        client.image_bytes,
        Policy {
            bootstrap_owner: BootstrapOwner::Seven,
            falcon_3a2: boot.lazy,
            owner_513: false,
        },
    );
    let placement = entry.place(cursor).map_err(|_| Error::Placement)?;
    let (table, records) = output.split_at_mut(placement.lsb_offset as usize);
    entry
        .write_headers(&mut table[index * 24..], records, true)
        .map_err(|_| Error::Placement)?;
    let img = placement.image_offset as usize;
    let code = img + (client.loader.app_start + client.loader.code_offset) as usize;
    let data = img + (client.loader.app_start + client.loader.data_offset) as usize;
    for (offset, payload) in [img, code, data].into_iter().zip(client.parts.iter()) {
        for (byte, source) in output[offset..offset + payload.len()]
            .iter_mut()
            .zip(payload.iter())
        {
            *byte = core::hint::black_box(*source);
        }
    }
    entry
        .write_boot_descriptor(
            wpr_address,
            boot.dma_context,
            boot.arguments,
            &mut output[placement.bootloader_data_offset as usize..],
        )
        .map_err(|_| Error::Placement)?;
    Ok(placement.next_offset)
}

// Keep the descriptor parser and each serialization in a separate frame:
// the kernel target cannot use aggregate stack copies via memcpy.
#[inline(never)]
fn inspect_graphics(input: GraphicsFirmware<'_>, id: u32) -> Result<u32, Error> {
    Ok(graphics(input, id)?.image_bytes)
}
#[inline(never)]
fn inspect_sec2(input: Sec2Firmware<'_>) -> Result<u32, Error> {
    Ok(sec2(input)?.image_bytes)
}
#[inline(never)]
fn write_graphics(
    input: GraphicsFirmware<'_>,
    id: u32,
    cursor: u32,
    index: usize,
    wpr_address: u64,
    output: &mut [u8],
) -> Result<u32, Error> {
    write_entry(
        &graphics(input, id)?,
        cursor,
        index,
        wpr_address,
        output,
        GRAPHICS_BOOT,
    )
}
#[inline(never)]
fn write_sec2(
    input: Sec2Firmware<'_>,
    cursor: u32,
    index: usize,
    wpr_address: u64,
    output: &mut [u8],
    boot: Bootstrap,
) -> Result<u32, Error> {
    write_entry(&sec2(input)?, cursor, index, wpr_address, output, boot)
}

/// Builds the signed GP104 shadow image for a caller-provided final WPR
/// address. The returned size is one region; the paired shadow and protected
/// regions each occupy that many bytes. Signature verification belongs to ACR.
pub fn compose(
    fecs: GraphicsFirmware<'_>,
    gpccs: GraphicsFirmware<'_>,
    controller: Sec2Firmware<'_>,
    wpr_address: u64,
    output: &mut [u8],
) -> Result<u32, Error> {
    if wpr_address & u64::from(WPR_ALIGNMENT - 1) != 0 {
        return Err(Error::Placement);
    }
    let next = next_entry(FIRST_LSB, inspect_graphics(fecs, FALCON_FECS)?)?;
    let next = next_entry(next, inspect_graphics(gpccs, FALCON_GPCCS)?)?;
    let next = next_entry(next, inspect_sec2(controller)?)?;
    let region = aligned(next, WPR_ALIGNMENT)?;
    wpr_address
        .checked_add(u64::from(region))
        .ok_or(Error::Placement)?;
    let output = output.get_mut(..region as usize).ok_or(Error::Output)?;
    for byte in output.iter_mut() {
        *byte = core::hint::black_box(0);
    }
    let next = write_graphics(fecs, FALCON_FECS, FIRST_LSB, 0, wpr_address, output)?;
    let next = write_graphics(gpccs, FALCON_GPCCS, next, 1, wpr_address, output)?;
    write_sec2(
        controller,
        next,
        2,
        wpr_address,
        output,
        Bootstrap {
            lazy: false,
            dma_context: SEC2_UCODE_DMA,
            arguments: Some(SEC2_EMEM_ARGUMENT),
        },
    )?;
    crate::le::idx::put_u32_opaque(output, 3 * 24, u32::MAX);
    Ok(region)
}

/// Build the GP104 protected layout with graphics and NVIDIA's PMU/SEC2
/// firmware pair, in the order of those clients in NVIDIA's WPR table.
/// Producing this shadow image does not authenticate or start any Falcon.
pub fn compose_with_pmu(
    fecs: GraphicsFirmware<'_>,
    gpccs: GraphicsFirmware<'_>,
    controllers: PmuWprClients<'_>,
    wpr_address: u64,
    output: &mut [u8],
) -> Result<u32, Error> {
    const SEC2_ARGUMENT_BYTES: u32 = 0x78;
    if wpr_address & u64::from(WPR_ALIGNMENT - 1) != 0 {
        return Err(Error::Placement);
    }
    if signed_for(controllers.pmu.signature, FALCON_PMU)?.version() != 2
        || signed_for(controllers.sec2.signature, FALCON_SEC2)?.version() != 2
    {
        return Err(Error::Firmware);
    }
    let sec2_arguments = dmem_bytes(controllers.sec2_hwcfg)
        .checked_sub(SEC2_ARGUMENT_BYTES)
        .ok_or(Error::Placement)?;
    let pmu_bytes = u32::try_from(controllers.pmu.image.len()).map_err(|_| Error::Firmware)?;
    let next = next_entry(FIRST_LSB, inspect_graphics(gpccs, FALCON_GPCCS)?)?;
    let next = next_entry(next, inspect_graphics(fecs, FALCON_FECS)?)?;
    let next = next_entry(next, pmu_bytes)?;
    let next = next_entry(next, inspect_sec2(controllers.sec2)?)?;
    let region = aligned(next, WPR_ALIGNMENT)?;
    wpr_address
        .checked_add(u64::from(region))
        .ok_or(Error::Placement)?;
    let output = output.get_mut(..region as usize).ok_or(Error::Output)?;
    for byte in output.iter_mut() {
        *byte = core::hint::black_box(0);
    }
    let next = write_graphics(gpccs, FALCON_GPCCS, FIRST_LSB, 0, wpr_address, output)?;
    let next = write_graphics(fecs, FALCON_FECS, next, 1, wpr_address, output)?;
    let pmu = write_pmu_entry(
        controllers.pmu,
        next,
        2,
        wpr_address,
        controllers.pmu_hwcfg,
        output,
    )?;
    write_sec2(
        controllers.sec2,
        pmu.next_offset,
        3,
        wpr_address,
        output,
        Bootstrap {
            lazy: false,
            dma_context: SEC2_UCODE_DMA,
            arguments: Some(sec2_arguments),
        },
    )?;
    crate::le::idx::put_u32_opaque(output, 4 * WPR_HEADER_BYTES, u32::MAX);
    Ok(region)
}

/// Serialize a GP104 Falcon 0 record at the caller's WPR table index and
/// placement cursor. The caller provides the protected GPU base and the
/// Falcon configuration word read from PMU register `0x10a108`.
pub fn write_pmu_entry(
    firmware: PmuFirmware<'_>,
    cursor: u32,
    index: usize,
    protected_base: u64,
    hwcfg: u32,
    output: &mut [u8],
) -> Result<Placement, Error> {
    if firmware.layout.len() != 0x3ac || word(firmware.layout, 8)? != 4 {
        return Err(Error::Firmware);
    }
    let client = monolithic(firmware, FALCON_PMU)?;
    let Client {
        signature,
        loader,
        image_bytes,
        ..
    } = client;
    let arguments = dmem_bytes(hwcfg)
        .checked_sub(ARGUMENT_BYTES as u32)
        .filter(|offset| *offset >= loader.data_size)
        .ok_or(Error::Placement)?;
    let mut entry = Entry::from_loader(
        signature,
        loader,
        image_bytes,
        Policy {
            bootstrap_owner: BootstrapOwner::Seven,
            falcon_3a2: false,
            owner_513: false,
        },
    );
    let placement = entry.place(cursor).map_err(|_| Error::Placement)?;
    if protected_base & 255 != 0
        || protected_base
            .checked_add(u64::from(placement.next_offset))
            .is_none()
    {
        return Err(Error::Placement);
    }
    let header_start = index.checked_mul(WPR_HEADER_BYTES).ok_or(Error::Output)?;
    let header_end = header_start
        .checked_add(WPR_HEADER_BYTES)
        .ok_or(Error::Output)?;
    let lsb = placement.lsb_offset as usize;
    if header_end > lsb || placement.next_offset as usize > output.len() {
        return Err(Error::Output);
    }

    let (headers, records) = output.split_at_mut(lsb);
    entry
        .write_headers(
            &mut headers[header_start..header_end],
            &mut records[..LSB_HEADER_BYTES],
            true,
        )
        .map_err(|_| Error::Output)?;
    let boot_start = placement.bootloader_data_offset as usize;
    entry
        .write_boot_descriptor(
            protected_base,
            0,
            Some(arguments),
            &mut output[boot_start..boot_start + BOOT_DESCRIPTOR_BYTES],
        )
        .map_err(|_| Error::Placement)?;
    let image_start = placement.image_offset as usize;
    for (destination, source) in output[image_start..image_start + firmware.image.len()]
        .iter_mut()
        .zip(firmware.image)
    {
        *destination = core::hint::black_box(*source);
    }
    Ok(placement)
}

#[inline(always)]
fn monolithic(firmware: PmuFirmware<'_>, id: u32) -> Result<Client<'_>, Error> {
    let signature = signed_for(firmware.signature, id)?;
    let loader = Loader::parse(firmware.layout).map_err(|_| Error::Firmware)?;
    let image_bytes = u32::try_from(firmware.image.len()).map_err(|_| Error::Firmware)?;
    let app_end = loader
        .app_start
        .checked_add(loader.app_size)
        .ok_or(Error::Firmware)?;
    let code_end = loader
        .code_offset
        .checked_add(loader.code_size)
        .ok_or(Error::Firmware)?;
    let data_end = loader
        .data_offset
        .checked_add(loader.data_size)
        .ok_or(Error::Firmware)?;
    if app_end != image_bytes
        || (loader.app_start | loader.code_offset | loader.data_offset | image_bytes) & 255 != 0
        || loader.bootloader_size == 0
        || loader.bootloader_size > loader.app_start
        || loader.code_size == 0
        || loader.data_size == 0
        || code_end > loader.data_offset
        || data_end > loader.app_size
    {
        return Err(Error::Firmware);
    }
    Ok(Client {
        signature,
        loader,
        image_bytes,
        parts: [firmware.image, &[], &[]],
    })
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    fn sig_for(falcon_id: u32, version: u32) -> [u8; 192] {
        let mut sig = [0u8; 192];
        sig[72..76].copy_from_slice(&falcon_id.to_le_bytes());
        sig[76..80].copy_from_slice(&1u32.to_le_bytes());
        sig[80..84].copy_from_slice(&version.to_le_bytes());
        sig
    }

    fn graphics_fixture(falcon_id: u32, sig: &[u8; 192]) -> ([u8; 64 + 0x100], [u8; 0x100]) {
        let mut bl = [0u8; 64 + 0x100];
        bl[12..16].copy_from_slice(&24u32.to_le_bytes());
        bl[16..20].copy_from_slice(&64u32.to_le_bytes());
        bl[20..24].copy_from_slice(&0x100u32.to_le_bytes());
        bl[24..28].copy_from_slice(&0u32.to_le_bytes());
        bl[36..40].copy_from_slice(&0x100u32.to_le_bytes());
        let _ = (falcon_id, sig);
        (bl, [0x22u8; 0x100])
    }

    #[test]
    fn sec2_rejects_empty_bootloader_app_and_code() {
        let mut desc = [0u8; 132];
        desc[0..4].copy_from_slice(&132u32.to_le_bytes());
        desc[96..100].copy_from_slice(&0x100u32.to_le_bytes());
        desc[100..104].copy_from_slice(&0x200u32.to_le_bytes());
        desc[120..124].copy_from_slice(&0x100u32.to_le_bytes());
        desc[124..128].copy_from_slice(&0x100u32.to_le_bytes());
        desc[128..132].copy_from_slice(&0x100u32.to_le_bytes());
        let sig = sig_for(FALCON_SEC2, 2);
        let image = vec![0u8; 0x300];
        assert!(matches!(
            sec2(Sec2Firmware {
                descriptor: &desc,
                image: &image,
                signature: &sig
            }),
            Err(Error::Firmware)
        ));
        desc[84..88].copy_from_slice(&0x100u32.to_le_bytes());
        desc[120..124].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            sec2(Sec2Firmware {
                descriptor: &desc,
                image: &image,
                signature: &sig
            }),
            Err(Error::Firmware)
        ));
    }

    #[test]
    fn compose_with_pmu_writes_four_clients_and_terminator() {
        let fecs_sig = sig_for(FALCON_FECS, 2);
        let gpccs_sig = sig_for(FALCON_GPCCS, 2);
        let pmu_sig = sig_for(FALCON_PMU, 2);
        let sec2_sig = sig_for(FALCON_SEC2, 2);
        let (fecs_bl, fecs_code) = graphics_fixture(FALCON_FECS, &fecs_sig);
        let (gpccs_bl, gpccs_code) = graphics_fixture(FALCON_GPCCS, &gpccs_sig);

        let mut pmu_layout = vec![0u8; 0x3ac];
        pmu_layout[8..12].copy_from_slice(&4u32.to_le_bytes());
        pmu_layout[0x58..0x5c].copy_from_slice(&0x100u32.to_le_bytes()); // bl_sz
        pmu_layout[0x5c..0x60].copy_from_slice(&0u32.to_le_bytes()); // bl_imem
        pmu_layout[0x64..0x68].copy_from_slice(&0x100u32.to_le_bytes()); // app_start
        pmu_layout[0x68..0x6c].copy_from_slice(&0x200u32.to_le_bytes()); // app_size
        pmu_layout[0x70..0x74].copy_from_slice(&0x100u32.to_le_bytes()); // app_entry
        pmu_layout[0x78..0x7c].copy_from_slice(&0u32.to_le_bytes()); // code_off
        pmu_layout[0x7c..0x80].copy_from_slice(&0x100u32.to_le_bytes()); // code_sz
        pmu_layout[0x80..0x84].copy_from_slice(&0x100u32.to_le_bytes()); // data_off
        pmu_layout[0x84..0x88].copy_from_slice(&0x100u32.to_le_bytes()); // data_sz
        let pmu_image = vec![0x33u8; 0x300];

        let mut sec2_desc = [0u8; 132];
        sec2_desc[0..4].copy_from_slice(&132u32.to_le_bytes());
        sec2_desc[84..88].copy_from_slice(&0x100u32.to_le_bytes());
        sec2_desc[96..100].copy_from_slice(&0x100u32.to_le_bytes());
        sec2_desc[100..104].copy_from_slice(&0x200u32.to_le_bytes());
        sec2_desc[120..124].copy_from_slice(&0x100u32.to_le_bytes());
        sec2_desc[124..128].copy_from_slice(&0x100u32.to_le_bytes());
        sec2_desc[128..132].copy_from_slice(&0x100u32.to_le_bytes());
        let sec2_image = vec![0x44u8; 0x300];

        let mut output = vec![0xffu8; WPR_ALIGNMENT as usize];
        let region = compose_with_pmu(
            GraphicsFirmware {
                bootloader: &fecs_bl,
                instructions: &fecs_code,
                data: &fecs_code,
                signature: &fecs_sig,
            },
            GraphicsFirmware {
                bootloader: &gpccs_bl,
                instructions: &gpccs_code,
                data: &gpccs_code,
                signature: &gpccs_sig,
            },
            PmuWprClients {
                pmu: PmuFirmware {
                    layout: &pmu_layout,
                    image: &pmu_image,
                    signature: &pmu_sig,
                },
                sec2: Sec2Firmware {
                    descriptor: &sec2_desc,
                    image: &sec2_image,
                    signature: &sec2_sig,
                },
                pmu_hwcfg: 0x400e_0100,
                sec2_hwcfg: 0x400e_0100,
            },
            0x1_0000_0000,
            &mut output,
        )
        .unwrap();
        assert_eq!(region, WPR_ALIGNMENT);
        assert_eq!(
            u32::from_le_bytes(output[0..4].try_into().unwrap()),
            FALCON_GPCCS
        );
        assert_eq!(
            u32::from_le_bytes(output[24..28].try_into().unwrap()),
            FALCON_FECS
        );
        assert_eq!(
            u32::from_le_bytes(output[48..52].try_into().unwrap()),
            FALCON_PMU
        );
        assert_eq!(
            u32::from_le_bytes(output[72..76].try_into().unwrap()),
            FALCON_SEC2
        );
        assert_eq!(
            u32::from_le_bytes(output[96..100].try_into().unwrap()),
            u32::MAX
        );
    }
}
