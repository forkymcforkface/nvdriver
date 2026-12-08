use nv_rs_core::gpu::gp107_acr::{AcrFirmware, Error};
use nv_rs_core::gpu::gp107_wpr::{self, GraphicsFirmware, Sec2Firmware};
use std::path::PathBuf;

fn firmware(name: &str) -> Vec<u8> {
    let root = std::env::var_os("NV_RS_FIRMWARE_ROOT")
        .map_or_else(|| PathBuf::from("/lib/firmware"), PathBuf::from);
    let path = root.join("nvidia/gp104").join(format!("{name}.bin"));
    std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

fn graphics(assets: &[Vec<u8>; 4]) -> GraphicsFirmware<'_> {
    GraphicsFirmware {
        bootloader: &assets[0],
        instructions: &assets[1],
        data: &assets[2],
        signature: &assets[3],
    }
}

fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

#[test]
#[ignore = "requires the pinned GP104 Linux firmware"]
fn gp104_firmware_builds_the_signed_shadow_image() {
    let fecs = ["gr/fecs_bl", "gr/fecs_inst", "gr/fecs_data", "gr/fecs_sig"].map(firmware);
    let gpccs = [
        "gr/gpccs_bl",
        "gr/gpccs_inst",
        "gr/gpccs_data",
        "gr/gpccs_sig",
    ]
    .map(firmware);
    let sec2 = ["sec2/desc-1", "sec2/image-1", "sec2/sig-1"].map(firmware);
    let mut shadow = vec![0; 0x40000];
    let size = gp107_wpr::compose(
        graphics(&fecs),
        graphics(&gpccs),
        Sec2Firmware {
            descriptor: &sec2[0],
            image: &sec2[1],
            signature: &sec2[2],
        },
        0xf8000000,
        &mut shadow,
    )
    .unwrap();
    assert_eq!(size, 0x40000);
    assert_eq!(
        [0, 24, 48, 72].map(|offset| word(&shadow, offset)),
        [2, 3, 7, u32::MAX]
    );
    for (index, assets) in [&fecs, &gpccs].into_iter().enumerate() {
        let header = word(&shadow, index * 24 + 4) as usize;
        assert_eq!(&shadow[header..header + assets[3].len()], assets[3]);
    }
}

#[test]
#[ignore = "requires the pinned GP104 Linux firmware"]
fn gp104_acr_load_and_unload_images_prepare_for_boot() {
    let load_blob = firmware("acr/ucode_load");
    let load_boot = firmware("acr/bl");
    let load = AcrFirmware::parse(&load_blob, &load_boot).unwrap();
    let mut image = vec![0; load.image_size()];
    load.prepare_load(0xf7fc0000, 0xf8000000, 0x40000, false, &mut image)
        .unwrap();
    let dmem = load.dmem().start as usize;
    assert_eq!(word(&image, dmem + 0x220), 0xf80000);
    assert_eq!(word(&image, dmem + 0x224), 0xf80400);
    assert_eq!(word(&image, dmem + 0x238), 0xf7fc00);
    let mut descriptor = vec![0; load.boot_descriptor_bytes()];
    load.boot_descriptor(0x10000, &mut descriptor).unwrap();
    assert_eq!(
        load.boot_descriptor(0x10001, &mut descriptor),
        Err(Error::Placement)
    );

    let unload_blob = firmware("acr/ucode_unload");
    let unload_boot = firmware("acr/unload_bl");
    let unload = AcrFirmware::parse(&unload_blob, &unload_boot).unwrap();
    let mut image = vec![0; unload.image_size()];
    unload.prepare_unload(false, &mut image).unwrap();
    assert_eq!(
        unload.prepare_unload(false, &mut image[..64]),
        Err(Error::Output)
    );
}
