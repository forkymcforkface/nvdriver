extern crate std;
use super::*;
use crate::gpu::acr_load::tests::{
    composed_image, firmware, BOOT0, PRIMARY, REGION_BYTES, SHADOW, TRACED,
};
use crate::gpu::acr_load::{
    gv100_sec2, load, scratch_bytes, AfterInputs, LoadInputs, Properties, Regions, RunInputs,
    Sec2State, REGION_ALIGNMENT, TAG_HS_IMAGE,
};
use crate::gpu::firmware_pack::Pack;
use crate::gpu::firmware_unpack::Workspace;
use crate::gpu::nvdec_hs_run::GpuFlags;
use crate::mmu::bar2_setup::{Inputs, Wait};
use std::{boxed::Box, string::String, vec, vec::Vec};

/// Kind (c copy in, l copy out, z fill, s stores, r read), BAR2 offset, bytes.
type Extent = (char, u32, u32);

fn push(list: &mut Vec<Extent>, kind: char, offset: u32, bytes: u32) {
    if let Some(last) = list.last_mut() {
        if matches!(kind, 'c' | 's') && last.0 == kind && last.1 + last.2 == offset {
            last.2 += bytes;
            return;
        }
    }
    list.push((kind, offset, bytes));
}

/// Follows the BAR0 transcript access by access and records BAR2 extents.
/// Between the request for the copy buffer and the allocation of the HS
/// image the accesses are the CPU shadow copy, which the traced driver did
/// with its copy engine: they are collected apart.
struct Script {
    lines: Vec<(bool, u32, u32)>,
    position: usize,
    apart: bool,
    bar2: Vec<Extent>,
    copy: Vec<Extent>,
    copy_registers: usize,
    addresses: Vec<u64>,
    levels: Vec<u64>,
    released: Vec<u64>,
}
impl Script {
    fn extent(&mut self, kind: char, offset: u32, bytes: u32) {
        push(
            if self.apart {
                &mut self.copy
            } else {
                &mut self.bar2
            },
            kind,
            offset,
            bytes,
        );
    }
    fn next(&mut self, write: bool, offset: u32) -> u32 {
        let (expected_write, expected, value) = self.lines[self.position];
        assert!(
            expected_write == write && expected == offset,
            "access {}: {} {offset:x}, transcript has {} {expected:x}",
            self.position,
            if write { "write" } else { "read" },
            if expected_write { "write" } else { "read" },
        );
        self.position += 1;
        value
    }
}
impl bar2_setup::Io for Script {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        if self.apart {
            assert_eq!(offset, 0x10_0c80);
            self.copy_registers += 1;
            return Ok(0x20_8001);
        }
        Ok(self.next(false, offset))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if self.apart {
            self.copy_registers += 1;
            return Ok(());
        }
        let expected = self.next(true, offset);
        assert_eq!(value, expected, "write {offset:x} at {}", self.position - 1);
        Ok(())
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.extent('r', offset, 4);
        Ok(0)
    }
    fn bar2_write32(&mut self, offset: u32, _: u32) -> Result<(), NvStatus> {
        self.extent('s', offset, 4);
        Ok(())
    }
    fn write_combine_flush(&mut self) {}
    fn timeout_start(&mut self, _: Wait) -> Result<(), NvStatus> {
        Ok(())
    }
    fn timeout_check(&mut self, _: Wait) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn l2_invalidate_evict(&mut self, _: u32) -> Result<(), NvStatus> {
        panic!()
    }
}
impl Io for Script {
    type Timeout = ();
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        self.extent('c', offset, bytes.len() as u32);
        Ok(())
    }
    fn bar2_copy_from(&mut self, offset: u32, bytes: &mut [u8]) -> Result<(), NvStatus> {
        self.extent('l', offset, bytes.len() as u32);
        Ok(())
    }
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus> {
        assert_eq!(value, 0);
        self.extent('z', offset, bytes);
        Ok(())
    }
    fn bar2_write64(&mut self, offset: u32, _: u64) -> Result<(), NvStatus> {
        self.extent('s', offset, 8);
        Ok(())
    }
    fn allocate(
        &mut self,
        _: DescriptorRequest,
        tag: u32,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        if tag == TAG_HS_IMAGE {
            self.apart = false;
        }
        Ok(Ok(self.addresses.remove(0)))
    }
    fn allocate_level(&mut self, _: u32) -> Result<Result<u64, NvStatus>, NvStatus> {
        Ok(Ok(self.levels.remove(0)))
    }
    fn release(&mut self, address: u64, _: u64) -> Result<(), NvStatus> {
        self.released.push(address);
        Ok(())
    }
    fn copy_buffer(&mut self, _: u64) -> Result<bool, NvStatus> {
        self.apart = true;
        Ok(true)
    }
    fn delay_us(&mut self, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn falcon_timeout_start(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn falcon_timeout_check(&mut self, _: &mut (), _: u32) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    /// SEC2 is an engine the FIFO maps to PMC enable bit 14.
    fn fifo_lookup(
        &mut self,
        from: u32,
        _: u32,
        to: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        Ok(Ok(match (from, to) {
            (0, 8) => 0x2f,
            (8, 6) => 14,
            other => panic!("{other:?}"),
        }))
    }
    fn gpu_section(&mut self, _: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    /// Transcript line 141023: the one register this service reads.
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        self.next(false, 0x13_73a0);
        Ok(false)
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
    fn vbios_slot_238(&mut self, _: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn vbios_slot_240(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        panic!()
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
    fn pmu_slot_2f8_status(&mut self, _: NvStatus) -> Result<(), NvStatus> {
        panic!()
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

fn transcript(first: usize, last: usize, text: &str) -> Vec<(bool, u32, u32)> {
    text.lines()
        .skip(first - 1)
        .take(last - first + 1)
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            (
                fields[0] == "W",
                u32::from_str_radix(fields[1], 16).unwrap(),
                u32::from_str_radix(fields[2].trim_start_matches("0x"), 16).unwrap(),
            )
        })
        .collect()
}

/// The BAR2 accesses of `lines` in the run-length extract.
fn extents(lines: &[&str]) -> Vec<Extent> {
    let mut out = Vec::new();
    for line in lines {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let hex = |text: &str| u32::from_str_radix(text, 16).unwrap();
        match fields[0] {
            "U" | "Z" => {
                assert_eq!(fields[1], "2");
                let kind = if fields[0] == "U" { 'c' } else { 'z' };
                push(&mut out, kind, hex(fields[2]), fields[3].parse().unwrap());
            }
            "E" => {
                assert_eq!(fields[4], "2");
                let kind = if fields[2] == "W" { 's' } else { 'r' };
                push(&mut out, kind, hex(fields[5]), fields[3].parse().unwrap());
            }
            other => panic!("{other}"),
        }
    }
    out
}

#[test]
#[ignore = "requires the GV100 firmware container, the V100 BAR0 transcript and the BAR2 extract"]
fn physical_transcript_is_reproduced_from_the_container() {
    let read = |name: &str| {
        std::fs::read_to_string(std::env::var_os(name).unwrap_or_else(|| panic!("{name}"))).unwrap()
    };
    let bar0 = read("NV_RS_B3_BAR0_TRANSCRIPT");
    let bar12 = read("NV_RS_B3_BAR12_EXTRACT");
    let firmware = firmware();
    let pack = Pack::parse(&firmware.bytes).unwrap();
    let mut workspace = Box::new(Workspace::new());
    let (image, composed) = composed_image(&pack, &mut workspace, &TRACED);
    // Lines 140591-140620: the image write and the two reads of the image
    // preparation. Lines 140621-141012 are the early FIFO load and the
    // copy-engine channel of the traced shadow copy. Lines 141013-147277:
    // the image upload, the SEC2 run and the checks.
    let mut lines = transcript(140_591, 140_620, &bar0);
    lines.extend(transcript(141_013, 147_277, &bar0));
    let total = lines.len();
    let mut script = Script {
        lines,
        position: 0,
        apart: false,
        bar2: Vec::new(),
        copy: Vec::new(),
        copy_registers: 0,
        // The image; the instance block (0x87054 = 0x407fdf78, line 141146).
        addresses: vec![0x7_fdf7_9000, 0x7_fdf7_8000],
        // The root (0x100cb8 = 0x7fdf770, line 141133); the lower levels are
        // not in the transcript.
        levels: vec![
            0x7_fdf7_7000,
            0x7_fdf7_6000,
            0x7_fdf7_5000,
            0x7_fdf7_4000,
            0x7_fdf7_3000,
        ],
        released: Vec::new(),
    };
    let plan = Plan::new(Inputs {
        visible_limit: 0x1ff_ffff,
        hidden_base: 0x200_0000,
        hidden_limit: 0xa09_0fff,
        rm_aperture_limit: 0xff_ffff,
        reserved_base: 0x7_fffa_0000,
        default_window: 0x7_fff0_0000,
        flush_page: 0x7_fdf7_f000,
        verify_page: 0x7_fdf7_e000,
    })
    .unwrap();
    let mut services = Bar2Services::new(&mut script, &plan, 0x2000);
    let primary = services.adopt(u64::from(REGION_BYTES), PRIMARY).unwrap();
    let shadow = services.adopt(u64::from(REGION_BYTES), SHADOW).unwrap();
    let regions = Regions {
        primary: (primary, PRIMARY),
        shadow: Some((shadow, SHADOW)),
        backup: None,
        bytes: REGION_BYTES,
        alignment: REGION_ALIGNMENT,
        masks: [0xc, 0xc],
        clients: 2,
        request_id: 1,
        request_mapped: true,
    };
    let mut falcon = gv100_sec2(BOOT0);
    let mut state = Sec2State::default();
    let mut scratch = vec![0u8; scratch_bytes(&pack).unwrap()];
    let mut buffer = vec![0u8; REGION_BYTES as usize];
    let status = load(
        &mut services,
        &pack,
        &mut workspace,
        &mut scratch,
        &mut buffer,
        &mut falcon,
        &mut state,
        &LoadInputs {
            regions: &regions,
            image: &image,
            composed: &composed,
            used: &TRACED,
            run: RunInputs {
                properties: Properties::GV100_CPU_COPY,
                gpu: GpuFlags {
                    byte_915: true,
                    ..GpuFlags::default()
                },
                mc_present: true,
                gpu_91c: false,
                gpu_997: false,
                gpu_1e70_108: true,
                lpwr_234: false,
                instance_space: 2,
                // Transcript lines 141161-141163.
                stale: [0, 0x482c_0008, 0xffff_8c8f],
                max_imem_words: 0x4000,
            },
            after: AfterInputs {
                acr_382: true,
                memory_8cef: false,
                store: Some(0x7_fdfa_0000),
                max_index_writes: 8,
            },
            skip_memory_1058: false,
        },
    );
    assert_eq!(status, Ok(NvStatus::OK));
    assert_eq!(script.position, total, "every transcript line was consumed");
    assert_eq!(state, Sec2State::default());
    // The page table, the directories upwards, the root, the instance block
    // and the image were released, in the order of the original functions.
    assert_eq!(
        script.released,
        [
            0x7_fdf7_3000,
            0x7_fdf7_4000,
            0x7_fdf7_5000,
            0x7_fdf7_6000,
            0x7_fdf7_7000,
            0x7_fdf7_8000,
            0x7_fdf7_9000
        ]
    );

    // BAR2: the image write, then everything from the upload of the HS image
    // to the end of the address space.
    let rle: Vec<&str> = bar12.lines().collect();
    let find = |prefix: &str| {
        rle.iter()
            .position(|line| line.starts_with(prefix))
            .unwrap()
    };
    let write = find("U 2 fae010 1792 ");
    let write_end = find("U 2 fae010 1792 32649868") + 2;
    let upload = find("U 2 2000 18176 ") - 2;
    let end = find("U 2 fae010 8 32935218");
    let mut expected = extents(&rle[write..=write_end]);
    expected.extend(extents(&rle[upload..end]));
    let position = script
        .bar2
        .iter()
        .zip(&expected)
        .position(|(a, e)| a != e)
        .unwrap_or(script.bar2.len().min(expected.len()));
    assert!(
        script.bar2 == expected,
        "BAR2 access {position}: {:x?} instead of {:x?}",
        script.bar2.get(position),
        expected.get(position)
    );
    // The declared deviation: the CPU shadow copy through two mappings.
    let entries = REGION_BYTES / 0x1000 * 8;
    let mapping = |kind: char| {
        [
            ('c', 0xfa_e010, entries),
            ('r', 0xfa_9000, 4),
            (kind, 0x2000, REGION_BYTES),
            ('c', 0xfa_e010, entries),
            ('r', 0xfa_9000, 4),
        ]
    };
    let copy: Vec<Extent> = mapping('l').into_iter().chain(mapping('c')).collect();
    assert_eq!(script.copy, copy);
    // Four BAR-space invalidates of five accesses each.
    assert_eq!(script.copy_registers, 20);
    let summary: String = std::format!("{total} BAR0 accesses, {} BAR2 extents", script.bar2.len());
    std::println!("{summary}");
}

/// The events of one row of the Falcon address-space oracle, consumed access
/// by access. Mapping placement (v, u, d), phase markers (P), timeout starts
/// of other functions (T) and the Falcon register fixture (fr, fw) are
/// fixture events and are skipped.
struct Replay<'a> {
    tokens: Vec<&'a str>,
    position: usize,
    name: &'a str,
    plan: &'a Plan,
    /// BAR2 page number to framebuffer page, from the entries this module
    /// writes into the BAR2 page table.
    pages: std::collections::BTreeMap<u64, u64>,
}
impl<'a> Replay<'a> {
    fn new(name: &'a str, events: &'a str, plan: &'a Plan) -> Self {
        Self {
            tokens: events
                .split_whitespace()
                .filter(|token| {
                    !(matches!(token.as_bytes()[0], b'v' | b'u' | b'd' | b'P' | b'T')
                        || token.starts_with("fr:")
                        || token.starts_with("fw:"))
                })
                .collect(),
            position: 0,
            name,
            plan,
            pages: std::collections::BTreeMap::new(),
        }
    }
    fn expect(&mut self, token: &str) {
        let recorded = self
            .tokens
            .get(self.position)
            .unwrap_or_else(|| panic!("{}: {token} after the recorded end", self.name));
        assert_eq!(*recorded, token, "{} event {}", self.name, self.position);
        self.position += 1;
    }
    fn read(&mut self, prefix: &str) -> u64 {
        let recorded = self
            .tokens
            .get(self.position)
            .unwrap_or_else(|| panic!("{}: {prefix} after the recorded end", self.name));
        let value = recorded.strip_prefix(prefix).unwrap_or_else(|| {
            panic!(
                "{} event {}: {recorded} is not {prefix}",
                self.name, self.position
            )
        });
        self.position += 1;
        u64::from_str_radix(value, 16).unwrap()
    }
    /// The framebuffer address behind a BAR2 offset: the page levels of the
    /// BAR2 space sit at its top, the flush page below them, and everything
    /// else is what the entries written so far say.
    fn physical(&self, offset: u32) -> u64 {
        let offset = u64::from(offset);
        if offset >= self.plan.page_levels_va() {
            self.plan.page_directory() + (offset - self.plan.page_levels_va())
        } else if offset & !0xfff == self.plan.flush_va() {
            self.plan.inputs().flush_page + (offset & 0xfff)
        } else {
            let page = self
                .pages
                .get(&(offset >> 12))
                .unwrap_or_else(|| panic!("{}: BAR2 offset {offset:x} is not mapped", self.name));
            page + (offset & 0xfff)
        }
    }
}
impl bar2_setup::Io for Replay<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Ok(self.read(&std::format!("r:{offset:x}:")) as u32)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.expect(&std::format!("w:{offset:x}:{value:x}"));
        Ok(())
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let physical = self.physical(offset);
        Ok(self.read(&std::format!("L4:{offset:x}:{physical:x}:")) as u32)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        let physical = self.physical(offset);
        self.expect(&std::format!("S4:{offset:x}:{physical:x}:{value:x}"));
        Ok(())
    }
    fn write_combine_flush(&mut self) {
        self.expect("f");
    }
    fn timeout_start(&mut self, wait: Wait) -> Result<(), NvStatus> {
        match wait {
            Wait::Flush => {
                self.expect("tr");
                self.expect("ts:0");
            }
            Wait::InvalidateQueue => self.expect("ts:105"),
            Wait::Bind | Wait::InvalidateAck => unreachable!(),
        }
        Ok(())
    }
    fn timeout_check(&mut self, wait: Wait) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus(
            self.read(&std::format!("tc:{:x}:", wait.line())) as u32
        ))
    }
    fn l2_invalidate_evict(&mut self, _: u32) -> Result<(), NvStatus> {
        panic!()
    }
}
impl Io for Replay<'_> {
    type Timeout = ();
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        let physical = self.physical(offset);
        let hex: String = bytes
            .iter()
            .map(|byte| std::format!("{byte:02x}"))
            .collect();
        self.expect(&std::format!("C:{offset:x}:{physical:x}:{hex}"));
        // Entries of the BAR2 page table decide what later offsets reach.
        let tables = self.plan.page_tables();
        if physical >= tables {
            for (index, entry) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let entry = u64::from_le_bytes(*entry);
                let page = (physical - tables) / 8 + index as u64;
                if entry & 1 != 0 {
                    self.pages.insert(page, (entry >> 8) << 12);
                } else {
                    self.pages.remove(&page);
                }
            }
        }
        Ok(())
    }
    fn bar2_copy_from(&mut self, _: u32, _: &mut [u8]) -> Result<(), NvStatus> {
        panic!()
    }
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus> {
        let physical = self.physical(offset);
        self.expect(&std::format!(
            "Z:{offset:x}:{physical:x}:{bytes:x}:{value:x}"
        ));
        Ok(())
    }
    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus> {
        let physical = self.physical(offset);
        self.expect(&std::format!("S8:{offset:x}:{physical:x}:{value:x}"));
        Ok(())
    }
    fn allocate(
        &mut self,
        _: DescriptorRequest,
        tag: u32,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        Ok(Ok(self.read(&std::format!("a:{tag:x}:"))))
    }
    /// The walker's level allocation tags its request 0xb0.
    fn allocate_level(&mut self, _: u32) -> Result<Result<u64, NvStatus>, NvStatus> {
        Ok(Ok(self.read("a:b0:")))
    }
    fn release(&mut self, address: u64, bytes: u64) -> Result<(), NvStatus> {
        assert_eq!(bytes, 0x1000);
        self.expect(&std::format!("x:{address:x}"));
        Ok(())
    }
    fn copy_buffer(&mut self, _: u64) -> Result<bool, NvStatus> {
        panic!()
    }
    fn delay_us(&mut self, _: u32) -> Result<(), NvStatus> {
        panic!()
    }
    fn falcon_timeout_start(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        panic!()
    }
    fn falcon_timeout_check(&mut self, _: &mut (), _: u32) -> Result<NvStatus, NvStatus> {
        panic!()
    }
    fn fifo_lookup(&mut self, _: u32, _: u32, _: u32) -> Result<Result<u32, NvStatus>, NvStatus> {
        panic!()
    }
    fn gpu_section(&mut self, _: bool) -> Result<(), NvStatus> {
        panic!()
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        panic!()
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
    fn vbios_slot_238(&mut self, _: u32) -> Result<u32, NvStatus> {
        panic!()
    }
    fn vbios_slot_240(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        panic!()
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        panic!()
    }
    fn pmu_slot_2f8_status(&mut self, _: NvStatus) -> Result<(), NvStatus> {
        panic!()
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        panic!()
    }
}

/// Every store, fill, copy, flush, register access, allocation and release
/// of the Falcon address space, with BAR2 offset, framebuffer address and
/// bytes, against the original functions executed by
/// tools/check_gpu_falcon_vaspace_binary.py. The services are called in the
/// order of `acr_load`'s launch (Falcon+260, +270, +268).
#[test]
#[ignore = "requires the original Falcon address-space oracle"]
fn compare_original_falcon_vaspace() {
    use crate::gpu::acr_load::{
        Services, FALCON_VA_FLAGS, FALCON_VA_LIMIT, FALCON_VA_START, SPACE_FRAMEBUFFER,
        TAG_INSTANCE,
    };
    let path = std::env::var_os("NV_RS_FALCON_VASPACE_ORACLE").expect("generate the oracle first");
    let fixture = std::fs::read_to_string(path).unwrap();
    // The BAR2 layout of the physical V100, which the harness binds first.
    let plan = Plan::new(Inputs {
        visible_limit: 0x1ff_ffff,
        hidden_base: 0x200_0000,
        hidden_limit: 0xa09_0fff,
        rm_aperture_limit: 0xff_ffff,
        reserved_base: 0x7_fffa_0000,
        default_window: 0x7_fff0_0000,
        flush_page: 0x7_fdf7_f000,
        verify_page: 0x7_fdf7_e000,
    })
    .unwrap();
    let (mut count, mut accesses) = (0, 0usize);
    for line in fixture.lines() {
        let fields: Vec<&str> = line.split(';').collect();
        let [name, inputs, statuses, events] = fields.as_slice() else {
            panic!("malformed Falcon address-space oracle");
        };
        let words = |text: &str| -> Vec<u64> {
            text.split_whitespace()
                .map(|word| u64::from_str_radix(word, 16).unwrap())
                .collect()
        };
        let [image_address, image_bytes, cache, instance_address, _root, _, _, _, _table, bar2_base] =
            words(inputs)[..]
        else {
            panic!("malformed Falcon address-space oracle");
        };
        let [created, mapped, va, flags, removed] = words(statuses)[..] else {
            panic!("malformed Falcon address-space oracle");
        };
        assert_eq!((created, mapped, removed), (0, 0, 0), "{line}");
        let mut replay = Replay::new(name, events, &plan);
        let total = replay.tokens.len();
        let mut services = Bar2Services::new(&mut replay, &plan, bar2_base as u32);
        // The HS runner's image descriptor, then Falcon+98.
        let image = services
            .descriptor_create(DescriptorRequest {
                bytes: (image_bytes + 0xff) & !0xff,
                alignment: 0x100,
                contiguous: true,
                space: SPACE_FRAMEBUFFER,
                cache: cache as u32,
                flags: 0,
            })
            .unwrap()
            .unwrap();
        assert_eq!(
            services.descriptor_allocate(image, TAG_HS_IMAGE),
            Ok(Ok(image_address))
        );
        let instance = services
            .descriptor_create(DescriptorRequest {
                bytes: 0x1000,
                alignment: 0,
                contiguous: true,
                space: SPACE_FRAMEBUFFER,
                cache: 1,
                flags: 0,
            })
            .unwrap()
            .unwrap();
        assert_eq!(
            services.descriptor_allocate(instance, TAG_INSTANCE),
            Ok(Ok(instance_address))
        );
        assert_eq!(services.fill(instance, 0), Ok(NvStatus::OK));
        // Falcon+260.
        assert_eq!(
            services.address_space_create(FALCON_VA_START, FALCON_VA_LIMIT, FALCON_VA_FLAGS),
            Ok(NvStatus::OK)
        );
        assert_eq!(services.address_space_pin(), Ok(NvStatus::OK));
        assert_eq!(services.instance_block_init(instance), Ok(NvStatus::OK));
        // Falcon+270.
        assert_eq!(services.page_size(image), Ok(NvStatus::OK));
        assert_eq!(services.address_space_map(image, flags), Ok(Ok(va)));
        // Falcon+268 and Falcon+a0.
        services.address_space_unmap(va, image).unwrap();
        services.address_space_unpin().unwrap();
        services.address_space_destroy().unwrap();
        services.descriptor_free(instance).unwrap();
        services.descriptor_destroy(instance).unwrap();
        assert_eq!(
            replay.position, total,
            "{name} {inputs}: events left after the teardown"
        );
        count += 1;
        accesses += total;
    }
    assert!(count >= 30);
    std::println!("{count} original Falcon address-space cases, {accesses} events equal");
}
