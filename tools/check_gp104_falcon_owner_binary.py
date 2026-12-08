#!/usr/bin/env python3
"""Execute the original GP104 MSENC owner setup and context-admission instructions."""

import hashlib
import json
import struct

from elftools.elf.elffile import ELFFile
from unicorn import UC_ARCH_X86, UC_MODE_64, Uc
from unicorn.x86_const import (
    UC_X86_REG_RAX,
    UC_X86_REG_RBP,
    UC_X86_REG_RCX,
    UC_X86_REG_RDI,
    UC_X86_REG_RDX,
    UC_X86_REG_RIP,
    UC_X86_REG_RSI,
    UC_X86_REG_RSP,
)

from _binary_path import resolve_580_binary

TEXT, DATA, STACK, STOP = 0x10000000, 0x30000000, 0x40000000, 0x60000000
GPU, ENCODER, FALCON, OWNER, CHANNEL, CLASSES = (
    DATA + offset for offset in (0, 0x8000, 0x9000, 0x10000, 0x11000, 0x12000)
)
ADMISSION = "_nv028380rm"
INITIALIZE = "_nv046276rm"
ATTACH = "_nv021629rm"
SELECT_PTE = "_nv043743rm"
SUBROUTINES = (
    "_nv028533rm", "_nv028412rm", ATTACH, INITIALIZE, SELECT_PTE, ADMISSION,
)
NO_EFFECT = ("_nv005245rm", "_nv030167rm", "_nv031390rm", "_nv047869rm", "_nv046745rm")
artifact = resolve_580_binary()
uc = Uc(UC_ARCH_X86, UC_MODE_64)

with artifact.open("rb") as stream:
    image = ELFFile(stream)
    symbols = list(image.get_section_by_name(".symtab").iter_symbols())
    by_name = {symbol.name: symbol for symbol in symbols}
    code = bytearray(image.get_section_by_name(".text").data())
    code_section = image.get_section_index(".text")
    ranges = [(by_name[name]["st_value"], by_name[name]["st_size"]) for name in SUBROUTINES]
    for relocation in image.get_section_by_name(".rela.text").iter_relocations():
        offset = relocation["r_offset"]
        if not any(start <= offset < start + size for start, size in ranges):
            continue
        symbol = symbols[relocation["r_info_sym"]]
        kind = relocation["r_info_type"]
        if symbol.name == "__x86_indirect_thunk_rax":
            address = STOP + 0x100
        elif symbol["st_shndx"] == code_section:
            address = TEXT + symbol["st_value"]
        else:
            assert kind == 11, (symbol.name, kind)
            address = DATA + 0x20000 + symbol["st_value"]
        value = address + relocation["r_addend"]
        if kind == 2:
            value -= TEXT + offset
        else:
            assert kind == 11, (symbol.name, kind)
        struct.pack_into("<i", code, offset, value)
    for name in NO_EFFECT:
        offset = by_name[name]["st_value"]
        code[offset:offset + 3] = b"\x31\xc0\xc3"
    uc.mem_map(TEXT, (len(code) + 4095) & ~4095)
    uc.mem_write(TEXT, bytes(code))

uc.mem_map(DATA, 0x30000)
uc.mem_map(STACK, 0x10000)
uc.mem_map(STOP, 4096)
# The kernel supplies this thunk at link time. Preserve its indirect call target.
uc.mem_write(STOP + 0x100, b"\xff\xe0")


def write(address, value, width=8):
    uc.mem_write(address, value.to_bytes(width, "little"))


def read(address, width=8):
    return int.from_bytes(uc.mem_read(address, width), "little")


def call(name, *arguments):
    for register, argument in zip(
        (UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX, UC_X86_REG_RCX), arguments
    ):
        uc.reg_write(register, argument)
    uc.reg_write(UC_X86_REG_RSP, STACK + 0xfff8)
    uc.reg_write(UC_X86_REG_RBP, STACK + 0x8000)
    write(STACK + 0xfff8, STOP)
    uc.emu_start(TEXT + by_name[name]["st_value"], STOP, count=16000)
    assert uc.reg_read(UC_X86_REG_RIP) == STOP, name
    return uc.reg_read(UC_X86_REG_RAX) & 0xffffffff


cases = []
for instance in (0, 1):
    for pte_selector in range(4):
        uc.mem_write(DATA, bytes(0x20000))
        write(OWNER, OWNER + 0x400)
        write(OWNER + 0x450, TEXT + by_name["_nv030167rm"]["st_value"])
        write(OWNER + 0x18, FALCON)
        write(ENCODER + 0x1a0, OWNER)
        write(ENCODER + 0x210, TEXT + by_name["_nv030167rm"]["st_value"])
        write(ENCODER + 0x304, instance, 4)
        write(GPU + 0x5308, pte_selector << 22, 4)
        assert call(ATTACH, FALCON, OWNER) == 0
        assert call(INITIALIZE, GPU, ENCODER) == 0
        values = {offset: read(FALCON + offset, width) for offset, width in (
            (0x564, 4), (0x568, 4), (0x56c, 4), (0x570, 4), (0x57c, 4),
            (0x581, 1), (0x5d8, 8), (0x5e0, 8), (0x5e8, 4), (0x5ec, 4),
        )}
        pte_symbol = ("_nv000009rm", "_nv000010rm", "_nv000010rm", "_nv000008rm")[pte_selector]
        assert values == {
            0x564: 0xfff2, 0x568: 0xfff2, 0x56c: 0x1000, 0x570: 0x40000,
            0x57c: 0x26 + instance, 0x581: 1, 0x5d8: OWNER,
            0x5e0: DATA + 0x20000 + by_name[pte_symbol]["st_value"],
            0x5e8: (1, 0, 1, 2)[pte_selector], 0x5ec: 0xe97b6c00 | instance,
        }
        values[0x5d8] = "attached owner"
        values[0x5e0] = pte_symbol
        cases.append({"instance": instance, "pte_selector": pte_selector,
                      "fields": {hex(key): value for key, value in values.items()}})

assert call(ADMISSION, GPU, FALCON, 0, 0xc2b7) == 0x21
assert call(ADMISSION, GPU, FALCON, CHANNEL, 0xc2b7) == 0x31
write(FALCON + 0x5f8, 1, 4)
write(FALCON + 0x600, CLASSES)
write(CLASSES, 0xc2b7, 4)
# Existing context flag bypasses the hardware memory setup in this probe.
write(CHANNEL + 0x3a0, 1, 1)
assert call(ADMISSION, GPU, FALCON, CHANNEL, 0xc2b7) == 0
assert call(ADMISSION, GPU, FALCON, CHANNEL, 0xc3b7) == 0x31
write(FALCON + 0x581, 0, 1)
assert call(ADMISSION, GPU, FALCON, CHANNEL, 0xc2b7) == 0x40
write(FALCON + 0x5d8, 0)
assert call(ADMISSION, GPU, FALCON, CHANNEL, 0xc2b7) == 0x40

with artifact.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()

print(json.dumps({
    "passed": True,
    "artifact_sha256": digest,
    "original_functions": SUBROUTINES,
    "mocked_leaves": NO_EFFECT,
    "cases": cases,
    "admission_cases": 6,
    "scope": "Owner setup and admission only. The class array is fixture-supplied and no GPU "
             "context is allocated, published or released.",
}, indent=2))
