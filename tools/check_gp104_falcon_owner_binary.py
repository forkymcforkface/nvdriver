#!/usr/bin/env python3
"""Execute the original GP104 MSENC owner setup and context-admission instructions."""

import hashlib
import json
import struct

from elftools.elf.elffile import ELFFile
from unicorn import UC_ARCH_X86, UC_HOOK_CODE, UC_MODE_64, Uc, UcError
from unicorn.x86_const import (
    UC_X86_REG_RAX,
    UC_X86_REG_RBP,
    UC_X86_REG_RCX,
    UC_X86_REG_RDI,
    UC_X86_REG_RDX,
    UC_X86_REG_RIP,
    UC_X86_REG_R8,
    UC_X86_REG_R9,
    UC_X86_REG_RSI,
    UC_X86_REG_RSP,
)

from _binary_path import resolve_580_binary

TEXT, DATA, STACK, STOP = 0x10000000, 0x30000000, 0x40000000, 0x60000000
GPU, ENCODER, FALCON, OWNER, CHANNEL, CLASSES = (
    DATA + offset for offset in (0, 0x8000, 0x9000, 0x10000, 0x11000, 0x12000)
)
ADMISSION = "_nv028380rm"
RELEASE = "_nv028474rm"
MAP_VAS = "_nv026112rm"
LOOKUP_INSTANCE = "_nv059830rm"
TRANSACTION_SERVICES = {
    "_nv039860rm": "lookup",
    "_nv043694rm": "describe",
    "_nv043753rm": "attach_gpu",
    "_nv043692rm": "allocate",
    "_nv043739rm": "map_cpu",
    "_nv043773rm": "unmap_cpu",
    "_nv040021rm": "record",
    "_nv040013rm": "map_gpu",
    "_nv040025rm": "detach",
    "_nv043704rm": "free",
    "_nv043699rm": "destroy",
}
DESCRIPTOR, CPU_MAPPING = DATA + 0x13000, DATA + 0x15000
GROUP_PARENT, GROUP_CONTEXT, VTABLE = DATA + 0x16000, DATA + 0x17000, DATA + 0x18000
GROUP_POLICY = STOP + 0x120
INITIALIZE = "_nv046276rm"
ATTACH = "_nv021629rm"
SELECT_PTE = "_nv043743rm"
SUBROUTINES = (
    "_nv028533rm", "_nv028412rm", ATTACH, INITIALIZE, SELECT_PTE, ADMISSION, RELEASE, "_nv021732rm", MAP_VAS, LOOKUP_INSTANCE,
)
NO_EFFECT = ( "_nv030167rm", "_nv031390rm", "_nv047869rm", "_nv046745rm", "_nv046747rm", "_nv047868rm")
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
    va_services = {
        "_nv031478rm": "device iteration",
        "_nv043717rm": "subdevice descriptor",
        "_nv043720rm": "physical page size",
        "_nv043721rm": "physical address",
        "_nv043928rm": "mapping format",
    }
    for name in (*NO_EFFECT, *TRANSACTION_SERVICES, *va_services):
        offset = by_name[name]["st_value"]
        code[offset:offset + 3] = b"\x31\xc0\xc3"
    service_at = {TEXT + by_name[name]["st_value"]: service
                  for name, service in TRANSACTION_SERVICES.items()}
    va_service_at = {TEXT + by_name[name]["st_value"]: service
                     for name, service in va_services.items()}
    cast_offset = by_name["_nv005245rm"]["st_value"]
    code[cast_offset:cast_offset + 4] = b"\x48\x89\xf8\xc3"
    uc.mem_map(TEXT, (len(code) + 4095) & ~4095)
    uc.mem_write(TEXT, bytes(code))

uc.mem_map(DATA, 0x30000)
uc.mem_map(STACK, 0x10000)
uc.mem_map(STOP, 4096)
# The kernel supplies this thunk at link time. Preserve its indirect call target.
uc.mem_write(STOP + 0x100, b"\xff\xe0")
uc.mem_write(GROUP_POLICY, b"\x31\xc0\xc3")


def write(address, value, width=8):
    uc.mem_write(address, value.to_bytes(width, "little"))


def read(address, width=8):
    return int.from_bytes(uc.mem_read(address, width), "little")


def call(name, *arguments):
    for register, argument in zip(
        (UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX, UC_X86_REG_RCX, UC_X86_REG_R8, UC_X86_REG_R9), arguments
    ):
        uc.reg_write(register, argument)
    uc.reg_write(UC_X86_REG_RSP, STACK + 0xfff8)
    uc.reg_write(UC_X86_REG_RBP, STACK + 0x8000)
    write(STACK + 0xfff8, STOP)
    if len(arguments) > 6:
        uc.reg_write(UC_X86_REG_RSP, STACK + 0xffd8)
        write(STACK + 0xffd8, STOP)
        write(STACK + 0xffe0, arguments[6])
    try:
        uc.emu_start(TEXT + by_name[name]["st_value"], STOP, count=16000)
    except UcError as exc:
        pc = uc.reg_read(UC_X86_REG_RIP)
        raise RuntimeError(f"{name} stopped at text+{pc - TEXT:#x}") from exc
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

# Use CPU-memory stand-ins at allocator/map boundaries and record the original
# sequence, including the order of releasing a partly configured descriptor.
events = []
state = {"context": 0, "fail": None}
arg_registers = (
    UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX, UC_X86_REG_RCX,
    UC_X86_REG_R8, UC_X86_REG_R9,
)


def service(uc, address, _size, operation):
    a, b, c, d, e, f = (uc.reg_read(reg) for reg in arg_registers)
    events.append(operation)
    result = 0x65 if state["fail"] == operation else 0
    if operation == "lookup":
        assert a == GPU and b == GROUP_CONTEXT
        write(c, state["context"])
    elif not result and operation == "describe":
        assert (b, c, d, e, f) == (GPU, 0x1000, 0x100, 1, 0)
        rsp = uc.reg_read(UC_X86_REG_RSP)
        assert (read(rsp + 8), read(rsp + 16)) == (2, 0x2000000)
        write(a, DESCRIPTOR)
    elif operation == "attach_gpu":
        assert (a, b) == (DESCRIPTOR, 0)
    elif operation == "allocate":
        assert a == DESCRIPTOR and b == read(FALCON + 0x5e0)
        assert read(DESCRIPTOR + 0xa0, 4) == 0x9a
    elif operation == "map_cpu":
        assert (a, b, c) == (GPU, DESCRIPTOR, 0)
        result = 0 if result else CPU_MAPPING
    elif operation == "unmap_cpu":
        assert (a, b, c) == (GPU, DESCRIPTOR, 0)
        assert not any(uc.mem_read(CPU_MAPPING, 0x1000))
    elif operation == "record":
        assert (a, b, c) == (GPU, CHANNEL, 0xe97b6c01)
        assert d in (0, DESCRIPTOR)
        if not result or d == 0:
            state["context"] = d
    elif operation in ("map_gpu", "detach"):
        assert (a, b, c) == (GPU, CHANNEL, 0xe97b6c01)
    elif operation in ("free", "destroy"):
        assert a == DESCRIPTOR
    uc.reg_write(UC_X86_REG_RAX, result)
    uc.reg_write(UC_X86_REG_RIP, address + 2)


for address, operation in service_at.items():
    uc.hook_add(UC_HOOK_CODE, service, operation, begin=address, end=address)

write(FALCON + 0x5d8, OWNER)
write(FALCON + 0x581, 1, 1)
write(CHANNEL + 0x3a0, 0, 1)
write(CHANNEL + 0x278, GROUP_PARENT)
write(GROUP_PARENT + 0x138, GROUP_CONTEXT)
write(CHANNEL + 0x250, GROUP_CONTEXT)
write(GROUP_CONTEXT, VTABLE)
write(VTABLE + 0x1a0, GROUP_POLICY)
full_sequence = (
    "lookup", "describe", "attach_gpu", "allocate", "map_cpu", "unmap_cpu", "record", "map_gpu",
)
transactions = {}
for failure in (None, "describe", "attach_gpu", "allocate", "map_cpu", "record", "map_gpu"):
    events.clear()
    state.update(context=0, fail=failure)
    write(FALCON + 0x578, 0, 4)
    uc.mem_write(CPU_MAPPING, bytes([0xa5]) * 0x1000)
    actual = call(ADMISSION, GPU, FALCON, CHANNEL, 0xc2b7)
    expected = 0 if failure is None else 0x1a if failure == "map_cpu" else 0x65
    assert actual == expected, (failure, hex(actual))
    if failure is None:
        assert events == list(full_sequence)
        assert state["context"] == DESCRIPTOR
        assert read(FALCON + 0x578, 4) == 1
    else:
        prefix = full_sequence[:full_sequence.index(failure) + 1]
        tail = () if failure == "describe" else ("free", "destroy")
        if failure == "map_gpu":
            tail = ("record", *tail)
        assert events == list(prefix + tail), (failure, events)
        assert state["context"] == 0
    transactions[failure or "success"] = {"status": actual, "services": events.copy()}

events.clear()
state.update(context=DESCRIPTOR, fail=None)
write(FALCON + 0x578, 1, 4)
assert call(RELEASE, GPU, FALCON, CHANNEL) == 0
assert events == ["lookup", "detach", "record", "free", "destroy"]
assert state["context"] == 0 and read(FALCON + 0x578, 4) == 0
transactions["release"] = {"status": 0, "services": events.copy()}

# Stop the original _nv026112rm at its GVASpace allocate call. The bounds
# and format below come from synthetic VAS and MEMDESC service fixtures.
MMU, CANONICAL_VAS, MAP_VTABLE = DATA + 0x1a000, DATA + 0x1c000, DATA + 0x1d000
MAP_GPU, MAP_DUMMY, MAP_RESULT = DATA + 0x1e000, DATA + 0x25000, DATA + 0x26000
BASE_GET, LIMIT_GET, ALLOCATE_VA = STOP + 0x140, STOP + 0x150, STOP + 0x160
VAS_GET_OWNER = STOP + 0x170
for address in (BASE_GET, LIMIT_GET, ALLOCATE_VA):
    uc.mem_write(address, b"\xc3")

va_request = {}


def va_service(uc, address, _size, operation):
    if operation == "subdevice descriptor":
        result = uc.reg_read(UC_X86_REG_RDI)
    elif operation == "physical page size":
        result = 0x1000
    elif operation == "physical address":
        result = 0x100000
    else:
        result = 0
    uc.reg_write(UC_X86_REG_RAX, result)
    uc.reg_write(UC_X86_REG_RIP, address + 2)


def vas_callback(uc, address, _size, boundary):
    if boundary == "start" or boundary == "limit":
        uc.reg_write(UC_X86_REG_RAX, va_request[boundary])
        return
    a, size, alignment, low, high, page = (uc.reg_read(reg) for reg in arg_registers)
    assert a == CANONICAL_VAS
    rsp = uc.reg_read(UC_X86_REG_RSP)
    va_request["observed"] = [size, alignment, low, high, page, read(rsp + 8)]
    uc.emu_stop()


for address, operation in va_service_at.items():
    uc.hook_add(UC_HOOK_CODE, va_service, operation, begin=address, end=address)
for address, boundary in ((BASE_GET, "start"), (LIMIT_GET, "limit"), (ALLOCATE_VA, "allocate")):
    uc.hook_add(UC_HOOK_CODE, vas_callback, boundary, begin=address, end=address)

write(GPU + 0xcac, 0x20, 4)
write(GPU + 0x1ed0, MMU)
write(GPU + 0x1f90, MAP_GPU)
write(MMU + 0x358, GROUP_POLICY)
write(CANONICAL_VAS, MAP_VTABLE)
write(CANONICAL_VAS + 0x50, 0x1000)
write(MAP_VTABLE + 0x90, VAS_GET_OWNER)
write(MAP_VTABLE + 0x58, BASE_GET)
write(MAP_VTABLE + 0x60, LIMIT_GET)
write(MAP_VTABLE + 0x38, ALLOCATE_VA)
write(DESCRIPTOR + 0x30, 0x1000)
vas_cases = []
for enforced_floor in (False, True):
    va_request.clear()
    va_request.update(start=0x200000, limit=0x1ffffffff)
    write(MAP_DUMMY + 0x12d, int(enforced_floor), 1)
    # The stock VAS vtable +0x90 normally selects the object that owns the
    # address ceiling. This fixture returns it without dispatching GPU services.
    uc.mem_write(VAS_GET_OWNER, b"\xb8" + struct.pack("<I", MAP_RESULT) + b"\xc3")
    write(MAP_RESULT + 0x78, 0x1ffffffff)
    for register, argument in zip(arg_registers, (GPU, MAP_DUMMY, CANONICAL_VAS, DESCRIPTOR, STACK + 0x800, 0)):
        uc.reg_write(register, argument)
    uc.reg_write(UC_X86_REG_RSP, STACK + 0xffd8)
    uc.reg_write(UC_X86_REG_RBP, STACK + 0x8000)
    write(STACK + 0xffd8, STOP)
    write(STACK + 0xffe0, 0)
    try:
        uc.emu_start(TEXT + by_name[MAP_VAS]["st_value"], STOP, count=16000)
    except UcError as exc:
        raise RuntimeError(f"VAS request stopped at text+{uc.reg_read(UC_X86_REG_RIP) - TEXT:#x}") from exc
    assert uc.reg_read(UC_X86_REG_RIP) == ALLOCATE_VA
    low = 0x100000000 if enforced_floor else va_request["start"]
    assert va_request["observed"] == [0x1000, 0x1000, low, va_request["limit"], 0x1000, 0]
    vas_cases.append({"hardware_4g_floor_enabled": enforced_floor, **va_request})

# Inline instance-mode records in the group MEMDESC address map.
# A second channel in the same group cannot consume the first key's VA.
address_map = DATA + 0x27000
instance_one, instance_two, missing_instance = DATA + 0x28000, DATA + 0x29000, DATA + 0x2a000
out_va = DATA + 0x2b000
write(address_map, 0, 4)
write(address_map + 0x10, instance_one)
write(address_map + 0x18, 0x100002000)
write(address_map + 0x20, 1)
write(address_map + 0x28, instance_two)
write(address_map + 0x30, 0x100004000)
write(address_map + 0x38, 1)
instance_lookup_cases = []
for key, status, expected_va in (
    (instance_one, 0, 0x100002000),
    (instance_two, 0, 0x100004000),
    (missing_instance, 0x57, 0xfeedface),
):
    write(out_va, 0xfeedface)
    assert call(LOOKUP_INSTANCE, address_map, key, out_va) == status
    assert read(out_va) == expected_va
    instance_lookup_cases.append({"status": status, "va_out": expected_va})

with artifact.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()

print(json.dumps({
    "passed": True,
    "artifact_sha256": digest,
    "original_functions": SUBROUTINES,
    "mocked_leaves": (*NO_EFFECT, "_nv005245rm"),
    "cases": cases,
    "admission_cases": 6,
    "transactions": transactions,
    "vas_allocation_requests": vas_cases,
    "instance_lookup_cases": instance_lookup_cases,
    "scope": "Owner setup, admission and transaction ordering with CPU stand-ins for allocator "
             "and GPU operations. The class array is fixture-supplied.",
}, indent=2))
