#!/usr/bin/env python3
"""Probe the 580.178.04 GP104 encoder constructor and its error ordering in Unicorn."""
import hashlib
import json
import struct
import zlib

import check_gpu_memory_placement_binary as original


def hook(name, callback):
    original.install(original.by_name[name], callback, replace=True)


def target(obj, offset):
    address = original.q(obj + offset)
    name = original.function_at(address)
    assert original.by_name.get(name) == address, (hex(offset), hex(address))
    return name


def main():
    # Distinct zeroed fixture objects in the existing relocated ELF harness.
    encoder, context = original.CE, original.GRAPHICS
    original.cpu.mem_write(original.CHIP + 0x10, struct.pack("<H", 0x1f))
    original.cpu.mem_write(original.RM + 0x10, struct.pack("<H", 2))
    original.call("_nv006002rm", encoder, original.CHIP)
    original.call("_nv005941rm", context, original.RM)
    slots = {
        "construct": target(context, 0x1f8),
        "destruct": target(context, 0x200),
        "allocate": target(encoder, 0x1d8),
        "free": target(encoder, 0x1e0),
    }
    assert slots == {
        "construct": "_nv046450rm", "destruct": "_nv046454rm",
        "allocate": "_nv046269rm", "free": "_nv046283rm",
    }

    # Both original getters pass the same descriptor to the registration helper
    # and return it. Read its relocated stored-byte pointer from the original ELF.
    seen = []
    hook("_nv017877rm", lambda args: seen.append(args[0]) or 0)
    firmware = {}
    descriptors = {}
    for kind, slot, getter, digest in (
        ("image", 0x218, "_nv046336rm", "cd91dce1fe5ceb5cee644a24881ff65d21a07a3ec2b5d8cff052e90a0366e736"),
        ("segments", 0x230, "_nv046326rm", "5fe437a371a62aed306c1b60c99d52c720129548e2e1de5bb90172b67d99746d"),
    ):
        assert target(encoder, slot) == getter
        seen.clear()
        desc = original.call(getter)
        assert seen == [desc]
        descriptors[kind] = desc
        length, stored = original.d(desc), original.d(desc + 4)
        assert original.d(desc + 16) & 1
        data = zlib.decompress(original.cpu.mem_read(original.q(desc + 8), stored), -15)
        assert len(data) == length and hashlib.sha256(data).hexdigest() == digest
        firmware[kind] = {"getter": getter, "bytes": length, "decoded_sha256": digest}

    # With secure selection disabled the GP104 aggregate selector calls the two
    # getters above and the chip's null auxiliary getter. It returns the decoded
    # size and the encoder's own +0x304 field. Preserve unrelated caller bytes.
    owner, falcon, output = original.BUS, original.MMU, original.SPACE
    original.wq(encoder + 0x1a0, owner)
    original.wq(owner + 0x18, falcon)
    original.wd(encoder + 0x304, 0x1b)
    original.cpu.mem_write(output, b"\xa5" * 0xe8)
    assert target(encoder, 0x248) == "_nv046347rm"
    assert target(encoder, 0x2d8) == "_nv046375rm"
    hook("_nv049765rm", lambda args: 0)  # firmware size getter checks original call context
    seen.clear()
    assert original.call("_nv046393rm", original.GPU, encoder, output) == 0
    assert seen == [descriptors["image"], descriptors["segments"]]
    expected = bytearray(b"\xa5" * 0xe8)
    struct.pack_into("<II", expected, 0x28, firmware["image"]["bytes"], 0x1b)
    struct.pack_into("<QQ", expected, 0xb0, descriptors["image"], descriptors["segments"])
    struct.pack_into("<Q", expected, 0xd8, 0)
    assert original.cpu.mem_read(output, len(expected)) == expected

    # Unpartitioned GPU. The common selector reads the requested instance at +8
    # when the parameter block declares its 12-byte size.
    params = original.CONFIG
    original.state["events"] = []
    hook("_nv054073rm", lambda args: 0)  # current call context, unused on this route
    original.wd(params, 12)
    for instance in (0, 1):
        original.wd(params + 8, instance)
        assert original.call("_nv046354rm", original.GPU, 0xc2b7, params) == 0xe97b6c00 | instance
    original.wd(params, 8)
    assert original.call("_nv046354rm", original.GPU, 0xc2b7, params) == 0xb33b1500

    # The publication caller _nv019334rm dispatches through OBJFIFO, selected
    # from GPU+0x22d8. Execute its actual GP104 offset and pointer encoders.
    fifo = original.OFIFO
    for binder in ("_nv005970rm", "_nv005971rm", "_nv005972rm", "_nv005820rm"):
        original.call(binder, fifo, original.CHIP, original.RM)
    offsets = target(fifo, 0x338)
    pointer = target(fifo, 0x340)
    assert (offsets, pointer, target(fifo, 0x5a0), target(fifo, 0x5a8)) == (
        "_nv027695rm", "_nv027693rm", "_nv028289rm", "_nv027746rm",
    )
    for key, status, lo, hi in (
        (0xe97b6c00, 0, 0x290, 0x294),
        (0xe97b6c01, 0xffff, 0xaaaa5555, 0xaaaa5555),
        (0xd334df00, 0, 0x210, 0x214),  # separate GR slot
    ):
        original.wd(output, 0xaaaa5555)
        original.wd(output + 4, 0xaaaa5555)
        assert original.call(offsets, original.GPU, fifo, key, output, output + 4) == status
        assert (original.d(output), original.d(output + 4)) == (lo, hi)
    for va in (0, 0x123456789abc, 0x00abcdef1000):
        original.call(pointer, original.GPU, fifo, va, output, output + 4)
        assert original.d(output) == (va & 0xfffff000) | 4
        assert original.d(output + 4) == (va >> 32) & 0xff

    # Inject status at the two owned constructor boundaries. Execute the outer
    # constructor unchanged, including its destructor call on a child failure.
    calls = []

    def record(name, status):
        def run(args):
            calls.append(name)
            return status
        return run

    cases = []
    for parent_rc, encoder_rc, expected_calls in (
        (0x1f, 0, ["parent"]),
        (0, 0x51, ["parent", "encoder", "release parent"]),
        (0, 0, ["parent", "encoder"]),
    ):
        calls.clear()
        hook("_nv003306rm", record("parent", parent_rc))
        hook(slots["construct"], record("encoder", encoder_rc))
        hook("_nv004831rm", record("release parent", 0))
        status = original.call("_nv003348rm", context, original.RM, original.CONFIG, original.SPACE)
        assert status == (parent_rc or encoder_rc) and calls == expected_calls
        cases.append({"parent": parent_rc, "encoder": encoder_rc, "status": status, "calls": calls.copy()})

    print(json.dumps({"original_sha256": original.DIGEST, "slots": slots, "firmware": firmware, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
