#!/usr/bin/env python3
"""Probe the 580.178.04 GP104 encoder constructor and its error ordering in Unicorn."""
import json
import struct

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

    print(json.dumps({"original_sha256": original.DIGEST, "slots": slots, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
