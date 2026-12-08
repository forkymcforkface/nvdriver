#!/usr/bin/env python3
"""Execute the 580.178.04 GP104 NVDEC selectors and Falcon allocation wrappers."""
import json
import struct

import check_gpu_memory_placement_binary as rm


def main():
    gpu, decoder, ctx = rm.GPU, rm.CE, rm.GRAPHICS
    interface, falcon, channel = rm.BUS, rm.MMU, rm.SPACE
    rm.cpu.mem_write(rm.CHIP + 16, struct.pack("<H", 0x1f))
    rm.cpu.mem_write(rm.RM + 16, struct.pack("<H", 2))
    rm.call("_nv005943rm", ctx, rm.RM)
    for binder in ("_nv005951rm", "_nv005952rm"):
        rm.call(binder, decoder, rm.CHIP)
    slots = {
        name: rm.function_at(rm.q(obj + off))
        for name, obj, off in (
            ("construct", ctx, 0x1f8), ("destruct", ctx, 0x200),
            ("allocate", decoder, 0x1d0), ("release", decoder, 0x1d8),
        )
    }
    assert slots == {"construct": "_nv046996rm", "destruct": "_nv047000rm",
                     "allocate": "_nv046466rm", "release": "_nv046472rm"}, slots
    rm.state["events"] = []

    def hook(name, callback):
        rm.install(rm.by_name[name], callback, replace=True)

    hook("_nv054073rm", lambda args: 0)
    selectors = []
    for cls in (0xc2b0, 0xc3b0):
        for size, instance, expected in ((12, 0, 0x8f99e100), (12, 1, 0x8f99e100),
                                         (12, 0xffffffff, 0x8f99e100), (8, 0, 0xb33b1500)):
            rm.wd(rm.CONFIG, size)
            rm.wd(rm.CONFIG + 8, instance)
            result = rm.call("_nv046927rm", gpu, cls, rm.CONFIG)
            assert result == expected, (cls, size, instance, hex(result))
            selectors.append((cls, size, instance, result))

    events = []

    def callback(label, status):
        def run(args):
            events.append((label, tuple(args[:4])))
            return status
        return run

    rm.wq(decoder + 0x1a0, interface)
    rm.wq(interface + 0x18, falcon)
    for name, label in (("_nv028381rm", "allocate"), ("_nv028475rm", "release")):
        hook(name, callback(label, 0x51))
    for key in ("allocate", "release"):
        events.clear()
        assert rm.call(slots[key], gpu, decoder, channel, 0xc2b0) == 0x51
        assert events == [(key, (gpu, falcon, channel, 0xc2b0))]
    events.clear()
    assert rm.call(slots["release"], gpu, decoder, 0, 0xc2b0) == 0x1f
    assert not events

    # A deferred decoder initialization (+444) invokes the Falcon initialization
    # helper once, clears its flag, then follows the regular allocation path.
    hook("_nv028782rm", callback("initialize", 0))
    rm.cpu.mem_write(decoder + 0x444, b"\x01")
    assert rm.call(slots["allocate"], gpu, decoder, channel, 0xc2b0) == 0x51
    assert bytes(rm.cpu.mem_read(decoder + 0x444, 1)) == b"\x00"
    assert events == [("initialize", (gpu, falcon, 0, 0)),
                      ("allocate", (gpu, falcon, channel, 0xc2b0))]

    constructor_cases = []
    for parent, child, expected in ((0x1f, 0, ["parent"]), (0, 0x51, ["parent", "child", "undo"]),
                                    (0, 0, ["parent", "child"])):
        events.clear()
        hook("_nv003306rm", callback("parent", parent))
        hook(slots["construct"], callback("child", child))
        hook("_nv004831rm", callback("undo", 0))
        result = rm.call("_nv003352rm", ctx, rm.RM, rm.CONFIG, channel)
        assert result == (parent or child)
        assert [name for name, _ in events] == expected
        constructor_cases.append({"parent": parent, "child": child, "status": result, "calls": expected})
    print(json.dumps({"original_sha256": rm.DIGEST, "slots": slots, "class_selector": selectors,
                      "constructor": constructor_cases}, indent=2))


if __name__ == "__main__":
    main()
