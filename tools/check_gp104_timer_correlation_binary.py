#!/usr/bin/env python3
"""Execute 580.178.04's GP104 OSTIME correlation control with scripted clock inputs."""
import json
import struct

from rmapi_binary_emulator import DIGEST, Emulator


def main():
    emu = Emulator()
    gpu, timer, chip, rm, subdevice, device, params = [
        emu.allocate(size) for size in (0x7000, 0x2800, 0x200, 0x200, 0x200, 0x200, 264)
    ]
    emu.write(chip + 0x10, struct.pack("<H", 0x1f))
    emu.write(rm + 0x10, struct.pack("<H", 2))
    emu.call("_nv006016rm", timer, chip, rm)
    for slot, symbol in (
        (0x1b8, "_nv059597rm"), (0x1c0, "_nv059608rm"),
        (0x1c8, "_nv059605rm"), (0x1d8, "_nv059593rm"),
    ):
        assert emu.q(timer + slot) == emu.by_name[symbol], (hex(slot), symbol)
    emu.wq(subdevice + 0x158, device)
    emu.wq(device + 0xe0, gpu)
    emu.wq(gpu + 0x1f60, timer)
    emu.wd(timer + 0x2510, 3)
    wall_reads = []
    bar_reads = []

    def wallclock(args):
        index = len(wall_reads)
        wall_reads.append(index)
        emu.wd(args[0], 17)
        emu.wd(args[1], 4 + index)
        return 0

    def register_read(args):
        offset = args[3]
        assert args[:3] == [gpu + 0x4120, 0, 0] and args[4] == 0
        assert offset == (0x9410, 0x9400, 0x9410)[len(bar_reads) % 3]
        assert len(bar_reads) // 3 == len(wall_reads) - 1
        bar_reads.append(offset)
        return 0x1234 if offset == 0x9410 else 32 * len(wall_reads)

    def parent(args):
        assert args[:2] == [timer, 0x7ef3cb]
        return gpu

    for name, handler in {
        "_nv054248rm": lambda args: 1, "_nv054113rm": lambda args: 1,
        "_nv049086rm": parent, "_nv005245rm": lambda args: args[0],
        "os_get_system_time": wallclock, "_nv053907rm": register_read,
        "_nv047869rm": lambda args: 0,
    }.items():
        emu.install(name, handler)

    result = []
    for count, connected, blocked, expected_status in (
        (0, True, False, 0), (5, True, False, 0), (16, True, False, 0),
        (17, True, False, 0x1f), (2, False, False, 0x0f), (2, True, True, 0x10),
    ):
        bar_reads.clear()
        wall_reads.clear()
        emu.wb(gpu + 0x915, int(connected))
        emu.wb(gpu + 0x917, int(blocked))
        header = bytes([1, count]) + b"\xa5" * 6
        emu.write(params, header + b"\xa5" * 256)
        status = emu.call("_nv058659rm", subdevice, params) & 0xffffffff
        assert status == expected_status
        if status == 0:
            pairs = [(17_000_004 + i, (0x1234 << 32) + 32 * (i + 1)) for i in range(count)]
            assert len(bar_reads) == 3 * count
        elif status == 0x1f:
            pairs = []
            assert not bar_reads
        else:
            pairs = [(17_000_004, (1 << 64) - 1)]
            assert not bar_reads
        expected = b"".join(struct.pack("<QQ", cpu, gpu_ns) for cpu, gpu_ns in pairs)
        assert len(wall_reads) == len(pairs)
        assert emu.read(params, 264) == header + expected + b"\xa5" * (256 - len(expected))
        result.append({"count": count, "connected": connected, "blocked": blocked,
                       "status": status, "samples_written": len(pairs)})
    print(json.dumps({"original_sha256": DIGEST, "cases": result}, indent=2))


if __name__ == "__main__":
    main()
