#!/usr/bin/env python3
"""Verify GP104 OBJMSENC helper functions from stock 580.178.04 in Unicorn.

Executes original x86-64 code from `nv-kernel.o_binary` (with real ELF
relocations applied) for the nine Falcon/fuse/lookup helpers referenced by
`src/nvidia/src/gpu/gp104_nvenc.rs`:

  - `_nv028662rm` (0x576180, 33 B): HWCFG1 (`base+0x12c`) version decode.
  - `_nv028416rm` (0x56dac0, 38 B): cached version fetch -> native `_nv028484rm`.
  - `_nv028623rm` (0x580eb0, 98 B): `DMATRFBASE` / conditional `DMATRFBASE1`.
  - `_nv028446rm` (0x578600, 142 B): `DMATRFCMD` wait -> `_nv059506rm`/`_nv055388rm`.
  - `_nv028747rm` (0x578850, 279 B): DMA context aperture config and `+0x3a1` reset.
  - `_nv028400rm` (0x57def0, 1984 B): `flcnBootstrapWithNoLoader_GM107`.
  - `_nv028401rm` (0x57ef90, 464 B): Falcon bootstrap (non-LS tail-call & LS path).
  - `_nv029044rm` (0x58ec90, 324 B): fuse read -> native `_nv028943rm`, vGPU filter.
  - `_nv030518rm` (0x610b50, 56 B): 18-entry engine base -> engdesc lookup table.

Also runs native callees `_nv028484rm`, `_nv028672rm`, `_nv028674rm`,
`_nv028779rm`, `_nv028943rm`, `_nv059506rm`, and `_nv055388rm`. Register I/O,
timeouts, diagnostics, and external RM services are fixture-supplied in Unicorn
memory. Checks use `_require()` so `python3`, `python3 -O`, and `python3 -OO`
behave identically. No host hardware or MMIO is touched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
import warnings

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from _binary_path import REFERENCE_580_SHA256, resolve_580_binary, verify_580_binary  # noqa: E402

TEXT, RODATA, DATAS, BSS = 0x10000000, 0x20000000, 0x28000000, 0x2C000000
DATA, STACK, STOP = 0x30000000, 0x40000000, 0x50000000
STOP_SIZE = 0x10000
INDIRECT, EXTERNAL, SERVICE = STOP + 0x100, STOP + 0x200, STOP + 0x8000
(
    GPU, GPU2, FLCN, MEMDESC, MEMVTBL, UCODE_DESC, FUSE,
    FUSE_TBL, FUSE_OBJ, FUSE_VTBL, SEC_OBJ, BUS_OBJ, OUT, CTX,
) = (DATA + 0x10000 * i for i in range(14))
RSP_ENTRY, RBP_ENTRY = STACK + 0xFFFC8, STACK + 0x80000

FLCN_BASE, DMA_BASE = 0x1C8000, 0x1C8800
STATUS_OK, STATUS_INVALID_ARGUMENT, STATUS_OUT_OF_RANGE, STATUS_TIMEOUT = 0x00, 0x1F, 0x5B, 0x65
ENG_INVALID, NVENC_ENGDESC = 0xB33B1500, 0xE97B6C00

EXPECTED_SYMBOLS = {
    "_nv028400rm": (0x57DEF0, 0x7C0), "_nv028401rm": (0x57EF90, 0x1D0),
    "_nv028416rm": (0x56DAC0, 0x26),  "_nv028446rm": (0x578600, 0x8E),
    "_nv028623rm": (0x580EB0, 0x62),  "_nv028662rm": (0x576180, 0x21),
    "_nv028747rm": (0x578850, 0x117), "_nv029044rm": (0x58EC90, 0x144),
    "_nv030518rm": (0x610B50, 0x38),
}
VERIFIED_SYMBOLS = tuple(EXPECTED_SYMBOLS.keys())
NATIVE_CALLEES = (
    "_nv028484rm", "_nv028672rm", "_nv028674rm",
    "_nv028779rm", "_nv028943rm", "_nv059506rm", "_nv055388rm",
)
HOOKED_SYMBOLS = (
    "_nv053907rm", "_nv053912rm", "_nv047869rm", "_nv046745rm",
    "_nv059509rm", "_nv059505rm", "_nv049819rm", "_nv028399rm",
    "_nv043705rm", "_nv043717rm", "_nv043721rm", "_nv031478rm",
    "_nv031395rm", "_nv031426rm", "_nv031390rm", "_nv031482rm",
    "_nv031424rm", "_nv030927rm",
)
EXPECTED_LOOKUP_TABLE = (
    (0x00400000, 0xD334DF00), (0x00104000, 0x793CEB00), (0x0010A000, 0xF3D72200),
    (0x00100000, 0x174E2100), (0x009A0000, 0x174E2100), (0x00140000, 0x174E2100),
    (0x0013B000, 0x174E2100), (0x00002000, 0xB0236500), (0x00001000, 0xCC4C3100),
    (0x001B0000, 0xED0B6500), (0x0010C000, 0x95A6F500), (0x00120000, 0x95A6F500),
    (0x00020000, 0x6C1E5600), (0x00087000, 0x28C40800), (0x00084000, 0x8F99E100),
    (0x001C8000, NVENC_ENGDESC), (0x001CC000, NVENC_ENGDESC), (0x001D0000, NVENC_ENGDESC),
)


def _require(cond: bool, message: str = "") -> None:
    if not cond:
        raise RuntimeError(message or "oracle check failed")


# The ELF loader below is a separate copy of the one in check_gpu_nvenc_gp104_binary.py
# (StockOracle) on purpose. This oracle needs strict checks: a unique symbol per
# helper, expected address and size, bounds on every relocation, and an error for
# unknown relocation types. The older loader has none of these, and sharing one
# body would change what the existing gate accepts.
class StockOracle:
    """Unicorn harness loading real 580.178.04 `.text`/`.rodata`/`.data`/`.bss`."""

    def __init__(self, binary_path: Path, expected_sha256: str = REFERENCE_580_SHA256) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            from elftools.elf.elffile import ELFFile
            from unicorn import UC_ARCH_X86, UC_HOOK_BLOCK, UC_HOOK_CODE, UC_MODE_64, Uc
            from unicorn.x86_const import (
                UC_X86_REG_R8, UC_X86_REG_R9, UC_X86_REG_RAX, UC_X86_REG_RBP,
                UC_X86_REG_RCX, UC_X86_REG_RDI, UC_X86_REG_RDX, UC_X86_REG_RIP,
                UC_X86_REG_RSI, UC_X86_REG_RSP,
            )
        self._reg_rax, self._reg_rbp, self._reg_rip, self._reg_rsp = (
            UC_X86_REG_RAX, UC_X86_REG_RBP, UC_X86_REG_RIP, UC_X86_REG_RSP,
        )
        self._arg_regs = (
            UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX,
            UC_X86_REG_RCX, UC_X86_REG_R8, UC_X86_REG_R9,
        )
        self.sha256 = verify_580_binary(binary_path, expected_sha256)
        self.external: dict[str, int] = {}
        self.hooks: dict[int, tuple[str, object]] = {}
        self.service_next = SERVICE
        self.events: list[tuple] = []
        self.reg_reads: dict[int, int] = {}
        self.reg_read_seq: dict[int, list[int]] = {}
        self.reg_values: dict[int, int] = {}
        self.reg_trace: list[tuple] = []
        self.diag_calls: list[tuple] = []
        self.timeout_checks: list[int] = []
        self.timeout_seq: list[int] = []
        self.sli_gpu_queue: list[int] = []
        self.delays, self.imem_bytes, self.dma_addr = 0, 0x1000, 0x1234560000
        self.aperture_ret, self.fallback_399_ret = 2, 0x42
        self.bus_4f8_ret = self.sec_100_ret = self.sli_has_more = 0
        self.sli_is_target, self.fuse_tbl_ret, self.flcnable_ver_ret = 1, 0xCAFEBABE, 0x60

        with binary_path.open("rb") as stream:
            elf = ELFFile(stream)
            symbols = list(elf.get_section_by_name(".symtab").iter_symbols())
            text_shndx = elf.get_section_index(".text")
            grouped: dict[str, list] = {}
            for sym in symbols:
                if sym.name:
                    grouped.setdefault(sym.name, []).append(sym)
            for name, (exp_off, exp_size) in EXPECTED_SYMBOLS.items():
                matches = grouped.get(name, [])
                _require(len(matches) == 1, f"expected unique {name}, got {len(matches)}")
                sym = matches[0]
                _require(sym["st_shndx"] == text_shndx, f"{name} not in .text")
                _require(
                    sym["st_value"] == exp_off and sym["st_size"] == exp_size,
                    f"{name} mismatch: ({sym['st_value']:#x}, {sym['st_size']:#x})",
                )
            for name in (*NATIVE_CALLEES, *HOOKED_SYMBOLS):
                matches = grouped.get(name, [])
                _require(len(matches) == 1 and matches[0]["st_shndx"] == text_shndx, f"bad symbol {name}")
            self.by_name = {
                n: grouped[n][0] for n in (*EXPECTED_SYMBOLS, *NATIVE_CALLEES, *HOOKED_SYMBOLS)
            }

            sections: dict[int, tuple[int, bytearray, str]] = {}
            for name, base in ((".text", TEXT), (".rodata", RODATA), (".data", DATAS)):
                sec = elf.get_section_by_name(name)
                _require(sec is not None, f"missing section {name}")
                sections[elf.get_section_index(name)] = (base, bytearray(sec.data()), name)
            bss_index = elf.get_section_index(".bss")
            bss_size = elf.get_section_by_name(".bss")["sh_size"]

            def addr_of(sym) -> int:
                shndx = sym["st_shndx"]
                if shndx in sections:
                    return sections[shndx][0] + sym["st_value"]
                if shndx == bss_index:
                    return BSS + sym["st_value"]
                if sym.name == "__x86_indirect_thunk_rax":
                    return INDIRECT
                addr = self.external.get(sym.name)
                if addr is None:
                    addr = EXTERNAL + 8 * len(self.external)
                    _require(addr + 8 <= SERVICE, "EXTERNAL stub table overflow")
                    self.external[sym.name] = addr
                return addr

            for base, buf, name in sections.values():
                rela = elf.get_section_by_name(".rela" + name)
                _require(rela is not None, f"missing .rela{name}")
                for entry in rela.iter_relocations():
                    sym_idx = entry["r_info_sym"]
                    _require(0 <= sym_idx < len(symbols), f"bad sym index {sym_idx} in {name}")
                    val = addr_of(symbols[sym_idx]) + entry["r_addend"]
                    off, kind = entry["r_offset"], entry["r_info_type"]
                    if kind in (2, 4):
                        _require(0 <= off <= len(buf) - 4, f"reloc offset OOB in {name}")
                        rel = val - (base + off)
                        _require(-0x80000000 <= rel <= 0x7FFFFFFF, f"reloc overflow in {name}")
                        struct.pack_into("<I", buf, off, rel & 0xFFFFFFFF)
                    elif kind in (10, 11):
                        _require(0 <= off <= len(buf) - 4, f"reloc offset OOB in {name}")
                        lo_lim, hi_lim = (0, 0xFFFFFFFF) if kind == 10 else (-0x80000000, 0x7FFFFFFF)
                        _require(lo_lim <= val <= hi_lim, f"abs32/32s overflow in {name}: {val:#x}")
                        struct.pack_into("<I", buf, off, val & 0xFFFFFFFF)
                    elif kind == 1:
                        _require(0 <= off <= len(buf) - 8, f"reloc offset OOB in {name}")
                        _require(-0x8000000000000000 <= val <= 0xFFFFFFFFFFFFFFFF, f"abs64 overflow in {name}")
                        struct.pack_into("<Q", buf, off, val & 0xFFFFFFFFFFFFFFFF)
                    else:
                        raise RuntimeError(f"unsupported reloc type {kind} in {name}")

        self.uc = Uc(UC_ARCH_X86, UC_MODE_64)
        for base, buf, _name in sections.values():
            self.uc.mem_map(base, (len(buf) + 4095) & ~4095)
            self.uc.mem_write(base, bytes(buf))
        self.uc.mem_map(BSS, (bss_size + 4095) & ~4095)
        for base, size in ((DATA, 0x100000), (STACK, 0x100000), (STOP, STOP_SIZE)):
            self.uc.mem_map(base, size)
        self.uc.hook_add(UC_HOOK_BLOCK, self._on_block)
        self.uc.hook_add(UC_HOOK_CODE, self._on_indirect, begin=INDIRECT, end=INDIRECT)
        self._install_hooks()

    def text(self, name: str) -> int: return TEXT + self.by_name[name]["st_value"]
    def w8(self, addr: int, val: int) -> None: self.uc.mem_write(addr, bytes([val & 0xFF]))
    def w32(self, addr: int, val: int) -> None: self.uc.mem_write(addr, struct.pack("<I", val & 0xFFFFFFFF))
    def w64(self, addr: int, val: int) -> None: self.uc.mem_write(addr, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))
    def r8(self, addr: int) -> int: return self.uc.mem_read(addr, 1)[0]
    def r32(self, addr: int) -> int: return struct.unpack("<I", self.uc.mem_read(addr, 4))[0]
    def r64(self, addr: int) -> int: return struct.unpack("<Q", self.uc.mem_read(addr, 8))[0]
    def _hook(self, name: str, fn) -> None: self.hooks[self.text(name)] = (name, fn)

    def _svc(self, name: str, fn) -> int:
        addr = self.service_next
        _require(addr + 16 <= STOP + STOP_SIZE, "SERVICE stub table overflow")
        self.service_next += 16
        self.hooks[addr] = (name, fn)
        return addr

    def _install_hooks(self) -> None:
        def reg_read(a, lo):
            _require(a[0] in (GPU + 0x4120, GPU2 + 0x4120) and lo[2] == 0, "reg_read arg")
            off, dom = lo[3], lo[1]
            seq = self.reg_read_seq.get(off)
            val = seq.pop(0) if seq else self.reg_reads.get(off, self.reg_values.get(off, 0))
            self.reg_trace.append(("r", off, val, dom))
            return val

        def reg_write(a, lo):
            _require(a[0] in (GPU + 0x4120, GPU2 + 0x4120) and lo[2] == 0, "reg_write arg")
            off, val, dom = lo[3], lo[4], lo[1]
            self.reg_values[off] = val
            self.reg_trace.append(("w", off, val, dom))
            return 0

        self._hook("_nv053907rm", reg_read)
        self._hook("_nv053912rm", reg_write)
        self._hook("_nv047869rm", lambda a, lo: (self.diag_calls.append(("log", lo[0], lo[1])), 0)[1])
        self._hook("_nv046745rm", lambda a, lo: (self.diag_calls.append(("bp", lo[0])), 0)[1])
        self._hook("_nv059509rm", lambda a, lo: (self.events.append(("t_start",)), 0)[1])
        self._hook(
            "_nv059505rm",
            lambda a, lo: (
                self.timeout_checks.append(lo[2]),
                self.timeout_seq.pop(0) if self.timeout_seq else STATUS_OK,
            )[1],
        )
        self._hook("_nv049819rm", lambda a, lo: (setattr(self, "delays", self.delays + 1), 0)[1])
        self._hook("_nv028399rm", lambda a, lo: (self.events.append(("flcn_399", a[0], a[1])), self.fallback_399_ret)[1])
        self._hook("_nv043705rm", lambda a, lo: (self.events.append(("mem_aperture", a[0])), self.aperture_ret)[1])
        self._hook("_nv043717rm", lambda a, lo: (self.events.append(("mem_get", a[0], a[1])), a[0])[1])
        self._hook("_nv043721rm", lambda a, lo: (self.events.append(("mem_phys", a[0], lo[1], lo[2])), self.dma_addr)[1])
        self._hook("_nv031478rm", lambda a, lo: (self.events.append(("sli_mode", lo[1], lo[3])), 0)[1])
        self._hook("_nv031395rm", lambda a, lo: 0x3)
        self._hook("_nv031426rm", lambda a, lo: a[0])
        self._hook("_nv031390rm", lambda a, lo: self.sli_has_more)
        self._hook("_nv031482rm", lambda a, lo: (self.events.append(("sli_unlock", lo[1])), 0)[1])
        self._hook("_nv031424rm", lambda a, lo: self.sli_gpu_queue.pop(0) if self.sli_gpu_queue else 0)
        self._hook("_nv030927rm", lambda a, lo: self.sli_is_target)

        self.svc_flcn_a8 = self._svc("FLCN+0xa8", lambda a, lo: (self.events.append(("flcn_a8", a[0], a[1], lo[2])), 0)[1])
        self.svc_flcn_190 = self._svc("FLCN+0x190", lambda a, lo: (self.events.append(("flcn_190", lo[2])), self.imem_bytes)[1])
        self.svc_flcn_1c8 = self._svc("FLCN+0x1c8", lambda a, lo: (self.events.append(("flcn_start", a[0], a[1])), 0)[1])
        self.svc_flcn_218 = self._svc("FLCN+0x218", lambda a, lo: (self.events.append(("flcn_218", a[0], a[1])), 0)[1])
        self.svc_mem_18 = self._svc("MEMDESC+0x18", lambda a, lo: (self.events.append(("flcnable_ver", a[0], a[1])), self.flcnable_ver_ret)[1])
        self.svc_mem_20 = self._svc("MEMDESC+0x20", lambda a, lo: (self.events.append(("mem_flush", a[0], a[1])), 0)[1])
        self.svc_bus_4f8 = self._svc("BUS+0x4f8", lambda a, lo: (self.events.append(("bus_4f8", a[0], a[1])), self.bus_4f8_ret)[1])
        self.svc_fuse_168 = self._svc("OBJFUSE+0x168", lambda a, lo: (self.events.append(("fuse_addr", lo[2])), 0x21000 + (lo[2] & 0xFFF))[1])
        self.svc_fuse_tbl_28 = self._svc("FUSE_OBJ+0x28", lambda a, lo: (self.events.append(("fuse_tbl", a[0], lo[1])), self.fuse_tbl_ret)[1])
        self.svc_sec_100 = self._svc("SEC+0x100", lambda a, lo: (self.events.append(("sec_100", a[0], a[1], lo[2])), self.sec_100_ret)[1])

    def _on_block(self, emu, address: int, _size: int, _user) -> None:
        hook = self.hooks.get(address)
        if hook is not None:
            _name, fn = hook
            a = [emu.reg_read(r) for r in self._arg_regs]
            ret = fn(a, [v & 0xFFFFFFFF for v in a])
            rsp = emu.reg_read(self._reg_rsp)
            emu.reg_write(self._reg_rsp, rsp + 8)
            emu.reg_write(self._reg_rax, ret & 0xFFFFFFFFFFFFFFFF)
            emu.reg_write(self._reg_rip, self.r64(rsp))
        elif EXTERNAL <= address < SERVICE:
            missing = [n for n, v in self.external.items() if v == address]
            raise RuntimeError(f"unhooked external call: {missing}")
        elif SERVICE <= address < STOP + STOP_SIZE:
            raise RuntimeError(f"unassigned service stub hit: {address:#x}")

    def _on_indirect(self, emu, _address: int, _size: int, _user) -> None:
        emu.reg_write(self._reg_rip, emu.reg_read(self._reg_rax))

    def call(self, name: str, *args: int) -> int:
        for idx, reg in enumerate(self._arg_regs):
            self.uc.reg_write(reg, args[idx] if idx < len(args) else 0)
        self.uc.reg_write(self._reg_rsp, RSP_ENTRY)
        self.uc.reg_write(self._reg_rbp, RBP_ENTRY)
        self.w64(RSP_ENTRY, STOP)
        self.uc.emu_start(self.text(name), STOP, count=200000)
        rip = self.uc.reg_read(self._reg_rip)
        _require(rip == STOP, f"{name} did not return to STOP (rip={rip:#x})")
        _require(self.uc.reg_read(self._reg_rsp) == RSP_ENTRY + 8, f"{name} rsp imbalance")
        _require(self.uc.reg_read(self._reg_rbp) == RBP_ENTRY, f"{name} rbp imbalance")
        return self.uc.reg_read(self._reg_rax) & 0xFFFFFFFF

    def reset(self, *, dma_idx: int = 6, code_size: int = 0x180, code_off: int = 0x400, data_off: int = 0x800) -> None:
        self.uc.mem_write(DATA, b"\x00" * 0x100000)
        for lst in (self.events, self.reg_trace, self.diag_calls, self.timeout_checks, self.timeout_seq, self.sli_gpu_queue):
            lst.clear()
        for mp in (self.reg_reads, self.reg_read_seq, self.reg_values):
            mp.clear()
        self.delays, self.imem_bytes, self.dma_addr = 0, 0x1000, 0x1234560000
        self.aperture_ret, self.fallback_399_ret = 2, 0x42
        self.bus_4f8_ret = self.sec_100_ret = self.sli_has_more = 0
        self.sli_is_target, self.fuse_tbl_ret, self.flcnable_ver_ret = 1, 0xCAFEBABE, 0x60

        for addr, val in (
            (GPU + 0xCAC, 0x20), (GPU2 + 0xCAC, 0x21),
            (FLCN + 0x548, FLCN_BASE), (FLCN + 0x550, DMA_BASE), (FLCN + 0x560, dma_idx),
            (FLCN + 0x518, 0), (FLCN + 0x51C, 1), (FLCN + 0x520, 2), (FLCN + 0x5EC, NVENC_ENGDESC),
            (UCODE_DESC, code_off), (UCODE_DESC + 4, code_size), (UCODE_DESC + 8, data_off),
        ):
            self.w32(addr, val)
        for addr, val in (
            (GPU + 0x1E20, GPU), (GPU2 + 0x1E20, GPU2), (GPU + 0x1E70, SEC_OBJ),
            (SEC_OBJ + 0x100, self.svc_sec_100), (FUSE + 0x168, self.svc_fuse_168),
            (FUSE_OBJ, FUSE_VTBL), (FUSE_VTBL + 0x28, self.svc_fuse_tbl_28),
            (FUSE_TBL + 0x50, FUSE_OBJ), (BUS_OBJ + 0x4F8, self.svc_bus_4f8),
            (FLCN + 0x5F0, self.dma_addr), (FLCN + 0x3C8, CTX), (FLCN + 0x3D8, UCODE_DESC),
            (FLCN + 0x5D8, MEMDESC), (MEMDESC, MEMVTBL),
            (MEMVTBL + 0x18, self.svc_mem_18), (MEMVTBL + 0x20, self.svc_mem_20),
            (FLCN + 0xA8, self.svc_flcn_a8), (FLCN + 0x190, self.svc_flcn_190),
            (FLCN + 0x1C8, self.svc_flcn_1c8), (FLCN + 0x210, self.text("_nv028623rm")),
            (FLCN + 0x218, self.svc_flcn_218),
        ):
            self.w64(addr, val)
        for addr in (FLCN + 0x581, FLCN + 0x3A4, FLCN + 0x3A6):
            self.w8(addr, 1)


def run_checks(oracle: StockOracle) -> dict[str, int]:
    checks: dict[str, int] = {}

    def bump(group: str) -> None:
        checks[group] = checks.get(group, 0) + 1

    def writes_rel(base: int = FLCN_BASE) -> list[tuple[int, int]]:
        return [(off - base, val) for k, off, val, _d in oracle.reg_trace if k == "w"]

    def seq_drained() -> bool:
        return not any(oracle.reg_read_seq.values())

    # 1. _nv028662rm: HWCFG1 (base+0x12c) -> NvU8 `al` ((w<<4) | ((w&0xff)>>6)).
    for hwcfg in (0x0, 0x40, 0xC0, 0x05, 0xC5, 0x123456C5):
        oracle.reset()
        oracle.reg_reads[FLCN_BASE + 0x12C] = hwcfg
        got = oracle.call("_nv028662rm", GPU, FLCN)
        want = (((hwcfg & 0xFF) << 4) | ((hwcfg & 0xFF) >> 6)) & 0xFF
        _require((got & 0xFF) == want, f"_nv028662rm hwcfg={hwcfg:#x} got={got:#x} want={want:#x}")
        _require(oracle.reg_trace == [("r", FLCN_BASE + 0x12C, hwcfg, 0)] and oracle.diag_calls == [], "_nv028662rm trace")
        bump("_nv028662rm")
    oracle.reset()
    oracle.w8(FLCN + 0x581, 0)
    oracle.reg_reads[FLCN_BASE + 0x12C] = 0x06
    _require((oracle.call("_nv028662rm", GPU, FLCN) & 0xFF) == 0x60, "_nv028662rm diag val")
    _require(oracle.diag_calls == [("log", 0xEB46C85, 0x3750000), ("bp", 0x375)], "_nv028662rm diag")
    bump("_nv028662rm")

    # 2. _nv028416rm: cached fast-path and native _nv028484rm miss path (incl. sticky +0x3a0).
    oracle.reset()
    oracle.w8(FLCN + 0x5D4, 0x5F)
    _require((oracle.call("_nv028416rm", GPU, FLCN) & 0xFF) == 0x5F, "_nv028416rm cached")
    _require(oracle.reg_trace == [] and oracle.events == [] and oracle.diag_calls == [], "_nv028416rm cached side effects")
    bump("_nv028416rm")
    for hwcfg, pre_3a0, want_ver, want_3a0, want_5d5, want_3ab in (
        (0x00000006, 0, 0x60, 0, 0, 0),
        (0x40000035, 0, 0x50, 1, 3, 1),
        (0x00000006, 1, 0x60, 1, 0, 0),
    ):
        oracle.reset()
        oracle.w8(FLCN + 0x3A0, pre_3a0)
        oracle.reg_reads[FLCN_BASE + 0x12C] = hwcfg
        oracle.flcnable_ver_ret = want_ver
        _require((oracle.call("_nv028416rm", GPU, FLCN) & 0xFF) == want_ver, "_nv028416rm miss")
        _require(
            (oracle.r8(FLCN + 0x5D4), oracle.r8(FLCN + 0x3A0), oracle.r8(FLCN + 0x5D5), oracle.r8(FLCN + 0x3AB))
            == (want_ver, want_3a0, want_5d5, want_3ab),
            "_nv028416rm fields",
        )
        _require(oracle.reg_trace == [("r", FLCN_BASE + 0x12C, hwcfg, 0)], "_nv028416rm reads 0x12c once")
        _require(oracle.events == [("flcnable_ver", GPU, MEMDESC)], "_nv028416rm calls flcnable+0x18")
        bump("_nv028416rm")

    # 3. _nv028623rm: DMATRFBASE (0x110) and conditional DMATRFBASE1 (0x128) for version > 0x5f.
    for cached, flcnable_ver, addr, want_hi in (
        (0x50, 0x60, 0x00000012_34567000, None),
        (0x5F, 0x60, 0x00000012_34567000, None),
        (0x60, 0x50, 0x0003AB12_34567000, 0x1AB),
        (0x00, 0x60, 0x00000112_34567000, 0x1),
        (0x00, 0x5F, 0x00000112_34567000, None),
    ):
        oracle.reset()
        oracle.w8(FLCN + 0x5D4, cached)
        oracle.flcnable_ver_ret = flcnable_ver
        oracle.reg_reads[FLCN_BASE + 0x12C] = 0x06
        oracle.call("_nv028623rm", GPU, FLCN, addr)
        expected = [(0x110, (addr >> 8) & 0xFFFFFFFF)]
        if want_hi is not None:
            expected.append((0x128, want_hi))
        _require(writes_rel() == expected, f"_nv028623rm cached={cached:#x} got={writes_rel()}")
        _require(("flcnable_ver" in [e[0] for e in oracle.events]) == (cached == 0), "_nv028623rm cache use")
        _require(any(k == "r" and o == FLCN_BASE + 0x12C for k, o, _v, _d in oracle.reg_trace) == (cached == 0), "_nv028623rm hwcfg1")
        bump("_nv028623rm")

    # 4. _nv028446rm: native _nv059506rm + _nv055388rm polling and 0x65 timeout rescue.
    for wait_idle, seq, t_seq, want, want_diags, want_delays in (
        (0, [0x0], [], STATUS_OK, 0, 0),
        (0, [0x1, 0x0], [STATUS_OK], STATUS_OK, 0, 1),
        (1, [0x2], [], STATUS_OK, 0, 0),
        (1, [0x0, 0x2], [STATUS_OK], STATUS_OK, 0, 1),
        (0, [0x1, 0x1], [STATUS_TIMEOUT], STATUS_TIMEOUT, 1, 1),
        (0, [0x1, 0x0], [STATUS_TIMEOUT], STATUS_OK, 0, 1),
        (1, [0x0, 0x2], [STATUS_TIMEOUT], STATUS_OK, 0, 1),
        (0, [0x1], [STATUS_INVALID_ARGUMENT], STATUS_INVALID_ARGUMENT, 1, 1),
    ):
        oracle.reset()
        oracle.reg_read_seq[FLCN_BASE + 0x118] = list(seq)
        oracle.timeout_seq = list(t_seq)
        got = oracle.call("_nv028446rm", GPU, FLCN, wait_idle)
        _require(got == want and seq_drained(), f"_nv028446rm idle={wait_idle} got={got:#x} want={want:#x}")
        _require(oracle.diag_calls == ([("log", 0xE8D5084, 0x5931100)] if want_diags else []), "_nv028446rm diag")
        _require(oracle.events == [("t_start",)] and oracle.delays == want_delays, "_nv028446rm side effects")
        _require(all(line == 0x590 for line in oracle.timeout_checks), "_nv028446rm line 0x590")
        bump("_nv028446rm")

    # 5. _nv028747rm: FB, coherent/non-coherent sysmem, +0x3a1 RMW, zero-base diag.
    for dma_idx, aperture, peer, flag_3a1, dma_base, old_cfg, want_cfg in (
        (6, 2, 0, 0, DMA_BASE, 0xA3, 0xA4),
        (3, 0, 0, 0, DMA_BASE, 0x12, 0x15),
        (3, 0, 1, 0, DMA_BASE, 0x11, 0x16),
        (6, 2, 0, 1, DMA_BASE, 0x03, 0x04),
        (6, 2, 0, 0, 0, 0x00, 0x04),
    ):
        oracle.reset(dma_idx=dma_idx)
        oracle.w8(FLCN + 0x3A1, flag_3a1)
        oracle.w32(FLCN + 0x550, dma_base)
        oracle.reg_reads[dma_base + dma_idx * 4] = old_cfg
        oracle.reg_reads[dma_base + 0x24] = 0x11
        oracle.call("_nv028747rm", GPU, FLCN, dma_idx, aperture, peer)
        expected = [(dma_base + 0x24, 0x91), (FLCN_BASE + 0x10C, 0)] if flag_3a1 else []
        expected.append((dma_base + dma_idx * 4, want_cfg))
        _require(writes_rel(0) == expected, f"_nv028747rm got={writes_rel(0)} want={expected}")
        want_diag = [("log", 0xE8D5084, 0x6260000), ("bp", 0x626)] if dma_base == 0 else []
        _require(oracle.diag_calls == want_diag, "_nv028747rm diag")
        bump("_nv028747rm")

    # 6. _nv028400rm: full bootstrap with native helper chain.
    oracle.reset(dma_idx=6, code_size=0x180, code_off=0x400, data_off=0x800)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK, "_nv028400rm happy")
    _require(
        writes_rel() == [
            (0x10C, 1), (0x110, oracle.dma_addr >> 8),
            (0x114, 0), (0x11C, 0x800), (0x118, 0x6600),
            (0x114, 0), (0x11C, 0x400), (0x118, 0x6610),
            (0x114, 0x100), (0x11C, 0x500), (0x118, 0x6610),
            (0x104, 0),
        ],
        f"_nv028400rm happy writes={writes_rel()}",
    )
    _require(("flcn_start", GPU, FLCN) in oracle.events and oracle.diag_calls == [], "_nv028400rm started")
    bump("_nv028400rm")

    # dma_idx=3 + +0x3a6=0 exercises native _nv028779rm idle polling and cmd encoding.
    oracle.reset(dma_idx=3, code_size=0x100, code_off=0x200, data_off=0x600)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.w8(FLCN + 0x3A6, 0)
    oracle.reg_read_seq[FLCN_BASE + 0x118] = [0x0, 0x0, 0x2, 0x2]
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK and seq_drained(), "_nv028400rm dma3")
    w = writes_rel()
    _require((0x10C, 0) in w and (0x118, 0x6600) in w and (0x118, 0x3610) in w, "_nv028400rm dma3 cmds")
    _require(oracle.timeout_checks == [0xD7E], "_nv028400rm _nv028779rm poll line")
    bump("_nv028400rm")

    # code_size=0 skips IMEM loop; +0x3ae tail-calls _nv028399rm.
    oracle.reset(code_size=0)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK, "_nv028400rm zero code")
    _require((0x118, 0x6600) in writes_rel() and (0x118, 0x6610) not in writes_rel(), "_nv028400rm zero code writes")
    bump("_nv028400rm")

    oracle.reset()
    oracle.w8(FLCN + 0x3AE, 1)
    _require(oracle.call("_nv028400rm", GPU, FLCN) == 0x42 and oracle.events == [("flcn_399", GPU, FLCN)], "_nv028400rm +0x3ae")
    bump("_nv028400rm")

    # +0x3ad=1 with +0x3a4=0 (distinct dma_addr proves mem_phys supplies DMATRFBASE) and +0x3a4=1.
    oracle.reset(dma_idx=6, code_size=0x100)
    oracle.dma_addr = 0x9988770000
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.w8(FLCN + 0x3AD, 1)
    oracle.w8(FLCN + 0x3A4, 0)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    oracle.reg_reads[DMA_BASE + 24] = 0x13
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK, "_nv028400rm +0x3ad/+0x3a4=0")
    _require(("mem_aperture", CTX) in oracle.events and ("mem_phys", CTX, 1, 0) in oracle.events, "_nv028400rm ctx events")
    _require(oracle.reg_values.get(DMA_BASE + 24) == 0x14 and (0x110, 0x99887700) in writes_rel(), "_nv028400rm ctx dma")
    bump("_nv028400rm")

    oracle.reset(dma_idx=6, code_size=0x100)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.w8(FLCN + 0x3AD, 1)
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK and ("flcn_a8", GPU, FLCN, 6) in oracle.events, "_nv028400rm +0x3ad/+0x3a4=1")
    bump("_nv028400rm")

    # IMEM overflow (0x5b after DMEM 0x6600), early/DMEM/IMEM timeouts (0x65), vGPU bypass.
    oracle.reset(code_size=0x2000)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.imem_bytes = 0x1000
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OUT_OF_RANGE, "_nv028400rm imem overflow")
    _require((0x118, 0x6600) in writes_rel() and not any(e[0] == "flcn_start" for e in oracle.events), "_nv028400rm overflow order")
    bump("_nv028400rm")

    oracle.reset(code_size=0x100)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x1
    oracle.timeout_seq = [STATUS_TIMEOUT]
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_TIMEOUT, "_nv028400rm dmatrf timeout")
    _require((0x118, 0x6600) not in writes_rel() and not any(e[0] == "flcn_start" for e in oracle.events), "_nv028400rm early abort")
    bump("_nv028400rm")

    oracle.reset(code_size=0x100)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.w8(FLCN + 0x3A6, 0)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x0
    oracle.timeout_seq = [STATUS_TIMEOUT]
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_TIMEOUT, "_nv028400rm dmem idle timeout")
    _require(("log", 0xEB46C85, 0xD800000) in oracle.diag_calls, "_nv028400rm dmem idle diag")
    bump("_nv028400rm")

    oracle.reset(code_size=0x100)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.w8(FLCN + 0x3A6, 0)
    oracle.reg_read_seq[FLCN_BASE + 0x118] = [0x0, 0x2, 0x0]
    oracle.timeout_seq = [STATUS_TIMEOUT]
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_TIMEOUT and seq_drained(), "_nv028400rm imem idle timeout")
    _require((0x118, 0x6610) in writes_rel() and not any(e[0] == "flcn_start" for e in oracle.events), "_nv028400rm imem abort")
    bump("_nv028400rm")

    oracle.reset(code_size=0x100)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.w8(FLCN + 0x3A6, 0)
    oracle.w8(GPU + 0x4DE4, 1)
    oracle.w32(FLCN + 0x5EC, 0xD3BFB400)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x0
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK and oracle.timeout_checks == [], "_nv028400rm _nv028779rm bypass")
    bump("_nv028400rm")

    # SLI broadcast path ([gpu+0xcac] != 0x20), non-target skip, domain clamp (>= 0xd -> 0), diags.
    oracle.reset(code_size=0x100)
    oracle.w32(GPU + 0xCAC, 0x21)
    oracle.w32(FLCN + 0x558, 0xD)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.sli_has_more, oracle.sli_gpu_queue = 1, [GPU2, 0]
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK, "_nv028400rm sli")
    _require(("sli_unlock", 0) in oracle.events and ("sli_unlock", 1) in oracle.events, "_nv028400rm sli events")
    _require(all(d == 0 for k, _o, _v, d in oracle.reg_trace if k == "w"), "_nv028400rm dom clamp all")
    bump("_nv028400rm")

    oracle.reset(code_size=0x100)
    oracle.w32(GPU + 0xCAC, 0x21)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.sli_has_more, oracle.sli_is_target, oracle.sli_gpu_queue = 1, 0, [GPU2, 0]
    oracle.w8(GPU2 + 0x90C, 0)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK, "_nv028400rm sli skip")
    _require(
        (0x118, 0x6600) not in writes_rel() and (0x118, 0x6610) in writes_rel() and ("sli_unlock", 1) in oracle.events,
        "_nv028400rm sli skip writes",
    )
    bump("_nv028400rm")

    oracle.reset(code_size=0x100)
    oracle.w32(GPU + 0xCAC, 0x21)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.w8(FLCN + 0x581, 0)
    oracle.w64(FLCN + 0x5F0, 0)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    _require(oracle.call("_nv028400rm", GPU, FLCN) == STATUS_OK, "_nv028400rm non-sli fallback")
    _require(("bp", 0x4CA) in oracle.diag_calls and ("bp", 0x357) in oracle.diag_calls, "_nv028400rm diags")
    bump("_nv028400rm")

    # 7. _nv028401rm: non-LS tail-call to _nv028400rm and LS bootstrap branches (mask 0x118020).
    oracle.reset(code_size=0x100)
    oracle.w8(FLCN + 0x5D4, 0x50)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x2
    _require(oracle.call("_nv028401rm", GPU, FLCN) == STATUS_OK, "_nv028401rm non-LS")
    _require(oracle.events[0] == ("flcn_218", GPU, FLCN) and ("flcn_start", GPU, FLCN) in oracle.events, "_nv028401rm non-LS events")
    bump("_nv028401rm")

    for bus_ptr, bus_ret, flcn_608, expect_base in (
        (0, 0, 0, True), (BUS_OBJ, 0, 5, True), (BUS_OBJ, 1, 4, True), (BUS_OBJ, 1, 0x15, True),
        (BUS_OBJ, 1, 5, False), (BUS_OBJ, 1, 15, False), (BUS_OBJ, 1, 16, False), (BUS_OBJ, 1, 20, False),
    ):
        oracle.reset(code_size=0x100, code_off=0x440)
        oracle.w8(FLCN + 0x3A7, 1)
        oracle.w8(FLCN + 0x5D4, 0x50)
        oracle.w64(GPU + 0x2308, bus_ptr)
        oracle.bus_4f8_ret = bus_ret
        oracle.w32(FLCN + 0x608, flcn_608)
        oracle.reg_reads[FLCN_BASE + 0x118] = 0x0
        _require(oracle.call("_nv028401rm", GPU, FLCN) == STATUS_OK, "_nv028401rm LS")
        w = writes_rel()
        _require(any(off == 0x110 for off, _v in w) == expect_base, f"_nv028401rm LS 608={flcn_608}")
        _require((0x114, 0) in w and (0x11C, 0x440) in w, "_nv028401rm LS offsets")
        _require(("mem_flush", GPU, MEMDESC) in oracle.events and ("flcn_start", GPU, FLCN) in oracle.events, "_nv028401rm LS events")
        bump("_nv028401rm")

    oracle.reset()
    oracle.w8(FLCN + 0x3A7, 1)
    oracle.reg_reads[FLCN_BASE + 0x118] = 0x1
    oracle.timeout_seq = [STATUS_TIMEOUT]
    _require(oracle.call("_nv028401rm", GPU, FLCN) == STATUS_TIMEOUT, "_nv028401rm LS timeout")
    _require(writes_rel() == [] and not any(e[0] == "flcn_start" for e in oracle.events), "_nv028401rm LS timeout clean")
    bump("_nv028401rm")

    # 8. _nv029044rm (void): bare-metal, offset mask, vGPU allowlist, sec+0x108, native _nv028943rm table.
    oracle.reset()
    oracle.reg_reads[0x21D68] = 0x12345678
    oracle.call("_nv029044rm", GPU, FUSE, 0x1D68, OUT, 0)
    _require(oracle.r32(OUT) == 0x12345678 and oracle.events == [("fuse_addr", 0xD68)], "_nv029044rm masked")
    bump("_nv029044rm")

    for off, allowed in (
        (0xD68, False), (0xD38, True),  (0xC14, True),  (0xC18, True),  (0xD70, True),
        (0xDAF, True),  (0xD6F, False), (0xDB0, False), (0xC38, True),  (0xCB7, True),
        (0xC37, False), (0xCB8, False), (0xC0C, True),  (0xC1C, True),  (0xC0D, False),
    ):
        oracle.reset()
        oracle.w8(GPU + 0x4DE4, 1)
        oracle.w32(OUT, 0xDEADBEEF)
        oracle.reg_reads[0x21000 + off] = 0xA5A50000 | off
        oracle.call("_nv029044rm", GPU, FUSE, off, OUT, 0)
        want = (0xA5A50000 | off) if allowed else 0
        _require(oracle.r32(OUT) == want and len(oracle.reg_trace) == (1 if allowed else 0), f"_nv029044rm vgpu {off:#x}")
        bump("_nv029044rm")

    for sec_ret, tbl_idx, expect_tbl in ((1, 1, True), (0, 2, False)):
        oracle.reset()
        oracle.w8(SEC_OBJ + 0x108, 1)
        oracle.sec_100_ret = sec_ret
        oracle.w64(FUSE + 0x2F0, FUSE_TBL)
        oracle.w32(FUSE + 0x2EC, 2)
        oracle.w64(FUSE_TBL + 0x88 + 0x50, FUSE_OBJ)
        oracle.reg_reads[0x21D68] = 0x55AA55AA
        oracle.call("_nv029044rm", GPU, FUSE, 0xD68, OUT, tbl_idx)
        _require(oracle.r32(OUT) == (0xCAFEBABE if expect_tbl else 0x55AA55AA), "_nv029044rm table val")
        _require(("sec_100", GPU, SEC_OBJ, 0) in oracle.events, "_nv029044rm sec event")
        _require((("bp", 0x8B) in oracle.diag_calls) == bool(sec_ret), "_nv029044rm sec diag")
        _require((("bp", 0xF0) in oracle.diag_calls) == (not expect_tbl), "_nv029044rm oob diag")
        bump("_nv029044rm")

    # 9. _nv030518rm: all 18 table entries + unknown base -> 0xb33b1500.
    for base, want in EXPECTED_LOOKUP_TABLE:
        oracle.reset()
        got = oracle.call("_nv030518rm", GPU, base)
        _require(got == want, f"_nv030518rm base={base:#x} got={got:#x} want={want:#x}")
        bump("_nv030518rm")
    for bad in (0x0, 0x1D4000, 0xFFFFFFFF):
        oracle.reset()
        _require(oracle.call("_nv030518rm", GPU, bad) == ENG_INVALID, f"_nv030518rm bad={bad:#x}")
        bump("_nv030518rm")

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=None, help="Path to stock 580.178.04 nv-kernel.o_binary.")
    parser.add_argument("--json", action="store_true", help="Emit summary as JSON.")
    args = parser.parse_args(argv)

    binary = args.binary if args.binary is not None else resolve_580_binary()
    oracle = StockOracle(binary)
    checks = run_checks(oracle)
    total = sum(checks.values())
    if args.json:
        print(json.dumps({"sha256": oracle.sha256, "symbols": list(VERIFIED_SYMBOLS), "total_checks": total, "checks": checks}, indent=2))
    else:
        print(f"OK: {total} GP104 OBJMSENC helper binary oracle checks passed across {len(VERIFIED_SYMBOLS)} symbols")
        for sym, count in checks.items():
            print(f"  {sym}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
