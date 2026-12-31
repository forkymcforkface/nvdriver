#!/usr/bin/env python3
"""Offline symbol-parity tests for modeset_iface_exports.c, modeset_ffi.rs, and src/nvidia/Makefile."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_NVIDIA = REPO_ROOT / "kernel-open/nvidia"
MODESET_EXPORTS_C = KERNEL_NVIDIA / "modeset_iface_exports.c"
MODESET_FFI_RS = REPO_ROOT / "src/nvidia/kernel/modeset_ffi.rs"
NVIDIA_MAKEFILE = REPO_ROOT / "src/nvidia/Makefile"


def _makefile_uses_auto_exports(mk_src: str) -> bool:
    active_lines = [line for line in mk_src.splitlines() if not line.lstrip().startswith("#")]
    joined = "\n".join(active_lines).replace("\\\n", " ")
    has_generator = bool(
        re.search(
            r"prepare_kernel_archive\.py[^\n]*--exports-out\s+\$\(OUT\)/nv-rust\.exports\.rsp",
            joined,
        )
    )
    has_rsp_link = bool(re.search(r"@\$\(OUT\)/nv-rust\.exports\.rsp\b", joined))
    has_manual_list = bool(
        re.search(
            r"\$\(\s*foreach\s+\w+\s*,[^,]+,\s*-u\s+nv_rs_\$\(\w+\)\s*\)",
            joined,
        )
    )
    return has_generator and has_rsp_link and not has_manual_list


def _strip_c_comments_and_extern_decls(src: str) -> str:
    no_comments = re.sub(r"/\*.*?\*/|//[^\n]*", "", src, flags=re.S)
    return re.sub(r"\bextern\b[^;{]*;", "", no_comments, flags=re.S)


class ModesetIfaceExportsParityTests(unittest.TestCase):
    def test_modeset_exports_match_rust_ffi_and_makefile(self) -> None:
        c_src = MODESET_EXPORTS_C.read_text(encoding="utf-8")
        rust_src = MODESET_FFI_RS.read_text(encoding="utf-8")
        mk_src = NVIDIA_MAKEFILE.read_text(encoding="utf-8")

        c_externs = set(re.findall(r"extern\s+[^(]+\b(nv_rs_\w+)\s*\(", c_src))
        c_exports = set(re.findall(r"EXPORT_SYMBOL(?:_GPL)?\(\s*(nv_rs_\w+)\s*\)", c_src))
        rust_fns = set(
            re.findall(
                r'no_mangle[\s\S]{0,200}?pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(nv_rs_\w+)\s*\(',
                rust_src,
            )
        )

        self.assertGreaterEqual(len(c_externs), 150)
        self.assertTrue(
            _makefile_uses_auto_exports(mk_src),
            "src/nvidia/Makefile must derive -u nv_rs_* exports via prepare_kernel_archive.py --exports-out $(OUT)/nv-rust.exports.rsp with no manual foreach list",
        )
        self.assertEqual(
            c_externs - c_exports,
            set(),
            "C extern declarations in modeset_iface_exports.c missing EXPORT_SYMBOL",
        )
        self.assertEqual(
            c_externs - rust_fns,
            set(),
            "C extern declarations in modeset_iface_exports.c missing #[unsafe(no_mangle)] definitions in modeset_ffi.rs",
        )

        # Every Rust FFI function not exported to nvidia_rs_modeset.ko must still be referenced
        # internally by kernel-open/nvidia/*.c (e.g. pci_driver.c / gpu_owner.c lifecycle hooks).
        other_c_src = "\n".join(
            _strip_c_comments_and_extern_decls(path.read_text(encoding="utf-8"))
            for path in sorted(KERNEL_NVIDIA.glob("*.c"))
            if path != MODESET_EXPORTS_C
        )
        orphaned = sorted(
            sym for sym in (rust_fns - c_externs) if not re.search(rf"\b{re.escape(sym)}\b", other_c_src)
        )
        self.assertEqual(
            orphaned,
            [],
            f"modeset_ffi.rs symbols neither exported in modeset_iface_exports.c nor referenced in kernel-open/nvidia/*.c: {orphaned}",
        )

    def test_helpers_ignore_makefile_comments_and_c_extern_decls(self) -> None:
        good_mk = (
            "# $(foreach name,modeset_commented,-u nv_rs_$(name))\n"
            "\tpython3 prepare_kernel_archive.py $< $@ --exports-out $(OUT)/nv-rust.exports.rsp\n"
            "\t$(LD) -r @$(OUT)/nv-rust.exports.rsp -o $@\n"
        )
        self.assertTrue(_makefile_uses_auto_exports(good_mk))
        manual_mk = (
            good_mk
            + "\t$(LD) -r $(foreach name,modeset_real nvkms_real,-u nv_rs_$(name)) -o $@\n"
        )
        self.assertFalse(_makefile_uses_auto_exports(manual_mk))

        decl_only = (
            "/* nv_rs_modeset_retire_gpu() */\n"
            "// nv_rs_modeset_retire_gpu()\n"
            "extern bool nv_rs_modeset_retire_gpu(u32 gpu_id);\n"
        )
        self.assertNotIn("nv_rs_modeset_retire_gpu", _strip_c_comments_and_extern_decls(decl_only))
        with_call = decl_only + "void f(u32 id) { while (!nv_rs_modeset_retire_gpu(id)) {} }\n"
        self.assertIn("nv_rs_modeset_retire_gpu", _strip_c_comments_and_extern_decls(with_call))


if __name__ == "__main__":
    unittest.main()
