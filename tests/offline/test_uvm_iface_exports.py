#!/usr/bin/env python3
"""Host C unit and symbol-parity tests for kernel-open/nvidia/uvm_iface_exports.c."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
from build_parity_ledger import strip_rust_comments  # noqa: E402
from check_drm_ioctl_abi import strip_c_comments  # noqa: E402

UVM_EXPORTS_C = REPO_ROOT / "kernel-open/nvidia/uvm_iface_exports.c"
UVM_FFI_RS = REPO_ROOT / "src/nvidia/kernel/uvm_interface_ffi.rs"
NVIDIA_MAKEFILE = REPO_ROOT / "src/nvidia/Makefile"
SUBPROCESS_TIMEOUT = 60

MOCK_TYPES_H = r"""
#ifndef MOCK_LINUX_TYPES_H
#define MOCK_LINUX_TYPES_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
#endif
"""

MOCK_GFP_H = r"""
#ifndef MOCK_LINUX_GFP_H
#define MOCK_LINUX_GFP_H
#include <linux/types.h>
void free_pages_exact(void *virt, size_t size);
#endif
"""

MOCK_MODULE_H = r"""
#ifndef MOCK_LINUX_MODULE_H
#define MOCK_LINUX_MODULE_H
#define EXPORT_SYMBOL(sym)
#endif
"""

TEST_MAIN_C = r"""
#include <assert.h>
#include <stdio.h>
#include <linux/gfp.h>
#include <linux/types.h>

void nv_rs_uvm_free_pages_exact(size_t ptr, size_t size);

static int mock_free_calls = 0;
static void *mock_last_virt = NULL;
static size_t mock_last_size = 0;

void free_pages_exact(void *virt, size_t size)
{
    mock_free_calls++;
    mock_last_virt = virt;
    mock_last_size = size;
}

int main(void)
{
    /* Zero ptr or zero size must be a no-op without calling free_pages_exact. */
    nv_rs_uvm_free_pages_exact(0, 0);
    nv_rs_uvm_free_pages_exact(0, 4096);
    nv_rs_uvm_free_pages_exact(0x10000UL, 0);
    assert(mock_free_calls == 0);

    /* Non-zero ptr and size forwards exact pointer and length. */
    nv_rs_uvm_free_pages_exact(0x12340000UL, 65536);
    assert(mock_free_calls == 1);
    assert(mock_last_virt == (void *)(uintptr_t)0x12340000UL);
    assert(mock_last_size == 65536);

    puts("uvm_iface_exports host tests: ok");
    return 0;
}
"""


def makefile_uses_auto_exports(makefile: str) -> bool:
    recipes = "\n".join(line.partition("#")[0] for line in
                        makefile.replace("\\\n", " ").splitlines() if line.startswith("\t"))
    has_generator = bool(
        re.search(
            r"prepare_kernel_archive\.py[^\n]*--exports-out\s+\$\(OUT\)/nv-rust\.exports\.rsp",
            recipes,
        )
    )
    has_rsp_link = bool(re.search(r"@\$\(OUT\)/nv-rust\.exports\.rsp\b", recipes))
    has_manual_list = bool(
        re.search(r"\$\(foreach name,[^,]+,\s*-u nv_rs_\$\(name\)\)", recipes)
    )
    return has_generator and has_rsp_link and not has_manual_list


class UvmIfaceExportsTests(unittest.TestCase):
    def test_commented_declaration_or_export_breaks_parity(self):
        read_text = Path.read_text
        mutations = (
            (UVM_EXPORTS_C, "EXPORT_SYMBOL(nv_rs_uvm_iface_register_gpu);", "// {}"),
            (UVM_EXPORTS_C, "extern u32 nv_rs_uvm_iface_register_gpu", "/* {} */"),
            (UVM_FFI_RS, 'pub unsafe extern "C" fn nv_rs_uvm_iface_register_gpu(', "/* /* nested */ {} */"),
        )
        for path, target, comment in mutations:
            with self.subTest(target=target):
                original = read_text(path, encoding="utf-8")
                line = next(line for line in original.splitlines() if line.startswith(target))
                mutated = original.replace(line, comment.format(line), 1)

                def read_mutated(file, *args, _mutated=mutated, _path=path, **kwargs):
                    return _mutated if file == _path else read_text(file, *args, **kwargs)

                with patch.object(Path, "read_text", read_mutated), self.assertRaisesRegex(AssertionError, "diverged"):
                    self.test_uvm_iface_symbol_parity_across_c_rust_and_makefile()

    def test_only_active_auto_export_recipes_count(self):
        good = (
            "# $(foreach name,uvm_iface_commented,-u nv_rs_$(name))\n"
            "\tpython3 prepare_kernel_archive.py $< $@ --exports-out $(OUT)/nv-rust.exports.rsp\n"
            "\t$(LD) -r @$(OUT)/nv-rust.exports.rsp -o $@\n"
        )
        self.assertTrue(makefile_uses_auto_exports(good))
        bad = (
            good
            + "\t$(LD) $(foreach name,uvm_iface_one \\\n"
            "\tuvm_iface_two,-u nv_rs_$(name)) # uvm_iface_inline_comment\n"
        )
        self.assertFalse(makefile_uses_auto_exports(bad))

    def test_uvm_iface_symbol_parity_across_c_rust_and_makefile(self) -> None:
        c_src = strip_c_comments(UVM_EXPORTS_C.read_text(encoding="utf-8"))
        rust_src = strip_rust_comments(UVM_FFI_RS.read_text(encoding="utf-8"), block_comment_gap=" ")
        mk_src = NVIDIA_MAKEFILE.read_text(encoding="utf-8")

        c_externs = set(re.findall(r"extern\s+[^(]+\b(nv_rs_uvm_iface_\w+)\s*\(", c_src))
        c_exports = set(re.findall(r"EXPORT_SYMBOL\(\s*(nv_rs_uvm_iface_\w+)\s*\)", c_src))
        rust_fns = set(
            re.findall(
                r'no_mangle[\s\S]{0,200}?pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(nv_rs_uvm_iface_\w+)\s*\(',
                rust_src,
            )
        )

        self.assertGreaterEqual(len(c_exports), 76)
        self.assertEqual(c_externs, c_exports, "C extern declarations and EXPORT_SYMBOL list diverged")
        self.assertEqual(c_exports, rust_fns, "uvm_iface_exports.c and uvm_interface_ffi.rs diverged")
        self.assertTrue(
            makefile_uses_auto_exports(mk_src),
            "src/nvidia/Makefile must derive -u nv_rs_* exports via prepare_kernel_archive.py --exports-out $(OUT)/nv-rust.exports.rsp with no manual foreach list",
        )

    @unittest.skipUnless(shutil.which("cc"), "requires C compiler")
    def test_uvm_free_pages_exact_and_c_compilation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = root / "include/linux"
            inc.mkdir(parents=True)
            (inc / "types.h").write_text(MOCK_TYPES_H, encoding="utf-8")
            (inc / "gfp.h").write_text(MOCK_GFP_H, encoding="utf-8")
            (inc / "module.h").write_text(MOCK_MODULE_H, encoding="utf-8")

            main_c = root / "test_main.c"
            main_c.write_text(TEST_MAIN_C, encoding="utf-8")
            exe = root / "uvm_iface_exports_test"

            compile_res = subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    "-UNDEBUG",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wmissing-prototypes",
                    "-Wstrict-prototypes",
                    "-I",
                    str(root / "include"),
                    str(UVM_EXPORTS_C),
                    str(main_c),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=SUBPROCESS_TIMEOUT,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"compile failed:\n{compile_res.stderr}",
            )

            run_res = subprocess.run(
                [str(exe)],
                capture_output=True,
                text=True,
                check=False,
                timeout=SUBPROCESS_TIMEOUT,
            )
            self.assertEqual(
                run_res.returncode,
                0,
                f"test binary failed:\nstdout:\n{run_res.stdout}\nstderr:\n{run_res.stderr}",
            )
            self.assertIn("uvm_iface_exports host tests: ok", run_res.stdout)


if __name__ == "__main__":
    unittest.main()
