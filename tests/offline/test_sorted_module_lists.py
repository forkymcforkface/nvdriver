"""Keep top-level module declaration lists sorted to avoid EOF merge conflicts."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
MOD_DECL_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
ATTR_OR_DOC_RE = re.compile(r"^(?:#\[|///)")


def parse_top_level_mods(text: str) -> tuple[list[str], list[tuple[int, str]]]:
    """Return (module_names_in_order, stray_mods_after_non_mod_items).

    Tracks only column-0 `mod <name>;` / `pub mod <name>;` declarations outside
    inline `{ ... }` blocks. Attributes (`#[...]`) and doc comments (`///`)
    immediately preceding a module declaration are treated as part of it.
    """
    names: list[str] = []
    stray: list[tuple[int, str]] = []
    seen_mod = False
    after_other = False
    brace_depth = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if brace_depth == 0:
            match = MOD_DECL_RE.match(line)
            if match:
                mod_name = match.group(1)
                names.append(mod_name)
                if after_other:
                    stray.append((lineno, mod_name))
                seen_mod = True
                continue
            if seen_mod and stripped and not ATTR_OR_DOC_RE.match(stripped) and not stripped.startswith("//"):
                after_other = True
        brace_depth += line.count("{") - line.count("}")
        if brace_depth < 0:
            brace_depth = 0
    return names, stray


def check_sorted_module_list(text: str) -> list[str]:
    names, stray = parse_top_level_mods(text)
    errors: list[str] = []
    if stray:
        formatted = ", ".join(f"{name} (line {line})" for line, name in stray)
        errors.append(f"top-level mod declarations appended after non-module code: {formatted}")
    expected = sorted(names)
    if names != expected:
        for idx, (got, want) in enumerate(zip(names, expected)):
            if got != want:
                errors.append(
                    f"module list not sorted at index {idx}: found '{got}', expected '{want}'"
                )
                break
    return errors


class SortedModuleListsTests(unittest.TestCase):
    def test_gpu_rs_module_list_is_sorted_and_contiguous(self) -> None:
        gpu_rs = REPO_ROOT / "src/nvidia/src/gpu.rs"
        self.assertEqual(check_sorted_module_list(gpu_rs.read_text(encoding="utf-8")), [])

    def test_kernel_lib_rs_module_list_is_sorted_and_contiguous(self) -> None:
        lib_rs = REPO_ROOT / "src/nvidia/kernel/lib.rs"
        self.assertEqual(check_sorted_module_list(lib_rs.read_text(encoding="utf-8")), [])

    def test_parser_accepts_sorted_with_attrs_and_ignores_inline_mods(self) -> None:
        sample = (
            "//! header\n"
            "pub mod alpha;\n"
            "#[cfg(test)]\n"
            "pub mod beta;\n"
            "/// docs\n"
            "mod gamma;\n"
            "pub enum Foo { A }\n"
            "#[cfg(test)]\n"
            "mod tests {\n"
            "    mod inner;\n"
            "}\n"
        )
        self.assertEqual(parse_top_level_mods(sample), (["alpha", "beta", "gamma"], []))
        self.assertEqual(check_sorted_module_list(sample), [])

    def test_checker_reports_unsorted_and_eof_append(self) -> None:
        unsorted = "pub mod beta;\npub mod alpha;\n"
        errs = check_sorted_module_list(unsorted)
        self.assertEqual(len(errs), 1)
        self.assertIn("found 'beta', expected 'alpha'", errs[0])

        stray = "pub mod alpha;\npub enum Foo { A }\npub mod beta;\n"
        errs2 = check_sorted_module_list(stray)
        self.assertEqual(len(errs2), 1)
        self.assertIn("beta (line 3)", errs2[0])


if __name__ == "__main__":
    unittest.main()
