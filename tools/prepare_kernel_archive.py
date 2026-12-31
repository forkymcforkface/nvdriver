#!/usr/bin/env python3
"""Leave strlen to Linux instead of linking Rust's precompiled, unhardened copy.

Select by exported symbol, not compiler-specific archive member hashes. Refuse
an unexpected layout rather than removing another helper along with strlen.
Only the generated copy is modified; the rustc archive remains intact.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


TOOL_TIMEOUT = 60


def prepare(
    source: Path,
    destination: Path,
    ar: str = "ar",
    nm: str = "nm",
    exports_out: Path | None = None,
) -> list[str]:
    if not source.is_file():
        raise FileNotFoundError(f"source archive not found: {source}")
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must differ")
    output = subprocess.check_output(
        [nm, "--format=posix", "--print-file-name", "--extern-only", "--defined-only", str(source)],
        text=True, env=dict(os.environ, LC_ALL="C"), timeout=TOOL_TIMEOUT,
    )
    pattern = re.compile(re.escape(str(source)) + r"\[(.+)\]: (\S+)\s+(\S)(?:\s|$)")
    exports = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        match = pattern.match(line)
        if not match:
            hint = ""
            if "plugin" in line:
                hint = (
                    f"\n{nm} could not read a member through its linker plugin (an LLVM plugin"
                    " older than rustc's LLVM does this for LTO objects). Use an nm that"
                    " matches rustc, for example NM=llvm-nm or --nm llvm-nm."
                )
            raise ValueError(f"unrecognised nm archive output: {line}{hint}")
        member, symbol, kind = match.groups()
        exports.setdefault(member, set()).add((symbol, kind))
    kernel_c_builtins = {"strlen", "memcpy", "memmove", "memset", "memcmp", "bcmp"}
    remove = [
        member
        for member, symbols in exports.items()
        if any(s in kernel_c_builtins for s, _ in symbols)
    ]
    members = subprocess.check_output(
        [ar, "t", str(source)], text=True, env=dict(os.environ, LC_ALL="C"), timeout=TOOL_TIMEOUT
    ).splitlines()
    for member in remove:
        sym_names = {s for s, _ in exports[member]}
        sym_kinds = {k for _, k in exports[member]}
        if (
            not member.startswith("compiler_builtins-")
            or not sym_names.issubset(kernel_c_builtins)
            or not sym_kinds.issubset({"W", "T"})
            or members.count(member) != 1
        ):
            raise ValueError(f"cannot safely omit builtin member {member}: {sorted(exports[member])}")
    removed_set = set(remove)
    kept_nv_rs = sorted({
        symbol
        for member, symbols in exports.items()
        if member not in removed_set
        for symbol, kind in symbols
        if symbol.startswith("nv_rs_") and kind in {"T", "W", "D", "R", "B"}
    })
    if exports_out is not None:
        if exports_out.resolve() in (source.resolve(), destination.resolve()):
            raise ValueError("exports response file must differ from source and destination")
        if not kept_nv_rs:
            raise ValueError(f"no defined nv_rs_* export symbols found in {source}")
        exports_out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=exports_out.parent) as directory:
            rsp_tmp = Path(directory) / "exports.rsp"
            rsp_tmp.write_text("".join(f"-u {sym}\n" for sym in kept_nv_rs), encoding="utf-8")
            rsp_tmp.replace(exports_out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "kernel.a"
        shutil.copyfile(source, temporary)
        if remove:
            subprocess.run([ar, "d", str(temporary), *remove], check=True, timeout=TOOL_TIMEOUT)
        temporary.replace(destination)
    return kept_nv_rs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--ar", default="ar")
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--exports-out", type=Path, default=None)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.ar, args.nm, args.exports_out)


if __name__ == "__main__":
    main()
