#!/usr/bin/env python3
"""Offline tests for tools/cuda_p4_extended_parity.c and compare_cuda_p4_extended.py."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from compare_cuda_p4_extended import BOOL_CHECKS, DIGEST_KEYS, main

REPO = Path(__file__).resolve().parents[2]


def make_log(arm, overrides=None, drop_marker=None):
    payload = {
        "passed": True,
        "cc": "6.1",
        "vmm_fd_supported": 1,
        "mempool_supported": 1,
        "cublas_int8_skipped": False,
        "cublaslt_algo_found": 1,
        **dict.fromkeys(BOOL_CHECKS, True),
        **{k: f"0x{(idx + 1):016x}" for idx, k in enumerate(DIGEST_KEYS)},
    }
    if overrides:
        payload.update(overrides)

    lines = []

    def step(name, *out):
        lines.extend((f"P4_STEP_BEGIN {name}", *out, f"P4_STEP_END {name} rc=0"))

    gen = "a" * 64
    lines.extend((
        "P4_HOST_BDF=0000:01:00.0",
        f"P4_GENERATION={gen}",
        f"P4_INPUTS_SHA256={gen}",
    ))
    step("verify-inputs")
    step("verify-mounted-inputs")
    step("shm-reexec")
    step("drm-insmod")
    lines.append(f"P4_MODE={arm} KERNEL=5.15.0-204-generic BDF=0000:01:00.0")
    lines.append("P4_WORKLOAD_SET=cuda")
    step(f"{arm}-insmod")
    if arm == "stock":
        step("stock-uvm-insmod")
    step("nvidia-smi", "Tesla P4, 580.178.04, 7599 MiB")
    step("cuda-extended", json.dumps(payload, sort_keys=True))
    step("nvidia-smi-after", "Tesla P4, 580.178.04, 7599 MiB")
    lines.append("P4_EXTENDED_PASS")
    if arm == "stock":
        step("stock-uvm-rmmod")
    else:
        step("rust-prepare-remove")
        step("rust-unbind")
    step(f"{arm}-rmmod")
    step("drm-rmmod")
    lines.extend(("P4_TEARDOWN_EXIT=0", "P4_GUEST_EXIT=0", "P4_QEMU_EXIT=0"))
    text = "\r\n".join(lines) + "\r\n"
    if drop_marker:
        text = text.replace(drop_marker, "")
    return text


class ExtendedParityTest(unittest.TestCase):
    def compare(self, rust_log, stock_log=None):
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "stock.log"
            rp = Path(tmp) / "rust.log"
            sp.write_text(stock_log or make_log("stock"))
            rp.write_text(rust_log)
            with patch("sys.argv", ["compare_cuda_p4_extended.py", str(sp), str(rp)]), contextlib.redirect_stdout(
                io.StringIO()
            ) as out:
                rc = main()
        return rc, json.loads(out.getvalue())

    def test_c_source_compiles_with_werror(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_bin = Path(tmp) / "cuda_p4_extended_parity"
            proc = subprocess.run(
                [
                    "cc",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pthread",
                    str(REPO / "tools" / "cuda_p4_extended_parity.c"),
                    "-ldl",
                    "-lm",
                    "-o",
                    str(out_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_bin.exists())

    def test_matching_extended_logs_pass(self):
        rc, report = self.compare(make_log("rust"))
        self.assertEqual(rc, 0)
        self.assertTrue(report["compute_match"])
        self.assertEqual(report["differences"], {})

    def test_digest_mismatch_fails(self):
        rc, report = self.compare(make_log("rust", overrides={"cufft_r2c_digest": "0xdeadbeefcafebabe"}))
        self.assertEqual(rc, 1)
        self.assertFalse(report["compute_match"])
        self.assertIn("extended", report["differences"])

    def test_invalid_or_incomplete_logs_rejected(self):
        for kwargs in (
            {"overrides": {"passed": False}},
            {"overrides": {"vmm_fd_ipc_ok": False}},
            {"overrides": {"uvm_pingpong_ok": False}},
            {"overrides": {"vram_highwater_ok": False}},
            {"overrides": {"cusparse_broad_ok": False}},
            {"overrides": {"cusolver_broad_ok": False}},
            {"overrides": {"nvrtc_jit_ok": False}},
            {"overrides": {"ipc_async_event_ok": False}},
            {"overrides": {"stream_batch_memop_ok": False}},
            {"overrides": {"coop_malloc_ok": False}},
            {"overrides": {"cusolver_qr_ok": False}},
            {"overrides": {"cusparse_spgemm_ok": False}},
            {"overrides": {"ptr_attrs_ok": False}},
            {"overrides": {"graph_update_digest": "0x123"}},
            {"drop_marker": "P4_STEP_BEGIN rust-prepare-remove\r\n"},
            {"drop_marker": "P4_TEARDOWN_EXIT=0\r\n"},
            {"drop_marker": "P4_EXTENDED_PASS\r\n"},
        ):
            with tempfile.TemporaryDirectory() as tmp:
                rp = Path(tmp) / "rust.log"
                rp.write_text(make_log("rust", **kwargs))
                with (
                    patch("sys.argv", ["compare_cuda_p4_extended.py", "--check", "rust", str(rp)]),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    main()


if __name__ == "__main__":
    unittest.main()
