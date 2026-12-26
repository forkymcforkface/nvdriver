#!/usr/bin/env python3
"""Check deterministic matching, capacity reporting, and rejection of bad evidence."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from compare_cuda_guest import CUDA_CHECKS, LLM_DIGESTS, SEEDS, main


def serial(arm, memory):
    lines = [f"P4_INPUTS_SHA256={'0' * 64}", f"P4_MODE={arm} KERNEL=5.15.0-204-generic BDF=0000:01:00.0",
             "P4_WORKLOAD_SET=cuda"]

    def step(name, *output):
        lines.extend((f"P4_STEP_BEGIN {name}", *output, f"P4_STEP_END {name} rc=0"))

    step("nvidia-smi", f"Tesla P4, 580.178.04, {memory} MiB")
    for seed in SEEDS:
        step(f"native-hello-{seed}", json.dumps({"passed": True, "seed": seed, "verified_words": 64,
                                                 "context_destroyed": True, "driver_api_version": 13000}))
    timing = "1.000" if arm == "stock" else "2.000"
    step("cuda-smoke", "SMOKE: devices=1",
         'SMOKE: gpu="Tesla P4" cc=6.1 smem_per_block=49152 memclock=3003 MHz buswidth=256',
         f"SMOKE: totalGlobalMem={memory} MiB", "SMOKE: driver_api=13000 runtime=11080",
         f"SMOKE: vadd n=1048576 mismatches=0 time={timing} ms (1 GB/s)",
         f"SMOKE: sgemm 256x256 time={timing} ms 1 GFLOPS expect=256 got=256", "SMOKE: PASS")
    step("cuda-parity", json.dumps({"passed": True, "total_mem": memory << 20,
                                   "ipc_unsupported": False, "kernel_digests": ["0x12345678"] * 4,
                                   **dict.fromkeys(CUDA_CHECKS, True)}))
    step("cuda-llm", json.dumps({"passed": True, "device_count": 1, "tp_gpus": 1,
                                "workload": "nvcc_llama_4layer_llm_engine_parity",
                                "mp_all_gpus_synced": True, "generated_tokens": [1974] * 32,
                                **dict.fromkeys(LLM_DIGESTS, "0x123456789abcdef0")}))
    return "\r\n".join((*lines, "P4_CUDA_PASS", "P4_TEARDOWN_EXIT=0", "P4_GUEST_EXIT=0", ""))


class ComparisonTest(unittest.TestCase):
    def compare(self, rust):
        with tempfile.TemporaryDirectory() as temporary:
            stock_path, rust_path = (Path(temporary) / arm for arm in ("stock", "rust"))
            stock_path.write_text(serial("stock", 7599))
            rust_path.write_text(rust)
            with patch("sys.argv", ["compare_cuda_guest.py", str(stock_path), str(rust_path)]), contextlib.redirect_stdout(io.StringIO()) as output:
                result = main()
        return result, json.loads(output.getvalue())

    def test_capacity_delta_separate_from_workload_match(self):
        status, report = self.compare(serial("rust", 7168))
        self.assertFalse(status)
        self.assertTrue(report["compute_match"])
        self.assertFalse(report["full_match"])
        self.assertEqual(report["memory"]["cuda_driver_bytes"]["rust_minus_stock"], -431 << 20)

    def test_distinct_deterministic_result_fails(self):
        status, report = self.compare(serial("rust", 7599).replace("0x12345678", "0x87654321"))
        self.assertTrue(status)
        self.assertFalse(report["compute_match"])
        self.assertTrue(report["capacity_match"])
        self.assertIn("cuda_parity", report["differences"])

    def compare_bytes(self, rust_bytes):
        with tempfile.TemporaryDirectory() as temporary:
            stock_path, rust_path = (Path(temporary) / arm for arm in ("stock", "rust"))
            stock_path.write_text(serial("stock", 7599), encoding="utf-8")
            rust_path.write_bytes(rust_bytes)
            with patch("sys.argv", ["compare_cuda_guest.py", str(stock_path), str(rust_path)]), contextlib.redirect_stdout(io.StringIO()) as output:
                result = main()
        return result, json.loads(output.getvalue())

    def test_invalid_ipc_or_teardown_rejected(self):
        for before, after in (("P4_TEARDOWN_EXIT=0", "P4_TEARDOWN_EXIT=1"),
                              ('"ipc_event_ok": true', '"ipc_event_ok": false')):
            with self.subTest(field=before), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                self.compare(serial("rust", 7599).replace(before, after))
            self.assertEqual(ctx.exception.code, 1)

    def test_invalid_utf8_rejected(self):
        bad = b"guest-log: \xff\r\n" + serial("rust", 7599).encode("utf-8")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            self.compare_bytes(bad)
        self.assertEqual(ctx.exception.code, 1)

    def test_boolean_llm_counts_rejected(self):
        for before, after in (('"device_count": 1', '"device_count": true'),
                              ('"tp_gpus": 1', '"tp_gpus": true')):
            with self.subTest(field=before), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                self.compare(serial("rust", 7599).replace(before, after))
            self.assertEqual(ctx.exception.code, 1)

    def test_out_of_order_terminal_markers_rejected(self):
        text = serial("rust", 7599)
        early = text.replace("P4_CUDA_PASS\r\n", "", 1).replace("P4_WORKLOAD_SET=cuda\r\n", "P4_WORKLOAD_SET=cuda\r\nP4_CUDA_PASS\r\n", 1)
        early_teardown = text.replace("P4_TEARDOWN_EXIT=0\r\n", "", 1).replace("P4_CUDA_PASS\r\n", "P4_TEARDOWN_EXIT=0\r\nP4_CUDA_PASS\r\n", 1)
        for label, bad in (("pass_before_steps", early), ("teardown_before_pass", early_teardown)):
            with self.subTest(case=label), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                self.compare(bad)
            self.assertEqual(ctx.exception.code, 1)

    def test_malformed_generated_tokens_rejected(self):
        good = json.dumps([1974] * 32)
        for bad in ("[1974]", json.dumps([True] * 32), '"bad"'):
            with self.subTest(tokens=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                self.compare(serial("rust", 7599).replace(good, bad))
            self.assertEqual(ctx.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
