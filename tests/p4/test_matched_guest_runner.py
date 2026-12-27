#!/usr/bin/env python3
"""Offline unit tests for tests/p4/run_matched_guest.sh shutdown and GPU-hold checks."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

RUNNER_SH = Path(__file__).resolve().parent / "run_matched_guest.sh"
TEST_BDF = "0000:01:00.0"
CLEAN_CUDA_LOG = (
    "P4_CUDA_PASS\r\n"
    "P4_TEARDOWN_EXIT=0\r\n"
    "P4_GUEST_EXIT=0\r\n"
    "[   51.367625] ACPI: PM: Preparing to enter system sleep state S5\r\n"
    "[   51.369735] reboot: Power down\r\n"
)


class MatchedGuestRunnerTest(unittest.TestCase):
    def _run_bash(self, script: str, hold_dir: Path | None, *args: str) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if k != "P4_HOLD_DIR"}
        if hold_dir is not None:
            env["P4_HOLD_DIR"] = str(hold_dir)
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f'source "{RUNNER_SH}"\n{script}', "test", *args],
            capture_output=True, text=True, env=env, check=False,
        )

    def _run_verify_case(
        self, log_text: str, *, mode: str = "cuda-rust", qemu_rc: int = 0, tee_rc: int = 0, bdf: str = TEST_BDF
    ) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hold_dir = tmp / "hold"
        log_path = tmp / "guest.log"
        log_path.write_text(log_text, encoding="utf-8")
        body = (
            'if [ -n "$5" ]; then acquire_gpu_hold "$5" "$1" "$2"; fi\n'
            'verify_matched_guest_run "$1" "$2" "$3" "$4" "$5"\n'
        )
        proc = self._run_bash(body, hold_dir, mode, str(log_path), str(qemu_rc), str(tee_rc), bdf)
        return proc, hold_dir / f"{bdf}.hold", log_path

    def test_clean_shutdown_releases_gpu_hold(self) -> None:
        proc, hold_file, log_path = self._run_verify_case(CLEAN_CUDA_LOG)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(hold_file.exists())
        self.assertIn("P4_QEMU_EXIT=0\n", log_path.read_text(encoding="utf-8"))

    def test_failed_shutdown_and_incomplete_cases_keep_gpu_on_hold(self) -> None:
        cases = [
            ("poweroff_failed", "P4_CUDA_PASS\nP4_TEARDOWN_EXIT=0\nP4_GUEST_EXIT=0\n", 0, 0, "missing_guest_shutdown"),
            ("sysrq_reset", "P4_CUDA_PASS\nP4_TEARDOWN_EXIT=0\nP4_GUEST_EXIT=0\n[   51.6] sysrq: Resetting\n", 0, 0, "missing_guest_shutdown"),
            ("timeout_124", CLEAN_CUDA_LOG, 124, 0, "qemu_timeout"),
            ("sigkill_137", CLEAN_CUDA_LOG, 137, 0, "qemu_timeout"),
            ("qemu_rc_17", CLEAN_CUDA_LOG, 17, 0, "qemu_nonzero_exit"),
            ("tee_failed", CLEAN_CUDA_LOG, 0, 1, "serial_recorder_failed"),
            ("no_teardown", "P4_CUDA_PASS\nP4_GUEST_EXIT=0\n[   51.3] reboot: Power down\n", 0, 0, "missing_teardown_receipt"),
            ("bad_then_ok_teardown", "P4_CUDA_PASS\nP4_TEARDOWN_EXIT=1\n" + CLEAN_CUDA_LOG, 0, 0, "missing_teardown_receipt"),
            ("no_guest_exit", "P4_CUDA_PASS\nP4_TEARDOWN_EXIT=0\n[   51.3] reboot: Power down\n", 0, 0, "missing_guest_receipt"),
            ("no_pass_marker", "P4_TEARDOWN_EXIT=0\nP4_GUEST_EXIT=0\n[   51.3] reboot: Power down\n", 0, 0, "missing_pass_marker"),
            ("out_of_order", "P4_CUDA_PASS\nP4_TEARDOWN_EXIT=0\n[   51.3] reboot: Power down\nP4_GUEST_EXIT=0\n", 0, 0, "out_of_order_shutdown_evidence"),
        ]
        for label, log_text, qemu_rc, tee_rc, reason in cases:
            with self.subTest(label):
                proc, hold_file, _ = self._run_verify_case(log_text, qemu_rc=qemu_rc, tee_rc=tee_rc)
                self.assertNotEqual(proc.returncode, 0)
                self.assertTrue(hold_file.exists(), f"missing hold file for {label}")
                hold_text = hold_file.read_text(encoding="utf-8")
                self.assertIn("status=incomplete\n", hold_text)
                self.assertIn(f"reason={reason}\n", hold_text)

    def test_held_gpu_blocks_subsequent_launch(self) -> None:
        _, hold_file, _ = self._run_verify_case("P4_CUDA_PASS\nP4_TEARDOWN_EXIT=0\nP4_GUEST_EXIT=0\n")
        self.assertTrue(hold_file.exists())
        proc = self._run_bash('require_gpu_not_held "$1"', hold_file.parent, TEST_BDF)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("on hold for recovery", proc.stderr)
        p_a = self._run_bash('P4_GUEST_DIR=/tmp/gA source "$1"; printf %s "$hold_dir"', None, str(RUNNER_SH))
        p_b = self._run_bash('P4_GUEST_DIR=/tmp/gB source "$1"; printf %s "$hold_dir"', None, str(RUNNER_SH))
        self.assertEqual((p_a.returncode, p_b.returncode, p_a.stdout), (0, 0, p_b.stdout))
        self.assertNotIn("/tmp/g", p_a.stdout)

    def test_preflight_mode_checks_shutdown_without_creating_hold(self) -> None:
        ok_log = "P4_PREFLIGHT_PASS\nP4_TEARDOWN_EXIT=0\nP4_GUEST_EXIT=0\n[   9.1] reboot: Power down\n"
        proc_ok, hold_ok, _ = self._run_verify_case(ok_log, mode="cuda-preflight-rust", bdf="")
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
        self.assertFalse(hold_ok.parent.exists())

        bad_log = "P4_PREFLIGHT_PASS\nP4_TEARDOWN_EXIT=0\nP4_GUEST_EXIT=0\n"
        proc_bad, hold_bad, _ = self._run_verify_case(bad_log, mode="cuda-preflight-rust", bdf="")
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertFalse(hold_bad.parent.exists())


if __name__ == "__main__":
    unittest.main()
