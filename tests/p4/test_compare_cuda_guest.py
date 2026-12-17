#!/usr/bin/env python3
"""Check deterministic matching, capacity reporting, and rejection of bad evidence."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from compare_cuda_guest import CUDA_CHECKS, LLM_DIGESTS, SEEDS, main


def serial(arm, memory):
    lines = ["P4_HOST_BDF=0000:01:00.0", f"P4_GENERATION={'0' * 64}", f"P4_INPUTS_SHA256={'0' * 64}"]

    def step(name, *output):
        lines.extend((f"P4_STEP_BEGIN {name}", *output, f"P4_STEP_END {name} rc=0"))

    step("verify-inputs")
    step("verify-mounted-inputs")
    step("shm-reexec")
    step("drm-insmod")
    lines.extend((f"P4_MODE={arm} KERNEL=5.15.0-204-generic BDF=0000:01:00.0", "P4_WORKLOAD_SET=cuda"))
    step(f"{arm}-insmod")
    if arm == "stock":
        step("stock-uvm-insmod")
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
                                "mp_all_gpus_synced": True, "generated_tokens": [1974],
                                **dict.fromkeys(LLM_DIGESTS, "0x123456789abcdef0")}))
    step("nvidia-smi-after", f"Tesla P4, 580.178.04, {memory} MiB")
    lines.append("P4_CUDA_PASS")
    if arm == "stock":
        step("stock-uvm-rmmod")
    else:
        step("rust-prepare-remove")
        step("rust-unbind")
    step(f"{arm}-rmmod")
    step("drm-rmmod")
    return "\r\n".join((*lines, "P4_TEARDOWN_EXIT=0", "P4_GUEST_EXIT=0", "P4_QEMU_EXIT=0", ""))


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

    def test_launcher_checks_each_log(self):
        with tempfile.TemporaryDirectory() as temporary:
            for arm in ("stock", "rust"):
                path = Path(temporary) / arm
                with self.subTest(arm=arm), patch("sys.argv", ["compare_cuda_guest.py", "--check", arm, str(path)]):
                    path.write_text(serial(arm, 7599))
                    self.assertFalse(main())
                    path.write_text(serial(arm, 7599).split("P4_TEARDOWN_EXIT")[0])
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        main()

    def test_matching_runs_ignore_timing(self):
        status, report = self.compare(serial("rust", 7599))
        self.assertFalse(status)
        self.assertTrue(report["full_match"])

    def test_invalid_evidence_rejected(self):
        original = serial("rust", 7599)
        for before, after in (
            ("P4_HOST_BDF=0000:01", "P4_HOST_BDF=0000:02"),
            ("P4_GENERATION=0", "P4_GENERATION=1"),
            ("P4_INPUTS_SHA256=0", "P4_INPUTS_SHA256=1"),
            ("P4_STEP_BEGIN verify-inputs", ""),
            ("verify-inputs rc=0", "verify-inputs rc=1"),
            ("P4_STEP_BEGIN verify-mounted-inputs", ""),
            ("verify-mounted-inputs rc=0", "verify-mounted-inputs rc=1"),
            ("P4_MODE=rust", "P4_MODE=preflight-rust"),
            ("P4_TEARDOWN_EXIT=0", "P4_TEARDOWN_EXIT=1"),
            ("P4_GUEST_EXIT=0", ""),
            ("P4_QEMU_EXIT=0", ""),
            ("P4_CUDA_PASS", "P4_CUDA_PASS\nP4_CUDA_PASS"),
            ("P4_STEP_BEGIN rust-prepare-remove", ""),
            ("rust-prepare-remove rc=0", "rust-prepare-remove rc=1"),
            ("rust-unbind rc=0", "rust-unbind rc=137"),
            ("P4_STEP_BEGIN rust-unbind", "P4_STEP_BEGIN rust-rmmod"),
            ("P4_STEP_END cuda-smoke rc=0", "P4_STEP_END cuda-smoke rc=124"),
            ("7599 MiB", "7000 MiB"),
            ('"ipc_event_ok": true', '"ipc_event_ok": false'),
            ('"ipc_unsupported": false', '"ipc_unsupported": true'),
            ('"verified_words": 64', '"verified_words": 63'),
            ('"generated_tokens": [1974]', '"generated_tokens": []'),
        ):
            with self.subTest(field=before), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.assertIn(before, original)
                self.compare(original.replace(before, after, 1))

    def test_loader_inputs_covers_full_trees_and_detects_unlisted_addition(self):
        script = Path(__file__).resolve().with_name("list_loader_inputs.sh")
        required_lib = (
            "libc.so.6",
            "libm.so.6",
            "libgcc_s.so.1",
            "libstdc++.so.6",
            "libcuda.so.1",
            "libnvidia-ml.so.1",
            "libnvidia-gpucomp.so.1",
            "libnvidia-ptxjitcompiler.so.1",
        )
        required_cuda11 = (
            "libcublas.so.11",
            "libcublasLt.so.11",
            "libcufft.so.10",
            "libcurand.so.10",
            "libnvrtc.so.11.2",
            "libnvrtc-builtins.so.11.8",
            "libcusparse.so.11",
            "libcusolver.so.11",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "target" / "p4-validation"
            for name in required_lib:
                path = legacy / "guest-share" / "lib" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            for name in required_cuda11:
                path = legacy / "guest-share" / "cuda11" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            extra = legacy / "guest-share" / "lib" / "libcuda.so.580.178.04"
            extra.write_text("driver")

            listed = subprocess.check_output(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                text=True,
            ).splitlines()
            self.assertIn("target/p4-validation/guest-share/lib/libcuda.so.580.178.04", listed)
            self.assertEqual(len(listed), len(required_lib) + len(required_cuda11) + 1)

            share_listed = subprocess.check_output(
                ["bash", str(script), "--share", "target/p4-validation/guest-share"],
                cwd=root,
                text=True,
            ).splitlines()
            self.assertIn("lib/libcuda.so.580.178.04", share_listed)
            self.assertEqual(len(share_listed), len(listed))

            shadow = legacy / "guest-share" / "cuda11" / "libcuda.so.1"
            shadow.write_text("unlisted")
            updated = subprocess.check_output(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                text=True,
            ).splitlines()
            self.assertIn("target/p4-validation/guest-share/cuda11/libcuda.so.1", updated)
            self.assertNotEqual(listed, updated)

            escape_link = legacy / "guest-share" / "lib" / "escape.so"
            escape_link.symlink_to("/etc/passwd")
            escaping = subprocess.run(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(escaping.returncode, 0)
            escape_link.unlink()

            extra_dir = legacy / "guest-share" / "cuda11" / "extra"
            extra_dir.mkdir()
            failed = subprocess.run(
                ["bash", str(script), "target/p4-validation"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(failed.stdout, "")

    def test_verify_inputs_enforces_immutable_generation(self):
        p4_src = Path(__file__).resolve().parent
        runner = (p4_src / "run_matched_guest.sh").read_text()
        start = runner.index("verify_inputs() {")
        end = runner.index("\nhost_health() {", start)
        verify_fn = runner[start:end]

        guest_rel_paths = [
            "lab/lib/libc.so.6",
            "lab/lib/libm.so.6",
            "lab/lib/libgcc_s.so.1",
            "lab/lib/libstdc++.so.6",
            "lab/lib/libcuda.so.1",
            "lab/lib/libnvidia-ml.so.1",
            "lab/lib/libnvidia-gpucomp.so.1",
            "lab/lib/libnvidia-ptxjitcompiler.so.1",
            "lab/cuda11/libcublas.so.11",
            "lab/cuda11/libcublasLt.so.11",
            "lab/cuda11/libcufft.so.10",
            "lab/cuda11/libcurand.so.10",
            "lab/cuda11/libnvrtc.so.11.2",
            "lab/cuda11/libnvrtc-builtins.so.11.8",
            "lab/cuda11/libcusparse.so.11",
            "lab/cuda11/libcusolver.so.11",
            "accept/guest/modules/nvidia_rs.ko",
            "accept/bin/p4_smoke",
            "accept/bin/native_hello.sm61.cubin",
            "accept/bin/cuda_parity_suite",
            "accept/bin/cuda_llm_engine_parity",
        ]
        scripts = (
            "run_matched_guest.sh",
            "matched_guest_init.sh",
            "matched_guest_shm_probe.c",
            "firmware.sha256",
            "list_loader_inputs.sh",
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo_p4 = root / "tests" / "p4"
            repo_p4.mkdir(parents=True)
            gen_dir = root / "gen"
            (gen_dir / "scripts").mkdir(parents=True)

            try:
                for name in scripts:
                    shutil.copy2(p4_src / name, repo_p4 / name)
                    shutil.copy2(p4_src / name, gen_dir / "scripts" / name)
                for name in ("initramfs.cpio.gz", "inputs.sqfs", "nvidia_rs.parmtype", "vmlinuz", "qemu-system-x86_64", "bios-256k.bin"):
                    (gen_dir / name).write_text(name)

                guest_manifest = gen_dir / "guest-inputs.sha256"
                guest_manifest.write_text("".join(
                    f"{hashlib.sha256(rel.encode()).hexdigest()}  {rel}\n"
                    for rel in guest_rel_paths
                ))
                manifest_entries = [*(f"scripts/{s}" for s in scripts), "initramfs.cpio.gz", "inputs.sqfs",
                                    "guest-inputs.sha256", "nvidia_rs.parmtype", "vmlinuz", "qemu-system-x86_64", "bios-256k.bin"]
                inputs_manifest = gen_dir / "inputs.sha256"
                inputs_manifest.write_text("".join(
                    f"{hashlib.sha256((gen_dir / rel).read_bytes()).hexdigest()}  {rel}\n"
                    for rel in manifest_entries
                ))
                gen_id = hashlib.sha256(inputs_manifest.read_bytes()).hexdigest()

                def set_readonly(readonly):
                    for path in sorted(gen_dir.rglob("*"), reverse=True):
                        mode = path.stat().st_mode
                        path.chmod((mode & ~0o222) if readonly else (mode | 0o200))
                    mode = gen_dir.stat().st_mode
                    gen_dir.chmod((mode & ~0o222) if readonly else (mode | 0o200))

                def run_verify(expected_id=gen_id):
                    return subprocess.run(
                        [
                            "bash",
                            "-euo",
                            "pipefail",
                            "-c",
                            f"repo=$1; gen_dir=$2; gen_id=$3; inputs_digest=$3\n{verify_fn}\nverify_inputs --quiet",
                            "_",
                            str(root),
                            str(gen_dir),
                            expected_id,
                        ],
                        capture_output=True,
                        text=True,
                    )

                set_readonly(True)
                self.assertEqual(run_verify().returncode, 0)

                # Live staging files outside gen_dir have no effect on the immutable generation.
                live_dir = root / "target" / "p4-validation" / "guest-share" / "lib"
                live_dir.mkdir(parents=True)
                (live_dir / "libcuda.so.1").write_text("mutated-live-staging")
                self.assertEqual(run_verify().returncode, 0)

                # Writable permission bit inside the generation must fail even with matching hashes.
                set_readonly(False)
                self.assertNotEqual(run_verify().returncode, 0)
                set_readonly(True)
                self.assertEqual(run_verify().returncode, 0)

                # Changing a repo script relative to the built generation must fail.
                (repo_p4 / "matched_guest_init.sh").write_text("# drifted\n")
                self.assertNotEqual(run_verify().returncode, 0)
                shutil.copy2(p4_src / "matched_guest_init.sh", repo_p4 / "matched_guest_init.sh")
                self.assertEqual(run_verify().returncode, 0)

                # Tampering with the SquashFS image must fail.
                set_readonly(False)
                (gen_dir / "inputs.sqfs").write_text("tampered")
                set_readonly(True)
                self.assertNotEqual(run_verify().returncode, 0)
            finally:
                for path in sorted(gen_dir.rglob("*"), reverse=True):
                    os.chmod(path, stat.S_IRWXU)
                if gen_dir.exists():
                    os.chmod(gen_dir, stat.S_IRWXU)


if __name__ == "__main__":
    unittest.main()
