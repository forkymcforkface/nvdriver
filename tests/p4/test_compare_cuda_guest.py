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

    def test_generation_gc_preserves_lock_inodes_and_pins(self):
        p4_src = Path(__file__).resolve().parent
        builder = (p4_src / "build_matched_guest.sh").read_text()
        start = builder.index('for old_dir in "$guest"/generations/*; do')
        end = builder.index("\nprintf 'P4_GENERATION=%s\\n'", start)
        gc_loop = builder[start:end]

        with tempfile.TemporaryDirectory() as temporary:
            guest = Path(temporary)
            (guest / "generations").mkdir()
            (guest / "pins").mkdir()
            (guest / "preflights").mkdir()
            (guest / "runs").mkdir()

            gen_current = "a" * 64
            gen_pinned = "b" * 64
            gen_pair_pinned = "1" * 64
            gen_unpinned = "c" * 64
            for gid in (gen_current, gen_pinned, gen_pair_pinned, gen_unpinned):
                gdir = guest / "generations" / gid
                gdir.mkdir()
                (gdir / "inputs.sha256").write_text(gid)
                (guest / "generations" / f"{gid}.lock").touch()
                (guest / "preflights" / f"{gid}.stock").write_text(gid)
            (guest / "pins" / gen_pinned).write_text(f"P4_GENERATION={gen_pinned}\n")
            (guest / "pins" / f"{gen_pair_pinned}.seq2").write_text(
                f"P4_GENERATION={gen_pair_pinned}\nP4_PAIR_TOKEN=seq2\n"
            )
            unpinned_lock = guest / "generations" / f"{gen_unpinned}.lock"
            lock_inode = unpinned_lock.stat().st_ino

            res = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; gen_dir=$2\n{gc_loop}",
                    "_",
                    str(guest),
                    str(guest / "generations" / gen_current),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue((guest / "generations" / gen_current).is_dir())
            self.assertTrue((guest / "generations" / gen_pinned).is_dir())
            self.assertTrue((guest / "generations" / gen_pair_pinned).is_dir())
            self.assertFalse((guest / "generations" / gen_unpinned).exists())
            self.assertFalse((guest / "preflights" / f"{gen_unpinned}.stock").exists())
            self.assertTrue(unpinned_lock.exists())
            self.assertEqual(unpinned_lock.stat().st_ino, lock_inode)

            # A pin created before the exclusive lock is acquired must prevent deletion.
            gen_raced = "e" * 64
            raced_dir = guest / "generations" / gen_raced
            raced_dir.mkdir()
            (raced_dir / "inputs.sha256").write_text(gen_raced)
            (guest / "generations" / f"{gen_raced}.lock").touch()
            (guest / "preflights" / f"{gen_raced}.stock").write_text(gen_raced)
            raced_wrapper = (
                f'flock() {{ if [[ "${{1:-}}" == "-n" ]] && [[ "${{2:-}}" == "-x" ]]; then '
                f'printf "P4_GENERATION=%s\\n" "{gen_raced}" > "$guest/pins/{gen_raced}"; '
                f'fi; command flock "$@"; }}\n'
            )
            res_race = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; gen_dir=$2\n{raced_wrapper}{gc_loop}",
                    "_",
                    str(guest),
                    str(guest / "generations" / gen_current),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_race.returncode, 0, res_race.stderr)
            self.assertTrue(raced_dir.is_dir())
            self.assertTrue((guest / "preflights" / f"{gen_raced}.stock").exists())

    def test_preflight_gate_requires_matching_generation_receipts(self):
        p4_src = Path(__file__).resolve().parent
        runner = (p4_src / "run_matched_guest.sh").read_text()
        start = runner.index("pin_generation() {")
        end = runner.index('\nif [[ -n "${clear_quarantine_bdf:-}" ]]; then', start)
        helpers = runner[start:end]

        with tempfile.TemporaryDirectory() as temporary:
            guest = Path(temporary)
            (guest / "log").mkdir()
            gen_id = "d" * 64
            inputs_digest = gen_id

            def run_gate(extra_cmd="verify_preflights_passed"):
                return subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        f"guest=$1; gen_id=$2; inputs_digest=$2\n{helpers}\n{extra_cmd}",
                        "_",
                        str(guest),
                        gen_id,
                    ],
                    capture_output=True,
                    text=True,
                )

            # Missing preflight receipts must fail.
            self.assertNotEqual(run_gate().returncode, 0)

            for arm in ("stock", "rust"):
                log_path = guest / "log" / f"cuda-preflight-{arm}.123.log"
                log_path.write_text(
                    "\r\n".join(
                        (
                            f"P4_GENERATION={gen_id}",
                            f"P4_INPUTS_SHA256={inputs_digest}",
                            "P4_PREFLIGHT_PASS",
                            "P4_TEARDOWN_EXIT=0",
                            "P4_GUEST_EXIT=0",
                            "P4_QEMU_EXIT=0",
                            "",
                        )
                    )
                )
                rc = run_gate(f"guest_mode=preflight-{arm}; log={log_path}; record_preflight")
                self.assertEqual(rc.returncode, 0, rc.stderr)

            self.assertEqual(run_gate().returncode, 0)

            # Tampering with one preflight log's exit marker must reject physical launch.
            (guest / "log" / "cuda-preflight-rust.123.log").write_text(
                f"P4_GENERATION={gen_id}\nP4_PREFLIGHT_PASS\nP4_TEARDOWN_EXIT=1\nP4_GUEST_EXIT=0\nP4_QEMU_EXIT=0\n"
            )
            self.assertNotEqual(run_gate().returncode, 0)

            # Completing both physical runs consumes pair receipts and releases only that pair's pin.
            run_gate("pair_token=pair1; pin_generation").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.pair1").exists())
            run_gate(f"pair_token=pair1; guest_mode=stock; log={guest / 'log' / 'stock.log'}; record_physical_run").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.pair1").exists())
            run_gate(f"pair_token=pair1; guest_mode=rust; log={guest / 'log' / 'rust.log'}; record_physical_run").check_returncode()
            self.assertFalse((guest / "pins" / f"{gen_id}.pair1").exists())
            self.assertFalse((guest / "runs" / f"{gen_id}.pair1.stock").exists())
            self.assertFalse((guest / "runs" / f"{gen_id}.pair1.rust").exists())

            # Interleaved paired runs on the same generation keep each pair's pin isolated.
            run_gate("pair_token=seq1; pin_generation").check_returncode()
            run_gate(f"pair_token=seq1; guest_mode=stock; log={guest / 'log' / 'stock1.log'}; record_physical_run").check_returncode()
            run_gate("pair_token=seq2; pin_generation").check_returncode()
            run_gate(f"pair_token=seq2; guest_mode=stock; log={guest / 'log' / 'stock2.log'}; record_physical_run").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.seq1").exists())
            self.assertTrue((guest / "pins" / f"{gen_id}.seq2").exists())
            run_gate(f"pair_token=seq1; guest_mode=rust; log={guest / 'log' / 'rust1.log'}; record_physical_run").check_returncode()
            self.assertFalse((guest / "pins" / f"{gen_id}.seq1").exists())
            self.assertTrue((guest / "pins" / f"{gen_id}.seq2").exists())
            # A mismatched owner token in seq2's pin must prevent deletion until its owning pair matches.
            (guest / "pins" / f"{gen_id}.seq2").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=other\n")
            run_gate(f"pair_token=seq2; guest_mode=rust; log={guest / 'log' / 'rust2.log'}; record_physical_run").check_returncode()
            self.assertTrue((guest / "pins" / f"{gen_id}.seq2").exists())
            (guest / "pins" / f"{gen_id}.seq2").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=seq2\n")
            run_gate(f"pair_token=seq2; guest_mode=stock; log={guest / 'log' / 'stock2b.log'}; record_physical_run").check_returncode()
            run_gate(f"pair_token=seq2; guest_mode=rust; log={guest / 'log' / 'rust2b.log'}; record_physical_run").check_returncode()
            self.assertFalse((guest / "pins" / f"{gen_id}.seq2").exists())

    def test_readme_build_handoff_fails_closed_on_error(self):
        readme = (Path(__file__).resolve().parent / "README.md").read_text()
        self.assertIn("unset P4_GENERATION P4_PAIR_TOKEN", readme)
        self.assertIn("generation_assignment=$(tests/p4/build_matched_guest.sh --pin", readme)
        self.assertIn('--rust-module "$rust_module" --rust-sha256 "$rust_sha256"', readme)
        self.assertIn('eval "$generation_assignment"', readme)
        self.assertIn('test -n "${P4_GENERATION:-}"', readme)
        self.assertIn('test -n "${P4_PAIR_TOKEN:-}"', readme)
        res = subprocess.run(
            [
                "bash",
                "-ec",
                'P4_GENERATION=stale; P4_PAIR_TOKEN=stale; unset P4_GENERATION P4_PAIR_TOKEN; '
                'generation_assignment=$(false); eval "$generation_assignment"',
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)

    def test_unpin_scopes_to_pair_token_and_module_digest_is_validated(self):
        p4_src = Path(__file__).resolve().parent
        builder = (p4_src / "build_matched_guest.sh").read_text()
        start = builder.index('if [[ -n "$unpin_generation" ]]; then')
        end = builder.index("\nfor module in", start)
        unpin_block = builder[start:end]

        with tempfile.TemporaryDirectory() as temporary:
            guest = Path(temporary)
            gen_id = "f" * 64
            (guest / "generations").mkdir()
            (guest / "pins").mkdir()
            (guest / "runs").mkdir()
            (guest / "pins" / f"{gen_id}.pair1").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=pair1\n")
            (guest / "pins" / f"{gen_id}.pair2").write_text(f"P4_GENERATION={gen_id}\nP4_PAIR_TOKEN=pair2\n")
            (guest / "runs" / f"{gen_id}.pair1.stock").write_text("s1")
            (guest / "runs" / f"{gen_id}.pair2.stock").write_text("s2")

            res = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; unpin_generation=$2; pair_token=$3\n{unpin_block}",
                    "_",
                    str(guest),
                    gen_id,
                    "pair1",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse((guest / "pins" / f"{gen_id}.pair1").exists())
            self.assertFalse((guest / "runs" / f"{gen_id}.pair1.stock").exists())
            self.assertTrue((guest / "pins" / f"{gen_id}.pair2").exists())
            self.assertTrue((guest / "runs" / f"{gen_id}.pair2.stock").exists())

            cap_start = builder.index("rust_module_src=")
            cap_end = builder.index("\nloader_output=", cap_start)
            capture_block = builder[cap_start:cap_end]
            rootfs = guest / "rootfs"
            rootfs.mkdir()
            mod_file = guest / "nvidia_rs.ko"
            mod_bytes = b"module-bytes"
            mod_file.write_bytes(mod_bytes)
            good_digest = hashlib.sha256(mod_bytes).hexdigest()
            bad_digest = "0" * 64

            good = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; rootfs=$2; rust_module=$3; rust_sha256=$4\n{capture_block}",
                    "_",
                    str(guest),
                    str(rootfs),
                    str(mod_file),
                    good_digest,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual((rootfs / "accept/guest/modules/nvidia_rs.ko").read_bytes(), mod_bytes)

            bad = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    f"guest=$1; rootfs=$2; rust_module=$3; rust_sha256=$4\n{capture_block}",
                    "_",
                    str(guest),
                    str(rootfs),
                    str(mod_file),
                    bad_digest,
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_explicit_pair_token_and_device_quarantine_enforcement(self):
        p4_src = Path(__file__).resolve().parent
        runner_path = p4_src / "run_matched_guest.sh"
        runner = runner_path.read_text()

        # CLI must fail closed when neither P4_PAIR_TOKEN nor --pair-token is provided.
        clean_env = {k: v for k, v in os.environ.items() if k not in ("P4_GENERATION", "P4_PAIR_TOKEN")}
        no_token = subprocess.run(
            ["bash", str(runner_path), "--generation", "0" * 64, "cuda-preflight-stock"],
            env=clean_env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(no_token.returncode, 0)
        self.assertIn("Missing P4 pair token", no_token.stderr)

        # --clear-quarantine must require --ack-log.
        missing_ack = subprocess.run(
            ["bash", str(runner_path), "--clear-quarantine", "0000:01:00.0"],
            env=clean_env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(missing_ack.returncode, 0)

        start = runner.index("pin_generation() {")
        end = runner.index('\nif [[ -n "${clear_quarantine_bdf:-}" ]]; then', start)
        helpers = runner[start:end]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "legacy"
            guest = root / "guest"
            (guest / "log").mkdir(parents=True)
            gen_id = "c" * 64
            inputs_digest = gen_id
            bdf = "0000:01:00.0"

            def run_q(cmd, health_ok=True, vfio_ok=True):
                stubs = (
                    f"host_health() {{ return {0 if health_ok else 1}; }}\n"
                    f"verify_vfio_device() {{ return {0 if vfio_ok else 1}; }}\n"
                )
                return subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        f"legacy=$1; guest=$2; gen_id=$3; inputs_digest=$3\n{helpers}\n{stubs}\n{cmd}",
                        "_",
                        str(legacy),
                        str(guest),
                        gen_id,
                    ],
                    capture_output=True,
                    text=True,
                )

            # Helpers must also reject an empty pair_token / P4_PAIR_TOKEN.
            self.assertNotEqual(run_q("pair_token=; P4_PAIR_TOKEN=; pin_generation").returncode, 0)
            self.assertNotEqual(
                run_q(f"pair_token=; P4_PAIR_TOKEN=; guest_mode=stock; log={guest / 'log' / 'x.log'}; record_physical_run").returncode,
                0,
            )

            # Clean armed run releases quarantine only when recorded P4_LOG matches.
            ok_rel = run_q(
                f"arm_device_quarantine {bdf} cuda-rust {gen_id} tok1 cuda-rust.ok.log\n"
                f"test -e {legacy}/quarantine/{bdf}\n"
                f"release_in_flight_quarantine {bdf} cuda-rust.ok.log\n"
                f"test ! -e {legacy}/quarantine/{bdf}"
            )
            self.assertEqual(ok_rel.returncode, 0, ok_rel.stderr)

            # Teardown failure leaves quarantine intact and blocks subsequent attachment.
            fail_run = run_q(
                f"active_quarantine_bdf={bdf}\n"
                f"active_quarantine_reason='guest or teardown exit non-zero'\n"
                f"on_exit_quarantine() {{ if [[ -n \"${{active_quarantine_bdf:-}}\" ]]; then mark_quarantine_unresolved \"$active_quarantine_bdf\" \"$active_quarantine_reason\" || true; fi; }}\n"
                f"trap on_exit_quarantine EXIT\n"
                f"arm_device_quarantine {bdf} cuda-rust {gen_id} tok1 cuda-rust.fail.log\n"
                f"exit 1"
            )
            self.assertNotEqual(fail_run.returncode, 0)
            qfile = legacy / "quarantine" / bdf
            self.assertTrue(qfile.is_file())
            qtext = qfile.read_text()
            self.assertIn("P4_STATUS=unresolved_teardown", qtext)
            self.assertIn("P4_LOG=cuda-rust.fail.log", qtext)

            blocked = run_q(f"check_device_quarantine {bdf}")
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("--clear-quarantine", blocked.stderr)

            # Clearance must fail on wrong ack-log, unhealthy host, or non-vfio-pci device.
            self.assertNotEqual(run_q(f"clear_device_quarantine {bdf} wrong.log").returncode, 0)
            self.assertNotEqual(run_q(f"clear_device_quarantine {bdf} cuda-rust.fail.log", health_ok=False).returncode, 0)
            self.assertNotEqual(run_q(f"clear_device_quarantine {bdf} cuda-rust.fail.log", vfio_ok=False).returncode, 0)
            self.assertTrue(qfile.is_file())

            # Verified clearance removes the quarantine file and unblocks attachment.
            cleared = run_q(f"clear_device_quarantine {bdf} {guest / 'log' / 'cuda-rust.fail.log'}")
            self.assertEqual(cleared.returncode, 0, cleared.stderr)
            self.assertFalse(qfile.exists())
            self.assertEqual(run_q(f"check_device_quarantine {bdf}").returncode, 0)


if __name__ == "__main__":
    unittest.main()
