#!/usr/bin/env python3
"""Compare stock 580.178.04 vs nvidia_rs extended Tesla P4 CUDA parity logs."""

import argparse
import json
from pathlib import Path
import re

BDF_RE = r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]"
DIGEST_RE = re.compile(r"0x[0-9a-f]{16}")

BOOL_CHECKS = (
    "cublas_broad_ok",
    "cublaslt_broad_ok",
    "cufft_broad_ok",
    "curand_broad_ok",
    "multistream_dag_ok",
    "graph_broad_ok",
    "vmm_broad_ok",
    "mempool_ok",
    "vmm_fd_ipc_ok",
    "mp_chained_ipc_ok",
    "mt_stress_ok",
    "vram_highwater_ok",
    "uvm_pingpong_ok",
    "host_reg_ok",
    "graph_child_node_ok",
    "mp_concurrent_ok",
    "cublas_batched_ok",
    "cusparse_broad_ok",
    "cusolver_broad_ok",
    "nvrtc_jit_ok",
    "memcpy3d_hostalloc_ok",
    "multi_ctx_graph_ok",
    "uvm_readmostly_ok",
    "ipc_async_event_ok",
    "stream_batch_memop_ok",
    "coop_malloc_ok",
    "cusolver_qr_ok",
    "cusparse_spgemm_ok",
    "memcpy2d_d2d_ok",
    "ptr_attrs_ok",
)

DIGEST_KEYS = (
    "cublas_trans_digest",
    "cublas_dgemm_digest",
    "cublas_blas12_digest",
    "cublas_int8_digest",
    "cublaslt_epilogue_digest",
    "cufft_batched_digest",
    "cufft_3d_digest",
    "cufft_r2c_digest",
    "cufft_z2z_digest",
    "curand_multi_digest",
    "multistream_dag_digest",
    "graph_update_digest",
    "capture_dag_digest",
    "vmm_remap_digest",
    "mempool_digest",
    "vmm_fd_ipc_digest",
    "mp_chained_ipc_digest",
    "mt_stress_digest",
    "vram_highwater_digest",
    "uvm_pingpong_digest",
    "host_reg_digest",
    "graph_child_node_digest",
    "mp_concurrent_digest",
    "cublas_batched_digest",
    "cublas_fp16_digest",
    "cusparse_spmv_digest",
    "cusparse_spmm_digest",
    "cusolver_lu_digest",
    "cusolver_chol_digest",
    "nvrtc_jit_digest",
    "memcpy3d_hostalloc_digest",
    "multi_ctx_graph_digest",
    "uvm_readmostly_digest",
    "ipc_async_event_digest",
    "stream_batch_memop_digest",
    "coop_malloc_digest",
    "cusolver_qr_digest",
    "cusparse_spgemm_digest",
    "memcpy2d_d2d_digest",
    "ptr_attrs_digest",
)


def _unique(matches, description):
    values = list(matches)
    if len(values) != 1:
        raise ValueError(f"Expected one {description}, found {len(values)}")
    return values[0]


def parse_extended_arm(path, arm):
    lines = Path(path).read_text(errors="replace").splitlines()

    def field(name):
        return _unique((line.split("=", 1)[1] for line in lines if line.startswith(name + "=")), name)

    m = re.fullmatch(rf"{arm} KERNEL=5\.15\.0-204-generic BDF=({BDF_RE})", field("P4_MODE"))
    host_bdf = field("P4_HOST_BDF")
    if not m or not re.fullmatch(BDF_RE, host_bdf):
        raise ValueError(f"Unexpected {arm} guest identity, kernel or PCI address")
    generation = field("P4_GENERATION")
    manifest = field("P4_INPUTS_SHA256")
    if not re.fullmatch(r"[0-9a-f]{64}", generation) or not re.fullmatch(r"[0-9a-f]{64}", manifest):
        raise ValueError("Invalid generation or input manifest digest")
    if generation != manifest:
        raise ValueError("Generation identifier does not match input manifest digest")

    events = iter(
        (i, line)
        for i, line in enumerate(lines)
        if line.startswith((
            "P4_STEP_BEGIN",
            "P4_STEP_END",
            "P4_WORKLOAD_SET",
            "P4_EXTENDED_PASS",
            "P4_TEARDOWN_EXIT",
            "P4_GUEST_EXIT",
            "P4_QEMU_EXIT",
            "P4_PREFLIGHT_PASS",
            "P4_UNHEALTHY",
        ))
    )

    def expect(marker):
        idx, ev = next(events, (None, "end of log"))
        if ev != marker:
            raise ValueError(f"Expected {marker}, got {ev}")
        return idx

    def step(label):
        begin = expect(f"P4_STEP_BEGIN {label}")
        end = expect(f"P4_STEP_END {label} rc=0")
        return lines[begin + 1 : end]

    step("verify-inputs")
    step("verify-mounted-inputs")
    step("shm-reexec")
    step("drm-insmod")
    expect("P4_WORKLOAD_SET=cuda")
    step(f"{arm}-insmod")
    if arm == "stock":
        step("stock-uvm-insmod")
    nvml_lines = step("nvidia-smi")
    nvml = _unique(
        (
            g.groups()
            for line in nvml_lines
            if (g := re.fullmatch(r"(Tesla P4), (580\.178\.04), (\d+) MiB", line))
        ),
        "nvidia-smi baseline",
    )
    ext_lines = step("cuda-extended")
    nvml_after_lines = step("nvidia-smi-after")
    nvml_after = _unique(
        (
            g.groups()
            for line in nvml_after_lines
            if (g := re.fullmatch(r"(Tesla P4), (580\.178\.04), (\d+) MiB", line))
        ),
        "nvidia-smi-after baseline",
    )
    if nvml != nvml_after or int(nvml[2]) <= 0:
        raise ValueError(f"Invalid or changed {arm} NVML baseline")
    expect("P4_EXTENDED_PASS")
    if arm == "stock":
        step("stock-uvm-rmmod")
    else:
        step("rust-prepare-remove")
        step("rust-unbind")
    step(f"{arm}-rmmod")
    step("drm-rmmod")
    expect("P4_TEARDOWN_EXIT=0")
    expect("P4_GUEST_EXIT=0")
    expect("P4_QEMU_EXIT=0")
    if next(events, None) is not None:
        raise ValueError("Extra events after guest exit")

    json_line = _unique((line for line in ext_lines if line.startswith("{")), "cuda-extended JSON")
    data = json.loads(json_line)
    if not isinstance(data, dict) or data.get("passed") is not True:
        raise ValueError("Extended parity workload did not report passed=true")
    for key in BOOL_CHECKS:
        if data.get(key) is not True:
            raise ValueError(f"Extended check {key} did not pass: {data.get(key)!r}")
    for key in DIGEST_KEYS:
        val = str(data.get(key, ""))
        if not DIGEST_RE.fullmatch(val):
            raise ValueError(f"Missing/invalid digest for {key}: {val!r}")
    return {
        "host_bdf": host_bdf,
        "guest_bdf": m.group(1),
        "generation": generation,
        "input_manifest_sha256": manifest,
        "nvml_identity": list(nvml[:2]),
        "extended": data,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=["stock", "rust"], help="Validate one single-arm log")
    parser.add_argument("stock_log", metavar="LOG")
    parser.add_argument("rust_log", metavar="RUST_LOG", nargs="?")
    args = parser.parse_args()
    if bool(args.check) == bool(args.rust_log):
        parser.error("supply two logs to compare or --check with one log")

    try:
        if args.check:
            parse_extended_arm(args.stock_log, args.check)
            return 0
        stock = parse_extended_arm(args.stock_log, "stock")
        rust = parse_extended_arm(args.rust_log, "rust")
        for field_name in ("host_bdf", "guest_bdf", "generation", "input_manifest_sha256"):
            if stock[field_name] != rust[field_name]:
                raise ValueError(f"Mismatched {field_name}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Invalid extended parity input: {error}\n")

    differences = {k: {"stock": stock[k], "rust": rust[k]} for k in stock if stock[k] != rust[k]}
    print(
        json.dumps(
            {
                "compute_match": not differences,
                "differences": differences,
                "stock_results": stock,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 1 if differences else 0


if __name__ == "__main__":
    raise SystemExit(main())
