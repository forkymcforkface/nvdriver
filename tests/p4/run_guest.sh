#!/bin/sh
# Guest invocation and payload setup are documented in tests/p4/README.md.
matrix=false
if [ "${1:-}" = "--matrix" ]; then
    matrix=true
    shift
fi
if [ "$#" -gt 1 ]; then
    echo "Usage: $0 [--matrix] [guest PCI BDF]" >&2
    exit 2
fi
gpu_bdf=${1:-0000:01:00.0}
proc_driver=/proc/driver/nvidia
payload_dir=${P4_PAYLOAD_DIR:-/repo/target/p4-acceptance/bin}
smoke=$payload_dir/p4_smoke
if ! "$matrix" && [ -z "${P4_PAYLOAD_DIR:-}" ] && [ ! -x "$smoke" ]; then
    smoke=/repo/target/p4/p4_smoke
fi
if [ ! -x "$smoke" ]; then
    echo "SMOKE: FAIL missing executable $smoke. Build it with sh tests/p4/build_payloads.sh." >&2
    exit 1
fi

if "$matrix"; then
    video_input=$payload_dir/inputs/synthetic-256x256-4frames.nv12
    results=${P4_RESULTS_DIR:-/tmp/p4-matrix}
    for name in cuda_parity_suite cuda_llm_engine_parity cuda_nvdec_nvenc_archived; do
        if [ ! -x "$payload_dir/$name" ]; then
            echo "P4 MATRIX: missing executable $payload_dir/$name" >&2
            exit 1
        fi
    done
    for path in "$payload_dir/native_hello.sm61.cubin" "$video_input"; do
        if [ ! -r "$path" ]; then
            echo "P4 MATRIX: missing input $path" >&2
            exit 1
        fi
    done
    mkdir -p "$results" || exit 1
    LD_LIBRARY_PATH="$payload_dir/lib-video${P4_CUDA_LIBRARY_PATH:+:$P4_CUDA_LIBRARY_PATH}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
fi

for f in /repo/target/p4/procdriver-files/*; do
    [ -e "$f" ] || continue
    cp -f "$f" /tmp/proc_driver/nvidia/ 2>/dev/null || true
done

echo "--- EVIDENCE: procdriver tree ---"
ls "$proc_driver/" 2>/dev/null
echo "--- EVIDENCE: per-gpu information ---"
cat "$proc_driver/gpus/$gpu_bdf/information" 2>/dev/null || echo "(no information file)"
echo "--- EVIDENCE: /dev/nvidia* ---"
ls -l /dev/nvidia* 2>/dev/null | head -10
echo "--- EVIDENCE: hwmon (name=nvdriver) ---"
for h in /sys/class/hwmon/hwmon*; do
    n=$(cat "$h/name" 2>/dev/null)
    [ "$n" = "nvdriver" ] || continue
    echo "hwmon=$h name=$n temp=$(cat $h/temp1_input 2>/dev/null) power=$(cat $h/power1_average 2>/dev/null) gpc=$(cat $h/gpc_clock_mhz 2>/dev/null) mem=$(cat $h/mem_clock_mhz 2>/dev/null) util=$(cat $h/gpu_util_pct 2>/dev/null)"
done
echo "--- EVIDENCE: module params in use ---"
cat /sys/module/nvidia_rs/parameters/driver_version 2>/dev/null
run_step() {
    step=$1
    seconds=$2
    shift 2
    echo "--- $step ---"
    timeout -k 2 "$seconds" "$@"
    status=$?
    printf 'P4_STEP %s status=%s\n' "$step" "$status"
    return "$status"
}

run_workloads() {
    run_step nvidia-smi 10 "${P4_NVIDIA_SMI:-/usr/bin/nvidia-smi}" \
        --query-gpu=name,driver_version,memory.total --format=csv,noheader || return "$?"
    run_step SMOKE 30 "$smoke" || return "$?"
    if "$matrix"; then
        run_step cuda-parity-suite 60 "$payload_dir/cuda_parity_suite" \
            "$payload_dir/native_hello.sm61.cubin" "$gpu_bdf" || return "$?"
        run_step cuda-llm-engine 90 "$payload_dir/cuda_llm_engine_parity" || return "$?"
        P4_VIDEO_INPUT="$video_input" P4_VIDEO_BITSTREAM="$results/encoded.h264" \
            P4_VIDEO_DECODED="$results/decoded-h264.nv12" \
            run_step nvenc-nvdec-h264 45 "$payload_dir/cuda_nvdec_nvenc_archived" --pci-bdf "$gpu_bdf" || return "$?"
        P4_VIDEO_INPUT="$video_input" P4_VIDEO_BITSTREAM="$results/encoded.hevc" \
            P4_VIDEO_DECODED="$results/decoded-hevc.nv12" \
            run_step nvenc-nvdec-hevc 45 "$payload_dir/cuda_nvdec_nvenc_archived" --pci-bdf "$gpu_bdf" --hevc || return "$?"
    fi
}

run_workloads
rc=$?
echo "--- NVIDIA dmesg ---"
dmesg | grep -iE "nvidia_rs|NVRM|bringup|acr|pmu|xid" | tail -40
exit "$rc"
