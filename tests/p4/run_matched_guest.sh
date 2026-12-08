#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
accept="$repo/target/p4-acceptance"
legacy="$repo/target/p4-validation"
guest=${P4_GUEST_DIR:-"$accept/guest"}
mode=${1:?expected preflight-stock, preflight-rust, stock, rust, context-stock, context-rust, heap-stock, heap-rust or a decode mode}
guest_mode=${mode#context-}
decode_args=
case "$mode" in
    heap-stock|heap-rust)
        guest_mode=${mode#heap-}
        if ! grep -q '  tests/p4/p4_heap_probe.c$' "$guest/inputs.sha256"; then
            echo 'Rebuild the matched guest to include the P4 heap probe' >&2
            exit 1
        fi
        ;;
    decode-h264-stock|decode-h264-rust|decode-hevc-stock|decode-hevc-rust)
        guest_mode=${mode##*-}
        codec=${mode#decode-}
        codec=${codec%-*}
        decode_args=" p4_decode=$codec"
        if ! grep -q '  tests/p4/stage_stock_bitstreams.py$' "$guest/inputs.sha256"; then
            echo 'Build the guest with P4_STOCK_VIDEO_LOG set to a passing stock matrix log' >&2
            exit 1
        fi
        ;;
esac
if [[ $mode == context-* ]] && ! grep -q '  tests/p4/cuda_context_probe.c$' "$guest/inputs.sha256"; then
    echo "Rebuild the guest with tests/p4/build_matched_guest.sh for context diagnostics" >&2
    exit 1
fi
if ! grep -q '  tests/p4/matched_guest_init.sh$' "$guest/inputs.sha256"; then
    echo "Build the selected guest directory with tests/p4/build_matched_guest.sh" >&2
    exit 1
fi

manifest_digest() {
    local manifest=$1 path=$2 digest
    digest=$(awk -v path="$path" 'NF == 2 && $2 == path {print $1}' "$manifest")
    if [[ ! $digest =~ ^[0-9a-f]{64}$ ]]; then
        printf 'Expected one SHA-256 for %s in %s\n' "$path" "$manifest" >&2
        return 1
    fi
    printf '%s' "$digest"
}

rust_digest=$(manifest_digest "$accept/guest/rust-module.sha256" target/p4-acceptance/guest/modules/nvidia_rs.ko)
devinit_digest=$(manifest_digest "$guest/inputs.sha256" target/p4-validation/guest-share/firmware/gp104-devinit.fw)
runtime_digest=$(manifest_digest "$guest/inputs.sha256" target/p4-validation/guest-share/firmware/gp104-runtime.fw)
case "$mode" in
    preflight-stock|preflight-rust)
        test "$#" -eq 1
        if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
            accel=kvm cpu=host
        else
            accel=tcg cpu=max
        fi
        vfio=()
        ;;
    stock|rust|context-stock|context-rust|heap-stock|heap-rust|decode-h264-stock|decode-h264-rust|decode-hevc-stock|decode-hevc-rust)
        test "$#" -eq 2
        bdf=$2
        [[ "$bdf" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]
        p=/sys/bus/pci/devices/$bdf
        test "$(cat "$p/vendor")" = 0x10de
        test "$(cat "$p/device")" = 0x1bb3
        test "$(basename "$(readlink "$p/driver")")" = vfio-pci
        test -c /dev/kvm
        PYTHONDONTWRITEBYTECODE=1 python3 - "$repo/tools/vm" "$bdf" <<'PYTHON'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from run_vfio_guest import validate_iommu_group

bdf = sys.argv[2]
devices = Path("/sys/bus/pci/devices")
members = [entry.name for entry in (devices / bdf / "iommu_group/devices").iterdir()]
transfer = validate_iommu_group(bdf, members, devices=devices)
if transfer != [bdf]:
    raise SystemExit(f"Expected one GPU endpoint for this run, would transfer {transfer}")
print(f"IOMMU members {sorted(members)}; transferring {transfer}")
PYTHON
        test "$(( $(cat /proc/sys/kernel/tainted) & 128 ))" -eq 0
        if ps -eo stat,comm | grep -Eq '^D[^[:space:]]*[[:space:]]+(nv_open_q|nvidia)'; then
            echo 'ABORT: blocked NVIDIA kernel thread' >&2
            exit 1
        fi
        ulimit -l 8388608
        accel=kvm cpu=host
        vfio=(-device pcie-root-port,id=rp1,slot=1,chassis=1 -device "vfio-pci,host=$bdf,bus=rp1")
        ;;
    *) exit 2 ;;
esac
rust_args=
case "$guest_mode" in
    preflight-rust|rust)
        param_types=$(modinfo -F parmtype "$accept/guest/modules/nvidia_rs.ko")
        trace=0
        if grep -Fxq 'open_trace:bool' <<<"$param_types"; then
            trace=1
        fi
        rust_args=" loglevel=8 p4_open_trace=$trace p4_rust_sha256=$rust_digest p4_devinit_sha256=$devinit_digest p4_runtime_sha256=$runtime_digest"
        ;;
esac
context_args=
case "$mode" in
    context-*) context_args=" p4_context_only=1" ;;
    heap-*) context_args=" p4_heap_only=1" ;;
esac
mkdir -p "$guest/log"
log=$(mktemp "$guest/log/$mode.XXXXXX.log")
printf 'Serial log %s\n' "$log"
(cd "$repo" && sha256sum -c "$guest/inputs.sha256" "$accept/guest/rust-module.sha256") | tee -a "$log"
set +e
timeout -k 5 330 "$legacy/qemu-root/usr/bin/qemu-system-x86_64" \
    -machine "q35,accel=$accel" -cpu "$cpu" -m 3072 -smp 3 \
    -nodefaults -display none -serial stdio -monitor none -no-reboot -nic none \
    -bios "$legacy/qemu-root/usr/share/seabios/bios-256k.bin" \
    -kernel "$legacy/guest-sys/boot/vmlinuz-5.15.0-204-generic" \
    -initrd "$guest/initramfs.cpio.gz" \
    -append "console=ttyS0 rdinit=/init panic=-1 nokaslr pci=realloc p4_mode=$guest_mode$rust_args$context_args$decode_args" \
    -virtfs "local,path=$legacy/guest-share,mount_tag=lab,security_model=none,readonly=on" \
    -virtfs "local,path=$accept,mount_tag=accept,security_model=none,readonly=on" \
    "${vfio[@]}" 2>&1 | tee -a "$log"
results=("${PIPESTATUS[@]}")
set -e
if [ "${results[0]}" -ne 0 ] || [ "${results[1]}" -ne 0 ]; then
    printf 'QEMU exit %s, serial recorder exit %s. See %s\n' "${results[@]}" "$log" >&2
    exit 1
fi
if ! grep -Eq $'^P4_TEARDOWN_EXIT=0\r?$' "$log" || ! grep -Eq $'^P4_GUEST_EXIT=0\r?$' "$log"; then
    printf 'Guest or teardown failed. Last recorded steps from %s\n' "$log" >&2
    grep -E '^P4_(MODE|STEP|TEARDOWN_EXIT|GUEST_EXIT)' "$log" | tail -12 >&2
    exit 1
fi
case "$mode" in
    preflight-*) grep -q '^P4_PREFLIGHT_PASS' "$log" ;;
    decode-*) grep -q "^P4_DECODE_PASS $codec" "$log" ;;
    heap-*) grep -q '^P4_HEAP_PASS' "$log" ;;
    context-*) grep -q '^P4_CONTEXT_PASS' "$log" ;;
    *) grep -q '^P4_ACCEPTANCE_PASS' "$log" ;;
esac
