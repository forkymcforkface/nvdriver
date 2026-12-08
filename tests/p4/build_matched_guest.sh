#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo"
accept=target/p4-acceptance
legacy=target/p4-validation
guest=${P4_GUEST_DIR:-"$accept/guest"}
base="$legacy/matched-vmfs"
timeout_program=$(command -v timeout)
if [[ $("$timeout_program" --version) != "timeout (GNU coreutils)"* ]]; then
    echo "GNU coreutils timeout is required to bound guest process groups" >&2
    exit 1
fi

# Stage in a fresh directory so BusyBox links or probes from a previous build
# cannot survive into the image. Publish only after the complete cpio is ready.
mkdir -p "$guest"
stage=$(mktemp -d "$guest/.stage.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp -a "$base/." "$stage/"
mkdir -p "$stage/accept"
install -m 0755 tests/p4/matched_guest_init.sh "$stage/init"
install -m 0755 "$timeout_program" "$stage/bin/p4-timeout"
"${CC:-cc}" -O2 -Wall -Wextra -Werror tests/p4/matched_guest_shm_probe.c -o "$stage/bin/p4-shm-probe"
"${CC:-cc}" -O2 -Wall -Wextra -Werror tests/p4/cuda_context_probe.c -ldl -o "$stage/bin/p4-context"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror tests/p4/p4_heap_probe.c -o "$stage/bin/p4-heap-probe"
rm_object=${P4_GP10X_RM_OBJECT:-${NV_RS_580_BINARY:-}}
if [[ -z "$rm_object" && -f "$legacy/stock-580/kernel/nvidia/nv-kernel.o_binary" ]]; then
    rm_object="$legacy/stock-580/kernel/nvidia/nv-kernel.o_binary"
fi
if [[ -n "$rm_object" ]]; then
    pack=lib/firmware/nvidia-rs/580.178.04/gp10x.fw
    mkdir -p "$stage/${pack%/*}" "$stage/etc"
    python3 tools/extract_gv100_firmware.py --family gp10x --rm-object "$rm_object" \
        --out "$stage/$pack"
    printf '%s  %s\n' 078a9f46aea99e144f9c1a3820ffb63673e0e24bfe800e5e745baf21f079b360 \
        "$pack" >"$stage/etc/p4-gp10x.sha256"
    (cd "$stage" && sha256sum -c etc/p4-gp10x.sha256)
fi
if [[ -n ${P4_GP104_FIRMWARE_DIR:-} ]]; then
    raw="$stage/lib/firmware/nvidia/gp104"
    while read -r digest file; do
        install -D -m 0644 "$P4_GP104_FIRMWARE_DIR/$file" "$raw/$file"
    done < tests/p4/gp104-linux-firmware.sha256
    install -D -m 0644 tests/p4/gp104-linux-firmware.sha256 "$stage/etc/p4-gp104-linux-firmware.sha256"
    (cd "$raw" && sha256sum -c -) < tests/p4/gp104-linux-firmware.sha256
fi
decoder_inputs=()
if [[ -n ${P4_STOCK_VIDEO_LOG:-} ]]; then
    python3 tests/p4/stage_stock_bitstreams.py "$P4_STOCK_VIDEO_LOG" "$stage/etc/p4-video"
    decoder_inputs+=(tests/p4/stage_stock_bitstreams.py)
fi
find "$stage" -exec touch -h -d '@0' {} +
(
    cd "$stage"
    LC_ALL=C find . -print0 | LC_ALL=C sort -z |
        cpio --null --reproducible -o -H newc --owner=0:0 2>/dev/null |
        gzip -n -1
) > "$guest/initramfs.cpio.gz.new"
mv "$guest/initramfs.cpio.gz.new" "$guest/initramfs.cpio.gz"

sha256sum \
    tests/p4/matched_guest_init.sh tests/p4/matched_guest_shm_probe.c tests/p4/cuda_context_probe.c tests/p4/p4_heap_probe.c tests/p4/gp104-linux-firmware.sha256 \
    "${decoder_inputs[@]}" "$guest/initramfs.cpio.gz" \
    "$legacy/guest-sys/boot/vmlinuz-5.15.0-204-generic" \
    "$legacy/qemu-root/usr/bin/qemu-system-x86_64" "$legacy/qemu-root/usr/share/seabios/bios-256k.bin" \
    "$legacy"/guest-share/modules/{drm,nvidia,nvidia-uvm}.ko \
    "$legacy"/guest-share/firmware/{gp104-devinit,gp104-runtime}.fw \
    "$legacy"/guest-share/bin/{nvidia-smi,native-hello} \
    "$legacy"/guest-share/lib/{libc.so.6,libcuda.so.1,libnvidia-ml.so.1,libnvidia-gpucomp.so.1,libnvidia-ptxjitcompiler.so.1} \
    "$legacy"/guest-share/cuda11/{libcublas.so.11,libcublasLt.so.11,libcufft.so.10,libcurand.so.10,libnvrtc.so.11.2,libnvrtc-builtins.so.11.8,libcusparse.so.11,libcusolver.so.11} \
    "$accept"/bin/{p4_smoke,native_hello.sm61.cubin,cuda_parity_suite,cuda_llm_engine_parity,cuda_nvdec_nvenc_archived,inputs/synthetic-256x256-4frames.nv12,lib-video/libnvcuvid.so.1,lib-video/libnvidia-encode.so.1} \
    > "$guest/inputs.sha256.new"
mv "$guest/inputs.sha256.new" "$guest/inputs.sha256"
