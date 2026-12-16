#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$repo"
accept=target/p4-acceptance
legacy=target/p4-validation
guest="$accept/guest"
base="$legacy/matched-vmfs"
kernel="$legacy/guest-sys/lib/modules/5.15.0-204-generic/kernel"
for module in "$legacy"/guest-share/modules/{nvidia,nvidia-uvm}.ko; do
    if [[ $(modinfo -F version "$module") != 580.178.04 ]]; then
        echo "Expected NVIDIA 580.178.04 in $module" >&2
        exit 1
    fi
done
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
mkdir -p "$stage"/{dev,proc,sys,tmp,lab,accept,bin,lib64}
install -m 0755 "$base/bin/busybox" "$stage/bin/"
install -m 0755 "$base/lib64/ld-linux-x86-64.so.2" "$stage/lib64/"
install -m 0644 "$kernel"/{fs/{netfs/netfs,fscache/fscache,9p/9p},net/9p/{9pnet,9pnet_virtio}}.ko "$stage/"
install -m 0755 tests/p4/matched_guest_init.sh "$stage/init"
install -m 0755 "$timeout_program" "$stage/bin/p4-timeout"
"${CC:-cc}" -O2 -Wall -Wextra -Werror tests/p4/matched_guest_shm_probe.c -o "$stage/bin/p4-shm-probe"
# Follow linux-firmware symlinks so the guest needs only the listed blobs.
while read -r _ file; do
    case "$file" in
        nvidia/gp104/*) source="${P4_GP104_FIRMWARE_DIR:-/lib/firmware/nvidia/gp104}/${file#nvidia/gp104/}" ;;
        nvidia-rs/*) source="target/firmware/$file" ;;
        *) exit 1 ;;
    esac
    install -D -m 0644 "$source" "$stage/lib/firmware/$file"
done < tests/p4/firmware.sha256
install -D -m 0644 tests/p4/firmware.sha256 "$stage/etc/p4-firmware.sha256"
(cd "$stage/lib/firmware" && sha256sum -c --strict "$repo/tests/p4/firmware.sha256")
find "$stage" -exec touch -h -d '@0' {} +
(
    cd "$stage"
    LC_ALL=C find . -print0 | LC_ALL=C sort -z |
        cpio --null --reproducible -o -H newc --owner=0:0 2>/dev/null |
        gzip -n -1
) > "$guest/initramfs.cpio.gz.new"
mv "$guest/initramfs.cpio.gz.new" "$guest/initramfs.cpio.gz"

sha256sum \
    tests/p4/{run_matched_guest.sh,matched_guest_init.sh,matched_guest_shm_probe.c,firmware.sha256} \
    "$guest/initramfs.cpio.gz" \
    "$legacy/guest-sys/boot/vmlinuz-5.15.0-204-generic" \
    "$legacy/qemu-root/usr/bin/qemu-system-x86_64" "$legacy/qemu-root/usr/share/seabios/bios-256k.bin" \
    "$legacy"/guest-share/modules/{drm,nvidia,nvidia-uvm}.ko \
    "$guest/modules/nvidia_rs.ko" \
    "$legacy"/guest-share/bin/{nvidia-smi,native-hello} \
    "$legacy"/guest-share/lib/{libc.so.6,libm.so.6,libgcc_s.so.1,libstdc++.so.6} \
    "$legacy"/guest-share/lib/{libcuda.so.1,libnvidia-ml.so.1,libnvidia-gpucomp.so.1,libnvidia-ptxjitcompiler.so.1} \
    "$legacy"/guest-share/cuda11/{libcublas.so.11,libcublasLt.so.11,libcufft.so.10,libcurand.so.10,libnvrtc.so.11.2,libnvrtc-builtins.so.11.8,libcusparse.so.11,libcusolver.so.11} \
    "$accept"/bin/{p4_smoke,native_hello.sm61.cubin,cuda_parity_suite,cuda_llm_engine_parity} \
    > "$guest/inputs.sha256.new"
mv "$guest/inputs.sha256.new" "$guest/inputs.sha256"
