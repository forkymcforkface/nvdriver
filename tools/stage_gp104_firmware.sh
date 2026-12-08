#!/bin/sh
# Usage: sh tools/stage_gp104_firmware.sh LINUX_FIRMWARE/nvidia/gp104 FIRMWARE_ROOT
set -eu

if [ "$#" -ne 2 ]; then
    printf 'Usage: %s LINUX_FIRMWARE/nvidia/gp104 FIRMWARE_ROOT\n' "$0" >&2
    exit 2
fi

source_dir=$1
destination=$2/nvidia/gp104
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
manifest=$script_dir/firmware/gp104-linux-firmware.sha256
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 1' HUP INT TERM

# Verify a private copy. Fragment symlinks into GP102 or GM200 are resolved
# by install, so the result needs no paths outside the GP104 directory.
while read -r digest file; do
    install -D -T -m 0644 "$source_dir/$file" "$scratch/$file"
done < "$manifest"
(cd "$scratch" && sha256sum --strict --check "$manifest")

while read -r digest file; do
    install -D -T -m 0644 "$scratch/$file" "$destination/$file"
done < "$manifest"
