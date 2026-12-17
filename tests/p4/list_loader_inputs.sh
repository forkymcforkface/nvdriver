#!/bin/bash
set -euo pipefail

legacy=${1:-target/p4-validation}

for required in \
    "$legacy"/guest-share/lib/{libc.so.6,libm.so.6,libgcc_s.so.1,libstdc++.so.6} \
    "$legacy"/guest-share/lib/{libcuda.so.1,libnvidia-ml.so.1,libnvidia-gpucomp.so.1,libnvidia-ptxjitcompiler.so.1} \
    "$legacy"/guest-share/cuda11/{libcublas.so.11,libcublasLt.so.11,libcufft.so.10,libcurand.so.10,libnvrtc.so.11.2,libnvrtc-builtins.so.11.8,libcusparse.so.11,libcusolver.so.11}; do
    if [[ ! -e "$required" ]]; then
        echo "Missing required loader library: $required" >&2
        exit 1
    fi
done

unexpected=$(find -H "$legacy/guest-share/lib" "$legacy/guest-share/cuda11" -mindepth 1 ! -type f ! -type l)
if [[ -n "$unexpected" ]]; then
    echo "Unexpected non-file entry in loader-visible library tree:" >&2
    printf '%s\n' "$unexpected" >&2
    exit 1
fi

entries=$(find -H "$legacy/guest-share/lib" "$legacy/guest-share/cuda11" -mindepth 1 \( -type f -o -type l \) | LC_ALL=C sort)
if grep -q '[[:space:]]' <<<"$entries"; then
    echo "Whitespace is not allowed in loader-visible library paths" >&2
    exit 1
fi

printf '%s\n' "$entries"
