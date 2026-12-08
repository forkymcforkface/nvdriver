#!/bin/sh
# Exercise the matched guest's cleanup verdict with no devices or loaded modules.
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
eval "$(sed -n '/^cleanup() {$/,/^}$/p' "$script_dir/matched_guest_init.sh")"

bdf=
grep() {
    # Simulate a guest whose modules have already been removed.
    for arg do
        [ "$arg" != /proc/modules ] || return 1
    done
    command grep "$@"
}
dmesg() {
    printf '%s\n' "$diagnostic"
}

expect_teardown() {
    expected=$1
    diagnostic=$2
    status=0
    receipt=$(cleanup) || status=$?
    if [ "$status" != "$expected" ] || [ "$receipt" != "P4_TEARDOWN_EXIT=$expected" ]; then
        printf 'Unexpected teardown status %s and receipt [%s] for [%s]\n' \
            "$status" "$receipt" "$diagnostic" >&2
        return 1
    fi
}

expect_teardown 0 'nvidia_rs: module unloaded'
expect_teardown 1 'nvidia_rs: runtime worker teardown failed (-5); GPU session quarantined'
expect_teardown 1 'runtime worker teardown reported error during remove (-5)'
expect_teardown 1 'nvidia_rs: retaining GP104 DMA mappings after an unverified stop'
expect_teardown 1 'Devinit DMA drain failed'
