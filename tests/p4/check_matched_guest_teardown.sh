#!/bin/sh
# Exercise the matched guest's cleanup verdict with no devices or loaded modules.
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
eval "$(sed -n '/^remove_rust() {$/,/^}$/p; /^cleanup() {$/,/^}$/p' "$script_dir/matched_guest_init.sh")"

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
expect_teardown 1 'nvidia_rs: GP107 runtime quarantined'

# Stub the command runner. No module or sysfs operation is executed.
step() {
    echo "$1"
    [ "$1" != "$failure" ]
}
expect_removal() {
    failure=$1
    rc=0
    steps=$(remove_rust) || rc=$?
    if [ "$rc" != "$2" ] || [ "$steps" != "$3" ]; then
        printf 'Unexpected removal after [%s], exit %s, steps [%s]\n' "$failure" "$rc" "$steps" >&2
        return 1
    fi
}

expect_removal none 0 'rust-rmmod'
bdf=0000:01:00.0
expect_removal rust-prepare-remove 1 'rust-prepare-remove'
expect_removal rust-unbind 1 'rust-prepare-remove
rust-unbind'
expect_removal none 0 'rust-prepare-remove
rust-unbind
rust-rmmod'
