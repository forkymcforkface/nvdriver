# Tesla P4 guest workloads

Build the Pascal payloads on the host with CUDA 11.8 and a compatible host C++
compiler. Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`.

```sh
STOCK_VIDEO_DIR=/path/to/extracted-580.178.04 sh tests/p4/build_payloads.sh
```

`STOCK_VIDEO_DIR` is optional for the smoke test. Set it for the matrix unless
the matching `libnvcuvid.so.1` and `libnvidia-encode.so.1` are already available
to the guest loader. The build writes `target/p4-acceptance/bin`, including a
SHA-256 manifest and the NV12 input shared by both driver runs. The guest smoke
wrapper also accepts the previous `target/p4/p4_smoke` location when the staged
binary is absent.

Use the repository GPU health, validation, and VFIO rules in `AGENTS.md` before
launching a physical guest. The host BDF goes to the VM launcher and the guest
BDF is supplied by the launcher as `$GPU_BDF`.

```sh
python3 tools/vm/run_vfio_guest.py --bdf <host-BDF> --driver rust \
  --cmd 'sh /repo/tests/p4/run_guest.sh "$GPU_BDF"'
```

Pass `--matrix` to opt into the CUDA API and library suite, four-layer LLM,
and H.264 and HEVC hardware encode/decode after the smoke test. Both codec
steps use the explicit guest PCI BDF. Rebuild the staged codec binary before
running either matrix so it accepts `--pci-bdf`. The guest needs
the matching 580.178.04 driver userspace and CUDA 11.8 libraries visible to the
dynamic loader. The CUDA IPC event check needs a writable POSIX shared memory
filesystem mounted at `/dev/shm`. `P4_CUDA_LIBRARY_PATH` prepends additional
library directories for the matrix. `P4_NVIDIA_SMI` can point to a staged
NVIDIA-SMI binary.

```sh
python3 tools/vm/run_vfio_guest.py --bdf <host-BDF> --driver stock --timeout 360 \
  --cmd 'P4_CUDA_LIBRARY_PATH=/usr/local/cuda/lib64 P4_RESULTS_DIR=/repo/target/p4-results/stock sh /repo/tests/p4/run_guest.sh --matrix "$GPU_BDF"'
```

For a matched Rust replay, use the same payloads and library paths with
`--driver rust` and a separate results directory. Use `P4_PAYLOAD_DIR` with the
guest-visible path if the host build used a custom staging directory.

Each GPU command runs in the foreground with its own deadline. The 15-second
NVIDIA-SMI deadline covers cold first open. The wrapper prints each step’s
exit status and stops at the first failure or timeout. Output
digests appear on the guest serial console. The codec runs write Annex B
bitstreams and tightly packed decoded NV12 frames to `P4_RESULTS_DIR`, which
defaults to `/tmp/p4-matrix` inside the guest. Use a directory on the repo mount
to retain those files. The matrix exercises one GPU, so it does not establish
cross-device P2P or NCCL parity.

To test NVDEC on its own, replay the four-frame Annex B stream saved by the
stock run. Pass `--hevc` for HEVC. The probe checks frame counts and writes
the decoded NV12 frames to `P4_VIDEO_DECODED` for a byte comparison.

```sh
P4_VIDEO_DECODED=/tmp/replayed.nv12 cuda_nvdec_nvenc_archived \
    --pci-bdf "$GPU_BDF" --decode-bitstream /path/to/stock-h264.annexb
```

The [December 7 stock baseline](../../reports/tesla-p4-stock-2026-12-07.json)
records the matched guest run, invocation results, and input and output hashes.

## Matched Linux 5.15 guest

With the existing 5.15.0-204 guest assets in `target/p4-validation`, stage the
IBT-audited Rust module and its manifest in `target/p4-acceptance/guest`, and
build the matched initramfs with GNU coreutils `timeout` available on the host. To build and test a candidate without replacing
the active image, supply the same separate output directory to both scripts.

```sh
export P4_GUEST_DIR="$PWD/target/p4-acceptance/guest/runtime-candidate"
tests/p4/build_matched_guest.sh
tests/p4/run_matched_guest.sh preflight-stock
tests/p4/run_matched_guest.sh preflight-rust
```

The matched guest uses 3 GiB of RAM for preflight and physical runs. On the P4
server, a 6 GiB guest previously triggered the host OOM killer during startup.

The preflight runs attach no GPU. Both verify writable POSIX shared memory,
child re-execution through `/proc/self/exe`, and CUDA userspace loader
dependencies. The Rust arm also verifies the driver version and the module
parameters `runtime_engines=1 bringup=0`. It enables and verifies `open_trace=1`
when the staged module declares that diagnostic, and records `unavailable` on
older modules. The Rust guest checks the
loaded module and firmware paths against the host manifests before loading the
module. Guest workload deadlines terminate the command's process group so the
CUDA IPC subprocesses stop before teardown. The Rust guest sends kernel
info messages to the VM serial console as they are emitted. Positive bring-up levels select
diagnostic staging and disable persistent Pascal runtime.

After the repository hardware gates and host checks pass, the matched physical
commands use the same kernel, image, and payload hashes in both arms. Run
`tests/p4/run_matched_guest.sh stock <host-BDF>` first, and proceed with
`tests/p4/run_matched_guest.sh rust <host-BDF>` after the stock guest succeeds
and tears down cleanly. Each run writes its verified inputs and serial output
to a unique log under the selected guest directory. A guest pass records
successful workload execution for that arm. Compare its output digests to the
matched baseline before claiming parity.

For a bounded CUDA context diagnostic, use `context-stock` and `context-rust`
with the same guest build, VFIO endpoint and host prerequisites as the full
matrix. Each guest records entry and return from CUDA initialization, device
lookup by PCI address, context creation and destruction. The last entry
without a return identifies the API that reached the 30-second deadline.
A successful diagnostic emits `P4_CONTEXT_PASS`. The full matrix emits
`P4_ACCEPTANCE_PASS`.

For decoder-only runs, set `P4_STOCK_VIDEO_LOG` to the serial log of a
passing stock matrix when building the guest. The builder verifies both
encoded streams and stages them with their stock decoded NV12 hashes.
Run `decode-h264-stock` and `decode-h264-rust` on the same VFIO endpoint.
Use `decode-hevc-stock` and `decode-hevc-rust` for HEVC. Each arm requires
four decoded frames and an NV12 hash matching the stock recording.

For a driver that requests individual GP104 firmware files, set
`P4_GP104_FIRMWARE_DIR=/lib/firmware/nvidia/gp104` when building the matched
guest. The builder follows distribution firmware symlinks and verifies all
20 ACR, GR, SEC2 and NVDEC files against the archived physical run's hashes.
The Rust guest repeats that verification before inserting the module.

To compare unmodified upstream on a cold P4, build the guest with the original
580.178.04 `nv-kernel.o_binary`. The builder looks under
`target/p4-validation/stock-580/kernel/nvidia/` or accepts the path in
`P4_GP10X_RM_OBJECT`. It extracts and verifies the 12-record `gp10x.fw`
used by upstream Devinit. The older 10-record pack gives NVML exit 6 on this
card. The driver-specific `gp104-devinit.fw` and `gp104-runtime.fw` inputs
are still checked separately.
