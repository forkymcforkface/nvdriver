# GeForce RTX 40 Series (Ada Lovelace) — Plain-English Notes & Performance

This page explains, in plain English, what works today on **GeForce RTX 40 Series** (`AD102`–`AD107`) cards, how `nvidia_rs.ko` compares in speed to NVIDIA's proprietary **580.196.07** driver on a real **RTX 4060 (`AD107`, `10de:2882`, `8 GiB` GDDR6)**, and why hardware fuses limit raw silicon unlocks on Ada compared to older datacenter cards.

For the full raw benchmark tables and architecture matrix, see [docs/PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md#head-to-head-performance-benchmark-ad107-geforce-rtx-4060). For verbatim hardware run logs, see [#1042](https://github.com/nvdriver/nvdriver/pull/1042#issuecomment-7533208463) (driver fixes in [#1026](https://github.com/nvdriver/nvdriver/pull/1026) and [#1027](https://github.com/nvdriver/nvdriver/pull/1027)).

---

## Performance vs. NVIDIA's Official Driver (RTX 4060)

All comparisons were run on the **exact same physical RTX 4060** inside identical disposable Linux VFIO VMs, comparing `nvidia_rs.ko` against NVIDIA's stock `580.196.07` driver.

### 1. Everyday / Out-of-the-Box Speed: **2× to Nearly 10× Faster**

- On Linux by default (without `nvidia-persistenced` running in the background), NVIDIA's official driver puts the GPU's internal GSP firmware back to sleep every time a program exits, then takes about **1.63 seconds** to wake it back up for the next command.
- Our Rust driver (`nvidia_rs.ko`) keeps the GPU awake after the first open, so subsequent programs start in about **0.17 seconds instead of 1.63 seconds** — a **9.8× median speedup** (3-run samples: `165.1 / 167.0 / 1,711.6 ms` with `1,711.6 ms` on the initial boot vs. `1,631.1 / 1,632.8 / 1,710.5 ms` on every run with stock).
- Because of that, real CLI and batch workloads finish dramatically faster out of the box, with **bit-identical** outputs:
  - **77-check CUDA Parity Suite:** `2.25 s` vs. `5.53 s` (**2.45× faster**)
  - **1080p NVENC video encoding** (300 frames, H.264 / HEVC / AV1, preset `p4`): `218.6–220.5 fps` vs. `98.2–99.6 fps` (**2.21×–2.23× faster**)
  - **1080p NVDEC video decoding** (300 frames, H.264 / HEVC / AV1): `266.7–339.0 fps` vs. `107.2–118.3 fps` (**2.49×–2.87× faster**)
  - **Full mixed workflow wall time** (compute + parity + 3-codec video): `16.52 s` vs. `31.35 s` (**1.90× faster**)

### 2. Long-Running / Steady-State Speed: **Effectively Tied**

When NVIDIA's official driver is kept warm (by holding `/dev/nvidia0` open in the background), both drivers run at essentially the same hardware speed:

- **VRAM memory bandwidth, VRAM copy, PCIe transfers, and raw AI/Tensor math:** **99.9%–100.0%** identical (`253.61` vs. `253.76 GB/s` STREAM Triad, `251.25` vs. `251.20 GB/s` D2D copy, `13.15 / 13.20` vs. `13.17 / 13.21 GB/s` PCIe H2D/D2H, `34.38 / 68.67` vs. `34.37 / 68.67 TFLOPS` raw PTX Tensor MMA).
- **Sustained matrix math (cuBLAS), CUDA Graphs, and warm video:** **90%–98%** of NVIDIA's speed (`52.41` vs. `53.33 TFLOPS` FP16 cuBLAS GEMM, `43.20` vs. `41.49 µs` 50-op CUDA Graph replay, `219–339 fps` vs. `231–368 fps` warm 1080p NVENC/NVDEC), with identical output digests.

---

## Why Hardware Fuses Can't Be Unlocked on Ada (and What *Is* Unlocked)

On older datacenter cards like the **Tesla V100** (`GV100`), NVIDIA capped memory clocks in software, so our driver can raise them directly for **+26.8% more raw memory bandwidth**.

On the **RTX 4060 (`AD107`)**, NVIDIA moved those limits into silicon hardware:
- **Factory-burned fuses** identify the card as a consumer RTX 4060 (for example, running FP16→FP32 tensor accumulation at half rate).
- **Hardware privilege locks (PLM)** block the host CPU and any Linux driver from writing to those control registers. Only microcode cryptographically signed by NVIDIA's private key (verified by the GPU's internal boot ROM before Linux loads) has permission to change them. When tested with `unlock_ada_tensor=1`, the GPU hardware itself rejected the write (`plm=0xffffff8f`).

No Linux driver (open-source or proprietary) can undo those physical fuses in software. However, `nvidia_rs` still removes NVIDIA's **software-only restrictions** and leaves room for clean software improvements:

1. **Software restrictions already removed:**
   - **No artificial NVENC session cap** on consumer GeForce cards.
   - **Full PCIe and BAR1 peer-to-peer (P2P)** unlocked across multiple GeForce cards and VFIO VMs.
   - **Resizable BAR1 enabled by default** with no virtualization/VFIO allowlist blocks.
2. **Future software headroom on RTX 40 Series:**
   - Standard **GPU core / GDDR6 memory clock-offset and power-limit tuning** through the GSP firmware's allowed controls (the same mechanism used by Linux/Windows overclocking tools).
   - Closing the remaining **2%–8% warm-GPU gap** in submission latency, P-state boost ramp, and warm video/cuBLAS paths.

---

## Verified Silicon Coverage on RTX 4060 (`AD107`)

Verified live on physical RTX 4060 (`10de:2882`) across all four standalone kernel modules (`nvidia_rs`, `nvidia_rs_modeset`, `nvidia_rs_drm`, `nvidia_rs_peermem`) with clean unload and zero kernel warnings:

- **Core:** Automatic `580.196.07` GSP-RM selection ([#1026](https://github.com/nvdriver/nvdriver/pull/1026)), `nvidia-smi`/NVML, `hwmon` sensors (`temp1_input`, `power1_cap`, clocks).
- **CUDA & Video:** `77/77` CUDA Parity Suite, UVM prefetch/replayable faults/DMA-BUF export, and bit-identical H.264 / HEVC / AV1 NVENC + NVDEC.
- **3D Graphics:** Offscreen Vulkan 1.4 3D (`VkGraphicsPipeline` / SPIR-V draw, hash `0x30de46beb4c76a0d`) and EGL/GBM OpenGL ES 3.2 (`0xc17554c0c8fdbc65`), both bit-identical to stock `580.196.07`.
- **Desktop Display:** Standalone `nvidia_rs_modeset` + `nvidia_rs_drm` driving physical `HDMI-A-2` at `3440×1440@50Hz` (`fb0`/KMS, zero `Xid 56`, hardware DISP vblanks) and **Weston 16** DRM Wayland compositor (`GL renderer: NVIDIA GeForce RTX 4060/PCIe/SSE2`, hardware cursor planes, explicit sync) ([#1027](https://github.com/nvdriver/nvdriver/pull/1027), [#1042](https://github.com/nvdriver/nvdriver/pull/1042#issuecomment-7533208463)).
- **Other Ada dies:** RTX 4090 (`AD102`, [#236](https://github.com/nvdriver/nvdriver/issues/236)) and RTX 4060 Laptop ([#540](https://github.com/nvdriver/nvdriver/issues/540)) are verified for Core/CUDA; Graphics and Display silicon validation on `AD102`–`AD106` cards remains pending, so the RTX 40 Series matrix row is marked **75%** across all four columns.
