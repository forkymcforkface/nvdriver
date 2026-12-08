# Stock 580.178.04 Closed-World Parity Ledger & Operation Inventory (#381)

Generated using stock 580.178.04 modules, userspace libraries, and OpenRM headers. The GSP wire inventory uses the OpenRM 620.70.06 enum table.

To regenerate, set `OPEN_GPU_ROOT` to the OpenRM `580.178.04` checkout and `NV_RS_OPEN_GPU_620_ROOT` to `620.70.06`. Point `NV_RS_STOCK_KMODS_DIR`, `NV_RS_LIBCUDA`, and `NV_RS_LIBNVML` to the stock 580.178.04 artifacts and run `python3 tools/build_parity_ledger.py --strict`.

The GSP rows record codec coverage for the 620.70.06 enum table. Handler behavior, identifiers specific to other releases, and execution on hardware require separate evidence.

| Domain | PORTED | PARTIAL | MISSING | INTENTIONALLY_EXCLUDED |
|---|---:|---:|---:|---:|
| `rmapi_escapes` | 38 | 0 | 0 | 0 |
| `rm_control_table_580` | 2107 | 0 | 0 | 0 |
| `rm_controls_userspace` | 309 | 0 | 0 | 0 |
| `rm_classes` | 162 | 0 | 0 | 0 |
| `gsp_rm_rpcs` | 280 | 0 | 0 | 2 |
| `uvm_ioctls` | 50 | 0 | 0 | 0 |
| `uvm_ioctls_620` | 5 | 0 | 0 | 0 |
| `drm_ioctls` | 24 | 0 | 0 | 0 |
| `nvkms_ioctls` | 66 | 0 | 0 | 0 |
| `firmware_commands` | 15 | 0 | 0 | 0 |
| `subsystem_operations` | 11 | 0 | 0 | 0 |
| `procfs_and_caps` | 9 | 0 | 0 | 0 |
| `mmio_bus_loss_guards` | 30 | 0 | 0 | 0 |
| **TOTAL** | **3106** | **0** | **0** | **2** |

## Subsystem Ownership Map (#381 Phase 4)

Integrator & merge authority: **@ehartford**

| Subsystem | Primary Owner | Scope |
|---|---|---|
| `rmapi_escapes` | `@morebrackets` | tools, oracles, RM escape ABI |
| `rm_control_table_580` | `@morebrackets` | 2,107/2,107 580.178.04 RM control table & oracles |
| `rm_controls_userspace` | `@gdevenyi` | libcuda / libnvidia-ml control parity |
| `rm_classes` | `@gdevenyi` | 0x800292 per-chip class DB & constructors |
| `gsp_rm_rpcs` | `@brauliobo` | GA10x/GB20x GSP-RM RPCs & R620 framing |
| `uvm_ioctls` | `@PiercingXX` | UVM 580 ioctl & VA-space parity |
| `uvm_ioctls_620` | `@ChrisMythos` | UVM 620.x ABI & AD102/Blackwell support |
| `drm_ioctls` | `@ChrisMythos` | nvidia-drm UAPI & DMA-BUF / syncobj |
| `nvkms_ioctls` | `@ChrisMythos` | nvidia-modeset NVKMS ioctl state machine |
| `firmware_commands` | `@brauliobo` | PMU / FECS / SEC2 / ACR / FWSEC / FSP protocols |
| `subsystem_operations` | `@gdevenyi` | Display / Power / Thermal / Clock / MIG / ECC / NVLink |
| `procfs_and_caps` | `@LIghtJUNction` | Install, packaging, procfs, and capability nodes |
| `mmio_bus_loss_guards` | `@morebrackets` | MMIO bus-loss & kernel module hygiene gates |

## Remaining `MISSING` / `PARTIAL` Entries

None — 0 `MISSING` and 0 `PARTIAL` entries remain across all enumerated categories.
