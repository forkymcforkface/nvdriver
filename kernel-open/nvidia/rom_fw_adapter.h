/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_ROM_FW_ADAPTER_H
#define NV_RS_ROM_FW_ADAPTER_H
#ifndef NV_RS_ROM_FW_HOST_FIXTURE
#include <linux/types.h>
#endif
struct nv_rs_pci;
struct nv_rs_rom_fw;
struct nv_rs_rom_fw_spec {
    u64 bytes, alignment;
    u32 address_space, cpu_cache, physically_contiguous, reserved;
    u64 flags;
};
struct nv_rs_rom_fw_info {
    u64 bytes, allocated_bytes, dma_address;
    u32 cpu_cache, address_space, physically_contiguous, tag, copied, reserved;
};
/* Process context; single owner serializes close against every context call.
 * Caller retains GPU/module lifetime, actual allocation-policy
 * proof and operation/remove serialization. No raw PCI/CPU pointer escapes.
 * Cleanup remains callable after removal. Never discard a failed owner. */
int nv_rs_rom_fw_create(struct nv_rs_pci *, u32 bits, u64 min_alignment,
                       struct nv_rs_rom_fw **);
int nv_rs_rom_fw_close(struct nv_rs_rom_fw *);
int nv_rs_rom_fw_desc_create(struct nv_rs_rom_fw *, const struct nv_rs_rom_fw_spec *, u64 *);
int nv_rs_rom_fw_tag(struct nv_rs_rom_fw *, u64 token, u32 tag);
int nv_rs_rom_fw_allocate(struct nv_rs_rom_fw *, u64 token);
int nv_rs_rom_fw_map(struct nv_rs_rom_fw *, u64 token, u64 offset, u64 bytes,
                     u32 map_type, u32 flags, u64 *cookie);
int nv_rs_rom_fw_copy(struct nv_rs_rom_fw *, u64 token, u64 cookie, const u8 *, u64 bytes);
int nv_rs_rom_fw_unmap(struct nv_rs_rom_fw *, u64 token, u64 cookie);
int nv_rs_rom_fw_free(struct nv_rs_rom_fw *, u64 token);
int nv_rs_rom_fw_destroy(struct nv_rs_rom_fw *, u64 token);
int nv_rs_rom_fw_info(struct nv_rs_rom_fw *, u64 token, struct nv_rs_rom_fw_info *);
int nv_rs_p4_host_runlist_alloc(struct nv_rs_pci *, u64 bytes, u32 cache,
                                struct nv_rs_rom_fw **, u64 *dma);
int nv_rs_p4_host_runlist_free(struct nv_rs_rom_fw *);
#ifdef NV_RS_ROM_FW_VM_FIXTURE
/* Isolated guest observer only. Raw facts, not requested-policy assertions. */
#define NV_RS_ROM_FW_AUDIT_PAGES 128
struct nv_rs_rom_fw_audit {
    u64 bytes, allocated, hash;
    u32 pages, reserved;
    u64 pfn[NV_RS_ROM_FW_AUDIT_PAGES];
    u64 pte[NV_RS_ROM_FW_AUDIT_PAGES];
    u32 level[NV_RS_ROM_FW_AUDIT_PAGES];
};
int nv_rs_rom_fw_vm_audit(struct nv_rs_rom_fw *, u64, struct nv_rs_rom_fw_audit *);
void nv_rs_rom_fw_vm_fail_wb(unsigned int);
void nv_rs_rom_fw_vm_last_free(struct nv_rs_rom_fw_audit *);
#endif
#endif
