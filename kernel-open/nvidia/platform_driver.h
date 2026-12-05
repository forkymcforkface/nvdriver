/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_PLATFORM_DRIVER_H
#define NV_RS_PLATFORM_DRIVER_H
#ifndef NV_RS_PLATFORM_HOST_FIXTURE
#include <linux/types.h>
#else
#include <stdbool.h>
#include <stdint.h>
#endif

#define NV_RS_GV11B_BOOT42_CHIP_MASK 0x3ffU
#define NV_RS_GV11B_BOOT42_CHIP_ID   0x15bU
/* Synthetic BDF 0xffff:00:00.0 for a single integrated GV11B SoC platform GPU;
 * SoCs using this path are not expected to host a real PCI domain 0xffff. */
#define NV_RS_PLAT_DOMAIN            0xffffU
#define NV_RS_PLAT_BUS               0U
#define NV_RS_PLAT_SLOT              0U
#define NV_RS_PLAT_FUNC              0U
#define NV_RS_GV11B_PCI_VENDOR       0x10deU
#define NV_RS_GV11B_PCI_DEVICE       0x015bU

struct nv_rs_platform_gpu;

int nv_rs_platform_driver_register(void);
void nv_rs_platform_driver_unregister(void);

static inline bool nv_rs_platform_is_gv11b(u32 boot42)
{
    return ((boot42 >> 20) & NV_RS_GV11B_BOOT42_CHIP_MASK) == NV_RS_GV11B_BOOT42_CHIP_ID;
}

bool nv_rs_platform_is_removed(struct nv_rs_platform_gpu *g);
int nv_rs_platform_read32(struct nv_rs_platform_gpu *g, u64 offset, u32 *value);
int nv_rs_platform_write32(struct nv_rs_platform_gpu *g, u64 offset, u32 value);
int nv_rs_platform_bar0_info(struct nv_rs_platform_gpu *g, u64 *physical, u64 *bytes);
u32 nv_rs_platform_boot0(const struct nv_rs_platform_gpu *g);
u32 nv_rs_platform_boot42(const struct nv_rs_platform_gpu *g);
int nv_rs_platform_irq_stall(const struct nv_rs_platform_gpu *g);
int nv_rs_platform_irq_nonstall(const struct nv_rs_platform_gpu *g);
unsigned int nv_rs_platform_dma_bits(const struct nv_rs_platform_gpu *g);
#endif
