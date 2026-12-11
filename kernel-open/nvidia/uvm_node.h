/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_UVM_NODE_H
#define NV_RS_UVM_NODE_H
struct device;

/* A live raw RM slot can have generation zero. UVM reserves zero for absence. */
static inline u64 nv_rs_uvm_generation_tag(u32 generation)
{
    return (u64)generation + 1;
}
int nv_rs_uvm_node_init(void);
void nv_rs_uvm_node_exit(void);
void nv_rs_uvm_unmap_gpu_dev(struct device *dev);
u32 nv_rs_uvm_hold_gpu_dma(struct device *dev, u64 generation);
void nv_rs_uvm_finish_gpu_dma(struct device *dev, u64 generation, u32 dead_head);
void nv_rs_uvm_retire_pci_dma(struct device *dev);
void nv_rs_uvm_schedule_deferred_drain(void);
#endif
