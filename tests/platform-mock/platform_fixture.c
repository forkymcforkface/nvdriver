// SPDX-License-Identifier: MIT
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NV_RS_PLATFORM_HOST_FIXTURE 1
#include "platform_driver.c"

/* Host shims for testing rmapi_plat_io.h directly alongside platform_driver.c. */
typedef int64_t loff_t;
typedef unsigned int vm_fault_t;
#define PAGE_SHIFT 12
#define PAGE_SIZE (1ULL << PAGE_SHIFT)
#define MAX_LFS_FILESIZE ((loff_t)0x7fffffffffffffffLL)
#define VM_FAULT_NOPAGE 0x0100U
#define VM_FAULT_SIGBUS 0x0002U
#define NV_RS_RMAPI_MAX_GPUS 32
#define DEFINE_MUTEX(name) struct mutex name = { 0 }

struct list_head { struct list_head *next, *prev; };
#define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
static inline void list_add_tail(struct list_head *new_entry, struct list_head *head)
{
    struct list_head *prev = head->prev;
    prev->next = new_entry;
    new_entry->prev = prev;
    new_entry->next = head;
    head->prev = new_entry;
}
static inline void list_del_init(struct list_head *entry)
{
    entry->prev->next = entry->next;
    entry->next->prev = entry->prev;
    entry->next = entry;
    entry->prev = entry;
}
static inline int list_empty(const struct list_head *head) { return head->next == head; }
#define list_for_each_entry(pos, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = container_of(pos->member.next, __typeof__(*pos), member))
#define list_for_each_entry_safe(pos, n, head, member) \
    for (pos = container_of((head)->next, __typeof__(*pos), member), \
         n = container_of(pos->member.next, __typeof__(*pos), member); \
         &pos->member != (head); \
         pos = n, n = container_of(n->member.next, __typeof__(*pos), member))

struct address_space { int dummy; };
struct file { struct address_space *f_mapping; int refs; };
static inline struct file *nv_rs_plat_io_try_get_file(struct file *f)
{
    if (f->refs <= 0)
        return NULL;
    f->refs++;
    return f;
}
static inline void fput(struct file *f) { f->refs--; }

struct vm_area_struct;
struct vm_fault { struct vm_area_struct *vma; unsigned long address; unsigned long pgoff; };
struct vm_operations_struct {
    void (*open)(struct vm_area_struct *);
    void (*close)(struct vm_area_struct *);
    vm_fault_t (*fault)(struct vm_fault *);
};
struct vm_area_struct {
    unsigned long vm_start;
    unsigned long vm_end;
    unsigned long vm_pgoff;
    unsigned long vm_page_prot;
    void *vm_private_data;
    const struct vm_operations_struct *vm_ops;
};

static int nv_rs_mock_vma_allocs;
static void *nv_rs_mock_vma_alloc(size_t sz)
{
    nv_rs_mock_vma_allocs++;
    return calloc(1, sz);
}
static void nv_rs_mock_vma_free(void *p)
{
    if (p) {
        nv_rs_mock_vma_allocs--;
        free(p);
    }
}
#undef kzalloc
#undef kfree
#define kzalloc(sz, flags) ((void)(flags), nv_rs_mock_vma_alloc(sz))
#define kfree(p) nv_rs_mock_vma_free(p)

static int nv_rs_mock_pfn_inserts;
static unsigned long nv_rs_mock_last_pfn;
static vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr,
                                      unsigned long pfn, unsigned long prot)
{
    (void)vma;
    (void)addr;
    (void)prot;
    nv_rs_mock_pfn_inserts++;
    nv_rs_mock_last_pfn = pfn;
    return VM_FAULT_NOPAGE;
}

static struct {
    struct address_space *mapping;
    loff_t start;
    loff_t len;
} nv_rs_mock_zaps[8];
static int nv_rs_mock_zap_count;
static void unmap_mapping_range(struct address_space *mapping, loff_t holebegin,
                                loff_t holelen, int even_cows)
{
    (void)even_cows;
    assert(nv_rs_mock_zap_count < 8);
    nv_rs_mock_zaps[nv_rs_mock_zap_count].mapping = mapping;
    nv_rs_mock_zaps[nv_rs_mock_zap_count].start = holebegin;
    nv_rs_mock_zaps[nv_rs_mock_zap_count].len = holelen;
    nv_rs_mock_zap_count++;
}

static bool nv_rs_mock_plat_node_is_live;
static unsigned int nv_rs_mock_plat_node_gen = 1;
static bool nv_rs_rmapi_plat_node_live(int gpu, unsigned int generation)
{
    return gpu == 0 && nv_rs_mock_plat_node_is_live && generation == nv_rs_mock_plat_node_gen;
}

#include "rmapi_plat_io.h"

static void test_platform_io_vma_revocation(void)
{
    struct address_space mapping = { 0 };
    struct file f = { .f_mapping = &mapping, .refs = 1 };
    struct vm_area_struct vma1 = { .vm_start = 0x10000, .vm_end = 0x12000 };
    struct vm_area_struct vma2 = { .vm_start = 0x20000, .vm_end = 0x21000 };
    struct vm_area_struct vma1_copy;
    struct vm_fault vmf;

    nv_rs_mock_plat_node_is_live = true;
    nv_rs_mock_plat_node_gen = 7;

    /* Map platform IO and touch page 1 while live. */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma1, 0, 7, 0x17000000ULL, 0x2000) == 0);
    assert(vma1.vm_pgoff >= (1UL << 20));
    assert(vma1.vm_ops == &nv_rs_rmapi_plat_io_vm_operations);
    vmf = (struct vm_fault){ .vma = &vma1, .address = vma1.vm_start + PAGE_SIZE, .pgoff = vma1.vm_pgoff + 1 };
    assert(vma1.vm_ops->fault(&vmf) == VM_FAULT_NOPAGE);
    assert(nv_rs_mock_pfn_inserts == 1);
    assert(nv_rs_mock_last_pfn == ((0x17000000ULL + PAGE_SIZE) >> PAGE_SHIFT));

    /* Fork/copy VMA then close original: copied VMA stays active while live. */
    vma1_copy = vma1;
    vma1_copy.vm_ops->open(&vma1_copy);
    vma1.vm_ops->close(&vma1);
    vmf = (struct vm_fault){ .vma = &vma1_copy, .address = vma1_copy.vm_start, .pgoff = vma1_copy.vm_pgoff };
    assert(vma1_copy.vm_ops->fault(&vmf) == VM_FAULT_NOPAGE);
    assert(nv_rs_mock_pfn_inserts == 2);
    assert(nv_rs_mock_last_pfn == (0x17000000ULL >> PAGE_SHIFT));

    /* Second mapping admitted just before removal (never faulted yet, racing remove). */
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma2, 0, 7, 0x17004000ULL, 0x1000) == 0);

    /* Remove device and revoke platform IO VMAs before quiesce. */
    nv_rs_mock_plat_node_is_live = false;
    nv_rs_rmapi_revoke_gpu_plat_io(0, 7);
    assert(f.refs == 1);
    assert(nv_rs_mock_zap_count == 2);
    assert(nv_rs_mock_zaps[0].mapping == &mapping &&
           nv_rs_mock_zaps[0].start == (loff_t)vma1_copy.vm_pgoff * (loff_t)PAGE_SIZE &&
           nv_rs_mock_zaps[0].len == 0x2000);
    assert(nv_rs_mock_zaps[1].mapping == &mapping &&
           nv_rs_mock_zaps[1].start == (loff_t)vma2.vm_pgoff * (loff_t)PAGE_SIZE &&
           nv_rs_mock_zaps[1].len == 0x1000);

    /* Existing copied mapping and unfaulted racing mapping both lose access on fault. */
    vmf = (struct vm_fault){ .vma = &vma1_copy, .address = vma1_copy.vm_start, .pgoff = vma1_copy.vm_pgoff };
    assert(vma1_copy.vm_ops->fault(&vmf) == VM_FAULT_SIGBUS);
    vmf = (struct vm_fault){ .vma = &vma2, .address = vma2.vm_start, .pgoff = vma2.vm_pgoff };
    assert(vma2.vm_ops->fault(&vmf) == VM_FAULT_SIGBUS);
    assert(nv_rs_mock_pfn_inserts == 2);

    /* New mmap fails after removal or with stale generation without leaking tracking state. */
    struct vm_area_struct vma_bad = { .vm_start = 0x30000, .vm_end = 0x31000 };
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma_bad, 0, 7, 0x17000000ULL, 0x1000) == -ENODEV);
    nv_rs_mock_plat_node_is_live = true;
    nv_rs_mock_plat_node_gen = 8;
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f, &vma_bad, 0, 7, 0x17000000ULL, 0x1000) == -ENODEV);

    /* Close remaining VMAs and confirm complete list & allocation cleanup. */
    vma1_copy.vm_ops->close(&vma1_copy);
    vma2.vm_ops->close(&vma2);
    assert(list_empty(&nv_rs_rmapi_plat_io_vmas));
    assert(nv_rs_mock_vma_allocs == 0);

    /* Simulate a pre-rework mmap failure freeing the VMA without vm_ops->close:
     * revoke skips the dying file (refs == 0) safely, and ->release cleans up. */
    struct file f_orphan = { .f_mapping = &mapping, .refs = 1 };
    struct vm_area_struct vma_orphan = { .vm_start = 0x40000, .vm_end = 0x41000 };
    assert(nv_rs_rmapi_plat_io_mmap_setup(&f_orphan, &vma_orphan, 0, 8, 0x17008000ULL, 0x1000) == 0);
    assert(nv_rs_mock_vma_allocs == 1);
    f_orphan.refs = 0;
    int zaps_before = nv_rs_mock_zap_count;
    nv_rs_rmapi_revoke_gpu_plat_io(0, 8);
    assert(f_orphan.refs == 0);
    assert(nv_rs_mock_zap_count == zaps_before);
    nv_rs_rmapi_plat_io_release_file(&f_orphan);
    assert(list_empty(&nv_rs_rmapi_plat_io_vmas));
    assert(nv_rs_mock_vma_allocs == 0);
}

int main(void) {
    static u32 bar0[0x1000 / 4];
    struct platform_device pdev;
    struct clk c_gpu = {0}, c_pwr = {0}, c_fuse = {0};
    struct reset_control rst = {0};
    struct nv_rs_platform_gpu *g;
    u32 val = 0;
    u64 phys = 0, len = 0;

    memset(&pdev, 0, sizeof(pdev));
    pdev.name = "17000000.gpu";
    pdev.res[0].start = 0x17000000ULL;
    pdev.res[0].end = 0x17000fffULL;
    pdev.res[0].flags = IORESOURCE_MEM;
    pdev.num_resources = 1;
    pdev.irqs[0] = 70;
    pdev.irqs[1] = 71;
    pdev.num_irqs = 2;
    pdev.clk_gpu = &c_gpu;
    pdev.clk_pwr = &c_pwr;
    pdev.clk_fuse = &c_fuse;
    pdev.rst_gpu = &rst;
    pdev.mmio_bar0 = bar0;

    bar0[0] = 0x15b000a2U;
    bar0[0xa00 / 4] = 0x15b000a2U;

    /* Default opt-in off: must neither register nor bind. */
    assert(nv_rs_platform_driver_register() == 0);
    assert(nv_rs_mock_plat_registered == 0);
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);

    /* Enable tegra_gv11b=1 and probe GV11B. */
    tegra_gv11b = true;
    assert(nv_rs_platform_driver_register() == 0);
    assert(nv_rs_mock_plat_registered == 1);
    assert(nv_rs_platform_probe(&pdev) == 0);
    g = (struct nv_rs_platform_gpu *)platform_get_drvdata(&pdev);
    assert(g != NULL);
    assert(nv_rs_platform_boot0(g) == 0x15b000a2U);
    assert(nv_rs_platform_boot42(g) == 0x15b000a2U);
    assert(nv_rs_platform_is_gv11b(nv_rs_platform_boot42(g)));
    assert(nv_rs_platform_dma_bits(g) == 40U);
    assert(nv_rs_platform_irq_stall(g) == 70);
    assert(nv_rs_platform_irq_nonstall(g) == 71);
    assert(c_gpu.enabled == 1 && c_pwr.enabled == 1 && c_fuse.enabled == 1);
    assert(rst.deasserted == 1);
    assert(pdev.dev.pm_enabled && pdev.dev.pm_usage == 1);
    assert(nv_rs_platform_bar0_info(g, &phys, &len) == 0);
    assert(phys == 0x17000000ULL && len == 0x1000ULL);
#ifndef ENOSPC
#define ENOSPC 28
#endif
    assert(nv_rs_mock_rmapi_registered == 1);
    assert(nv_rs_mock_rmapi_early_read_rc == 0 && nv_rs_mock_rmapi_early_boot42 == 0x15b000a2U);
    assert(nv_rs_mock_rmapi_desc.domain == NV_RS_PLAT_DOMAIN);
    assert(nv_rs_mock_rmapi_desc.device == NV_RS_GV11B_PCI_DEVICE);
    assert(nv_rs_mock_rmapi_desc.boot0 == 0x15b000a2U);
    assert(nv_rs_mock_rmapi_desc.dma_bits == 40U);
    assert(nv_rs_mock_rmapi_desc.bar0 == 0x17000000ULL);
    assert(nv_rs_mock_rmapi_read32 != NULL);
    assert(nv_rs_mock_rmapi_read32(nv_rs_mock_rmapi_cookie, 0xa00, &val) == 0 && val == 0x15b000a2U);
    assert(nv_rs_platform_write32(g, 0x100, 0x1234abcdU) == 0);
    assert(nv_rs_platform_read32(g, 0x100, &val) == 0 && val == 0x1234abcdU);
    assert(nv_rs_platform_read32(g, 0x101, &val) == -EINVAL);
    assert(nv_rs_platform_read32(g, 0x1000, &val) == -ERANGE);

    nv_rs_platform_remove(&pdev);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(nv_rs_mock_rmapi_read32 == NULL);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && c_pwr.enabled == 0 && c_fuse.enabled == 0);
    assert(rst.deasserted == 0);
    assert(!pdev.dev.pm_enabled && pdev.dev.pm_usage == 0);

    /* RMAPI add failure must roll back the reader kref cleanly without leaking g. */
    nv_rs_mock_rmapi_add_fail = -ENOSPC;
    assert(nv_rs_platform_probe(&pdev) == 0);
    assert(nv_rs_mock_rmapi_registered == 0);
    nv_rs_platform_remove(&pdev);
    nv_rs_mock_rmapi_add_fail = 0;
    assert(!nv_rs_mock_gpu_in_use);

    /* All-ones BOOT_0 read must fail probe cleanly even if BOOT_42 looks valid. */
    bar0[0] = U32_MAX;
    bar0[0xa00 / 4] = 0x15b000a2U;
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);

    /* Non-GV11B chip tuple must fail probe cleanly with full rollback. */
    bar0[0] = 0x15b000a2U;
    bar0[0xa00 / 4] = 0x140000a1U;
    assert(nv_rs_platform_probe(&pdev) == -ENODEV);
    assert(nv_rs_mock_rmapi_registered == 0);
    assert(!nv_rs_mock_gpu_in_use);
    assert(c_gpu.enabled == 0 && rst.deasserted == 0 && !pdev.dev.pm_enabled);

    /* Tegra genpd (pm_domain != NULL) owns GPU reset via MRQ_PG; direct reset_control is skipped. */
    {
        int dummy_genpd = 1;
        bar0[0] = 0x15b000a2U;
        bar0[0xa00 / 4] = 0x15b000a2U;
        pdev.dev.pm_domain = &dummy_genpd;
        rst.deasserted = 0;
        assert(nv_rs_platform_probe(&pdev) == 0);
        assert(rst.deasserted == 0);
        nv_rs_platform_remove(&pdev);
        pdev.dev.pm_domain = NULL;
        assert(!nv_rs_mock_gpu_in_use);
    }

    nv_rs_platform_driver_unregister();
    assert(nv_rs_mock_plat_registered == 0);
    test_platform_io_vma_revocation();
    printf("platform_driver.c host fixture: PASS\n");
    return 0;
}
