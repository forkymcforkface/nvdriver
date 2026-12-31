#include "ffi_internal.h"

static _Thread_local bool test_page_dma_batch;
void nv_rs_test_page_dma_batch(bool on) { test_page_dma_batch = on; }
u32 nv_rs_rmapi_os_page_dma_batch(u32, u64 token, u64 start, u64 count, u64 *out)
{
    if (!test_page_dma_batch) {
        fputs("unexpected kernel call: nv_rs_rmapi_os_page_dma_batch\n", stderr);
        abort();
    }
    for (u64 i = 0; i < count; i++)
        out[i] = token + (start + i) * 0x1000;
    return 0;
}
/* The same contiguous addresses as the batch above, in one answer. */
u32 nv_rs_rmapi_os_dma_single_seg(u32 gpu, u64 token, u64 start, u64 count, u64 *base)
{
    (void)count;
    return nv_rs_rmapi_os_page_dma_batch(gpu, token, start, 1, base);
}
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_page_dma_peek_batch, u32, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_page_structs, u64, void **, u32 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_match_offset, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_check_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_mem_pin_atomic, u32, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_mem_unpin_atomic, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_release_cap, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_release_retained, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_retain_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unlock_user_pages, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_unmap_pascal_userd, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_user_map, u64, u64, u32, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_retire_pci_dma, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_runtime_request_hshub_update, void *, u32, u32, u32, u32)
bool nv_rs_runtime_gr_reset_in_flight(void *pci) { (void)pci; return test_gr_reset_in_flight; }
/* managed mmap: identity DMA; chunk allocation with an injectable failure after half of one chunk */
static _Thread_local u64 test_uvm_dma_translations;
static _Thread_local bool test_fail_next_cpu_dma;
u64 nv_rs_test_uvm_dma_translations(void) { return test_uvm_dma_translations; }
void nv_rs_test_fail_next_cpu_dma(void) { test_fail_next_cpu_dma = true; }
/* A host pointer has more bits than an older GPU can address. */
/* This thread's DMA address of a page: its host pointer, cut to `mask`, with the bits of `set` on. */
static _Thread_local u64 test_uvm_cpu_dma_mask = ~0ULL;
static _Thread_local u64 test_uvm_cpu_dma_set;
void nv_rs_test_uvm_cpu_dma_bits(u64 mask, u64 set)
{
    test_uvm_cpu_dma_mask = mask;
    test_uvm_cpu_dma_set = set;
}
u64 nv_rs_uvm_cpu_to_dma(u32 gpu_id, void *cpu)
{
    (void)gpu_id;
    test_uvm_dma_translations++;
    if (test_fail_next_cpu_dma) {
        test_fail_next_cpu_dma = false;
        return 0;
    }
    return ((uintptr_t)cpu & test_uvm_cpu_dma_mask) | test_uvm_cpu_dma_set;
}
static _Thread_local u32 test_uvm_cached_dma_prefix_cap;
void nv_rs_test_uvm_cached_dma_prefix_cap(u32 cap) { test_uvm_cached_dma_prefix_cap = cap; }
int nv_rs_uvm_cached_dma_prefix(u32 gpu_id, void *const *cpu_pages, u64 first_dma, u32 count)
{
    if (!cpu_pages || !count || count > 32 || !first_dma)
        return -1;
    u32 limit = (test_uvm_cached_dma_prefix_cap && test_uvm_cached_dma_prefix_cap < count)
                    ? test_uvm_cached_dma_prefix_cap
                    : count;
    for (u32 i = 0; i < limit; i++) {
        if (!cpu_pages[i])
            return -1;
        u64 off = (u64)i * 4096ULL;
        if (first_dma > (~(u64)0) - off)
            return -1;
        if (nv_rs_uvm_cpu_to_dma(gpu_id, cpu_pages[i]) != first_dma + off)
            return -1;
    }
    return (int)limit;
}
static u32 test_uvm_inserted_pages;
static int test_uvm_insert_page_rc;
static u64 test_uvm_eager_budget = 16ULL * 1024 * 1024;
u32 test_uvm_insert_calls;
u32 test_uvm_insert_fail_call; /* 1-based, 0 never */

void nv_rs_test_uvm_mmap_reset(int insert_rc, u64 budget_bytes)
{
    test_uvm_inserted_pages = 0;
    test_uvm_insert_page_rc = insert_rc;
    test_uvm_eager_budget = budget_bytes;
    test_uvm_freed_count = 0;
}

u32 nv_rs_test_uvm_inserted_pages(void)
{
    return test_uvm_inserted_pages;
}

int nv_rs_uvm_alloc_insert_pages(void *vma, u64 addr, void **cpu_out, u32 count)
{
    bool fail = ++test_uvm_insert_calls == test_uvm_insert_fail_call;
    u32 i, n = fail ? count / 2 : count;

    if (!vma || (addr & 0xfffULL) || !count || count > 64)
        abort();
    for (i = 0; i < n; i++) {
        if (cpu_out[i] || !(cpu_out[i] = aligned_alloc(4096, 4096)))
            abort();
        memset(cpu_out[i], 0, 4096);
    }
    if (fail)
        return -ENOMEM;
    test_uvm_inserted_pages += count;
    return 0;
}

int nv_rs_uvm_insert_page(void *vma, u64 va, void *cpu)
{
    if (!vma || !cpu || (va & 0xfffULL))
        return -22;
    test_uvm_inserted_pages++;
    return test_uvm_insert_page_rc;
}

void nv_rs_uvm_cond_resched(void) {}

u64 nv_rs_uvm_eager_budget_bytes(void)
{
    return test_uvm_eager_budget;
}

static u32 test_os_pages_uc_calls;
static u32 test_os_pages_wc_calls;
static u32 test_os_pages_wb_calls;
static bool test_os_pages_uc_ok = true;
static bool test_os_pages_wc_ok = true;
static bool test_os_pages_wb_ok = true;

void nv_rs_test_os_pages_reset(bool uc_ok, bool wc_ok, bool wb_ok)
{
    test_os_pages_uc_calls = 0;
    test_os_pages_wc_calls = 0;
    test_os_pages_wb_calls = 0;
    test_os_pages_uc_ok = uc_ok;
    test_os_pages_wc_ok = wc_ok;
    test_os_pages_wb_ok = wb_ok;
}

void nv_rs_test_os_pages_counts(u32 *uc, u32 *wc, u32 *wb)
{
    if (uc)
        *uc = test_os_pages_uc_calls;
    if (wc)
        *wc = test_os_pages_wc_calls;
    if (wb)
        *wb = test_os_pages_wb_calls;
}

bool nv_rs_rmapi_os_pages_uc(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_uc_calls++;
    return test_os_pages_uc_ok;
}

bool nv_rs_rmapi_os_pages_wc(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_wc_calls++;
    return test_os_pages_wc_ok;
}

bool nv_rs_rmapi_os_pages_wb(void *pages, u64 count)
{
    (void)pages;
    (void)count;
    test_os_pages_wb_calls++;
    return test_os_pages_wb_ok;
}
bool nv_rs_acpi_nvpcf_present(void) { return false; }

int nv_rs_acpi_eval_nvpcf_dsm(u32 subfunc,
                              const uint8_t *in_buf,
                              uint16_t in_len,
                              uint8_t *out_buf,
                              uint16_t *inout_len)
{
    (void)subfunc;
    (void)in_buf;
    (void)in_len;
    (void)out_buf;
    (void)inout_len;
    return -95;
}
u32 nv_rs_pci_relaxed_ordering_mode(void)
{
    return 0;
}

bool nv_rs_pci_relaxed_ordering_active(void *pci)
{
    (void)pci;
    return false;
}

void nv_rs_hmm_lock(void) {}
void nv_rs_hmm_unlock(void) {}

/* Services of the Maxwell/Pascal start. */
static bool fixture_ri_inforom;
void fixture_ri_inforom_set(bool value) { fixture_ri_inforom = value; }
bool nv_rs_ri_inforom(void) { return fixture_ri_inforom; }
bool nv_rs_pascal_cold_post_unverified(void) { return false; }
static bool fixture_gp100_cold_post;
void fixture_gp100_cold_post_set(bool value) { fixture_gp100_cold_post = value; }
bool nv_rs_gp100_cold_post(void) { return fixture_gp100_cold_post; }
u32 nv_rs_gp100_cold_fb(void) { return 0; }
static u32 fixture_gp100_events_mask;
void fixture_gp100_events_set(u32 mask) { fixture_gp100_events_mask = mask; }
u32 nv_rs_gp100_events(void) { return fixture_gp100_events_mask; }
static bool fixture_gp100_signed_gr;
void fixture_gp100_signed_gr_set(bool on) { fixture_gp100_signed_gr = on; }
bool nv_rs_gp100_signed_gr(void) { return fixture_gp100_signed_gr; }
static u32 fixture_gv100_cg;
void fixture_gv100_cg_set(u32 value) { fixture_gv100_cg = value; }
u32 nv_rs_gv100_cg(void) { return fixture_gv100_cg; }
bool nv_rs_uvm_pma_window_enabled(void) { return false; }
int nv_rs_open_trace_enabled(void) { return 0; }
u32 nv_rs_vram_limit_mb(void) { return 0; }
size_t nv_rs_vram_limit_mb_map_copy(uint8_t *, size_t) { return 0; }
u32 nv_rs_p100_hbm_ndiv(void) { return 0; }
size_t nv_rs_p100_hbm_ndiv_map_copy(uint8_t *, size_t) { return 0; }
u32 nv_rs_gddr5x_timing_profile(void) { return 0; }
u32 nv_rs_gm107_elcg(void) { return 0; }
u32 nv_rs_gm107_cg(void) { return 0; }
u32 nv_rs_gm107_gddr5_profile(void) { return 0; }
size_t nv_rs_gddr5x_timing_map_copy(uint8_t *, size_t) { return 0; }
void nv_rs_gddr5x_timing_log(u32, u32, u32, u32, u32) {}
void nv_rs_hbm_clock_arch_log(u32, u32, u32, u32, u32, u32) {}
bool nv_rs_unlock_ada_tpc(void) { return false; }
u32 nv_rs_ada_tpc_drop_ms(void) { return 335; }
void nv_rs_ada_tpc_unlock_log(u32, uint8_t, u32, u32, u32, u32) {}
static char fixture_legacy_fw_log[512];
/* The log lines since the last call, one after the other, cut at the end. */
const char *fixture_legacy_fw_log_take(void)
{
    static char taken[sizeof(fixture_legacy_fw_log)];

    memcpy(taken, fixture_legacy_fw_log, sizeof(taken));
    fixture_legacy_fw_log[0] = 0;
    return taken;
}
void nv_rs_legacy_fw_log(void *, const uint8_t *what, int err)
{
    size_t used = strlen(fixture_legacy_fw_log);

    snprintf(fixture_legacy_fw_log + used, sizeof(fixture_legacy_fw_log) - used, "%s: %d\n",
             (const char *)what, err);
}
void nv_rs_legacy_no_compute_log(void *, u32, int, u32) {}
/* Only a start that activates its engines gets to these, and no kernel-unit test does. */
void *nv_rs_pci_pdev(void *) { if (!test_link_caps_armed) abort(); return 0; }
int nv_rs_pci_bar0_info(void *, u64 *, u64 *, u64 *) { if (!test_link_caps_armed) abort(); return -1; }
u32 nv_rs_rmapi_gpu_dma_bits(u32) { if (!test_link_caps_armed) abort(); return 47; }
void nv_rs_rmapi_runtime_userd_ready(u32, bool) { abort(); }
int nv_rs_runtime_park_wait(void *) { abort(); }
void nv_rs_runtime_gr_reset_complete(void *, int) { abort(); }
void nv_rs_runtime_hshub_complete(void *, int) { abort(); }
u32 nv_rs_os_context(void) { return 0; }
void nv_rs_os_busy_ms(u32 ms) { (void)ms; }
/* Defaults match production `registry_adapter.c`: `NVreg_EnableMSI=1`, no registry strings. */
static u32 fixture_registry_msi_enable = 1;
static const char *fixture_registry_msi_global;
static const char *fixture_registry_msi_per_device;
void fixture_registry_msi_options(u32 enable, const char *global, const char *per_device)
{
    fixture_registry_msi_enable = enable;
    fixture_registry_msi_global = global;
    fixture_registry_msi_per_device = per_device;
}
u32 nv_rs_registry_msi_options(const char **global, const char **per_device)
{
    if (global)
        *global = fixture_registry_msi_global;
    if (per_device)
        *per_device = fixture_registry_msi_per_device;
    return fixture_registry_msi_enable;
}
/* Cold-PCI registration fixture: aborts by default unless a test enables
 * `fixture_cold_irq_set(true, err)` to exercise `ColdRegistration` ->
 * `PublishedColdIrq` -> `LiveEngine` arm/refresh/teardown end to end. */
static bool fixture_cold_irq_enabled;
static int fixture_cold_irq_error;
void fixture_cold_irq_set(bool enabled, int register_error)
{
    fixture_cold_irq_enabled = enabled;
    fixture_cold_irq_error = register_error;
}
int nv_rs_irq_cold_capabilities(void *pci, bool query_msix, u32 *msix_vectors,
    bool *msi_capable, bool *legacy_irq_present)
{
    (void)pci;
    (void)query_msix;
    if (!fixture_cold_irq_enabled)
        abort();
    if (!msix_vectors || !msi_capable || !legacy_irq_present)
        return -EINVAL;
    *msix_vectors = 0;
    *msi_capable = true;
    *legacy_irq_present = true;
    return 0;
}
int nv_rs_irq_register_cold_pci(void *pci, u32 msi_config, u32 admitted_msix_vectors,
    bool msi_capable, bool legacy_irq_present, void **out)
{
    (void)msi_config;
    (void)admitted_msix_vectors;
    (void)msi_capable;
    (void)legacy_irq_present;
    if (!fixture_cold_irq_enabled)
        abort();
    if (!out)
        return -EINVAL;
    if (fixture_cold_irq_error) {
        *out = NULL;
        return fixture_cold_irq_error;
    }
    *out = nv_rs_test_irq_alloc();
    if (*out)
        as_test_irq(*out)->pci = pci;
    return 0;
}
void nv_rs_irq_msix_boot_timeout(void *pci, uint8_t progress)
{
    (void)pci;
    (void)progress;
}
