#include "ffi_internal.h"

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <string.h>
#include "linux/types.h"
#include <string.h>

/* Minimal no-op adapters for the first-open stage fixture. */
u32 nv_rs_pci_upstream_max_gen(void *pci) { (void)pci; return 3; }
int nv_rs_pci_upstream_get_target_gen(void *pci)
{
    return pci ? 0 : -EINVAL;
}
int nv_rs_pci_upstream_set_target_gen(void *pci, u32 gen)
{
    if (!pci || gen < 1 || gen > 5)
        return -EINVAL;
    return 0;
}
static uint8_t fixture_pci_bus, fixture_pci_dev, fixture_pci_func;
static bool fixture_pci_bdf_fail;
static u32 fixture_force_pcie_gen;
static uint8_t fixture_force_pcie_gen_map[256];
static size_t fixture_force_pcie_gen_map_len;
void fixture_pci_bdf_set(uint8_t bus, uint8_t dev, uint8_t func)
{ fixture_pci_bus = bus; fixture_pci_dev = dev; fixture_pci_func = func; }
void fixture_pci_bdf_fail_set(bool fail) { fixture_pci_bdf_fail = fail; }
void fixture_force_pcie_gen_set(u32 gen) { fixture_force_pcie_gen = gen; }
void fixture_force_pcie_gen_map_set(const uint8_t *ptr, size_t len)
{
    if (!ptr || len == 0) {
        fixture_force_pcie_gen_map_len = 0;
        return;
    }
    if (len > sizeof(fixture_force_pcie_gen_map))
        len = sizeof(fixture_force_pcie_gen_map);
    memcpy(fixture_force_pcie_gen_map, ptr, len);
    fixture_force_pcie_gen_map_len = len;
}
int nv_rs_pci_upstream_restore_target_gen(void *pci, u32 gen, u64 expected_bdf_key,
                                          u32 expected_vid_did, u64 expected_dsn)
{
    (void)pci; (void)gen;
    if (!expected_bdf_key || !expected_vid_did || expected_vid_did == ~0U ||
        expected_dsn == ~0ULL)
        return -22;
    return 0;
}
bool nv_rs_pci_bdf(void *pci, uint16_t *domain, uint8_t *bus, uint8_t *dev, uint8_t *func)
{
    (void)pci;
    if (fixture_pci_bdf_fail)
        return false;
    *domain = 0; *bus = fixture_pci_bus; *dev = fixture_pci_dev; *func = fixture_pci_func; return true;
}
u32 nv_rs_force_pcie_gen(void) { return fixture_force_pcie_gen; }
size_t nv_rs_force_pcie_gen_map_copy(uint8_t *out, size_t cap)
{
    size_t n = fixture_force_pcie_gen_map_len;
    if (!out || cap == 0 || n == 0)
        return 0;
    if (n > cap)
        n = cap;
    memcpy(out, fixture_force_pcie_gen_map, n);
    return n;
}
bool nv_rs_bringup_bar1(void) { return false; }
bool nv_rs_runtime_engines(void) { return false; }
bool nv_rs_nvlink_enabled(void) { return false; }
bool nv_rs_disable_ecc(void) { return false; }
void nv_rs_hardware_inventory_log(void *pci, u32 off, u32 value)
{ (void)pci; (void)off; (void)value; }
void nv_rs_hardware_inventory_firmware(void *pci, int error, u32 records, u32 bytes)
{ (void)pci; (void)error; (void)records; (void)bytes; }
void nv_rs_clock_system_time(u32 *seconds, u32 *microseconds)
{ *seconds = 7; *microseconds = 8; }
int nv_rs_software_manager_lock(void) { return 0; }
void nv_rs_software_manager_unlock(void) {}
static const uint8_t *fixture_firmware_data;
static size_t fixture_firmware_size;
void fixture_firmware_set(const uint8_t *data, size_t size)
{ fixture_firmware_data = data; fixture_firmware_size = size; }
/* Files by name come before the one blob that stands for every name. */
#define NV_RS_TEST_FILES 3u
static struct { const char *name; const uint8_t *data; size_t size; } fixture_firmware_files[NV_RS_TEST_FILES];
static u32 fixture_firmware_open;
void fixture_firmware_file_set(u32 slot, const char *name, const uint8_t *data, size_t size)
{
    if (slot >= NV_RS_TEST_FILES)
        abort();
    fixture_firmware_files[slot].name = name;
    fixture_firmware_files[slot].data = data;
    fixture_firmware_files[slot].size = size;
}
/* Requests that were not released yet. */
u32 fixture_firmware_held(void) { return fixture_firmware_open; }
int nv_rs_firmware_request(void *pci, const uint8_t *name, const uint8_t **data, size_t *size, void **handle)
{
    const uint8_t *found = fixture_firmware_data;
    size_t bytes = fixture_firmware_size;

    (void)pci;
    for (u32 i = 0; i < NV_RS_TEST_FILES; ++i) {
        if (fixture_firmware_files[i].name && !strcmp(fixture_firmware_files[i].name, (const char *)name)) {
            found = fixture_firmware_files[i].data;
            bytes = fixture_firmware_files[i].size;
        }
    }
    if (!found)
        return -2;
    ++fixture_firmware_open;
    *data = found;
    *size = bytes;
    *handle = (void *)found;
    return 0;
}
void nv_rs_firmware_release(void *handle) { (void)handle; --fixture_firmware_open; }
int nv_rs_registry_close(void *context) { (void)context; return 0; }
bool nv_rs_hardware_inventory(void) { return false; }
void fixture_gpu_owner_destroy(void *owner) { (void)owner; }
void fixture_gpu_owner_retry(void *owner) { (void)owner; }
int fixture_gpu_owner_lock(void *owner) { (void)owner; return 0; }
void fixture_gpu_owner_unlock(void *owner) { (void)owner; }

struct nv_rs_extent;

static pthread_mutex_t registry_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t disp_irq_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t fifo_irq_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t live_fan_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t vbios_pool_lock = PTHREAD_MUTEX_INITIALIZER;

unsigned long nv_rs_pci_disp_irq_lock(void *pci)
{
    (void)pci;
    if (pthread_mutex_lock(&disp_irq_lock))
        abort();
    return 0;
}

void nv_rs_pci_disp_irq_unlock(void *pci, unsigned long flags)
{
    (void)pci;
    if (flags || pthread_mutex_unlock(&disp_irq_lock))
        abort();
}

unsigned long nv_rs_pci_fifo_irq_lock(void *pci)
{
    (void)pci;
    if (pthread_mutex_lock(&fifo_irq_lock))
        abort();
    return 0;
}

void nv_rs_pci_fifo_irq_unlock(void *pci, unsigned long flags)
{
    (void)pci;
    if (flags || pthread_mutex_unlock(&fifo_irq_lock))
        abort();
}

static unsigned int fixture_irq_mode = 2; /* MSI */
void fixture_set_irq_mode(unsigned int mode) { fixture_irq_mode = mode; }

unsigned int nv_rs_irq_mode(const void *irq)
{
    (void)irq;
    return fixture_irq_mode;
}

void nv_rs_vbios_pool_lock(void)
{
    if (pthread_mutex_lock(&vbios_pool_lock))
        abort();
}

void nv_rs_vbios_pool_unlock(void)
{
    if (pthread_mutex_unlock(&vbios_pool_lock))
        abort();
}

void nv_rs_live_fan_lock_acquire(void)
{
    if (pthread_mutex_lock(&live_fan_lock))
        abort();
}

void nv_rs_live_fan_lock_release(void)
{
    if (pthread_mutex_unlock(&live_fan_lock))
        abort();
}

static pthread_mutex_t live_irq_state_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t irq_top_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t deferred_irq_table_lock = PTHREAD_MUTEX_INITIALIZER;

size_t nv_rs_deferred_irq_lock(void)
{
    if (pthread_mutex_lock(&deferred_irq_table_lock))
        abort();
    return 0;
}

void nv_rs_deferred_irq_unlock(size_t flags)
{
    (void)flags;
    if (pthread_mutex_unlock(&deferred_irq_table_lock))
        abort();
}

void nv_rs_live_irq_state_lock_acquire(u32 slot)
{
    (void)slot;
    if (pthread_mutex_lock(&live_irq_state_lock))
        abort();
}

void nv_rs_live_irq_state_lock_release(u32 slot)
{
    (void)slot;
    if (pthread_mutex_unlock(&live_irq_state_lock))
        abort();
}

size_t nv_rs_irq_top_lock(void *irq)
{
    if (!irq)
        return 0;
    if (pthread_mutex_lock(&irq_top_lock))
        abort();
    return 0;
}

void nv_rs_irq_top_unlock(void *irq, size_t flags)
{
    (void)flags;
    if (!irq)
        return;
    if (pthread_mutex_unlock(&irq_top_lock))
        abort();
}

size_t nv_rs_gpu_registry_lock(void)
{
    if (pthread_mutex_lock(&registry_lock))
        abort();
    return 0;
}

void nv_rs_gpu_registry_unlock(size_t flags)
{
    if (flags || pthread_mutex_unlock(&registry_lock))
        abort();
}

static pthread_mutex_t gp102_events_lock = PTHREAD_MUTEX_INITIALIZER;
size_t nv_rs_gp102_events_lock(void)
{
    if (pthread_mutex_lock(&gp102_events_lock))
        abort();
    return 0;
}

void nv_rs_gp102_events_unlock(size_t flags)
{
    if (flags || pthread_mutex_unlock(&gp102_events_lock))
        abort();
}

static u32 fixture_gp102_events_mask;
void fixture_gp102_events_set(u32 mask) { fixture_gp102_events_mask = mask; }
u32 nv_rs_gp102_events(void) { return fixture_gp102_events_mask; }

pthread_mutex_t gp100_events_lock = PTHREAD_MUTEX_INITIALIZER;
/* Test-only probe of the actual host lock path: counts acquisitions that had to wait
 * because another thread held `EventsLock` (a failed `trylock`). */
static size_t gp100_events_lock_waits;
size_t nv_rs_gp100_events_lock(void)
{
    int rc = pthread_mutex_trylock(&gp100_events_lock);
    if (rc == 0)
        return 0;
    if (rc != EBUSY)
        abort();
    __atomic_fetch_add(&gp100_events_lock_waits, 1, __ATOMIC_SEQ_CST);
    if (pthread_mutex_lock(&gp100_events_lock))
        abort();
    return 0;
}

void nv_rs_gp100_events_unlock(size_t flags)
{
    if (flags || pthread_mutex_unlock(&gp100_events_lock))
        abort();
}

size_t fixture_gp100_events_lock_waits(void)
{
    return __atomic_load_n(&gp100_events_lock_waits, __ATOMIC_SEQ_CST);
}

/* The waits of the code under test do not sleep; the clock counts them as if they had. */
static u64 fixture_waited_ns;
void fixture_clock_advance(u64 ns) { fixture_waited_ns += ns; }
static u64 fixture_host_ns(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        abort();
    return (u64)now.tv_sec * 1000000000 + (u64)now.tv_nsec;
}
/* For a test that measures its waits: while host time is stopped, a pause of the host does not count. */
static u64 fixture_host_stopped_at;
void fixture_clock_stop_host_time(bool stop) { fixture_host_stopped_at = stop ? fixture_host_ns() : 0; }
/* A DMA revocation due at a time of this clock (TestDmaRevoked::from in ga10x_gsp.rs): it takes effect when the clock
 * is read at or past that time. A host thread that revokes after some host time cannot stand in for it, as the waits
 * above make this clock run far ahead of the host's: a 20 ms host sleep came to seconds of a polling wait. */
void fixture_suspend_dma_revoke(bool revoked); /* tests/dma-mock/ffi.c */
static u64 fixture_dma_revoke_at;
void fixture_clock_revoke_dma_at(u64 at) { fixture_dma_revoke_at = at; }
u64 nv_rs_clock_monotonic_ns(void)
{
    u64 now = (fixture_host_stopped_at ? fixture_host_stopped_at : fixture_host_ns()) + fixture_waited_ns;
    if (fixture_dma_revoke_at && now >= fixture_dma_revoke_at) {
        fixture_dma_revoke_at = 0;
        fixture_suspend_dma_revoke(true);
    }
    return now;
}
/* Host stand-in for clock_adapter.c: one 4 ms tick (HZ=250), the same order as a kernel jiffy. */
u64 nv_rs_clock_tick_resolution_ns(void) { return 4000000; }

int nv_rs_uvm_alloc_pt_page(uint64_t *phys, void **cpu)
{
    void *p = NULL;
    if (!phys || !cpu)
        return -EINVAL;
    if (posix_memalign(&p, 4096, 4096) != 0 || !p) {
        *cpu = NULL;
        *phys = 0;
        return -ENOMEM;
    }
    memset(p, 0, 4096);
    *cpu = p;
    *phys = (uintptr_t)p;
    return 0;
}
int nv_rs_uvm_alloc_pt_page_for_dev(void *dev, uint64_t *dma, void **cpu, bool *coherent)
{
    if (dev)
        abort();
    *coherent = false;
    return nv_rs_uvm_alloc_pt_page(dma, cpu);
}
/* The pages freed since nv_rs_test_uvm_mmap_reset(), as far as they fit. */
static void *test_uvm_freed_pages[64];
u32 test_uvm_freed_count;

void nv_rs_uvm_free_pt_page(void *cpu)
{
    if (test_uvm_freed_count < 64)
        test_uvm_freed_pages[test_uvm_freed_count] = cpu;
    test_uvm_freed_count++;
    free(cpu);
}

/* How often `cpu` was freed. Aborts when the log overflowed. */
u32 nv_rs_test_uvm_frees_of(const void *cpu)
{
    u32 found = 0;

    if (test_uvm_freed_count > 64)
        abort();
    for (u32 i = 0; i < test_uvm_freed_count; ++i)
        found += test_uvm_freed_pages[i] == cpu;
    return found;
}
bool nv_rs_uvm_pt_location_vid(void) { return true; }
int nv_rs_uvm_alloc_pt_block_for_dev(void *dev, u32 bytes, uint64_t *dma, void **cpu, bool *coherent)
{
    void *ptr = NULL;
    if (dev || bytes < 4096 || bytes > (256 * 1024) || (bytes & (bytes - 1)) != 0)
        abort();
    *coherent = false;
    if (posix_memalign(&ptr, 4096, bytes) != 0 || !ptr)
        return -ENOMEM;
    memset(ptr, 0, bytes);
    *cpu = ptr;
    *dma = (uintptr_t)ptr;
    return 0;
}
/* While set, this thread's page-table writes store nothing and say so. */
static _Thread_local bool test_uvm_refuse_pt_stores;
void nv_rs_test_uvm_refuse_pt_stores(bool refuse) { test_uvm_refuse_pt_stores = refuse; }
bool nv_rs_uvm_write64_block_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                     u32 table_bytes, u32 offset, u64 val)
{
    if (dev || !cpu || dma != (uintptr_t)cpu || coherent ||
        table_bytes < sizeof(val) || offset > table_bytes - sizeof(val) ||
        (offset & (sizeof(val) - 1)) != 0)
        abort();
    if (test_uvm_refuse_pt_stores)
        return false;
    *(u64 *)((unsigned char *)cpu + offset) = val;
    return true;
}
void nv_rs_uvm_sync_pt_for_cpu(void *dev, u64 dma, bool coherent, u32 offset, u32 bytes)
{
    (void)dma;
    (void)coherent;
    if (dev || offset > 4096 || bytes > 4096 - offset)
        abort();
}
bool nv_rs_uvm_write64_for_dev(void *dev, void *cpu, u64 dma, bool coherent, u32 offset, u64 val)
{
    return nv_rs_uvm_write64_block_for_dev(dev, cpu, dma, coherent, 4096, offset, val);
}
static bool nv_rs_uvm_store64_batch_block_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                                  u32 table_bytes, u32 first_offset,
                                                  const u64 *vals, u32 count)
{
    size_t bytes;
    u64 *dst;
    u32 i;
    if (dev || !cpu || dma != (uintptr_t)cpu || coherent ||
        count == 0 || count > table_bytes / sizeof(u64))
        abort();
    bytes = (size_t)count * sizeof(u64);
    if (first_offset > table_bytes - bytes || (first_offset & (sizeof(u64) - 1)) != 0)
        abort();
    if (test_uvm_refuse_pt_stores)
        return false;
    dst = (u64 *)((unsigned char *)cpu + first_offset);
    for (i = 0; i < count; i++)
        dst[i] = vals ? vals[i] : 0;
    return true;
}
bool nv_rs_uvm_write64_batch_block_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                           u32 table_bytes, u32 first_offset,
                                           const u64 *vals, u32 count)
{
    if (!vals)
        abort();
    return nv_rs_uvm_store64_batch_block_for_dev(dev, cpu, dma, coherent, table_bytes,
                                                 first_offset, vals, count);
}
bool nv_rs_uvm_zero64_batch_block_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                          u32 table_bytes, u32 first_offset, u32 count)
{
    return nv_rs_uvm_store64_batch_block_for_dev(dev, cpu, dma, coherent, table_bytes,
                                                 first_offset, NULL, count);
}
bool nv_rs_uvm_write64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                     u32 first_offset, const u64 *vals, u32 count)
{
    return nv_rs_uvm_write64_batch_block_for_dev(dev, cpu, dma, coherent, 4096,
                                                 first_offset, vals, count);
}
bool nv_rs_uvm_zero64_batch_for_dev(void *dev, void *cpu, u64 dma, bool coherent,
                                    u32 first_offset, u32 count)
{
    return nv_rs_uvm_zero64_batch_block_for_dev(dev, cpu, dma, coherent, 4096,
                                                first_offset, count);
}
void nv_rs_uvm_free_pt_page_for_dev(void *dev, void *cpu, uint64_t dma, bool coherent)
{
    (void)dev;
    (void)dma;
    (void)coherent;
    nv_rs_uvm_free_pt_page(cpu);
}
void nv_rs_uvm_free_pt_block_for_dev(void *dev, u32 bytes, void *cpu, uint64_t dma, bool coherent)
{
    (void)bytes;
    nv_rs_uvm_free_pt_page_for_dev(dev, cpu, dma, coherent);
}
/* While set, every allocation of the RM tables fails, as kvzalloc does without memory. */
static bool rmapi_alloc_fails;
void nv_rs_test_rmapi_alloc_fails(bool fails) { rmapi_alloc_fails = fails; }
void *nv_rs_rmapi_kvzalloc(size_t bytes) { return rmapi_alloc_fails ? NULL : calloc(1, bytes); }
void nv_rs_rmapi_kvfree(void *ptr) { free(ptr); }

void nv_rs_acpi_invalidate_gpu(u32) {}
void nv_rs_uvm_vid_area_ending(u32) {}
bool nv_rs_gsp_sleep_selftest(void) { return false; }
void *nv_rs_uvm_dev_get(u32) { return NULL; }
void nv_rs_uvm_write32(void *cpu, u32 offset, u32 value)
{
    if (cpu) {
        u32 *p = (u32 *)((uint8_t *)cpu + offset);
        *p = value;
    }
}
/* Errors reported through nv_rs_ga10x_error, counted for the release tests. */
static unsigned long ga10x_errors;
static u64 ga10x_error_code;
void nv_rs_ga10x_error(void *pci, const uint8_t *what, u64 a, u64 b, u64 c, u64 d)
{
    (void)pci;
    (void)what;
    (void)b;
    (void)c;
    (void)d;
    ga10x_errors++;
    ga10x_error_code = a;
}
unsigned long fixture_ga10x_errors(void);
unsigned long fixture_ga10x_errors(void)
{
    return ga10x_errors;
}
u64 fixture_ga10x_error_code(void);
u64 fixture_ga10x_error_code(void)
{
    return ga10x_error_code;
}
bool nv_rs_ga10x_gsp_enabled(void) { return true; }
