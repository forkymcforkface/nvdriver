#include "ffi_internal.h"


struct nv_rs_fast_nonstall_entry {
    u32 gpu_id;
    u32 slot_mask;
    u64 owner;
};

struct nv_rs_fast_nonstall_gpu {
    u32 gpu_id;
    u32 fallback_mask;
};

struct nv_rs_fast_nonstall_unposted {
    u32 gpu_id;
    u32 mask;
};

#define NV_RS_TEST_FAST_NONSTALL_MAX 64u
#define NV_RS_TEST_FAST_NONSTALL_MAX_GPUS 32u
#define NV_RS_TEST_POST_LOG_MAX 128u

static pthread_mutex_t fast_nonstall_lock = PTHREAD_MUTEX_INITIALIZER;
static struct nv_rs_fast_nonstall_entry fast_nonstall_entries[NV_RS_TEST_FAST_NONSTALL_MAX];
static struct nv_rs_fast_nonstall_gpu fast_nonstall_gpus[NV_RS_TEST_FAST_NONSTALL_MAX_GPUS];
static u32 fast_nonstall_count;
static u32 fast_nonstall_gpu_count;
static bool fast_nonstall_has_async;
static bool fast_nonstall_overflow;
static bool fast_nonstall_ready;
static struct nv_rs_fast_nonstall_unposted fast_nonstall_unposted[NV_RS_TEST_FAST_NONSTALL_MAX_GPUS];
static u32 fast_nonstall_unposted_count;
static u32 fast_nonstall_unposted_all;
static u64 fast_nonstall_posts[NV_RS_TEST_POST_LOG_MAX];
static u32 fast_nonstall_post_count;

static void fast_nonstall_mark_unposted_locked(u32 gpu_id, u32 mask)
{
    if (!mask)
        return;
    for (u32 i = 0; i < fast_nonstall_unposted_count; i++) {
        if (fast_nonstall_unposted[i].gpu_id == gpu_id) {
            fast_nonstall_unposted[i].mask |= mask;
            return;
        }
    }
    if (fast_nonstall_unposted_count < NV_RS_TEST_FAST_NONSTALL_MAX_GPUS) {
        fast_nonstall_unposted[fast_nonstall_unposted_count].gpu_id = gpu_id;
        fast_nonstall_unposted[fast_nonstall_unposted_count].mask = mask;
        fast_nonstall_unposted_count++;
    } else {
        fast_nonstall_unposted_all |= mask;
    }
}

void nv_rs_rmapi_file_post(u64 owner)
{
    if (fast_nonstall_post_count < NV_RS_TEST_POST_LOG_MAX)
        fast_nonstall_posts[fast_nonstall_post_count++] = owner;
}

bool nv_rs_rmapi_file_post_data(u64 owner, u32 h_object, u32 notify_index, u32 info32, uint16_t info16)
{
    (void)owner;
    (void)h_object;
    (void)notify_index;
    (void)info32;
    (void)info16;
    return true;
}

void nv_rs_rmapi_nonstall_fast_sync(const struct nv_rs_fast_nonstall_entry *entries,
                                    u32 count,
                                    const struct nv_rs_fast_nonstall_gpu *gpus,
                                    u32 gpu_count,
                                    bool has_async,
                                    bool overflow)
{
    u32 n_ent = count > NV_RS_TEST_FAST_NONSTALL_MAX ? NV_RS_TEST_FAST_NONSTALL_MAX : count;
    u32 n_gpu = gpu_count > NV_RS_TEST_FAST_NONSTALL_MAX_GPUS
                    ? NV_RS_TEST_FAST_NONSTALL_MAX_GPUS
                    : gpu_count;

    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_has_async = has_async;
    if (overflow || count > NV_RS_TEST_FAST_NONSTALL_MAX ||
        gpu_count > NV_RS_TEST_FAST_NONSTALL_MAX_GPUS) {
        fast_nonstall_overflow = true;
        fast_nonstall_count = 0;
        fast_nonstall_gpu_count = 0;
    } else {
        fast_nonstall_overflow = false;
        for (u32 i = 0; i < n_ent; i++)
            fast_nonstall_entries[i] = entries[i];
        for (u32 i = 0; i < n_gpu; i++)
            fast_nonstall_gpus[i] = gpus[i];
        fast_nonstall_count = n_ent;
        fast_nonstall_gpu_count = n_gpu;
    }
    fast_nonstall_ready = true;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

void nv_rs_rmapi_nonstall_fast_invalidate(bool off)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_has_async = true;
    if (off)
        fast_nonstall_ready = false;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

u32 nv_rs_rmapi_fast_post_nonstall(u32 gpu_id, u32 mask)
{
    u32 remaining = 0;

    if (!mask)
        return 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    if (!fast_nonstall_ready || fast_nonstall_overflow) {
        fast_nonstall_mark_unposted_locked(gpu_id, mask);
        if (pthread_mutex_unlock(&fast_nonstall_lock))
            abort();
        return mask;
    }
    for (u32 i = 0; i < fast_nonstall_count; i++) {
        if (fast_nonstall_entries[i].gpu_id == gpu_id &&
            (fast_nonstall_entries[i].slot_mask & mask) != 0) {
            nv_rs_rmapi_file_post(fast_nonstall_entries[i].owner);
        }
    }
    if (fast_nonstall_has_async) {
        remaining = mask;
    } else {
        for (u32 i = 0; i < fast_nonstall_gpu_count; i++) {
            if (fast_nonstall_gpus[i].gpu_id == gpu_id) {
                remaining = mask & fast_nonstall_gpus[i].fallback_mask;
                break;
            }
        }
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return remaining;
}

u32 nv_rs_rmapi_nonstall_fast_take_unposted(u32 gpu_id, u32 mask)
{
    u32 unposted = 0;

    if (!mask)
        return 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    if (fast_nonstall_unposted_all != 0) {
        unposted |= fast_nonstall_unposted_all & mask;
        fast_nonstall_unposted_all &= ~mask;
    }
    for (u32 i = 0; i < fast_nonstall_unposted_count; i++) {
        if (fast_nonstall_unposted[i].gpu_id == gpu_id) {
            unposted |= fast_nonstall_unposted[i].mask & mask;
            fast_nonstall_unposted[i].mask &= ~mask;
            if (fast_nonstall_unposted[i].mask == 0) {
                fast_nonstall_unposted[i] =
                    fast_nonstall_unposted[--fast_nonstall_unposted_count];
            }
            break;
        }
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return unposted;
}

void nv_rs_test_fast_nonstall_reset(void)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_count = 0;
    fast_nonstall_gpu_count = 0;
    fast_nonstall_has_async = false;
    fast_nonstall_overflow = false;
    fast_nonstall_ready = false;
    fast_nonstall_unposted_count = 0;
    fast_nonstall_unposted_all = 0;
    fast_nonstall_post_count = 0;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

void nv_rs_test_fast_nonstall_clear_posts(void)
{
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    fast_nonstall_post_count = 0;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
}

bool nv_rs_test_fast_nonstall_is_ready(void)
{
    bool ready;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    ready = fast_nonstall_ready;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return ready;
}

u32 nv_rs_test_fast_nonstall_posted_count(u64 owner)
{
    u32 count = 0;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    for (u32 i = 0; i < fast_nonstall_post_count; i++) {
        if (fast_nonstall_posts[i] == owner)
            count++;
    }
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return count;
}

u32 nv_rs_test_fast_nonstall_total_posts(void)
{
    u32 total;
    if (pthread_mutex_lock(&fast_nonstall_lock))
        abort();
    total = fast_nonstall_post_count;
    if (pthread_mutex_unlock(&fast_nonstall_lock))
        abort();
    return total;
}
bool nv_rs_rmapi_gp104_ce_config(u32, u32 *) { return false; }
u64 nv_rs_rmapi_os_ctl_fd_owner(int) { return 0; }
u64 nv_rs_rmapi_os_file_owner(void *filp) { (void)filp; return 0; }
u32 nv_rs_rmapi_os_ns_pid(u32 pid) { return pid; }
static _Thread_local bool test_outside_init_pid_ns;
bool nv_rs_rmapi_os_in_init_pid_ns(void) { return !test_outside_init_pid_ns; }
void nv_rs_test_set_outside_init_pid_ns(bool outside) { test_outside_init_pid_ns = outside; }
/* A process reference is its number plus a tag; the live ones are counted, so a test sees each taken
 * reference dropped. The caller's namespace sees a process by its own number. */
#define NV_RS_TEST_PID_TAG 0x7e5700000000ull
static _Thread_local long test_pid_refs;
u64 nv_rs_rmapi_os_get_pid(u32 pid)
{
    if (pid == 0)
        return 0;
    test_pid_refs++;
    return NV_RS_TEST_PID_TAG | pid;
}
void nv_rs_rmapi_os_put_pid(u64 handle)
{
    if (handle == 0)
        return;
    if ((handle & ~0xffffffffull) != NV_RS_TEST_PID_TAG || --test_pid_refs < 0)
        abort();
}
u32 nv_rs_rmapi_os_pid_ns_nr(u64 handle) { return (u32)handle; }
long nv_rs_test_pid_refs(void) { return test_pid_refs; }
bool nv_rs_rmapi_userd_block_available(u32, u32, u64) { return false; }
void nv_rs_uvm_fault_poll_r620(bool on) { (void)on; }
static _Thread_local bool fail_next_uvm_procfs_add;
static _Thread_local bool skip_uvm_procfs_add;
static _Thread_local u32 uvm_procfs_add_calls;
static _Thread_local u32 uvm_procfs_remove_calls;
static _Thread_local u32 uvm_procfs_last_gpu_id;
static _Thread_local u64 uvm_procfs_added_retained[32];

void nv_rs_test_fail_next_uvm_procfs_add(void)
{
    fail_next_uvm_procfs_add = true;
}

/* A foreign tree owns the path: add_gpu publishes nothing and returns nonzero. */
void nv_rs_test_skip_uvm_procfs_add(bool skip)
{
    skip_uvm_procfs_add = skip;
}

void nv_rs_test_uvm_procfs_calls(u32 *add, u32 *remove)
{
    *add = uvm_procfs_add_calls;
    *remove = uvm_procfs_remove_calls;
}

/* The gpu_id the last add_gpu was asked to resolve the device of. */
u32 nv_rs_test_uvm_procfs_last_gpu_id(void)
{
    return uvm_procfs_last_gpu_id;
}

/* The retained_count the last add_gpu of `slot` was given. */
u64 nv_rs_test_uvm_procfs_added_retained(u32 slot)
{
    return slot < 32 ? uvm_procfs_added_retained[slot] : 0;
}

int nv_rs_uvm_procfs_add_gpu(u32 slot, u32, u32 gpu_id, const uint8_t *, u64 retained, const void *)
{
    uvm_procfs_add_calls++;
    uvm_procfs_last_gpu_id = gpu_id;
    if (slot < 32)
        uvm_procfs_added_retained[slot] = retained;
    if (fail_next_uvm_procfs_add) {
        fail_next_uvm_procfs_add = false;
        return -ENOMEM;
    }
    return skip_uvm_procfs_add ? 1 : 0;
}

void nv_rs_uvm_procfs_set_retained(u32, u64) {}
void nv_rs_uvm_procfs_remove_gpu(u32)
{
    uvm_procfs_remove_calls++;
}
void nv_rs_uvm_fault_poll_r620_abandon(void) { }
void nv_rs_uvm_hmm_tree_gone(u32 gpu_id, u64 va_space) { (void)gpu_id; (void)va_space; }
void nv_rs_uvm_hmm_tree_held(u32 gpu_id, u64 va_space) { (void)gpu_id; (void)va_space; }
static _Thread_local bool fail_uvm_hmm_range_taken;
static _Thread_local u32 uvm_hmm_ranges_taken;
/* While set, no retirement of the pageable pages under a new range is confirmed. */
void nv_rs_test_fail_uvm_hmm_range_taken(bool fail) { fail_uvm_hmm_range_taken = fail; }
u32 nv_rs_test_uvm_hmm_ranges_taken(void) { return uvm_hmm_ranges_taken; }
bool nv_rs_uvm_hmm_range_taken(u32 gpu_id, u64 va_space, u64 start, u64 end)
{
    (void)gpu_id;
    (void)va_space;
    (void)start;
    (void)end;
    uvm_hmm_ranges_taken++;
    return !fail_uvm_hmm_range_taken;
}
void nv_rs_uvm_hmm_tree_lost(u32 gpu_id, u64 va_space) { (void)gpu_id; (void)va_space; }
void nv_rs_uvm_hmm_gpu_quiesced(u32 gpu_id) { (void)gpu_id; }
void nv_rs_uvm_gpu_unpublished(u32 gpu_id) { (void)gpu_id; }
static u32 uvm_drains_scheduled;
void nv_rs_uvm_schedule_deferred_drain(void) { uvm_drains_scheduled++; }
u32 nv_rs_test_uvm_drains_scheduled(void) { return uvm_drains_scheduled; }


static _Thread_local struct {
    bool active;
    u32 tgid;
    u64 start_time;
    u32 uid;
    int nice;
    bool has_desktop_cap;
} test_current_task;

void *nv_rs_rmapi_current_tgid(bool retain)
{
    static int sentinel;

    (void)retain;
    if (test_current_task.active)
        return (void *)(uintptr_t)(NV_RS_TEST_PID_TAG | test_current_task.tgid);
    return &sentinel;
}

void nv_rs_test_set_current_task(
    bool active, u32 tgid, u64 start_time, u32 uid, int nice, bool has_desktop_cap)
{
    test_current_task.active = active;
    test_current_task.tgid = tgid;
    test_current_task.start_time = start_time;
    test_current_task.uid = uid;
    test_current_task.nice = nice;
    test_current_task.has_desktop_cap = has_desktop_cap;
}

#define CURRENT_TASK_STUB(result, name, field) \
    result name(void) \
    { \
        if (test_current_task.active) \
            return test_current_task.field; \
        fputs("unexpected kernel call: " #name "\n", stderr); \
        abort(); \
    }

/* This fixture grants no acquisitions, including for power samples and halt invalidations. */
UNEXPECTED_KERNEL_CALL(void, nv_rs_hwmon_worker_update, u32, u32, u64, u64, bool, int64_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_uvm_dev_put, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_nvlink_link_log, u32, u32, u32, u32, u32, u32)
CURRENT_TASK_STUB(u32, nv_rs_current_tgid, tgid)
UNEXPECTED_KERNEL_CALL(void, nv_rs_ga10x_bug_check, void *, u32, const uint8_t *, u32)
CURRENT_TASK_STUB(u64, nv_rs_current_start_time, start_time)
CURRENT_TASK_STUB(u32, nv_rs_current_uid, uid)
/* no task set up: a client gets no OS security token (NO_EUID) */
u32 nv_rs_current_euid(void) { return test_current_task.active ? test_current_task.uid : (u32)-1; }
CURRENT_TASK_STUB(int, nv_rs_current_nice, nice)
CURRENT_TASK_STUB(bool, nv_rs_current_has_desktop_cap, has_desktop_cap)
void nv_rs_current_comm(uint8_t *out, size_t len) { if (len) out[0] = 0; }
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_radix3_abandon_pci, void *)
struct test_gsp_free_log {
    void *handles[8];
    u32 count;
};

static bool test_gsp_free_armed = false;
static struct test_gsp_free_log test_gsp_radix3_frees;
static struct test_gsp_free_log test_gsp_queue_frees;

static void test_gsp_free_record(
    const char *name,
    struct test_gsp_free_log *log,
    void *handle)
{
    if (!test_gsp_free_armed) {
        fprintf(stderr, "unexpected kernel call: %s\n", name);
        abort();
    }
    if (log->count < 8)
        log->handles[log->count] = handle;
    log->count++;
}

static u32 test_gsp_free_hits(const struct test_gsp_free_log *log, void *handle)
{
    u32 hits = 0;
    u32 n = log->count < 8 ? log->count : 8;
    for (u32 i = 0; i < n; i++) {
        if (log->handles[i] == handle)
            hits++;
    }
    return hits;
}

void nv_rs_test_gsp_free_arm(bool armed)
{
    test_gsp_free_armed = armed;
    test_gsp_radix3_frees.count = 0;
    test_gsp_queue_frees.count = 0;
}

u32 nv_rs_test_gsp_radix3_free_hits(void *handle)
{
    return test_gsp_free_hits(&test_gsp_radix3_frees, handle);
}

u32 nv_rs_test_gsp_radix3_free_total(void) { return test_gsp_radix3_frees.count; }

u32 nv_rs_test_gsp_queue_free_hits(void *handle)
{
    return test_gsp_free_hits(&test_gsp_queue_frees, handle);
}

u32 nv_rs_test_gsp_queue_free_total(void) { return test_gsp_queue_frees.count; }

void nv_rs_gsp_radix3_free(void *handle)
{
    test_gsp_free_record("nv_rs_gsp_radix3_free", &test_gsp_radix3_frees, handle);
}
UNEXPECTED_KERNEL_CALL(u64, nv_rs_gsp_radix3_page, const void *, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_pause_user_mappings, u32, bool)
/* A sleep buffer is its size only: chunks of 2 MiB at made-up bus addresses. */
int nv_rs_sleep_buffer_alloc(void *pci, u64 bytes, void **out)
{
    u64 *size = malloc(sizeof(*size));

    (void)pci;
    if (!size)
        return -ENOMEM;
    *size = bytes;
    *out = size;
    return 0;
}
void nv_rs_sleep_buffer_free(void *handle) { free(handle); }
UNEXPECTED_KERNEL_CALL(void, nv_rs_sleep_buffer_abandon, void *, u32)
void nv_rs_sleep_buffer_free_abandoned(u32 gpu_id) { (void)gpu_id; }
void nv_rs_sleep_buffer_retain_abandoned(u32 gpu_id) { (void)gpu_id; }
u64 nv_rs_sleep_buffer_chunk(const void *handle, size_t index, u64 *dma)
{
    *dma = 0x100000000 + ((u64)index << 21);
    return index < *(const u64 *)handle >> 21 ? 1u << 21 : 0;
}
void nv_rs_sleep_buffer_sync(void *handle, bool for_cpu) { (void)handle; (void)for_cpu; }
UNEXPECTED_KERNEL_CALL(void *, nv_rs_sleep_buffer_at, const void *, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_sleep_buffer_fill, void *, u64)
UNEXPECTED_KERNEL_CALL(u64, nv_rs_sleep_buffer_mismatches, const void *, u64)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_radix3_alloc, void *, const uint8_t *, size_t, u64 *, void **)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_queue_alloc, void *, u32, u32, u64 *, uint8_t **, size_t *, u32 *, void **)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_write, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_write_range, void *, size_t, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_page, void *, size_t)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_read, void *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_sync_read_range, void *, size_t, size_t)
void nv_rs_gsp_queue_free(void *handle)
{
    test_gsp_free_record("nv_rs_gsp_queue_free", &test_gsp_queue_frees, handle);
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_gsp_queue_abandon_pci, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_pci_info, void *, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_gsp_read_vbios, void *, uint8_t *, size_t, size_t *)
void nv_rs_gsp_log(void *, u32, u32, u32) {}
static bool test_gr_reset_armed = false;
static int test_gr_reset_rc = 0;
static u32 test_gr_reset_calls = 0;
bool test_gr_reset_in_flight = false;
void nv_rs_test_gr_reset_arm(bool armed, int rc)
{
    test_gr_reset_armed = armed;
    test_gr_reset_rc = rc;
    test_gr_reset_calls = 0;
}
void nv_rs_test_gr_reset_set_in_flight(bool in_flight)
{
    test_gr_reset_in_flight = in_flight;
}
u32 nv_rs_test_gr_reset_calls(void) { return test_gr_reset_calls; }
int nv_rs_runtime_request_gr_reset(void *pci)
{
    (void)pci;
    if (!test_gr_reset_armed) {
        fprintf(stderr, "unexpected kernel call: nv_rs_runtime_request_gr_reset\n");
        abort();
    }
    test_gr_reset_calls++;
    return test_gr_reset_rc;
}
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_ga10x_bar0_write_vram_ptes, void *, u64, u64, u64, u64, u32)
/* Armed: a port without PCIe link registers. Every word reads 0, which the callers take as "not known".
 * A test that runs the end of a GPU start arms it too: that start asks for the port, the BAR and the DMA bits. */
bool test_link_caps_armed = false;
void nv_rs_test_link_caps_arm(bool armed) { test_link_caps_armed = armed; }
void nv_rs_ga10x_link_caps(void *pci, u32 *gpu, u32 *root, u32 *gpu_ctrl_status, u32 *root_ctrl_status, u32 *irq)
{
    (void)pci;
    if (!test_link_caps_armed) {
        fputs("unexpected kernel call: nv_rs_ga10x_link_caps\n", stderr);
        abort();
    }
    if (gpu)
        *gpu = 0;
    if (root)
        *root = 0;
    if (gpu_ctrl_status)
        *gpu_ctrl_status = 0;
    if (root_ctrl_status)
        *root_ctrl_status = 0;
    if (irq)
        *irq = 0;
}
