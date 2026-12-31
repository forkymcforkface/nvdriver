#include "ffi_internal.h"

/* While set, GA10x events are on and the hard interrupt's register accesses go to this model of a test. */
fixture_irq_regs_fn irq_regs;
void fixture_irq_regs(fixture_irq_regs_fn model) { irq_regs = model; }
bool nv_rs_ga10x_events_enabled(void) { return irq_regs != NULL; }
bool nv_rs_uvm_kchan_enabled(void) { return false; }
static const char *ga10x_nvlink = "off";
const char *nv_rs_ga10x_nvlink(void) { return ga10x_nvlink; }
void fixture_set_ga10x_nvlink(const char *value);
void fixture_set_ga10x_nvlink(const char *value) { ga10x_nvlink = value; }
static pthread_mutex_t uvm_kchan_lock[8] = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER,
};
bool nv_rs_uvm_kchan_lock(u32 port)
{
    if (port >= 8)
        return false;
    if (pthread_mutex_lock(&uvm_kchan_lock[port]))
        abort();
    return true;
}
void nv_rs_uvm_kchan_unlock(u32 port)
{
    if (port < 8 && pthread_mutex_unlock(&uvm_kchan_lock[port]))
        abort();
}
static u32 gsp_bar2_window;
void fixture_gsp_bar2_window(u32 mode) { gsp_bar2_window = mode; }
u32 nv_rs_gsp_bar2_window_param(void) { return gsp_bar2_window; }
u32 nv_rs_uvm_r620_faults_param(void) { return 0; }
static pthread_mutex_t uvm_r620_fault_lock = PTHREAD_MUTEX_INITIALIZER;
void nv_rs_uvm_r620_fault_lock(void)
{
    if (pthread_mutex_lock(&uvm_r620_fault_lock))
        abort();
}
void nv_rs_uvm_r620_fault_unlock(void)
{
    if (pthread_mutex_unlock(&uvm_r620_fault_lock))
        abort();
}
void nv_rs_ga10x_note(void *, const uint8_t *, u64, u64, u64, u64) {}
bool nv_rs_ga10x_route_trace(void) { return false; }
/* Copies a recorded line out and forgets it. */
static u32 take_line(const uint8_t *line, u32 *line_len, uint8_t *out, u32 len)
{
    u32 n = *line_len < len ? *line_len : len;
    for (u32 i = 0; i < n; i++)
        out[i] = line[i];
    *line_len = 0;
    return n;
}
/* The ga10x_adapter.c dev_err text without the device prefix. */
static char last_text_line[512];
static u32 last_text_len;
void nv_rs_ga10x_text(void *, const uint8_t *what, u32 a, u32 b, u32 c, const uint8_t *text, u32 len)
{
    int n = snprintf(last_text_line, sizeof(last_text_line), "ga10x: %s %u %u %u: %.*s",
                     what ? (const char *)what : "", a, b, c, (int)(len < 256 ? len : 256),
                     text ? (const char *)text : "");
    last_text_len = n < 0 ? 0 : (u32)n < sizeof(last_text_line) ? (u32)n : (u32)sizeof(last_text_line) - 1;
}
u32 nv_rs_test_last_text_line(uint8_t *out, u32 len)
{
    return take_line((const uint8_t *)last_text_line, &last_text_len, out, len);
}
static uint8_t last_xid_line[384];
static u32 last_xid_len;
void nv_rs_ga10x_xid(const uint8_t *line, u32 len)
{
    last_xid_len = len < sizeof(last_xid_line) ? len : (u32)sizeof(last_xid_line);
    for (u32 i = 0; i < last_xid_len; i++)
        last_xid_line[i] = line[i];
}
u32 nv_rs_test_last_xid_line(uint8_t *out, u32 len)
{
    return take_line(last_xid_line, &last_xid_len, out, len);
}
/* An error-notifier write answers what the test set. */
static u32 kernel_write_status;
void nv_rs_test_kernel_write_status(u32 status) { kernel_write_status = status; }
/* While the log is on, the writes into the memory of client allocations: `token << 32 | offset` and the bytes. */
static bool kernel_write_log_on;
static u32 kernel_write_count;
static u64 kernel_write_at[16];
static uint8_t kernel_write_bytes[16][16];
void fixture_kernel_write_log(bool on)
{
    kernel_write_log_on = on;
    kernel_write_count = 0;
    memset(kernel_write_bytes, 0, sizeof(kernel_write_bytes));
}
u32 fixture_kernel_write_take(u32 i, u64 *at, uint8_t *bytes)
{
    if (i < kernel_write_count) {
        *at = kernel_write_at[i];
        memcpy(bytes, kernel_write_bytes[i], 16);
    }
    return kernel_write_count;
}
/* Semaphore memory of the deferred event pass: one value for every read on this thread, writes accepted. */
static _Thread_local bool fake_sem_on;
static _Thread_local u64 fake_sem_value;
void nv_rs_test_fake_sem_memory(bool on, u64 value)
{
    fake_sem_on = on;
    fake_sem_value = value;
}

/* Shared 256-byte semaphore backing for kernel-unit tests exercising both KernelOs and AllocLockedSemMem. */
static _Thread_local bool shared_sem_on;
static _Thread_local u64 shared_sem_token;
_Thread_local uint8_t shared_sem_mem[256];
static _Thread_local u32 shared_sem_read_busy;
_Thread_local u32 shared_sem_cmpxchg_busy;
_Thread_local bool shared_sem_adv_armed;
_Thread_local u64 shared_sem_adv_off;
_Thread_local u64 shared_sem_adv_val;

bool shared_sem_matches(u64 token)
{
    return shared_sem_on && token == shared_sem_token;
}
inline bool shared_sem_range_ok(u64 offset, size_t length)
{
    return offset <= sizeof(shared_sem_mem) &&
           length <= sizeof(shared_sem_mem) - (size_t)offset;
}
u32 shared_sem_read_bytes(u64 offset, void *out, size_t length)
{
    if (shared_sem_read_busy > 0) {
        shared_sem_read_busy--;
        return 0x03; /* NV_ERR_BUSY_RETRY */
    }
    if (!shared_sem_range_ok(offset, length))
        return 0x1f;
    memcpy(out, shared_sem_mem + (size_t)offset, length);
    return 0;
}

void nv_rs_test_shared_sem_backing(bool on, u64 token)
{
    shared_sem_on = on;
    shared_sem_token = token;
    memset(shared_sem_mem, 0, sizeof(shared_sem_mem));
    shared_sem_read_busy = 0;
    shared_sem_cmpxchg_busy = 0;
    shared_sem_adv_armed = false;
}
void nv_rs_test_shared_sem_write_u64(u64 offset, u64 val)
{
    if (shared_sem_range_ok(offset, sizeof(val)))
        memcpy(shared_sem_mem + (size_t)offset, &val, sizeof(val));
}
u64 nv_rs_test_shared_sem_read_u64(u64 offset)
{
    u64 val = 0;
    if (shared_sem_range_ok(offset, sizeof(val)))
        memcpy(&val, shared_sem_mem + (size_t)offset, sizeof(val));
    return val;
}
void nv_rs_test_shared_sem_busy(u32 read_busy, u32 cmpxchg_busy)
{
    shared_sem_read_busy = read_busy;
    shared_sem_cmpxchg_busy = cmpxchg_busy;
}
void nv_rs_test_shared_sem_advance_on_cmpxchg(u64 offset, u64 new_val)
{
    shared_sem_adv_armed = true;
    shared_sem_adv_off = offset;
    shared_sem_adv_val = new_val;
}

static void need_fake_sem(const char *name)
{
    if (!fake_sem_on) {
        fprintf(stderr, "unexpected kernel call: %s\n", name);
        abort();
    }
}
u32 nv_rs_rmapi_os_kernel_read_u32_status(u32 gpu, u64 token, u64 offset, u32 *value)
{
    (void)gpu;
    if (shared_sem_matches(token))
        return shared_sem_read_bytes(offset, value, sizeof(*value));
    (void)token;
    (void)offset;
    need_fake_sem("nv_rs_rmapi_os_kernel_read_u32_status");
    *value = (u32)fake_sem_value;
    return 0;
}
u32 nv_rs_rmapi_os_kernel_read_u64_status(u32 gpu, u64 token, u64 offset, u64 *value)
{
    (void)gpu;
    if (shared_sem_matches(token))
        return shared_sem_read_bytes(offset, value, sizeof(*value));
    (void)token;
    (void)offset;
    need_fake_sem("nv_rs_rmapi_os_kernel_read_u64_status");
    *value = fake_sem_value;
    return 0;
}
u32 nv_rs_rmapi_os_kernel_write(u32, u64 token, u64 offset, const uint8_t *bytes, size_t length)
{
    if (shared_sem_matches(token)) {
        if (!shared_sem_range_ok(offset, length))
            return 0x1f;
        memcpy(shared_sem_mem + (size_t)offset, bytes, length);
        return 0;
    }
    if (kernel_write_log_on) {
        if (kernel_write_count == 16 || length > 16) {
            fputs("kernel write log: too many or too long writes\n", stderr);
            abort();
        }
        kernel_write_at[kernel_write_count] = token << 32 | offset;
        memcpy(kernel_write_bytes[kernel_write_count++], bytes, length);
    }
    return kernel_write_status;
}
static _Thread_local u32 test_pci_gpu_id = UINT32_MAX;
void nv_rs_test_pci_gpu_id_set(u32 gpu_id) { test_pci_gpu_id = gpu_id; }
u32 nv_rs_pci_gpu_id(void *) { return test_pci_gpu_id; }
int nv_rs_rmapi_revoke_runtime_userd(u32, bool) { return 0; }
int nv_rs_rmapi_quiesce_runtime_bar1(u32) { return 0; }
int nv_rs_rmapi_quiesce_runtime_bar1_seq(u32, u64 *out_seq) { if (out_seq) *out_seq = 0; return 0; }
void nv_rs_rmapi_runtime_userd_ready_seq(u32, u64) {}
void nv_rs_rmapi_dyn_bar1_cancel_quiesce_seq(u32, u64) {}
static _Thread_local u32 fixture_static_revoke_gpu = UINT32_MAX;
void nv_rs_rmapi_revoke_native_dmabufs(u32 gpu_id, bool revoke_static)
{
    if (revoke_static)
        fixture_static_revoke_gpu = gpu_id;
}
u32 fixture_take_static_revoke_gpu(void)
{
    u32 gpu_id = fixture_static_revoke_gpu;
    fixture_static_revoke_gpu = UINT32_MAX;
    return gpu_id;
}
u64 nv_rs_rmapi_commit_runtime_bar1(u32) { return 0; }
void nv_rs_rmapi_dyn_bar1_cancel_quiesce(u32) {}
void nv_rs_rmapi_schedule_revoke_lost(u32) {}
void nv_rs_rmapi_restore_runtime_bar1_seq(u32, u64) {}
void nv_rs_rmapi_rollback_runtime_bar1_seq(u32, u64) {}
void nv_rs_gsp_falcon_stop_error(void *, u32) {}
void nv_rs_nvlink_hshub_log(u32, u32, u32, u32, u32, u32) {}
bool nv_rs_os_capable_admin(void) { return false; }
bool nv_rs_os_capable_nice(void) { return false; }
void nv_rs_os_sleep_us(u32 us) { fixture_clock_advance((u64)us * 1000); }
u32 nv_rs_os_tgid(void) { return (u32)getpid(); }
u64 nv_rs_current_thread_token(void)
{
    static _Thread_local unsigned char token;
    return (u64)(uintptr_t)&token;
}
static int fixture_gp102_ee_rc;
static u32 fixture_gp102_ee_posts;
static u32 fixture_gp102_ee_last_mask;
static u32 fixture_gp102_ee_later;
static void (*fixture_gp102_ee_hook)(void);
void fixture_gp102_engine_events_set(int rc)
{
    fixture_gp102_ee_rc = rc;
    fixture_gp102_ee_posts = 0;
    fixture_gp102_ee_last_mask = 0;
    fixture_gp102_ee_later = 0;
    fixture_gp102_ee_hook = NULL;
}
void fixture_gp102_engine_events_hook(void (*hook)(void))
{
    fixture_gp102_ee_hook = hook;
}
void fixture_gp102_engine_events_counts(u32 *posts, u32 *last_mask, u32 *later)
{
    *posts = fixture_gp102_ee_posts;
    *last_mask = fixture_gp102_ee_last_mask;
    *later = fixture_gp102_ee_later;
}
int nv_rs_rmapi_engine_events(u32 gpu, u32 mask)
{
    (void)gpu;
    fixture_gp102_ee_posts++;
    fixture_gp102_ee_last_mask = mask;
    if (fixture_gp102_ee_hook) {
        void (*hook)(void) = fixture_gp102_ee_hook;
        fixture_gp102_ee_hook = NULL;
        hook();
    }
    return fixture_gp102_ee_rc;
}
void nv_rs_rmapi_engine_events_later(void) { fixture_gp102_ee_later++; }
u32 nv_rs_test_engine_events_later_calls(void) { return fixture_gp102_ee_later; }
bool nv_rs_rmapi_lock_is_contended(void) { return false; }
void nv_rs_rusd_schedule(u32 ms) { (void)ms; }
u64 nv_rs_rmapi_reclaimable_pool_pages(void) { return 0x1230; }
void nv_rs_channel_sample_schedule(void) {}
bool nv_rs_pci_is_suspended(void *) { return false; }
static _Thread_local struct {
    int rc;
    u32 status;
    uint8_t fill;
    const uint8_t *image;
    size_t image_len;
    u32 calls;
    u32 last_offset;
    u32 last_bytes;
    void *last_pci;
    u32 fail_once; /* the next read at this offset fails; 0: none */
    u32 fail_call; /* the read with this number fails, the first is 1; 0: none */
} test_rom_acpi = {
    .status = 0x56, /* NV_ERR_NOT_SUPPORTED */
};

void nv_rs_test_rom_acpi_set(int rc, u32 status, uint8_t fill)
{
    test_rom_acpi.rc = rc;
    test_rom_acpi.status = status;
    test_rom_acpi.fill = fill;
    test_rom_acpi.image = NULL;
    test_rom_acpi.image_len = 0;
    test_rom_acpi.calls = 0;
    test_rom_acpi.last_offset = 0;
    test_rom_acpi.last_bytes = 0;
    test_rom_acpi.last_pci = NULL;
    test_rom_acpi.fail_once = 0;
    test_rom_acpi.fail_call = 0;
}

void nv_rs_test_rom_acpi_fail_once(u32 offset)
{
    test_rom_acpi.fail_once = offset;
}

void nv_rs_test_rom_acpi_fail_call(u32 call)
{
    test_rom_acpi.fail_call = call;
}

void nv_rs_test_rom_acpi_set_image(const uint8_t *image, size_t image_len)
{
    nv_rs_test_rom_acpi_set(0, 0, 0);
    test_rom_acpi.image = image;
    test_rom_acpi.image_len = image_len;
}

void nv_rs_test_rom_acpi_reset(void)
{
    nv_rs_test_rom_acpi_set(0, 0x56, 0);
}

/* Campaign shim: one full-page `_ROM` image, or none (unsupported status). */
void nv_rs_test_rom_acpi_image_set(const uint8_t *img)
{
    if (img)
        nv_rs_test_rom_acpi_set_image(img, 4096);
    else
        nv_rs_test_rom_acpi_reset();
}

void nv_rs_test_rom_acpi_stats(u32 *calls, u32 *last_offset, u32 *last_bytes, void **last_pci)
{
    if (calls)
        *calls = test_rom_acpi.calls;
    if (last_offset)
        *last_offset = test_rom_acpi.last_offset;
    if (last_bytes)
        *last_bytes = test_rom_acpi.last_bytes;
    if (last_pci)
        *last_pci = test_rom_acpi.last_pci;
}

int nv_rs_rom_acpi_read(void *pci, u32 offset, u32 bytes, void *destination, u32 *nv_status)
{
    test_rom_acpi.calls++;
    test_rom_acpi.last_pci = pci;
    test_rom_acpi.last_offset = offset;
    test_rom_acpi.last_bytes = bytes;
    if (!nv_status)
        return -EINVAL;
    *nv_status = test_rom_acpi.status;
    if (test_rom_acpi.rc != 0)
        return test_rom_acpi.rc;
    if (offset && offset == test_rom_acpi.fail_once) {
        test_rom_acpi.fail_once = 0;
        *nv_status = 0xffff; /* NV_ERR_GENERIC */
        return 0;
    }
    if (test_rom_acpi.calls == test_rom_acpi.fail_call) {
        *nv_status = 0xffff; /* NV_ERR_GENERIC */
        return 0;
    }
    if (test_rom_acpi.status == 0 && destination) {
        unsigned char *out = (unsigned char *)destination;
        if (test_rom_acpi.image) {
            if ((size_t)offset > test_rom_acpi.image_len ||
                (size_t)bytes > test_rom_acpi.image_len - (size_t)offset) {
                *nv_status = 0xffff; /* NV_ERR_GENERIC */
                return 0;
            }
            for (u32 i = 0; i < bytes; i++)
                out[i] = test_rom_acpi.image[(size_t)offset + i];
        } else {
            for (u32 i = 0; i < bytes; i++)
                out[i] = (unsigned char)(test_rom_acpi.fill + (i & 0xff));
        }
    }
    return 0;
}
static int32_t stored_max_mc, stored_crit_mc;

void fixture_hwmon_stored_limits(int32_t *max_mc, int32_t *crit_mc)
{
    *max_mc = stored_max_mc;
    *crit_mc = stored_crit_mc;
}

void nv_rs_hwmon_set_limits(u32 gpu_id, u32 power_cap_mw, u32 temp_max_c, u32 temp_crit_c)
{
    (void)gpu_id; (void)power_cap_mw;
    if (temp_max_c)
        stored_max_mc = temp_max_c * 1000;
    if (temp_crit_c)
        stored_crit_mc = temp_crit_c * 1000;
}

u64 nv_rs_hwmon_worker_begin(u32 gpu_id, u32 channel)
{
    (void)gpu_id; (void)channel;
    return 0;
}

void nv_rs_hwmon_publish_gv100_thermal_limits(void *pci, int32_t max_mc, int32_t crit_mc, bool thermal1_sets_max)
{
    (void)pci; (void)max_mc; (void)crit_mc; (void)thermal1_sets_max;
}

struct nv_rs_hwmon_sample_head {
    u32 valid_mask;
    int32_t temp_mc;
    int32_t temp_max_mc;
    int32_t temp_crit_mc;
    u64 power_uw;
    u64 power_cap_uw;
    u32 volt_mv;
    u32 gpc_mhz;
};
_Static_assert(offsetof(struct nv_rs_hwmon_sample_head, valid_mask) == 0, "valid_mask offset");
_Static_assert(offsetof(struct nv_rs_hwmon_sample_head, temp_mc) == 4, "temp_mc offset");
_Static_assert(offsetof(struct nv_rs_hwmon_sample_head, gpc_mhz) == 36, "gpc_mhz offset");
static u32 fixture_hwmon_sample_calls;
static u32 fixture_hwmon_sample_gpu_id;
static u32 fixture_hwmon_sample_valid_mask;
static int32_t fixture_hwmon_sample_temp_mc;
static int32_t fixture_hwmon_sample_max_mc;
static int32_t fixture_hwmon_sample_crit_mc;
static u32 fixture_hwmon_sample_gpc_mhz;
void fixture_hwmon_update_sample_reset(void)
{
    fixture_hwmon_sample_calls = 0;
    fixture_hwmon_sample_gpu_id = 0;
    fixture_hwmon_sample_valid_mask = 0;
    fixture_hwmon_sample_temp_mc = 0;
    fixture_hwmon_sample_max_mc = 0;
    fixture_hwmon_sample_crit_mc = 0;
    fixture_hwmon_sample_gpc_mhz = 0;
}
u32 fixture_hwmon_update_sample_calls(void) { return fixture_hwmon_sample_calls; }
void fixture_hwmon_update_sample_last(u32 *gpu_id, u32 *valid_mask, int32_t *temp_mc, u32 *gpc_mhz)
{
    if (gpu_id) *gpu_id = fixture_hwmon_sample_gpu_id;
    if (valid_mask) *valid_mask = fixture_hwmon_sample_valid_mask;
    if (temp_mc) *temp_mc = fixture_hwmon_sample_temp_mc;
    if (gpc_mhz) *gpc_mhz = fixture_hwmon_sample_gpc_mhz;
}
u32 fixture_hwmon_sample_limits(int32_t *max_mc, int32_t *crit_mc)
{
    *max_mc = fixture_hwmon_sample_max_mc;
    *crit_mc = fixture_hwmon_sample_crit_mc;
    return fixture_hwmon_sample_valid_mask;
}
void nv_rs_hwmon_update_sample(u32 gpu_id, const struct nv_rs_hwmon_sample_head *sample)
{
    fixture_hwmon_sample_calls++;
    fixture_hwmon_sample_gpu_id = gpu_id;
    if (sample) {
        fixture_hwmon_sample_valid_mask = sample->valid_mask;
        fixture_hwmon_sample_temp_mc = sample->temp_mc;
        fixture_hwmon_sample_max_mc = sample->temp_max_mc;
        fixture_hwmon_sample_crit_mc = sample->temp_crit_mc;
        if (sample->valid_mask & (1u << 1)) /* VALID_TEMP_MAX */
            stored_max_mc = sample->temp_max_mc;
        if (sample->valid_mask & (1u << 2)) /* VALID_TEMP_CRIT */
            stored_crit_mc = sample->temp_crit_mc;
        fixture_hwmon_sample_gpc_mhz = sample->gpc_mhz;
    }
}
static u32 last_power_cap_mw;
void nv_rs_rmapi_set_power_cap_mw(u32 gpu_id, u32 power_cap_mw)
{
    (void)gpu_id;
    last_power_cap_mw = power_cap_mw;
}
u32 nv_rs_test_last_power_cap_mw(void) { return last_power_cap_mw; }
void nv_rs_rmapi_set_gcx_support(u32 gpu_id, bool gc6, bool gcoff)
{
    (void)gpu_id; (void)gc6; (void)gcoff;
}
