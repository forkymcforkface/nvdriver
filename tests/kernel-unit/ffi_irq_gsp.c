#include "ffi_internal.h"

static bool fixture_gp102_irq_on;
static bool fixture_gp102_irq_masks_before_prepare;
static int fixture_gp102_irq_prepare_rc;
static int fixture_gp102_irq_arm_rc;
static int fixture_gp102_irq_close_rc;
static u32 fixture_gp102_irq_prepares;
static u32 fixture_gp102_irq_arms;
static u32 fixture_gp102_irq_closes;
static u32 fixture_gp102_irq_closes_lost;
static u32 fixture_gp102_irq_unmasks;
static u32 fixture_gp102_irq_masks;
static u32 fixture_gp102_irq_allowed;
static u32 fixture_gp102_irq_max_vectors;
static const struct nv_rs_irq_ops *fixture_gp102_irq_ops;
static void *fixture_gp102_irq_ctx;
static int fixture_gp102_irq_sentinel;

void fixture_gp102_irq_mock(bool enable, int prepare_rc, int arm_rc, int close_rc)
{
    fixture_gp102_irq_on = enable;
    fixture_gp102_irq_masks_before_prepare = false;
    fixture_gp102_irq_prepare_rc = prepare_rc;
    fixture_gp102_irq_arm_rc = arm_rc;
    fixture_gp102_irq_close_rc = close_rc;
    fixture_gp102_irq_prepares = 0;
    fixture_gp102_irq_arms = 0;
    fixture_gp102_irq_closes = 0;
    fixture_gp102_irq_closes_lost = 0;
    fixture_gp102_irq_unmasks = 0;
    fixture_gp102_irq_masks = 0;
    fixture_gp102_irq_allowed = 0;
    fixture_gp102_irq_max_vectors = 0;
    fixture_gp102_irq_ops = NULL;
    fixture_gp102_irq_ctx = NULL;
}
/* Production `nv_rs_irq_prepare_internal` calls `ops->mask(context)` before allocating vectors;
 * the mock does so only when a test enables this flag, so existing callback counts stay. */
void fixture_gp102_irq_prepare_masks(bool enable)
{
    fixture_gp102_irq_masks_before_prepare = enable;
}
void fixture_gp102_irq_close_rc_set(int close_rc)
{
    fixture_gp102_irq_close_rc = close_rc;
}
void fixture_gp102_irq_counts(u32 *prepares, u32 *arms, u32 *closes)
{
    *prepares = fixture_gp102_irq_prepares;
    *arms = fixture_gp102_irq_arms;
    *closes = fixture_gp102_irq_closes;
}
void fixture_gp102_irq_callback_counts(u32 *unmasks, u32 *masks)
{
    *unmasks = fixture_gp102_irq_unmasks;
    *masks = fixture_gp102_irq_masks;
}
void fixture_gp102_irq_prepare_params(u32 *allowed, u32 *max_vectors)
{
    *allowed = fixture_gp102_irq_allowed;
    *max_vectors = fixture_gp102_irq_max_vectors;
}
u32 fixture_gp102_irq_close_lost_count(void) { return fixture_gp102_irq_closes_lost; }
void *fixture_gp102_irq_last_ctx(void) { return fixture_gp102_irq_ctx; }

int nv_rs_irq_prepare(void *pci, u32 allowed, u32 max_vectors, const struct nv_rs_irq_ops *ops,
                      void *ctx, void **out)
{
    (void)pci;
    if (!fixture_gp102_irq_on) {
        fputs("unexpected kernel call: nv_rs_irq_prepare\n", stderr);
        abort();
    }
    if (!ops || !ops->mask || !ops->unmask || !ops->top || !ops->thread || !ctx || !out)
        return -EINVAL;
    fixture_gp102_irq_prepares++;
    fixture_gp102_irq_allowed = allowed;
    fixture_gp102_irq_max_vectors = max_vectors;
    fixture_gp102_irq_ops = ops;
    fixture_gp102_irq_ctx = ctx;
    if (fixture_gp102_irq_masks_before_prepare)
        (void)ops->mask(ctx);
    if (fixture_gp102_irq_prepare_rc == 0)
        *out = &fixture_gp102_irq_sentinel;
    return fixture_gp102_irq_prepare_rc;
}
/* The interrupt as a test with a model (`irq_regs`) binds and arms it; the test is the interrupt. */
struct fixture_irq_ops { int (*mask)(void *); int (*unmask)(void *); u32 (*top)(void *, u32); void (*thread)(void *, u32); };
static const struct fixture_irq_ops *irq_ops;
static void *irq_ctx;
u32 fixture_irq_top(void) { return irq_ops->top(irq_ctx, 0); }
void fixture_irq_thread(void) { irq_ops->thread(irq_ctx, 0); }
bool nv_rs_pci_is_aer_mmio_blocked(void *pci);
#define NV_RS_TEST_IRQ_SLOTS 40u
static struct nv_rs_test_irq_slot test_irq_slots[NV_RS_TEST_IRQ_SLOTS];

struct nv_rs_test_irq_slot *as_test_irq(void *ptr)
{
    for (unsigned i = 0; i < NV_RS_TEST_IRQ_SLOTS; i++) {
        if (&test_irq_slots[i] == ptr && test_irq_slots[i].allocated)
            return &test_irq_slots[i];
    }
    abort();
}

void *nv_rs_test_irq_alloc(void)
{
    for (unsigned i = 0; i < NV_RS_TEST_IRQ_SLOTS; i++) {
        if (!test_irq_slots[i].allocated) {
            test_irq_slots[i] = (struct nv_rs_test_irq_slot){ .allocated = true };
            return &test_irq_slots[i];
        }
    }
    abort();
}

void nv_rs_test_irq_free_raw(void *ptr)
{
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    *s = (struct nv_rs_test_irq_slot){ 0 };
}

bool nv_rs_test_irq_is_armed(void *ptr)
{
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    return s->armed;
}

bool nv_rs_test_irq_mask_required(void *ptr)
{
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    return s->mask_required;
}

static int test_irq_bind_fail_once;

void fixture_irq_bind_fail_once(int rc)
{
    test_irq_bind_fail_once = rc;
}

static size_t gp100_events_lock_free_at_bind;
static size_t gp100_events_lock_held_at_bind;
void fixture_gp100_events_lock_bind_reset(void)
{
    __atomic_store_n(&gp100_events_lock_free_at_bind, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&gp100_events_lock_held_at_bind, 0, __ATOMIC_SEQ_CST);
}
void fixture_gp100_events_lock_bind_counts(size_t *free_count, size_t *held_count)
{
    *free_count = __atomic_load_n(&gp100_events_lock_free_at_bind, __ATOMIC_SEQ_CST);
    *held_count = __atomic_load_n(&gp100_events_lock_held_at_bind, __ATOMIC_SEQ_CST);
}

static int fixture_irq_bind_busy_no_mask;
void fixture_set_irq_bind_busy_no_mask(int enable) { fixture_irq_bind_busy_no_mask = enable; }

int nv_rs_irq_bind(void *ptr, const struct nv_rs_irq_ops *ops, void *context)
{
    if (pthread_mutex_trylock(&gp100_events_lock) == 0) {
        pthread_mutex_unlock(&gp100_events_lock);
        __atomic_fetch_add(&gp100_events_lock_free_at_bind, 1, __ATOMIC_SEQ_CST);
    } else {
        __atomic_fetch_add(&gp100_events_lock_held_at_bind, 1, __ATOMIC_SEQ_CST);
    }
    if (irq_regs) {
        (void)ptr;
        if (fixture_irq_bind_busy_no_mask) {
            fixture_irq_bind_busy_no_mask = 0;
            return -EBUSY;
        }
        int err = (ops && ops->mask) ? ops->mask(context) : 0;
        if (err && (err != -ESTALE || !ops->mask(context)))
            return err;
        irq_ops = (const void *)ops;
        irq_ctx = context;
        return err;
    }
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    if (!ops || !context || !ops->mask || !ops->unmask || !ops->top || !ops->thread)
        return -EINVAL;
    if (test_irq_bind_fail_once) {
        int err = test_irq_bind_fail_once;
        test_irq_bind_fail_once = 0;
        return err;
    }
    if (s->closing)
        return -ENODEV;
    if (s->context)
        return -EBUSY;
    int err = ops->mask(context);
    if (!err) {
        s->ops = *ops;
        s->context = context;
        if (!s->all_bank_fail_closed)
            s->mask_required = false;
    }
    return err;
}

/*
 * Host-fixture IRQ state-machine mirror (AGENTS.md §4 exception: this standalone
 * kernel-unit C fixture compiles without Linux kernel headers and defines its own
 * `nv_rs_pci_*` host stubs that collide with `tests/irq-mock/irq_mock.h`, so it
 * cannot directly `#include "irq_adapter.c"`). Transitions here are kept aligned
 * with production `kernel-open/nvidia/irq_adapter.c` (unified fail-closed disarm +
 * `mask_required = true` on `nv_rs_irq_arm_with` rollback mask failures, `-ESTALE`
 * first-mask disarm -> `-EIO`, rollback unmask failures, `top_lock` serialization
 * on matching temporary unmask callbacks, and `all_bank_fail_closed`).
 */
static bool test_irq_ctl_armed = false;
static int test_irq_quiesce_rc = 0;
static int test_irq_arm_rc = 0;
static u32 test_irq_quiesce_calls = 0;
static u32 test_irq_arm_calls = 0;
static bool test_irq_all_bank_fail_closed = false;
void nv_rs_test_irq_ctl_arm(bool armed, int quiesce_rc, int arm_rc)
{
    test_irq_ctl_armed = armed;
    test_irq_quiesce_rc = quiesce_rc;
    test_irq_arm_rc = arm_rc;
    test_irq_quiesce_calls = 0;
    test_irq_arm_calls = 0;
    test_irq_all_bank_fail_closed = false;
}
u32 nv_rs_test_irq_quiesce_calls(void) { return test_irq_quiesce_calls; }
u32 nv_rs_test_irq_arm_calls(void) { return test_irq_arm_calls; }

int nv_rs_irq_arm_with(void *ptr, int (*bound)(void *), int (*unmask)(void *))
{
    if (test_irq_ctl_armed) {
        (void)ptr;
        (void)bound;
        (void)unmask;
        test_irq_arm_calls++;
        return test_irq_arm_rc;
    }
    if (irq_regs) {
        if (unmask && bound == irq_ops->unmask) {
            size_t flags = nv_rs_irq_top_lock(ptr);
            int err = unmask(irq_ctx);
            nv_rs_irq_top_unlock(ptr, flags);
            return err;
        }
        return irq_ops->unmask(irq_ctx);
    }
    if (fixture_gp102_irq_on && ptr == &fixture_gp102_irq_sentinel) {
        fixture_gp102_irq_arms++;
        if (fixture_gp102_irq_arm_rc != 0)
            return fixture_gp102_irq_arm_rc;
        if (fixture_gp102_irq_ops && fixture_gp102_irq_ops->unmask) {
            fixture_gp102_irq_unmasks++;
            if (unmask && bound == fixture_gp102_irq_ops->unmask) {
                size_t flags = nv_rs_irq_top_lock(ptr);
                int err = unmask(fixture_gp102_irq_ctx);
                nv_rs_irq_top_unlock(ptr, flags);
                return err;
            }
            return fixture_gp102_irq_ops->unmask(fixture_gp102_irq_ctx);
        }
        return 0;
    }
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    if (s->closing)
        return -ENODEV;
    if (s->armed)
        return -EBUSY;
    if (!s->context)
        return -EOPNOTSUPP;
    if (s->all_bank_fail_closed)
        return -EIO;
    s->armed = true;
    int err;
    if (unmask && bound == s->ops.unmask) {
        size_t flags = nv_rs_irq_top_lock(ptr);
        err = unmask(s->context);
        nv_rs_irq_top_unlock(ptr, flags);
    } else {
        err = s->ops.unmask(s->context);
    }
    if (!err) {
        s->mask_required = false;
        return 0;
    }
    int merr = s->ops.mask(s->context);
    if (merr) {
        s->armed = false;
        s->mask_required = true;
        return merr;
    }
    s->armed = false;
    merr = s->ops.mask(s->context);
    if (merr) {
        s->mask_required = true;
        return merr;
    }
    if (s->all_bank_fail_closed)
        s->mask_required = true;
    else
        s->mask_required = false;
    return err;
}

int nv_rs_irq_quiesce(void *ptr)
{
    if (test_irq_ctl_armed) {
        (void)ptr;
        test_irq_quiesce_calls++;
        return test_irq_quiesce_rc;
    }
    if (irq_regs) {
        (void)ptr;
        int err = irq_ops->mask(irq_ctx);
        if (err)
            return err == -ESTALE ? -EIO : err;
        return irq_ops->mask(irq_ctx);
    }
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    if (s->closing)
        return -ENODEV;
    if (s->pci && nv_rs_pci_is_aer_mmio_blocked(s->pci)) {
        s->armed = false;
        s->mask_required = true;
        return -EAGAIN;
    }
    bool was_armed = s->armed;
    bool need_mask = was_armed || s->mask_required;
    if (need_mask) {
        if (!s->context || !s->ops.mask) {
            s->armed = false;
            s->mask_required = true;
            return -EIO;
        }
        int err = s->ops.mask(s->context);
        if (err) {
            if (err == -ESTALE) {
                s->armed = false;
                s->mask_required = true;
                return -EIO;
            }
            if (!was_armed)
                s->armed = false;
            s->mask_required = true;
            return err;
        }
    }
    s->armed = false;
    if (need_mask) {
        int err = s->ops.mask(s->context);
        if (err) {
            if (!was_armed) {
                s->mask_required = true;
                return err;
            }
            s->armed = true;
            if (s->ops.unmask(s->context) != 0) {
                if (s->ops.mask(s->context) == 0) {
                    s->armed = false;
                    if (s->ops.mask(s->context) == 0) {
                        if (s->all_bank_fail_closed) {
                            s->mask_required = true;
                            return -EIO;
                        }
                        s->mask_required = false;
                        return 0;
                    }
                    s->armed = true;
                    if (s->ops.unmask(s->context) != 0) {
                        s->armed = false;
                        s->mask_required = true;
                    }
                } else {
                    s->armed = false;
                    s->mask_required = true;
                }
            }
            return err;
        }
    }
    if (s->all_bank_fail_closed) {
        s->mask_required = true;
        return -EIO;
    }
    s->mask_required = false;
    return 0;
}
int nv_rs_irq_arm(void *ptr) { return nv_rs_irq_arm_with(ptr, NULL, NULL); }
int nv_rs_irq_fail_closed(void *ptr)
{
    if (test_irq_ctl_armed) {
        (void)ptr;
        test_irq_all_bank_fail_closed = true;
        return -EIO;
    }
    if (irq_regs) {
        (void)ptr;
        return -EIO;
    }
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    if (s->closing)
        return -ENODEV;
    s->armed = false;
    s->mask_required = true;
    s->all_bank_fail_closed = true;
    return -EIO;
}

void nv_rs_irq_clear_all_bank_fail_closed(void *ptr)
{
    if (test_irq_ctl_armed) {
        (void)ptr;
        test_irq_all_bank_fail_closed = false;
        return;
    }
    if (irq_regs) {
        (void)ptr;
        return;
    }
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    s->all_bank_fail_closed = false;
}

bool nv_rs_irq_is_all_bank_fail_closed(void *ptr)
{
    if (test_irq_ctl_armed) {
        (void)ptr;
        return test_irq_all_bank_fail_closed;
    }
    if (irq_regs) {
        (void)ptr;
        return false;
    }
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    return s->all_bank_fail_closed;
}

int nv_rs_irq_close_notify(void *ptr, void (*retire)(void *))
{
    if (fixture_gp102_irq_on && ptr == &fixture_gp102_irq_sentinel) {
        fixture_gp102_irq_closes++;
        if (fixture_gp102_irq_ops && fixture_gp102_irq_ops->mask) {
            fixture_gp102_irq_masks++;
            (void)fixture_gp102_irq_ops->mask(fixture_gp102_irq_ctx);
        }
        if (fixture_gp102_irq_close_rc == 0 && retire)
            retire(ptr);
        return fixture_gp102_irq_close_rc;
    }
    int err = nv_rs_irq_quiesce(ptr);
    if (err)
        return err;
    if (irq_regs) {
        irq_ops = NULL;
        irq_ctx = NULL;
        if (retire)
            retire(ptr);
        return 0;
    }
    struct nv_rs_test_irq_slot *s = as_test_irq(ptr);
    s->closing = true;
    if (retire)
        retire(ptr);
    *s = (struct nv_rs_test_irq_slot){ 0 };
    return 0;
}

int nv_rs_irq_close(void *ptr)
{
    return nv_rs_irq_close_notify(ptr, NULL);
}

int nv_rs_irq_close_lost(void *irq)
{
    if (!fixture_gp102_irq_on) {
        fputs("unexpected kernel call: nv_rs_irq_close_lost\n", stderr);
        abort();
    }
    if (irq != &fixture_gp102_irq_sentinel)
        return -EINVAL;
    fixture_gp102_irq_closes_lost++;
    return fixture_gp102_irq_close_rc;
}
UNEXPECTED_KERNEL_CALL(u64, nv_rs_os_cpu_clock, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_map, void *, u64, u64, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_put_tgid, void *)
/* A failing BAR1 window read (`fixture_bar1_read_fails`): `nv_rs_pci_bar1_wc_read64` returns the code while set. */
static int bar1_read_rc;
void fixture_bar1_read_fails(int rc)
{
    bar1_read_rc = rc;
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_pci_bar1_wc_unmap, void *)
UNEXPECTED_KERNEL_CALL(int, nv_rs_pci_bar1_wc_write_sysmem_ptes, void *, u64, const u64 *, u64, u32)
// GSP registers of the 615 status queue fixture (`fixture_gsp_regs(true)`): written values read back, unwritten
// ones read as zero. Off, no register is read and the 580 GSP queue fixture only rings the command doorbell.
#define NV_RS_TEST_GSP_REGS 256u
static bool gsp_regs_on;
/* A PCI handle of the DMA fixture that reaches these registers too; access through any other one aborts. */
static void *gsp_regs_pci;
/* One failing register read (`fixture_gsp_read_fails_nth` / `_once`): after `skip` reads of `offset`, the next read returns `rc`. */
static u64 gsp_read_fail_offset;
static unsigned gsp_read_fail_skip;
static int gsp_read_fail_rc;
void fixture_gsp_read_fails_nth(u64 offset, unsigned skip, int rc)
{
    gsp_read_fail_offset = offset;
    gsp_read_fail_skip = skip;
    gsp_read_fail_rc = rc;
}
void fixture_gsp_read_fails_once(u64 offset, int rc)
{
    fixture_gsp_read_fails_nth(offset, 0, rc);
}
/* The GPU's DMA is revoked right after the next read of this register (`fixture_gsp_read_loses_gpu`). */
static u64 gsp_read_loss_offset;
void fixture_gsp_read_loses_gpu(u64 offset) { gsp_read_loss_offset = offset; }
static bool tlb_inv_stuck;
static bool pmc_en_set_ignored;
void fixture_pmc_en_set_ignored(bool ignored);
void fixture_pmc_en_set_ignored(bool ignored)
{
    pmc_en_set_ignored = ignored;
}
static unsigned gsp_reg_count;
static u64 gsp_reg_offsets[NV_RS_TEST_GSP_REGS];
static u32 gsp_reg_values[NV_RS_TEST_GSP_REGS];
/* Every BAR0 read ('r') and write ('w') of the register fixture and every word written through the BAR1 window ('W',
 * at its window offset), in order, since the fixture was last switched on, and the token of each
 * nv_rs_rmapi_os_free_pages ('f'). Past the end only the count goes on. */
#define NV_RS_TEST_ACCESS_LOG 512u
struct fixture_access {
    u32 kind;
    u64 offset;
    u32 value;
};
static unsigned access_count;
static struct fixture_access access_log[NV_RS_TEST_ACCESS_LOG];
static void log_access(u32 kind, u64 offset, u32 value)
{
    if (access_count < NV_RS_TEST_ACCESS_LOG)
        access_log[access_count] = (struct fixture_access){ kind, offset, value };
    access_count++;
}
unsigned fixture_access_count(void);
unsigned fixture_access_count(void)
{
    return access_count;
}
void fixture_access_reset(void);
void fixture_access_reset(void)
{
    access_count = 0;
}
/* The `i`th access of the log; false past its end. */
bool fixture_access(unsigned i, u32 *kind, u64 *offset, u32 *value);
bool fixture_access(unsigned i, u32 *kind, u64 *offset, u32 *value)
{
    if (i >= access_count || i >= NV_RS_TEST_ACCESS_LOG)
        return false;
    *kind = access_log[i].kind;
    *offset = access_log[i].offset;
    *value = access_log[i].value;
    return true;
}
/*
 * The register fixture's BAR1 window holds what is written to it while `fixture_bar1_store(true)` (zeroed when switched
 * on; off again with the register window). Off, it stores nothing and reads 0. Each call is one entry of the log, as it
 * is one sequence of bus transactions ending in a fence: 'R' a 64-bit read (offset, low word read), 'B' a block read (offset, word count), 'Q' one 64-bit store (offset, low word), 'Z' zeroed
 * 64-bit entries (offset, count), 'F' a 32-bit fill (offset, word count), 'P' video memory PTEs (offset, count); a
 * write of words logs each word ('W', offset, word).
 */
#define NV_RS_TEST_BAR1_STORE (1u << 20)
static bool bar1_store_on;
static uint8_t bar1_store[NV_RS_TEST_BAR1_STORE];
void fixture_bar1_store(bool on);
void fixture_bar1_store(bool on)
{
    bar1_store_on = on;
    if (on)
        memset(bar1_store, 0, sizeof bar1_store);
}
static void bar1_check(const char *name, void *pci, u64 rel_off, u64 bytes)
{
    if (pci || !gsp_regs_on || (bar1_store_on && (rel_off > NV_RS_TEST_BAR1_STORE || bytes > NV_RS_TEST_BAR1_STORE - rel_off))) {
        fprintf(stderr, "unexpected kernel call: %s\n", name);
        abort();
    }
}
static void bar1_put(u64 rel_off, const void *src, u64 bytes)
{
    if (bar1_store_on)
        memcpy(bar1_store + rel_off, src, bytes);
}
static void bar1_get(u64 rel_off, void *dst, u64 bytes)
{
    if (bar1_store_on)
        memcpy(dst, bar1_store + rel_off, bytes);
    else
        memset(dst, 0, bytes);
}
void fixture_gsp_regs(bool on)
{
    gsp_regs_on = on;
    tlb_inv_stuck = false;
    pmc_en_set_ignored = false;
    test_irq_bind_fail_once = 0;
    gsp_reg_count = 0;
    access_count = 0;
    if (!on)
        bar1_store_on = false;
    gsp_regs_pci = NULL;
}
int nv_rs_pci_bar1_wc_read64(void *pci, u64 rel_off, u64 *value)
{
    if (bar1_read_rc)
        return bar1_read_rc;
    bar1_check("nv_rs_pci_bar1_wc_read64", pci, rel_off, 8);
    bar1_get(rel_off, value, 8);
    log_access('R', rel_off, (u32)*value);
    return 0;
}
int nv_rs_pci_bar1_wc_write_words(void *pci, u64 rel_off, const u32 *words, u32 count)
{
    bar1_check("nv_rs_pci_bar1_wc_write_words", pci, rel_off, 4ull * count);
    bar1_put(rel_off, words, 4ull * count);
    for (u32 i = 0; i < count; i++)
        log_access('W', rel_off + 4u * i, words[i]);
    return 0;
}
/* Off the store, a window whose word at offset `o` of the kernel-side area reads `0x5 << 60 | o / 8`: a test of the
 * block read sees the offset, the count and the order of the words it gets. */
int nv_rs_pci_bar1_wc_read_block(void *pci, u64 rel_off, u64 *vals, u32 count)
{
    if (!bar1_store_on) {
        (void)pci;
        for (u32 i = 0; i < count; i++)
            vals[i] = 0x5000000000000000ULL | (rel_off / 8 + i);
        return 0;
    }
    bar1_check("nv_rs_pci_bar1_wc_read_block", pci, rel_off, 8ull * count);
    bar1_get(rel_off, vals, 8ull * count);
    log_access('B', rel_off, count);
    return 0;
}
int nv_rs_pci_bar1_wc_write64(void *pci, u64 rel_off, u64 value)
{
    bar1_check("nv_rs_pci_bar1_wc_write64", pci, rel_off, 8);
    bar1_put(rel_off, &value, 8);
    log_access('Q', rel_off, (u32)value);
    return 0;
}
int nv_rs_pci_bar1_wc_write64_batch(void *pci, u64 rel_off, const u64 *vals, u32 count)
{
    bar1_check("nv_rs_pci_bar1_wc_write64_batch", pci, rel_off, 8ull * count);
    for (u32 i = 0; i < count; i++) {
        bar1_put(rel_off + 8ull * i, &vals[i], 8);
        log_access('Q', rel_off + 8ull * i, (u32)vals[i]);
    }
    return 0;
}
int nv_rs_pci_bar1_wc_zero64_batch(void *pci, u64 rel_off, u32 count)
{
    static const u64 zero;
    bar1_check("nv_rs_pci_bar1_wc_zero64_batch", pci, rel_off, 8ull * count);
    for (u32 i = 0; i < count; i++)
        bar1_put(rel_off + 8ull * i, &zero, 8);
    log_access('Z', rel_off, count);
    return 0;
}
int nv_rs_pci_bar1_wc_fill32(void *pci, u64 rel_off, u32 value, u32 count)
{
    bar1_check("nv_rs_pci_bar1_wc_fill32", pci, rel_off, 4ull * count);
    for (u32 i = 0; i < count; i++)
        bar1_put(rel_off + 4ull * i, &value, 4);
    log_access('F', rel_off, count);
    return 0;
}
/* Zeroes by BAR1 offset, not by the offset in the mapped window: logged only ('C', offset, bytes). From the call after
 * `fixture_bar1_zero_fails_after(n)` on, n calls work and later ones cannot map the window. */
static u32 bar1_zeroes_left = UINT32_MAX;
void fixture_bar1_zero_fails_after(u32 calls) { bar1_zeroes_left = calls; }
int nv_rs_pci_bar1_zero(void *pci, u64 offset, u64 bytes)
{
    if (pci || !gsp_regs_on) {
        fputs("unexpected kernel call: nv_rs_pci_bar1_zero\n", stderr);
        abort();
    }
    if (bar1_zeroes_left == 0)
        return -ENOMEM;
    if (bar1_zeroes_left != UINT32_MAX)
        bar1_zeroes_left--;
    log_access('C', offset, (u32)bytes);
    return 0;
}
int nv_rs_pci_bar1_wc_write_vram_ptes(void *pci, u64 rel_off, u64 phys_start, u64 step_bytes, u64 flags, u32 count)
{
    bar1_check("nv_rs_pci_bar1_wc_write_vram_ptes", pci, rel_off, 8ull * count);
    for (u32 i = 0; i < count; i++) {
        u64 pte = ((phys_start + (u64)i * step_bytes) >> 4) | flags;
        bar1_put(rel_off + 8ull * i, &pte, 8);
    }
    log_access('P', rel_off, count);
    return 0;
}
/* The BAR2 mapping: 'm' with the offset it starts at, 'u' when it goes. */
int nv_rs_pci_bar2_wc_map(void *pci, u64 start, u64 bytes) { (void)pci; log_access('m', start, (u32)bytes); return 0; }
void nv_rs_pci_bar2_wc_unmap(void *pci) { (void)pci; log_access('u', 0, 0); }
/* The uncached BAR2 mapping the probe reads through. Its reads and writes (nv_rs_pci_bar2_read32/write32) are the Rust mock's in rmapi_engine.rs, which asks for the mapping. */
static bool bar2_mapped; /* the test GPU's pci is NULL */
static void *bar2_mapped_pci;
int nv_rs_pci_bar2_map(void *pci, u64 bytes) { (void)bytes; bar2_mapped = true; bar2_mapped_pci = pci; return 0; }
void nv_rs_pci_bar2_unmap(void *pci) { if (bar2_mapped_pci == pci) bar2_mapped = false; }
bool fixture_pci_bar2_mapped(void *pci) { return bar2_mapped && bar2_mapped_pci == pci; }
void fixture_gsp_regs_of(void *pci) { gsp_regs_pci = pci; }
static bool gsp_regs_refuse(void *pci) { return pci && pci != gsp_regs_pci; }
struct nv_rs_pci;
bool nv_rs_pci_is_removed(struct nv_rs_pci *pci);
/* A test's mark for a GPU, which is no adapter: it is never removed. */
static void *gsp_regs_mark;
void fixture_gsp_regs_of_mark(void *mark) { gsp_regs_pci = gsp_regs_mark = mark; }
/* As nv_rs_pci_irq_access of the adapter, which reaches no register of a removed GPU. */
static bool gsp_regs_removed(void *pci) { return pci && pci != gsp_regs_mark && nv_rs_pci_is_removed(pci); }
void fixture_tlb_invalidate_stuck(bool stuck)
{
    tlb_inv_stuck = stuck;
    if (!stuck && gsp_regs_on) {
        for (unsigned i = 0; i < gsp_reg_count; i++) {
            if (gsp_reg_offsets[i] == 0x00b830b0u)
                gsp_reg_values[i] &= ~(1u << 31);
        }
    }
}
/* Whether the register at `offset` was read or written since the window was last switched on. */
bool fixture_gsp_reg_touched(u64 offset);
bool fixture_gsp_reg_touched(u64 offset)
{
    for (unsigned i = 0; i < gsp_reg_count; i++)
        if (gsp_reg_offsets[i] == offset)
            return true;
    return false;
}
static u32 *gsp_reg(u64 offset)
{
    for (unsigned i = 0; i < gsp_reg_count; i++)
        if (gsp_reg_offsets[i] == offset)
            return &gsp_reg_values[i];
    if (gsp_reg_count == NV_RS_TEST_GSP_REGS)
        abort();
    gsp_reg_offsets[gsp_reg_count] = offset;
    gsp_reg_values[gsp_reg_count] = 0;
    return &gsp_reg_values[gsp_reg_count++];
}
int nv_rs_ga10x_bar0_fill32(void *pci, u64 offset, u32 value, u32 count)
{
    (void)offset;
    (void)value;
    (void)count;
    if (pci || !gsp_regs_on) {
        fputs("unexpected kernel call: nv_rs_ga10x_bar0_fill32\n", stderr);
        abort();
    }
    return 0;
}
int nv_rs_pci_read32_irq(void *pci, u64 offset, u32 *value)
{
    if (irq_regs)
        return irq_regs(pci, offset, value, false);
    if (gsp_regs_refuse(pci) || !gsp_regs_on) {
        fputs("unexpected kernel call: nv_rs_pci_read32_irq\n", stderr);
        abort();
    }
    if (gsp_regs_removed(pci))
        return -ENODEV;
    if (gsp_read_fail_rc && offset == gsp_read_fail_offset) {
        if (gsp_read_fail_skip) {
            gsp_read_fail_skip--;
        } else {
            int rc = gsp_read_fail_rc;
            gsp_read_fail_rc = 0;
            return rc;
        }
    }
    *value = *gsp_reg(offset);
    log_access('r', offset, *value);
    if (gsp_read_loss_offset && offset == gsp_read_loss_offset) {
        gsp_read_loss_offset = 0;
        fixture_suspend_dma_revoke(true);
    }
    return 0;
}
/* The VF invalidate lock (pci_adapter.c): the unit tests run one thread on a fake adapter. */
void nv_rs_pci_mmu_invalidate_lock(void *pci)
{
    (void)pci;
}
void nv_rs_pci_mmu_invalidate_unlock(void *pci)
{
    (void)pci;
}
int nv_rs_pci_check_bar0_write32(void *pci, u64 offset)
{
    (void)pci;
    if (offset & 3)
        return -EINVAL;
    if (offset > 0x0fffffffu)
        return -ERANGE;
    return 0;
}
int nv_rs_pci_write32_irq_after(void *pci, u64 offset, u32 value,
                                void (*before_write)(void *), void *ctx)
{
    if (irq_regs) {
        /* fixture_irq_regs models register writes without a separate authorization step;
         * callers with a before_write callback must use gsp_regs_on so callback ordering
         * (after authorization, before write) matches production. */
        if (before_write)
            abort();
        return irq_regs(pci, offset, &value, true);
    }
    if (gsp_regs_refuse(pci))
        abort();
    if (gsp_regs_removed(pci))
        return -ENODEV;
    if (gsp_regs_on) {
        if (before_write)
            before_write(ctx);
        log_access('w', offset, value);
        /* The fixture's FB flush, L2 dirty flush, L2 system-memory invalidate and TLB invalidate finish at once. */
        if (offset == 0x00070000u || offset == 0x00070010u || offset == 0x00b80f00u)
            value = 0;
        else if (offset == 0x00b830b0u && !tlb_inv_stuck)
            value &= ~(1u << 31);
        else if (offset == 0x00000160u && !pmc_en_set_ignored)
            *gsp_reg(0x00000140u) |= value;
        else if (offset == 0x00000164u && !pmc_en_set_ignored)
            *gsp_reg(0x00000144u) |= value;
        else if (offset == 0x00000180u)
            *gsp_reg(0x00000140u) &= ~value;
        else if (offset == 0x00000184u)
            *gsp_reg(0x00000144u) &= ~value;
        *gsp_reg(offset) = value;
        return 0;
    }
    if (offset != 0x110c00 || value)
        abort();
    if (before_write)
        before_write(ctx);
    return 0;
}
int nv_rs_pci_write32_irq(void *pci, u64 offset, u32 value)
{
    return nv_rs_pci_write32_irq_after(pci, offset, value, NULL, NULL);
}
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_abandon_pages, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_acquire_cap, u32, int, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_engine_events_now, void)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_add_context, int, u32, u64, u64, u32, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_pages, u64, u64, bool, u32, u64 *)
static _Thread_local u64 fixture_gtt_page;
void fixture_set_gtt_page(u64 page) { fixture_gtt_page = page; }
u32 nv_rs_rmapi_os_alloc_gtt(u32, u64 count, u64 *token)
{
    if (!fixture_gtt_page || !count) {
        fputs("unexpected kernel call: nv_rs_rmapi_os_alloc_gtt\n", stderr);
        abort();
    }
    *token = fixture_gtt_page;
    return 0;
}
static _Thread_local bool gtt_evict;
void fixture_gtt_evict(bool on);
void fixture_gtt_evict(bool on) { gtt_evict = on; }
bool nv_rs_rmapi_gtt_evict_enabled(void) { return gtt_evict; }
static _Thread_local bool evict_mapped;
void fixture_evict_mapped(bool on);
void fixture_evict_mapped(bool on) { evict_mapped = on; }
bool nv_rs_rmapi_evict_mapped_enabled(void) { return evict_mapped; }
void nv_rs_rmapi_hold_out(u32 tgid);
static _Thread_local u32 held_out;
void nv_rs_rmapi_hold_out(u32 tgid) { held_out = tgid; }
u32 fixture_held_out(void);
u32 fixture_held_out(void) { return held_out; }
static _Thread_local bool lock_park;
void fixture_lock_park(bool on);
void fixture_lock_park(bool on) { lock_park = on; }
bool nv_rs_rmapi_lock_park_enabled(void) { return lock_park; }
bool nv_rs_uvm_trylock(void) { return true; }
void nv_rs_uvm_unlock(void) {}
void nv_rs_uvm_lock_both(void) {}
void nv_rs_uvm_unlock_both(void) {}
bool nv_rs_rmapi_gtt_coherent(u32, u64 token)
{
    return fixture_gtt_page && token == fixture_gtt_page;
}
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_alloc_rusd, u32, u64, u64 *, u64 *)
/* Pages given back through nv_rs_rmapi_os_free_pages, counted for the release tests. */
static unsigned long freed_page_calls;
void nv_rs_rmapi_os_free_pages(u64 pages)
{
    log_access('f', pages, 0);
    freed_page_calls++;
}
unsigned long fixture_freed_pages(void);
unsigned long fixture_freed_pages(void)
{
    return freed_page_calls;
}
UNEXPECTED_KERNEL_CALL(u64, nv_rs_rmapi_os_kernel_address, u64)
static u32 shared_sem_cmpxchg_bytes(const char *name, u64 token, u64 offset,
                                    const void *expected, const void *desired,
                                    void *prev, size_t width)
{
    if (!shared_sem_matches(token)) {
        fprintf(stderr, "unexpected kernel call: %s\n", name);
        abort();
    }
    if (shared_sem_cmpxchg_busy > 0) {
        shared_sem_cmpxchg_busy--;
        return 0x03;
    }
    if (!shared_sem_range_ok(offset, width))
        return 0x1f;
    memcpy(prev, shared_sem_mem + (size_t)offset, width);
    if (memcmp(prev, expected, width) == 0) {
        memcpy(shared_sem_mem + (size_t)offset, desired, width);
        if (shared_sem_adv_armed) {
            shared_sem_adv_armed = false;
            nv_rs_test_shared_sem_write_u64(shared_sem_adv_off, shared_sem_adv_val);
        }
    }
    return 0;
}
u32 nv_rs_rmapi_os_kernel_cmpxchg_u32(u32 gpu, u64 token, u64 offset, u32 expected, u32 desired, u32 *prev)
{
    (void)gpu;
    return shared_sem_cmpxchg_bytes("nv_rs_rmapi_os_kernel_cmpxchg_u32", token, offset,
                                    &expected, &desired, prev, sizeof(u32));
}
u32 nv_rs_rmapi_os_kernel_cmpxchg_u64(u32 gpu, u64 token, u64 offset, u64 expected, u64 desired, u64 *prev)
{
    (void)gpu;
    return shared_sem_cmpxchg_bytes("nv_rs_rmapi_os_kernel_cmpxchg_u64", token, offset,
                                    &expected, &desired, prev, sizeof(u64));
}
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map, u64, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_register, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_va, u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_map_video, u32, u64, u64, u64 *)
u32 nv_rs_rmapi_os_kernel_read(u32 gpu, u64 token, u64 offset, uint8_t *out, size_t len)
{
    (void)gpu;
    if (!shared_sem_matches(token)) {
        fputs("unexpected kernel call: nv_rs_rmapi_os_kernel_read\n", stderr);
        abort();
    }
    return shared_sem_read_bytes(offset, out, len);
}
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_read_u64, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_io, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_kernel_unmap_video, u64)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_kernel_video_phys, u32, u64, u64, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_lock_user_pages, u64, u64, bool, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_doorbell, u32, u64, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_pascal_userd, u32, u64, u64, int, u64, u32, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_register, u32, u64, u64, bool, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video, u32, u64, u64, int, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video_dyn, u32, const struct nv_rs_extent *, size_t, bool, u64, int, u64 *)
UNEXPECTED_KERNEL_CALL(u32, nv_rs_rmapi_os_map_video_scatter, u32, u64, const struct nv_rs_extent *, size_t, int, u64 *, u64 *)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_os_revoke_bar1_cookie, u32, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_dyn_bar1_ready, u32, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_bar1_static_ready, u32, u64)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_bar1_static_clear, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_note_kernel_status, u32, u32, u32)
UNEXPECTED_KERNEL_CALL(bool, nv_rs_rmapi_dyn_bar1_is_live, u32)
UNEXPECTED_KERNEL_CALL(void, nv_rs_rmapi_drop_revoked_dmabuf_pins, u32)
UNEXPECTED_KERNEL_CALL(int, nv_rs_rmapi_os_acquire_kms_pages, u64, u64, void **, u32 *, u32 *, u64 *)
