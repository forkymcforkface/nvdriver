/* Shared declarations for tests/kernel-unit/ffi_*.c host mock shards. */
#ifndef NV_RS_KERNEL_UNIT_FFI_INTERNAL_H
#define NV_RS_KERNEL_UNIT_FFI_INTERNAL_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "linux/types.h"

#define UNEXPECTED_KERNEL_CALL(result, name, ...) \
    result name(__VA_ARGS__) \
    { \
        fputs("unexpected kernel call: " #name "\n", stderr); \
        abort(); \
    }

struct nv_rs_irq_ops {
    int (*mask)(void *context);
    int (*unmask)(void *context);
    unsigned int (*top)(void *context, unsigned int vector);
    void (*thread)(void *context, unsigned int vector);
};

struct nv_rs_test_irq_slot {
    bool allocated;
    bool armed;
    bool mask_required;
    bool all_bank_fail_closed;
    bool closing;
    struct nv_rs_irq_ops ops;
    void *context;
    void *pci;
};

typedef int (*fixture_irq_regs_fn)(void *pci, u64 offset, u32 *value, bool write);

extern pthread_mutex_t gp100_events_lock;
extern fixture_irq_regs_fn irq_regs;
extern u32 test_uvm_freed_count;
extern bool test_gr_reset_in_flight;
extern bool test_link_caps_armed;
extern _Thread_local uint8_t shared_sem_mem[256];
extern _Thread_local u32 shared_sem_cmpxchg_busy;
extern _Thread_local bool shared_sem_adv_armed;
extern _Thread_local u64 shared_sem_adv_off;
extern _Thread_local u64 shared_sem_adv_val;

struct nv_rs_test_irq_slot *as_test_irq(void *ptr);
void *nv_rs_test_irq_alloc(void);
size_t nv_rs_irq_top_lock(void *ptr);
void nv_rs_irq_top_unlock(void *ptr, size_t flags);
void fixture_clock_advance(u64 ns);
void fixture_suspend_dma_revoke(bool revoked);
bool shared_sem_matches(u64 token);
bool shared_sem_range_ok(u64 offset, size_t width);
u32 shared_sem_read_bytes(u64 offset, void *out, size_t length);
void nv_rs_test_shared_sem_write_u64(u64 offset, u64 value);

#endif
