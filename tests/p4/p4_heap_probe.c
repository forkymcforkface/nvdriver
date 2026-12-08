/* Read the Tesla P4 RM framebuffer heap counters in an isolated one-GPU guest.
 * The RM allocation/control ABI is shared with tools/stock_uvm_register_probe.c.
 */
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define RM_ALLOC 0x2b
#define RM_CONTROL 0x2a
#define GPU_GET_ATTACHED_IDS 0x201
#define GPU_GET_ID_INFO_V2 0x205
#define GPU_GET_PCI_INFO 0x21b
#define SUBDEV_BUS_GET_PCI_INFO 0x20801801
#define SUBDEV_FB_GET_INFO_V2 0x20801303
#define NV_MAX_DEVICES 32
#define NV_FB_INFO_MAX 128

struct rm_alloc {
    uint32_t root, parent, handle, class;
    uint64_t params;
    uint32_t size, status;
};

struct rm_control {
    uint32_t root, handle, command, flags;
    uint64_t params;
    uint32_t size, status;
};

struct gpu_pci {
    uint32_t id, domain;
    uint16_t bus, slot;
};

struct gpu_instance {
    uint32_t id, flags, device, subdevice, sli, board, instance;
    int32_t numa;
};

struct device_alloc {
    uint32_t instance, share, target_client, target_device, flags, pad;
    uint64_t va_size, va_start_internal, va_limit_internal;
    uint32_t va_mode, pad2;
};

struct fb_info {
    uint32_t count;
    struct { uint32_t index, value; } entries[NV_FB_INFO_MAX];
};

_Static_assert(sizeof(struct rm_alloc) == 32, "RM allocation ABI");
_Static_assert(sizeof(struct rm_control) == 32, "RM control ABI");
_Static_assert(sizeof(struct gpu_instance) == 32, "GPU instance ABI");
_Static_assert(sizeof(struct gpu_pci) == 12, "GPU PCI ABI");
_Static_assert(sizeof(struct device_alloc) == 56, "device allocation ABI");
_Static_assert(sizeof(struct fb_info) == 1028, "framebuffer info ABI");

static int alloc(int fd, uint32_t root, uint32_t parent, uint32_t *handle,
                 uint32_t class, void *params, uint32_t size)
{
    struct rm_alloc req = {
        .root = root, .parent = parent, .handle = *handle, .class = class,
        .params = (uintptr_t)params, .size = size, .status = UINT32_MAX,
    };
    int rc = ioctl(fd, _IOWR('F', RM_ALLOC, struct rm_alloc), &req);
    if (rc || req.status || !req.handle) {
        fprintf(stderr, "RM alloc class=%#x rc=%d errno=%d status=%#x\n",
                class, rc, rc < 0 ? errno : 0, req.status);
        return -1;
    }
    *handle = req.handle;
    return 0;
}

static int control(int fd, uint32_t root, uint32_t object, uint32_t command,
                   void *params, uint32_t size)
{
    struct rm_control req = {
        .root = root, .handle = object, .command = command,
        .params = (uintptr_t)params, .size = size, .status = UINT32_MAX,
    };
    int rc = ioctl(fd, _IOWR('F', RM_CONTROL, struct rm_control), &req);
    if (rc || req.status) {
        fprintf(stderr, "RM control command=%#x rc=%d errno=%d status=%#x\n",
                command, rc, rc < 0 ? errno : 0, req.status);
        return -1;
    }
    return 0;
}

static int query(int ctl, unsigned domain, unsigned bus, unsigned slot)
{
    const uint32_t indices[] = { 0x08, 0x09, 0x10, 0x11, 0x12, 0x13, 0x16 };
    const char *const names[] = {
        "ram_kib", "heap_kib", "fb_tax_kib", "heap_base_kib",
        "largest_free_kib", "largest_free_base_kib", "heap_free_kib",
    };
    uint32_t root = 0, device = 0x80000001, subdevice = 0x20800001;
    uint32_t ids[NV_MAX_DEVICES];
    memset(ids, 0xff, sizeof(ids));
    if (alloc(ctl, 0, 0, &root, 0x41, NULL, 0) ||
        control(ctl, root, root, GPU_GET_ATTACHED_IDS, ids, sizeof(ids)))
        return 1;
    if (ids[0] == UINT32_MAX || ids[1] != UINT32_MAX) {
        fputs("Expected exactly one attached GPU in the guest\n", stderr);
        return 1;
    }

    struct gpu_pci pci = { .id = ids[0], .domain = UINT32_MAX,
                           .bus = UINT16_MAX, .slot = UINT16_MAX };
    struct gpu_instance instance = { .id = ids[0] };
    if (control(ctl, root, root, GPU_GET_PCI_INFO, &pci, sizeof(pci)) ||
        control(ctl, root, root, GPU_GET_ID_INFO_V2, &instance, sizeof(instance)))
        return 1;
    if (pci.id != ids[0] || instance.id != ids[0] ||
        pci.domain != domain || pci.bus != bus || pci.slot != slot) {
        fprintf(stderr, "Unexpected RM GPU %#x at %04x:%02x:%02x.0\n",
                pci.id, pci.domain, pci.bus, pci.slot);
        return 1;
    }

    struct device_alloc dev_params = { .instance = instance.device };
    uint32_t subdev_params = instance.subdevice;
    uint32_t pci_words[4] = { 0 };
    if (alloc(ctl, root, root, &device, 0x0080, &dev_params, sizeof(dev_params)) ||
        alloc(ctl, root, device, &subdevice, 0x2080, &subdev_params, sizeof(subdev_params)) ||
        control(ctl, root, subdevice, SUBDEV_BUS_GET_PCI_INFO, pci_words, sizeof(pci_words)))
        return 1;
    if (pci_words[0] != 0x1bb310de) {
        fprintf(stderr, "Expected Tesla P4 PCI ID, got %#x\n", pci_words[0]);
        return 1;
    }

    struct fb_info info = { .count = sizeof(indices) / sizeof(indices[0]) };
    const uint32_t count = info.count;
    for (uint32_t i = 0; i < count; ++i) {
        info.entries[i].index = indices[i];
        info.entries[i].value = UINT32_MAX;
    }
    if (control(ctl, root, subdevice, SUBDEV_FB_GET_INFO_V2, &info, sizeof(info)))
        return 1;
    if (info.count != count) {
        fputs("Unexpected framebuffer info count\n", stderr);
        return 1;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (info.entries[i].index != indices[i] || info.entries[i].value == UINT32_MAX) {
            fprintf(stderr, "Missing framebuffer info index %#x\n", indices[i]);
            return 1;
        }
    }

    printf("{\"pci_bdf\":\"%04x:%02x:%02x.0\",\"gpu_id\":%" PRIu32,
           domain, bus, slot, ids[0]);
    for (uint32_t i = 0; i < count; ++i)
        printf(",\"%s\":%" PRIu32, names[i], info.entries[i].value);
    puts("}");
    return 0;
}

int main(int argc, char **argv)
{
    unsigned domain, bus, slot;
    char expected[13];
    if (argc != 2 ||
        sscanf(argv[1], "%4x:%2x:%2x", &domain, &bus, &slot) != 3 ||
        slot > 31 ||
        snprintf(expected, sizeof(expected), "%04x:%02x:%02x.0", domain, bus, slot) != 12 ||
        strcmp(argv[1], expected)) {
        fprintf(stderr, "usage: %s <guest PCI domain:bus:slot.0>\n", argv[0]);
        return 2;
    }

    int ctl = open("/dev/nvidiactl", O_RDWR);
    if (ctl < 0) {
        perror("open /dev/nvidiactl");
        return 1;
    }
    int gpu = open("/dev/nvidia0", O_RDWR);
    if (gpu < 0) {
        perror("open /dev/nvidia0");
        close(ctl);
        return 1;
    }
    int rc = query(ctl, domain, bus, slot);
    /* Closing the RM control file tears down this probe's private client. */
    close(ctl);
    close(gpu);
    return rc;
}
