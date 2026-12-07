// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;

static void begin(const char *name)
{
    printf("P4_CONTEXT_BEGIN %s\n", name);
    fflush(stdout);
}

static CUresult end(const char *name, CUresult result)
{
    printf("P4_CONTEXT_END %s rc=%d\n", name, result);
    fflush(stdout);
    return result;
}

#define CALL(name, expression) do { \
    const char *label = name; \
    begin(label); \
    if (end(label, (expression)) != 0) return 1; \
} while (0)

int main(int argc, char **argv)
{
    if (argc != 2 || strlen(argv[1]) != 12) {
        fprintf(stderr, "usage: %s <guest PCI BDF>\n", argv[0]);
        return 2;
    }

    begin("libcuda.dlopen");
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (end("libcuda.dlopen", lib ? 0 : -1) != 0) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }

    CUresult (*init)(unsigned) = dlsym(lib, "cuInit");
    CUresult (*device_by_bdf)(CUdevice *, const char *) = dlsym(lib, "cuDeviceGetByPCIBusId");
    CUresult (*device_bdf)(char *, int, CUdevice) = dlsym(lib, "cuDeviceGetPCIBusId");
    CUresult (*create)(CUcontext *, unsigned, CUdevice) = dlsym(lib, "cuCtxCreate_v2");
    CUresult (*destroy)(CUcontext) = dlsym(lib, "cuCtxDestroy_v2");
    if (!init || !device_by_bdf || !device_bdf || !create || !destroy) {
        fprintf(stderr, "Required CUDA driver symbols are missing\n");
        return 1;
    }

    CALL("cuInit", init(0));

    CUdevice device = -1;
    char observed[32] = {0};
    CALL("cuDeviceGetByPCIBusId", device_by_bdf(&device, argv[1]));
    CALL("cuDeviceGetPCIBusId", device_bdf(observed, sizeof(observed), device));
    if (!memchr(observed, 0, sizeof(observed)) || strcasecmp(argv[1], observed) != 0) {
        fprintf(stderr, "CUDA PCI target mismatch (requested %s, returned %.31s)\n", argv[1], observed);
        return 1;
    }
    printf("P4_CONTEXT_TARGET bdf=%s ordinal=%d\n", observed, device);
    fflush(stdout);

    CUcontext context = NULL;
    CALL("cuCtxCreate_v2", create(&context, 0, device));
    CALL("cuCtxDestroy_v2", destroy(context));
    return 0;
}
