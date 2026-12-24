/*
 * NeuroRuntime CUDA interop shim.
 *
 * Resolves the CUDA driver API at runtime (nvcuda.dll on Windows,
 * libcuda.so.1 elsewhere) so the runtime builds and runs even when no CUDA
 * toolkit is installed. No link-time CUDA dependency is required.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE nr_lib;
static nr_lib nr_lib_open(const char* name) { return LoadLibraryA(name); }
static void* nr_lib_sym(nr_lib h, const char* name) {
    return (void*)GetProcAddress(h, name);
}
#else
#include <dlfcn.h>
typedef void* nr_lib;
static nr_lib nr_lib_open(const char* name) { return dlopen(name, RTLD_NOW); }
static void* nr_lib_sym(nr_lib h, const char* name) { return dlsym(h, name); }
#endif

typedef int (*nr_cu_init_fn)(unsigned int);
typedef int (*nr_cu_device_get_count_fn)(int*);
typedef int (*nr_cu_device_get_name_fn)(char*, int, int);
typedef int (*nr_cu_driver_get_version_fn)(int*);

/*
 * Probes the CUDA driver.
 *
 * Writes the first device name into `name_out` (NUL terminated, truncated to
 * `cap` bytes) and the driver version (e.g. 13030 for CUDA 13.3) into
 * `driver_version`, then returns the device count or a negative error code:
 *   -1 driver library not found, -2 missing entry point,
 *   -3 cuInit failed, -4 cuDeviceGetCount failed.
 */
int32_t nr_cuda_probe(char* name_out, size_t cap, int32_t* driver_version) {
    nr_lib h = nr_lib_open("nvcuda.dll");
    if (!h) {
        h = nr_lib_open("libcuda.so.1");
    }
    if (!h) {
        return -1;
    }
    nr_cu_init_fn init = (nr_cu_init_fn)nr_lib_sym(h, "cuInit");
    nr_cu_device_get_count_fn count = (nr_cu_device_get_count_fn)nr_lib_sym(h, "cuDeviceGetCount");
    nr_cu_device_get_name_fn name = (nr_cu_device_get_name_fn)nr_lib_sym(h, "cuDeviceGetName");
    nr_cu_driver_get_version_fn version = (nr_cu_driver_get_version_fn)nr_lib_sym(h, "cuDriverGetVersion");
    if (!init || !count || !name) {
        return -2;
    }
    if (init(0u) != 0) {
        return -3;
    }
    if (driver_version && version) {
        int v = 0;
        if (version(&v) == 0) {
            *driver_version = (int32_t)v;
        }
    }
    int n = 0;
    if (count(&n) != 0) {
        return -4;
    }
    if (n > 0 && name_out && cap > 0) {
        char tmp[256];
        tmp[0] = 0;
        if (name(tmp, 256, 0) == 0) {
            size_t len = strlen(tmp);
            if (len >= cap) {
                len = cap - 1;
            }
            memcpy(name_out, tmp, len);
            name_out[len] = 0;
        }
    }
    return (int32_t)n;
}
