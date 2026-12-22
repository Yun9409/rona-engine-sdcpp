#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="${1:-dist/arm64-v8a}"
mkdir -p "$OUT_DIR"

mkdir -p /tmp/native-build "$OUT_DIR"
# Build direct Android dlopen/dlsym static OpenCL wrapper (/tmp/sd-ocl-sdk/lib/libOpenCL.a)
# Why: Khronos desktop OpenCL-ICD-Loader requires clIcdGetPlatformIDsKHR + KHRicdVendorDispatch structs,
# which Qualcomm Android's /vendor/lib64/libOpenCL.so wrapper often omits (exporting clGetPlatformIDs directly),
# causing silent 0-platform failure and fallback to slow Vulkan. Direct dlopen/dlsym binds /vendor/lib64/libOpenCL.so
# 1:1 like DT_NEEDED while keeping zero hard ELF dependency on non-OpenCL devices.
echo "Building direct Android dlopen OpenCL wrapper (libOpenCL.a) for stable-diffusion.cpp..."
rm -rf /tmp/sd-ocl-sdk /tmp/sd-opencl-headers-src
mkdir -p /tmp/sd-ocl-sdk/include /tmp/sd-ocl-sdk/lib /tmp/sd-ocl-sdk/src
if [ -d /tmp/ocl-sdk/include/CL ]; then
  cp -r /tmp/ocl-sdk/include/CL /tmp/sd-ocl-sdk/include/
else
  git clone --depth 1 https://github.com/KhronosGroup/OpenCL-Headers.git /tmp/sd-opencl-headers-src
  cp -r /tmp/sd-opencl-headers-src/CL /tmp/sd-ocl-sdk/include/
  rm -rf /tmp/sd-opencl-headers-src
fi
cat > /tmp/sd-ocl-sdk/src/kora_opencl_android.c << 'KORA_OCL_STUB_EOF'
#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_1_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_2_0_APIS
#include <CL/cl.h>
#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef CL_PLATFORM_NOT_FOUND_KHR
#define CL_PLATFORM_NOT_FOUND_KHR -1001
#endif

static pthread_once_t g_kora_ocl_once = PTHREAD_ONCE_INIT;
static void * g_kora_ocl_handle = NULL;
typedef void * (*pfn_kora_load_ptr)(const char *);
static pfn_kora_load_ptr g_kora_load_ptr = NULL;

#define KORA_DECL_FP(name) static __typeof__(name) * fp_##name = NULL
KORA_DECL_FP(clGetPlatformIDs);
KORA_DECL_FP(clGetPlatformInfo);
KORA_DECL_FP(clGetDeviceIDs);
KORA_DECL_FP(clGetDeviceInfo);
KORA_DECL_FP(clCreateContext);
KORA_DECL_FP(clRetainContext);
KORA_DECL_FP(clReleaseContext);
KORA_DECL_FP(clCreateCommandQueue);
KORA_DECL_FP(clRetainCommandQueue);
KORA_DECL_FP(clReleaseCommandQueue);
KORA_DECL_FP(clCreateBuffer);
KORA_DECL_FP(clCreateBufferWithProperties);
KORA_DECL_FP(clCreateSubBuffer);
KORA_DECL_FP(clCreateImage);
KORA_DECL_FP(clRetainMemObject);
KORA_DECL_FP(clReleaseMemObject);
KORA_DECL_FP(clCreateProgramWithSource);
KORA_DECL_FP(clCreateProgramWithBinary);
KORA_DECL_FP(clBuildProgram);
KORA_DECL_FP(clGetProgramInfo);
KORA_DECL_FP(clGetProgramBuildInfo);
KORA_DECL_FP(clRetainProgram);
KORA_DECL_FP(clReleaseProgram);
KORA_DECL_FP(clCreateKernel);
KORA_DECL_FP(clRetainKernel);
KORA_DECL_FP(clReleaseKernel);
KORA_DECL_FP(clSetKernelArg);
KORA_DECL_FP(clGetKernelInfo);
KORA_DECL_FP(clGetKernelWorkGroupInfo);
KORA_DECL_FP(clGetKernelSubGroupInfo);
KORA_DECL_FP(clEnqueueNDRangeKernel);
KORA_DECL_FP(clEnqueueReadBuffer);
KORA_DECL_FP(clEnqueueWriteBuffer);
KORA_DECL_FP(clEnqueueCopyBuffer);
KORA_DECL_FP(clEnqueueFillBuffer);
KORA_DECL_FP(clEnqueueMapBuffer);
KORA_DECL_FP(clEnqueueUnmapMemObject);
KORA_DECL_FP(clEnqueueMarkerWithWaitList);
KORA_DECL_FP(clEnqueueBarrierWithWaitList);
KORA_DECL_FP(clWaitForEvents);
KORA_DECL_FP(clGetEventProfilingInfo);
KORA_DECL_FP(clRetainEvent);
KORA_DECL_FP(clReleaseEvent);
KORA_DECL_FP(clFlush);
KORA_DECL_FP(clFinish);
KORA_DECL_FP(clGetExtensionFunctionAddress);
KORA_DECL_FP(clGetExtensionFunctionAddressForPlatform);

static void * kora_resolve_sym(void * h, pfn_kora_load_ptr loader, const char * name) {
    void * s = dlsym(h, name);
    if (!s && loader) {
        s = loader(name);
    }
    return s;
}

typedef void * (*pfn_android_load_sphal_library)(const char *, int);

static void * kora_try_sphal_dlopen(const char * path) {
    static int vndk_probed = 0;
    static pfn_android_load_sphal_library fn_sphal = NULL;
    if (!vndk_probed) {
        vndk_probed = 1;
        void * vndk = dlopen("libvndksupport.so", RTLD_NOW | RTLD_LOCAL);
        if (!vndk) {
            vndk = dlopen("/system/lib64/libvndksupport.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (vndk) {
            fn_sphal = (pfn_android_load_sphal_library) dlsym(vndk, "android_load_sphal_library");
        }
    }
    if (!fn_sphal || !path || !path[0]) {
        return NULL;
    }
    void * h = fn_sphal(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char * slash = strrchr(path, '/');
        if (slash && slash[1]) {
            h = fn_sphal(slash + 1, RTLD_NOW | RTLD_LOCAL);
        }
    }
    return h;
}

static void kora_preload_vendor_opencl_deps(void) {
    static int preloaded = 0;
    if (preloaded) return;
    preloaded = 1;
    // Never preload libc.so / libc++.so / libvulkan.so; only preload vendor-exclusive Adreno OpenCL support libs
    const char * deps[] = {
        "/vendor/lib64/libadreno_utils.so",
        "/vendor/lib64/libgsl.so",
        "/vendor/lib64/libllvm-qcom.so",
        "/vendor/lib64/libCB.so",
        "/vendor/lib64/libOpenCL_adreno.so"
    };
    for (size_t i = 0; i < sizeof(deps) / sizeof(deps[0]); ++i) {
        if (access(deps[i], F_OK) == 0) {
            void * dh = dlopen(deps[i], RTLD_NOW | RTLD_GLOBAL);
            if (!dh) {
                (void) kora_try_sphal_dlopen(deps[i]);
            }
        }
    }
}

static int kora_stage_resolved_system_icd_dir(char * out_dir, size_t out_sz) {
    const char * sys_icd_dirs[] = {
        "/vendor/etc/khronos/opencl/vendors",
        "/system/vendor/etc/khronos/opencl/vendors",
        "/vendor/etc/opencl/vendors",
        "/system/vendor/etc/opencl/vendors"
    };
    const char * stage_dir = "./kora_resolved_icd";
    mkdir(stage_dir, 0700);
    int written = 0;
    for (size_t d = 0; d < sizeof(sys_icd_dirs) / sizeof(sys_icd_dirs[0]); ++d) {
        DIR * dir = opendir(sys_icd_dirs[d]);
        if (!dir) continue;
        struct dirent * ent;
        while ((ent = readdir(dir)) != NULL) {
            const char * nm = ent->d_name;
            size_t nlen = strlen(nm);
            if (nlen < 5 || strcmp(nm + nlen - 4, ".icd") != 0) continue;
            char src_path[512];
            snprintf(src_path, sizeof(src_path), "%s/%s", sys_icd_dirs[d], nm);
            FILE * fp = fopen(src_path, "r");
            if (!fp) continue;
            char line[384];
            if (fgets(line, sizeof(line), fp)) {
                fclose(fp);
                size_t l = strlen(line);
                while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r' || line[l - 1] == ' ' || line[l - 1] == '\t')) {
                    line[--l] = '\0';
                }
                // Prevent self-recursion into libOpenCL.so ICD loader wrapper
                if (l == 0 || strcmp(line, "libOpenCL.so") == 0
                        || (l >= 13 && strcmp(line + l - 13, "/libOpenCL.so") == 0)) {
                    continue;
                }
                char resolved[448];
                resolved[0] = '\0';
                if (line[0] == '/') {
                    if (access(line, F_OK) == 0) {
                        snprintf(resolved, sizeof(resolved), "%s", line);
                    }
                } else {
                    char cand1[448];
                    char cand2[448];
                    snprintf(cand1, sizeof(cand1), "/vendor/lib64/%s", line);
                    snprintf(cand2, sizeof(cand2), "/system/vendor/lib64/%s", line);
                    if (access(cand1, F_OK) == 0) {
                        snprintf(resolved, sizeof(resolved), "%s", cand1);
                    } else if (access(cand2, F_OK) == 0) {
                        snprintf(resolved, sizeof(resolved), "%s", cand2);
                    }
                }
                if (resolved[0]) {
                    char dst_path[512];
                    snprintf(dst_path, sizeof(dst_path), "%s/kora_%d_%s", stage_dir, written, nm);
                    FILE * out = fopen(dst_path, "w");
                    if (out) {
                        fprintf(out, "%s\n", resolved);
                        fclose(out);
                        written++;
                    }
                }
            } else {
                fclose(fp);
            }
        }
        closedir(dir);
        if (written > 0) break;
    }
    if (written > 0) {
        snprintf(out_dir, out_sz, "%s", stage_dir);
    }
    return written;
}

static void kora_ocl_init_once(void) {
    const char * dis = getenv("KORA_OPENCL_DISABLE");
    if (dis && dis[0] == '1') {
        return;
    }
    // Clear OCL_ICD_VENDORS so Qualcomm/Android's /vendor/lib64/libOpenCL.so ICD loader
    // uses /vendor/etc/khronos/opencl/vendors/*.icd instead of recursively loading itself.
    unsetenv("OCL_ICD_VENDORS");

    const char * env_lib = getenv("KORA_OPENCL_LIB");
    const char * candidates[] = {
        (env_lib && env_lib[0]) ? env_lib : NULL,
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "/system/lib64/libOpenCL.so",
        "/vendor/lib64/libOpenCL_adreno.so",
        "/system/vendor/lib64/libOpenCL_adreno.so",
        "/vendor/lib64/libCB.so",
        "/system/vendor/lib64/libCB.so",
        "/vendor/lib64/libOpenCL-pixel.so",
        "/vendor/lib64/egl/libGLES_mali.so",
        "/vendor/lib64/libPVROCL.so",
        "libOpenCL.so"
    };
    char last_err[512];
    last_err[0] = '\0';
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        const char * path = candidates[i];
        if (!path || !path[0]) continue;
        int dup = 0;
        for (size_t k = 0; k < i; ++k) {
            if (candidates[k] && strcmp(candidates[k], path) == 0) {
                dup = 1;
                break;
            }
        }
        if (dup) continue;

        dlerror();
        const char * load_via = "dlopen";
        void * h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        }
        if (!h) {
            const char * e1 = dlerror();
            void * sh = kora_try_sphal_dlopen(path);
            if (sh) {
                h = sh;
                load_via = "sphal";
            } else if (path[0] == '/' && access(path, F_OK) == 0) {
                kora_preload_vendor_opencl_deps();
                dlerror();
                h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
                if (h) {
                    load_via = "dlopen+preload";
                } else {
                    const char * e2 = dlerror();
                    const char * eff_err = (e2 && e2[0]) ? e2 : ((e1 && e1[0]) ? e1 : "unknown dlopen error");
                    snprintf(last_err, sizeof(last_err), "%s: %s", path, eff_err);
                    fprintf(stderr, "[KORA-OPENCL] dlopen(%s) failed: %s\n", path, eff_err);
                    continue;
                }
            } else {
                if (e1 && e1[0]) {
                    snprintf(last_err, sizeof(last_err), "%s: %s", path, e1);
                }
                continue;
            }
        }
        typedef void (*pfn_enable_ocl)(void);
        pfn_enable_ocl en = (pfn_enable_ocl) dlsym(h, "enableOpenCL");
        if (en) {
            en();
        }
        pfn_kora_load_ptr loader = (pfn_kora_load_ptr) dlsym(h, "LoadOpenCLPointer");
        __typeof__(clGetPlatformIDs) * probe_plat =
            (__typeof__(clGetPlatformIDs) *) kora_resolve_sym(h, loader, "clGetPlatformIDs");
        void * probe_ctx = kora_resolve_sym(h, loader, "clCreateContext");
        if (!probe_plat || !probe_ctx) {
            snprintf(last_err, sizeof(last_err), "%s: missing clGetPlatformIDs/clCreateContext", path);
            fprintf(stderr, "[KORA-OPENCL] %s loaded via %s but missing clGetPlatformIDs/clCreateContext\n", path, load_via);
            continue;
        }

        // Verify live OpenCL platform discovery using the exact signature ggml-opencl uses
        cl_platform_id probe_ids[16];
        cl_uint n_plat = 0;
        cl_int perr = probe_plat(16, probe_ids, &n_plat);
        if ((perr != CL_SUCCESS || n_plat == 0) && strstr(path, "libOpenCL.so") != NULL) {
            kora_preload_vendor_opencl_deps();
            char staged_icd[256];
            staged_icd[0] = '\0';
            if (kora_stage_resolved_system_icd_dir(staged_icd, sizeof(staged_icd)) > 0) {
                setenv("OCL_ICD_VENDORS", staged_icd, 1);
                n_plat = 0;
                perr = probe_plat(16, probe_ids, &n_plat);
            }
            if (perr != CL_SUCCESS || n_plat == 0) {
                unsetenv("OCL_ICD_VENDORS");
                void * sh = (strcmp(load_via, "sphal") != 0) ? kora_try_sphal_dlopen(path) : NULL;
                if (sh) {
                    pfn_kora_load_ptr sloader = (pfn_kora_load_ptr) dlsym(sh, "LoadOpenCLPointer");
                    __typeof__(clGetPlatformIDs) * splat =
                        (__typeof__(clGetPlatformIDs) *) kora_resolve_sym(sh, sloader, "clGetPlatformIDs");
                    void * sctx = kora_resolve_sym(sh, sloader, "clCreateContext");
                    if (splat && sctx) {
                        cl_uint sn = 0;
                        cl_int serr = splat(16, probe_ids, &sn);
                        if (serr == CL_SUCCESS && sn > 0) {
                            h = sh;
                            loader = sloader;
                            probe_plat = splat;
                            probe_ctx = sctx;
                            n_plat = sn;
                            perr = serr;
                            load_via = "sphal-retry";
                        }
                    }
                }
            }
        }
        if (perr != CL_SUCCESS || n_plat == 0) {
            unsetenv("OCL_ICD_VENDORS");
            snprintf(last_err, sizeof(last_err), "%s: clGetPlatformIDs err=%d platforms=%u", path, (int) perr, (unsigned) n_plat);
            fprintf(stderr, "[KORA-OPENCL] %s (%s) clGetPlatformIDs failed: err=%d platforms=%u\n",
                    path, load_via, (int) perr, (unsigned) n_plat);
            continue;
        }

        g_kora_ocl_handle = h;
        g_kora_load_ptr = loader;

        #define KORA_LOAD_FP(name) fp_##name = (__typeof__(name) *) kora_resolve_sym(h, loader, #name)
        KORA_LOAD_FP(clGetPlatformIDs);
        KORA_LOAD_FP(clGetPlatformInfo);
        KORA_LOAD_FP(clGetDeviceIDs);
        KORA_LOAD_FP(clGetDeviceInfo);
        KORA_LOAD_FP(clCreateContext);
        KORA_LOAD_FP(clRetainContext);
        KORA_LOAD_FP(clReleaseContext);
        KORA_LOAD_FP(clCreateCommandQueue);
        KORA_LOAD_FP(clRetainCommandQueue);
        KORA_LOAD_FP(clReleaseCommandQueue);
        KORA_LOAD_FP(clCreateBuffer);
        KORA_LOAD_FP(clCreateBufferWithProperties);
        KORA_LOAD_FP(clCreateSubBuffer);
        KORA_LOAD_FP(clCreateImage);
        KORA_LOAD_FP(clRetainMemObject);
        KORA_LOAD_FP(clReleaseMemObject);
        KORA_LOAD_FP(clCreateProgramWithSource);
        KORA_LOAD_FP(clCreateProgramWithBinary);
        KORA_LOAD_FP(clBuildProgram);
        KORA_LOAD_FP(clGetProgramInfo);
        KORA_LOAD_FP(clGetProgramBuildInfo);
        KORA_LOAD_FP(clRetainProgram);
        KORA_LOAD_FP(clReleaseProgram);
        KORA_LOAD_FP(clCreateKernel);
        KORA_LOAD_FP(clRetainKernel);
        KORA_LOAD_FP(clReleaseKernel);
        KORA_LOAD_FP(clSetKernelArg);
        KORA_LOAD_FP(clGetKernelInfo);
        KORA_LOAD_FP(clGetKernelWorkGroupInfo);
        KORA_LOAD_FP(clGetKernelSubGroupInfo);
        KORA_LOAD_FP(clEnqueueNDRangeKernel);
        KORA_LOAD_FP(clEnqueueReadBuffer);
        KORA_LOAD_FP(clEnqueueWriteBuffer);
        KORA_LOAD_FP(clEnqueueCopyBuffer);
        KORA_LOAD_FP(clEnqueueFillBuffer);
        KORA_LOAD_FP(clEnqueueMapBuffer);
        KORA_LOAD_FP(clEnqueueUnmapMemObject);
        KORA_LOAD_FP(clEnqueueMarkerWithWaitList);
        KORA_LOAD_FP(clEnqueueBarrierWithWaitList);
        KORA_LOAD_FP(clWaitForEvents);
        KORA_LOAD_FP(clGetEventProfilingInfo);
        KORA_LOAD_FP(clRetainEvent);
        KORA_LOAD_FP(clReleaseEvent);
        KORA_LOAD_FP(clFlush);
        KORA_LOAD_FP(clFinish);
        KORA_LOAD_FP(clGetExtensionFunctionAddress);
        KORA_LOAD_FP(clGetExtensionFunctionAddressForPlatform);
        #undef KORA_LOAD_FP

        if (!fp_clGetKernelSubGroupInfo && fp_clGetExtensionFunctionAddress) {
            fp_clGetKernelSubGroupInfo = (__typeof__(clGetKernelSubGroupInfo) *)
                fp_clGetExtensionFunctionAddress("clGetKernelSubGroupInfoKHR");
        }
        fprintf(stderr, "[KORA-OPENCL] loaded vendor OpenCL driver: %s (%s, platforms=%u)\n",
                path, load_via, (unsigned) n_plat);
        return;
    }
    fprintf(stderr, "[KORA-OPENCL] no usable vendor OpenCL library loaded (%s)\n",
            last_err[0] ? last_err : "no candidate matched");
}

static inline void kora_ocl_ensure(void) {
    pthread_once(&g_kora_ocl_once, kora_ocl_init_once);
}

CL_API_ENTRY cl_int CL_API_CALL clGetPlatformIDs(cl_uint n, cl_platform_id * p, cl_uint * np) {
    kora_ocl_ensure();
    if (!fp_clGetPlatformIDs) {
        if (np) *np = 0;
        return CL_PLATFORM_NOT_FOUND_KHR;
    }
    return fp_clGetPlatformIDs(n, p, np);
}
CL_API_ENTRY cl_int CL_API_CALL clGetPlatformInfo(cl_platform_id p, cl_platform_info pn, size_t sz, void * pv, size_t * ret) {
    kora_ocl_ensure();
    return fp_clGetPlatformInfo ? fp_clGetPlatformInfo(p, pn, sz, pv, ret) : CL_INVALID_PLATFORM;
}
CL_API_ENTRY cl_int CL_API_CALL clGetDeviceIDs(cl_platform_id p, cl_device_type dt, cl_uint n, cl_device_id * d, cl_uint * nd) {
    kora_ocl_ensure();
    return fp_clGetDeviceIDs ? fp_clGetDeviceIDs(p, dt, n, d, nd) : CL_DEVICE_NOT_FOUND;
}
CL_API_ENTRY cl_int CL_API_CALL clGetDeviceInfo(cl_device_id d, cl_device_info pn, size_t sz, void * pv, size_t * ret) {
    kora_ocl_ensure();
    return fp_clGetDeviceInfo ? fp_clGetDeviceInfo(d, pn, sz, pv, ret) : CL_INVALID_DEVICE;
}
CL_API_ENTRY cl_context CL_API_CALL clCreateContext(const cl_context_properties * props, cl_uint nd, const cl_device_id * devs,
    void (CL_CALLBACK * cb)(const char *, const void *, size_t, void *), void * ud, cl_int * err) {
    kora_ocl_ensure();
    if (!fp_clCreateContext) { if (err) *err = CL_INVALID_PLATFORM; return NULL; }
    return fp_clCreateContext(props, nd, devs, cb, ud, err);
}
CL_API_ENTRY cl_int CL_API_CALL clRetainContext(cl_context c) { return fp_clRetainContext ? fp_clRetainContext(c) : CL_INVALID_CONTEXT; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseContext(cl_context c) { return fp_clReleaseContext ? fp_clReleaseContext(c) : CL_INVALID_CONTEXT; }
CL_API_ENTRY cl_command_queue CL_API_CALL clCreateCommandQueue(cl_context c, cl_device_id d, cl_command_queue_properties p, cl_int * err) {
    if (!fp_clCreateCommandQueue) { if (err) *err = CL_INVALID_OPERATION; return NULL; }
    return fp_clCreateCommandQueue(c, d, p, err);
}
CL_API_ENTRY cl_int CL_API_CALL clRetainCommandQueue(cl_command_queue q) { return fp_clRetainCommandQueue ? fp_clRetainCommandQueue(q) : CL_INVALID_COMMAND_QUEUE; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseCommandQueue(cl_command_queue q) { return fp_clReleaseCommandQueue ? fp_clReleaseCommandQueue(q) : CL_INVALID_COMMAND_QUEUE; }
CL_API_ENTRY cl_mem CL_API_CALL clCreateBuffer(cl_context c, cl_mem_flags f, size_t sz, void * hp, cl_int * err) {
    if (!fp_clCreateBuffer) { if (err) *err = CL_INVALID_CONTEXT; return NULL; }
    return fp_clCreateBuffer(c, f, sz, hp, err);
}
CL_API_ENTRY cl_mem CL_API_CALL clCreateBufferWithProperties(cl_context c, const cl_mem_properties * props, cl_mem_flags f, size_t sz, void * hp, cl_int * err) {
    kora_ocl_ensure();
    if (!fp_clCreateBufferWithProperties) { if (err) *err = CL_INVALID_OPERATION; return NULL; }
    return fp_clCreateBufferWithProperties(c, props, f, sz, hp, err);
}
CL_API_ENTRY cl_mem CL_API_CALL clCreateSubBuffer(cl_mem b, cl_mem_flags f, cl_buffer_create_type t, const void * info, cl_int * err) {
    if (!fp_clCreateSubBuffer) { if (err) *err = CL_INVALID_MEM_OBJECT; return NULL; }
    return fp_clCreateSubBuffer(b, f, t, info, err);
}
CL_API_ENTRY cl_mem CL_API_CALL clCreateImage(cl_context c, cl_mem_flags f, const cl_image_format * fmt, const cl_image_desc * desc, void * hp, cl_int * err) {
    if (!fp_clCreateImage) { if (err) *err = CL_INVALID_OPERATION; return NULL; }
    return fp_clCreateImage(c, f, fmt, desc, hp, err);
}
CL_API_ENTRY cl_int CL_API_CALL clRetainMemObject(cl_mem m) { return fp_clRetainMemObject ? fp_clRetainMemObject(m) : CL_INVALID_MEM_OBJECT; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseMemObject(cl_mem m) { return fp_clReleaseMemObject ? fp_clReleaseMemObject(m) : CL_INVALID_MEM_OBJECT; }
CL_API_ENTRY cl_program CL_API_CALL clCreateProgramWithSource(cl_context c, cl_uint cnt, const char ** strs, const size_t * lens, cl_int * err) {
    if (!fp_clCreateProgramWithSource) { if (err) *err = CL_INVALID_CONTEXT; return NULL; }
    return fp_clCreateProgramWithSource(c, cnt, strs, lens, err);
}
CL_API_ENTRY cl_program CL_API_CALL clCreateProgramWithBinary(cl_context c, cl_uint nd, const cl_device_id * devs, const size_t * lens,
    const unsigned char ** bins, cl_int * bstat, cl_int * err) {
    if (!fp_clCreateProgramWithBinary) { if (err) *err = CL_INVALID_CONTEXT; return NULL; }
    return fp_clCreateProgramWithBinary(c, nd, devs, lens, bins, bstat, err);
}
CL_API_ENTRY cl_int CL_API_CALL clBuildProgram(cl_program p, cl_uint nd, const cl_device_id * devs, const char * opts,
    void (CL_CALLBACK * cb)(cl_program, void *), void * ud) {
    return fp_clBuildProgram ? fp_clBuildProgram(p, nd, devs, opts, cb, ud) : CL_INVALID_PROGRAM;
}
CL_API_ENTRY cl_int CL_API_CALL clGetProgramInfo(cl_program p, cl_program_info pn, size_t sz, void * pv, size_t * ret) {
    return fp_clGetProgramInfo ? fp_clGetProgramInfo(p, pn, sz, pv, ret) : CL_INVALID_PROGRAM;
}
CL_API_ENTRY cl_int CL_API_CALL clGetProgramBuildInfo(cl_program p, cl_device_id d, cl_program_build_info pn, size_t sz, void * pv, size_t * ret) {
    return fp_clGetProgramBuildInfo ? fp_clGetProgramBuildInfo(p, d, pn, sz, pv, ret) : CL_INVALID_PROGRAM;
}
CL_API_ENTRY cl_int CL_API_CALL clRetainProgram(cl_program p) { return fp_clRetainProgram ? fp_clRetainProgram(p) : CL_INVALID_PROGRAM; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseProgram(cl_program p) { return fp_clReleaseProgram ? fp_clReleaseProgram(p) : CL_INVALID_PROGRAM; }
CL_API_ENTRY cl_kernel CL_API_CALL clCreateKernel(cl_program p, const char * name, cl_int * err) {
    if (!fp_clCreateKernel) { if (err) *err = CL_INVALID_PROGRAM; return NULL; }
    return fp_clCreateKernel(p, name, err);
}
CL_API_ENTRY cl_int CL_API_CALL clRetainKernel(cl_kernel k) { return fp_clRetainKernel ? fp_clRetainKernel(k) : CL_INVALID_KERNEL; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseKernel(cl_kernel k) { return fp_clReleaseKernel ? fp_clReleaseKernel(k) : CL_INVALID_KERNEL; }
CL_API_ENTRY cl_int CL_API_CALL clSetKernelArg(cl_kernel k, cl_uint idx, size_t sz, const void * val) {
    return fp_clSetKernelArg ? fp_clSetKernelArg(k, idx, sz, val) : CL_INVALID_KERNEL;
}
CL_API_ENTRY cl_int CL_API_CALL clGetKernelInfo(cl_kernel k, cl_kernel_info pn, size_t sz, void * pv, size_t * ret) {
    return fp_clGetKernelInfo ? fp_clGetKernelInfo(k, pn, sz, pv, ret) : CL_INVALID_KERNEL;
}
CL_API_ENTRY cl_int CL_API_CALL clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id d, cl_kernel_work_group_info pn, size_t sz, void * pv, size_t * ret) {
    return fp_clGetKernelWorkGroupInfo ? fp_clGetKernelWorkGroupInfo(k, d, pn, sz, pv, ret) : CL_INVALID_KERNEL;
}
CL_API_ENTRY cl_int CL_API_CALL clGetKernelSubGroupInfo(cl_kernel k, cl_device_id d, cl_kernel_sub_group_info pn,
    size_t isz, const void * iv, size_t sz, void * pv, size_t * ret) {
    return fp_clGetKernelSubGroupInfo ? fp_clGetKernelSubGroupInfo(k, d, pn, isz, iv, sz, pv, ret) : CL_INVALID_OPERATION;
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint wd, const size_t * gwo,
    const size_t * gws, const size_t * lws, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueNDRangeKernel ? fp_clEnqueueNDRangeKernel(q, k, wd, gwo, gws, lws, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueReadBuffer(cl_command_queue q, cl_mem b, cl_bool blk, size_t off, size_t sz,
    void * ptr, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueReadBuffer ? fp_clEnqueueReadBuffer(q, b, blk, off, sz, ptr, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueWriteBuffer(cl_command_queue q, cl_mem b, cl_bool blk, size_t off, size_t sz,
    const void * ptr, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueWriteBuffer ? fp_clEnqueueWriteBuffer(q, b, blk, off, sz, ptr, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueCopyBuffer(cl_command_queue q, cl_mem sb, cl_mem db, size_t so, size_t doff,
    size_t sz, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueCopyBuffer ? fp_clEnqueueCopyBuffer(q, sb, db, so, doff, sz, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueFillBuffer(cl_command_queue q, cl_mem b, const void * pat, size_t psz,
    size_t off, size_t sz, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueFillBuffer ? fp_clEnqueueFillBuffer(q, b, pat, psz, off, sz, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY void * CL_API_CALL clEnqueueMapBuffer(cl_command_queue q, cl_mem b, cl_bool blk, cl_map_flags mf,
    size_t off, size_t sz, cl_uint nw, const cl_event * wl, cl_event * ev, cl_int * err) {
    if (!fp_clEnqueueMapBuffer) { if (err) *err = CL_INVALID_COMMAND_QUEUE; return NULL; }
    return fp_clEnqueueMapBuffer(q, b, blk, mf, off, sz, nw, wl, ev, err);
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueUnmapMemObject(cl_command_queue q, cl_mem m, void * ptr, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueUnmapMemObject ? fp_clEnqueueUnmapMemObject(q, m, ptr, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueMarkerWithWaitList ? fp_clEnqueueMarkerWithWaitList(q, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY cl_int CL_API_CALL clEnqueueBarrierWithWaitList(cl_command_queue q, cl_uint nw, const cl_event * wl, cl_event * ev) {
    return fp_clEnqueueBarrierWithWaitList ? fp_clEnqueueBarrierWithWaitList(q, nw, wl, ev) : CL_INVALID_COMMAND_QUEUE;
}
CL_API_ENTRY cl_int CL_API_CALL clWaitForEvents(cl_uint ne, const cl_event * el) {
    return fp_clWaitForEvents ? fp_clWaitForEvents(ne, el) : CL_INVALID_EVENT;
}
CL_API_ENTRY cl_int CL_API_CALL clGetEventProfilingInfo(cl_event ev, cl_profiling_info pn, size_t sz, void * pv, size_t * ret) {
    return fp_clGetEventProfilingInfo ? fp_clGetEventProfilingInfo(ev, pn, sz, pv, ret) : CL_INVALID_EVENT;
}
CL_API_ENTRY cl_int CL_API_CALL clRetainEvent(cl_event ev) { return fp_clRetainEvent ? fp_clRetainEvent(ev) : CL_INVALID_EVENT; }
CL_API_ENTRY cl_int CL_API_CALL clReleaseEvent(cl_event ev) { return fp_clReleaseEvent ? fp_clReleaseEvent(ev) : CL_INVALID_EVENT; }
CL_API_ENTRY cl_int CL_API_CALL clFlush(cl_command_queue q) { return fp_clFlush ? fp_clFlush(q) : CL_INVALID_COMMAND_QUEUE; }
CL_API_ENTRY cl_int CL_API_CALL clFinish(cl_command_queue q) { return fp_clFinish ? fp_clFinish(q) : CL_INVALID_COMMAND_QUEUE; }
CL_API_ENTRY void * CL_API_CALL clGetExtensionFunctionAddress(const char * fn) {
    kora_ocl_ensure();
    if (fp_clGetExtensionFunctionAddress) {
        void * p = fp_clGetExtensionFunctionAddress(fn);
        if (p) return p;
    }
    return g_kora_ocl_handle ? kora_resolve_sym(g_kora_ocl_handle, g_kora_load_ptr, fn) : NULL;
}
CL_API_ENTRY void * CL_API_CALL clGetExtensionFunctionAddressForPlatform(cl_platform_id plat, const char * fn) {
    kora_ocl_ensure();
    if (fp_clGetExtensionFunctionAddressForPlatform) {
        void * p = fp_clGetExtensionFunctionAddressForPlatform(plat, fn);
        if (p) return p;
    }
    return clGetExtensionFunctionAddress(fn);
}
KORA_OCL_STUB_EOF
SD_NDK_CC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang"
SD_NDK_AR="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-ar"
"$SD_NDK_CC" -O3 -fPIC -I/tmp/sd-ocl-sdk/include -c /tmp/sd-ocl-sdk/src/kora_opencl_android.c -o /tmp/sd-ocl-sdk/src/kora_opencl_android.o
"$SD_NDK_AR" rcs /tmp/sd-ocl-sdk/lib/libOpenCL.a /tmp/sd-ocl-sdk/src/kora_opencl_android.o
if [ ! -f /tmp/sd-ocl-sdk/lib/libOpenCL.a ]; then
  echo "ERROR: Static /tmp/sd-ocl-sdk/lib/libOpenCL.a missing for OpenCL SD build"
  exit 1
fi
rm -rf /tmp/native-build/sdcpp
SDCPP_REF="${SDCPP_REF:-96eeca11791fd14f30ef355706e9f9221aa99b4d}"
git init /tmp/native-build/sdcpp
git -C /tmp/native-build/sdcpp remote add origin https://github.com/leejet/stable-diffusion.cpp.git
git -C /tmp/native-build/sdcpp fetch --depth 1 origin "$SDCPP_REF"
git -C /tmp/native-build/sdcpp checkout FETCH_HEAD
git -C /tmp/native-build/sdcpp submodule update --init --depth 1 ggml thirdparty/libwebp thirdparty/libwebm || \
  git -C /tmp/native-build/sdcpp submodule update --init --recursive
echo "Pinned leejet/stable-diffusion.cpp HEAD: $(git -C /tmp/native-build/sdcpp log -1 --oneline)"
echo "Pinned leejet/ggml HEAD: $(git -C /tmp/native-build/sdcpp/ggml log -1 --oneline)"
# Apply verified Android/Adreno OpenCL + Hexagon NPU (HTP0 v81 sphal) + SD server patches on upstream master-1282-96eeca1
python3 - << 'PY_SD_PATCH'
from pathlib import Path

sd_root = Path("/tmp/native-build/sdcpp")

# 1) Distinct SD Hexagon DSP skeleton names (libggml-htp-sd-v*.so) so llama.cpp's libggml-htp-v*.so
#    never collides or gets overwritten + Android HTP0 v81 sphal (libvndksupport.so) & FastRPC fallback
htp_cm = sd_root / "ggml/src/ggml-hexagon/htp/CMakeLists.txt"
htp_cm_src = htp_cm.read_text(encoding="utf-8")
old_htp_lib = "set(HTP_LIB ggml-htp-${DSP_VERSION})"
if old_htp_lib not in htp_cm_src:
    raise RuntimeError(f"Missing {old_htp_lib!r} in {htp_cm}")
htp_cm.write_text(htp_cm_src.replace(old_htp_lib, "set(HTP_LIB ggml-htp-sd-${DSP_VERSION})", 1), encoding="utf-8")

hex_cm = sd_root / "ggml/src/ggml-hexagon/CMakeLists.txt"
hex_cm_src = hex_cm.read_text(encoding="utf-8")
old_skel_list = "list(APPEND HTP_SKELS ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp-${V}.so)"
if old_skel_list not in hex_cm_src:
    raise RuntimeError(f"Missing {old_skel_list!r} in {hex_cm}")
hex_cm.write_text(hex_cm_src.replace(old_skel_list, "list(APPEND HTP_SKELS ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp-sd-${V}.so)", 1), encoding="utf-8")

ghex_cpp = sd_root / "ggml/src/ggml-hexagon/ggml-hexagon.cpp"
ghex_src = ghex_cpp.read_text(encoding="utf-8")
uri_replaced = False
for old_uri, new_uri in [
    (
        'const std::string htp_uri = prefix + "libggml-htp-v" + std::to_string(opt_arch) +',
        'const std::string htp_uri = prefix + "libggml-htp-sd-v" + std::to_string(opt_arch) +',
    ),
    (
        'snprintf(htp_uri, sizeof(htp_uri), "file:///libggml-htp-v%u.so?htp_iface_skel_handle_invoke&_modver=1.0", opt_arch);',
        'snprintf(htp_uri, sizeof(htp_uri), "file:///libggml-htp-sd-v%u.so?htp_iface_skel_handle_invoke&_modver=1.0", opt_arch);',
    ),
]:
    if old_uri in ghex_src:
        ghex_src = ghex_src.replace(old_uri, new_uri, 1)
        uri_replaced = True
        break
if not uri_replaced:
    raise RuntimeError(f"Missing skel URI anchor in {ghex_cpp}")

# Keep opt_hostbuf=false by default on Android mobile SoCs (matches v1.0.1 / ggml 797b4b3):
# opt_hostbuf=true exposes HTP0-HOST which consumes limited DSP IOVA and disables HMX tiling under all=disk.
hostbuf_anchor = "bool   opt_hostbuf    = true;"
if hostbuf_anchor not in ghex_src:
    raise RuntimeError(f"Missing opt_hostbuf anchor in {ghex_cpp}")
ghex_src = ghex_src.replace(hostbuf_anchor, "bool   opt_hostbuf    = false;", 1)

# Guard ggml_hexagon_tensor_repack against measurement shadow tensors (0-byte dummy buffer / sentinel data=0x80)
# while keeping graph_optimize repacking intact and ensuring graph_compute always repacks even on uid cache_hit
# (when params-backend=all=disk reloads tensors from disk with cleared tensor->extra / HTP_TENSOR_TILED).
repack_anchor = (
    "static void ggml_hexagon_tensor_repack(ggml_tensor * tensor, ggml_hexagon_session * sess) {\n"
    "    if (tensor->data == nullptr || ggml_hexagon_tensor_is_tiled(tensor) || !ggml_hexagon_tensor_can_tile(tensor)) {\n"
    "        return;\n"
    "    }"
)
repack_repl = (
    "static void ggml_hexagon_tensor_repack(ggml_tensor * tensor, ggml_hexagon_session * sess) {\n"
    "    if (tensor == nullptr || tensor->data == nullptr || tensor->buffer == nullptr ||\n"
    "        ggml_hexagon_tensor_is_tiled(tensor) || !ggml_hexagon_tensor_can_tile(tensor)) {\n"
    "        return;\n"
    "    }\n"
    "    if (!ggml_backend_buffer_is_hexagon(tensor->buffer)) {\n"
    "        return;\n"
    "    }\n"
    "    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(tensor->buffer->context);\n"
    "    const size_t req_size = ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor);\n"
    "    const size_t buf_size = ggml_backend_buffer_get_size(tensor->buffer);\n"
    "    if (sbuf == nullptr || sbuf->base() == nullptr || buf_size < req_size) {\n"
    "        return;\n"
    "    }\n"
    "    const uintptr_t base_addr = (uintptr_t) sbuf->base();\n"
    "    const uintptr_t data_addr = (uintptr_t) tensor->data;\n"
    "    if (data_addr < base_addr || (data_addr - base_addr) > (buf_size - req_size)) {\n"
    "        return;\n"
    "    }"
)
if repack_anchor not in ghex_src:
    raise RuntimeError(f"Missing ggml_hexagon_tensor_repack anchor in {ghex_cpp}")
ghex_src = ghex_src.replace(repack_anchor, repack_repl, 1)

gc_cache_anchor = (
    "    bool cache_hit = (graph->uid != 0 && sess->cached_uid == graph->uid);\n"
    "    if (cache_hit) {\n"
    "        nodes_ptr = &sess->cached_nodes;\n"
    "    } else {\n"
    "        ggml_hexagon_graph_repack(graph, sess);"
)
gc_cache_repl = (
    "    // Always verify/repack real resident weights before cache_hit check (O(1) no-op if already tiled)\n"
    "    // so disk-reloaded weights under params-backend=all=disk never dispatch untiled bytes to HMX kernels.\n"
    "    ggml_hexagon_graph_repack(graph, sess);\n\n"
    "    bool cache_hit = (graph->uid != 0 && sess->cached_uid == graph->uid);\n"
    "    if (cache_hit) {\n"
    "        nodes_ptr = &sess->cached_nodes;\n"
    "    } else {"
)
if gc_cache_anchor not in ghex_src:
    raise RuntimeError(f"Missing graph_compute cache_hit anchor in {ghex_cpp}")
ghex_src = ghex_src.replace(gc_cache_anchor, gc_cache_repl, 1)
ghex_cpp.write_text(ghex_src, encoding="utf-8")

# Retry transient dspqueue_peek errors in htp_main_thread instead of exiting DSP consumer thread (llama.cpp #34637)
htp_main = sd_root / "ggml/src/ggml-hexagon/htp/main.c"
htp_main_src = htp_main.read_text(encoding="utf-8")
peek_anchor = (
    '    FARF(HIGH, "htp-main-thread: started");\n\n'
    "    while (!atomic_load(&ctx->killed)) {\n"
    "        uint32_t flags = 0;\n"
    "        uint32_t num_buffers = 0;\n"
    "        uint32_t message_length = 0;\n\n"
    "        int err = dspqueue_peek(ctx->dsp_queue, &flags, &num_buffers, &message_length, 50000);\n"
    "        if (err == 0) {\n"
    "            process_ops(ctx);\n"
    "        } else if (err == AEE_EWOULDBLOCK || err == AEE_EEXPIRED) {\n"
    "            continue;\n"
    "        } else {\n"
    '            FARF(ERROR, "dspqueue_peek failed: 0x%08x", (unsigned) err);\n'
    "            break;\n"
    "        }\n"
    "    }"
)
peek_repl = (
    '    FARF(HIGH, "htp-main-thread: started");\n'
    "    unsigned n_err = 0;\n\n"
    "    while (!atomic_load(&ctx->killed)) {\n"
    "        uint32_t flags = 0;\n"
    "        uint32_t num_buffers = 0;\n"
    "        uint32_t message_length = 0;\n\n"
    "        int err = dspqueue_peek(ctx->dsp_queue, &flags, &num_buffers, &message_length, 50000);\n"
    "        if (err == 0) {\n"
    "            n_err = 0;\n"
    "            process_ops(ctx);\n"
    "        } else if (err == AEE_EWOULDBLOCK || err == AEE_EEXPIRED\n"
    "#ifdef QURT_ETIMEDOUT\n"
    "                   || err == QURT_ETIMEDOUT\n"
    "#endif\n"
    "        ) {\n"
    "            continue;\n"
    "        } else {\n"
    "            ++n_err;\n"
    "            if (err == AEE_EBADSTATE || err == AEE_EBADITEM || err == AEE_EBADPARM || n_err > 1000) {\n"
    '                FARF(ERROR, "dspqueue_peek failed: 0x%08x (%u in a row), exiting", (unsigned) err, n_err);\n'
    "                break;\n"
    "            }\n"
    "            if (n_err <= 8 || (n_err % 100) == 0) {\n"
    '                FARF(ERROR, "dspqueue_peek failed: 0x%08x (%u in a row), retrying", (unsigned) err, n_err);\n'
    "            }\n"
    "            qurt_sleep(1000);\n"
    "        }\n"
    "    }"
)
if peek_anchor not in htp_main_src:
    raise RuntimeError(f"Missing htp_main_thread dspqueue_peek anchor in {htp_main}")
htp_main.write_text(htp_main_src.replace(peek_anchor, peek_repl, 1), encoding="utf-8")

# Preserve HTP0 forward-LoRA safety on CPU-fallback matmuls (avoid inplace ADD onto CPU buffer)
lora_hpp = sd_root / "src/model/adapter/lora.hpp"
if lora_hpp.is_file():
    lsrc = lora_hpp.read_text(encoding="utf-8")
    add_diff_old = (
        "    static ggml_tensor* add_out_diff(ggml_context* ctx, ggml_tensor* output, ggml_tensor* diff) {\n"
        "        if (diff->op == GGML_OP_SCALE && !diff->view_src && diff->src[0]->op == GGML_OP_MUL_MAT &&\n"
        "            output->type == GGML_TYPE_F32 && ggml_is_contiguous(output) && ggml_are_same_shape(output, diff)) {\n"
        "            return ggml_add(ctx, output, diff);\n"
        "        }\n"
        "        return ggml_add_inplace(ctx, output, diff);\n"
        "    }"
    )
    add_diff_new = (
        "    static ggml_tensor* add_out_diff(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* output, ggml_tensor* diff) {\n"
        "        const ggml_tensor* producer = output;\n"
        "        while (producer != nullptr && producer->view_src != nullptr) {\n"
        "            producer = producer->view_src;\n"
        "        }\n"
        "        if (backend != nullptr && producer != nullptr && !ggml_backend_supports_op(backend, producer)) {\n"
        "            return ggml_add(ctx, output, diff);\n"
        "        }\n"
        "        if (diff->op == GGML_OP_SCALE && !diff->view_src && diff->src[0]->op == GGML_OP_MUL_MAT &&\n"
        "            output->type == GGML_TYPE_F32 && ggml_is_contiguous(output) && ggml_are_same_shape(output, diff)) {\n"
        "            return ggml_add(ctx, output, diff);\n"
        "        }\n"
        "        return ggml_add_inplace(ctx, output, diff);\n"
        "    }"
    )
    if add_diff_old not in lsrc:
        raise RuntimeError(f"Missing add_out_diff anchor in {lora_hpp}")
    lsrc = lsrc.replace(add_diff_old, add_diff_new, 1)
    lsrc = lsrc.replace("out = add_out_diff(ctx, out, out_diff);", "out = add_out_diff(ctx, runner_ctx->backend, out, out_diff);", 1)
    lsrc = lsrc.replace("output                = ggml_add_inplace(ctx, output, out_diff);", "output                = add_out_diff(ctx, runner_ctx->backend, output, out_diff);", 1)
    lsrc = lsrc.replace("output = add_out_diff(ctx, output, out_diff);", "output = add_out_diff(ctx, runner_ctx->backend, output, out_diff);", 1)
    lora_hpp.write_text(lsrc, encoding="utf-8")
    print(f"Patched {lora_hpp} with HTP0-safe non-inplace LoRA add on CPU-fallback outputs")

# Preserve Z-Image txt_img cut in its own segment group so refiner blocks are not duplicated into prelude on HTP0
zimg_hpp = sd_root / "src/model/diffusion/z_image.hpp"
if zimg_hpp.is_file():
    zsrc = zimg_hpp.read_text(encoding="utf-8")
    z_old = 'sd::ggml_graph_cut::mark_graph_cut(txt_img, "z_image.prelude", "txt_img");'
    z_new = 'sd::ggml_graph_cut::mark_graph_cut(txt_img, "z_image.unified", "txt_img");'
    if z_old in zsrc:
        zimg_hpp.write_text(zsrc.replace(z_old, z_new, 1), encoding="utf-8")
        print(f"Patched {zimg_hpp} with dedicated z_image.unified graph cut group")

htp_drv = sd_root / "ggml/src/ggml-hexagon/htp-drv.cpp"
drv_src = htp_drv.read_text(encoding="utf-8")
drv_anchor = "    dl_handle_ptr handle { dl_load_library(path) };"
if drv_anchor not in drv_src:
    raise RuntimeError(f"Missing FastRPC driver load anchor in {htp_drv}")
drv_repl = (
    drv_anchor + "\n"
    "#ifdef __ANDROID__\n"
    "    if (!handle) {\n"
    "        typedef void * (*pfn_android_load_sphal_library)(const char *, int);\n"
    '        void * vndk = dlopen("libvndksupport.so", RTLD_NOW | RTLD_LOCAL);\n'
    "        if (!vndk) {\n"
    '            vndk = dlopen("/system/lib64/libvndksupport.so", RTLD_NOW | RTLD_LOCAL);\n'
    "        }\n"
    "        pfn_android_load_sphal_library fn_sphal = vndk\n"
    '            ? (pfn_android_load_sphal_library) dlsym(vndk, "android_load_sphal_library")\n'
    "            : nullptr;\n"
    "        if (fn_sphal) {\n"
    '            for (const char * sphal_cand : { "libcdsprpc.so", "/vendor/lib64/libcdsprpc.so", "/system/vendor/lib64/libcdsprpc.so" }) {\n'
    "                void * sh = fn_sphal(sphal_cand, RTLD_NOW | RTLD_LOCAL);\n"
    "                if (sh) {\n"
    "                    handle.reset(sh);\n"
    '                    GGML_LOG_INFO("ggml-hex: loaded %s via sphal (libvndksupport.so)\\n", sphal_cand);\n'
    "                    break;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#endif\n"
    "    if (!handle) {\n"
    '        for (const char * alt : { "/vendor/lib64/libcdsprpc.so", "/system/vendor/lib64/libcdsprpc.so", "/odm/lib64/libcdsprpc.so" }) {\n'
    "            handle.reset(dl_load_library(fs::path{ alt }));\n"
    '            if (handle) { GGML_LOG_INFO("ggml-hex: Loaded driver via fallback %s\\n", alt); break; }\n'
    "        }\n"
    "    }"
)
htp_drv.write_text(drv_src.replace(drv_anchor, drv_repl, 1), encoding="utf-8")
print("Patched ggml-hexagon with distinct libggml-htp-sd-v*.so skeletons + Android HTP0 v81 sphal/FastRPC fallback")

# 2) sd-server unbuffered stdio + crash signal logger
#    (Upstream leejet/stable-diffusion.cpp master-1282 natively provides --cors-origins, --api-key, --output-dir, --no-media-view, --eager-load)
srv = sd_root / "examples/server/main.cpp"
src = srv.read_text(encoding="utf-8")
sig = "int main(int argc, const char** argv) {"
if "kora_sd_crash_signal_handler" not in src:
    if sig not in src:
        raise RuntimeError(f"Missing main.cpp anchor in {srv}")
    hdr = (
        "#ifndef _WIN32\n"
        "#include <cstdio>\n"
        "#include <signal.h>\n"
        "#include <unistd.h>\n"
        "static void kora_sd_crash_signal_handler(int sig) {\n"
        '    const char* msg = "[KORA-CRASH] sd-server fatal signal\\n";\n'
        '    if (sig == SIGSEGV) msg = "[KORA-CRASH] sd-server SIGSEGV (11)\\n";\n'
        '    else if (sig == SIGBUS) msg = "[KORA-CRASH] sd-server SIGBUS (7)\\n";\n'
        '    else if (sig == SIGABRT) msg = "[KORA-CRASH] sd-server SIGABRT (6)\\n";\n'
        '    else if (sig == SIGILL) msg = "[KORA-CRASH] sd-server SIGILL (4)\\n";\n'
        "    (void)write(STDERR_FILENO, msg, __builtin_strlen(msg));\n"
        "    _exit(128 + sig);\n"
        "}\n"
        "#endif\n"
    )
    hook = (
        "int main(int argc, const char** argv) {\n"
        "#ifndef _WIN32\n"
        "    setvbuf(stdout, nullptr, _IONBF, 0);\n"
        "    setvbuf(stderr, nullptr, _IONBF, 0);\n"
        "    signal(SIGSEGV, kora_sd_crash_signal_handler);\n"
        "    signal(SIGBUS, kora_sd_crash_signal_handler);\n"
        "    signal(SIGABRT, kora_sd_crash_signal_handler);\n"
        "    signal(SIGILL, kora_sd_crash_signal_handler);\n"
        "#endif\n"
    )
    srv.write_text(hdr + src.replace(sig, hook, 1), encoding="utf-8")
    print(f"Patched {srv} with unbuffered stdio + crash signal logger")

# 3) Flatten 2D [n, 1] ._weight_scale alongside upstream .weight_scale / .weight_s_channel
st_cpp = sd_root / "src/model_io/safetensors_io.cpp"
if st_cpp.is_file():
    st_src = st_cpp.read_text(encoding="utf-8")
    st_anchor = '} else if (ends_with(name, ".weight_scale") || ends_with(name, ".weight_s_channel")) {'
    if 'ends_with(name, "._weight_scale")' not in st_src and st_anchor in st_src:
        st_repl = '} else if (ends_with(name, ".weight_scale") || ends_with(name, "._weight_scale") || ends_with(name, ".weight_s_channel")) {'
        st_cpp.write_text(st_src.replace(st_anchor, st_repl, 1), encoding="utf-8")
        print(f"Patched {st_cpp} to include ._weight_scale in 2D [n, 1] scale flattening")

# 4) Exact C++ 3-stage timing logs ([KORA-STAGE] stage / te_ms / dit_ms / vae_ms) in DGL ops
prompt_cpp = sd_root / "src/dgl/ops/prompt.cpp"
if prompt_cpp.is_file():
    psrc = prompt_cpp.read_text(encoding="utf-8")
    p_anchor = "        auto condition = model.get_learned_condition(params);"
    if "[KORA-STAGE]" not in psrc and p_anchor in psrc:
        if "#include <chrono>" not in psrc:
            psrc = "#include <chrono>\n" + psrc
        p_repl = (
            '        LOG_INFO("[KORA-STAGE] stage=conditioning");\n'
            "        const auto kora_te_t0 = std::chrono::steady_clock::now();\n"
            "        auto condition = model.get_learned_condition(params);\n"
            "        const auto kora_te_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - kora_te_t0).count();\n"
            '        LOG_INFO("[KORA-STAGE] te_ms=%lld", (long long)kora_te_ms);'
        )
        prompt_cpp.write_text(psrc.replace(p_anchor, p_repl), encoding="utf-8")
        print(f"Patched {prompt_cpp} with [KORA-STAGE] conditioning timing")

samp_cpp = sd_root / "src/dgl/ops/sampling.cpp"
if samp_cpp.is_file():
    ssrc = samp_cpp.read_text(encoding="utf-8")
    s_anchor = "        auto output = solver.execute(input, evaluate);"
    if "[KORA-STAGE]" not in ssrc and s_anchor in ssrc:
        if "#include <chrono>" not in ssrc:
            ssrc = "#include <chrono>\n" + ssrc
        s_repl = (
            '        LOG_INFO("[KORA-STAGE] stage=sampling");\n'
            "        const auto kora_dit_t0 = std::chrono::steady_clock::now();\n"
            "        auto output = solver.execute(input, evaluate);\n"
            "        const auto kora_dit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - kora_dit_t0).count();\n"
            '        LOG_INFO("[KORA-STAGE] dit_ms=%lld steps=%zu", (long long)kora_dit_ms, sigmas.size() > 0 ? sigmas.size() - 1 : (size_t)0);'
        )
        samp_cpp.write_text(ssrc.replace(s_anchor, s_repl, 1), encoding="utf-8")
        print(f"Patched {samp_cpp} with [KORA-STAGE] sampling timing")

vae_cpp = sd_root / "src/dgl/ops/vae.cpp"
if vae_cpp.is_file():
    vsrc = vae_cpp.read_text(encoding="utf-8")
    v_anchor = "        auto output = model.decode_vae_latents(latent, latent.dim() == 5, packed);"
    if "[KORA-STAGE]" not in vsrc and v_anchor in vsrc:
        if "#include <chrono>" not in vsrc:
            vsrc = "#include <chrono>\n" + vsrc
        v_repl = (
            '        LOG_INFO("[KORA-STAGE] stage=vae_decode");\n'
            "        const auto kora_vae_t0 = std::chrono::steady_clock::now();\n"
            "        auto output = model.decode_vae_latents(latent, latent.dim() == 5, packed);\n"
            "        const auto kora_vae_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - kora_vae_t0).count();\n"
            '        LOG_INFO("[KORA-STAGE] vae_ms=%lld tiled=0", (long long)kora_vae_ms);'
        )
        vae_cpp.write_text(vsrc.replace(v_anchor, v_repl, 1), encoding="utf-8")
        print(f"Patched {vae_cpp} with [KORA-STAGE] vae_decode timing")

# 5) Minimal KORA OpenCL safeguards & diagnostics on upstream leejet/ggml
ocl_cpp = sd_root / "ggml/src/ggml-opencl/ggml-opencl.cpp"
if not ocl_cpp.is_file():
    raise RuntimeError(f"Missing {ocl_cpp}")
osrc = ocl_cpp.read_text(encoding="utf-8")

a7x_old = '    if (strstr(device_name, "730") ||\n        strstr(device_name, "740") ||\n        strstr(device_name, "750")) {'
a7x_new = (
    '    if (strstr(device_name, "710") || strstr(device_name, "720") || strstr(device_name, "725") ||\n'
    '        strstr(device_name, "730") || strstr(device_name, "732") || strstr(device_name, "735") ||\n'
    '        strstr(device_name, "740") ||\n'
    '        strstr(device_name, "750")) {'
)
if a7x_old in osrc:
    osrc = osrc.replace(a7x_old, a7x_new, 1)

a8x_old = '    if (strstr(device_name, "810") ||\n        strstr(device_name, "830") ||\n        strstr(device_name, "840") ||\n        strstr(device_name, "850")) {'
a8x_new = (
    '    if (strstr(device_name, "810") || strstr(device_name, "820") || strstr(device_name, "825") || strstr(device_name, "829") ||\n'
    '        strstr(device_name, "830") || strstr(device_name, "835") ||\n'
    '        strstr(device_name, "840") ||\n'
    '        strstr(device_name, "850")) {'
)
if a8x_old in osrc:
    osrc = osrc.replace(a8x_old, a8x_new, 1)

cl_check_old = (
    "        if (err_ != CL_SUCCESS) {                                   \\\n"
    '            GGML_LOG_ERROR("ggml_opencl: %s error %d at %s:%d\\n",  \\\n'
    "                #err, err_, __FILE__, __LINE__);                    \\\n"
    "            GGML_ASSERT(0);                                         \\\n"
    "        }"
)
cl_check_new = (
    "        if (err_ != CL_SUCCESS) {                                   \\\n"
    '            fprintf(stderr, "[KORA-OCL-ERR] %s failed (err=%d) at %s:%d\\n", #err, (int) err_, __FILE__, __LINE__); \\\n'
    "            fflush(stderr);                                         \\\n"
    '            GGML_LOG_ERROR("ggml_opencl: %s error %d at %s:%d\\n",  \\\n'
    "                #err, err_, __FILE__, __LINE__);                    \\\n"
    "            GGML_ASSERT(0);                                         \\\n"
    "        }"
)
if "[KORA-OCL-ERR]" not in osrc and cl_check_old in osrc:
    osrc = osrc.replace(cl_check_old, cl_check_new, 1)

compile_err_old = '        GGML_LOG_ERROR("ggml_opencl: kernel compile error (err=%d)%s%s:\\n\\n%s\\n", err, tag ? " building " : "", tag ? tag : "", program_log);'
compile_err_new = (
    '        fprintf(stderr, "[KORA-OCL-ERR] kernel compile error (err=%d)%s%s:\\n%s\\n", err, tag ? " building " : "", tag ? tag : "", program_log ? program_log : "(empty build log)");\n'
    "        fflush(stderr);\n"
    + compile_err_old
)
if "[KORA-OCL-ERR] kernel compile error" not in osrc and compile_err_old in osrc:
    osrc = osrc.replace(compile_err_old, compile_err_new, 1)

load_start_anchor = '    GGML_LOG_INFO("ggml_opencl: loading OpenCL kernels");'
if "[KORA-OCL] loading OpenCL kernels" not in osrc and load_start_anchor in osrc:
    osrc = osrc.replace(
        load_start_anchor,
        load_start_anchor + "\n"
        '    fprintf(stderr, "[KORA-OCL] loading OpenCL kernels (cache=%s)...\\n", getenv("GGML_OPENCL_KERNEL_CACHE_DIR") ? "on" : "off");\n'
        "    fflush(stderr);",
        1,
    )

load_end_anchor = "    backend_ctx->kernels_loaded = true;\n}"
if "[KORA-OCL] OpenCL kernels loaded successfully" not in osrc and load_end_anchor in osrc:
    osrc = osrc.replace(
        load_end_anchor,
        '    fprintf(stderr, "[KORA-OCL] OpenCL kernels loaded successfully\\n");\n'
        "    fflush(stderr);\n"
        + load_end_anchor,
        1,
    )

ocl_cpp.write_text(osrc, encoding="utf-8")
print(f"Patched {ocl_cpp} with KORA OpenCL safeguards & diagnostics")
PY_SD_PATCH
export SDCPP_SHA="$(git -C /tmp/native-build/sdcpp rev-parse HEAD)"
export SDCPP_SHORT="$(git -C /tmp/native-build/sdcpp rev-parse --short HEAD)"
export SDCPP_DATE="$(git -C /tmp/native-build/sdcpp log -1 --format=%cI)"
export SDCPP_GGML_SHORT="$(git -C /tmp/native-build/sdcpp/ggml rev-parse --short HEAD)"
{
  echo "export SDCPP_SHA=${SDCPP_SHA}"
  echo "export SDCPP_SHORT=${SDCPP_SHORT}"
  echo "export SDCPP_DATE=${SDCPP_DATE}"
  echo "export SDCPP_GGML_SHORT=${SDCPP_GGML_SHORT}"
} >> /tmp/kora-versions.env || true
if [ -n "${GITHUB_ENV:-}" ]; then
  {
    echo "SDCPP_SHA=${SDCPP_SHA}"
    echo "SDCPP_SHORT=${SDCPP_SHORT}"
    echo "SDCPP_DATE=${SDCPP_DATE}"
    echo "SDCPP_GGML_SHORT=${SDCPP_GGML_SHORT}"
  } >> "$GITHUB_ENV"
fi

if [ ! -f /tmp/host-toolchain.cmake ]; then
  printf 'set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_C_COMPILER /usr/bin/cc)\nset(CMAKE_CXX_COMPILER /usr/bin/c++)\n' > /tmp/host-toolchain.cmake
fi

# Cross-compile static 16KB-aligned sd-server & sd-cli with Hexagon NPU + OpenCL (Adreno) + Vulkan GPU + CPU
# inside ghcr.io/snapdragon-toolchain/arm64-android:v0.8 (reusing HEXAGON_SDK_ROOT / HEXAGON_TOOLS_ROOT)
SD_BUILT_HEXAGON=0
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  cat > /tmp/native-build/sdcpp/_build_sd_npu.sh << 'SD_NPU_EOF'
set -e
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK:-$(ls -d /opt/android-ndk* /opt/ndk* /usr/local/android-ndk* 2>/dev/null | head -n 1)}}"
HEX="${HEXAGON_SDK_ROOT:-$(ls -d /opt/hexagon* /opt/Qualcomm/Hexagon_SDK/* /usr/local/hexagon* 2>/dev/null | head -n 1)}"
HEX_TOOLS="$(ls -d "${HEX}/tools/HEXAGON_Tools/"* /opt/Qualcomm/HEXAGON_Tools/* 2>/dev/null | head -n 1 || true)"
GLSLC=$(which glslc 2>/dev/null || find "$NDK" /usr -name glslc 2>/dev/null | head -n 1 || true)
VK_LIB=$(find "$NDK" -path "*/aarch64-linux-android/28/libvulkan.so" 2>/dev/null | head -n 1)
HOST_CC=$(which gcc || which cc || which clang)
HOST_CXX=$(which g++ || which c++ || which clang++)
printf 'set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_C_COMPILER %s)\nset(CMAKE_CXX_COMPILER %s)\n' "$HOST_CC" "$HOST_CXX" > /tmp/host-tc.cmake
echo "SD Container NDK=$NDK HEX=$HEX HEX_TOOLS=$HEX_TOOLS GLSLC=$GLSLC VK_LIB=$VK_LIB"
if [ -z "$GLSLC" ] || [ -z "$VK_LIB" ]; then
  echo "ERROR: Container glslc ($GLSLC) or NDK libvulkan.so ($VK_LIB) missing"
  exit 1
fi
if [ -z "$HEX" ] || [ ! -d "$HEX" ]; then
  echo "ERROR: Container HEXAGON_SDK_ROOT ($HEX) missing"
  exit 1
fi
EXTRA_HEX_FLAGS=()
if [ -n "$HEX_TOOLS" ] && [ -d "$HEX_TOOLS" ]; then
  EXTRA_HEX_FLAGS+=(-DHEXAGON_TOOLS_ROOT="$HEX_TOOLS")
fi
rm -rf build-sd-npu
cmake -S . -B build-sd-npu -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-O3 -march=armv8.7a+fp16+dotprod+i8mm -D_GNU_SOURCE" \
  -DCMAKE_CXX_FLAGS="-O3 -march=armv8.7a+fp16+dotprod+i8mm -D_GNU_SOURCE" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384" \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
  -DBUILD_SHARED_LIBS=OFF \
  -DSD_BUILD_SHARED_LIBS=OFF \
  -DSD_BUILD_SHARED_GGML_LIB=OFF \
  -DSD_USE_UPSTREAM_GGML=OFF \
  -DGGML_STATIC=ON \
  -DGGML_BACKEND_DL=OFF \
  -DPREBUILT_LIB_DIR=android_aarch64 \
  -DGGML_HEXAGON=ON \
  -DHEXAGON_SDK_ROOT="$HEX" \
  "${EXTRA_HEX_FLAGS[@]}" \
  -DGGML_OPENMP=OFF \
  -DGGML_NATIVE=OFF \
  -DSD_OPENSSL=OFF \
  -DSD_WEBP=ON \
  -DSD_WEBM=ON \
  -DSD_USE_SYSTEM_WEBP=OFF \
  -DSD_USE_SYSTEM_WEBM=OFF \
  -DSD_BUILD_EXAMPLES=ON \
  -DSD_SERVER_BUILD_FRONTEND=OFF \
  -DSD_OPENCL=ON \
  -DGGML_OPENCL=ON \
  -DGGML_OPENCL_EMBED_KERNELS=ON \
  -DGGML_OPENCL_USE_ADRENO_KERNELS=ON \
  -DGGML_OPENCL_SMALL_ALLOC=ON \
  -DOpenCL_INCLUDE_DIR=/opt/sd-ocl-sdk/include \
  -DOpenCL_LIBRARY=/opt/sd-ocl-sdk/lib/libOpenCL.a \
  -DSD_VULKAN=ON \
  -DGGML_VULKAN=ON \
  -DGGML_VULKAN_COOPMAT=OFF \
  -DGGML_VULKAN_COOPMAT2=OFF \
  -DVulkan_GLSLC_EXECUTABLE="$GLSLC" \
  -DVulkan_LIBRARY="$VK_LIB" \
  -DVulkan_INCLUDE_DIR=/opt/vk-sdk/include \
  -DSPIRV-Headers_DIR=/opt/vk-sdk/share/cmake/SPIRV-Headers \
  -DGGML_VULKAN_SHADERS_GEN_TOOLCHAIN=/tmp/host-tc.cmake
cmake --build build-sd-npu --target sd-server sd-cli -j"$(nproc)"
for T in $(ninja -C build-sd-npu -t targets all 2>/dev/null | cut -d: -f1 | grep -E '^(ggml-htp.*|htp-v[0-9]+)$' | sort -u); do
  echo "Building SD Hexagon DSP skeleton target: $T"
  cmake --build build-sd-npu --target "$T" -j"$(nproc)"
done
SD_NPU_EOF
  docker run --rm --platform linux/amd64 \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -v /tmp/native-build/sdcpp:/workspace/sdcpp \
    -v /tmp/vk-sdk:/opt/vk-sdk:ro \
    -v /tmp/sd-ocl-sdk:/opt/sd-ocl-sdk:ro \
    -w /workspace/sdcpp \
    ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash /workspace/sdcpp/_build_sd_npu.sh
  SD_BUILT_HEXAGON=1
else
  echo "ERROR: Docker unavailable; cannot build Hexagon NPU skeletons for stable-diffusion.cpp"
  exit 1
fi

SD_BUILD_DIR="/tmp/native-build/sdcpp/build-sd-npu"
SD_BIN=$(find "$SD_BUILD_DIR/bin" -maxdepth 2 -type f -name "sd-server" | head -n 1 || true)
if [ -z "$SD_BIN" ] || [ ! -f "$SD_BIN" ]; then
  echo "ERROR: sd-server binary not found after Hexagon build"
  exit 1
fi
SD_CLI_BIN=$(find "$SD_BUILD_DIR/bin" -maxdepth 2 -type f \( -name "sd-cli" -o -name "sd" \) | head -n 1 || true)
if [ -z "$SD_CLI_BIN" ] || [ ! -f "$SD_CLI_BIN" ]; then
  echo "ERROR: sd-cli binary not found after Hexagon build"
  exit 1
fi
cp "$SD_BIN" "$OUT_DIR"/libsd_server.so
cp "$SD_CLI_BIN" "$OUT_DIR"/libsd_cli.so

# Stage distinct SD Hexagon DSP skeletons (libggml-htp-sd-v*.so) without touching llama.cpp's libggml-htp-v*.so
SD_SKEL_COUNT=0
while IFS= read -r HTP_SO; do
  [ -n "$HTP_SO" ] || continue
  CLEAN_HTP=$(basename "$HTP_SO" | sed -E 's/\.so(\.[0-9]+)+$/.so/')
  cp -f "$HTP_SO" ""$OUT_DIR"/$CLEAN_HTP"
  SD_SKEL_COUNT=$((SD_SKEL_COUNT + 1))
done < <(find "$SD_BUILD_DIR" -type f -name "libggml-htp-sd-*.so*" ! -path "*/ship/*" ! -path "*/CMakeFiles/*" | sort)
if [ "$SD_SKEL_COUNT" -eq 0 ]; then
  echo "ERROR: No libggml-htp-sd-*.so skeletons were produced"
  exit 1
fi
for REQ_ARCH in v79 v81 v85; do
  if [ ! -s ""$OUT_DIR"/libggml-htp-sd-${REQ_ARCH}.so" ]; then
    echo "ERROR: Missing required SD HTP skeleton libggml-htp-sd-${REQ_ARCH}.so"
    exit 1
  fi
done

STRIP_BIN=$(find "$ANDROID_NDK_HOME/toolchains/llvm/prebuilt" -name llvm-strip | head -n 1)
if [ -n "$STRIP_BIN" ]; then
  "$STRIP_BIN" "$OUT_DIR"/libsd_server.so || true
  "$STRIP_BIN" "$OUT_DIR"/libsd_cli.so || true
fi

echo "=== Verifying stable-diffusion.cpp static ELF dynamic links, 16KB alignment & Hexagon skels ==="
readelf -d "$OUT_DIR"/libsd_server.so | grep NEEDED || true
readelf -lW "$OUT_DIR"/libsd_server.so | grep -E "LOAD|GNU_RELRO" || true
readelf -d "$OUT_DIR"/libsd_cli.so | grep NEEDED || true
readelf -lW "$OUT_DIR"/libsd_cli.so | grep -E "LOAD|GNU_RELRO" || true
for ELF in "$OUT_DIR"/libsd_server.so "$OUT_DIR"/libsd_cli.so; do
  readelf -d "$ELF" | grep -q "libvulkan.so"
  if readelf -d "$ELF" | grep -qE "libc\+\+_shared\.so|libOpenCL\.so|libggml\.so|libggml-hexagon\.so|libwebp\.so|libwebm\.so"; then
    echo "ERROR: $ELF has unexpected dynamic library dependency"
    exit 1
  fi
  python3 -c 'import struct,sys; p=sys.argv[1]; f=open(p,"rb"); eh=f.read(64); assert eh[:4]==b"\x7fELF" and eh[4]==2; off,=struct.unpack_from("<Q",eh,32); sz,n=struct.unpack_from("<HH",eh,54); f.seek(off); ph=f.read(sz*n); aligns=[struct.unpack_from("<Q",ph,i*sz+48)[0] for i in range(n) if struct.unpack_from("<I",ph,i*sz)[0]==1]; bad=[hex(a) for a in aligns if a<0x4000]; assert aligns and not bad, f"{p} PT_LOAD align < 16KB (0x4000): {bad}"; print(f"OK {p} PT_LOAD aligns={[hex(a) for a in aligns]}")' "$ELF"
done
for SKEL in "$OUT_DIR"/libggml-htp-sd-*.so; do
  echo "--- HTP Skel: $(basename "$SKEL") ---"
  readelf -h "$SKEL" | grep -E "Machine:|Type:" || true
  readelf -lW "$SKEL" | grep "LOAD" | head -n 4 || true
done
ls -lh "$OUT_DIR"/libsd_*.so "$OUT_DIR"/libggml-htp*.so
echo "Static 16KB Hexagon NPU + OpenCL (Adreno) + Vulkan GPU + CPU sd-server & sd-cli build SUCCEEDED!"
sudo rm -rf /tmp/native-build /tmp/vk-sdk /tmp/ocl-sdk /tmp/sd-ocl-sdk || true
df -h /