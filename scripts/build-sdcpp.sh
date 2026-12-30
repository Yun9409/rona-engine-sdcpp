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
git init /tmp/native-build/sdcpp
git -C /tmp/native-build/sdcpp remote add origin https://github.com/l3utterfly/stable-diffusion.cpp.git
SDCPP_REF="${SDCPP_REF:-578c4ce85f1b73a5aefe184ec293437727797267}"
git -C /tmp/native-build/sdcpp fetch --depth 1 origin "$SDCPP_REF"
git -C /tmp/native-build/sdcpp checkout FETCH_HEAD
git -C /tmp/native-build/sdcpp submodule update --init --depth 1 ggml thirdparty/libwebp thirdparty/libwebm || \
  git -C /tmp/native-build/sdcpp submodule update --init --recursive
echo "Pinned l3utterfly/stable-diffusion.cpp HEAD: $(git -C /tmp/native-build/sdcpp log -1 --oneline)"
echo "Pinned l3utterfly/ggml HEAD: $(git -C /tmp/native-build/sdcpp/ggml log -1 --oneline)"
# Apply verified Android/Adreno OpenCL + Hexagon NPU + SD server patches on pinned upstream commit (578c4ce) + ggml (416b1432)
python3 - << 'PY_SD_PATCH'
from pathlib import Path

sd_root = Path("/tmp/native-build/sdcpp")

# 1) Distinct SD Hexagon DSP skeleton names (libggml-htp-sd-v*.so) so llama.cpp's libggml-htp-v*.so
#    never collides or gets overwritten (llama.cpp master vs l3utterfly/ggml htp-ops.h opcodes differ)
#    + FastRPC libcdsprpc.so vendor fallback paths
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
old_uri = 'snprintf(htp_uri, sizeof(htp_uri), "file:///libggml-htp-v%u.so?htp_iface_skel_handle_invoke&_modver=1.0", opt_arch);'
new_uri = 'snprintf(htp_uri, sizeof(htp_uri), "file:///libggml-htp-sd-v%u.so?htp_iface_skel_handle_invoke&_modver=1.0", opt_arch);'
if old_uri not in ghex_src:
    raise RuntimeError(f"Missing skel URI anchor in {ghex_cpp}")
ghex_src = ghex_src.replace(old_uri, new_uri, 1)

# Defensive bounds guard on runtime weight repacking (prevents 0x80 / shadow-buffer SIGSEGV)
# and ensure cache_hit re-verifies repacking for disk-reloaded weights under params-backend=all=disk.
gc_sig_anchor = "static ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {"
gc_helper_and_sig = (
    "static void kora_hexagon_safe_repack_tensor(ggml_tensor * weight, ggml_hexagon_session * sess) {\n"
    "    if (weight == nullptr) {\n"
    "        return;\n"
    "    }\n"
    "    ggml_tensor * src0 = htp_is_tile_slice(weight) ? weight->view_src : weight;\n"
    "    if (src0 == nullptr || src0->data == nullptr || src0->buffer == nullptr) {\n"
    "        return;\n"
    "    }\n"
    "    if (htp_needs_repack(src0)) {\n"
    "        if (!ggml_backend_buffer_is_hexagon(src0->buffer)) {\n"
    "            return;\n"
    "        }\n"
    "        auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(src0->buffer->context);\n"
    "        const size_t req_size = ggml_nbytes(src0);\n"
    "        const size_t buf_size = ggml_backend_buffer_get_size(src0->buffer);\n"
    "        if (sbuf == nullptr || sbuf->base() == nullptr || req_size == 0 || buf_size < req_size) {\n"
    "            return;\n"
    "        }\n"
    "        const uintptr_t base_addr = (uintptr_t) sbuf->base();\n"
    "        const uintptr_t data_addr = (uintptr_t) src0->data;\n"
    "        if (data_addr < base_addr || (data_addr - base_addr) > (buf_size - req_size)) {\n"
    "            return;\n"
    "        }\n"
    '        HEX_TRACE("repack.begin tensor=%s bytes=%zu\\n", src0->name, req_size);\n'
    '        HEX_VERBOSE("ggml-hex: %s rt-repack %s|size %zu\\n", sess->c_name(), htp_format_tensor(src0, HTP_OPFMT_TENSOR).c_str(), req_size);\n'
    "        std::vector<uint8_t> raw(req_size);\n"
    "        memcpy(raw.data(), src0->data, raw.size());\n"
    "        htp_repack_tensor_tiled(src0, raw.data(), raw.size());\n"
    "        auto * extra = (htp_tensor_extra *) src0->extra;\n"
    "        if (extra != nullptr) {\n"
    "            extra->flags |= HTP_TENSOR_TILED;\n"
    "        }\n"
    '        HEX_TRACE("repack.end tensor=%s\\n", src0->name);\n'
    "    }\n"
    "    if (src0 != weight && weight->extra && src0->extra) {\n"
    "        auto * extra = static_cast<htp_tensor_extra *>(weight->extra);\n"
    "        extra->flags |= static_cast<htp_tensor_extra *>(src0->extra)->flags & (HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);\n"
    "    }\n"
    "}\n\n"
    + gc_sig_anchor
)
if gc_sig_anchor not in ghex_src:
    raise RuntimeError(f"Missing graph_compute signature anchor in {ghex_cpp}")
ghex_src = ghex_src.replace(gc_sig_anchor, gc_helper_and_sig, 1)

gc_cache_hit_old = (
    "    bool cache_hit = (graph->uid != 0 && sess->cached_uid == graph->uid);\n"
    "    if (cache_hit) {\n"
    "        nodes_ptr = &sess->cached_nodes;\n"
    "    } else {"
)
gc_cache_hit_new = (
    "    bool cache_hit = (graph->uid != 0 && sess->cached_uid == graph->uid);\n"
    "    if (cache_hit) {\n"
    "        nodes_ptr = &sess->cached_nodes;\n"
    "        for (const auto & node : *nodes_ptr) {\n"
    "            if (node.node != nullptr && (node.opcode == HTP_OP_MUL_MAT || node.opcode == HTP_OP_MUL_MAT_ID ||\n"
    "                node.opcode == HTP_OP_MUL_MAT_SEGMENTED || node.opcode == HTP_OP_MUL_MAT_EX || node.opcode == HTP_OP_GET_ROWS)) {\n"
    "                kora_hexagon_safe_repack_tensor(node.node->src[0], sess);\n"
    "                if (node.opcode == HTP_OP_MUL_MAT_EX && ggml_get_op_params_i32(node.node, 4) == GGML_MUL_MAT_EX_SWIGLU) {\n"
    "                    kora_hexagon_safe_repack_tensor(node.node->src[9], sess);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    } else {"
)
if gc_cache_hit_old not in ghex_src:
    raise RuntimeError(f"Missing graph_compute cache_hit anchor in {ghex_cpp}")
ghex_src = ghex_src.replace(gc_cache_hit_old, gc_cache_hit_new, 1)

gc_inline_repack_old = (
    "            if (node.opcode == HTP_OP_MUL_MAT || node.opcode == HTP_OP_MUL_MAT_ID ||\n"
    "                node.opcode == HTP_OP_MUL_MAT_SEGMENTED || node.opcode == HTP_OP_MUL_MAT_EX || node.opcode == HTP_OP_GET_ROWS) {\n"
    "                auto prepare_weight = [&](ggml_tensor * weight) {\n"
    "                    ggml_tensor * src0 = htp_is_tile_slice(weight) ? weight->view_src : weight;\n"
    "                    if (htp_needs_repack(src0)) {\n"
    '                        HEX_TRACE("repack.begin tensor=%s bytes=%zu\\n", src0->name, ggml_nbytes(src0));\n'
    '                        HEX_VERBOSE("ggml-hex: %s rt-repack %s|size %zu\\n", sess->c_name(), htp_format_tensor(src0, HTP_OPFMT_TENSOR).c_str(), ggml_nbytes(src0));\n'
    "                        std::vector<uint8_t> raw(ggml_nbytes(src0));\n"
    "                        memcpy(raw.data(), src0->data, raw.size());\n"
    "                        htp_repack_tensor_tiled(src0, raw.data(), raw.size());\n"
    "                        auto * extra = (htp_tensor_extra *) src0->extra;\n"
    "                        extra->flags |= HTP_TENSOR_TILED;\n"
    '                        HEX_TRACE("repack.end tensor=%s\\n", src0->name);\n'
    "                    }\n"
    "                    if (src0 != weight && weight->extra && src0->extra) {\n"
    "                        auto * extra = static_cast<htp_tensor_extra *>(weight->extra);\n"
    "                        extra->flags |= static_cast<htp_tensor_extra *>(src0->extra)->flags & (HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);\n"
    "                    }\n"
    "                };\n"
    "                prepare_weight(node.node->src[0]);\n"
    "                if (node.opcode == HTP_OP_MUL_MAT_EX && ggml_get_op_params_i32(n, 4) == GGML_MUL_MAT_EX_SWIGLU) {\n"
    "                    prepare_weight(node.node->src[9]);\n"
    "                }\n"
    "            }"
)
gc_inline_repack_new = (
    "            if (node.opcode == HTP_OP_MUL_MAT || node.opcode == HTP_OP_MUL_MAT_ID ||\n"
    "                node.opcode == HTP_OP_MUL_MAT_SEGMENTED || node.opcode == HTP_OP_MUL_MAT_EX || node.opcode == HTP_OP_GET_ROWS) {\n"
    "                kora_hexagon_safe_repack_tensor(node.node->src[0], sess);\n"
    "                if (node.opcode == HTP_OP_MUL_MAT_EX && ggml_get_op_params_i32(n, 4) == GGML_MUL_MAT_EX_SWIGLU) {\n"
    "                    kora_hexagon_safe_repack_tensor(node.node->src[9], sess);\n"
    "                }\n"
    "            }"
)
if gc_inline_repack_old not in ghex_src:
    raise RuntimeError(f"Missing graph_compute inline repack anchor in {ghex_cpp}")
ghex_src = ghex_src.replace(gc_inline_repack_old, gc_inline_repack_new, 1)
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
print("Patched ggml-hexagon with distinct libggml-htp-sd-v*.so skeletons + Android sphal/FastRPC fallback")

# 2) sd-server CLI options (--cors-origins, --api-key, --output-dir, --no-media-view) + auth/CORS + unbuffered stdio + crash signal logger
rt_h = sd_root / "examples/server/runtime.h"
rh_src = rt_h.read_text(encoding="utf-8")
rh_anchor = "    bool color               = false;"
if "cors_origins" not in rh_src:
    if rh_anchor not in rh_src:
        raise RuntimeError(f"Missing SDSvrParams anchor in {rt_h}")
    rh_repl = (
        rh_anchor + "\n"
        "    std::string cors_origins;\n"
        "    std::string api_key;\n"
        "    std::string output_dir;\n"
        "    bool no_media_view       = false;"
    )
    rt_h.write_text(rh_src.replace(rh_anchor, rh_repl, 1), encoding="utf-8")

rt_cpp = sd_root / "examples/server/runtime.cpp"
rc_src = rt_cpp.read_text(encoding="utf-8")
rc_str_anchor = '        {"", "--serve-html-path", "path to HTML file to serve at root (optional)", 0, &serve_html_path},'
rc_bool_anchor = '        {"", "--color", "colors the logging tags according to level", true, &color},'
if "--cors-origins" not in rc_src:
    if rc_str_anchor not in rc_src or rc_bool_anchor not in rc_src:
        raise RuntimeError(f"Missing SDSvrParams::get_options anchors in {rt_cpp}")
    rc_src = rc_src.replace(
        rc_str_anchor,
        rc_str_anchor + "\n"
        '        {"", "--cors-origins", "comma-separated CORS allowlist origins", 0, &cors_origins},\n'
        '        {"", "--api-key", "optional Bearer/X-API-Key token", 0, &api_key},\n'
        '        {"", "--output-dir", "output directory (optional)", 0, &output_dir},',
        1,
    )
    rc_src = rc_src.replace(
        rc_bool_anchor,
        rc_bool_anchor + "\n"
        '        {"", "--no-media-view", "disable media view endpoint", true, &no_media_view},',
        1,
    )
    rt_cpp.write_text(rc_src, encoding="utf-8")

srv = sd_root / "examples/server/main.cpp"
src = srv.read_text(encoding="utf-8")
sig = "int main(int argc, const char** argv) {"
cors_old = (
    "    svr.set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {\n"
    '        std::string origin = req.get_header_value("Origin");\n'
    "        if (origin.empty()) {\n"
    '            origin = "*";\n'
    "        }\n"
    '        res.set_header("Access-Control-Allow-Origin", origin);\n'
    '        res.set_header("Access-Control-Allow-Credentials", "true");\n'
    '        res.set_header("Access-Control-Allow-Methods", "*");\n'
    '        res.set_header("Access-Control-Allow-Headers", "*");\n\n'
    '        if (req.method == "OPTIONS") {\n'
    "            res.status = 204;\n"
    "            return httplib::Server::HandlerResponse::Handled;\n"
    "        }\n"
    "        return httplib::Server::HandlerResponse::Unhandled;\n"
    "    });"
)
if "kora_sd_crash_signal_handler" not in src:
    if sig not in src or cors_old not in src:
        raise RuntimeError(f"Missing main.cpp anchors in {srv}")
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
    cors_new = (
        "    svr.set_pre_routing_handler([&svr_params](const httplib::Request& req, httplib::Response& res) {\n"
        '        std::string origin = req.get_header_value("Origin");\n'
        '        std::string allow_origin = origin.empty() ? "*" : origin;\n'
        "        if (!svr_params.cors_origins.empty()) {\n"
        "            bool matched = false;\n"
        "            std::string first_allowed;\n"
        "            size_t start = 0;\n"
        "            while (start <= svr_params.cors_origins.size()) {\n"
        "                size_t comma = svr_params.cors_origins.find(',', start);\n"
        "                std::string tok = (comma == std::string::npos)\n"
        "                    ? svr_params.cors_origins.substr(start)\n"
        "                    : svr_params.cors_origins.substr(start, comma - start);\n"
        "                size_t b = tok.find_first_not_of(\" \\t\\r\\n\");\n"
        "                size_t e = tok.find_last_not_of(\" \\t\\r\\n\");\n"
        "                if (b != std::string::npos) {\n"
        "                    tok = tok.substr(b, e - b + 1);\n"
        "                    if (first_allowed.empty()) first_allowed = tok;\n"
        '                    if (tok == "*" || (!origin.empty() && tok == origin)) { matched = true; break; }\n'
        "                }\n"
        "                if (comma == std::string::npos) break;\n"
        "                start = comma + 1;\n"
        "            }\n"
        "            if (!origin.empty() && !matched) {\n"
        "                res.status = 403;\n"
        '                res.set_content("{\\"error\\":\\"Origin not allowed\\"}", "application/json");\n'
        "                return httplib::Server::HandlerResponse::Handled;\n"
        "            }\n"
        '            allow_origin = !origin.empty() ? origin : (first_allowed.empty() ? "*" : first_allowed);\n'
        "        }\n"
        '        res.set_header("Access-Control-Allow-Origin", allow_origin);\n'
        '        res.set_header("Access-Control-Allow-Credentials", "true");\n'
        '        res.set_header("Access-Control-Allow-Methods", "*");\n'
        '        res.set_header("Access-Control-Allow-Headers", "*");\n\n'
        '        if (req.method == "OPTIONS") {\n'
        "            res.status = 204;\n"
        "            return httplib::Server::HandlerResponse::Handled;\n"
        "        }\n"
        "        if (!svr_params.api_key.empty()) {\n"
        '            const std::string auth = req.get_header_value("Authorization");\n'
        '            const std::string xkey = req.get_header_value("X-API-Key");\n'
        '            const std::string expected_bearer = "Bearer " + svr_params.api_key;\n'
        "            if (auth != expected_bearer && xkey != svr_params.api_key) {\n"
        "                res.status = 401;\n"
        '                res.set_content("{\\"error\\":\\"Unauthorized\\"}", "application/json");\n'
        "                return httplib::Server::HandlerResponse::Handled;\n"
        "            }\n"
        "        }\n"
        "        return httplib::Server::HandlerResponse::Unhandled;\n"
        "    });"
    )
    src = hdr + src.replace(sig, hook, 1).replace(cors_old, cors_new, 1)
    srv.write_text(src, encoding="utf-8")
    print(f"Patched {srv} with unbuffered stdio, crash logger, CORS allowlist & API key guard")

# 3) MOSS-Image fused proj.qkv LoRA tensor joining
lora_hpp = sd_root / "src/model/adapter/lora.hpp"
if lora_hpp.is_file():
    lsrc = lora_hpp.read_text(encoding="utf-8")
    lora_anchor = "        tensor_preprocessed = true;\n        // I really hate these hardcoded processes."
    if "layers.0.proj.qkv.weight" not in lsrc:
        if lora_anchor not in lsrc:
            raise RuntimeError(f"Expected MOSS LoRA anchor not found in {lora_hpp}")
        moss_join = (
            "        tensor_preprocessed = true;\n"
            "        {\n"
            "            bool fused_qkv = false;\n"
            "            for (const auto& name : model_tensor_names) {\n"
            '                if (contains(name, "layers.0.proj.qkv.weight")) {\n'
            "                    fused_qkv = true;\n"
            "                    break;\n"
            "                }\n"
            "            }\n"
            "            if (fused_qkv) {\n"
            "                static const std::vector<std::pair<std::string, std::string>> parts = {\n"
            '                    {".proj.q.weight", ".proj.qkv.weight"},\n'
            '                    {".proj.k.weight", ".proj.qkv.weight.1"},\n'
            '                    {".proj.v.weight", ".proj.qkv.weight.2"},\n'
            "                };\n"
            "                std::unordered_map<std::string, ggml_tensor*> joined;\n"
            "                size_t moved = 0;\n"
            "                for (auto& [old_name, tensor] : lora_tensors) {\n"
            "                    std::string new_name = old_name;\n"
            "                    for (const auto& part : parts) {\n"
            "                        size_t pos = old_name.find(part.first);\n"
            "                        if (pos == std::string::npos) continue;\n"
            "                        bool whole = true;\n"
            "                        for (const auto& sibling : parts) {\n"
            "                            std::string other = old_name;\n"
            "                            other.replace(pos, part.first.size(), sibling.first);\n"
            "                            whole = whole && lora_tensors.find(other) != lora_tensors.end();\n"
            "                        }\n"
            "                        if (whole) {\n"
            "                            new_name.replace(pos, part.first.size(), part.second);\n"
            "                            moved++;\n"
            "                        }\n"
            "                        break;\n"
            "                    }\n"
            "                    joined[new_name] = tensor;\n"
            "                }\n"
            "                lora_tensors = std::move(joined);\n"
            "                if (moved > 0) {\n"
            '                    LOG_INFO("LoRA q/k/v joined onto fused proj.qkv: %zu tensors, lora_file_path = %s", moved, file_path.c_str());\n'
            "                }\n"
            "            }\n"
            "        }\n"
            "        // I really hate these hardcoded processes."
        )
        lora_hpp.write_text(lsrc.replace(lora_anchor, moss_join, 1), encoding="utf-8")
        print(f"Patched {lora_hpp} with MOSS-Image fused proj.qkv LoRA support")

# 4) Flatten 2D [n, 1] .weight_scale / ._weight_scale / .weight_s_channel if missing
st_cpp = sd_root / "src/model_io/safetensors_io.cpp"
if st_cpp.is_file():
    st_src = st_cpp.read_text(encoding="utf-8")
    st_anchor = '} else if (ends_with(name, ".weight_scale") || ends_with(name, ".weight_s_channel")) {'
    if 'ends_with(name, "._weight_scale")' not in st_src and st_anchor in st_src:
        st_repl = (
            '} else if (ends_with(name, ".weight_scale") || ends_with(name, "._weight_scale") || ends_with(name, ".weight_s_channel")) {\n'
            "            if (tensor_storage.n_dims == 2 && tensor_storage.ne[0] == 1) {\n"
            "                tensor_storage.ne[0]  = tensor_storage.ne[1];\n"
            "                tensor_storage.ne[1]  = 1;\n"
            "                tensor_storage.n_dims = 1;\n"
            "            }"
        )
        st_cpp.write_text(st_src.replace(st_anchor, st_repl, 1), encoding="utf-8")
        print(f"Patched {st_cpp} to flatten 2D [n, 1] weight_scale tensors")

# 5) Exact C++ 3-stage timing logs ([KORA-STAGE] stage / te_ms / dit_ms / vae_ms) in diffusion_engine.cpp & image.cpp
de_cpp = sd_root / "src/pipeline/diffusion_engine.cpp"
de_src = de_cpp.read_text(encoding="utf-8")
te_old = "SDCondition StableDiffusionGGML::get_learned_condition(const ConditionerParams& params) {\n    return conditioning_cache_->get(*cond_stage_model, n_threads, params);\n}"
te_new = (
    "SDCondition StableDiffusionGGML::get_learned_condition(const ConditionerParams& params) {\n"
    '    LOG_INFO("[KORA-STAGE] stage=conditioning");\n'
    "    const int64_t kora_te_t0 = ggml_time_ms();\n"
    "    auto kora_cond = conditioning_cache_->get(*cond_stage_model, n_threads, params);\n"
    '    LOG_INFO("[KORA-STAGE] te_ms=%lld", (long long)(ggml_time_ms() - kora_te_t0));\n'
    "    return kora_cond;\n"
    "}"
)
vae_loop_old = "    for (;;) {\n        int tile_size_w = static_cast<int>(latents.shape()[0]);"
vae_loop_new = (
    '    LOG_INFO("[KORA-STAGE] stage=vae_decode");\n'
    "    const int64_t kora_vae_t0 = ggml_time_ms();\n"
    + vae_loop_old
)
vae_ret_old = "            return decoded;\n        }\n    }\n}"
vae_ret_new = (
    '            LOG_INFO("[KORA-STAGE] vae_ms=%lld tiled=%d", (long long)(ggml_time_ms() - kora_vae_t0), tiling_params.enabled ? 1 : 0);\n'
    + vae_ret_old
)
if te_old not in de_src or vae_loop_old not in de_src or vae_ret_old not in de_src:
    raise RuntimeError(f"Missing [KORA-STAGE] anchors in {de_cpp}")
de_src = de_src.replace(te_old, te_new, 1).replace(vae_loop_old, vae_loop_new, 1).replace(vae_ret_old, vae_ret_new, 1)
de_cpp.write_text(de_src, encoding="utf-8")

img_cpp = sd_root / "src/pipeline/image.cpp"
img_src = img_cpp.read_text(encoding="utf-8")
samp_start_old = "            sd::Tensor<float> x_0 = sd->sample(sd->diffusion_model,"
samp_end_old = '                LOG_INFO("sampling completed, taking %.2fs", (sampling_end - sampling_start) * 1.0f / 1000);'
if samp_start_old not in img_src or samp_end_old not in img_src:
    raise RuntimeError(f"Missing [KORA-STAGE] anchors in {img_cpp}")
img_src = img_src.replace(
    samp_start_old,
    '            LOG_INFO("[KORA-STAGE] stage=sampling");\n' + samp_start_old,
    1,
).replace(
    samp_end_old,
    samp_end_old + '\n                LOG_INFO("[KORA-STAGE] dit_ms=%lld steps=%zu", (long long)(sampling_end - sampling_start), plan.sigmas.size() > 0 ? plan.sigmas.size() - 1 : (size_t)0);',
    1,
)
img_cpp.write_text(img_src, encoding="utf-8")
print("Patched diffusion_engine.cpp & image.cpp with [KORA-STAGE] 3-stage timing logs")

# 6) Minimal KORA OpenCL safeguards on l3utterfly/ggml (797b4b3)
#    (797b4b3 already has fused_qknorm_rope.cl, GGML_OPENCL_YIELD_EVERY, GGML_OPENCL_FA_SPLIT_*, GGML_OPENCL_MM_MAX_GFLOP, dlsym clCreateBufferWithProperties, and 3/4 region.origin fixes)
ocl_cpp = sd_root / "ggml/src/ggml-opencl/ggml-opencl.cpp"
if not ocl_cpp.is_file():
    raise RuntimeError(f"Missing {ocl_cpp}")
osrc = ocl_cpp.read_text(encoding="utf-8")

region4_old = "            region.origin = extrad->offset;\n            region.size = (size_t)M * N * sizeof(float);"
region4_new = "            region.origin = extrad->offset + dst->view_offs;\n            region.size = (size_t)M * N * sizeof(float);"
if region4_old in osrc:
    osrc = osrc.replace(region4_old, region4_new, 1)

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

load_fn_anchor = "static void load_cl_kernels(ggml_backend_opencl_context *backend_ctx) {"
if "static bool kora_ocl_fused_qkv_enabled()" not in osrc:
    if load_fn_anchor not in osrc:
        raise RuntimeError("Missing load_cl_kernels anchor in ggml-opencl.cpp")
    osrc = osrc.replace(
        load_fn_anchor,
        "static bool kora_ocl_fused_qkv_enabled() {\n"
        "    static const bool enabled = [] {\n"
        '        const char * e = getenv("GGML_OPENCL_FUSED_QKV");\n'
        "        return e != nullptr && atoi(e) == 1;\n"
        "    }();\n"
        "    return enabled;\n"
        "}\n\n"
        + load_fn_anchor,
        1,
    )

fused_compile_old = (
    "#ifdef GGML_OPENCL_USE_ADRENO_KERNELS\n"
    "    // fused_qknorm_rope\n"
    "    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {\n"
    "#ifdef GGML_OPENCL_EMBED_KERNELS\n"
    "        const std::string kernel_src {\n"
    '            #include "fused_qknorm_rope.cl.h"\n'
    "        };\n"
    "#else\n"
    '        const std::string kernel_src = read_file("fused_qknorm_rope.cl");\n'
    "#endif\n"
    "        cl_program program = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);\n\n"
    "        CL_CHECK((backend_ctx->kernel_fused_qknorm_rope_f32 =\n"
    '            clCreateKernel(program, "kernel_fused_qknorm_rope_f32", &err), err));\n'
    "        CL_CHECK(clReleaseProgram(program));\n"
    '        GGML_LOG_CONT(".");\n'
    "    }\n"
    "#endif // GGML_OPENCL_USE_ADRENO_KERNELS"
)
fused_compile_new = (
    "#ifdef GGML_OPENCL_USE_ADRENO_KERNELS\n"
    "    // fused_qknorm_rope (runtime-gated & non-fatal)\n"
    "    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO && kora_ocl_fused_qkv_enabled()) {\n"
    "#ifdef GGML_OPENCL_EMBED_KERNELS\n"
    "        const std::string kernel_src {\n"
    '            #include "fused_qknorm_rope.cl.h"\n'
    "        };\n"
    "#else\n"
    '        const std::string kernel_src = read_file("fused_qknorm_rope.cl");\n'
    "#endif\n"
    "        cl_program program = cl_program_cache_try_load(\n"
    "            backend_ctx->program_cache, backend_ctx->context, backend_ctx->device,\n"
    "            kernel_src.c_str(), compile_opts);\n"
    "        if (program == nullptr) {\n"
    "            program = build_program_from_source_ex(\n"
    "                backend_ctx->context, backend_ctx->device,\n"
    '                kernel_src.c_str(), compile_opts, /*fatal=*/false, "fused_qknorm_rope");\n'
    "            if (program != nullptr) {\n"
    "                cl_program_cache_try_save(\n"
    "                    backend_ctx->program_cache, program, backend_ctx->device,\n"
    "                    kernel_src.c_str(), compile_opts);\n"
    "            }\n"
    "        }\n"
    "        if (program != nullptr) {\n"
    '            cl_kernel k = clCreateKernel(program, "kernel_fused_qknorm_rope_f32", &err);\n'
    "            if (err == CL_SUCCESS && k != nullptr) {\n"
    "                backend_ctx->kernel_fused_qknorm_rope_f32 = k;\n"
    "            } else {\n"
    '                fprintf(stderr, "[KORA-OCL-WARN] fused_qknorm_rope clCreateKernel failed (err=%d); disabling QKV fusion\\n", (int) err);\n'
    "                fflush(stderr);\n"
    "                backend_ctx->kernel_fused_qknorm_rope_f32 = nullptr;\n"
    "            }\n"
    "            clReleaseProgram(program);\n"
    "        } else {\n"
    '            fprintf(stderr, "[KORA-OCL-WARN] fused_qknorm_rope kernel build failed; continuing without QKV fusion\\n");\n'
    "            fflush(stderr);\n"
    "            backend_ctx->kernel_fused_qknorm_rope_f32 = nullptr;\n"
    "        }\n"
    '        GGML_LOG_CONT(".");\n'
    "    }\n"
    "#endif // GGML_OPENCL_USE_ADRENO_KERNELS"
)
if fused_compile_old not in osrc:
    raise RuntimeError("Missing fused_qknorm_rope compile anchor in ggml-opencl.cpp")
osrc = osrc.replace(fused_compile_old, fused_compile_new, 1)

fused_dispatch_old = "        if (!backend_ctx->disable_fusion && backend_ctx->kernel_fused_qknorm_rope_f32 &&\n            node->op == GGML_OP_RMS_NORM && node->src[0]->op == GGML_OP_VIEW) {"
fused_dispatch_new = "        if (kora_ocl_fused_qkv_enabled() && !backend_ctx->disable_fusion && backend_ctx->kernel_fused_qknorm_rope_f32 &&\n            node->op == GGML_OP_RMS_NORM && node->src[0]->op == GGML_OP_VIEW) {"
if fused_dispatch_old not in osrc:
    raise RuntimeError("Missing fused_qknorm_rope dispatch anchor in ggml-opencl.cpp")
osrc = osrc.replace(fused_dispatch_old, fused_dispatch_new, 1)

nm_yield_old = 'static int  nm_yield_every() { static const int v = [] { const char * e = getenv("GGML_OPENCL_YIELD_EVERY"); return e ? atoi(e) : 0; }(); return v; }\nstatic int  nm_yield_us()    { static const int v = [] { const char * e = getenv("GGML_OPENCL_YIELD_US"); return e ? atoi(e) : 2000; }(); return v; }'
nm_yield_new = (
    nm_yield_old + "\n"
    'static int64_t kora_ocl_slice_us()  { static const int64_t v = [] { const char * e = getenv("GGML_OPENCL_YIELD_SLICE_US"); return e ? (int64_t) atoll(e) : 0; }(); return v; }\n'
    "static int64_t & kora_ocl_last_us() { static int64_t t = 0; return t; }\n"
    "static inline int64_t kora_ocl_now_us() {\n"
    "    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();\n"
    "}"
)
nm_yield_body_old = "static double nm_yield_now(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * node, bool chunk = false) {\n    const auto t0 = std::chrono::steady_clock::now();"
nm_yield_body_new = (
    "static double nm_yield_now(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * node, bool chunk = false) {\n"
    "    const int64_t slice = kora_ocl_slice_us();\n"
    "    if (slice > 0) {\n"
    "        const int64_t now = kora_ocl_now_us();\n"
    "        int64_t & last = kora_ocl_last_us();\n"
    "        if (last == 0) { last = now; return 0.0; }\n"
    "        if (now - last < slice) { return 0.0; }\n"
    "    }\n"
    "    const auto t0 = std::chrono::steady_clock::now();"
)
nm_yield_ret_old = "    if (nm_yield_us() > 0) {\n        std::this_thread::sleep_for(std::chrono::microseconds(nm_yield_us()));\n    }\n    return ms;"
nm_yield_ret_new = (
    "    if (nm_yield_us() > 0) {\n"
    "        std::this_thread::sleep_for(std::chrono::microseconds(nm_yield_us()));\n"
    "    }\n"
    "    if (slice > 0) {\n"
    "        kora_ocl_last_us() = kora_ocl_now_us();\n"
    "    }\n"
    "    return ms;"
)
if nm_yield_old not in osrc or nm_yield_body_old not in osrc or nm_yield_ret_old not in osrc:
    raise RuntimeError("Missing nm_yield_now anchors in ggml-opencl.cpp")
osrc = osrc.replace(nm_yield_old, nm_yield_new, 1).replace(nm_yield_body_old, nm_yield_body_new, 1).replace(nm_yield_ret_old, nm_yield_ret_new, 1)

# Immediate unbuffered stderr visibility for OpenCL kernel compile errors, CL_CHECK failures, and load progress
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

create_prog_err_old = (
    "        if(err < 0) {\n"
    '            GGML_LOG_ERROR("OpenCL error creating program");\n'
    "            if (fatal) exit(1);\n"
    "            return NULL;\n"
    "        }"
)
create_prog_err_new = (
    "        if(err < 0) {\n"
    '            fprintf(stderr, "[KORA-OCL-ERR] clCreateProgramWithSource failed (err=%d)%s%s\\n", err, tag ? " building " : "", tag ? tag : "");\n'
    "            fflush(stderr);\n"
    '            GGML_LOG_ERROR("OpenCL error creating program");\n'
    "            if (fatal) exit(1);\n"
    "            return NULL;\n"
    "        }"
)
if "clCreateProgramWithSource failed" not in osrc and create_prog_err_old in osrc:
    osrc = osrc.replace(create_prog_err_old, create_prog_err_new, 1)

compile_err_old = '        GGML_LOG_ERROR("ggml_opencl: kernel compile error (err=%d)%s%s:\\n\\n%s\\n", err, tag ? " building " : "", tag ? tag : "", program_log);'
compile_err_new = (
    '        fprintf(stderr, "[KORA-OCL-ERR] kernel compile error (err=%d)%s%s:\\n%s\\n", err, tag ? " building " : "", tag ? tag : "", program_log ? program_log : "(empty build log)");\n'
    "        fflush(stderr);\n"
    + compile_err_old
)
if "[KORA-OCL-ERR] kernel compile error" not in osrc and compile_err_old in osrc:
    osrc = osrc.replace(compile_err_old, compile_err_new, 1)

cache_save_old = (
    "    if (p != nullptr) {\n"
    "        cl_program_cache_try_save(backend_ctx->program_cache, p, dev, program_buffer, compile_opts);\n"
    "    }"
)
cache_save_new = (
    "    if (p != nullptr) {\n"
    "        cl_program_cache_try_save(backend_ctx->program_cache, p, dev, program_buffer, compile_opts);\n"
    "        static int kora_ocl_built_cnt = 0;\n"
    "        ++kora_ocl_built_cnt;\n"
    "        if (kora_ocl_built_cnt == 1 || kora_ocl_built_cnt % 15 == 0) {\n"
    '            fprintf(stderr, "[KORA-OCL] compiled OpenCL kernel program #%d\\n", kora_ocl_built_cnt);\n'
    "            fflush(stderr);\n"
    "        }\n"
    "    }"
)
if "kora_ocl_built_cnt" not in osrc and cache_save_old in osrc:
    osrc = osrc.replace(cache_save_old, cache_save_new, 1)

load_start_anchor = '    GGML_LOG_INFO("ggml_opencl: loading OpenCL kernels");'
if "[KORA-OCL] loading OpenCL kernels" not in osrc and load_start_anchor in osrc:
    osrc = osrc.replace(
        load_start_anchor,
        load_start_anchor + "\n"
        '    fprintf(stderr, "[KORA-OCL] loading OpenCL kernels (cache=%s, qkvFuse=%d)...\\n", getenv("GGML_OPENCL_KERNEL_CACHE_DIR") ? "on" : "off", kora_ocl_fused_qkv_enabled() ? 1 : 0);\n'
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

# OpenCL Adreno precompiled binary kernel toggle (with automatic fallback if unsupported/fetch fails)
SD_OPENCL_BIN_KERNELS="${SD_OPENCL_BIN_KERNELS:-ON}"
# Keep GGML_OPENMP=OFF by default on Android NDK static builds (BUILD_SHARED_LIBS=OFF, c++_static):
# enabling OpenMP links libomp.so dynamically (breaking static ELF invariants) and causes thread
# contention with ggml's own pthread pool on big.LITTLE Android CPUs. Use ggml's native pthread pool +
# GGML_CPU_KLEIDIAI=ON + GGML_LLAMAFILE=ON instead. Opt-in via SD_ENABLE_OPENMP=ON only if static libomp is verified.
SD_ENABLE_OPENMP="${SD_ENABLE_OPENMP:-OFF}"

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
SD_OPENCL_BIN_KERNELS="${SD_OPENCL_BIN_KERNELS:-ON}"
SD_ENABLE_OPENMP="${SD_ENABLE_OPENMP:-OFF}"
printf 'set(CMAKE_SYSTEM_NAME Linux)\nset(CMAKE_C_COMPILER %s)\nset(CMAKE_CXX_COMPILER %s)\n' "$HOST_CC" "$HOST_CXX" > /tmp/host-tc.cmake
echo "SD Container NDK=$NDK HEX=$HEX HEX_TOOLS=$HEX_TOOLS GLSLC=$GLSLC VK_LIB=$VK_LIB ADRENO_BIN_KERNELS=$SD_OPENCL_BIN_KERNELS OPENMP=$SD_ENABLE_OPENMP"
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
HAS_OCL_BIN_FETCH=0
if grep -rq "GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH" ggml/CMakeLists.txt ggml/src/ggml-opencl/CMakeLists.txt 2>/dev/null; then
  HAS_OCL_BIN_FETCH=1
fi
configure_sd_npu() {
  local kleidi_flag="$1"
  local llamafile_flag="$2"
  local ocl_bin_flag="$3"
  local extra_ocl_flags=(-DGGML_OPENCL_USE_ADRENO_BIN_KERNELS="$ocl_bin_flag")
  if [ "$HAS_OCL_BIN_FETCH" -eq 1 ]; then
    extra_ocl_flags+=(-DGGML_OPENCL_ADRENO_BIN_KERNELS_FETCH="$ocl_bin_flag")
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
    ${EXTRA_HEX_FLAGS[@]+"${EXTRA_HEX_FLAGS[@]}"} \
    -DGGML_CPU_KLEIDIAI="$kleidi_flag" \
    -DGGML_LLAMAFILE="$llamafile_flag" \
    -DGGML_OPENMP="$SD_ENABLE_OPENMP" \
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
    "${extra_ocl_flags[@]}" \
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
}
try_sd_npu_build() {
  local kleidi_flag="$1"
  local llamafile_flag="$2"
  local ocl_bin_flag="$3"
  echo "=== Attempting SD NPU build: KLEIDIAI=$kleidi_flag LLAMAFILE=$llamafile_flag ADRENO_BIN_KERNELS=$ocl_bin_flag (fetch=$HAS_OCL_BIN_FETCH) OPENMP=$SD_ENABLE_OPENMP ==="
  configure_sd_npu "$kleidi_flag" "$llamafile_flag" "$ocl_bin_flag" \
    && cmake --build build-sd-npu --target sd-server sd-cli -j"$(nproc)"
}
build_sd_npu_with_fallbacks() {
  if try_sd_npu_build ON ON "$SD_OPENCL_BIN_KERNELS"; then
    return 0
  fi
  if [ "$SD_OPENCL_BIN_KERNELS" = "ON" ]; then
    echo "Fallback (sd-npu): retrying with GGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF..."
    if try_sd_npu_build ON ON OFF; then
      return 0
    fi
  fi
  echo "Fallback (sd-npu): retrying with GGML_CPU_KLEIDIAI=OFF..."
  if try_sd_npu_build OFF ON "$SD_OPENCL_BIN_KERNELS"; then
    return 0
  fi
  echo "Fallback (sd-npu): retrying with GGML_LLAMAFILE=OFF..."
  if try_sd_npu_build ON OFF "$SD_OPENCL_BIN_KERNELS"; then
    return 0
  fi
  echo "Fallback (sd-npu): retrying safe baseline flags (KLEIDIAI=OFF LLAMAFILE=OFF ADRENO_BIN_KERNELS=OFF)..."
  if try_sd_npu_build OFF OFF OFF; then
    return 0
  fi
  return 1
}
build_sd_npu_with_fallbacks
for T in $(ninja -C build-sd-npu -t targets all 2>/dev/null | cut -d: -f1 | grep -E '^(ggml-htp.*|htp-v[0-9]+)$' | sort -u); do
  echo "Building SD Hexagon DSP skeleton target: $T"
  cmake --build build-sd-npu --target "$T" -j"$(nproc)"
done
SD_NPU_EOF
  docker run --rm --platform linux/amd64 \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e SD_OPENCL_BIN_KERNELS="$SD_OPENCL_BIN_KERNELS" \
    -e SD_ENABLE_OPENMP="$SD_ENABLE_OPENMP" \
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
  if [ "${SD_ENABLE_OPENMP:-OFF}" != "ON" ] && readelf -d "$ELF" | grep -q "libomp\.so"; then
    echo "ERROR: $ELF unexpectedly depends on libomp.so"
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
