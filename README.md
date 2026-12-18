# rona-engine-sdcpp

Prebuilt ARM64 Android native binaries and cross-compilation scripts for `stable-diffusion.cpp` (`libsd_server.so`, `libsd_cli.so`, and `libggml-htp-sd-v*.so` Hexagon DSP skeletons).

## Highlights
- Static 16KB-page-aligned ELF64 binaries (`PT_LOAD.p_align >= 0x4000`).
- Android Hexagon NPU FastRPC `sphal` loader (`libvndksupport.so` -> `android_load_sphal_library("libcdsprpc.so")`) with isolated `libggml-htp-sd-v*.so` skeleton naming.
- Direct Android `dlopen`/`dlsym` OpenCL wrapper for Adreno GPUs + Vulkan GPU + CPU fallback.
- Unbuffered stage timing telemetry, CORS allowlist, and Bearer/X-API-Key authentication support.
