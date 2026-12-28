// Se concatena tras osir_dot.c y el MSL emitido por osir-llvm.
#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>

// Caché persistente de binarios Metal en disco (OSIR_METAL_CACHE; "0" o sin HOME la desactivan).
// Cada núcleo se guarda aparte por SHA-256 del MSL y sus opciones, dentro de un directorio propio
// por GPU y versión de macOS, con publicación atómica (archivo temporal + rename).
static int metal_cache_ro;
static uint64_t metal_cache_seq;

static int metal_mkdir_p(const char *path) {
    char buf[1024];
    const size_t len = strlen(path);
    if (!len || len >= sizeof buf) return -1;
    memcpy(buf, path, len + 1);
    for (char *p = buf + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST) return -1;
    struct stat st;
    return stat(buf, &st) == 0 && S_ISDIR(st.st_mode) ? 0 : -1;
}

static int metal_cache_dir(id<MTLDevice> dev, char *out, size_t cap) {
    const char *base = getenv("OSIR_METAL_CACHE");
    char home_buf[1024];
    if (base) {
        if (base[0] == '0' && base[1] == '\0') return -1;
        if (!base[0]) base = NULL;
    }
    if (!base) {
        const char *home = getenv("HOME");
        if (!home || !home[0]) return -1;
        const int hn = snprintf(home_buf, sizeof home_buf, "%s/.cache/osir/metal", home);
        if (hn <= 0 || (size_t)hn >= sizeof home_buf) return -1;
        base = home_buf;
    }
    size_t blen = strlen(base);
    while (blen > 1 && base[blen - 1] == '/') --blen;
    if (!blen || blen >= 768) return -1;
    const char *raw_name = dev.name ? dev.name.UTF8String : "metal";
    if (!raw_name || !raw_name[0]) raw_name = "metal";
    char dev_key[128];
    size_t j = 0;
    for (size_t i = 0; raw_name[i] && j + 1 < sizeof dev_key; ++i) {
        const unsigned char c = (unsigned char)raw_name[i];
        const int ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                       (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
        dev_key[j++] = ok ? (char)c : '_';
    }
    dev_key[j] = '\0';
    const NSOperatingSystemVersion v = [NSProcessInfo processInfo].operatingSystemVersion;
    const int n = snprintf(out, cap, "%.*s/%s-macos%ld.%ld.%ld-v1",
                           (int)blen, base, dev_key,
                           (long)v.majorVersion, (long)v.minorVersion, (long)v.patchVersion);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static void metal_sha256_feed(CC_SHA256_CTX *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    while (len > 0) {
        const CC_LONG chunk = len > UINT32_MAX ? UINT32_MAX : (CC_LONG)len;
        CC_SHA256_Update(ctx, p, chunk);
        p += chunk;
        len -= chunk;
    }
}

static int metal_cache_file(const char *dir, const char *fn_name, const char *source,
                            int safe_math, int mult32, unsigned nax_caps, char *out, size_t cap) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t flags = (uint8_t)((safe_math ? 1 : 0) | (mult32 ? 2 : 0));
    const uint32_t caps = (uint32_t)nax_caps;
    metal_sha256_feed(&ctx, fn_name, strlen(fn_name) + 1);
    metal_sha256_feed(&ctx, &flags, 1);
    metal_sha256_feed(&ctx, &caps, sizeof caps);
    metal_sha256_feed(&ctx, source, strlen(source) + 1);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static const char hex[] = "0123456789abcdef";
    char sha[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        sha[2 * i] = hex[digest[i] >> 4];
        sha[2 * i + 1] = hex[digest[i] & 0x0f];
    }
    sha[sizeof sha - 1] = '\0';
    const int n = snprintf(out, cap, "%s/%s.mtlarchive", dir, sha);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static void metal_cache_save(id<MTLDevice> dev, MTLComputePipelineDescriptor *cpd,
                             const char *dir, const char *path) API_AVAILABLE(macos(11.0)) {
    if (__atomic_load_n(&metal_cache_ro, __ATOMIC_RELAXED)) return;
    if (metal_mkdir_p(dir) != 0 || access(dir, W_OK) != 0) {
        if (errno == EACCES || errno == EROFS || errno == EPERM)
            __atomic_store_n(&metal_cache_ro, 1, __ATOMIC_RELAXED);
        return;
    }
    MTLBinaryArchiveDescriptor *wdesc = [MTLBinaryArchiveDescriptor new];
    id<MTLBinaryArchive> warch = [dev newBinaryArchiveWithDescriptor:wdesc error:NULL];
    if (!warch || ![warch addComputePipelineFunctionsWithDescriptor:cpd error:NULL]) return;
    char tmp_path[1408];
    const uint64_t seq = __atomic_fetch_add(&metal_cache_seq, 1, __ATOMIC_RELAXED);
    const int tn = snprintf(tmp_path, sizeof tmp_path, "%s.tmp.%ld.%llu",
                            path, (long)getpid(), (unsigned long long)seq);
    if (tn <= 0 || (size_t)tn >= sizeof tmp_path) return;
    NSString *tmp_ns = [NSString stringWithUTF8String:tmp_path];
    NSURL *tmp_url = tmp_ns ? [NSURL fileURLWithPath:tmp_ns] : nil;
    if (!tmp_url) return;
    if ([warch serializeToURL:tmp_url error:NULL]) {
        if (rename(tmp_path, path) != 0) {
            const int err = errno;
            unlink(tmp_path);
            if (err == EACCES || err == EROFS || err == EPERM)
                __atomic_store_n(&metal_cache_ro, 1, __ATOMIC_RELAXED);
        }
    } else {
        unlink(tmp_path);
    }
}

static id<MTLComputePipelineState> metal_compile_pipeline_from_fn(
    id<MTLDevice> dev, id<MTLFunction> fn, const char *fn_name, const char *source,
    int safe_math, int mult32, unsigned nax_caps, NSError **out_error) {
    MTLComputePipelineDescriptor *cpd = [MTLComputePipelineDescriptor new];
    cpd.computeFunction = fn;
    cpd.threadGroupSizeIsMultipleOfThreadExecutionWidth = mult32 ? YES : NO;
    char cache_dir[1024];
    char arch_path[1280];
    int have_path = 0;
    id<MTLComputePipelineState> pipeline = nil;
    if (@available(macOS 11.0, *)) {
        if (metal_cache_dir(dev, cache_dir, sizeof cache_dir) == 0 &&
            metal_cache_file(cache_dir, fn_name, source, safe_math, mult32, nax_caps, arch_path, sizeof arch_path) == 0) {
            have_path = 1;
            if (access(arch_path, R_OK) == 0) {
                NSString *ns_path = [NSString stringWithUTF8String:arch_path];
                NSURL *arch_url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
                if (arch_url) {
                    MTLBinaryArchiveDescriptor *bdesc = [MTLBinaryArchiveDescriptor new];
                    bdesc.url = arch_url;
                    id<MTLBinaryArchive> arch = [dev newBinaryArchiveWithDescriptor:bdesc error:NULL];
                    if (arch) {
                        cpd.binaryArchives = @[arch];
                        pipeline = [dev newComputePipelineStateWithDescriptor:cpd
                                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                   reflection:nil
                                                                        error:NULL];
                    }
                }
            }
        }
    }
    if (!pipeline) {
        if (@available(macOS 11.0, *)) cpd.binaryArchives = nil;
        pipeline = [dev newComputePipelineStateWithDescriptor:cpd
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:out_error];
        if (pipeline && have_path) {
            if (@available(macOS 11.0, *)) metal_cache_save(dev, cpd, cache_dir, arch_path);
        }
    }
    return pipeline;
}

enum {
    OSIR_NAX_BASE = 1u,
    OSIR_NAX_64X64 = 2u,
    OSIR_NAX_8X32 = 4u,
    OSIR_NAX_INT8 = 8u,
    OSIR_NAX_BF16 = 16u,
    OSIR_NAX_FA = 32u,
};

static int metal_env_off(const char *var) {
    const char *e = getenv(var);
    return e && e[0] == '0' && e[1] == '\0';
}

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
static int metal_nax_probe_uno(id<MTLDevice> dev, const char *nombre, const char *probe,
                               const char *fn_name, unsigned check_tg_min) API_AVAILABLE(macos(26.0)) {
    @autoreleasepool {
        NSError *error = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.preprocessorMacros = @{ @"OSIR_USE_NAX": @1 };
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(probe) options:opts error:&error];
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:@(fn_name)] : nil;
        id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        const int ok = ps &&
            ps.threadExecutionWidth == 32 &&
            ps.maxTotalThreadsPerThreadgroup >= check_tg_min &&
            ps.staticThreadgroupMemoryLength <= 32768;
        if (!ok && getenv("OSIR_TRACE_DEVICES")) {
            if (error) {
                fprintf(stderr, "osir: sonda Metal 4 NAX %s fallida: %s\n",
                        nombre, error.localizedDescription.UTF8String);
            } else if (ps) {
                fprintf(stderr, "osir: sonda Metal 4 NAX %s fallida (ew=%lu maxT=%lu tg=%lu)\n",
                        nombre,
                        (unsigned long)ps.threadExecutionWidth,
                        (unsigned long)ps.maxTotalThreadsPerThreadgroup,
                        (unsigned long)ps.staticThreadgroupMemoryLength);
            } else {
                fprintf(stderr, "osir: sonda Metal 4 NAX %s fallida (sin detalle)\n", nombre);
            }
        }
        return ok ? 1 : 0;
    }
}
#endif

// Comprueba una sola vez qué formas y tipos Metal 4 NAX admite esta GPU y SDK.
// Bit 1: base (16x32x128 + 32x64x256, uint4b_format);
// bit 2: 64x64x128 (uint4b_format);
// bit 4: 8x32x128 (uint4b_format);
// bit 8: 64x64x128 int8_t -> int32 (threadgroup x threadgroup);
// bit 16: bfloat (8x32x128, 16x32x128 y 32x64x128 -> float);
// bit 32: flash attention half (32x64x128 y 32x128x64 -> float).
static unsigned metal_nax_caps(id<MTLDevice> dev) {
    static int nax_caps_estado = -1; // -1: sin probar, >= 0: máscara de bits
    if (nax_caps_estado >= 0) return (unsigned)nax_caps_estado;
    if (!dev) return 0u;
    if (metal_env_off("OSIR_METAL_NAX")) {
        nax_caps_estado = 0;
        return 0u;
    }
    const char *env = getenv("OSIR_METAL_NAX");
    const int force = (env && env[0] == '1' && env[1] == '\0');
    if (!force) {
        const char *name = dev && dev.name ? dev.name.UTF8String : NULL;
        if (!name || (!strstr(name, "M5") && !strstr(name, "M6") &&
                      !strstr(name, "A19") && !strstr(name, "A20"))) {
            nax_caps_estado = 0;
            return 0u;
        }
    }
    unsigned caps = 0u;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        static const char probe_base[] =
            "#pragma METAL fp math_mode(safe)\n"
            "#pragma METAL fp contract(off)\n"
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "kernel void osir_nax_probe(device uchar* qw [[buffer(0)]],\n"
            "                           device float* out [[buffer(1)]],\n"
            "                           uint tid [[thread_index_in_threadgroup]]) {\n"
            "\tthreadgroup half osir_xh[32 * 256] __attribute__((aligned(16)));\n"
            "\tthreadgroup float osir_red[16 * 32];\n"
            "\tif (tid < 32u) osir_xh[tid] = half(0.0h);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d1 = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t16, 32, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
            "\tmpp::tensor_ops::matmul2d<d1, metal::execution_simdgroup> op1;\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tA1(osir_xh, dextents<int, 2>(128, 16));\n"
            "\ttensor<device uint4b_format, dextents<int, 2>, tensor_inline> B((device uchar*)qw, dextents<int, 2>(256, 64));\n"
            "\tauto tB1 = B.template slice<128, 32>(0, 0);\n"
            "\tauto cT1 = op1.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA1)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB1)>, float>();\n"
            "\top1.run(tA1, tB1, cT1);\n"
            "\tconstexpr auto d1_mac = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t16, 32, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
            "\tmpp::tensor_ops::matmul2d<d1_mac, metal::execution_simdgroup> op1_mac;\n"
            "\top1_mac.run(tA1, tB1, cT1);\n"
            "\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> tRed(osir_red, dextents<int, 2>(32, 16));\n"
            "\tcT1.store(tRed);\n"
            "\tconst int i1 = cT1.get_capacity() > 0 && cT1.is_valid_element(short(0)) ? cT1.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tconstexpr auto d2 = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t32, 64, 256, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
            "\tmpp::tensor_ops::matmul2d<d2, metal::execution_simdgroups<4>> op2;\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tA2(osir_xh, dextents<int, 2>(256, 32));\n"
            "\tauto tB2 = B.template slice<256, 64>(0, 0);\n"
            "\tauto cT2 = op2.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA2)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB2)>, float>();\n"
            "\top2.run(tA2, tB2, cT2);\n"
            "\ttensor<device float, dextents<int, 2>, tensor_inline> tOut(out, dextents<int, 2>(64, 32));\n"
            "\tcT2.store(tOut);\n"
            "\tconst int i2 = cT2.get_capacity() > 0 && cT2.is_valid_element(short(0)) ? cT2.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tif (tid == 0u) out[0] = float(i1 + i2) + osir_red[0];\n"
            "}\n";
        static const char probe_64x64[] =
            "#pragma METAL fp math_mode(safe)\n"
            "#pragma METAL fp contract(off)\n"
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "kernel void osir_nax_probe_64(device uchar* qw [[buffer(0)]],\n"
            "                              device float* out [[buffer(1)]],\n"
            "                              uint tid [[thread_index_in_threadgroup]]) {\n"
            "\tthreadgroup half osir_xh[64 * 128] __attribute__((aligned(16)));\n"
            "\tif (tid < 32u) osir_xh[tid] = half(0.0h);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t64, 64, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
            "\tconstexpr auto d_mac = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t64, 64, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
            "\tmpp::tensor_ops::matmul2d<d, metal::execution_simdgroups<4>> op;\n"
            "\tmpp::tensor_ops::matmul2d<d_mac, metal::execution_simdgroups<4>> op_mac;\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tA(osir_xh, dextents<int, 2>(128, 64));\n"
            "\ttensor<device uint4b_format, dextents<int, 2>, tensor_inline> B((device uchar*)qw, dextents<int, 2>(128, 64));\n"
            "\tauto tB = B.template slice<128, 64>(0, 0);\n"
            "\tauto cT = op.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB)>, float>();\n"
            "\top.run(tA, tB, cT);\n"
            "\top_mac.run(tA, tB, cT);\n"
            "\ttensor<device float, dextents<int, 2>, tensor_inline> tOut(out, dextents<int, 2>(64, 64));\n"
            "\tcT.store(tOut);\n"
            "\tconst int i = cT.get_capacity() > 0 && cT.is_valid_element(short(0)) ? cT.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tif (tid == 0u) out[0] = float(i);\n"
            "}\n";
        static const char probe_8x32[] =
            "#pragma METAL fp math_mode(safe)\n"
            "#pragma METAL fp contract(off)\n"
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "kernel void osir_nax_probe_8(device uchar* qw [[buffer(0)]],\n"
            "                             device float* out [[buffer(1)]],\n"
            "                             uint tid [[thread_index_in_threadgroup]]) {\n"
            "\tthreadgroup half osir_xh[8 * 128] __attribute__((aligned(16)));\n"
            "\tthreadgroup float osir_red[8 * 32];\n"
            "\tif (tid < 32u) osir_xh[tid] = half(0.0h);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t8, 32, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
            "\tconstexpr auto d_mac = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t8, 32, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
            "\tmpp::tensor_ops::matmul2d<d, metal::execution_simdgroup> op;\n"
            "\tmpp::tensor_ops::matmul2d<d_mac, metal::execution_simdgroup> op_mac;\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tA(osir_xh, dextents<int, 2>(128, 8));\n"
            "\ttensor<device uint4b_format, dextents<int, 2>, tensor_inline> B((device uchar*)qw, dextents<int, 2>(128, 32));\n"
            "\tauto tB = B.template slice<128, 32>(0, 0);\n"
            "\tauto cT = op.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB)>, float>();\n"
            "\top.run(tA, tB, cT);\n"
            "\top_mac.run(tA, tB, cT);\n"
            "\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> tRed(osir_red, dextents<int, 2>(32, 8));\n"
            "\tcT.store(tRed);\n"
            "\tconst int i = cT.get_capacity() > 0 && cT.is_valid_element(short(0)) ? cT.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tif (tid == 0u) out[0] = float(i) + osir_red[0];\n"
            "}\n";
        static const char probe_int8[] =
            "#pragma METAL fp math_mode(safe)\n"
            "#pragma METAL fp contract(off)\n"
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "kernel void osir_nax_probe_i8(device int8_t* src [[buffer(0)]],\n"
            "                              device float* out [[buffer(1)]],\n"
            "                              uint tid [[thread_index_in_threadgroup]]) {\n"
            "\tthreadgroup int8_t osir_xq[64 * 128] __attribute__((aligned(16)));\n"
            "\tthreadgroup int8_t osir_bq[64 * 128] __attribute__((aligned(16)));\n"
            "\tif (tid < 32u) { osir_xq[tid] = src[tid]; osir_bq[tid] = src[tid]; }\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t64, 64, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
            "\tmpp::tensor_ops::matmul2d<d, metal::execution_simdgroups<4>> op;\n"
            "\ttensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tA(osir_xq, dextents<int, 2>(128, 64));\n"
            "\ttensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> tB(osir_bq, dextents<int, 2>(128, 64));\n"
            "\tauto cI = op.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB)>, int>();\n"
            "\top.run(tA, tB, cI);\n"
            "\tconst int i = cI.get_capacity() > 0 && cI.is_valid_element(short(0)) ? cI.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tconst int v = cI.get_capacity() > 0 && cI.is_valid_element(short(0)) ? cI[short(0)] : 0;\n"
            "\tif (tid == 0u) out[0] = float(i + v);\n"
            "}\n";
        static const char probe_bf16[] =
            "#pragma METAL fp math_mode(safe)\n"
            "#pragma METAL fp contract(off)\n"
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "kernel void osir_nax_probe_bf16(device bfloat* w [[buffer(0)]],\n"
            "                                device float* out [[buffer(1)]],\n"
            "                                uint tid [[thread_index_in_threadgroup]]) {\n"
            "\tthreadgroup bfloat osir_xb[32 * 128] __attribute__((aligned(16)));\n"
            "\tthreadgroup float osir_red[16 * 32];\n"
            "\tif (tid < 32u) osir_xb[tid] = w[tid];\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d8 = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t8, 32, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
            "\tmpp::tensor_ops::matmul2d<d8, metal::execution_simdgroup> op8;\n"
            "\ttensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tA8(osir_xb, dextents<int, 2>(128, 8));\n"
            "\ttensor<device bfloat, dextents<int, 2>, tensor_inline> tB8(w, dextents<int, 2>(128, 32));\n"
            "\tauto c8 = op8.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA8)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB8)>, float>();\n"
            "#pragma clang loop unroll(full)\n"
            "\tfor (short k = 0; k < c8.get_capacity(); ++k) if (c8.is_valid_element(k)) c8[k] = 0.0f;\n"
            "\top8.run(tA8, tB8, c8);\n"
            "\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> tRed8(osir_red, dextents<int, 2>(32, 8));\n"
            "\tc8.store(tRed8);\n"
            "\tconst int i8 = c8.get_capacity() > 0 && c8.is_valid_element(short(0)) ? c8.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconst float r8 = osir_red[0];\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d16 = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t16, 32, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
            "\tmpp::tensor_ops::matmul2d<d16, metal::execution_simdgroup> op16;\n"
            "\ttensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tA16(osir_xb, dextents<int, 2>(128, 16));\n"
            "\ttensor<device bfloat, dextents<int, 2>, tensor_inline> tB16(w, dextents<int, 2>(128, 32));\n"
            "\tauto c16 = op16.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA16)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB16)>, float>();\n"
            "#pragma clang loop unroll(full)\n"
            "\tfor (short k = 0; k < c16.get_capacity(); ++k) if (c16.is_valid_element(k)) c16[k] = 0.0f;\n"
            "\top16.run(tA16, tB16, c16);\n"
            "\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> tRed16(osir_red, dextents<int, 2>(32, 16));\n"
            "\tc16.store(tRed16);\n"
            "\tconst int i16 = c16.get_capacity() > 0 && c16.is_valid_element(short(0)) ? c16.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconst float r16 = osir_red[0];\n"
            "\tconstexpr auto d32 = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t32, 64, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
            "\tmpp::tensor_ops::matmul2d<d32, metal::execution_simdgroups<4>> op32;\n"
            "\ttensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tA32(osir_xb, dextents<int, 2>(128, 32));\n"
            "\ttensor<device bfloat, dextents<int, 2>, tensor_inline> tB32(w, dextents<int, 2>(128, 64));\n"
            "\tauto c32 = op32.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tA32)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tB32)>, float>();\n"
            "#pragma clang loop unroll(full)\n"
            "\tfor (short k = 0; k < c32.get_capacity(); ++k) if (c32.is_valid_element(k)) c32[k] = 0.0f;\n"
            "\top32.run(tA32, tB32, c32);\n"
            "\ttensor<device float, dextents<int, 2>, tensor_inline> tOut32(out, dextents<int, 2>(64, 32));\n"
            "\tc32.store(tOut32);\n"
            "\tconst int i32 = c32.get_capacity() > 0 && c32.is_valid_element(short(0)) ? c32.get_multidimensional_index(short(0))[0] : 0;\n"
            "\tthreadgroup_barrier(mem_flags::mem_device);\n"
            "\tif (tid == 0u) out[0] = float(i8 + i16 + i32) + r8 + r16;\n"
            "}\n";
        static const char probe_fa[] =
            "#pragma METAL fp math_mode(safe)\n"
            "#pragma METAL fp contract(off)\n"
            "#include <metal_stdlib>\n"
            "#include <metal_tensor>\n"
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            "using namespace metal;\n"
            "kernel void osir_nax_probe_fa(device half* src [[buffer(0)]],\n"
            "                              device float* out [[buffer(1)]],\n"
            "                              uint tid [[thread_index_in_threadgroup]]) {\n"
            "\tthreadgroup half osir_sq[32 * 128] __attribute__((aligned(16)));\n"
            "\tthreadgroup uchar osir_kv_raw[16384] __attribute__((aligned(16)));\n"
            "\tthreadgroup half osir_sp[32 * 64] __attribute__((aligned(16)));\n"
            "\tif (tid < 32u) {\n"
            "\t\tosir_sq[tid] = src[tid];\n"
            "\t\t((threadgroup half*)osir_kv_raw)[tid] = half(0.0h);\n"
            "\t\tosir_sp[tid] = half(0.0h);\n"
            "\t}\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d_qk = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t32, 64, 128, false, true, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
            "\tmpp::tensor_ops::matmul2d<d_qk, metal::execution_simdgroups<4>> op_qk;\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tQ(osir_sq, dextents<int, 2>(128, 32));\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tK((threadgroup half*)osir_kv_raw, dextents<int, 2>(128, 64));\n"
            "\tauto cS = op_qk.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tQ)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tK)>, float>();\n"
            "\top_qk.run(tQ, tK, cS);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> tS((threadgroup float*)osir_kv_raw, dextents<int, 2>(64, 32));\n"
            "\tcS.store(tS);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tif (tid < 32u) osir_sp[tid] = half(((threadgroup float*)osir_kv_raw)[tid]);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tconstexpr auto d_pv = mpp::tensor_ops::matmul2d_descriptor(\n"
            "\t\t32, 128, 64, false, false, false,\n"
            "\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
            "\tmpp::tensor_ops::matmul2d<d_pv, metal::execution_simdgroups<4>> op_pv;\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tP(osir_sp, dextents<int, 2>(64, 32));\n"
            "\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> tV((threadgroup half*)osir_kv_raw, dextents<int, 2>(128, 64));\n"
            "\tauto cO = op_pv.template get_destination_cooperative_tensor<\n"
            "\t\tmetal::remove_addrspace_t<decltype(tP)>,\n"
            "\t\tmetal::remove_addrspace_t<decltype(tV)>, float>();\n"
            "#pragma clang loop unroll(full)\n"
            "\tfor (short k = 0; k < cO.get_capacity(); ++k) if (cO.is_valid_element(k)) cO[k] = 0.0f;\n"
            "\top_pv.run(tP, tV, cO);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> tO((threadgroup float*)osir_kv_raw, dextents<int, 2>(128, 32));\n"
            "\tcO.store(tO);\n"
            "\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "\tif (tid == 0u) out[0] = ((threadgroup float*)osir_kv_raw)[0];\n"
            "}\n";
        if (metal_nax_probe_uno(dev, "base", probe_base, "osir_nax_probe", 128u)) {
            caps |= OSIR_NAX_BASE;
            if (metal_nax_probe_uno(dev, "64x64", probe_64x64, "osir_nax_probe_64", 128u))
                caps |= OSIR_NAX_64X64;
            if (metal_nax_probe_uno(dev, "8x32", probe_8x32, "osir_nax_probe_8", 128u))
                caps |= OSIR_NAX_8X32;
            if (!metal_env_off("OSIR_NAX_INT8") &&
                metal_nax_probe_uno(dev, "int8", probe_int8, "osir_nax_probe_i8", 128u))
                caps |= OSIR_NAX_INT8;
            if (!metal_env_off("OSIR_NAX_BF16") &&
                metal_nax_probe_uno(dev, "bf16", probe_bf16, "osir_nax_probe_bf16", 128u))
                caps |= OSIR_NAX_BF16;
            if (!metal_env_off("OSIR_NAX_FA") &&
                metal_nax_probe_uno(dev, "fa", probe_fa, "osir_nax_probe_fa", 128u))
                caps |= OSIR_NAX_FA;
        }
    }
#endif
    if (getenv("OSIR_TRACE_DEVICES"))
        fprintf(stderr, "osir: sonda Metal 4 NAX caps=0x%x\n", caps);
    nax_caps_estado = (int)caps;
    return caps;
}

// Bit reservado en la palabra de trampas: el kernel rápido pide repetir con `osir_loop_siempre`.
// No colisiona con los códigos TRAP_* (bits 0..4) ni con GPU_FALLBACK_SUBNORMAL (1u << 31).
#define OSIR_TRAP_SIEMPRE (1u << 30)

static id<MTLComputePipelineState> metal_compile_pipeline(
    id<MTLDevice> dev, const char *source, const char *fn_name,
    int safe_math, int mult32, unsigned nax_caps, uint64_t min_tg_width,
    id<MTLLibrary> *out_lib, NSError **out_error) {
    if (!source) return nil;
    NSString *ns_src = [NSString stringWithUTF8String:source];
    NSString *ns_fn = [NSString stringWithUTF8String:fn_name];
    if (!ns_src || !ns_fn) return nil;
    MTLCompileOptions *opts = nil;
    if (safe_math) {
        opts = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
        opts.mathMode = MTLMathModeSafe;
#elif __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeSafe;
        else opts.fastMathEnabled = NO;
#else
        opts.fastMathEnabled = NO;
#endif
    }
    if (nax_caps & OSIR_NAX_BASE) {
        if (!opts) opts = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        }
#endif
        NSMutableDictionary<NSString *, NSObject *> *macros =
            [NSMutableDictionary dictionaryWithObject:@1 forKey:@"OSIR_USE_NAX"];
        if (nax_caps & OSIR_NAX_64X64) macros[@"OSIR_USE_NAX_64X64"] = @1;
        if (nax_caps & OSIR_NAX_8X32) macros[@"OSIR_USE_NAX_8X32"] = @1;
        if (nax_caps & OSIR_NAX_INT8) macros[@"OSIR_USE_NAX_INT8"] = @1;
        if (nax_caps & OSIR_NAX_BF16) macros[@"OSIR_USE_NAX_BF16"] = @1;
        if (nax_caps & OSIR_NAX_FA) macros[@"OSIR_USE_NAX_FA"] = @1;
        opts.preprocessorMacros = macros;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:out_error];
    if (out_lib) *out_lib = lib;
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:ns_fn] : nil;
    if (!fn) return nil;
    id<MTLComputePipelineState> pipeline =
        metal_compile_pipeline_from_fn(dev, fn, fn_name, source, safe_math, mult32, nax_caps, out_error);
    if (pipeline && mult32 && pipeline.threadExecutionWidth &&
        (min_tg_width % pipeline.threadExecutionWidth) != 0) {
        pipeline = metal_compile_pipeline_from_fn(dev, fn, fn_name, source, safe_math, 0, nax_caps, out_error);
    }
    return pipeline;
}

// Con --observe (OBS en osir_dot.c). Dos kernels sin nada en común pueden ir a la vez en la GPU: de cada uno cuenta lo que
// alarga lo anterior, y así la suma es lo que la GPU ha estado ocupada. `hasta`: dónde acababa lo anterior.
OBS(
static void obs_kernel(const char *fuente, id<MTLCommandBuffer> cb, double *hasta) {
    const double desde = MAX(cb.GPUStartTime, *hasta), fin = cb.GPUEndTime;
    obs_anota(fuente, OBS_CALCULA, 1, 0, fin > desde ? (uint64_t)((fin - desde) * 1e9) : 0);
    if (fin > *hasta) *hasta = fin;
}
)

static int metal_dot(const float *q, const float *db, float *out, uint64_t m, uint64_t d) {
    OBS(static const char fuente[] = "in `osir.batch_dot_f32`";)
    static id<MTLDevice> dev;
    static id<MTLCommandQueue> queue;
    static id<MTLComputePipelineState> pipeline;
    @autoreleasepool {
        if (m > UINT32_MAX - 255 || d > UINT32_MAX - 4) return -1;
        if (!pipeline) {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev) return -1;
            queue = [dev newCommandQueue];
            if (!queue) return -1;
            pipeline = metal_compile_pipeline(dev, shader, "osir_dot", 1, 1, 0, 256, NULL, NULL);
            if (!pipeline) return -1;
        }
        if (pipeline.maxTotalThreadsPerThreadgroup < 256 || m*d*4 > dev.maxBufferLength) return -1;
        MTLResourceOptions shared = MTLResourceStorageModeShared;
        OBS(uint64_t obs_t = now_ns();)
        id<MTLBuffer> query = [dev newBufferWithBytes:q length:d*4 options:shared];
        id<MTLBuffer> matrix = [dev newBufferWithBytes:db length:m*d*4 options:shared];
        OBS(if (query && matrix) obs_anota(fuente, OBS_SUELTO, 2, (m + 1) * d * 4, now_ns() - obs_t);)
        id<MTLBuffer> result = [dev newBufferWithLength:m*4 options:shared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!query || !matrix || !result || !cb) return -1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -1;
        uint32_t rows = m, dim = d;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:query offset:0 atIndex:0];
        [enc setBuffer:matrix offset:0 atIndex:1];
        [enc setBuffer:result offset:0 atIndex:2];
        [enc setBytes:&rows length:4 atIndex:3];
        [enc setBytes:&dim length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((m+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cb commit];
        OBS(obs_t = now_ns();)
        [cb waitUntilCompleted];
        OBS(obs_anota(fuente, OBS_ESPERA, 1, 0, now_ns() - obs_t); double hasta = 0; obs_kernel(fuente, cb, &hasta); obs_t = now_ns();)
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, result.contents, m*4);
        OBS(obs_anota(fuente, OBS_SALIDA, 1, m * 4, now_ns() - obs_t);)
        return 0;
    }
}

// El planificador serializa la caché. El código y los modelos viven en
// constantes de la biblioteca durante toda la vida de las entradas.
// Memoria unificada: un buffer de Metal que envuelve la memoria del host, sin copiarla.
// Metal pide páginas enteras: se envuelven las que contienen [p, p+n) y `off` es dónde
// empieza p dentro. Las páginas de los extremos pueden tener otros datos del proceso;
// el kernel solo toca su tramo. Los de las zonas residentes se guardan (los pesos de un
// modelo no se mueven); el resto se envuelve en cada llamada (~µs, frente a copiar).
static const MTLResourceOptions osir_res_untracked =
    MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

static id<MTLDevice> mdev;
static id<MTLCommandQueue> mqueue;
static id<MTLFence> lote_fence;
static id<MTLCommandBuffer> lote_cb;
static int lote_fence_pendiente;
static NSUInteger mmax;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
static id<MTLResidencySet> osir_res_set API_AVAILABLE(macos(15.0));
static int osir_res_dirty;
#endif

// Confirma las altas pendientes en el conjunto residente justo antes de enviar trabajo a la GPU.
static void metal_res_commit(void) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        if (osir_res_set && osir_res_dirty) {
            @autoreleasepool {
                [osir_res_set commit];
            }
            osir_res_dirty = 0;
        }
    }
#endif
}

static void metal_drop_resident(void *p) {
    if (!p) return;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        if (osir_res_set) {
            @autoreleasepool {
                [osir_res_set removeAllocation:(__bridge id<MTLBuffer>)p];
                [osir_res_set commit];
                osir_res_dirty = 0;
            }
        }
    }
#endif
    CFRelease(p);
}

static void *metal_wrap_at(id<MTLDevice> dev, const void *p, size_t n, size_t *off, int *nonres, size_t i,
                           MTLResourceOptions nonres_opts) {
    static size_t page;
    if (!page) page = (size_t)getpagesize();
    resident *r = i ? &residents[i - 1] : NULL;
    if (r && (const char *)p + n <= r->ptr + r->bytes) {
        *nonres = 0;
        if (!r->metal_buf) {
            const uintptr_t rlo = (uintptr_t)r->ptr & ~(uintptr_t)(page - 1);
            const uintptr_t rhi = ((uintptr_t)r->ptr + r->bytes + page - 1) & ~(uintptr_t)(page - 1);
            @autoreleasepool {
                id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)rlo length:rhi - rlo options:osir_res_untracked deallocator:nil];
                if (!b) return NULL;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
                if (@available(macOS 15.0, *)) {
                    if (osir_res_set) {
                        [osir_res_set addAllocation:b];
                        osir_res_dirty = 1;
                    }
                }
#endif
                r->metal_buf = (void *)CFBridgingRetain(b);
                r->metal_lo = rlo;
            }
        }
        *off = (uintptr_t)p - r->metal_lo;
        return r->metal_buf;
    }
    *nonres = 1;
    const uintptr_t lo = (uintptr_t)p & ~(uintptr_t)(page - 1);
    const uintptr_t hi = ((uintptr_t)p + (n ? n : 1) + page - 1) & ~(uintptr_t)(page - 1);
    *off = (uintptr_t)p - lo;
    @autoreleasepool {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)lo length:hi - lo options:nonres_opts deallocator:nil];
        return b ? (void *)CFBridgingRetain(b) : NULL;
    }
}

static id<MTLBuffer> metal_wrap(id<MTLDevice> dev, const void *p, size_t n, size_t *off, job *j) {
    int nonres = 0;
    void *buf = metal_wrap_at(dev, p, n, off, &nonres, resident_upto(p), MTLResourceStorageModeShared);
    if (!buf) return nil;
    if (j->trace) {
        j->shared += n;
        if (!nonres) j->resident += n;
    }
    return nonres ? CFBridgingRelease(buf) : (__bridge id<MTLBuffer>)buf;
}

static int metal_setup(void) {
    if (mdev && mqueue && lote_fence) return 0;
    @autoreleasepool {
        if (!mdev) mdev = MTLCreateSystemDefaultDevice();
        if (!mdev) return -1;
        if (!mqueue) mqueue = [mdev newCommandQueue];
        if (!mqueue) return -1;
        if (!lote_fence) lote_fence = [mdev newFence];
        if (!lote_fence) return -1;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            if (!osir_res_set) {
                MTLResidencySetDescriptor *rdesc = [MTLResidencySetDescriptor new];
                if (rdesc) {
                    rdesc.initialCapacity = 64;
                    osir_res_set = [mdev newResidencySetWithDescriptor:rdesc error:NULL];
                    if (osir_res_set) {
                        [osir_res_set requestResidency];
                        [mqueue addResidencySet:osir_res_set];
                    }
                }
            }
        }
#endif
        mmax = mdev.maxBufferLength;
        return 0;
    }
}

static int metal_unified(void) {
    return mdev.hasUnifiedMemory;
}

// Consulta pública de soporte Metal 4 NAX (por ejemplo para osir_rt_gpu_query(8)).
static int metal_nax_disponible(void) {
    pthread_mutex_lock(&devices);
    const int ok = metal_setup() == 0 && (metal_nax_caps(mdev) & OSIR_NAX_BASE) != 0u;
    pthread_mutex_unlock(&devices);
    return ok;
}

// Consulta pública de la máscara completa de capacidades Metal 4 NAX (osir_rt_gpu_query(9)).
static unsigned metal_nax_caps_public(void) {
    pthread_mutex_lock(&devices);
    const unsigned caps = metal_setup() == 0 ? metal_nax_caps(mdev) : 0u;
    pthread_mutex_unlock(&devices);
    return caps;
}

// osir_rt_gpu: con memoria unificada, lo que el sistema aconseja usar desde la GPU menos lo que
// este proceso ya tiene en ella.
static int metal_gpu(char *nombre, uint64_t cap, uint64_t *libre, uint64_t *total) {
    if (metal_setup()) return -1;
    @autoreleasepool {
        if (cap) snprintf(nombre, cap, "%s", mdev.name.UTF8String);
        const uint64_t uso = mdev.currentAllocatedSize;
        *total = mdev.recommendedMaxWorkingSetSize;
        *libre = *total > uso ? *total - uso : 0;
    }
    return 0;
}

typedef struct {
    const char *source;
    void *pipeline;
    void *pipeline_siempre;
    void *library; // MTLLibrary retenida para compilar `osir_loop_siempre` bajo demanda sin recompilar `osir_loop`.
    uint64_t lanes;
    uint64_t tile; // Elementos por cada `lanes` hilos: más de uno si el kernel va por teselas.
    // Con la marca `osir-grupo`: hilos de cada grupo y sus filas de pesos y de entrada. `n`, los elementos de
    // una fila de la salida, es un número o el argumento `n_arg`.
    uint64_t hilos, pesos, entrada, n;
    int64_t n_arg;
    int tiene_siempre;
    int es_filas;
    int siempre_fallo;
    int mult32;
    unsigned uso_nax;
    uint64_t min_tg;
} pipe_entry;
enum { PIPE_CACHE = 2048 };
static pipe_entry pipe_cache[PIPE_CACHE];

// Grupos de hilos para `rows` elementos; 0 si no caben en 32 bits.
static uint64_t metal_groups(uint64_t rows, uint64_t lanes, uint64_t tile, uint64_t width) {
    const uint64_t threads = (rows + tile - 1) / tile * lanes;
    return rows > UINT32_MAX || threads > UINT32_MAX ? 0 : (threads + width - 1) / width;
}

// Los grupos de un kernel con la marca `osir-grupo`. Basta con que haya alguno: entre todos recorren las teselas.
static uint64_t metal_grupos_de_teselas(const pipe_entry *e, const task *t, uint64_t rows) {
    uint64_t n = e->n;
    if (e->n_arg >= 0 && (uint64_t)e->n_arg < t->count) {
        const buffer a = t->args[e->n_arg];
        if (a.kind == VALUE && a.size == 8) n = *(const uint64_t *)a.ptr;
        else if (a.kind == VALUE && a.size == 4) n = *(const uint32_t *)a.ptr;
    }
    if (rows > UINT32_MAX) return 0;
    if (!n || rows <= n) n = MAX(rows, 1);
    // En `filas_sin_bucles`, si el ancho de fila es menor que el bloque de 256 hilos,
    // el núcleo cae al camino plano de un elemento por hilo: despachar la rejilla plana completa.
    if (e->es_filas && n < e->pesos)
        return MIN(MAX((rows + e->hilos - 1) / e->hilos, 1), UINT32_MAX / e->hilos);
    const uint64_t grupos = ((n + e->pesos - 1) / e->pesos) * ((rows / n + e->entrada - 1) / e->entrada);
    // Los núcleos Metal 4 NAX recorren teselas en bandas de 8 columnas (SLC); limitar a 1024 grupos
    // rompe la localidad de banda y añade olas de cola desbalanceadas en GPUs anchas.
    if (e->uso_nax)
        return MIN(MAX(grupos, 1), UINT32_MAX / e->hilos);
    // Seguro para todos los núcleos `osir-grupo` actuales: tesela.rs, matrices.rs (incluidos NAX y BF16),
    // norma.rs (rms_norm/rms_suma/rms_suma_tap) y flash.rs (flash_gate/flash_split/flash_merge_gate)
    // recorren todas las teselas/filas con bucle de paso de rejilla (`osir_salto` o `osir_num_tg`).
    const uint64_t tope = MIN(e->hilos >= 256 ? UINT64_C(640) : UINT64_C(1024), UINT32_MAX / e->hilos);
    return MIN(MAX(grupos, 1), tope);
}

// Lee `tag` (`osir-grupo-nax ` o `osir-grupo `) en `source`: 1 válido, 0 ausente, -1 inválido.
static int metal_parse_grupo(const char *tag, const char *source, pipe_entry *e) {
    const char *grupo = strstr(source, tag);
    if (!grupo) return 0;
    e->hilos = e->pesos = e->entrada = e->n = 0;
    e->n_arg = -1;
    char *fin;
    e->hilos = strtoull(grupo + strlen(tag), &fin, 10);
    e->pesos = strtoull(fin, &fin, 10);
    e->entrada = strtoull(fin, &fin, 10);
    if (fin[0] == ' ' && fin[1] == '@') e->n_arg = strtoll(fin + 2, NULL, 10);
    else e->n = strtoull(fin, NULL, 10);
    return (e->hilos && e->pesos && e->entrada) ? 1 : -1;
}

static pipe_entry *metal_pipeline_lookup(const char *source) {
    if (!source) return NULL;
    const unsigned home = (unsigned)(((uint64_t)(uintptr_t)source * UINT64_C(11400714819323198485)) >> 53);
    pipe_entry *slot = NULL;
    for (unsigned k = 0; k < PIPE_CACHE; ++k) {
        pipe_entry *c = &pipe_cache[(home + k) & (PIPE_CACHE - 1)];
        if (c->source == source) return c;
        if (!c->source) {
            slot = c;
            break;
        }
    }
    pipe_entry e = {.source = source, .lanes = 1, .tile = 1, .n_arg = -1};
    const unsigned caps = strstr(source, "osir-metal4") != NULL ? metal_nax_caps(mdev) : 0u;
    unsigned uso_nax = 0u;
    int matched_nax_tag = 0;
    if (caps & OSIR_NAX_BASE) {
        int r = 0;
        if ((caps & OSIR_NAX_FA) && strstr(source, "osir-grupo-nax-fa ")) {
            r = metal_parse_grupo("osir-grupo-nax-fa ", source, &e);
            matched_nax_tag = r > 0;
        } else if ((caps & OSIR_NAX_BF16) && strstr(source, "osir-grupo-nax-bf16-8 ")) {
            r = metal_parse_grupo("osir-grupo-nax-bf16-8 ", source, &e);
            matched_nax_tag = r > 0;
        } else if ((caps & OSIR_NAX_BF16) && strstr(source, "osir-grupo-nax-bf16-16 ")) {
            r = metal_parse_grupo("osir-grupo-nax-bf16-16 ", source, &e);
            matched_nax_tag = r > 0;
        } else if ((caps & OSIR_NAX_BF16) && strstr(source, "osir-grupo-nax-bf16-32 ")) {
            r = metal_parse_grupo("osir-grupo-nax-bf16-32 ", source, &e);
            matched_nax_tag = r > 0;
        } else if ((caps & OSIR_NAX_64X64) && strstr(source, "osir-grupo-nax64 ")) {
            r = metal_parse_grupo("osir-grupo-nax64 ", source, &e);
            matched_nax_tag = r > 0;
        } else if ((caps & OSIR_NAX_8X32) && strstr(source, "osir-grupo-nax8 ")) {
            r = metal_parse_grupo("osir-grupo-nax8 ", source, &e);
            matched_nax_tag = r > 0;
        } else if (strstr(source, "osir-grupo-nax ")) {
            r = metal_parse_grupo("osir-grupo-nax ", source, &e);
            matched_nax_tag = r > 0;
        }
        if (r == 0) r = metal_parse_grupo("osir-grupo ", source, &e);
        if (r < 0) return NULL;
        uso_nax = caps;
    } else {
        if (metal_parse_grupo("osir-grupo ", source, &e) < 0) return NULL;
    }
    OBS(const uint64_t obs_t = now_ns();)
    @autoreleasepool {
        NSError *error = nil;
        // Sin `osir-grupo`, los despachos usan siempre grupos de 32 o 256 hilos.
        int mult32 = !e.hilos || (e.hilos % 32) == 0;
        uint64_t min_tg = e.hilos ? e.hilos : 32;
        id<MTLLibrary> lib = nil;
        id<MTLComputePipelineState> pipeline =
            metal_compile_pipeline(mdev, source, "osir_loop", 0, mult32, uso_nax, min_tg, &lib, &error);
        const int pide_lanes32 = strstr(source, "osir-lanes 32") != NULL || matched_nax_tag;
        const int nax_ok = pipeline &&
            pipeline.maxTotalThreadsPerThreadgroup >= (e.hilos ? e.hilos : 256) &&
            (!pide_lanes32 || pipeline.threadExecutionWidth == 32);
        if (!nax_ok && uso_nax) {
            if (getenv("OSIR_TRACE_DEVICES"))
                fprintf(stderr, "osir: fallo Metal 4 NAX caps=0x%x (%s); se usa Metal 3\n",
                        uso_nax,
                        error ? error.localizedDescription.UTF8String : "límite de grupo o ancho SIMD");
            e.hilos = e.pesos = e.entrada = e.n = 0;
            e.n_arg = -1;
            if (metal_parse_grupo("osir-grupo ", source, &e) < 0) return NULL;
            uso_nax = 0u;
            matched_nax_tag = 0;
            error = nil;
            mult32 = !e.hilos || (e.hilos % 32) == 0;
            min_tg = e.hilos ? e.hilos : 32;
            lib = nil;
            pipeline = metal_compile_pipeline(mdev, source, "osir_loop", 0, mult32, 0u, min_tg, &lib, &error);
        }
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < (e.hilos ? e.hilos : 256)) {
            if (error && getenv("OSIR_TRACE_DEVICES")) fprintf(stderr,"%s\n", error.localizedDescription.UTF8String);
            OBS(obs_porque = pipeline ? "el núcleo gasta demasiados registros: no le caben los hilos de cada grupo" : "Metal no admite el núcleo: OSIR_TRACE_DEVICES=1 enseña su error";)
            return NULL;
        }
        e.lanes = strstr(source, "osir-lanes 256") ? 256 : strstr(source, "osir-lanes 32") ? 32 : 1;
        if (uso_nax && matched_nax_tag && e.lanes == 1) e.lanes = 32;
        if (e.lanes > 1 && pipeline.threadExecutionWidth != 32) return NULL;
        e.tiene_siempre = strstr(source, "osir-siempre") != NULL;
        e.es_filas = strstr(source, ", por teselas de filas") != NULL;
        // En GPUs sin NAX FA el respaldo de FlashAttention sigue en línea en `#else`: no retener MTLLibrary.
        if (e.tiene_siempre && strstr(source, "OSIR_USE_NAX_FA") && !(uso_nax & OSIR_NAX_FA))
            e.tiene_siempre = 0;
        e.mult32 = mult32;
        e.uso_nax = uso_nax;
        e.min_tg = min_tg;
        const char *marca = strstr(source, "osir-tile ");
        if (marca) e.tile = MAX(strtoull(marca + 10, NULL, 10), 1);
        if (!slot) {
            slot = &pipe_cache[home];
            if (slot->pipeline) CFRelease(slot->pipeline);
            if (slot->pipeline_siempre) CFRelease(slot->pipeline_siempre);
            if (slot->library) CFRelease(slot->library);
        }
        e.pipeline = (void *)CFBridgingRetain(pipeline);
        e.library = (e.tiene_siempre && lib) ? (void *)CFBridgingRetain(lib) : NULL;
        *slot = e;
    }
    OBS(obs_anota(source, OBS_COMPILA, 1, 0, now_ns() - obs_t);)
    return slot;
}

// Compila de forma perezosa el punto de entrada `osir_loop_siempre` reutilizando la MTLLibrary cacheada.
static id<MTLComputePipelineState> metal_pipeline_siempre(pipe_entry *nucleo) {
    if (!nucleo || !nucleo->tiene_siempre) return nil;
    if (nucleo->pipeline_siempre)
        return (__bridge id<MTLComputePipelineState>)nucleo->pipeline_siempre;
    if (nucleo->siempre_fallo) return nil;
    @autoreleasepool {
        NSError *error = nil;
        id<MTLLibrary> lib = nucleo->library ? (__bridge id<MTLLibrary>)nucleo->library : nil;
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"osir_loop_siempre"] : nil;
        id<MTLComputePipelineState> ps = fn
            ? metal_compile_pipeline_from_fn(mdev, fn, "osir_loop_siempre", nucleo->source,
                                             0, nucleo->mult32, nucleo->uso_nax, &error)
            : nil;
        if (ps && nucleo->mult32 && ps.threadExecutionWidth &&
            (nucleo->min_tg % ps.threadExecutionWidth) != 0) {
            error = nil;
            ps = metal_compile_pipeline_from_fn(mdev, fn, "osir_loop_siempre", nucleo->source,
                                                0, 0, nucleo->uso_nax, &error);
        }
        const uint64_t req_tg = nucleo->hilos ? nucleo->hilos : 256;
        if (!ps || ps.maxTotalThreadsPerThreadgroup < req_tg ||
            (nucleo->lanes > 1 && ps.threadExecutionWidth != 32)) {
            if (getenv("OSIR_TRACE_DEVICES"))
                fprintf(stderr, "osir: fallo al compilar osir_loop_siempre (%s)\n",
                        error ? error.localizedDescription.UTF8String : "límite de grupo o ancho SIMD");
            nucleo->siempre_fallo = 1;
            if (nucleo->library) {
                CFRelease(nucleo->library);
                nucleo->library = NULL;
            }
            return nil;
        }
        nucleo->pipeline_siempre = (void *)CFBridgingRetain(ps);
        if (nucleo->library) {
            CFRelease(nucleo->library);
            nucleo->library = NULL;
        }
        return ps;
    }
}

static int replay_metal_read(void *dst, replay_ptr src, size_t len) {
    memcpy(dst, (const void *)(uintptr_t)src, len);
    return 0;
}
static int replay_metal_write(replay_ptr dst, const void *src, size_t len) {
    memcpy((void *)(uintptr_t)dst, src, len);
    return 0;
}

static int metal_loop(job *j) {
    @autoreleasepool {
        uint64_t start = j->trace ? now_ns() : 0;
        task *t = j->t;
        if (metal_setup()) return -1;
        if (lote_cb) return -1;
        pipe_entry *nucleo = metal_pipeline_lookup(t->source);
        if (!nucleo) return -1;
        const uint64_t hilos = nucleo->hilos ? nucleo->hilos : 256;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)nucleo->pipeline;
        id<MTLCommandBuffer> cb = [mqueue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -1;
        // Los búferes residentes no son rastreados: esperar a la valla pendiente del lote.
        const int espera_fence = !lote_cb && lote_fence && lote_fence_pendiente;
        if (espera_fence) [enc waitForFence:lote_fence];
        [enc setComputePipelineState:pipeline];
        id<MTLBuffer> trap = nil, output = nil, partial = nil;
        CUENTA(id<MTLBuffer> gcnt = nil; void *gcnt_dst = NULL; size_t gcnt_bytes = 0;)
        id<MTLBuffer> mask = nil;
        void *dst = NULL;
        size_t width = 0;
        uint32_t rows = j->rows;
        uint64_t groups = nucleo->hilos ? metal_grupos_de_teselas(nucleo, t, j->rows) : metal_groups(j->rows, nucleo->lanes, nucleo->tile, 256);
        if (!groups) { [enc endEncoding]; return -1; }
        const int do_replay = env_value(ENV_REPLAY);
        const int need_saved = do_replay || nucleo->tiene_siempre;
        // Arreglos en pila para evitar asignaciones Obj-C en la ruta caliente sin replay.
        enum { METAL_LOOP_MAX_ARGS = 32 };
        if (need_saved && t->count > METAL_LOOP_MAX_ARGS) { [enc endEncoding]; return -1; }
        id<MTLBuffer> saved_buf[METAL_LOOP_MAX_ARGS];
        size_t saved_off[METAL_LOOP_MAX_ARGS];
        if (need_saved) {
            for (uint64_t i = 0; i < t->count; ++i) { saved_buf[i] = nil; saved_off[i] = 0; }
        }
        for (uint64_t i=0; i<t->count; ++i) {
            buffer a = t->args[i];
            if (a.kind == COUNT || a.kind == VALUE) {
                [enc setBytes:a.kind == COUNT ? &rows : a.ptr length:a.size atIndex:i];
                continue;
            }
            uint64_t n = a.kind == FULL || ES_CUENTA(a) ? a.len : a.kind == TRAP ? 1 : a.kind == PARTIAL ? groups : j->rows;
            size_t bytes = n*a.size;
            if (bytes > mmax) { [enc endEncoding]; return -1; }
            id<MTLBuffer> buf;
            size_t off = 0;
            // Entradas y salidas, sin copiar: el kernel lee y escribe la memoria del host.
            // La salida de par_compact sigue en un buffer aparte (se compacta al volver).
            CUENTA(if (ES_CUENTA(a)) {
                buf = gcnt = [mdev newBufferWithBytes:a.ptr length:MAX(bytes,4) options:MTLResourceStorageModeShared];
                gcnt_dst = a.ptr, gcnt_bytes = bytes;
            } else)
            if ((a.kind == FULL || a.kind == INPUT || (a.kind == OUTPUT && !t->chunk)) && bytes) {
                const char *p = (const char *)a.ptr + (a.kind == FULL ? 0 : j->start*a.size);
                buf = j->copy ? nil : metal_wrap(mdev, p, bytes, &off, j);
                // Staging is also the fallback when the host allocation
                // cannot be mapped as complete Metal pages.
                if (!buf) {
                    off = 0;
                    if (a.kind == OUTPUT) {
                        output = buf = [mdev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                        dst = (char *)a.ptr + j->start*a.size;
                        width = a.size;
                    } else {
                        OBS(const uint64_t obs_t = now_ns();)
                        buf = [mdev newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared];
                        if (j->trace && buf) j->upload += bytes;
                        OBS(if (buf) obs_anota(t->source, OBS_SUELTO, 1, bytes, now_ns() - obs_t);)
                    }
                }
            } else {
                buf = [mdev newBufferWithLength:MAX(bytes,4) options:MTLResourceStorageModeShared];
            }
            if (!buf) { [enc endEncoding]; return -1; }
            if (a.kind == OUTPUT && t->chunk) {
                output = buf;
                width = a.size;
                dst = a.ptr;
            } else if (a.kind == PARTIAL) partial = buf;
            else if (a.kind == TRAP) {trap = buf; memset(trap.contents,0,4);}
            if (need_saved) {
                saved_buf[i] = buf;
                saved_off[i] = off;
            }
            [enc setBuffer:buf offset:off atIndex:i];
        }
        if (t->chunk) {
            mask = [mdev newBufferWithLength:rows options:MTLResourceStorageModeShared];
            if (!mask) { [enc endEncoding]; return -1; }
            [enc setBuffer:mask offset:0 atIndex:t->count+1];
        }
        replay_slot *check = NULL;
        if (do_replay) {
            for (uint64_t i = 0; i < t->count; ++i) {
                buffer a = t->args[i];
                if (!replay_mutable(a)) continue;
                size_t n = a.kind == TRAP ? 1 : a.kind == PARTIAL ? groups : ES_CUENTA(a) ? a.len : rows;
                char *p = saved_buf[i].contents;
                replay_save(&check, i, (uintptr_t)(p + saved_off[i]), n * a.size, replay_metal_read);
            }
            if (mask) replay_save(&check, t->count + 1, (uintptr_t)mask.contents, rows, replay_metal_read);
        }
        uint64_t submit = 0, sent = 0;
        OBS(uint64_t obs_t = 0; double hasta = 0;)
        for (int pass = 0; ; ++pass) {
            id<MTLComputePipelineState> active_pipe = pipeline;
            int ran_siempre = 0;
            for (;;) {
                if (pass || ran_siempre) {
                    cb = [mqueue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    if (!enc) {
                        if (check) replay_error();
                        replay_free(check);
                        return -1;
                    }
                    [enc setComputePipelineState:active_pipe];
                    for (uint64_t i = 0; i < t->count; ++i) {
                        buffer a = t->args[i];
                        if (a.kind == COUNT || a.kind == VALUE)
                            [enc setBytes:a.kind == COUNT ? &rows : a.ptr length:a.size atIndex:i];
                        else [enc setBuffer:saved_buf[i] offset:saved_off[i] atIndex:i];
                    }
                    if (mask) [enc setBuffer:mask offset:0 atIndex:t->count+1];
                }
                [enc setBytes:&j->start length:8 atIndex:t->count];
                [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(hilos,1,1)];
                [enc endEncoding];
                submit = j->trace ? now_ns() : 0;
                metal_res_commit();
                [cb commit];
                sent = j->trace ? now_ns() : 0;
                OBS(obs_t = now_ns();)
                [cb waitUntilCompleted];
                if (pass == 0 && !ran_siempre && espera_fence && !lote_cb && cb.status == MTLCommandBufferStatusCompleted)
                    lote_fence_pendiente = 0;
                OBS(obs_anota(t->source, OBS_ESPERA, 1, 0, now_ns() - obs_t); obs_kernel(t->source, cb, &hasta); obs_t = now_ns();)
                // Si el núcleo rápido pide repetir con `osir_loop_siempre`, limpiar solo ese bit y redespachar una vez.
                // `osir_loop_siempre` sobrescribe por completo `out_buf` (que no se solapa con las entradas).
                if (!ran_siempre && nucleo->tiene_siempre &&
                    cb.status == MTLCommandBufferStatusCompleted &&
                    trap && ((*(uint32_t *)trap.contents & OSIR_TRAP_SIEMPRE) != 0u)) {
                    uint32_t *tw = (uint32_t *)trap.contents;
                    *tw &= ~OSIR_TRAP_SIEMPRE;
                    // En modo replay, restaurar los búferes mutables (conservando los bits de trampa reales)
                    // para que `osir_loop_siempre` parta de la imagen inicial limpia.
                    if (check) {
                        const replay_ptr trap_ptr = (replay_ptr)(uintptr_t)tw;
                        for (replay_slot *s = check; s; s = s->next) {
                            if (s->ptr == trap_ptr) continue;
                            if (replay_metal_write(s->ptr, s->data, s->bytes)) replay_error();
                        }
                    }
                    active_pipe = metal_pipeline_siempre(nucleo);
                    if (!active_pipe) {
                        replay_free(check);
                        return -1;
                    }
                    ran_siempre = 1;
                    continue;
                }
                break;
            }
            if (!check || cb.status != MTLCommandBufferStatusCompleted) break;
            replay_check(check, pass, replay_metal_read, replay_metal_write, t->source);
            if (pass == 2) break;
        }
        replay_free(check);
        if (j->trace) {
            j->prepare_ns = submit - start;
            j->launch_ns = sent - submit;
            j->barrier_ns = now_ns() - sent;
            if (cb.GPUEndTime >= cb.GPUStartTime)
                j->gpu_ns = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
        }
        if (cb.status != MTLCommandBufferStatusCompleted || (trap && *(uint32_t *)trap.contents)) return -1;
        CUENTA(if (gcnt) memcpy(gcnt_dst, gcnt.contents, gcnt_bytes);)
        if (output && !t->chunk) {
            memcpy(dst, output.contents, width * rows);
            if (j->trace) j->download += width * rows;
            OBS(obs_anota(t->source, OBS_SALIDA, 1, width * rows, now_ns() - obs_t);)
        }
        if (t->merge) t->merge(partial.contents,groups,&j->partial);
        if (mask) {
            const uint8_t *keep = mask.contents;
            const char *values = output.contents;
            const uint64_t *offsets = t->parts;
            uint64_t pos = offsets[j->start/t->chunk];
            uint64_t end = offsets[(t->rows+t->chunk-1)/t->chunk];
            OBS(const uint64_t obs_pos = pos;)
            for (size_t r=0; r<rows; ++r) {
                if (!keep[r]) continue;
                if (pos >= end) return -1;
                memcpy((char *)dst+pos*width, values+r*width, width);
                ++pos;
            }
            if (pos != end) return -1;
            OBS(obs_anota(t->source, OBS_SALIDA, 1, (end - obs_pos) * width, now_ns() - obs_t);)
        }
        return 0;
    }
}

// Modo lote (osir_rt_lote_inicio): los bucles se encolan, todos enteros en la GPU, en un
// solo command buffer con una sola palabra de trampas para todos. Nada se espera hasta lote_vaciar.
static id<MTLComputeCommandEncoder> lote_enc;
// La GPU puede ejecutar a la vez los kernels del lote que no dependen unos de otros. Cada argumento trae dónde empieza y cuánto
// mide, y el kernel no se sale de ahí: antes de uno que lee lo que otro ha escrito desde la última barrera, o que escribe lo que
// otro lee o escribe, va una barrera solo sobre los recursos afectados (o de ámbito completo si hay ambigüedad o desbordamiento).
// Entre codificadores y command buffers la visibilidad de los búferes no rastreados se asegura con lote_fence.
enum { LOTE_ACCESOS = 256, LOTE_BAR_MAX = 32 };
static struct { void *buf; uintptr_t de, hasta; int escribe; } lote_accesos[LOTE_ACCESOS];
static unsigned lote_accesos_n;
static int lote_tope; // lo próximo va detrás de una barrera de ámbito completo, toque lo que toque

// Estado espejo del codificador actual (solo pasada 0, nunca repetido_enc).
// Es inmune a reutilización ABA de punteros porque lote_buffers y lote_keep mantienen
// vivos todos los búferes y pipelines del lote hasta metal_flush.
enum { LOTE_MAX_BIND = 32 };
static void *lote_last_pipe;
static void *lote_last_buf[LOTE_MAX_BIND];
static size_t lote_last_off[LOTE_MAX_BIND];

static void lote_reset_bind(void) {
    lote_last_pipe = NULL;
    memset(lote_last_buf, 0, sizeof lote_last_buf);
}

static id<MTLCommandBuffer> lote_new_cb(void) {
    return env_value(ENV_REPLAY) ? [mqueue commandBuffer] : [mqueue commandBufferWithUnretainedReferences];
}

static void lote_cierra_enc(void) {
    if (!lote_enc) return;
    if (lote_fence) {
        [lote_enc updateFence:lote_fence];
        lote_fence_pendiente = 1;
    }
    [lote_enc endEncoding];
    lote_enc = nil;
}

static id<MTLComputeCommandEncoder> lote_codificador(id<MTLCommandBuffer> cb) {
    static int serie = -1;
    if (serie < 0) serie = getenv("OSIR_LOTE_SERIE") != NULL; // Para comparar: de uno en uno.
    lote_accesos_n = 0;
    lote_tope = 0;
    lote_reset_bind();
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:serie ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent];
    if (enc && lote_fence && lote_fence_pendiente) [enc waitForFence:lote_fence];
    return enc;
}

static int lote_bar_scope_forzado(void) {
    static int modo = -1;
    if (modo < 0) {
        const char *e = getenv("OSIR_LOTE_BAR_SCOPE");
        modo = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    return modo;
}

static int lote_bar_add(void *ptr, void **bar_raw, __unsafe_unretained id<MTLResource> *bar_res, unsigned *bar_n) {
    if (!ptr) return 0;
    for (unsigned m = 0; m < *bar_n; ++m)
        if (bar_raw[m] == ptr) return 1;
    if (*bar_n == LOTE_BAR_MAX) return 0;
    bar_raw[*bar_n] = ptr;
    bar_res[*bar_n] = (__bridge id<MTLResource>)ptr;
    ++(*bar_n);
    return 1;
}

static void lote_anota_tarea(const task *t, uint64_t rows, void *const *bufs, const uint8_t *inlined) {
    lote_accesos_n = 0;
    lote_tope = 0;
    for (uint64_t i = 0; i < t->count; ++i) {
        const buffer a = t->args[i];
        if (a.kind > OUTPUT || (inlined && inlined[i])) continue;
        const uintptr_t de = (uintptr_t)a.ptr;
        const uintptr_t hasta = de + (a.kind == FULL ? a.len : rows) * a.size;
        if (de == hasta) continue;
        if (!bufs[i] || lote_accesos_n == LOTE_ACCESOS) {
            lote_tope = 1;
            return;
        }
        lote_accesos[lote_accesos_n].buf = bufs[i];
        lote_accesos[lote_accesos_n].de = de;
        lote_accesos[lote_accesos_n].hasta = hasta;
        lote_accesos[lote_accesos_n].escribe = a.kind == OUTPUT;
        ++lote_accesos_n;
    }
}

// Apunta lo que toca `t`. 1 si antes hace falta una barrera (por recurso en bar_res o global si *bar_scope).
// Los búferes en línea (`inlined[i]`) ya se copiaron como instantánea de solo lectura vía `setBytes`.
static int lote_depende(const task *t, uint64_t rows, void *const *bufs, const uint8_t *inlined, int ambiguous,
                        __unsafe_unretained id<MTLResource> *bar_res, unsigned *bar_n, int *bar_scope) {
    *bar_n = 0;
    *bar_scope = 0;
    if (lote_tope || ambiguous) {
        *bar_scope = 1;
        lote_anota_tarea(t, rows, bufs, inlined);
        return 1;
    }
    const int fuerza_scope = lote_bar_scope_forzado();
    void *bar_raw[LOTE_BAR_MAX];
    unsigned bn = 0;
    int scope = 0;
    const unsigned antes = lote_accesos_n;
    for (uint64_t i = 0; i < t->count && !scope; ++i) {
        const buffer a = t->args[i];
        if (a.kind > OUTPUT || (inlined && inlined[i])) continue;
        const uintptr_t de = (uintptr_t)a.ptr;
        const uintptr_t hasta = de + (a.kind == FULL ? a.len : rows) * a.size;
        if (de == hasta) continue;
        if (!bufs[i]) { scope = 1; break; }
        const int escribe = a.kind == OUTPUT;
        for (unsigned k = 0; k < antes && !scope; ++k) {
            if ((escribe || lote_accesos[k].escribe) &&
                de < lote_accesos[k].hasta && lote_accesos[k].de < hasta) {
                if (fuerza_scope ||
                    !lote_bar_add(lote_accesos[k].buf, bar_raw, bar_res, &bn) ||
                    !lote_bar_add(bufs[i], bar_raw, bar_res, &bn)) {
                    scope = 1;
                }
            }
        }
    }
    if (scope) {
        *bar_scope = 1;
        lote_anota_tarea(t, rows, bufs, inlined);
        return 1;
    }
    // Compactar únicamente los búferes incluidos en la barrera; el resto conserva su historial.
    if (bn > 0) {
        unsigned w = 0;
        for (unsigned k = 0; k < antes; ++k) {
            int cubierto = 0;
            for (unsigned m = 0; m < bn; ++m) {
                if (lote_accesos[k].buf == bar_raw[m]) { cubierto = 1; break; }
            }
            if (!cubierto) lote_accesos[w++] = lote_accesos[k];
        }
        lote_accesos_n = w;
    }
    unsigned n = lote_accesos_n;
    for (uint64_t i = 0; i < t->count; ++i) {
        const buffer a = t->args[i];
        if (a.kind > OUTPUT || (inlined && inlined[i])) continue;
        const uintptr_t de = (uintptr_t)a.ptr;
        const uintptr_t hasta = de + (a.kind == FULL ? a.len : rows) * a.size;
        if (de == hasta) continue;
        if (n == LOTE_ACCESOS) {
            *bar_n = 0;
            *bar_scope = 1;
            lote_anota_tarea(t, rows, bufs, inlined);
            return 1;
        }
        lote_accesos[n].buf = bufs[i];
        lote_accesos[n].de = de;
        lote_accesos[n].hasta = hasta;
        lote_accesos[n].escribe = a.kind == OUTPUT;
        ++n;
    }
    lote_accesos_n = n;
    *bar_n = bn;
    return bn > 0;
}

// Anillo persistente de búferes de trampas para no reservar uno por lote.
// metal_flush espera a todos los CB de lote_enviados antes de devolver la ranura al anillo.
enum { LOTE_TRAPS = 8 };
static id<MTLBuffer> lote_traps[LOTE_TRAPS];
static unsigned lote_trap_idx;
static id<MTLBuffer> lote_trap;
// Cada trozo kernels (OSIR_LOTE_TROZO; con replay, 48; si no se fija, 64 en el primer trozo del
// lote para arrancar pronto la GPU y 512 en los siguientes) se envía lo codificado y se sigue en
// otro command buffer de la misma cola: la GPU trabaja mientras el host codifica.
static NSMutableArray<id<MTLCommandBuffer>> *lote_enviados;
static unsigned lote_en_trozo;
static int lote_nonres_dirty;
// Una misma activación sin registrar debe usar el mismo MTLBuffer en
// todo el lote. Metal no rastrea dependencias entre dos envoltorios de
// la misma página. Acotar la caché y serializar los solapes parciales.
enum { LOTE_BUFFERS = 512 };
typedef struct {
    uintptr_t begin, end;
    size_t off;
    void *buffer;
    uint8_t written;
} lote_buffer;
static lote_buffer lote_buffers[LOTE_BUFFERS];
static unsigned lote_count;

static void lote_clear_buffers(void) {
    while (lote_count) CFRelease(lote_buffers[--lote_count].buffer);
}

// Referencias retenidas para búferes transitorios y pipelines cuando el command buffer no las retiene.
// Se liberan en metal_flush una vez que todos los CB han terminado en la GPU.
static void **lote_keep;
static unsigned lote_keep_n, lote_keep_cap;

// Conjunto abierto de pipelines retenidos en el lote: evita UAF y ABA si pipe_cache desaloja una entrada.
enum { LOTE_PIPE_SEEN = 512 };
static void *lote_pipe_seen[LOTE_PIPE_SEEN];

static void lote_reset_pipe_seen(void) {
    memset(lote_pipe_seen, 0, sizeof lote_pipe_seen);
}

static int lote_keep_reserve(unsigned extra) {
    if (!extra) return 0;
    if (lote_keep_cap - lote_keep_n >= extra) return 0;
    if (extra > ~0u - lote_keep_n) return -1;
    unsigned need = lote_keep_n + extra;
    unsigned ncap = lote_keep_cap ? lote_keep_cap : 256u;
    while (ncap < need) {
        if (ncap > (~0u) / 2u) { ncap = need; break; }
        ncap *= 2u;
    }
    if ((size_t)ncap > SIZE_MAX / sizeof *lote_keep) return -1;
    void **nv = realloc(lote_keep, (size_t)ncap * sizeof *nv);
    if (!nv) return -1;
    lote_keep = nv;
    lote_keep_cap = ncap;
    return 0;
}

static int lote_keep_add(void *buf) {
    if (!buf) return 0;
    if (lote_keep_reserve(1)) return -1;
    lote_keep[lote_keep_n++] = buf;
    return 0;
}

static void lote_keep_pipeline(void *pipeline) {
    if (!pipeline) return;
    const unsigned home = (unsigned)(((uint64_t)(uintptr_t)pipeline * UINT64_C(11400714819323198485)) >> 55);
    for (unsigned k = 0; k < LOTE_PIPE_SEEN; ++k) {
        void **slot = &lote_pipe_seen[(home + k) & (LOTE_PIPE_SEEN - 1)];
        if (*slot == pipeline) return;
        if (!*slot) {
            *slot = pipeline;
            break;
        }
    }
    CFRetain(pipeline);
    if (lote_keep_add(pipeline) != 0) CFRelease(pipeline);
}

static void lote_clear_keep(void) {
    while (lote_keep_n) CFRelease(lote_keep[--lote_keep_n]);
    lote_reset_pipe_seen();
}

// Pequeños búferes de solo lectura fuera de residentes y sin escrituras previas en este lote:
// `setBytes` los copia en el command buffer sin crear un MTLBuffer ni forzar esperas.
static int lote_can_inline_at(const void *p, size_t n, size_t at) {
    if (!p || !n || n > 4096) return 0;
    uintptr_t start = (uintptr_t)p;
    if (n > UINTPTR_MAX - start) return 0;
    uintptr_t end = start + n;
    if ((at && start < (uintptr_t)residents[at-1].ptr + residents[at-1].bytes)
        || (at < resident_count && end > (uintptr_t)residents[at].ptr))
        return 0;
    for (unsigned i = 0; i < lote_count; ++i)
        if (lote_buffers[i].written && start < lote_buffers[i].end && end > lote_buffers[i].begin)
            return 0;
    return 1;
}

static void *lote_wrap_at(const void *p, size_t n, size_t *off, int *nonres, int *sync, int write, size_t at) {
    uintptr_t start = (uintptr_t)p;
    if (n > UINTPTR_MAX - start) return NULL;
    uintptr_t end = start + n;
    if (at && end <= (uintptr_t)residents[at-1].ptr + residents[at-1].bytes)
        return metal_wrap_at(mdev, p, n, off, nonres, at, osir_res_untracked);

    int overlap = (at && start < (uintptr_t)residents[at-1].ptr + residents[at-1].bytes)
        || (at < resident_count && end > (uintptr_t)residents[at].ptr);
    for (unsigned i = 0; i < lote_count; ++i) {
        if (start >= lote_buffers[i].begin && end <= lote_buffers[i].end && !overlap) {
            lote_buffers[i].written |= (uint8_t)write;
            *off = lote_buffers[i].off + (start - lote_buffers[i].begin);
            *nonres = 0; // prestado por la caché hasta metal_flush
            return lote_buffers[i].buffer;
        }
        overlap |= start < lote_buffers[i].end && end > lote_buffers[i].begin;
        if (overlap) break;
    }
    void *buf = metal_wrap_at(mdev, p, n, off, nonres, at, osir_res_untracked);
    if (!buf) return NULL;
    if (overlap || lote_count == LOTE_BUFFERS) {
        *sync = 1;
    } else {
        lote_buffers[lote_count++] = (lote_buffer){start, end, *off, buf, (uint8_t)write};
        *nonres = 0; // la caché adquiere la referencia de metal_wrap_at
    }
    return buf;
}

static double lote_gpu_s;
OBS(
// De qué función es cada command buffer de lote_enviados: al observar llevan un kernel cada uno.
static const char **obs_lote;
static size_t obs_lote_n, obs_lote_cap;
)

static int lote_trap_abre(void) {
    if (lote_trap) return 0;
    const unsigned slot = lote_trap_idx & (LOTE_TRAPS - 1);
    if (!lote_traps[slot]) {
        lote_traps[slot] = [mdev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!lote_traps[slot]) return -1;
    }
    memset(lote_traps[slot].contents, 0, 4);
    lote_trap = lote_traps[slot];
    lote_enviados = [NSMutableArray array];
    return 0;
}

static int metal_lote_trozo(void) {
    OBS(if (osir_obs_gpu_mira()) return 1;)
    enum { LOTE_FIRST_CHUNK = 64, LOTE_NEXT_CHUNK = 512, LOTE_REPLAY_CHUNK = 48 };
    static int fijo; // -1: adaptativo; >0: valor explícito de OSIR_LOTE_TROZO
    if (!fijo) {
        const char *s = getenv("OSIR_LOTE_TROZO");
        int v = 0;
        if (s && *s) {
            char *end = NULL;
            long parsed = strtol(s, &end, 10);
            if (end != s && *end == '\0' && parsed > 0)
                v = parsed > 4096 ? 4096 : (int)parsed;
        }
        fijo = v ? v : -1;
    }
    if (fijo > 0) return fijo;
    // Con replay activo se mantiene 48 para no inflar la memoria de las instantáneas.
    if (env_value(ENV_REPLAY)) return LOTE_REPLAY_CHUNK;
    return (!lote_enviados || lote_enviados.count == 0) ? LOTE_FIRST_CHUNK : LOTE_NEXT_CHUNK;
}

// Dos marcas por encoder, resueltas juntas después de la espera normal del lote.
// Si faltan los contadores, OSIR_LOTE_DEPURA conserva la vía de un envío por núcleo.
static id<MTLCounterSampleBuffer> marcas;
static struct { const char *fuente; uint64_t filas; } medida[MAX_MUESTRAS_METAL];
static MTLTimestamp cpu_inicio, gpu_inicio;

static void prepara_marcas(void) {
    static int listo;
    if (listo) return;
    listo = 1;
    if (!getenv("OSIR_LOTE_ENCODERS") || !getenv("OSIR_LOTE_TIEMPOS")) return;
    if (@available(macOS 11.0, *)) {
        if (![mdev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
        for (id<MTLCounterSet> set in mdev.counterSets) {
            if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = set;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = 2 * MAX_MUESTRAS_METAL;
            marcas = [mdev newCounterSampleBufferWithDescriptor:d error:NULL];
            break;
        }
    }
}

static void lee_marcas(void) {
    if (!lote_muestras) return;
    const int n = lote_muestras;
    lote_muestras = 0;
    if (@available(macOS 11.0, *)) {
        MTLTimestamp cpu_fin, gpu_fin;
        [mdev sampleTimestamps:&cpu_fin gpuTimestamp:&gpu_fin];
        NSData *datos = [marcas resolveCounterRange:NSMakeRange(0, 2 * n)];
        if (datos.length != 2 * n * sizeof(MTLCounterResultTimestamp) ||
            gpu_fin <= gpu_inicio || cpu_fin <= cpu_inicio) return;
        // Metal devuelve el reloj de CPU en nanosegundos, incluso en Apple Silicon.
        const double ms = (double)(cpu_fin - cpu_inicio) / (gpu_fin - gpu_inicio)
                          * 1e-6;
        const MTLCounterResultTimestamp *v = datos.bytes;
        for (int i = 0; i < n; ++i) {
            const uint64_t a = v[2*i].timestamp, b = v[2*i+1].timestamp;
            if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
            const char *nom;
            int len = fuente_nombre(medida[i].fuente, &nom);
            fprintf(stderr, "osir kernel %.*s %llu %.6f\n", len, nom,
                    (unsigned long long)medida[i].filas, (b - a) * ms);
        }
    }
}

// En modo de prueba se codifican también dos copias del tramo. Metal
// retiene los buffers y copia los escalares en setBytes al codificar.
static id<MTLCommandBuffer> repetido_cb[2];
static id<MTLComputeCommandEncoder> repetido_enc[2];
static id<MTLFence> repetido_fence[2];
static int repetido_fence_pend[2];
static replay_slot *imagen_metal;

static void metal_envia_tramo(void) {
    lote_cierra_enc();
    metal_res_commit();
    [lote_cb commit];
    if (!imagen_metal) return;
    id<MTLCommandBuffer> actual = lote_cb;
    for (int pass = 0; ; ++pass) {
        [actual waitUntilCompleted];
        if (actual.status != MTLCommandBufferStatusCompleted) replay_error();
        replay_check(imagen_metal, pass, replay_metal_read, replay_metal_write, "in `tramo Metal`");
        if (pass == 2) break;
        [repetido_enc[pass] endEncoding];
        actual = repetido_cb[pass];
        [actual commit];
        repetido_enc[pass] = nil;
        repetido_cb[pass] = nil;
        repetido_fence_pend[pass] = 0;
    }
    lote_fence_pendiente = 0;
    if (lote_trace) fprintf(stderr, "osir replay Metal: %u núcleos, 3 ejecuciones iguales\n", lote_en_trozo);
    replay_free(imagen_metal);
    imagen_metal = NULL;
}

static int metal_encode(task *t, uint64_t rows) {
    if (metal_setup()) {
        OBS(obs_porque = "no hay una GPU de Metal";)
        return -1;
    }
    const pipe_entry *nucleo = metal_pipeline_lookup(t->source);
    if (!nucleo) return -1;
    void *pipeline = nucleo->pipeline;
    uint32_t rows32 = (uint32_t)rows;
    // Si hay pocos grupos SIMD independientes, repartirlos entre más núcleos.
    // Solo los bucles de 32 carriles por salida o por tesela de cuatro salidas.
    const int pocos = (nucleo->tile == 1 && rows <= 128) || (nucleo->tile == 4 && rows <= 16384);
    const uint64_t width = nucleo->hilos ? nucleo->hilos : nucleo->lanes == 32 && pocos ? 32 : 256;
    uint64_t groups = nucleo->hilos ? metal_grupos_de_teselas(nucleo, t, rows) : metal_groups(rows, nucleo->lanes, nucleo->tile, width), start = 0;
    if (!groups) return -1;
    // Primero se comprueba y envuelve todo; nada se codifica si algo falla.
    const size_t nbuf = t->count ? (size_t)t->count : 1;
    void *bufs[nbuf];
    uint8_t nonres[nbuf];
    uint8_t inlined[nbuf];
    size_t offs[nbuf];
    size_t ilens[nbuf];
    uint64_t wrapped = 0;
    int ambiguous = 0;
    for (uint64_t i=0; i<t->count; ++i) {
        buffer a = t->args[i];
        bufs[i] = NULL;
        nonres[i] = 0;
        inlined[i] = 0;
        offs[i] = 0;
        ilens[i] = 0;
        if (a.kind == COUNT || a.kind == VALUE || a.kind == TRAP) { wrapped = i + 1; continue; }
        if (a.kind == PARTIAL || ES_CUENTA(a)) goto fail;
        uint64_t n = a.kind == FULL ? a.len : rows;
        size_t bytes = n*a.size;
        const size_t at = resident_upto(a.ptr);
        if (a.kind != OUTPUT && bytes && bytes <= 4096 && lote_can_inline_at(a.ptr, bytes, at)) {
            inlined[i] = 1;
            ilens[i] = bytes;
            wrapped = i + 1;
            continue;
        }
        if (!bytes) bytes = 1;
        OBS(obs_porque = bytes > mmax ? "un argumento es mayor de lo que admite la GPU" : "la GPU no puede leer la memoria de un argumento";)
        if (bytes > mmax) goto fail;
        int nr = 0;
        bufs[i] = lote_wrap_at(a.ptr, bytes, &offs[i], &nr, &ambiguous, a.kind == OUTPUT, at);
        nonres[i] = (uint8_t)nr;
        if (!bufs[i]) goto fail;
        wrapped = i + 1;
    }
    unsigned nr_count = 0;
    for (uint64_t i = 0; i < t->count; ++i) nr_count += nonres[i];
    if (nr_count == ~0u || lote_keep_reserve(nr_count + 1u)) goto fail;
    const unsigned trozo = (unsigned)metal_lote_trozo();
    // La barrera cubre ambos lados de un acceso sin identidad estable.
    const int sync_nonres = ambiguous || lote_nonres_dirty;
    if (lote_cb && (lote_en_trozo >= trozo || sync_nonres)) {
        @autoreleasepool {
            metal_envia_tramo();
            OBS(const uint64_t obs_t = now_ns();)
            if (sync_nonres) [lote_cb waitUntilCompleted];
            OBS(if (sync_nonres) obs_anota(NULL, OBS_ESPERA, 1, 0, now_ns() - obs_t);)
            [lote_enviados addObject:lote_cb];
            lote_cb = nil;
            lote_enc = nil;
            lote_nonres_dirty = 0;
            if (sync_nonres) lote_fence_pendiente = 0;
        }
    }
    if (!lote_trap) {
        @autoreleasepool {
            if (lote_trap_abre()) goto fail;
        }
    }
    if (!lote_cb || marcas) {
        @autoreleasepool {
            prepara_marcas();
            const int cb_nuevo = !lote_cb;
            if (cb_nuevo) {
                lote_cb = lote_new_cb();
                lote_en_trozo = 0;
                lote_nonres_dirty = 0;
            } else {
                lote_cierra_enc();
            }
            if (marcas) {
                if (@available(macOS 11.0, *)) {
                    if (!lote_muestras) [mdev sampleTimestamps:&cpu_inicio gpuTimestamp:&gpu_inicio];
                    MTLComputePassDescriptor *d = [MTLComputePassDescriptor computePassDescriptor];
                    MTLComputePassSampleBufferAttachmentDescriptor *a = d.sampleBufferAttachments[0];
                    a.sampleBuffer = marcas;
                    a.startOfEncoderSampleIndex = 2 * lote_muestras;
                    a.endOfEncoderSampleIndex = 2 * lote_muestras + 1;
                    lote_enc = [lote_cb computeCommandEncoderWithDescriptor:d];
                }
                if (!lote_enc) {
                    // Conservar lote_cb si ya traía un updateFence pendiente para no dejarlo huérfano.
                    if (cb_nuevo) lote_cb = nil;
                    goto fail;
                }
                if (lote_fence && lote_fence_pendiente) [lote_enc waitForFence:lote_fence];
                lote_accesos_n = 0;
                lote_tope = 0;
                lote_reset_bind();
                medida[lote_muestras].fuente = t->source;
                medida[lote_muestras++].filas = rows;
            } else {
                lote_enc = lote_codificador(lote_cb);
                if (!lote_enc) { lote_cb = nil; goto fail; }
            }
        }
    }
    // Transfiere los búferes transitorios y retiene el pipeline antes de codificar
    // para garantizar su vida hasta metal_flush (evita UAF y ABA).
    for (uint64_t i = 0; i < t->count; ++i) {
        if (nonres[i]) {
            lote_keep[lote_keep_n++] = bufs[i];
            nonres[i] = 0;
        }
    }
    lote_keep_pipeline(pipeline);
    lote_nonres_dirty = ambiguous;
    ++lote_en_trozo;
    OBS(
    if (obs_lote_n == obs_lote_cap) {
        obs_lote_cap = obs_lote_cap ? 2 * obs_lote_cap : 1024;
        if (!(obs_lote = realloc(obs_lote, obs_lote_cap * sizeof *obs_lote))) abort();
    }
    obs_lote[obs_lote_n++] = t->source;
    )
    if (!imagen_metal && lote_en_trozo == 1 && env_value(ENV_REPLAY)) {
        replay_save(&imagen_metal, 33, (uintptr_t)lote_trap.contents, 4, replay_metal_read);
        for (int pass = 0; pass < 2; ++pass) {
            repetido_cb[pass] = [mqueue commandBuffer];
            if (!repetido_cb[pass]) replay_error();
        }
    }
    if (imagen_metal) {
        for (uint64_t i = 0; i < t->count; ++i) {
            buffer a = t->args[i];
            if (a.kind == OUTPUT)
                replay_save(&imagen_metal, i, (uintptr_t)a.ptr, rows * a.size, replay_metal_read);
        }
    }
    __unsafe_unretained id<MTLResource> bar_res[LOTE_BAR_MAX];
    unsigned bar_n = 0;
    int bar_scope = 0;
    const int barrera = lote_depende(t, rows, bufs, inlined, ambiguous, bar_res, &bar_n, &bar_scope);
    lote_barreras += barrera;
    for (int pass = 0; pass < (imagen_metal ? 3 : 1); ++pass) {
        id<MTLComputeCommandEncoder> enc = lote_enc;
        if (pass) {
            if (marcas && repetido_enc[pass-1]) {
                if (!repetido_fence[pass-1]) repetido_fence[pass-1] = [mdev newFence];
                if (!repetido_fence[pass-1]) replay_error();
                [repetido_enc[pass-1] updateFence:repetido_fence[pass-1]];
                repetido_fence_pend[pass-1] = 1;
                [repetido_enc[pass-1] endEncoding];
                repetido_enc[pass-1] = nil;
            }
            if (!repetido_enc[pass-1]) {
                repetido_enc[pass-1] = [repetido_cb[pass-1] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (repetido_enc[pass-1] && repetido_fence[pass-1] && repetido_fence_pend[pass-1])
                    [repetido_enc[pass-1] waitForFence:repetido_fence[pass-1]];
            }
            enc = repetido_enc[pass-1];
            if (!enc) replay_error();
        }
        if (barrera) {
            if (bar_scope || !bar_n) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            else [enc memoryBarrierWithResources:bar_res count:bar_n];
        }
        if (pass == 0) {
            if (pipeline != lote_last_pipe) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
                lote_last_pipe = pipeline;
            }
            for (uint64_t i = 0; i < t->count; ++i) {
                buffer a = t->args[i];
                if (a.kind == COUNT || a.kind == VALUE) {
                    [enc setBytes:a.kind == COUNT ? &rows32 : a.ptr length:a.size atIndex:i];
                    if (i < LOTE_MAX_BIND) lote_last_buf[i] = NULL;
                } else if (a.kind == TRAP) {
                    void *tp = (__bridge void *)lote_trap;
                    if (i >= LOTE_MAX_BIND || lote_last_buf[i] != tp || lote_last_off[i] != 0) {
                        [enc setBuffer:lote_trap offset:0 atIndex:i];
                        if (i < LOTE_MAX_BIND) { lote_last_buf[i] = tp; lote_last_off[i] = 0; }
                    }
                } else if (inlined[i]) {
                    [enc setBytes:a.ptr length:ilens[i] atIndex:i];
                    if (i < LOTE_MAX_BIND) lote_last_buf[i] = NULL;
                } else {
                    if (i >= LOTE_MAX_BIND || lote_last_buf[i] != bufs[i] || lote_last_off[i] != offs[i]) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:offs[i] atIndex:i];
                        if (i < LOTE_MAX_BIND) { lote_last_buf[i] = bufs[i]; lote_last_off[i] = offs[i]; }
                    }
                }
            }
            [enc setBytes:&start length:8 atIndex:t->count];
            if (t->count < LOTE_MAX_BIND) lote_last_buf[t->count] = NULL;
        } else {
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
            for (uint64_t i = 0; i < t->count; ++i) {
                buffer a = t->args[i];
                if (a.kind == COUNT || a.kind == VALUE) [enc setBytes:a.kind == COUNT ? &rows32 : a.ptr length:a.size atIndex:i];
                else if (a.kind == TRAP) [enc setBuffer:lote_trap offset:0 atIndex:i];
                else if (inlined[i]) [enc setBytes:a.ptr length:ilens[i] atIndex:i];
                else [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:offs[i] atIndex:i];
            }
            [enc setBytes:&start length:8 atIndex:t->count];
        }
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
    }
    return 0;
fail:
    if (!lote_cb && !lote_enviados.count) {
        lote_clear_buffers();
        lote_clear_keep();
        lote_trap = nil;
        lote_enviados = nil;
    }
    for (uint64_t k=0; k<wrapped; ++k) {
        if (nonres[k] && bufs[k]) CFRelease(bufs[k]);
    }
    return -1;
}

// Espera breve activa antes de dormir en el semáforo de Metal; se desactiva con OSIR_METAL_SPIN=0.
static void metal_wait_cb(id<MTLCommandBuffer> cb) {
    if (!cb || cb.status >= MTLCommandBufferStatusCompleted) return;
    static int spin_on;
    if (!spin_on) {
        const char *e = getenv("OSIR_METAL_SPIN");
        spin_on = (e && e[0] == '0' && e[1] == '\0') ? -1 : 1;
    }
    if (spin_on > 0) {
        const uint64_t t0 = now_ns();
        unsigned it = 0;
        for (;;) {
            if (cb.status >= MTLCommandBufferStatusCompleted) return;
            if ((++it & 15u) == 0u && now_ns() - t0 >= 200000u) break;
#if defined(__aarch64__)
            __builtin_arm_yield();
#endif
        }
    }
    [cb waitUntilCompleted];
}

// Espera lo encolado. 0 si todo terminó sin trampas (ni subnormales); -1 si no.
static uint32_t lote_trap_bits;
static int metal_flush(void) {
    if (!lote_trap) { lote_clear_buffers(); lote_clear_keep(); return 0; }
    int bad = 0;
    @autoreleasepool {
        if (lote_cb) {
            metal_envia_tramo();
            [lote_enviados addObject:lote_cb];
        }
        OBS(const uint64_t obs_t = now_ns();)
        metal_wait_cb(lote_enviados.lastObject);
        OBS(obs_anota(NULL, OBS_ESPERA, 1, 0, now_ns() - obs_t); double hasta = 0; size_t k = 0;)
        lote_gpu_s = 0;
        for (id<MTLCommandBuffer> cb in lote_enviados) {
            [cb waitUntilCompleted];
            bad |= cb.status != MTLCommandBufferStatusCompleted;
            lote_gpu_s += cb.GPUEndTime - cb.GPUStartTime;
            OBS(if (osir_obs_gpu_mira() && k < obs_lote_n) obs_kernel(obs_lote[k++], cb, &hasta);)
        }
        lee_marcas();
        OBS(obs_lote_n = 0;)
        lote_trap_bits = *(uint32_t *)lote_trap.contents;
        // En modo lote, cualquier trampa (incluida OSIR_TRAP_SIEMPRE) devuelve -1 para que
        // osir_rt_lote_fin() descarte el lote y el host reintente fuera de lote vía metal_loop,
        // que intercepta OSIR_TRAP_SIEMPRE y despacha `osir_loop_siempre` sin corrupción silenciosa.
        if ((lote_trap_bits & OSIR_TRAP_SIEMPRE) && getenv("OSIR_LOTE_DEPURA")) {
            const uint32_t otras = lote_trap_bits & ~OSIR_TRAP_SIEMPRE;
            fprintf(stderr, "osir lote: núcleo rápido pidió osir_loop_siempre (OSIR_TRAP_SIEMPRE=0x%x, otras_trampas=0x%x)\n",
                    OSIR_TRAP_SIEMPRE, otras);
        }
        bad |= lote_trap_bits != 0;
        // Aquí ya han terminado todos los CB del lote: se puede reciclar esta ranura.
        lote_trap_idx = (lote_trap_idx + 1) & (LOTE_TRAPS - 1);
        lote_cb = nil;
        lote_enc = nil;
        lote_en_trozo = 0;
        lote_nonres_dirty = 0;
        lote_fence_pendiente = 0;
        lote_accesos_n = 0;
        lote_tope = 0;
        lote_trap = nil;
        lote_clear_buffers();
        lote_clear_keep();
        lote_enviados = nil;
    }
    return bad ? -1 : 0;
}

// Envía lo codificado y deja que se siga en otro command buffer. Con `devices` tomado.
static void metal_corta(void) {
    if (!lote_cb) return;
    @autoreleasepool {
        metal_envia_tramo();
        // El siguiente kernel ya no sabría que hay que esperar a este.
        if (lote_nonres_dirty) {
            [lote_cb waitUntilCompleted];
            lote_fence_pendiente = 0;
        }
        [lote_enviados addObject:lote_cb];
        lote_cb = nil;
        lote_enc = nil;
        lote_en_trozo = 0;
        lote_nonres_dirty = 0;
    }
}

// Si la GPU ha terminado con todo lo enviado. No espera.
static int metal_acabado(void) {
    id<MTLCommandBuffer> cb = lote_enviados.lastObject;
    return !cb || cb.status >= MTLCommandBufferStatusCompleted;
}

#ifdef OSIR_IO_TANDA
// La red y el disco dentro de un lote (el contrato, en osir_dot.c). La memoria es la misma para la CPU y la GPU, así
// que no se copia nada; lo que hay que resolver es cuándo ve cada una lo que ha escrito la otra. Hay dos formas:
//
// - Un kernel que avisa y otro que mira la memoria hasta que la CPU contesta. Parar cuesta unos 12 us, pero lo que ha
//   escrito un kernel normal se queda en la caché de la GPU y lo que ha escrito la CPU no llega a ella: `asoma` repasa
//   esos bytes con accesos coherentes, a unos 40 us por MB (sin eso, los datos salen mal siempre).
// - Un MTLSharedEvent entre dos command buffers: unos 80 us, sin repaso, y mientras espera la GPU está libre.
//
// Van por evento la primera de cada lote, porque los equipos llegan a ella cada uno a su hora, las de muchos bytes y
// todas si no hay MSL 3.2. En las demás el kernel mira medio segundo como mucho, para no dejar la pantalla sin GPU. Si
// se pasa, lo de detrás se calcula con datos a medias y el lote se da por malo (osir_rt_tanda_tarde).
static NSString *const tanda_fuente =
    @"#include <metal_stdlib>\n"
     "#pragma METAL internals : enable\n"
     "using namespace metal;\n"
     "#define VALLA atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3))\n"
     "typedef volatile coherent(system) device uint *zona;\n"
     "kernel void asoma(zona x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = x[i]; }\n"
     "kernel void avisa(zona m [[buffer(0)]], constant uint &v [[buffer(1)]]) { VALLA; m[0] = v; VALLA; }\n"
     "kernel void espera(zona m [[buffer(0)]], constant uint &v [[buffer(1)]]) {\n"
     "    for (uint k = 0; k < 2000000u && !m[48]; k++) { VALLA; if (int(m[32] - v) >= 0) return; }\n"
     "    m[48] = 1u;\n"
     "}\n";
enum { TANDA_LARGA = 4 << 20, TANDA_TURNOS = 256 };
static struct {
    int lista; // 1, con kernels; 2, solo eventos; -1, no se puede
    uint32_t turno;
    id<MTLComputePipelineState> asoma, avisa, espera;
    id<MTLBuffer> marca;             // [0], el último turno de la GPU; [32], el último contestado; [48], si alguno llegó tarde
    id<MTLSharedEvent> llega, sigue; // lo mismo, con eventos
    id<MTLCommandBuffer> de[TANDA_TURNOS]; // dónde va el aviso de cada turno
    uint8_t evento[TANDA_TURNOS];
} tanda;

// Que haya un command buffer con su codificador, como en metal_encode.
static int tanda_abre(void) {
    @autoreleasepool {
        if (!lote_trap && lote_trap_abre()) return -1;
        if (!lote_cb) {
            lote_cb = lote_new_cb();
            lote_en_trozo = 0;
            lote_nonres_dirty = 0;
        }
        if (lote_cb && !lote_enc) lote_enc = lote_codificador(lote_cb);
        if (lote_enc) return 0;
        lote_cb = nil;
        return -1;
    }
}

static id<MTLComputePipelineState> tanda_kernel(id<MTLLibrary> lib, NSString *nombre) {
    id<MTLFunction> f = [lib newFunctionWithName:nombre];
    return f ? [mdev newComputePipelineStateWithFunction:f error:NULL] : nil;
}

static int tanda_lista(void) {
    if (tanda.lista) return tanda.lista > 0 ? 0 : -1;
    if (metal_setup()) return -1;
    @autoreleasepool {
        tanda.llega = [mdev newSharedEvent];
        tanda.sigue = [mdev newSharedEvent];
        tanda.lista = tanda.llega && tanda.sigue ? 2 : -1;
        // Para las pruebas: con «evento» no se usan los kernels.
        const char *como = getenv("OSIR_GPU_ESPERA");
        if (tanda.lista < 0 || (como && !strcmp(como, "evento"))) return tanda.lista > 0 ? 0 : -1;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            MTLCompileOptions *op = [MTLCompileOptions new];
            op.languageVersion = MTLLanguageVersion3_2;
            id<MTLLibrary> lib = [mdev newLibraryWithSource:tanda_fuente options:op error:NULL];
            tanda.asoma = tanda_kernel(lib, @"asoma");
            tanda.avisa = tanda_kernel(lib, @"avisa");
            tanda.espera = tanda_kernel(lib, @"espera");
            tanda.marca = [mdev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            if (tanda.asoma && tanda.avisa && tanda.espera && tanda.marca) tanda.lista = 1;
        }
#endif
    }
    return 0;
}

static void tanda_uno(id<MTLComputePipelineState> k, uint32_t turno) {
    [lote_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    lote_accesos_n = 0;
    lote_tope = 1;
    lote_reset_bind();
    [lote_enc setComputePipelineState:k];
    [lote_enc setBuffer:tanda.marca offset:0 atIndex:0];
    [lote_enc setBytes:&turno length:4 atIndex:1];
    [lote_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

// Repasa los `n` bytes que empiezan en `off` de `b`.
static void tanda_asoma(id<MTLBuffer> b, size_t off, uint64_t n) {
    if (!n) return;
    [lote_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    lote_accesos_n = 0;
    lote_tope = 1;
    lote_reset_bind();
    [lote_enc setComputePipelineState:tanda.asoma];
    [lote_enc setBuffer:b offset:off atIndex:0];
    [lote_enc dispatchThreads:MTLSizeMake(n / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(n / 4, 256u), 1, 1)];
}

// El búfer de Metal de [p, p+n) para el lote en curso, con un command buffer abierto. NULL si no se puede.
static void *tanda_envuelve(uint8_t *p, uint64_t n, size_t *off, int *suelto) {
    if (!n || n > mmax || ((uintptr_t)p | n) % 4) return NULL;
    int solapa = 0;
    void *b = lote_wrap_at(p, n, off, suelto, &solapa, 1, resident_upto(p));
    if (b && (solapa || lote_nonres_dirty)) { // Lo mismo que en metal_encode: sin identidad estable, todo en serie.
        metal_corta();
        for (id<MTLCommandBuffer> cb in lote_enviados) [cb waitUntilCompleted];
        lote_fence_pendiente = 0;
    }
    if (!b || tanda_abre()) {
        if (b && *suelto) CFRelease(b);
        return NULL;
    }
    // Con un command buffer sin retención, lote_keep conserva los búferes sueltos hasta metal_flush.
    if (*suelto) {
        if (lote_keep_add(b)) {
            CFRelease(b);
            return NULL;
        }
        *suelto = 0;
    }
    lote_nonres_dirty = solapa;
    return b;
}

// La GPU avisa cuando p[de, de+n), lo que pone este equipo, está en memoria. p[lo, hi) es el búfer entero.
int osir_rt_tanda_sale(uint8_t *p, uint64_t lo, uint64_t hi, uint64_t de, uint64_t n, int primera, uint32_t *turno) {
    if (env_value(ENV_REPLAY)) return -1; // No repetir señales de red o de disco.
    OBS(if (osir_obs_gpu_mira()) return -1;) // Al medir por kernel, cada command buffer lleva uno: se espera a la GPU.
    int mal = -1;
    pthread_mutex_lock(&devices);
    @autoreleasepool {
        if (tanda_lista() || tanda_abre()) goto fin;
        size_t off = 0;
        int suelto = 0;
        void *b = NULL;
        if (tanda.lista == 1 && !primera && hi - lo < TANDA_LARGA) b = tanda_envuelve(p + lo, hi - lo, &off, &suelto);
        if (tanda_abre()) goto fin;
        if (++tanda.turno == 0) ++tanda.turno;
        const uint32_t v = tanda.turno;
        if (b) {
            // El búfer entero, no solo lo propio: si algún kernel ha escrito en lo de los demás, esas líneas siguen en la
            // caché de la GPU y taparían lo que va a llegar.
            tanda_asoma((__bridge id<MTLBuffer>)b, off, hi - lo);
            tanda_uno(tanda.avisa, v);
            if (suelto) CFRelease(b);
        }
        tanda.de[v % TANDA_TURNOS] = lote_cb;
        tanda.evento[v % TANDA_TURNOS] = !b;
        if (!b) {
            lote_cierra_enc();
            [lote_cb encodeSignalEvent:tanda.llega value:v];
        }
        metal_corta(); // Cuanto antes llegue, antes salen los datos.
        *turno = v;
        lote_pendiente = 1;
        mal = 0;
    }
fin:
    pthread_mutex_unlock(&devices);
    return mal;
}

// La GPU no pasa de aquí hasta que se conteste el turno, y desde aquí ve lo que han puesto los demás.
int osir_rt_tanda_entra(uint32_t turno, uint8_t *p, uint64_t lo, uint64_t hi, uint64_t de, uint64_t n) {
    int mal = -1;
    pthread_mutex_lock(&devices);
    @autoreleasepool {
        if (tanda.evento[turno % TANDA_TURNOS]) {
            metal_corta();
            lote_cb = lote_new_cb();
            if (!lote_cb) goto fin;
            [lote_cb encodeWaitForEvent:tanda.sigue value:turno];
            if (tanda_abre()) goto fin;
        } else {
            size_t off = 0;
            int suelto = 0;
            void *b = tanda_envuelve(p + lo, hi - lo, &off, &suelto);
            if (!b) {
                metal_corta(); // Lo siguiente se enviará con los datos ya puestos, y entonces la GPU los ve.
                goto fin;
            }
            tanda_uno(tanda.espera, turno);
            tanda_asoma((__bridge id<MTLBuffer>)b, off, de - lo);
            tanda_asoma((__bridge id<MTLBuffer>)b, off + (de + n - lo), hi - (de + n));
            if (suelto) CFRelease(b);
        }
        lote_pendiente = 1;
        mal = 0;
    }
fin:
    pthread_mutex_unlock(&devices);
    return mal;
}

// En el hilo que se reúne: espera a que la GPU llegue al turno. -1 si no va a llegar.
int osir_rt_tanda_espera(uint32_t turno) {
    const unsigned i = turno % TANDA_TURNOS;
    volatile uint32_t *marca = tanda.evento[i] ? NULL : tanda.marca.contents;
    const uint64_t desde = now_ns();
    for (;;) {
        // Primero el estado: si acaba entre medias, el aviso ya está.
        const MTLCommandBufferStatus como = now_ns() - desde > 1000000 ? tanda.de[i].status : MTLCommandBufferStatusCommitted;
        if (marca ? (int32_t)(__atomic_load_n(marca, __ATOMIC_ACQUIRE) - turno) >= 0 : tanda.llega.signaledValue >= turno) return 0;
        if (como == MTLCommandBufferStatusCompleted || como == MTLCommandBufferStatusError) return -1;
        // Las reuniones de una pasada van seguidas: se insiste un rato antes de dormir.
        if (now_ns() - desde > 5000000) usleep(20);
    }
}

// Lo recibido está en su sitio (o ha fallado, y entonces lo dice el final del lote): la GPU sigue.
void osir_rt_tanda_responde(uint32_t turno) {
    @autoreleasepool {
        if (tanda.evento[turno % TANDA_TURNOS]) tanda.sigue.signaledValue = turno;
        else __atomic_store_n((uint32_t *)tanda.marca.contents + 32, turno, __ATOMIC_SEQ_CST);
    }
}

// Con la GPU parada: si algún kernel se cansó de esperar desde la última vez que se preguntó.
int osir_rt_tanda_tarde(void) {
    uint32_t *m = tanda.lista == 1 ? tanda.marca.contents : NULL;
    if (!m || !m[48]) return 0;
    m[48] = 0;
    return 1;
}

// Lo que la GPU tiene encolado ahora, para quien vaya a escribir en un búfer que quizá lea. NULL si no hay nada.
void *osir_rt_tanda_marca(void) {
    void *m = NULL;
    pthread_mutex_lock(&devices);
    metal_corta();
    if (lote_enviados.count && lote_enviados.lastObject.status != MTLCommandBufferStatusCompleted) m = (__bridge_retained void *)[lote_enviados copy];
    pthread_mutex_unlock(&devices);
    return m;
}

void osir_rt_tanda_alcanza(void *m) {
    @autoreleasepool {
        NSArray<id<MTLCommandBuffer>> *v = (__bridge_transfer NSArray *)m;
        for (id<MTLCommandBuffer> cb in v) [cb waitUntilCompleted];
    }
}
#endif
