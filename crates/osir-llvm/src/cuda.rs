//! Preludio de los kernels CUDA C que emite el traductor de [`crate::metal`].
//!
//! Los kernels salen del mismo traductor que los de Metal (ver «Dialecto CUDA» en
//! `metal.rs`). Su cuerpo usa los nombres de MSL (`uint`, `sqrt`, `numeric_limits`,
//! `as_type`, `atomic_fetch_or_explicit`...). Aquí se definen dentro de
//! `namespace osir_k`, donde ocultan los globales del mismo nombre, con la semántica que
//! espera el traductor: IEEE 754 sin contraer, enteros de ancho fijo, `clz`/`ctz` con
//! el ancho del tipo para 0, y `min`/`max` de IEEE 754-2019 (los escribe el traductor).
//!
//! El mismo texto compila en tres entornos:
//! - **NVRTC** (o `nvcc`): lo que usa el runtime en la GPU. Opciones: `--fmad=false`
//!   (sin contraer `a*b+c`), y las de serie `--ftz=false --prec-div=true --prec-sqrt=true`.
//! - **clang sin el SDK de CUDA** (`clang -x cuda --cuda-device-only -nocudainc -nocudalib
//!   -ffp-contract=off`): para comprobar en una máquina sin NVIDIA que el texto genera PTX.
//!   `fmod` de este entorno no es exacto (LLVM lo expande con una división); no se usa
//!   para ejecutar.
//! - **CPU** (`-DOSIR_CUDA_EMU`, C++17): las pruebas diferenciales ejecutan aquí los
//!   kernels contra el intérprete. Un lanzador hace de rejilla: fija los índices de cada
//!   hilo con `osir_emu_set` y, en las reducciones, lanza un hilo del sistema por hilo del
//!   bloque y les da una barrera con `osir_emu_set_barrier`.
//!
//! Todos los argumentos de un kernel son punteros a memoria del dispositivo, también los
//! escalares (`const T* x_p`, que el kernel lee al empezar). Es el mismo contrato que en
//! Metal, donde cada argumento es un buffer: el host y las pruebas no cambian.

/// Lo que va antes del `namespace`: detección del entorno, cabeceras y macros.
pub(crate) const TOP: &str = r#"// --- Entorno -----------------------------------------------------------------
#if defined(__CUDACC_RTC__) || (defined(__CUDACC__) && !defined(__clang__))
#define OSIR_NV 1
#define OSIR_FN __device__ inline
#define OSIR_SHARED __shared__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#include <mma.h>
#endif
#elif defined(__clang__) && defined(__CUDA__)
#define OSIR_CLANG 1
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#define OSIR_FN __device__ inline
#define OSIR_SHARED __shared__
#elif defined(OSIR_CUDA_EMU)
#include <cmath>
#define __global__
#define __device__
#define OSIR_FN inline
#define OSIR_SHARED static
#else
#error "OSIR CUDA: compilar con NVRTC, nvcc, clang -x cuda o -DOSIR_CUDA_EMU"
#endif
"#;

/// Tipos y funciones con nombre de MSL, dentro de `namespace osir_k`.
pub(crate) const COMPAT: &str = r#"typedef unsigned char uchar;
typedef signed char schar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
typedef unsigned int atomic_uint;
typedef int atomic_int;
enum memory_order { memory_order_relaxed };

// Bits de un float.
#if defined(OSIR_NV)
OSIR_FN uint osir_fbits(float x) { return __float_as_uint(x); }
OSIR_FN float osir_bitsf(uint u) { return __uint_as_float(u); }
#else
OSIR_FN uint osir_fbits(float x) { return __builtin_bit_cast(uint, x); }
OSIR_FN float osir_bitsf(uint u) { return __builtin_bit_cast(float, u); }
#endif
template <class T, class U> OSIR_FN T as_type(U u);
template <> OSIR_FN uint as_type<uint, uint>(uint u) { return u; }
template <> OSIR_FN uint as_type<uint, float>(float x) { return osir_fbits(x); }
template <> OSIR_FN float as_type<float, uint>(uint u) { return osir_bitsf(u); }
template <> OSIR_FN int as_type<int, uint>(uint u) { return (int)u; }
#ifndef INFINITY
#define INFINITY (osir_bitsf(0x7f800000u))
#endif
#ifndef NAN
#define NAN (osir_bitsf(0x7fc00000u))
#endif

// Clasificación por bits (igual en los tres entornos).
OSIR_FN bool isnan(float x) { return (osir_fbits(x) & 0x7fffffffu) > 0x7f800000u; }
OSIR_FN bool isinf(float x) { return (osir_fbits(x) & 0x7fffffffu) == 0x7f800000u; }
OSIR_FN bool isfinite(float x) { return (osir_fbits(x) & 0x7fffffffu) < 0x7f800000u; }
OSIR_FN bool signbit(float x) { return (osir_fbits(x) >> 31) != 0u; }
OSIR_FN float abs(float x) { return osir_bitsf(osir_fbits(x) & 0x7fffffffu); }

// Operaciones IEEE con redondeo al más cercano.
#if defined(OSIR_NV)
OSIR_FN float sqrt(float x) { return __fsqrt_rn(x); }
OSIR_FN float floor(float x) { return floorf(x); }
OSIR_FN float ceil(float x) { return ceilf(x); }
OSIR_FN float trunc(float x) { return truncf(x); }
OSIR_FN float fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
OSIR_FN float fmod(float a, float b) { return fmodf(a, b); }
OSIR_FN float copysign(float a, float b) { return copysignf(a, b); }
OSIR_FN float exp(float x) { return expf(x); }
OSIR_FN float log(float x) { return logf(x); }
OSIR_FN float pow(float a, float b) { return powf(a, b); }
#elif defined(OSIR_CLANG)
OSIR_FN float sqrt(float x) { return __nvvm_sqrt_rn_f(x); }
OSIR_FN float floor(float x) { return __nvvm_floor_f(x); }
OSIR_FN float ceil(float x) { return __nvvm_ceil_f(x); }
OSIR_FN float trunc(float x) { return __nvvm_trunc_f(x); }
OSIR_FN float fma(float a, float b, float c) { return __nvvm_fma_rn_f(a, b, c); }
OSIR_FN float fmod(float a, float b) { return __builtin_fmodf(a, b); }
OSIR_FN float copysign(float a, float b) { return __builtin_copysignf(a, b); }
// Solo con `approx(...)`: el traductor rechaza `exp`/`log`/`pow` en `ieee754`.
OSIR_FN float exp(float x) { return __nvvm_ex2_approx_f(x * 1.4426950408889634f); }
OSIR_FN float log(float x) { return __nvvm_lg2_approx_f(x) * 0.6931471805599453f; }
OSIR_FN float pow(float a, float b) { return __nvvm_ex2_approx_f(b * __nvvm_lg2_approx_f(a)); }
#else
OSIR_FN float sqrt(float x) { return std::sqrt(x); }
OSIR_FN float floor(float x) { return std::floor(x); }
OSIR_FN float ceil(float x) { return std::ceil(x); }
OSIR_FN float trunc(float x) { return std::trunc(x); }
OSIR_FN float fma(float a, float b, float c) { return std::fma(a, b, c); }
OSIR_FN float fmod(float a, float b) { return std::fmod(a, b); }
OSIR_FN float copysign(float a, float b) { return std::copysign(a, b); }
// Como en la GPU, menos lo que le falta a su `ex2` para ser exacto.
OSIR_FN float exp(float x) { return std::exp2(x * 1.4426950408889634f); }
OSIR_FN float log(float x) { return std::log(x); }
OSIR_FN float pow(float a, float b) { return std::pow(a, b); }
#endif

// f64 (CUDA sí lo tiene; Metal no): las mismas funciones en `double`.
#if defined(OSIR_NV)
OSIR_FN ulong osir_dbits(double x) { return (ulong)__double_as_longlong(x); }
OSIR_FN double osir_bitsd(ulong u) { return __longlong_as_double((long long)u); }
OSIR_FN double sqrt(double x) { return __dsqrt_rn(x); }
OSIR_FN double floor(double x) { return ::floor(x); }
OSIR_FN double ceil(double x) { return ::ceil(x); }
OSIR_FN double trunc(double x) { return ::trunc(x); }
OSIR_FN double fma(double a, double b, double c) { return __fma_rn(a, b, c); }
OSIR_FN double fmod(double a, double b) { return ::fmod(a, b); }
#elif defined(OSIR_CLANG)
OSIR_FN ulong osir_dbits(double x) { return __builtin_bit_cast(ulong, x); }
OSIR_FN double osir_bitsd(ulong u) { return __builtin_bit_cast(double, u); }
OSIR_FN double sqrt(double x) { return __nvvm_sqrt_rn_d(x); }
OSIR_FN double floor(double x) { return __nvvm_floor_d(x); }
OSIR_FN double ceil(double x) { return __nvvm_ceil_d(x); }
OSIR_FN double trunc(double x) { return __nvvm_trunc_d(x); }
OSIR_FN double fma(double a, double b, double c) { return __nvvm_fma_rn_d(a, b, c); }
OSIR_FN double fmod(double a, double b) { return __builtin_fmod(a, b); }
#else
OSIR_FN ulong osir_dbits(double x) { return __builtin_bit_cast(ulong, x); }
OSIR_FN double osir_bitsd(ulong u) { return __builtin_bit_cast(double, u); }
OSIR_FN double sqrt(double x) { return std::sqrt(x); }
OSIR_FN double floor(double x) { return std::floor(x); }
OSIR_FN double ceil(double x) { return std::ceil(x); }
OSIR_FN double trunc(double x) { return std::trunc(x); }
OSIR_FN double fma(double a, double b, double c) { return std::fma(a, b, c); }
OSIR_FN double fmod(double a, double b) { return std::fmod(a, b); }
#endif
template <> OSIR_FN ulong as_type<ulong, double>(double x) { return osir_dbits(x); }
template <> OSIR_FN long as_type<long, double>(double x) { return (long)osir_dbits(x); }
template <> OSIR_FN double as_type<double, ulong>(ulong u) { return osir_bitsd(u); }
template <> OSIR_FN double as_type<double, long>(long u) { return osir_bitsd((ulong)u); }
OSIR_FN bool isnan(double x) { return (osir_dbits(x) & 0x7ffffffffffffffful) > 0x7ff0000000000000ul; }
OSIR_FN bool isinf(double x) { return (osir_dbits(x) & 0x7ffffffffffffffful) == 0x7ff0000000000000ul; }
OSIR_FN bool isfinite(double x) { return (osir_dbits(x) & 0x7ffffffffffffffful) < 0x7ff0000000000000ul; }
OSIR_FN bool signbit(double x) { return (osir_dbits(x) >> 63) != 0ul; }
OSIR_FN double abs(double x) { return osir_bitsd(osir_dbits(x) & 0x7ffffffffffffffful); }
OSIR_FN double copysign(double a, double b) { return osir_bitsd((osir_dbits(a) & 0x7ffffffffffffffful) | (osir_dbits(b) & 0x8000000000000000ul)); }

// f16: los 16 bits en un `ushort`. Cada operación se hace en `float` y se redondea una
// vez a `half`, que da lo mismo que la operación IEEE en `half` (24 bits ≥ 2·11 + 2);
// la `fma` en `double` (el producto es exacto y la suma redondea una vez). En la GPU,
// las conversiones son `cvt` de PTX; en la CPU, `_Float16`.
#if defined(OSIR_CUDA_EMU)
OSIR_FN float osir_h2f(ushort h) { return (float)__builtin_bit_cast(_Float16, h); }
OSIR_FN ushort osir_f2h(float f) { return __builtin_bit_cast(ushort, (_Float16)f); }
OSIR_FN ushort osir_d2h(double d) { return __builtin_bit_cast(ushort, (_Float16)d); }
#else
OSIR_FN float osir_h2f(ushort h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
OSIR_FN ushort osir_f2h(float f) { ushort h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
OSIR_FN ushort osir_d2h(double d) { ushort h; asm("cvt.rn.f16.f64 %0, %1;" : "=h"(h) : "d"(d)); return h; }
#endif
struct half {
    ushort bits;
    half() = default;
    OSIR_FN half(float f) : bits(osir_f2h(f)) {}
    OSIR_FN half(double d) : bits(osir_d2h(d)) {}
    OSIR_FN half(int i) : bits(osir_f2h((float)i)) {}
    OSIR_FN explicit operator float() const { return osir_h2f(bits); }
    OSIR_FN explicit operator double() const { return osir_h2f(bits); }
};
OSIR_FN half osir_hbits(ushort b) { half h; h.bits = b; return h; }
OSIR_FN float osir_hf(half h) { return osir_h2f(h.bits); }
template <> OSIR_FN ushort as_type<ushort, half>(half h) { return h.bits; }
template <> OSIR_FN short as_type<short, half>(half h) { return (short)h.bits; }
template <> OSIR_FN half as_type<half, ushort>(ushort u) { return osir_hbits(u); }
template <> OSIR_FN half as_type<half, short>(short u) { return osir_hbits((ushort)u); }
OSIR_FN half operator+(half a, half b) { return half(osir_hf(a) + osir_hf(b)); }
OSIR_FN half operator-(half a, half b) { return half(osir_hf(a) - osir_hf(b)); }
OSIR_FN half operator*(half a, half b) { return half(osir_hf(a) * osir_hf(b)); }
OSIR_FN half operator/(half a, half b) { return half(osir_hf(a) / osir_hf(b)); }
OSIR_FN half operator-(half a) { return osir_hbits((ushort)(a.bits ^ 0x8000u)); }
OSIR_FN bool operator==(half a, half b) { return osir_hf(a) == osir_hf(b); }
OSIR_FN bool operator!=(half a, half b) { return osir_hf(a) != osir_hf(b); }
OSIR_FN bool operator<(half a, half b) { return osir_hf(a) < osir_hf(b); }
OSIR_FN bool operator<=(half a, half b) { return osir_hf(a) <= osir_hf(b); }
OSIR_FN bool operator>(half a, half b) { return osir_hf(a) > osir_hf(b); }
OSIR_FN bool operator>=(half a, half b) { return osir_hf(a) >= osir_hf(b); }
OSIR_FN bool isnan(half x) { return (x.bits & 0x7fffu) > 0x7c00u; }
OSIR_FN bool isinf(half x) { return (x.bits & 0x7fffu) == 0x7c00u; }
OSIR_FN bool isfinite(half x) { return (x.bits & 0x7fffu) < 0x7c00u; }
OSIR_FN bool signbit(half x) { return (x.bits >> 15) != 0u; }
OSIR_FN half abs(half x) { return osir_hbits((ushort)(x.bits & 0x7fffu)); }
OSIR_FN half copysign(half a, half b) { return osir_hbits((ushort)((a.bits & 0x7fffu) | (b.bits & 0x8000u))); }
OSIR_FN half sqrt(half x) { return half(sqrt(osir_hf(x))); }
OSIR_FN half floor(half x) { return half(floor(osir_hf(x))); }
OSIR_FN half ceil(half x) { return half(ceil(osir_hf(x))); }
OSIR_FN half trunc(half x) { return half(trunc(osir_hf(x))); }
OSIR_FN half fmod(half a, half b) { return half(fmod(osir_hf(a), osir_hf(b))); }
OSIR_FN half fma(half a, half b, half c) { return half((double)osir_hf(a) * (double)osir_hf(b) + (double)osir_hf(c)); }
OSIR_FN half exp(half x) { return half(exp(osir_hf(x))); }
OSIR_FN half log(half x) { return half(log(osir_hf(x))); }
OSIR_FN half pow(half a, half b) { return half(pow(osir_hf(a), osir_hf(b))); }

// Recuento de bits de 32 y 64 bits; con 0, clz y ctz dan el ancho.
#if defined(OSIR_NV)
OSIR_FN uint osir_popc32(uint x) { return (uint)__popc(x); }
OSIR_FN uint osir_popc64(ulong x) { return (uint)__popcll((unsigned long long)x); }
OSIR_FN uint osir_clz32(uint x) { return (uint)__clz((int)x); }
OSIR_FN uint osir_clz64(ulong x) { return (uint)__clzll((long long)x); }
OSIR_FN uint osir_ctz32(uint x) { return x == 0u ? 32u : (uint)(__ffs((int)x) - 1); }
OSIR_FN uint osir_ctz64(ulong x) { return x == 0ul ? 64u : (uint)(__ffsll((long long)x) - 1); }
OSIR_FN long mulhi(long a, long b) { return (long)__mul64hi((long long)a, (long long)b); }
OSIR_FN ulong mulhi(ulong a, ulong b) { return (ulong)__umul64hi((unsigned long long)a, (unsigned long long)b); }
#elif defined(OSIR_CLANG)
OSIR_FN uint osir_popc32(uint x) { return (uint)__builtin_popcount(x); }
OSIR_FN uint osir_popc64(ulong x) { return (uint)__builtin_popcountl(x); }
OSIR_FN uint osir_clz32(uint x) { return x == 0u ? 32u : (uint)__builtin_clz(x); }
OSIR_FN uint osir_clz64(ulong x) { return x == 0ul ? 64u : (uint)__builtin_clzl(x); }
OSIR_FN uint osir_ctz32(uint x) { return x == 0u ? 32u : (uint)__builtin_ctz(x); }
OSIR_FN uint osir_ctz64(ulong x) { return x == 0ul ? 64u : (uint)__builtin_ctzl(x); }
OSIR_FN long mulhi(long a, long b) { return (long)__nvvm_mulhi_ll((long long)a, (long long)b); }
OSIR_FN ulong mulhi(ulong a, ulong b) { return (ulong)__nvvm_mulhi_ull((unsigned long long)a, (unsigned long long)b); }
#else
OSIR_FN uint osir_popc32(uint x) { return (uint)__builtin_popcount(x); }
OSIR_FN uint osir_popc64(ulong x) { return (uint)__builtin_popcountl(x); }
OSIR_FN uint osir_clz32(uint x) { return x == 0u ? 32u : (uint)__builtin_clz(x); }
OSIR_FN uint osir_clz64(ulong x) { return x == 0ul ? 64u : (uint)__builtin_clzl(x); }
OSIR_FN uint osir_ctz32(uint x) { return x == 0u ? 32u : (uint)__builtin_ctz(x); }
OSIR_FN uint osir_ctz64(ulong x) { return x == 0ul ? 64u : (uint)__builtin_ctzl(x); }
OSIR_FN long mulhi(long a, long b) { return (long)(((__int128)a * (__int128)b) >> 64); }
OSIR_FN ulong mulhi(ulong a, ulong b) { return (ulong)(((unsigned __int128)a * (unsigned __int128)b) >> 64); }
#endif
// Con el ancho del tipo, como en MSL (el resultado es del mismo tipo).
#define OSIR_BITS(T, U, W, BITS)                                                              \
    OSIR_FN T popcount(T x) { return (T)osir_popc##W((U)x); }                                  \
    OSIR_FN T clz(T x) { return (T)(osir_clz##W((U)x) - (W - BITS)); }                         \
    OSIR_FN T ctz(T x) { return (U)x == (U)0 ? (T)BITS : (T)osir_ctz##W((U)x); }
OSIR_BITS(uchar, uchar, 32, 8)
OSIR_BITS(schar, uchar, 32, 8)
OSIR_BITS(ushort, ushort, 32, 16)
OSIR_BITS(short, ushort, 32, 16)
OSIR_BITS(uint, uint, 32, 32)
OSIR_BITS(int, uint, 32, 32)
OSIR_BITS(ulong, ulong, 64, 64)
OSIR_BITS(long, ulong, 64, 64)
#undef OSIR_BITS

template <class T> OSIR_FN T min(T a, T b) { return b < a ? b : a; }
template <class T> OSIR_FN T max(T a, T b) { return a < b ? b : a; }

template <class T> struct numeric_limits;
#define OSIR_LIM(T, LO, HI)                                                                    \
    template <> struct numeric_limits<T> {                                                     \
        OSIR_FN static constexpr T lowest() { return LO; }                                     \
        OSIR_FN static constexpr T max() { return HI; }                                        \
    };
OSIR_LIM(bool, false, true)
OSIR_LIM(schar, (schar)-128, (schar)127)
OSIR_LIM(uchar, (uchar)0, (uchar)255)
OSIR_LIM(short, (short)-32768, (short)32767)
OSIR_LIM(ushort, (ushort)0, (ushort)65535)
OSIR_LIM(int, -2147483647 - 1, 2147483647)
OSIR_LIM(uint, 0u, 0xffffffffu)
OSIR_LIM(long, -9223372036854775807L - 1, 9223372036854775807L)
OSIR_LIM(ulong, 0ul, 0xfffffffffffffffful)
#undef OSIR_LIM

// Atómicos: los kernels solo hacen `or` sobre `trap` y lecturas `relaxed`.
#if defined(OSIR_NV)
OSIR_FN uint atomic_fetch_or_explicit(atomic_uint* p, uint v, memory_order) { return atomicOr(p, v); }
#elif defined(OSIR_CLANG)
OSIR_FN uint atomic_fetch_or_explicit(atomic_uint* p, uint v, memory_order) { return (uint)__nvvm_atom_or_gen_i((int*)p, (int)v); }
#else
OSIR_FN uint atomic_fetch_or_explicit(atomic_uint* p, uint v, memory_order) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
#endif
template <class T> OSIR_FN T atomic_load_explicit(const T* p, memory_order) { return *(const volatile T*)p; }

// Índices del hilo y barrera del bloque.
#if defined(OSIR_NV)
OSIR_FN uint osir_gid() { return blockIdx.x * blockDim.x + threadIdx.x; }
OSIR_FN uint osir_lid() { return threadIdx.x; }
OSIR_FN uint osir_tgid() { return blockIdx.x; }
OSIR_FN uint osir_hilos() { return gridDim.x * blockDim.x; }
OSIR_FN void osir_barrier() { __syncthreads(); }
OSIR_FN void osir_bloque() { __syncthreads(); }
#elif defined(OSIR_CLANG)
OSIR_FN uint osir_gid() { return __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x(); }
OSIR_FN uint osir_lid() { return __nvvm_read_ptx_sreg_tid_x(); }
OSIR_FN uint osir_tgid() { return __nvvm_read_ptx_sreg_ctaid_x(); }
OSIR_FN uint osir_hilos() { return __nvvm_read_ptx_sreg_nctaid_x() * __nvvm_read_ptx_sreg_ntid_x(); }
OSIR_FN void osir_barrier() { __syncthreads(); }
OSIR_FN void osir_bloque() { __syncthreads(); }
#else
struct osir_emu_ids { uint gid, lid, tgid; };
inline thread_local osir_emu_ids osir_emu_cur = {0u, 0u, 0u};
inline void (*osir_emu_barrier)() = nullptr;
inline uint osir_emu_hilos = 0u;  // 0: el lanzador no lo dice
OSIR_FN uint osir_gid() { return osir_emu_cur.gid; }
OSIR_FN uint osir_lid() { return osir_emu_cur.lid; }
OSIR_FN uint osir_tgid() { return osir_emu_cur.tgid; }
OSIR_FN uint osir_hilos() { return osir_emu_hilos; }
OSIR_FN void osir_barrier() { osir_emu_barrier(); }
// La del bloque en un kernel que va por warps: la de arriba junta entonces a los hilos de uno solo.
inline void (*osir_emu_bloque)() = nullptr;
OSIR_FN void osir_bloque() { osir_emu_bloque(); }
#endif

// Cuatro elementos seguidos de 4 bytes en una sola lectura; `p` va alineado a 16.
#if defined(OSIR_CLANG)
template <class T> using osir_v4 = T __attribute__((ext_vector_type(4)));
template <class T> OSIR_FN osir_v4<T> osir_lee4(const T* p) { return *reinterpret_cast<const osir_v4<T>*>(p); }
#else
template <class T> struct __attribute__((aligned(16))) osir_v4 { T x, y, z, w; };
#if defined(OSIR_NV)
template <class T> OSIR_FN osir_v4<T> osir_lee4(const T* p) { return *reinterpret_cast<const osir_v4<T>*>(p); }
#else
template <class T> OSIR_FN osir_v4<T> osir_lee4(const T* p) {
    if ((ulong)p & 15ul) __builtin_trap();  // en la GPU sería un error de dirección
    osir_v4<T> v;
    __builtin_memcpy(&v, p, 16);
    return v;
}
#endif
#endif

// Ocho `half` seguidos, de dos en dos en cada palabra; `p` va alineado a 16.
OSIR_FN osir_v4<uint> osir_lee8(const half* p) { return osir_lee4(reinterpret_cast<const uint*>(p)); }

// Intercambio dentro del warp (`fold` repartido entre 32 hilos): el valor del hilo
// `lane ^ o`. Los 32 hilos del warp llegan siempre juntos.
#if defined(OSIR_NV)
OSIR_FN uint osir_shfl_u32(uint v, uint o) { return __shfl_xor_sync(0xffffffffu, v, o); }
#elif defined(OSIR_CLANG)
OSIR_FN uint osir_shfl_u32(uint v, uint o) { return (uint)__nvvm_shfl_sync_bfly_i32(0xffffffffu, (int)v, (int)o, 0x1f); }
#else
// En la CPU, el bloque es un hilo del sistema por hilo y la barrera del bloque los junta.
inline uint osir_emu_lanes[1024];
OSIR_FN uint osir_shfl_u32(uint v, uint o) {
    const uint l = osir_lid();
    osir_emu_lanes[l] = v;
    osir_emu_barrier();
    const uint r = osir_emu_lanes[l ^ o];
    osir_emu_barrier();
    return r;
}
#endif
template <class T> OSIR_FN T osir_shfl_xor(T v, uint o) {
    static_assert(sizeof(T) <= 8, "osir_shfl_xor: 8 bytes at most");
    uint w[2] = {0u, 0u};
    __builtin_memcpy(w, &v, sizeof(T));
    w[0] = osir_shfl_u32(w[0], o);
    if (sizeof(T) > 4) w[1] = osir_shfl_u32(w[1], o);
    T r;
    __builtin_memcpy(&r, w, sizeof(T));
    return r;
}

// Producto de teselas de 16×16 de un warp: C += A·B, con A [m][k] y B [k][n] en memoria
// compartida (bits f16, filas de 16) y C en el fragmento `osir_frag`. Con sm_70 o más,
// los Tensor Cores (`wmma`); si no, el hilo `lane` calcula los elementos lane·8 .. lane·8+7
// de C. `osir_frag_store` deja C en memoria compartida, en filas de 16.
#if defined(OSIR_NV)
OSIR_FN void osir_warp_sync() { __syncwarp(); }
#elif defined(OSIR_CLANG)
OSIR_FN void osir_warp_sync() { __nvvm_bar_warp_sync(0xffffffffu); }
#else
OSIR_FN void osir_warp_sync() { osir_emu_barrier(); }
#endif
#if defined(OSIR_CLANG) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
struct osir_frag { float v[8]; };
OSIR_FN void osir_frag_zero(osir_frag& f, uint) { for (int j = 0; j < 8; ++j) f.v[j] = 0.0f; }
OSIR_FN void osir_mma(osir_frag& f, const ushort* a, const ushort* b, uint) {
    int fa[8], fb[8];
    __hmma_m16n16k16_ld_a(fa, (const int*)a, 16, 0);
    __hmma_m16n16k16_ld_b(fb, (const int*)b, 16, 0);
    __hmma_m16n16k16_mma_f32f32(f.v, fa, fb, f.v, 0, 0);
}
OSIR_FN void osir_frag_store(float* c, const osir_frag& f, uint) { __hmma_m16n16k16_st_c_f32(c, f.v, 16, 0); }
#elif defined(OSIR_NV) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
struct osir_frag { nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c; };
OSIR_FN void osir_frag_zero(osir_frag& f, uint) { nvcuda::wmma::fill_fragment(f.c, 0.0f); }
OSIR_FN void osir_mma(osir_frag& f, const ushort* a, const ushort* b, uint) {
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb;
    nvcuda::wmma::load_matrix_sync(fa, (const __half*)a, 16);
    nvcuda::wmma::load_matrix_sync(fb, (const __half*)b, 16);
    nvcuda::wmma::mma_sync(f.c, fa, fb, f.c);
}
OSIR_FN void osir_frag_store(float* c, const osir_frag& f, uint) { nvcuda::wmma::store_matrix_sync(c, f.c, 16, nvcuda::wmma::mem_row_major); }
#else
struct osir_frag { float v[8]; };
OSIR_FN void osir_frag_zero(osir_frag& f, uint) { for (int j = 0; j < 8; ++j) f.v[j] = 0.0f; }
OSIR_FN void osir_mma(osir_frag& f, const ushort* a, const ushort* b, uint lane) {
    for (uint j = 0u; j < 8u; ++j) {
        const uint i = lane * 8u + j, r = i / 16u, c = i % 16u;
        float s = f.v[j];
        for (uint q = 0u; q < 16u; ++q) s += osir_h2f(a[r * 16u + q]) * osir_h2f(b[q * 16u + c]);
        f.v[j] = s;
    }
}
OSIR_FN void osir_frag_store(float* c, const osir_frag& f, uint lane) { for (uint j = 0u; j < 8u; ++j) c[lane * 8u + j] = f.v[j]; }
#endif

// Aritmética de la guarda de los productos: marca `o` si desborda.
OSIR_FN ulong osir_mulo(ulong a, ulong b, bool& o) { const ulong r = a * b; if (a != 0ul && r / a != b) o = true; return r; }
OSIR_FN ulong osir_addo(ulong a, ulong b, bool& o) { const ulong r = a + b; if (r < a) o = true; return r; }
"#;

/// Exportaciones del entorno de CPU, después del `namespace`.
/// Lo que piden además los productos de `crate::metal::coop`. Solo va con ellos.
/// Lo que hace falta para contar dentro de un kernel (`--count`), además de [`crate::metal::CUENTA`]. Solo va en los que cuentan.
const CUENTA: &str = r#"
// Atómicos de `--count`.
#define OSIR_CNT OSIR_FN
#define OSIR_CNT_P atomic_uint*
#if defined(OSIR_NV)
OSIR_FN uint atomic_fetch_add_explicit(atomic_uint* p, uint v, memory_order) { return atomicAdd(p, v); }
OSIR_FN uint atomic_fetch_min_explicit(atomic_uint* p, uint v, memory_order) { return atomicMin(p, v); }
OSIR_FN uint atomic_fetch_max_explicit(atomic_uint* p, uint v, memory_order) { return atomicMax(p, v); }
OSIR_FN void osir_cnt_fadd(atomic_uint* p, float x) { atomicAdd(reinterpret_cast<float*>(p), x); }
#elif defined(OSIR_CLANG)
OSIR_FN uint atomic_fetch_add_explicit(atomic_uint* p, uint v, memory_order) { return (uint)__nvvm_atom_add_gen_i((int*)p, (int)v); }
OSIR_FN uint atomic_fetch_min_explicit(atomic_uint* p, uint v, memory_order) { return __nvvm_atom_min_gen_ui(p, v); }
OSIR_FN uint atomic_fetch_max_explicit(atomic_uint* p, uint v, memory_order) { return __nvvm_atom_max_gen_ui(p, v); }
OSIR_FN void osir_cnt_fadd(atomic_uint* p, float x) {
    for (uint old = *(const volatile uint*)p;;) {
        uint prev = (uint)__nvvm_atom_cas_gen_i((int*)p, (int)old, (int)osir_fbits(osir_bitsf(old) + x));
        if (prev == old) return;
        old = prev;
    }
}
#else
OSIR_FN uint atomic_fetch_add_explicit(atomic_uint* p, uint v, memory_order) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
OSIR_FN uint atomic_fetch_min_explicit(atomic_uint* p, uint v, memory_order) {
    uint old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v < old && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
OSIR_FN uint atomic_fetch_max_explicit(atomic_uint* p, uint v, memory_order) {
    uint old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > old && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
OSIR_FN void osir_cnt_fadd(atomic_uint* p, float x) {
    uint old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(p, &old, osir_fbits(osir_bitsf(old) + x), true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
#endif
"#;

const COOP: &str = r#"// Productos con núcleos tensor desde los registros (`crate::metal::coop`). Cada instrucción suma, sobre 64, 32 o 16 columnas de 4, 8
// o 16 bits, 16 filas de A por 8 columnas de B. El hilo 4·g + r pone de A las filas g y g + 8 en dos mitades de columnas (a0 y b0 la
// primera, a1 y b1 la segunda), de B la columna g en esas mitades, y del resultado lleva las filas g (c[0], c[1]) y g + 8 (c[2],
// c[3]) en las columnas 2r y 2r + 1 (ISA de PTX 8.5, §9.7.13.4). Piden sm_80.
#if defined(OSIR_CUDA_EMU) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
#define OSIR_COOP 1
#if defined(OSIR_CUDA_EMU)
struct osir_emu_warp { uint a[32][4], b[32][2]; };
inline osir_emu_warp osir_emu_coop[32];
// Instrucciones de un warp desde la última pregunta, para saber en las pruebas por dónde ha ido el kernel.
inline ulong osir_emu_hechas = 0ul;
extern "C" unsigned long osir_emu_mma() { const ulong n = osir_emu_hechas; osir_emu_hechas = 0ul; return n; }
template <int ANCHO, bool SIGNO> OSIR_FN int osir_pieza(uint r, uint n) {
    const uint v = r >> (n * ANCHO) & ((1u << ANCHO) - 1u);
    return SIGNO && v >> (ANCHO - 1) ? (int)v - (1 << ANCHO) : (int)v;
}
template <int ANCHO, bool SA, bool SB, class T> OSIR_FN void osir_mma_emu(T* c, uint a0, uint b0, uint a1, uint b1, uint x0, uint x1) {
    osir_emu_warp& w = osir_emu_coop[osir_lid() / 32u];
    const uint h = osir_lid() % 32u, por = 32 / ANCHO, media = 4 * por;
    const uint a[4] = {a0, b0, a1, b1};
    for (uint i = 0; i < 4; ++i) w.a[h][i] = a[i];
    w.b[h][0] = x0, w.b[h][1] = x1;
    if (osir_lid() == 0u) ++osir_emu_hechas;
    osir_barrier();
    for (uint i = 0; i < 4; ++i) {
        const uint fila = h / 4 + (i >= 2 ? 8 : 0), col = h % 4 * 2 + (i & 1);
        T s = c[i];
        for (uint k = 0; k < 2 * media; ++k) {
            const uint r = k % media / por, n = k % por, mitad = k / media;
            const uint ra = w.a[4 * (fila % 8) + r][2 * mitad + (fila >= 8)], rb = w.b[4 * col + r][mitad];
            if constexpr (ANCHO == 16) {
                const ushort x = (ushort)(ra >> (16 * n)), y = (ushort)(rb >> (16 * n));
                if constexpr (SA) s += osir_bitsf((uint)x << 16) * osir_bitsf((uint)y << 16);  // bf16
                else s += osir_h2f(x) * osir_h2f(y);
            } else s = (T)((uint)s + (uint)(osir_pieza<ANCHO, SA>(ra, n) * osir_pieza<ANCHO, SB>(rb, n)));
        }
        c[i] = s;
    }
    osir_barrier();
}
#define OSIR_MMA(NOMBRE, T, R, FORMA, TC, TA, TB, ANCHO, SA, SB) \
    OSIR_FN void osir_mma_##NOMBRE(T* c, uint a0, uint b0, uint a1, uint b1, uint x0, uint x1) { osir_mma_emu<ANCHO, SA, SB>(c, a0, b0, a1, b1, x0, x1); }
struct osir_v2 { uint x, y; };
OSIR_FN osir_v2 osir_lee2(const uint* p) {
    if ((ulong)p & 7ul) __builtin_trap();
    return {p[0], p[1]};
}
OSIR_FN const uchar* osir_salta(const uchar* p, uint cuanto, uint veces) { return p + (ulong)cuanto * veces; }
OSIR_FN void osir_guarda(uint&) {}
OSIR_FN void osir_guarda(uint&, uint&) {}
#else
#define OSIR_MMA(NOMBRE, T, R, FORMA, TC, TA, TB, ANCHO, SA, SB) \
    OSIR_FN void osir_mma_##NOMBRE(T* c, uint a0, uint b0, uint a1, uint b1, uint x0, uint x1) { \
        asm volatile("mma.sync.aligned." FORMA ".row.col." TC "." TA "." TB "." TC " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
                     : "+" R(c[0]), "+" R(c[1]), "+" R(c[2]), "+" R(c[3]) : "r"(a0), "r"(b0), "r"(a1), "r"(b1), "r"(x0), "r"(x1)); \
    }
struct osir_v2 { uint x, y; };
OSIR_FN osir_v2 osir_lee2(const uint* p) {
    osir_v2 v;
    asm("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
// Que estén calculados aquí: si no, el compilador los calcula donde se usan y guarda mientras todo lo que necesitan, o los saca del bucle.
OSIR_FN void osir_guarda(uint& a) { asm volatile("" : "+r"(a)); }
OSIR_FN void osir_guarda(uint& a, uint& b) { asm volatile("" : "+r"(a), "+r"(b)); }
// `p + cuanto·veces`, calculado aquí: si no, el compilador saca del bucle la dirección de cada fila y no caben en los registros.
OSIR_FN const uchar* osir_salta(const uchar* p, uint cuanto, uint veces) {
    asm volatile("" : "+r"(cuanto));
    return p + (ulong)cuanto * veces;
}
#endif
#define OSIR_MMA_ENTEROS(ANCHO, FORMA) \
    OSIR_MMA(u##ANCHO##u##ANCHO, int, "r", FORMA, "s32", "u" #ANCHO, "u" #ANCHO, ANCHO, false, false) \
    OSIR_MMA(u##ANCHO##s##ANCHO, int, "r", FORMA, "s32", "u" #ANCHO, "s" #ANCHO, ANCHO, false, true) \
    OSIR_MMA(s##ANCHO##u##ANCHO, int, "r", FORMA, "s32", "s" #ANCHO, "u" #ANCHO, ANCHO, true, false) \
    OSIR_MMA(s##ANCHO##s##ANCHO, int, "r", FORMA, "s32", "s" #ANCHO, "s" #ANCHO, ANCHO, true, true)
OSIR_MMA_ENTEROS(4, "m16n8k64")
OSIR_MMA_ENTEROS(8, "m16n8k32")
OSIR_MMA(f16, float, "f", "m16n8k16", "f32", "f16", "f16", 16, false, false)
OSIR_MMA(bf16, float, "f", "m16n8k16", "f32", "bf16", "bf16", 16, true, true)
#undef OSIR_MMA_ENTEROS
#undef OSIR_MMA
// Traer los pesos antes de que hagan falta. `osir_pide_l2` los acerca a la caché de la tarjeta, y es solo un aviso. `osir_copia16` los lleva a la
// memoria del bloque sin pasar por registros: no están hasta `osir_copias_listas`, que espera por lo que haya pedido este hilo antes de su último
// `osir_copias`. `_l1` pasa por la caché del procesador. Solo van en las formas que lo dicen.
#if defined(OSIR_CUDA_EMU)
struct osir_emu_copia { osir_v4<uint>* a; const uint* de; };
inline osir_emu_copia osir_emu_van[1024][256];
inline uint osir_emu_puestas[1024], osir_emu_echadas[1024];
inline ulong osir_emu_pedidas = 0ul, osir_emu_copiadas = 0ul;
extern "C" unsigned long osir_emu_adelantos(unsigned cual) {
    ulong& cuenta = cual ? osir_emu_copiadas : osir_emu_pedidas;
    const ulong n = cuenta;
    cuenta = 0ul;
    return n;
}
OSIR_FN void osir_pide_l2(const uchar* p) {
    (void)*(const volatile uchar*)p;  // Tiene que estar dentro de los pesos.
    ++osir_emu_pedidas;
}
OSIR_FN void osir_copia16(osir_v4<uint>* a, const uint* de) {
    uint& n = osir_emu_puestas[osir_lid()];
    if ((ulong)de & 15ul || n >= 256u) __builtin_trap();
    osir_emu_van[osir_lid()][n++] = {a, de};
    __builtin_memset(a, 0xa5, 16);  // Quien lo lea antes de tiempo verá esto.
    ++osir_emu_copiadas;
}
OSIR_FN void osir_copia16_l1(osir_v4<uint>* a, const uint* de) { osir_copia16(a, de); }
OSIR_FN void osir_copias() { osir_emu_echadas[osir_lid()] = osir_emu_puestas[osir_lid()]; }
OSIR_FN void osir_copias_listas() {
    const uint h = osir_lid(), n = osir_emu_echadas[h];
    for (uint i = 0u; i < n; ++i) __builtin_memcpy(osir_emu_van[h][i].a, osir_emu_van[h][i].de, 16);
    for (uint i = n; i < osir_emu_puestas[h]; ++i) osir_emu_van[h][i - n] = osir_emu_van[h][i];
    osir_emu_puestas[h] -= n, osir_emu_echadas[h] = 0u;
}
#else
OSIR_FN void osir_pide_l2(const uchar* p) { asm volatile("prefetch.global.L2 [%0];" : : "l"(p)); }
// La dirección de la memoria del bloque, en 32 bits, como la pide CUTLASS.
OSIR_FN void osir_copia16(osir_v4<uint>* a, const uint* de) {
    asm volatile("{ .reg .b64 osir_s; .reg .b32 osir_t; cvta.to.shared.u64 osir_s, %0; cvt.u32.u64 osir_t, osir_s; cp.async.cg.shared.global [osir_t], [%1], 16; }"
                 : : "l"(a), "l"(de) : "memory");
}
OSIR_FN void osir_copia16_l1(osir_v4<uint>* a, const uint* de) {
    asm volatile("{ .reg .b64 osir_s; .reg .b32 osir_t; cvta.to.shared.u64 osir_s, %0; cvt.u32.u64 osir_t, osir_s; cp.async.ca.shared.global [osir_t], [%1], 16; }"
                 : : "l"(a), "l"(de) : "memory");
}
OSIR_FN void osir_copias() { asm volatile("cp.async.commit_group;" : : : "memory"); }
OSIR_FN void osir_copias_listas() { asm volatile("cp.async.wait_group 0;" : : : "memory"); }
#endif
// Lo que haya en `p`, o ceros: las filas que sobran de una tesela no se leen.
OSIR_FN osir_v4<uint> osir_lee4_si(bool si, const uint* p) {
    if (si) return osir_lee4(p);
    return osir_v4<uint>{0u, 0u, 0u, 0u};
}
// Cuatro números seguidos, de una vez si se puede.
template <class T> OSIR_FN void osir_pon4(T* p, T a, T b, T c, T d) {
#if !defined(OSIR_CUDA_EMU)
    if (((ulong)p & 15ul) == 0ul) {
        asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" : : "l"(p), "r"(as_type<uint>(a)), "r"(as_type<uint>(b)), "r"(as_type<uint>(c)), "r"(as_type<uint>(d)) : "memory");
        return;
    }
#endif
    p[0] = a, p[1] = b, p[2] = c, p[3] = d;
}
OSIR_FN osir_v2 osir_lee2_si(bool si, const uint* p) {
    if (si) return osir_lee2(p);
    return osir_v2{0u, 0u};
}
// Lo que queda de un f32 al quitarle lo que dicen sus 16 bits altos: la resta es exacta.
OSIR_FN uint osir_resto16(uint w) { return osir_fbits(osir_bitsf(w) - osir_bitsf(w & 0xffff0000u)); }
OSIR_FN void osir_por2(int* s, uint n) {
    s[0] = (int)((uint)s[0] << n), s[1] = (int)((uint)s[1] << n), s[2] = (int)((uint)s[2] << n), s[3] = (int)((uint)s[3] << n);
}
#else
#define OSIR_COOP 0
#endif
// La resta que no baja de cero, dos f16 en un registro y cuatro números a una dirección múltiplo de 16.
OSIR_FN ulong osir_menos(ulong a, ulong b) { return a > b ? a - b : 0ul; }
OSIR_FN uint osir_par16(half a, half b) { return (uint)a.bits | (uint)b.bits << 16; }
template <class T> OSIR_FN void osir_pon4a(T* p, T a, T b, T c, T d) {
#if defined(OSIR_CUDA_EMU)
    if ((ulong)p & 15ul) __builtin_trap();
    p[0] = a, p[1] = b, p[2] = c, p[3] = d;
#else
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" : : "l"(p), "r"(as_type<uint>(a)), "r"(as_type<uint>(b)), "r"(as_type<uint>(c)), "r"(as_type<uint>(d)) : "memory");
#endif
}
// `minimum` y `maximum` de IEEE 754-2019: -0 < +0, y un NaN da NaN. Es lo que hacen `min.NaN` y `max.NaN`; en minúscula, el driver no las admite.
#if defined(OSIR_CUDA_EMU)
OSIR_FN float osir_max1(float a, float b) { return isnan(a) || isnan(b) ? a + b : a > b || (a == b && !signbit(a)) ? a : b; }
OSIR_FN float osir_min1(float a, float b) { return isnan(a) || isnan(b) ? a + b : a < b || (a == b && signbit(a)) ? a : b; }
#else
OSIR_FN float osir_max1(float a, float b) { float r; asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
OSIR_FN float osir_min1(float a, float b) { float r; asm("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
#endif
OSIR_FN ulong osir_mulj(ulong a, ulong b, bool& o) { if (mulhi(a, b) != 0ul) o = true; return a * b; }
"#;

pub(crate) const BOTTOM: &str = r#"#if defined(OSIR_CUDA_EMU)
extern "C" void osir_emu_set(unsigned gid, unsigned lid, unsigned tgid) { osir_k::osir_emu_cur = {gid, lid, tgid}; }
extern "C" void osir_emu_set_barrier(void (*f)()) { osir_k::osir_emu_barrier = f; }
extern "C" void osir_emu_set_bloque(void (*f)()) { osir_k::osir_emu_bloque = f; }
extern "C" void osir_emu_set_hilos(unsigned n) { osir_k::osir_emu_hilos = n; }
#endif
"#;

/// Fuente CUDA completo: preludio, `struct` de los registros y los kernels.
pub(crate) fn assemble(header: &str, structs: &str, body: &str) -> String {
    let mut out = String::from(header);
    out.push_str(TOP);
    out.push_str("\nnamespace osir_k {\n");
    out.push_str(COMPAT);
    if body.contains("#if OSIR_COOP") {
        out.push_str(COOP);
    }
    if body.contains("osir_gcnt") {
        out.push_str(CUENTA);
        out.push_str(crate::metal::CUENTA);
    }
    out.push('\n');
    out.push_str(structs);
    out.push_str(body);
    out.push_str("} // namespace osir_k\n");
    out.push_str(BOTTOM);
    out
}

/// Compilador de CUDA C a PTX que usa el reparto entre dispositivos (`--target=auto`).
/// Lo instala `osirc` en Linux cuando hay una GPU NVIDIA, o cuando se le dice la
/// arquitectura; sin él, los bucles van a Metal (macOS) o solo a la CPU.
pub type PtxCompiler = fn(&str) -> Option<String>;

static PTX_COMPILER: std::sync::RwLock<Option<PtxCompiler>> = std::sync::RwLock::new(None);

/// Instala (o quita, con `None`) el compilador a PTX de [`PtxCompiler`].
pub fn set_cuda_ptx_compiler(compiler: Option<PtxCompiler>) {
    *PTX_COMPILER.write().unwrap_or_else(|e| e.into_inner()) = compiler;
}

pub(crate) fn ptx_compiler() -> Option<PtxCompiler> {
    *PTX_COMPILER.read().unwrap_or_else(|e| e.into_inner())
}

/// Lo que falta para que un kernel no se compile al usarlo por primera vez: de su PTX, el código máquina de la GPU que hay. Lo
/// instala `osirc` cuando compila en la máquina que lo va a ejecutar. `None` si el driver no puede: entonces lo compila él al cargarlo.
pub type MachineCompiler = fn(&str) -> Option<Vec<u8>>;

static MACHINE_COMPILER: std::sync::RwLock<Option<MachineCompiler>> = std::sync::RwLock::new(None);

/// Instala (o quita, con `None`) el compilador a código máquina de [`MachineCompiler`].
pub fn set_cuda_machine_compiler(compiler: Option<MachineCompiler>) {
    *MACHINE_COMPILER.write().unwrap_or_else(|e| e.into_inner()) = compiler;
}

/// Un kernel como va en el programa: el PTX con sus marcas y, si hay [`MachineCompiler`], una última línea «`// osir-cubin BYTES`»
/// y, tras el cero en que acaba el texto, el código máquina en el siguiente múltiplo de 16. El runtime carga ese y, si la GPU no lo
/// admite porque es otra, el PTX. Lo segundo que se devuelve dice si lleva código máquina.
pub(crate) fn blob(mut text: String) -> (Vec<u8>, bool) {
    let compiler = *MACHINE_COMPILER.read().unwrap_or_else(|e| e.into_inner());
    let Some(machine) = compiler.and_then(|c| c(&text)) else { return (text.into_bytes(), false) };
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text += &format!("{CUBIN_MARK}{}\n", machine.len());
    let mut bytes = text.into_bytes();
    bytes.resize((bytes.len() + 1).next_multiple_of(16), 0);
    bytes.extend(machine);
    (bytes, true)
}

/// La última línea del texto de un kernel que lleva detrás su código máquina.
pub const CUBIN_MARK: &str = "// osir-cubin ";
/// Lo primero de un kernel PTX que incrusta `--target=auto`: el runtime solo lanza en
/// la GPU NVIDIA lo que empieza así (los kernels Metal del runtime no).
pub const PTX_MARK: &str = "// osir-ptx\n";
/// Segunda línea del blob si el kernel usa un warp (32 hilos) por fila.
pub const LANES_MARK: &str = "// osir-lanes 32\n";
/// Lo que lleva en su texto un kernel de Tensor Cores (ver [`crate::metal`]): un warp por
/// tesela de 16×16 de un producto, 32 hilos por cada 256 elementos.
pub(crate) const TILE_SOURCE: &str = "// osir-tile 256:";

/// Tercera línea (tras [`LANES_MARK`]) si el kernel va por teselas: la de su texto, hasta los
/// dos puntos. «`// osir-tile N`» son 32 hilos por cada N elementos. Si detrás lleva
/// «`UNA R T1,T2 n g…`», el runtime cuenta los warps justos (`cuda_tile_warps`): `n` y los
/// `g` son números o `@i`, el argumento `i` del kernel, y `R` es una lista, `R1,R2`, si cada T
/// lleva sus filas de pesos. Vacía si no va por teselas.
///
/// En un producto con núcleos tensor, tras las filas de pesos va, si cambian de unas filas de entrada a otras, cuántas lleva cada lote. Además,
/// añade una línea por cada función que trae, «`// osir-forma DESDE HILOS A B NOMBRE`»: la que se
/// lanza desde `DESDE` filas de entrada, con un warp por cada `A` filas de pesos y `B` de entrada y bloques de `HILOS`. `DESDE` lleva
/// detrás, si la forma es `once`, una `u` y los bloques que lleva a la vez un procesador.
pub fn tile_mark(src: &str) -> String {
    let linea = src.lines().map(str::trim_start).find(|l| l.starts_with("// osir-tile "));
    let mut marcas = linea.map_or_else(String::new, |l| format!("{}\n", l.split(':').next().unwrap_or(l)));
    for l in src.lines().map(str::trim_start).filter(|l| l.starts_with("// osir-forma ")) {
        marcas += l.split(':').next().unwrap_or(l);
        marcas.push('\n');
    }
    marcas
}

#[cfg(test)]
mod tests {
    /// Donde el runtime busca el código máquina: tras el cero del texto, en un múltiplo de 16.
    #[test]
    fn el_codigo_maquina_va_alineado_detras_del_texto() {
        for n in 0..40 {
            let texto = format!("{}{}", super::PTX_MARK, "x".repeat(n));
            assert_eq!(super::blob(texto.clone()), (texto.clone().into_bytes(), false));
            super::set_cuda_machine_compiler(Some(|t| Some(format!("ELF{}", t.len()).into_bytes())));
            let (b, lleva) = super::blob(texto.clone());
            super::set_cuda_machine_compiler(None);
            let fin = b.iter().position(|&c| c == 0).unwrap();
            let codigo = format!("ELF{}", texto.len());
            assert!(lleva && b[..fin].ends_with(format!("\n// osir-cubin {}\n", codigo.len()).as_bytes()));
            assert_eq!(&b[(fin + 1).next_multiple_of(16)..], codigo.as_bytes());
        }
    }

    /// Lo que se escribe a mano llega tal cual al driver de NVIDIA: `clang` no lo comprueba, y el simulador no lo ejecuta. Con
    /// `max.nan.f32` en vez de `max.NaN.f32` la atención entera se calculaba en la CPU sin que fallara ninguna prueba (docs/44).
    #[test]
    fn las_instrucciones_a_mano_son_las_que_admite_el_driver() {
        // Cargadas en una L4 con el driver 620.70. Una nueva va aquí después de cargarla en una tarjeta.
        let vale = [
            "cp.async.ca.shared.global", "cp.async.cg.shared.global", "cp.async.commit_group", "cp.async.wait_group", "cvt.f32.f16", "cvt.rn.f16.f32",
            "cvt.rn.f16.f64", "cvt.u32.u64", "cvta.to.shared.u64", "ld.global.v2.u32", "ld.global.v4.b32", "max.NaN.f32", "min.NaN.f32", "mma.sync.aligned.",
            "prefetch.global.L2", "st.global.v4.b32",
        ];
        let fuente = include_str!("cuda.rs").split("#[cfg(test)]").next().unwrap();
        let mut vistas = 0;
        for (i, _) in fuente.match_indices("asm") {
            let resto = fuente[i + 3..].trim_start_matches(" volatile");
            let Some(texto) = resto.strip_prefix("(\"") else { continue };
            // Un bloque entre llaves lleva varias y sus registros.
            for op in texto.split('"').next().unwrap().trim_start_matches('{').split(';').filter_map(|t| t.split_whitespace().next()).filter(|t| !matches!(*t, ".reg" | "}")) {
                assert!(vale.contains(&op), "`{op}` no se ha cargado en una tarjeta");
                vistas += 1;
            }
        }
        assert!(vistas >= 18, "{vistas}");
    }
}
