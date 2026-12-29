//! El [`Nucleo`] en C con los nombres de HIP, para las GPU de AMD, y lo que rodea a los kernels.
//!
//! El mismo texto compila en dos entornos:
//! - **`hipcc`** (o `clang -x hip`), con `-ffp-contract=off`: HIP junta por su cuenta `a * b + c` en una `fma`, y el `#pragma` no lo
//!   evita del todo. La división y la raíz de `f32` salen bien redondeadas de serie
//!   (`-fhip-fp32-correctly-rounded-divide-sqrt`).
//! - **CPU** (`-DOSIR_CUDA_EMU`, C++17): las pruebas ejecutan aquí los kernels con el mismo lanzador que los de CUDA
//!   (`crates/osirc/tests/support/cuda_emu_runner.cpp`).
//!
//! Los argumentos son todos punteros a la memoria de la tarjeta, como en CUDA.

use super::ficha::HIP;
use super::nucleo::*;
use super::texto::{self, Idioma, Texto};
use super::{baja, pasos};
use crate::generic::LowerError;
use crate::metal::{self, GpuLimit, MetalBuffer, MetalKernel};
use osir_core::{Module, ReduceOp};
use osir_plan::ModulePlan;
use std::collections::BTreeSet;
use std::fmt::Write;

const ANTES: &str = r#"// Compilar con hipcc -ffp-contract=off, o para la CPU con -DOSIR_CUDA_EMU.
#if defined(OSIR_CUDA_EMU)
#include <cmath>
#define __global__
#define OSIR_FN inline
#define OSIR_SHARED static
#else
#include <hip/hip_runtime.h>
#define OSIR_FN __device__ inline
#define OSIR_SHARED static __shared__
#endif
#pragma clang fp contract(off)

namespace osir_k {
typedef signed char schar;
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
typedef _Float16 half;
typedef uint atomic_uint;
typedef int atomic_int;
enum memory_order { memory_order_relaxed };

template <class T, class U> OSIR_FN T as_type(U u) { return __builtin_bit_cast(T, u); }

#define OSIR_REAL(T, S)                                                                        \
    OSIR_FN T abs(T x) { return __builtin_fabs##S(x); }                                        \
    OSIR_FN T sqrt(T x) { return __builtin_sqrt##S(x); }                                       \
    OSIR_FN T floor(T x) { return __builtin_floor##S(x); }                                     \
    OSIR_FN T ceil(T x) { return __builtin_ceil##S(x); }                                       \
    OSIR_FN T trunc(T x) { return __builtin_trunc##S(x); }                                     \
    OSIR_FN T fma(T a, T b, T c) { return __builtin_fma##S(a, b, c); }
OSIR_REAL(float, f)
OSIR_REAL(double, )
#undef OSIR_REAL
// En `float` y con un redondeo más sale lo mismo que en `half`: 24 bits son más que 2·11 + 2. La `fma`, en `double`.
OSIR_FN half abs(half x) { return as_type<half>((ushort)(as_type<ushort>(x) & 0x7fffu)); }
OSIR_FN half sqrt(half x) { return (half)sqrt((float)x); }
OSIR_FN half floor(half x) { return (half)floor((float)x); }
OSIR_FN half ceil(half x) { return (half)ceil((float)x); }
OSIR_FN half trunc(half x) { return (half)trunc((float)x); }
OSIR_FN half fma(half a, half b, half c) { return (half)((double)a * (double)b + (double)c); }
// Solo con `approx(...)`: en `ieee754` el traductor las rechaza.
OSIR_FN float exp(float x) { return ::expf(x); }
OSIR_FN float log(float x) { return ::logf(x); }
OSIR_FN float pow(float a, float b) { return ::powf(a, b); }
OSIR_FN half exp(half x) { return (half)::expf((float)x); }
OSIR_FN half log(half x) { return (half)::logf((float)x); }
OSIR_FN half pow(half a, half b) { return (half)::powf((float)a, (float)b); }

// Los unos y los ceros de un entero, en su tipo; de un cero, su ancho.
#define OSIR_BITS(T, U, B)                                                                     \
    OSIR_FN T popcount(T x) { return (T)__builtin_popcountl((ulong)(U)x); }                    \
    OSIR_FN T clz(T x) { return (T)((U)x == 0 ? B : __builtin_clzl((ulong)(U)x) - (64 - B)); }  \
    OSIR_FN T ctz(T x) { return (T)((U)x == 0 ? B : __builtin_ctzl((ulong)(U)x)); }
OSIR_BITS(uchar, uchar, 8)
OSIR_BITS(schar, uchar, 8)
OSIR_BITS(ushort, ushort, 16)
OSIR_BITS(short, ushort, 16)
OSIR_BITS(uint, uint, 32)
OSIR_BITS(int, uint, 32)
OSIR_BITS(ulong, ulong, 64)
OSIR_BITS(long, ulong, 64)
#undef OSIR_BITS

OSIR_FN uint atomic_fetch_or_explicit(atomic_uint* p, uint v, memory_order) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
template <class T> OSIR_FN T atomic_load_explicit(const T* p, memory_order) { return __atomic_load_n(p, __ATOMIC_RELAXED); }

#if defined(OSIR_CUDA_EMU)
struct osir_ids { uint gid, lid, tgid; };
inline thread_local osir_ids osir_cur = {0u, 0u, 0u};
inline void (*osir_espera)() = nullptr;
OSIR_FN uint osir_gid() { return osir_cur.gid; }
OSIR_FN uint osir_lid() { return osir_cur.lid; }
OSIR_FN uint osir_tgid() { return osir_cur.tgid; }
OSIR_FN void osir_barrier() { osir_espera(); }
#else
OSIR_FN uint osir_gid() { return blockIdx.x * blockDim.x + threadIdx.x; }
OSIR_FN uint osir_lid() { return threadIdx.x; }
OSIR_FN uint osir_tgid() { return blockIdx.x; }
OSIR_FN void osir_barrier() { __syncthreads(); }
#endif

"#;

const DETRAS: &str = r#"} // namespace osir_k
#if defined(OSIR_CUDA_EMU)
extern "C" void osir_emu_set(unsigned gid, unsigned lid, unsigned tgid) { osir_k::osir_cur = {gid, lid, tgid}; }
extern "C" void osir_emu_set_barrier(void (*f)()) { osir_k::osir_espera = f; }
#endif
"#;

pub(crate) fn emite(m: &Module, plan: &ModulePlan) -> Result<(String, Vec<MetalKernel>), LowerError> {
    // Los registros se declaran como en CUDA: con `double` y `schar`.
    let _c = metal::CudaGuard::new();
    let nucleos: Vec<Nucleo> = baja::modulo(m, plan, &HIP)?.iter().map(|n| pasos::prepara(n, &HIP)).collect();
    let c = C { m, bufs: vec![] };
    let (mut cuerpo, mut kernels) = (String::new(), vec![]);
    let (mut registros, mut usadas) = (BTreeSet::new(), BTreeSet::new());
    for n in nucleos {
        usadas.extend(texto::llamadas(&n.cuerpo));
        let tipos = n.tipos.iter().chain(n.bufs.iter().map(|b| &b.elem));
        registros.extend(tipos.filter_map(|t| if let Tipo::Reg(r) = t { Some(r.to_string()) } else { None }));
        kernels.push(c.kernel(&mut cuerpo, n));
    }
    let cabecera = format!("// Generated by osirc (GPU Backend: HIP)\n// Module: {}\n", m.name);
    Ok(([&cabecera, ANTES, &metal::struct_defs(m, &registros), &c.ayudas(&usadas), &cuerpo, DETRAS].concat(), kernels))
}

pub(crate) fn limites(m: &Module, plan: &ModulePlan) -> Vec<GpuLimit> {
    baja::limites(m, plan, &HIP)
}

struct C<'a> {
    m: &'a Module,
    /// El nombre de cada buffer, y si se lee como atómico.
    bufs: Vec<(String, bool)>,
}

impl C<'_> {
    fn kernel(&self, sale: &mut String, n: Nucleo) -> MetalKernel {
        let k = n.kernel(n.nombre.clone());

        let mut c = C { m: self.m, bufs: vec![] };
        let (mut params, mut pro) = (vec![], String::new());
        // Un puntero, o un escalar que también llega por la memoria.
        let mut pon = |ty: String, nombre: &str, escalar: bool| {
            params.push(if escalar {
                let _ = writeln!(pro, "\tconst {ty} {nombre} = *{nombre}_p;");
                format!("\tconst {ty}* {nombre}_p")
            } else {
                format!("\t{ty}* {nombre}")
            });
        };
        let trampas = n.trampas();
        for (i, b) in n.bufs.iter().enumerate() {
            if i == n.propios && trampas {
                pon("atomic_uint".into(), "trap", false);
            }
            let (nombre, escribe) = match &b.papel {
                MetalBuffer::Partial => ("partial".to_string(), true),
                MetalBuffer::Slice { write: true, .. } => ("out_buf".into(), true),
                _ if i < n.propios => (format!("in_buf{}", if i == 0 { String::new() } else { i.to_string() }), false),
                _ => (format!("sl{}", i - n.propios), false),
            };
            let ty = c.tipo(&b.elem);
            pon(if b.atomico { format!("atomic_{ty}") } else if escribe { ty } else { format!("const {ty}") }, &nombre, false);
            c.bufs.push((nombre, b.atomico));
        }
        if n.propios == n.bufs.len() && trampas {
            pon("atomic_uint".into(), "trap", false);
        }
        let mut t = Texto::nuevo(&c, &n.tipos, 1);
        for (i, (v, papel)) in n.params.iter().enumerate() {
            let nombre = match papel {
                Papel::Cuenta => "n".to_string(),
                Papel::Largo(b) => format!("len{}", b - n.propios),
                _ => format!("cap{i}"),
            };
            pon(c.tipo(&n.tipos[*v as usize]), &nombre, true);
            t.nombra(*v, nombre);
        }
        for (v, x) in [(n.gid, "gid"), (n.lid, "lid"), (n.wid, "tgid")] {
            t.nombra(v, x);
            let _ = writeln!(pro, "\tconst uint {x} = osir_{x}();");
        }
        if let Some((ty, k)) = &n.compartida {
            let _ = writeln!(pro, "\tOSIR_SHARED {} shared[{k}];", c.tipo(ty));
        }
        t.cuerpo(&n.cuerpo);
        let _ = writeln!(
            sale,
            "// `{}`\n// Buffers: {}\nextern \"C\" __global__ void {}(\n{}) {{\n{pro}{}}}\n",
            n.funcion,
            metal::describe(&k.buffers),
            k.name,
            params.join(",\n"),
            t.sale
        );
        k
    }

    fn ayudas(&self, usadas: &BTreeSet<super::ayudas::Ayuda>) -> String {
        let mut s = String::new();
        for a in texto::ayudas(&HIP, usadas) {
            let mut t = Texto::nuevo(self, &a.tipos, 1);
            let mut params = vec![];
            for (i, v) in a.params.iter().enumerate() {
                t.nombra(*v, format!("p{i}"));
                params.push(format!("{} p{i}", self.tipo(&a.tipos[*v as usize])));
            }
            t.cuerpo(&a.cuerpo);
            let r = t.arg(&a.resultado);
            let _ = writeln!(s, "OSIR_FN {} {}({}) {{\n{}\treturn {r};\n}}", self.tipo(&a.vuelve), a.nombre, params.join(", "), t.sale);
        }
        s
    }
}

impl Idioma for C<'_> {
    fn tipo(&self, t: &Tipo) -> String {
        match t {
            Tipo::Bool => "bool".into(),
            Tipo::Int { signo, bits } => metal::int_msl(*signo, *bits).into(),
            Tipo::Real(16) => "half".into(),
            Tipo::Real(32) => "float".into(),
            Tipo::Real(_) => "double".into(),
            Tipo::Reg(n) => metal::msl_ident(n),
            Tipo::Par => unreachable!("HIP tiene enteros de 64 bits"),
        }
    }

    fn cte(&self, c: &Cte) -> String {
        let ty = self.tipo(&c.ty);
        match &c.ty {
            Tipo::Bool => (c.bits != 0).to_string(),
            Tipo::Int { bits: 32, signo: false } => format!("{}u", c.bits),
            Tipo::Int { bits: 64, signo: false } => format!("{}ul", c.bits),
            Tipo::Int { bits: 64, .. } => format!("static_cast<{ty}>({}ul)", c.bits),
            Tipo::Int { bits: 32, .. } if c.valor() >= 0 => c.valor().to_string(),
            Tipo::Int { .. } => format!("static_cast<{ty}>({}u)", c.bits),
            Tipo::Real(n) => {
                let v = match n {
                    16 => osir_core::half::f16_to_f64(c.bits as u16),
                    32 => f64::from(f32::from_bits(c.bits as u32)),
                    _ => f64::from_bits(c.bits),
                };
                // Los que no se escriben con cifras, por sus bits. `-0.0` y los negativos, con paréntesis: `--1.0` es otra cosa.
                match n {
                    16 if !v.is_finite() => format!("as_type<half>(static_cast<ushort>({}u))", c.bits),
                    16 => format!("static_cast<half>({:?}f)", v as f32),
                    32 if !v.is_finite() || f32::from_bits(c.bits as u32).is_subnormal() => format!("as_type<float>({}u)", c.bits),
                    32 if v.is_sign_negative() => format!("({:?}f)", v as f32),
                    32 => format!("{:?}f", v as f32),
                    _ if !v.is_finite() => format!("as_type<double>({}ul)", c.bits),
                    _ => format!("({v:?})"),
                }
            }
            Tipo::Reg(_) => format!("{ty}{{}}"),
            Tipo::Par => unreachable!("HIP tiene enteros de 64 bits"),
        }
    }

    fn op(&self, op: Op, a: &[String], de: &Tipo, t: &Tipo, _: bool) -> String {
        let ty = self.tipo(t);
        // Los enteros de C con signo no pueden desbordar, y los cortos se calculan en `int`: se hace sin signo y se recorta.
        let entero = t.es_int() && de.es_int();
        let ancho = if t.bits() == 64 { "ulong" } else { "uint" };
        let sin = |x: &str| if t.signo() || t.bits() < 32 { format!("static_cast<{ancho}>({x})") } else { x.to_string() };
        let pon = |x: String| if t.signo() || t.bits() < 32 { format!("static_cast<{ty}>({x})") } else { x };
        let corto = |x: String| if entero && t.bits() < 32 { format!("static_cast<{ty}>{x}") } else { x };
        let dos = |s: &str| format!("({} {s} {})", a[0], a[1]);
        let f = |n: &str| format!("{n}({})", a.join(", "));
        match op {
            Op::Suma | Op::Resta | Op::Mul if entero => {
                pon(format!("({} {} {})", sin(&a[0]), match op { Op::Suma => "+", Op::Resta => "-", _ => "*" }, sin(&a[1])))
            }
            Op::Neg if entero => pon(format!("({} - {})", self.cte(&Cte { ty: Tipo::Int { signo: false, bits: if t.bits() == 64 { 64 } else { 32 } }, bits: 0 }), sin(&a[0]))),
            Op::Shl => pon(format!("({} << {})", sin(&a[0]), a[1])),
            Op::Shr => corto(dos(">>")),
            Op::Suma => dos("+"),
            Op::Resta => dos("-"),
            Op::Mul => dos("*"),
            Op::Div => corto(dos("/")),
            Op::Resto if entero => corto(dos("%")),
            Op::Resto => f("fmod"),
            Op::Min => format!("({0} <= {1} ? {0} : {1})", a[0], a[1]),
            Op::Max => format!("({0} >= {1} ? {0} : {1})", a[0], a[1]),
            Op::Y if *de == Tipo::Bool => dos("&&"),
            Op::O if *de == Tipo::Bool => dos("||"),
            Op::Xor if *de == Tipo::Bool => dos("!="),
            Op::Y => corto(dos("&")),
            Op::O => corto(dos("|")),
            Op::Xor => corto(dos("^")),
            Op::Eq => dos("=="),
            Op::Ne => dos("!="),
            Op::Lt => dos("<"),
            Op::Le => dos("<="),
            Op::Gt => dos(">"),
            Op::Ge => dos(">="),
            Op::Neg => format!("(-{})", a[0]),
            Op::No if *de == Tipo::Bool => format!("!{}", a[0]),
            Op::No => corto(format!("(~{})", a[0])),
            Op::Abs if entero => format!("({0} < 0 ? static_cast<{ty}>({1} - static_cast<{ancho}>({0})) : {0})", a[0], if t.bits() == 64 { "0ul" } else { "0u" }),
            Op::Abs => f("abs"),
            Op::Raiz => f("sqrt"),
            Op::Suelo => f("floor"),
            Op::Techo => f("ceil"),
            Op::Trunca => f("trunc"),
            Op::Exp => f("exp"),
            Op::Log => f("log"),
            Op::Pow => f("pow"),
            Op::Fma => f("fma"),
            Op::Unos => f("popcount"),
            Op::CerosAltos => f("clz"),
            Op::CerosBajos => f("ctz"),
            Op::Elige => format!("({} ? {} : {})", a[0], a[1], a[2]),
            Op::Conv => self.conv(&a[0], de, t),
            Op::Bits if de.es_int() && t.es_int() => format!("static_cast<{ty}>({})", a[0]),
            // Los reales, desde y hacia el entero sin signo.
            Op::Bits if t.signo() => format!("static_cast<{ty}>(as_type<{}>({}))", self.tipo(&t.sin_signo()), a[0]),
            Op::Bits if de.signo() => format!("as_type<{ty}>(static_cast<{}>({}))", self.tipo(&de.sin_signo()), a[0]),
            Op::Bits => format!("as_type<{ty}>({})", a[0]),
            Op::Campo(k) => {
                let Tipo::Reg(n) = de else { unreachable!("solo un registro tiene campos") };
                format!("{}.{}", a[0], metal::msl_ident(&self.m.find_type(n).expect("existe").fields[k as usize].0))
            }
            Op::Llama(x) => f(&x.nombre()),
            Op::Une | Op::Baja | Op::Alta | Op::MulAlta | Op::Punto4(..) | Op::DesbordaSuma | Op::DesbordaResta | Op::DesbordaMul => {
                unreachable!("lo quitan los pasos")
            }
        }
    }

    fn fija(&self, n: &str, t: &Tipo, x: &str) -> String {
        format!("const {} {n} = {x};", self.tipo(t))
    }
    fn var(&self, n: &str, t: &Tipo, x: &str) -> String {
        format!("{} {n} = {x};", self.tipo(t))
    }
    fn lee(&self, buf: usize, i: &str) -> String {
        let (b, atomico) = &self.bufs[buf];
        if *atomico { format!("atomic_load_explicit(&{b}[{i}], memory_order_relaxed)") } else { format!("{b}[{i}]") }
    }
    fn palabra(&self, _: usize, _: &str) -> String {
        unreachable!("HIP tiene enteros de 8 bits")
    }
    fn cuatro(&self, _: &str, _: &Tipo, _: usize, _: &str) -> String {
        unreachable!("la ficha de HIP no junta lecturas")
    }
    fn escribe(&self, buf: usize, i: &str, x: &str) -> String {
        format!("{}[{i}] = {x};", self.bufs[buf].0)
    }
    fn trampa(&self, c: &str, codigo: u32) -> String {
        format!("if ({c}) {{ atomic_fetch_or_explicit(trap, {codigo}u, memory_order_relaxed); }}")
    }
    fn para(&self, i: &str, t: &Tipo, desde: &str, hasta: &str) -> String {
        format!("for ({} {i} = {desde}; {i} < {hasta}; ++{i})", self.tipo(t))
    }
    fn grupo(&self, i: &str) -> String {
        format!("shared[{i}]")
    }
    fn barrera(&self) -> String {
        "osir_barrier();".into()
    }
    fn junta(&self, _: &str, _: ReduceOp) -> String {
        unreachable!("la ficha de HIP junta con un árbol")
    }
}

impl C<'_> {
    fn conv(&self, x: &str, de: &Tipo, t: &Tipo) -> String {
        let ty = self.tipo(t);
        match (de, t) {
            (Tipo::Bool, _) => format!("static_cast<{ty}>({x} ? 1 : 0)"),
            // Hasta 2^24 el paso por `float` es exacto, y por encima los dos dan infinito.
            (Tipo::Int { .. }, Tipo::Real(16)) => format!("static_cast<half>(static_cast<float>({x}))"),
            (Tipo::Real(16), Tipo::Int { .. }) => format!("static_cast<{ty}>(static_cast<float>({x}))"),
            _ => format!("static_cast<{ty}>({x})"),
        }
    }
}
