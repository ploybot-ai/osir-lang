//! Lowering genérico de los bucles paralelos del RVSDG a kernels Metal Shading
//! Language, traduciendo **el cuerpo real**.
//!
//! - Cada `par_map`, `par_map_reduce` y `par_for` da un kernel, también dentro de
//!   `gamma`, `contract`, `variant`, `alt` o `theta_seq` (el host lanza los del camino que
//!   toma). Las llamadas a `osir.batch_dot_f32` y `osir.relu_f32` dan el suyo.
//! - El código de host (qué kernels se lanzan, escalares entre ellos, la reducción
//!   final de `partial`) no se genera aquí: [`MetalKernel`] describe cada buffer.
//! - La semántica es la del intérprete: enteros `wrap`/`trap`/`sat` (una trampa
//!   escribe un código `TRAP_*` en el buffer `trap` y el host atrapa), conversiones
//!   de §2.1, `min`/`max` de IEEE 754-2019 y lecturas `a[k]` con comprobación de límites.
//!   Los registros se pasan como structs con el layout de C (AoS).
//! - `region.split`, `region.join` y las operaciones `atomic.*` son código de host: el
//!   host enlaza cada parte de un split como el mismo buffer con su desplazamiento
//!   ([`MetalBuffer::Slice`] lleva el nombre de la parte). Un kernel puede leer un
//!   slice `atomic(relaxed)` de enteros de 32 bits (`atomic_int`/`atomic_uint` con
//!   `atomic_load_explicit`); otros órdenes y tamaños no existen en la GPU y son un
//!   [`LowerError`].
//! - La GPU de Apple trata los `float` subnormales como cero al entrar y al salir de
//!   cada operación (DAZ/FTZ; `half` sí los tiene). Cada operación `f32` que podría
//!   dar otro resultado por eso lo marca con [`GPU_FALLBACK_SUBNORMAL`] en `trap`, y el
//!   host repite la llamada en la CPU: el resultado nunca depende del dispositivo.
//! - El compilador Metal aprovecha que un valor viene de `half` o acaba en `half` para
//!   usar versiones más baratas que no son IEEE, aun en `math_mode(safe)`:
//!   `sqrt(float(h))` se hace en `half` (mal en el 13 % de los `half`) y `h / 3.25`
//!   multiplica por la inversa (mal en el 32 %). Cada conversión entre `half` y `float`
//!   y cada divisor `half` pasan por un `| osir_z`, un cero que el compilador no puede
//!   ver (sale de una variable `volatile`): una operación entera por conversión.
//!
//! Límites explícitos (un [`LowerError`], nunca código incorrecto):
//! - Metal no tiene `f64` ni enteros de 128 bits.
//! - Una reducción en árbol reordena: `+`/`*` necesitan `reassoc`/`approx` en
//!   coma flotante y `wrap` en enteros.
//! - `exp`/`log`/`pow` en `ieee754`: la GPU no da los mismos bits que la libm de la
//!   CPU, y elegir el dispositivo no puede cambiar el resultado.
//!
//! El módulo lleva `#pragma METAL fp math_mode(safe)` y `fp contract(off)`: Metal usa
//! *fast-math* y contrae `a*b+c` en `fma` por defecto. Eso solo cubre los operadores: las
//! funciones piden su variante por el nombre ([`variante`]).

mod spans;

use crate::generic::LowerError;
use osir_core::facts::{child_regions, for_each_expr_in_kind, terminator_exprs};
use osir_core::half::{f16_from_f64, f16_from_int};
use osir_core::*;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write;
use std::rc::Rc;

mod bloques;
mod coop;
mod granos;
mod limites;
mod vecinas;
pub(crate) use bloques::{Bucle, PRELUDIO as PRELUDIO_BLOQUES, block_limits, block_loop};
pub use coop::caso::MmaCase;
pub(crate) use coop::formas::{lee as mma_shape, pide as mma_pide};
pub use limites::GpuLimit;
use limites::{CONSECUENCIA, Limites, SIN_VALOR};
mod tesela;
pub(crate) use tesela::matrices::{DESDE, DESDE_CORTAS, FORMAS};

type MResult<T> = Result<T, LowerError>;

// ---------------------------------------------------------------------------
// Dialecto CUDA
// ---------------------------------------------------------------------------
//
// El mismo traductor emite CUDA C (`crate::cuda`). El cuerpo de los kernels no cambia:
// en CUDA todo va dentro de un `namespace` con funciones del mismo nombre que las de
// MSL (`sqrt`, `numeric_limits`, `as_type`, `atomic_fetch_or_explicit`...), que ocultan
// las globales. Cambian las cabeceras de los kernels (todos los argumentos son punteros,
// también los escalares), la memoria compartida y el tipo de 8 bits con signo (`char`
// no tiene signo fijo en C++: va `schar`). `f16` es un `struct half` del preludio que opera
// en `float` y redondea cada resultado. Y no hace falta
// nada de lo que esquiva el compilador de Metal: el cero opaco `osir_z` y las marcas de
// subnormales (CUDA hace IEEE con subnormales si no se pide `ftz`).

thread_local! {
    static CUDA: Cell<bool> = const { Cell::new(false) };
}

/// ¿Se está emitiendo CUDA en este hilo?
pub(crate) fn cuda() -> bool {
    CUDA.with(Cell::get)
}

/// La GPU para la que se está emitiendo, para los mensajes.
fn gpu() -> &'static str {
    if cuda() { "CUDA" } else { "Metal" }
}

/// ¿Se contraen en `fma` las sumas de productos de dentro de una expresión, y no solo las del
/// acumulador? Sí, salvo con `OSIR_GPU_FMA=0` al compilar.
fn contrae() -> bool {
    std::env::var("OSIR_GPU_FMA").as_deref() != Ok("0")
}

/// Tolerancia desde la que valen `fast::exp`, `fast::log` y `fast::pow`. Su error relativo crece con
/// el exponente del resultado: hasta 3,8e-6 en `exp` y 6,6e-6 en `pow` medidos en el M4.
const FAST_EPS: f64 = 1e-5;

/// Prefijo de una función matemática `f32` de Metal. Sin él, y sin opciones de compilación, sale
/// la rápida: el `#pragma` de la cabecera solo cubre los operadores. `fast::sqrt` falla en 1 o 2
/// ulp y `fast::fmod(a, b)` da casi 0 en vez de casi `b` cuando `a` roza un múltiplo de `b`.
/// CUDA no tiene variantes.
fn variante(precisa: bool) -> &'static str {
    match (cuda(), precisa) {
        (true, _) => "",
        (_, true) => "precise::",
        (_, false) => "fast::",
    }
}

/// Suma a `usos` cada lectura de una variable en `e`.
fn cuenta_usos(e: &Expr, usos: &mut HashMap<String, u32>) {
    match e {
        Expr::Var(v) => *usos.entry(v.clone()).or_default() += 1,
        Expr::Lit(..) => {}
        Expr::Index(b, i) => {
            cuenta_usos(b, usos);
            cuenta_usos(i, usos);
        }
        Expr::Field(b, _) => cuenta_usos(b, usos),
    }
}

/// Emite CUDA mientras vive (vuelve a MSL al soltarse, también si hay pánico).
pub(crate) struct CudaGuard(bool);

impl CudaGuard {
    pub(crate) fn new() -> Self {
        CudaGuard(CUDA.with(|c| c.replace(true)))
    }
}

impl Drop for CudaGuard {
    fn drop(&mut self) {
        CUDA.with(|c| c.set(self.0));
    }
}

/// Une los parámetros de una cabecera CUDA y escribe la declaración local de cada
/// escalar (que llega por puntero): `(lista, prólogo)`.
/// Parámetro de una cabecera CUDA: `(tipo, nombre, ¿escalar por puntero?)`.
type CudaParam = (String, String, bool);

fn cuda_params(params: &[CudaParam]) -> (String, String) {
    let mut list = Vec::new();
    let mut pro = String::new();
    for (ty, name, scalar) in params {
        if *scalar {
            list.push(format!("\tconst {ty}* {name}_p"));
            let _ = writeln!(pro, "\tconst {ty} {name} = *{name}_p;");
        } else {
            list.push(format!("\t{ty}* {name}"));
        }
    }
    (list.join(",\n"), pro)
}

/// Cómo declara un kernel un slice `atomic(...)`: Metal solo tiene atómicos de 32 bits y,
/// en `device`, solo el orden `relaxed`. `None` si el slice no es atómico.
fn metal_atomic_ty(cap: CapMode, elem: &TypeExpr) -> Result<Option<&'static str>, String> {
    match (cap, elem) {
        (CapMode::Atomic(AtomicOrd::Relaxed), TypeExpr::Int { width: IntWidth::W32, signed, .. }) => {
            Ok(Some(if *signed { "atomic_int" } else { "atomic_uint" }))
        }
        (CapMode::Atomic(AtomicOrd::Relaxed), t) => Err(format!(
            "{} atomics are 32-bit integers: a kernel cannot read an `atomic(...)` slice of `{}`",
            gpu(),
            osir_core::printer::fmt_type(t)
        )),
        (CapMode::Atomic(o), _) => Err(format!(
            "{} kernels read `atomic(...)` slices only with `relaxed` order, not `{}`",
            gpu(),
            o.name()
        )),
        _ => Ok(None),
    }
}

/// Bits del buffer `trap` (cada hilo hace `atomic_fetch_or` con el suyo). Si al acabar
/// está [`GPU_FALLBACK_SUBNORMAL`], el host repite la llamada en la CPU (que atrapará o
/// no por sí misma); si no, cualquier otro bit es una trampa del programa.
pub const TRAP_INDEX_OUT_OF_BOUNDS: u32 = 1;
pub const TRAP_INT_OVERFLOW: u32 = 2;
pub const TRAP_DIV_BY_ZERO: u32 = 4;
pub const TRAP_SHIFT_OVERFLOW: u32 = 8;
pub const TRAP_INVALID_CAST: u32 = 16;
/// Un `float` subnormal pudo cambiar un resultado en la GPU: hay que repetir en la CPU.
pub const GPU_FALLBACK_SUBNORMAL: u32 = 1 << 31;

/// Operaciones `f32` que marcan `s` si un subnormal (que la GPU trata como cero) pudo
/// cambiar el resultado. Sin subnormales hacen exactamente la operación IEEE.
pub(crate) fn f32_prelude() -> String {
    // `osir_tiny(x, B)`: 0 < |x| < B (B en bits). Sin saltos: unas pocas operaciones enteras.
    // Con entradas normales (o 0), la GPU da los mismos bits que IEEE salvo cuando el
    // resultado IEEE es subnormal: entonces da 0. Así que basta con mirar las entradas
    // subnormales y un 0 que no sea un 0 de verdad:
    // - Suma y resta: un 0 de verdad solo sale de a = -b (a = b en la resta).
    // - Producto: un 0 de verdad solo sale de un factor 0. (Antes se marcaba cualquier
    //   factor menor que 2^-63: exp(x) para x < -43 = p·2^n, con 2^n diminuto, iba siempre
    //   a la CPU.)
    // - fma: ver abajo.
    let mut s = String::from(
        "// La GPU de Apple trata los `float` subnormales como cero (DAZ/FTZ). Cada operación\n\
         // marca `s` si eso pudo cambiar su resultado; el host repite entonces en la CPU.\n\
         static inline __attribute__((unused)) uint osir_mag(float x) { return as_type<uint>(x) & 0x7fffffffu; }\n\
         static inline __attribute__((unused)) uint osir_leido4(float4 v) { const uint4 b = (as_type<uint4>(v) & 0x7fffffffu) - 1u; return min(min(b.x, b.y), min(b.z, b.w)); }\n\
         static inline __attribute__((unused)) uint osir_tiny(float x, uint b) { return uint(osir_mag(x) - 1u < b - 1u); }\n\
         static inline __attribute__((unused)) uint osir_subn(float x) { return osir_tiny(x, 0x00800000u); }\n\
         static inline __attribute__((unused)) uint osir_subn2(float a, float b) { return osir_subn(a) | osir_subn(b); }\n\
         // Suma y resta: con entradas normales (o 0), solo cambia un resultado subnormal, que la
         // GPU deja en 0; un 0 de verdad sale solo de a = -b (a - b: de a = b).
         static inline __attribute__((unused)) float osir_add(float a, float b, thread uint& s) { const float r = a + b; s = s | osir_subn2(a, b) | (uint(osir_mag(r) == 0u) & uint(a != -b)); return r; }\n\
         static inline __attribute__((unused)) float osir_sub(float a, float b, thread uint& s) { const float r = a - b; s = s | osir_subn2(a, b) | (uint(osir_mag(r) == 0u) & uint(a != b)); return r; }\n\
         // Producto: con factores normales, el resultado IEEE es normal (la GPU da lo mismo) o
         // subnormal o 0 por debajo (la GPU da 0); un 0 de factores no nulos va a la CPU.
         static inline __attribute__((unused)) float osir_mul(float a, float b, thread uint& s) { const float r = a * b; s = s | osir_subn2(a, b) | (uint(osir_mag(r) == 0u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0u)); return r; }\n\
         static inline __attribute__((unused)) float osir_div(float a, float b, thread uint& s) { const float r = a / b; s = s | osir_subn2(a, b) | (uint(osir_mag(r) == 0u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0x7f800000u)); return r; }\n\
         // `fmod` es exacto; un resto subnormal (que la GPU deja en 0) solo sale con\n\
         // `min(|a|, |b|) < 2^-103`. El cero lleva el signo de `a`, como en IEEE.\n\
         static inline __attribute__((unused)) float osir_rem(float a, float b, thread uint& s) { const float r = precise::fmod(a, b); s = s | osir_subn2(a, b); if (r != 0.0f) { return r; } s = s | (uint(osir_mag(a) != 0u) & uint(min(osir_mag(a), osir_mag(b)) < 0x0d800000u)); return copysign(0.0f, a); }\n\
         // `fma`: si |a|, |b| son 0 o >= 2^-63 y `c` no es subnormal, el producto exacto es 0 o
         // >= 2^-126 y lo único que puede cambiar es un resultado subnormal, que la GPU deja
         // en 0. Un 0 con `c != 0` va a la CPU, salvo si |a|, |b| >= 2^-40 y |c| >= 2^-103:
         // entonces a·b y c son múltiplos de 2^-126, la suma exacta también, y un 0 es una
         // cancelación exacta (en un producto Q4B con pesos reales pasa a menudo).
         static inline __attribute__((unused)) float osir_fma(float a, float b, float c, thread uint& s) { const float r = fma(a, b, c); s = s | osir_tiny(a, 0x20000000u) | osir_tiny(b, 0x20000000u) | osir_subn(c) | (uint(osir_mag(r) == 0u) & uint(osir_mag(c) != 0u) & (osir_tiny(a, 0x2b800000u) | osir_tiny(b, 0x2b800000u) | osir_tiny(c, 0x0c000000u))); return r; }\n\
         // `fma` de un `fold` con `a` entero y `c` una suma de productos así que empezó en 0: si `b` es
         // 0 o >= 2^-103, `a`·`b` es múltiplo de 2^-126, `c` también, y ningún resultado es subnormal.
         // `lo` lleva el menor |b| - 1 en bits (un 0 da la vuelta y es el mayor): se mira al acabar.
         static inline __attribute__((unused)) float osir_fma_e(float a, float b, float c, thread uint& lo) { lo = min(lo, osir_mag(b) - 1u); return fma(a, b, c); }\n\
         // Las dos `fma` de una fila que se puede repetir (`dos_vueltas`). Primera vuelta: |a|, |b| 0 o
         // >= 2^-63 y |c| 0 o >= 2^-78. Un resultado subnormal pide a·b casi igual a -c, o sea que sus
         // exponentes sumen -80 o más: entonces a·b y c son múltiplos de 2^-126 y su suma también, y no
         // puede serlo. Lo demás es una duda, no un fallo.
         static inline __attribute__((unused)) float osir_fma_d(float a, float b, float c, thread uint& s) { s = s | osir_tiny(a, 0x20000000u) | osir_tiny(b, 0x20000000u) | osir_tiny(c, 0x18800000u); return fma(a, b, c); }\n\
         // Segunda vuelta, exacta. Los bits de |x| son su logaritmo por tramos rectos, que nunca pasa del
         // de verdad: si los de a y b suman 128 << 23 o más, |a·b| >= 2^-126. Un producto menor no cambia
         // una suma de 2^-78 o más. Y si suman 175 << 23, a·b es múltiplo de 2^-126: un 0 es una
         // cancelación exacta.
         static inline __attribute__((unused)) float osir_fma_x(float a, float b, float c, thread uint& s) { const float r = fma(a, b, c); const uint p = osir_mag(a) + osir_mag(b); s = s | osir_subn2(a, b) | osir_subn(c) | (uint(p < 0x40000000u) & uint(osir_mag(c) < 0x18800000u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0u)) | (uint(osir_mag(r) == 0u) & uint(osir_mag(c) != 0u) & (uint(p < 0x57800000u) | osir_tiny(c, 0x0c000000u))); return r; }\n\
         static inline __attribute__((unused)) float osir_sqrt(float a, thread uint& s) { s = s | osir_subn(a); return precise::sqrt(a); }\n\
         static inline __attribute__((unused)) float osir_floor(float a, thread uint& s) { s = s | osir_subn(a); return floor(a); }\n\
         static inline __attribute__((unused)) float osir_ceil(float a, thread uint& s) { s = s | osir_subn(a); return ceil(a); }\n",
    );
    let _ = writeln!(
        s,
        "static inline __attribute__((unused)) float osir_min(float a, float b, thread uint& s) {{ s = s | osir_subn2(a, b); return {}; }}",
        fmin_expr("a", "b", false)
    );
    let _ = writeln!(
        s,
        "static inline __attribute__((unused)) float osir_max(float a, float b, thread uint& s) {{ s = s | osir_subn2(a, b); return {}; }}",
        fmin_expr("a", "b", true)
    );
    for (op, sym) in [("eq", "=="), ("ne", "!="), ("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")] {
        let _ = writeln!(
            s,
            "static inline __attribute__((unused)) bool osir_{op}(float a, float b, thread uint& s) {{ s = s | osir_subn2(a, b); return a {sym} b; }}"
        );
    }
    s.push('\n');
    s
}

fn is_f32(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Float { width: FloatWidth::F32, .. })
}

fn is_ieee_float(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Float { sem: FloatSem::Ieee754, .. })
}

/// Qué contadores `--count` toca un kernel GPU (`osir_gcnt` lleva, seguidos, los pasos, los valores y los pares).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuCountSpec {
    pub steps: Vec<u32>,
    /// `(id_global, clase)` con clase: 1=NATURAL, 2=SIGNO, 3=REAL, 4=BOOL, 5=LARGO.
    pub values: Vec<(u32, u8)>,
    pub pairs: Vec<u32>,
}

/// Lo que ocupa cada par: `PAR_LADO` al cuadrado en runtime/osir_cuenta.c.
const POR_PAR: usize = 32 * 32;
/// Lo que ocupa cada valor: el menor, el mayor, la mitad alta de los dos y, de cada cubo, las veces y las dos mitades de su suma. Es `GPU_VALOR` en runtime/osir_cuenta.c.
const POR_VALOR: usize = 4 + 3 * 131;

impl GpuCountSpec {
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty() && self.values.is_empty() && self.pairs.is_empty()
    }
    pub fn total_slots(&self) -> usize {
        self.steps.len() + self.values.len() * POR_VALOR + self.pairs.len() * POR_PAR
    }
    fn step_slot(&mut self, id: u32) -> usize {
        if let Some(i) = self.steps.iter().position(|&x| x == id) { return i; }
        self.steps.push(id);
        self.steps.len() - 1
    }
    fn value_slot(&mut self, id: u32, clase: u8) -> usize {
        if let Some(i) = self.values.iter().position(|&(x, _)| x == id) { return i; }
        self.values.push((id, clase));
        self.values.len() - 1
    }
    fn pair_slot(&mut self, id: u32) -> usize {
        if let Some(i) = self.pairs.iter().position(|&x| x == id) { return i; }
        self.pairs.push(id);
        self.pairs.len() - 1
    }
}

/// Papel de un buffer de un kernel Metal: el contrato con el código de host.
#[derive(Debug, Clone, PartialEq)]
pub enum MetalBuffer {
    /// Los elementos de un slice, por su nombre OSIR; `write` si el kernel lo escribe.
    Slice { name: String, write: bool },
    /// `ulong` con la longitud de un slice.
    Len(String),
    /// `uint` con el número de hilos útiles ([`MetalKernel::threads`]).
    Count,
    /// Un parcial por threadgroup, del tipo del acumulador.
    Partial,
    /// `atomic_uint` a 0 antes de lanzar; al acabar, un `TRAP_*` si algún hilo atrapó.
    Trap,
    /// Contadores `--count` acumulados en GPU y volcados al volver al host.
    GpuCounts(GpuCountSpec),
    /// Un valor del entorno (escalar o registro), por su nombre OSIR.
    Capture(String),
    /// Un valor entero del entorno convertido a `uint` (kernel especializado).
    CaptureU32(String),
    /// Temporales de par_compact, uno por fila de entrada.
    CompactValues,
    CompactMask,
    /// Suma exclusiva de CompactMask en u64, calculada por el host.
    CompactOffsets,
    /// Acumulador del último segmento, incluso para la entrada vacía.
    SpanResult(usize),
    /// Parte del contenedor float_exp3 en el orden de codec_parts.
    CodecPart { name: String, index: usize },
    EscapeLast(String),
}

/// Qué hace un kernel.
#[derive(Debug, Clone, PartialEq)]
pub enum MetalKernelKind {
    CompactMark,
    CompactScatter,
    Spans,
    Map,
    /// `partial[g]` reduce el grupo `g` (de `threadgroup` hilos); el resultado es
    /// `init ⊕ partial[0] ⊕ ... ⊕ partial[grupos - 1]`.
    Reduce {
        op: ReduceOp,
        acc_ty: TypeExpr,
        init: Expr,
        threadgroup: u32,
    },
    For,
    /// Un bloque de cada salida por elemento, con [`MetalKernel::lanes`] hilos.
    Blocks,
    BatchDot,
    Relu,
}

/// Cuántos hilos lanza el host.
#[derive(Debug, Clone, PartialEq)]
pub enum MetalThreads {
    /// La longitud de un slice.
    LenOf(String),
    /// max(1, ceil(len(input) / width)). Sin segment hay un único hilo.
    Segments { input: String, width: Option<Expr> },
    /// El valor de una expresión del entorno.
    Value(Expr),
}

/// Un kernel generado y el significado de cada uno de sus buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct MetalKernel {
    pub function: String,
    pub name: String,
    /// Nodo del RVSDG que lo origina.
    pub node: NodeId,
    pub kind: MetalKernelKind,
    pub threads: MetalThreads,
    /// El buffer `i` del kernel es `buffers[i]`.
    pub buffers: Vec<MetalBuffer>,
    /// Hilos por elemento: 1, 32 por grupo SIMD o 256 por fila larga en Metal.
    pub lanes: u32,
    /// Elementos de la salida por cada warp lanzado si el kernel va por teselas (256 con los
    /// Tensor Cores; ver también `metal/tesela.rs`). 0: `lanes` hilos por elemento.
    pub tile: u32,
}

/// Lo que acumula la emisión de un módulo.
#[derive(Default)]
pub(crate) struct MetalOut {
    pub ranged: bool,
    /// Un hilo por elemento aunque el bucle tenga un `fold` ([`FEW_TURNS`]).
    pub one_lane: bool,
    /// Solo por teselas ([`tesela`]). Si el cuerpo no tiene esa forma, es un error.
    pub tesela: Option<Filas>,
    /// El `n` de `t = e / n` en el último bucle por teselas.
    pub fila: RefCell<Option<Expr>>,
    /// Registros usados por algún kernel (se emiten como `struct` antes de los kernels).
    pub records: RefCell<BTreeSet<String>>,
    /// Algún kernel usa las operaciones `f32` de [`f32_prelude`].
    pub f32_ops: bool,
    /// Algún kernel es de un `par_blocks` y usa [`PRELUDIO_BLOQUES`].
    pub bloques: bool,
    pub body: String,
    pub kernels: Vec<MetalKernel>,
    /// Las formas de los productos con núcleos tensor, para `osirc plan`.
    pub formas: RefCell<Vec<String>>,
    /// Los que tienen `mma(auto)`, para `osirc tune-gpu`.
    pub casos: RefCell<Vec<coop::caso::MmaCase>>,
    /// Con esto no se para en lo que la GPU no admite: se apunta aquí ([`limites`]).
    pub limites: Option<RefCell<Limites>>,
}

impl MetalOut {
    pub(crate) fn uses_fe3(&self) -> bool {
        self.kernels.iter().flat_map(|k| &k.buffers).any(|b| matches!(b, MetalBuffer::CodecPart { .. }))
    }
}

pub(crate) fn emit_generic_metal_kernels(
    m: &Module,
    func: &FnDecl,
    tg: u32,
    out: &mut MetalOut,
) -> MResult<()> {
    if !tg.is_power_of_two() || tg > 1024 {
        return Err(LowerError {
            function: func.name.clone(),
            message: format!("threadgroup size {tg} must be a power of two <= 1024"),
            at: Some(func.span),
        });
    }
    if cuda() && func.where_clauses.iter().any(|w| matches!(w, WhereClause::Compress { .. })) {
        return Err(LowerError { function: func.name.clone(), message: "compressed slices require Metal or CPU".into(), at: Some(func.span) });
    }
    let mut types: HashMap<String, TypeExpr> = func.params.iter().cloned().collect();
    let mut fl = FnLowerer { m, func, tg, out, k_idx: 0, at: None };
    let first = fl.out.kernels.len();
    fl.region(func.body, &mut types).map_err(|e| fl.placed(e))?;
    let out = &*fl.out;
    for k in out.kernels[first..].iter().filter(|k| !cuda() && k.buffers.len() > 31) {
        let message = "a Metal kernel cannot bind more than 31 buffers".into();
        out.pasa(&func.name, Err(LowerError { function: func.name.clone(), message, at: Some(m.node(k.node).span) }))?;
    }
    Ok(())
}

/// `struct` de cada registro usado, los anidados antes (mismo layout que C).
pub(crate) fn struct_defs(m: &Module, names: &BTreeSet<String>) -> String {
    fn visit(m: &Module, n: &str, done: &mut BTreeSet<String>, out: &mut String) {
        if done.contains(n) {
            return;
        }
        let Some(d) = m.find_type(n) else { return };
        for (_, ft) in &d.fields {
            if let TypeExpr::Named(x) = ft {
                visit(m, x, done, out);
            }
        }
        let _ = writeln!(out, "struct {} {{", msl_ident(n));
        for (f, ft) in &d.fields {
            let t = msl_ty(m, ft, &RefCell::default()).unwrap_or_else(|e| e);
            let _ = writeln!(out, "\t{t} {};", msl_ident(f));
        }
        let _ = writeln!(out, "}};\n");
        done.insert(n.to_string());
    }
    let mut done = BTreeSet::new();
    let mut out = String::new();
    for n in names {
        visit(m, n, &mut done, &mut out);
    }
    out
}

// ---------------------------------------------------------------------------
// Tipos
// ---------------------------------------------------------------------------

/// Identificador MSL para un nombre OSIR (los reservados llevan `_` detrás).
fn msl_ident(n: &str) -> String {
    const RESERVED: &[&str] = &[
        "kernel", "vertex", "fragment", "device", "constant", "threadgroup", "thread", "half",
        "float", "double", "int", "uint", "short", "ushort", "char", "uchar", "long", "ulong",
        "bool", "void", "struct", "class", "union", "enum", "template", "this", "new", "delete",
        "operator", "return", "if", "else", "for", "while", "do", "switch", "case", "default",
        "break", "continue", "const", "static", "auto", "sizeof", "true", "false", "namespace",
        "using", "typedef", "array", "vec", "matrix", "texture", "sampler", "atomic",
    ];
    if RESERVED.contains(&n) {
        format!("{n}_")
    } else {
        n.to_string()
    }
}

fn msl_ty(m: &Module, ty: &TypeExpr, recs: &RefCell<BTreeSet<String>>) -> Result<String, String> {
    Ok(match ty {
        TypeExpr::Bool => "bool".into(),
        TypeExpr::Float { width: FloatWidth::F32, .. } => "float".into(),
        TypeExpr::Float { width: FloatWidth::F16, .. } => "half".into(),
        TypeExpr::Float { width: FloatWidth::F64, .. } if cuda() => "double".into(),
        TypeExpr::Float { width: FloatWidth::F64, .. } => {
            return Err(
                "Metal has no 64-bit floating point; lowering `f64` to `float` would violate its numeric contract (use `f32`)"
                    .to_string(),
            );
        }
        TypeExpr::Int { signed, width, .. } => match int_bits(*width) {
            128 => return Err(format!("128-bit integers are not supported on {}", gpu())),
            b => int_msl(*signed, b).into(),
        },
        TypeExpr::Named(n) => {
            let d = m.find_type(n).ok_or_else(|| format!("unknown record type `{n}`"))?;
            for (_, ft) in &d.fields {
                msl_ty(m, ft, recs).map_err(|e| format!("field of record `{n}`: {e}"))?;
            }
            recs.borrow_mut().insert(n.clone());
            msl_ident(n)
        }
        other => return Err(format!("type `{other:?}` cannot be used inside a {} kernel", gpu())),
    })
}

fn int_bits(w: IntWidth) -> u32 {
    match w {
        IntWidth::W8 => 8,
        IntWidth::W16 => 16,
        IntWidth::W32 => 32,
        IntWidth::W64 => 64,
        IntWidth::W128 => 128,
    }
}

fn int_msl(signed: bool, bits: u32) -> &'static str {
    match (signed, bits) {
        (true, 8) if cuda() => "schar",
        (true, 8) => "char",
        (false, 8) => "uchar",
        (true, 16) => "short",
        (false, 16) => "ushort",
        (true, 32) => "int",
        (false, 32) => "uint",
        (true, _) => "long",
        (false, _) => "ulong",
    }
}

/// Hasta cuántas vueltas de un `fold` no compensa repartirlas entre los 32 hilos de un grupo SIMD:
/// con un hilo por elemento tarda de 0,05 a 0,65 veces en el M4 con 4.096 elementos o más, y con 256
/// casi lo mismo. No se mira cuántos elementos son, para que uno dé los mismos bits solo que con otros.
pub(crate) const FEW_TURNS: u64 = 32;

/// Un cociente o un resto de 64 bits en Metal. La GPU de Apple no tiene esa división: la hace por
/// software, y tarda cinco veces más que leer y escribir el número, también con un divisor constante.
/// Los índices casi siempre caben en 32 bits, donde sí la tiene y sale lo mismo: se mira al ejecutar.
/// `a` y `b` se escriben varias veces: sin efectos. Con `long`, solo caben los que no son negativos.
fn soft_div(quotient: bool, t: &str, a: &str, b: &str) -> String {
    let s = if quotient { "/" } else { "%" };
    let constant = b.strip_prefix("static_cast<").and_then(|r| r.split_once(">("))
        .and_then(|(_, r)| r.trim_end_matches(')').trim_end_matches(['u', 'l']).parse::<u64>().ok());
    let high = match constant {
        // Una potencia de dos ya la resuelve el compilador de Metal, y uno que no cabe no gana nada.
        Some(c) if c.is_power_of_two() || c >> 32 != 0 => return format!("static_cast<{t}>({a} {s} {b})"),
        Some(_) => format!("static_cast<ulong>({a})"),
        None => format!("(static_cast<ulong>({a}) | static_cast<ulong>({b}))"),
    };
    let slow = if quotient { "osir_div64" } else { "osir_rem64" };
    format!("(({high} >> 32u) == 0ul ? static_cast<{t}>(static_cast<uint>({a}) {s} static_cast<uint>({b})) : {slow}<{t}>({a}, {b}))")
}

pub(crate) fn divides_in_software(body: &str) -> bool {
    body.contains("osir_div64<") || body.contains("osir_rem64<")
}

/// La división por software de [`soft_div`], si `body` la usa. En su propia función: escrita en la
/// rama, el compilador de Metal calcula las dos y se paga siempre.
pub(crate) fn soft_div_prelude(body: &str) -> &'static str {
    if !divides_in_software(body) { return ""; }
    "template <class T> static __attribute__((noinline, unused)) T osir_div64(T a, T b) { return a / b; }\n\
     template <class T> static __attribute__((noinline, unused)) T osir_rem64(T a, T b) { return a % b; }\n"
}

/// Contar dentro de un kernel, igual que osir_cuenta.c en la CPU: cada valor en su cubo, por potencias de dos. Vale para Metal y para CUDA.
pub(crate) const CUENTA: &str = r#"
OSIR_CNT void osir_cnt_cubo(OSIR_CNT_P p, uint c, uint lo, uint hi) {
    atomic_fetch_add_explicit(p + 4u + c, 1u, memory_order_relaxed);
    if (lo != 0u) hi += atomic_fetch_add_explicit(p + 135u + c, lo, memory_order_relaxed) > 0xffffffffu - lo ? 1u : 0u;
    if (hi != 0u) atomic_fetch_add_explicit(p + 266u + c, hi, memory_order_relaxed);
}
// Los atómicos son de 32 bits. De los que se quedan en el tope se guarda además la mitad alta.
OSIR_CNT void osir_cnt_entre(OSIR_CNT_P p, uint orden) {
    atomic_fetch_min_explicit(p, orden, memory_order_relaxed);
    atomic_fetch_max_explicit(p + 1u, orden, memory_order_relaxed);
}
OSIR_CNT uint osir_cnt_bits(ulong v) { return v == 0ul ? 0u : 64u - (uint)clz(v); }
OSIR_CNT void osir_cnt_u(OSIR_CNT_P p, ulong v) {
    osir_cnt_cubo(p, osir_cnt_bits(v), (uint)v, (uint)(v >> 32u));
    osir_cnt_entre(p, v >= 0xfffffffful ? 0xffffffffu : (uint)v);
    if (v >= 0xfffffffful) osir_cnt_entre(p + 2u, (uint)(v >> 32u));
}
OSIR_CNT void osir_cnt_s(OSIR_CNT_P p, long v) {
    const ulong u = (ulong)v;
    osir_cnt_cubo(p, v < 0l ? 64u + osir_cnt_bits(0ul - u) : osir_cnt_bits(u), (uint)u, (uint)(u >> 32u));
    const uint orden = (v < -2147483647l ? 0x80000000u : v > 2147483647l ? 0x7fffffffu : (uint)(int)v) ^ 0x80000000u;
    osir_cnt_entre(p, orden);
    if (orden == 0u || orden == 0xffffffffu) osir_cnt_entre(p + 2u, (uint)(u >> 32u) ^ 0x80000000u);
}
OSIR_CNT void osir_cnt_f(OSIR_CNT_P p, float v) {
    if (isnan(v) || isinf(v)) { osir_cnt_cubo(p, isnan(v) ? 129u : 130u, 0u, 0u); return; }
    const uint b = as_type<uint>(v), mag = b & 0x7fffffffu;
    const int x = (int)(mag >> 23u) - 127;
    const uint c = mag == 0u ? 0u : (uint)((x < -64 ? -64 : x > 63 ? 63 : x) + 65);
    osir_cnt_cubo(p, c, 0u, 0u);
    osir_cnt_fadd(p + 135u + c, v);
    osir_cnt_entre(p, (b >> 31u) != 0u ? ~b : b | 0x80000000u);
}
OSIR_CNT void osir_cnt_b(OSIR_CNT_P p, bool v) { osir_cnt_cubo(p, v ? 1u : 0u, 0u, 0u); }
OSIR_CNT uint osir_cnt_lado(ulong v, bool signo) {
    const bool neg = signo && (v >> 63u) != 0ul;
    const uint b = osir_cnt_bits(neg ? 0ul - v : v);
    return (neg ? 16u : 0u) + (b > 15u ? 15u : b);
}
OSIR_CNT void osir_cnt_par(OSIR_CNT_P p, ulong a, bool sa, ulong b, bool sb) {
    atomic_fetch_add_explicit(p + osir_cnt_lado(a, sa) * 32u + osir_cnt_lado(b, sb), 1u, memory_order_relaxed);
}
"#;

/// Lo de Metal para [`CUENTA`]. Solo va en los kernels que cuentan.
pub(crate) fn gcnt_prelude(body: &str) -> String {
    if !body.contains("osir_gcnt") { return String::new(); }
    format!(
        "#define OSIR_CNT static inline __attribute__((unused))\n#define OSIR_CNT_P device atomic_uint*\n\
         OSIR_CNT void osir_cnt_fadd(OSIR_CNT_P p, float x) {{\n\
         \tuint old = atomic_load_explicit(p, memory_order_relaxed);\n\
         \twhile (!atomic_compare_exchange_weak_explicit(p, &old, as_type<uint>(as_type<float>(old) + x), memory_order_relaxed, memory_order_relaxed)) {{}}\n\
         }}\n{CUENTA}"
    )
}

pub(crate) fn region_has_count(m: &Module, r: RegionId) -> bool {
    for &nid in &m.region(r).nodes {
        let k = &m.node(nid).kind;
        if matches!(k, NodeKind::ForeignCall { callee, .. } if callee == osir_core::counts::COUNT) {
            return true;
        }
        if child_regions(k).into_iter().any(|c| region_has_count(m, c)) {
            return true;
        }
    }
    false
}

/// Comprueba si un bucle elemento a elemento (`par_for`/`par_map` sin bucles internos) tiene
/// operaciones `f32` que se benefician de comprobar subnormales solo en las entradas (`osir_lo` + `osir_n*`),
/// sin constantes `f32` subnormales ni bucles que gestiona [`granos::sin_sobras`].
fn region_usa_mira_entradas(m: &Module, r: RegionId) -> bool {
    fn expr_tiene_subn(e: &Expr) -> bool {
        match e {
            Expr::Lit(Literal::Float(f), _) => {
                let v = *f as f32;
                v != 0.0 && v.abs() < f32::MIN_POSITIVE
            }
            Expr::Index(b, i) => expr_tiene_subn(b) || expr_tiene_subn(i),
            Expr::Field(b, _) => expr_tiene_subn(b),
            _ => false,
        }
    }
    fn recorre(m: &Module, r: RegionId, vistas: &mut HashSet<String>, hay_op: &mut bool) -> bool {
        let reg = m.region(r);
        for &nid in &reg.nodes {
            let k = &m.node(nid).kind;
            match k {
                NodeKind::Fold { .. }
                | NodeKind::ThetaWhile { .. }
                | NodeKind::ParFor { .. }
                | NodeKind::ParMap { .. }
                | NodeKind::ParMapReduce { .. }
                | NodeKind::ParCompact { .. }
                | NodeKind::ParBlocks { .. }
                | NodeKind::ForeignCall { .. }
                | NodeKind::AtomicRmw { .. }
                | NodeKind::AtomicCas { .. } => return false,
                NodeKind::PrimOp { name, .. } => {
                    if let Some(op) = name.strip_prefix("f32.")
                        && matches!(
                            op,
                            "add" | "sub" | "mul" | "div" | "fma" | "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "min" | "max" | "sqrt" | "floor" | "ceil"
                        )
                    {
                        *hay_op = true;
                    }
                }
                NodeKind::Call { callee, .. } => {
                    if vistas.insert(callee.clone())
                        && let Some(f) = m.find_function(callee)
                        && !recorre(m, f.body, vistas, hay_op)
                    {
                        return false;
                    }
                }
                _ => {}
            }
            let mut subn = false;
            for_each_expr_in_kind(k, &mut |e| subn |= expr_tiene_subn(e));
            if subn {
                return false;
            }
            if !child_regions(k).into_iter().all(|c| recorre(m, c, vistas, hay_op)) {
                return false;
            }
        }
        !terminator_exprs(&reg.term).into_iter().any(expr_tiene_subn)
    }
    let mut vistas = HashSet::new();
    let mut hay_op = false;
    recorre(m, r, &mut vistas, &mut hay_op) && hay_op
}

#[test]
fn soft_div_keeps_the_exact_path() {
    // Lo que Metal ya hace bien, o no gana nada con mirarlo, se queda como estaba.
    for c in ["64", "4294967297"] {
        let b = format!("static_cast<ulong>({c}ul)");
        assert_eq!(soft_div(true, "ulong", "x", &b), format!("static_cast<ulong>(x / {b})"));
    }
    assert_eq!(soft_div(false, "ulong", "x", "static_cast<ulong>(7168ul)"),
        "((static_cast<ulong>(x) >> 32u) == 0ul ? static_cast<ulong>(static_cast<uint>(x) % static_cast<uint>(static_cast<ulong>(7168ul))) : osir_rem64<ulong>(x, static_cast<ulong>(7168ul)))");
    let q = soft_div(true, "long", "x", "n");
    assert!(q.starts_with("(((static_cast<ulong>(x) | static_cast<ulong>(n)) >> 32u) == 0ul ?") && q.ends_with(": osir_div64<long>(x, n))"), "{q}");
    assert!(soft_div_prelude(&q).contains("noinline") && soft_div_prelude("a / b").is_empty());
}

/// Tipo sin signo donde se hace la aritmética modular (`char`/`short` promocionan a `int`).
fn wide_u(bits: u32) -> &'static str {
    if bits <= 32 { "uint" } else { "ulong" }
}

fn int_parts(t: &TypeExpr) -> Option<(bool, u32, IntSem)> {
    match t {
        TypeExpr::Int { signed, width, sem } => Some((*signed, int_bits(*width), *sem)),
        _ => None,
    }
}

/// Tipo de una primitiva sin anotación de semántica (como `prefix_type` del intérprete).
fn prefix_type(prefix: &str) -> Option<TypeExpr> {
    let int = |signed, width| TypeExpr::Int { signed, width, sem: IntSem::Wrap };
    let float = |width| TypeExpr::Float { width, sem: FloatSem::Ieee754 };
    Some(match prefix {
        "f16" => float(FloatWidth::F16),
        "f32" => float(FloatWidth::F32),
        "f64" => float(FloatWidth::F64),
        "i8" => int(true, IntWidth::W8),
        "i16" => int(true, IntWidth::W16),
        "i32" => int(true, IntWidth::W32),
        "i64" => int(true, IntWidth::W64),
        "i128" => int(true, IntWidth::W128),
        "u8" => int(false, IntWidth::W8),
        "u16" => int(false, IntWidth::W16),
        "u32" => int(false, IntWidth::W32),
        "u64" => int(false, IntWidth::W64),
        "u128" => int(false, IntWidth::W128),
        "bool" => TypeExpr::Bool,
        _ => return None,
    })
}

const PREDICATES: &[&str] = &["eq", "ne", "lt", "le", "gt", "ge", "is_nan", "is_finite", "is_inf"];

/// Tipo del resultado de una primitiva dados los tipos de sus operandos.
/// Tipo del resultado de `fN.from_bits` (`fN`) y de `fN.to_bits` (`uN`).
fn bits_cast_type(width: FloatWidth, op: &str, sem: Option<&OpSem>) -> TypeExpr {
    let iw = match width {
        FloatWidth::F16 => IntWidth::W16,
        FloatWidth::F32 => IntWidth::W32,
        FloatWidth::F64 => IntWidth::W64,
    };
    if op == "from_bits" {
        let fsem = match sem {
            Some(OpSem::Float(f)) => *f,
            _ => FloatSem::Ieee754,
        };
        TypeExpr::Float { width, sem: fsem }
    } else {
        let isem = match sem {
            Some(OpSem::Int(s)) => *s,
            _ => IntSem::Wrap,
        };
        TypeExpr::Int { signed: false, width: iw, sem: isem }
    }
}

fn prim_result_type(name: &str, sem: Option<&OpSem>, args: &[Option<TypeExpr>]) -> Option<TypeExpr> {
    if name == "select" {
        return args.get(1).cloned().flatten().or_else(|| args.get(2).cloned().flatten());
    }
    let (prefix, op) = name.split_once('.')?;
    let base = prefix_type(prefix)?;
    if let (TypeExpr::Float { width, .. }, "from_bits" | "to_bits") = (&base, op) {
        return Some(bits_cast_type(*width, op, sem));
    }
    if PREDICATES.contains(&op) {
        return Some(TypeExpr::Bool);
    }
    Some(match base {
        TypeExpr::Float { width, .. } => {
            let fsem = match sem {
                Some(OpSem::Float(f)) => *f,
                _ => args
                    .iter()
                    .flatten()
                    .find_map(|t| match t {
                        TypeExpr::Float { sem, .. } => Some(*sem),
                        _ => None,
                    })
                    .unwrap_or(FloatSem::Ieee754),
            };
            TypeExpr::Float { width, sem: fsem }
        }
        TypeExpr::Int { signed, width, .. } => {
            let isem = match sem {
                Some(OpSem::Int(s)) => *s,
                _ => args.iter().flatten().find_map(|t| int_parts(t).map(|p| p.2)).unwrap_or(IntSem::Wrap),
            };
            TypeExpr::Int { signed, width, sem: isem }
        }
        t => t,
    })
}

// ---------------------------------------------------------------------------
// Nivel de host: recorre la función y emite un kernel por bucle paralelo
// ---------------------------------------------------------------------------

struct FnLowerer<'a> {
    m: &'a Module,
    func: &'a FnDecl,
    tg: u32,
    out: &'a mut MetalOut,
    k_idx: usize,
    /// La operación que se está bajando, para los errores.
    at: Option<Span>,
}

#[derive(Clone)]
pub(super) enum LoopKind {
    Map,
    Compact,
    Reduce { op: ReduceOp, acc_ty: TypeExpr, init: Expr },
    For,
}

/// Versiones del mismo producto con distinto número de filas de entrada por grupo SIMD.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Filas {
    /// Una sola entrada, con tan pocas salidas que conviene repartirlas de una en una.
    Estrecha,
    Una,
    Dos,
    Varias,
    /// Ocho hilos por salida ([`tesela::matrices`]): cada uno, con `pesos` filas de pesos y `entrada` de entrada.
    Cadenas { pesos: u32, entrada: u32 },
    /// Matrices de 8 × 8 ([`tesela::matrices`]): `pesos × entrada` por grupo SIMD, y `ancho × alto` de ellos.
    Matrices { pesos: u32, entrada: u32, ancho: u32, alto: u32 },
}

/// Cómo se reparten los elementos de un bucle entre los hilos de la GPU de Apple.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Hilos {
    /// 32 hilos por elemento, si tiene un `fold` que se pueda repartir.
    Carriles,
    /// Un hilo por elemento.
    Solo,
    /// 32 hilos por varios elementos que comparten lecturas ([`tesela`]).
    Tesela(Filas),
}

/// Un kernel de [`ranged_loop`].
pub(super) struct Suelto {
    pub src: String,
    pub buffers: Vec<MetalBuffer>,
    pub lanes: u32,
    /// Por teselas: cuántos elementos tiene una fila de la salida.
    pub fila: Option<Expr>,
}

/// Kernel aislado para una partición. Los buffers implícitos se desplazan
/// en el host, las lecturas explícitas siguen usando el índice global.
#[allow(clippy::too_many_arguments)]
pub(super) fn ranged_loop(
    m: &Module, func: &FnDecl, kind: LoopKind, input: Option<(&Expr, &String)>,
    out: &Expr, idx: &str, body: RegionId, types: &HashMap<String, TypeExpr>, reparto: Hilos,
) -> MResult<Suelto> {
    let tesela = if let Hilos::Tesela(filas) = reparto { Some(filas) } else { None };
    let mut mo = MetalOut { ranged: true, one_lane: reparto == Hilos::Solo, tesela, ..Default::default() };
    let mut fl = FnLowerer { m, func, tg: 256, out: &mut mo, k_idx: 0, at: None };
    fl.par_loop(NodeId(0), kind, input, out, idx, body, types)?;
    Ok(suelto(m, mo))
}

/// Todo por lo que [`ranged_loop`] no da un kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn ranged_limits(
    m: &Module, func: &FnDecl, kind: LoopKind, input: Option<(&Expr, &String)>,
    out: &Expr, idx: &str, body: RegionId, types: &HashMap<String, TypeExpr>,
) -> Vec<GpuLimit> {
    limites::de_un_bucle(m, func, |fl| fl.par_loop(NodeId(0), kind, input, out, idx, body, types))
}

/// El único kernel de `mo`, con todo lo que necesita para compilarse solo.
fn suelto(m: &Module, mut mo: MetalOut) -> Suelto {
    if cuda() {
        let src = crate::cuda::assemble("", &struct_defs(m, &mo.records.borrow()), &mo.body);
        let k = mo.kernels.remove(0);
        return Suelto { src, buffers: k.buffers, lanes: k.lanes, fila: None };
    }
    let mut src = String::from("#include <metal_stdlib>\n#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\nusing namespace metal;\n");
    src.push_str(&struct_defs(m, &mo.records.borrow()));
    if mo.uses_fe3() { src.push_str(FE3); }
    if mo.f32_ops { src.push_str(&f32_prelude()); }
    if mo.f32_ops && mo.bloques { src.push_str(PRELUDIO_BLOQUES); }
    src.push_str(soft_div_prelude(&mo.body));
    src.push_str(&gcnt_prelude(&mo.body));
    src.push_str(&mo.body);
    let k = mo.kernels.remove(0);
    Suelto { src, buffers: k.buffers, lanes: k.lanes, fila: mo.fila.take() }
}

/// El host valida las longitudes del contenedor antes de lanzar. Un escape
/// fuera de rango se limita al último, igual que en fe3_load de LLVM.
pub(crate) const FE3: &str = r#"
inline ushort osir_fe3(ulong i, device const uchar* tab, device const uchar* sm,
        device const ulong* p0, device const ulong* p1, device const ulong* p2,
        device const ushort* gb, device const uint* sb, device const uchar* esc, ulong last) {
    ulong g = i >> 6, j = i & 63ul;
    ulong a = p0[g], b = p1[g], c = p2[g];
    uint code = uint(((a >> j) & 1ul) | (((b >> j) & 1ul) << 1) | (((c >> j) & 1ul) << 2));
    uint e = tab[code];
    if (code == 7u) {
        ulong prior = a & b & c & ((1ul << j) - 1ul);
        ulong rank = ulong(sb[g >> 6]) + gb[g] + popcount(uint(prior)) + popcount(uint(prior >> 32));
        e = esc[min(last, rank)];
    }
    uint s = sm[i];
    return ushort(((s & 128u) << 8) | (e << 7) | (s & 127u));
}
"#;

/// El intercambio entre los hilos de un grupo SIMD, con el nombre que tiene en CUDA.
const SHFL: &str = "#ifndef OSIR_SHFL_XOR\n#define OSIR_SHFL_XOR\n\
     template <class T> static inline T osir_shfl_xor(T v, uint o) { return simd_shuffle_xor(v, ushort(o)); }\n\
     #endif\n";

/// Lecturas alineadas de 16 bytes en Metal (equivalentes a `osir_lee4`/`osir_lee8` de CUDA).
pub(super) const LEE_METAL: &str = "#ifndef OSIR_LEE_METAL\n#define OSIR_LEE_METAL\n\
     static inline float4 osir_lee4(const device float* p) { return *(const device float4*)p; }\n\
     static inline uint4 osir_lee4(const device uint* p) { return *(const device uint4*)p; }\n\
     static inline int4 osir_lee4(const device int* p) { return *(const device int4*)p; }\n\
     static inline uint4 osir_lee8(const device half* p) { return *(const device uint4*)p; }\n\
     static inline half osir_hbits(ushort b) { return as_type<half>(b); }\n\
     #endif\n";

impl<'a> FnLowerer<'a> {
    fn err(&self, msg: impl Into<String>) -> LowerError {
        LowerError { function: self.func.name.clone(), message: msg.into(), at: self.at }
    }

    fn expr_ty(&self, e: &Expr, types: &HashMap<String, TypeExpr>) -> Option<TypeExpr> {
        match e {
            Expr::Var(n) => types.get(n).cloned(),
            Expr::Lit(_, t) => t.clone(),
            Expr::Index(b, _) => match self.expr_ty(b, types)? {
                TypeExpr::Slice { elem, .. } => Some(*elem),
                _ => None,
            },
            Expr::Field(b, f) => match self.expr_ty(b, types)? {
                TypeExpr::Named(n) => {
                    self.m.find_type(&n)?.fields.iter().find(|(x, _)| x == f).map(|(_, t)| t.clone())
                }
                _ => None,
            },
        }
    }

    /// Un error de un kernel que no sabe de qué operación suya es, en la que lo lanza.
    fn placed(&self, e: LowerError) -> LowerError {
        match self.at {
            Some(span) => e.at(span),
            None => e,
        }
    }

    /// Lo que ha salido de un bucle entero ([`limites::pasa`]).
    fn pasa(&self, r: MResult<()>) -> MResult<()> {
        self.out.pasa(&self.func.name, r.map_err(|e| self.placed(e)))
    }

    /// Recorre una región del host; devuelve los tipos de su terminador.
    fn region(&mut self, rid: RegionId, types: &mut HashMap<String, TypeExpr>) -> MResult<Vec<Option<TypeExpr>>> {
        let m = self.m;
        for &nid in &m.region(rid).nodes {
            let node = m.node(nid);
            self.at = Some(node.span);
            let tys: Vec<Option<TypeExpr>> = match &node.kind {
                NodeKind::ParMap { in_slice, out_slice, idx_var, elem_var, body, .. } => {
                    let r = self.par_loop(nid, LoopKind::Map, Some((in_slice, elem_var)), out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::ParCompact { in_slice, out_slice, idx_var, elem_var, body, .. } => {
                    let r = self.par_loop(nid, LoopKind::Compact, Some((in_slice, elem_var)), out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![Some(TypeExpr::u64_wrap())]
                }
                NodeKind::ParMapReduce { op, acc_ty, init, in_slice, out_slice, idx_var, elem_var, body, .. } => {
                    let lk = LoopKind::Reduce { op: *op, acc_ty: acc_ty.clone(), init: init.clone() };
                    let r = self.par_loop(nid, lk, Some((in_slice, elem_var)), out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![Some(acc_ty.clone())]
                }
                NodeKind::ParFor { out_slice, idx_var, body, .. } => {
                    let r = self.par_loop(nid, LoopKind::For, None, out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::ParBlocks { count, outs, idx_var, body } => {
                    let r = self.par_blocks(nid, &Bucle { count, outs, idx_var, body: *body }, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::Call { callee, args, .. } if callee == BATCH_DOT_F32 => {
                    let r = self.batch_dot(nid, args, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::Call { callee, args, .. } if callee == RELU_F32 => {
                    let r = self.relu(nid, args, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::Gamma { then_region, else_region, .. } => {
                    let a = self.region(*then_region, &mut types.clone())?;
                    let b = self.region(*else_region, &mut types.clone())?;
                    merge_types(a, b)
                }
                NodeKind::Contract { fast, fallback, .. } => {
                    let a = self.region(*fast, &mut types.clone())?;
                    let b = self.region(*fallback, &mut types.clone())?;
                    merge_types(a, b)
                }
                NodeKind::Variant { arms, otherwise, .. } => {
                    let mut acc: Vec<Option<TypeExpr>> = Vec::new();
                    for b in arms.iter().map(|(_, r)| r).chain([otherwise]) {
                        let t = self.region(*b, &mut types.clone())?;
                        acc = merge_types(acc, t);
                    }
                    acc
                }
                NodeKind::Alt { branches, .. } => {
                    let mut acc: Vec<Option<TypeExpr>> = Vec::new();
                    for b in branches {
                        let t = self.region(*b, &mut types.clone())?;
                        acc = merge_types(acc, t);
                    }
                    acc
                }
                NodeKind::ThetaWhile { inits, idx_var, acc_vars, body, .. } => {
                    let mut inner = types.clone();
                    let acc_tys: Vec<Option<TypeExpr>> = inits.iter().map(|e| self.expr_ty(e, types)).collect();
                    inner.insert(idx_var.clone(), TypeExpr::u64_wrap());
                    for (v, t) in acc_vars.iter().zip(&acc_tys) {
                        if let Some(t) = t {
                            inner.insert(v.clone(), t.clone());
                        }
                    }
                    self.region(*body, &mut inner)?;
                    acc_tys
                }
                NodeKind::ThetaSeq { in_slice, spans, segment, inits, idx_var, acc_vars, elem_var, body, .. } => {
                    if spans.is_some() {
                        let r = self.span_loop(nid, types);
                        self.pasa(r)?;
                    }
                    let mut inner = types.clone();
                    if let Some((_, j)) = segment {
                        inner.insert(j.clone(), TypeExpr::u64_wrap());
                    }
                    let acc_tys: Vec<Option<TypeExpr>> = inits.iter().map(|e| self.expr_ty(e, &inner)).collect();
                    inner.insert(idx_var.clone(), TypeExpr::u64_wrap());
                    for (v, t) in acc_vars.iter().zip(&acc_tys) {
                        if let Some(t) = t {
                            inner.insert(v.clone(), t.clone());
                        }
                    }
                    if let Some(TypeExpr::Slice { elem, .. }) = self.expr_ty(in_slice, types) {
                        inner.insert(elem_var.clone(), *elem);
                    }
                    self.region(*body, &mut inner)?;
                    acc_tys
                }
                other => self.infer(other, types),
            };
            for (b, t) in node.bindings.iter().zip(tys) {
                if let Some(t) = t {
                    types.insert(b.clone(), t);
                }
            }
        }
        Ok(terminator_exprs(&m.region(rid).term).into_iter().map(|e| self.expr_ty(e, types)).collect())
    }

    /// Tipos de los bindings de un nodo del host (para las capturas de los kernels).
    fn infer(&self, kind: &NodeKind, types: &HashMap<String, TypeExpr>) -> Vec<Option<TypeExpr>> {
        match kind {
            NodeKind::Const { ty, .. } => vec![Some(ty.clone())],
            NodeKind::SliceLen { .. } => vec![Some(TypeExpr::u64_wrap())],
            NodeKind::Cast { target_ty, .. } => vec![Some(target_ty.clone())],
            NodeKind::PrimOp { name, sem, args } => {
                let at: Vec<Option<TypeExpr>> = args.iter().map(|a| self.expr_ty(a, types)).collect();
                vec![prim_result_type(name, sem.as_ref(), &at)]
            }
            NodeKind::FieldGet { base, field } => {
                vec![self.expr_ty(&Expr::Field(Box::new(base.clone()), field.clone()), types)]
            }
            NodeKind::RegionAlloc { region, elem_ty, .. } => vec![
                Some(TypeExpr::Slice { region: region.clone(), cap: CapMode::Mut, elem: Box::new(elem_ty.clone()) }),
                Some(TypeExpr::StateToken(region.clone())),
            ],
            NodeKind::Load { slice, .. }
            | NodeKind::AtomicRmw { slice, .. }
            | NodeKind::AtomicCas { slice, .. } => match self.expr_ty(slice, types) {
                Some(TypeExpr::Slice { elem, .. }) => vec![Some(*elem)],
                _ => vec![],
            },
            // Las partes de un `region.split` son slices del mismo tipo (el host pasa el
            // buffer de `x` con el desplazamiento de cada parte).
            NodeKind::RegionSplit { slice, left, right, .. } => match self.expr_ty(slice, types) {
                Some(TypeExpr::Slice { cap, elem, .. }) => vec![
                    Some(TypeExpr::Slice { region: left.clone(), cap, elem: elem.clone() }),
                    Some(TypeExpr::Slice { region: right.clone(), cap, elem }),
                ],
                _ => vec![],
            },
            NodeKind::SliceSub { slice, .. } => vec![self.expr_ty(slice, types)],
            NodeKind::RegionFreeze { slice, frozen, .. } => match self.expr_ty(slice, types) {
                Some(TypeExpr::Slice { elem, .. }) => {
                    vec![Some(TypeExpr::Slice { region: frozen.clone(), cap: CapMode::Shr, elem }), Some(TypeExpr::StateToken(frozen.clone()))]
                }
                _ => vec![],
            },
            NodeKind::RegionBytes { region, .. } => {
                let elem = Box::new(TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap });
                vec![
                    Some(TypeExpr::Slice { region: region.clone(), cap: CapMode::Shr, elem }),
                    Some(TypeExpr::StateToken(region.clone())),
                ]
            }
            NodeKind::RegionView { slice, view, elem_ty, .. } => match self.expr_ty(slice, types) {
                Some(TypeExpr::Slice { cap, .. }) => {
                    let cap = if cap == CapMode::Shr { cap } else { CapMode::Mut };
                    vec![
                        Some(TypeExpr::Slice { region: view.clone(), cap, elem: Box::new(elem_ty.clone()) }),
                        Some(TypeExpr::StateToken(view.clone())),
                    ]
                }
                _ => vec![],
            },
            NodeKind::Fold { acc_ty, .. } => vec![Some(acc_ty.clone())],
            NodeKind::Call { callee, .. } => match self.m.find_function(callee) {
                Some(f) => f.returns.iter().map(|(_, t)| Some(t.clone())).collect(),
                None => vec![],
            },
            NodeKind::ForeignCall { callee, .. } => match self.m.find_foreign(callee) {
                Some(f) => f.returns.iter().map(|t| Some(t.clone())).collect(),
                None => vec![],
            },
            _ => vec![],
        }
    }

    fn slice_of(&self, e: &Expr, types: &HashMap<String, TypeExpr>, what: &str) -> MResult<(String, TypeExpr)> {
        match e {
            Expr::Var(n) => match types.get(n) {
                Some(TypeExpr::Slice { elem, .. }) => Ok((n.clone(), (**elem).clone())),
                _ => Err(self.err(format!("kernel {what} `{n}` is not a slice"))),
            },
            _ => Err(self.err(format!("kernel {what} must be a slice variable"))),
        }
    }

    fn next_name(&mut self, what: &str) -> String {
        let n = format!("{}_{what}_{}", self.func.name, self.k_idx);
        self.k_idx += 1;
        n
    }

    #[allow(clippy::too_many_arguments)]
    fn par_loop(
        &mut self,
        nid: NodeId,
        kind: LoopKind,
        input: Option<(&Expr, &String)>,
        out_slice: &Expr,
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
    ) -> MResult<()> {
        let (out_name, out_ty) = self.slice_of(out_slice, types, "output")?;
        let input = match input {
            Some((s, ev)) => Some((self.slice_of(s, types, "input")?, ev.clone())),
            None => None,
        };
        if let LoopKind::Reduce { op, acc_ty, .. } = &kind {
            self.pasa(reduce_tree_ok(*op, acc_ty).map_err(|e| self.err(e)))?;
        }
        let (what, threads) = match (&kind, &input) {
            (LoopKind::Compact, Some(((i, _), _))) => ("par_compact", MetalThreads::LenOf(i.clone())),
            (LoopKind::Map, Some(((i, _), _))) => ("par_map", MetalThreads::LenOf(i.clone())),
            (LoopKind::Reduce { .. }, Some(((i, _), _))) => ("par_reduce", MetalThreads::LenOf(i.clone())),
            _ => ("par_for", MetalThreads::LenOf(out_name.clone())),
        };
        let name = if self.out.ranged { "osir_loop".to_string() } else { self.next_name(what) };
        let has_count = region_has_count(self.m, body);
        // Los Tensor Cores, si el producto los admite, antes que las teselas.
        let tc = if !has_count && cuda() && matches!(kind, LoopKind::For) { crate::generic::tc_gemm(self.m, out_slice, idx_var, body) } else { None };
        let tc = tc.filter(|g| {
            [&g.a, &g.b].iter().all(|s| {
                matches!(types.get(*s), Some(TypeExpr::Slice { elem, .. })
                    if matches!(**elem, TypeExpr::Float { width: FloatWidth::F16, .. }))
            })
        });
        if !has_count
            && matches!(kind, LoopKind::For)
            && let Some(ks) = self.cooperativo(nid, (&out_name, &out_ty), idx_var, body, types, &name, &threads)
        {
            for (text, kernel) in ks {
                self.out.body.push_str(&text);
                self.out.kernels.push(kernel);
            }
            return Ok(());
        }
        if !has_count
            && matches!(kind, LoopKind::For)
            && let Some(ks) = self.por_filas(nid, (&out_name, &out_ty), idx_var, body, types, &name, &threads)
        {
            for (text, kernel) in ks {
                self.out.body.push_str(&text);
                self.out.kernels.push(kernel);
            }
            return Ok(());
        }
        if !has_count
            && matches!(kind, LoopKind::For)
            && tc.is_none()
            && let Some((text, kernel, subn)) = self.teselas(nid, (&out_name, &out_ty), idx_var, body, types, &name, &threads)
        {
            self.out.f32_ops |= subn;
            self.out.body.push_str(&text);
            self.out.kernels.push(kernel);
            return Ok(());
        }
        if self.out.tesela.is_some() {
            return Err(self.err("the elements of this loop share no reads"));
        }
        if !has_count
            && !cuda()
            && matches!(kind, LoopKind::For)
            && tc.is_none()
            && let Some((text, kernel, subn, bloques)) =
                self.filas_sin_bucles(nid, (&out_name, &out_ty), idx_var, body, types, &name, &threads)
        {
            self.out.f32_ops |= subn;
            self.out.bloques |= bloques;
            self.out.body.push_str(&text);
            self.out.kernels.push(kernel);
            return Ok(());
        }
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.limites = self.out.limites.as_ref();
        k.ranged = self.out.ranged;
        if !cuda()
            && tc.is_none()
            && matches!(kind, LoopKind::For | LoopKind::Map | LoopKind::Compact)
            && region_usa_mira_entradas(self.m, body)
        {
            k.mira_entradas = true;
        }
        k.locals.insert(idx_var.to_string(), ("idx".into(), TypeExpr::u64_wrap()));
        if let Some(((in_name, in_ty), ev)) = &input {
            let value = if k.fe3(in_name) {
                k.implicit_sm = Some(in_name.clone());
                let (buf, _) = k.read_slice(in_name)?;
                let load = k.load_expr(in_name, &buf, "idx")?;
                k.tmp("ushort", load)
            } else {
                "elem".into()
            };
            k.locals.insert(ev.clone(), (value, in_ty.clone()));
            if let Some(TypeExpr::Slice { cap, .. }) = types.get(in_name) {
                match metal_atomic_ty(*cap, in_ty) {
                    Ok(a) => k.in_atomic = a,
                    Err(e) => self.pasa(Err(self.err(e)))?,
                }
            }
        }
        let compact = matches!(kind, LoopKind::Compact);
        let hints: Vec<Option<TypeExpr>> = match &kind {
            LoopKind::Compact => vec![Some(TypeExpr::Bool), Some(out_ty.clone())],
            LoopKind::Reduce { acc_ty, .. } => vec![Some(out_ty.clone()), Some(acc_ty.clone())],
            _ => vec![Some(out_ty.clone())],
        };
        if let Some(g) = tc {
            let fname = self.func.name.clone();
            let (text, kernel, subn) = Self::tc_loop(nid, k, &g, (&out_name, &out_ty), body, (fname, name), threads)?;
            self.out.f32_ops |= subn;
            self.out.body.push_str(&text);
            self.out.kernels.push(kernel);
            return Ok(());
        }
        // Un warp (CUDA) o un grupo SIMD de 32 (Metal) por fila. En Metal, de momento solo en
        // `par_for`: con un hilo por fila, el `fold` de un producto matriz-vector lee la fila
        // entera desde un solo hilo y la GPU del M4 iba más lenta que la CPU.
        if !has_count && !self.out.one_lane && (matches!(kind, LoopKind::For) || (cuda() && matches!(kind, LoopKind::Map))) {
            k.lane_depth = Some(k.depth);
            k.vueltas = desenrolla();
            // En una fila larga con una sola suma entera, o con una sola suma `f32` de un único
            // slice en funciones `*_ancho`, se dedica el grupo de 256 hilos a la fila. Todos
            // pasan por la misma barrera.
            if k.ranged && !cuda() {
                let mut folds = self.m.region(body).nodes.iter().filter_map(|&id| {
                    let kind = &self.m.node(id).kind;
                    matches!(kind, NodeKind::Fold { .. }).then_some(kind)
                });
                let unico = folds.next();
                let solo_uno = folds.next().is_none();
                k.wide = solo_uno
                    && matches!(unico, Some(NodeKind::Fold {
                        op: ReduceOp::Add, acc_ty, start: Expr::Lit(Literal::UInt(0), _),
                        end: Expr::Lit(Literal::UInt(n), _), ..
                    }) if *n >= 4096 && *acc_ty == TypeExpr::u64_wrap());
                if !k.wide
                    && solo_uno
                    && self.func.name.ends_with("_ancho")
                    && matches!(unico, Some(NodeKind::Fold {
                        op: ReduceOp::Add,
                        acc_ty: TypeExpr::Float {
                            width: FloatWidth::F32,
                            sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. },
                        },
                        start: Expr::Lit(Literal::UInt(0), _),
                        ..
                    }))
                {
                    let mut slices = BTreeSet::new();
                    slices_leidos_en_region(self.m, body, &mut slices);
                    k.wide_f32 = slices.len() <= 1;
                }
            }
        }
        let ys = k.body(body, &hints)?;
        if ys.len() != hints.len() {
            return Err(self.err(format!("loop body yields {} values, expected {}", ys.len(), hints.len())));
        }
        let tout = k.ty(&out_ty)?;
        if k.ty(&ys[usize::from(compact)].1)? != tout {
            return Err(self.err("value written to the output slice has the wrong type"));
        }
        let tin = match &input {
            Some(_) if k.implicit_sm.is_some() => Some("uchar".to_string()),
            Some(((_, t), _)) => Some(k.ty(t)?),
            None => None,
        };
        let ind = k.ind();
        if compact {
            k.lines.push(format!("{ind}osir_keep[gid] = uchar({});", ys[0].0));
        }
        k.lines.push(format!("{ind}out_buf[gid] = {};", ys[usize::from(compact)].0));
        let fname = self.func.name.clone();
        let out_buf = MetalBuffer::Slice { name: out_name.clone(), write: true };
        let mut bufs = Vec::new();
        let mut text = String::new();
        if cuda() {
            if compact && !k.ranged {
                return Err(self.err("`par_compact` is lowered to CUDA only inside `--target=auto` libraries"));
            }
            if k.lanes {
                // Todos los hilos del warp tienen el valor; escribe uno.
                let last = k.lines.pop().unwrap();
                k.lines.push(format!("{ind}if (osir_lane == 0u) {{ {} }}", last.trim_start()));
            }
            let tin_decl = match (k.in_atomic, tin.as_deref()) {
                (Some(a), _) => a.to_string(),
                (None, Some(t)) => format!("const {t}"),
                (None, None) => String::new(),
            };
            let mut params: Vec<CudaParam> = Vec::new();
            let mut tree = None;
            let mkind = match &kind {
                LoopKind::Map | LoopKind::Compact => {
                    let ((in_name, _), _) = input.as_ref().unwrap();
                    bufs.extend([MetalBuffer::Slice { name: in_name.clone(), write: false }, out_buf, MetalBuffer::Count]);
                    params.extend([(tin_decl.clone(), "in_buf".into(), false), (tout.clone(), "out_buf".into(), false)]);
                    MetalKernelKind::Map
                }
                LoopKind::For => {
                    bufs.extend([out_buf, MetalBuffer::Count]);
                    params.push((tout.clone(), "out_buf".into(), false));
                    MetalKernelKind::For
                }
                LoopKind::Reduce { op, acc_ty, init } => {
                    let ((in_name, _), _) = input.as_ref().unwrap();
                    let tacc = k.ty(acc_ty)?;
                    if k.ty(&ys[1].1)? != tacc {
                        return Err(self.err("accumulator contribution has the wrong type"));
                    }
                    k.lines.push(format!("{ind}contrib = {};", ys[1].0));
                    bufs.extend([
                        MetalBuffer::Slice { name: in_name.clone(), write: false },
                        out_buf,
                        MetalBuffer::Partial,
                        MetalBuffer::Count,
                    ]);
                    let identity = reduce_identity(*op, acc_ty, &tacc).map_err(|e| self.err(e))?;
                    let combined = if is_f32(acc_ty) {
                        k.f32_combine(*op, "shared[lid]", "shared[lid + s]")?
                    } else {
                        combine_expr(*op, acc_ty, "shared[lid]", "shared[lid + s]").map_err(|e| self.err(e))?
                    };
                    tree = Some((tacc.clone(), identity, combined));
                    params.extend([
                        (tin_decl.clone(), "in_buf".into(), false),
                        (tout.clone(), "out_buf".into(), false),
                        (tacc, "partial".into(), false),
                    ]);
                    MetalKernelKind::Reduce { op: *op, acc_ty: acc_ty.clone(), init: init.clone(), threadgroup: self.tg }
                }
            };
            params.push(("uint".into(), "n".into(), true));
            k.finish();
            let (xp, xb) = k.extra_params_cuda()?;
            params.extend(xp);
            bufs.extend(xb);
            if compact {
                // Tras `osir_base`: 1 si la fila se queda. El host compacta con los
                // desplazamientos de la primera pasada.
                params.push(("uchar".into(), "osir_keep".into(), false));
            }
            let (sub_decl, sub_flag) = k.subn_wrap("\t");
            let (plist, pro) = cuda_params(&params);
            let what = match &kind {
                LoopKind::Map | LoopKind::Compact => "par_map".to_string(),
                LoopKind::For => "par_for".to_string(),
                LoopKind::Reduce { op, .. } => format!("par_map_reduce ({op:?})"),
            };
            let _ = writeln!(
                text,
                "// Generic CUDA kernel lowered from RVSDG `{what}` in `{fname}`\n\
                 // Buffers: {desc}\n\
                 extern \"C\" __global__ void {name}(\n{plist}) {{\n{pro}{ids}",
                desc = describe(&bufs),
                ids = if k.lanes {
                    "\t// osir-lanes 32: un warp por fila\n\
                     \tconst uint gid = osir_gid() / 32u;\n\
                     \tconst uint osir_lane = osir_gid() % 32u;"
                } else {
                    "\tconst uint gid = osir_gid();"
                },
            );
            match tree {
                Some((tacc, identity, combined)) => {
                    let tg = self.tg;
                    let _ = writeln!(
                        text,
                        "\t// Host: resultado = init ⊕ partial[0] ⊕ ... ⊕ partial[grupos-1] (grupos de {tg} hilos).\n\
                         \tconst uint lid = osir_lid();\n\
                         \tconst uint tgid = osir_tgid();\n\
                         \tOSIR_SHARED {tacc} shared[{tg}];\n\
                         {sub_decl}\
                         \t{tacc} contrib = {identity};\n\
                         \tif (gid < n) {{\n\
                         {decls}{body}\n\
                         \t}}\n\
                         \tshared[lid] = contrib;\n\
                         \tosir_barrier();\n\
                         \tfor (uint s = {tg}u / 2u; s > 0u; s >>= 1u) {{\n\
                         \t\tif (lid < s) {{ shared[lid] = {combined}; }}\n\
                         \t\tosir_barrier();\n\
                         \t}}\n\
                         \tif (lid == 0u) {{ partial[tgid] = shared[0]; }}\n\
                         {sub_flag}\
                         }}\n",
                        decls = k.decls("\t\t", tin.as_deref()),
                        body = k.lines.join("\n"),
                    );
                }
                None => {
                    let _ = writeln!(
                        text,
                        "\tif (gid >= n) return;\n\
                         {decls}{sub_decl}\t{{\n{body}\n\t}}\n\
                         {sub_flag}\
                         }}\n",
                        decls = k.decls("\t", tin.as_deref()),
                        body = k.lines.join("\n"),
                    );
                }
            }
            self.out.f32_ops |= k.subn;
            self.out.body.push_str(&text);
            let lanes = if k.lanes { 32 } else { 1 };
            self.out.kernels.push(MetalKernel { function: fname, name, node: nid, kind: mkind, threads, buffers: bufs, lanes, tile: 0 });
            return Ok(());
        }
        let input_buffer = |name: &String| if k.implicit_sm.is_some() {
            MetalBuffer::CodecPart { name: name.clone(), index: 1 }
        } else {
            MetalBuffer::Slice { name: name.clone(), write: false }
        };
        let mkind = match kind {
            LoopKind::Map | LoopKind::Compact => {
                let ((in_name, _), _) = input.as_ref().unwrap();
                let dst = if compact && !k.ranged { MetalBuffer::CompactValues } else { out_buf };
                bufs.extend([input_buffer(in_name), dst, MetalBuffer::Count]);
                k.finish();
                let (mut extra, xb) = k.extra_params(bufs.len())?;
                bufs.extend(xb);
                if compact {
                    let _ = writeln!(extra, "\tdevice uchar* osir_keep [[buffer({})]],", bufs.len() + usize::from(k.ranged));
                    if !k.ranged {
                        bufs.push(MetalBuffer::CompactMask);
                    }
                }
                let (sub_decl, mut sub_flag) = k.subn_wrap("\t");
                let mut mira = String::new();
                if k.mira_entradas && k.subn {
                    mira.push_str("\tuint osir_lo = 0xffffffffu;\n");
                    if let Some(((in_name, in_ty), _)) = &input
                        && !k.fe3(in_name)
                        && is_f32(in_ty)
                    {
                        mira.push_str("\tosir_lo = min(osir_lo, osir_mag(elem) - 1u);\n");
                    }
                    let mut caps: Vec<String> = k.capturas_f32().into_iter().collect();
                    caps.sort();
                    caps.iter().for_each(|c| mira += &format!("\tosir_lo = min(osir_lo, osir_mag({c}) - 1u);\n"));
                    sub_flag.insert_str(0, "\tsub = sub | uint(osir_lo < 0x007fffffu);\n");
                    self.out.bloques = true;
                }
                let body = k.lines.join("\n");
                let lee_metal = if body.contains("osir_lee4(") || body.contains("osir_lee8(") { LEE_METAL } else { "" };
                let _ = writeln!(
                    text,
                    "{lee_metal}// Generic Metal kernel lowered from RVSDG `{what}` in `{fname}`\n\
                     // Buffers: {desc}\n\
                     kernel void {name}(\n\
                     \tdevice {tin_decl}* in_buf [[buffer(0)]],\n\
                     \tdevice {tout}* out_buf [[buffer(1)]],\n\
                     \tconstant uint& n [[buffer(2)]],\n\
                     {extra}\tuint gid [[thread_position_in_grid]]) {{\n\
                     \tif (gid >= n) return;\n\
                     {decls}{sub_decl}{mira}\t{{\n{body}\n\t}}\n\
                     {sub_flag}\
                     }}\n",
                    desc = describe(&bufs),
                    tin_decl = match k.in_atomic {
                        Some(a) => a.to_string(),
                        None => format!("const {}", tin.as_deref().unwrap()),
                    },
                    decls = k.decls("\t", tin.as_deref()),
                );
                if compact && !k.ranged { MetalKernelKind::CompactMark } else { MetalKernelKind::Map }
            }
            LoopKind::For => {
                bufs.extend([out_buf, MetalBuffer::Count]);
                if k.lanes {
                    // Los 32 o 256 hilos del grupo acaban con el mismo total; escribe uno.
                    let last = k.lines.pop().unwrap();
                    let ind = k.ind();
                    k.lines.push(format!("{ind}if (osir_lane == 0u) {{ {} }}", last.trim_start()));
                }
                k.finish();
                let (extra, xb) = k.extra_params(bufs.len())?;
                bufs.extend(xb);
                let (sub_decl, mut sub_flag) = k.subn_wrap("\t");
                let mut mira = String::new();
                if k.mira_entradas && k.subn {
                    mira.push_str("\tuint osir_lo = 0xffffffffu;\n");
                    let mut caps: Vec<String> = k.capturas_f32().into_iter().collect();
                    caps.sort();
                    caps.iter().for_each(|c| mira += &format!("\tosir_lo = min(osir_lo, osir_mag({c}) - 1u);\n"));
                    sub_flag.insert_str(0, "\tsub = sub | uint(osir_lo < 0x007fffffu);\n");
                    self.out.bloques = true;
                }
                let body = k.dos_vueltas(&bufs);
                let (gid_param, ids, shfl) = if k.lanes {
                    (
                        "osir_tid",
                        if k.wide {
                            "\t// osir-lanes 256: ocho grupos SIMD por fila\n\
                             \tthreadgroup ulong osir_partial[8];\n\
                             \tconst uint gid = osir_tid / 256u;\n\
                             \tconst uint osir_lane = osir_tid % 256u;\n"
                        } else if k.wide_f32 {
                            if body.contains("osir_dudas") {
                                "\t// osir-lanes 256: ocho grupos SIMD por fila\n\
                                 \tthreadgroup float osir_partial[8];\n\
                                 \tthreadgroup uint osir_dudas[8];\n\
                                 \tconst uint gid = osir_tid / 256u;\n\
                                 \tconst uint osir_lane = osir_tid % 256u;\n"
                            } else {
                                "\t// osir-lanes 256: ocho grupos SIMD por fila\n\
                                 \tthreadgroup float osir_partial[8];\n\
                                 \tconst uint gid = osir_tid / 256u;\n\
                                 \tconst uint osir_lane = osir_tid % 256u;\n"
                            }
                        } else {
                            "\t// osir-lanes 32: un grupo SIMD por fila\n\
                         \tconst uint gid = osir_tid / 32u;\n\
                         \tconst uint osir_lane = osir_tid % 32u;\n"
                        },
                        SHFL,
                    )
                } else {
                    ("gid", "", "")
                };
                let lee_metal = if body.contains("osir_lee4(") || body.contains("osir_lee8(") { LEE_METAL } else { "" };
                let _ = writeln!(
                    text,
                    "{shfl}{lee_metal}// Generic Metal kernel lowered from RVSDG `par_for` in `{fname}`\n\
                     // Buffers: {desc}\n\
                     kernel void {name}(\n\
                     \tdevice {tout}* out_buf [[buffer(0)]],\n\
                     \tconstant uint& n [[buffer(1)]],\n\
                     {extra}\tuint {gid_param} [[thread_position_in_grid]]) {{\n\
                     {ids}\
                     \tif (gid >= n) return;\n\
                     {decls}{sub_decl}{mira}{body}\
                     {sub_flag}\
                     }}\n",
                    desc = describe(&bufs),
                    decls = k.decls("\t", None),
                );
                MetalKernelKind::For
            }
            LoopKind::Reduce { op, acc_ty, init } => {
                let ((in_name, _), _) = input.as_ref().unwrap();
                let tacc = k.ty(&acc_ty)?;
                if k.ty(&ys[1].1)? != tacc {
                    return Err(self.err("accumulator contribution has the wrong type"));
                }
                k.lines.push(format!("{ind}contrib = {};", ys[1].0));
                bufs.extend([
                    input_buffer(in_name),
                    out_buf,
                    MetalBuffer::Partial,
                    MetalBuffer::Count,
                ]);
                let identity = reduce_identity(op, &acc_ty, &tacc).map_err(|e| self.err(e))?;
                let combined = if is_f32(&acc_ty) {
                    k.f32_combine(op, "shared[lid]", "shared[lid + s]")?
                } else {
                    combine_expr(op, &acc_ty, "shared[lid]", "shared[lid + s]").map_err(|e| self.err(e))?
                };
                k.finish();
                let (extra, xb) = k.extra_params(bufs.len())?;
                bufs.extend(xb);
                let (sub_decl, sub_flag) = k.subn_wrap("\t");
                let body = k.lines.join("\n");
                let lee_metal = if body.contains("osir_lee4(") || body.contains("osir_lee8(") { LEE_METAL } else { "" };
                let tg = self.tg;
                let _ = writeln!(
                    text,
                    "{lee_metal}// Generic Metal kernel lowered from RVSDG `par_map_reduce` ({op:?}) in `{fname}`\n\
                     // Buffers: {desc}\n\
                     // Host: resultado = init ⊕ partial[0] ⊕ ... ⊕ partial[grupos-1] (grupos de {tg} hilos).\n\
                     kernel void {name}(\n\
                     \tdevice {tin_decl}* in_buf [[buffer(0)]],\n\
                     \tdevice {tout}* out_buf [[buffer(1)]],\n\
                     \tdevice {tacc}* partial [[buffer(2)]],\n\
                     \tconstant uint& n [[buffer(3)]],\n\
                     {extra}\tuint gid [[thread_position_in_grid]],\n\
                     \tuint lid [[thread_position_in_threadgroup]],\n\
                     \tuint tgid [[threadgroup_position_in_grid]]) {{\n\
                     \tthreadgroup {tacc} shared[{tg}];\n\
                     {sub_decl}\
                     \t{tacc} contrib = {identity};\n\
                     \tif (gid < n) {{\n\
                     {decls}{body}\n\
                     \t}}\n\
                     \tshared[lid] = contrib;\n\
                     \tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     \tfor (uint s = {tg}u / 2u; s > 0u; s >>= 1u) {{\n\
                     \t\tif (lid < s) {{ shared[lid] = {combined}; }}\n\
                     \t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     \t}}\n\
                     \tif (lid == 0u) {{ partial[tgid] = shared[0]; }}\n\
                     {sub_flag}\
                     }}\n",
                    desc = describe(&bufs),
                    tin_decl = match k.in_atomic {
                        Some(a) => a.to_string(),
                        None => format!("const {}", tin.as_deref().unwrap()),
                    },
                    decls = k.decls("\t\t", tin.as_deref()),
                );
                MetalKernelKind::Reduce { op, acc_ty, init, threadgroup: tg }
            }
        };
        self.out.f32_ops |= k.subn;
        self.out.body.push_str(&text);
        self.out.kernels.push(MetalKernel {
            lanes: if k.lanes && (k.wide || k.wide_f32) { 256 } else if k.lanes { 32 } else { 1 },
            tile: 0,
            function: fname.clone(),
            name: name.clone(),
            node: nid,
            kind: mkind,
            threads: threads.clone(),
            buffers: bufs,
        });
        if compact && !k.ranged {
            let name = format!("{name}_scatter");
            let buffers = vec![
                MetalBuffer::CompactValues, MetalBuffer::CompactMask, MetalBuffer::CompactOffsets,
                MetalBuffer::Slice { name: out_name.clone(), write: true }, MetalBuffer::Len(out_name),
                MetalBuffer::Count, MetalBuffer::Trap,
            ];
            let _ = writeln!(self.out.body, "
// Host: exclusive sum of mask -> offsets. Check total <= capacity before scatter.
// Buffers: {}
kernel void {name}(device const {tout}* values [[buffer(0)]], device const uchar* mask [[buffer(1)]],
    device const ulong* offsets [[buffer(2)]], device {tout}* dst [[buffer(3)]],
    constant ulong& capacity [[buffer(4)]], constant uint& n [[buffer(5)]],
    device atomic_uint* trap [[buffer(6)]], uint gid [[thread_position_in_grid]]) {{
    if (gid >= n || !mask[gid]) return;
    if (offsets[gid] >= capacity) {{ atomic_fetch_or_explicit(trap, 1u, memory_order_relaxed); return; }}
    dst[offsets[gid]] = values[gid];
}}", describe(&buffers));
            self.out.kernels.push(MetalKernel {
                function: fname, name, node: nid, kind: MetalKernelKind::CompactScatter,
                threads, buffers, lanes: 1, tile: 0,
            });
        }
        Ok(())
    }

    /// Un `par_for` cuyo elemento es un producto `f16 × f16` acumulado en `f32<approx>`
    /// ([`crate::generic::tc_gemm`]): un warp por tesela de 16×16 de la salida, con los
    /// Tensor Cores (`osir_mma`, sm_70 o más; en la CPU y en GPUs anteriores, 8 elementos
    /// por hilo). A y B pasan por memoria compartida en trozos de 16 de K, con ceros
    /// fuera de los límites; después cada hilo aplica el resto del cuerpo a sus
    /// elementos de la tesela. La misma guarda que en la CPU (descomposición exacta, sin
    /// desbordar, índices dentro de A y de B); si falla, un hilo por elemento como
    /// siempre. `approx` permite el orden de suma y la precisión interna de la unidad.
    #[allow(clippy::too_many_arguments)]
    fn tc_loop(
        nid: NodeId,
        mut k: KernelBuilder<'_>,
        g: &crate::generic::TcGemm,
        (out_name, out_ty): (&str, &TypeExpr),
        body: RegionId,
        (fname, name): (String, String),
        threads: MetalThreads,
    ) -> MResult<(String, MetalKernel, bool)> {
        let u64t = TypeExpr::u64_wrap();
        let hints = vec![Some(out_ty.clone())];
        let tout = k.ty(out_ty)?;
        // 1. Sin Tensor Cores (la guarda falla): el cuerpo entero, un hilo por elemento.
        let ys = k.body(body, &hints)?;
        let [(y, yt)] = ys.as_slice() else {
            return Err(k.err("loop body must yield exactly one value"));
        };
        if k.ty(yt)? != tout {
            return Err(k.err("value written to the output slice has the wrong type"));
        }
        let ind = k.ind();
        k.lines.push(format!("{ind}out_buf[gid] = {y};"));
        k.finish();
        let plain_decls = k.decls("\t\t", None);
        let plain = std::mem::take(&mut k.lines).join("\n");
        // 2. Los valores de la guarda.
        let (abuf, _) = k.read_slice(&g.a)?;
        let (bbuf, _) = k.read_slice(&g.b)?;
        let mut vars: Vec<String> = Vec::new();
        let polys = [&g.a_konst, &g.a_d, &g.b_konst, &g.b_d];
        let monos = g.cuts.iter().chain(polys.into_iter().flatten()).chain(g.a_coef.iter().chain(&g.b_coef).flatten());
        for (_, vs) in monos {
            for v in vs {
                if !vars.contains(v) {
                    vars.push(v.clone());
                }
            }
        }
        let mut val: HashMap<String, String> = HashMap::new();
        for v in &vars {
            let c = match v.strip_prefix(crate::generic::TC_LEN) {
                Some(sl) => format!("{}_len", k.read_slice(sl)?.0),
                None => k.expr(&Expr::Var(v.clone()), Some(&u64t))?.0,
            };
            val.insert(v.clone(), c);
        }
        let (kv, _) = k.expr(&g.k, Some(&u64t))?;
        let pre = std::mem::take(&mut k.lines);
        let mono = |(lit, vs): &crate::generic::TcMono| {
            let mut e = format!("{lit}ul");
            for v in vs {
                e = format!("osir_mulo({e}, (ulong)({}), osir_ov)", val[v]);
            }
            e
        };
        let poly = |p: &crate::generic::TcPoly| {
            let mut e = "0ul".to_string();
            for m in p {
                e = format!("osir_addo({e}, {}, osir_ov)", mono(m));
            }
            e
        };
        let nd = g.cuts.len();
        let (dm, dn) = (g.m, g.n);
        let mut gd = String::new();
        let _ = writeln!(gd, "\tbool osir_ov = false;");
        for line in &pre {
            let _ = writeln!(gd, "\t{}", line.trim_start());
        }
        let _ = writeln!(gd, "\tconst ulong osir_K = (ulong)({kv});");
        for (t, c) in g.cuts.iter().enumerate() {
            let _ = writeln!(gd, "\tconst ulong osir_c{t} = {};", mono(c));
        }
        let top = nd - 1;
        for t in 0..top {
            let _ = writeln!(gd, "\tconst ulong osir_r{t} = osir_c{t} != 0ul ? osir_c{} / osir_c{t} : 0ul;", t + 1);
        }
        let _ = writeln!(gd, "\tconst ulong osir_r{top} = osir_c{top} != 0ul ? osir_total / osir_c{top} : 0ul;");
        let _ = writeln!(
            gd,
            "\tbool osir_ok = osir_c{top} != 0ul && osir_total % osir_c{top} == 0ul && osir_total != 0ul && osir_K != 0ul;"
        );
        for (x, coef, konst, d, buf) in [("a", &g.a_coef, &g.a_konst, &g.a_d, &abuf), ("b", &g.b_coef, &g.b_konst, &g.b_d, &bbuf)] {
            let _ = writeln!(gd, "\tconst ulong osir_{x}k = {};", poly(konst));
            let _ = writeln!(gd, "\tconst ulong osir_{x}d = {};", poly(d));
            let mut mx = format!("osir_mulo(osir_{x}d, osir_K - 1ul, osir_ov)");
            for (t, cp) in coef.iter().enumerate() {
                if cp.is_empty() {
                    continue;
                }
                let _ = writeln!(gd, "\tconst ulong osir_{x}{t} = {};", poly(cp));
                mx = format!("osir_addo({mx}, osir_mulo(osir_{x}{t}, osir_r{t} - 1ul, osir_ov), osir_ov)");
            }
            let _ = writeln!(gd, "\tosir_ok = osir_ok && osir_addo(osir_{x}k, {mx}, osir_ov) < {buf}_len;");
        }
        let _ = writeln!(gd, "\tosir_ok = osir_ok && !osir_ov;");
        // 3. El cuerpo con el `fold` sustituido por el valor de la tesela.
        k.locals.retain(|_, (c, _)| c == "idx");
        k.depth = 0;
        k.dados.insert(g.fold, "osir_tc_v".to_string());
        let ys = k.body(body, &hints)?;
        let [(y, _)] = ys.as_slice() else {
            return Err(k.err("loop body must yield exactly one value"));
        };
        let ind = k.ind();
        k.lines.push(format!("{ind}out_buf[gid] = {y};"));
        k.finish();
        let tc_decls = k.decls("\t\t\t\t", None);
        let tc_body = k.lines.iter().map(|l| format!("\t\t\t{l}")).collect::<Vec<_>>().join("\n");
        // Índice de la tesela de `e`: los dígitos de M y N divididos entre 16.
        let digit = |t: usize, e: &str| {
            if t == top { format!("({e} / osir_c{t})") } else { format!("(({e} / osir_c{t}) % osir_r{t})") }
        };
        let tr = |t: usize| if t == dm || t == dn { format!("((osir_r{t} + 15ul) / 16ul)") } else { format!("osir_r{t}") };
        // Las teselas de un tramo de la salida no son contiguas: dentro de una franja de
        // 16 de la dimensión exterior de las dos, un elemento posterior puede caer en una
        // tesela anterior de las interiores. El rango cubre esas dimensiones enteras
        // (`full`: 0 en la primera tesela, el máximo en la última).
        let outer = dm.max(dn);
        let tile_of = |e: &str, high: bool| {
            let mut s = String::from("0ul");
            let mut place = String::from("1ul");
            for t in 0..nd {
                let d = if t < outer {
                    if high { format!("({} - 1ul)", tr(t)) } else { "0ul".to_string() }
                } else if t == dm || t == dn {
                    format!("({} / 16ul)", digit(t, e))
                } else {
                    digit(t, e)
                };
                s = format!("{s} + {d} * {place}");
                place = format!("{place} * {}", tr(t));
            }
            s
        };
        let mut tiles = String::new();
        let _ = writeln!(tiles, "\t\tulong osir_rest = osir_t;");
        for t in 0..nd {
            let scale = if t == dm || t == dn { " * 16ul" } else { "" };
            if t == top {
                let _ = writeln!(tiles, "\t\tconst ulong osir_d{t} = osir_rest{scale};");
            } else {
                let _ = writeln!(tiles, "\t\tconst ulong osir_d{t} = (osir_rest % {}){scale};\n\t\tosir_rest /= {};", tr(t), tr(t));
            }
        }
        let base = |x: &str, coef: &[crate::generic::TcPoly], skip: usize| {
            let mut s = format!("osir_{x}k");
            for (t, cp) in coef.iter().enumerate() {
                if !cp.is_empty() && t != skip {
                    s = format!("{s} + osir_{x}{t} * osir_d{t}");
                }
            }
            s
        };
        let a_base = base("a", &g.a_coef, usize::MAX);
        let b_base = base("b", &g.b_coef, usize::MAX);
        let a_row = if g.a_coef[dm].is_empty() { "0ul".to_string() } else { format!("osir_a{dm}") };
        let b_col = if g.b_coef[dn].is_empty() { "0ul".to_string() } else { format!("osir_b{dn}") };
        let e_of = (0..nd)
            .map(|t| match t {
                _ if t == dm => format!("osir_c{t} * osir_mi"),
                _ if t == dn => format!("osir_c{t} * osir_ni"),
                _ => format!("osir_c{t} * osir_d{t}"),
            })
            .collect::<Vec<_>>()
            .join(" + ");
        let lo = if k.ranged { "osir_base" } else { "0ul" };
        // Parámetros.
        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let mut params: Vec<CudaParam> = vec![(tout.clone(), "out_buf".into(), false), ("uint".into(), "n".into(), true)];
        let (xp, xb) = k.extra_params_cuda()?;
        params.extend(xp);
        bufs.extend(xb);
        // `osir_total` va con los buffers y `osir_base` el último: el runtime lo añade
        // detrás de todos.
        let at = params.len() - usize::from(k.ranged);
        params.insert(at, ("ulong".into(), "osir_total".into(), true));
        bufs.push(MetalBuffer::Len(out_name.to_string()));
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let (plist, pro) = cuda_params(&params);
        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Generic CUDA kernel lowered from RVSDG `par_for` in `{fname}`: producto f16 × f16 → f32 con Tensor Cores\n\
             // Buffers: {desc}\n\
             extern \"C\" __global__ void {name}(\n{plist}) {{\n{pro}\
             \t{tile_src} un warp por tesela de 16×16 de la salida (32 hilos por cada 256 elementos)\n\
             \tconst uint osir_lane = osir_gid() % 32u;\n\
             \tconst ulong osir_warp = (ulong)(osir_gid() / 32u);\n\
             \tconst ulong osir_nw = ((ulong)n + 255ul) / 256ul;\n\
             \tif (osir_warp >= osir_nw) return;\n\
             {sub_decl}{gd}\
             \tif (!osir_ok) {{\n\
             \t\t// Sin Tensor Cores: un hilo por elemento.\n\
             \t\tfor (ulong osir_g = osir_warp * 32ul + osir_lane; osir_g < (ulong)n; osir_g += osir_nw * 32ul) {{\n\
             \t\tconst uint gid = (uint)osir_g;\n\
             {plain_decls}\t\t{{\n{plain}\n\t\t}}\n\
             \t\t}}\n\
             \t}} else {{\n\
             \tOSIR_SHARED __attribute__((aligned(32))) ushort osir_as[8][256];\n\
             \tOSIR_SHARED __attribute__((aligned(32))) ushort osir_bs[8][256];\n\
             \tOSIR_SHARED __attribute__((aligned(32))) float osir_cs[8][256];\n\
             \tconst uint osir_w = osir_lid() / 32u;\n\
             \tconst ulong osir_lo = {lo};\n\
             \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
             \tconst ulong osir_t0 = {t0};\n\
             \tconst ulong osir_t1 = {t1};\n\
             \tfor (ulong osir_t = osir_t0 + osir_warp; osir_t <= osir_t1; osir_t += osir_nw) {{\n\
             {tiles}\
             \t\tconst ulong osir_ab = {a_base};\n\
             \t\tconst ulong osir_bb = {b_base};\n\
             \t\tosir_frag osir_acc;\n\
             \t\tosir_frag_zero(osir_acc, osir_lane);\n\
             \t\tfor (ulong osir_k0 = 0ul; osir_k0 < osir_K; osir_k0 += 16ul) {{\n\
             \t\t\tfor (uint osir_i = osir_lane; osir_i < 256u; osir_i += 32u) {{\n\
             \t\t\t\tconst ulong osir_p = (ulong)(osir_i / 16u), osir_q = (ulong)(osir_i % 16u);\n\
             \t\t\t\tushort osir_av = 0, osir_bv = 0;\n\
             \t\t\t\tif (osir_d{dm} + osir_p < osir_r{dm} && osir_k0 + osir_q < osir_K) osir_av = {abuf}[osir_ab + {a_row} * osir_p + osir_ad * (osir_k0 + osir_q)].bits;\n\
             \t\t\t\tif (osir_d{dn} + osir_q < osir_r{dn} && osir_k0 + osir_p < osir_K) osir_bv = {bbuf}[osir_bb + {b_col} * osir_q + osir_bd * (osir_k0 + osir_p)].bits;\n\
             \t\t\t\tosir_as[osir_w][osir_i] = osir_av;\n\
             \t\t\t\tosir_bs[osir_w][osir_i] = osir_bv;\n\
             \t\t\t}}\n\
             \t\t\tosir_warp_sync();\n\
             \t\t\tosir_mma(osir_acc, osir_as[osir_w], osir_bs[osir_w], osir_lane);\n\
             \t\t\tosir_warp_sync();\n\
             \t\t}}\n\
             \t\tosir_frag_store(osir_cs[osir_w], osir_acc, osir_lane);\n\
             \t\tosir_warp_sync();\n\
             \t\tfor (uint osir_i = osir_lane; osir_i < 256u; osir_i += 32u) {{\n\
             \t\t\tconst ulong osir_mi = osir_d{dm} + (ulong)(osir_i / 16u), osir_ni = osir_d{dn} + (ulong)(osir_i % 16u);\n\
             \t\t\tif (osir_mi >= osir_r{dm} || osir_ni >= osir_r{dn}) continue;\n\
             \t\t\tconst ulong osir_e = {e_of};\n\
             \t\t\tif (osir_e < osir_lo || osir_e >= osir_hi) continue;\n\
             \t\t\tconst uint gid = (uint)(osir_e - osir_lo);\n\
             \t\t\tconst float osir_tc_v = osir_cs[osir_w][osir_i];\n\
             {tc_decls}\t\t\t{{\n{tc_body}\n\t\t\t}}\n\
             \t\t}}\n\
             \t\tosir_warp_sync();\n\
             \t}}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            desc = describe(&bufs),
            tile_src = crate::cuda::TILE_SOURCE,
            t0 = tile_of("osir_lo", false),
            t1 = tile_of("(osir_hi - 1ul)", true),
        );
        let kernel = MetalKernel { function: fname, name, node: nid, kind: MetalKernelKind::For, threads, buffers: bufs, lanes: 32, tile: 256 };
        Ok((text, kernel, k.subn))
    }

    /// `osir.batch_dot_f32(query, db, scores, dim, m, ...)`: un hilo por fila, como el
    /// intérprete (si una matriz es corta no se escribe nada). La suma admite FMA.
    fn batch_dot(&mut self, nid: NodeId, args: &[Expr], types: &HashMap<String, TypeExpr>) -> MResult<()> {
        let [q, db, sc, dim, rows, ..] = args else {
            return Err(self.err("`osir.batch_dot_f32` takes 5 operands and 3 state tokens"));
        };
        let (q, _) = self.slice_of(q, types, "input")?;
        let (db, _) = self.slice_of(db, types, "input")?;
        let (sc, _) = self.slice_of(sc, types, "output")?;
        let mut bufs = vec![
            MetalBuffer::Slice { name: q.clone(), write: false },
            MetalBuffer::Len(q),
            MetalBuffer::Slice { name: db.clone(), write: false },
            MetalBuffer::Len(db),
            MetalBuffer::Slice { name: sc.clone(), write: true },
            MetalBuffer::Len(sc),
            MetalBuffer::Count,
        ];
        let (dim_param, dim_decl) = match dim {
            Expr::Var(n) => {
                let p = format!("\tconstant ulong& dim [[buffer({})]], // `{n}`\n", bufs.len());
                bufs.push(MetalBuffer::Capture(n.clone()));
                (p, String::new())
            }
            Expr::Lit(Literal::UInt(v), _) => (String::new(), format!("\tconst ulong dim = {v}ul;\n")),
            _ => return Err(self.err("`dim` of `osir.batch_dot_f32` must be a variable or an integer literal")),
        };
        let name = self.next_name("batch_dot");
        if cuda() {
            let mut params: Vec<CudaParam> = vec![
                ("const float".into(), "query".into(), false),
                ("ulong".into(), "query_len".into(), true),
                ("const float".into(), "db".into(), false),
                ("ulong".into(), "db_len".into(), true),
                ("float".into(), "scores".into(), false),
                ("ulong".into(), "scores_len".into(), true),
                ("uint".into(), "n".into(), true),
            ];
            if !dim_param.is_empty() {
                params.push(("ulong".into(), "dim".into(), true));
            }
            let (plist, pro) = cuda_params(&params);
            let _ = writeln!(
                self.out.body,
                "// `osir.batch_dot_f32` in `{fname}`: scores[i] = Σ_j query[j] · db[i·dim + j]\n\
                 // Buffers: {desc}\n\
                 extern \"C\" __global__ void {name}(\n{plist}) {{\n{pro}\
                 \tconst uint gid = osir_gid();\n\
                 \tif (gid >= n) return;\n\
                 {dim_decl}\tconst ulong rows = n;\n\
                 \tif (dim > query_len || (dim != 0ul && rows > db_len / dim) || rows > scores_len) return;\n\
                 \tconst float* row = db + (ulong)gid * dim;\n\
                 \tfloat acc = 0.0f;\n\
                 \tfor (ulong j = 0; j < dim; ++j) {{ acc = fma(query[j], row[j], acc); }}\n\
                 \tscores[gid] = acc;\n\
                 }}\n",
                fname = self.func.name,
                desc = describe(&bufs),
            );
            self.out.kernels.push(MetalKernel {
                lanes: 1,
            tile: 0,
                function: self.func.name.clone(),
                name,
                node: nid,
                kind: MetalKernelKind::BatchDot,
                threads: MetalThreads::Value(rows.clone()),
                buffers: bufs,
            });
            return Ok(());
        }
        let _ = writeln!(
            self.out.body,
            "// `osir.batch_dot_f32` in `{fname}`: scores[i] = Σ_j query[j] · db[i·dim + j]\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice const float* query [[buffer(0)]],\n\
             \tconstant ulong& query_len [[buffer(1)]],\n\
             \tdevice const float* db [[buffer(2)]],\n\
             \tconstant ulong& db_len [[buffer(3)]],\n\
             \tdevice float* scores [[buffer(4)]],\n\
             \tconstant ulong& scores_len [[buffer(5)]],\n\
             \tconstant uint& n [[buffer(6)]],\n\
             {dim_param}\tuint gid [[thread_position_in_grid]]) {{\n\
             \tif (gid >= n) return;\n\
             {dim_decl}\tconst ulong rows = n;\n\
             \tif (dim > query_len || (dim != 0ul && rows > db_len / dim) || rows > scores_len) return;\n\
             \tdevice const float* row = db + (ulong)gid * dim;\n\
             \tfloat acc = 0.0f;\n\
             \tfor (ulong j = 0; j < dim; ++j) {{ acc = fma(query[j], row[j], acc); }}\n\
             \tscores[gid] = acc;\n\
             }}\n",
            fname = self.func.name,
            desc = describe(&bufs),
        );
        self.out.kernels.push(MetalKernel {
            lanes: 1,
            tile: 0,
            function: self.func.name.clone(),
            name,
            node: nid,
            kind: MetalKernelKind::BatchDot,
            threads: MetalThreads::Value(rows.clone()),
            buffers: bufs,
        });
        Ok(())
    }

    /// `osir.relu_f32(buf, s)`: `x < 0` pasa a `+0` en su sitio (NaN y `-0` se quedan).
    fn relu(&mut self, nid: NodeId, args: &[Expr], types: &HashMap<String, TypeExpr>) -> MResult<()> {
        let [b, ..] = args else {
            return Err(self.err("`osir.relu_f32` takes a slice and a state token"));
        };
        let (b, _) = self.slice_of(b, types, "buffer")?;
        let bufs = vec![MetalBuffer::Slice { name: b.clone(), write: true }, MetalBuffer::Count];
        let name = self.next_name("relu");
        if cuda() {
            let (plist, pro) = cuda_params(&[("float".into(), "buf".into(), false), ("uint".into(), "n".into(), true)]);
            let _ = writeln!(
                self.out.body,
                "// `osir.relu_f32` in `{fname}`\n\
                 // Buffers: {desc}\n\
                 extern \"C\" __global__ void {name}(\n{plist}) {{\n{pro}\
                 \tconst uint gid = osir_gid();\n\
                 \tif (gid >= n) return;\n\
                 \t// Por bits: los negativos (subnormales incluidos) pasan a +0; `-0` y los NaN se quedan.\n\
                 \tconst uint b = as_type<uint>(buf[gid]);\n\
                 \tif (b > 0x80000000u && b <= 0xff800000u) {{ buf[gid] = 0.0f; }}\n\
                 }}\n",
                fname = self.func.name,
                desc = describe(&bufs),
            );
            self.out.kernels.push(MetalKernel {
                lanes: 1,
            tile: 0,
                function: self.func.name.clone(),
                name,
                node: nid,
                kind: MetalKernelKind::Relu,
                threads: MetalThreads::LenOf(b),
                buffers: bufs,
            });
            return Ok(());
        }
        let _ = writeln!(
            self.out.body,
            "// `osir.relu_f32` in `{fname}`\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice float* buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             \tuint gid [[thread_position_in_grid]]) {{\n\
             \tif (gid >= n) return;\n\
             \t// Por bits: la GPU trata los subnormales como cero al comparar. Los negativos\n\
             \t// (subnormales incluidos) pasan a +0; `-0` y los NaN se quedan.\n\
             \tconst uint b = as_type<uint>(buf[gid]);\n\
             \tif (b > 0x80000000u && b <= 0xff800000u) {{ buf[gid] = 0.0f; }}\n\
             }}\n",
            fname = self.func.name,
            desc = describe(&bufs),
        );
        self.out.kernels.push(MetalKernel {
            lanes: 1,
            tile: 0,
            function: self.func.name.clone(),
            name,
            node: nid,
            kind: MetalKernelKind::Relu,
            threads: MetalThreads::LenOf(b),
            buffers: bufs,
        });
        Ok(())
    }
}

fn merge_types(a: Vec<Option<TypeExpr>>, b: Vec<Option<TypeExpr>>) -> Vec<Option<TypeExpr>> {
    let n = a.len().max(b.len());
    (0..n)
        .map(|i| a.get(i).cloned().flatten().or_else(|| b.get(i).cloned().flatten()))
        .collect()
}

fn describe(bufs: &[MetalBuffer]) -> String {
    bufs.iter()
        .enumerate()
        .map(|(i, b)| {
            let d = match b {
                MetalBuffer::Slice { name, write: false } => format!("`{name}`"),
                MetalBuffer::Slice { name, write: true } => format!("`{name}` (escrito)"),
                MetalBuffer::Len(n) => format!("len(`{n}`)"),
                MetalBuffer::Count => "n".into(),
                MetalBuffer::CompactValues => "values".into(),
                MetalBuffer::CompactMask => "mask".into(),
                MetalBuffer::CompactOffsets => "offsets".into(),
                MetalBuffer::SpanResult(i) => format!("acc{i}"),
                MetalBuffer::CodecPart { name, index } => format!("{name}.{}", osir_core::codec_parts("float_exp3").unwrap()[*index].name),
                MetalBuffer::EscapeLast(n) => format!("{n}.esc_last"),
                MetalBuffer::Partial => "partial".into(),
                MetalBuffer::Trap => "trap".into(),
                MetalBuffer::GpuCounts(_) => "osir_gcnt".into(),
                MetalBuffer::Capture(n) => format!("`{n}`"),
                MetalBuffer::CaptureU32(n) => format!("(uint)`{n}`"),
            };
            format!("{i}={d}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// ¿Se puede reducir en árbol (en cualquier orden)?
pub(crate) fn reduce_tree_ok(op: ReduceOp, acc_ty: &TypeExpr) -> Result<(), String> {
    let order = matches!(op, ReduceOp::Add | ReduceOp::Mul);
    match acc_ty {
        TypeExpr::Float { sem: FloatSem::Ieee754, .. } if order => Err(
            "GPU tree reduction reorders floating-point `+`/`*`; the accumulator needs `reassoc` or `approx` semantics"
                .into(),
        ),
        TypeExpr::Int { sem: IntSem::Trap | IntSem::Sat, .. } if order => Err(
            "GPU tree reduction reorders `+`/`*`, and with `trap`/`sat` the order decides where it overflows; the accumulator needs `wrap` semantics"
                .into(),
        ),
        TypeExpr::Bool if order => Err("arithmetic reduction on `bool`".into()),
        TypeExpr::Float { .. } if !matches!(op, ReduceOp::Add | ReduceOp::Mul | ReduceOp::Min | ReduceOp::Max) => {
            Err("bitwise reductions are not defined on floats".into())
        }
        _ => Ok(()),
    }
}

fn reduce_identity(op: ReduceOp, ty: &TypeExpr, t: &str) -> Result<String, String> {
    Ok(match (ty, op) {
        (TypeExpr::Bool, ReduceOp::BitAnd | ReduceOp::Min) => "true".into(),
        (TypeExpr::Bool, _) => "false".into(),
        (TypeExpr::Float { .. }, ReduceOp::Add) => format!("{t}(0)"),
        (TypeExpr::Float { .. }, ReduceOp::Mul) => format!("{t}(1)"),
        (TypeExpr::Float { .. }, ReduceOp::Min) => "INFINITY".into(),
        (TypeExpr::Float { .. }, ReduceOp::Max) => "(-INFINITY)".into(),
        (TypeExpr::Float { .. }, _) => return Err("bitwise reductions are not defined on floats".into()),
        (_, ReduceOp::Add | ReduceOp::BitOr | ReduceOp::BitXor) => format!("{t}(0)"),
        (_, ReduceOp::Mul) => format!("{t}(1)"),
        (_, ReduceOp::Min) => format!("numeric_limits<{t}>::max()"),
        (_, ReduceOp::Max) => format!("numeric_limits<{t}>::lowest()"),
        (_, ReduceOp::BitAnd) => format!("{t}(~{t}(0))"),
    })
}

/// `a op b` de una reducción en árbol (`wrap` en enteros: ver [`reduce_tree_ok`]).
/// `min`/`max` flotantes son `minimum`/`maximum` de IEEE 754-2019 (propagan NaN y
/// ordenan `-0 < +0`), como en el backend LLVM.
fn combine_expr(op: ReduceOp, ty: &TypeExpr, a: &str, b: &str) -> Result<String, String> {
    Ok(match (ty, op) {
        (TypeExpr::Bool, ReduceOp::BitAnd | ReduceOp::Min) => format!("({a} && {b})"),
        (TypeExpr::Bool, ReduceOp::BitOr | ReduceOp::Max) => format!("({a} || {b})"),
        (TypeExpr::Bool, ReduceOp::BitXor) => format!("({a} != {b})"),
        (TypeExpr::Bool, _) => return Err("arithmetic reduction on `bool`".into()),
        (TypeExpr::Float { .. }, ReduceOp::Add) => format!("{a} + {b}"),
        (TypeExpr::Float { .. }, ReduceOp::Mul) => format!("{a} * {b}"),
        (TypeExpr::Float { .. }, ReduceOp::Min) => fmin_expr(a, b, false),
        (TypeExpr::Float { .. }, ReduceOp::Max) => fmin_expr(a, b, true),
        (TypeExpr::Float { .. }, _) => return Err("bitwise reductions are not defined on floats".into()),
        (TypeExpr::Int { signed, width, .. }, _) => {
            let (t, u) = (int_msl(*signed, int_bits(*width)), wide_u(int_bits(*width)));
            match op {
                ReduceOp::Add => format!("static_cast<{t}>(static_cast<{u}>({a}) + static_cast<{u}>({b}))"),
                ReduceOp::Mul => format!("static_cast<{t}>(static_cast<{u}>({a}) * static_cast<{u}>({b}))"),
                ReduceOp::Min => format!("min({a}, {b})"),
                ReduceOp::Max => format!("max({a}, {b})"),
                ReduceOp::BitAnd => format!("static_cast<{t}>({a} & {b})"),
                ReduceOp::BitOr => format!("static_cast<{t}>({a} | {b})"),
                ReduceOp::BitXor => format!("static_cast<{t}>({a} ^ {b})"),
            }
        }
        (t, _) => return Err(format!("reduction over {t:?}")),
    })
}

/// `minimum`/`maximum` de IEEE 754-2019.
pub(crate) fn fmin_expr(a: &str, b: &str, max: bool) -> String {
    if max {
        format!(
            "((isnan({a}) || isnan({b})) ? ({a} + {b}) : (({a} > {b} || ({a} == {b} && !signbit({a}))) ? {a} : {b}))"
        )
    } else {
        format!(
            "((isnan({a}) || isnan({b})) ? ({a} + {b}) : (({a} < {b} || ({a} == {b} && signbit({a}))) ? {a} : {b}))"
        )
    }
}

/// Nombres base de los slices leídos por índice en una región y en todas sus subregiones.
fn slices_leidos_en_region(m: &Module, reg: RegionId, out: &mut BTreeSet<String>) {
    fn en_expr(e: &Expr, out: &mut BTreeSet<String>) {
        match e {
            Expr::Index(base, idx) => {
                if let Expr::Var(s) = base.as_ref() {
                    out.insert(s.clone());
                }
                en_expr(base, out);
                en_expr(idx, out);
            }
            Expr::Field(base, _) => en_expr(base, out),
            Expr::Var(_) | Expr::Lit(_, _) => {}
        }
    }
    let r = m.region(reg);
    for &nid in &r.nodes {
        let kind = &m.node(nid).kind;
        for_each_expr_in_kind(kind, &mut |e| en_expr(e, out));
        if let NodeKind::Load { slice: Expr::Var(s), .. } = kind {
            out.insert(s.clone());
        }
        for sub in child_regions(kind) {
            slices_leidos_en_region(m, sub, out);
        }
    }
    for e in terminator_exprs(&r.term) {
        en_expr(e, out);
    }
}

/// Repartir el `fold` entre los 32 hilos de un warp solo compensa si sus lecturas
/// quedan juntas: cada slice que el cuerpo lee con un índice que depende del índice del
/// `fold` lo usa "local" (el índice más algo fijo, dividido o convertido: hilos vecinos
/// leen la misma dirección o la siguiente), y al menos uno lo lee. Si el índice va
/// multiplicado (recorrer las filas de una matriz), mejor un hilo por elemento, que lee
/// las columnas seguidas. De un índice que se calcula de otra forma se miran sus primeros
/// valores (ver [`vecinas`]), también los de un `fold` corto anidado. Lo demás, solo en los nodos
/// directos del cuerpo.
fn fold_reads_contiguous(m: &Module, body: RegionId, idx_var: &str, guarded: bool) -> bool {
    fn reads(e: &Expr, out: &mut Vec<String>) {
        match e {
            Expr::Index(b, i) => {
                if let Expr::Var(v) = i.as_ref() {
                    out.push(v.clone());
                }
                reads(b, out);
                reads(i, out);
            }
            Expr::Field(b, _) => reads(b, out),
            _ => {}
        }
    }
    let var_in = |e: &Expr, set: &HashSet<String>| matches!(e, Expr::Var(v) if set.contains(v));
    let mut dep = HashSet::from([idx_var.to_string()]);
    let mut local = dep.clone();
    // Índices con paso fijo (`idx << c`, `idx · c`, más algo que no depende): no cuentan
    // como lectura contigua, pero tampoco la impiden. Así se lee, p. ej., el vector de
    // entrada de 8 en 8 mientras los pesos se leen seguidos (llm_linear_q4f).
    let mut strided: HashSet<String> = HashSet::new();
    let (mut found, mut anidada) = (false, false);
    let reg = m.region(body);
    let mut vecinas = vecinas::Vecinas::new(idx_var);
    let mut check = |args: &[&Expr], dep: &HashSet<String>, local: &HashSet<String>, strided: &HashSet<String>, vecinas: &vecinas::Vecinas| -> bool {
        let mut idx = Vec::new();
        for a in args {
            reads(a, &mut idx);
        }
        for v in idx {
            if local.contains(&v) {
                found = true;
            } else if dep.contains(&v) {
                match vecinas.lectura(&v) {
                    Some(vecinas::Lectura::Junta) => found = true,
                    Some(vecinas::Lectura::Repetida) => {}
                    _ if strided.contains(&v) => {}
                    _ => return false,
                }
            }
        }
        true
    };
    for nid in &reg.nodes {
        let node = m.node(*nid);
        // Una guarda de cola puede encerrar la única lectura contigua.
        // Inspeccionar los usos de índices ya calculados fuera de la rama.
        if guarded && let NodeKind::Gamma { then_region, else_region, .. } = &node.kind {
            for arm in [then_region, else_region] {
                for &id in &m.region(*arm).nodes {
                    if let NodeKind::PrimOp { args, .. } = &m.node(id).kind
                        && !check(&args.iter().collect::<Vec<_>>(), &dep, &local, &strided, &vecinas)
                    {
                        return false;
                    }
                }
            }
        }
        let args: Vec<&Expr> = match &node.kind {
            NodeKind::PrimOp { args, .. } => args.iter().collect(),
            NodeKind::Cast { value, .. } => vec![value],
            NodeKind::Fold { start, end, init, .. } => vec![start, end, init],
            // Una función metida en línea solo recibe escalares: lee lo que digan sus argumentos.
            NodeKind::Call { args, .. } => args.iter().collect(),
            _ => Vec::new(),
        };
        if !check(&args, &dep, &local, &strided, &vecinas) {
            return false;
        }
        let mut vars = Vec::new();
        for a in &args {
            osir_core::facts::collect_expr_vars(a, &mut vars);
        }
        if vars.iter().any(|v| dep.contains(v)) || !matches!(node.kind, NodeKind::PrimOp { .. } | NodeKind::Cast { .. }) {
            // Un nodo con región (otro `fold`, un `if`) también puede depender del índice.
            dep.extend(node.bindings.iter().cloned());
        }
        vecinas.nodo(node, &dep);
        // Un `fold` corto dentro de cada vuelta: lo que lee también cuenta, si va junto.
        if let NodeKind::Fold { start, end, idx_var, body, .. } = &node.kind
            && let Some(mut v) = vecinas.dentro(idx_var, start, end)
        {
            let mut dep = dep.clone();
            dep.insert(idx_var.clone());
            for &id in &m.region(*body).nodes {
                let node = m.node(id);
                let args: Vec<&Expr> = match &node.kind {
                    NodeKind::PrimOp { args, .. } => args.iter().collect(),
                    NodeKind::Cast { value, .. } => vec![value],
                    _ => Vec::new(),
                };
                let (mut idx, mut vars) = (Vec::new(), Vec::new());
                for a in args {
                    reads(a, &mut idx);
                    osir_core::facts::collect_expr_vars(a, &mut vars);
                }
                anidada |= idx.iter().any(|i| dep.contains(i) && v.lectura(i) == Some(vecinas::Lectura::Junta));
                if vars.iter().any(|v| dep.contains(v)) || !matches!(node.kind, NodeKind::PrimOp { .. } | NodeKind::Cast { .. }) {
                    dep.extend(node.bindings.iter().cloned());
                }
                v.nodo(node, &dep);
            }
        }
        let keeps = match &node.kind {
            NodeKind::PrimOp { name, args, .. } if name.ends_with(".add") => {
                args.iter().filter(|a| var_in(a, &local)).count() == 1 && !args.iter().any(|a| var_in(a, &dep) && !var_in(a, &local))
            }
            NodeKind::PrimOp { name, args, .. } if name.ends_with(".div") || name.ends_with(".shr") => {
                args.len() == 2 && var_in(&args[0], &local) && !var_in(&args[1], &dep)
            }
            NodeKind::Cast { value, .. } => var_in(value, &local),
            _ => false,
        };
        let strides = match &node.kind {
            NodeKind::PrimOp { name, args, .. } if name.ends_with(".shl") || name.ends_with(".mul") => {
                args.len() == 2
                    && (var_in(&args[0], &local) && !var_in(&args[1], &dep) || var_in(&args[1], &local) && !var_in(&args[0], &dep))
            }
            NodeKind::PrimOp { name, args, .. } if name.ends_with(".add") => {
                args.iter().filter(|a| var_in(a, &strided)).count() == 1
                    && !args.iter().any(|a| var_in(a, &dep) && !var_in(a, &strided))
            }
            NodeKind::Cast { value, .. } => var_in(value, &strided),
            _ => false,
        };
        if keeps {
            local.extend(node.bindings.iter().cloned());
        } else if strides {
            strided.extend(node.bindings.iter().cloned());
        }
    }
    let term: Vec<&Expr> = terminator_exprs(&reg.term);
    check(&term, &dep, &local, &strided, &vecinas) && found || anidada
}

/// Literal `double` (solo CUDA): la representación más corta que da el mismo `f64`.
fn double_lit(v: f64) -> String {
    if v.is_nan() {
        "static_cast<double>(NAN)".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "static_cast<double>(INFINITY)".to_string() } else { "(-static_cast<double>(INFINITY))".to_string() }
    } else {
        format!("{v:?}")
    }
}

fn msl_float_lit(v: f32) -> String {
    if v.is_nan() {
        "NAN".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "INFINITY".to_string() } else { "(-INFINITY)".to_string() }
    } else {
        // `{:?}` produce la representación decimal más corta que reproduce el mismo `f32`.
        format!("{v:?}f")
    }
}

// ---------------------------------------------------------------------------
// Cuerpo de un kernel
// ---------------------------------------------------------------------------

/// Vueltas seguidas de un `fold` corto que hace cada hilo de un warp que suma una fila entera, en el mismo
/// orden: pide todas esas lecturas antes de esperar a la primera. Mismos bits. Solo si lee seguido (ver
/// [`lee_seguido`]). En el M4, la norma de 6.656 elementos sale 1,9× más rápida con 8; en una L4,
/// 1,3×. `OSIR_GPU_DESENROLLA=U` lo cambia.
fn desenrolla() -> u32 {
    let pide = std::env::var("OSIR_GPU_DESENROLLA").ok().and_then(|u| u.parse().ok()).filter(|u| (1..=32).contains(u));
    pide.unwrap_or(8)
}

/// El cuerpo de un `fold` es corto y sus lecturas van seguidas: cada posición es el índice `idx` más algo que
/// no depende de él. Saltando de fila en fila, como en `b[l*n + j]`, desenrollar no gana en el M4.
fn lee_seguido(m: &Module, body: RegionId, idx: &str) -> bool {
    let nodos = &m.region(body).nodes;
    // Los enteros que son `idx` más una constante, y los demás nombres del cuerpo.
    let (mut seguidos, mut otros) = (vec![idx], Vec::new());
    let mut cuantos = nodos.len();
    let bien = |e: &Expr, seguidos: &[&str], otros: &[&str]| match e {
        Expr::Index(_, i) => match &**i {
            Expr::Var(v) => seguidos.contains(&v.as_str()) || !otros.contains(&v.as_str()),
            Expr::Lit(..) => true,
            _ => false,
        },
        _ => true,
    };
    for n in nodos {
        let n = m.node(*n);
        let (args, suma): (&[Expr], bool) = match &n.kind {
            NodeKind::PrimOp { name, args, .. } => (args, name.starts_with(['u', 'i']) && name.ends_with(".add")),
            NodeKind::Cast { value, target_ty } => (std::slice::from_ref(value), matches!(target_ty, TypeExpr::Int { .. })),
            // Va en línea: cuentan también sus nodos, y no llama a nadie más.
            NodeKind::Call { callee, args, .. } => {
                let Some(f) = m.find_function(callee) else { return false };
                let suyos = &m.region(f.body).nodes;
                if suyos.iter().any(|&n| !matches!(m.node(n).kind, NodeKind::PrimOp { .. } | NodeKind::Cast { .. })) {
                    return false;
                }
                cuantos += suyos.len();
                (args, false)
            }
            _ => return false,
        };
        if !args.iter().all(|e| bien(e, &seguidos, &otros)) {
            return false;
        }
        let hay = |de: &[&str]| args.iter().filter(|e| matches!(e, Expr::Var(v) if de.contains(&v.as_str()))).count();
        let destino = if suma && hay(&seguidos) == 1 && hay(&otros) == 0 { &mut seguidos } else { &mut otros };
        destino.extend(n.bindings.iter().map(String::as_str));
    }
    cuantos <= 12
}

/// Cómo se reparte un `fold` cuando cada salida la calculan pocos hilos: `s` partes, una por hilo, en
/// bloques alternos de `u` vueltas.
#[derive(Clone, Copy)]
struct Partes {
    u: u32,
    s: u32,
}

impl Partes {
    /// La primera vuelta de `parte` en `[sv, ev)`; el bloque siguiente empieza `s·u` después. A qué parte
    /// va cada vuelta no depende de `ev`: con ceros al final, como los tokens tapados de una atención
    /// por bloques, salen los mismos bits. Con tramos seguidos el corte se movía.
    fn primera(self, sv: &str, parte: &str) -> String {
        if self.s == 1 { format!("(ulong)({sv})") } else { format!("(ulong)({sv}) + (ulong)({parte}) * {}ul", self.u) }
    }

    /// Vueltas entre el principio de un bloque y el del siguiente de la misma parte.
    fn paso(self) -> u32 {
        self.u * self.s
    }
}

struct KernelBuilder<'a> {
    ranged: bool,
    m: &'a Module,
    fn_name: String,
    at: Option<Span>,
    /// Salida de spans, legible solo entre lo y pos.
    window: Option<String>,
    /// El primer buffer del mapa ya lleva la parte sm del contenedor.
    implicit_sm: Option<String>,
    outer: &'a HashMap<String, TypeExpr>,
    records: &'a RefCell<BTreeSet<String>>,
    /// Variable OSIR -> (expresión MSL, tipo).
    locals: HashMap<String, (String, TypeExpr)>,
    /// Capturas del entorno exterior: (nombre OSIR, nombre MSL, tipo).
    captures: Vec<(String, String, TypeExpr)>,
    /// Slices leídos con `a[i]`: (nombre OSIR, nombre MSL, tipo del elemento).
    slices: Vec<(String, String, TypeExpr)>,
    /// Slices `atomic(relaxed)` (nombre MSL -> `atomic_int`/`atomic_uint`): se leen con
    /// `atomic_load_explicit`.
    atomic_slices: HashMap<String, &'static str>,
    /// La entrada del bucle (`in_buf`) es un slice `atomic(relaxed)`.
    in_atomic: Option<&'static str>,
    /// Hay alguna operación que puede atrapar.
    traps: bool,
    /// Contadores `--count` usados dentro del kernel.
    gpu_counts: GpuCountSpec,
    /// Hay alguna operación `f32` que marca `sub` (subnormales).
    subn: bool,
    /// Alguna `osir_fma_e` lleva el mínimo de sus factores en `osir_menor`.
    menor: bool,
    /// Se usa el cero opaco `osir_z`.
    opaque: bool,
    /// Productos `f32` con licencia para contraerse en `fma` (`reassoc`/`approx`), y sumas de
    /// ellos: la expresión emitida -> los factores de cada producto, y luego el temporal -> lo
    /// mismo. Una suma de varios solo está si nadie más la lee: se puede volver a escribir.
    contractible: HashMap<String, Vec<(String, String)>>,
    muls: HashMap<String, Vec<(String, String)>>,
    /// Pasos intermedios de una cadena de `fma`: si la cadena se vuelve a escribir, sobran.
    pasos: HashSet<String>,
    /// Metal: valores `f32` que salen de convertir un entero.
    enteros: HashSet<String>,
    /// Metal: valores `f32` que salen de ensanchar un `half` (sin `osir_z`); solo se
    /// opacan al entrar en operaciones que el compilador Metal puede estrechar a `half`
    /// (`div`, `rem`, `sqrt`, `exp`, `log`, `pow`, o vuelta a `f16`).
    de_half: HashSet<String>,
    /// Metal: acumuladores de `fold` que solo pueden valer múltiplos de 2^-126, y si alguna `fma` ya
    /// lo ha aprovechado (`osir_fma_e` en [`f32_prelude`]).
    multiplos: HashMap<String, bool>,
    /// Los valores de la región en curso que se leen una sola vez, y los de cada región vista.
    unicas: Rc<HashSet<String>>,
    unicas_de: HashMap<RegionId, Rc<HashSet<String>>>,
    lines: Vec<String>,
    depth: usize,
    next: u32,
    /// CUDA: profundidad del cuerpo de un `par_for` por filas. Un `fold` reordenable a esa
    /// profundidad se reparte entre los 32 hilos de un warp (`osir_lane`).
    lane_depth: Option<usize>,
    /// Ese `fold` se reparte entre pocos hilos (ver [`Partes`]). Elemento a elemento, un solo hilo hace
    /// las partes una tras otra y las suma en el mismo orden.
    partes: Option<Partes>,
    /// Vueltas que se desenrollan de un `fold` corto repartido entre los 32 hilos (ver [`desenrolla`]).
    vueltas: u32,
    /// Algún `fold` se repartió entre carriles.
    lanes: bool,
    /// Metal, una fila por grupo de 256 hilos en el reparto dinámico (`u64`).
    wide: bool,
    /// Metal, una fila por grupo de 256 hilos para una sola suma `f32` de un único slice en `*_ancho`.
    wide_f32: bool,
    /// Profundidad de llamadas metidas en línea: dentro, un nombre que no es local es un
    /// error (la función llamada no ve las variables de quien la llama).
    inline_depth: u32,
    /// CUDA, productos con Tensor Cores: los `fold` que ya están calculados, y la expresión con su valor.
    dados: HashMap<NodeId, String>,
    /// CUDA, productos con Tensor Cores ([`coop`]): las lecturas ya hechas. No se puede hacer ninguna otra.
    leidos: Option<coop::Leidos>,
    /// Metal, teselas sin bucles ([`tesela`]): lecturas independientes de la fila ya hechas antes del bucle.
    preleidos: HashMap<(String, String), (String, TypeExpr)>,
    /// Versión rápida de un `fold` en construcción (ver [`Spec`]).
    spec: Option<Spec>,
    /// Teselas: temporal ya escrito de cada `(tipo, expresión)`, para no repetir lo que
    /// comparten sus elementos (`metal/tesela.rs`).
    vistos: Option<HashMap<(String, String), String>>,
    /// Alguna lectura de la versión rápida se queda con su comprobación.
    sin_cota: bool,
    /// El mínimo y el máximo de dos f32 en una instrucción, que da el NaN igual (`metal/coop/filas.rs`: pide sm_80).
    nan_en_uno: bool,
    /// Los `fold`, solo con la versión que lo comprueba todo.
    una_version: bool,
    /// El kernel es de un `par_blocks`.
    bloques: Option<bloques::Bloques>,
    /// Metal: comprobar una sola vez al leer cada `f32` (y capturas) en lugar de en cada operación.
    mira_entradas: bool,
    /// Dónde se apunta lo que la GPU no admite, si no hay que parar ([`limites`]).
    limites: Option<&'a RefCell<Limites>>,
    /// La función metida en línea que se está traduciendo.
    dentro_de: Option<String>,
    /// El nodo que va detrás del que se está traduciendo, en su región.
    sigue: Option<NodeId>,
}

/// Versión de un `fold` sin comprobaciones de límites. Mientras se genera el cuerpo, cada
/// temporal entero sin signo lleva cotas `[lo, hi]` escritas como expresiones C de valores
/// de antes del bucle (aritmética de intervalos). Un acceso `s[i]` cuyo índice tiene cota
/// se lee sin comprobar y deja la condición `hi < len(s)`; cada operación cuyo resultado
/// podría dar la vuelta deja la condición que lo descarta. A la entrada del bucle, si se
/// cumplen todas, corre esta versión; si no, la de siempre, que atrapa igual que antes.
/// Las dos dan los mismos resultados cuando las condiciones se cumplen: solo cambia que
/// no se comprueba lo que ya se sabe.
struct Spec {
    /// Temporales `tK` con `K > desde`: definidos dentro del bucle (no son invariantes).
    desde: u32,
    /// Como `desde`, pero solo para `restos` (en `tesela_de_metal`, permite usar temporales
    /// calculados antes del `for` sin meterlos en `guardas`).
    desde_resto: u32,
    /// Cotas de los temporales de dentro: nombre C -> (lo, hi), expresiones `ulong`.
    cotas: HashMap<String, (String, String)>,
    /// Condiciones para la versión rápida, en orden (se evalúan con `&&`).
    guardas: Vec<String>,
    /// Accesos que la versión rápida lee sin comprobar.
    accesos: usize,
    /// Temporales de dentro que son otro más una constante: nombre C -> (raíz, constante).
    sumas: HashMap<String, (String, u64)>,
    /// La primera suma de cada par de raíces -> (ella, sus constantes): las siguientes son ella
    /// más una constante.
    pares: HashMap<(String, String), (String, u64)>,
    /// Resto de los temporales de dentro: `v ≡ expr (mod m)` en todas las vueltas, con `expr`
    /// de valores de antes del bucle y `m` potencia de dos; `m = 0` si `v` es `expr`.
    restos: HashMap<String, (String, u64)>,
    /// Lecturas sin comprobar, para juntar las que son seguidas (ver [`lecturas_de_4`]).
    lecturas: Vec<Lectura>,
}

impl Spec {
    fn new(desde: u32) -> Self {
        Spec {
            desde,
            desde_resto: desde,
            cotas: HashMap::new(),
            guardas: Vec::new(),
            accesos: 0,
            sumas: HashMap::new(),
            pares: HashMap::new(),
            restos: HashMap::new(),
            lecturas: Vec::new(),
        }
    }
}

/// `const et var = buf[raiz + c];` en la línea `linea` de la versión rápida.
struct Lectura {
    linea: usize,
    buf: String,
    raiz: String,
    c: u64,
    var: String,
    et: String,
}

/// Junta las lecturas seguidas `s[r + 4q] ... s[r + 4q + 3]` de elementos de 4 bytes, u ocho de
/// `half`, en una sola de 16 (`ld.global.v4`): cada hilo de un warp hace una petición a la caché en vez de cuatro. Da
/// las líneas nuevas y la condición de alineación, que se comprueba una vez antes del bucle, o
/// `None` si no hay nada que juntar. Los índices ya se sabe que caen dentro, y el bucle no
/// escribe en lo que lee: adelantar una lectura no cambia nada.
fn lecturas_de_4(lines: &[String], spec: &Spec) -> Option<(Vec<String>, String)> {
    let sangria = |l: &str| l.bytes().take_while(|&b| b == b'\t').count();
    let mut grupos: Vec<(&str, &str, u64, Vec<Option<&Lectura>>)> = Vec::new();
    for l in &spec.lecturas {
        let por = match l.et.as_str() {
            "float" | "uint" | "int" => 4,
            "half" => 8,
            _ => continue,
        };
        let q = l.c / por;
        let i = match grupos.iter().position(|g| g.0 == l.buf && g.1 == l.raiz && g.2 == q) {
            Some(i) => i,
            None => {
                grupos.push((&l.buf, &l.raiz, q, vec![None; por as usize]));
                grupos.len() - 1
            }
        };
        grupos[i].3[(l.c % por) as usize].get_or_insert(l);
    }
    let mut out = lines.to_vec();
    let mut antes: Vec<(usize, String)> = Vec::new();
    let mut conds: Vec<String> = Vec::new();
    for (n, (buf, raiz, q, ls)) in grupos.iter().enumerate() {
        let Some(ls) = ls.iter().copied().collect::<Option<Vec<_>>>() else { continue };
        let por = ls.len() as u64;
        let Some((r, m)) = spec.restos.get(*raiz) else { continue };
        if m % por != 0 {
            continue;
        }
        let (ini, fin) = (ls.iter().map(|l| l.linea).min().unwrap(), ls.iter().map(|l| l.linea).max().unwrap());
        // Las cuatro en el mismo bloque, sin que se cierre entre la primera y la última.
        let s = sangria(&lines[ini]);
        if ls.iter().any(|l| sangria(&lines[l.linea]) != s) || lines[ini..=fin].iter().any(|l| sangria(l) < s) {
            continue;
        }
        let tabs = "\t".repeat(s);
        antes.push((ini, format!("{tabs}const auto osir_l{n} = osir_lee{por}({buf} + ({raiz} + {}ul));", por * q)));
        for (i, l) in ls.iter().enumerate() {
            let valor = if por == 4 {
                format!("osir_l{n}.{}", ["x", "y", "z", "w"][i])
            } else {
                // Dos `half` en cada palabra, el primero en la mitad baja.
                format!("osir_hbits((ushort)(osir_l{n}.{} >> {}u))", ["x", "y", "z", "w"][i / 2], 16 * (i % 2))
            };
            out[l.linea] = format!("{tabs}const {} {} = {valor};", l.et, l.var);
        }
        let ptr_cast = if cuda() { format!("(ulong)({buf})") } else { format!("(ulong)(const device void*)({buf})") };
        let cond = format!("(({ptr_cast} + {}ul * ({r})) & 15ul) == 0ul", 16 / por);
        if !conds.contains(&cond) {
            conds.push(cond);
        }
    }
    if antes.is_empty() {
        return None;
    }
    antes.sort_by_key(|x| std::cmp::Reverse(x.0));
    for (i, l) in antes {
        out.insert(i, l);
    }
    // Al sustituir `buf[idx]` por `osir_l{n}.*`, los temporales enteros de índice
    // pueden quedar sin leer solo en la rama vectorizada (y Metal usa `-Wall -Werror`).
    loop {
        let mut quitada = false;
        let mut i = out.len();
        while i > 0 {
            i -= 1;
            let trimmed = out[i].trim();
            let Some(rest) = trimmed.strip_prefix("const ").and_then(|s| s.strip_suffix(';')) else { continue };
            let Some((ty, rest)) = rest.split_once(' ') else { continue };
            if !matches!(ty, "uint" | "ulong" | "int" | "long") {
                continue;
            }
            let Some((var, rhs)) = rest.split_once('=') else { continue };
            let (var, rhs) = (var.trim(), rhs.trim());
            if rhs.starts_with('=') {
                continue;
            }
            if !var.strip_prefix('t').is_some_and(|k| !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit())) {
                continue;
            }
            if rhs.contains("sub") || rhs.contains("atomic_") || rhs.contains("trap") || rhs.contains("osir_lee") || rhs.contains("osir_shfl") {
                continue;
            }
            let usado = out.iter().enumerate().any(|(j, l)| j != i && l.split(|c: char| !is_ident(c)).any(|w| w == var));
            if !usado {
                out.remove(i);
                quitada = true;
            }
        }
        if !quitada {
            break;
        }
    }
    Some((out, conds.join(" && ")))
}

/// Una expresión de cota es demasiado larga para repetirla en la guarda.
const COTA_MAX: usize = 1500;

/// Identificadores `tK` de una expresión C.
fn temporales(e: &str) -> impl Iterator<Item = u32> + '_ {
    e.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter_map(|w| w.strip_prefix('t').and_then(|k| k.parse::<u32>().ok()))
}

fn umin(a: &str, b: &str) -> String {
    format!("(({a}) < ({b}) ? ({a}) : ({b}))")
}

fn umax(a: &str, b: &str) -> String {
    format!("(({a}) > ({b}) ? ({a}) : ({b}))")
}

impl<'a> KernelBuilder<'a> {
    fn new(
        m: &'a Module,
        fn_name: &str,
        outer: &'a HashMap<String, TypeExpr>,
        records: &'a RefCell<BTreeSet<String>>,
    ) -> Self {
        Self {
            m,
            ranged: false,
            fn_name: fn_name.to_string(),
            at: None,
            window: None,
            implicit_sm: None,
            outer,
            records,
            locals: HashMap::new(),
            captures: Vec::new(),
            slices: Vec::new(),
            atomic_slices: HashMap::new(),
            in_atomic: None,
            traps: false,
            gpu_counts: GpuCountSpec::default(),
            subn: false,
            opaque: false,
            menor: false,
            contractible: HashMap::new(),
            muls: HashMap::new(),
            pasos: HashSet::new(),
            enteros: HashSet::new(),
            de_half: HashSet::new(),
            multiplos: HashMap::new(),
            unicas: Rc::default(),
            unicas_de: HashMap::new(),
            lines: Vec::new(),
            depth: 0,
            next: 0,
            lane_depth: None,
            partes: None,
            vueltas: 1,
            lanes: false,
            wide: false,
            wide_f32: false,
            inline_depth: 0,
            dados: HashMap::new(),
            leidos: None,
            preleidos: HashMap::new(),
            spec: None,
            vistos: None,
            sin_cota: false,
            nan_en_uno: false,
            una_version: false,
            bloques: None,
            mira_entradas: false,
            limites: None,
            dentro_de: None,
            sigue: None,
        }
    }

    /// Cota `[lo, hi]` de un valor entero sin signo `v` de tipo `t` en la versión rápida:
    /// la suya si se calculó, el propio valor si es de antes del bucle, o ninguna.
    fn cota(&self, v: &str, t: &TypeExpr) -> Option<(String, String)> {
        let sp = self.spec.as_ref()?;
        if !matches!(t, TypeExpr::Int { signed: false, .. }) {
            return None;
        }
        if let Some(c) = sp.cotas.get(v) {
            return Some(c.clone());
        }
        if temporales(v).any(|k| k > sp.desde) {
            return None;
        }
        let e = format!("((ulong)({v}))");
        Some((e.clone(), e))
    }

    /// Apunta la cota de un temporal nuevo (si cabe en la guarda).
    fn pon_cota(&mut self, v: &str, lo: String, hi: String) {
        if let Some(sp) = self.spec.as_mut()
            && lo.len() <= COTA_MAX
            && hi.len() <= COTA_MAX
        {
            sp.cotas.insert(v.to_string(), (lo, hi));
        }
    }

    /// Resto de `v` (ver [`Spec::restos`]): el apuntado, o él mismo si es de antes del bucle.
    fn resto(&self, v: &str) -> Option<(String, u64)> {
        let sp = self.spec.as_ref()?;
        if let Some(r) = sp.restos.get(v) {
            return Some(r.clone());
        }
        (!temporales(v).any(|k| k > sp.desde_resto)).then(|| (format!("((ulong)({v}))"), 0))
    }

    /// Apunta la suma de una constante y el resto del resultado `r` de una primitiva entera cuya
    /// cota ya se conoce: la guarda descarta que dé la vuelta.
    fn resto_primop(&mut self, r: &str, op: &str, args: &[Expr], vs: &[String]) {
        let ([a, b], [va, vb]) = (args, vs) else { return };
        let lit = |e: &Expr| match e {
            Expr::Lit(Literal::UInt(c), _) => Some(*c),
            _ => None,
        };
        if op == "add"
            && let Some((v, c)) = lit(b).map(|c| (va, c)).or_else(|| lit(a).map(|c| (vb, c)))
            && let Some(sp) = self.spec.as_mut()
        {
            let (raiz, c0) = sp.sumas.get(v).cloned().unwrap_or((v.clone(), 0));
            if let Some(c) = c0.checked_add(c) {
                sp.sumas.insert(r.to_string(), (raiz, c));
            }
        } else if op == "add"
            && let Some(sp) = self.spec.as_mut()
        {
            let raiz = |v: &String| sp.sumas.get(v).cloned().unwrap_or((v.clone(), 0));
            let ((ra, ca), (rb, cb)) = (raiz(va), raiz(vb));
            if let Some(c) = ca.checked_add(cb) {
                let (primera, c0) = sp.pares.entry((ra, rb)).or_insert_with(|| (r.to_string(), c)).clone();
                if primera != r && c >= c0 {
                    sp.sumas.insert(r.to_string(), (primera, c - c0));
                }
            }
        }
        let (Some((ea, ma)), Some((eb, mb))) = (self.resto(va), self.resto(vb)) else { return };
        // El máximo común divisor de dos potencias de dos, con 0 = «exacto».
        let mcd = if ma == 0 || (mb != 0 && mb < ma) { mb } else { ma };
        let (e, m) = match op {
            "add" => (format!("({ea} + {eb})"), mcd),
            "sub" => (format!("({ea} - {eb})"), mcd),
            "mul" => {
                // Por una constante, el módulo crece con su mayor factor potencia de dos.
                let factor = u64::isolate_lowest_one;
                let m = match (lit(a), lit(b)) {
                    (_, Some(c)) => ma.saturating_mul(factor(c)),
                    (Some(c), _) => mb.saturating_mul(factor(c)),
                    _ => mcd,
                };
                (format!("({ea} * {eb})"), m)
            }
            "shl" => match lit(b) {
                Some(c) if c < 32 => (format!("({ea} << {c}ul)"), ma << c),
                _ => return,
            },
            _ => return,
        };
        self.pon_resto(r, e, m);
    }

    fn pon_resto(&mut self, v: &str, e: String, m: u64) {
        if let Some(sp) = self.spec.as_mut()
            && e.len() <= COTA_MAX
            && m <= 1 << 32
        {
            sp.restos.insert(v.to_string(), (e, m));
        }
    }

    fn guarda(&mut self, g: String) {
        let varias = self.vueltas > 1;
        if let Some(sp) = self.spec.as_mut().filter(|sp| !varias || !sp.guardas.contains(&g)) {
            sp.guardas.push(g);
        }
    }

    /// Cota del resultado `r` de la primitiva entera sin signo `name` sobre `args`.
    fn cota_primop(&mut self, r: &str, name: &str, args: &[Expr]) {
        if self.spec.is_none() {
            return;
        }
        let Some((prefix, op)) = name.split_once('.') else { return };
        let Some(TypeExpr::Int { signed: false, width, .. }) = prefix_type(prefix) else { return };
        let w = int_bits(width);
        let t = TypeExpr::Int { signed: false, width, sem: IntSem::Wrap };
        let (mut cs, mut vs) = (Vec::new(), Vec::new());
        for a in args {
            if !matches!(a, Expr::Var(_) | Expr::Lit(..)) {
                return;
            }
            let Ok((v, _)) = self.expr(a, Some(&t)) else { return };
            let Some(c) = self.cota(&v, &t) else { return };
            cs.push(c);
            vs.push(v);
        }
        let max = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        let maxs = format!("{max}ul");
        let lim = if w >= 64 { format!("{}ul", 1u64 << 62) } else { maxs.clone() };
        let (lo, hi, gs): (String, String, Vec<String>) = match (op, cs.as_slice()) {
            ("add", [(al, ah), (bl, bh)]) => {
                let hi = format!("({ah} + {bh})");
                let gs = if w >= 64 { vec![format!("{ah} <= {lim}"), format!("{bh} <= {lim}")] } else { vec![format!("{hi} <= {maxs}")] };
                (format!("({al} + {bl})"), hi, gs)
            }
            ("sub", [(al, ah), (bl, bh)]) => (format!("({al} - {bh})"), format!("({ah} - {bl})"), vec![format!("{al} >= {bh}")]),
            ("mul", [(al, ah), (bl, bh)]) => {
                let hi = format!("({ah} * {bh})");
                let mut gs = vec![format!("{ah} <= 4294967295ul"), format!("{bh} <= 4294967295ul")];
                if w < 64 {
                    gs.push(format!("{hi} <= {maxs}"));
                }
                (format!("({al} * {bl})"), hi, gs)
            }
            ("shl", [(al, ah), (bl, bh)]) => (
                format!("({al} << {bl})"),
                format!("({ah} << {bh})"),
                vec![format!("{bh} < {w}ul"), format!("{ah} <= ({maxs} >> {bh})")],
            ),
            ("shr", [(al, ah), (bl, bh)]) => {
                (format!("({al} >> {bh})"), format!("({ah} >> {bl})"), vec![format!("{bh} < {w}ul")])
            }
            ("and", [(_, ah), (_, bh)]) => ("0ul".into(), umin(ah, bh), vec![]),
            ("or", [(al, ah), (bl, bh)]) => {
                let hi = format!("({ah} + {bh})");
                let gs = if w >= 64 { vec![format!("{ah} <= {lim}"), format!("{bh} <= {lim}")] } else { vec![] };
                (umax(al, bl), umin(&hi, &maxs), gs)
            }
            ("xor", [(_, ah), (_, bh)]) => {
                let hi = format!("({ah} + {bh})");
                let gs = if w >= 64 { vec![format!("{ah} <= {lim}"), format!("{bh} <= {lim}")] } else { vec![] };
                ("0ul".into(), umin(&hi, &maxs), gs)
            }
            ("div", [(al, ah), (bl, bh)]) => (format!("({al} / {bh})"), format!("({ah} / {bl})"), vec![format!("{bl} > 0ul")]),
            ("rem", [(_, ah), (bl, bh)]) => ("0ul".into(), umin(ah, &format!("({bh} - 1ul)")), vec![format!("{bl} > 0ul")]),
            ("min", [(al, ah), (bl, bh)]) => (umin(al, bl), umin(ah, bh), vec![]),
            ("max", [(al, ah), (bl, bh)]) => (umax(al, bl), umax(ah, bh), vec![]),
            _ => return,
        };
        if lo.len() > COTA_MAX || hi.len() > COTA_MAX || gs.iter().any(|g| g.len() > COTA_MAX) {
            return;
        }
        for g in gs {
            self.guarda(g);
        }
        self.pon_cota(r, lo, hi);
        self.resto_primop(r, op, args, &vs);
    }

    fn err(&self, msg: impl Into<String>) -> LowerError {
        LowerError { function: self.dentro_de.as_ref().unwrap_or(&self.fn_name).clone(), message: msg.into(), at: self.at }
    }

    fn ty(&self, t: &TypeExpr) -> MResult<String> {
        msl_ty(self.m, t, self.records).map_err(|m| self.err(m))
    }

    fn ind(&self) -> String {
        "\t".repeat(2 + self.depth)
    }

    fn push(&mut self, s: impl AsRef<str>) {
        let l = format!("{}{}", self.ind(), s.as_ref());
        self.lines.push(l);
    }

    fn fresh(&mut self) -> String {
        self.next += 1;
        format!("t{}", self.next)
    }

    /// `const T tN = e;` y devuelve `tN`.
    fn tmp(&mut self, t: &str, e: impl AsRef<str>) -> String {
        // Una suma de productos que se puede volver a escribir no comparte temporal con otra igual
        // que no: en la tesela saldrían otras cuentas que elemento a elemento.
        let cadena = self.contractible.get(e.as_ref()).is_some_and(|l| l.len() > 1);
        let clave = self.vistos.is_some().then(|| (format!("{t}{}", if cadena { " +" } else { "" }), e.as_ref().to_string()));
        if let (Some(v), Some(c)) = (&self.vistos, &clave)
            && let Some(n) = v.get(c)
        {
            self.contractible.remove(e.as_ref());
            return n.clone();
        }
        let n = self.fresh();
        if let Some(f) = self.contractible.remove(e.as_ref()) {
            self.muls.insert(n.clone(), f);
        }
        if self.enteros.contains(e.as_ref()) {
            self.enteros.insert(n.clone());
        }
        if self.de_half.contains(e.as_ref()) {
            self.de_half.insert(n.clone());
        }
        if let (Some(v), Some(c)) = (&mut self.vistos, clave) {
            v.insert(c, n.clone());
        }
        if let Some(b) = &mut self.bloques {
            b.hereda(e.as_ref(), &n);
        }
        self.push(format!("const {t} {n} = {};", e.as_ref()));
        n
    }

    /// Llamada a una operación `f32` de [`f32_prelude`] (marca `sub`).
    fn f32_call(&mut self, f: &str, args: &[&str]) -> String {
        if cuda() {
            // CUDA hace IEEE con subnormales: la operación tal cual.
            return match (f, args) {
                ("add" | "sub" | "mul" | "div", [a, b]) => format!("({a} {} {b})", arith_sym(f)),
                ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [a, b]) => format!("({a} {} {b})", cmp_sym(f)),
                ("rem", [a, b]) => format!("fmod({a}, {b})"),
                ("min" | "max", [a, b]) if self.nan_en_uno => format!("osir_{f}1({a}, {b})"),
                ("min", [a, b]) => fmin_expr(a, b, false),
                ("max", [a, b]) => fmin_expr(a, b, true),
                _ => format!("{f}({})", args.join(", ")),
            };
        }
        self.subn = true;
        self.traps = true;
        if self.va_en_registros() {
            return self.f32_en_registros(f, args);
        }
        if self.usa_nops() {
            // Los operandos ya se miraron al leerlos.
            return match (f, args) {
                ("add" | "sub" | "mul" | "div" | "fma", _) => format!("osir_n{f}({}, sub)", args.join(", ")),
                ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [a, b]) => format!("({a} {} {b})", cmp_sym(f)),
                ("min", [a, b]) => fmin_expr(a, b, false),
                ("max", [a, b]) => fmin_expr(a, b, true),
                // Evita que Metal estreche `precise::sqrt(float(h))` a `half`.
                ("sqrt", [a]) => format!("precise::sqrt({})", self.opaque(a, "float")),
                ("floor" | "ceil", [a]) => format!("{f}({a})"),
                _ => format!("osir_{f}({}, sub)", args.join(", ")),
            };
        }
        if f == "sqrt"
            && let [a] = args
        {
            // Evita que Metal estreche `sqrt(float(h))` a `half` incluso si el cast no llevó `osir_z`.
            let ao = self.opaque(a, "float");
            return format!("osir_sqrt({ao}, sub)");
        }
        format!("osir_{f}({}, sub)", args.join(", "))
    }

    /// `v | osir_z` con el tipo de `v` (`float` o `half`): el mismo valor, pero el
    /// compilador Metal ya no sabe nada de él.
    fn opaque(&mut self, v: &str, t: &str) -> String {
        if cuda() {
            return v.to_string();
        }
        self.opaque = true;
        match t {
            "half" => format!("as_type<half>(static_cast<ushort>(as_type<ushort>({v}) | static_cast<ushort>(osir_z)))"),
            _ => format!("as_type<float>(as_type<uint>({v}) | osir_z)"),
        }
    }

    /// `v | osir_z` solo cuando la semántica pide IEEE 754 estricto.
    fn opaque_if(&mut self, strict: bool, v: &str, t: &str) -> String {
        if strict { self.opaque(v, t) } else { v.to_string() }
    }

    /// `v | osir_z` para un entero de tipo `t`: el mismo valor, pero opaco para el
    /// compilador Metal.
    fn opaque_int(&mut self, v: &str, t: &str) -> String {
        if cuda() {
            return v.to_string();
        }
        self.opaque = true;
        if matches!(t, "long" | "ulong") {
            // `osir_z` tiene 32 bits: también en la mitad alta.
            return format!("({v} | static_cast<{t}>(as_type<ulong>(uint2(osir_z))))");
        }
        format!("({v} | static_cast<{t}>(osir_z))")
    }

    /// Lo que va al principio del kernel (`sub`, `osir_z`) y el aviso de `sub` al host
    /// al final.
    fn subn_wrap(&self, indent: &str) -> (String, String) {
        let mut pro = String::new();
        let mut epi = String::new();
        if !self.gpu_counts.values.is_empty() {
            let _ = writeln!(pro, "{indent}const uint osir_gcnt_vbase = {}u;", self.gpu_counts.steps.len());
        }
        if !self.gpu_counts.pairs.is_empty() {
            let _ = writeln!(pro, "{indent}const uint osir_gcnt_pbase = {}u;", self.gpu_counts.steps.len() + self.gpu_counts.values.len() * POR_VALOR);
        }
        if self.opaque {
            let _ = writeln!(pro, "{indent}volatile uint osir_zv = 0u;");
            let _ = writeln!(pro, "{indent}const uint osir_z = osir_zv;");
        }
        if self.subn {
            let _ = writeln!(pro, "{indent}uint sub = 0u;");
            if self.menor {
                let _ = writeln!(pro, "{indent}uint osir_menor = 0xffffffffu;");
                let _ = writeln!(epi, "{indent}sub = sub | uint(osir_menor < 0x0c000000u - 1u);");
            }
            let _ = writeln!(
                epi,
                "{indent}if (sub != 0u) {{ atomic_fetch_or_explicit(trap, {GPU_FALLBACK_SUBNORMAL}u, memory_order_relaxed); }}"
            );
        }
        (pro, epi)
    }

    /// Los argumentos `f32` del kernel que salen de fuera del bucle, con su nombre en MSL.
    fn capturas_f32(&self) -> HashSet<String> {
        self.captures.iter().filter(|(_, _, t)| is_f32(t)).map(|(_, msl, _)| msl.clone()).collect()
    }

    /// El cuerpo de un `par_for`. Si tiene `fma` dentro de un bucle y repetirlo no se nota, va dos veces:
    /// la primera solo mira si hay duda, y cuesta menos que la comprobación entera ([`granos`]); si la
    /// hay, la segunda hace la fila otra vez con la exacta, que manda menos a la CPU. Se puede repetir si lo
    /// único que escribe es su elemento de la salida, y nadie espera a nadie.
    fn dos_vueltas(&self, bufs: &[MetalBuffer]) -> String {
        let cuerpo = self.lines.join("\n");
        let escritos = bufs.iter().filter(|b| matches!(b, MetalBuffer::Slice { write: true, .. })).count();
        let atomicas = cuerpo.matches("atomic_").count() - cuerpo.matches("atomic_fetch_or_explicit(trap").count();
        let ancho_f32 = self.wide_f32 && self.lanes;
        let sin_sobras = if cuda() || self.wide || ancho_f32 || !cuerpo.contains("for (") { None } else { granos::sin_sobras(&cuerpo, &self.capturas_f32()) };
        if cuda()
            || self.wide
            || !(cuerpo.contains("osir_fma(") && cuerpo.contains("for (") || sin_sobras.is_some())
            || escritos != 1
            || cuerpo.matches("out_buf").count() != 1
            || atomicas != 0
            || (!ancho_f32 && cuerpo.contains("threadgroup"))
        {
            return format!("\t{{\n{cuerpo}\n\t}}\n");
        }
        // Los hilos de un grupo SIMD (o de ocho grupos en `wide_f32`) que hacen la misma fila
        // se cruzan sumas: la repiten todos.
        let (antes, primera, mal) = match sin_sobras {
            Some((c, duda)) => ("\tuint osir_leido = 0xffffffffu;\n", c, duda),
            None => ("", cuerpo.clone(), "sub != 0u".to_string()),
        };
        if ancho_f32 {
            // La barrera sobre `osir_dudas` garantiza que los ocho grupos SIMD ya leyeron
            // `osir_partial` de la primera pasada antes de entrar en la segunda.
            return format!(
                "{antes}\t{{\n{}\n\t}}\n\
                 \tconst uint osir_duda_sg = simd_any({mal}) ? 1u : 0u;\n\
                 \tif ((osir_lane & 31u) == 0u) osir_dudas[osir_lane / 32u] = osir_duda_sg;\n\
                 \tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 \tconst bool osir_hay_duda = (osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3] | osir_dudas[4] | osir_dudas[5] | osir_dudas[6] | osir_dudas[7]) != 0u;\n\
                 \tif (osir_hay_duda) {{ // otra vez, con la comprobación exacta\n\t\tsub = 0u;\n{}\n\t}}\n",
                primera.replace("osir_fma(", "osir_fma_d("),
                cuerpo.replace("osir_fma(", "osir_fma_x("),
            );
        }
        let duda = if self.lanes { format!("simd_any({mal})") } else { mal };
        format!(
            "{antes}\t{{\n{}\n\t}}\n\tif ({duda}) {{ // otra vez, con la comprobación exacta\n\t\tsub = 0u;\n{}\n\t}}\n",
            primera.replace("osir_fma(", "osir_fma_d("),
            cuerpo.replace("osir_fma(", "osir_fma_x("),
        )
    }

    fn trap_if(&mut self, cond: &str, code: u32) {
        self.traps = true;
        if self.va_en_registros() {
            return self.push(format!("if ({cond}) {{ sub = 1u; }}"));
        }
        // Los hilos de spans son independientes. Una trampa no debe copiar el tramo.
        let stop = if self.window.is_some() { " return;" } else { "" };
        self.push(format!("if ({cond}) {{ atomic_fetch_or_explicit(trap, {code}u, memory_order_relaxed);{stop} }}"));
    }

    /// `(void)tN;` tras cada temporal que nadie lee (el compilador Metal se usa con
    /// `-Wall -Werror`). Va justo después de su declaración, dentro de su ámbito.
    fn finish(&mut self) {
        // Un producto o un paso contraído en una `fma`: su `sub` ya lo cubre la `fma`. Al borrarlo
        // pueden quedar sin leer los que usaba.
        let mut unused = self.sin_leer();
        while unused.iter().any(|(_, n)| self.muls.contains_key(n) || self.pasos.contains(n)) {
            for (i, name) in unused.into_iter().rev() {
                if self.muls.contains_key(&name) || self.pasos.contains(&name) {
                    self.lines.remove(i);
                }
            }
            unused = self.sin_leer();
        }
        for (i, name) in unused.into_iter().rev() {
            let ind: String = self.lines[i].chars().take_while(|c| *c == '\t').collect();
            self.lines.insert(i + 1, format!("{ind}(void){name};"));
        }
    }

    /// Las líneas que dan valor a un temporal que nadie lee, en orden.
    fn sin_leer(&self) -> Vec<(usize, String)> {
        // De cada temporal, las líneas que lo nombran si nadie lo ha leído todavía.
        let mut sin_leer: HashMap<u32, Option<Vec<usize>>> = HashMap::new();
        for (i, l) in self.lines.iter().enumerate() {
            let mut desde = 0;
            for w in l.split(|c: char| !is_ident(c)) {
                let fin = desde + w.len();
                if let Some(k) = w.strip_prefix('t').and_then(|k| k.parse::<u32>().ok()) {
                    let resto = l[fin..].trim_start();
                    let destino = resto.starts_with('=') && !resto.starts_with("==");
                    let v = sin_leer.entry(k).or_insert_with(|| Some(Vec::new()));
                    match v {
                        Some(ls) if destino => ls.push(i),
                        _ => *v = None,
                    }
                }
                desde = fin + l[fin..].chars().next().map_or(0, char::len_utf8);
            }
        }
        let mut unused: Vec<(usize, String)> =
            sin_leer.into_iter().filter_map(|(k, v)| Some((k, v?))).flat_map(|(k, v)| v.into_iter().map(move |i| (i, format!("t{k}")))).collect();
        unused.sort();
        unused
    }

    /// Declaraciones de `idx` y `elem`, solo si el cuerpo las lee.
    fn decls(&self, indent: &str, tin: Option<&str>) -> String {
        let mut s = String::new();
        if reads(&self.lines, "idx") > 0 {
            let offset = if self.ranged { "osir_base + " } else { "" };
            let _ = writeln!(s, "{indent}const ulong idx = {offset}(ulong)gid;");
        }
        if let Some(t) = tin
            && reads(&self.lines, "elem") > 0
        {
            let load = match self.in_atomic {
                Some(_) => "atomic_load_explicit(&in_buf[gid], memory_order_relaxed)".to_string(),
                None => "in_buf[gid]".to_string(),
            };
            let _ = writeln!(s, "{indent}const {t} elem = {load};");
        }
        s
    }

    /// Parámetros a partir del buffer `first`: `trap`, cada slice leído (puntero y
    /// longitud) y las capturas, en ese orden.
    fn extra_params(&self, first: usize) -> MResult<(String, Vec<MetalBuffer>)> {
        let mut s = String::new();
        let mut bufs = Vec::new();
        let mut k = first;
        if self.traps {
            let _ = writeln!(
                s,
                "\tdevice atomic_uint* trap [[buffer({k})]], // bits: 1=índice, 2=desbordamiento, 4=división por cero, 8=desplazamiento, 16=conversión (el host atrapa); 1<<31=subnormal f32 (el host repite en la CPU)"
            );
            bufs.push(MetalBuffer::Trap);
            k += 1;
        }
        if !self.gpu_counts.is_empty() {
            let _ = writeln!(s, "\tdevice atomic_uint* osir_gcnt [[buffer({k})]], // contadores --count en GPU");
            bufs.push(MetalBuffer::GpuCounts(self.gpu_counts.clone()));
            k += 1;
        }
        for (orig, msl, t) in &self.slices {
            if self.fe3(orig) {
                for (index, part) in osir_core::codec_parts("float_exp3").unwrap().iter().enumerate() {
                    if part.name == "sm" && self.implicit_sm.as_ref() == Some(orig) {
                        continue;
                    }
                    let ty = int_msl(false, int_bits(part.width));
                    let _ = writeln!(s, "\tdevice const {ty}* {msl}_{} [[buffer({k})]],", part.name);
                    bufs.push(MetalBuffer::CodecPart { name: orig.clone(), index });
                    k += 1;
                }
                let _ = writeln!(s, "\tconstant ulong& {msl}_last [[buffer({k})]],");
                let _ = writeln!(s, "\tconstant ulong& {msl}_len [[buffer({})]],", k + 1);
                bufs.extend([MetalBuffer::EscapeLast(orig.clone()), MetalBuffer::Len(orig.clone())]);
                k += 2;
                continue;
            }
            let decl = match self.atomic_slices.get(msl) {
                Some(a) => a.to_string(),
                None => format!("const {}", self.ty(t)?),
            };
            let _ = writeln!(
                s,
                "\tdevice {decl}* {msl} [[buffer({k})]], // slice `{orig}`\n\tconstant ulong& {msl}_len [[buffer({})]],",
                k + 1
            );
            bufs.push(MetalBuffer::Slice { name: orig.clone(), write: false });
            bufs.push(MetalBuffer::Len(orig.clone()));
            k += 2;
        }
        for (orig, msl, t) in &self.captures {
            let _ = writeln!(s, "\tconstant {}& {msl} [[buffer({k})]], // captura `{orig}`", self.ty(t)?);
            bufs.push(MetalBuffer::Capture(orig.clone()));
            k += 1;
        }
        if self.ranged {
            let _ = writeln!(s, "\tconstant ulong& osir_base [[buffer({k})]],");
        }
        Ok((s, bufs))
    }

    /// Como [`Self::extra_params`], para una cabecera CUDA: `(tipo, nombre, ¿escalar?)`
    /// en el mismo orden y con los mismos buffers.
    fn extra_params_cuda(&self) -> MResult<(Vec<CudaParam>, Vec<MetalBuffer>)> {
        let mut ps = Vec::new();
        let mut bufs = Vec::new();
        if self.traps {
            ps.push(("atomic_uint".to_string(), "trap".to_string(), false));
            bufs.push(MetalBuffer::Trap);
        }
        if !self.gpu_counts.is_empty() {
            ps.push(("atomic_uint".to_string(), "osir_gcnt".to_string(), false));
            bufs.push(MetalBuffer::GpuCounts(self.gpu_counts.clone()));
        }
        for (orig, msl, t) in &self.slices {
            let decl = match self.atomic_slices.get(msl) {
                Some(a) => a.to_string(),
                None => format!("const {}", self.ty(t)?),
            };
            ps.push((decl, msl.clone(), false));
            ps.push(("ulong".to_string(), format!("{msl}_len"), true));
            bufs.push(MetalBuffer::Slice { name: orig.clone(), write: false });
            bufs.push(MetalBuffer::Len(orig.clone()));
        }
        for (orig, msl, t) in &self.captures {
            ps.push((self.ty(t)?, msl.clone(), true));
            bufs.push(MetalBuffer::Capture(orig.clone()));
        }
        if self.ranged {
            ps.push(("ulong".to_string(), "osir_base".to_string(), true));
        }
        Ok((ps, bufs))
    }

    fn fe3(&self, name: &str) -> bool {
        self.m.find_function(&self.fn_name).and_then(|f| osir_core::param_codec(f, name)) == Some("float_exp3")
    }

    fn load_expr(&self, name: &str, buf: &str, i: &str) -> MResult<String> {
        if self.fe3(name) {
            if cuda() {
                return Err(self.err("float_exp3 requires Metal or CPU"));
            }
            let sm = if self.implicit_sm.as_deref() == Some(name) { "in_buf".into() } else { format!("{buf}_sm") };
            Ok(format!("osir_fe3({i}, {buf}_tab, {sm}, {buf}_p0, {buf}_p1, {buf}_p2, {buf}_gb, {buf}_sb, {buf}_esc, {buf}_last)"))
        } else if self.atomic_slices.contains_key(buf) {
            Ok(format!("atomic_load_explicit(&{buf}[{i}], memory_order_relaxed)"))
        } else {
            Ok(format!("{buf}[{i}]"))
        }
    }

    fn read_slice(&mut self, sname: &str) -> MResult<(String, TypeExpr)> {
        if let Some(b) = self.bloque(sname) {
            return Ok(b);
        }
        let (cap, elem) = match self.outer.get(sname) {
            Some(TypeExpr::Slice { cap, elem, .. }) => (*cap, (**elem).clone()),
            _ => return Err(self.err(format!("`{sname}` is not a slice"))),
        };
        self.ty(&elem)?;
        let atomic = metal_atomic_ty(cap, &elem).map_err(|e| self.err(e))?;
        let buf = match self.slices.iter().find(|(o, _, _)| o == sname) {
            Some((_, b, _)) => b.clone(),
            None => {
                let b = format!("sl{}", self.slices.len());
                self.slices.push((sname.to_string(), b.clone(), elem.clone()));
                if let Some(a) = atomic {
                    self.atomic_slices.insert(b.clone(), a);
                }
                b
            }
        };
        Ok((buf, elem))
    }

    fn expr(&mut self, e: &Expr, hint: Option<&TypeExpr>) -> MResult<(String, TypeExpr)> {
        match e {
            Expr::Var(n) => {
                if let Some(v) = self.locals.get(n) {
                    return if v.0 == SIN_VALOR { Err(self.err(CONSECUENCIA)) } else { Ok(v.clone()) };
                }
                if self.inline_depth > 0 {
                    return Err(self.err(format!("`{n}` is not defined in the called function")));
                }
                if let Some((_, msl, t)) = self.captures.iter().find(|(o, _, _)| o == n) {
                    return Ok((msl.clone(), t.clone()));
                }
                let t = self
                    .outer
                    .get(n)
                    .cloned()
                    .ok_or_else(|| self.err(format!("cannot determine the type of captured value `{n}`")))?;
                if t.is_linear() || matches!(t, TypeExpr::Slice { .. }) {
                    return Err(self.err(format!("kernel body captures non-scalar value `{n}`")));
                }
                self.ty(&t)?;
                let msl = format!("cap{}", self.captures.len());
                self.captures.push((n.clone(), msl.clone(), t.clone()));
                Ok((msl, t))
            }
            Expr::Lit(lit, ty_opt) => {
                let t = ty_opt.clone().or_else(|| hint.cloned()).unwrap_or(match lit {
                    Literal::Bool(_) => TypeExpr::Bool,
                    Literal::UInt(_) => TypeExpr::u64_wrap(),
                    Literal::Float(_) => TypeExpr::f64_ieee(),
                });
                let mt = self.ty(&t)?;
                let subnormal = |v: f32| v != 0.0 && v.abs() < f32::MIN_POSITIVE;
                if self.usa_nops() && is_f32(&t) && matches!(lit, Literal::Float(f) if subnormal(*f as f32)) {
                    return Err(self.err("a subnormal `f32` constant would be zero on this GPU"));
                }
                let s = match (lit, &t) {
                    (Literal::Bool(b), TypeExpr::Bool) => b.to_string(),
                    // `f16`: un solo redondeo desde el valor exacto, escrito por sus bits.
                    (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                        format!("as_type<half>(static_cast<ushort>(0x{:04x}))", f16_from_f64(*f))
                    }
                    (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                        format!("as_type<half>(static_cast<ushort>(0x{:04x}))", f16_from_int(false, *u as u128))
                    }
                    (Literal::Float(f), TypeExpr::Float { width: FloatWidth::F64, .. }) => double_lit(*f),
                    (Literal::UInt(u), TypeExpr::Float { width: FloatWidth::F64, .. }) => double_lit(*u as f64),
                    (Literal::Float(f), TypeExpr::Float { .. }) => msl_float_lit(*f as f32),
                    (Literal::UInt(u), TypeExpr::Float { .. }) => msl_float_lit(*u as f32),
                    (Literal::UInt(u), TypeExpr::Int { .. }) => format!("static_cast<{mt}>({u}ul)"),
                    _ => return Err(self.err(format!("literal {lit:?} cannot have type {t:?}"))),
                };
                Ok((s, t))
            }
            Expr::Index(base, idx) => {
                let Expr::Var(sname) = base.as_ref() else {
                    return Err(self.err(format!("only slice variables can be indexed in a {} kernel", gpu())));
                };
                if let Some(leidos) = &self.leidos {
                    let Expr::Var(i) = idx.as_ref() else { return Err(self.err("unexpected read")) };
                    return leidos.get(&(sname.clone(), i.clone())).cloned().ok_or_else(|| self.err("unexpected read"));
                }
                if self.window.as_deref() == Some(sname) {
                    let Some(TypeExpr::Slice { elem, .. }) = self.outer.get(sname) else { unreachable!() };
                    let et = self.ty(elem)?;
                    let (iv, _) = self.expr(idx, Some(&TypeExpr::u64_wrap()))?;
                    let i = self.tmp("ulong", format!("ulong({iv})"));
                    self.trap_if(&format!("{i} < lo || {i} >= pos"), TRAP_INDEX_OUT_OF_BOUNDS);
                    let v = self.tmp(&et, format!("({i} >= lo && {i} < pos) ? dst[{i}] : {et}()"));
                    self.entra(&v, elem);
                    return Ok((v, (**elem).clone()));
                }
                let (buf, elem) = self.read_slice(sname)?;
                if let Some(v) = self.recien_escrito(&buf, idx) {
                    return Ok((v, elem));
                }
                if self.va_en_registros() && self.bloque(sname).is_some() {
                    return self.lee_registro(&buf, &elem, idx);
                }
                let et = self.ty(&elem)?;
                let (iv, it) = self.expr(idx, Some(&TypeExpr::u64_wrap()))?;
                if !matches!(it, TypeExpr::Int { .. }) {
                    return Err(self.err("slice index must be an integer"));
                }
                if let Some(v) = self.preleidos.get(&(sname.clone(), iv.clone())) {
                    return Ok(v.clone());
                }
                // Un índice con signo negativo se vuelve enorme: también atrapa.
                let i = self.tmp("ulong", format!("static_cast<ulong>({iv})"));
                if !self.atomic_slices.contains_key(&buf) && !self.fe3(sname)
                    && let Some((_, hi)) = self.cota(&iv, &it)
                {
                    // Versión rápida: la guarda ya asegura `i < len` en todo el bucle.
                    self.guarda(format!("{hi} < {buf}_len"));
                    if let Some(sp) = self.spec.as_mut() {
                        sp.accesos += 1;
                    }
                    let (antes, v) = (self.next, self.tmp(&et, format!("{buf}[{i}]")));
                    let nueva = self.next > antes;
                    let linea = self.lines.len().saturating_sub(1);
                    if let Some(sp) = self.spec.as_mut().filter(|_| nueva) {
                        let (raiz, c) = sp.sumas.get(&iv).cloned().unwrap_or((iv.clone(), 0));
                        sp.lecturas.push(Lectura { linea, buf, raiz, c, var: v.clone(), et });
                    }
                    self.entra(&v, &elem);
                    return Ok((v, elem));
                }
                self.sin_cota |= self.spec.is_some();
                self.trap_if(&format!("{i} >= {buf}_len"), TRAP_INDEX_OUT_OF_BOUNDS);
                let at = self.load_expr(sname, &buf, &i)?;
                let v = self.tmp(&et, format!("({i} < {buf}_len) ? {at} : {et}()"));
                self.entra(&v, &elem);
                Ok((v, elem))
            }
            Expr::Field(base, f) => {
                let (bv, bt) = self.expr(base, None)?;
                let ft = self.field_ty(&bt, f)?;
                self.ty(&ft)?;
                let v = format!("{bv}.{}", msl_ident(f));
                self.entra(&v, &ft);
                Ok((v, ft))
            }
        }
    }

    fn field_ty(&self, bt: &TypeExpr, f: &str) -> MResult<TypeExpr> {
        let TypeExpr::Named(n) = bt else {
            return Err(self.err(format!("field `{f}` of a non-record value")));
        };
        let d = self.m.find_type(n).ok_or_else(|| self.err(format!("unknown record `{n}`")))?;
        d.fields
            .iter()
            .find(|(x, _)| x == f)
            .map(|(_, t)| t.clone())
            .ok_or_else(|| self.err(format!("record `{n}` has no field `{f}`")))
    }

    fn pair(
        &mut self,
        l: &Expr,
        r: &Expr,
        hint: Option<&TypeExpr>,
    ) -> MResult<((String, TypeExpr), (String, TypeExpr))> {
        if matches!(l, Expr::Lit(_, None)) && !matches!(r, Expr::Lit(_, None)) {
            let b = self.expr(r, hint)?;
            let a = self.expr(l, Some(&b.1))?;
            Ok((a, b))
        } else {
            let a = self.expr(l, hint)?;
            let b = self.expr(r, Some(&a.1))?;
            Ok((a, b))
        }
    }

    fn bind(&mut self, osir: &str, expr: String, t: TypeExpr) -> MResult<()> {
        if t.is_linear() {
            self.locals.insert(osir.to_string(), (expr, t));
            return Ok(());
        }
        let mt = self.ty(&t)?;
        if self.contractible.get(&expr).is_some_and(|l| l.len() > 1) && !self.unicas.contains(osir) {
            self.contractible.remove(&expr);
        }
        let name = self.tmp(&mt, expr);
        self.locals.insert(osir.to_string(), (name, t));
        Ok(())
    }

    /// Una función OSIR llamada desde el cuerpo, metida en línea: sus parámetros (solo
    /// escalares) toman el valor de los argumentos y su `return` da los resultados. Así
    /// las funciones auxiliares (`exp` escrita en OSIR, SiLU...) van también a la GPU.
    fn argumento(&mut self, a: &Expr, t: &TypeExpr) -> MResult<String> {
        let (v, vt) = self.expr(a, Some(t))?;
        let c = self.cota(&v, &vt);
        let v = self.tmp(&self.ty(t)?, v);
        if let Some((lo, hi)) = c {
            self.pon_cota(&v, lo, hi);
        }
        Ok(v)
    }

    fn inline_call(&mut self, callee: &str, args: &[Expr], bindings: &[String]) -> MResult<()> {
        let f = self.m.find_function(callee).cloned().ok_or_else(|| self.err(format!("unknown function `{callee}`")))?;
        if self.inline_depth >= 8 {
            return Err(self.err(format!("calls nested more than 8 deep inside a kernel (`{callee}`)")));
        }
        if f.params.len() != args.len() || f.returns.len() != bindings.len() {
            return Err(self.err(format!("call to `{callee}` has the wrong number of arguments or results")));
        }
        let mut params = HashMap::new();
        for ((p, t), a) in f.params.iter().zip(args) {
            if t.is_linear() || matches!(t, TypeExpr::Slice { .. }) {
                return Err(self.err(format!("`{callee}` takes a non-scalar parameter `{p}`: it cannot be called inside a kernel")));
            }
            let v = match self.argumento(a, t) {
                Ok(v) => (v, t.clone()),
                Err(e) => {
                    self.pasa(Err(e))?;
                    self.hueco(Some(t))
                }
            };
            params.insert(p.clone(), v);
        }
        let saved = std::mem::replace(&mut self.locals, params);
        let quien = self.dentro_de.replace(callee.to_string());
        self.inline_depth += 1;
        let hints: Vec<Option<TypeExpr>> = f.returns.iter().map(|(_, t)| Some(t.clone())).collect();
        let ys = self.body(f.body, &hints);
        self.inline_depth -= 1;
        self.dentro_de = quien;
        self.locals = saved;
        for (b, (y, t)) in bindings.iter().zip(ys?) {
            self.bind(b, y, t)?;
        }
        Ok(())
    }

    /// Traduce los nodos del cuerpo y devuelve las expresiones de su `yield`.
    fn body(&mut self, rid: RegionId, hints: &[Option<TypeExpr>]) -> MResult<Vec<(String, TypeExpr)>> {
        let m = self.m;
        self.nodos(rid, &m.region(rid).nodes)?;
        self.salida(rid, hints)
    }

    /// Las expresiones del `yield` de una región cuyos nodos ya están traducidos.
    fn salida(&mut self, rid: RegionId, hints: &[Option<TypeExpr>]) -> MResult<Vec<(String, TypeExpr)>> {
        let m = self.m;
        terminator_exprs(&m.region(rid).term)
            .into_iter()
            .enumerate()
            .map(|(i, e)| self.expr(e, hints.get(i).and_then(|h| h.as_ref())))
            .collect()
    }

    /// Los valores que la región `rid` define y se leen una sola vez, contando lo de dentro.
    fn leidas_una_vez(&mut self, rid: RegionId) -> Rc<HashSet<String>> {
        let m = self.m;
        self.unicas_de
            .entry(rid)
            .or_insert_with(|| {
                let mut usos: HashMap<String, u32> = HashMap::new();
                let mut pila = vec![rid];
                while let Some(r) = pila.pop() {
                    let reg = m.region(r);
                    for nid in &reg.nodes {
                        let kind = &m.node(*nid).kind;
                        for_each_expr_in_kind(kind, &mut |e| cuenta_usos(e, &mut usos));
                        pila.extend(child_regions(kind));
                    }
                    terminator_exprs(&reg.term).into_iter().for_each(|e| cuenta_usos(e, &mut usos));
                }
                let propias = m.region(rid).nodes.iter().flat_map(|n| &m.node(*n).bindings);
                Rc::new(propias.filter(|b| usos.get(*b) == Some(&1)).cloned().collect())
            })
            .clone()
    }

    /// Traduce unos nodos de la región `rid`, en orden.
    fn nodos(&mut self, rid: RegionId, nodos: &[NodeId]) -> MResult<()> {
        let unicas = self.leidas_una_vez(rid);
        let de_fuera = std::mem::replace(&mut self.unicas, unicas);
        let at = self.at;
        let mut i = 0;
        let r = (|| -> MResult<()> {
            while i < nodos.len() {
                if self.va_en_registros()
                    && let Some(consumidos) = self.fusiona_en_registros(&nodos[i..])?
                {
                    i += consumidos;
                    continue;
                }
                let nid = nodos[i];
                let fondo = self.depth;
                self.sigue = nodos.get(i + 1).copied();
                let hecho = self.nodo(nid);
                if hecho.is_err() {
                    self.pasa(hecho)?;
                    self.depth = fondo;
                    self.sin_valor(nid);
                    self.mira_dentro(nid)?;
                }
                i += 1;
            }
            Ok(())
        })();
        // Un error de después es ya de quien contiene estos nodos.
        self.at = at;
        self.unicas = de_fuera;
        r
    }

    fn emit_gpu_count(&mut self, args: &[Expr]) -> MResult<()> {
        let Some(Expr::Lit(Literal::UInt(id), _)) = args.first() else { return Ok(()); };
        let id = *id as u32;
        if self.va_en_registros() {
            return Err(self.err("--count: the body would be counted twice"));
        }
        if args.len() == 1 {
            let slot = self.gpu_counts.step_slot(id);
            self.push(format!("atomic_fetch_add_explicit(&osir_gcnt[{slot}u], 1u, memory_order_relaxed);"));
            return Ok(());
        }
        let eval_val = |k: &mut Self, e: &Expr| -> MResult<Option<(String, u8)>> {
            if let Expr::Var(s) = e
                && (k.bloque(s).is_some() || matches!(k.outer.get(s), Some(TypeExpr::Slice { .. })))
            {
                let (buf, _) = k.read_slice(s)?;
                return Ok(Some((format!("{buf}_len"), 5u8))); // LARGO
            }
            let Ok((v, ty)) = k.expr(e, None) else { return Ok(None); };
            let cl = match ty {
                TypeExpr::Bool => 4u8,
                TypeExpr::Int { signed: true, .. } => 2u8,
                TypeExpr::Int { signed: false, .. } => 1u8,
                TypeExpr::Float { .. } => 3u8,
                _ => return Ok(None),
            };
            Ok(Some((v, cl)))
        };
        if args.len() == 3 {
            let (Some((va, ca)), Some((vb, cb))) = (eval_val(self, &args[1])?, eval_val(self, &args[2])?) else { return Ok(()); };
            if ca == 3 || cb == 3 {
                return Err(self.err("--count: los pares son de enteros"));
            }
            let slot = self.gpu_counts.pair_slot(id) * POR_PAR;
            self.push(format!("osir_cnt_par(&osir_gcnt[osir_gcnt_pbase + {slot}u], static_cast<ulong>({va}), {}, static_cast<ulong>({vb}), {});", ca == 2, cb == 2));
            return Ok(());
        }
        if args.len() == 2 || args.len() == 5 {
            let Some((v, cl)) = eval_val(self, &args[1])? else { return Ok(()); };
            let mut si = String::new();
            if args.len() == 5 {
                let (Some((cv, ccl)), Expr::Lit(Literal::UInt(op), _), Expr::Lit(imm, _)) = (eval_val(self, &args[2])?, &args[3], &args[4]) else {
                    return Err(self.err("--count: no se puede comparar ese valor con un número"));
                };
                let sym = |op: u64| ["<", "<=", "==", "!=", ">", ">="][op as usize - 1];
                let cond = if ccl == 3 {
                    let x = match imm { Literal::Float(x) => *x, Literal::UInt(n) => *n as i64 as f64, Literal::Bool(b) => f64::from(u8::from(*b)) };
                    format!("static_cast<float>({cv}) {} as_type<float>({}u)", sym(*op), (x as f32).to_bits())
                } else {
                    match osir_core::counts::int_threshold(*op, imm, ccl == 2) {
                        Err(siempre) => siempre.to_string(),
                        Ok((op, i64::MIN)) => format!("static_cast<long>({cv}) {} (-9223372036854775807L - 1L)", sym(op)),
                        Ok((op, n)) if ccl == 2 => format!("static_cast<long>({cv}) {} {n}L", sym(op)),
                        Ok((op, n)) => format!("static_cast<ulong>({cv}) {} {n}ul", sym(op)),
                    }
                };
                si = format!("if ({cond}) ");
            }
            let slot = self.gpu_counts.value_slot(id, cl) * POR_VALOR;
            let (f, tipo) = [("u", "ulong"), ("s", "long"), ("f", "float"), ("b", "bool"), ("u", "ulong")][cl as usize - 1];
            self.push(format!("{si}osir_cnt_{f}(&osir_gcnt[osir_gcnt_vbase + {slot}u], static_cast<{tipo}>({v}));"));
        }
        Ok(())
    }

    fn nodo(&mut self, nid: NodeId) -> MResult<()> {
        let node = self.m.node(nid).clone();
        self.at = Some(node.span);
        if let NodeKind::ForeignCall { callee, args, .. } = &node.kind
            && callee == osir_core::counts::COUNT
        {
            return self.emit_gpu_count(args);
        }
        let b = node.bindings.first().cloned().ok_or_else(|| self.err("kernel body node without binding"))?;
        // Los temporales de dentro de un bucle o de una rama no existen fuera.
        let vistos = matches!(node.kind, NodeKind::Gamma { .. } | NodeKind::Fold { .. } | NodeKind::ThetaWhile { .. }).then(|| self.vistos.clone());
        let mut corta = true;
        match &node.kind {
            NodeKind::Const { lit, ty } => {
                let (s, t) = self.expr(&Expr::Lit(lit.clone(), Some(ty.clone())), None)?;
                self.bind(&b, s.clone(), t.clone())?;
                // Una constante no lleva temporales de dentro: se acota sola.
                if let Some((lo, hi)) = self.cota(&s, &t) {
                    let r = self.locals[&b].0.clone();
                    self.pon_cota(&r, lo, hi);
                }
            }
            NodeKind::Cast { target_ty, value } => {
                let (v, src) = self.expr(value, Some(target_ty))?;
                self.solo_flotantes(&src, target_ty)?;
                let e = self.cast(&v, &src, target_ty)?;
                self.bind(&b, e, target_ty.clone())?;
                // Entre enteros sin signo: la misma cota si cabe en el destino.
                if let (Some((lo, hi)), Some((false, w, _))) = (self.cota(&v, &src), int_parts(target_ty)) {
                    let r = self.locals[&b].0.clone();
                    if w < 64 {
                        self.guarda(format!("{hi} <= {}ul", (1u64 << w) - 1));
                    }
                    self.pon_cota(&r, lo, hi);
                    if let Some((e, m)) = self.resto(&v) {
                        self.pon_resto(&r, e, m);
                    }
                    // Al ensanchar un entero sin signo acotado, el valor no cambia:
                    // conservamos la raíz de `sumas` para que `cast<u64>(xj)` y
                    // `cast<u64>(xj + c)` compartan grupo en `lecturas_de_4`.
                    if let Some((false, src_w, _)) = int_parts(&src)
                        && w > src_w
                        && let Some(sp) = self.spec.as_mut()
                    {
                        let (raiz, c) = sp.sumas.get(&v).cloned().unwrap_or((v.clone(), 0));
                        sp.sumas.insert(r, (raiz, c));
                    }
                }
            }
            NodeKind::PrimOp { name, sem, args } => {
                let (e, t) = self.primop(name, sem.as_ref(), args)?;
                if let Some(de) = name.split_once('.').and_then(|(p, _)| prefix_type(p)) {
                    self.solo_flotantes(&de, &t)?;
                }
                self.bind(&b, e, t)?;
                let r = self.locals[&b].0.clone();
                self.cota_primop(&r, name, args);
            }
            NodeKind::FieldGet { base, field } => {
                let (s, t) = self.expr(&Expr::Field(Box::new(base.clone()), field.clone()), None)?;
                self.bind(&b, s, t)?;
            }
            NodeKind::SliceLen { slice: Expr::Var(s) } => {
                let (buf, _) = self.read_slice(s)?;
                self.bind(&b, format!("{buf}_len"), TypeExpr::u64_wrap())?;
            }
            NodeKind::SliceSub { slice, at, len } if self.bloques.is_some() => {
                self.slice_sub_bloque(&b, slice, at, len)?;
            }
            NodeKind::Gamma { cond, then_region, else_region } => {
                self.gamma(&node.bindings, cond, *then_region, *else_region)?;
            }
            NodeKind::Call { callee, args, .. } if self.m.find_function(callee).is_some() => {
                self.inline_call(callee, args, &node.bindings)?;
            }
            NodeKind::Fold { acc_ty, lend, .. } if self.dados.contains_key(&nid) => {
                for (b, t) in node.bindings[1..].iter().zip(lend) {
                    let (v, t) = self.expr(t, None)?;
                    self.bind(b, v, t)?;
                }
                self.bind(&b, self.dados[&nid].clone(), acc_ty.clone())?;
            }
            NodeKind::Fold { op, acc_ty, start, end, init, idx_var, body, lend } => {
                for (b, t) in node.bindings[1..].iter().zip(lend) {
                    let (v, t) = self.expr(t, None)?;
                    self.bind(b, v, t)?;
                }
                let (ev, et) = self.expr(end, Some(&TypeExpr::u64_wrap()))?;
                let (sv, _) = self.expr(start, Some(&et))?;
                let (iv, _) = self.expr(init, Some(acc_ty))?;
                let corto = self.vistos.as_ref().and_then(|_| tesela::corto(start, end));
                let acc = if self.va_en_registros() && self.lee_bloques(*body) {
                    self.fold_en_registros(*op, acc_ty, &sv, &ev, &et, &iv, idx_var, *body)?
                } else if let Some(vueltas) = corto {
                    corta = false;
                    self.desenrolla(*op, acc_ty, vueltas, &et, &iv, idx_var, *body)?
                } else if self.spec.is_some() || self.una_version || std::env::var_os("OSIR_GPU_SIN_VERSIONES").is_some() {
                    self.fold(*op, acc_ty, &sv, &ev, &et, &iv, idx_var, *body)?
                } else {
                    self.fold_versionado(*op, acc_ty, &sv, &ev, &et, &iv, idx_var, *body)?
                };
                self.locals.insert(b.clone(), (acc, acc_ty.clone()));
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => {
                // `for (k = 0; k < max; ++k) { cuerpo; a = siguientes; if (!c) break; }`
                let (mv, _) = self.expr(max, Some(&TypeExpr::u64_wrap()))?;
                let mut accs = Vec::new();
                for (v, e) in acc_vars.iter().zip(inits) {
                    let (iv, it) = self.expr(e, None)?;
                    if it.is_linear() {
                        self.locals.insert(v.clone(), (String::new(), it.clone()));
                        accs.push((String::new(), it, String::new()));
                        continue;
                    }
                    let ty = self.ty(&it)?;
                    let a = self.fresh();
                    self.push(format!("{ty} {a} = {iv};"));
                    self.locals.insert(v.clone(), (a.clone(), it.clone()));
                    accs.push((a, it, ty));
                }
                let mut hints = vec![Some(TypeExpr::Bool)];
                hints.extend(accs.iter().map(|(_, t, _)| Some(t.clone())));
                let vuelta = |k: &mut Self, d: &str| -> MResult<()> {
                    k.locals.insert(idx_var.clone(), (d.to_string(), TypeExpr::u64_wrap()));
                    let ys = k.body(*body, &hints)?;
                    if ys.len() != hints.len() {
                        return Err(k.err("`theta_while` body must yield `continue` and one value per accumulator"));
                    }
                    let c = k.fresh();
                    k.push(format!("bool {c} = {};", ys[0].0));
                    let mut tmps = Vec::new();
                    for ((y, _), (a, it, ty)) in ys[1..].iter().zip(&accs) {
                        if it.is_linear() {
                            continue;
                        }
                        let t = k.fresh();
                        k.push(format!("{ty} {t} = {y};"));
                        tmps.push((t, a));
                    }
                    for (t, a) in &tmps {
                        k.push(format!("{a} = {t};"));
                    }
                    k.push(format!("if (!{c}) break;"));
                    Ok(())
                };
                if self.va_en_registros() {
                    self.while_en_registros(&mv, vuelta)?;
                } else {
                    let (d, ut) = (self.fresh(), self.ty(&TypeExpr::u64_wrap())?);
                    self.push(format!("for ({ut} {d} = 0; {d} < {mv}; ++{d}) {{"));
                    self.depth += 1;
                    vuelta(self, &d)?;
                    self.depth -= 1;
                    self.push("}");
                }
                for (bnd, (a, t, _)) in node.bindings.iter().zip(&accs) {
                    self.locals.insert(bnd.clone(), (a.clone(), t.clone()));
                }
            }
            NodeKind::Load { slice, index, state, .. } if self.bloques.is_some() => {
                let (v, t) = self.expr(&Expr::Index(Box::new(slice.clone()), Box::new(index.clone())), None)?;
                self.bind(&b, v, t)?;
                let (v, t) = self.expr(state, None)?;
                self.bind(&node.bindings[1], v, t)?;
            }
            NodeKind::Store { slice, index, value, state, .. } if self.bloques.is_some() => {
                self.store(slice, index, value)?;
                let (v, t) = self.expr(state, None)?;
                self.bind(&b, v, t)?;
            }
            NodeKind::ParFor { out_slice, out_state, idx_var, body, .. } if self.bloques.is_some() => {
                let sigue = self.sigue.take();
                let tras = sigue.and_then(|f| self.fold_de_lo_escrito(f, out_slice, &b, *body, idx_var));
                let total = match &tras {
                    Some(tras) => self.par_for_con_fold(out_slice, idx_var, *body, tras)?,
                    None => None,
                };
                if total.is_none() {
                    self.par_for_bloque(out_slice, idx_var, *body)?;
                }
                if let Some(f) = sigue {
                    match total {
                        Some(total) => self.dados.insert(f, total),
                        None => self.dados.remove(&f),
                    };
                }
                let (v, t) = self.expr(out_state, None)?;
                self.bind(&b, v, t)?;
            }
            other => {
                return Err(self.err(format!(
                    "node `{}` is not supported inside a {} kernel body",
                    node_kind_name(other),
                    gpu()
                )));
            }
        }
        if let Some(vistos) = vistos.filter(|_| corta) {
            self.vistos = vistos;
        }
        Ok(())
    }
    /// Un `fold` tal cual: declara su acumulador, lo recorre y devuelve su nombre C.
    #[allow(clippy::too_many_arguments)]
    fn fold(
        &mut self,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        sv: &str,
        ev: &str,
        et: &TypeExpr,
        iv: &str,
        idx_var: &str,
        body: RegionId,
    ) -> MResult<String> {
        let it = self.ty(et)?;
        let at = self.ty(acc_ty)?;
        let (acc, d) = (self.fresh(), self.fresh());
        let reparte = self.todos()
            && self.inline_depth == 0
            && reduce_tree_ok(op, acc_ty).is_ok()
            && matches!(it.as_str(), "ulong" | "uint")
            && (cuda() || self.ranged || !matches!(at.as_str(), "long" | "ulong" | "double"));
        let partes = self.partes.filter(|_| reparte);
        // Cada carril recorre una progresión con paso 32 o 256: el hilo `osir_lane` suma los
        // índices start+lane, start+lane+paso, ... Se combina primero dentro del grupo SIMD y al
        // final con `init`. Los hilos contiguos leen direcciones contiguas.
        let lanes = reparte && partes.is_none() && fold_reads_contiguous(self.m, body, idx_var, self.wide || self.wide_f32);
        let step = if self.wide || self.wide_f32 { 256 } else { 32 };
        let envuelve = it == "ulong" && self.spec.is_none();
        // Los carriles y las partes empiezan en la identidad; el recorrido de un solo hilo, en `init`.
        let desde_0 = lanes || partes.is_some_and(|p| p.s > 1) || matches!(iv, "0.0f" | "-0.0f") || self.enteros.contains(iv);
        if !cuda() && op == ReduceOp::Add && is_f32(acc_ty) && desde_0 {
            self.multiplos.insert(acc.clone(), false);
        }
        if lanes {
            let id = reduce_identity(op, acc_ty, &at).map_err(|e| self.err(e))?;
            let c = self.fresh();
            self.push(format!("{at} {acc} = {id};"));
            // Ni el primer índice ni el paso deben envolver cerca de UINT64_MAX. La versión rápida lo
            // descarta una vez, antes del bucle; la otra lo mira en cada vuelta.
            let (ct, n) = self.contador(ev);
            if it == "ulong" && ct == "ulong" {
                self.guarda(format!("((ulong)({ev})) <= 0x8000000000000000ul"));
            }
            if self.vueltas > 1 && !self.wide && !self.wide_f32 && self.spec.is_some() && lee_seguido(self.m, body, idx_var) {
                let mas = 32 * (self.vueltas - 1);
                self.push(format!("{ct} {c} = ({ct})({sv}) + osir_lane;"));
                self.push(format!("for (; {c} < ({ct})({ev}) && ({ct})({ev}) - {c} > {mas}{n}; {c} += {}{n}) {{", mas + 32));
                self.depth += 1;
                for i in 0..self.vueltas {
                    let d = self.fresh();
                    self.push(format!("const {it} {d} = ({it})({c} + {}{n});", 32 * i));
                    self.en_carril(|k| k.vuelta_de_fold(op, acc_ty, &acc, (sv, ev), et, &d, idx_var, body))?;
                }
                self.depth -= 1;
                self.push("}");
                self.push(format!("for (; {c} < ({ct})({ev}); {c} += 32{n}) {{"));
            } else {
                let guard = if envuelve { format!("{c} >= (ulong)({sv}) && ") } else { String::new() };
                self.push(format!("for ({ct} {c} = ({ct})({sv}) + osir_lane; {guard}{c} < ({ct})({ev}); {c} += {step}{n}) {{"));
            }
            self.depth += 1;
            self.push(format!("const {it} {d} = ({it}){c};"));
        } else if let Some(p) = partes {
            self.lanes = true;
            let id = reduce_identity(op, acc_ty, &at).map_err(|e| self.err(e))?;
            let c = self.fresh();
            self.push(format!("{at} {acc}_p[{}];", p.s));
            self.push(format!("for (uint {acc}_i = 0u; {acc}_i < {}u; ++{acc}_i) {{", p.s));
            self.depth += 1;
            self.push(format!("{at} {acc} = {};", if p.s > 1 { &id } else { iv }));
            let sigue = if p.s == 1 {
                format!("++{c}")
            } else {
                format!("{c} += ({c} - (ulong)({sv})) % {}ul == {}ul ? {}ul : 1ul", p.u, p.u - 1, p.paso() - p.u + 1)
            };
            self.push(format!("for (ulong {c} = {}; {c} < (ulong)({ev}); {sigue}) {{", p.primera(sv, &format!("{acc}_i"))));
            self.depth += 1;
            self.push(format!("const {it} {d} = ({it}){c};"));
        } else {
            self.push(format!("{at} {acc} = {iv};"));
            self.push(format!("for ({it} {d} = {sv}; {d} < {ev}; ++{d}) {{"));
            self.depth += 1;
        }
        if lanes {
            self.en_carril(|k| k.vuelta_de_fold(op, acc_ty, &acc, (sv, ev), et, &d, idx_var, body))?;
        } else {
            self.vuelta_de_fold(op, acc_ty, &acc, (sv, ev), et, &d, idx_var, body)?;
        }
        self.multiplos.remove(&acc);
        if lanes && envuelve {
            self.push(format!("if ((ulong)({ev}) - {d} <= {step}ul) break;"));
        }
        self.depth -= 1;
        self.push("}");
        if let Some(Partes { s, .. }) = partes {
            self.push(format!("{acc}_p[{acc}_i] = {acc};"));
            self.depth -= 1;
            self.push("}");
            let (o, i) = (self.fresh(), self.fresh());
            let comb = self.reduce_step(op, acc_ty, &format!("{acc}_p[{i}]"), &format!("{acc}_p[{i} + {o}]"))?;
            self.push(format!("for (uint {o} = 1u; {o} < {s}u; {o} <<= 1u)"));
            self.push(format!("\tfor (uint {i} = 0u; {i} < {s}u; {i} += 2u * {o}) {acc}_p[{i}] = {comb};"));
            let total = if s > 1 { self.reduce_step(op, acc_ty, iv, &format!("{acc}_p[0]"))? } else { format!("{acc}_p[0]") };
            self.push(format!("const {at} {acc} = {total};"));
        }
        if lanes {
            self.mariposa(op, acc_ty, &at, &acc, iv)?;
        }
        Ok(acc)
    }

    /// Junta en cada hilo lo que han sumado los 32 (o los 256), y le suma `iv`.
    fn mariposa(&mut self, op: ReduceOp, acc_ty: &TypeExpr, at: &str, acc: &str, iv: &str) -> MResult<()> {
        // Mariposa: los 32 hilos acaban con el mismo total (⊕ conmuta).
        self.lanes = true;
        let (o, other) = (self.fresh(), self.fresh());
        self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {{"));
        self.depth += 1;
        // Metal intercambia las dos mitades de 32 bits con el mismo vecino.
        // La operación de reducción sigue siendo de 64 bits (incluidos los acarreos).
        let shuffled = if !cuda() && matches!(at, "long" | "ulong") {
            format!("as_type<{at}>(osir_shfl_xor(as_type<uint2>({acc}), {o}))")
        } else {
            format!("osir_shfl_xor({acc}, {o})")
        };
        self.push(format!("const {at} {other} = {shuffled};"));
        let comb = self.reduce_step(op, acc_ty, acc, &other)?;
        self.push(format!("{acc} = {comb};"));
        self.depth -= 1;
        self.push("}");
        if self.wide {
            // Ocho líderes publican sumas parciales. Cada subgrupo de
            // ocho carriles reconstruye la misma suma antes de aplicar init.
            self.push(format!("if ((osir_lane & 31u) == 0u) osir_partial[osir_lane / 32u] = {acc};"));
            self.push("threadgroup_barrier(mem_flags::mem_threadgroup);");
            self.push(format!("{acc} = osir_partial[osir_lane & 7u];"));
            for distance in [4, 2, 1] {
                self.push(format!("{acc} += as_type<ulong>(osir_shfl_xor(as_type<uint2>({acc}), {distance}u));"));
            }
        } else if self.wide_f32 {
            // Ocho líderes publican sumas parciales `f32`. Cada subgrupo de
            // ocho carriles reconstruye la misma suma antes de aplicar init.
            self.push(format!("if ((osir_lane & 31u) == 0u) osir_partial[osir_lane / 32u] = {acc};"));
            self.push("threadgroup_barrier(mem_flags::mem_threadgroup);");
            self.push(format!("{acc} = osir_partial[osir_lane & 7u];"));
            for distance in [4, 2, 1] {
                let other = self.fresh();
                self.push(format!("const {at} {other} = osir_shfl_xor({acc}, {distance}u);"));
                let comb = self.reduce_step(op, acc_ty, acc, &other)?;
                self.push(format!("{acc} = {comb};"));
            }
        }
        let comb = self.reduce_step(op, acc_ty, iv, acc)?;
        self.push(format!("{acc} = {comb};"));
        Ok(())
    }

    /// El tipo del contador de un bucle rápido hasta `ev`, y el sufijo de sus números. En la GPU de Apple un contador de 64 bits
    /// cuesta más que la cuenta que lleva dentro: con uno de 32 basta si el final cabe con holgura, y si no va la otra versión.
    fn contador(&mut self, ev: &str) -> (&'static str, &'static str) {
        if cuda() || self.spec.is_none() || self.wide {
            return ("ulong", "ul");
        }
        self.guarda(format!("((ulong)({ev})) <= 0x7ffffffful"));
        ("uint", "u")
    }

    /// Una vuelta de un `fold`, con el índice en `d`: el cuerpo y la suma a `acc`.
    #[allow(clippy::too_many_arguments)]
    fn vuelta_de_fold(
        &mut self,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        acc: &str,
        (sv, ev): (&str, &str),
        et: &TypeExpr,
        d: &str,
        idx_var: &str,
        body: RegionId,
    ) -> MResult<()> {
        // Versión rápida: el índice va de `start` a `end - 1`.
        if let (Some((lo, _)), Some((_, eh))) = (self.cota(sv, et), self.cota(ev, et)) {
            self.guarda(format!("{eh} >= 1ul"));
            self.pon_cota(d, lo, format!("({eh} - 1ul)"));
            self.pon_resto(d, "0ul".into(), 1);
        }
        self.locals.insert(idx_var.to_string(), (d.to_string(), et.clone()));
        let ys = self.body(body, &[Some(acc_ty.clone())])?;
        let [(y, yt)] = ys.as_slice() else {
            return Err(self.err("`fold` body must yield exactly one value"));
        };
        if self.ty(yt)? != self.ty(acc_ty)? {
            return Err(self.err("`fold` contribution has the wrong type"));
        }
        // Lo que se suma, ¿son solo productos por un entero? Si no, `acc` puede valer cualquier cosa.
        let enteros = &self.enteros;
        let exacto = self.muls.get(y).is_some_and(|l| l.iter().all(|(a, b)| enteros.contains(a) || enteros.contains(b)));
        if !exacto && self.multiplos.remove(acc) == Some(true) {
            return Err(self.err("two copies of a `fold` body were lowered differently"));
        }
        let comb = self.reduce_step(op, acc_ty, acc, y)?;
        self.push(format!("{acc} = {comb};"));
        Ok(())
    }

    /// Un `fold` en dos versiones (ver [`Spec`]): primero la rápida, que va apuntando las
    /// condiciones; si ningún acceso se libra de su comprobación, solo la de siempre.
    #[allow(clippy::too_many_arguments)]
    fn fold_versionado(
        &mut self,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        sv: &str,
        ev: &str,
        et: &TypeExpr,
        iv: &str,
        idx_var: &str,
        body: RegionId,
    ) -> MResult<String> {
        let at = self.ty(acc_ty)?;
        let r = self.fresh();
        let saved = std::mem::take(&mut self.lines);
        let (locals, lanes, vistos) = (self.locals.clone(), self.lanes, self.vistos.clone());
        self.spec = Some(Spec::new(self.next));
        let rapida = self.fold(op, acc_ty, sv, ev, et, iv, idx_var, body);
        let spec = self.spec.take();
        let lineas_rapidas = std::mem::take(&mut self.lines);
        (self.locals, self.vistos) = (locals, vistos);
        let rapida = rapida?;
        let spec = spec.expect("spec");
        let lenta = self.fold(op, acc_ty, sv, ev, et, iv, idx_var, body)?;
        let lineas_lentas = std::mem::take(&mut self.lines);
        self.lines = saved;
        if spec.accesos == 0 {
            // Nada que ganar: solo la versión de siempre, sin el bloque.
            self.lanes = lanes || self.lanes;
            self.lines.extend(lineas_lentas);
            return Ok(lenta);
        }
        // Las dos versiones se generaron a la profundidad del `fold` (de ella depende el
        // reparto por carriles); dentro del `if` van un tabulador más adentro.
        let inner = format!("\t{}", self.ind());
        let sangra = |v: Vec<String>| v.into_iter().map(|l| format!("\t{l}")).collect::<Vec<_>>();
        let de_4 = lecturas_de_4(&lineas_rapidas, &spec);
        let (lineas_rapidas, lineas_lentas) = (sangra(lineas_rapidas), sangra(lineas_lentas));
        let mut guardas = vec![format!("((ulong)({ev})) > ((ulong)({sv}))")];
        guardas.extend(spec.guardas);
        guardas.dedup();
        self.push(format!("{at} {r};"));
        self.push(format!("if ({}) {{", guardas.join(" && ")));
        if let Some((lineas, alineado)) = de_4 {
            self.lines.push(format!("{inner}if ({alineado}) {{"));
            self.lines.extend(sangra(sangra(lineas)));
            self.lines.push(format!("{inner}\t{r} = {rapida};"));
            self.lines.push(format!("{inner}}} else {{"));
            self.lines.extend(sangra(lineas_rapidas));
            self.lines.push(format!("{inner}\t{r} = {rapida};"));
            self.lines.push(format!("{inner}}}"));
        } else {
            self.lines.extend(lineas_rapidas);
            self.lines.push(format!("{inner}{r} = {rapida};"));
        }
        self.push("} else {");
        self.lines.extend(lineas_lentas);
        self.lines.push(format!("{inner}{r} = {lenta};"));
        self.push("}");
        Ok(r)
    }

    /// `gamma` dentro del kernel: un `if`/`else` (solo se ejecuta la rama tomada).
    fn gamma(&mut self, bindings: &[String], cond: &Expr, then_r: RegionId, else_r: RegionId) -> MResult<()> {
        let (c, ct) = self.expr(cond, Some(&TypeExpr::Bool))?;
        if ct != TypeExpr::Bool {
            return Err(self.err("`gamma` condition must be `bool`"));
        }
        let (saved, vistos) = (std::mem::take(&mut self.lines), self.vistos.clone());
        self.depth += 1;
        let (llenos, sabido) = (self.llenos(), self.sabido());
        let ys_then = self.body(then_r, &vec![None; bindings.len()])?;
        self.pon_sabido(sabido.clone());
        let mut then_lines = std::mem::take(&mut self.lines);
        self.vistos = vistos;
        let hints: Vec<Option<TypeExpr>> = ys_then.iter().map(|(_, t)| Some(t.clone())).collect();
        let tras_then = self.llenos();
        self.pon_llenos(llenos);
        let ys_else = self.body(else_r, &hints)?;
        self.pon_sabido(sabido);
        if self.llenos() != tras_then {
            // Con el bloque en registros, las dos ramas lo dejan leído.
            self.llena_registros();
            let else_lines = std::mem::take(&mut self.lines);
            self.pon_llenos(tras_then);
            self.llena_registros();
            then_lines.append(&mut self.lines);
            self.lines = else_lines;
        }
        let else_lines = std::mem::take(&mut self.lines);
        let inner = self.ind();
        self.depth -= 1;
        self.lines = saved;
        if ys_then.len() != bindings.len() || ys_else.len() != bindings.len() {
            return Err(self.err("`gamma` branches yield a different number of values"));
        }
        let mut res = Vec::new();
        for (k, ((_, tt), (_, et))) in ys_then.iter().zip(&ys_else).enumerate() {
            if tt.is_linear() {
                self.locals.insert(bindings[k].clone(), (String::new(), tt.clone()));
                res.push(String::new());
                continue;
            }
            let mt = self.ty(tt)?;
            if mt != self.ty(et)? {
                return Err(self.err("`gamma` branches yield values of different types"));
            }
            let r = self.fresh();
            self.push(format!("{mt} {r} = {mt}();"));
            self.locals.insert(bindings[k].clone(), (r.clone(), tt.clone()));
            res.push(r);
        }
        self.push(format!("if ({c}) {{"));
        self.lines.extend(then_lines);
        for (r, (y, _)) in res.iter().zip(&ys_then).filter(|(r, _)| !r.is_empty()) {
            self.lines.push(format!("{inner}{r} = {y};"));
        }
        self.push("} else {");
        self.lines.extend(else_lines);
        for (r, (y, _)) in res.iter().zip(&ys_else).filter(|(r, _)| !r.is_empty()) {
            self.lines.push(format!("{inner}{r} = {y};"));
        }
        self.push("}");
        Ok(())
    }

    /// Un paso secuencial de reducción (`fold`), con la semántica del acumulador.
    fn reduce_step(&mut self, op: ReduceOp, ty: &TypeExpr, a: &str, b: &str) -> MResult<String> {
        match ty {
            TypeExpr::Int { signed, width, sem } => {
                let name = match op {
                    ReduceOp::Add => "add",
                    ReduceOp::Mul => "mul",
                    ReduceOp::Min => "min",
                    ReduceOp::Max => "max",
                    ReduceOp::BitAnd => "and",
                    ReduceOp::BitOr => "or",
                    ReduceOp::BitXor => "xor",
                };
                self.int_op(name, (*signed, int_bits(*width), *sem), &[a.to_string(), b.to_string()])
            }
            // `acc + x*y` con `reassoc`/`approx` en los dos: una `fma` (la spec la permite; la
            // CPU hace lo mismo con `contract`). El producto, si nadie más lo lee, se borra.
            TypeExpr::Float { sem, .. } if is_f32(ty) && op == ReduceOp::Add && *sem != FloatSem::Ieee754 && self.muls.contains_key(b) => {
                let productos = self.muls[b].clone();
                Ok(self.encadena(a, &productos))
            }
            t if is_f32(t) => Ok(self.f32_combine(op, a, b)?),
            _ => combine_expr(op, ty, a, b).map(|e| format!("({e})")).map_err(|m| self.err(m)),
        }
    }

    /// `acc + x·y + z·w…`, con una `fma` por producto.
    fn encadena(&mut self, acc: &str, productos: &[(String, String)]) -> String {
        let mut acc = acc.to_string();
        for (i, (x, y)) in productos.iter().enumerate() {
            let exacta = !self.va_en_registros() && self.multiplos.contains_key(&acc) && (self.enteros.contains(x) || self.enteros.contains(y));
            let e = if exacta {
                self.multiplos.insert(acc.clone(), true);
                let (x, y) = if self.enteros.contains(x) { (x, y) } else { (y, x) };
                (self.subn, self.traps, self.menor) = (true, true, true);
                format!("osir_fma_e({x}, {y}, {acc}, osir_menor)")
            } else {
                self.f32_call("fma", &[x, y, &acc])
            };
            if i + 1 == productos.len() {
                return e;
            }
            acc = self.tmp("float", e);
            if exacta {
                self.multiplos.insert(acc.clone(), true);
            }
            self.pasos.insert(acc.clone());
        }
        acc
    }

    /// La suma `a + b` con licencia para contraer si alguno de los dos es un producto o una suma
    /// de productos que nadie más lee: una `fma` por cada producto del más corto, en cadena sobre
    /// el otro. Sumar n productos queda en n operaciones, en vez de 2n − 1. No depende de la
    /// tesela, así que con cualquiera salen los mismos bits.
    fn suma_productos(&mut self, a: &str, b: &str) -> Option<String> {
        if !contrae() {
            return None;
        }
        let (pa, pb) = (self.muls.get(a).cloned(), self.muls.get(b).cloned());
        let (acc, corta) = match (&pa, &pb) {
            (Some(x), Some(y)) if x.len() < y.len() => (b, x),
            (_, Some(y)) => (a, y),
            (Some(x), None) => (b, x),
            (None, None) => return None,
        };
        let e = self.encadena(acc, corta);
        if let (Some(x), Some(y)) = (pa, pb) {
            self.contractible.insert(e.clone(), [x, y].concat());
        }
        Some(e)
    }

    /// `a op b` de una reducción `f32` por las operaciones de [`f32_prelude`].
    fn f32_combine(&mut self, op: ReduceOp, a: &str, b: &str) -> MResult<String> {
        let f = match op {
            ReduceOp::Add => "add",
            ReduceOp::Mul => "mul",
            ReduceOp::Min => "min",
            ReduceOp::Max => "max",
            _ => return Err(self.err("bitwise reductions are not defined on floats")),
        };
        Ok(self.f32_call(f, &[a, b]))
    }

    fn primop(&mut self, name: &str, sem: Option<&OpSem>, args: &[Expr]) -> MResult<(String, TypeExpr)> {
        if name == "select" {
            let [c, a, b] = args else {
                return Err(self.err("`select` takes 3 operands"));
            };
            let (c, ct) = self.expr(c, Some(&TypeExpr::Bool))?;
            if ct != TypeExpr::Bool {
                return Err(self.err("`select` condition must be `bool`"));
            }
            let ((a, at), (b, bt)) = self.pair(a, b, None)?;
            if self.ty(&at)? != self.ty(&bt)? {
                return Err(self.err("`select` operands have different types"));
            }
            let e = format!("({c} ? {a} : {b})");
            if !cuda() && is_f32(&at) && (self.de_half.contains(&a) || self.de_half.contains(&b)) {
                self.de_half.insert(e.clone());
            }
            return Ok((e, at));
        }
        let unsupported = |kb: &Self| kb.err(format!("unsupported primitive `{name}` in {} kernel", gpu()));
        let Some((prefix, op)) = name.split_once('.') else {
            return Err(unsupported(self));
        };
        let Some(base) = prefix_type(prefix) else {
            return Err(unsupported(self));
        };
        if let (TypeExpr::Float { width, .. }, "from_bits" | "to_bits") = (&base, op) {
            let [a] = args else {
                return Err(self.err(format!("`{name}` takes 1 operand")));
            };
            let to = bits_cast_type(*width, op, sem);
            let from = bits_cast_type(*width, if op == "from_bits" { "to_bits" } else { "from_bits" }, None);
            let (x, _) = self.expr(a, Some(&from))?;
            let v = format!("as_type<{}>({x})", self.ty(&to)?);
            self.entra(&v, &to);
            return Ok((v, to));
        }
        let base = match (&base, sem) {
            (TypeExpr::Float { width, .. }, Some(OpSem::Float(f))) => TypeExpr::Float { width: *width, sem: *f },
            (TypeExpr::Int { signed, width, .. }, Some(OpSem::Int(s))) => {
                TypeExpr::Int { signed: *signed, width: *width, sem: *s }
            }
            _ => base,
        };
        let mt = self.ty(&base)?;
        let ops: Vec<(String, TypeExpr)> = match args {
            [l, r] => {
                let (a, b) = self.pair(l, r, Some(&base))?;
                vec![a, b]
            }
            _ => args.iter().map(|a| self.expr(a, Some(&base))).collect::<MResult<_>>()?,
        };
        for (_, t) in &ops {
            if self.ty(t)? != mt {
                return Err(self.err(format!("operand type mismatch in `{name}`")));
            }
        }
        let tys: Vec<Option<TypeExpr>> = ops.iter().map(|(_, t)| Some(t.clone())).collect();
        let Some(rt) = prim_result_type(name, sem, &tys) else {
            return Err(unsupported(self));
        };
        let vs: Vec<String> = ops.into_iter().map(|(v, _)| v).collect();
        let e = match (&base, op, vs.as_slice()) {
            (TypeExpr::Float { .. }, "is_nan", [x]) => format!("isnan({x})"),
            (TypeExpr::Float { .. }, "is_finite", [x]) => format!("isfinite({x})"),
            (TypeExpr::Float { .. }, "is_inf", [x]) => format!("isinf({x})"),
            (t, "eq" | "ne" | "lt" | "le" | "gt" | "ge", [x, y]) if is_f32(t) => self.f32_call(op, &[x, y]),
            (TypeExpr::Float { .. } | TypeExpr::Int { .. }, "eq" | "ne" | "lt" | "le" | "gt" | "ge", [x, y]) => {
                format!("({x} {} {y})", cmp_sym(op))
            }
            (TypeExpr::Bool, "not", [x]) => format!("(!{x})"),
            (TypeExpr::Bool, "and", [x, y]) => format!("({x} && {y})"),
            (TypeExpr::Bool, "or", [x, y]) => format!("({x} || {y})"),
            (TypeExpr::Bool, "xor" | "ne", [x, y]) => format!("({x} != {y})"),
            (TypeExpr::Bool, "eq", [x, y]) => format!("({x} == {y})"),
            (TypeExpr::Float { .. }, _, _) => {
                let TypeExpr::Float { sem: fsem, .. } = rt else { return Err(unsupported(self)) };
                match self.float_op(op, fsem, &rt, &vs) {
                    Some(r) => r?,
                    None => return Err(unsupported(self)),
                }
            }
            (TypeExpr::Int { .. }, _, _) => {
                let Some(parts) = int_parts(&rt) else { return Err(unsupported(self)) };
                self.int_op(op, parts, &vs)?
            }
            _ => return Err(unsupported(self)),
        };
        Ok((e, rt))
    }

    /// En `f32` las operaciones que un subnormal puede cambiar en la GPU van por
    /// [`f32_prelude`] (marcan `sub`); `neg`/`abs` solo tocan el signo.
    fn float_op(&mut self, op: &str, sem: FloatSem, ty: &TypeExpr, v: &[String]) -> Option<MResult<String>> {
        let f32 = is_f32(ty);
        let double = matches!(ty, TypeExpr::Float { width: FloatWidth::F64, .. });
        if f32 && matches!(op, "add" | "sub" | "mul" | "div" | "rem" | "sqrt" | "floor" | "ceil" | "fma" | "min" | "max") {
            if let ("add", [a, b]) = (op, v)
                && sem != FloatSem::Ieee754
                && let Some(e) = self.suma_productos(a, b)
            {
                return Some(Ok(e));
            }
            // Metal puede bajar a `half` `div`/`rem`/`sqrt` sobre un `float(half)` incluso en `math_mode(safe)`.
            let opacos: Vec<String>;
            let args: Vec<&str> = if !cuda() && matches!(op, "div" | "rem" | "sqrt") && v.iter().any(|a| self.de_half.contains(a)) {
                opacos = v
                    .iter()
                    .map(|a| if self.de_half.contains(a) { self.opaque(a, "float") } else { a.clone() })
                    .collect();
                opacos.iter().map(String::as_str).collect()
            } else {
                v.iter().map(String::as_str).collect()
            };
            let e = self.f32_call(op, &args);
            if op == "mul" && sem != FloatSem::Ieee754 {
                self.contractible.insert(e.clone(), vec![(v[0].clone(), v[1].clone())]);
            }
            return Some(Ok(e));
        }
        Some(Ok(match (op, v) {
            // Divisor opaco en `ieee754` o `reassoc(ulp < 2)`: con una constante, Metal multiplica por la inversa en `half`.
            ("div", [a, b]) if !f32 => {
                let strict = sem == FloatSem::Ieee754 || matches!(sem, FloatSem::Reassoc { ulp } if ulp < 2);
                format!("({a} / {})", self.opaque_if(strict, b, "half"))
            }
            ("add" | "sub" | "mul" | "div", [a, b]) => format!("({a} {} {b})", arith_sym(op)),
            // `fmod` de C es exacto y conserva el signo de `a` en el cero.
            ("rem", [a, b]) if double => format!("fmod({a}, {b})"),
            ("exp" | "log" | "pow", _) if double => {
                return Some(Err(self.err(format!("`{op}` on `f64` is not lowered to CUDA yet (no libdevice)"))));
            }
            // El `fmod` de `half` de Metal da `+0` donde IEEE da `-0`: se hace en `float`
            // (exacto, y sin subnormales: el menor `half` es 2^-24) y el cero toma el
            // signo de `a`.
            ("rem", [a, b]) => {
                let (fa, fb) = (
                    self.opaque(&format!("static_cast<float>({a})"), "float"),
                    self.opaque(&format!("static_cast<float>({b})"), "float"),
                );
                let r = self.tmp("float", format!("{}fmod({fa}, {fb})", variante(true)));
                let r = self.tmp("float", format!("({r} == 0.0f) ? copysign(0.0f, static_cast<float>({a})) : {r}"));
                format!("static_cast<half>({})", self.opaque(&r, "float"))
            }
            ("neg", [a]) => {
                let e = format!("(-{a})");
                if !cuda() && f32 && self.de_half.contains(a) {
                    self.de_half.insert(e.clone());
                }
                e
            }
            ("abs", [a]) => {
                let e = format!("abs({a})");
                if !cuda() && f32 && self.de_half.contains(a) {
                    self.de_half.insert(e.clone());
                }
                e
            }
            ("sqrt", [a]) => format!("sqrt({a})"),
            ("floor", [a]) => format!("floor({a})"),
            ("ceil", [a]) => format!("ceil({a})"),
            ("fma", [a, b, c]) => format!("fma({a}, {b}, {c})"),
            ("min", [a, b]) => fmin_expr(a, b, false),
            ("max", [a, b]) => fmin_expr(a, b, true),
            ("exp" | "log" | "pow", _) if sem == FloatSem::Ieee754 => {
                return Some(Err(self.err(format!(
                    "`{op}` in `ieee754` would not give the same bits on {} as the CPU libm; use `approx(...)`",
                    gpu()
                ))));
            }
            ("exp" | "log" | "pow", _) => {
                // `half` no tiene variantes: la única que hay ya redondea a sus 11 bits.
                let var = if f32 { variante(!matches!(sem, FloatSem::Approx { eps } if eps >= FAST_EPS)) } else { "" };
                let args: Vec<String> = if !cuda() && f32 && v.iter().any(|a| self.de_half.contains(a)) {
                    v.iter()
                        .map(|a| if self.de_half.contains(a) { self.opaque(a, "float") } else { a.clone() })
                        .collect()
                } else {
                    v.to_vec()
                };
                format!("{var}{op}({})", args.join(", "))
            }
            _ => return None,
        }))
    }

    /// Operación entera con la semántica del intérprete (§1 de numeric-semantics).
    fn int_op(&mut self, op: &str, (signed, bits, sem): (bool, u32, IntSem), v: &[String]) -> MResult<String> {
        let t = int_msl(signed, bits);
        let u = wide_u(bits);
        let lo = format!("numeric_limits<{t}>::lowest()");
        let hi = format!("numeric_limits<{t}>::max()");
        Ok(match (op, v) {
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [a, b]) => format!("({a} {} {b})", cmp_sym(op)),
            ("and" | "or" | "xor", [a, b]) => {
                let s = match op {
                    "and" => "&",
                    "or" => "|",
                    _ => "^",
                };
                format!("static_cast<{t}>({a} {s} {b})")
            }
            ("not", [a]) => format!("static_cast<{t}>(~{a})"),
            // Las funciones de Metal ya dan el ancho del tipo con 0.
            // Si `a` sale de ensanchar un `short` negativo, el compilador de Apple cuenta solo
            // sus 16 bits: que no sepa de dónde sale.
            ("popcount" | "clz", [a]) if bits >= 32 => format!("static_cast<{t}>({op}({}))", self.opaque_int(a, t)),
            ("popcount" | "clz" | "ctz", [a]) => format!("static_cast<{t}>({op}({a}))"),
            ("min", [a, b]) => format!("(({a} <= {b}) ? {a} : {b})"),
            ("max", [a, b]) => format!("(({a} >= {b}) ? {a} : {b})"),
            ("add" | "sub" | "mul", [a, b]) => {
                let s = arith_sym(op);
                let wrapped = format!("static_cast<{t}>(static_cast<{u}>({a}) {s} static_cast<{u}>({b}))");
                if sem == IntSem::Wrap {
                    return Ok(wrapped);
                }
                // (resultado envuelto, ¿desborda?, valor saturado)
                let (r, ovf, satv) = if bits <= 32 {
                    // Exacto en 64 bits: `u32 * u32` necesita `ulong`, el resto cabe en `long`.
                    // Un operando pasa por `osir_z`: si el resultado completo solo lo lee
                    // la comprobación (el valor envuelto no se usa), el compilador Metal
                    // estrecha la cuenta y la comprobación sale mal (`u16.mul<trap>(9, 9)`
                    // atrapaba y `(256, 256)` no; *fuzzing* G3, semilla 99, 17-12-2026).
                    let w = if !signed && op == "mul" { "ulong" } else { "long" };
                    let ao = self.opaque_int(a, t);
                    let e = self.tmp(w, format!("static_cast<{w}>({ao}) {s} static_cast<{w}>({b})"));
                    let (ovf, satv) = if w == "ulong" {
                        (format!("({e} > static_cast<ulong>({hi}))"), hi.clone())
                    } else {
                        (
                            format!("({e} < static_cast<long>({lo}) || {e} > static_cast<long>({hi}))"),
                            format!("(({e} < 0) ? {lo} : {hi})"),
                        )
                    };
                    (format!("static_cast<{t}>({e})"), ovf, satv)
                } else {
                    let r = self.tmp(t, &wrapped);
                    let (ovf, satv) = match (signed, op) {
                        (true, "add") => {
                            (format!("((({a} ^ {r}) & ({b} ^ {r})) < 0)"), format!("(({a} < 0) ? {lo} : {hi})"))
                        }
                        (true, "sub") => {
                            (format!("((({a} ^ {b}) & ({a} ^ {r})) < 0)"), format!("(({a} < 0) ? {lo} : {hi})"))
                        }
                        (true, _) => (
                            format!("(mulhi({a}, {b}) != ({r} >> 63))"),
                            format!("((({a} < 0) != ({b} < 0)) ? {lo} : {hi})"),
                        ),
                        (false, "add") => (format!("({r} < {a})"), hi.clone()),
                        (false, "sub") => (format!("({a} < {b})"), "0ul".into()),
                        (false, _) => (format!("(mulhi({a}, {b}) != 0ul)"), hi.clone()),
                    };
                    (r, ovf, satv)
                };
                if sem == IntSem::Trap {
                    self.trap_if(&ovf, TRAP_INT_OVERFLOW);
                    r
                } else {
                    format!("({ovf} ? static_cast<{t}>({satv}) : {r})")
                }
            }
            ("div" | "rem", [a, b]) => {
                let z = format!("({b} == static_cast<{t}>(0))");
                self.trap_if(&z, TRAP_DIV_BY_ZERO);
                let o = format!("({a} == {lo} && {b} == static_cast<{t}>(-1))");
                let s = if op == "div" { "/" } else { "%" };
                let q = if bits == 64 && !cuda() {
                    soft_div(op == "div", t, a, b)
                } else {
                    format!("static_cast<{t}>({a} {s} {b})")
                };
                match (op, sem, signed) {
                    (_, _, false) => format!("({z} ? static_cast<{t}>(0) : {q})"),
                    ("rem", _, true) => format!("(({z} || {o}) ? static_cast<{t}>(0) : {q})"),
                    (_, IntSem::Sat, true) => format!("({z} ? static_cast<{t}>(0) : ({o} ? {hi} : {q}))"),
                    _ => {
                        self.trap_if(&o, TRAP_INT_OVERFLOW);
                        format!("(({z} || {o}) ? static_cast<{t}>(0) : {q})")
                    }
                }
            }
            ("shl" | "shr", [a, b]) => {
                let k = match sem {
                    IntSem::Wrap => {
                        let ut = int_msl(false, bits);
                        // Si el desplazamiento es un literal entero, plegar el módulo para no emitir `% bits` en cada iteración.
                        if let Some(n) = b
                            .strip_prefix("static_cast<")
                            .and_then(|s| s.split_once(">("))
                            .and_then(|(ty, r)| (ty == t).then(|| r.strip_suffix("ul)")).flatten())
                            .and_then(|v| v.parse::<u64>().ok())
                        {
                            format!("{}u", n % u64::from(bits))
                        } else {
                            self.tmp(
                                "uint",
                                format!("static_cast<uint>(static_cast<{ut}>({b}) % static_cast<{ut}>({bits}))"),
                            )
                        }
                    }
                    IntSem::Trap => {
                        let bad = if signed {
                            format!("({b} < 0 || {b} >= static_cast<{t}>({bits}))")
                        } else {
                            format!("({b} >= static_cast<{t}>({bits}))")
                        };
                        self.trap_if(&bad, TRAP_SHIFT_OVERFLOW);
                        self.tmp("uint", format!("{bad} ? 0u : static_cast<uint>({b})"))
                    }
                    IntSem::Sat => return Err(self.err("shifts with `sat` semantics are not defined")),
                };
                if op == "shl" {
                    format!("static_cast<{t}>(static_cast<{u}>({a}) << {k})")
                } else {
                    format!("static_cast<{t}>({a} >> {k})")
                }
            }
            ("neg", [a]) => {
                let wrapped = format!("static_cast<{t}>(static_cast<{u}>(0) - static_cast<{u}>({a}))");
                let bad = if signed { format!("({a} == {lo})") } else { format!("({a} != static_cast<{t}>(0))") };
                match sem {
                    IntSem::Wrap => wrapped,
                    IntSem::Trap => {
                        self.trap_if(&bad, TRAP_INT_OVERFLOW);
                        wrapped
                    }
                    IntSem::Sat if signed => format!("({bad} ? {hi} : {wrapped})"),
                    IntSem::Sat => format!("static_cast<{t}>(0)"),
                }
            }
            ("abs", [a]) => {
                if !signed {
                    return Ok(a.clone());
                }
                let neg = format!("static_cast<{t}>(static_cast<{u}>(0) - static_cast<{u}>({a}))");
                let wrapped = format!("(({a} < 0) ? {neg} : {a})");
                match sem {
                    IntSem::Wrap => wrapped,
                    IntSem::Trap => {
                        self.trap_if(&format!("({a} == {lo})"), TRAP_INT_OVERFLOW);
                        wrapped
                    }
                    IntSem::Sat => format!("(({a} == {lo}) ? {hi} : {wrapped})"),
                }
            }
            _ => return Err(self.err(format!("unsupported integer primitive `{op}` in {} kernel", gpu()))),
        })
    }

    /// `cast<dst>(v: src)` con la tabla de §2.1 (el modo es el del destino).
    fn cast(&mut self, v: &str, src: &TypeExpr, dst: &TypeExpr) -> MResult<String> {
        let (st, dt) = (self.ty(src)?, self.ty(dst)?);
        Ok(match (src, dst) {
            (TypeExpr::Bool, TypeExpr::Bool) => v.to_string(),
            (TypeExpr::Bool, TypeExpr::Int { .. }) => format!("static_cast<{dt}>({v} ? 1 : 0)"),
            (TypeExpr::Int { .. }, TypeExpr::Int { .. }) => {
                let (ss, sb, _) = int_parts(src).unwrap();
                let (ds, db, dsem) = int_parts(dst).unwrap();
                let (lo, hi) = (format!("numeric_limits<{dt}>::lowest()"), format!("numeric_limits<{dt}>::max()"));
                // `None`: siempre cabe; si no, la condición de que quepa.
                let fits = match (ss, ds) {
                    (true, true) if db >= sb => None,
                    (true, true) => Some(format!("({v} >= static_cast<{st}>({lo}) && {v} <= static_cast<{st}>({hi}))")),
                    (false, false) if db >= sb => None,
                    (false, false) => Some(format!("({v} <= static_cast<{st}>({hi}))")),
                    (true, false) if db >= sb => Some(format!("({v} >= 0)")),
                    (true, false) => {
                        Some(format!("({v} >= 0 && static_cast<ulong>({v}) <= static_cast<ulong>({hi}))"))
                    }
                    (false, true) if db > sb => None,
                    (false, true) => Some(format!("(static_cast<ulong>({v}) <= static_cast<ulong>({hi}))")),
                };
                let wrapped = if st == dt { v.to_string() } else { format!("static_cast<{dt}>({v})") };
                match (fits, dsem) {
                    (None, _) | (_, IntSem::Wrap) => wrapped,
                    (Some(f), IntSem::Trap) => {
                        self.trap_if(&format!("!{f}"), TRAP_INVALID_CAST);
                        wrapped
                    }
                    (Some(f), IntSem::Sat) => {
                        let neg = if ss { format!("({v} < 0)") } else { "false".into() };
                        format!("({f} ? {wrapped} : ({neg} ? {lo} : {hi}))")
                    }
                }
            }
            (TypeExpr::Int { .. }, TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                // Hasta 2^24 el paso por `float` es exacto; por encima los dos dan ±inf.
                let f = self.tmp("float", format!("static_cast<float>({v})"));
                format!("static_cast<half>({})", self.opaque_if(is_ieee_float(dst), &f, "float"))
            }
            (TypeExpr::Int { .. }, TypeExpr::Float { .. }) => {
                let e = format!("static_cast<{dt}>({v})");
                if !cuda() && is_f32(dst) {
                    self.enteros.insert(e.clone());
                }
                e
            }
            (TypeExpr::Float { .. }, TypeExpr::Int { .. }) => {
                let (ds, db, dsem) = int_parts(dst).unwrap();
                let (lo, hi) = (format!("numeric_limits<{dt}>::lowest()"), format!("numeric_limits<{dt}>::max()"));
                // Límites como potencias de dos (exactas en `float`). `f64` (CUDA) va en
                // `double`: pasar por `float` redondearía antes de truncar.
                let (ft, suf) = match src {
                    TypeExpr::Float { width: FloatWidth::F64, .. } => ("double", ""),
                    _ => ("float", "f"),
                };
                let (lo_f, hi_f) = if ds {
                    (format!("-{}.0{suf}", 1u128 << (db - 1)), format!("{}.0{suf}", 1u128 << (db - 1)))
                } else {
                    (format!("0.0{suf}"), format!("{}.0{suf}", 1u128 << db))
                };
                let x = self.tmp(ft, format!("static_cast<{ft}>({v})"));
                let tr = self.tmp(ft, format!("trunc({x})"));
                let ok = self.tmp("bool", format!("{tr} >= {lo_f} && {tr} < {hi_f}"));
                match dsem {
                    IntSem::Sat => format!(
                        "({ok} ? static_cast<{dt}>({tr}) : (isnan({x}) ? static_cast<{dt}>(0) : (({x} < 0.0f) ? {lo} : {hi})))"
                    ),
                    _ => {
                        self.trap_if(&format!("!{ok}"), TRAP_INVALID_CAST);
                        format!("({ok} ? static_cast<{dt}>({tr}) : static_cast<{dt}>(0))")
                    }
                }
            }
            (TypeExpr::Float { .. }, TypeExpr::Float { .. }) if st == dt => v.to_string(),
            (TypeExpr::Float { .. }, TypeExpr::Float { width: FloatWidth::F16, .. }) => {
                let strict = is_ieee_float(src) || is_ieee_float(dst);
                format!("static_cast<half>({})", self.opaque_if(strict, v, "float"))
            }
            (TypeExpr::Float { width: FloatWidth::F16, .. }, TypeExpr::Float { .. }) => {
                // `f32_en_registros` (metal/bloques/registros.rs) emite `precise::sqrt` sin `osir_z`;
                // mantenemos la barrera en `ieee754` o dentro de `par_blocks`, y propagamos `de_half` en el resto.
                let e = format!("static_cast<{dt}>({v})");
                if !cuda() && is_f32(dst) {
                    if is_ieee_float(dst) || self.bloques.is_some() {
                        self.opaque(&e, "float")
                    } else {
                        self.de_half.insert(e.clone());
                        e
                    }
                } else {
                    e
                }
            }
            (TypeExpr::Float { .. }, TypeExpr::Float { .. }) => format!("static_cast<{dt}>({v})"),
            (TypeExpr::Named(a), TypeExpr::Named(b)) if a == b => v.to_string(),
            _ => return Err(self.err(format!("cast from `{st}` to `{dt}` is not supported in a {} kernel", gpu()))),
        })
    }
}

fn arith_sym(op: &str) -> &'static str {
    match op {
        "add" => "+",
        "sub" => "-",
        "mul" => "*",
        _ => "/",
    }
}

fn cmp_sym(op: &str) -> &'static str {
    match op {
        "eq" => "==",
        "ne" => "!=",
        "lt" => "<",
        "le" => "<=",
        "gt" => ">",
        _ => ">=",
    }
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Posiciones de `name` como palabra completa en `l`.
fn token_positions(l: &str, name: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(p) = l[from..].find(name) {
        let s = from + p;
        let e = s + name.len();
        let before = l[..s].chars().next_back().is_none_or(|c| !is_ident(c));
        let after = l[e..].chars().next().is_none_or(|c| !is_ident(c));
        if before && after {
            out.push(s);
        }
        from = e;
    }
    out
}

/// Lecturas de `name`: las apariciones que no son el destino de un `=`.
fn reads(lines: &[String], name: &str) -> usize {
    lines
        .iter()
        .map(|l| {
            token_positions(l, name)
                .into_iter()
                .filter(|&s| {
                    let rest = l[s + name.len()..].trim_start();
                    !(rest.starts_with('=') && !rest.starts_with("=="))
                })
                .count()
        })
        .sum()
}

fn node_kind_name(k: &NodeKind) -> &'static str {
    match k {
        NodeKind::Const { .. } => "const",
        NodeKind::PrimOp { .. } => "primop",
        NodeKind::FieldGet { .. } => "field",
        NodeKind::SliceLen { .. } => "slice.len",
        NodeKind::SliceSub { .. } => "slice.sub",
        NodeKind::Load { .. } => "load",
        NodeKind::Store { .. } => "store",
        NodeKind::RegionAlloc { .. } => "region.alloc",
        NodeKind::RegionEscape { .. } => "region.escape",
        NodeKind::RegionSplit { .. } => "region.split",
        NodeKind::RegionFreeze { .. } => "region.freeze",
        NodeKind::RegionBytes { .. } => "region.bytes",
        NodeKind::RegionView { .. } => "region.view",
        NodeKind::RegionUnview { .. } => "region.unview",
        NodeKind::RegionJoin { .. } => "region.join",
        NodeKind::AtomicRmw { .. } => "atomic.rmw",
        NodeKind::AtomicCas { .. } => "atomic.cas",
        NodeKind::Gamma { .. } => "gamma",
        NodeKind::ThetaSeq { .. } => "theta_seq",
        NodeKind::ThetaWhile { .. } => "theta_while",
        NodeKind::ParMap { .. } => "par_map",
        NodeKind::ParCompact { .. } => "par_compact",
        NodeKind::ParMapReduce { .. } => "par_map_reduce",
        NodeKind::ParFor { .. } => "par_for",
        NodeKind::ParBlocks { .. } => "par_blocks",
        NodeKind::Fold { .. } => "fold",
        NodeKind::Contract { .. } => "contract",
        NodeKind::Alt { .. } => "alt",
        NodeKind::Variant { .. } => "variant",
        NodeKind::ForeignCall { .. } => "foreign.call",
        NodeKind::Io { .. } => "io",
        NodeKind::Call { .. } => "call",
        NodeKind::Cast { .. } => "cast",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_kb<'a>(
        m: &'a Module,
        outer: &'a HashMap<String, TypeExpr>,
        records: &'a RefCell<BTreeSet<String>>,
    ) -> KernelBuilder<'a> {
        KernelBuilder::new(m, "prueba", outer, records)
    }

    #[test]
    fn c01_opaco_endurecido_en_metal() {
        let m = Module::new("t".to_string(), 1);
        let outer = HashMap::new();
        let records = RefCell::new(BTreeSet::new());
        let f16_ieee = TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Ieee754 };
        let f16_re1 = TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Reassoc { ulp: 1 } };
        let f16_re2 = TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Reassoc { ulp: 2 } };
        let f16_re4 = TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Reassoc { ulp: 4 } };
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let f32_ap = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { eps: 1e-4 } };
        let u32_t = TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap };
        let args = vec!["a".to_string(), "b".to_string()];

        // Sin `osir_z` ni `volatile uint osir_zv` cuando la semántica lo permite.
        let mut kb = mk_kb(&m, &outer, &records);
        assert_eq!(kb.cast("h", &f16_ieee, &f32_re).unwrap(), "static_cast<float>(h)");
        assert_eq!(kb.cast("h", &f16_ieee, &f32_ap).unwrap(), "static_cast<float>(h)");
        assert_eq!(kb.cast("x", &f32_re, &f16_re4).unwrap(), "static_cast<half>(x)");
        assert!(!kb.cast("u", &u32_t, &f16_re4).unwrap().contains("osir_z"));
        assert_eq!(kb.float_op("div", FloatSem::Reassoc { ulp: 2 }, &f16_re2, &args).unwrap().unwrap(), "(a / b)");
        assert!(!kb.opaque);
        assert!(!kb.subn_wrap("\t").0.contains("osir_zv"));

        // Casos que deben conservar `osir_z` para no estrechar ni perder exactitud.
        for expr in [
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.cast("h", &f16_ieee, &f32_ieee).unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.cast("x", &f32_ieee, &f16_re4).unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.cast("x", &f32_re, &f16_ieee).unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.cast("u", &u32_t, &f16_ieee).unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.float_op("div", FloatSem::Ieee754, &f16_ieee, &args).unwrap().unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.float_op("div", FloatSem::Reassoc { ulp: 1 }, &f16_re1, &args).unwrap().unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.float_op("rem", FloatSem::Reassoc { ulp: 4 }, &f16_re4, &args).unwrap().unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.float_op("rem", FloatSem::Ieee754, &f16_ieee, &args).unwrap().unwrap();
                assert!(k.opaque);
                e
            },
            {
                let mut k = mk_kb(&m, &outer, &records);
                let e = k.f32_call("sqrt", &["x"]);
                assert!(k.opaque);
                assert!(k.subn_wrap("\t").0.contains("volatile uint osir_zv = 0u;"));
                e
            },
        ] {
            assert!(expr.contains("osir_z"), "{expr}");
        }

        // En CUDA, `sqrt` no añade `osir_z`.
        let _cuda = CudaGuard::new();
        let mut kc = mk_kb(&m, &outer, &records);
        assert_eq!(kc.f32_call("sqrt", &["x"]), "sqrt(x)");
        assert!(!kc.opaque);
    }

    fn emitir_row_inv_prueba(fn_name: &str, dos_slices: bool) -> Suelto {
        let sp = Span::default();
        let var = |s: &str| Expr::Var(s.to_string());
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let u32_t = TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap };
        let u64_t = TypeExpr::u64_wrap();
        let sem_re = OpSem::Float(FloatSem::Reassoc { ulp: 4 });
        let sem_u32 = OpSem::Int(IntSem::Wrap);
        let mk_sl = |reg: &str, cap, elem: TypeExpr| TypeExpr::Slice {
            region: reg.into(),
            cap,
            elem: Box::new(elem),
        };
        let mut m = Module::new("prueba_wide".to_string(), 1);
        let mut fnodes = Vec::new();
        let xi = m.alloc_node(Node {
            bindings: vec!["xi".into()],
            kind: NodeKind::PrimOp {
                name: "u32.add".into(),
                sem: Some(sem_u32.clone()),
                args: vec![var("xb"), var("i")],
            },
            span: sp,
        });
        fnodes.push(xi);
        let xi64 = m.alloc_node(Node {
            bindings: vec!["xi64".into()],
            kind: NodeKind::Cast { target_ty: u64_t.clone(), value: var("xi") },
            span: sp,
        });
        fnodes.push(xi64);
        let xidx = Expr::Index(Box::new(var("x")), Box::new(var("xi64")));
        let xv = m.alloc_node(Node {
            bindings: vec!["xv".into()],
            kind: NodeKind::Cast { target_ty: f32_re.clone(), value: xidx },
            span: sp,
        });
        fnodes.push(xv);
        let otro = if dos_slices {
            let yidx = Expr::Index(Box::new(var("w")), Box::new(var("xi64")));
            let wv = m.alloc_node(Node {
                bindings: vec!["wv".into()],
                kind: NodeKind::Cast { target_ty: f32_re.clone(), value: yidx },
                span: sp,
            });
            fnodes.push(wv);
            var("wv")
        } else {
            var("xv")
        };
        let prod = m.alloc_node(Node {
            bindings: vec!["sq".into()],
            kind: NodeKind::PrimOp {
                name: "f32.mul".into(),
                sem: Some(sem_re),
                args: vec![var("xv"), otro],
            },
            span: sp,
        });
        fnodes.push(prod);
        let fold_body = m.alloc_region(Region {
            nodes: fnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("sq"))]),
            term_at: WrittenAt::default(),
        });
        let h32 = m.alloc_node(Node {
            bindings: vec!["h32".into()],
            kind: NodeKind::Cast { target_ty: u32_t.clone(), value: var("h") },
            span: sp,
        });
        let xb = m.alloc_node(Node {
            bindings: vec!["xb".into()],
            kind: NodeKind::PrimOp {
                name: "u32.mul".into(),
                sem: Some(sem_u32),
                args: vec![var("h32"), var("st32")],
            },
            span: sp,
        });
        let fold = m.alloc_node(Node {
            bindings: vec!["ss".into()],
            kind: NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: f32_re.clone(),
                start: Expr::Lit(Literal::UInt(0), Some(u32_t.clone())),
                end: var("d32"),
                init: Expr::Lit(Literal::Float(0.0), Some(f32_re)),
                idx_var: "i".into(),
                body: fold_body,
                lend: Vec::new(),
            },
            span: sp,
        });
        let s = m.alloc_node(Node {
            bindings: vec!["s".into()],
            kind: NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("ss") },
            span: sp,
        });
        let par_body = m.alloc_region(Region {
            nodes: vec![h32, xb, fold, s],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s"))]),
            term_at: WrittenAt::default(),
        });
        let fn_body = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Return(vec![var("sr")]),
            term_at: WrittenAt::default(),
        });
        let mut params = vec![
            ("x".into(), mk_sl("RX", CapMode::Shr, f32_ieee.clone())),
            ("r".into(), mk_sl("RR", CapMode::Mut, f32_ieee.clone())),
            ("d32".into(), u32_t.clone()),
            ("st32".into(), u32_t),
            ("sr".into(), TypeExpr::StateToken("RR".into())),
        ];
        let mut region_params = vec!["RX".into(), "RR".into()];
        if dos_slices {
            params.push(("w".into(), mk_sl("RW", CapMode::Shr, f32_ieee)));
            region_params.push("RW".into());
        }
        let types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        m.functions.push(FnDecl {
            name: fn_name.into(),
            region_params,
            params,
            returns: vec![(None, TypeExpr::StateToken("RR".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        let out_expr = var("r");
        ranged_loop(&m, &m.functions[0], LoopKind::For, None, &out_expr, "h", par_body, &types, Hilos::Carriles)
            .expect("debe bajar par_for a Metal")
    }

    #[test]
    fn c07_wide_f32_solo_ancho_y_un_slice() {
        let ancho = emitir_row_inv_prueba("q35_row_inv_ancho", false);
        assert_eq!(ancho.lanes, 256);
        assert!(ancho.src.contains("// osir-lanes 256"), "{}", ancho.src);
        assert!(ancho.src.contains("threadgroup float osir_partial[8];"), "{}", ancho.src);
        assert!(ancho.src.contains("threadgroup uint osir_dudas[8];"), "{}", ancho.src);
        assert!(ancho.src.contains("const bool osir_hay_duda ="), "{}", ancho.src);
        assert!(ancho.src.contains("if (osir_hay_duda)"), "{}", ancho.src);
        assert!(ancho.src.contains("= osir_fma_d("), "{}", ancho.src);
        assert!(ancho.src.contains("= osir_fma_x("), "{}", ancho.src);
        assert!(ancho.src.contains("+= 256"), "{}", ancho.src);
        assert!(
            !ancho.src.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
            "no se admiten caracteres cirílicos"
        );

        let dos = emitir_row_inv_prueba("dot_ancho", true);
        assert_eq!(dos.lanes, 32);
        assert!(dos.src.contains("// osir-lanes 32"), "{}", dos.src);
        assert!(!dos.src.contains("osir_partial"), "{}", dos.src);
        assert!(!dos.src.contains("osir_dudas"), "{}", dos.src);

        let normal = emitir_row_inv_prueba("q35_row_inv", false);
        assert_eq!(normal.lanes, 32);
        assert!(normal.src.contains("// osir-lanes 32"), "{}", normal.src);
        assert!(!normal.src.contains("osir_partial"), "{}", normal.src);
        assert!(!normal.src.contains("osir_dudas"), "{}", normal.src);
    }

    #[test]
    fn l10_metal_lee4_y_cast_u32_a_u64() {
        let sp = Span::default();
        let var = |s: &str| Expr::Var(s.to_string());
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let u32_t = TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap };
        let u64_t = TypeExpr::u64_wrap();
        let sem_re = OpSem::Float(FloatSem::Reassoc { ulp: 4 });
        let sem_u32 = OpSem::Int(IntSem::Wrap);
        let mk_sl = |reg: &str, cap, elem: TypeExpr| TypeExpr::Slice {
            region: reg.into(),
            cap,
            elem: Box::new(elem),
        };
        let mut m = Module::new("prueba_l10_metal".to_string(), 1);
        let mut fnodes = Vec::new();
        let j4 = m.alloc_node(Node {
            bindings: vec!["j4".into()],
            kind: NodeKind::PrimOp {
                name: "u32.shl".into(),
                sem: Some(sem_u32.clone()),
                args: vec![var("i"), Expr::Lit(Literal::UInt(2), Some(u32_t.clone()))],
            },
            span: sp,
        });
        fnodes.push(j4);
        let xj = m.alloc_node(Node {
            bindings: vec!["xj".into()],
            kind: NodeKind::PrimOp {
                name: "u32.add".into(),
                sem: Some(sem_u32.clone()),
                args: vec![var("xb"), var("j4")],
            },
            span: sp,
        });
        fnodes.push(xj);
        let yi = m.alloc_node(Node {
            bindings: vec!["yi".into()],
            kind: NodeKind::PrimOp {
                name: "u32.add".into(),
                sem: Some(sem_u32.clone()),
                args: vec![var("xb"), var("i")],
            },
            span: sp,
        });
        fnodes.push(yi);
        let yi64 = m.alloc_node(Node {
            bindings: vec!["yi64".into()],
            kind: NodeKind::Cast { target_ty: u64_t.clone(), value: var("yi") },
            span: sp,
        });
        fnodes.push(yi64);
        let yv = m.alloc_node(Node {
            bindings: vec!["yv".into()],
            kind: NodeKind::Cast {
                target_ty: f32_re.clone(),
                value: Expr::Index(Box::new(var("y")), Box::new(var("yi64"))),
            },
            span: sp,
        });
        fnodes.push(yv);
        let mut acc = "init".to_string();
        for c in 0u64..4 {
            let idx_name = if c == 0 {
                "xj".to_string()
            } else {
                let n = format!("xi{c}");
                let nid = m.alloc_node(Node {
                    bindings: vec![n.clone()],
                    kind: NodeKind::PrimOp {
                        name: "u32.add".into(),
                        sem: Some(sem_u32.clone()),
                        args: vec![var("xj"), Expr::Lit(Literal::UInt(c), Some(u32_t.clone()))],
                    },
                    span: sp,
                });
                fnodes.push(nid);
                n
            };
            let idx64 = format!("xi64_{c}");
            let cid = m.alloc_node(Node {
                bindings: vec![idx64.clone()],
                kind: NodeKind::Cast { target_ty: u64_t.clone(), value: var(&idx_name) },
                span: sp,
            });
            fnodes.push(cid);
            let xv = format!("xv{c}");
            let vid = m.alloc_node(Node {
                bindings: vec![xv.clone()],
                kind: NodeKind::Cast {
                    target_ty: f32_re.clone(),
                    value: Expr::Index(Box::new(var("x")), Box::new(var(&idx64))),
                },
                span: sp,
            });
            fnodes.push(vid);
            if c == 0 {
                acc = xv;
            } else {
                let sum = format!("sum{c}");
                let sid = m.alloc_node(Node {
                    bindings: vec![sum.clone()],
                    kind: NodeKind::PrimOp {
                        name: "f32.add".into(),
                        sem: Some(sem_re.clone()),
                        args: vec![var(&acc), var(&xv)],
                    },
                    span: sp,
                });
                fnodes.push(sid);
                acc = sum;
            }
        }
        let prod = m.alloc_node(Node {
            bindings: vec!["prod".into()],
            kind: NodeKind::PrimOp {
                name: "f32.mul".into(),
                sem: Some(sem_re.clone()),
                args: vec![var(&acc), var("yv")],
            },
            span: sp,
        });
        fnodes.push(prod);
        let fold_body = m.alloc_region(Region {
            nodes: fnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("prod"))]),
            term_at: WrittenAt::default(),
        });
        let h32 = m.alloc_node(Node {
            bindings: vec!["h32".into()],
            kind: NodeKind::Cast { target_ty: u32_t.clone(), value: var("h") },
            span: sp,
        });
        let xb = m.alloc_node(Node {
            bindings: vec!["xb".into()],
            kind: NodeKind::PrimOp {
                name: "u32.mul".into(),
                sem: Some(sem_u32),
                args: vec![var("h32"), var("st32")],
            },
            span: sp,
        });
        let fold = m.alloc_node(Node {
            bindings: vec!["ss".into()],
            kind: NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: f32_re.clone(),
                start: Expr::Lit(Literal::UInt(0), Some(u32_t.clone())),
                end: var("d32"),
                init: Expr::Lit(Literal::Float(0.0), Some(f32_re)),
                idx_var: "i".into(),
                body: fold_body,
                lend: Vec::new(),
            },
            span: sp,
        });
        let s = m.alloc_node(Node {
            bindings: vec!["s".into()],
            kind: NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("ss") },
            span: sp,
        });
        let par_body = m.alloc_region(Region {
            nodes: vec![h32, xb, fold, s],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s"))]),
            term_at: WrittenAt::default(),
        });
        let fn_body = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Return(vec![var("sr")]),
            term_at: WrittenAt::default(),
        });
        let params = vec![
            ("x".into(), mk_sl("RX", CapMode::Shr, f32_ieee.clone())),
            ("y".into(), mk_sl("RY", CapMode::Shr, f32_ieee.clone())),
            ("r".into(), mk_sl("RR", CapMode::Mut, f32_ieee)),
            ("d32".into(), u32_t.clone()),
            ("st32".into(), u32_t),
            ("sr".into(), TypeExpr::StateToken("RR".into())),
        ];
        let types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        m.functions.push(FnDecl {
            name: "vec4_u32_metal".into(),
            region_params: vec!["RX".into(), "RY".into(), "RR".into()],
            params,
            returns: vec![(None, TypeExpr::StateToken("RR".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        let out = ranged_loop(&m, &m.functions[0], LoopKind::For, None, &var("r"), "h", par_body, &types, Hilos::Carriles)
            .expect("debe bajar par_for vectorizado a Metal");
        assert!(out.src.contains("OSIR_LEE_METAL"), "{}", out.src);
        assert!(out.src.contains("osir_lee4("), "{}", out.src);
        assert!(out.src.contains("(((ulong)(const device void*)(sl1)"), "{}", out.src);
        assert!(out.src.contains("osir_l1.x") && out.src.contains("osir_l1.w"), "{}", out.src);
        assert!(out.src.contains("osir_mag("), "{}", out.src);
        assert!(!out.src.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)), "no se admiten caracteres cirílicos");
    }
}
