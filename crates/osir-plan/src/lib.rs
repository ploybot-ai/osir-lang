//! `osir-plan`: Capa 2 de OSIR.
//! Toma un módulo `OSIR-Core` ya verificado y produce un plan explícito e inspeccionable
//! con decisiones de layout (AoS vs SoA), paralelismo/vectorización, ubicación de guardas
//! y planificación de llamadas externas cuando `R ⊥ world`.

mod cpu;
pub use cpu::{CpuSchedule, CpuVariant, PAR_MIN_PART_WORK, SPEC_MIN_P};
mod explain;
pub mod json;
mod scenario;
mod shapes;
pub use scenario::*;
pub use shapes::{AxisVolume, ShapeVolumes};
pub use explain::*;
pub use osir_core::row_kernel;
mod kernel;
pub use kernel::Kernel;

use osir_core::facts::{child_regions, for_each_expr_in_kind, terminator_exprs};
use osir_core::*;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Atributos LLVM de un parámetro puntero (slice), derivados de hechos demostrados:
/// `noalias` de la disjunción de regiones, `readonly`/`writeonly` del uso real.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PtrAttrs {
    pub noalias: bool,
    pub readonly: bool,
    pub writeonly: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChosenLayout {
    AoS,
    SoA,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionStrategy {
    SequentialStrict,
    TreeSimdReassoc { ways: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardStrategy {
    NoneProven,
    PreflightVectorized,
    /// Evalúa la guarda por bloques de `chunk_size` elementos (cabe en L1).
    /// Si un bloque contiene un elemento adversario (ej. NaN), solo ese bloque cae a `fallback`.
    ChunkedL1 { chunk_size: u64 },
    ForceFallbackOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CpuArch {
    #[default]
    Host,
    Wasm32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackend {
    Metal,
    CudaPtx,
    Wgsl,
    SpirV,
    /// HIP C, para las AMD.
    Hip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetDevice {
    Cpu,
    Gpu(GpuBackend),
    /// Selección automática basada en el punto de cruce empírico (CPU < threshold, GPU >= threshold).
    Auto {
        gpu_backend: GpuBackend,
        gpu_min_elements: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySpace {
    Host,
    DeviceGlobal,
    Unified,
}

/// Punto de cruce de `--target=auto`: con la pista de tamaño de la función hasta este
/// número de elementos va a la CPU, y desde él a la GPU.
pub const AUTO_GPU_MIN_ELEMENTS: u64 = 500_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanOptions {
    /// Destino de compilación heterogéneo (CPU o GPU desde el inicio).
    pub target: TargetDevice,
    /// Arquitectura CPU cuando `target` compila a LLVM (`Host` por defecto; `Wasm32` para WebAssembly).
    pub arch: CpuArch,
    /// Número de hilos CPU para regiones `par_map`/`par_map_reduce` (1 = secuencial SIMD).
    pub cpu_threads: u32,
    /// Permite a OSIR-Plan convertir `record<layout_free>` en SoA cuando hay campos fríos.
    pub enable_layout_free_soa: bool,
    /// Fusión de productos por fila con activación ReLU en CPU.
    pub fuse_dot_relu: bool,
    /// Permite usar la ruta rápida de `contract<guarded>` tras la guarda.
    pub enable_guarded_fast_path: bool,
    /// Permite emitir `noalias` y reordenar `foreign.call` cuando `R ⊥ world`.
    pub enable_region_disjoint_opt: bool,
    /// Tabla de decisiones en ejecución (`--runtime-table`, hoja de ruta, punto 11): los
    /// umbrales de tamaño de las decisiones que no cambian el resultado se leen de una
    /// tabla de datos que el programa puede cargar y exportar, en vez de ir como
    /// constantes en el código.
    pub runtime_table: bool,
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            target: TargetDevice::Cpu,
            arch: CpuArch::Host,
            cpu_threads: 1,
            enable_layout_free_soa: true,
            fuse_dot_relu: false,
            enable_guarded_fast_path: true,
            enable_region_disjoint_opt: true,
            runtime_table: false,
        }
    }
}

impl PlanOptions {
    pub fn wasm32() -> Self {
        Self {
            target: TargetDevice::Cpu,
            arch: CpuArch::Wasm32,
            cpu_threads: 1,
            ..Self::default()
        }
    }

    pub fn for_gpu(backend: GpuBackend) -> Self {
        Self {
            target: TargetDevice::Gpu(backend),
            ..Self::default()
        }
    }

    pub fn with_cpu_threads(mut self, threads: u32) -> Self {
        self.cpu_threads = threads.max(1);
        self
    }

    pub fn auto_heterogeneous(gpu_backend: GpuBackend) -> Self {
        Self {
            target: TargetDevice::Auto {
                gpu_backend,
                gpu_min_elements: AUTO_GPU_MIN_ELEMENTS,
            },
            ..Self::default()
        }
    }

    /// Configuración de ablación `OSIR-base`: desactiva las optimizaciones semánticas
    /// específicas de OSIR para verificar paridad con LLVM `-O3` estándar.
    pub fn baseline_ablation() -> Self {
        Self {
            target: TargetDevice::Cpu,
            arch: CpuArch::Host,
            cpu_threads: 1,
            enable_layout_free_soa: false,
            fuse_dot_relu: false,
            enable_guarded_fast_path: false,
            enable_region_disjoint_opt: false,
            runtime_table: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FunctionPlan {
    pub materialize_full: bool,
    /// Reparto por filas en bibliotecas generadas con --target=auto.
    pub dynamic_devices: bool,
    /// Abre varios de esos bucles, y lo que miran del entorno se lee una vez. Véase [`mark_loop_env`].
    pub loop_env: bool,
    /// Paralelizar en la CPU bucles secuenciales demostrados: prefijos por bloques,
    /// tablas de última posición, histogramas, productores de bloques y la fusión de
    /// fases de LZ4. Con `--target=cpu` o `auto` y más de un hilo.
    pub auto_scan: bool,
    /// Bajar los productos de matrices (`par_for` de un `fold` de productos) a un
    /// micronúcleo por bloques (osir-llvm, `auto_gemm`). Solo en CPU.
    pub auto_gemm: bool,
    /// Bloques de esos productos: `[mc, kc, pg]` = filas de A por unidad (múltiplo de 6),
    /// tramo de K que se acumula de una vez y paneles de 16 columnas por unidad. No
    /// cambian el resultado; las pruebas los achican para cubrir los bordes.
    pub gemm_block: [u64; 3],
    pub gemm_shapes: std::collections::BTreeMap<(u32, u32), [u64; 3]>,
    /// Esos productos con SME (aarch64): teselas de ZA de 32×32 con `FMOPA`, A empaquetada
    /// por K en una pasada aparte. Mismos bits que el micronúcleo de NEON (FMA con un
    /// redondeo, en el orden de K). Solo para la CPU en que se compila, si tiene SME con
    /// vectores de streaming de 512 bits (lo pone osirc): el código no lleva guarda.
    pub gemm_sme: bool,
    /// Forma H,D,B de una reescritura verificada de atención relativa.
    pub tiled_attention: Option<[u64; 3]>,
    pub softmax_interleave: u32,
    /// SME2 además de SME: los productos con códigos de 4 bits en paneles de 64 filas van
    /// con `LUTI4` y `FMLA` sobre ZA (osir-llvm, `auto_gemm::nibble`). Lo pone osirc.
    pub gemm_sme2: bool,
    pub kernel: Kernel,
    pub storage: BlockStorage,
    pub ranges: RangePolicy,
    pub affinity: CpuAffinity,
    pub cpu_schedule: Option<CpuSchedule>,
    pub cpu_rules: Vec<CpuRule>,
    pub local_shapes: Vec<(u32, u32)>,
    pub cpu_variants: Vec<CpuVariant>,
    pub dot_relu_pairs: Vec<(NodeId, NodeId)>,
    /// Formas (entradas, filas) que admiten fusión. Vacío con pares = fusión forzada.
    pub dot_relu_shapes: Vec<(u32, u32)>,
    pub fn_name: String,
    pub target: TargetDevice,
    pub memory_space: MemorySpace,
    pub cpu_threads: u32,
    pub gpu_threadgroup_size: Option<u32>,
    pub record_layouts: HashMap<String, (ChosenLayout, Vec<String>)>,
    pub reduction_strategy: ReductionStrategy,
    pub guard_strategy: GuardStrategy,
    pub hoist_foreign_calls: bool,
    /// `true` solo si **todos** los parámetros slice son `noalias` (usado por las
    /// plantillas especializadas, que comparten un único atributo).
    pub emit_noalias_params: bool,
    /// Atributos por parámetro slice (usados por el lowering genérico).
    pub param_attrs: HashMap<String, PtrAttrs>,
    /// Por qué se quitaron las reglas y variantes de CPU, si se quitaron
    /// ([`FunctionPlan::drop_cpu_hints`]).
    pub cpu_hints_off: Option<&'static str>,
    /// Versiones por tamaño y uso de las pistas ([`ModulePlan::explain`]); `None` si no
    /// se ha pedido.
    pub explain: Option<Explanation>,
    /// Umbrales leídos de la tabla de decisiones en ejecución ([`PlanOptions::runtime_table`]).
    pub runtime_table: bool,
    /// Rama de cada `variant` fijada al compilar (`--variant=función:rama`): solo se
    /// genera esa rama, sin comprobaciones.
    pub variant_force: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ModulePlan {
    pub module_name: String,
    pub options: PlanOptions,
    pub functions: Vec<FunctionPlan>,
    pub graph_profiles: Vec<GraphProfile>,
}

/// Private, verified implementations. They never enter the public ABI.
#[derive(Debug, Clone)]
pub struct GraphProfile {
    pub name: String,
    pub reports: Vec<String>,
    pub kernels: Vec<GraphKernel>,
}

#[derive(Debug, Clone)]
pub struct GraphKernel {
    pub module: Module,
    pub functions: Vec<FunctionPlan>,
    /// Exact lengths in ABI order, including selection, weights and output.
    pub lengths: Vec<Vec<u64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionBackend {
    Vector,
    Sme,
}

impl FunctionPlan {
    /// Se consulta tras aplicar las opciones de la máquina y del autor.
    pub fn attention_backend(&self) -> Option<AttentionBackend> {
        let [_, d, b] = self.tiled_attention?;
        if self.target != TargetDevice::Cpu || !self.auto_gemm || self.materialize_full || d > 128 {
            return None;
        }
        match self.gemm_block {
            [6, _, 1] if d.is_multiple_of(16) => Some(AttentionBackend::Vector),
            [32, _, 2] if self.gemm_sme && d.is_multiple_of(32) && b >= 32 => Some(AttentionBackend::Sme),
            _ => None,
        }
    }
}

impl ModulePlan {
    pub fn to_yaml(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "module: {}", self.module_name);
        let _ = writeln!(
            out,
            "options: {{ layout_free_soa: {}, guarded_fast: {}, region_disjoint: {} }}",
            self.options.enable_layout_free_soa,
            self.options.enable_guarded_fast_path,
            self.options.enable_region_disjoint_opt
        );
        let _ = writeln!(out, "functions:");
        for f in &self.functions {
            let _ = writeln!(out, "  - name: {}", f.fn_name);
            let _ = writeln!(out, "    kernel: {:?}", f.kernel);
            if f.materialize_full || f.gemm_block != Schedule::default().block || !f.gemm_shapes.is_empty() {
                let _ = writeln!(out, "    gemm_block: {:?}\n    materialize_full: {}", f.gemm_block, f.materialize_full);
            }
            if f.tiled_attention.is_some() {
                let backend = match f.attention_backend() {
                    Some(AttentionBackend::Vector) => "vector_6x16",
                    Some(AttentionBackend::Sme) => "sme_32x32",
                    None => "core",
                };
                let _ = writeln!(out, "    relative_attention: {backend}");
                if f.softmax_interleave != 0 && f.attention_backend() == Some(AttentionBackend::Sme) {
                    let _ = writeln!(out, "    relative_attention_overlap: previous_row_softmax");
                }
            }
            if !f.gemm_shapes.is_empty() {
                let _ = writeln!(out, "    gemm_shapes:");
                for ((k, n), [mc, kc, pg]) in &f.gemm_shapes {
                    let _ = writeln!(out, "      - {{ k: {k}, n: {n}, tile: [{mc}, {}, {kc}], source: author }}", pg * 16);
                }
            }
            if f.storage != BlockStorage::default() {
                let _ = writeln!(out, "    block_storage_requested: {{ layout_auto: {}, compress_auto: {} }}",
                    f.storage.layout, f.storage.compress);
                if f.storage.compressed_bytes != 0 {
                    let _ = writeln!(out, "    compressed_cache_bytes: {}", f.storage.compressed_bytes);
                }
            }
            if f.affinity != CpuAffinity::System {
                let _ = writeln!(out, "    cpu_affinity_requested: {}", f.affinity.name());
            }
            if f.ranges != RangePolicy::default() {
                let r = f.ranges;
                let _ = writeln!(out, "    cpu_ranges_requested: {{ partition: {}, group: {}, batch: {} }}",
                    r.partition, r.group, r.batch);
            }
            if f.softmax_interleave != 0 {
                let _ = writeln!(out, "    softmax_interleave_requested: {}", f.softmax_interleave);
            }
            if f.dot_relu_shapes.is_empty() {
                let _ = writeln!(out, "    fused_dot_relu: {}", f.dot_relu_pairs.len());
            } else {
                let _ = writeln!(out, "    adaptive_dot_relu: {}", f.dot_relu_pairs.len());
                let _ = writeln!(out, "    fallback: separate");
                let _ = writeln!(out, "    fuse_if_input_rows:");
                for (d, n) in &f.dot_relu_shapes {
                    let _ = writeln!(out, "      - [{d}, {n}]");
                }
            }
            let _ = writeln!(out, "    target: {:?}", f.target);
            let _ = writeln!(out, "    memory_space: {:?}", f.memory_space);
            let _ = writeln!(out, "    cpu_threads: {}", f.cpu_threads);
            if !f.cpu_rules.is_empty() || !f.cpu_variants.is_empty() {
                let _ = writeln!(out, "    cpu_fallback: default");
            }
            if !f.cpu_rules.is_empty() {
                let _ = writeln!(out, "    cpu_author_rules:");
                for r in &f.cpu_rules {
                    let _ = writeln!(out, "      - {{ dim: {}, rows: {}, strategy: {} }}",
                        r.dim, r.rows, r.strategy.name());
                }
            }
            if !f.cpu_variants.is_empty() {
                let _ = writeln!(out, "    cpu_variants:");
                for v in &f.cpu_variants {
                    let source = if f.is_author_variant(v.dim, v.rows) { "author" } else { "profile" };
                    let s = v.schedule;
                    let affinity = if s.affinity == CpuAffinity::System {
                        String::new()
                    } else {
                        format!(", affinity: {}", s.affinity.name())
                    };
                    let _ = writeln!(out, "      - {{ dim: {}, rows: {}, threads: {}, parts_per_thread: {}, fold_width: {}, interleave: {}{affinity}, source: {source} }}",
                        v.dim, v.rows, s.threads, s.parts_per_thread, s.width, s.interleave);
                }
            }
            if let Some(tg) = f.gpu_threadgroup_size {
                let _ = writeln!(out, "    gpu_threadgroup_size: {tg}");
            }
            let _ = writeln!(out, "    hoist_foreign_calls: {}", f.hoist_foreign_calls);
            let _ = writeln!(out, "    emit_noalias_params: {}", f.emit_noalias_params);
            let mut attr_names: Vec<&String> = f.param_attrs.keys().collect();
            attr_names.sort();
            if !attr_names.is_empty() {
                let _ = writeln!(out, "    param_attrs:");
            }
            for p in attr_names {
                let a = f.param_attrs[p];
                let _ = writeln!(
                    out,
                    "      {p}: {{ noalias: {}, readonly: {}, writeonly: {} }}",
                    a.noalias, a.readonly, a.writeonly
                );
            }
            let _ = writeln!(out, "    reduction: {:?}", f.reduction_strategy);
            let _ = writeln!(out, "    guard: {:?}", f.guard_strategy);
            let _ = writeln!(out, "    layouts:");
            let mut layouts: Vec<_> = f.record_layouts.iter().collect();
            layouts.sort_by(|a, b| a.0.cmp(b.0));
            for (tname, (lay, hot_fields)) in layouts {
                let _ = writeln!(
                    out,
                    "      {tname}: {{ layout: {:?}, hot_fields: {:?} }}",
                    lay, hot_fields
                );
            }
            if let Some(ex) = &f.explain {
                explanation_yaml(ex, &mut out);
            }
        }
        out
    }
}

/// Los datos de [`Explanation`] dentro de la entrada YAML de la función.
fn explanation_yaml(ex: &Explanation, out: &mut String) {
    let list = |ks: &[u64]| ks.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
    if ex.size_versions.is_empty() {
        let _ = writeln!(out, "    size_versions: []");
    } else {
        let _ = writeln!(out, "    size_versions:");
    }
    for s in &ex.size_versions {
        let volume = s.volume.map_or("null".to_string(), |v| format!("[{}, {}]", v.lo, v.hi));
        let _ = writeln!(
            out,
            "      - {{ loop_out: {:?}, size: {:?}, acc: {:?}, max_k: {}, volume: {volume}, versions: [{}], compact: [{}], fallback: general }}",
            s.out,
            s.size,
            s.acc,
            s.max_k,
            list(&s.ks),
            list(&s.compact)
        );
    }
    if let Some(note) = &ex.size_note {
        let _ = writeln!(out, "    size_versions_note: {note:?}");
    }
    if ex.hints.is_empty() {
        let _ = writeln!(out, "    hints: []");
    } else {
        let _ = writeln!(out, "    hints:");
    }
    for h in &ex.hints {
        let _ = writeln!(
            out,
            "      - {{ hint: {:?}, used: {}, why: {:?} }}",
            h.hint, h.used, h.why
        );
    }
    // Solo en funciones con `alt`: el plan de las demás no cambia.
    if !ex.alts.is_empty() {
        let _ = writeln!(out, "    alts:");
    }
    for a in &ex.alts {
        let select = a.select.as_ref().map_or("null".to_string(), |s| format!("{s:?}"));
        let _ = writeln!(out, "      - {{ branches: {}, select: {select} }}", a.branches);
    }
}

/// Funciones que exporta un módulo compilado con `--runtime-table` (tabla de decisiones
/// en ejecución): `(cargar, exportar)`, con el nombre del módulo apto para un símbolo C.
pub fn runtime_table_api(module: &Module) -> (String, String) {
    let m: String = module.name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    (format!("osir_tabla_cargar_{m}"), format!("osir_tabla_exportar_{m}"))
}

/// Funciones de la ABI de `variant` de un módulo: `(elegida, forzar)`.
pub fn variant_api(module: &Module) -> (String, String) {
    let m: String = module.name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    (format!("osir_variante_elegida_{m}"), format!("osir_variante_forzar_{m}"))
}

/// Marca con `loop_env` las funciones que abren más de un bucle con reparto entre dispositivos,
/// ellas o las que llaman: en ellas el runtime lee el entorno una vez y no una por bucle. Quedan
/// fuera las que llegan a código externo, que puede cambiarlo y esperar que se note. Se llama con
/// `dynamic_devices` ya puesto.
pub fn mark_loop_env(module: &Module, plan: &mut ModulePlan) {
    /// `loops`: 0, 1 o 2, que es «más de uno».
    #[derive(Clone, Copy, PartialEq)]
    struct Reach {
        loops: u8,
        foreign: bool,
    }
    let devices: HashSet<&str> = plan.functions.iter().filter(|f| f.dynamic_devices).map(|f| f.fn_name.as_str()).collect();
    if devices.is_empty() {
        return;
    }
    let mut reach: HashMap<&str, Reach> = module.functions.iter().map(|f| (f.name.as_str(), Reach { loops: 0, foreign: false })).collect();
    // Los valores solo suben, así que acaba también con funciones que se llaman entre sí.
    loop {
        let mut changed = false;
        for f in &module.functions {
            let mut now = Reach { loops: 0, foreign: false };
            let mut stack = vec![(f.body, false)];
            while let Some((region, repeated)) = stack.pop() {
                for &nid in &module.region(region).nodes {
                    let kind = &module.node(nid).kind;
                    let mut call = |callee: &str, repeated: bool| {
                        // Lo que no está en el módulo puede ser cualquier cosa.
                        let to = reach.get(callee).copied().unwrap_or(Reach { loops: 0, foreign: true });
                        now.loops = (now.loops + to.loops * (1 + repeated as u8)).min(2);
                        now.foreign |= to.foreign;
                    };
                    match kind {
                        NodeKind::Call { callee, .. } if callee != BATCH_DOT_F32 => call(callee, repeated),
                        // Sus tres funciones se llaman una vez por bloque.
                        NodeKind::Io { op: IoOp::Stream, regions, .. } => regions.iter().for_each(|callee| call(callee, true)),
                        NodeKind::ForeignCall { .. } => now.foreign = true,
                        // Dentro de otro bucle no se reparten.
                        NodeKind::ParMap { .. } | NodeKind::ParFor { .. } | NodeKind::ParBlocks { .. } if !repeated && devices.contains(f.name.as_str()) => {
                            now.loops = (now.loops + 1).min(2);
                        }
                        _ => {}
                    }
                    let once = matches!(kind, NodeKind::Gamma { .. } | NodeKind::Contract { .. } | NodeKind::Alt { .. } | NodeKind::Variant { .. });
                    stack.extend(child_regions(kind).into_iter().map(|r| (r, repeated || !once)));
                }
            }
            let slot = reach.get_mut(f.name.as_str()).expect("function of the module");
            changed |= *slot != now;
            *slot = now;
        }
        if !changed {
            break;
        }
    }
    for f in &mut plan.functions {
        f.loop_env = reach.get(f.fn_name.as_str()).is_some_and(|r| r.loops > 1 && !r.foreign);
    }
}

pub fn plan_module(module: &Module, options: PlanOptions) -> ModulePlan {
    let mut functions = Vec::new();
    for f in &module.functions {
        let mut plan = plan_function(module, f, options);
        if plan.target == TargetDevice::Cpu {
            if let Some(policy) = module.schedules.get(&f.name) {
                plan.storage = policy.storage;
                plan.ranges = policy.ranges;
                plan.affinity = policy.affinity;
                plan.gemm_block = policy.block;
                if policy.tiled_attention {
                    plan.tiled_attention = module.relative_attention.get(&f.name).copied();
                }
                plan.gemm_shapes.clone_from(&policy.gemm_shapes);
                plan.softmax_interleave = policy.softmax_interleave;
                plan.materialize_full = policy.full;
                if let Some(n) = policy.threads {
                    plan.cpu_threads = n.min(plan.cpu_threads);
                    // A serial schedule must use the same scan as --threads=1.
                    plan.auto_scan &= plan.cpu_threads > 1;
                }
                for (&(dim, rows), choice) in &policy.shapes {
                    if choice.threads <= plan.cpu_threads {
                        plan.local_shapes.push((dim, rows));
                        plan.cpu_variants.push(CpuVariant {
                            dim, rows,
                            schedule: CpuSchedule {
                                affinity: choice.affinity.unwrap_or(policy.affinity),
                                threads: choice.threads,
                                parts_per_thread: choice.parts,
                                width: choice.width,
                                interleave: choice.interleave,
                            },
                        });
                    }
                }
            }
            plan.set_rules(&module.region(f.body).hints);
        }
        functions.push(plan);
    }
    unify_shared_layouts(module, options, &mut functions);
    ModulePlan {
        module_name: module.name.clone(),
        options,
        functions,
        graph_profiles: vec![],
    }
}

/// Un slice de `record` que se pasa a otra función del módulo tiene que tener el mismo
/// layout en las dos: para esos tipos, los campos calientes son la unión de los de todas
/// las funciones y la decisión AoS/SoA se toma una vez para todo el módulo.
fn unify_shared_layouts(module: &Module, options: PlanOptions, functions: &mut [FunctionPlan]) {
    let mut shared: HashSet<String> = HashSet::new();
    for f in &module.functions {
        let mut stack = vec![f.body];
        while let Some(rid) = stack.pop() {
            for &nid in &module.region(rid).nodes {
                let kind = &module.node(nid).kind;
                if let NodeKind::Call { callee, .. } = kind
                    && let Some(callee) = module.find_function(callee)
                {
                    for (_, pty) in &callee.params {
                        if let TypeExpr::Slice { elem, .. } = pty
                            && let TypeExpr::Named(t) = elem.as_ref()
                        {
                            shared.insert(t.clone());
                        }
                    }
                }
                stack.extend(child_regions(kind));
            }
        }
    }
    for tname in shared {
        let Some(td) = module.find_type(&tname) else {
            continue;
        };
        let leaves = record_leaves(module, &tname)
            .map(|ls| ls.iter().map(Leaf::name).collect::<Vec<_>>())
            .unwrap_or_default();
        let mut hot: Vec<String> = Vec::new();
        for fp in functions.iter() {
            if let Some((_, h)) = fp.record_layouts.get(&tname) {
                for l in h {
                    if !hot.contains(l) {
                        hot.push(l.clone());
                    }
                }
            }
        }
        hot.sort_by_key(|l| leaves.iter().position(|x| x == l));
        let layout = choose_layout(options, td.layout, hot.len() < leaves.len());
        for fp in functions.iter_mut() {
            fp.record_layouts.insert(tname.clone(), (layout, hot.clone()));
        }
    }
}

/// Elementos por bloque de una guarda. Entre bloques hay que juntar la suma y mirar la guarda,
/// que con 256 `f32` cuesta un 18 % en un Zen 2, así que se cogen todos los que dejan sitio de
/// sobra en la L1. Con más de 1024 solo se tarda más en abandonar.
fn guard_chunk(module: &Module, f: &FnDecl) -> u64 {
    let width = |ty: &TypeExpr| match ty {
        TypeExpr::Bool | TypeExpr::Int { width: IntWidth::W8, .. } => 1,
        TypeExpr::Int { width: IntWidth::W16, .. } | TypeExpr::Float { width: FloatWidth::F16, .. } => 2,
        TypeExpr::Int { width: IntWidth::W32, .. } | TypeExpr::Float { width: FloatWidth::F32, .. } => 4,
        _ => 8,
    };
    let bytes: u64 = f
        .params
        .iter()
        .map(|(_, ty)| match ty {
            TypeExpr::Slice { elem, .. } => match &**elem {
                TypeExpr::Named(record) => record_leaves(module, record).map_or(64, |l| l.iter().map(|l| width(&l.ty)).sum()),
                ty => width(ty),
            },
            _ => 0,
        })
        .sum();
    let fit = (8 << 10) / bytes.max(1);
    if fit >= 1024 { 1024 } else if fit >= 512 { 512 } else { 256 }
}

fn choose_layout(options: PlanOptions, mode: LayoutMode, has_cold_fields: bool) -> ChosenLayout {
    if options.enable_layout_free_soa && mode == LayoutMode::LayoutFree && has_cold_fields {
        ChosenLayout::SoA
    } else {
        ChosenLayout::AoS
    }
}

/// Tipos `record` cuyos elementos completos escribe la función: los de sus slices
/// mutables y los de sus `region.alloc`. No hay escritura de un solo campo, así que
/// escribir un elemento escribe todas sus hojas, que pasan a ser calientes.
fn written_records(module: &Module, f: &FnDecl) -> HashSet<String> {
    let mut out = HashSet::new();
    for (_, pty) in &f.params {
        if let TypeExpr::Slice { cap: CapMode::Mut | CapMode::Own, elem, .. } = pty
            && let TypeExpr::Named(t) = elem.as_ref()
        {
            out.insert(t.clone());
        }
    }
    let mut stack = vec![f.body];
    while let Some(rid) = stack.pop() {
        for &nid in &module.region(rid).nodes {
            let kind = &module.node(nid).kind;
            if let NodeKind::RegionAlloc { elem_ty: TypeExpr::Named(t), .. } = kind {
                out.insert(t.clone());
            }
            stack.extend(child_regions(kind));
        }
    }
    out
}

/// El perfil ya ha sido validado para la CPU, el compilador y los hilos actuales.
/// Reutiliza exactamente las comprobaciones estructurales de la fusión explícita.
pub fn plan_with_dot_relu_profile(
    module: &Module,
    mut options: PlanOptions,
    winners: &[(u32, u32)],
) -> ModulePlan {
    options.fuse_dot_relu = !winners.is_empty();
    let mut plan = plan_module(module, options);
    for f in &mut plan.functions {
        if !f.dot_relu_pairs.is_empty() {
            f.dot_relu_shapes.extend_from_slice(winners);
        }
    }
    plan
}

fn plan_function(module: &Module, f: &FnDecl, options: PlanOptions) -> FunctionPlan {
    let mut used_fields: HashSet<String> = HashSet::new();
    let mut has_reassoc_reduce = false;
    let mut has_guarded_contract = false;
    let mut has_proven_contract = false;

    inspect_region(
        module,
        f.body,
        &mut used_fields,
        &mut has_reassoc_reduce,
        &mut has_guarded_contract,
        &mut has_proven_contract,
    );

    // 1. Decisión de layout AoS vs SoA para tipos `layout_free`:
    // Si existen campos fríos (no leídos en el bucle caliente) y `enable_layout_free_soa`
    // está activo, elegir SoA elimina tráfico de memoria muerto en caché L1/L2.
    // Las hojas de un registro anidado se nombran con su ruta (`a.x`). Una hoja está
    // caliente si se leen todos los campos de su ruta o si la función escribe
    // elementos completos de ese tipo.
    let written = written_records(module, f);
    let mut record_layouts = HashMap::new();
    for td in &module.types {
        let leaves = record_leaves(module, &td.name).unwrap_or_else(|| {
            td.fields
                .iter()
                .map(|(n, t)| Leaf { path: vec![n.clone()], ty: t.clone() })
                .collect()
        });
        let hot: Vec<String> = leaves
            .iter()
            .filter(|l| written.contains(&td.name) || l.path.iter().all(|p| used_fields.contains(p)))
            .map(Leaf::name)
            .collect();
        let layout = choose_layout(options, td.layout, hot.len() < leaves.len());
        record_layouts.insert(td.name.clone(), (layout, hot));
    }

    // 2. Estrategia de reducción numérica (respetando contrato f64<ieee754> vs f64<reassoc>).
    let reduction_strategy = if has_reassoc_reduce {
        ReductionStrategy::TreeSimdReassoc { ways: 4 }
    } else {
        ReductionStrategy::SequentialStrict
    };

    // La primera pista de tamaño del cuerpo decide entre CPU y GPU en modo Auto.
    let typical_hi = auto_size_hint(module, f).map_or(0, |(_, hi)| hi);

    let resolved_target = match options.target {
        TargetDevice::Auto {
            gpu_backend,
            gpu_min_elements,
        } => {
            if typical_hi >= gpu_min_elements {
                TargetDevice::Gpu(gpu_backend)
            } else {
                TargetDevice::Cpu
            }
        }
        other => other,
    };

    // 3. Estrategia de guardas epistémicas.
    let guard_strategy = if has_guarded_contract {
        if options.enable_guarded_fast_path {
            match resolved_target {
                TargetDevice::Cpu => GuardStrategy::ChunkedL1 { chunk_size: guard_chunk(module, f) },
                TargetDevice::Gpu(_) | TargetDevice::Auto { .. } => {
                    GuardStrategy::PreflightVectorized
                }
            }
        } else {
            GuardStrategy::ForceFallbackOnly
        }
    } else if has_proven_contract {
        GuardStrategy::NoneProven
    } else {
        GuardStrategy::ForceFallbackOnly
    };

    // 4. Aliasing: `noalias` por parámetro solo cuando la disjunción está demostrada
    //    (cláusulas `where` + herencia por `subregion`) frente a todo otro parámetro con
    //    el que pueda haber escritura, y frente a `world` si hay llamadas externas.
    let facts = RegionFacts::from_where(&f.where_clauses);
    let mut access: HashMap<String, Access> = HashMap::new();
    let mut has_foreign = false;
    let shr_params: HashSet<String> = f
        .params
        .iter()
        .filter_map(|(n, t)| match t {
            TypeExpr::Slice { cap: CapMode::Shr, .. } => Some(n.clone()),
            _ => None,
        })
        .collect();
    let allow_shr_readonly = !fn_reaches_foreign(module, f);
    scan_slice_access(module, f.body, &shr_params, allow_shr_readonly, &mut access, &mut has_foreign);
    let slice_params: Vec<(String, String)> = f
        .params
        .iter()
        .filter_map(|(n, t)| match t {
            TypeExpr::Slice { region, .. } => Some((n.clone(), region.clone())),
            _ => None,
        })
        .collect();
    // Otros hilos pueden leer y escribir un slice `atomic(...)` mientras la función
    // corre: ni `noalias` ni `readonly`.
    let atomic_params: HashSet<&String> = f
        .params
        .iter()
        .filter(|(_, t)| matches!(t, TypeExpr::Slice { cap: CapMode::Atomic(_), .. }))
        .map(|(n, _)| n)
        .collect();
    let mut param_attrs = HashMap::new();
    for (p, rp) in &slice_params {
        let ap = access.get(p).copied().unwrap_or_default();
        let disjoint_from_others = slice_params.iter().all(|(q, rq)| {
            if q == p {
                return true;
            }
            let aq = access.get(q).copied().unwrap_or_default();
            (!ap.written && !aq.written) || facts.is_disjoint(rp, rq)
        });
        let safe_wrt_world = !has_foreign || facts.is_disjoint(rp, "world");
        let shared = atomic_params.contains(p);
        param_attrs.insert(
            p.clone(),
            PtrAttrs {
                noalias: options.enable_region_disjoint_opt && disjoint_from_others && safe_wrt_world && !shared,
                readonly: !ap.written && !shared,
                writeonly: ap.written && !ap.read && !shared,
            },
        );
    }
    let all_noalias =
        !slice_params.is_empty() && slice_params.iter().all(|(p, _)| param_attrs[p].noalias);
    // Reordenar una `foreign.call` respecto a los bucles solo es legal si ninguna
    // región accedida por la función puede ser observada desde `world`.
    let all_disjoint_from_world = !slice_params.is_empty()
        && slice_params
            .iter()
            .all(|(_, r)| facts.is_disjoint(r, "world"));

    let (memory_space, gpu_threadgroup_size) = match resolved_target {
        TargetDevice::Cpu => (MemorySpace::Host, None),
        TargetDevice::Gpu(GpuBackend::Metal) => (MemorySpace::Unified, Some(256)),
        TargetDevice::Gpu(GpuBackend::CudaPtx | GpuBackend::Wgsl | GpuBackend::SpirV | GpuBackend::Hip)
        | TargetDevice::Auto { .. } => (MemorySpace::DeviceGlobal, Some(256)),
    };

    FunctionPlan {
        dynamic_devices: false,
        loop_env: false,
        // Solo usan la CPU y dan los mismos bytes: valen también sin reparto entre dispositivos.
        auto_scan: options.cpu_threads > 1
            && matches!(options.target, TargetDevice::Cpu | TargetDevice::Auto { .. }),
        auto_gemm: !matches!(resolved_target, TargetDevice::Gpu(_)),
        materialize_full: false,
        gemm_block: Schedule::default().block,
        gemm_shapes: Default::default(),
        gemm_sme: false,
        tiled_attention: None,
        softmax_interleave: 0,
        gemm_sme2: false,
        kernel: kernel::select(module, f),
        cpu_rules: Vec::new(),
        local_shapes: Vec::new(),
        storage: BlockStorage::default(),
        ranges: RangePolicy::default(),
        affinity: CpuAffinity::System,
        cpu_schedule: None,
        cpu_variants: Vec::new(),
        dot_relu_shapes: Vec::new(),
        dot_relu_pairs: if options.fuse_dot_relu && resolved_target == TargetDevice::Cpu {
            kernel::dot_relu_pairs(module, f)
        } else {
            Vec::new()
        },
        fn_name: f.name.clone(),
        target: resolved_target,
        memory_space,
        cpu_threads: options.cpu_threads,
        gpu_threadgroup_size,
        record_layouts,
        reduction_strategy,
        guard_strategy,
        hoist_foreign_calls: options.enable_region_disjoint_opt && all_disjoint_from_world,
        emit_noalias_params: all_noalias,
        param_attrs,
        cpu_hints_off: None,
        explain: None,
        runtime_table: options.runtime_table && resolved_target == TargetDevice::Cpu,
        variant_force: None,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Access {
    read: bool,
    written: bool,
}

/// ¿Puede `f` llegar directa o transitivamente a una `foreign.call` dentro del módulo?
fn fn_reaches_foreign(m: &Module, f: &FnDecl) -> bool {
    fn walk(m: &Module, rid: RegionId, seen: &mut HashSet<String>) -> bool {
        let reg = m.region(rid);
        for &nid in &reg.nodes {
            let kind = &m.node(nid).kind;
            match kind {
                NodeKind::ForeignCall { .. } => return true,
                NodeKind::Call { callee, .. } => {
                    if seen.insert(callee.clone())
                        && let Some(cf) = m.find_function(callee)
                        && walk(m, cf.body, seen)
                    {
                        return true;
                    }
                }
                _ => {}
            }
            for sub in child_regions(kind) {
                if walk(m, sub, seen) {
                    return true;
                }
            }
        }
        false
    }
    let mut seen = HashSet::from([f.name.clone()]);
    walk(m, f.body, &mut seen)
}

/// Recorre todo el cuerpo de la función y registra qué parámetros slice se leen y/o
/// escriben. En código OSIR verificado sin `foreign.call` alcanzable, un parámetro `shr`
/// (y cualquier derivado suyo por `slice.sub`/`region.view`/`region.freeze`/`region.split`
/// o llamada a un parámetro `shr`) nunca puede escribirse.
fn scan_slice_access(
    m: &Module,
    rid: RegionId,
    shr_params: &HashSet<String>,
    allow_shr_readonly: bool,
    access: &mut HashMap<String, Access>,
    has_foreign: &mut bool,
) {
    fn var_name(e: &Expr) -> Option<&str> {
        match e {
            Expr::Var(n) => Some(n),
            _ => None,
        }
    }
    fn mark_index_reads(e: &Expr, access: &mut HashMap<String, Access>) {
        match e {
            Expr::Index(base, idx) => {
                if let Expr::Var(n) = base.as_ref() {
                    access.entry(n.clone()).or_default().read = true;
                }
                mark_index_reads(base, access);
                mark_index_reads(idx, access);
            }
            Expr::Field(base, _) => mark_index_reads(base, access),
            Expr::Var(_) | Expr::Lit(..) => {}
        }
    }

    let reg = m.region(rid);
    for &nid in &reg.nodes {
        let kind = &m.node(nid).kind;
        // Con tramos (`spans = src`), el `theta_seq` lee `src` y también su salida (la
        // copia de lo ya escrito): ninguna de las dos es `writeonly`.
        if let NodeKind::ThetaSeq { spans: Some(e), out_slice, .. } = kind {
            for n in [var_name(e), var_name(out_slice)].into_iter().flatten() {
                access.entry(n.to_string()).or_default().read = true;
            }
        }
        match kind {
            NodeKind::ParMap {
                in_slice, out_slice, ..
            }
            | NodeKind::ParCompact {
                in_slice, out_slice, ..
            }
            | NodeKind::ParMapReduce {
                in_slice, out_slice, ..
            }
            | NodeKind::ThetaSeq {
                in_slice, out_slice, ..
            } => {
                if let Some(n) = var_name(in_slice) {
                    access.entry(n.to_string()).or_default().read = true;
                }
                if let Some(n) = var_name(out_slice) {
                    access.entry(n.to_string()).or_default().written = true;
                }
            }
            NodeKind::ParFor { out_slice, .. } => {
                if let Some(n) = var_name(out_slice) {
                    access.entry(n.to_string()).or_default().written = true;
                }
            }
            NodeKind::Load { slice, .. } => {
                if let Some(n) = var_name(slice) {
                    access.entry(n.to_string()).or_default().read = true;
                }
            }
            NodeKind::Store { slice, .. } => {
                if let Some(n) = var_name(slice) {
                    access.entry(n.to_string()).or_default().written = true;
                }
            }
            // Cada vuelta lee y escribe su bloque.
            NodeKind::ParBlocks { outs, .. } => {
                for n in outs.iter().filter_map(|o| var_name(&o.slice)) {
                    let e = access.entry(n.to_string()).or_default();
                    e.read = true;
                    e.written = true;
                }
            }
            // Las vistas/subrangos de un slice `mut`/`own` pueden escribirse por su cuenta;
            // los de un parámetro `shr` sin `foreign.call` alcanzable son estrictamente solo lectura.
            NodeKind::RegionSplit { slice, .. }
            | NodeKind::SliceSub { slice, .. }
            | NodeKind::RegionFreeze { slice, .. }
            | NodeKind::RegionView { slice, .. } => {
                if let Some(n) = var_name(slice) {
                    let e = access.entry(n.to_string()).or_default();
                    e.read = true;
                    if !(allow_shr_readonly && shr_params.contains(n)) {
                        e.written = true;
                    }
                }
            }
            NodeKind::AtomicRmw { slice, .. }
            | NodeKind::AtomicCas { slice, .. } => {
                if let Some(n) = var_name(slice) {
                    let e = access.entry(n.to_string()).or_default();
                    e.read = true;
                    e.written = true;
                }
            }
            // Lo que recibe un `io.stream` llega a sus funciones, como en una llamada.
            NodeKind::Io { op: IoOp::Stream, args, .. } => {
                for n in args.iter().filter_map(var_name) {
                    let e = access.entry(n.to_string()).or_default();
                    e.read = true;
                    if !(allow_shr_readonly && shr_params.contains(n)) {
                        e.written = true;
                    }
                }
            }
            NodeKind::Io { op, args, .. } => {
                if let Some(n) = op.buffer().and_then(|i| var_name(&args[i])) {
                    let e = access.entry(n.to_string()).or_default();
                    e.read = true;
                    e.written |= op.writes_buffer();
                }
            }
            NodeKind::Call { callee, args, .. } if callee == BATCH_DOT_F32 => {
                for (i, arg) in args.iter().take(3).enumerate() {
                    if let Some(n) = var_name(arg) {
                        let a = access.entry(n.to_string()).or_default();
                        a.read |= i < 2;
                        a.written |= i == 2;
                    }
                }
            }
            NodeKind::Call { callee, args, .. } => {
                let callee_decl = allow_shr_readonly.then(|| m.find_function(callee)).flatten();
                let params_match = callee_decl.is_some_and(|cf| cf.params.len() == args.len());
                for (i, a) in args.iter().enumerate() {
                    if let Some(n) = var_name(a) {
                        let e = access.entry(n.to_string()).or_default();
                        e.read = true;
                        let param_is_shr = params_match
                            && matches!(
                                callee_decl.and_then(|cf| cf.params.get(i)),
                                Some((_, TypeExpr::Slice { cap: CapMode::Shr, .. }))
                            );
                        if !param_is_shr {
                            e.written = true;
                        }
                    }
                }
            }
            NodeKind::ForeignCall { args, .. } => {
                *has_foreign = true;
                for a in args {
                    if let Some(n) = var_name(a) {
                        let e = access.entry(n.to_string()).or_default();
                        e.read = true;
                        e.written = true;
                    }
                }
            }
            _ => {}
        }
        for_each_expr_in_kind(kind, &mut |e| mark_index_reads(e, access));
        for sub in child_regions(kind) {
            scan_slice_access(m, sub, shr_params, allow_shr_readonly, access, has_foreign);
        }
    }
    for e in terminator_exprs(&reg.term) {
        mark_index_reads(e, access);
    }
}

/// Recorre todas las subregiones de la función: campos de `record` leídos (en
/// operandos, predicados y terminadores), reducciones con licencia de
/// reasociación y contratos presentes.
fn inspect_region(
    m: &Module,
    rid: RegionId,
    used_fields: &mut HashSet<String>,
    has_reassoc_reduce: &mut bool,
    has_guarded_contract: &mut bool,
    has_proven_contract: &mut bool,
) {
    let reg = m.region(rid);
    for &nid in &reg.nodes {
        let kind = &m.node(nid).kind;
        match kind {
            NodeKind::FieldGet { field, .. } => {
                used_fields.insert(field.clone());
            }
            // A whole record passed by value crosses the ABI with every leaf,
            // even if this caller never projects the fields itself.
            NodeKind::Call { callee, .. } => {
                if let Some(decl) = m.find_function(callee) {
                    for (_, ty) in &decl.params {
                        if let TypeExpr::Named(name) = ty {
                            for leaf in record_leaves(m, name).unwrap_or_default() {
                                used_fields.extend(leaf.path);
                            }
                        }
                    }
                }
            }
            NodeKind::ParMapReduce { acc_ty, .. } | NodeKind::Fold { acc_ty, .. } => {
                if matches!(
                    acc_ty,
                    TypeExpr::Float {
                        sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. },
                        ..
                    }
                ) {
                    *has_reassoc_reduce = true;
                }
            }
            NodeKind::Contract { tag, .. } => match tag {
                EpistemicTag::Guarded | EpistemicTag::Claim => *has_guarded_contract = true,
                EpistemicTag::Proven => *has_proven_contract = true,
            },
            _ => {}
        }
        for_each_expr_in_kind(kind, &mut |e| collect_expr_fields(e, used_fields));
        for sub in child_regions(kind) {
            inspect_region(
                m,
                sub,
                used_fields,
                has_reassoc_reduce,
                has_guarded_contract,
                has_proven_contract,
            );
        }
    }
    for e in terminator_exprs(&reg.term) {
        collect_expr_fields(e, used_fields);
    }
}

fn collect_expr_fields(e: &Expr, used: &mut HashSet<String>) {
    match e {
        Expr::Field(base, f) => {
            used.insert(f.clone());
            collect_expr_fields(base, used);
        }
        Expr::Index(b, i) => {
            collect_expr_fields(b, used);
            collect_expr_fields(i, used);
        }
        _ => {}
    }
}
