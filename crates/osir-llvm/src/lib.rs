//! `osir-llvm`: Capa 3 (`OSIR-Plan` -> `OSIR-Low` -> LLVM IR textual `.ll`).
//! Emite LLVM IR válido compilable directamente por `clang -O3` a código nativo,
//! respetando estrictamente la semántica numérica y la disciplina epistémica:
//!   - `noalias` solo cuando `OSIR-Plan` lo autoriza desde regiones disjuntas.
//!   - `reassoc contract` solo en operaciones bajo `f64<reassoc(ulp=k)>`.
//!   - Nunca `nnan`/`ninf` fuera de una rama dominada por la guarda `is_finite`.
//!   - Toda construcción no soportada es un [`LowerError`], nunca IR incompleto.
//!
//! Todo el código sale del lowering genérico ([`generic`]) salvo el envoltorio del
//! intrínseco `osir.batch_dot_f32` con ABI compacta, que OSIR-Plan reconoce por la
//! forma del IR ([`Kernel::BatchDotF32`]), y las recetas verificadas de [`tiles`].

mod arch;
mod dependencies;
mod gpu;
mod cpu;
mod graph_shapes;
mod half;
pub mod layout;
pub mod lines;
pub mod cuda;
pub mod generic;
mod metal;
mod spirv;
mod tails;
mod tiles;
mod wgsl;

const MEMCPY: &str = "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)";

#[doc(hidden)]
pub use gpu::pasos::teselas::desde as gpu_tiles_from;
pub use half::half_flags;
pub use generic::{WASM_DOT_I7, CpuLoop, CpuReason, LowerError, cpu_loops, Strategy, TableKind, TableSite, VariantSite};
pub use metal::MmaCase;
pub use metal::{
    GPU_FALLBACK_SUBNORMAL, GpuCountSpec, GpuLimit, MetalBuffer, MetalKernel, MetalKernelKind, MetalThreads,
    TRAP_DIV_BY_ZERO, TRAP_INDEX_OUT_OF_BOUNDS, TRAP_INT_OVERFLOW, TRAP_INVALID_CAST, TRAP_SHIFT_OVERFLOW,
};
pub use spirv::{
    SPIRV_MAGIC, SPIRV_VERSION_1_3, SpirvModule, disassemble_spirv, emit_spirv_gpu_basico, emit_spirv_gpu_module,
    emit_spirv_gpu_text, spirv_limits, validate_spirv,
};
pub use wgsl::{
    WgslKernel, WgslParam, WgslParamRole, WgslStorage, emit_wgsl_gpu, emit_wgsl_gpu_kernels,
    wgsl_limits,
};

use osir_core::*;
use osir_plan::*;
use std::collections::BTreeSet;
use std::fmt::Write;

/// Emite los kernels GPU en Metal Shading Language (`.metal`) desde `OSIR-Plan`
/// para targets Apple Silicon (Unified Memory + threadgroup reduction).
pub fn emit_metal_gpu(module: &Module, plan: &ModulePlan) -> Result<String, LowerError> {
    emit_metal_gpu_kernels(module, plan).map(|(src, _)| src)
}

/// Los kernels de todas las funciones, con el traductor de la GPU que esté puesta ([`metal::CudaGuard`]).
fn lower_gpu(module: &Module, plan: &ModulePlan, mo: &mut metal::MetalOut) -> Result<(), LowerError> {
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        let tg = fplan.gpu_threadgroup_size.unwrap_or(256);
        if fplan.kernel == Kernel::BatchDotF32 {
            let name = &func.name;
            let p = |i: usize| func.params.get(i).map(|(n, _)| n.clone()).unwrap_or_default();
            mo.kernels.push(MetalKernel {
                lanes: 1,
                tile: 0,
                function: name.clone(),
                name: name.clone(),
                node: NodeId(0),
                kind: MetalKernelKind::BatchDot,
                threads: MetalThreads::LenOf(p(2)),
                buffers: vec![
                    MetalBuffer::Slice { name: p(0), write: false },
                    MetalBuffer::Slice { name: p(1), write: false },
                    MetalBuffer::Slice { name: p(2), write: true },
                    MetalBuffer::Count,
                    MetalBuffer::CaptureU32(p(3)),
                ],
            });
            if metal::cuda() {
                write_dot_cuda(&mut mo.body, name);
            } else {
                write_dot_metal(&mut mo.body, name, tg);
            }
            continue;
        }
        let r = metal::emit_generic_metal_kernels(module, func, tg, mo);
        mo.pasa(&func.name, r)?;
    }
    Ok(())
}

/// Todo lo que Metal (o CUDA) no admite del programa. Vacío si y solo si
/// [`emit_metal_gpu_kernels`] (o [`emit_cuda_gpu_kernels`]) lo genera: es el mismo traductor.
pub fn gpu_limits(module: &Module, plan: &ModulePlan, cuda: bool) -> Vec<GpuLimit> {
    let _cuda = cuda.then(metal::CudaGuard::new);
    let mut mo = metal::MetalOut { limites: Some(Default::default()), ..Default::default() };
    lower_gpu(module, plan, &mut mo).expect("con `limites` no se para");
    mo.limites.take().unwrap_or_default().into_inner().0
}

/// Todo lo que un destino GPU (`Metal`, `Ptx`, `Wgsl` o `SpirV`) no admite del programa.
/// Vacío si y solo si el generador correspondiente produce código.
pub fn gpu_limits_for(module: &Module, plan: &ModulePlan, backend: GpuBackend) -> Vec<GpuLimit> {
    match backend {
        GpuBackend::Metal => gpu_limits(module, plan, false),
        GpuBackend::CudaPtx => gpu_limits(module, plan, true),
        GpuBackend::Wgsl => wgsl::wgsl_limits(module, plan),
        GpuBackend::SpirV => spirv::spirv_limits(module, plan),
        GpuBackend::Hip => gpu::hip::limites(module, plan),
    }
}

/// Los kernels para una AMD, en C con los nombres de HIP, y la lista con el papel de cada buffer.
pub fn emit_hip_gpu_kernels(module: &Module, plan: &ModulePlan) -> Result<(String, Vec<MetalKernel>), LowerError> {
    gpu::hip::emite(module, plan)
}

/// Como [`emit_metal_gpu`], y además la lista de kernels con el papel de cada
/// buffer: lo que necesita el código de host para lanzarlos.
pub fn emit_metal_gpu_kernels(module: &Module, plan: &ModulePlan) -> Result<(String, Vec<MetalKernel>), LowerError> {
    let mut mo = metal::MetalOut::default();
    lower_gpu(module, plan, &mut mo)?;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "// Generated by osirc (GPU Backend: Metal Shading Language)"
    );
    let _ = writeln!(out, "// Module: {}", module.name);
    let _ = writeln!(out, "#include <metal_stdlib>");
    // Semántica IEEE: sin fast-math y sin contraer `a*b+c` en `fma`.
    let _ = writeln!(out, "#pragma METAL fp math_mode(safe)");
    let _ = writeln!(out, "#pragma METAL fp contract(off)");
    let _ = writeln!(out, "using namespace metal;\n");
    out.push_str(&metal::struct_defs(module, &mo.records.borrow()));
    if mo.uses_fe3() {
        out.push_str(metal::FE3);
    }
    if mo.f32_ops {
        out.push_str(&metal::f32_prelude());
        if mo.bloques {
            out.push_str(metal::PRELUDIO_BLOQUES);
        }
    }
    out.push_str(metal::soft_div_prelude(&mo.body));
    out.push_str(&metal::gcnt_prelude(&mo.body));
    out.push_str(&mo.body);
    Ok((out, mo.kernels))
}

/// Lo que hace `mma(…)` en cada función que lo pide, para `osirc plan`: sus teselas, o por qué va elemento a elemento.
pub fn mma_text(module: &Module) -> String {
    let _cuda = metal::CudaGuard::new();
    let mut out = String::new();
    for func in module.functions.iter().filter(|f| module.schedules.get(&f.name).is_some_and(|s| s.mma.is_some())) {
        let mut mo = metal::MetalOut { ranged: true, ..Default::default() };
        let hecho = metal::emit_generic_metal_kernels(module, func, 256, &mut mo);
        let formas = mo.formas.take();
        let _ = writeln!(out, "# {}: núcleos tensor (GPU NVIDIA)", func.name);
        match hecho {
            Err(e) => out += &format!("#   no: {}\n", e.message),
            Ok(()) if formas.is_empty() => {
                let _ = writeln!(out, "#   no: ningún par_for suma productos de una fila de pesos por una de entrada que se puedan repartir");
            }
            Ok(()) => out.extend(formas.iter().map(|f| format!("#   {f}\n"))),
        }
    }
    out
}

/// Cómo van en la GPU de Apple los bucles de cada función con `mma(…)`, para `osirc plan`: con qué tesela, o por qué ninguna.
/// `sitio` dice dónde está una operación de una función, si se sabe.
pub fn mma_metal_text(module: &Module, sitio: impl Fn(&str, osir_core::Span) -> Option<String>) -> String {
    let mut out = String::new();
    for func in &module.functions {
        let Some(politica) = module.schedules.get(&func.name).and_then(|s| s.mma.as_ref()) else { continue };
        let _ = writeln!(out, "# {}: teselas de matrices (GPU de Apple, con --target=auto)", func.name);
        out += &metal::porque::texto(politica, &metal::porque::bucles(module, func), |at| sitio(&func.name, at));
    }
    out
}

/// `64x16-4x2`, con `+8b` y `+aparte` si se quiere: las formas de los perfiles y de OSIR_GPU_COOP.
pub fn mma_shape(from: u32, name: &str) -> Option<osir_core::MmaShape> {
    metal::mma_shape(from, name)
}

/// Cómo se escribe, detrás de una forma, de dónde salen sus pesos: `+l2x4`, `+copia`… Nada si se leen sin más.
pub fn mma_weights(shape: &osir_core::MmaShape) -> String {
    metal::mma_pide(shape.ahead, shape.copy)
}

/// El producto con `mma(auto)` de una función, para medir sus formas. `Err` si no tiene la opción o no hay justo uno que valga.
pub fn mma_case(module: &Module, func: &osir_core::FnDecl) -> Result<MmaCase, String> {
    Ok(mma_kernel(module, func)?.0)
}

/// Lo mismo, y el CUDA C de la función con sus formas de serie: lo que se midió, venga de un módulo o de otro que la lleve con más cosas.
pub fn mma_kernel(module: &Module, func: &osir_core::FnDecl) -> Result<(MmaCase, String), String> {
    if module.schedules.get(&func.name).is_none_or(|s| s.mma != Some(osir_core::MmaPolicy::Auto)) {
        return Err(format!("`{}` no tiene `mma(auto)` en su `schedule`: con otra política, las formas las decide el autor", func.name));
    }
    let _cuda = metal::CudaGuard::new();
    let mut mo = metal::MetalOut { ranged: true, ..Default::default() };
    metal::emit_generic_metal_kernels(module, func, 256, &mut mo).map_err(|e| e.message)?;
    let mut casos = mo.casos.take();
    match casos.len() {
        1 => Ok((casos.remove(0), std::mem::take(&mut mo.body))),
        n => Err(format!("`{}` tiene {n} productos que se puedan repartir, y hace falta uno", func.name)),
    }
}

/// Emite los kernels GPU en CUDA C para GPUs NVIDIA, con el mismo traductor que
/// [`emit_metal_gpu_kernels`] y la misma lista de kernels (cada argumento es un puntero
/// a memoria del dispositivo, también los escalares). El texto se compila con NVRTC en
/// la máquina de destino a PTX para la GPU que haya; ver el preludio en `cuda.rs`.
pub fn emit_cuda_gpu_kernels(module: &Module, plan: &ModulePlan) -> Result<(String, Vec<MetalKernel>), LowerError> {
    let _cuda = metal::CudaGuard::new();
    let mut mo = metal::MetalOut::default();
    lower_gpu(module, plan, &mut mo)?;
    let header = format!("// Generated by osirc (GPU Backend: CUDA C -> PTX)\n// Module: {}\n", module.name);
    let out = cuda::assemble(&header, &metal::struct_defs(module, &mo.records.borrow()), &mo.body);
    Ok((out, mo.kernels))
}

/// `batch_dot_f32` de función entera en CUDA: una fila por hilo, en el orden de la CPU.
fn write_dot_cuda(out: &mut String, name: &str) {
    let _ = writeln!(
        out,
        "// Kernel: batch_dot_f32\n\
         extern \"C\" __global__ void {name}(\n\
         \tconst float* query,\n\
         \tconst float* db,\n\
         \tfloat* scores,\n\
         \tconst uint* m_p,\n\
         \tconst uint* dim_p) {{\n\
         \tconst uint m = *m_p;\n\
         \tconst uint dim = *dim_p;\n\
         \tconst uint gid = osir_gid();\n\
         \tif (gid >= m) return;\n\
         \tconst float* row = db + (ulong)gid * (ulong)dim;\n\
         \tfloat acc = 0.0f;\n\
         \tfor (uint j = 0; j < dim; ++j) {{ acc = fma(query[j], row[j], acc); }}\n\
         \tscores[gid] = acc;\n\
         }}\n"
    );
}

/// Mismo kernel y tamaño de grupo que usa el lanzador de la biblioteca.
pub fn runtime_dot_metal() -> String {
    let mut src = String::from("#include <metal_stdlib>\nusing namespace metal;\n");
    write_dot_metal(&mut src, "osir_dot", 256);
    src
}

fn write_dot_metal(out: &mut String, name: &str, tg: u32) {
    // Kernel GPU Metal de búsqueda vectorial con caché de `query` en memoria compartida SRAM.
    let _ = writeln!(
        out,
        "// Kernel: batch_dot_f32 (query cached in threadgroup SRAM, coalesced db reads)\n\
         kernel void {name}(\n\
         \tdevice const float* query  [[buffer(0)]],\n\
         \tdevice const float* db     [[buffer(1)]],\n\
         \tdevice float* scores       [[buffer(2)]],\n\
         \tconstant uint& m           [[buffer(3)]],\n\
         \tconstant uint& dim         [[buffer(4)]],\n\
         \tuint gid                   [[thread_position_in_grid]],\n\
         \tuint lid                   [[thread_position_in_threadgroup]]) {{\n\
         \tthreadgroup float q_shared[1024];\n\
         \tif (dim > 1024u) {{\n\
         \t  if (gid >= m) return;\n\
         \t  device const float* row = db + (ulong)gid * (ulong)dim;\n\
         \t  float sum = 0.0f;\n\
         \t  for (uint j = 0; j < dim; ++j) {{ sum = fma(query[j], row[j], sum); }}\n\
         \t  scores[gid] = sum;\n\
         \t  return;\n\
         \t}}\n\
         \tfor (uint d = lid; d < dim; d += {tg}u) {{\n\
         \t\tq_shared[d] = query[d];\n\
         \t}}\n\
         \tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \tif (gid >= m) return;\n\
         \tdevice const float* row = db + (ulong)gid * (ulong)dim;\n\
         \tfloat acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
         \tuint d = 0;\n\
         \tfor (; d + 3u < dim; d += 4u) {{\n\
         \t\tacc0 = fma(q_shared[d],     row[d],     acc0);\n\
         \t\tacc1 = fma(q_shared[d + 1], row[d + 1], acc1);\n\
         \t\tacc2 = fma(q_shared[d + 2], row[d + 2], acc2);\n\
         \t\tacc3 = fma(q_shared[d + 3], row[d + 3], acc3);\n\
         \t}}\n\
         \tfloat acc = (acc0 + acc1) + (acc2 + acc3);\n\
         \tfor (; d < dim; ++d) {{ acc = fma(q_shared[d], row[d], acc); }}\n\
         \tscores[gid] = acc;\n\
         }}\n"
    );
}

// Four lengths and the replacement cursor used by osir_rt_reuse_rows.
const ROW_STATE: &str = "[5 x i64] zeroinitializer";

/// Reset just the row metadata between independent calibration sequences.
/// Only used in isolated graph modules, never in the application ABI.
pub fn row_cache_reset_ir(name: &str) -> String {
    format!(
        "\ndefine void @{name}_reset() {{\n  store {ROW_STATE}, ptr @{name}.state\n  ret void\n}}\n"
    )
}

/// Keep the row runtime ABI unchanged. The callback reads only thread-local
/// snapshots, never pointers into a previous invocation of the caller.
fn parameter_rows(params: &[u64]) -> String {
    let mut globals = String::new();
    let mut args = String::new();
    let mut pass = String::new();
    let mut cached = String::new();
    let mut sizes = String::new();
    let mut compare = String::new();
    let mut copy = String::new();
    for (i, &len) in params.iter().enumerate() {
        let j = i + 1;
        writeln!(globals, "@$FN.p{i} = internal thread_local global [{len} x float] zeroinitializer").unwrap();
        write!(args, "ptr %p{i}, i64 %n{i}, ").unwrap();
        write!(pass, "ptr %p{i}, i64 %n{i}, ").unwrap();
        write!(cached, "ptr @$FN.p{i}, i64 {len}, ").unwrap();
        writeln!(sizes, "  %len{i} = icmp eq i64 %n{i}, {len}\n  %valid{j} = and i1 %valid{i}, %len{i}").unwrap();
        writeln!(compare, "  %eq{i} = call i1 @$FN.equal(ptr %p{i}, ptr @$FN.p{i}, i64 {len})\n  %same{j} = and i1 %same{i}, %eq{i}").unwrap();
        writeln!(copy, "  call void @llvm.memcpy.p0.p0.i64(ptr @$FN.p{i}, ptr %p{i}, i64 {}, i1 false)", len * 4).unwrap();
    }
    include_str!("tiles/parameter_rows.ll")
        .replace("$EQUAL", include_str!("tiles/equal.ll"))
        .replace("$GLOBALS", &globals).replace("$ARGS", &args)
        .replace("$PASS", &pass).replace("$CACHED", &cached)
        .replace("$SIZES", &sizes).replace("$COMPARE", &compare)
        .replace("$COPY", &copy).replace("$COUNT", &params.len().to_string())
}

/// Ejecuta `f` bajando LLVM para la arquitectura CPU indicada (`CpuArch::Host` o `CpuArch::Wasm32`).
pub fn with_cpu_arch<R>(arch: CpuArch, f: impl FnOnce() -> R) -> R {
    let _g = arch::ArchGuard::set(arch);
    f()
}

/// Emite un módulo LLVM IR (`.ll`) listo para compilar con `clang -O3`.
pub fn emit_llvm_ir(module: &Module, plan: &ModulePlan) -> Result<String, LowerError> {
    let _arch = arch::ArchGuard::set(plan.options.arch);
    // Primero las funciones (recogiendo los intrínsecos que necesitan), luego la cabecera.
    let mut decls: BTreeSet<String> = BTreeSet::new();
    let mut fn_out = String::new();
    let mut sites: Vec<TableSite> = Vec::new();
    let mut variants: Vec<VariantSite> = Vec::new();
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        if fplan.dynamic_devices {
            decls.insert("declare void @osir_rt_dot(ptr, ptr, ptr, i64, i64, ptr, i32)".into());
            decls.insert("declare void @osir_rt_dot_cpu(i64, i64, i64, ptr, ptr)".into());
        }
        if fplan.kernel == Kernel::BatchDotF32 {
            decls.insert("declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)".into());
            if fplan.cpu_threads > 1 {
                decls.insert("declare void @osir_rt_par_for(i64, i64, ptr, ptr)".into());
            }
            emit_batch_dot_f32_llvm(fplan, &mut fn_out, None);
            continue;
        }
        // Una función con `variant` no usa versiones por forma: sus sitios tienen que
        // estar en la ABI (spec/variant.md).
        if !fplan.cpu_variants.is_empty() && osir_core::variant_sites(module, func).is_empty() {
            cpu::emit(module, func, fplan, &mut fn_out, &mut decls)?;
            continue;
        }
        // The packing permutation is local to each aligned K*P panel.
        // Partial matrices must always retain the original length checks.
        let panel = module.prepared_tiles.get(&func.name);
        let cache = module.prepared_caches.get(&func.name)
            .map(|&len| match panel {
                Some(&width) => (RowCache::Partial, len, width),
                None => (RowCache::Prefix, len, len),
            })
            .or_else(|| module.schedules.get(&func.name).and_then(|s| s.row_cache));
        let lowered = if let Some(profile) = plan.graph_profiles.iter()
            .find(|p| p.name == func.name && !p.kernels.is_empty())
        {
            graph_shapes::emit(profile, &mut fn_out, &mut decls)?;
            generic::GenericLlvmEmitter::emit_named(module, func, fplan, "internal ", &format!("{}.default", func.name))?
        } else if let Some(bytes) = module.schedules.get(&func.name).and_then(|s| s.dependency_bytes)
            && fplan.auto_gemm && fplan.target == TargetDevice::Cpu
        {
            decls.insert(MEMCPY.into());
            fn_out.push_str(&dependencies::wrapper(func, bytes));
            let compute = format!("{}.compute", func.name);
            generic::GenericLlvmEmitter::emit_named(module, func, fplan, "internal ", &compute)?
        } else if let Some(cap) = module.schedules.get(&func.name).and_then(|s| s.mask_memo)
            && fplan.auto_gemm && fplan.target == TargetDevice::Cpu
        {
            decls.insert("declare void @osir_rt_memo_bias(ptr, ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr, i64, i64, ptr, ptr)".into());
            fn_out.push_str(&include_str!("tiles/mask_memo.ll")
                .replace("$FN", &func.name)
                .replace("$CAP", &cap.to_string())
                .replace("$LEN", &(4*cap).to_string()));
            let compute = format!("{}.compute", func.name);
            generic::GenericLlvmEmitter::emit_named(module, func, fplan, "internal ", &compute)?
        } else if let Some((mode, cap, width)) = cache
            && fplan.auto_gemm && fplan.target == TargetDevice::Cpu
        {
            decls.insert("declare void @osir_rt_reuse_rows(ptr, ptr, i64, ptr, i64, i64, i64, i64, ptr, ptr)".into());
            let (id, copies) = match mode {
                RowCache::Partial => ("0", 2),
                RowCache::Prefix => ("1", 2),
                RowCache::Memo => ("2", 8),
                RowCache::Incremental => ("3", 2),
                RowCache::CheckedPrefix => ("4", 2),
            };
            let wrapper = match module.schedules.get(&func.name) {
                Some(s) if !s.row_parameters.is_empty() => {
                    decls.insert(MEMCPY.into());
                    parameter_rows(&s.row_parameters)
                }
                _ => include_str!("tiles/rows.ll").replace("$GUARD", if panel.is_some() {
                    "  %full = icmp eq i64 %nx, $CAP
  br i1 %full, label %cache, label %fallback
fallback:
  call void @$FN.compute(ptr %x, i64 %nx, ptr %y, i64 %ny)
  ret void
cache:"
                } else { "" }),
            };
            fn_out.push_str(&wrapper
                .replace("$STATE", ROW_STATE)
                .replace("$FN", &func.name)
                .replace("$WIDTH", &width.to_string())
                .replace("$CAP", &cap.to_string())
                .replace("$LEN", &(cap * copies).to_string())
                .replace("$MODE", id));
            let compute = format!("{}.compute", func.name);
            generic::GenericLlvmEmitter::emit_named(module, func, fplan, "internal ", &compute)?
        } else if let Some(&[k, n, cap]) = module.memoized.get(&func.name)
            && fplan.auto_gemm && fplan.target == TargetDevice::Cpu
        {
            decls.insert(crate::MEMCPY.into());
            let code = include_str!("tiles/reuse.ll")
                .replace("$EQUAL", include_str!("tiles/equal.ll"))
                .replace("$FN", &func.name)
                .replace("$K", &k.to_string())
                .replace("$N", &n.to_string())
                .replace("$CAP", &cap.to_string())
                .replace("$WN", &(k*n).to_string())
                .replace("$WB", &(4*k*n).to_string());
            fn_out.push_str(&code);
            let compute = format!("{}.compute", func.name);
            generic::GenericLlvmEmitter::emit_named(module, func, fplan, "internal ", &compute)?
        } else if let Some(&shape) = module.relative_attention.get(&func.name)
            && fplan.tiled_attention == Some(shape)
            && let Some(backend) = fplan.attention_backend()
        {
            let reference = format!("{}.reference", func.name);
            fn_out.push_str(&tiles::emit(
                &func.name, shape, fplan.cpu_threads, fplan.softmax_interleave,
                backend == AttentionBackend::Vector, &mut decls,
            ));
            generic::GenericLlvmEmitter::emit_named(module, func, fplan, "internal ", &reference)?
        } else {
            generic::GenericLlvmEmitter::emit_function(module, func, fplan)?
        };
        fn_out.push_str(&lowered.ir);
        decls.extend(lowered.decls);
        sites.extend(lowered.table_sites);
        variants.extend(lowered.variant_sites);
    }
    if !variants.is_empty() {
        emit_variant_api(module, &variants, &mut fn_out, &mut decls);
    }
    if plan.options.runtime_table {
        emit_runtime_table(module, &sites, &mut fn_out, &mut decls);
    }

    // El plan cuenta los bucles que podrían repartirse. Si al bajarlos no ha quedado ninguno, el
    // programa no enlaza ese runtime.
    if decls.contains(generic::LOOP_ENV) && !fn_out.contains("call i64 @osir_rt_loop(") && !fn_out.contains("call i64 @osir_rt_loop_cached(") {
        decls.remove(generic::LOOP_ENV);
        fn_out = fn_out.lines().filter(|l| !l.contains("call void @osir_rt_entorno(")).fold(String::with_capacity(fn_out.len()), |s, l| s + l + "\n");
    }

    if tails::applies() {
        fn_out = tails::split(fn_out, &mut decls);
    }

    let mut out = String::new();
    let _ = writeln!(out, "; ModuleID = '{}'", module.name);
    let _ = writeln!(
        out,
        "; Generated by osirc (OSIR-Plan: layout_free_soa={}, guarded_fast={}, region_disjoint={}, cpu_threads={})\n",
        plan.options.enable_layout_free_soa,
        plan.options.enable_guarded_fast_path,
        plan.options.enable_region_disjoint_opt,
        plan.options.cpu_threads
    );

    // Structs con layout C para los `record` que algún plan materializa en AoS.
    // Un campo `record` se anida por valor (`%struct.Inner`), como en C.
    for td in &module.types {
        if osir_core::record_leaves(module, &td.name).is_none() {
            continue;
        }
        let fields: Option<Vec<String>> = td
            .fields
            .iter()
            .map(|(_, fty)| match fty {
                TypeExpr::Named(inner) => Some(format!("%struct.{inner}")),
                t => generic::mem_ty(t).map(str::to_string),
            })
            .collect();
        if let Some(fields) = fields {
            let _ = writeln!(out, "%struct.{} = type {{ {} }}", td.name, fields.join(", "));
        }
    }
    let _ = writeln!(out);

    // Declaraciones externas `foreign "C"` con su tipo de retorno real.
    for f in &module.foreigns {
        let ret = generic::foreign_llvm_ret(f)
            .map_err(|message| LowerError {
                function: f.name.clone(),
                message,
                at: Some(f.span),
            })?
            .map(|(abi, ty)| format!("{}{abi}", generic::ext_attr(&ty)))
            .unwrap_or_else(|| "void".to_string());
        let mut params = Vec::new();
        for (pname, ty) in f.params.iter().filter(|(_, ty)| !ty.is_erased()) {
            // Un slice cruza como `(puntero, longitud)`, igual que en el ABI de OSIR.
            if matches!(ty, TypeExpr::Slice { .. }) {
                params.push("ptr".to_string());
                params.push("i64".to_string());
                continue;
            }
            let abi = generic::llvm_scalar_abi_ty(ty).ok_or_else(|| LowerError {
                function: f.name.clone(),
                message: format!("foreign parameter `{pname}` has an unsupported type"),
                at: Some(f.span),
            })?;
            params.push(format!("{abi} {}", generic::ext_attr(ty)).trim_end().to_string());
        }
        let _ = writeln!(out, "declare {ret} @{}({})", f.name, params.join(", "));
    }
    let _ = writeln!(out);

    // Intrínsecos LLVM y runtime paralelo de OSIR (sin duplicados).
    own_pack_cache(&mut decls, &fn_out);
    for d in &decls {
        // Una función del runtime que el programa declara por su cuenta ya está arriba, y LLVM no admite dos.
        let name = d.strip_prefix("declare ").and_then(|d| d.split_once('@')?.1.split_once('(')).map(|(name, _)| name);
        if module.foreigns.iter().any(|f| Some(f.name.as_str()) == name) {
            continue;
        }
        let _ = writeln!(out, "{d}");
    }
    let _ = writeln!(out);
    out.push_str(&fn_out);
    Ok(out)
}

/// Formato de la tabla de decisiones en ejecución (`runtime/osir_rt.c`, spec/tabla-decisiones.md):
/// `[MAGIA, VERSION, huella, n, (clave, valor) × n]` en enteros de 64 bits.
pub const RUNTIME_TABLE_MAGIC: u64 = u64::from_le_bytes(*b"OSIRTAB1");
pub const RUNTIME_TABLE_VERSION: u64 = 1;

/// Huella de la tabla de un módulo: cambia si cambia el módulo o el formato, y entonces
/// una tabla guardada antes se rechaza entera.
pub fn runtime_table_fingerprint(module: &Module) -> u64 {
    generic::fnv1a(format!("{RUNTIME_TABLE_VERSION}\n{}", print_module(module)).as_bytes())
}

/// Umbrales de la tabla de decisiones en ejecución de cada función genérica CPU, en el
/// orden del IR (lo que enseña `osirc plan --runtime-table`).
pub fn runtime_table_sites(module: &Module, plan: &ModulePlan) -> Result<Vec<TableSite>, LowerError> {
    let _arch = arch::ArchGuard::set(plan.options.arch);
    let mut sites = Vec::new();
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        if fplan.kernel == Kernel::BatchDotF32 || !fplan.cpu_variants.is_empty() || fplan.target != TargetDevice::Cpu {
            continue;
        }
        sites.extend(generic::GenericLlvmEmitter::emit_function(module, func, fplan)?.table_sites);
    }
    Ok(sites)
}

/// Sitios `variant` del módulo en el orden de la ABI: funciones en orden y, dentro, en
/// preorden; sin los que `--variant` fija al compilar (lo que enseña `osirc plan`).
pub fn module_variant_sites(module: &Module, plan: &ModulePlan) -> Result<Vec<VariantSite>, LowerError> {
    let _arch = arch::ArchGuard::set(plan.options.arch);
    let mut out = Vec::new();
    for (func, fplan) in module.functions.iter().zip(plan.functions.iter()) {
        if fplan.kernel == Kernel::BatchDotF32 || fplan.target != TargetDevice::Cpu {
            continue;
        }
        if osir_core::variant_sites(module, func).is_empty() {
            continue;
        }
        out.extend(generic::GenericLlvmEmitter::emit_function(module, func, fplan)?.variant_sites);
    }
    Ok(out)
}

/// Si el módulo solo pide al runtime la caché de los productos de un hilo, lleva una definición débil
/// con `malloc` y se puede enlazar sin `runtime/osir_rt.c`. Con él, manda la del runtime.
fn own_pack_cache(decls: &mut BTreeSet<String>, body: &str) {
    const CACHE: [&str; 2] = ["@osir_rt_pack_alloc(", "@osir_rt_pack_free("];
    let calls = |s: &str| s.matches("@osir_rt_").count() - CACHE.iter().map(|c| s.matches(c).count()).sum::<usize>();
    if !decls.iter().any(|d| d.contains(CACHE[0])) || calls(body) + decls.iter().map(|d| calls(d)).sum::<usize>() > 0 {
        return;
    }
    decls.retain(|d| !CACHE.iter().any(|c| d.contains(c)));
    decls.insert(generic::MALLOC.into());
    decls.insert(generic::FREE.into());
    decls.insert("define weak noalias ptr @osir_rt_pack_alloc(i64 noundef %n) nounwind {\n  %p = call noalias ptr @malloc(i64 %n)\n  ret ptr %p\n}".into());
    decls.insert("define weak void @osir_rt_pack_free(ptr nocapture noundef %p) nounwind {\n  call void @free(ptr %p)\n  ret void\n}".into());
}

/// Las dos funciones de la ABI de `variant` (`osir_variante_elegida_<módulo>` y
/// `osir_variante_forzar_<módulo>`) con las direcciones de cada sitio; la lógica está en
/// el runtime.
fn emit_variant_api(module: &Module, sites: &[VariantSite], out: &mut String, decls: &mut BTreeSet<String>) {
    let n = sites.len();
    let ptrs = |f: &dyn Fn(&VariantSite) -> String| sites.iter().map(|s| format!("ptr {}", f(s))).collect::<Vec<_>>().join(", ");
    let ramas = sites.iter().map(|s| format!("i32 {}", s.branches)).collect::<Vec<_>>().join(", ");
    let (elegida, forzar) = osir_plan::variant_api(module);
    decls.insert("declare i64 @osir_rt_variante_elegida(ptr, i64, i64)".into());
    decls.insert("declare i64 @osir_rt_variante_forzar(ptr, ptr, ptr, i64, i64, i64)".into());
    let _ = writeln!(
        out,
        "\n; `variant`: {n} sitios\n\
         @osir_var.elegidas = private unnamed_addr constant [{n} x ptr] [{}]\n\
         @osir_var.forzadas = private unnamed_addr constant [{n} x ptr] [{}]\n\
         @osir_var.ramas = private unnamed_addr constant [{n} x i32] [{ramas}]\n\n\
         define i64 @{elegida}(i64 %s) {{\n\
         entry:\n\
         \x20 %r = call i64 @osir_rt_variante_elegida(ptr @osir_var.elegidas, i64 {n}, i64 %s)\n\
         \x20 ret i64 %r\n\
         }}\n\n\
         define i64 @{forzar}(i64 %s, i64 %k) {{\n\
         entry:\n\
         \x20 %r = call i64 @osir_rt_variante_forzar(ptr @osir_var.forzadas, ptr @osir_var.elegidas, ptr @osir_var.ramas, i64 {n}, i64 %s, i64 %k)\n\
         \x20 ret i64 %r\n\
         }}",
        ptrs(&|s| s.chosen.clone()),
        ptrs(&|s| s.forced.clone())
    );
}

/// Las dos funciones de la tabla y sus datos (claves, rangos y la dirección de cada
/// umbral). La lógica de cargar y exportar está en el runtime (`osir_rt_tabla_*`).
fn emit_runtime_table(module: &Module, sites: &[TableSite], out: &mut String, decls: &mut BTreeSet<String>) {
    let n = sites.len();
    let arr = |vals: Vec<String>, ty: &str| {
        if vals.is_empty() {
            "zeroinitializer".to_string()
        } else {
            format!("[{}]", vals.into_iter().map(|v| format!("{ty} {v}")).collect::<Vec<_>>().join(", "))
        }
    };
    let keys = arr(sites.iter().map(|s| (s.key as i64).to_string()).collect(), "i64");
    let lo = arr(sites.iter().map(|s| s.kind.range().0.to_string()).collect(), "i64");
    let hi = arr(sites.iter().map(|s| (s.kind.range().1 as i64).to_string()).collect(), "i64");
    let ptrs = arr(sites.iter().map(|s| s.global.clone()).collect(), "ptr");
    let huella = runtime_table_fingerprint(module) as i64;
    let (cargar, exportar) = runtime_table_api(module);
    decls.insert("declare i64 @osir_rt_tabla_cargar(ptr, i64, i64, ptr, ptr, ptr, ptr, i64)".into());
    decls.insert("declare i64 @osir_rt_tabla_exportar(ptr, i64, i64, ptr, ptr, i64)".into());
    let _ = writeln!(
        out,
        "\n; Tabla de decisiones en ejecución: {n} umbrales\n\
         @osir_tabla.claves = private unnamed_addr constant [{n} x i64] {keys}\n\
         @osir_tabla.min = private unnamed_addr constant [{n} x i64] {lo}\n\
         @osir_tabla.max = private unnamed_addr constant [{n} x i64] {hi}\n\
         @osir_tabla.dirs = private unnamed_addr constant [{n} x ptr] {ptrs}\n\n\
         define i64 @{cargar}(ptr %t, i64 %len) {{\n\
         entry:\n\
         \x20 %r = call i64 @osir_rt_tabla_cargar(ptr %t, i64 %len, i64 {huella}, ptr @osir_tabla.claves, ptr @osir_tabla.min, ptr @osir_tabla.max, ptr @osir_tabla.dirs, i64 {n})\n\
         \x20 ret i64 %r\n\
         }}\n\n\
         define i64 @{exportar}(ptr %o, i64 %cap) {{\n\
         entry:\n\
         \x20 %r = call i64 @osir_rt_tabla_exportar(ptr %o, i64 %cap, i64 {huella}, ptr @osir_tabla.claves, ptr @osir_tabla.dirs, i64 {n})\n\
         \x20 ret i64 %r\n\
         }}"
    );
}

/// Kernel de `osir.batch_dot_f32` (spec §6): el envoltorio con ABI compacta
/// `(query, db, scores, m, dim)` o, con `helper`, la función interna que llama un
/// subgrafo denso (con ReLU fusionada si `relu`).
fn emit_batch_dot_f32_llvm(fplan: &FunctionPlan, out: &mut String, helper: Option<(&str, bool)>) {
    let (name, relu) = helper.unwrap_or((&fplan.fn_name, false));
    let linkage = if helper.is_some() { "internal " } else { "" };
    // El callback conserva la implementación LLVM de CPU, incluida su ruta para dim=0.
    // El worker CPU fusionado ya aplica ReLU. El runtime activa las demás filas.
    let cpu_name;
    let (name, linkage) = if fplan.dynamic_devices {
        cpu_name = format!("{name}.cpu");
        let activation = u32::from(relu);
        let _ = writeln!(
            out,
            "define {linkage}void @{name}(ptr %q, ptr %db, ptr %out, i64 %m, i64 %d) {{
  call void @osir_rt_dot(ptr %q, ptr %db, ptr %out, i64 %m, i64 %d, ptr @{cpu_name}, i32 {activation})
  ret void
}}"
        );
        (cpu_name.as_str(), "internal ")
    } else {
        (name, linkage)
    };
    let store = if relu {
        "  %negative = fcmp olt float %acc.next, 0.0\n  %activated = select i1 %negative, float 0.0, float %acc.next\n  store float %activated, ptr %sp, align 4"
    } else {
        "  store float %acc.next, ptr %sp, align 4"
    };
    let noalias_ro = if fplan.emit_noalias_params {
        "noalias readonly"
    } else {
        "readonly"
    };
    let noalias_wo = if fplan.emit_noalias_params {
        "noalias writeonly"
    } else {
        ""
    };

    if fplan.cpu_threads > 1 {
        let threads = fplan.cpu_threads;
        let launch = if fplan.dynamic_devices {
            format!(
                "@osir_rt_dot_cpu(i64 %m, i64 %dim, i64 {threads}, ptr @{name}_worker, ptr %ctx)"
            )
        } else {
            format!("@osir_rt_par_for(i64 %m, i64 {threads}, ptr @{name}_worker, ptr %ctx)")
        };
        // Emisión multi-hilo sobre particiones disjuntas `region.split` vía `osir_rt_par_for`:
        // %BatchDotCtx.{name} = type { ptr query, ptr db, ptr scores, i64 dim }
        let _ = writeln!(
            out,
            "%BatchDotCtx.{name} = type {{ ptr, ptr, ptr, i64 }}\n\n\
             define internal void @{name}_worker(i64 %start, i64 %end, ptr readonly %ctx) {{\n\
             entry:\n\
             \x20 %q.p = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 0\n\
             \x20 %db.p = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 1\n\
             \x20 %sc.p = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 2\n\
             \x20 %dim.p = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 3\n\
             \x20 %query = load ptr, ptr %q.p, align 8\n\
             \x20 %db = load ptr, ptr %db.p, align 8\n\
             \x20 %scores = load ptr, ptr %sc.p, align 8\n\
             \x20 %dim = load i64, ptr %dim.p, align 8\n\
             \x20 %empty = icmp sge i64 %start, %end\n\
             \x20 br i1 %empty, label %done, label %outer\n\
             outer:\n\
             \x20 %i = phi i64 [ %start, %entry ], [ %i.next, %outer_latch ]\n\
             \x20 %row_off = mul nuw nsw i64 %i, %dim\n\
             \x20 %row_ptr = getelementptr inbounds float, ptr %db, i64 %row_off\n\
             \x20 br label %inner\n\
             inner:\n\
             \x20 %d = phi i64 [ 0, %outer ], [ %d.next, %inner ]\n\
             \x20 %acc = phi float [ 0.0, %outer ], [ %acc.next, %inner ]\n\
             \x20 %qp = getelementptr inbounds float, ptr %query, i64 %d\n\
             \x20 %rp = getelementptr inbounds float, ptr %row_ptr, i64 %d\n\
             \x20 %qv = load float, ptr %qp, align 4\n\
             \x20 %rv = load float, ptr %rp, align 4\n\
             \x20 %prod = fmul reassoc contract float %qv, %rv\n\
             \x20 %acc.next = fadd reassoc contract float %acc, %prod\n\
             \x20 %d.next = add nuw nsw i64 %d, 1\n\
             \x20 %d_done = icmp eq i64 %d.next, %dim\n\
             \x20 br i1 %d_done, label %outer_latch, label %inner\n\
             outer_latch:\n\
             \x20 %sp = getelementptr inbounds float, ptr %scores, i64 %i\n\
             {store}\n\
             \x20 %i.next = add nuw nsw i64 %i, 1\n\
             \x20 %m_done = icmp eq i64 %i.next, %end\n\
             \x20 br i1 %m_done, label %done, label %outer\n\
             done:\n\
             \x20 ret void\n\
             }}\n\n\
             define {linkage}void @{name}(ptr {noalias_ro} %query, ptr {noalias_ro} %db, ptr {noalias_wo} %scores, i64 %m, i64 %dim) local_unnamed_addr {{\n\
             entry:\n\
             \x20 %empty_m = icmp eq i64 %m, 0\n\
             \x20 %empty_d = icmp eq i64 %dim, 0\n\
             \x20 br i1 %empty_m, label %done, label %check_dim\n\
             check_dim:\n\
             \x20 br i1 %empty_d, label %zero, label %launch\n\
             zero:\n\
             \x20 %bytes = shl nuw i64 %m, 2\n\
             \x20 call void @llvm.memset.p0.i64(ptr %scores, i8 0, i64 %bytes, i1 false)\n\
             \x20 br label %done\n\
             launch:\n\
             \x20 %ctx = alloca %BatchDotCtx.{name}, align 8\n\
             \x20 %p0 = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 0\n\
             \x20 %p1 = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 1\n\
             \x20 %p2 = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 2\n\
             \x20 %p3 = getelementptr inbounds %BatchDotCtx.{name}, ptr %ctx, i64 0, i32 3\n\
             \x20 store ptr %query, ptr %p0, align 8\n\
             \x20 store ptr %db, ptr %p1, align 8\n\
             \x20 store ptr %scores, ptr %p2, align 8\n\
             \x20 store i64 %dim, ptr %p3, align 8\n\
             \x20 call void {launch}\n\
             \x20 br label %done\n\
             done:\n\
             \x20 ret void\n\
             }}\n"
        );
        return;
    }

    let _ = writeln!(
        out,
        "define {linkage}void @{name}(ptr {noalias_ro} %query, ptr {noalias_ro} %db, ptr {noalias_wo} %scores, i64 %m, i64 %dim) local_unnamed_addr {{\n\
         entry:\n\
         \x20 %empty_m = icmp eq i64 %m, 0\n\
         \x20 %empty_d = icmp eq i64 %dim, 0\n\
         \x20 br i1 %empty_m, label %done, label %check_dim\n\
         check_dim:\n\
         \x20 br i1 %empty_d, label %zero, label %outer\n\
         zero:\n\
         \x20 %bytes = shl nuw i64 %m, 2\n\
         \x20 call void @llvm.memset.p0.i64(ptr %scores, i8 0, i64 %bytes, i1 false)\n\
         \x20 br label %done\n\
         outer:\n\
         \x20 %i = phi i64 [ 0, %check_dim ], [ %i.next, %outer_latch ]\n\
         \x20 %row_off = mul nuw nsw i64 %i, %dim\n\
         \x20 %row_ptr = getelementptr inbounds float, ptr %db, i64 %row_off\n\
         \x20 br label %inner\n\
         inner:\n\
         \x20 %d = phi i64 [ 0, %outer ], [ %d.next, %inner ]\n\
         \x20 %acc = phi float [ 0.0, %outer ], [ %acc.next, %inner ]\n\
         \x20 %qp = getelementptr inbounds float, ptr %query, i64 %d\n\
         \x20 %rp = getelementptr inbounds float, ptr %row_ptr, i64 %d\n\
         \x20 %qv = load float, ptr %qp, align 4\n\
         \x20 %rv = load float, ptr %rp, align 4\n\
         \x20 %prod = fmul reassoc contract float %qv, %rv\n\
         \x20 %acc.next = fadd reassoc contract float %acc, %prod\n\
         \x20 %d.next = add nuw nsw i64 %d, 1\n\
         \x20 %d_done = icmp eq i64 %d.next, %dim\n\
         \x20 br i1 %d_done, label %outer_latch, label %inner\n\
         outer_latch:\n\
         \x20 %sp = getelementptr inbounds float, ptr %scores, i64 %i\n\
         {store}\n\
         \x20 %i.next = add nuw nsw i64 %i, 1\n\
         \x20 %m_done = icmp eq i64 %i.next, %m\n\
         \x20 br i1 %m_done, label %done, label %outer\n\
         done:\n\
         \x20 ret void\n\
         }}\n"
    );
}
