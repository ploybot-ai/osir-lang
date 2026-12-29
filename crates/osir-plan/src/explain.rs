//! Transparencia (PLAN.md, hoja de ruta, punto 8): qué versiones por tamaño emite el
//! backend CPU, qué variantes por forma lleva cada función y qué pistas del autor se
//! usan o se ignoran, y por qué.
//!
//! Nada de esto se vuelve a calcular aparte: la volumetría es la que lee el backend
//! ([`declared_volumes`]), las versiones por tamaño son las que el propio backend anota
//! al bajar la función ([`SizeVersions`], vía [`ModulePlan::explain`]) y las
//! estrategias salen de las reglas y variantes de CPU del plan, que son las que usa el
//! selector por forma.

use crate::{
    AUTO_GPU_MIN_ELEMENTS, CpuSchedule, FunctionPlan, GpuBackend, Kernel, ModulePlan, PlanOptions,
    ShapeVolumes, TargetDevice,
};
use osir_core::facts::child_regions;
use osir_core::*;
use std::collections::HashMap;
use std::fmt::{Display, Write};

/// Versiones de un bucle de filas para longitudes fijas de su `fold 0..%k`: el
/// compilador las emite solo, sin pista, y elige al ejecutar con el tamaño real. Solo
/// compensan si el `fold` ocupa menos de dos vectores NEON de 16 bytes: LLVM desenrolla
/// la fila entera y vectoriza entre filas. Con `fold` de f32 en el M4 (docs/07 §5.14):
/// K de 2 a 7 va 1,3–4,3× más rápido; K = 8, 12, 16, 24 y 32 va 0,56–0,80× (la
/// versión general vectoriza dentro de la fila y gana).
pub const SIZE_SPEC_MAX_BYTES: u64 = 32;
/// Como mucho una versión por K de 1 a 7, también con tipos de 1 o 2 bytes.
pub const SIZE_SPEC_MAX_K: u64 = 7;

/// Volumetría declarada para un valor con `hint.volume`/`hint.typical_range`: el
/// rango `lo..hi` (ambos incluidos) y el valor típico si lo hay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Volume {
    pub lo: u64,
    pub hi: u64,
    pub typical: Option<u64>,
}

/// Qué hace el backend con una pista de tamaño.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeUse {
    /// Es la volumetría de su valor.
    Taken,
    /// El valor se liga más de una vez en la función: el nombre es ambiguo.
    Rebound,
    /// Ya contaba otra pista de tamaño anterior para el mismo valor.
    Shadowed,
}

/// Pistas de todas las regiones de la función, en el orden en que el compilador las
/// consulta (primero las del cuerpo, luego las de las subregiones), y cuántas veces se
/// liga cada nombre (parámetros y resultados de nodos).
fn walk<'m>(m: &'m Module, f: &'m FnDecl) -> (Vec<&'m Hint>, HashMap<&'m str, u32>) {
    let mut binds: HashMap<&str, u32> = HashMap::new();
    for (p, _) in &f.params {
        *binds.entry(p.as_str()).or_default() += 1;
    }
    let mut hints = Vec::new();
    let mut stack = vec![f.body];
    while let Some(rid) = stack.pop() {
        let reg = m.region(rid);
        hints.extend(reg.hints.iter());
        for &nid in &reg.nodes {
            let node = m.node(nid);
            for b in &node.bindings {
                *binds.entry(b.as_str()).or_default() += 1;
            }
            stack.extend(child_regions(&node.kind));
        }
    }
    (hints, binds)
}

// A selectivity hint refers to the last component of a record access,
// or to a local predicate without the SSA sigil. It conveys no proof.
fn selector(e: &Expr) -> Option<&str> {
    match e {
        Expr::Field(_, field) => Some(field),
        Expr::Var(v) => Some(v.trim_start_matches('%')),
        _ => None,
    }
}

fn selected_hint<'m>(m: &'m Module, f: &FnDecl, local: RegionId, predicate: &Expr) -> Option<&'m Hint> {
    let name = selector(predicate)?;
    m.region(local).hints.iter().chain(&m.region(f.body).hints).find(|h| matches!(h, Hint::Selectivity { field, prob, .. } if field == name && (0.0..=1.0).contains(prob)))
}

pub fn selectivity(m: &Module, f: &FnDecl, local: RegionId, predicate: &Expr) -> Option<f64> {
    match selected_hint(m, f, local, predicate)? {
        Hint::Selectivity { prob, .. } => Some(*prob),
        _ => None,
    }
}

fn selectivity_use(m: &Module, f: &FnDecl, hint: &Hint) -> (bool, String) {
    let Hint::Selectivity {field, prob, ..} = hint else { unreachable!() };
    let mut stack = vec![(f.body, false)];
    let mut gamma = false;
    let mut compact = false;
    while let Some((rid, inherited)) = stack.pop() {
        let likely = inherited || m.region(rid).hints.iter().any(|h|
            matches!(h, Hint::Likely {expr: Expr::Var(v), ..} if v.trim_start_matches('%') == field));
        for &id in &m.region(rid).nodes {
            let k = &m.node(id).kind;
            match k {
                NodeKind::Gamma {cond, ..} if selector(cond) == Some(field)
                    && !(likely && matches!(cond, Expr::Var(_)))
                    && selected_hint(m,f,rid,cond).is_some_and(|h| std::ptr::eq(h, hint)) => gamma = true,
                NodeKind::ParCompact { body, .. } => {
                    if let Terminator::Yield(items) = &m.region(*body).term
                        && let Some((_, keep)) = items.first()
                        && selector(keep) == Some(field)
                        && selected_hint(m,f,*body,keep).is_some_and(|h| std::ptr::eq(h, hint))
                    {
                        compact = true;
                    }
                }
                _ => (),
            }
            stack.extend(child_regions(k).into_iter().map(|r| (r, likely)));
        }
    }
    let mut decisions = Vec::new();
    if gamma {
        decisions.push(if (crate::SPEC_MIN_P..=1.0-crate::SPEC_MIN_P).contains(prob) {
            "gamma con select si las dos ramas son pequeñas y puras"
        } else { "gamma con salto" });
    }
    if compact {
        decisions.push(if *prob < crate::SPEC_MIN_P { "par_compact con escritura condicional" }
            else { "par_compact con escritura sin salto en escalares" });
    }
    if decisions.is_empty() {
        (false, format!("ningún gamma o par_compact usa la selectividad de `{field}`"))
    } else {
        (true, decisions.join(", "))
    }
}

/// ¿Hay en la función un `gamma` cuya condición es `%v`?
fn gamma_on(m: &Module, f: &FnDecl, v: &str) -> bool {
    let mut stack = vec![f.body];
    while let Some(rid) = stack.pop() {
        for &nid in &m.region(rid).nodes {
            let kind = &m.node(nid).kind;
            if matches!(kind, NodeKind::Gamma { cond: Expr::Var(c), .. } if c == v) {
                return true;
            }
            stack.extend(child_regions(kind));
        }
    }
    false
}

/// Todas las pistas de la función, en el orden en que se consultan.
pub fn function_hints<'m>(m: &'m Module, f: &'m FnDecl) -> Vec<&'m Hint> {
    walk(m, f).0
}

/// Pistas de tamaño sobre un valor (`hint.volume`/`hint.typical_range`): el valor que
/// nombran, su volumetría y si el backend la toma. Cuenta la primera pista de cada
/// valor ligado una sola vez en la función, para que el nombre no sea ambiguo.
pub fn size_hints<'m>(m: &'m Module, f: &'m FnDecl) -> Vec<(&'m Hint, &'m str, Volume, VolumeUse)> {
    let (hints, binds) = walk(m, f);
    let mut seen: Vec<&str> = Vec::new();
    let mut out = Vec::new();
    for h in hints {
        let (v, vol) = match h {
            Hint::Volume { expr: Expr::Var(v), lo, hi, typical, .. } => {
                (v, Volume { lo: *lo, hi: *hi, typical: *typical })
            }
            Hint::TypicalRange { expr: Expr::Var(v), lo, hi, .. } => {
                (v, Volume { lo: *lo, hi: *hi, typical: None })
            }
            _ => continue,
        };
        let status = if binds.get(v.as_str()) != Some(&1) {
            VolumeUse::Rebound
        } else if seen.contains(&v.as_str()) {
            VolumeUse::Shadowed
        } else {
            seen.push(v);
            VolumeUse::Taken
        };
        out.push((h, v.as_str(), vol, status));
    }
    out
}

/// Volumetría que usa el backend, por nombre de valor (ver [`size_hints`]).
pub fn declared_volumes(m: &Module, f: &FnDecl) -> HashMap<String, Volume> {
    size_hints(m, f)
        .into_iter()
        .filter(|(.., s)| *s == VolumeUse::Taken)
        .map(|(_, v, vol, _)| (v.to_string(), vol))
        .collect()
}

/// Pista con la que `--target=auto` elige entre CPU y GPU: la primera de tamaño del
/// cuerpo de la función, sobre cualquier valor; su límite superior es el tamaño.
pub fn auto_size_hint<'m>(m: &'m Module, f: &FnDecl) -> Option<(&'m Hint, u64)> {
    m.region(f.body).hints.iter().find_map(|h| match h {
        Hint::TypicalRange { hi, .. } | Hint::Volume { hi, .. } => Some((h, *hi)),
        _ => None,
    })
}

/// Versiones por tamaño de un bucle de filas, tal como las decide el backend CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SizeVersions {
    /// Slice que escribe el bucle de filas.
    pub out: String,
    /// Tamaño que se compara en cada llamada: el `%k` de `fold 0..%k`.
    pub size: String,
    /// Tipo del acumulador del `fold`.
    pub acc: String,
    /// Mayor K que compensa: con K de 1 a `max_k` el `fold` ocupa menos de
    /// [`SIZE_SPEC_MAX_BYTES`].
    pub max_k: u64,
    /// Volumetría declarada para `size`, si la hay: solo recorta.
    pub volume: Option<Volume>,
    /// K con versión propia (vacío: solo la general). La general va siempre detrás.
    pub ks: Vec<u64>,
    /// K de 1 a `max_k` que la volumetría quitó: van a una sola versión compacta, el
    /// `fold` desenrollado hasta la mayor de ellas con una guarda por paso, en vez de
    /// a la general (vacío sin volumetría o si no quitó ninguna; docs/07 §5.37).
    pub compact: Vec<u64>,
    /// Núcleo que se prueba antes: estas versiones son su ruta general.
    pub fallback_of: Option<&'static str>,
}

impl SizeVersions {
    /// Versiones para un `fold 0..size` cuyo acumulador ocupa `acc_bytes` (> 0) bytes:
    /// una por K de 1 a `max_k`, salvo las que caen fuera de la volumetría, que van
    /// juntas a la versión compacta.
    pub fn decide(out: String, size: String, acc: &TypeExpr, acc_bytes: u64, volume: Option<Volume>) -> Self {
        let max_k = ((SIZE_SPEC_MAX_BYTES - 1) / acc_bytes).min(SIZE_SPEC_MAX_K);
        let (lo, hi) = volume.map_or((0, u64::MAX), |v| (v.lo, v.hi));
        let (ks, compact) = (1..=max_k).partition(|k| (lo..=hi).contains(k));
        Self { out, size, acc: printer::fmt_type(acc), max_k, volume, ks, compact, fallback_of: None }
    }

    /// Las versiones en palabras, con `list` para escribir una lista de K: «K = 4, una
    /// compacta para K = 1, 2, 3, 5, 6, 7 y la general».
    pub fn versions_text(&self, list: impl Fn(&[u64]) -> String) -> String {
        match (self.ks.is_empty(), self.compact.is_empty()) {
            (true, true) => "solo la general".to_string(),
            (false, true) => format!("K = {} y la general", list(&self.ks)),
            (true, false) => format!("una compacta para K = {} y la general", list(&self.compact)),
            (false, false) => {
                format!("K = {}, una compacta para K = {} y la general", list(&self.ks), list(&self.compact))
            }
        }
    }
}

/// Si una pista cambió alguna decisión y por qué, para el autor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HintUse {
    /// La pista tal como se escribe en el fuente.
    pub hint: String,
    pub used: bool,
    pub why: String,
}

/// Un `alt` de la función: cuántas ramas tiene y con qué regla se elige.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AltUse {
    pub branches: usize,
    /// La regla `select` tal como se escribe; `None` si no hay (siempre la rama 0).
    pub select: Option<String>,
}

/// Los `alt` de una función, en el orden del fuente (también los anidados).
fn alt_uses(m: &Module, f: &FnDecl) -> Vec<AltUse> {
    fn walk(m: &Module, r: RegionId, out: &mut Vec<AltUse>) {
        for &nid in &m.region(r).nodes {
            let kind = &m.node(nid).kind;
            if let NodeKind::Alt { branches, select, .. } = kind {
                out.push(AltUse {
                    branches: branches.len(),
                    select: select.as_ref().map(printer::fmt_alt_select),
                });
            }
            for c in child_regions(kind) {
                walk(m, c, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(m, f.body, &mut out);
    out
}

/// Lo que `osirc plan` cuenta de una función, además del plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Explanation {
    /// Versiones por tamaño que emite el backend CPU, una entrada por bucle.
    pub size_versions: Vec<SizeVersions>,
    /// Por qué el backend CPU no decide versiones por tamaño (destino GPU, plantilla
    /// o error al bajar la función).
    pub size_note: Option<String>,
    pub hints: Vec<HintUse>,
    pub alts: Vec<AltUse>,
    /// Slices comprimidos (`where compress(R, codec)`): parámetro, códec y partes del
    /// contenedor en el ABI.
    pub compressed: Vec<(String, String, Vec<&'static str>)>,
}

impl FunctionPlan {
    /// Quita las reglas y variantes de CPU (`--ignore-cpu-hints`, `--baseline`,
    /// `--no-opt`) y anota la causa para explicarla.
    pub fn drop_cpu_hints(&mut self, why: &'static str) {
        self.storage = Default::default();
        self.ranges = Default::default();
        self.affinity = Default::default();
        self.cpu_rules.clear();
        self.local_shapes.clear();
        self.gemm_shapes.clear();
        self.cpu_variants.clear();
        self.cpu_hints_off = Some(why);
    }

    /// Una variante con la forma de una regla del autor es del autor: el perfil no
    /// puede cambiar esas formas ([`FunctionPlan::add_profile`]).
    pub fn is_author_variant(&self, dim: u32, rows: u32) -> bool {
        self.local_shapes.contains(&(dim, rows)) || self.cpu_rules.iter().any(|r| (r.dim, r.rows) == (dim, rows))
    }
}

impl ModulePlan {
    /// Rellena [`FunctionPlan::explain`] de cada función. `lower` baja la función con
    /// el backend CPU y devuelve las versiones por tamaño que decidió; solo se llama
    /// para funciones genéricas con destino CPU.
    pub fn explain<E: Display>(
        &mut self,
        m: &Module,
        mut lower: impl FnMut(&FnDecl, &FunctionPlan) -> Result<Vec<SizeVersions>, E>,
    ) {
        let options = self.options;
        for (f, p) in m.functions.iter().zip(self.functions.iter_mut()) {
            let (size_versions, size_note) = match (p.target, p.kernel) {
                (TargetDevice::Gpu(b), _) => (
                    Vec::new(),
                    Some(format!("el destino es {}: las versiones por tamaño son del backend CPU", gpu_name(b))),
                ),
                (_, Kernel::BatchDotF32) => (
                    Vec::new(),
                    Some("la función usa la plantilla de `osir.batch_dot_f32`, sin versiones por tamaño".into()),
                ),
                _ => match lower(f, p) {
                    Ok(v) => (v, None),
                    Err(e) => (Vec::new(), Some(format!("no se pudo bajar la función: {e}"))),
                },
            };
            let hints = explain_hints(m, f, p, options, &size_versions, size_note.as_deref());
            let alts = alt_uses(m, f);
            let compressed = f
                .params
                .iter()
                .filter_map(|(pname, _)| {
                    let codec = param_codec(f, pname)?;
                    let parts = codec_parts(codec)?.iter().map(|c| c.name).collect();
                    Some((pname.clone(), codec.to_string(), parts))
                })
                .collect();
            p.explain = Some(Explanation { size_versions, size_note, hints, alts, compressed });
        }
    }

    /// Resumen legible de [`ModulePlan::explain`], en líneas de comentario YAML.
    pub fn explain_text(&self) -> String {
        let mut out = String::from("# Versiones por tamaño y pistas del autor\n");
        for p in &self.functions {
            let Some(ex) = &p.explain else { continue };
            let dest = match p.target {
                TargetDevice::Gpu(b) => gpu_name(b).to_string(),
                _ if p.cpu_threads == 1 => "CPU, 1 hilo".into(),
                _ => format!("CPU, {} hilos", p.cpu_threads),
            };
            let _ = writeln!(out, "#\n# {} ({dest})", p.fn_name);
            if let Some(note) = &ex.size_note {
                let _ = writeln!(out, "#   versiones por tamaño: ninguna ({note})");
            } else if ex.size_versions.is_empty() {
                let _ = writeln!(
                    out,
                    "#   versiones por tamaño: ninguna (ningún bucle de filas tiene un `fold 0..%k` con `%k` de fuera del bucle)"
                );
            } else {
                let _ = writeln!(out, "#   versiones por tamaño (se elige en cada llamada con el tamaño real):");
                for s in &ex.size_versions {
                    let which = s.versions_text(join);
                    let first = s.fallback_of.map(|k| format!("{k}; si su guarda falla, ")).unwrap_or_default();
                    let _ = writeln!(out, "#     bucle que escribe {}, fold 0..{} de {}: {first}{which}", s.out, s.size, s.acc);
                }
            }
            if p.target == TargetDevice::Cpu && p.kernel == Kernel::Generic {
                if p.cpu_variants.is_empty() {
                    let _ = writeln!(out, "#   variantes por forma: ninguna (todas usan el reparto por trabajo)");
                } else {
                    let _ = writeln!(out, "#   variantes por forma (dim × filas exactas; el resto, reparto por trabajo):");
                    for v in &p.cpu_variants {
                        let _ = writeln!(
                            out,
                            "#     {}×{}: {}, {}",
                            v.dim,
                            v.rows,
                            schedule_text(v.schedule),
                            if p.is_author_variant(v.dim, v.rows) { "del autor" } else { "del perfil" }
                        );
                    }
                }
            }
            for (pname, codec, parts) in &ex.compressed {
                let abi: Vec<String> = parts.iter().map(|q| format!("{pname}_{q}")).collect();
                let where_ = match p.target {
                    TargetDevice::Gpu(b) => format!("{} no lo baja todavía", gpu_name(b)),
                    _ => format!("cada {pname}[k] se descomprime en el bucle que lo lee"),
                };
                let _ = writeln!(
                    out,
                    "#   {pname} llega comprimido con {codec}: en el ABI, {}; {where_}",
                    abi.join(", ")
                );
            }
            if !ex.alts.is_empty() {
                let _ = writeln!(out, "#   alt (la regla se evalúa en cada ejecución):");
                for a in &ex.alts {
                    match &a.select {
                        Some(s) => {
                            let _ = writeln!(out, "#     {} ramas, select = {s}", a.branches);
                        }
                        None => {
                            let _ = writeln!(out, "#     {} ramas, sin regla: siempre la rama 0", a.branches);
                        }
                    }
                }
            }
            if ex.hints.is_empty() {
                let _ = writeln!(out, "#   pistas: ninguna");
                continue;
            }
            let w = ex.hints.iter().map(|h| h.hint.chars().count()).max().unwrap_or(0).max(5);
            let _ = writeln!(out, "#   pistas:");
            let _ = writeln!(out, "#     {:<w$}  {:<8}  por qué", "pista", "uso");
            for h in &ex.hints {
                let uso = if h.used { "usada" } else { "ignorada" };
                let _ = writeln!(out, "#     {:<w$}  {uso:<8}  {}", h.hint, h.why);
            }
        }
        out
    }
}

pub(crate) fn gpu_name(b: GpuBackend) -> &'static str {
    match b {
        GpuBackend::Metal => "Metal",
        GpuBackend::CudaPtx => "CUDA PTX",
        GpuBackend::Wgsl => "WGSL",
        GpuBackend::SpirV => "SPIR-V",
        GpuBackend::Hip => "HIP",
    }
}

fn join(ks: &[u64]) -> String {
    ks.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")
}

fn schedule_text(s: CpuSchedule) -> String {
    let mut t = match (s.threads, s.parts_per_thread) {
        (1, _) => "en serie (1 hilo)".to_string(),
        (n, 0) => format!("con {n} hilos y el reparto por trabajo"),
        (n, 1) => format!("con {n} hilos, una partición por hilo"),
        (n, k) => format!("con {n} hilos, {k} particiones por hilo"),
    };
    if s.interleave > 0 {
        let _ = write!(t, ", intercalado {}", s.interleave);
    }
    match s.width {
        0 => {}
        1 => t.push_str(", fold sin vectorizar"),
        w => {
            let _ = write!(t, ", fold de ancho {w}");
        }
    }
    t
}

fn explain_hints(
    m: &Module,
    f: &FnDecl,
    p: &FunctionPlan,
    options: PlanOptions,
    sizes: &[SizeVersions],
    size_note: Option<&str>,
) -> Vec<HintUse> {
    let volumes = size_hints(m, f);
    let auto = auto_size_hint(m, f);
    let shapes = ShapeVolumes::of(m, f);
    function_hints(m, f)
        .into_iter()
        .map(|h| {
            let (used, why) = match h {
                Hint::Prefetch { .. } => (
                    p.target == TargetDevice::Cpu,
                    "La CPU puede precargar lecturas escalares del slice en la ruta genérica".into(),
                ),
                Hint::Strategy { rule, .. } => strategy_use(p, rule),
                Hint::TypicalRange { .. } | Hint::Volume { .. } => {
                    let mut parts = Vec::new();
                    let mut used = false;
                    match volumes.iter().find(|(x, ..)| std::ptr::eq(*x, h)) {
                        Some((_, v, vol, status)) => {
                            used |= volume_use(p, v, *vol, *status, sizes, size_note, &mut parts);
                            if let Some((axis, a)) = shapes.as_ref().and_then(|s| s.axis(v))
                                && *status == VolumeUse::Taken
                                && p.target == TargetDevice::Cpu
                            {
                                parts.push(format!(
                                    "`osirc tune-cpu` no calibra formas con {axis} fuera de {}..{}",
                                    a.volume.lo, a.volume.hi
                                ));
                            }
                        }
                        None => parts.push("no nombra un valor".to_string()),
                    }
                    if let Some((_, hi)) = auto.filter(|(x, _)| std::ptr::eq(*x, h)) {
                        let (gpu, min, what) = match options.target {
                            TargetDevice::Auto { gpu_backend, gpu_min_elements } => {
                                used = true;
                                (gpu_backend, gpu_min_elements, "elige el destino")
                            }
                            _ => (GpuBackend::Metal, AUTO_GPU_MIN_ELEMENTS, "con --target=auto elegiría el destino"),
                        };
                        let (cmp, to) = if hi >= min { ("≥", gpu_name(gpu)) } else { ("<", "CPU") };
                        let part = format!("{what}: hasta {hi} {cmp} {min} elementos → {to}");
                        // Si decide el destino, es lo primero que importa.
                        if used_auto(options) {
                            parts.insert(0, part);
                        } else {
                            parts.push(part);
                        }
                    }
                    if let Hint::Volume { typical: Some(t), .. } = h {
                        parts.push(format!("`typical = {t}` no lo usa todavía ninguna decisión"));
                    }
                    (used, parts.join("; "))
                }
                Hint::Selectivity { .. } if p.cpu_hints_off.is_some() => (false, p.cpu_hints_off.unwrap().into()),
                Hint::Selectivity { .. } if p.target == TargetDevice::Cpu => selectivity_use(m, f, h),
                Hint::Selectivity { .. } => (false, "solo se aplica en CPU".into()),
                Hint::Inline { .. } => match p.target {
                    TargetDevice::Cpu => (true, "cada llamada se sustituye por el cuerpo de la función".into()),
                    _ => (false, "solo se aplica en CPU".into()),
                },
                Hint::Likely { expr, prob, .. } => {
                    let c = printer::fmt_expr(expr);
                    let gamma = matches!(expr, Expr::Var(v) if gamma_on(m, f, v));
                    let hard = (crate::SPEC_MIN_P..=1.0 - crate::SPEC_MIN_P).contains(prob);
                    match (gamma, hard, p.target == TargetDevice::Cpu) {
                        (true, true, true) => (
                            true,
                            format!(
                                "el `gamma` sobre `{c}` se genera sin saltos si sus ramas son pequeñas y puras (como mucho 8 nodos: `const`, `cast`, operaciones sin división entera y lecturas de slices): calcula las dos y elige con `select`"
                            ),
                        ),
                        (true, true, false) => (false, format!("solo la CPU genera sin saltos el `gamma` sobre `{c}`")),
                        (true, false, _) => (
                            false,
                            format!(
                                "con p fuera de {}..{} el salto se predice bien: el `gamma` sobre `{c}` se queda con saltos",
                                crate::SPEC_MIN_P,
                                1.0 - crate::SPEC_MIN_P
                            ),
                        ),
                        (false, ..) => (false, format!("ningún `gamma` decide sobre `{c}`")),
                    }
                }
            };
            HintUse { hint: fmt_hint(h), used, why }
        })
        .collect()
}

fn used_auto(options: PlanOptions) -> bool {
    matches!(options.target, TargetDevice::Auto { .. })
}

fn strategy_use(p: &FunctionPlan, rule: &CpuRule) -> (bool, String) {
    let shape = format!("{}×{}", rule.dim, rule.rows);
    if !p.cpu_rules.contains(rule) {
        let why = match (p.cpu_hints_off, p.target) {
            (Some(off), _) => format!("{off} quita las estrategias de CPU"),
            (None, TargetDevice::Gpu(b)) => {
                format!("el destino es {}: las estrategias son del backend CPU", gpu_name(b))
            }
            (None, _) => "el plan no la recoge".to_string(),
        };
        return (false, why);
    }
    let variant = p.cpu_variants.iter().find(|v| (v.dim, v.rows) == (rule.dim, rule.rows));
    match (rule.strategy, variant) {
        (CpuStrategy::Default, _) => (
            true,
            format!("la forma {shape} conserva el reparto por trabajo y ningún perfil la cambia"),
        ),
        (_, Some(v)) => (true, format!("la forma {shape} va {}", schedule_text(v.schedule))),
        (s, None) => (
            false,
            format!(
                "con 1 hilo todo va en serie y `{}` no cambia nada (prueba con --threads=N); solo deja la forma {shape} fuera del perfil",
                s.name()
            ),
        ),
    }
}

/// Explica una pista de tamaño frente a las versiones que decidió el backend CPU.
/// Devuelve si recortó alguna.
fn volume_use(
    p: &FunctionPlan,
    v: &str,
    vol: Volume,
    status: VolumeUse,
    sizes: &[SizeVersions],
    size_note: Option<&str>,
    parts: &mut Vec<String>,
) -> bool {
    if let TargetDevice::Gpu(b) = p.target {
        parts.push(format!("el backend {} no tiene versiones por tamaño", gpu_name(b)));
        return false;
    }
    match status {
        VolumeUse::Rebound => {
            parts.push(format!("`{v}` se liga más de una vez en la función y el backend no sabe a cuál se refiere"));
            return false;
        }
        VolumeUse::Shadowed => {
            parts.push(format!("ya cuenta otra pista de tamaño anterior para `{v}`"));
            return false;
        }
        VolumeUse::Taken => {}
    }
    if let Some(note) = size_note {
        parts.push(note.to_string());
        return false;
    }
    let range = format!("{}..{}", vol.lo, vol.hi);
    let mut used = false;
    let mut found = false;
    for s in sizes.iter().filter(|s| s.size == v) {
        found = true;
        if s.ks.len() as u64 == s.max_k {
            parts.push(format!(
                "no recorta nada: las K de 1 a {} del bucle que escribe {} caen en {range}",
                s.max_k, s.out
            ));
        } else if s.ks.is_empty() {
            used = true;
            parts.push(format!(
                "quita las versiones fijas del bucle que escribe {} (ninguna K de 1 a {} cae en {range}): esas K van a una sola versión compacta",
                s.out, s.max_k
            ));
        } else {
            used = true;
            parts.push(format!(
                "recorta las versiones del bucle que escribe {} a K = {} (de 1 a {}); las demás van a una sola versión compacta",
                s.out,
                join(&s.ks),
                s.max_k
            ));
        }
    }
    if !found {
        parts.push(format!(
            "`{v}` no es la longitud de ningún `fold` que el backend CPU versione por tamaño"
        ));
    }
    used
}
