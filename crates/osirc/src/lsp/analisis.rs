//! Lo que el compilador sabe del documento: sus errores, sus tipos y sus regiones. Son los mismos
//! que da `osirc verify`. De los demás ficheros del programa solo se leen las firmas.
use super::programa::Programa;
use super::recorte::recorta;
use super::arreglos;
use super::texto::{Texto, declaraciones};
use crate::{limites, mark_dynamic_devices};
use osir_core::facts::{RegionFacts, child_regions, node_binders};
use osir_core::parser::source::{Piece, pieces};
use osir_core::parser::{UnitMode, UnitReport, parse_with_units, syntax_errors};
use osir_core::*;
use osir_plan::{PlanOptions, TargetDevice, plan_module};
use osir_verify::{Diagnostic, RegionTypes, function_types, verify_functions, verify_module};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

/// Con qué se compila el programa, que lo sabe quien usa el editor.
#[derive(Clone, PartialEq)]
pub struct Ajustes {
    /// Como `--target` en `osirc verify`: `cpu`, `metal`, `cuda`, `wgsl`, `spirv`, `hip` o `auto`.
    pub destino: String,
    pub recetas: Vec<String>,
    pub consejos: bool,
    pub unidades: UnitMode,
}

impl Default for Ajustes {
    fn default() -> Self {
        Self { destino: "cpu".into(), recetas: vec![], consejos: true, unidades: UnitMode::Check }
    }
}

/// Un diagnóstico, y si es de una función de las recetas.
pub struct Hallazgo {
    pub receta: bool,
    pub d: Diagnostic,
}

pub struct Analisis {
    pub programa: Programa,
    /// El programa verificado, o `None` si no se entiende.
    pub modulo: Option<Module>,
    /// Las funciones que salen del documento.
    pub propias: BTreeSet<String>,
    pub hallazgos: Vec<Hallazgo>,
    tipos: HashMap<String, RegionTypes>,
}

/// Errores de sintaxis que se enseñan de una vez.
const A_LA_VEZ: usize = 50;

/// `Err` con lo que no se entiende y cuántos errores hay.
fn lee(p: &Programa, unidades: UnitMode) -> Result<Module, Vec<Hallazgo>> {
    match parse_with_units(&p.texto, &p.recetas, &Default::default(), unidades) {
        Ok((m, _)) => Ok(m),
        Err(e) => Err(syntax_errors(&p.texto, &p.recetas, unidades, e).into_iter().take(A_LA_VEZ)
            .map(|(receta, e)| Hallazgo { receta, d: Diagnostic::syntax(e.message, e.span) }).collect()),
    }
}

impl Analisis {
    /// `con_recetas` da el mismo programa con las que parecen faltar, y solo se pide si sin ellas
    /// no se entiende.
    pub fn nuevo(programa: Programa, doc: &Path, a: &Ajustes, con_recetas: impl FnOnce(&Programa) -> Option<Programa>) -> Self {
        let mut programa = programa;
        let mut leido = lee(&programa, a.unidades);
        if let Err(errores) = &leido
            && let Some(p) = con_recetas(&programa)
        {
            let otra = lee(&p, a.unidades);
            if otra.as_ref().map_or_else(|e| e.len() < errores.len(), |_| true) {
                (programa, leido) = (p, otra);
            }
        }
        let modulo = match leido {
            Ok(m) => m,
            Err(hallazgos) => return Self { programa, modulo: None, propias: BTreeSet::new(), hallazgos, tipos: HashMap::new() },
        };
        let propias: BTreeSet<String> = modulo.functions.iter()
            .filter(|f| programa.donde(modulo.library_functions.contains(&f.name), f.span).is_some_and(|(r, _)| r == doc))
            .map(|f| f.name.clone()).collect();
        let es_propia = |f: &FnDecl| propias.contains(&f.name);
        let res = verify_functions(modulo, es_propia);
        let mut todos = res.diagnostics.clone();
        if !res.has_errors() {
            // Con errores, los avisos solo distraen: medio programa puede parecer sin usar.
            todos.extend(res.lints_of(es_propia));
            todos.extend(de_gpu(&res.module, &propias, a));
        }
        let bibliotecas = &res.module.library_functions;
        let mut hallazgos: Vec<Hallazgo> = todos.into_iter().map(|d| Hallazgo { receta: bibliotecas.contains(&d.function), d }).collect();
        // Una plantilla que se usa varias veces falla igual en todas.
        let mut vistos = HashSet::new();
        hallazgos.retain(|h| vistos.insert((h.d.code, h.d.span.line, h.d.span.col, h.d.message.clone())));
        Self { programa, modulo: Some(res.module), propias, hallazgos, tipos: HashMap::new() }
    }

    fn tipos(&mut self, funcion: &str) -> Option<(&Module, &RegionTypes)> {
        let m = self.modulo.as_mut()?;
        if !self.tipos.contains_key(funcion) {
            self.tipos.insert(funcion.to_string(), function_types(m, funcion));
        }
        Some((m, &self.tipos[funcion]))
    }

    /// La función del módulo que se escribe en esa línea y columna del documento.
    pub fn funcion(&self, doc: &Path, at: Span) -> Option<&FnDecl> {
        let m = self.modulo.as_ref()?;
        self.propias.iter().filter_map(|n| m.find_function(n)).find(|f| {
            self.programa.donde(m.library_functions.contains(&f.name), f.span) == Some((doc, at))
        })
    }

    /// El tipo de `nombre`, al que da nombre la operación que empieza en `at`. `interior`: es de
    /// las que solo valen dentro de sus llaves.
    pub fn tipo(&mut self, doc: &Path, funcion: &str, nombre: &str, at: Span, interior: bool) -> Option<TypeExpr> {
        let linea = self.programa.linea(doc, at.line)?;
        let at = Span { line: linea, ..at };
        let (m, tipos) = self.tipos(funcion)?;
        let f = m.find_function(funcion)?;
        let mut quedan = vec![f.body];
        while let Some(r) = quedan.pop() {
            for &n in &m.region(r).nodes {
                let n = m.node(n);
                let dentro = child_regions(&n.kind);
                if n.span == at {
                    if !interior && n.bindings.iter().any(|b| b == nombre) {
                        return tipos.get(&r)?.get(nombre).cloned();
                    }
                    if interior && node_binders(&n.kind).iter().any(|b| b == nombre) {
                        return dentro.iter().find_map(|r| tipos.get(r)?.get(nombre)).cloned();
                    }
                }
                quedan.extend(dentro);
            }
        }
        None
    }

    /// Todo lo que se sabe de una región de una función.
    pub fn region(&mut self, funcion: &str, region: &str) -> Option<Region> {
        let (m, tipos) = self.tipos(funcion)?;
        let f = m.find_function(funcion)?;
        let mut hechos = RegionFacts::from_where(&f.where_clauses);
        let mut todas: BTreeSet<String> = f.region_params.iter().cloned().collect();
        let mut nuevas = BTreeSet::new();
        let mut origen = f.region_params.iter().any(|r| r == region).then(|| format!("Parámetro de `{funcion}`: la elige quien llama."));
        let mut quedan = vec![f.body];
        while let Some(r) = quedan.pop() {
            for &n in &m.region(r).nodes {
                let n = m.node(n);
                let (de, sale): (Vec<&String>, String) = match &n.kind {
                    NodeKind::RegionAlloc { region: r, len, elem_ty } => {
                        nuevas.insert(r.clone());
                        (vec![r], format!("Memoria nueva: {} elementos de `{}`, que se libera al acabar.", printer::fmt_expr(len), printer::fmt_type(elem_ty)))
                    }
                    NodeKind::RegionBytes { region: r, data } => (vec![r], format!("Texto constante de {} bytes.", data.len())),
                    NodeKind::RegionSplit { region: r, left, right, at, .. } => {
                        hechos.add_split(r, left, right);
                        (vec![left, right], format!("Parte de `{r}`, partida en {}: `{left}` va delante y `{right}` detrás.", printer::fmt_expr(at)))
                    }
                    NodeKind::RegionFreeze { region: r, frozen, .. } => (vec![frozen], format!("La memoria de `{r}`, ya solo para leer.")),
                    NodeKind::RegionView { region: r, view, elem_ty, .. } => {
                        hechos.add_view(r, view);
                        (vec![view], format!("La memoria de `{r}`, mirada como `{}`.", printer::fmt_type(elem_ty)))
                    }
                    NodeKind::ParBlocks { outs, .. } => {
                        for o in outs {
                            todas.insert(o.block.clone());
                            if o.block == region {
                                origen.get_or_insert("El bloque de cada vuelta, que es solo suyo.".into());
                            }
                        }
                        (vec![], String::new())
                    }
                    _ => (vec![], String::new()),
                };
                if de.iter().any(|r| *r == region) {
                    origen.get_or_insert(sale);
                }
                todas.extend(de.into_iter().cloned());
                quedan.extend(child_regions(&n.kind));
            }
        }
        if region == "world" {
            origen = Some("Lo que hay fuera del programa: ficheros, red, reloj y funciones externas.".into());
        }
        let origen = origen?;
        // La memoria nueva no se solapa con ninguna que ya hubiera.
        let ajena = |a: &str, b: &str| nuevas.contains(a) && (nuevas.contains(b) || f.region_params.iter().any(|r| r == b));
        let disjuntas = todas.iter().filter(|o| *o != region && (hechos.is_disjoint(region, o) || ajena(region, o) || ajena(o, region))).cloned().collect();
        let resto = todas.iter().filter(|o| *o != region && f.region_params.contains(o)).cloned().collect::<Vec<_>>();
        let mut viven = BTreeSet::new();
        for nombres in tipos.values() {
            for (n, ty) in nombres {
                if matches!(ty, TypeExpr::Slice { region: r, .. } if r == region) {
                    viven.insert(format!("{n}: {}", printer::fmt_type(ty)));
                }
            }
        }
        Some(Region { origen, disjuntas, resto, viven: viven.into_iter().collect() })
    }

    /// Las unidades de cada cantidad de un bloque `quantities`.
    pub fn unidades(&self, funcion: &str) -> Option<UnitReport> {
        let (_, informes) = parse_with_units(&self.programa.texto, &self.programa.recetas, &Default::default(), UnitMode::Observe).ok()?;
        informes.into_iter().find(|r| r.function == funcion)
    }
}

pub struct Region {
    pub origen: String,
    pub disjuntas: Vec<String>,
    /// Las otras regiones de la función.
    pub resto: Vec<String>,
    /// Los slices que hay en ella, con su tipo.
    pub viven: Vec<String>,
}

/// Lo que no admite la GPU, si se compila para ella (spec/verifier-invariants.md §2.4).
fn de_gpu(m: &Module, propias: &BTreeSet<String>, a: &Ajustes) -> Vec<Diagnostic> {
    let destino = match &*a.destino {
        "cpu" | "wasm32" => return vec![],
        "cuda" => "ptx",
        "webgpu" => "wgsl",
        otro => otro,
    };
    let Some(opciones) = PlanOptions::for_target(destino) else { return vec![] };
    // Los mismos que `osirc verify --target`.
    let hilos = if destino == "auto" { std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32) } else { 1 };
    let opciones = opciones.with_cpu_threads(hilos);
    let m = recorta(m, |n| propias.contains(n));
    let mut out = if destino == "auto" {
        let mut m = verify_module(m).module;
        osir_opt::optimize_module(&mut m);
        let m = verify_module(m).module;
        let mut plan = plan_module(&m, opciones);
        mark_dynamic_devices(&m, &mut plan, false);
        osir_llvm::cpu_loops(&m, &plan).map_or_else(|e| vec![limites::sin_codigo(&m, e)], |l| limites::notas(&m, l))
    } else {
        let plan = plan_module(&m, opciones);
        let TargetDevice::Gpu(gpu) = plan.options.target else { return vec![] };
        limites::errores(&m, osir_llvm::gpu_limits_for(&m, &plan, gpu))
    };
    out.retain(|d| propias.contains(&d.function));
    out
}

/// Lo que un diagnóstico subraya: el símbolo, si es de sintaxis o de un nombre, o la operación
/// hasta el final de su línea.
pub fn subraya(t: &Texto, p: &[Piece], d: &Diagnostic) -> std::ops::Range<usize> {
    let desde = t.sitio(d.span);
    let i = p.partition_point(|x| x.end() <= desde);
    let Some(x) = p.get(i).filter(|x| x.start <= desde) else {
        // Falta algo al final: se señala lo último que hay.
        let ultimo = p[..i.min(p.len())].last();
        return ultimo.map_or(0..0, |u| u.start..u.end());
    };
    if d.is_syntax() || d.code == "W201" && !x.is("(") {
        return x.start..x.end();
    }
    if x.is("fn") {
        return x.start..p.get(i + 1).map_or(x.end(), |n| n.end());
    }
    // `%z` de «Undefined identifier `%z`», si está en la operación.
    let nombre = d.message.split('`').nth(1).filter(|_| matches!(d.code, "E102" | "E201"));
    if let Some(n) = nombre.and_then(|n| p[i..arreglos::fin_operacion(p, i)].iter().find(|y| y.text == n)) {
        return n.start..n.end();
    }
    let fin = p[i..].iter().take_while(|y| y.at.line == x.at.line && y.kind != source::PieceKind::Comment).last();
    x.start..fin.map_or(x.end(), |f| f.end())
}

use osir_core::parser::source;

/// Las funciones que el documento saca de plantillas de las recetas: el compilador les pone la línea
/// que tienen allí, y aquí hace falta la de `specialize`.
pub fn de_plantilla(programa: &Programa) -> HashMap<String, Span> {
    if programa.recetas.is_empty() {
        return HashMap::new();
    }
    let p = pieces(&programa.texto).0;
    declaraciones(&p).iter().filter(|d| d.clase == "specialize").filter_map(|d| d.nombre).map(|n| (p[n].text.to_string(), p[n].at)).collect()
}
