//! Escenarios de despliegue (PLAN.md, «Escenarios de despliegue parametrizables
//! (JSON)», pasos 1 y 2).
//!
//! El código nombra sus magnitudes (`hint.volume(%n, 1..10000000, name = "pedidos")`)
//! y un fichero JSON versionado (`osir_config: 1`) les da valores en cada escenario,
//! junto con los hilos y el destino de la máquina. Un escenario no inventa decisiones
//! nuevas: [`Scenario::apply`] cambia el rango y el valor típico de las pistas con
//! nombre y [`Scenario::options`] fija hilos y destino. Lo demás lo deciden las mismas
//! funciones de siempre ([`crate::plan_module`], [`declared_volumes`],
//! [`SizeVersions::decide`] en el backend, [`ShapeVolumes`]), así que el plan de un
//! escenario no puede contar algo distinto de lo que se compilaría con esas pistas.
//!
//! La validación es estricta: una clave desconocida, un nombre que no existe en el
//! código o un rango vacío son errores con su línea y columna, no avisos.

use crate::json::{self, Json, Key, Node, Pos};
use crate::{
    CpuSchedule, FunctionPlan, ModulePlan, PAR_MIN_PART_WORK, PlanOptions, ShapeVolumes, TargetDevice, Volume,
    VolumeUse, auto_size_hint, function_hints, gpu_name, size_hints,
};
use osir_core::*;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write};

/// Versión del esquema que entiende este compilador.
pub const CONFIG_VERSION: u64 = 1;

/// Destinos de `machine.target`: los mismos que `--target`.
pub const TARGETS: &[&str] = &["cpu", "wasm32", "metal", "ptx", "wgsl", "spirv", "hip", "auto"];

/// Hilos que admite `machine.threads` (los mismos que `tune-cpu`).
const MAX_THREADS: u64 = 64;

impl PlanOptions {
    /// Opciones de un destino por su nombre en `--target` o `machine.target`.
    pub fn for_target(name: &str) -> Option<Self> {
        Some(match name {
            "cpu" => Self::default(),
            "wasm32" => Self::wasm32(),
            "metal" => Self::for_gpu(crate::GpuBackend::Metal),
            "ptx" => Self::for_gpu(crate::GpuBackend::CudaPtx),
            "wgsl" => Self::for_gpu(crate::GpuBackend::Wgsl),
            "spirv" => Self::for_gpu(crate::GpuBackend::SpirV),
            "hip" => Self::for_gpu(crate::GpuBackend::Hip),
            "auto" => Self::auto_heterogeneous(crate::GpuBackend::Metal),
            _ => return None,
        })
    }
}

/// Error de un fichero de configuración, con su posición si la tiene.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    pub pos: Option<Pos>,
    pub message: String,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.pos {
            Some(p) => write!(f, "{p}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

fn err<T>(pos: Pos, message: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError { pos: Some(pos), message: message.into() })
}

/// Una pista `hint.volume(.., name = "n")` del módulo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedVolume {
    pub name: String,
    pub function: String,
    /// La pista tal como se escribe en el fuente.
    pub hint: String,
    pub volume: Volume,
}

/// Magnitudes con nombre del módulo, función a función y en el orden en que el
/// compilador consulta las pistas ([`function_hints`]).
pub fn named_volumes(m: &Module) -> Vec<NamedVolume> {
    let mut out = Vec::new();
    for f in &m.functions {
        for h in function_hints(m, f) {
            if let Hint::Volume { lo, hi, typical, name: Some(name), .. } = h {
                out.push(NamedVolume {
                    name: name.clone(),
                    function: f.name.clone(),
                    hint: printer::fmt_hint(h),
                    volume: Volume { lo: *lo, hi: *hi, typical: *typical },
                });
            }
        }
    }
    out
}

/// Rango y típico de una magnitud: `25`, `1..500` o `1..500, típico 80`.
pub fn volume_text(v: Volume) -> String {
    let mut s = if v.lo == v.hi { v.lo.to_string() } else { format!("{}..{}", v.lo, v.hi) };
    if let Some(t) = v.typical.filter(|_| v.lo != v.hi) {
        let _ = write!(s, ", típico {t}");
    }
    s
}

/// Valor de una magnitud en un escenario.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Magnitude {
    pub name: String,
    pub volume: Volume,
    /// Expresión de `magnitudes` si se deriva de otros valores.
    pub derived: Option<String>,
}

/// Un escenario ya validado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scenario {
    pub name: String,
    pub description: Option<String>,
    /// Los valores de `values`, en el orden del fichero.
    pub values: Vec<Magnitude>,
    /// Las magnitudes del código a las que el escenario da valor (directo o derivado),
    /// en el orden de [`named_volumes`].
    pub magnitudes: Vec<Magnitude>,
    pub threads: Option<u32>,
    pub target: Option<String>,
    pub cpu_profile: Option<String>,
    pub strategies: Vec<(String, CpuRule)>,
    /// Claves que se aceptan pero que ninguna decisión lee todavía, como se escriben.
    pub unused: Vec<String>,
}

/// Un fichero `--config` ya validado contra el módulo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub module: Option<String>,
    /// Huella FNV-1a de 64 bits del texto del fichero.
    pub fingerprint: u64,
    pub scenarios: Vec<Scenario>,
}

impl Scenario {
    /// Opciones del plan para este escenario: hilos y destino del escenario (1 hilo y
    /// CPU si no los da), el resto de `base`.
    pub fn options(&self, base: PlanOptions) -> PlanOptions {
        let target = PlanOptions::for_target(self.target.as_deref().unwrap_or("cpu")).map_or(base.target, |o| o.target);
        PlanOptions { target, cpu_threads: self.threads.unwrap_or(1), ..base }
    }

    /// El módulo con el rango y el típico de este escenario en cada `hint.volume` con
    /// nombre. Las pistas sin nombre, o con un nombre al que el escenario no da valor,
    /// se quedan como están. Una pista nunca cambia el resultado (EPI-HINT).
    pub fn apply(&self, m: &Module) -> Module {
        let mut m = m.clone();
        for r in &mut m.regions {
            for h in &mut r.hints {
                if let Hint::Volume { lo, hi, typical, name: Some(n), .. } = h
                    && let Some(g) = self.magnitudes.iter().find(|g| g.name == *n)
                {
                    (*lo, *hi, *typical) = (g.volume.lo, g.volume.hi, g.volume.typical);
                }
            }
        }
        for (name, rule) in &self.strategies {
            if let Some(f) = m.find_function(name) {
                let (body, span) = (f.body, f.span);
                m.region_mut(body).hints.push(Hint::Strategy { rule: *rule, span });
            }
        }
        m
    }
}

impl Config {
    /// Lee y valida un fichero `--config` contra las magnitudes del módulo.
    pub fn parse(text: &str, m: &Module) -> Result<Self, ConfigError> {
        let root = json::parse(text).map_err(|(pos, message)| ConfigError { pos: Some(pos), message })?;
        let Json::Obj(top) = &root.value else {
            return err(root.pos, format!("el fichero debe ser un objeto JSON y es {}", root.value.kind()));
        };
        let version = get(top, "osir_config").ok_or_else(|| ConfigError {
            pos: Some(root.pos),
            message: format!("falta «osir_config», la versión del esquema (hoy, {CONFIG_VERSION})"),
        })?;
        let v = uint(version, "osir_config")?;
        if v != CONFIG_VERSION {
            return err(version.pos, format!("este osirc solo entiende osir_config {CONFIG_VERSION}, no {v}"));
        }
        check_keys(top, &["osir_config", "module", "magnitudes", "scenarios"], &[], "el fichero")?;
        let module = match get(top, "module") {
            Some(n) => {
                let name = string(n, "module")?;
                if name != m.name {
                    return err(n.pos, format!("el fichero es para el módulo «{name}» y el programa es «{}»", m.name));
                }
                Some(name.to_string())
            }
            None => None,
        };
        let named = named_volumes(m);
        let mut code: Vec<&str> = Vec::new();
        for nv in &named {
            if !code.contains(&nv.name.as_str()) {
                code.push(&nv.name);
            }
        }
        // Magnitudes derivadas: nombre del código → expresión.
        let mut derived: Vec<(&str, String, MExpr, Pos)> = Vec::new();
        if let Some(n) = get(top, "magnitudes") {
            for (k, v) in object(n, "magnitudes")? {
                if !code.contains(&k.name.as_str()) {
                    return err(k.pos, not_in_code(&k.name, &code));
                }
                let text = string(v, &format!("magnitudes.{}", k.name))?;
                let e = MExpr::parse(text).map_err(|(off, msg)| ConfigError {
                    pos: Some(Pos { line: v.pos.line, col: v.pos.col + 1 + off as u32 }),
                    message: format!("en la expresión de «{}»: {msg}", k.name),
                })?;
                derived.push((k.name.as_str(), text.to_string(), e, v.pos));
            }
        }
        let mut inputs: Vec<String> = Vec::new();
        for (_, _, e, _) in &derived {
            e.names(&mut inputs);
        }
        let Some(sn) = get(top, "scenarios") else {
            return err(root.pos, "falta «scenarios», con al menos un escenario");
        };
        let members = object(sn, "scenarios")?;
        if members.is_empty() {
            return err(sn.pos, "«scenarios» no tiene ningún escenario");
        }
        let mut scenarios = Vec::new();
        for (k, v) in members {
            scenarios.push(parse_scenario(m, k, v, &named, &code, &derived, &inputs)?);
        }
        Ok(Self { module, fingerprint: fnv1a(text.as_bytes()), scenarios })
    }

    pub fn scenario(&self, name: &str) -> Option<&Scenario> {
        self.scenarios.iter().find(|s| s.name == name)
    }
}

fn parse_scenario(
    module: &Module,
    k: &Key,
    v: &Node,
    named: &[NamedVolume],
    code: &[&str],
    derived: &[(&str, String, MExpr, Pos)],
    inputs: &[String],
) -> Result<Scenario, ConfigError> {
    let name = &k.name;
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
        return err(k.pos, format!("nombre de escenario «{name}» no válido: usa letras, cifras, «_» o «-»"));
    }
    let what = format!("el escenario «{name}»");
    let body = object(v, &what)?;
    check_keys(
        body,
        &["description", "values", "machine", "goal", "cpu_profile", "strategies"],
        &[],
        &what,
    )?;
    let mut s = Scenario {
        name: name.clone(),
        description: get(body, "description").map(|n| string(n, "description")).transpose()?.map(str::to_string),
        values: Vec::new(),
        magnitudes: Vec::new(),
        threads: None,
        target: None,
        cpu_profile: None,
        strategies: Vec::new(),
        unused: Vec::new(),
    };
    // Posición de cada valor, para señalar el que se sale del código.
    let mut at: HashMap<&str, Pos> = HashMap::new();
    if let Some(n) = get(body, "values") {
        for (vk, vv) in object(n, "values")? {
            let vname = vk.name.as_str();
            if let Some((_, text, ..)) = derived.iter().find(|(d, ..)| *d == vname) {
                return err(vk.pos, format!("«{vname}» se deriva en «magnitudes» ({text}): no se le da valor"));
            }
            if !code.contains(&vname) && !inputs.iter().any(|i| i == vname) {
                let mut known: Vec<&str> = code.to_vec();
                known.extend(inputs.iter().map(String::as_str));
                return err(
                    vk.pos,
                    format!(
                        "«{vname}» no es una magnitud del código ni la usa ninguna de «magnitudes»{}",
                        suggest(vname, &known)
                    ),
                );
            }
            at.insert(vname, vv.pos);
            s.values.push(Magnitude { name: vname.to_string(), volume: value(vname, vv)?, derived: None });
        }
    }
    if let Some(n) = get(body, "machine") {
        let machine = object(n, "machine")?;
        check_keys(machine, &["threads", "target", "memory_gb"], &[], "machine")?;
        if let Some(t) = get(machine, "threads") {
            let threads = uint(t, "machine.threads")?;
            if !(1..=MAX_THREADS).contains(&threads) {
                return err(t.pos, format!("machine.threads va de 1 a {MAX_THREADS}, no {threads}"));
            }
            s.threads = Some(threads as u32);
        }
        if let Some(t) = get(machine, "target") {
            let target = string(t, "machine.target")?;
            if !TARGETS.contains(&target) {
                return err(t.pos, format!("machine.target «{target}» no existe: usa {}", TARGETS.join(", ")));
            }
            s.target = Some(target.to_string());
        }
        if let Some(t) = get(machine, "memory_gb") {
            let ok = matches!(&t.value, Json::Num(x) if x.parse::<f64>().is_ok_and(|g| g.is_finite() && g > 0.0));
            if !ok {
                return err(t.pos, "machine.memory_gb debe ser un número mayor que 0");
            }
            let Json::Num(x) = &t.value else { unreachable!() };
            s.unused.push(format!("machine.memory_gb = {x}"));
        }
    }
    if let Some(n) = get(body, "cpu_profile") {
        let path = string(n, "cpu_profile")?;
        if path.is_empty() || path.chars().any(char::is_control)
            || std::path::Path::new(path).components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
            return err(n.pos, "cpu_profile requiere una ruta relativa dentro del directorio de configuración");
        }
        if s.target.as_deref().is_some_and(|t| t != "cpu") {
            return err(n.pos, "cpu_profile requiere machine.target cpu");
        }
        s.cpu_profile = Some(path.to_owned());
    }
    if let Some(n) = get(body, "strategies") {
        let Json::Arr(items) = &n.value else { return err(n.pos, "strategies debe ser una lista") };
        let mut shapes = HashSet::new();
        for item in items {
            let fields = object(item, "strategies")?;
            check_keys(fields, &["function", "cpu", "dim", "rows"], &[], "strategies")?;
            let field = |key| get(fields, key).ok_or_else(|| ConfigError {
                pos: Some(item.pos), message: format!("falta {key} en strategies"),
            });
            let name = string(field("function")?, "function")?;
            let Some(f) = module.find_function(name) else {
                return err(item.pos, format!("función desconocida en strategies: {name}"));
            };
            let strategy = match string(field("cpu")?, "cpu")? {
                "default" => CpuStrategy::Default,
                "serial" => CpuStrategy::Serial,
                "split" => CpuStrategy::Split,
                _ => return err(item.pos, "cpu debe ser default, serial o split"),
            };
            let size = |key| {
                let v = field(key)?;
                let n = uint(v, key)?;
                if n == 0 || n > u64::from(u32::MAX) {
                    return err(v.pos, format!("{key} debe ser un u32 positivo"));
                }
                Ok(n as u32)
            };
            let (dim, rows) = (size("dim")?, size("rows")?);
            if !shapes.insert((name, dim, rows)) || function_hints(module, f).iter().any(|h|
                matches!(h, Hint::Strategy { rule, .. } if rule.dim == dim && rule.rows == rows)) {
                return err(item.pos, format!("estrategia repetida para {name} {dim}x{rows}"));
            }
            s.strategies.push((name.to_owned(), CpuRule { strategy, dim, rows }));
        }
    }
    if let Some(g) = get(body, "goal") {
        let goal = string(g, "goal")?;
        if !["latency", "throughput"].contains(&goal) {
            return err(g.pos, format!("goal «{goal}» no existe: usa latency o throughput"));
        }
        s.unused.push(format!("goal = {goal}"));
    }
    // Magnitudes del código: las dadas y las derivadas, en el orden del código.
    for &c in code {
        let (volume, from) = if let Some(g) = s.values.iter().find(|g| g.name == c) {
            (g.volume, None)
        } else if derived.iter().any(|(d, ..)| *d == c) {
            let (_, text, ..) = derived.iter().find(|(d, ..)| *d == c).unwrap();
            (resolve(c, &s, derived, &mut Vec::new(), k.pos)?, Some(text.clone()))
        } else {
            continue;
        };
        for nv in named.iter().filter(|nv| nv.name == c) {
            if volume.lo < nv.volume.lo || volume.hi > nv.volume.hi {
                return err(
                    at.get(c).copied().unwrap_or(k.pos),
                    format!(
                        "en «{name}», {c} va de {} a {} y se sale de {}..{}, que declara el código en {} ({}): amplía uno de los dos rangos",
                        volume.lo, volume.hi, nv.volume.lo, nv.volume.hi, nv.function, nv.hint
                    ),
                );
            }
        }
        s.magnitudes.push(Magnitude { name: c.to_string(), volume, derived: from });
    }
    Ok(s)
}

/// Valor de una magnitud derivada en un escenario (también si deriva de otra).
fn resolve(
    name: &str,
    s: &Scenario,
    derived: &[(&str, String, MExpr, Pos)],
    stack: &mut Vec<String>,
    pos: Pos,
) -> Result<Volume, ConfigError> {
    if let Some(g) = s.values.iter().find(|g| g.name == name) {
        return Ok(g.volume);
    }
    let Some((_, _, e, epos)) = derived.iter().find(|(d, ..)| *d == name) else {
        let user = stack.last().map(String::as_str).unwrap_or("?");
        return err(pos, format!("el escenario «{}» no da valor a «{name}», que usa «{user}»", s.name));
    };
    if stack.iter().any(|x| x == name) {
        stack.push(name.to_string());
        return err(*epos, format!("las magnitudes derivadas forman un ciclo: {}", stack.join(" → ")));
    }
    stack.push(name.to_string());
    let v = e.eval(&mut |n| resolve(n, s, derived, stack, pos)).map_err(|e| match e {
        Eval::Config(c) => c,
        Eval::Overflow => ConfigError {
            pos: Some(pos),
            message: format!("en «{}», «{name}» se desborda (pasa de {})", s.name, u64::MAX),
        },
    })?;
    stack.pop();
    Ok(v)
}

fn value(name: &str, n: &Node) -> Result<Volume, ConfigError> {
    match &n.value {
        Json::Num(_) => {
            let v = uint(n, name)?;
            Ok(Volume { lo: v, hi: v, typical: Some(v) })
        }
        Json::Obj(members) => {
            check_keys(members, &["range", "typical"], &[], &format!("el valor de «{name}»"))?;
            let Some(r) = get(members, "range") else {
                return err(n.pos, format!("al valor de «{name}» le falta «range»: [mínimo, máximo]"));
            };
            let range = match &r.value {
                Json::Arr(items) if items.len() == 2 => {
                    (uint(&items[0], &format!("{name}.range"))?, uint(&items[1], &format!("{name}.range"))?)
                }
                _ => return err(r.pos, format!("{name}.range debe ser [mínimo, máximo]")),
            };
            if range.0 > range.1 {
                return err(r.pos, format!("rango vacío en «{name}»: {} > {}", range.0, range.1));
            }
            let typical = get(members, "typical").map(|t| uint(t, &format!("{name}.typical")).map(|v| (v, t.pos))).transpose()?;
            if let Some((t, tpos)) = typical
                && !(range.0..=range.1).contains(&t)
            {
                return err(tpos, format!("el típico de «{name}», {t}, cae fuera de {}..{}", range.0, range.1));
            }
            Ok(Volume { lo: range.0, hi: range.1, typical: typical.map(|(t, _)| t) })
        }
        other => err(
            n.pos,
            format!("«{name}» debe ser un entero o un objeto {{\"range\": [mín, máx], \"typical\": t}}, no {}", other.kind()),
        ),
    }
}

fn get<'a>(members: &'a [(Key, Node)], key: &str) -> Option<&'a Node> {
    members.iter().find(|(k, _)| k.name == key).map(|(_, v)| v)
}

fn object<'a>(n: &'a Node, what: &str) -> Result<&'a [(Key, Node)], ConfigError> {
    match &n.value {
        Json::Obj(m) => Ok(m),
        other => err(n.pos, format!("{what} debe ser un objeto, no {}", other.kind())),
    }
}

fn string<'a>(n: &'a Node, what: &str) -> Result<&'a str, ConfigError> {
    match &n.value {
        Json::Str(s) => Ok(s),
        other => err(n.pos, format!("{what} debe ser una cadena, no {}", other.kind())),
    }
}

fn uint(n: &Node, what: &str) -> Result<u64, ConfigError> {
    match &n.value {
        Json::Num(x) if x.chars().all(|c| c.is_ascii_digit()) => x
            .parse()
            .map_err(|_| ConfigError { pos: Some(n.pos), message: format!("{what} no cabe en 64 bits: {x}") }),
        Json::Num(x) => err(n.pos, format!("{what} debe ser un entero sin signo, sin decimales ni exponente: {x}")),
        other => err(n.pos, format!("{what} debe ser un entero sin signo, no {}", other.kind())),
    }
}

/// Toda clave debe ser conocida. `later` son claves del esquema que este compilador
/// todavía no admite, con el paso de PLAN.md que las trae.
fn check_keys(members: &[(Key, Node)], known: &[&str], later: &[(&str, u32)], what: &str) -> Result<(), ConfigError> {
    for (k, _) in members {
        if known.contains(&k.name.as_str()) {
            continue;
        }
        if let Some((_, step)) = later.iter().find(|(l, _)| *l == k.name) {
            return err(
                k.pos,
                format!(
                    "«{}» todavía no se admite: llega con el paso {step} de los escenarios (PLAN.md, «Escenarios de despliegue parametrizables»)",
                    k.name
                ),
            );
        }
        return err(
            k.pos,
            format!("clave desconocida «{}» en {what}: admite {}{}", k.name, known.join(", "), suggest(&k.name, known)),
        );
    }
    Ok(())
}

fn not_in_code(name: &str, code: &[&str]) -> String {
    if code.is_empty() {
        format!("«{name}» no es una magnitud del código: el programa no nombra ninguna (hint.volume(.., name = \"...\"))")
    } else {
        format!("«{name}» no es una magnitud del código, que nombra {}{}", code.join(", "), suggest(name, code))
    }
}

/// « ¿Quisiste decir «x»?» si algún nombre está a una o dos ediciones.
fn suggest(name: &str, known: &[&str]) -> String {
    known
        .iter()
        .map(|k| (edit_distance(name, k), *k))
        .filter(|(d, _)| *d <= 2)
        .min()
        .map(|(_, k)| format!(". ¿Quisiste decir «{k}»?"))
        .unwrap_or_default()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            cur.push((prev[j] + usize::from(ca != *cb)).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Expresión de una magnitud derivada: enteros, nombres, `+`, `*` y paréntesis. Con
/// solo sumas y productos de enteros sin signo el rango sale de los extremos.
#[derive(Debug, Clone, PartialEq, Eq)]
enum MExpr {
    Lit(u64),
    Name(String),
    Add(Box<MExpr>, Box<MExpr>),
    Mul(Box<MExpr>, Box<MExpr>),
}

enum Eval {
    Config(ConfigError),
    Overflow,
}

impl MExpr {
    /// Lee la expresión; el error lleva la columna (desde 0) dentro del texto.
    fn parse(text: &str) -> Result<Self, (usize, String)> {
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        let e = Self::sum(&chars, &mut i)?;
        skip(&chars, &mut i);
        if i < chars.len() {
            return Err((i, format!("sobra «{}»: solo se admiten nombres, enteros, +, * y paréntesis", chars[i])));
        }
        Ok(e)
    }

    fn sum(c: &[char], i: &mut usize) -> Result<Self, (usize, String)> {
        let mut e = Self::product(c, i)?;
        while peek(c, i) == Some('+') {
            *i += 1;
            e = Self::Add(Box::new(e), Box::new(Self::product(c, i)?));
        }
        Ok(e)
    }

    fn product(c: &[char], i: &mut usize) -> Result<Self, (usize, String)> {
        let mut e = Self::atom(c, i)?;
        while peek(c, i) == Some('*') {
            *i += 1;
            e = Self::Mul(Box::new(e), Box::new(Self::atom(c, i)?));
        }
        Ok(e)
    }

    fn atom(c: &[char], i: &mut usize) -> Result<Self, (usize, String)> {
        match peek(c, i) {
            Some('(') => {
                *i += 1;
                let e = Self::sum(c, i)?;
                if peek(c, i) != Some(')') {
                    return Err((*i, "falta «)»".into()));
                }
                *i += 1;
                Ok(e)
            }
            Some(d) if d.is_ascii_digit() => {
                let start = *i;
                while c.get(*i).is_some_and(char::is_ascii_digit) {
                    *i += 1;
                }
                let s: String = c[start..*i].iter().collect();
                s.parse().map(Self::Lit).map_err(|_| (start, format!("{s} no cabe en 64 bits")))
            }
            Some(a) if a.is_alphabetic() || a == '_' => {
                let start = *i;
                while c.get(*i).is_some_and(|x| x.is_alphanumeric() || *x == '_') {
                    *i += 1;
                }
                Ok(Self::Name(c[start..*i].iter().collect()))
            }
            Some(x) => Err((*i, format!("se esperaba un nombre, un entero o «(» y hay «{x}»"))),
            None => Err((*i, "la expresión acaba antes de tiempo".into())),
        }
    }

    fn names(&self, out: &mut Vec<String>) {
        match self {
            Self::Lit(_) => {}
            Self::Name(n) => {
                if !out.contains(n) {
                    out.push(n.clone());
                }
            }
            Self::Add(a, b) | Self::Mul(a, b) => {
                a.names(out);
                b.names(out);
            }
        }
    }

    fn eval(&self, env: &mut dyn FnMut(&str) -> Result<Volume, ConfigError>) -> Result<Volume, Eval> {
        let both = |a: Volume, b: Volume, op: fn(u64, u64) -> Option<u64>| -> Result<Volume, Eval> {
            Ok(Volume {
                lo: op(a.lo, b.lo).ok_or(Eval::Overflow)?,
                hi: op(a.hi, b.hi).ok_or(Eval::Overflow)?,
                typical: match (a.typical, b.typical) {
                    (Some(x), Some(y)) => Some(op(x, y).ok_or(Eval::Overflow)?),
                    _ => None,
                },
            })
        };
        match self {
            Self::Lit(n) => Ok(Volume { lo: *n, hi: *n, typical: Some(*n) }),
            Self::Name(n) => env(n).map_err(Eval::Config),
            Self::Add(a, b) => both(a.eval(env)?, b.eval(env)?, u64::checked_add),
            Self::Mul(a, b) => both(a.eval(env)?, b.eval(env)?, u64::checked_mul),
        }
    }
}

fn skip(c: &[char], i: &mut usize) {
    while c.get(*i).is_some_and(|x| x.is_whitespace()) {
        *i += 1;
    }
}

fn peek(c: &[char], i: &mut usize) -> Option<char> {
    skip(c, i);
    c.get(*i).copied()
}

// --- Lo que decide cada escenario -------------------------------------------------

/// Una decisión del compilador para una función en un escenario.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub function: String,
    /// Qué se decide («destino», «escritura de out»...).
    pub what: String,
    /// Lo decidido, corto: es lo que compara la tabla de diferencias.
    pub value: String,
    pub why: String,
}

/// Escritura no temporal de un bucle, tal como la emitió el backend CPU: la salida y
/// desde cuántos elementos usa almacenamientos no temporales.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonTemporal {
    pub out: String,
    /// `None` si el backend emite varios umbrales y no se sabe cuál es de `out`.
    pub min_elems: Option<u64>,
    /// La única versión que se emite porque la volumetría de la longitud de `out` cae
    /// entera a un lado del umbral: `Some(false)` solo la normal, `Some(true)` solo la
    /// no temporal. `None`: las dos, y se elige en cada llamada (docs/07 §5.38).
    pub only: Option<bool>,
}

/// Decisiones de un escenario, a partir del plan ya explicado
/// ([`ModulePlan::explain`]) del módulo con las pistas del escenario y de la escritura
/// no temporal que emitió el backend CPU para cada función.
pub fn decisions(m: &Module, plan: &ModulePlan, s: &Scenario, nt: &HashMap<String, Vec<NonTemporal>>) -> Vec<Decision> {
    let mut out = Vec::new();
    for (f, p) in m.functions.iter().zip(&plan.functions) {
        let mut add = |what: String, value: String, why: String| {
            out.push(Decision { function: f.name.clone(), what, value, why });
        };
        let (value, why) = destination(m, f, p, plan.options, s);
        add("destino".into(), value, why);
        if p.target != TargetDevice::Cpu {
            continue;
        }
        if let Some(ex) = &p.explain {
            for sv in &ex.size_versions {
                let value = sv.versions_text(ks_text);
                let why = match sv.volume {
                    Some(v) => format!(
                        "{} {}; con {} compensan las K de 1 a {}",
                        label(m, f, &sv.size),
                        range_words(v),
                        sv.acc,
                        sv.max_k
                    ),
                    None => format!("sin volumetría de {}: todas las K de 1 a {} con {}", label(m, f, &sv.size), sv.max_k, sv.acc),
                };
                add(format!("versiones por tamaño de {} (fold 0..{})", sv.out, sv.size), value, why);
            }
        }
        for w in nt.get(&f.name).into_iter().flatten() {
            let (value, why) = nontemporal(m, f, w);
            add(format!("escritura de {}", w.out), value, why);
        }
        if let Some(shapes) = ShapeVolumes::of(m, f) {
            let (value, why) = split(m, f, p, &shapes);
            add("reparto entre hilos".into(), value, why);
            if !shapes.is_empty() {
                let axis = |a: Option<&crate::AxisVolume>, what: &str| match a {
                    Some(a) => format!("{what} {}", volume_text(Volume { typical: None, ..a.volume })),
                    None => format!("cualquier {what}"),
                };
                add(
                    "formas que calibra tune-cpu".into(),
                    format!("{}, {}", axis(shapes.dim.as_ref(), "dim"), axis(shapes.rows.first(), "filas")),
                    "las de fuera de la volumetría no se calibran (`osirc tune-cpu`)".into(),
                );
            }
        }
    }
    out
}

fn destination(m: &Module, f: &FnDecl, p: &FunctionPlan, options: PlanOptions, s: &Scenario) -> (String, String) {
    let value = match p.target {
        TargetDevice::Gpu(b) => gpu_name(b).to_string(),
        _ if p.cpu_threads == 1 => "CPU, 1 hilo".into(),
        _ => format!("CPU, {} hilos", p.cpu_threads),
    };
    let mut why = vec![match &s.target {
        Some(t) => format!("machine.target = {t}"),
        None => "sin machine.target: cpu".to_string(),
    }];
    if let TargetDevice::Auto { gpu_min_elements, .. } = options.target {
        why.push(match auto_size_hint(m, f) {
            Some((h, hi)) => format!(
                "la primera pista de tamaño, {}, llega a {hi} {} {gpu_min_elements} elementos",
                printer::fmt_hint(h),
                if hi >= gpu_min_elements { "≥" } else { "<" }
            ),
            None => "sin pista de tamaño en el cuerpo de la función: CPU".into(),
        });
    }
    if p.target == TargetDevice::Cpu {
        why.push(match s.threads {
            Some(t) => format!("machine.threads = {t}"),
            None => "sin machine.threads: 1 hilo".into(),
        });
    }
    (value, why.join("; "))
}

/// Valor que nombra la longitud de `slice` en el cuerpo de la función, con su
/// volumetría: `%n = slice.len(s)` con `s` igual a `slice` o de la misma longitud por
/// una cláusula `where len(s) == len(slice)`.
pub fn length_volume(m: &Module, f: &FnDecl, slice: &str) -> Option<(String, Volume)> {
    let mut same: HashSet<&str> = HashSet::from([slice]);
    loop {
        let before = same.len();
        for w in &f.where_clauses {
            if let WhereClause::LenCmp { left, op: CmpOp::Eq, right: LenExpr::LenOf(r) } = w
                && (same.contains(left.as_str()) || same.contains(r.as_str()))
            {
                same.insert(left);
                same.insert(r);
            }
        }
        if same.len() == before {
            break;
        }
    }
    let volumes = crate::declared_volumes(m, f);
    m.region(f.body).nodes.iter().find_map(|&id| {
        let node = m.node(id);
        match &node.kind {
            NodeKind::SliceLen { slice: Expr::Var(x) } if same.contains(x.as_str()) => {
                let v = node.bindings.first()?;
                Some((v.clone(), *volumes.get(v)?))
            }
            _ => None,
        }
    })
}

/// Como [`length_volume`], pero solo con un rango declarado con `hint.volume` (lo que da
/// el `range` de un escenario), no con `hint.typical_range`: un tamaño fuera de un rango
/// típico es más lento, pero pasa. Es lo que poda la versión no temporal (docs/07 §5.38).
pub fn length_range(m: &Module, f: &FnDecl, slice: &str) -> Option<(String, Volume)> {
    let (v, vol) = length_volume(m, f, slice)?;
    let declared = size_hints(m, f)
        .into_iter()
        .any(|(h, x, _, use_)| x == v && use_ == VolumeUse::Taken && matches!(h, Hint::Volume { .. }));
    declared.then_some((v, vol))
}

/// Cómo se llama un valor para el autor: con el nombre de su magnitud si lo tiene.
fn label(m: &Module, f: &FnDecl, v: &str) -> String {
    let named = size_hints(m, f).into_iter().find_map(|(h, x, _, use_)| match h {
        Hint::Volume { name: Some(n), .. } if x == v && use_ == VolumeUse::Taken => Some(n.clone()),
        _ => None,
    });
    match named {
        Some(n) => format!("{n} (`{v}`)"),
        None => format!("`{v}`"),
    }
}

fn nontemporal(m: &Module, f: &FnDecl, w: &NonTemporal) -> (String, String) {
    let Some(c) = w.min_elems else {
        return (
            "según el tamaño".into(),
            format!("no temporal en las salidas grandes; el backend emite varios umbrales y no se sabe cuál es de {}", w.out),
        );
    };
    let Some((v, vol)) = length_volume(m, f, &w.out) else {
        return (
            "según el tamaño".into(),
            format!("no temporal desde {c} elementos; ninguna pista de tamaño da la longitud de {}", w.out),
        );
    };
    let who = label(m, f, &v);
    match w.only {
        Some(false) => {
            return ("normal".into(), format!("solo se emite la normal: no temporal desde {c} elementos y {who} llega a {}", vol.hi));
        }
        Some(true) => {
            return (
                "no temporal".into(),
                format!("solo se emite la no temporal: no temporal desde {c} elementos y {who} empieza en {}", vol.lo),
            );
        }
        None => {}
    }
    let rule = format!("se elige en cada llamada: no temporal desde {c} elementos");
    if vol.hi < c {
        ("normal".into(), format!("{rule} y {who} llega a {}", vol.hi))
    } else if vol.lo >= c {
        ("no temporal".into(), format!("{rule} y {who} empieza en {}", vol.lo))
    } else {
        let typical = vol.typical.map(|t| if t >= c { " (típico: no temporal)" } else { " (típico: normal)" });
        (format!("según el tamaño{}", typical.unwrap_or_default()), format!("{rule} y {who} {}", range_words(vol)))
    }
}

/// Si una función de filas reparte entre hilos: el runtime lo ejecuta en el hilo que
/// llama si el trabajo no da para dos particiones de [`PAR_MIN_PART_WORK`] iteraciones
/// ponderadas (docs/07 §5.12). Es la misma cuenta que usa `tune-cpu`
/// ([`CpuSchedule::fits_work`]) con dos particiones.
fn split(m: &Module, f: &FnDecl, p: &FunctionPlan, shapes: &ShapeVolumes) -> (String, String) {
    if p.cpu_threads <= 1 {
        return ("no reparte".into(), "1 hilo".into());
    }
    let (Some(dim), Some(rows)) = (shapes.dim.as_ref(), shapes.rows.first()) else {
        return ("según el tamaño".into(), "sin volumetría de dim y filas: lo decide el runtime con el tamaño real".into());
    };
    let two = CpuSchedule { affinity: Default::default(), threads: 2, parts_per_thread: 1, width: 0, interleave: 0 };
    let fits = |d: u64, r: u64| two.fits_work(d.min(u64::from(u32::MAX)) as u32, r.min(u64::from(u32::MAX)) as u32);
    let (d, r) = (dim.volume, rows.volume);
    let names = format!("dim = {}, filas = {}", label(m, f, &dim.value), label(m, f, &rows.value));
    let parts = format!("dos particiones de {PAR_MIN_PART_WORK} iteraciones");
    if !fits(d.hi, r.hi) {
        ("no reparte".into(), format!("{names}; ni con {} × {} llega el trabajo a {parts} (docs/07 §5.12)", d.hi, r.hi))
    } else if fits(d.lo, r.lo) {
        (
            "reparte".into(),
            format!("{names}; ya con {} × {} hay trabajo para {parts} (cuántas, lo decide el runtime)", d.lo, r.lo),
        )
    } else {
        let typical = match (d.typical, r.typical) {
            (Some(td), Some(tr)) => Some((td, tr, fits(td, tr))),
            _ => None,
        };
        let value = match typical {
            Some((.., true)) => "según el tamaño (típico: reparte)",
            Some((.., false)) => "según el tamaño (típico: no reparte)",
            None => "según el tamaño",
        };
        let mut why = format!(
            "{names}; reparte si el trabajo llega a {parts}: con {} × {} no llega y con {} × {}, sí",
            d.lo, r.lo, d.hi, r.hi
        );
        if let Some((td, tr, ok)) = typical {
            let _ = write!(why, "; con el típico, {td} × {tr}, {}", if ok { "sí" } else { "no" });
        }
        (value.into(), why)
    }
}

/// «vale 4» o «va de 8 a 32».
fn range_words(v: Volume) -> String {
    if v.lo == v.hi { format!("vale {}", v.lo) } else { format!("va de {} a {}", v.lo, v.hi) }
}

/// `1–7`, `2, 4` o `1–3, 6`.
fn ks_text(ks: &[u64]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < ks.len() {
        let mut j = i;
        while j + 1 < ks.len() && ks[j + 1] == ks[j] + 1 {
            j += 1;
        }
        parts.push(if j >= i + 2 { format!("{}–{}", ks[i], ks[j]) } else { ks[i..=j].iter().map(u64::to_string).collect::<Vec<_>>().join(", ") });
        i = j + 1;
    }
    parts.join(", ")
}

// --- Texto para `osirc plan --config` ---------------------------------------------

impl Config {
    /// Cabecera de `osirc plan --config`.
    pub fn header_text(&self, path: &str) -> String {
        let names: Vec<&str> = self.scenarios.iter().map(|s| s.name.as_str()).collect();
        format!(
            "# Escenarios de {path} (osir_config {CONFIG_VERSION}, huella {:016x}): {}\n",
            self.fingerprint,
            names.join(", ")
        )
    }
}

impl Scenario {
    /// Qué da el escenario y qué decide el compilador con ello, en comentarios YAML.
    pub fn explain_text(&self, m: &Module, decisions: &[Decision]) -> String {
        let named = named_volumes(m);
        let mut out = String::new();
        let desc = self.description.as_deref().map(|d| format!(": {d}")).unwrap_or_default();
        let _ = writeln!(out, "#\n# Escenario «{}»{desc}", self.name);
        let mut seen: Vec<&str> = Vec::new();
        let _ = writeln!(out, "#   magnitudes del código:");
        for nv in &named {
            if seen.contains(&nv.name.as_str()) {
                continue;
            }
            seen.push(&nv.name);
            let code: Vec<String> = {
                let mut v: Vec<String> = Vec::new();
                for x in named.iter().filter(|x| x.name == nv.name) {
                    let t = format!("{}..{}", x.volume.lo, x.volume.hi);
                    if !v.contains(&t) {
                        v.push(t);
                    }
                }
                v
            };
            match self.magnitudes.iter().find(|g| g.name == nv.name) {
                Some(g) => {
                    let from = g.derived.as_ref().map(|d| format!(" = {d}")).unwrap_or_default();
                    let _ = writeln!(
                        out,
                        "#     {}{from} → {} (el código declara {})",
                        g.name,
                        volume_text(g.volume),
                        code.join(" y ")
                    );
                }
                None => {
                    let _ = writeln!(out, "#     {} → sin valor en el escenario: la del código, {}", nv.name, code.join(" y "));
                }
            }
        }
        let inputs: Vec<String> = self
            .values
            .iter()
            .filter(|g| !seen.contains(&g.name.as_str()))
            .map(|g| format!("{} = {}", g.name, volume_text(g.volume)))
            .collect();
        if !inputs.is_empty() {
            let _ = writeln!(out, "#   valores de los que se derivan: {}", inputs.join("; "));
        }
        let threads = match self.threads {
            Some(1) => "1 hilo".to_string(),
            Some(t) => format!("{t} hilos"),
            None => "1 hilo (sin machine.threads)".to_string(),
        };
        let target = self.target.clone().unwrap_or_else(|| "cpu (sin machine.target)".into());
        let _ = writeln!(out, "#   máquina: {threads}, destino {target}");
        if !self.unused.is_empty() {
            let _ = writeln!(out, "#   no lo usa todavía ninguna decisión: {}", self.unused.join(", "));
        }
        let _ = writeln!(out, "#   decisiones:");
        let mut current = "";
        for d in decisions {
            if d.function != current {
                current = &d.function;
                let _ = writeln!(out, "#     {current}");
            }
            let _ = writeln!(out, "#       {}: {} — {}", d.what, d.value, d.why);
        }
        out
    }
}

/// Tabla de las decisiones que cambian entre escenarios.
pub fn diff_text(scenarios: &[(&Scenario, Vec<Decision>)]) -> String {
    let mut out = String::from("#\n# Diferencias entre escenarios\n");
    if scenarios.len() < 2 {
        out.push_str("#   un solo escenario: nada que comparar\n");
        return out;
    }
    // Filas: (función, decisión) en el orden en que aparecen.
    let mut rows: Vec<(String, String)> = Vec::new();
    for (_, ds) in scenarios {
        for d in ds {
            let key = (d.function.clone(), d.what.clone());
            if !rows.contains(&key) {
                rows.push(key);
            }
        }
    }
    let value = |ds: &[Decision], (f, w): &(String, String)| {
        ds.iter().find(|d| &d.function == f && &d.what == w).map_or("—".to_string(), |d| d.value.clone())
    };
    let mut table: Vec<Vec<String>> = Vec::new();
    for key in &rows {
        let values: Vec<String> = scenarios.iter().map(|(_, ds)| value(ds, key)).collect();
        if values.iter().any(|v| *v != values[0]) {
            let mut row = vec![format!("{}: {}", key.0, key.1)];
            row.extend(values);
            table.push(row);
        }
    }
    if table.is_empty() {
        out.push_str("#   ninguna: todos los escenarios deciden lo mismo\n");
        return out;
    }
    let mut header = vec!["decisión".to_string()];
    header.extend(scenarios.iter().map(|(s, _)| s.name.clone()));
    table.insert(0, header);
    let widths: Vec<usize> =
        (0..table[0].len()).map(|c| table.iter().map(|r| r[c].chars().count()).max().unwrap_or(0)).collect();
    for row in &table {
        let cells: Vec<String> =
            row.iter().zip(&widths).map(|(c, w)| format!("{c}{}", " ".repeat(w - c.chars().count()))).collect();
        let _ = writeln!(out, "#   {}", cells.join("  ").trim_end());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: &str = include_str!("../../../examples/escenarios/pedidos.osir");
    const CONFIG: &str = include_str!("../../../examples/escenarios/pedidos.json");

    fn module() -> Module {
        parse_module(SRC).unwrap()
    }

    fn error(text: &str) -> String {
        Config::parse(text, &module()).unwrap_err().to_string()
    }

    /// El ejemplo con `scenarios` sustituido por `s`.
    fn with(s: &str) -> String {
        format!("{{\"osir_config\": 1, \"magnitudes\": {{\"pedidos\": \"clientes * pedidos_por_cliente\"}}, \"scenarios\": {s}}}")
    }

    #[test]
    fn example_resolves_derived_magnitudes() {
        let c = Config::parse(CONFIG, &module()).unwrap();
        assert_eq!(c.module.as_deref(), Some("billing.orders"));
        let pyme = c.scenario("pyme").unwrap();
        let get = |s: &Scenario, n: &str| s.magnitudes.iter().find(|g| g.name == n).unwrap().clone();
        let p = get(pyme, "pedidos");
        assert_eq!(p.volume, Volume { lo: 25, hi: 12500, typical: Some(2000) });
        assert_eq!(p.derived.as_deref(), Some("clientes * pedidos_por_cliente"));
        assert_eq!(get(pyme, "caracteristicas").volume, Volume { lo: 4, hi: 4, typical: Some(4) });
        assert_eq!(pyme.threads, Some(4));
        assert_eq!(pyme.unused, ["machine.memory_gb = 8", "goal = latency"]);
        let corp = c.scenario("corporativo").unwrap();
        assert_eq!(get(corp, "pedidos").volume, Volume { lo: 25000, hi: 5000000, typical: Some(250000) });
        // `apply` cambia las pistas con nombre y nada más.
        let m = pyme.apply(&module());
        let hints: Vec<String> = named_volumes(&m).iter().map(|n| n.hint.clone()).collect();
        assert_eq!(
            hints,
            [
                "hint.volume(%n, 25..12500, typical = 2000, name = \"pedidos\")",
                "hint.volume(%d, 4..4, typical = 4, name = \"caracteristicas\")",
                "hint.volume(%n, 25..12500, typical = 2000, name = \"pedidos\")",
            ]
        );
        let opts = pyme.options(PlanOptions::default());
        assert_eq!((opts.target, opts.cpu_threads), (TargetDevice::Cpu, 4));
        assert!(matches!(c.scenario("nube").unwrap().options(PlanOptions::default()).target, TargetDevice::Auto { .. }));
    }

    #[test]
    fn validation_errors_say_where_and_why() {
        assert_eq!(error("[]"), "1:1: el fichero debe ser un objeto JSON y es una lista");
        assert_eq!(error("{\"scenarios\": {}}"), "1:1: falta «osir_config», la versión del esquema (hoy, 1)");
        assert_eq!(error("{\"osir_config\": 2}"), "1:17: este osirc solo entiende osir_config 1, no 2");
        assert_eq!(error("{\"osir_config\": 1.0}"), "1:17: osir_config debe ser un entero sin signo, sin decimales ni exponente: 1.0");
        assert_eq!(
            error("{\"osir_config\": 1, \"scenario\": {}}"),
            "1:20: clave desconocida «scenario» en el fichero: admite osir_config, module, magnitudes, scenarios. ¿Quisiste decir «scenarios»?"
        );
        assert_eq!(
            error("{\"osir_config\": 1, \"module\": \"otro\", \"scenarios\": {}}"),
            "1:30: el fichero es para el módulo «otro» y el programa es «billing.orders»"
        );
        assert_eq!(error("{\"osir_config\": 1}"), "1:1: falta «scenarios», con al menos un escenario");
        assert_eq!(error("{\"osir_config\": 1, \"scenarios\": {}}"), "1:33: «scenarios» no tiene ningún escenario");
        assert_eq!(
            error("{\"osir_config\": 1, \"magnitudes\": {\"pedido\": \"a\"}, \"scenarios\": {}}"),
            "1:35: «pedido» no es una magnitud del código, que nombra pedidos, caracteristicas. ¿Quisiste decir «pedidos»?"
        );
        assert_eq!(
            error("{\"osir_config\": 1, \"magnitudes\": {\"pedidos\": \"a * / b\"}, \"scenarios\": {}}"),
            "1:51: en la expresión de «pedidos»: se esperaba un nombre, un entero o «(» y hay «/»"
        );
        assert_eq!(error(&with("{\"a b\": {}}")), "1:95: nombre de escenario «a b» no válido: usa letras, cifras, «_» o «-»");
        assert!(error(&with(r#"{"s": {"cpu_profile": "../x"}}"#)).contains("ruta relativa"));
        assert_eq!(
            error(&with("{\"s\": {\"values\": {\"pedidos\": 3}}}")),
            "1:112: «pedidos» se deriva en «magnitudes» (clientes * pedidos_por_cliente): no se le da valor"
        );
        assert_eq!(
            error(&with("{\"s\": {\"values\": {\"cliente\": 3}}}")),
            "1:112: «cliente» no es una magnitud del código ni la usa ninguna de «magnitudes». ¿Quisiste decir «clientes»?"
        );
        assert_eq!(
            error(&with("{\"s\": {\"values\": {\"clientes\": {\"range\": [5, 1]}}}}")),
            "1:134: rango vacío en «clientes»: 5 > 1"
        );
        assert_eq!(
            error(&with("{\"s\": {\"values\": {\"clientes\": {\"range\": [1, 5], \"typical\": 9}}}}")),
            "1:153: el típico de «clientes», 9, cae fuera de 1..5"
        );
        assert_eq!(
            error(&with("{\"s\": {\"values\": {\"clientes\": {\"rango\": [1, 5]}}}}")),
            "1:125: clave desconocida «rango» en el valor de «clientes»: admite range, typical. ¿Quisiste decir «range»?"
        );
        assert_eq!(
            error(&with("{\"s\": {\"values\": {\"clientes\": 3}}}")),
            "1:95: el escenario «s» no da valor a «pedidos_por_cliente», que usa «pedidos»"
        );
        assert_eq!(
            error(&with("{\"s\": {\"values\": {\"clientes\": 500000, \"pedidos_por_cliente\": 25}}}")),
            "1:95: en «s», pedidos va de 12500000 a 12500000 y se sale de 1..10000000, que declara el código en score_orders (hint.volume(%n, 1..10000000, name = \"pedidos\")): amplía uno de los dos rangos"
        );
        assert_eq!(
            error(&with("{\"s\": {\"machine\": {\"threads\": 0}}}")),
            "1:124: machine.threads va de 1 a 64, no 0"
        );
        assert_eq!(
            error(&with("{\"s\": {\"machine\": {\"target\": \"gpu\"}}}")),
            "1:123: machine.target «gpu» no existe: usa cpu, wasm32, metal, ptx, wgsl, spirv, hip, auto"
        );
    }

    #[test]
    fn derived_magnitudes_can_chain_but_not_loop() {
        let m = parse_module(&SRC.replace("name = \"caracteristicas\"", "name = \"lineas\"")).unwrap();
        let chain = "{\"osir_config\": 1, \"magnitudes\": {\"pedidos\": \"clientes * 2\", \"lineas\": \"(pedidos + 1) * 2\"},
            \"scenarios\": {\"s\": {\"values\": {\"clientes\": {\"range\": [1, 4], \"typical\": 2}}}}}";
        let c = Config::parse(chain, &m).unwrap();
        let s = c.scenario("s").unwrap();
        assert_eq!(s.magnitudes[1].volume, Volume { lo: 6, hi: 18, typical: Some(10) });
        let cycle = "{\"osir_config\": 1, \"magnitudes\": {\"pedidos\": \"lineas\", \"lineas\": \"pedidos\"},
            \"scenarios\": {\"s\": {}}}";
        assert_eq!(
            Config::parse(cycle, &m).unwrap_err().to_string(),
            "1:46: las magnitudes derivadas forman un ciclo: pedidos → lineas → pedidos"
        );
        let big = "{\"osir_config\": 1, \"magnitudes\": {\"pedidos\": \"clientes * 99999999999\"},
            \"scenarios\": {\"s\": {\"values\": {\"clientes\": 999999999999}}}}";
        assert_eq!(
            Config::parse(big, &m).unwrap_err().to_string(),
            "2:27: en «s», «pedidos» se desborda (pasa de 18446744073709551615)"
        );
    }

    #[test]
    fn ks_and_volumes_read_like_the_plan() {
        assert_eq!(ks_text(&[1, 2, 3, 4, 5, 6, 7]), "1–7");
        assert_eq!(ks_text(&[2, 4]), "2, 4");
        assert_eq!(ks_text(&[1, 2, 3, 6, 7]), "1–3, 6, 7");
        assert_eq!(volume_text(Volume { lo: 25, hi: 25, typical: Some(25) }), "25");
        assert_eq!(volume_text(Volume { lo: 1, hi: 500, typical: Some(80) }), "1..500, típico 80");
        assert_eq!(volume_text(Volume { lo: 1, hi: 500, typical: None }), "1..500");
    }
}
