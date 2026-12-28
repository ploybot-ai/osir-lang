//! Cuentas `f32` que no pueden dar un subnormal, y que por eso no hace falta comprobar.
//!
//! La GPU de Apple trata los subnormales como cero, y cada operación comprueba si eso pudo
//! cambiar su resultado ([`super::f32_prelude`]). En un producto de matrices esas comprobaciones
//! cuestan más que las cuentas. Casi todas sobran:
//!
//! - Un `f32` que vale 0 o al menos 2^m es múltiplo de 2^(m−23): su **grano**. Un entero pasado a
//!   `f32` es múltiplo de 1, y un `f16`, de 2^-24.
//! - Una suma es múltiplo del menor de los dos granos, y un producto, del producto de los dos.
//!   Redondear a 24 bits no cambia eso: o es exacto o deja un múltiplo de una potencia mayor.
//! - Si el grano del resultado exacto es 2^-126 o más, ese resultado es 0 de verdad o es normal.
//!   La GPU da entonces lo mismo que IEEE, y no hay nada que comprobar.
//!
//! Basta con mirar los `f32` que se leen: que sean 0 o al menos 2^-40, que da un grano de 2^-63 y
//! deja multiplicar dos. Si el otro factor es un `f16` basta con 2^-79, y si es un entero, con
//! 2^-103: cada cuerpo lleva el límite más bajo que le vale ([`MENORES`]). Se apunta el menor de los
//! leídos y se mira una vez, al acabar la fila. Si no llega, la fila se repite con la comprobación de
//! cada operación ([`super::KernelBuilder::dos_vueltas`]), así que el resultado no cambia nunca.
//!
//! Trabaja sobre el texto ya escrito, que es una lista de temporales `tN`. Lo que no reconoce no
//! tiene grano conocido, y sus operaciones se quedan como estaban.

use super::is_ident;
use std::collections::{HashMap, HashSet};

/// Lo que tiene que valer como poco un `f32` leído que no sea 0, en potencias de 2, para multiplicarlo
/// por otro, por un `f16` y por un entero. Su grano es 23 menos.
const MENORES: [i32; 3] = [-40, -79, -103];
/// El de un 0: cualquiera.
const CERO: i32 = 1 << 20;
/// El menor que puede tener un resultado para no ser nunca subnormal.
const NORMAL: i32 = -126;

/// Lo que se sabe de un valor. `None`: nada.
type Grano = Option<i32>;

/// `f(a, b, …)` → `f` y sus argumentos, si `e` es solo una llamada.
fn llamada(e: &str) -> Option<(&str, Vec<&str>)> {
    let abre = e.find('(')?;
    let (f, resto) = (&e[..abre], &e[abre..]);
    if f.is_empty() || cierre(resto)? != resto.len() - 1 {
        return None;
    }
    Some((f, partes(&resto[1..resto.len() - 1], ',')))
}

/// Dónde se cierra el paréntesis con el que empieza `e`.
fn cierre(e: &str) -> Option<usize> {
    let mut hondo = 0;
    for (i, c) in e.char_indices() {
        match c {
            '(' | '[' => hondo += 1,
            ')' | ']' => {
                hondo -= 1;
                if hondo == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// `e` cortado por los `sep` que no están entre paréntesis.
fn partes(e: &str, sep: char) -> Vec<&str> {
    let (mut hondo, mut desde, mut v) = (0, 0, Vec::new());
    for (i, c) in e.char_indices() {
        match c {
            '(' | '[' => hondo += 1,
            ')' | ']' => hondo -= 1,
            c if c == sep && hondo == 0 => {
                v.push(e[desde..i].trim());
                desde = i + c.len_utf8();
            }
            _ => {}
        }
    }
    v.push(e[desde..].trim());
    v
}

/// `e` sin los paréntesis que lo envuelven entero.
fn pelado(mut e: &str) -> &str {
    e = e.trim();
    while e.starts_with('(') && cierre(e) == Some(e.len() - 1) {
        e = e[1..e.len() - 1].trim();
    }
    e
}

/// Las dos ramas de `c ? a : b`.
fn ramas(e: &str) -> Option<(&str, &str)> {
    let [_, resto] = partes(e, '?')[..] else { return None };
    let [a, b] = partes(resto, ':')[..] else { return None };
    Some((a, b))
}

/// El grano de una constante: su último bit.
fn de_constante(v: f32) -> Grano {
    if v == 0.0 {
        return Some(CERO);
    }
    let exp = ((v.to_bits() >> 23) & 0xff) as i32;
    let mantisa = (v.to_bits() & 0x7f_ffff) | 0x80_0000;
    (1..255).contains(&exp).then(|| exp - 127 - 23 + mantisa.trailing_zeros() as i32)
}

/// Si `e` es un carril de una lectura vectorizada `osir_lN.{x,y,z,w}`, devuelve `(osir_lN, carril)`.
fn lectura_vec4_carril(e: &str) -> Option<(&str, &str)> {
    let e = pelado(e);
    let r = e.strip_prefix("osir_l")?;
    let n = r.len() - r.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if n == 0 {
        return None;
    }
    let carril = &r[n..];
    matches!(carril, ".x" | ".y" | ".z" | ".w").then_some((&e[..6 + n], carril))
}

/// Reconoce `const auto osir_lN = osir_lee4(...);` y devuelve `osir_lN`.
fn decl_lee4(l: &str) -> Option<&str> {
    let rest = l.strip_prefix("const auto ")?.strip_suffix(';')?;
    let (nombre, rhs) = rest.split_once('=')?;
    let nombre = nombre.trim();
    let r = nombre.strip_prefix("osir_l")?;
    if r.is_empty() || !r.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (f, _) = llamada(rhs.trim())?;
    (f == "osir_lee4").then_some(nombre)
}

/// Una lectura de un slice de `float`, comprobada o no, o un carril de `osir_lee4`.
fn lectura(e: &str) -> bool {
    let e = pelado(e);
    let lee = |e: &str| {
        let Some(r) = e.strip_prefix("sl") else { return false };
        let n = r.len() - r.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        n > 0 && r[n..].starts_with('[') && cierre(&r[n..]) == Some(r.len() - n - 1)
    };
    lee(e) || lectura_vec4_carril(e).is_some() || ramas(e).is_some_and(|(a, b)| lee(pelado(a)) && pelado(b) == "float()")
}

/// Un temporal: su tipo y las líneas que le dan valor.
#[derive(Default)]
struct Temporal {
    ty: String,
    /// `(línea, expresión)`.
    valores: Vec<(usize, String)>,
}

struct Granos<'a> {
    temporales: HashMap<String, Temporal>,
    /// Los `f32` de fuera del kernel que recibe como argumento.
    capturas: &'a HashSet<String>,
    /// El grano de lo que se lee.
    leido: i32,
    grano: HashMap<String, Grano>,
}

/// El nombre de un temporal `tN` al principio de `e`.
fn temporal(e: &str) -> Option<&str> {
    let fin = e.find(|c: char| !is_ident(c)).unwrap_or(e.len());
    let n = &e[..fin];
    n.strip_prefix('t').is_some_and(|k| !k.is_empty() && k.bytes().all(|c| c.is_ascii_digit())).then_some(n)
}

impl<'a> Granos<'a> {
    /// `None` si a algún `f32` se le da valor de una forma que no se reconoce.
    fn lee(lineas: &[&str], capturas: &'a HashSet<String>, leido: i32) -> Option<Self> {
        let mut temporales: HashMap<String, Temporal> = HashMap::new();
        let mut escritos: HashMap<String, usize> = HashMap::new();
        for (i, l) in lineas.iter().enumerate() {
            let l = l.trim();
            // Cada sitio donde se da valor a un temporal, para saber si se han visto todos.
            let mut desde = 0;
            for w in l.split(|c: char| !is_ident(c)) {
                let fin = desde + w.len();
                if temporal(w).is_some_and(|n| n == w) {
                    let r = l[fin..].trim_start();
                    let asigna = r.starts_with('=') && !r.starts_with("==")
                        || (r.len() > 1 && r.as_bytes()[1] == b'=' && "+-*/|&^%".contains(&r[..1]))
                        || r.starts_with("<<=")
                        || r.starts_with(">>=")
                        || r.starts_with('[');
                    if asigna {
                        *escritos.entry(w.to_string()).or_default() += 1;
                    }
                }
                desde = fin + l[fin..].chars().next().map_or(0, char::len_utf8);
            }
            let Some(s) = l.strip_suffix(';') else { continue };
            let s = s.strip_prefix("const ").unwrap_or(s);
            let (ty, s) = match s.split_once(' ') {
                Some((t, r)) if temporal(r).is_some() && temporal(t).is_none() => (Some(t), r),
                _ => (None, s),
            };
            let Some(n) = temporal(s) else { continue };
            let resto = s[n.len()..].trim_start();
            let t = temporales.entry(n.to_string()).or_default();
            if let Some(ty) = ty {
                if !t.ty.is_empty() && t.ty != ty {
                    return None;
                }
                t.ty = ty.to_string();
            }
            if let Some(e) = resto.strip_prefix('=').filter(|e| !e.starts_with('=')) {
                t.valores.push((i, e.trim().to_string()));
            }
        }
        let vistos = temporales.iter().all(|(n, t)| t.ty != "float" || t.valores.len() == escritos.get(n).copied().unwrap_or(0));
        vistos.then_some(Granos { temporales, capturas, leido, grano: HashMap::new() })
    }

    fn es_float(&self, n: &str) -> bool {
        self.temporales.get(n).is_some_and(|t| t.ty == "float")
    }

    /// Un temporal que solo guarda lecturas (una por rama si hay versión vectorizada) o reinterpretaciones `as_type<float>`.
    fn es_lectura(&self, n: &str) -> bool {
        self.temporales
            .get(n)
            .is_some_and(|t| t.ty == "float" && !t.valores.is_empty() && t.valores.iter().all(|(_, e)| lectura(e) || self.lectura_bits(e)))
    }

    /// Reinterpretación `as_type<float>(t)` sobre un temporal `uint` (p. ej., `bf16` desplazado a `f32`).
    /// Excluye `... | osir_z` para no interferir con los valores opacos de `de`.
    fn lectura_bits(&self, e: &str) -> bool {
        let Some(("as_type<float>", args)) = llamada(pelado(e)) else { return false };
        let [x] = args.as_slice() else { return false };
        let x = pelado(x);
        temporal(x).filter(|n| n.len() == x.len()).is_some_and(|n| self.temporales.get(n).is_some_and(|t| t.ty == "uint"))
    }

    /// Grano del resultado de la operación `f` del preludio y si no hace falta comprobarla.
    fn operacion(&self, f: &str, args: &[&str]) -> Grano {
        let g = |i: usize| self.de(args.get(i)?).filter(|g| *g >= NORMAL);
        let r = match f {
            "osir_fma" | "osir_fma_e" => (g(0)? + g(1)?).min(g(2)?),
            "osir_add" | "osir_sub" | "osir_min" | "osir_max" => g(0)?.min(g(1)?),
            "osir_mul" => g(0)? + g(1)?,
            "osir_eq" | "osir_ne" | "osir_lt" | "osir_le" | "osir_gt" | "osir_ge" => {
                g(0)?;
                g(1)?;
                0
            }
            "osir_floor" | "osir_ceil" => {
                g(0)?;
                0
            }
            _ => return None,
        };
        (r >= NORMAL).then_some(r.min(CERO))
    }

    /// El grano de una expresión `f32`.
    fn de(&self, e: &str) -> Grano {
        let e = pelado(e);
        if let Some(n) = temporal(e).filter(|n| n.len() == e.len()) {
            return if self.es_float(n) { self.grano.get(n).copied().flatten() } else { None };
        }
        if self.capturas.contains(e) {
            return Some(self.leido);
        }
        if let Some((a, b)) = ramas(e) {
            return Some(self.de(a)?.min(self.de(b)?));
        }
        if let Some(v) = e.strip_suffix('f').and_then(|v| v.parse::<f32>().ok()) {
            return de_constante(v);
        }
        if let Some(r) = e.strip_prefix('-') {
            return self.de(r);
        }
        let (f, args) = llamada(e)?;
        match (f, args.as_slice()) {
            ("float", [""] | ["0"]) => Some(CERO),
            ("static_cast<float>" | "float", [x]) => {
                let x = pelado(x);
                match self.temporales.get(x).map(|t| t.ty.as_str()) {
                    Some("half") => Some(-24),
                    Some("int" | "uint" | "short" | "ushort" | "char" | "uchar" | "long" | "ulong") => Some(0),
                    Some("float") => self.de(x),
                    _ => None,
                }
            }
            // Un valor opaco ([`super::KernelBuilder::opaque`]).
            ("as_type<float>", [x]) => {
                let x = pelado(x).strip_suffix("| osir_z")?;
                match llamada(x.trim())? {
                    ("as_type<uint>", a) if a.len() == 1 => self.de(a[0]),
                    _ => None,
                }
            }
            ("osir_shfl_xor", [x, _]) | ("fabs", [x]) => self.de(x),
            _ => self.operacion(f, &args),
        }
    }

    /// Los granos de todos los temporales: se parte del mayor y se baja hasta que no cambia
    /// ninguno. El que no para de bajar, como el acumulador de un producto, se queda sin él.
    fn calcula(&mut self) {
        let nombres: Vec<String> = self.temporales.iter().filter(|(_, t)| t.ty == "float").map(|(n, _)| n.clone()).collect();
        for n in &nombres {
            let g = if self.es_lectura(n) { self.leido } else { CERO };
            self.grano.insert(n.clone(), Some(g));
        }
        for vuelta in 0.. {
            let mut cambia = false;
            for n in &nombres {
                let antes = self.grano[n];
                if antes.is_none() || self.es_lectura(n) {
                    continue;
                }
                let valores = &self.temporales[n].valores;
                let g = valores.iter().try_fold(CERO, |g, (_, e)| Some(g.min(self.de(e)?)));
                if g != antes {
                    cambia = true;
                    self.grano.insert(n.clone(), if vuelta < 64 { g } else { None });
                }
            }
            if !cambia {
                return;
            }
        }
    }
}

/// Lo que cuesta comprobar cada operación, en comparaciones, y cómo se escribe sin comprobarla.
fn sin_comprobar(f: &str, a: &[&str]) -> Option<(u32, String)> {
    let dos = |s: &str| format!("({} {s} {})", a[0], a[1]);
    Some(match f {
        "osir_fma" => (3, format!("fma({}, {}, {})", a[0], a[1], a[2])),
        "osir_fma_e" => (1, format!("fma({}, {}, {})", a[0], a[1], a[2])),
        "osir_add" => (3, dos("+")),
        "osir_sub" => (3, dos("-")),
        "osir_mul" => (5, dos("*")),
        "osir_eq" => (2, dos("==")),
        "osir_ne" => (2, dos("!=")),
        "osir_lt" => (2, dos("<")),
        "osir_le" => (2, dos("<=")),
        "osir_gt" => (2, dos(">")),
        "osir_ge" => (2, dos(">=")),
        _ => return None,
    })
}

/// El cuerpo sin las comprobaciones que sobran, apuntando en `osir_leido` el menor de los `f32`
/// de los que depende, y cuándo hay duda: si alguno no llega a lo que le hace falta. `None` si no
/// quita más de lo que pone. `capturas` son los argumentos `f32`.
pub(super) fn sin_sobras(cuerpo: &str, capturas: &HashSet<String>) -> Option<(String, String)> {
    let [mas, menos @ ..] = MENORES;
    let sale = quita(cuerpo, capturas, mas)?;
    let menor = menos.into_iter().rev().find(|&m| quita(cuerpo, capturas, m).as_ref() == Some(&sale)).unwrap_or(mas);
    // `osir_leido` lleva los bits menos uno, para que un 0 dé la vuelta y sea el mayor.
    let duda = format!("sub != 0u || osir_leido < {}u", (((127 + menor) as u32) << 23) - 1);
    Some((sale, duda))
}

/// [`sin_sobras`] si lo que se lee es 0 o al menos 2^`menor`.
fn quita(cuerpo: &str, capturas: &HashSet<String>, menor: i32) -> Option<String> {
    let lineas: Vec<&str> = cuerpo.lines().collect();
    let mut g = Granos::lee(&lineas, capturas, menor - 23)?;
    g.calcula();
    let mut salen: Vec<String> = Vec::with_capacity(lineas.len());
    // De qué temporales y capturas dependen las operaciones que se dejan de comprobar.
    let mut hacen_falta: Vec<String> = Vec::new();
    // Bucles abiertos: la profundidad de llaves en la que empezó cada uno.
    let (mut hondo, mut bucles) = (0usize, Vec::new());
    let (mut quita, mut pone) = (0, 0);
    let mut en_bucle = vec![false; lineas.len()];
    for (i, l) in lineas.iter().enumerate() {
        en_bucle[i] = !bucles.is_empty();
        let mut s = String::new();
        let mut resto = *l;
        while let Some(p) = resto.find("osir_") {
            let e = &resto[p..];
            let abre = e.find(|c: char| !is_ident(c)).unwrap_or(e.len());
            let hecha = e[abre..].starts_with('(').then(|| cierre(&e[abre..])).flatten().and_then(|c| {
                let toda = &e[..=abre + c];
                let (f, args) = llamada(toda)?;
                g.operacion(f, &args)?;
                let (coste, texto) = sin_comprobar(f, &args)?;
                hacen_falta.extend(args.iter().map(|a| a.to_string()));
                quita += if bucles.is_empty() { 0 } else { coste };
                Some((texto, toda.len()))
            });
            let (texto, largo) = hecha.unwrap_or_else(|| (e[..abre].to_string(), abre));
            s.push_str(&resto[..p]);
            s.push_str(&texto);
            resto = &e[largo..];
        }
        s.push_str(resto);
        salen.push(s);
        for c in l.chars() {
            match c {
                '{' => {
                    if l.trim_start().starts_with("for (") {
                        bucles.push(hondo);
                    }
                    hondo += 1;
                }
                '}' => {
                    hondo = hondo.checked_sub(1)?;
                    if bucles.last() == Some(&hondo) {
                        bucles.pop();
                    }
                }
                _ => {}
            }
        }
    }
    let mut vistos: HashSet<String> = HashSet::new();
    while let Some(e) = hacen_falta.pop() {
        for w in e.split(|c: char| !is_ident(c)).filter(|w| g.es_float(w) || capturas.contains(*w)) {
            if vistos.insert(w.to_string()) && !g.es_lectura(w) {
                hacen_falta.extend(g.temporales.get(w).into_iter().flat_map(|t| t.valores.iter().map(|(_, e)| e.clone())));
            }
        }
    }
    let mira = |n: &str| format!("osir_leido = min(osir_leido, osir_mag({n}) - 1u);");
    let mut leidas: Vec<(usize, &String)> = vistos
        .iter()
        .filter(|n| g.es_lectura(n))
        .flat_map(|n| g.temporales[n].valores.iter().map(move |(i, _)| (*i, n)))
        .collect();
    leidas.sort_unstable();
    // Si los 4 carriles `float` de un `const auto osir_lN = osir_lee4(...);` se usan en el mismo
    // bloque, se sustituyen las 4 llamadas escalares a `osir_mag` por una sola `osir_leido4`.
    let es_leida: HashMap<usize, &String> = leidas.iter().copied().collect();
    let mut ambito: Vec<HashMap<String, usize>> = vec![HashMap::new()];
    let mut lee4_de: HashMap<usize, (usize, String, u8)> = HashMap::new();
    let mut asign_a_decl: HashMap<usize, usize> = HashMap::new();
    for (i, l) in lineas.iter().enumerate() {
        let lt = l.trim();
        if let Some(vec_name) = decl_lee4(lt) {
            let depth = ambito.len();
            if let Some(top) = ambito.last_mut() {
                top.insert(vec_name.to_string(), i);
            }
            lee4_de.insert(i, (depth, vec_name.to_string(), 0));
        } else if let Some(n) = es_leida.get(&i) {
            if let Some((_, expr)) = g.temporales[n.as_str()].valores.iter().find(|(li, _)| *li == i) {
                if let Some((vec_name, carril)) = lectura_vec4_carril(expr) {
                    let bit = match carril {
                        ".x" => 1u8,
                        ".y" => 2u8,
                        ".z" => 4u8,
                        ".w" => 8u8,
                        _ => 0u8,
                    };
                    if let Some(&decl_idx) = ambito.last().and_then(|m| m.get(vec_name)) {
                        if let Some((depth, _, mask)) = lee4_de.get_mut(&decl_idx) {
                            if *depth == ambito.len() {
                                *mask |= bit;
                                asign_a_decl.insert(i, decl_idx);
                            }
                        }
                    }
                }
            }
        }
        for c in l.chars() {
            match c {
                '{' => ambito.push(HashMap::new()),
                '}' => {
                    if ambito.len() > 1 {
                        ambito.pop();
                    }
                }
                _ => {}
            }
        }
    }
    let mut inserciones: Vec<(usize, String)> = Vec::new();
    for (&decl_idx, &(_, ref vec_name, mask)) in &lee4_de {
        if mask == 0b1111 {
            pone += u32::from(en_bucle[decl_idx]);
            let ind: String = lineas[decl_idx].chars().take_while(|c| *c == '\t').collect();
            inserciones.push((decl_idx, format!("{ind}osir_leido = min(osir_leido, osir_leido4({vec_name}));")));
        }
    }
    for (i, n) in leidas {
        if asign_a_decl.get(&i).and_then(|d| lee4_de.get(d)).is_some_and(|(_, _, mask)| *mask == 0b1111) {
            continue;
        }
        pone += u32::from(en_bucle[i]);
        let ind: String = lineas[i].chars().take_while(|c| *c == '\t').collect();
        inserciones.push((i, format!("{ind}{}", mira(n))));
    }
    inserciones.sort_unstable_by_key(|(i, _)| std::cmp::Reverse(*i));
    for (i, linea) in inserciones {
        salen.insert(i + 1, linea);
    }
    let mut fuera: Vec<&String> = vistos.iter().filter(|n| capturas.contains(*n)).collect();
    fuera.sort_unstable();
    for n in fuera {
        salen.insert(0, format!("\t\t{}", mira(n)));
    }
    if quita <= pone {
        return None;
    }
    pliega_simd_sum(&mut salen);
    Some(salen.join("\n"))
}

/// Reconoce `for (uint o = 16u; o > 0u; o >>= 1u) {` y devuelve `o`.
fn cabecera_mariposa(l: &str) -> Option<&str> {
    let r = l.strip_prefix("for (uint ")?.strip_suffix(" >>= 1u) {")?;
    let (o, r) = r.split_once(" = 16u; ")?;
    let (o2, o3) = r.split_once(" > 0u; ")?;
    (!o.is_empty() && o == o2 && o == o3 && o.chars().all(is_ident)).then_some(o)
}

/// Reconoce el par `const float tmp = osir_shfl_xor(acc, o);` seguido de `acc = (acc + tmp);`.
fn par_suma_shfl(l1: &str, l2: Option<&str>, o: &str) -> Option<String> {
    let l2 = l2?;
    let (tmp, rhs) = l1.strip_prefix("const float ")?.strip_suffix(';')?.split_once('=')?;
    let tmp = tmp.trim();
    if tmp.is_empty() || !tmp.chars().all(is_ident) {
        return None;
    }
    let (f, args) = llamada(rhs.trim())?;
    let [acc, paso] = args.as_slice() else { return None };
    if f != "osir_shfl_xor" || *paso != o || acc.is_empty() || !acc.chars().all(is_ident) {
        return None;
    }
    (l2 == format!("{acc} = ({acc} + {tmp});")).then(|| (*acc).to_string())
}

/// En el camino rápido (sin comprobación de subnormales), sustituye la mariposa de 5 pasos
/// con `osir_shfl_xor` y suma de `float` por `simd_sum`.
fn pliega_simd_sum(lineas: &mut Vec<String>) {
    let mut i = 0;
    while i < lineas.len() {
        let Some(o) = cabecera_mariposa(lineas[i].trim()) else {
            i += 1;
            continue;
        };
        let ind: String = lineas[i].chars().take_while(|c| *c == '\t').collect();
        let mut j = i + 1;
        let mut accs = Vec::new();
        let mut ok = true;
        while j < lineas.len() && lineas[j].trim() != "}" {
            let Some(acc) = par_suma_shfl(lineas[j].trim(), lineas.get(j + 1).map(|s| s.trim()), o) else {
                ok = false;
                break;
            };
            if accs.contains(&acc) {
                ok = false;
                break;
            }
            accs.push(acc);
            j += 2;
        }
        if ok && !accs.is_empty() && j < lineas.len() && lineas[j].trim() == "}" {
            let nuevas: Vec<String> = accs.into_iter().map(|a| format!("{ind}{a} = simd_sum({a});")).collect();
            let n = nuevas.len();
            lineas.splice(i..=j, nuevas);
            i += n;
        } else {
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sin(cuerpo: &[&str]) -> Option<String> {
        sin_sobras(&cuerpo.join("\n"), &HashSet::from(["cap0".to_string()])).map(|(s, _)| s)
    }

    /// Lo que se pide a lo leído, según lo que multiplica.
    #[test]
    fn cada_cuerpo_lleva_su_limite() {
        for (otro, ty, menor) in [("sl1[t2]", "float", -40), ("sl1[t2]", "half", -79), ("sl1[t2]", "uchar", -103)] {
            let (lee, usa) = if ty == "float" { ("t4", "t4".to_string()) } else { ("t5", "static_cast<float>(t5)".to_string()) };
            let cuerpo = format!(
                "\t\tfloat t1 = 0.0f;\n\t\tfor (ulong t2 = 0ul; t2 < cap3; ++t2) {{\n\t\t\tconst float t3 = sl0[t2];\n\
                 \t\t\tconst {ty} {lee} = {otro};\n\t\t\tconst float t6 = {usa};\n\
                 \t\t\tt1 = osir_fma(t3, t6, t1, sub);\n\t\t}}"
            );
            let (s, duda) = sin_sobras(&cuerpo, &HashSet::new()).unwrap();
            assert!(s.contains("t1 = fma(t3, t6, t1);"), "{s}");
            assert_eq!(duda, format!("sub != 0u || osir_leido < {}u", f32::powi(2.0, menor).to_bits() - 1), "{ty}");
        }
    }

    #[test]
    fn un_producto_solo_mira_lo_que_lee() {
        let s = sin(&[
            "\t\tfloat t1 = float(0);",
            "\t\tfor (ulong t2 = osir_lane; t2 < cap3; t2 += 32ul) {",
            "\t\t\tconst float t3 = sl0[t2];",
            "\t\t\tconst float t4 = (t2 < sl1_len) ? sl1[t2] : float();",
            "\t\t\tt1 = osir_fma(t3, t4, t1, sub);",
            "\t\t}",
            "\t\tconst float t5 = osir_shfl_xor(t1, 16u);",
            "\t\tt1 = osir_add(t1, t5, sub);",
        ])
        .unwrap();
        assert!(s.contains("t1 = fma(t3, t4, t1);") && s.contains("t1 = (t1 + t5);") && !s.contains("sub)"), "{s}");
        assert!(s.contains("osir_mag(t3)") && s.contains("osir_mag(t4)"), "{s}");
    }

    #[test]
    fn bf16_as_type_float_se_comprueba_como_lectura() {
        let cuerpo = [
            "\t\tfloat t1 = 0.0f;",
            "\t\tfor (uint t2 = 0u; t2 < cap3; ++t2) {",
            "\t\t\tconst uint t3 = static_cast<uint>(sl1[t2]);",
            "\t\t\tconst uint t4 = (t3 << 16u);",
            "\t\t\tconst float t5 = as_type<float>(t4);",
            "\t\t\tconst float t6 = sl0[t2];",
            "\t\t\tt1 = osir_fma(t5, t6, t1, sub);",
            "\t\t}",
        ];
        let (s, duda) = sin_sobras(&cuerpo.join("\n"), &HashSet::new()).unwrap();
        assert!(s.contains("t1 = fma(t5, t6, t1);") && !s.contains("sub)"), "{s}");
        assert!(s.contains("osir_mag(t5) - 1u") && s.contains("osir_mag(t6) - 1u"), "{s}");
        assert_eq!(duda, format!("sub != 0u || osir_leido < {}u", f32::powi(2.0, -40).to_bits() - 1));

        // Un valor opaco (`... | osir_z`) no debe clasificarse como lectura `bf16`.
        let opaco = [
            "\t\tconst float t3 = as_type<float>(as_type<uint>(cap0) | osir_z);",
            "\t\tconst float t4 = osir_add(t3, 1.0f, sub);",
        ];
        let caps = HashSet::from(["cap0".to_string()]);
        let g = Granos::lee(&opaco, &caps, -63).unwrap();
        assert!(!g.es_lectura("t3"));
    }

    #[test]
    fn tres_factores_leidos_son_demasiados() {
        let s = sin(&[
            "\t\tfloat t1 = 0.0f;",
            "\t\tfor (ulong t2 = 0ul; t2 < cap3; ++t2) {",
            "\t\t\tconst float t3 = sl0[t2];",
            "\t\t\tconst float t4 = sl1[t2];",
            "\t\t\tconst float t5 = osir_mul(t3, t4, sub);",
            "\t\t\tt1 = osir_fma(t5, cap0, t1, sub);",
            "\t\t}",
        ])
        .unwrap();
        // El primer producto sí; el segundo sigue como estaba, y `cap0` no hace falta mirarlo.
        assert!(s.contains("t5 = (t3 * t4);") && s.contains("t1 = osir_fma(t5, cap0, t1, sub);"), "{s}");
        assert!(!s.contains("osir_mag(cap0)"), "{s}");
    }

    #[test]
    fn lo_que_no_se_reconoce_se_sigue_comprobando() {
        // Un acumulador que se multiplica baja sin fin; `osir_div`, `osir_exp` o un valor por
        // partes no tienen grano.
        for dentro in ["t1 = osir_mul(t1, t3, sub);", "t1 = osir_add(t1, osir_exp(t3, sub), sub);", "t1_p[0] = t3;"] {
            let suma = if dentro.starts_with("t1_p") { "t1 = osir_add(t1, t1_p[0], sub);" } else { dentro };
            let s = sin(&["\t\tfloat t1 = 0.0f;", "\t\tfor (;;) {", "\t\t\tconst float t3 = sl0[t2];", dentro, suma, "\t\t}"]);
            assert_eq!(s, None, "{dentro}");
        }
        // A `t1` se le da valor en un sitio que no es una línea suya: no se sabe nada.
        let s = sin(&["\t\tfloat t1 = 0.0f;", "\t\tfor (;;) t1 = osir_exp(t1);", "\t\tfor (;;) {", "\t\t\tt1 = osir_add(t1, 1.0f, sub);", "\t\t}"]);
        assert_eq!(s, None);
    }

    #[test]
    fn grano_de_las_constantes() {
        for (v, g) in [(1.0, 0), (0.75, -2), (6.0, 1), (0.1, -27), (f32::MIN_POSITIVE, -126), (0.0, CERO), (-0.0, CERO)] {
            assert_eq!(de_constante(v), Some(g), "{v}");
        }
        assert_eq!(de_constante(1e-40), None);
        assert_eq!(de_constante(f32::INFINITY), None);
    }

    #[test]
    fn mariposa_float_se_pliega_en_simd_sum() {
        let s = sin(&[
            "\t\tfloat t1 = 0.0f;",
            "\t\tfloat t2 = 0.0f;",
            "\t\tfor (uint t3 = 0u; t3 < cap3; ++t3) {",
            "\t\t\tconst float t4 = sl0[t3];",
            "\t\t\tconst float t5 = sl1[t3];",
            "\t\t\tt1 = osir_fma(t4, t5, t1, sub);",
            "\t\t\tt2 = osir_fma(t4, t5, t2, sub);",
            "\t\t}",
            "\t\tfor (uint t6 = 16u; t6 > 0u; t6 >>= 1u) {",
            "\t\t\tconst float t7 = osir_shfl_xor(t1, t6);",
            "\t\t\tt1 = osir_add(t1, t7, sub);",
            "\t\t\tconst float t8 = osir_shfl_xor(t2, t6);",
            "\t\t\tt2 = osir_add(t2, t8, sub);",
            "\t\t}",
        ])
        .unwrap();
        assert!(s.contains("\t\tt1 = simd_sum(t1);\n\t\tt2 = simd_sum(t2);"), "{s}");
        assert!(!s.contains("osir_shfl_xor"), "{s}");

        // Una reducción parcial de 4 carriles no debe plegarse a `simd_sum`.
        let parcial = sin(&[
            "\t\tfloat t1 = 0.0f;",
            "\t\tfor (uint t2 = 0u; t2 < cap3; ++t2) {",
            "\t\t\tconst float t3 = sl0[t2];",
            "\t\t\tt1 = osir_fma(t3, t3, t1, sub);",
            "\t\t}",
            "\t\tfor (uint t4 = 1u; t4 < 4u; t4 <<= 1u) {",
            "\t\t\tconst float t5 = osir_shfl_xor(t1, t4);",
            "\t\t\tt1 = osir_add(t1, t5, sub);",
            "\t\t}",
        ])
        .unwrap();
        assert!(!parcial.contains("simd_sum") && parcial.contains("osir_shfl_xor(t1, t4)"), "{parcial}");

        // Si la mariposa conserva `osir_add`, no se toca.
        let mut lineas = vec![
            "\t\tfor (uint t6 = 16u; t6 > 0u; t6 >>= 1u) {".to_string(),
            "\t\t\tconst float t7 = osir_shfl_xor(t1, t6);".to_string(),
            "\t\t\tt1 = osir_add(t1, t7, sub);".to_string(),
            "\t\t}".to_string(),
        ];
        pliega_simd_sum(&mut lineas);
        assert!(lineas.iter().any(|l| l.contains("osir_add")), "{lineas:?}");

        // Acumulador duplicado en el mismo bucle no debe plegarse.
        let mut dup = vec![
            "\t\tfor (uint t6 = 16u; t6 > 0u; t6 >>= 1u) {".to_string(),
            "\t\t\tconst float t7 = osir_shfl_xor(t1, t6);".to_string(),
            "\t\t\tt1 = (t1 + t7);".to_string(),
            "\t\t\tconst float t8 = osir_shfl_xor(t1, t6);".to_string(),
            "\t\t\tt1 = (t1 + t8);".to_string(),
            "\t\t}".to_string(),
        ];
        pliega_simd_sum(&mut dup);
        assert!(dup.iter().any(|l| l.contains("osir_shfl_xor")), "{dup:?}");
    }

    #[test]
    fn vec4_lectura_en_ambas_ramas_inserta_osir_mag() {
        let cuerpo = [
            "\t\tfloat t1 = 0.0f;",
            "\t\tif ((((ulong)(const device void*)(sl0) + 4ul * (cap0)) & 15ul) == 0ul) {",
            "\t\t\tfor (uint t2 = 0u; t2 < cap3; t2 += 32u) {",
            "\t\t\t\tconst auto osir_l0 = osir_lee4(sl0 + (t2 + 0ul));",
            "\t\t\t\tconst float t3 = osir_l0.x;",
            "\t\t\t\tconst float t4 = osir_l0.y;",
            "\t\t\t\tconst float t5 = osir_l0.z;",
            "\t\t\t\tconst float t6 = osir_l0.w;",
            "\t\t\t\tconst float t7 = sl1[t2];",
            "\t\t\t\tt1 = osir_fma(t3, t7, t1, sub);",
            "\t\t\t\tt1 = osir_fma(t4, t7, t1, sub);",
            "\t\t\t\tt1 = osir_fma(t5, t7, t1, sub);",
            "\t\t\t\tt1 = osir_fma(t6, t7, t1, sub);",
            "\t\t\t}",
            "\t\t} else {",
            "\t\t\tfor (uint t2 = 0u; t2 < cap3; t2 += 32u) {",
            "\t\t\t\tconst float t3 = sl0[t2];",
            "\t\t\t\tconst float t4 = sl0[t2];",
            "\t\t\t\tconst float t5 = sl0[t2];",
            "\t\t\t\tconst float t6 = sl0[t2];",
            "\t\t\t\tconst float t7 = sl1[t2];",
            "\t\t\t\tt1 = osir_fma(t3, t7, t1, sub);",
            "\t\t\t\tt1 = osir_fma(t4, t7, t1, sub);",
            "\t\t\t\tt1 = osir_fma(t5, t7, t1, sub);",
            "\t\t\t\tt1 = osir_fma(t6, t7, t1, sub);",
            "\t\t\t}",
            "\t\t}",
            "\t\tfor (uint t8 = 16u; t8 > 0u; t8 >>= 1u) {",
            "\t\t\tconst float t9 = osir_shfl_xor(t1, t8);",
            "\t\t\tt1 = osir_add(t1, t9, sub);",
            "\t\t}",
        ];
        let (s, duda) = sin_sobras(&cuerpo.join("\n"), &HashSet::new()).unwrap();
        assert!(!s.contains("osir_fma(") && s.contains("t1 = fma(t3, t7, t1);"), "{s}");
        assert!(s.contains("t1 = simd_sum(t1);") && !s.contains("osir_shfl_xor"), "{s}");
        assert_eq!(s.matches("osir_leido = min(osir_leido, osir_leido4(osir_l0));").count(), 1, "{s}");
        for v in ["t3", "t4", "t5", "t6"] {
            let cuenta = s.matches(&format!("osir_mag({v}) - 1u")).count();
            assert_eq!(cuenta, 1, "se esperaba un `osir_mag({v})` solo en la rama escalar:\n{s}");
        }
        assert_eq!(s.matches("osir_mag(t7) - 1u").count(), 2, "se esperaban dos `osir_mag(t7)` en ambas ramas:\n{s}");
        assert_eq!(duda, format!("sub != 0u || osir_leido < {}u", f32::powi(2.0, -40).to_bits() - 1));
    }

    #[test]
    fn vec4_dos_grupos_parcial_y_uint4() {
        let dos = [
            "\t\tfloat t1 = 0.0f;",
            "\t\tfor (uint t2 = 0u; t2 < cap3; t2 += 8u) {",
            "\t\t\tconst auto osir_l9 = osir_lee4(sl1 + t2);",
            "\t\t\tconst uint t10 = osir_l9.x;",
            "\t\t\tconst uint t11 = osir_l9.y;",
            "\t\t\tconst uint t12 = osir_l9.z;",
            "\t\t\tconst uint t13 = osir_l9.w;",
            "\t\t\tconst auto osir_l3 = osir_lee4(sl0 + (t2 + 0ul));",
            "\t\t\tconst float t14 = osir_l3.x;",
            "\t\t\tconst float t15 = osir_l3.y;",
            "\t\t\tconst float t16 = osir_l3.z;",
            "\t\t\tconst float t17 = osir_l3.w;",
            "\t\t\tconst auto osir_l4 = osir_lee4(sl0 + (t2 + 4ul));",
            "\t\t\tconst float t18 = osir_l4.x;",
            "\t\t\tconst float t19 = osir_l4.y;",
            "\t\t\tconst float t20 = osir_l4.z;",
            "\t\t\tconst float t21 = osir_l4.w;",
            "\t\t\tconst float t22 = static_cast<float>(t10);",
            "\t\t\tconst float t23 = static_cast<float>(t11);",
            "\t\t\tconst float t24 = static_cast<float>(t12);",
            "\t\t\tconst float t25 = static_cast<float>(t13);",
            "\t\t\tt1 = osir_fma(t14, t22, t1, sub);",
            "\t\t\tt1 = osir_fma(t15, t23, t1, sub);",
            "\t\t\tt1 = osir_fma(t16, t24, t1, sub);",
            "\t\t\tt1 = osir_fma(t17, t25, t1, sub);",
            "\t\t\tt1 = osir_fma(t18, t22, t1, sub);",
            "\t\t\tt1 = osir_fma(t19, t23, t1, sub);",
            "\t\t\tt1 = osir_fma(t20, t24, t1, sub);",
            "\t\t\tt1 = osir_fma(t21, t25, t1, sub);",
            "\t\t}",
        ];
        let (s, duda) = sin_sobras(&dos.join("\n"), &HashSet::new()).unwrap();
        assert_eq!(s.matches("osir_leido = min(osir_leido, osir_leido4(osir_l3));").count(), 1, "{s}");
        assert_eq!(s.matches("osir_leido = min(osir_leido, osir_leido4(osir_l4));").count(), 1, "{s}");
        assert!(!s.contains("osir_leido4(osir_l9)"), "no debe comprobar lecturas uint4:\n{s}");
        assert!(!s.contains("osir_mag("), "no deben quedar osir_mag escalares:\n{s}");
        assert_eq!(duda, format!("sub != 0u || osir_leido < {}u", f32::powi(2.0, -103).to_bits() - 1));

        // Un `osir_lee4` con menos de 4 carriles usados mantiene comprobaciones escalares.
        let parcial = [
            "\t\tfloat t1 = 0.0f;",
            "\t\tfor (uint t2 = 0u; t2 < cap3; t2 += 4u) {",
            "\t\t\tconst auto osir_l0 = osir_lee4(sl0 + (t2 + 0ul));",
            "\t\t\tconst float t3 = osir_l0.x;",
            "\t\t\tconst float t4 = osir_l0.y;",
            "\t\t\tconst float t5 = osir_l0.z;",
            "\t\t\tconst float t6 = sl1[t2];",
            "\t\t\tt1 = osir_fma(t3, t6, t1, sub);",
            "\t\t\tt1 = osir_fma(t4, t6, t1, sub);",
            "\t\t\tt1 = osir_fma(t5, t6, t1, sub);",
            "\t\t}",
        ];
        let (sp, _) = sin_sobras(&parcial.join("\n"), &HashSet::new()).unwrap();
        assert!(!sp.contains("osir_leido4("), "no debe plegar lectura parcial:\n{sp}");
        for v in ["t3", "t4", "t5", "t6"] {
            assert_eq!(sp.matches(&format!("osir_mag({v}) - 1u")).count(), 1, "{sp}");
        }
    }
}
