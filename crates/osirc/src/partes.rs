//! `--parts`: el LLVM de un programa grande, en varios módulos que se compilan a la vez.
//!
//! clang optimiza un módulo con un solo hilo. Aquí se reparte en trozos que, enlazados, son el mismo
//! programa: lo que se ve desde fuera y lo que se puede escribir se define una sola vez. Para que el
//! código no salga peor, lo que LLVM integraría en quien lo llama sigue a su vista: lo que se llama
//! desde un único sitio va en su mismo trozo, y de lo corto que se llama desde otros va una copia en
//! cada uno. Si la función se ve desde fuera, la copia solo sirve para integrarla
//! (`available_externally`).
//!
//! El reparto depende del LLVM y de `--parts`, nunca del equipo: el binario sale igual con dos
//! núcleos que con veinte.

use crate::sin_c::{pieces, symbol};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::process::{Command, ExitStatus};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{fs, io, thread};

/// Por debajo, repartir no compensa: el módulo va entero, como siempre.
const MINIMO: usize = 1 << 20;
/// Lo que lleva cada trozo si nadie pide un número, y cuántos se hacen como mucho.
const TROZO: usize = 512 << 10;
const MAXIMO: usize = 24;
/// Hasta aquí se copia una función en los trozos que la llaman, y un dato en los que lo leen. Los
/// núcleos de los productos de matrices, que hay que integrar, pasan de 20 KiB.
const COPIA: usize = 32 << 10;
const COPIA_DATO: usize = 4 << 10;

/// Qué ve de un símbolo un trozo que no lo define.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Vista {
    /// Está en otro trozo, y aquí solo se declara.
    Declarado,
    /// Está en otro trozo, y aquí va además su cuerpo para poder integrarlo.
    Integrable,
    /// Cada trozo tiene el suyo: una función privada, o un dato que nadie distingue por su dirección.
    Copiado,
}

#[derive(Default)]
struct Trozo {
    propios: Vec<usize>,
    ajenos: BTreeMap<usize, Vista>,
}

/// Cómo se reparte un módulo. Se calcula una vez y vale también para el mismo módulo con líneas.
pub struct Reparto {
    simbolos: Vec<String>,
    trozos: Vec<Trozo>,
    /// Los que solo se veían en su módulo y ahora se usan desde otro, con su nombre nuevo si puede
    /// coincidir con uno de C.
    promovidos: HashMap<usize, Option<String>>,
}

struct Simbolo<'a> {
    texto: &'a str,
    nombre: &'a str,
    funcion: bool,
    local: bool,
    /// Lo que nombra, y si lo llama directamente.
    usa: BTreeMap<usize, bool>,
}

impl Simbolo<'_> {
    fn cabecera(&self) -> &str {
        self.texto.split('\n').next().unwrap_or_default()
    }

    fn constante(&self) -> bool {
        !self.funcion && global(self.cabecera()).is_some_and(|g| g.constante)
    }
}

/// Lo que dice la línea de un dato: `@n = MODO global|constant TIPO valor[, align N]`.
struct Global<'a> {
    modo: &'a str,
    constante: bool,
    resto: &'a str,
}

fn global(linea: &str) -> Option<Global<'_>> {
    let (_, resto) = linea.split_once(" = ")?;
    let (at, palabra) = ["global ", "constant "]
        .iter()
        .filter_map(|p| Some((if resto.starts_with(p) { 0 } else { resto.find(&format!(" {p}"))? + 1 }, *p)))
        .min()?;
    Some(Global { modo: resto[..at].trim_end(), constante: palabra == "constant ", resto: &resto[at + palabra.len()..] })
}

/// El tipo con el que empieza un texto: hasta el primer espacio o coma fuera de corchetes.
fn tipo(texto: &str) -> &str {
    let mut dentro = 0i32;
    for (i, c) in texto.char_indices() {
        match c {
            '[' | '{' | '<' | '(' => dentro += 1,
            ']' | '}' | '>' | ')' => dentro -= 1,
            ' ' | ',' if dentro == 0 => return &texto[..i],
            _ => {}
        }
    }
    texto
}

/// Los `@nombres` de un texto que no están entre comillas (el código de un kernel de la GPU es una
/// cadena), con dónde empiezan y acaban.
fn nombres(texto: &str) -> impl Iterator<Item = (usize, usize)> + '_ {
    let bytes = texto.as_bytes();
    let (mut i, mut comillas) = (0, false);
    std::iter::from_fn(move || {
        while i < bytes.len() {
            match bytes[i] {
                b'"' => comillas = !comillas,
                b'\n' => comillas = false,
                b'@' if !comillas => {
                    let desde = i + 1;
                    i = desde;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'.' | b'$')) {
                        i += 1;
                    }
                    if i > desde {
                        return Some((desde, i));
                    }
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
        None
    })
}

fn es_simbolo(p: &str) -> bool {
    p.starts_with("define ") || p.starts_with("declare ") || p.starts_with('@')
}

struct Grupos(Vec<usize>);

impl Grupos {
    fn de(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }

    /// Los junta en el que aparece antes.
    fn junta(&mut self, a: usize, b: usize) {
        let (a, b) = (self.de(a), self.de(b));
        self.0[a.max(b)] = a.min(b);
    }
}

/// Cómo repartir `ll`, o `None` si va entero. `pedidos` es el número de trozos de `--parts`, y
/// `programa`, que nadie de fuera llama a sus funciones: en un ejecutable, el enlazador trata como
/// privada cualquiera que no sea `main`.
pub fn reparte(ll: &str, pedidos: Option<usize>, programa: bool) -> Option<Reparto> {
    if pedidos == Some(1) || (pedidos.is_none() && ll.len() < MINIMO) {
        return None;
    }
    let piezas = pieces(ll);
    // Formas que el compilador no escribe hoy. Con ellas, mejor entero que mal repartido.
    if piezas.iter().any(|p| p.starts_with("module asm") || p.starts_with('$') || p.starts_with("@\"") || (p.starts_with('@') && global(p.split('\n').next().unwrap_or_default()).is_none())) {
        return None;
    }
    let mut de: HashMap<&str, usize> = HashMap::new();
    let mut s: Vec<Simbolo> = Vec::new();
    for texto in piezas.into_iter().filter(|p| es_simbolo(p)) {
        let nombre = symbol(texto)?;
        // Una declaración repetida es la misma.
        if de.contains_key(nombre) {
            if texto.starts_with("declare ") {
                continue;
            }
            return None;
        }
        de.insert(nombre, s.len());
        let funcion = !texto.starts_with('@');
        let cabecera = texto.split('\n').next().unwrap_or_default();
        let local = if funcion {
            texto.starts_with("define internal ") || texto.starts_with("define private ")
        } else {
            global(cabecera).is_some_and(|g| g.modo.starts_with("internal") || g.modo.starts_with("private"))
        };
        s.push(Simbolo { texto, nombre, funcion, local, usa: BTreeMap::new() });
    }
    for i in 0..s.len() {
        let texto = s[i].texto;
        let mut usa = BTreeMap::new();
        for (a, b) in nombres(texto) {
            if let Some(&j) = de.get(&texto[a..b]).filter(|j| **j != i) {
                *usa.entry(j).or_insert(false) |= texto.as_bytes().get(b) == Some(&b'(');
            }
        }
        s[i].usa = usa;
    }
    let define = |x: &Simbolo| x.texto.starts_with("define ");
    let peso = |x: &Simbolo| if define(x) { x.texto.len() } else { 0 };
    let total: usize = s.iter().map(peso).sum();
    if pedidos.is_none() && total < MINIMO {
        return None;
    }
    let cabe = match pedidos {
        Some(n) => total / n.max(1),
        None => TROZO.max(total / MAXIMO),
    };

    let mut usado: Vec<Vec<(usize, bool)>> = vec![Vec::new(); s.len()];
    for (i, x) in s.iter().enumerate() {
        for (&j, &llama) in &x.usa {
            usado[j].push((i, llama));
        }
    }
    let mut grupos = Grupos((0..s.len()).collect());
    for (i, x) in s.iter().enumerate() {
        // `@llvm.used` y parecidos van con lo que nombran.
        if x.nombre.starts_with("llvm.") && !x.funcion {
            x.usa.keys().for_each(|&j| grupos.junta(i, j));
        }
        // Un dato, o una función a la que se llama, que solo usa otro. Si solo se pasa su dirección,
        // como la del cuerpo de un bucle repartido entre hilos, no se puede integrar.
        if x.local && let [(quien, llama)] = usado[i][..] && (llama || !x.funcion) {
            grupos.junta(i, quien);
        }
    }
    if programa {
        let mut pesos = vec![0; s.len()];
        for (i, x) in s.iter().enumerate() {
            pesos[grupos.de(i)] += peso(x);
        }
        let mut orden: Vec<usize> = (0..s.len()).filter(|&i| define(&s[i]) && !s[i].local).collect();
        orden.sort_by_key(|&i| (s[i].texto.len(), i));
        for i in orden {
            if let [(quien, true)] = usado[i][..] {
                let (a, b) = (grupos.de(i), grupos.de(quien));
                if a != b && pesos[a] + pesos[b] <= cabe {
                    grupos.junta(a, b);
                    pesos[a.min(b)] = pesos[a] + pesos[b];
                }
            }
        }
    }

    // Los grupos, en el orden del programa: lo que está junto se llama entre sí más que lo lejano.
    let mut miembros: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, x) in s.iter().enumerate() {
        if !x.texto.starts_with("declare ") {
            miembros.entry(grupos.de(i)).or_default().push(i);
        }
    }
    let mut trozos: Vec<Trozo> = vec![Trozo::default()];
    let mut lleva = 0;
    for m in miembros.into_values() {
        let suyo: usize = m.iter().map(|&i| peso(&s[i])).sum();
        if lleva > 0 && lleva + suyo / 2 > cabe {
            trozos.push(Trozo::default());
            lleva = 0;
        }
        lleva += suyo;
        trozos.last_mut().unwrap().propios.extend(m);
    }
    if trozos.len() < 2 {
        return None;
    }

    let mut promovidos = HashMap::new();
    for t in &mut trozos {
        let propios: HashSet<usize> = t.propios.iter().copied().collect();
        let mut cola: VecDeque<usize> = t.propios.iter().copied().collect();
        while let Some(i) = cola.pop_front() {
            // Un cuerpo copiado solo trae a la vista lo que llama él.
            for (&j, &llama) in &s[i].usa {
                if propios.contains(&j) {
                    continue;
                }
                let x = &s[j];
                let cabecera = x.cabecera();
                let vista = if x.texto.starts_with("declare ") {
                    Vista::Declarado
                } else if x.constante() && x.local && x.texto.len() <= COPIA_DATO && cabecera.contains(" unnamed_addr ") {
                    Vista::Copiado
                } else if !x.funcion || cabecera.starts_with("define weak ") {
                    Vista::Declarado
                } else if cabecera.contains(" alwaysinline") || (llama && x.texto.len() <= COPIA && !cabecera.contains(" noinline")) {
                    // Una privada se copia tal cual: LLVM la especializa para los argumentos de cada
                    // trozo, y con una `available_externally` no puede.
                    if x.local { Vista::Copiado } else { Vista::Integrable }
                } else {
                    Vista::Declarado
                };
                match t.ajenos.get(&j) {
                    Some(v) if *v != Vista::Declarado || vista == Vista::Declarado => continue,
                    _ => t.ajenos.insert(j, vista),
                };
                if vista != Vista::Declarado {
                    cola.push_back(j);
                }
                if x.local && vista != Vista::Copiado {
                    // Con un punto no puede ser de C. Sin él, pondría la suya en lugar de la de C.
                    promovidos.entry(j).or_insert_with(|| (!x.nombre.contains('.')).then(|| format!("{}.p", x.nombre)));
                }
            }
        }
    }
    let simbolos = s.iter().map(|x| x.nombre.to_string()).collect();
    Some(Reparto { simbolos, trozos, promovidos })
}

impl Reparto {
    /// El texto de cada trozo. `ll` es el módulo repartido, o el mismo con sus líneas.
    pub fn textos(&self, ll: &str) -> Vec<String> {
        let mut texto: HashMap<&str, &str> = HashMap::new();
        let mut comun = String::new();
        for p in pieces(ll) {
            match symbol(p).filter(|_| es_simbolo(p)) {
                Some(n) => {
                    texto.entry(n).or_insert(p);
                }
                // La cabecera, los atributos y los metadatos. Un comentario de una función sobra.
                None if p.trim().is_empty() || p.starts_with(';') => {}
                None => comun.push_str(p),
            }
        }
        let nuevos: HashMap<&str, &str> =
            self.promovidos.iter().filter_map(|(&i, n)| Some((self.simbolos[i].as_str(), n.as_deref()?))).collect();
        let de = |i: usize| texto[self.simbolos[i].as_str()];
        self.trozos
            .iter()
            .map(|t| {
                let mut out = comun.clone();
                for (&i, &vista) in &t.ajenos {
                    out.push_str(&renombra(&ajeno(de(i), vista, self.promovidos.contains_key(&i)), &nuevos));
                }
                for &i in &t.propios {
                    let p = de(i);
                    out.push_str(&renombra(&if self.promovidos.contains_key(&i) { visible(p) } else { Cow::Borrowed(p) }, &nuevos));
                }
                out
            })
            .collect()
    }
}

/// La definición de algo que ahora se usa desde otro trozo: no se ve fuera del binario.
fn visible(p: &str) -> Cow<'_, str> {
    let modo = if p.contains("internal ") { "internal " } else { "private " };
    Cow::Owned(p.replacen(modo, "hidden ", 1))
}

fn ajeno(p: &str, vista: Vista, promovido: bool) -> String {
    if vista == Vista::Copiado || p.starts_with("declare ") {
        return p.to_string();
    }
    let oculto = if promovido { "hidden " } else { "" };
    if p.starts_with('@') {
        let linea = p.trim_end();
        let (Some((nombre, _)), Some(g)) = (linea.split_once(" = "), global(linea)) else { return p.to_string() };
        let hilo = if g.modo.contains("thread_local") { "thread_local " } else { "" };
        let clase = if g.constante { "constant" } else { "global" };
        let alinea = linea.rfind(", align ").filter(|&i| linea[i + 8..].bytes().all(|b| b.is_ascii_digit())).map_or("", |i| &linea[i..]);
        return format!("{nombre} = external {oculto}{hilo}{clase} {}{alinea}\n", tipo(g.resto));
    }
    let resto = &p["define ".len()..];
    let resto = ["internal ", "private ", "weak "].iter().find_map(|m| resto.strip_prefix(m)).unwrap_or(resto);
    if vista == Vista::Integrable {
        return format!("define available_externally {oculto}{resto}");
    }
    let cabecera = resto.split('\n').next().unwrap_or_default().trim_end().trim_end_matches('{');
    let cabecera = cabecera.rfind(" !dbg ").map_or(cabecera, |i| &cabecera[..i]);
    format!("declare {oculto}{}\n", cabecera.replace(" local_unnamed_addr", "").replace(" alwaysinline", "").trim_end())
}

fn renombra<'a>(p: &'a str, nuevos: &HashMap<&str, &str>) -> Cow<'a, str> {
    if nuevos.is_empty() {
        return Cow::Borrowed(p);
    }
    let (mut out, mut hecho) = (String::new(), 0);
    for (a, b) in nombres(p) {
        if let Some(n) = nuevos.get(&p[a..b]) {
            out.push_str(&p[hecho..a]);
            out.push_str(n);
            hecho = b;
        }
    }
    if hecho == 0 {
        return Cow::Borrowed(p);
    }
    out.push_str(&p[hecho..]);
    Cow::Owned(out)
}

/// Hace `n` trabajos, tantos a la vez como núcleos puede usar el proceso, en el orden de `orden`.
/// Devuelve lo que da cada uno, o el primer error.
pub fn a_la_vez<T: Send, E: Send>(orden: &[usize], trabajo: impl Fn(usize) -> Result<T, E> + Sync) -> Result<Vec<T>, E> {
    let hilos = thread::available_parallelism().map_or(1, |n| n.get()).min(orden.len());
    let siguiente = AtomicUsize::new(0);
    let mut hechos = thread::scope(|s| {
        let hilos: Vec<_> = (0..hilos)
            .map(|_| {
                s.spawn(|| {
                    let mut suyos = vec![];
                    while let Some(&i) = orden.get(siguiente.fetch_add(1, Ordering::Relaxed)) {
                        let r = trabajo(i);
                        if r.is_err() {
                            siguiente.store(orden.len(), Ordering::Relaxed);
                        }
                        suyos.push((i, r));
                    }
                    suyos
                })
            })
            .collect();
        hilos.into_iter().flat_map(|h| h.join().expect("un hilo de compilación ha fallado")).collect::<Vec<_>>()
    });
    hechos.sort_by_key(|(i, _)| *i);
    hechos.into_iter().map(|(_, r)| r).collect()
}

/// Primero los más largos: así ninguno se queda solo al final.
pub fn por_tamano(textos: &[String]) -> Vec<usize> {
    let mut orden: Vec<usize> = (0..textos.len()).collect();
    orden.sort_by_key(|&i| (std::cmp::Reverse(textos[i].len()), i));
    orden
}

/// Los objetos de los trozos mientras se enlazan. Se borran al soltarlo.
pub struct Objetos(pub Vec<PathBuf>);

impl Drop for Objetos {
    fn drop(&mut self) {
        for o in &self.0 {
            let _ = fs::remove_file(o);
        }
    }
}

/// Compila cada trozo a `{salida}.tmp.N.o` con las opciones dadas. Si clang rechaza alguno, devuelve
/// cómo acabó.
pub fn compila(textos: &[String], opciones: &[&str], salida: &str) -> io::Result<Result<Objetos, ExitStatus>> {
    let rutas: Vec<PathBuf> = (0..textos.len()).map(|i| PathBuf::from(format!("{salida}.tmp.{i}.o"))).collect();
    let objetos = Objetos(rutas);
    let hecho = a_la_vez(&por_tamano(textos), |i| {
        let ll = format!("{salida}.tmp.{i}.ll");
        fs::write(&ll, &textos[i]).map_err(Err)?;
        let fin = Command::new("clang").args(opciones).args(["-c", &ll, "-o"]).arg(&objetos.0[i]).status();
        let _ = fs::remove_file(&ll);
        let fin = fin.map_err(Err)?;
        if fin.success() { Ok(()) } else { Err(Ok(fin)) }
    });
    match hecho {
        Ok(_) => Ok(Ok(objetos)),
        Err(Ok(fin)) => Ok(Err(fin)),
        Err(Err(e)) => Err(e),
    }
}

/// El valor de `--parts`: `auto` o un número de 1 a 64.
pub fn opcion(valor: Option<&str>) -> Result<Option<usize>, String> {
    match valor {
        None | Some("auto") => Ok(None),
        Some(v) => match v.parse() {
            Ok(n @ 1..=64) => Ok(Some(n)),
            _ => Err(format!("--parts: «{v}» no vale; tiene que ser auto o un número de 1 a 64")),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LL: &str = "source_filename = \"m\"\n\
        @cadena = private unnamed_addr constant [10 x i8] c\"@grande(\\22\\00\", align 1\n\
        @m.estado = internal global i64 -1, align 8\n\
        @m.hilo = internal thread_local global { i64, [2 x float] } zeroinitializer\n\
        @tabla = internal constant [1 x ptr] [ptr @read], align 16\n\
        declare ptr @malloc(i64)\n\
        define internal i32 @siempre(i32 %x) alwaysinline nounwind {\n  ret i32 %x\n}\n\
        define internal { i64, i64 } @read(ptr %p) noinline {\n  %v = load i64, ptr @m.estado\n  ret { i64, i64 } zeroinitializer\n}\n\
        define internal i64 @corta(i64 %x) local_unnamed_addr {\n  %v = load i64, ptr @m.estado\n  ret i64 %v\n}\n\
        define internal void @unica() nounwind {\n  ret void\n}\n\
        define internal void @a.w1(i64 %s) nounwind {\n  call void @unica()\n  ret void\n}\n\
        define void @a(ptr %x) local_unnamed_addr {\n  call { i64, i64 } @read(ptr @cadena)\n  call void @osir_rt(ptr @a.w1)\n  %c = call i64 @corta(i64 1)\n  %h = load i64, ptr @m.hilo\n  ret void\n}\n\
        declare void @osir_rt(ptr)\n\
        define void @b(ptr %x) local_unnamed_addr {\n  call { i64, i64 } @read(ptr @tabla)\n  %y = call i32 @siempre(i32 1)\n  %c = call i64 @corta(i64 2)\n  %h = load i64, ptr @m.hilo\n  call ptr @malloc(i64 1)\n  ret void, !llvm.loop !0\n}\n\
        define void @c() local_unnamed_addr {\n  %e = load i64, ptr @m.estado\n  %t = load ptr, ptr @tabla\n  %z = call i32 @siempre(i32 2)\n  call void @b(ptr null)\n  ret void\n}\n\
        !0 = distinct !{!0}\n";

    #[test]
    fn cada_cosa_se_define_una_vez_y_lo_demas_se_declara() {
        let textos = reparte(LL, Some(5), false).unwrap().textos(LL);
        assert!(textos.len() > 2, "{}", textos.len());
        let junto = textos.concat();
        for unica in [
            "define hidden { i64, i64 } @read.p(ptr %p)",
            "define hidden void @a.w1(i64 %s)",
            "define internal void @unica()",
            "define void @a(ptr %x)",
            "define void @b(ptr %x)",
            "define void @c()",
            "@m.estado = hidden global i64 -1, align 8",
            "@m.hilo = hidden thread_local global { i64, [2 x float] } zeroinitializer",
        ] {
            assert_eq!(junto.matches(unica).count(), 1, "{unica} en:\n{junto}");
        }
        for otra in [
            "@m.estado = external hidden global i64, align 8\n",
            "@m.hilo = external hidden thread_local global { i64, [2 x float] }\n",
            "declare hidden { i64, i64 } @read.p(ptr %p) noinline\n",
            "define available_externally void @b(ptr %x)",
            "declare hidden void @a.w1(i64 %s) nounwind\n",
        ] {
            assert!(junto.contains(otra), "falta {otra} en:\n{junto}");
        }
        // Lo que está entre comillas no es un nombre, y cada trozo lleva los metadatos.
        assert!(junto.contains("c\"@grande(\\22\\00\"") && !junto.contains("@read("), "{junto}");
        assert!(textos.iter().all(|t| t.starts_with("source_filename") && t.contains("!0 = distinct")));
        // Una privada corta va en cada trozo que la llama, y lo que ella escribe sigue siendo uno.
        for copia in ["define internal i32 @siempre(", "define internal i64 @corta("] {
            assert!(junto.matches(copia).count() >= 2, "{copia} en:\n{junto}");
        }
    }

    #[test]
    fn lo_que_no_se_conoce_o_es_corto_va_entero() {
        assert!(reparte(LL, None, false).is_none() && reparte(LL, Some(1), false).is_none());
        for raro in ["module asm \"nop\"\n", "$c = comdat any\n", "@z = alias i32, ptr @m.estado\n", "@\"con espacio\" = global i32 0\n"] {
            assert!(reparte(&format!("{raro}{LL}"), Some(5), false).is_none(), "{raro}");
        }
    }

    #[test]
    fn el_reparto_de_un_modulo_con_lineas_es_el_mismo() {
        let con = LL.replace("local_unnamed_addr {", "local_unnamed_addr !dbg !7 {") + "!7 = !{}\n";
        let r = reparte(LL, Some(5), false).unwrap();
        for (a, b) in r.textos(LL).iter().zip(r.textos(&con)) {
            assert_eq!(*a, b.replace(" !dbg !7", "").replace("!7 = !{}\n", ""));
            assert!(!b.lines().any(|l| l.starts_with("declare") && l.contains("!dbg")), "{b}");
        }
    }

    #[test]
    fn un_error_para_a_los_demas() {
        let orden: Vec<usize> = (0..100).collect();
        assert_eq!(a_la_vez(&orden, |i| Ok::<_, ()>(i * 2)).unwrap()[99], 198);
        assert_eq!(a_la_vez(&orden, |i| if i == 3 { Err(i) } else { Ok(()) }), Err(3));
        assert!(opcion(Some("0")).is_err() && opcion(Some("65")).is_err() && opcion(Some("x")).is_err());
        assert_eq!((opcion(None), opcion(Some("auto")), opcion(Some("4"))), (Ok(None), Ok(None), Ok(Some(4))));
    }
}
