//! Grafos ONNX con las formas conocidas → OSIR.
//!
//! El camino de siempre (`emit.rs`) deja las formas libres y solo sabe once operaciones. Este fija
//! todas las formas al importar y conoce el resto de `ai.onnx`. Cada operación se escribe como la
//! cuenta de un elemento (`expr.rs`); lo que se encadena elemento a elemento acaba en un solo
//! bucle, lo que solo depende de constantes se calcula aquí y lo demás se reparte en funciones.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]

mod atencion;
mod azar;
mod control;
mod conv;
mod cuantiza;
mod elem;
mod emite;
mod expr;
mod forma;
mod guion;
mod imagen;
mod linear;
mod mates;
mod modelo;
mod recurrente;
mod reduce;
mod senal;
mod simplifica;
mod texto;

use emite::{Emisor, Fuente, Tensor, ty_guarda};
use expr::mira_trozo;
use modelo::{Attr, Datos, Dt, Grafo, Modelo, Nodo, Tipo};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

pub type R<T> = Result<T, String>;

/// Lo que puede valer un nombre del grafo. Las secuencias y los opcionales se resuelven aquí: al
/// ejecutar solo hay tensores.
#[derive(Clone)]
pub enum Val {
    T(Tensor),
    Sec(Vec<Val>),
    Opt(Option<Box<Val>>),
}

pub struct Cx {
    pub em: Emisor,
    ambitos: Vec<HashMap<String, Val>>,
    opsets: BTreeMap<String, i64>,
    funciones: HashMap<(String, String), Rc<modelo::Funcion>>,
    /// Pesos que se quedaron como parámetros, por trozo: su nombre en el ONNX.
    nombres: HashMap<u32, String>,
    hondura: usize,
    /// Lo que se dio con `--shapes`.
    dadas: Vec<(String, Vec<u64>)>,
    /// Las formas que el fichero declara para lo que calcula, por nombre.
    declaradas: HashMap<String, modelo::Entrada>,
    /// Imágenes abiertas: de qué valor son, y su alto y su ancho de verdad.
    imagenes: Vec<(String, [expr::Ex; 2])>,
    /// La clave de los números al azar, si ya se ha pedido.
    azar: Option<Tensor>,
    usa_azar: bool,
}

/// Un nodo que se está convirtiendo, con sus entradas ya resueltas.
pub struct Op<'a> {
    pub cx: &'a mut Cx,
    pub nombre: String,
    pub attrs: &'a BTreeMap<String, Attr>,
    pub ent: Vec<Option<Val>>,
    pub n_sal: usize,
    /// Por salida: si es directamente la salida `k` de la función y nadie más la lee.
    pub directas: Vec<Option<usize>>,
    /// Si alguien usa cada salida.
    pub usadas: Vec<bool>,
}

impl Op<'_> {
    pub fn falta(&self, que: impl std::fmt::Display) -> String {
        format!("ONNX: `{}`: {que}", self.nombre)
    }
    /// El tipo de operación, sin el nombre que tenga en el grafo.
    pub fn quien(&self) -> String {
        self.nombre.split(' ').next().unwrap_or_default().to_string()
    }
    pub fn hay(&self, i: usize) -> bool {
        self.ent.get(i).is_some_and(Option::is_some)
    }
    pub fn val(&self, i: usize) -> R<Val> {
        self.ent.get(i).cloned().flatten().ok_or_else(|| self.falta(format!("falta la entrada {i}")))
    }
    pub fn t(&self, i: usize) -> R<Tensor> {
        match self.val(i)? {
            Val::T(t) => Ok(t),
            Val::Opt(Some(v)) => match *v {
                Val::T(t) => Ok(t),
                _ => Err(self.falta(format!("la entrada {i} tiene que ser un tensor"))),
            },
            _ => Err(self.falta(format!("la entrada {i} tiene que ser un tensor"))),
        }
    }
    pub fn opt(&self, i: usize) -> R<Option<Tensor>> {
        if self.hay(i) { self.t(i).map(Some) } else { Ok(None) }
    }
    pub fn attr(&self, k: &str) -> Option<&Attr> {
        self.attrs.get(k)
    }
    pub fn hay_int(&self, k: &str) -> Option<i64> {
        match self.attr(k) {
            Some(Attr::I(i)) => Some(*i),
            _ => None,
        }
    }
    pub fn int(&self, k: &str, d: i64) -> i64 {
        self.hay_int(k).unwrap_or(d)
    }
    pub fn real(&self, k: &str, d: f64) -> f64 {
        match self.attr(k) {
            Some(Attr::F(x)) => {
                // El decimal que se escribió: 0,01 y no 0,00999999977.
                x.to_string().parse().unwrap_or(f64::from(*x))
            }
            _ => d,
        }
    }
    pub fn ints(&self, k: &str) -> Option<Vec<i64>> {
        match self.attr(k) {
            Some(Attr::Is(v)) => Some(v.clone()),
            _ => None,
        }
    }
    pub fn texto(&self, k: &str, d: &str) -> String {
        match self.attr(k) {
            Some(Attr::S(s)) => String::from_utf8_lossy(s).into_owned(),
            _ => d.into(),
        }
    }
    /// Los enteros de una entrada que decide formas: tiene que ser constante.
    pub fn enteros(&self, i: usize) -> R<Vec<i64>> {
        let t = self.t(i)?;
        t.enteros().ok_or_else(|| self.falta(format!("la entrada {i} decide formas y tiene que ser constante")))
    }
    pub fn opt_enteros(&self, i: usize) -> R<Option<Vec<i64>>> {
        if self.hay(i) { self.enteros(i).map(Some) } else { Ok(None) }
    }
    pub fn opt_reales(&self, i: usize) -> R<Option<Vec<f64>>> {
        match self.opt(i)? {
            None => Ok(None),
            Some(t) => t.reales().map(Some).ok_or_else(|| self.falta(format!("la entrada {i} tiene que ser constante"))),
        }
    }
    /// Un eje, contado desde el final si es negativo.
    pub fn eje(&self, a: i64, r: usize) -> R<usize> {
        let x = if a < 0 { a.saturating_add(r as i64) } else { a };
        if (0..r as i64).contains(&x) { Ok(x as usize) } else { Err(self.falta(format!("el eje {a} no existe en un tensor de {r} dimensiones"))) }
    }
    pub fn ejes(&self, v: &[i64], r: usize) -> R<Vec<usize>> {
        let mut e = v.iter().map(|&a| self.eje(a, r)).collect::<R<Vec<_>>>()?;
        let n = e.len();
        e.sort_unstable();
        e.dedup();
        if e.len() == n { Ok(e) } else { Err(self.falta("hay ejes repetidos")) }
    }
    pub fn directa(&self, k: usize) -> Option<usize> {
        self.directas.get(k).copied().flatten()
    }
    pub fn usada(&self, k: usize) -> bool {
        self.usadas.get(k).copied().unwrap_or(false)
    }
    pub fn difunde(&self, fs: &[&Tensor]) -> R<Vec<u64>> {
        difunde(&fs.iter().map(|t| t.forma.as_slice()).collect::<Vec<_>>()).map_err(|e| self.falta(e))
    }
    /// Otra operación, con los tensores que se le den.
    pub fn op(&mut self, op: &str, ent: &[&Tensor], attrs: &[(&str, Attr)]) -> R<Tensor> {
        self.cx.op(op, ent, attrs)
    }
}

/// La forma común de varias, repitiendo donde valen 1.
pub fn difunde(fs: &[&[u64]]) -> R<Vec<u64>> {
    let r = fs.iter().map(|f| f.len()).max().unwrap_or(0);
    let mut s = vec![1u64; r];
    for f in fs {
        for (k, &d) in f.iter().enumerate() {
            let o = &mut s[r - f.len() + k];
            if *o == 1 {
                *o = d;
            } else if d != 1 && d != *o {
                return Err(format!("las formas {fs:?} no son compatibles"));
            }
        }
    }
    modelo::elementos(&s)?;
    Ok(s)
}

pub use emite::ty_cuenta as ty_cuenta_de;

type Hace = fn(&mut Op) -> R<Vec<Val>>;

fn busca(op: &str) -> Option<Hace> {
    elem::busca(op).or_else(|| forma::busca(op)).or_else(|| reduce::busca(op)).or_else(|| linear::busca(op)).or_else(|| conv::busca(op)).or_else(|| cuantiza::busca(op)).or_else(|| atencion::busca(op)).or_else(|| recurrente::busca(op)).or_else(|| control::busca(op)).or_else(|| imagen::busca(op)).or_else(|| senal::busca(op)).or_else(|| azar::busca(op)).or_else(|| texto::busca(op))
}

pub fn uno(t: Tensor) -> R<Vec<Val>> {
    Ok(vec![Val::T(t)])
}

impl Cx {
    fn nuevo(sem: &str, opsets: BTreeMap<String, i64>, funciones: HashMap<(String, String), Rc<modelo::Funcion>>, formas: &[(String, Vec<u64>)]) -> Cx {
        Cx {
            em: Emisor::nuevo(sem),
            ambitos: vec![HashMap::new()],
            opsets,
            funciones,
            nombres: HashMap::new(),
            hondura: 0,
            dadas: formas.to_vec(),
            declaradas: HashMap::new(),
            imagenes: Vec::new(),
            azar: None,
            usa_azar: false,
        }
    }

    pub fn opset(&self) -> i64 {
        self.opsets.get("").copied().unwrap_or(i64::MAX)
    }

    pub fn op(&mut self, op: &str, ent: &[&Tensor], attrs: &[(&str, Attr)]) -> R<Tensor> {
        self.op_varias(op, ent.iter().map(|t| Some(Val::T((*t).clone()))).collect(), attrs, 1)?
            .into_iter()
            .next()
            .and_then(|v| if let Val::T(t) = v { Some(t) } else { None })
            .ok_or_else(|| format!("ONNX: interno: `{op}` no da un tensor"))
    }

    pub fn op_varias(&mut self, op: &str, ent: Vec<Option<Val>>, attrs: &[(&str, Attr)], n: usize) -> R<Vec<Val>> {
        let attrs = attrs.iter().map(|(k, a)| (k.to_string(), a.clone())).collect();
        self.aplica(op, op.into(), &attrs, ent, n, vec![None; n], vec![true; n])
    }

    fn aplica(&mut self, op: &str, nombre: String, attrs: &BTreeMap<String, Attr>, ent: Vec<Option<Val>>, n_sal: usize, directas: Vec<Option<usize>>, usadas: Vec<bool>) -> R<Vec<Val>> {
        let f = busca(op).ok_or_else(|| format!("ONNX: la operación `{op}` no está admitida"))?;
        fn cte(v: &Val) -> bool {
            match v {
                Val::T(t) => t.es_cte() && t.var.is_none(),
                Val::Sec(v) => v.iter().all(cte),
                Val::Opt(v) => v.as_ref().is_none_or(|v| cte(v)),
            }
        }
        let fijo = ent.iter().flatten().all(cte) && !op.starts_with("Random") && !matches!(op, "Bernoulli" | "Multinomial" | "Dropout" | "If" | "Loop" | "Scan" | "SequenceMap");
        let dentro: u64 = ent.iter().flatten().map(|v| if let Val::T(t) = v { t.n() } else { 0 }).sum();
        if ent.iter().flatten().any(|v| matches!(v, Val::T(t) if matches!(t.f, Fuente::Escrita))) {
            return Err(format!("ONNX: interno: `{nombre}` lee una salida ya escrita"));
        }
        // El tamaño que solo se sabe al ejecutar lo tiene que entender cada operación.
        if ent.iter().flatten().any(|v| matches!(v, Val::T(t) if t.var.is_some())) && !elem::por_elemento(op) && !matches!(op, "Squeeze" | "Unsqueeze" | "Transpose" | "Shape" | "Slice" | "Gather" | "GatherND") {
            return Err(format!("ONNX: `{nombre}`: una entrada tiene un tamaño que solo se sabe al ejecutar, y esta operación aún no lo admite"));
        }
        // Una reducción se calcula una vez, salvo que quien la usa la lea justo una vez.
        let sigue = elem::por_elemento(op) || matches!(op, "Reshape" | "Flatten" | "Squeeze" | "Unsqueeze" | "Shape" | "Size" | "SequenceConstruct" | "SequenceInsert" | "Optional" | "If" | "Loop" | "Scan" | "SequenceMap");
        let ent: Vec<Option<Val>> = ent
            .into_iter()
            .map(|v| match v {
                Some(Val::T(t)) if !sigue && self.em.es_caro(&t) => Some(Val::T(self.em.fijo(&t))),
                v => v,
            })
            .collect();
        let mut o = Op { cx: self, nombre, attrs, ent, n_sal, directas, usadas };
        let antes = std::mem::replace(&mut o.cx.em.pliega, fijo);
        let r = f(&mut o);
        self.em.pliega = antes;
        let mut r = r?;
        if fijo {
            for v in &mut r {
                if let Val::T(t) = v
                    && matches!(t.f, Fuente::Vaga(..))
                    && t.n() <= dentro.saturating_mul(4).max(1 << 16)
                    && let Some(c) = self.em.prueba(t)? {
                        *t = c;
                    }
            }
        }
        Ok(r)
    }

    fn mira(&self, n: &str) -> R<Val> {
        self.ambitos.iter().rev().find_map(|a| a.get(n).cloned()).ok_or_else(|| format!("ONNX: nadie calcula `{n}`"))
    }

    /// Las dimensiones que se saben de un valor que decide su forma al ejecutar: las de `--shapes` y
    /// las que declara el fichero.
    fn declarada(&self, n: &str) -> R<Vec<Option<u64>>> {
        let dada = self.dadas.iter().find(|f| f.0 == n).map(|f| f.1.iter().map(|&d| Some(d)).collect::<Vec<_>>());
        let e = self.declaradas.get(n);
        let suya = e.and_then(|e| if let Tipo::Tensor(_, Some(f)) = &e.tipo { Some((e, f)) } else { None }).map(|(e, f)| {
            let nombre = |k: usize| e.simbolos.get(k).and_then(Option::as_ref);
            let vale = |s: &String| self.dadas.iter().find(|f| f.0 == *s && f.1.len() == 1).map(|f| f.1[0]);
            f.iter().enumerate().map(|(k, d)| d.or_else(|| nombre(k).and_then(vale))).collect::<Vec<_>>()
        });
        Ok(match (dada, suya) {
            (Some(a), Some(b)) if a.len() != b.len() || a.iter().zip(&b).any(|(a, b)| b.is_some() && a != b) => {
                return Err(format!("ONNX: --shapes da a `{n}` una forma que no es la que declara el fichero"));
            }
            (Some(a), _) | (None, Some(a)) => a,
            (None, None) => vec![],
        })
    }

    pub fn pon(&mut self, n: &str, v: Val) {
        self.ambitos.last_mut().unwrap().insert(n.into(), v);
    }

    /// Un peso. Los grandes serán parámetros, con su nombre.
    fn peso(&mut self, nombre: &str, d: &Datos) -> Tensor {
        if d.dt == Dt::Texto {
            return self.em.tensor(d.dt, d.dims.clone(), Fuente::Textos(d.textos.clone()));
        }
        let t = self.em.constante(d.dt, d.dims.clone(), d.bits.to_vec());
        if let Some(z) = t.trozo() {
            self.nombres.insert(z, format!("peso `{nombre}`"));
        }
        t
    }

    /// Convierte los nodos de un grafo en el ámbito actual.
    fn recorre(&mut self, nodos: &[Nodo], salidas: &[String], directas: &HashMap<String, usize>) -> R<()> {
        let mut usos: HashMap<&str, usize> = HashMap::new();
        for s in salidas {
            *usos.entry(s).or_default() += 1;
        }
        fn cuenta<'a>(nodos: &'a [Nodo], peso: usize, usos: &mut HashMap<&'a str, usize>) {
            for n in nodos {
                for e in &n.entradas {
                    *usos.entry(e).or_default() += peso;
                }
                for a in n.attrs.values() {
                    if let Attr::G(g) = a {
                        // Lo que lee un subgrafo se puede leer en cada vuelta.
                        cuenta(&g.nodos, 2, usos);
                        for s in &g.salidas {
                            *usos.entry(s).or_default() += 2;
                        }
                    }
                }
            }
        }
        cuenta(nodos, 1, &mut usos);
        for n in nodos {
            let ent = n.entradas.iter().map(|e| if e.is_empty() { Ok(None) } else { self.mira(e).map(Some) }).collect::<R<Vec<_>>>()?;
            let quien = if n.nombre.is_empty() { n.op.clone() } else { format!("{} ({})", n.op, n.nombre) };
            let u = |s: &String| usos.get(s.as_str()).copied().unwrap_or(0);
            let dir = n.salidas.iter().map(|s| if u(s) == 1 { directas.get(s).copied() } else { None }).collect();
            let usadas = n.salidas.iter().map(|s| !s.is_empty() && u(s) > 0).collect();
            let r = if n.dominio.is_empty() && !self.funciones.contains_key(&(String::new(), n.op.clone())) {
                let mide = if n.op == "ImageDecoder" { Some(imagen::declara(self, n)?) } else { None };
                self.aplica(&n.op, quien, mide.as_ref().unwrap_or(&n.attrs), ent, n.salidas.len(), dir, usadas)?
            } else {
                self.propia(n, ent)?
            };
            for (s, v) in n.salidas.iter().zip(r) {
                if s.is_empty() {
                    continue;
                }
                let v = match v {
                    Val::T(t) if u(s) > 0 => Val::T(self.decide(t, u(s))),
                    v => v,
                };
                self.pon(s, v);
            }
        }
        Ok(())
    }

    /// Si lo leen varios, o ya es una cuenta larga, se calcula una vez y se guarda.
    fn decide(&mut self, t: Tensor, usos: usize) -> Tensor {
        if !matches!(t.f, Fuente::Vaga(..)) || t.trozo().is_some() || t.n() == 0 {
            return t;
        }
        let larga = || t.lee_lin(if t.n() == 1 { expr::u(0) } else { expr::var(expr::Ty::U64, t.n()) }).cuesta(401) > 400;
        if (usos > 1 && !self.em.es_vista(&t)) || larga() {
            self.em.fija(&t);
        }
        t
    }

    /// Escribe `h` en `partes` trozos iguales, uno detrás de otro, cada uno en una llamada a una
    /// función nueva con su propia memoria temporal. `f` da el tensor de la parte que se le diga.
    pub fn por_partes(&mut self, h: &mut emite::Hueco, partes: u64, f: impl FnOnce(&mut Cx, expr::Ex) -> R<Tensor>) -> R<()> {
        let nombre = format!("onnx_parte_{}", self.em.numero());
        let ancho = h.n / partes;
        self.em.abre(&nombre);
        self.em.escalar("p", expr::Ty::U64);
        let p = if partes == 1 { expr::u(0) } else { self.em.var_escalar("p", expr::Ty::U64, partes) };
        self.em.salida("y", "Y", h.ty, ancho);
        let t = f(self, p)?;
        let mut s = self.em.hueco(h.ty, ancho, Some(0));
        self.em.llena(&mut s, &t);
        self.em.cierra(s);
        let c = self.em.termina(&[]);
        self.em.reparte(&c, h, partes);
        Ok(())
    }

    /// Una función definida en el propio modelo.
    fn propia(&mut self, n: &Nodo, ent: Vec<Option<Val>>) -> R<Vec<Val>> {
        let f = self.funciones.get(&(n.dominio.clone(), n.op.clone())).cloned().ok_or_else(|| {
            format!("ONNX: la operación `{}` del dominio `{}` no está admitida (solo las de `ai.onnx`)", n.op, n.dominio)
        })?;
        self.hondura += 1;
        if self.hondura > 32 {
            return Err("ONNX: funciones que se llaman entre sí sin fin".into());
        }
        let mut a = HashMap::new();
        for (k, v) in f.entradas.iter().zip(ent) {
            if let Some(v) = v {
                a.insert(k.clone(), v);
            }
        }
        let vale = |k: &str| n.attrs.get(k).or_else(|| f.defecto.get(k)).cloned();
        let nodos: Vec<Nodo> = f.nodos.iter().map(|m| {
            let mut m = m.clone();
            m.attrs = m.attrs.into_iter().filter_map(|(k, v)| match &v {
                Attr::S(s) if s.starts_with(b"\0ref:") => vale(&String::from_utf8_lossy(&s[5..])).map(|v| (k, v)),
                _ => Some((k, v)),
            }).collect();
            m.entradas = m.entradas.iter().map(|e| if f.entradas.contains(e) && !a.contains_key(e) { String::new() } else { e.clone() }).collect();
            m
        }).collect();
        // Una función no ve los nombres de quien la llama.
        let mut declara: HashMap<String, modelo::Entrada> = f.declara.iter().map(|e| (e.nombre.clone(), e.clone())).collect();
        for (dentro, fuera) in f.salidas.iter().zip(&n.salidas) {
            if let Some(e) = self.declaradas.get(fuera) {
                declara.insert(dentro.clone(), e.clone());
            }
        }
        let fuera = (std::mem::replace(&mut self.ambitos, vec![a]), std::mem::replace(&mut self.declaradas, declara));
        self.recorre(&nodos, &f.salidas, &HashMap::new())?;
        let r = f.salidas.iter().map(|s| self.mira(s)).collect();
        (self.ambitos, self.declaradas) = fuera;
        self.hondura -= 1;
        r
    }
}

/// Lo que se importa: el módulo en texto y lo que hay que saber para llamarlo.
pub struct Importado {
    pub fuente: String,
    pub notas: Vec<String>,
    /// Parámetros que son pesos: su nombre, tipo, forma y bytes.
    pub pesos: Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
    /// Lo que ha quitado `--simplify`, si se pidió.
    pub simplificado: Option<String>,
}

fn limpia(n: &str) -> String {
    n.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect()
}

/// `x:1x3x224x224,batch:1`: la forma de una entrada, o el valor de una dimensión con nombre. `auto`
/// no da ninguna: valen las del fichero.
pub fn lee_formas(s: &str) -> R<Vec<(String, Vec<u64>)>> {
    s.split(',')
        .filter(|p| !p.is_empty() && *p != "auto")
        .map(|p| {
            let (n, f) = p.rsplit_once(':').ok_or_else(|| format!("--shapes: falta `:` en `{p}`"))?;
            let f = if f.is_empty() { Ok(vec![]) } else { f.split('x').map(|d| d.parse::<u64>().map_err(|_| format!("--shapes: `{d}` no es un tamaño"))).collect() };
            Ok((n.to_string(), f?))
        })
        .collect()
}

pub fn importa(bytes: &[u8], modulo: &str, sem: &str, formas: &[(String, Vec<u64>)], simplifica: bool) -> R<Importado> {
    expr::empieza();
    let Modelo { mut grafo, opsets, funciones } = modelo::lee(bytes)?;
    if let Some(v) = opsets.get("").copied()
        && !(7..=29).contains(&v)
    {
        return Err(format!("ONNX: la versión {v} de `ai.onnx` no está admitida (de la 7 a la 29)"));
    }
    let funciones: HashMap<_, _> = funciones.into_iter().map(|f| ((f.dominio.clone(), f.nombre.clone()), Rc::new(f))).collect();
    let simplificado = simplifica.then(|| {
        let q = simplifica::simplifica(&mut grafo, Cx::nuevo(sem, opsets.clone(), funciones.clone(), formas), sem == "ieee754");
        // Lo que ha calculado no se mezcla con el programa.
        expr::empieza();
        q.resumen()
    });
    let mut cx = Cx::nuevo(sem, opsets, funciones, formas);
    declaradas(&grafo, &mut cx.declaradas);
    cx.usa_azar = azar::usa(&grafo.nodos, &cx);
    cx.em.abre("onnx_forward");
    let mut notas = vec![format!("Grafo ONNX `{}`, con las formas fijas. Parámetros, en orden:", grafo.nombre)];
    for (n, d) in &grafo.pesos {
        let t = cx.peso(n, d);
        cx.pon(n, Val::T(t));
    }
    for (i, e) in grafo.entradas.iter().filter(|e| !grafo.pesos.iter().any(|p| p.0 == e.nombre)).enumerate() {
        let v = entrada(&mut cx, i, e, formas, &mut notas)?;
        cx.pon(&e.nombre, v);
    }
    nucleo(&mut cx, &grafo, &mut notas)?;
    let azar = cx.azar.as_ref().and_then(Tensor::trozo);
    let mut pesos = Vec::new();
    let c = {
        let extra = std::mem::take(&mut cx.nombres);
        let c = cx.em.termina(&[]);
        for &z in &c.capturas {
            let t = mira_trozo(z);
            if azar == Some(z) {
                notas.push(format!("  c{z}: u64[1] (la semilla de los números al azar: con la misma salen los mismos)"));
                continue;
            }
            let b = (t.ty.bits() / 8) as usize;
            let d = t.cte.ok_or("ONNX: interno: un parámetro sin datos")?;
            let nombre = extra.get(&z).map_or_else(|| "calculado al importar".to_string(), Clone::clone);
            notas.push(format!("  c{z}: {}[{}] ({nombre})", t.ty.corto(), t.n));
            pesos.push((format!("c{z}"), nombre_safetensors(t.ty), vec![t.n], d.iter().flat_map(|x| x.to_le_bytes()[..b].to_vec()).collect()));
        }
        c
    };
    debug_assert_eq!(c.nombre, "onnx_forward");
    let fuente = format!("module {modulo} v1\n\n{}", cx.em.hechas.join("\n"));
    if sem == "ieee754" && fuente.contains("fold<+, f") {
        notas.push("Las sumas largas van en orden. Con `--contract=reassoc`, los productos y las convoluciones tardan mucho menos y puede cambiar el redondeo.".into());
    }
    notas.extend(simplificado.clone());
    Ok(Importado { fuente, notas, pesos, simplificado })
}

/// Los pesos en un fichero safetensors, con los nombres de los parámetros.
pub fn safetensors(pesos: &[(String, &'static str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let mut cab = String::from("{");
    let mut a = 0;
    for (n, t, f, b) in pesos {
        if a > 0 {
            cab.push(',');
        }
        let z = a + b.len();
        cab.push_str(&format!("\"{n}\":{{\"dtype\":\"{t}\",\"shape\":{f:?},\"data_offsets\":[{a},{z}]}}"));
        a = z;
    }
    cab.push('}');
    // Los datos empiezan en un múltiplo de 8.
    while cab.len() % 8 != 0 {
        cab.push(' ');
    }
    let mut r = (cab.len() as u64).to_le_bytes().to_vec();
    r.extend_from_slice(cab.as_bytes());
    pesos.iter().for_each(|p| r.extend_from_slice(&p.3));
    r
}

fn nombre_safetensors(t: expr::Ty) -> &'static str {
    use expr::Ty::*;
    match t {
        Bool => "BOOL",
        F16 => "F16",
        F32 => "F32",
        F64 => "F64",
        I8 => "I8",
        I16 => "I16",
        I32 => "I32",
        I64 => "I64",
        U8 => "U8",
        U16 => "U16",
        U32 => "U32",
        U64 => "U64",
    }
}

/// Las formas que declaran un grafo y los que tiene dentro.
fn declaradas(g: &Grafo, a: &mut HashMap<String, modelo::Entrada>) {
    a.extend(g.declara.iter().map(|e| (e.nombre.clone(), e.clone())));
    for x in g.nodos.iter().flat_map(|n| n.attrs.values()) {
        if let Attr::G(g) = x {
            declaradas(g, a);
        }
    }
}

fn entrada(cx: &mut Cx, i: usize, e: &modelo::Entrada, formas: &[(String, Vec<u64>)], notas: &mut Vec<String>) -> R<Val> {
    let n = &e.nombre;
    let Tipo::Tensor(dt, forma) = &e.tipo else {
        return Err(format!("ONNX: la entrada `{n}` no es un tensor: las secuencias y los opcionales solo se admiten dentro del grafo"));
    };
    let dt = dt.ok_or_else(|| format!("ONNX: la entrada `{n}` no dice de qué tipo es"))?;
    let dada = formas.iter().find(|f| f.0 == *n).map(|f| f.1.clone());
    let forma = match (dada, forma) {
        (Some(d), Some(f)) if f.len() != d.len() || f.iter().zip(&d).any(|(a, b)| a.is_some_and(|a| a != *b)) => {
            return Err(format!("ONNX: --shapes da a `{n}` la forma {d:?}, que no es la que declara el fichero"));
        }
        (Some(d), _) => d,
        (None, None) => return Err(format!("ONNX: la entrada `{n}` no declara su forma; dásela con --shapes={n}:AxBxC")),
        (None, Some(f)) => f
            .iter()
            .enumerate()
            .map(|(k, d)| {
                let s = e.simbolos.get(k).cloned().flatten();
                d.or_else(|| s.as_ref().and_then(|s| formas.iter().find(|f| f.0 == *s && f.1.len() == 1).map(|f| f.1[0]))).ok_or_else(|| match s {
                    Some(s) => format!("ONNX: la dimensión `{s}` de la entrada `{n}` no tiene tamaño; dáselo con --shapes={s}:N"),
                    None => format!("ONNX: la dimensión {k} de la entrada `{n}` no tiene tamaño; da su forma con --shapes={n}:AxBxC"),
                })
            })
            .collect::<R<Vec<_>>>()?,
    };
    let k = modelo::elementos(&forma)?;
    if dt == Dt::Texto {
        return Err(format!("ONNX: la entrada `{n}` es de textos, y todavía no se admiten"));
    }
    let p = format!("in_{i}_{}", limpia(n));
    notas.push(format!("  {p}: `{n}`, {} {forma:?}", dt.nombre()));
    let z = cx.em.entrada(&p, &format!("IN{i}"), ty_guarda(dt), k);
    Ok(Val::T(cx.em.tensor(dt, forma, Fuente::Trozo(z))))
}

/// Convierte los nodos y escribe cada salida.
fn nucleo(cx: &mut Cx, g: &Grafo, notas: &mut Vec<String>) -> R<()> {
    let mut tam: Vec<expr::Ex> = Vec::new();
    // Las salidas que ya están enteras en una memoria nuestra.
    let mut hechas: Vec<(usize, u32, Tensor)> = Vec::new();
    if g.salidas.is_empty() {
        return Err("grafo ONNX sin salida".into());
    }
    cx.recorre(&g.nodos, &g.salidas, &HashMap::new())?;
    for (k, s) in g.salidas.iter().enumerate() {
        let v = cx.mira(s)?;
        let mut hojas = Vec::new();
        fn abre(v: Val, n: String, out: &mut Vec<(String, Tensor)>) -> R<()> {
            match v {
                Val::T(t) => out.push((n, t)),
                Val::Sec(v) => {
                    for (i, v) in v.into_iter().enumerate() {
                        abre(v, format!("{n}[{i}]"), out)?;
                    }
                }
                Val::Opt(Some(v)) => abre(*v, n, out)?,
                Val::Opt(None) => return Err(format!("ONNX: la salida `{n}` es un opcional vacío")),
            }
            Ok(())
        }
        abre(v, s.clone(), &mut hojas)?;
        for (j, (n, t)) in hojas.into_iter().enumerate() {
            let p = format!("out_{k}{}_{}", if j > 0 { format!("_{j}") } else { String::new() }, limpia(s));
            if let Fuente::Textos(v) = &t.f {
                // Todos seguidos, y dónde acaba cada uno.
                let fin: Vec<u64> = v.iter().scan(0, |a, x| {
                    *a += x.len() as u64;
                    Some(*a)
                }).collect();
                let todos: Vec<u64> = v.concat().into_iter().map(u64::from).collect();
                notas.push(format!("  {p}, {p}_fin: salida `{n}`, string {:?}: los textos seguidos, en UTF-8, y dónde acaba cada uno", t.forma));
                for (p, r, dt, b) in [(p.clone(), format!("OUT{k}_{j}"), Dt::U8, todos), (format!("{p}_fin"), format!("OUT{k}_{j}F"), Dt::U64, fin)] {
                    let t = cx.em.constante(dt, vec![b.len() as u64], b);
                    cx.em.salida(&p, &r, ty_guarda(dt), t.n());
                    let i = cx.em.f().salidas.len() - 1;
                    let mut h = cx.em.hueco(ty_guarda(dt), t.n(), Some(i));
                    cx.em.llena(&mut h, &t);
                    cx.em.cierra(h);
                }
                continue;
            }
            let ty = ty_guarda(t.dt);
            cx.em.salida(&p, &format!("OUT{k}_{j}"), ty, t.n());
            let i = cx.em.f().salidas.len() - 1;
            if let Some(z) = t.trozo().filter(|_| !t.es_cte()) {
                hechas.push((i, z, t.clone()));
            } else {
                escribe(cx, i, &t);
            }
            let mas = t.var.map_or_else(String::new, |v| {
                let i = tam.iter().position(|x| *x == v.valor).unwrap_or(tam.len());
                if i == tam.len() {
                    tam.push(v.valor);
                }
                format!("; de la dimensión {} valen los `n_salidas[{i}]` primeros", v.dim)
            });
            notas.push(format!("  {p}: salida `{n}`, {} {:?}{mas}", t.dt.nombre(), t.forma));
        }
    }
    for (n, mide) in std::mem::take(&mut cx.imagenes) {
        let i = tam.len();
        tam.extend(mide);
        notas.push(format!("  n_salidas[{i}] y n_salidas[{}]: alto y ancho de la imagen `{n}`, o 0 y 0 si no se pudo abrir. Si no son los del modelo, la imagen queda a cero", i + 1));
    }
    if !tam.is_empty() {
        // Cuántos hay de verdad en las dimensiones que no se saben hasta ejecutar.
        let n = tam.len() as u64;
        cx.em.salida("n_salidas", "OUTN", expr::Ty::U64, n);
        let i = cx.em.f().salidas.len() - 1;
        let h = cx.em.hueco(expr::Ty::U64, n, Some(i));
        let (mut hs, ()) = cx.em.guion(vec![h], |g, m| {
            for (i, &v) in tam.iter().enumerate() {
                g.pon(m[0], expr::u(i as u64), v);
            }
        });
        cx.em.cierra(hs.pop().unwrap());
        notas.push(format!("  n_salidas: tamaños que solo se saben al ejecutar, uint64 [{n}]"));
    }
    // Ya no queda nada más que las lea: si solo son salida, se calculan directamente allí.
    let veces = |z| hechas.iter().filter(|h| h.1 == z).count();
    for (i, z, t) in &hechas {
        if veces(*z) > 1 || !cx.em.adopta(*i, *z) {
            escribe(cx, *i, t);
        }
    }
    Ok(())
}

fn escribe(cx: &mut Cx, i: usize, t: &Tensor) {
    let mut h = cx.em.hueco(ty_guarda(t.dt), t.n(), Some(i));
    cx.em.llena(&mut h, t);
    cx.em.cierra(h);
}
