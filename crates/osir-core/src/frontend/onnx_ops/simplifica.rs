//! `--simplify`: quita de un grafo lo que no aporta nada, antes de convertirlo.
//!
//! - Nodos repetidos: la misma operación con las mismas entradas.
//! - Canales que valen siempre lo mismo (los de una convolución con todos los pesos a cero, y lo que
//!   sale de ellos): su aportación pasa al sesgo de quien los lee.
//! - Canales que no lee nadie, porque quien los recibe los multiplica por cero.
//! - Tensores enteros que valen siempre lo mismo, y los nodos que se quedan sin uso.
//!
//! Decide por la forma del grafo y por los pesos, nunca por los nombres. Lo que no entiende (otras
//! operaciones, subgrafos, tensores que no son `f32`) se queda como está, y ata los canales de lo que
//! lee y escribe. Supone que dentro de la red no hay infinitos ni NaN: cero por infinito es NaN, y al
//! quitar el canal deja de aparecer. Con `ieee754` solo mueve ceros, que no cambian ninguna suma; con
//! los demás contratos, también constantes, y entonces puede cambiar el redondeo.

use super::modelo::{Attr, Datos, Dt, Grafo, Nodo};
use super::{Cx, Val, elem};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Lo que se ha quitado.
#[derive(Default)]
pub struct Quitado {
    pub canales: usize,
    pub nodos: usize,
    pub repetidos: usize,
    /// Los tensores que valían siempre lo mismo, por el nombre de quien los calculaba.
    pub iguales: Vec<String>,
    /// Números guardados en pesos, antes y después.
    pub pesos: (u64, u64),
}

impl Quitado {
    pub fn nada(&self) -> bool {
        self.canales == 0 && self.nodos == 0 && self.repetidos == 0 && self.iguales.is_empty()
    }

    /// Una línea para quien importa.
    pub fn resumen(&self) -> String {
        if self.nada() {
            return "Simplificado: no había nada que quitar.".into();
        }
        let (a, b) = self.pesos;
        let de = |n: usize, que: &str, fin: &str| format!("{n} {que}{}", if n == 1 { "" } else { fin });
        let mut s = format!("Simplificado: fuera {} y {} ({}). Los pesos pasan de {a} a {b} números.", de(self.canales, "canal", "es"), de(self.nodos, "nodo", "s"), de(self.repetidos, "repetido", "s"));
        if !self.iguales.is_empty() {
            let v = &self.iguales[..self.iguales.len().min(8)];
            let mas = if v.len() < self.iguales.len() { ", …" } else { "" };
            s += &format!(" Valían siempre lo mismo: {}{mas}.", v.join(", "));
        }
        s
    }
}

/// Qué se sabe de un tensor de `f32` con los canales en la dimensión 1.
#[derive(Clone)]
struct Info {
    rango: usize,
    /// Dos tensores con el mismo número tienen el mismo lote.
    lote: u32,
    /// Y con este, los mismos tamaños desde la dimensión 2.
    esp: u32,
    /// Si todos esos tamaños son 1.
    uno: bool,
    /// Por canal, su valor si es el mismo en todo el tensor.
    fijo: Vec<Option<f32>>,
}

/// Qué hace un nodo con los canales.
#[derive(Clone, Copy, PartialEq)]
enum Papel {
    /// Un producto de todos con todos. Con `true`, traspuesto.
    Producto(bool),
    /// Cada canal sale del suyo.
    PorCanal,
    /// Un canal detrás de otro.
    Junta,
    /// No se sabe: sus canales no se tocan.
    Otro,
}

fn entero(n: &Nodo, k: &str, d: i64) -> i64 {
    if let Some(Attr::I(x)) = n.attrs.get(k) { *x } else { d }
}

fn enteros(n: &Nodo, k: &str) -> Vec<i64> {
    if let Some(Attr::Is(v)) = n.attrs.get(k) { v.clone() } else { vec![] }
}

fn texto(n: &Nodo, k: &str, d: &str) -> String {
    if let Some(Attr::S(s)) = n.attrs.get(k) { String::from_utf8_lossy(s).into_owned() } else { d.into() }
}

fn f32s(d: &Datos) -> impl Iterator<Item = f32> + '_ {
    d.bits.iter().map(|&b| f32::from_bits(b as u32))
}

fn de_f32(dims: Vec<u64>, v: impl IntoIterator<Item = f32>) -> Datos {
    Datos { dt: Dt::F32, dims, bits: Rc::new(v.into_iter().map(|x| u64::from(x.to_bits())).collect()), textos: Rc::default() }
}

/// Se queda con los índices marcados de un eje.
fn corta(d: &Datos, eje: usize, si: &[bool]) -> Datos {
    let dentro = d.dims[eje + 1..].iter().product::<u64>() as usize;
    let mut dims = d.dims.clone();
    dims[eje] = si.iter().filter(|x| **x).count() as u64;
    let bits = d.bits.chunks_exact(dentro.max(1)).enumerate().filter(|(i, _)| si[i % si.len()]).flat_map(|(_, c)| c.iter().copied()).collect();
    Datos { dt: d.dt, dims, bits: Rc::new(bits), textos: Rc::default() }
}

/// El eje de los canales de un peso que se repite sobre un tensor de `rango` dimensiones.
fn eje_canal(d: &Datos, rango: usize) -> Option<usize> {
    (d.dims.len() + 1).checked_sub(rango)
}

/// Operaciones elemento a elemento que toman `f32` y dan `f32`.
fn pasa(op: &str) -> bool {
    elem::por_elemento(op)
        && !matches!(
            op,
            "Equal" | "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" | "IsInf" | "IsNaN" | "Where" | "Cast" | "CastLike" | "BitCast" | "Not" | "And" | "Or" | "Xor" | "BitwiseNot" | "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" | "BitShift"
        )
}

/// Por qué nombre se conoce a un nodo: su primera salida.
fn suyo(n: &Nodo) -> Option<&String> {
    n.salidas.iter().find(|s| !s.is_empty())
}

fn al_azar(op: &str) -> bool {
    op.starts_with("Random") || matches!(op, "Bernoulli" | "Multinomial" | "Dropout")
}

struct Paso<'a> {
    g: &'a mut Grafo,
    /// Para calcular constantes con las mismas cuentas que hará el programa.
    cx: Cx,
    /// Con `ieee754` no se cambia el orden de ninguna suma.
    exacto: bool,
    ctes: HashMap<String, Datos>,
    /// Nombres que se ven desde fuera del grafo o desde un subgrafo.
    atados: HashSet<String>,
    nombres: HashSet<String>,
    /// Los nodos que ya no usaba nadie: no son cosa nuestra.
    sobraban: HashSet<String>,
    numero: u32,
    formas: HashMap<String, u32>,
    /// Los pesos nuevos que han salido de cada uno.
    hechos: HashMap<String, Vec<String>>,
    q: Quitado,
}

/// Simplifica el grafo principal. `cx` es solo para calcular constantes.
pub fn simplifica(g: &mut Grafo, cx: Cx, exacto: bool) -> Quitado {
    fn dentro(g: &Grafo, a: &mut HashSet<String>) {
        for n in &g.nodos {
            a.extend(n.entradas.iter().cloned());
            subgrafos(n, a);
        }
        a.extend(g.salidas.iter().cloned());
    }
    fn subgrafos(n: &Nodo, a: &mut HashSet<String>) {
        for x in n.attrs.values() {
            if let Attr::G(g) = x {
                dentro(g, a);
            }
        }
    }
    let mut atados: HashSet<String> = g.salidas.iter().cloned().chain(g.entradas.iter().map(|e| e.nombre.clone())).collect();
    g.nodos.iter().for_each(|n| subgrafos(n, &mut atados));
    let nombres = g.pesos.iter().map(|p| p.0.clone()).chain(g.nodos.iter().flat_map(|n| n.salidas.clone())).chain(atados.iter().cloned()).collect();
    let ctes = g.pesos.iter().cloned().collect();
    let mut p = Paso { g, cx, exacto, ctes, atados, nombres, sobraban: HashSet::new(), numero: 0, formas: HashMap::new(), hechos: HashMap::new(), q: Quitado::default() };
    p.cx.em.abre("constantes");
    p.sobraban = p.sin_uso().into_iter().collect();
    p.q.pesos.0 = p.cuenta_pesos();
    p.constantes();
    p.repetidos();
    loop {
        let (info, papel) = p.mira();
        if p.iguales(&info) {
            continue;
        }
        if !p.canales(&info, &papel) {
            break;
        }
    }
    p.limpia_pesos();
    p.q.pesos.1 = p.cuenta_pesos();
    p.q
}

impl Paso<'_> {
    fn nuevo(&mut self) -> u32 {
        self.numero += 1;
        self.numero
    }

    /// Un número por forma: el mismo si se llega a ella de la misma manera.
    fn forma(&mut self, k: String) -> u32 {
        let n = self.nuevo();
        *self.formas.entry(k).or_insert(n)
    }

    /// Un peso nuevo, hecho de otro. Si ya se había hecho uno igual del mismo, vale ese.
    fn peso(&mut self, de: &str, d: Datos) -> String {
        let hechos = self.hechos.entry(de.to_string()).or_default();
        if let Some(n) = hechos.iter().find(|n| self.ctes.get(*n).is_some_and(|x| x.dt == d.dt && x.dims == d.dims && x.bits == d.bits)) {
            return n.clone();
        }
        let n = loop {
            let k = self.nuevo();
            let n = format!("{de}:{k}");
            if self.nombres.insert(n.clone()) {
                break n;
            }
        };
        self.hechos.entry(de.to_string()).or_default().push(n.clone());
        self.ctes.insert(n.clone(), d.clone());
        self.g.pesos.push((n.clone(), d));
        n
    }

    fn cte(&self, n: &Nodo, i: usize) -> Option<&Datos> {
        n.entradas.get(i).and_then(|e| self.ctes.get(e))
    }

    fn falta(n: &Nodo, i: usize) -> bool {
        n.entradas.get(i).is_none_or(String::is_empty)
    }

    fn usados(&self) -> HashSet<&str> {
        self.g.nodos.iter().flat_map(|n| &n.entradas).chain(&self.atados).map(String::as_str).collect()
    }

    fn cuenta_pesos(&self) -> u64 {
        let u = self.usados();
        let de = |n: &Nodo| if let Some(Attr::T(d)) = n.attrs.get("value").filter(|_| n.op == "Constant" && suyo(n).is_some_and(|s| u.contains(s.as_str()))) { d.bits.len() as u64 } else { 0 };
        self.g.pesos.iter().filter(|p| u.contains(p.0.as_str())).map(|p| p.1.bits.len() as u64).sum::<u64>() + self.g.nodos.iter().map(de).sum::<u64>()
    }

    /// Quita los pesos que no lee nadie. Los que además son entradas se quedan: sin su valor habría que
    /// pasarlos.
    fn limpia_pesos(&mut self) {
        let u: HashSet<String> = self.usados().into_iter().map(String::from).collect();
        self.g.pesos.retain(|p| u.contains(&p.0));
    }

    fn sin_uso(&self) -> Vec<String> {
        let u = self.usados();
        self.g.nodos.iter().filter(|n| n.salidas.iter().all(|s| !u.contains(s.as_str()))).filter_map(|n| suyo(n).cloned()).collect()
    }

    /// Quita los nodos que han dejado de usarse. Los que solo guardaban o preparaban un peso no se
    /// cuentan: no ahorran nada al ejecutar.
    fn muertos(&mut self) {
        loop {
            let v: HashSet<String> = self.sin_uso().into_iter().filter(|s| !self.sobraban.contains(s)).collect();
            let (antes, mut cuentan) = (self.g.nodos.len(), 0);
            self.g.nodos.retain(|n| {
                let fuera = !al_azar(&n.op) && suyo(n).is_some_and(|s| v.contains(s));
                cuentan += usize::from(fuera && !suyo(n).is_some_and(|s| self.ctes.contains_key(s)));
                !fuera
            });
            if self.g.nodos.len() == antes {
                return;
            }
            self.q.nodos += cuentan;
        }
    }

    // ----- Constantes ---------------------------------------------------------------------------

    /// Lo que da una operación con estas constantes, con las cuentas del propio importador.
    fn calcula(&mut self, n: &Nodo, ent: Vec<Option<Datos>>) -> Option<Datos> {
        if ent.iter().flatten().any(|d| d.dt == Dt::Texto) {
            return None;
        }
        let ent = ent.into_iter().map(|d| d.map(|d| Val::T(self.cx.em.constante(d.dt, d.dims, d.bits.to_vec())))).collect();
        let v = self.cx.aplica(&n.op, n.op.clone(), &n.attrs, ent, 1, vec![None], vec![true]).ok()?;
        let Some(Val::T(t)) = v.into_iter().next() else { return None };
        let t = if t.bits().is_some() { t } else { self.cx.em.prueba(&t).ok()?? };
        // Los enteros de menos de un byte no se guardan igual fuera que dentro.
        (!matches!(t.dt, Dt::Texto | Dt::I4 | Dt::I2)).then_some(())?;
        Some(Datos { dt: t.dt, dims: t.forma.to_vec(), bits: t.bits()?, textos: Rc::default() })
    }

    /// Los nodos `Constant`, y lo que solo depende de constantes.
    fn constantes(&mut self) {
        for i in 0..self.g.nodos.len() {
            let n = self.g.nodos[i].clone();
            let vale = n.op == "Constant"
                || !n.entradas.is_empty() && (elem::por_elemento(&n.op) || matches!(n.op.as_str(), "Reshape" | "Unsqueeze" | "Squeeze" | "Transpose" | "Flatten" | "Concat" | "Slice" | "Gather" | "Expand"));
            if !n.dominio.is_empty() || n.salidas.len() != 1 || !vale {
                continue;
            }
            let ent: Option<Vec<_>> = n.entradas.iter().map(|e| if e.is_empty() { Some(None) } else { self.ctes.get(e).cloned().map(Some) }).collect();
            let Some(ent) = ent else { continue };
            if ent.iter().flatten().map(|d| d.bits.len()).sum::<usize>() > 1 << 22 {
                continue;
            }
            let d = match n.attrs.values().next() {
                Some(Attr::T(d)) if n.op == "Constant" => Some(d.clone()),
                _ => self.calcula(&n, ent),
            };
            if let Some(d) = d {
                self.ctes.insert(n.salidas[0].clone(), d);
            }
        }
    }

    // ----- Repetidos ----------------------------------------------------------------------------

    fn repetidos(&mut self) {
        let mut vistos: HashMap<String, Vec<String>> = HashMap::new();
        let mut otro: HashMap<String, String> = HashMap::new();
        let mut fuera = HashSet::new();
        for (i, n) in self.g.nodos.iter_mut().enumerate() {
            for e in &mut n.entradas {
                if let Some(x) = otro.get(e) {
                    *e = x.clone();
                }
            }
            let grande = |a: &Attr| matches!(a, Attr::G(_)) || matches!(a, Attr::T(d) if d.bits.len() > 64);
            if !n.dominio.is_empty() || n.op == "Constant" || al_azar(&n.op) || self.cx.funciones.contains_key(&(String::new(), n.op.clone())) || n.attrs.values().any(grande) {
                continue;
            }
            let huecos: Vec<bool> = n.salidas.iter().map(String::is_empty).collect();
            let k = format!("{:?}", (&n.op, &n.entradas, &n.attrs, huecos));
            match vistos.get(&k) {
                Some(v) if n.salidas.iter().all(|s| !self.atados.contains(s)) => {
                    otro.extend(n.salidas.iter().cloned().zip(v.iter().cloned()).filter(|p| !p.0.is_empty()));
                    fuera.insert(i);
                }
                Some(_) => {}
                None => {
                    vistos.insert(k, n.salidas.clone());
                }
            }
        }
        let mut i = 0;
        self.g.nodos.retain(|_| {
            i += 1;
            !fuera.contains(&(i - 1))
        });
        self.q.repetidos += fuera.len();
        self.q.nodos += fuera.len();
    }

    // ----- Qué hay en cada canal ----------------------------------------------------------------

    /// Recorre el grafo hacia delante: qué se sabe de cada tensor y qué hace cada nodo.
    fn mira(&mut self) -> (HashMap<String, Info>, Vec<Papel>) {
        let mut info: HashMap<String, Info> = HashMap::new();
        let mut papel = Vec::with_capacity(self.g.nodos.len());
        for i in 0..self.g.nodos.len() {
            let n = self.g.nodos[i].clone();
            let r = if !n.dominio.is_empty() || self.cx.funciones.contains_key(&(String::new(), n.op.clone())) || n.salidas.iter().filter(|s| !s.is_empty()).count() != 1 || n.salidas[0].is_empty() || self.ctes.contains_key(&n.salidas[0]) {
                None
            } else {
                match n.op.as_str() {
                    "Conv" | "ConvTranspose" => self.producto(&n, &mut info),
                    "BatchNormalization" => self.normaliza(&n, &info).map(|x| (x, Papel::PorCanal)),
                    "Concat" => self.junta(&n, &info).map(|x| (x, Papel::Junta)),
                    op if pasa(op) => self.elemento(&n, &info).map(|x| (x, Papel::PorCanal)),
                    _ => self.agrupa(&n, &info).map(|x| (x, Papel::PorCanal)),
                }
            };
            papel.push(match r {
                Some((x, p)) => {
                    info.insert(n.salidas[0].clone(), x);
                    p
                }
                None => Papel::Otro,
            });
        }
        (info, papel)
    }

    /// Si al borde se le añaden ceros: ahí un valor constante deja de serlo.
    fn borde(n: &Nodo) -> bool {
        n.op == "ConvTranspose" || enteros(n, "pads").iter().any(|&p| p != 0) || !matches!(texto(n, "auto_pad", "NOTSET").as_str(), "" | "NOTSET" | "VALID")
    }

    /// Si la aportación de un valor constante puede pasar al sesgo.
    fn absorbe(&self, v: Option<f32>, borde: bool) -> bool {
        v.is_some_and(|v| v == 0.0 || !borde && !self.exacto)
    }

    /// Por salida y entrada de una convolución, si algún peso las une y cuánto suman.
    fn enlaces(w: &Datos, traspuesta: bool) -> (Vec<bool>, Vec<f64>) {
        let (a, b) = (w.dims[0] as usize, w.dims[1] as usize);
        let nucleo = w.dims[2..].iter().product::<u64>() as usize;
        let (mut si, mut suma) = (vec![false; a * b], vec![0.0; a * b]);
        for (k, c) in w.bits.chunks_exact(nucleo.max(1)).enumerate() {
            let k = if traspuesta { k % b * a + k / b } else { k };
            for &x in c {
                let x = f32::from_bits(x as u32);
                si[k] |= x != 0.0;
                suma[k] += f64::from(x);
            }
        }
        (si, suma)
    }

    fn producto(&mut self, n: &Nodo, info: &mut HashMap<String, Info>) -> Option<(Info, Papel)> {
        let w = self.cte(n, 1)?.clone();
        let rango = w.dims.len();
        if w.dt != Dt::F32 || rango < 3 || w.bits.is_empty() || self.ctes.contains_key(&n.entradas[0]) {
            return None;
        }
        let b = if Self::falta(n, 2) { None } else { Some(self.cte(n, 2)?.clone()) };
        // Cero por un peso infinito no es cero.
        if f32s(&w).chain(b.iter().flat_map(f32s)).any(|x| !x.is_finite()) {
            return None;
        }
        let g = usize::try_from(entero(n, "group", 1)).ok().filter(|&g| g > 0)?;
        let tras = n.op == "ConvTranspose";
        let (d0, d1) = (w.dims[0] as usize, w.dims[1] as usize);
        if d0 % g != 0 || tras && g != 1 {
            return None;
        }
        let (sale, entra) = if tras { (d1, d0) } else { (d0, d1 * g) };
        if b.as_ref().is_some_and(|b| b.dt != Dt::F32 || b.bits.len() != sale) {
            return None;
        }
        if !info.contains_key(&n.entradas[0]) {
            let (lote, esp) = (self.nuevo(), self.nuevo());
            info.insert(n.entradas[0].clone(), Info { rango, lote, esp, uno: false, fijo: vec![None; entra] });
        }
        let x = info[&n.entradas[0]].clone();
        if x.rango != rango || x.fijo.len() != entra {
            return None;
        }
        let (si, suma) = Self::enlaces(&w, tras);
        let borde = Self::borde(n);
        let sesgo: Vec<f32> = b.as_ref().map_or_else(|| vec![0.0; sale], |b| f32s(b).collect());
        let por = si.len() / sale;
        let fijo = (0..sale)
            .map(|c| {
                let desde = c / (sale / g) * por;
                let mut t = f64::from(sesgo[c]);
                for j in (0..por).filter(|j| si[c * por + j]) {
                    let v = x.fijo[desde + j];
                    if !self.absorbe(v, borde) {
                        return None;
                    }
                    t += f64::from(v?) * suma[c * por + j];
                }
                Some(t as f32).filter(|t| t.is_finite())
            })
            .collect();
        // Mismo tamaño que la entrada, o el que dé esta forma de moverse por ella.
        let (s, d, p) = (enteros(n, "strides"), enteros(n, "dilations"), enteros(n, "pads"));
        let modo = texto(n, "auto_pad", "NOTSET");
        let q = rango - 2;
        let mismo = !tras
            && s.iter().all(|&s| s == 1)
            && (modo.starts_with("SAME")
                || (0..q).all(|i| {
                    let p = if modo == "VALID" || p.len() != 2 * q { 0 } else { p[i].saturating_add(p[i + q]) };
                    p == (w.dims[2 + i] as i64 - 1).saturating_mul(d.get(i).copied().unwrap_or(1))
                }));
        let esp = if mismo { x.esp } else { self.forma(format!("{} {:?} {:?} {:?}", x.esp, n.op, &w.dims[2..], n.attrs.iter().filter(|a| a.0 != "group").collect::<Vec<_>>())) };
        let papel = match (g, tras) {
            (1, _) => Papel::Producto(tras),
            _ if d1 == 1 && d0 == g => Papel::PorCanal,
            _ => Papel::Otro,
        };
        Some((Info { rango, lote: x.lote, esp, uno: x.uno && mismo, fijo }, papel))
    }

    /// Las constantes de un canal de `sabidos` canales, para calcular solo esos.
    fn elige(d: &Datos, rango: usize, sabidos: &[usize]) -> Option<Datos> {
        if d.bits.len() == 1 {
            return Some(Datos { dims: vec![], ..d.clone() });
        }
        let e = eje_canal(d, rango)?;
        (d.dims.iter().enumerate().all(|(i, &x)| i == e || x == 1)).then(|| Datos { dt: d.dt, dims: vec![sabidos.len() as u64], bits: Rc::new(sabidos.iter().map(|&c| d.bits[c]).collect()), textos: Rc::default() })
    }

    fn elemento(&mut self, n: &Nodo, info: &HashMap<String, Info>) -> Option<Info> {
        let mut xs = Vec::new();
        for e in n.entradas.iter().filter(|e| !e.is_empty() && !self.ctes.contains_key(*e)) {
            xs.push(info.get(e)?);
        }
        let rango = xs.first()?.rango;
        let c = xs.iter().map(|x| x.fijo.len()).max()?;
        if xs.iter().any(|x| x.rango != rango || x.fijo.len() != c && x.fijo.len() != 1) {
            return None;
        }
        // Un peso se puede repetir sobre los datos, pero no al revés en el lote ni en los canales.
        let mut ensancha = false;
        for d in n.entradas.iter().filter_map(|e| self.ctes.get(e)) {
            if d.dt == Dt::Texto || d.dims.len() > rango || d.bits.is_empty() {
                return None;
            }
            let desde = rango - d.dims.len();
            for (i, &x) in d.dims.iter().enumerate().filter(|x| *x.1 != 1) {
                match i + desde {
                    0 => return None,
                    1 if x as usize != c => return None,
                    1 => {}
                    _ => ensancha = true,
                }
            }
        }
        let lote = if xs.iter().all(|x| x.lote == xs[0].lote) { xs[0].lote } else { self.nuevo() };
        let grandes: Vec<_> = xs.iter().filter(|x| !x.uno).collect();
        let (esp, uno) = match grandes.first() {
            None if !ensancha => (xs[0].esp, true),
            Some(g) if !ensancha && grandes.iter().all(|x| x.esp == g.esp) => (g.esp, false),
            _ => (self.nuevo(), false),
        };
        // Los canales en que se sabe todo lo que entra.
        let vale = |x: &Info, c: usize| x.fijo[if x.fijo.len() == 1 { 0 } else { c }];
        let sabidos: Vec<usize> = (0..c).filter(|&c| xs.iter().all(|x| vale(x, c).is_some())).collect();
        let mut fijo = vec![None; c];
        if !sabidos.is_empty() {
            let ent: Option<Vec<_>> = n
                .entradas
                .iter()
                .map(|e| match (e.is_empty(), self.ctes.get(e)) {
                    (true, _) => Some(None),
                    (_, Some(d)) => Self::elige(d, rango, &sabidos).map(Some),
                    _ => Some(Some(de_f32(vec![sabidos.len() as u64], sabidos.iter().map(|&c| vale(&info[e], c).unwrap_or_default())))),
                })
                .collect();
            if let Some(d) = ent.and_then(|ent| self.calcula(n, ent))
                && d.dt == Dt::F32
                && d.bits.len() == sabidos.len()
            {
                for (&c, v) in sabidos.iter().zip(f32s(&d)) {
                    fijo[c] = Some(v).filter(|v| v.is_finite());
                }
            }
        }
        // Cero por lo que sea es cero.
        if n.op == "Mul" {
            let nulo = |e: &String, c: usize| match self.ctes.get(e) {
                Some(d) => Self::elige(d, rango, &[c]).is_some_and(|d| d.dt == Dt::F32 && f32s(&d).all(|x| x == 0.0)),
                None => vale(&info[e], c) == Some(0.0),
            };
            for (c, f) in fijo.iter_mut().enumerate().filter(|x| x.1.is_none()) {
                if n.entradas.iter().any(|e| nulo(e, c)) {
                    *f = Some(0.0);
                }
            }
        }
        Some(Info { rango, lote, esp, uno, fijo })
    }

    fn normaliza(&mut self, n: &Nodo, info: &HashMap<String, Info>) -> Option<Info> {
        let x = info.get(n.entradas.first()?)?;
        let c = x.fijo.len();
        let p: Vec<Datos> = (1..5).map(|i| self.cte(n, i).filter(|d| d.dt == Dt::F32 && d.dims.len() == 1 && d.bits.len() == c).cloned()).collect::<Option<_>>()?;
        if entero(n, "training_mode", 0) != 0 {
            return None;
        }
        // Con escala cero no importa lo que entre.
        let entra: Vec<Option<f32>> = x.fijo.iter().zip(f32s(&p[0])).map(|(&v, e)| v.or((e == 0.0).then_some(0.0))).collect();
        let si: Vec<bool> = entra.iter().map(Option::is_some).collect();
        let mut fijo = vec![None; c];
        if si.contains(&true) {
            let v: Vec<f32> = entra.into_iter().flatten().collect();
            let mut ent = vec![Some(de_f32(vec![1, v.len() as u64], v))];
            ent.extend(p.iter().map(|d| Some(corta(d, 0, &si))));
            if let Some(d) = self.calcula(n, ent).filter(|d| d.dt == Dt::F32) {
                for (f, v) in fijo.iter_mut().zip(&si).filter(|x| *x.1).map(|x| x.0).zip(f32s(&d)) {
                    *f = Some(v).filter(|v| v.is_finite());
                }
            }
        }
        Some(Info { fijo, ..x.clone() })
    }

    fn junta(&mut self, n: &Nodo, info: &HashMap<String, Info>) -> Option<Info> {
        let xs: Vec<&Info> = n.entradas.iter().map(|e| if self.ctes.contains_key(e) { None } else { info.get(e) }).collect::<Option<_>>()?;
        let x = xs.first()?;
        let eje = entero(n, "axis", 1);
        if xs.iter().any(|y| y.rango != x.rango) || eje != 1 && eje != 1 - x.rango as i64 {
            return None;
        }
        // Lo que no se junta tiene que medir igual en todos.
        let y = xs.iter().find(|y| y.uno).unwrap_or(x);
        Some(Info { fijo: xs.iter().flat_map(|x| x.fijo.iter().copied()).collect(), ..(*y).clone() })
    }

    /// Medias, máximos y cambios de tamaño: cada canal por su lado, mezclando solo posiciones.
    fn agrupa(&mut self, n: &Nodo, info: &HashMap<String, Info>) -> Option<Info> {
        let x = info.get(n.entradas.first()?)?.clone();
        let (r, c) = (x.rango as i64, x.fijo.len());
        // Si un valor constante sigue saliendo igual: siempre, solo el cero, o al redondeo.
        let (igual, uno) = match n.op.as_str() {
            "GlobalAveragePool" => (false, true),
            "GlobalMaxPool" => (true, true),
            "MaxPool" => (true, false),
            "AveragePool" => {
                if entero(n, "count_include_pad", 0) != 0 && (Self::borde(n) || entero(n, "ceil_mode", 0) != 0) {
                    return Some(Info { fijo: x.fijo.iter().map(|v| v.filter(|&v| v == 0.0)).collect(), uno: false, esp: self.nuevo(), ..x });
                }
                (false, false)
            }
            "ReduceMean" | "ReduceMax" | "ReduceMin" => {
                let ejes = if Self::falta(n, 1) { enteros(n, "axes") } else { self.cte(n, 1).filter(|d| d.dt == Dt::I64)?.bits.iter().map(|&b| b as i64).collect() };
                let ejes: HashSet<i64> = ejes.iter().map(|&e| if e < 0 { e + r } else { e }).collect();
                if entero(n, "keepdims", 1) != 1 || ejes.is_empty() || ejes.iter().any(|e| !(2..r).contains(e)) {
                    return None;
                }
                (n.op != "ReduceMean", ejes.len() as i64 == r - 2)
            }
            "Resize" => {
                self.tamano(n, x.rango, c)?;
                (texto(n, "mode", "nearest") == "nearest", false)
            }
            _ => return None,
        };
        let fijo = x.fijo.iter().map(|v| v.filter(|&v| igual || v == 0.0 || !self.exacto)).collect();
        let datos: Vec<_> = n.entradas.iter().skip(1).map(|e| self.ctes.get(e).map(|d| d.bits.clone())).collect();
        let esp = self.forma(format!("{} {:?} {:?} {datos:?}", x.esp, n.op, n.attrs));
        Some(Info { fijo, esp, uno: uno || x.uno && n.op.starts_with("Reduce"), ..x })
    }

    /// Un `Resize` que no toca los canales. Devuelve en qué entrada van los tamaños, si los dice.
    fn tamano(&self, n: &Nodo, rango: usize, c: usize) -> Option<Option<usize>> {
        if n.attrs.contains_key("axes") || texto(n, "coordinate_transformation_mode", "half_pixel") == "tf_crop_and_resize" {
            return None;
        }
        // Las versiones antiguas llevan las escalas en la segunda entrada.
        let viejo = n.entradas.len() == 2;
        for (i, dice) in [(1, viejo), (2, true), (3, true)] {
            let Some(d) = self.cte(n, i).filter(|d| !d.bits.is_empty()) else {
                if Self::falta(n, i) || self.cte(n, i).is_some() { continue } else { return None };
            };
            if !dice {
                continue;
            }
            if d.dims != [rango as u64] {
                return None;
            }
            return match (i, d.dt) {
                (3, Dt::I64) => (d.bits[1] == c as u64).then_some(Some(3)),
                (1 | 2, Dt::F32) => (f32::from_bits(d.bits[1] as u32) == 1.0).then_some(None),
                _ => None,
            };
        }
        None
    }

    // ----- Quitar -------------------------------------------------------------------------------

    /// Sustituye por una constante lo que vale siempre lo mismo y se suma o se multiplica con algo
    /// de su mismo tamaño.
    fn iguales(&mut self, info: &HashMap<String, Info>) -> bool {
        let mut hecho: HashMap<String, String> = HashMap::new();
        for i in 0..self.g.nodos.len() {
            let n = self.g.nodos[i].clone();
            if !n.dominio.is_empty() || !matches!(n.op.as_str(), "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Max" | "Min" | "Sum" | "Mean") || n.salidas.first().is_none_or(|s| self.ctes.contains_key(s)) {
                continue;
            }
            for k in 0..n.entradas.len() {
                let e = &n.entradas[k];
                let Some(x) = info.get(e).filter(|x| !self.ctes.contains_key(e) && x.fijo.iter().all(Option::is_some)) else { continue };
                // Alguien más tiene que dar la forma del resultado.
                let otro = |f: &String| f != e && !self.ctes.contains_key(f) && info.get(f).is_some_and(|y| y.rango == x.rango && y.lote == x.lote && (x.uno || x.esp == y.esp) && y.fijo.len() >= x.fijo.len());
                if !self.g.nodos[i].entradas.iter().any(otro) {
                    continue;
                }
                let nombre = match hecho.get(e) {
                    Some(p) => p.clone(),
                    None => {
                        let mut dims = vec![1; x.rango];
                        dims[1] = x.fijo.len() as u64;
                        let p = self.peso(e, de_f32(dims, x.fijo.iter().map(|v| v.unwrap_or_default())));
                        let quien = self.g.nodos.iter().find(|m| m.salidas.contains(e)).map_or_else(|| e.clone(), |m| if m.nombre.is_empty() { format!("{} ({e})", m.op) } else { format!("{} ({})", m.op, m.nombre) });
                        self.q.iguales.push(quien);
                        hecho.insert(e.clone(), p.clone());
                        p
                    }
                };
                self.g.nodos[i].entradas[k] = nombre;
            }
        }
        self.muertos();
        !hecho.is_empty()
    }

    /// Quita los canales que no hacen falta. Dice si ha quitado alguno.
    fn canales(&mut self, info: &HashMap<String, Info>, papel: &[Papel]) -> bool {
        // Los tensores que van canal a canal comparten los que se quedan.
        let mut num: HashMap<&str, usize> = HashMap::new();
        let mut tam = Vec::new();
        for (k, x) in info {
            num.insert(k, tam.len());
            tam.push(x.fijo.len());
        }
        let mut padre: Vec<usize> = (0..tam.len()).collect();
        fn raiz(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let nodos = &self.g.nodos;
        let lee = |n: &Nodo| -> Vec<usize> { n.entradas.iter().filter(|e| !self.ctes.contains_key(*e)).filter_map(|e| num.get(e.as_str()).copied()).collect() };
        for (n, _) in nodos.iter().zip(papel).filter(|x| *x.1 == Papel::PorCanal) {
            let s = num[n.salidas[0].as_str()];
            for e in lee(n).into_iter().filter(|&e| tam[e] == tam[s]) {
                let (a, b) = (raiz(&mut padre, e), raiz(&mut padre, s));
                padre[a] = b;
            }
        }
        let clase: Vec<usize> = (0..tam.len()).map(|x| raiz(&mut padre, x)).collect();
        let mut hace: Vec<Vec<bool>> = (0..tam.len()).map(|x| vec![false; if clase[x] == x { tam[x] } else { 0 }]).collect();
        let ata = |hace: &mut Vec<Vec<bool>>, x: usize| hace[clase[x]].fill(true);
        self.atados.iter().filter_map(|a| num.get(a.as_str())).for_each(|&x| ata(&mut hace, x));
        for (n, _) in nodos.iter().zip(papel).filter(|x| *x.1 == Papel::Otro) {
            lee(n).into_iter().chain(n.salidas.iter().filter_map(|s| num.get(s.as_str()).copied())).for_each(|x| ata(&mut hace, x));
        }
        // Hacia atrás, hasta que no haga falta ninguno más.
        let enlaces: Vec<Option<(Vec<bool>, Vec<f64>)>> = nodos.iter().zip(papel).map(|(n, p)| if let Papel::Producto(t) = p { self.cte(n, 1).map(|w| Self::enlaces(w, *t)) } else { None }).collect();
        loop {
            let mut cambia = false;
            for (i, n) in nodos.iter().enumerate().rev() {
                let s = || clase[num[n.salidas[0].as_str()]];
                match papel[i] {
                    Papel::Producto(_) => {
                        let (x, s) = (&n.entradas[0], s());
                        let (e, borde, si) = (clase[num[x.as_str()]], Self::borde(n), &enlaces[i].as_ref().unwrap().0);
                        for (j, v) in info[x].fijo.iter().enumerate() {
                            if !hace[e][j] && !self.absorbe(*v, borde) && (0..hace[s].len()).any(|c| hace[s][c] && si[c * info[x].fijo.len() + j]) {
                                hace[e][j] = true;
                                cambia = true;
                            }
                        }
                    }
                    Papel::Junta => {
                        let (s, mut k) = (s(), 0);
                        for e in lee(n) {
                            for j in 0..tam[e] {
                                let (a, b) = (hace[clase[e]][j], hace[s][k + j]);
                                if a != b {
                                    hace[clase[e]][j] = true;
                                    hace[s][k + j] = true;
                                    cambia = true;
                                }
                            }
                            k += tam[e];
                        }
                    }
                    _ => {}
                }
            }
            if !cambia {
                // Un tensor sin canales no se puede escribir.
                for h in hace.iter_mut().filter(|h| !h.is_empty() && !h.contains(&true)) {
                    h[0] = true;
                    cambia = true;
                }
            }
            if !cambia {
                break;
            }
        }
        let quita: usize = hace.iter().flatten().filter(|x| !**x).count();
        if quita == 0 {
            return false;
        }
        self.q.canales += quita;
        // Y ahora los pesos de cada nodo.
        let de = |e: &str| num.get(e).map(|&x| hace[clase[x]].clone());
        let toca = |m: &Option<Vec<bool>>| m.as_ref().is_some_and(|m| m.contains(&false));
        let mascaras: Vec<_> = nodos.iter().map(|n| (n.entradas.first().and_then(|e| de(e)), n.salidas.first().and_then(|s| de(s)))).collect();
        let cambiados: HashSet<String> = num.iter().filter(|x| hace[clase[*x.1]].contains(&false)).map(|x| x.0.to_string()).collect();
        for i in 0..self.g.nodos.len() {
            let n = self.g.nodos[i].clone();
            let (me, ms) = &mascaras[i];
            if papel[i] == Papel::Otro || papel[i] == Papel::Junta || !toca(me) && !toca(ms) {
                continue;
            }
            let Some(ms) = ms else { continue };
            let quedan = ms.iter().filter(|x| **x).count() as u64;
            match papel[i] {
                Papel::Producto(tras) => {
                    let me = me.as_ref().unwrap();
                    let (_, suma) = enlaces[i].as_ref().unwrap();
                    let (w, b) = (self.ctes[&n.entradas[1]].clone(), self.cte(&n, 2).cloned());
                    let fijo = &info[&n.entradas[0]].fijo;
                    // Lo que aportaban los canales que se van.
                    let mas: Vec<f64> = (0..ms.len()).filter(|&c| ms[c]).map(|c| (0..me.len()).filter(|&j| !me[j]).map(|j| f64::from(fijo[j].unwrap_or(0.0)) * suma[c * me.len() + j]).sum()).collect();
                    let (e, s) = if tras { (0, 1) } else { (1, 0) };
                    self.g.nodos[i].entradas[1] = self.peso(&n.entradas[1], corta(&corta(&w, e, me), s, ms));
                    if b.is_some() || mas.iter().any(|&x| x != 0.0) {
                        let b = b.map_or_else(|| vec![0.0; mas.len()], |b| f32s(&corta(&b, 0, ms)).collect::<Vec<_>>());
                        let d = de_f32(vec![quedan], b.iter().zip(&mas).map(|(&b, &m)| if m == 0.0 { b } else { (f64::from(b) + m) as f32 }));
                        let nombre = if Self::falta(&n, 2) { format!("{}:sesgo", n.entradas[1]) } else { n.entradas[2].clone() };
                        let p = self.peso(&nombre, d);
                        self.g.nodos[i].entradas.resize(3, String::new());
                        self.g.nodos[i].entradas[2] = p;
                    }
                }
                _ => {
                    let rango = info[&n.salidas[0]].rango;
                    for (k, e) in n.entradas.iter().enumerate() {
                        let Some(d) = self.ctes.get(e).cloned() else { continue };
                        let eje = match n.op.as_str() {
                            "Conv" | "BatchNormalization" => Some(0),
                            "Resize" => {
                                if self.tamano(&n, rango, ms.len()) == Some(Some(k)) {
                                    let mut b = d.bits.to_vec();
                                    b[1] = quedan;
                                    self.g.nodos[i].entradas[k] = self.peso(e, Datos { bits: Rc::new(b), ..d.clone() });
                                }
                                None
                            }
                            op if pasa(op) => eje_canal(&d, rango).filter(|&x| d.dims[x] == ms.len() as u64 && ms.len() > 1),
                            _ => None,
                        };
                        if let Some(eje) = eje {
                            self.g.nodos[i].entradas[k] = self.peso(e, corta(&d, eje, ms));
                        }
                    }
                    if n.op == "Conv" {
                        self.g.nodos[i].attrs.insert("group".into(), Attr::I(quedan as i64));
                    }
                }
            }
        }
        // Lo que el fichero decía de su forma ya no vale.
        self.g.declara.retain(|e| !cambiados.contains(&e.nombre));
        self.muertos();
        true
    }
}
