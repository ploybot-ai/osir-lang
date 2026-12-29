//! Lo que se le hace a un [`Nucleo`] antes de escribirlo, según la [`Ficha`].
//!
//! 1. [`vueltas`]: los bucles, con el contador en 32 bits y las lecturas miradas una vez, antes de empezar. Un producto va además por
//!    [`teselas`]. Donde conviene, cada cuatro vueltas se hacen juntas ([`tandas`]).
//! 2. [`comprueba`]: las lecturas que siguen sin mirar se miran una a una.
//! 3. [`estrecha`]: lo de 64 bits que cabe en 32 se cuenta en 32.
//! 4. [`legaliza`]: lo que la GPU no tiene (enteros de 64, de 8 o de 16 bits, desbordes) se hace con lo que sí.
//!
//! Cada paso copia el kernel instrucción a instrucción con una [`Copia`] y cambia las que le tocan. Como se construye otra vez, cada
//! copia simplifica de nuevo lo que haya quedado.

use super::ayudas::{self, Ayuda};
use super::baja::extremos;
use super::ficha::Ficha;
use super::nucleo::*;
use crate::metal::{MetalBuffer, MetalKernelKind, TRAP_INDEX_OUT_OF_BOUNDS};
use std::collections::{HashMap, HashSet};

mod estrecha;
mod tandas;
pub(crate) mod teselas;

/// Todos los pasos.
pub(crate) fn prepara(n: &Nucleo, f: &'static Ficha) -> Nucleo {
    let n = Nucleo { cuerpo: saca(n.cuerpo.clone()), ..n.clone() };
    let mut n = teselas::teselas(&n, f).or_else(|| teselas::cuartetos(&n, f)).unwrap_or_else(|| copia(&n, f, igual, if f.contador_32 { vueltas } else { igual_paso }));
    if f.lecturas_de_4 {
        n = copia(&n, f, igual, tandas::tandas);
    }
    n = copia(&n, f, igual, comprueba);
    n = copia(&n, f, igual, estrecha::estrecha);
    n = copia(&n, f, igual, desbordes);
    n = copia(&n, f, legal, legaliza);
    n.cuerpo = limpia(n.cuerpo, &[]);
    n
}

/// Lo que vale ahora cada valor de antes.
type Mapa = HashMap<V, Arg>;

/// Cómo se lee: con el índice sin mirar, ya mirado, o una palabra.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Leida {
    SinMirar,
    Mirada,
    Palabra,
}

/// En qué se convierte un tipo.
type Cambio = fn(&'static Ficha, &Tipo) -> Tipo;
type Paso = for<'a, 'b, 'c> fn(&'a mut Copia<'b>, &'c Inst) -> bool;

/// Una copia a medias de un kernel. `paso` ve cada instrucción antes de copiarla, y si devuelve `true` ya se ha ocupado de ella.
pub(crate) struct Copia<'b> {
    o: Obra,
    mapa: Mapa,
    /// Lo que ya se ha leído dentro de una tesela y se ve desde aquí, un nivel por bloque.
    leidas: Vec<HashMap<(usize, Arg, Leida), Arg>>,
    topes: estrecha::Topes,
    tipos: &'b [Tipo],
    bufs: &'b [Buf],
    f: &'static Ficha,
    tipo: Cambio,
    paso: Paso,
}

fn igual(_: &'static Ficha, t: &Tipo) -> Tipo {
    t.clone()
}

fn copia(n: &Nucleo, f: &'static Ficha, tipo: Cambio, paso: Paso) -> Nucleo {
    copia_con(n, f, tipo, paso, |c| c.bloque(&n.cuerpo))
}

/// Lo mismo, con el cuerpo que ponga `f`.
fn copia_con(n: &Nucleo, f: &'static Ficha, tipo: Cambio, paso: Paso, cuerpo: impl FnOnce(&mut Copia)) -> Nucleo {
    let mut c = Copia { o: Obra::nueva(vec![]), mapa: HashMap::new(), leidas: vec![], topes: Default::default(), tipos: &n.tipos, bufs: &n.bufs, f, tipo, paso };
    let [gid, lid, wid] = [n.gid, n.lid, n.wid].map(|v| c.define(v));
    let params = n.params.iter().map(|(v, p)| (c.define(*v), p.clone())).collect();
    let nuevo = |c: &Copia, v: V| match c.mapa[&v] {
        Arg::V(v) => v,
        Arg::C(_) => unreachable!("un parámetro no es una constante"),
    };
    let bufs = n.bufs.iter().map(|b| Buf { largo: b.largo.map(|l| nuevo(&c, l)), ..b.clone() }).collect();
    cuerpo(&mut c);
    let compartida = n.compartida.as_ref().map(|(t, k)| (tipo(f, t), *k));
    let (tipos, cuerpo) = c.o.acaba();
    Nucleo { bufs, params, tipos, gid, lid, wid, compartida, cuerpo, ..n.clone() }
}

/// El cuerpo de una función de apoyo con los pasos que le tocan, y su resultado.
pub(crate) fn legaliza_funcion(f: &'static Ficha, params: &[V], tipos: Vec<Tipo>, cuerpo: Vec<Inst>, r: Arg) -> (Vec<Tipo>, Vec<Inst>, Arg) {
    let (mut tipos, mut cuerpo, mut r) = (tipos, cuerpo, r);
    let pasos: [(Cambio, Paso); 2] = [(igual, desbordes), (legal, legaliza)];
    for (tipo, paso) in pasos {
        let mut c = Copia { o: Obra::nueva(vec![]), mapa: HashMap::new(), leidas: vec![], topes: Default::default(), tipos: &tipos, bufs: &[], f, tipo, paso };
        // Los parámetros son los primeros valores y siguen siéndolo.
        for v in params {
            assert_eq!(c.define(*v), *v);
        }
        c.bloque(&cuerpo);
        let nr = c.arg(&r);
        let (t, b) = c.o.acaba();
        (tipos, cuerpo, r) = (t, b, nr);
    }
    let cuerpo = limpia(cuerpo, std::slice::from_ref(&r));
    (tipos, cuerpo, r)
}

impl Copia<'_> {
    fn define(&mut self, v: V) -> V {
        let n = self.o.valor((self.tipo)(self.f, &self.tipos[v as usize]));
        self.mapa.insert(v, Arg::V(n));
        n
    }

    fn arg(&self, a: &Arg) -> Arg {
        match a {
            Arg::V(v) => self.mapa[v].clone(),
            Arg::C(c) => match (self.tipo)(self.f, &c.ty) {
                t if t == c.ty => a.clone(),
                Tipo::Par => Arg::C(Cte { ty: Tipo::Par, bits: c.bits }),
                t => cte(&t, c.valor()),
            },
        }
    }

    fn var(&self, v: V) -> V {
        match self.mapa[&v] {
            Arg::V(v) => v,
            Arg::C(_) => unreachable!("una variable no es una constante"),
        }
    }

    /// El tipo que tenía antes de este paso.
    fn era(&self, a: &Arg) -> Tipo {
        match a {
            Arg::V(v) => self.tipos[*v as usize].clone(),
            Arg::C(c) => c.ty.clone(),
        }
    }

    fn ty(&self, v: V) -> Tipo {
        (self.tipo)(self.f, &self.tipos[v as usize])
    }

    fn bloque(&mut self, b: &[Inst]) {
        for i in b {
            if !(self.paso)(self, i) {
                self.inst(i);
            }
        }
    }

    /// El bloque aparte, sin ponerlo en ningún sitio.
    fn suelto(&mut self, b: &[Inst]) -> Vec<Inst> {
        self.o.abre();
        self.bloque(b);
        self.o.cierra()
    }

    fn inst(&mut self, i: &Inst) {
        match i {
            Inst::Haz { v, op, args, estricta } => {
                let a: Vec<Arg> = args.iter().map(|a| self.arg(a)).collect();
                let r = self.o.haz_como(*op, &a, &self.ty(*v), *estricta);
                self.mapa.insert(*v, r);
            }
            Inst::Lee { v, buf, i, mirado } => {
                let i = self.arg(i);
                let r = self.o.lee(*buf, &i, *mirado, &self.ty(*v));
                self.mapa.insert(*v, r);
            }
            Inst::LeePalabra { v, buf, i } => {
                let i = self.arg(i);
                let v = self.define(*v);
                self.o.pon(Inst::LeePalabra { v, buf: *buf, i });
            }
            Inst::LeeCuatro { vs, buf, i } => {
                let i = self.arg(i);
                let vs = vs.map(|v| self.define(v));
                self.o.pon(Inst::LeeCuatro { vs, buf: *buf, i });
            }
            Inst::Escribe { buf, i, x } => {
                let (i, x) = (self.arg(i), self.arg(x));
                self.o.pon(Inst::Escribe { buf: *buf, i, x });
            }
            Inst::Trampa { c, codigo } => {
                let c = self.arg(c);
                self.o.trampa(&c, *codigo);
            }
            Inst::Var { v, ini } => {
                let ini = self.arg(ini);
                let v = self.define(*v);
                self.o.pon(Inst::Var { v, ini });
            }
            Inst::LeeVar { v, de } => {
                let r = self.o.lee_var(self.var(*de));
                self.mapa.insert(*v, r);
            }
            Inst::PonVar { v, x } => {
                let x = self.arg(x);
                self.o.pon_var(self.var(*v), &x);
            }
            Inst::Si { c, si, no } => match self.arg(c) {
                Arg::C(k) => self.bloque(if k.bits != 0 { si } else { no }),
                c => {
                    let (si, no) = (self.suelto(si), self.suelto(no));
                    self.o.pon(Inst::Si { c, si, no });
                }
            },
            Inst::Para { i, desde, hasta, cuerpo } => {
                let (desde, hasta) = (self.arg(desde), self.arg(hasta));
                let i = self.define(*i);
                let cuerpo = self.suelto(cuerpo);
                self.o.pon(Inst::Para { i, desde, hasta, cuerpo });
            }
            Inst::Rompe { c } => {
                let c = self.arg(c);
                self.o.pon(Inst::Rompe { c });
            }
            Inst::LeeGrupo { v, i } => {
                let i = self.arg(i);
                let v = self.define(*v);
                self.o.pon(Inst::LeeGrupo { v, i });
            }
            Inst::PonGrupo { i, x } => {
                let (i, x) = (self.arg(i), self.arg(x));
                self.o.pon(Inst::PonGrupo { i, x });
            }
            Inst::Barrera => self.o.pon(Inst::Barrera),
            Inst::Junta { v, x, op } => {
                let x = self.arg(x);
                let v = self.define(*v);
                self.o.pon(Inst::Junta { v, x, op: *op });
            }
        }
    }
}

// --- 1. Las vueltas ------------------------------------------------------------------------------------------------------------

/// Saca de cada bucle las cuentas que dan lo mismo en todas las vueltas. No fallan nunca, así que da igual que el bucle no llegue a
/// dar ninguna.
pub(crate) fn saca(b: Vec<Inst>) -> Vec<Inst> {
    let mut r = Vec::with_capacity(b.len());
    for i in b {
        match i {
            Inst::Si { c, si, no } => r.push(Inst::Si { c, si: saca(si), no: saca(no) }),
            Inst::Para { i, desde, hasta, cuerpo } => {
                let (mut dentro, mut queda) = (HashSet::from([i]), vec![]);
                for x in saca(cuerpo) {
                    let fija = matches!(x, Inst::Haz { .. }) && !args(&x).into_iter().any(|a| matches!(a, Arg::V(v) if dentro.contains(v)));
                    if fija {
                        r.push(x);
                    } else {
                        define(&x, &mut |v| {
                            dentro.insert(v);
                        });
                        queda.push(x);
                    }
                }
                r.push(Inst::Para { i, desde, hasta, cuerpo: queda });
            }
            i => r.push(i),
        }
    }
    r
}

/// Los valores que define una instrucción, también por dentro.
fn define(i: &Inst, f: &mut dyn FnMut(V)) {
    match i {
        Inst::Haz { v, .. } | Inst::Lee { v, .. } | Inst::LeePalabra { v, .. } | Inst::LeeVar { v, .. } | Inst::LeeGrupo { v, .. } | Inst::Junta { v, .. } | Inst::Var { v, .. } => f(*v),
        Inst::LeeCuatro { vs, .. } => vs.iter().for_each(|v| f(*v)),
        Inst::Si { si, no, .. } => si.iter().chain(no).for_each(|x| define(x, f)),
        Inst::Para { i, cuerpo, .. } => {
            f(*i);
            cuerpo.iter().for_each(|x| define(x, f));
        }
        _ => {}
    }
}

/// Copiar un nido dos veces no compensa si es muy largo: lo que se ahorra por lectura ya no se nota.
const MAX_NIDO: usize = 2000;

/// Un nido de bucles que cuenta en 64 bits o que lee por un índice cualquiera se escribe dos veces: con todo mirado antes de empezar,
/// y como estaba por si algo no se cumple.
///
/// Un índice hecho de sumas, productos y cocientes sin signo no pasa de lo que sale con lo más que vale cada parte. Si eso cabe en 32
/// bits sin dar la vuelta y está dentro del slice, en todas las vueltas también.
fn vueltas(c: &mut Copia, inst: &Inst) -> bool {
    if !matches!(inst, Inst::Para { .. }) || cuantas(std::slice::from_ref(inst)) > MAX_NIDO {
        return false;
    }
    let Some(n) = Nido::nuevo(inst, c.tipos) else { return false };
    // Solo por los contadores compensa si en 64 bits son dos cuentas.
    if n.miradas.is_empty() && !(c.f.pares() && n.contadores.values().any(|k| k.ancho)) {
        return false;
    }
    let mut g = Guarda { ok: boolc(true), topes: HashMap::new(), vueltas: HashMap::new() };
    g.mira(c, &n);
    let antes = std::mem::replace(&mut c.paso, igual_paso);
    let mut mapa = [std::mem::take(&mut c.mapa)];
    if g.ok == boolc(true) {
        c.rapida(&n, &g, inst, &mut mapa);
        [c.mapa] = mapa;
    } else {
        c.o.abre();
        c.rapida(&n, &g, inst, &mut mapa);
        [c.mapa] = mapa;
        let si = c.o.cierra();
        c.o.abre();
        c.inst(inst);
        let no = c.o.cierra();
        c.o.pon(Inst::Si { c: g.ok, si, no });
    }
    c.paso = antes;
    true
}

fn igual_paso(_: &mut Copia, _: &Inst) -> bool {
    false
}

/// Las vueltas de un bucle, fijas en todo el nido.
#[derive(Clone)]
struct Contador {
    desde: Arg,
    hasta: Arg,
    ancho: bool,
}

/// Un bucle con los que lleve dentro.
#[derive(Default)]
struct Nido {
    contadores: HashMap<V, Contador>,
    /// Los mismos, de fuera adentro.
    orden: Vec<(V, Contador)>,
    defs: HashMap<V, (Op, Vec<Arg>)>,
    /// Todo lo que se calcula dentro.
    dentro: HashSet<V>,
    /// Las lecturas que se pueden mirar antes: el buffer, el índice y los bucles en que están.
    miradas: std::collections::BTreeMap<V, (usize, Arg, Vec<V>)>,
}

impl Nido {
    /// Nada si las vueltas de alguno dependen de lo que pase dentro.
    fn nuevo(inst: &Inst, tipos: &[Tipo]) -> Option<Self> {
        Self::de(std::slice::from_ref(inst), tipos, &HashSet::new(), &HashSet::new())
    }

    /// El de un bloque entero, con unos valores que hacen de contadores (`hojas`) y otros que es como si fueran de fuera (`fijas`).
    fn de(b: &[Inst], tipos: &[Tipo], hojas: &HashSet<V>, fijas: &HashSet<V>) -> Option<Self> {
        let mut n = Nido::default();
        let nada = Contador { desde: u32c(0), hasta: u32c(0), ancho: false };
        n.contadores.extend(hojas.iter().map(|v| (*v, nada.clone())));
        n.dentro.extend(hojas);
        for x in b {
            define(x, &mut |v| {
                if !fijas.contains(&v) {
                    n.dentro.insert(v);
                }
            });
        }
        n.entra(b, tipos, &mut vec![])?;
        let miradas = std::mem::take(&mut n.miradas);
        n.miradas = miradas.into_iter().filter(|(_, (_, i, _))| n.acotado(i)).collect();
        Some(n)
    }

    fn entra(&mut self, b: &[Inst], tipos: &[Tipo], bucles: &mut Vec<V>) -> Option<()> {
        for x in b {
            match x {
                Inst::Haz { v, op, args, .. } => {
                    self.defs.insert(*v, (*op, args.clone()));
                }
                Inst::Lee { v, buf, i, mirado: false } => {
                    self.miradas.insert(*v, (*buf, i.clone(), bucles.clone()));
                }
                Inst::Si { si, no, .. } => {
                    self.entra(si, tipos, bucles)?;
                    self.entra(no, tipos, bucles)?;
                }
                Inst::Para { i, desde, hasta, cuerpo } => {
                    let t = &tipos[*i as usize];
                    if t.signo() || t.bits() < 32 || !self.fuera(desde) || !self.fuera(hasta) {
                        return None;
                    }
                    let k = Contador { desde: desde.clone(), hasta: hasta.clone(), ancho: t.bits() == 64 };
                    self.contadores.insert(*i, k.clone());
                    self.orden.push((*i, k));
                    bucles.push(*i);
                    self.entra(cuerpo, tipos, bucles)?;
                    bucles.pop();
                }
                _ => {}
            }
        }
        Some(())
    }

    fn fuera(&self, a: &Arg) -> bool {
        !matches!(a, Arg::V(v) if self.dentro.contains(v))
    }

    /// ¿Se puede saber lo más que llega a valer este índice?
    fn acotado(&self, a: &Arg) -> bool {
        let Arg::V(v) = a else { return true };
        if self.fuera(a) || self.contadores.contains_key(v) {
            return true;
        }
        match self.defs.get(v) {
            Some((Op::Suma | Op::Mul | Op::Min, m)) => self.acotado(&m[0]) && self.acotado(&m[1]),
            Some((Op::Elige, m)) => self.acotado(&m[1]) && self.acotado(&m[2]),
            Some((Op::Shr | Op::Shl, m)) => matches!(m[1], Arg::C(_)) && self.acotado(&m[0]),
            Some((Op::Y, m)) => matches!(&m[1], Arg::C(k) if k.bits <= u32::MAX.into()) && self.acotado(&m[0]),
            Some((Op::Div | Op::Resto, m)) => self.fuera(&m[1]) && self.acotado(&m[0]),
            // Un contador de 32 bits pasado a 64.
            Some((Op::Conv, m)) => matches!(&m[0], Arg::V(v) if self.contadores.contains_key(v)),
            _ => false,
        }
    }
}

/// Lo que hay que comprobar antes de entrar por el nido rápido.
struct Guarda {
    ok: Arg,
    /// Lo más que llega a valer cada índice, ya en 32 bits, y si ha cabido.
    topes: HashMap<V, (Arg, Arg)>,
    /// De cada bucle, dónde empieza y dónde acaba en 32 bits, y si no da ninguna vuelta.
    vueltas: HashMap<V, (Arg, Arg, Arg)>,
}

impl Guarda {
    /// Las vueltas de cada bucle del nido y todas sus lecturas.
    fn mira(&mut self, c: &mut Copia, n: &Nido) {
        for (i, k) in &n.orden {
            let (desde, hasta) = (c.arg(&k.desde), c.arg(&k.hasta));
            let (desde, hasta) = (self.en_32(&mut c.o, &desde), self.en_32(&mut c.o, &hasta));
            let nada = c.o.cmp(Op::Eq, &hasta, &u32c(0));
            let ultimo = c.o.dos(Op::Resta, &hasta, &u32c(1));
            self.topes.insert(*i, (ultimo, boolc(true)));
            self.vueltas.insert(*i, (desde, hasta, nada));
        }
        for (buf, indice, bucles) in n.miradas.values() {
            let (tope, bien) = self.tope(c, n, indice);
            let largo = Arg::V(c.var(c.bufs[*buf].largo.expect("se lee por un índice")));
            let t = c.o.conv(&tope, &U64);
            let cabe = c.o.cmp(Op::Lt, &t, &largo);
            let mut vale = c.o.y(&bien, &cabe);
            // Si alguno de sus bucles no da ninguna vuelta, no se lee.
            for i in bucles {
                vale = c.o.o(&vale, &self.vueltas[i].2);
            }
            self.ok = c.o.y(&self.ok, &vale);
        }
    }

    /// Un entero sin signo de fuera del nido, en 32 bits, exigiendo que quepa.
    fn en_32(&mut self, o: &mut Obra, a: &Arg) -> Arg {
        let (r, bien) = estrecha(o, a);
        self.ok = o.y(&self.ok, &bien);
        r
    }

    /// Lo más que vale un índice acotado, y si se ha podido calcular en 32 bits sin dar la vuelta.
    fn tope(&mut self, c: &mut Copia, n: &Nido, a: &Arg) -> (Arg, Arg) {
        if let Arg::V(v) = a
            && let Some(t) = self.topes.get(v)
        {
            return t.clone();
        }
        let r = match a {
            Arg::V(v) if !n.fuera(a) => {
                let (op, m) = &n.defs[v];
                let (x, bx) = self.tope(c, n, &m[usize::from(*op == Op::Elige)]);
                match op {
                    Op::Conv => (x, bx),
                    Op::Y => {
                        let k = c.o.conv(&m[1], &U32);
                        (c.o.dos(Op::Min, &x, &k), bx)
                    }
                    Op::Min | Op::Elige => {
                        let (y, by) = self.tope(c, n, &m[1 + usize::from(*op == Op::Elige)]);
                        (c.o.dos(if *op == Op::Min { Op::Min } else { Op::Max }, &x, &y), c.o.y(&bx, &by))
                    }
                    // El divisor no es cero.
                    Op::Div | Op::Resto => {
                        let g = c.arg(&m[1]);
                        let (g, bg) = estrecha(&mut c.o, &g);
                        let g1 = c.o.dos(Op::Max, &g, &u32c(1));
                        let mas = c.o.dos(Op::Resta, &g1, &u32c(1));
                        (if *op == Op::Div { c.o.dos(Op::Div, &x, &g1) } else { c.o.dos(Op::Min, &x, &mas) }, c.o.y(&bx, &bg))
                    }
                    Op::Shr => (en_corto(&mut c.o, *op, &x, &m[1]), bx),
                    Op::Shl => {
                        let Arg::C(k) = &m[1] else { unreachable!() };
                        let sale = if k.bits < 32 { c.o.dos(Op::Resta, &u32c(32), &u32c(k.bits as u32)) } else { u32c(0) };
                        let sale = if sale == u32c(32) { u32c(0) } else { c.o.dos(Op::Shr, &x, &sale) };
                        let bien = c.o.cmp(Op::Eq, &sale, &u32c(0));
                        (en_corto(&mut c.o, *op, &x, &m[1]), c.o.y(&bx, &bien))
                    }
                    _ => {
                        let (y, by) = self.tope(c, n, &m[1]);
                        let r = c.o.dos(*op, &x, &y);
                        let bien = if *op == Op::Suma {
                            c.o.cmp(Op::Ge, &r, &x)
                        } else {
                            let alta = c.o.dos(Op::MulAlta, &x, &y);
                            c.o.cmp(Op::Eq, &alta, &u32c(0))
                        };
                        let b = c.o.y(&bx, &by);
                        (r, c.o.y(&b, &bien))
                    }
                }
            }
            _ => {
                let a = c.arg(a);
                estrecha(&mut c.o, &a)
            }
        };
        if let Arg::V(v) = a {
            self.topes.insert(*v, r.clone());
        }
        r
    }
}

/// Un entero sin signo en 32 bits, y si cabe.
fn estrecha(o: &mut Obra, a: &Arg) -> (Arg, Arg) {
    let bien = if o.ty(a).bits() == 64 { o.cmp(Op::Le, a, &u64c(u32::MAX.into())) } else { boolc(true) };
    (o.conv(a, &U32), bien)
}

/// Un desplazamiento de 64 bits por una constante, hecho en 32.
fn en_corto(o: &mut Obra, op: Op, x: &Arg, k: &Arg) -> Arg {
    let Arg::C(k) = k else { unreachable!("solo se mira con una constante") };
    if k.bits > 31 { u32c(0) } else { o.dos(op, x, &u32c(k.bits as u32)) }
}

impl Copia<'_> {
    /// Haz `f` para una de las copias.
    fn para_una<R>(&mut self, m: &mut Mapa, f: impl FnOnce(&mut Self) -> R) -> R {
        std::mem::swap(&mut self.mapa, m);
        let r = f(self);
        std::mem::swap(&mut self.mapa, m);
        r
    }

    /// Lee un elemento, o da el que ya se ha leído. Un slice que se lee no lo escribe nadie mientras corre el kernel.
    fn lee_una(&mut self, buf: usize, i: Arg, como: Leida, t: &Tipo) -> Arg {
        let clave = (buf, i, como);
        if let Some(x) = self.leidas.iter().rev().find_map(|m| m.get(&clave)) {
            return x.clone();
        }
        let i = clave.1.clone();
        let r = if como == Leida::Palabra {
            let v = self.o.valor(U32);
            self.o.pon(Inst::LeePalabra { v, buf, i });
            Arg::V(v)
        } else {
            self.o.lee(buf, &i, como == Leida::Mirada, t)
        };
        if let Some(m) = self.leidas.last_mut().filter(|_| !self.bufs[buf].atomico) {
            m.insert(clave, r.clone());
        }
        r
    }

    fn abre(&mut self) {
        self.o.abre();
        self.leidas.push(HashMap::new());
    }

    fn cierra(&mut self) -> Vec<Inst> {
        self.leidas.pop();
        self.o.cierra()
    }

    /// La instrucción dentro del nido rápido, para cada una de las copias: los contadores van en 32 bits, y las lecturas ya miradas, con
    /// su índice en 32. Las copias comparten los bucles, y lo que en todas salga igual se hace una vez.
    fn rapida(&mut self, n: &Nido, g: &Guarda, x: &Inst, mapas: &mut [Mapa]) {
        match x {
            Inst::Lee { v, buf, i, mirado } => {
                let mirada = n.miradas.contains_key(v);
                for m in mapas {
                    self.para_una(m, |c| {
                        let at = if mirada { c.corto(n, i) } else { c.arg(i) };
                        let r = c.lee_una(*buf, at, if mirada || *mirado { Leida::Mirada } else { Leida::SinMirar }, &c.ty(*v));
                        c.mapa.insert(*v, r);
                    });
                }
            }
            Inst::Si { c, si, no } => {
                let cs: Vec<Arg> = mapas.iter_mut().map(|m| self.para_una(m, |s| s.arg(c))).collect();
                // Si no van todas por el mismo lado, cada una por su cuenta.
                let juntas = if cs.iter().all(|c| *c == cs[0]) { mapas.len() } else { 1 };
                for (c, mapas) in cs.chunks(juntas).zip(mapas.chunks_mut(juntas)) {
                    let [si, no] = [si, no].map(|r| {
                        self.abre();
                        r.iter().for_each(|x| self.rapida(n, g, x, mapas));
                        self.cierra()
                    });
                    self.o.pon(Inst::Si { c: c[0].clone(), si, no });
                }
            }
            Inst::Para { i, desde, cuerpo, .. } => {
                let t = &self.tipos[*i as usize];
                let (mut de, hasta, _) = g.vueltas[i].clone();
                if self.f.punto4
                    && *desde == cte(t, 0)
                    && let Some(p) = Producto::nuevo(self, n, *i, cuerpo)
                {
                    de = p.palabras(self, n, &hasta, mapas);
                }
                let corto = self.o.valor(U32);
                self.abre();
                let ancho = self.o.conv(&Arg::V(corto), t);
                mapas.iter_mut().for_each(|m| _ = m.insert(*i, ancho.clone()));
                cuerpo.iter().for_each(|x| self.rapida(n, g, x, mapas));
                let cuerpo = self.cierra();
                self.o.pon(Inst::Para { i: corto, desde: de, hasta, cuerpo });
            }
            _ => mapas.iter_mut().for_each(|m| self.para_una(m, |c| c.inst(x))),
        }
    }

    /// El valor de un índice acotado, calculado en 32 bits.
    fn corto(&mut self, n: &Nido, a: &Arg) -> Arg {
        match a {
            Arg::V(v) if !n.fuera(a) && !n.contadores.contains_key(v) => {
                let (op, m) = &n.defs[v];
                if *op == Op::Elige {
                    let (c, a, b) = (self.arg(&m[0]), self.corto(n, &m[1]), self.corto(n, &m[2]));
                    return self.o.elige(&c, &a, &b);
                }
                let x = self.corto(n, &m[0]);
                match op {
                    Op::Conv => x,
                    Op::Shr | Op::Shl => en_corto(&mut self.o, *op, &x, &m[1]),
                    _ => {
                        let y = self.corto(n, &m[1]);
                        self.o.dos(*op, &x, &y)
                    }
                }
            }
            // De un contador, `Conv` a 64 y de vuelta es él mismo.
            _ => {
                let a = self.arg(a);
                self.o.conv(&a, &U32)
            }
        }
    }
}

// --- Cuatro bytes de una vez ---

/// Lo que se le hace a los cuatro bytes sin signo de una palabra.
enum Retoque {
    /// Lo que se desplaza no cambia dentro del bucle.
    Shr(Arg),
    Y(u32),
}

/// Un operando de 8 bits que recorre un slice elemento a elemento.
struct Carril {
    buf: usize,
    /// Lo que se suma al contador.
    base: Option<Arg>,
    retoques: Vec<Retoque>,
    rango: (i128, i128),
}

/// `acc += a · b` con dos carriles, y nada más dentro del bucle.
struct Producto {
    acc: V,
    ty: Tipo,
    a: Carril,
    b: Carril,
}

const I8: (i128, i128) = (-128, 127);

fn cabe(x: (i128, i128), y: (i128, i128)) -> bool {
    y.0 <= x.0 && x.1 <= y.1
}

impl Producto {
    fn nuevo(c: &Copia, n: &Nido, i: V, cuerpo: &[Inst]) -> Option<Self> {
        let (mut lee, mut pon, mut lecturas) = (None, None, HashMap::new());
        let mut dentro = HashSet::from([i]);
        for x in cuerpo {
            match x {
                Inst::Haz { .. } => {}
                Inst::Lee { v, buf, i, .. } if n.miradas.contains_key(v) => {
                    lecturas.insert(*v, (*buf, i.clone()));
                }
                Inst::LeeVar { v, de } if lee.is_none() => lee = Some((*v, *de)),
                Inst::PonVar { v, x: Arg::V(x) } if pon.is_none() => pon = Some((*v, *x)),
                _ => return None,
            }
            define(x, &mut |v| {
                dentro.insert(v);
            });
        }
        let ((antes, acc), (de, nuevo)) = (lee?, pon?);
        let ty = c.tipos[acc as usize].clone();
        let (Op::Suma, s) = n.defs.get(&nuevo)? else { return None };
        if de != acc || !ty.es_int() || ty.bits() != 32 {
            return None;
        }
        let p = if s[0] == Arg::V(antes) { &s[1] } else if s[1] == Arg::V(antes) { &s[0] } else { return None };
        let Arg::V(p) = p else { return None };
        let (Op::Mul, m) = n.defs.get(p)? else { return None };
        let ve = Ve { c, n, i, dentro, lecturas };
        Some(Producto { acc, ty, a: ve.carril(&m[0])?, b: ve.carril(&m[1])? })
    }

    /// Las primeras `n & !3` vueltas, de cuatro en cuatro, y cuántas ha hecho. Una fila que no empieza en múltiplo de cuatro junta los
    /// finales de dos palabras seguidas. Donde la memoria es de bytes nadie promete que la última palabra del buffer esté entera: esa
    /// fila va de una en una.
    fn palabras(&self, c: &mut Copia, nido: &Nido, n: &Arg, mapas: &mut [Mapa]) -> Arg {
        let signo = |l: &Carril| l.rango.0 < 0;
        // Dos bytes sin signo que caben con él van con él: es la misma cuenta y una forma menos.
        let (a, d) = match (cabe(self.a.rango, I8), cabe(self.b.rango, I8)) {
            (true, true) => ((&self.a, true), (&self.b, true)),
            _ if !signo(&self.a) && !signo(&self.b) => ((&self.a, false), (&self.b, false)),
            (false, _) => ((&self.a, false), (&self.b, true)),
            _ => ((&self.b, false), (&self.a, true)),
        };
        let bases: Vec<[Option<Arg>; 2]> =
            mapas.iter_mut().map(|m| c.para_una(m, |c| [a.0, d.0].map(|l| l.base.as_ref().map(|x| c.corto(nido, x))))).collect();
        let vueltas = c.o.dos(Op::Shr, n, &u32c(2));
        let mut corre = |c: &mut Copia, vueltas: &Arg, justo: bool| {
            let k = c.o.valor(U32);
            c.abre();
            for (m, bases) in mapas.iter_mut().zip(&bases) {
                c.para_una(m, |c| {
                    let w: Vec<Arg> = [a.0, d.0].iter().zip(bases).map(|(l, x)| l.palabra(c, &Arg::V(k), x.as_ref(), justo)).collect();
                    let t = if a.1 || d.1 { I32 } else { U32 };
                    let p = c.o.haz(Op::Punto4(a.1, d.1), &w, &t);
                    let p = c.o.bits(&p, &self.ty);
                    let acc = c.var(self.acc);
                    let x = c.o.lee_var(acc);
                    let x = c.o.dos(Op::Suma, &x, &p);
                    c.o.pon_var(acc, &x);
                });
            }
            let cuerpo = c.cierra();
            c.o.pon(Inst::Para { i: k, desde: u32c(0), hasta: vueltas.clone(), cuerpo });
        };
        let torcidas = bases.iter().flatten().flatten().fold(u32c(0), |t, x| c.o.o(&t, x));
        let torcidas = c.o.y(&torcidas, &u32c(3));
        let justas = c.o.cmp(Op::Eq, &torcidas, &u32c(0));
        if justas == boolc(true) {
            corre(c, &vueltas, true);
        } else if c.f.enteros_cortos {
            let vueltas = c.o.elige(&justas, &vueltas, &u32c(0));
            corre(c, &vueltas, true);
            return c.o.dos(Op::Shl, &vueltas, &u32c(2));
        } else {
            let [si, no] = [true, false].map(|justo| {
                c.o.abre();
                corre(c, &vueltas, justo);
                c.o.cierra()
            });
            c.o.pon(Inst::Si { c: justas, si, no });
        }
        c.o.y(n, &u32c(!3))
    }
}

/// Lo que hace falta para seguir un operando hasta su lectura.
struct Ve<'c, 'b> {
    c: &'c Copia<'b>,
    n: &'c Nido,
    i: V,
    dentro: HashSet<V>,
    lecturas: HashMap<V, (usize, Arg)>,
}

impl Ve<'_, '_> {
    fn fijo(&self, a: &Arg) -> bool {
        !matches!(a, Arg::V(v) if self.dentro.contains(v))
    }

    fn carril(&self, a: &Arg) -> Option<Carril> {
        let Arg::V(v) = a else { return None };
        let t = &self.c.tipos[*v as usize];
        if let Some((buf, i)) = self.lecturas.get(v) {
            if t.bits() != 8 || self.c.bufs[*buf].atomico {
                return None;
            }
            let Arg::V(i) = i else { return None };
            let base = if *i == self.i {
                None
            } else {
                let (Op::Suma, m) = self.n.defs.get(i)? else { return None };
                let otro = if m[0] == Arg::V(self.i) { &m[1] } else if m[1] == Arg::V(self.i) { &m[0] } else { return None };
                Some(otro.clone()).filter(|x| self.fijo(x))
            };
            if base.is_none() && *i != self.i {
                return None;
            }
            return Some(Carril { buf: *buf, base, retoques: vec![], rango: extremos(t) });
        }
        let (op, m) = self.n.defs.get(v)?;
        if !t.es_int() || t.bits() > 32 {
            return None;
        }
        let mut l = self.carril(&m[0])?;
        match (op, m.get(1)) {
            (Op::Conv, None) => return cabe(l.rango, extremos(t)).then_some(l),
            _ if l.rango.0 < 0 => return None,
            (Op::Y, Some(Arg::C(k))) => {
                let k = (k.bits & 255) as u32;
                l.retoques.push(Retoque::Y(k));
                l.rango.1 = l.rango.1.min(k.into());
            }
            (Op::Shr, Some(k)) if self.fijo(k) => {
                if let Arg::C(k) = k {
                    l.rango.1 >>= k.bits.min(8);
                }
                l.retoques.push(Retoque::Shr(k.clone()));
            }
            _ => return None,
        }
        Some(l)
    }
}

impl Carril {
    fn palabra(&self, c: &mut Copia, k: &Arg, base: Option<&Arg>, justo: bool) -> Arg {
        let lee = |c: &mut Copia, i: Arg| c.lee_una(self.buf, i, Leida::Palabra, &U32);
        let mut w = match base {
            None => lee(c, k.clone()),
            Some(x) => {
                let de = c.o.dos(Op::Shr, x, &u32c(2));
                let i = c.o.dos(Op::Suma, &de, k);
                let w = lee(c, i.clone());
                if justo {
                    w
                } else {
                    let s = c.o.y(x, &u32c(3));
                    let s = c.o.dos(Op::Shl, &s, &u32c(3));
                    let i = c.o.dos(Op::Suma, &i, &u32c(1));
                    let otra = lee(c, i);
                    // Si no hay nada que mover, la segunda palabra tiene que desaparecer, y mover 32 de una vez no la quita.
                    let otra = c.o.dos(Op::Shl, &otra, &u32c(1));
                    let falta = c.o.dos(Op::Resta, &u32c(31), &s);
                    let (x, y) = (c.o.dos(Op::Shr, &w, &s), c.o.dos(Op::Shl, &otra, &falta));
                    c.o.o(&x, &y)
                }
            }
        };
        for r in &self.retoques {
            w = match r {
                Retoque::Y(m) => c.o.y(&w, &u32c(m * 0x0101_0101)),
                Retoque::Shr(k) => {
                    let k = c.arg(k);
                    // Los bits que entran del byte de al lado se quitan.
                    let m = c.o.dos(Op::Shr, &u32c(0xff), &k);
                    let m = c.o.dos(Op::Mul, &m, &u32c(0x0101_0101));
                    let x = c.o.dos(Op::Shr, &w, &k);
                    c.o.y(&x, &m)
                }
            };
        }
        w
    }
}

// --- 2. Las lecturas ------------------------------------------------------------------------------------------------------------

/// Mira el índice, atrapa si se sale y entonces no lee.
fn comprueba(c: &mut Copia, inst: &Inst) -> bool {
    let Inst::Lee { v, buf, i, mirado: false } = inst else { return false };
    let i = c.arg(i);
    let largo = Arg::V(c.var(c.bufs[*buf].largo.expect("se lee por un índice")));
    let t = c.ty(*v);
    let fuera = c.o.cmp(Op::Ge, &i, &largo);
    c.o.trampa(&fuera, TRAP_INDEX_OUT_OF_BOUNDS);
    let pares = c.f.pares();
    let r = c.o.si(&fuera, &t, |_| cero(&t), |o| {
        let i = if pares { o.conv(&i, &U32) } else { i };
        o.lee(*buf, &i, true, &t)
    });
    c.mapa.insert(*v, r);
    true
}

// --- 3. Lo que no hay -----------------------------------------------------------------------------------------------------------

/// Los desbordes, la mitad alta de un producto y las cuentas de unos y ceros, con operaciones corrientes.
fn desbordes(c: &mut Copia, inst: &Inst) -> bool {
    let Inst::Haz { v, op, args, .. } = inst else { return false };
    let t = c.era(&args[0]);
    let a: Vec<Arg> = args.iter().map(|a| c.arg(a)).collect();
    let f = c.f;
    let o = &mut c.o;
    let r = match op {
        // Los que no existen ya se parten luego.
        Op::Unos | Op::CerosAltos | Op::CerosBajos if f.cuenta_en_32 && t.bits() != 32 && legal(f, &t) == t => cuenta(o, *op, &a[0], &t),
        Op::MulAlta if f.pares() => o.haz(Op::Llama(Ayuda::MulAlta), &a, &U32),
        Op::MulAlta => {
            let (x, y) = (o.conv(&a[0], &U64), o.conv(&a[1], &U64));
            let p = o.dos(Op::Mul, &x, &y);
            let p = o.haz(Op::Shr, &[p, u32c(32)], &U64);
            o.conv(&p, &U32)
        }
        Op::DesbordaSuma | Op::DesbordaResta => {
            let resta = *op == Op::DesbordaResta;
            let s = o.dos(if resta { Op::Resta } else { Op::Suma }, &a[0], &a[1]);
            if t.signo() {
                // El signo del resultado no es el que tocaba.
                let otro = if resta { &a[0] } else { &s };
                let (x, y) = (o.dos(Op::Xor, &a[0], &s), o.dos(Op::Xor, &a[1], otro));
                let m = o.y(&x, &y);
                o.cmp(Op::Lt, &m, &cero(&t))
            } else if resta {
                o.cmp(Op::Lt, &a[0], &a[1])
            } else {
                o.cmp(Op::Lt, &s, &a[0])
            }
        }
        Op::DesbordaMul if t.bits() == 64 => o.haz(Op::Llama(Ayuda::DesbordaMul { signo: t.signo() }), &a, &Tipo::Bool),
        Op::DesbordaMul if t.bits() < 32 || !f.pares() => {
            // Cabe entero en el doble de bits.
            let doble = Tipo::Int { signo: t.signo(), bits: if t.bits() < 32 { 32 } else { 64 } };
            let (x, y) = (o.conv(&a[0], &doble), o.conv(&a[1], &doble));
            let p = o.dos(Op::Mul, &x, &y);
            let q = o.conv(&p, &t);
            let q = o.conv(&q, &doble);
            o.cmp(Op::Ne, &p, &q)
        }
        Op::DesbordaMul if !t.signo() => {
            let h = o.haz(Op::Llama(Ayuda::MulAlta), &a, &U32);
            o.cmp(Op::Ne, &h, &u32c(0))
        }
        Op::DesbordaMul => {
            // Con los valores absolutos: pasa de 2^31, o llega y el resultado es positivo.
            let abs = |o: &mut Obra, x: &Arg| {
                let m = o.uno(Op::Abs, x);
                o.bits(&m, &U32)
            };
            let m = [abs(o, &a[0]), abs(o, &a[1])];
            let s = o.dos(Op::Xor, &a[0], &a[1]);
            let negativo = o.cmp(Op::Lt, &s, &cero(&I32));
            let tope = o.elige(&negativo, &u32c(1 << 31), &u32c((1 << 31) - 1));
            let (h, l) = (o.haz(Op::Llama(Ayuda::MulAlta), &m, &U32), o.dos(Op::Mul, &m[0], &m[1]));
            let (x, y) = (o.cmp(Op::Ne, &h, &u32c(0)), o.cmp(Op::Gt, &l, &tope));
            o.o(&x, &y)
        }
        _ => return false,
    };
    c.mapa.insert(*v, r);
    true
}

/// Los unos o los ceros de un entero que no es de 32 bits, contados en 32.
fn cuenta(o: &mut Obra, op: Op, x: &Arg, t: &Tipo) -> Arg {
    let x = o.bits(x, &t.sin_signo());
    let r = if t.bits() < 32 {
        let x = o.conv(&x, &U32);
        cuenta_corta(o, op, &x, t.bits())
    } else {
        let h = o.dos(Op::Shr, &x, &u32c(32));
        let m = Mitades(o.conv(&x, &U32), o.conv(&h, &U32));
        m.cuenta(o, op)
    };
    o.conv(&r, t)
}

/// De un `u32` con un entero de `n` bits.
fn cuenta_corta(o: &mut Obra, op: Op, x: &Arg, n: u32) -> Arg {
    match op {
        Op::CerosAltos => {
            let r = o.uno(op, x);
            o.dos(Op::Resta, &r, &u32c(32 - n))
        }
        Op::CerosBajos => {
            // Un uno justo encima para el cero.
            let x = o.o(x, &u32c(1 << n));
            o.uno(op, &x)
        }
        _ => o.uno(op, x),
    }
}

/// El tipo en que se guarda uno que no hay.
fn legal(f: &'static Ficha, t: &Tipo) -> Tipo {
    match t {
        Tipo::Int { bits: 64, .. } if f.pares() => Tipo::Par,
        Tipo::Int { signo, bits: 8 | 16 } if !f.enteros_cortos => Tipo::Int { signo: *signo, bits: 32 },
        _ => t.clone(),
    }
}

/// El tipo de un campo de un registro, o de un escalar de fuera, que ya se sabe que se puede usar.
pub(crate) fn campo(m: &osir_core::Module, f: &'static Ficha, t: &osir_core::TypeExpr) -> Tipo {
    legal(f, &super::baja::tipo(m, f, t).expect("ya se ha mirado"))
}

/// Los enteros de 64 bits en dos de 32, y los de 8 y 16 en uno de 32 que siempre guarda el valor ya recortado.
fn legaliza(c: &mut Copia, inst: &Inst) -> bool {
    match inst {
        Inst::Haz { v, op, args, .. } => {
            let (t, de) = (c.tipos[*v as usize].clone(), c.era(&args[if *op == Op::Elige { 1 } else { 0 }]));
            let falta = |t: &Tipo| legal(c.f, t) != *t;
            if !falta(&t) && !falta(&de) || matches!(op, Op::Llama(_) | Op::Campo(_)) {
                return false;
            }
            let a: Vec<Arg> = args.iter().map(|a| c.arg(a)).collect();
            let ancho = |t: &Tipo| t.es_int() && t.bits() == 64;
            let r = if c.f.pares() && (ancho(&t) || ancho(&de)) { par(&mut c.o, *op, &a, &de, &t, c.f) } else { corto(&mut c.o, *op, &a, &de, &t) };
            c.mapa.insert(*v, r);
            true
        }
        // Un contador con signo de 64 bits se cuenta sin él, corrido para que el orden sea el mismo.
        Inst::Para { i, desde, hasta, cuerpo } if c.f.pares() && c.tipos[*i as usize] == (Tipo::Int { signo: true, bits: 64 }) => {
            let corre = |o: &mut Obra, x: &Arg| {
                let m = Mitades::de(o, x);
                let h = o.dos(Op::Xor, &m.1, &u32c(1 << 31));
                Mitades(m.0, h).une(o)
            };
            let (desde, hasta) = (c.arg(desde), c.arg(hasta));
            let (desde, hasta) = (corre(&mut c.o, &desde), corre(&mut c.o, &hasta));
            let j = c.o.valor(Tipo::Par);
            c.o.abre();
            let x = corre(&mut c.o, &Arg::V(j));
            c.mapa.insert(*i, x);
            c.bloque(cuerpo);
            let cuerpo = c.o.cierra();
            c.o.pon(Inst::Para { i: j, desde, hasta, cuerpo });
            true
        }
        // Un elemento de 8 o 16 bits sale de su palabra.
        Inst::Lee { v, buf, i, .. } if !c.f.enteros_cortos && c.tipos[*v as usize].es_int() && c.tipos[*v as usize].bits() < 32 => {
            let t = c.tipos[*v as usize].clone();
            let i = c.arg(i);
            let o = &mut c.o;
            let por = 32 / t.bits();
            let w = o.valor(U32);
            let de = o.dos(Op::Div, &i, &u32c(por));
            o.pon(Inst::LeePalabra { v: w, buf: *buf, i: de });
            let k = o.dos(Op::Resto, &i, &u32c(por));
            let k = o.dos(Op::Mul, &k, &u32c(t.bits()));
            let x = o.dos(Op::Shr, &Arg::V(w), &k);
            let r = recorta(o, &x, &t);
            c.mapa.insert(*v, r);
            true
        }
        _ => false,
    }
}

/// El valor de `t` que hay en los bits bajos de `x`, en un registro de 32 con el signo de `t`.
fn recorta(o: &mut Obra, x: &Arg, t: &Tipo) -> Arg {
    let r = o.bits(x, &Tipo::Int { signo: t.signo(), bits: 32 });
    match t.bits() {
        32 => r,
        n if t.signo() => {
            let k = u32c(32 - n);
            let r = o.dos(Op::Shl, &r, &k);
            o.dos(Op::Shr, &r, &k)
        }
        n => o.y(&r, &u32c(mascara(n) as u32)),
    }
}

fn corto(o: &mut Obra, op: Op, a: &[Arg], de: &Tipo, t: &Tipo) -> Arg {
    let r32 = Tipo::Int { signo: t.signo(), bits: 32 };
    let r32 = if t.es_int() { &r32 } else { t };
    match op {
        Op::Suma | Op::Resta | Op::Mul | Op::Shl | Op::Neg | Op::No | Op::Abs => {
            let r = o.haz(op, a, r32);
            recorta(o, &r, t)
        }
        Op::Unos | Op::CerosAltos | Op::CerosBajos => {
            let x = recorta(o, &a[0], &de.sin_signo());
            let r = cuenta_corta(o, op, &x, de.bits());
            o.bits(&r, r32)
        }
        Op::Conv if de.es_int() && t.es_int() => {
            let (x, y) = (extremos(de), extremos(t));
            if cabe(x, y) || t.bits() == 32 { o.bits(&a[0], r32) } else { recorta(o, &a[0], t) }
        }
        Op::Bits if de.es_int() && t.es_int() => recorta(o, &a[0], t),
        _ => o.haz(op, a, r32),
    }
}

/// Las dos mitades de un entero de 64 bits.
#[derive(Clone)]
struct Mitades(Arg, Arg);

impl Mitades {
    fn de(o: &mut Obra, x: &Arg) -> Self {
        Mitades(o.haz(Op::Baja, std::slice::from_ref(x), &U32), o.haz(Op::Alta, std::slice::from_ref(x), &U32))
    }
    fn une(&self, o: &mut Obra) -> Arg {
        o.haz(Op::Une, &[self.0.clone(), self.1.clone()], &Tipo::Par)
    }
    fn cada(&self, b: &Self, o: &mut Obra, op: Op) -> Self {
        Mitades(o.dos(op, &self.0, &b.0), o.dos(op, &self.1, &b.1))
    }
    fn elige(o: &mut Obra, c: &Arg, a: &Self, b: &Self) -> Self {
        Mitades(o.elige(c, &a.0, &b.0), o.elige(c, &a.1, &b.1))
    }
    fn resta(&self, o: &mut Obra, b: &Self) -> Self {
        let llevo = o.cmp(Op::Lt, &self.0, &b.0);
        let llevo = o.elige(&llevo, &u32c(1), &u32c(0));
        let l = o.dos(Op::Resta, &self.0, &b.0);
        let h = o.dos(Op::Resta, &self.1, &b.1);
        Mitades(l, o.dos(Op::Resta, &h, &llevo))
    }
    fn negado(&self, o: &mut Obra) -> Self {
        Mitades(u32c(0), u32c(0)).resta(o, self)
    }
    fn negativo(&self, o: &mut Obra) -> Arg {
        o.cmp(Op::Ge, &self.1, &u32c(1 << 31))
    }
    fn absoluto(&self, o: &mut Obra) -> Self {
        let (c, n) = (self.negativo(o), self.negado(o));
        Mitades::elige(o, &c, &n, self)
    }
    /// Los unos o los ceros de las dos.
    fn cuenta(&self, o: &mut Obra, op: Op) -> Arg {
        let (cerca, lejos) = if op == Op::CerosAltos { (&self.1, &self.0) } else { (&self.0, &self.1) };
        let (x, y) = (o.uno(op, cerca), o.uno(op, lejos));
        if op == Op::Unos {
            return o.dos(Op::Suma, &x, &y);
        }
        let nada = o.cmp(Op::Eq, cerca, &u32c(0));
        let y = o.dos(Op::Suma, &y, &u32c(32));
        o.elige(&nada, &y, &x)
    }
    /// `self < b`, o `self <= b` si `o_igual`.
    fn menor(&self, o: &mut Obra, b: &Self, signo: bool, o_igual: bool) -> Arg {
        let (mut x, mut y) = (self.1.clone(), b.1.clone());
        let igual = o.cmp(Op::Eq, &x, &y);
        if signo {
            (x, y) = (o.bits(&x, &I32), o.bits(&y, &I32));
        }
        let alta = o.cmp(Op::Lt, &x, &y);
        let baja = o.cmp(if o_igual { Op::Le } else { Op::Lt }, &self.0, &b.0);
        let empata = o.y(&igual, &baja);
        o.o(&alta, &empata)
    }
}

/// Una operación con algún entero de 64 bits. `a` ya viene partido.
fn par(o: &mut Obra, op: Op, a: &[Arg], de: &Tipo, t: &Tipo, f: &'static Ficha) -> Arg {
    let signo = de.signo();
    if de.bits() != 64 || !de.es_int() {
        // De otro tipo a 64 bits.
        let r = match (op, de) {
            (Op::Conv, Tipo::Int { signo: false, .. }) => Mitades(a[0].clone(), u32c(0)),
            (Op::Conv, Tipo::Int { .. }) => {
                let h = o.haz(Op::Shr, &[a[0].clone(), u32c(31)], &I32);
                Mitades(o.bits(&a[0], &U32), o.bits(&h, &U32))
            }
            (Op::Conv, _) if t.signo() => {
                let menos = o.cmp(Op::Lt, &a[0], &cero(de));
                let abs = o.uno(Op::Abs, &a[0]);
                let r = o.haz(Op::Llama(Ayuda::RealAPar), &[abs], &Tipo::Par);
                let r = Mitades::de(o, &r);
                let n = r.negado(o);
                Mitades::elige(o, &menos, &n, &r)
            }
            (Op::Conv, _) => return o.haz(Op::Llama(Ayuda::RealAPar), a, &Tipo::Par),
            _ => unreachable!("{op:?} no da un entero de 64 bits"),
        };
        return r.une(o);
    }
    let m: Vec<Mitades> = a.iter().map(|x| if o.ty(x) == Tipo::Par { Mitades::de(o, x) } else { Mitades(x.clone(), u32c(0)) }).collect();
    let r = match op {
        Op::Suma => {
            let l = o.dos(Op::Suma, &m[0].0, &m[1].0);
            // Sumar cero no lleva nada, y así se ve.
            let llevo = if m[1].0 == u32c(0) { boolc(false) } else { o.cmp(Op::Lt, &l, &m[1].0) };
            let llevo = o.elige(&llevo, &u32c(1), &u32c(0));
            let h = o.dos(Op::Suma, &m[0].1, &m[1].1);
            Mitades(l, o.dos(Op::Suma, &h, &llevo))
        }
        Op::Resta => m[0].resta(o, &m[1]),
        Op::Mul => {
            let l = o.dos(Op::Mul, &m[0].0, &m[1].0);
            let h = o.dos(Op::MulAlta, &m[0].0, &m[1].0);
            let h = if let Arg::C(_) = h { h } else { o.haz(Op::Llama(Ayuda::MulAlta), &[m[0].0.clone(), m[1].0.clone()], &U32) };
            let (x, y) = (o.dos(Op::Mul, &m[0].0, &m[1].1), o.dos(Op::Mul, &m[0].1, &m[1].0));
            let h = o.dos(Op::Suma, &h, &x);
            Mitades(l, o.dos(Op::Suma, &h, &y))
        }
        Op::Div | Op::Resto => {
            let que = Op::Llama(if op == Op::Div { Ayuda::DivPar } else { Ayuda::RestoPar });
            if !signo {
                return o.haz(que, a, &Tipo::Par);
            }
            let (x, y) = (m[0].absoluto(o).une(o), m[1].absoluto(o).une(o));
            let q = o.haz(que, &[x, y], &Tipo::Par);
            let q = Mitades::de(o, &q);
            let mut menos = m[0].negativo(o);
            if op == Op::Div {
                let otro = m[1].negativo(o);
                menos = o.cmp(Op::Ne, &menos, &otro);
            }
            let n = q.negado(o);
            Mitades::elige(o, &menos, &n, &q)
        }
        Op::Min | Op::Max => {
            let c = m[0].menor(o, &m[1], signo, false);
            let (x, y) = if op == Op::Min { (&m[0], &m[1]) } else { (&m[1], &m[0]) };
            Mitades::elige(o, &c, x, y)
        }
        Op::Y | Op::O | Op::Xor => m[0].cada(&m[1], o, op),
        Op::No => Mitades(o.no(&m[0].0), o.no(&m[0].1)),
        Op::Neg => m[0].negado(o),
        Op::Abs => m[0].absoluto(o),
        Op::Shl | Op::Shr => {
            let k = &a[1];
            let (s, pasa) = (o.y(k, &u32c(31)), o.cmp(Op::Ge, k, &u32c(32)));
            let resto = o.dos(Op::Xor, &s, &u32c(31));
            let Mitades(l, h) = &m[0];
            if op == Op::Shl {
                let nl = o.dos(Op::Shl, l, &s);
                let sube = o.dos(Op::Shr, l, &u32c(1));
                let sube = o.dos(Op::Shr, &sube, &resto);
                let nh = o.dos(Op::Shl, h, &s);
                let nh = o.o(&nh, &sube);
                Mitades(o.elige(&pasa, &u32c(0), &nl), o.elige(&pasa, &nl, &nh))
            } else {
                let mueve = |o: &mut Obra, k: &Arg| {
                    if !signo {
                        return o.dos(Op::Shr, h, k);
                    }
                    let x = o.bits(h, &I32);
                    let x = o.haz(Op::Shr, &[x, k.clone()], &I32);
                    o.bits(&x, &U32)
                };
                let (nh, relleno) = (mueve(o, &s), if signo { mueve(o, &u32c(31)) } else { u32c(0) });
                let baja = o.dos(Op::Shl, h, &u32c(1));
                let baja = o.dos(Op::Shl, &baja, &resto);
                let nl = o.dos(Op::Shr, l, &s);
                let nl = o.o(&nl, &baja);
                Mitades(o.elige(&pasa, &nh, &nl), o.elige(&pasa, &relleno, &nh))
            }
        }
        Op::Eq | Op::Ne => {
            let (x, y) = (o.cmp(op, &m[0].0, &m[1].0), o.cmp(op, &m[0].1, &m[1].1));
            return if op == Op::Eq { o.y(&x, &y) } else { o.o(&x, &y) };
        }
        Op::Lt => return m[0].menor(o, &m[1], signo, false),
        Op::Le => return m[0].menor(o, &m[1], signo, true),
        Op::Gt => return m[1].menor(o, &m[0], signo, false),
        Op::Ge => return m[1].menor(o, &m[0], signo, true),
        Op::Elige => Mitades::elige(o, &a[0], &m[1], &m[2]),
        Op::Unos | Op::CerosAltos | Op::CerosBajos => Mitades(m[0].cuenta(o, op), u32c(0)),
        Op::Conv | Op::Bits if t.es_int() && t.bits() == 64 => return a[0].clone(),
        Op::Conv if t.es_int() => {
            return if t.bits() < 32 && f.enteros_cortos { o.conv(&m[0].0, t) } else { recorta(o, &m[0].0, t) };
        }
        Op::Conv if signo => {
            let x = m[0].absoluto(o).une(o);
            let r = o.haz(Op::Llama(Ayuda::ParAReal), &[x], t);
            let (c, n) = (m[0].negativo(o), o.uno(Op::Neg, &r));
            return o.elige(&c, &n, &r);
        }
        Op::Conv => return o.haz(Op::Llama(Ayuda::ParAReal), a, t),
        _ => unreachable!("{op:?} con enteros de 64 bits"),
    };
    r.une(o)
}

// --- Limpieza -------------------------------------------------------------------------------------------------------------------

/// Quita lo que no se usa: cuentas, lecturas ya miradas y variables que nadie lee.
pub(crate) fn limpia(mut b: Vec<Inst>, fuera: &[Arg]) -> Vec<Inst> {
    loop {
        let mut leidas = HashSet::new();
        hay_leidas(&b, &mut leidas);
        let mut vivos: HashSet<V> = fuera.iter().filter_map(|a| if let Arg::V(v) = a { Some(*v) } else { None }).collect();
        let (antes, nuevo) = (cuantas(&b), barre(b, &mut vivos, &leidas));
        b = nuevo;
        if cuantas(&b) == antes {
            return b;
        }
    }
}

fn cuantas(b: &[Inst]) -> usize {
    b.iter()
        .map(|i| match i {
            Inst::Si { si, no, .. } => 1 + cuantas(si) + cuantas(no),
            Inst::Para { cuerpo, .. } => 1 + cuantas(cuerpo),
            _ => 1,
        })
        .sum()
}

fn hay_leidas(b: &[Inst], l: &mut HashSet<V>) {
    for i in b {
        match i {
            Inst::LeeVar { de, .. } => {
                l.insert(*de);
            }
            Inst::Si { si, no, .. } => {
                hay_leidas(si, l);
                hay_leidas(no, l);
            }
            Inst::Para { cuerpo, .. } => hay_leidas(cuerpo, l),
            _ => {}
        }
    }
}

fn barre(b: Vec<Inst>, vivos: &mut HashSet<V>, leidas: &HashSet<V>) -> Vec<Inst> {
    let mut r = Vec::with_capacity(b.len());
    for i in b.into_iter().rev() {
        let i = match i {
            Inst::Haz { v, .. } | Inst::Lee { v, mirado: true, .. } | Inst::LeePalabra { v, .. } | Inst::LeeVar { v, .. } | Inst::LeeGrupo { v, .. } if !vivos.contains(&v) => continue,
            Inst::LeeCuatro { vs, .. } if !vs.iter().any(|v| vivos.contains(v)) => continue,
            Inst::Var { v, .. } | Inst::PonVar { v, .. } if !leidas.contains(&v) => continue,
            Inst::Si { c, si, no } => {
                let (no, si) = (barre(no, vivos, leidas), barre(si, vivos, leidas));
                if si.is_empty() && no.is_empty() {
                    continue;
                }
                Inst::Si { c, si, no }
            }
            Inst::Para { i, desde, hasta, cuerpo } => {
                let cuerpo = barre(cuerpo, vivos, leidas);
                if cuerpo.is_empty() {
                    continue;
                }
                Inst::Para { i, desde, hasta, cuerpo }
            }
            i => i,
        };
        vivos.extend(args(&i).into_iter().filter_map(|a| if let Arg::V(v) = a { Some(*v) } else { None }));
        r.push(i);
    }
    r.reverse();
    r
}
