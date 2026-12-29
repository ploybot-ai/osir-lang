//! De expresiones a texto OSIR: bucles, memoria temporal, funciones y llamadas.

use super::expr::{self, Bin, Cmp, Ex, N, Trozo, Ty, Un, cte, lin, mira_trozo, num_var, trozo, u, var};
use super::modelo::{Dt, mascara};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;

/// Un peso de hasta estos bytes va escrito en el módulo; uno mayor es un parámetro.
pub const INCRUSTA: u64 = 16 << 10;

/// Posición dentro de un tensor: valores que cubren tramos seguidos de dimensiones.
#[derive(Clone)]
pub struct Ix {
    forma: Rc<Vec<u64>>,
    tramos: Vec<(usize, usize, Ex)>,
}

pub fn producto(f: &[u64]) -> u64 {
    f.iter().product()
}

impl Ix {
    pub fn de_lin(forma: &Rc<Vec<u64>>, l: Ex) -> Ix {
        Ix { forma: forma.clone(), tramos: vec![(0, forma.len(), l)] }
    }
    pub fn de_co(forma: &Rc<Vec<u64>>, co: &[Ex]) -> Ix {
        debug_assert_eq!(forma.len(), co.len());
        Ix { forma: forma.clone(), tramos: co.iter().enumerate().map(|(i, &e)| (i, i + 1, e)).collect() }
    }
    pub fn de_tramos(forma: &Rc<Vec<u64>>, tramos: Vec<(usize, usize, Ex)>) -> Ix {
        Ix { forma: forma.clone(), tramos }
    }
    pub fn rango(&self) -> usize {
        self.forma.len()
    }
    pub fn lin(&self) -> Ex {
        self.tramo(0, self.forma.len())
    }
    /// Índice dentro de las dimensiones `a..b`, como si fueran una.
    pub fn tramo(&self, a: usize, b: usize) -> Ex {
        let mut ts = Vec::new();
        for &(s, t, e) in &self.tramos {
            let (lo, hi) = (a.max(s), b.min(t));
            if lo >= hi {
                continue;
            }
            let mut x = e / u(producto(&self.forma[hi..t]).max(1));
            if lo > s {
                x = x % u(producto(&self.forma[lo..hi]).max(1));
            }
            ts.push((x, producto(&self.forma[hi..b]) as i64));
        }
        lin(ts, 0)
    }
    pub fn co(&self, k: usize) -> Ex {
        self.tramo(k, k + 1)
    }
    pub fn cos(&self) -> Vec<Ex> {
        (0..self.rango()).map(|k| self.co(k)).collect()
    }
}

pub type Calcula = Rc<dyn Fn(&Ix) -> Ex>;
/// Cuenta de la fila y la posición dentro de ella.
pub type Calcula2 = Box<dyn Fn(Ex, Ex) -> Ex>;

#[derive(Clone)]
pub enum Fuente {
    /// Está en memoria (o es una constante), en orden.
    Trozo(u32),
    /// Se calcula al leerlo. La celda guarda su copia en memoria, si ya se ha hecho.
    Vaga(Calcula, Rc<RefCell<Option<u32>>>),
    Textos(Rc<Vec<Vec<u8>>>),
    /// Ya está escrito en una salida de la función: no se puede volver a leer.
    Escrita,
}

/// Dimensión cuyo tamaño solo se sabe al ejecutar: la forma declara el máximo.
#[derive(Clone, Copy, Debug)]
pub struct Variable {
    pub dim: usize,
    pub valor: Ex,
}

#[derive(Clone)]
pub struct Tensor {
    pub dt: Dt,
    pub forma: Rc<Vec<u64>>,
    pub f: Fuente,
    pub var: Option<Variable>,
    /// Los mismos elementos con las dimensiones más partidas, si la cuenta va por ellas: dice de
    /// qué largo conviene hacer las filas.
    pub filas: Rc<Vec<u64>>,
    /// Es un producto de matrices: en un solo bucle plano el compilador lo reconoce, con sus
    /// lotes y con lo que se haga después a cada elemento.
    pub plano: bool,
    fun: u32,
}

/// El tipo con el que se calcula: los flotantes de menos de 32 bits, en `f32`.
pub fn ty_cuenta(d: Dt) -> Ty {
    match d {
        Dt::F32 | Dt::F16 | Dt::Bf16 => Ty::F32,
        Dt::F64 => Ty::F64,
        Dt::Bool => Ty::Bool,
        Dt::I8 | Dt::I4 | Dt::I2 => Ty::I8,
        Dt::I16 => Ty::I16,
        Dt::I32 => Ty::I32,
        Dt::I64 => Ty::I64,
        Dt::U16 => Ty::U16,
        Dt::U32 => Ty::U32,
        Dt::U64 => Ty::U64,
        _ => Ty::U8,
    }
}

/// El tipo con el que se guarda.
pub fn ty_guarda(d: Dt) -> Ty {
    match d {
        Dt::F16 => Ty::F16,
        Dt::Bf16 => Ty::U16,
        Dt::Bool => Ty::U8,
        _ => ty_cuenta(d),
    }
}

pub fn decodifica(d: Dt, x: Ex) -> Ex {
    match d {
        Dt::F16 => x.como(Ty::F32),
        Dt::Bf16 => x.como(Ty::U32).shl(16).de_bits(Ty::F32),
        Dt::Bool => x.distinto(x.k(0.0)),
        _ => x,
    }
}

pub fn codifica(d: Dt, x: Ex) -> Ex {
    match d {
        Dt::F16 => x.como(Ty::F16),
        Dt::Bf16 => {
            // Al más cercano, y en el empate, al par. Los NaN siguen siéndolo.
            let b = x.a_bits();
            let par = b.shr(16) & b.k(1.0);
            let r = (b + b.k(f64::from(0x7fff)) + par).shr(16);
            x.es_nan().si(b.k(f64::from(0x7fc0)), r).como(Ty::U16)
        }
        Dt::Bool => x.como(Ty::U8),
        Dt::I4 => x.shl(4).shr(4),
        Dt::I2 => x.shl(6).shr(6),
        Dt::U4 => x & x.k(15.0),
        Dt::U2 => x & x.k(3.0),
        _ => x,
    }
}

/// El valor como quedaría después de guardarlo y volverlo a leer.
pub fn redondea(d: Dt, x: Ex) -> Ex {
    match d {
        Dt::F16 | Dt::Bf16 | Dt::I4 | Dt::I2 | Dt::U4 | Dt::U2 => decodifica(d, codifica(d, x)),
        _ => x,
    }
}

impl Tensor {
    pub fn n(&self) -> u64 {
        producto(&self.forma)
    }
    pub fn r(&self) -> usize {
        self.forma.len()
    }
    pub fn ty(&self) -> Ty {
        ty_cuenta(self.dt)
    }
    pub fn trozo(&self) -> Option<u32> {
        match &self.f {
            Fuente::Trozo(t) => Some(*t),
            Fuente::Vaga(_, c) => *c.borrow(),
            _ => None,
        }
    }
    pub fn es_cte(&self) -> bool {
        matches!(self.f, Fuente::Textos(_)) || self.trozo().is_some_and(|t| mira_trozo(t).cte.is_some())
    }
    /// Los bits de cada elemento, si es constante.
    pub fn bits(&self) -> Option<Rc<Vec<u64>>> {
        self.trozo().and_then(|t| mira_trozo(t).cte)
    }
    pub fn enteros(&self) -> Option<Vec<i64>> {
        let t = ty_guarda(self.dt);
        self.bits().map(|b| b.iter().map(|&x| if t.flotante() { expr::a_f64(t, x) as i64 } else { expr::a_i128(t, x) as i64 }).collect())
    }
    pub fn reales(&self) -> Option<Vec<f64>> {
        let b = self.bits()?;
        Some(match self.dt {
            Dt::Bf16 => b.iter().map(|&x| f64::from(f32::from_bits((x as u32) << 16))).collect(),
            _ => b.iter().map(|&x| expr::a_f64(ty_guarda(self.dt), x)).collect(),
        })
    }
    pub fn lee(&self, ix: &Ix) -> Ex {
        debug_assert_eq!(*ix.forma, *self.forma);
        match &self.f {
            Fuente::Trozo(t) => decodifica(self.dt, expr::lee(*t, ix.lin())),
            Fuente::Vaga(f, c) => match *c.borrow() {
                Some(t) => decodifica(self.dt, expr::lee(t, ix.lin())),
                None => f(ix),
            },
            _ => unreachable!("tensor que no se puede leer"),
        }
    }
    pub fn lee_lin(&self, l: Ex) -> Ex {
        self.lee(&Ix::de_lin(&self.forma, l))
    }
    pub fn lee_co(&self, co: &[Ex]) -> Ex {
        self.lee(&Ix::de_co(&self.forma, co))
    }
    /// Lee para la posición `ix` de un tensor mayor, repitiendo las dimensiones que aquí son 1.
    pub fn lee_difunde(&self, ix: &Ix) -> Ex {
        if self.forma == ix.forma {
            return self.lee(ix);
        }
        let d = ix.rango() - self.r();
        let mut tr = Vec::new();
        let mut a = 0;
        while a < self.r() {
            if self.forma[a] == 1 {
                tr.push((a, a + 1, u(0)));
                a += 1;
                continue;
            }
            let b = (a..self.r()).find(|&k| self.forma[k] == 1).unwrap_or(self.r());
            tr.push((a, b, ix.tramo(a + d, b + d)));
            a = b;
        }
        self.lee(&Ix::de_tramos(&self.forma, tr))
    }
    /// Otra forma con los mismos elementos en el mismo orden.
    pub fn con_forma(&self, forma: Vec<u64>) -> Tensor {
        let forma = Rc::new(forma);
        debug_assert_eq!(producto(&forma), self.n());
        if forma == self.forma {
            return self.clone();
        }
        let f = match (&self.f, self.trozo()) {
            (_, Some(t)) => Fuente::Trozo(t),
            (Fuente::Vaga(..), None) => {
                let t = self.clone();
                Fuente::Vaga(Rc::new(move |ix: &Ix| t.lee_lin(ix.lin())), Rc::default())
            }
            (f, _) => f.clone(),
        };
        Tensor { dt: self.dt, forma, f, var: None, filas: self.filas.clone(), plano: self.plano, fun: self.fun }
    }
}

/// Memoria que se está escribiendo.
pub struct Hueco {
    pub ty: Ty,
    pub n: u64,
    pub nombre: String,
    pub region: String,
    pub tok: String,
    /// Qué salida de la función es, si no es un temporal.
    pub salida: Option<usize>,
}

#[derive(Default)]
struct Bloque {
    texto: String,
    nombres: HashMap<Ex, String>,
    /// Los mismos valores, ya con el contrato del modelo.
    guardados: HashMap<Ex, String>,
    /// La barrera que había al entrar.
    antes: usize,
}

/// Una función que se está escribiendo.
pub struct Fun {
    id: u32,
    pub nombre: String,
    bloques: Vec<Bloque>,
    vars: HashMap<u32, (usize, String)>,
    visibles: HashMap<u32, (String, String)>,
    regiones: Vec<String>,
    params: Vec<String>,
    /// Regiones que la función solo lee, y las que escribe.
    leidas: Vec<String>,
    escritas: Vec<String>,
    donde: Vec<String>,
    pub capturas: Vec<u32>,
    cierres: Vec<String>,
    mundo: String,
    ssa: usize,
    /// Profundidad de la que no se saca nada: dentro de un salto, lo de fuera puede no valer.
    barrera: usize,
    pub salidas: Vec<Option<Hueco>>,
    acabadas: Vec<(String, String)>,
    /// Los valores que no llevan el contrato del modelo.
    ieee: std::collections::HashSet<String>,
}

pub struct Emisor {
    pub sem: String,
    funs: Vec<Fun>,
    pub hechas: Vec<String>,
    plantillas: std::collections::BTreeSet<String>,
    cuenta: u32,
    /// Todo lo que entra es constante: lo que se pueda, se calcula ya.
    pub pliega: bool,
}

impl Emisor {
    pub fn nuevo(sem: &str) -> Emisor {
        Emisor { sem: sem.into(), funs: vec![], hechas: vec![], plantillas: Default::default(), cuenta: 0, pliega: false }
    }

    pub fn tipo(&self, t: Ty) -> String {
        match t {
            Ty::Bool => "bool".into(),
            _ if t.flotante() => format!("{}<{}>", t.corto(), self.sem),
            _ => format!("{}<wrap>", t.corto()),
        }
    }

    pub fn f(&mut self) -> &mut Fun {
        self.funs.last_mut().unwrap()
    }

    pub fn id_fun(&self) -> u32 {
        self.funs.last().map_or(0, |f| f.id)
    }

    pub fn numero(&mut self) -> u32 {
        self.cuenta += 1;
        self.cuenta
    }

    pub fn tensor(&self, dt: Dt, forma: Vec<u64>, f: Fuente) -> Tensor {
        let forma = Rc::new(forma);
        Tensor { dt, filas: forma.clone(), forma, f, var: None, plano: false, fun: self.id_fun() }
    }

    /// Tensor que se calcula al leerlo. El resultado se redondea a `dt`.
    pub fn vago(&self, dt: Dt, forma: Vec<u64>, f: impl Fn(&Ix) -> Ex + 'static) -> Tensor {
        let ty = ty_cuenta(dt);
        let g = move |ix: &Ix| {
            let e = f(ix);
            assert_eq!(e.ty(), ty, "un tensor {} calculado como {:?}", dt.nombre(), e.ty());
            redondea(dt, e)
        };
        self.tensor(dt, forma, Fuente::Vaga(Rc::new(g), Rc::default()))
    }

    pub fn constante(&self, dt: Dt, forma: Vec<u64>, bits: Vec<u64>) -> Tensor {
        debug_assert_eq!(producto(&forma), bits.len() as u64);
        let m = mascara(ty_guarda(dt).bits() as usize);
        let bits = if dt == Dt::I4 || dt == Dt::I2 {
            // En el fichero van sin signo y con 4 o 2 bits.
            let d = if dt == Dt::I4 { 60 } else { 62 };
            bits.iter().map(|&x| ((x << d) as i64 >> d) as u64 & 0xff).collect()
        } else {
            bits.into_iter().map(|x| x & m).collect()
        };
        self.de_bits(dt, forma, Rc::new(bits))
    }

    fn de_bits(&self, dt: Dt, forma: Vec<u64>, bits: Rc<Vec<u64>>) -> Tensor {
        let t = trozo(Trozo { ty: ty_guarda(dt), n: bits.len() as u64, cte: Some(bits) });
        self.tensor(dt, forma, Fuente::Trozo(t))
    }

    pub fn cte_i64(&self, forma: Vec<u64>, v: &[i64]) -> Tensor {
        self.constante(Dt::I64, forma, v.iter().map(|&x| x as u64).collect())
    }

    /// Calcula ya un tensor que solo depende de constantes.
    pub fn resuelve(&self, t: &Tensor) -> Result<Tensor, String> {
        self.calcula(t, 1 << 31)
    }

    /// Lo calcula ya si solo depende de constantes y no es demasiado trabajo; si no, nada.
    pub fn prueba(&self, t: &Tensor) -> Result<Option<Tensor>, String> {
        match self.calcula(t, 1 << 26) {
            Err(e) if e == expr::NO_CTE || e == expr::LARGA => Ok(None),
            r => r.map(Some),
        }
    }

    fn calcula(&self, t: &Tensor, tope: u64) -> Result<Tensor, String> {
        if t.es_cte() {
            return Ok(t.clone());
        }
        let n = t.n();
        if n == 0 {
            return Ok(self.constante(t.dt, t.forma.to_vec(), vec![]));
        }
        let l = if n == 1 { u(0) } else { var(Ty::U64, n) };
        let e = codifica(t.dt, t.lee_lin(l));
        // Lo que depende de la vuelta o de la parte en que se está no es constante.
        if e.libres().iter().any(|&v| n == 1 || v != num_var(l)) {
            return Err(expr::NO_CTE.into());
        }
        let mut c = expr::Cuenta::nueva(e, if n == 1 { &[] } else { std::slice::from_ref(&l) });
        c.tope = tope;
        let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
        for i in 0..n {
            if n > 1 {
                c.da(l, i);
            }
            v.push(c.calcula(e)?);
        }
        Ok(self.de_bits(t.dt, t.forma.to_vec(), Rc::new(v)))
    }

    // ----- Texto ---------------------------------------------------------------------------

    pub fn nuevo_nombre(&mut self) -> String {
        let f = self.f();
        f.ssa += 1;
        format!("%v{}", f.ssa)
    }

    fn escribe(&mut self, prof: usize, linea: &str) {
        let b = &mut self.f().bloques[prof].texto;
        for _ in 0..=prof {
            b.push_str("  ");
        }
        b.push_str(linea);
        b.push('\n');
    }

    pub fn linea(&mut self, l: &str) {
        let p = self.f().bloques.len() - 1;
        self.escribe(p, l);
    }

    fn prof(&mut self, e: Ex) -> usize {
        let f = self.f();
        e.libres().iter().map(|v| f.vars.get(v).unwrap_or_else(|| panic!("variable {v} fuera de su bucle")).0).max().unwrap_or(0).max(f.barrera)
    }

    fn ya_dicho(&mut self, e: Ex) -> Option<String> {
        self.f().bloques.iter().rev().find_map(|b| b.nombres.get(&e).cloned())
    }

    /// Entra en el cuerpo de un salto o de un bucle con estado, y sale con su texto.
    pub fn entra(&mut self) {
        let f = self.f();
        f.bloques.push(Bloque { texto: String::new(), nombres: HashMap::new(), guardados: HashMap::new(), antes: f.barrera });
        f.barrera = f.bloques.len() - 1;
    }
    pub fn sale(&mut self) -> String {
        let b = self.f().bloques.pop().unwrap();
        self.f().barrera = b.antes;
        b.texto
    }

    fn literal(&mut self, t: Ty, b: u64) -> String {
        let ty = self.tipo(t);
        if t == Ty::Bool {
            return if b != 0 { "true".into() } else { "false".into() };
        }
        if t.flotante() {
            let x = expr::a_f64(t, b);
            if x == 0.0 && x.is_sign_positive() {
                return format!("0.0:{ty}");
            }
            if x.is_finite() && (1e-4..1e9).contains(&x.abs()) {
                let s = match t {
                    Ty::F32 => format!("{:?}", x as f32),
                    _ => format!("{x:?}"),
                };
                if !s.contains('e') {
                    return format!("{s}:{ty}");
                }
            }
            return self.una(cte(t, b), format!("{}.from_bits<{}>({b}:{}<wrap>)", t.corto(), self.sem.clone(), t.uint().corto()));
        }
        let v = expr::a_i128(t, b);
        if v >= 0 {
            return format!("{v}:{ty}");
        }
        self.una(cte(t, b), format!("cast<{ty}>({b}:{}<wrap>)", t.uint().corto()))
    }

    /// Da nombre a una constante que no se puede escribir como literal, una vez por función.
    fn una(&mut self, e: Ex, def: String) -> String {
        if let Some(s) = self.f().bloques[0].nombres.get(&e) {
            return s.clone();
        }
        let v = self.nuevo_nombre();
        self.escribe(0, &format!("{v} = {def}"));
        self.f().bloques[0].nombres.insert(e, v.clone());
        v
    }

    /// Escribe lo que haga falta para tener `e` y devuelve cómo nombrarlo. Cada cuenta va en el
    /// bucle más exterior en el que ya se conoce todo lo que usa.
    pub fn valor(&mut self, e: Ex) -> String {
        let v = self.escrito(e);
        if !self.f().ieee.contains(&v) {
            return v;
        }
        let p = self.prof(e);
        if let Some(s) = self.f().bloques[..=p].iter().rev().find_map(|b| b.guardados.get(&e).cloned()) {
            return s;
        }
        let s = self.nuevo_nombre();
        let l = format!("{s} = cast<{}>({v})", self.tipo(e.ty()));
        self.escribe(p, &l);
        self.f().bloques[p].guardados.insert(e, s.clone());
        s
    }

    /// Como [`Self::valor`], sin pasar el resultado al contrato del modelo. El contrato es para las
    /// sumas largas, que son las que ganan con otro orden: lo demás se hace siempre en `ieee754`.
    /// Con `reassoc`, LLVM podría deshacer los redondeos a propósito de `mates.rs`
    /// (`(x + 1,5·2²³) − 1,5·2²³`), y así cada función da los mismos bits con cualquier contrato.
    fn escrito(&mut self, e: Ex) -> String {
        self.escrito_con(e, false)
    }

    fn escrito_con(&mut self, e: Ex, suma: bool) -> String {
        let n = e.n();
        match &n {
            N::Cte(t, b) => return self.literal(*t, *b),
            N::Var(_, i) => return self.f().vars[i].1.clone(),
            _ => {}
        }
        if let Some(s) = self.ya_dicho(e) {
            return s;
        }
        let p = self.prof(e);
        let ty = e.ty();
        let t = ty.corto();
        let ieee = ty.flotante() && !suma && self.sem != "ieee754" && matches!(n, N::Un(..) | N::Bin(..) | N::Fma(..) | N::DeBits(..));
        let sem = if ieee { "ieee754".into() } else if ty.flotante() { self.sem.clone() } else { "wrap".into() };
        let def = match &n {
            N::Cte(..) | N::Var(..) => unreachable!(),
            N::Un(o, a) => {
                let (ta, x) = (a.ty(), self.escrito(*a));
                let s = if ta.flotante() { sem.clone() } else { "wrap".into() };
                match o {
                    Un::Not => format!("{t}.not({x})"),
                    Un::EsNan => format!("{}.is_nan({x})", ta.corto()),
                    Un::EsInf => format!("{}.is_inf({x})", ta.corto()),
                    Un::Popcount => format!("{t}.popcount({x})"),
                    Un::Clz => format!("{t}.clz({x})"),
                    _ => {
                        let o = match o {
                            Un::Neg => "neg",
                            Un::Abs => "abs",
                            Un::Sqrt => "sqrt",
                            Un::Floor => "floor",
                            Un::Ceil => "ceil",
                            Un::Exp => "exp",
                            _ => "log",
                        };
                        format!("{t}.{o}<{s}>({x})")
                    }
                }
            }
            N::Bin(o, a, b) => {
                let (x, y) = (self.escrito(*a), self.escrito(*b));
                match o {
                    Bin::And | Bin::Or | Bin::Xor => format!("{t}.{}({x}, {y})", nombre_bin(*o)),
                    Bin::Min | Bin::Max if !ty.flotante() => format!("{t}.{}({x}, {y})", nombre_bin(*o)),
                    _ => format!("{t}.{}<{sem}>({x}, {y})", nombre_bin(*o)),
                }
            }
            N::Fma(a, b, c) => {
                let (x, y, z) = (self.escrito(*a), self.escrito(*b), self.escrito(*c));
                format!("{t}.fma<{sem}>({x}, {y}, {z})")
            }
            N::Cmp(o, a, b) => {
                let (x, y) = (self.escrito(*a), self.escrito(*b));
                let o = match o {
                    Cmp::Eq => "eq",
                    Cmp::Ne => "ne",
                    Cmp::Lt => "lt",
                    Cmp::Le => "le",
                    Cmp::Gt => "gt",
                    Cmp::Ge => "ge",
                };
                format!("{}.{o}({x}, {y})", a.ty().corto())
            }
            N::Sel(c, a, b) => {
                let (c, x, y) = (self.escrito(*c), self.valor(*a), self.valor(*b));
                format!("select({c}, {x}, {y})")
            }
            N::Cast(a, sat, x) => {
                let x = self.escrito(*x);
                if *sat { format!("cast<{}<sat>>({x})", a.corto()) } else { format!("cast<{}>({x})", self.tipo(*a)) }
            }
            N::ABits(x) => {
                let (tx, x) = (x.ty(), self.escrito(*x));
                format!("{}.to_bits({x})", tx.corto())
            }
            N::DeBits(_, x) => {
                let x = self.escrito(*x);
                format!("{t}.from_bits<{sem}>({x})")
            }
            N::Lin(ts, c) => return self.suma(e, ts, *c),
            N::Lee(z, i) => {
                let s = self.nombre_trozo(*z);
                let i = self.valor(*i);
                let v = format!("{s}[{i}]");
                self.f().bloques[p].nombres.insert(e, v.clone());
                return v;
            }
            N::Fold(o, v, m, i, c) => return self.reduce(e, *o, *v, *m, *i, *c),
        };
        // `sat` solo hace falta para convertir: el resto de cuentas envuelven.
        if let N::Cast(a, true, _) = n {
            let s = self.nuevo_nombre();
            self.escribe(p, &format!("{s} = {def}"));
            let v = self.nuevo_nombre();
            self.escribe(p, &format!("{v} = cast<{}>({s})", self.tipo(a)));
            self.f().bloques[p].nombres.insert(e, v.clone());
            return v;
        }
        let v = self.nuevo_nombre();
        self.escribe(p, &format!("{v} = {def}"));
        self.f().bloques[p].nombres.insert(e, v.clone());
        if ieee {
            self.f().ieee.insert(v.clone());
        }
        v
    }

    fn suma(&mut self, e: Ex, ts: &[(Ex, i64)], c: i64) -> String {
        let mut ts: Vec<(usize, Ex, i64)> = ts.iter().map(|&(x, q)| (self.prof(x), x, q)).collect();
        // Lo de los bucles de fuera primero: cada suma parcial queda en su bucle.
        ts.sort_by_key(|t| (t.0, t.2 < 0));
        let mut acc: Option<String> = None;
        let mut c = c;
        for (p, x, q) in ts {
            let v = self.valor(x);
            let neg = q < 0 && q != i64::MIN;
            let m = if neg { -q } else { q } as u64;
            let v = if m == 1 {
                v
            } else {
                let clave = lin([(x, m as i64)], 0);
                match self.ya_dicho(clave) {
                    Some(s) => s,
                    None => {
                        let s = self.nuevo_nombre();
                        self.escribe(p, &format!("{s} = u64.mul<wrap>({v}, {m}:u64<wrap>)"));
                        self.f().bloques[p].nombres.insert(clave, s.clone());
                        s
                    }
                }
            };
            acc = Some(match acc {
                None if !neg => v,
                a => {
                    let (a, o) = match a {
                        Some(a) => (a, if neg { "sub" } else { "add" }),
                        None => {
                            let k = std::mem::take(&mut c) as u64;
                            (format!("{k}:u64<wrap>"), "sub")
                        }
                    };
                    let s = self.nuevo_nombre();
                    self.escribe(p, &format!("{s} = u64.{o}<wrap>({a}, {v})"));
                    s
                }
            });
        }
        let mut a = acc.unwrap();
        let p = self.prof(e);
        if c != 0 {
            let s = self.nuevo_nombre();
            let (o, k) = if c < 0 && c != i64::MIN { ("sub", -c) } else { ("add", c) };
            self.escribe(p, &format!("{s} = u64.{o}<wrap>({a}, {}:u64<wrap>)", k as u64));
            a = s;
        }
        self.f().bloques[p].nombres.insert(e, a.clone());
        a
    }

    fn reduce(&mut self, e: Ex, o: Bin, v: u32, n: u64, init: Ex, c: Ex) -> String {
        let p = self.prof(e);
        let i = self.valor(init);
        let op = match o {
            Bin::Add => "+",
            Bin::Mul => "*",
            Bin::Min => "min",
            Bin::Max => "max",
            Bin::And => "bitand",
            Bin::Or => "bitor",
            Bin::Xor => "bitxor",
            _ => unreachable!("reducción con {o:?}"),
        };
        // Se escribe dentro del bucle `p`, aunque ahora se esté más adentro.
        let aparte = self.f().bloques.split_off(p + 1);
        let j = self.nuevo_nombre();
        self.f().bloques.push(Bloque::default());
        // Otro `fold` de alrededor puede usar la misma variable.
        let antes = self.f().vars.insert(v, (p + 1, j.clone()));
        // El producto que se suma va con el contrato: así se reconoce un producto de matrices.
        if o == Bin::Add && matches!(c.n(), N::Bin(Bin::Mul, ..)) && self.ya_dicho(c).is_none() {
            self.escrito_con(c, true);
        }
        let r = self.valor(c);
        self.escribe(p + 1, &format!("yield {r}"));
        let b = self.f().bloques.pop().unwrap();
        match antes {
            Some(a) => self.f().vars.insert(v, a),
            None => self.f().vars.remove(&v),
        };
        let s = self.nuevo_nombre();
        let ty = self.tipo(init.ty());
        self.escribe(p, &format!("{s} = fold<{op}, {ty}>(0:u64<wrap>..{n}:u64<wrap>, init = {i}) |{j}| {{"));
        self.f().bloques[p].texto.push_str(&b.texto);
        self.escribe(p, "}");
        self.f().bloques[p].nombres.insert(e, s.clone());
        self.f().bloques.extend(aparte);
        s
    }

    // ----- Memoria --------------------------------------------------------------------------

    /// Cómo se llama un trozo en la función actual. Si es de fuera, pasa a ser un parámetro.
    pub fn nombre_trozo(&mut self, t: u32) -> String {
        if let Some(v) = self.f().visibles.get(&t) {
            return v.0.clone();
        }
        let z = mira_trozo(t);
        if let Some(d) = &z.cte
            && z.n * u64::from(z.ty.bits()) / 8 <= INCRUSTA
        {
            return self.incrusta(t, z.ty, d);
        }
        let (s, r) = (format!("c{t}"), format!("RC{t}"));
        let ty = self.tipo(z.ty);
        let f = self.f();
        f.params.push(format!("{s}: slice<{r}, shr, {ty}>"));
        f.regiones.push(r.clone());
        f.leidas.push(r.clone());
        f.donde.push(format!("len({s}) == {}", z.n));
        f.capturas.push(t);
        f.visibles.insert(t, (s.clone(), r));
        s
    }

    pub fn region_trozo(&mut self, t: u32) -> String {
        self.nombre_trozo(t);
        self.f().visibles[&t].1.clone()
    }

    fn incrusta(&mut self, t: u32, ty: Ty, d: &[u64]) -> String {
        let b = (ty.bits() / 8) as usize;
        let mut txt = String::with_capacity(d.len() * b * 4);
        for x in d {
            for y in &x.to_le_bytes()[..b] {
                let _ = write!(txt, "\\x{y:02x}");
            }
        }
        let i = self.numero();
        let tipo = self.tipo(ty);
        self.escribe(0, &format!("(%kb{i}, %ks{i}) = region.bytes<K{i}>(\"{txt}\")"));
        let (mut s, mut r) = (format!("%kb{i}"), format!("K{i}"));
        if ty != Ty::U8 {
            self.escribe(0, &format!("(%kv{i}, %kt{i}) = region.view<K{i} -> KV{i}, {tipo}>(%kb{i}, %ks{i})"));
            self.f().cierres.push(format!("%ku{i} = region.unview<KV{i} -> K{i}>(%kt{i})"));
            self.f().acabadas.push((format!("K{i}"), format!("%ku{i}")));
            (s, r) = (format!("%kv{i}"), format!("KV{i}"));
        } else {
            self.f().acabadas.push((format!("K{i}"), format!("%ks{i}")));
        }
        self.f().visibles.insert(t, (s.clone(), r));
        s
    }

    /// Memoria temporal nueva, o la salida `k` de la función si se puede escribir directamente.
    pub fn hueco(&mut self, ty: Ty, n: u64, salida: Option<usize>) -> Hueco {
        if let Some(k) = salida
            && self.f().salidas[k].as_ref().is_some_and(|h| h.ty == ty && h.n == n)
        {
            return self.f().salidas[k].take().unwrap();
        }
        let i = self.numero();
        let t = self.tipo(ty);
        self.linea(&format!("(%m{i}, %mt{i}) = region.alloc<M{i}>({}:u64<wrap>, {t})", n.max(1)));
        Hueco { ty, n, nombre: format!("%m{i}"), region: format!("M{i}"), tok: format!("%mt{i}"), salida: None }
    }

    /// Acaba de escribir: a partir de aquí se lee.
    pub fn cierra(&mut self, h: Hueco) -> Fuente {
        if let Some(k) = h.salida {
            self.f().salidas[k] = Some(h);
            return Fuente::Escrita;
        }
        let i = self.numero();
        self.linea(&format!("(%f{i}, %ft{i}) = region.freeze<{} -> F{i}>({}, {})", h.region, h.nombre, h.tok));
        let t = trozo(Trozo { ty: h.ty, n: h.n, cte: None });
        let f = self.f();
        f.visibles.insert(t, (format!("%f{i}"), format!("F{i}")));
        f.acabadas.push((format!("F{i}"), format!("%ft{i}")));
        Fuente::Trozo(t)
    }

    /// Hace que el trozo `z` se escriba en la salida `k` en vez de en una memoria propia que luego
    /// habría que copiar. `false` si no puede ser: es un parámetro, o lo lee alguien más.
    pub fn adopta(&mut self, k: usize, z: u32) -> bool {
        let Some(h) = &self.f().salidas[k] else { return false };
        let (sal, reg, n, ty) = (h.nombre.clone(), h.region.clone(), h.n, h.ty);
        let Some((f, rf)) = self.f().visibles.get(&z).cloned() else { return false };
        let Some(i) = self.f().acabadas.iter().position(|a| a.0 == rf) else { return false };
        let ft = self.f().acabadas[i].1.clone();
        let t = self.tipo(ty);
        let texto = &self.f().bloques[0].texto;
        // `(%f, %ft) = region.freeze<M -> F>(%m, testigo)`, en el nivel de fuera.
        let cab = format!("  ({f}, {ft}) = region.freeze<");
        let Some(l) = texto.lines().find(|l| l.starts_with(&cab)) else { return false };
        let Some((m, resto)) = l[cab.len()..].split_once(&format!(" -> {rf}>(%m")) else { return false };
        let Some((j, tok)) = resto.trim_end_matches(')').split_once(", ") else { return false };
        let reserva = format!("  (%m{j}, %mt{j}) = region.alloc<{m}>({}:u64<wrap>, {t})", n.max(1));
        if palabras(texto, &f).count() != 1 || palabras(texto, &ft).count() != 1 || !texto.lines().any(|l| l == reserva) {
            return false;
        }
        let quien = [(format!("%m{j}"), sal.clone()), (format!("%mt{j}"), format!("s_{sal}")), (m.to_string(), reg)];
        let cambia = |l: &str| {
            quien.iter().fold(l.to_string(), |l, (de, a)| {
                let mut r = String::with_capacity(l.len());
                let mut p = 0;
                for q in palabras(&l, de) {
                    r.push_str(&l[p..q]);
                    r.push_str(a);
                    p = q + de.len();
                }
                r.push_str(&l[p..]);
                r
            })
        };
        let tok = cambia(tok);
        let mut nuevo = String::with_capacity(texto.len());
        for x in texto.lines().filter(|x| *x != l && *x != reserva) {
            nuevo.push_str(&if x.contains(m) || x.contains(&quien[0].0) || x.contains(&quien[1].0) { cambia(x) } else { x.to_string() });
            nuevo.push('\n');
        }
        let fun = self.f();
        fun.bloques[0].texto = nuevo;
        fun.acabadas.remove(i);
        fun.visibles.remove(&z);
        fun.salidas[k].as_mut().unwrap().tok = tok;
        true
    }

    /// Rellena `h` con lo que diga `f` para cada posición.
    pub fn llena(&mut self, h: &mut Hueco, t: &Tensor) {
        let t2 = t.clone();
        let entera = Rc::new(vec![t.n()]);
        self.llena_con(h, &t.forma, if t.plano && t.trozo().is_none() { &entera } else { &t.filas }, &move |ix| codifica(t2.dt, t2.lee(ix)));
    }

    pub fn llena_con(&mut self, h: &mut Hueco, forma: &Rc<Vec<u64>>, filas: &[u64], f: &dyn Fn(&Ix) -> Ex) {
        if h.n == 0 {
            return;
        }
        let l = if h.n == 1 { u(0) } else { var(Ty::U64, h.n) };
        let e = f(&Ix::de_lin(forma, l));
        assert_eq!(e.ty(), h.ty);
        let varios = h.n > 1;
        let divide = |e: Ex, v: Ex| varios && e.alguno(Some(num_var(v)), &|n| matches!(n, N::Bin(Bin::Div | Bin::Rem, a, b) if a.ty() == Ty::U64 && b.cte().is_some()));
        if h.n > 1 && divide(e, l) && !es_giro(e, l, h.n) {
            // Por filas: las coordenadas de fuera se calculan una vez por fila. Las filas, cuanto
            // más largas, mejor, mientras dentro no haya que dividir.
            let anchos: Vec<u64> = (1..filas.len()).map(|k| producto(&filas[k..])).filter(|&w| w > 1 && w < h.n).collect();
            let mut elegido = None;
            for (k, &w) in anchos.iter().enumerate() {
                let (j, i) = (var(Ty::U64, h.n / w), var(Ty::U64, w));
                let e = f(&Ix::de_lin(forma, lin([(j, w as i64), (i, 1)], 0)));
                if !divide(e, i) || k + 1 == anchos.len() {
                    elegido = Some((w, j, i, e));
                    break;
                }
            }
            if let Some((w, j, i, e)) = elegido {
                let ancho = anchos.iter().rev().copied().find(|&a| a >= 8 * w);
                if let Some(ancho) = ancho
                    && w < 8
                    && !e.alguno(None, &|n| matches!(n, N::Fold(..)))
                    && self.entrelaza(h, forma, ancho, w, f, &divide)
                {
                    return;
                }
                return self.por_filas(h, w, j, i, e);
            }
        }
        let s = self.bucle(&h.region, &h.nombre, &h.tok, l, h.n, e);
        h.tok = s;
    }

    /// Grupos de `w` elementos, muy cortos para un bucle: cada fila de `ancho` se escribe de grupo
    /// en grupo, con sus `w` cuentas seguidas, y el compilador los entrelaza en registros. Dice si
    /// ha podido: dentro de la fila no puede haber divisiones.
    fn entrelaza(&mut self, h: &mut Hueco, forma: &Rc<Vec<u64>>, ancho: u64, w: u64, f: &dyn Fn(&Ix) -> Ex, divide: &dyn Fn(Ex, Ex) -> bool) -> bool {
        let en = |j: Ex, g: Ex, c: u64| f(&Ix::de_lin(forma, lin([(j, ancho as i64), (g, w as i64)], c as i64)));
        let (j, g) = (var(Ty::U64, h.n / ancho), var(Ty::U64, ancho / w));
        if (0..w).any(|c| divide(en(j, g, c), g)) {
            return false;
        }
        let vacio = Hueco { ty: h.ty, n: h.n, nombre: String::new(), region: String::new(), tok: String::new(), salida: None };
        let filas = h.n / ancho;
        let (mut hs, ()) = self.guion(vec![std::mem::replace(h, vacio)], |gu, m| {
            gu.por_filas(m[0], filas, |gu, j, b| {
                gu.veces(u(ancho / w), &[], |gu, g, _| {
                    let e: Vec<Ex> = (0..w).map(|c| gu.sea(en(j, g, c))).collect();
                    for (c, e) in e.into_iter().enumerate() {
                        gu.pon(b, lin([(g, w as i64)], c as i64), e);
                    }
                    vec![]
                });
            });
        });
        *h = hs.pop().unwrap();
        true
    }

    /// Rellena `h` con `e`, que depende de la posición `i`.
    pub fn llena_en(&mut self, h: &mut Hueco, i: Ex, e: Ex) {
        assert_eq!(e.ty(), h.ty);
        h.tok = self.bucle(&h.region, &h.nombre, &h.tok, i, h.n, e);
    }

    fn bucle(&mut self, region: &str, nombre: &str, tok: &str, l: Ex, n: u64, e: Ex) -> String {
        let p = self.f().bloques.len();
        let i = self.nuevo_nombre();
        self.f().bloques.push(Bloque::default());
        if n > 1 {
            self.f().vars.insert(num_var(l), (p, i.clone()));
        }
        let r = self.valor(e);
        self.escribe(p, &format!("yield {r}"));
        let b = self.f().bloques.pop().unwrap();
        let s = self.nuevo_nombre();
        self.escribe(p - 1, &format!("{s} = par_for<{region}>(out = ({nombre}, {tok})) |{i}| {{"));
        self.f().bloques[p - 1].texto.push_str(&b.texto);
        self.escribe(p - 1, "}");
        s
    }

    fn por_filas(&mut self, h: &mut Hueco, w: u64, j: Ex, i: Ex, e: Ex) {
        let p = self.f().bloques.len();
        let (vj, b, sb, z) = (self.nuevo_nombre(), self.nuevo_nombre(), self.nuevo_nombre(), self.numero());
        self.f().bloques.push(Bloque::default());
        self.f().vars.insert(num_var(j), (p, vj.clone()));
        let s1 = self.bucle(&format!("B{z}"), &b, &sb, i, w, e);
        self.escribe(p, &format!("yield {s1}"));
        let q = self.f().bloques.pop().unwrap();
        let s = self.nuevo_nombre();
        self.escribe(p - 1, &format!("{s} = par_blocks<{} -> B{z}>(count = {}:u64<wrap>, out = ({}, {}, {w}:u64<wrap>)) |{vj}, ({b}, {sb})| {{", h.region, h.n / w, h.nombre, h.tok));
        self.f().bloques[p - 1].texto.push_str(&q.texto);
        self.escribe(p - 1, "}");
        h.tok = s;
    }

    /// Rellena `h` por filas, cada una hecha de tramos seguidos: `(largo, cuenta(fila, posición))`.
    /// Dentro de un tramo no hay que preguntar en cuál se está.
    pub fn llena_tramos(&mut self, h: &mut Hueco, filas: u64, partes: &[(u64, Calcula2)]) {
        let ancho: u64 = partes.iter().map(|p| p.0).sum();
        debug_assert_eq!(filas * ancho, h.n);
        if h.n == 0 {
            return;
        }
        let j = if filas == 1 { u(0) } else { var(Ty::U64, filas) };
        let (mut nombre, mut region, mut tok) = (h.nombre.clone(), h.region.clone(), h.tok.clone());
        let p = self.f().bloques.len();
        let mut cab = None;
        if filas > 1 {
            let (vj, b, sb, z) = (self.nuevo_nombre(), self.nuevo_nombre(), self.nuevo_nombre(), self.numero());
            self.f().bloques.push(Bloque::default());
            self.f().vars.insert(num_var(j), (p, vj.clone()));
            cab = Some(format!("par_blocks<{} -> B{z}>(count = {filas}:u64<wrap>, out = ({}, {}, {ancho}:u64<wrap>)) |{vj}, ({b}, {sb})| {{", h.region, h.nombre, h.tok));
            (nombre, region, tok) = (b, format!("B{z}"), sb);
        }
        let mut o = 0;
        for (n, f) in partes.iter().filter(|p| p.0 > 0) {
            let i = if *n == 1 { u(0) } else { var(Ty::U64, *n) };
            let e = f(j, i);
            assert_eq!(e.ty(), h.ty);
            let s = if *n == ancho {
                nombre.clone()
            } else {
                let s = self.nuevo_nombre();
                self.linea(&format!("{s} = slice.sub({nombre}, {o}:u64<wrap>, {n}:u64<wrap>)"));
                s
            };
            tok = self.bucle(&region, &s, &tok, i, *n, e);
            o += n;
        }
        if let Some(cab) = cab {
            self.escribe(p, &format!("yield {tok}"));
            let q = self.f().bloques.pop().unwrap();
            tok = self.nuevo_nombre();
            self.escribe(p - 1, &format!("{tok} = {cab}"));
            self.f().bloques[p - 1].texto.push_str(&q.texto);
            self.escribe(p - 1, "}");
        }
        h.tok = tok;
    }

    /// Como `llena_tramos`, por grupos de filas seguidas, cada uno con sus tramos.
    pub fn llena_grupos(&mut self, h: &mut Hueco, grupos: &[(u64, Vec<(u64, Calcula2)>)]) {
        let mut o = 0;
        for (filas, partes) in grupos {
            let n = filas * partes.iter().map(|p| p.0).sum::<u64>();
            if n == h.n {
                return self.llena_tramos(h, *filas, partes);
            }
            let nombre = self.nuevo_nombre();
            self.linea(&format!("{nombre} = slice.sub({}, {o}:u64<wrap>, {n}:u64<wrap>)", h.nombre));
            let mut s = Hueco { ty: h.ty, n, nombre, region: h.region.clone(), tok: h.tok.clone(), salida: None };
            self.llena_tramos(&mut s, *filas, partes);
            h.tok = s.tok;
            o += n;
        }
        debug_assert_eq!(o, h.n);
    }

    /// Lo pone en memoria, en orden, y devuelve su trozo.
    pub fn fija(&mut self, t: &Tensor) -> u32 {
        if let Some(z) = t.trozo() {
            return z;
        }
        if self.pliega
            && t.n() <= 1 << 20
            && let Ok(Some(c)) = self.prueba(t)
        {
            return c.trozo().unwrap();
        }
        let mut h = self.hueco(ty_guarda(t.dt), t.n(), None);
        self.llena(&mut h, t);
        let Fuente::Trozo(z) = self.cierra(h) else { unreachable!() };
        if let Fuente::Vaga(_, c) = &t.f
            && t.fun == self.id_fun()
        {
            *c.borrow_mut() = Some(z);
        }
        z
    }

    pub fn fijo(&mut self, t: &Tensor) -> Tensor {
        let z = self.fija(t);
        Tensor { f: Fuente::Trozo(z), plano: false, ..t.clone() }
    }

    /// Si calcularlo lleva una reducción dentro: leerlo varias veces la repetiría.
    pub fn es_caro(&self, t: &Tensor) -> bool {
        t.trozo().is_none() && t.n() > 0 && matches!(t.f, Fuente::Vaga(..)) && t.lee_lin(if t.n() == 1 { u(0) } else { var(Ty::U64, t.n()) }).alguno(None, &|n| matches!(n, N::Fold(..)))
    }

    /// Si leerlo por coordenadas es leer memoria en `Σ coordenada · paso`.
    pub fn es_afin(&self, t: &Tensor) -> bool {
        if t.trozo().is_some() {
            return true;
        }
        if t.n() == 0 || !self.es_vista(t) {
            return false;
        }
        let co: Vec<Ex> = t.forma.iter().map(|&d| if d == 1 { u(0) } else { var(Ty::U64, d) }).collect();
        !t.lee_co(&co).alguno(None, &|n| matches!(n, N::Bin(Bin::Div | Bin::Rem, ..)))
    }

    /// Si leerlo es leer un trozo en `base + Σ coordenada · paso`: el trozo, la base y los pasos. El
    /// paso de una dimensión de tamaño 1 es 0.
    pub fn afin(&self, t: &Tensor) -> Option<(u32, i64, Vec<i64>)> {
        if t.n() == 0 || matches!(t.f, Fuente::Textos(_) | Fuente::Escrita) {
            return None;
        }
        let co: Vec<Ex> = t.forma.iter().map(|&d| if d == 1 { u(0) } else { var(Ty::U64, d) }).collect();
        let N::Lee(z, i) = t.lee_co(&co).n() else { return None };
        let mut p = vec![0; co.len()];
        let mut pon = |x: Ex, c: i64| co.iter().position(|&v| v == x && v.cte().is_none()).map(|k| p[k] = c);
        let base = match (i.cte(), i.n()) {
            (Some(c), _) => i64::try_from(c).ok()?,
            (_, N::Lin(ts, base)) => {
                for &(x, c) in ts.iter() {
                    pon(x, c)?;
                }
                base
            }
            _ => {
                pon(i, 1)?;
                0
            }
        };
        Some((z, base, p))
    }

    /// Si leerlo es solo leer memoria con otro índice: repetirlo no cuesta más que copiarlo.
    pub fn es_vista(&self, t: &Tensor) -> bool {
        if t.trozo().is_some() {
            return true;
        }
        if t.n() == 0 || !matches!(t.f, Fuente::Vaga(..)) {
            return true;
        }
        let e = t.lee_lin(if t.n() == 1 { u(0) } else { var(Ty::U64, t.n()) });
        e.cuesta(17) <= 16
            && !e.alguno(None, &|n| match n {
                N::Fold(..) | N::Fma(..) | N::Sel(..) => true,
                N::Un(_, a) | N::Bin(_, a, _) => a.ty() != Ty::U64,
                _ => false,
            })
    }

    // ----- Funciones ------------------------------------------------------------------------

    pub fn abre(&mut self, nombre: &str) {
        let id = self.numero();
        self.funs.push(Fun {
            id,
            nombre: nombre.into(),
            bloques: vec![Bloque::default()],
            vars: HashMap::new(),
            visibles: HashMap::new(),
            regiones: vec![],
            params: vec![],
            leidas: vec![],
            escritas: vec![],
            donde: vec![],
            capturas: vec![],
            cierres: vec![],
            mundo: "wo".into(),
            ssa: 0,
            barrera: 0,
            salidas: vec![],
            acabadas: vec![],
            ieee: Default::default(),
        });
    }

    /// Parámetro de solo lectura. Devuelve su trozo.
    pub fn entrada(&mut self, nombre: &str, region: &str, ty: Ty, n: u64) -> u32 {
        let t = trozo(Trozo { ty, n, cte: None });
        self.entrada_de(nombre, region, t);
        t
    }

    pub fn entrada_de(&mut self, nombre: &str, region: &str, t: u32) {
        let z = mira_trozo(t);
        let ty = self.tipo(z.ty);
        let f = self.f();
        f.params.push(format!("{nombre}: slice<{region}, shr, {ty}>"));
        f.regiones.push(region.into());
        f.leidas.push(region.into());
        f.donde.push(format!("len({nombre}) == {}", z.n));
        f.visibles.insert(t, (nombre.into(), region.into()));
    }

    pub fn escalar(&mut self, nombre: &str, ty: Ty) {
        let t = self.tipo(ty);
        self.f().params.push(format!("{nombre}: {t}"));
    }

    /// Expresión para un parámetro escalar que vale menos de `n`.
    pub fn var_escalar(&mut self, nombre: &str, ty: Ty, n: u64) -> Ex {
        let v = var(ty, n);
        self.f().vars.insert(num_var(v), (0, nombre.into()));
        v
    }

    pub fn salida(&mut self, nombre: &str, region: &str, ty: Ty, n: u64) {
        let t = self.tipo(ty);
        let f = self.f();
        let k = f.salidas.len();
        f.regiones.push(region.into());
        f.escritas.push(region.into());
        f.donde.push(format!("len({nombre}) == {n}"));
        f.params.push(format!("{nombre}: slice<{region}, mut, {t}>"));
        f.params.push(format!("s_{nombre}: st<{region}>"));
        f.salidas.push(Some(Hueco { ty, n, nombre: nombre.into(), region: region.into(), tok: format!("s_{nombre}"), salida: Some(k) }));
    }

    /// Acaba la función. `extra` son valores sueltos que devuelve antes de los testigos.
    /// Devuelve su nombre, sus capturas y cuántas regiones y parámetros son de captura.
    pub fn termina(&mut self, extra: &[(String, String, String)]) -> Cerrada {
        let cierres = std::mem::take(&mut self.f().cierres);
        for l in cierres {
            self.linea(&l);
        }
        for (r, t) in std::mem::take(&mut self.f().acabadas) {
            let w = self.f().mundo.clone();
            let n = self.nuevo_nombre();
            self.linea(&format!("{n} = region.escape({r} -> world, {t}, {w})"));
            self.f().mundo = n;
        }
        let mut f = self.funs.pop().unwrap();
        // Los que dan un índice para recorrer una región no escrita no hacen falta en `where`.
        let mut donde = Vec::new();
        for (i, w) in f.escritas.iter().enumerate() {
            donde.extend(f.leidas.iter().chain(&f.escritas[i + 1..]).map(|r| format!("disjoint({r}, {w})")));
        }
        donde.append(&mut f.donde);
        let mut dev: Vec<String> = extra.iter().map(|(n, t, _)| format!("{n}: {t}")).collect();
        let mut da: Vec<String> = extra.iter().map(|x| x.2.clone()).collect();
        for h in f.salidas.iter().flatten() {
            let base = h.nombre.clone();
            dev.push(format!("s_{base}': st<{}>", h.region));
            da.push(h.tok.clone());
        }
        dev.push("wo': st<world>".into());
        da.push(f.mundo.clone());
        f.params.push("wo: st<world>".into());
        let reg = if f.regiones.is_empty() { String::new() } else { format!("<{}>", f.regiones.join(", ")) };
        let mut t = format!("fn {}{reg}({}) -> ({})\n", f.nombre, f.params.join(", "), dev.join(", "));
        if !donde.is_empty() {
            let _ = writeln!(t, "where {}", donde.join(", "));
        }
        let _ = write!(t, "{{\n{}  return ({})\n}}\n", f.bloques[0].texto, da.join(", "));
        self.hechas.push(t);
        let nombres = f.params.iter().map(|p| p.split(':').next().unwrap().to_string()).collect();
        Cerrada { nombre: f.nombre, capturas: f.capturas, params: nombres, regiones: f.regiones }
    }

    /// Añade una vez una función escrita a mano.
    pub fn plantilla(&mut self, nombre: &str, texto: impl FnOnce(&Emisor) -> String) {
        if self.plantillas.insert(nombre.into()) {
            let t = texto(self);
            self.hechas.push(t);
        }
    }

    /// `call nombre<lee…, escribe…>(lee…, extra…, (escribe, testigo)…)`. Devuelve los nombres de
    /// los valores sueltos que da la función antes de los testigos.
    pub fn llama(&mut self, nombre: &str, lee: &[u32], extra: &[String], escribe: &mut [&mut Hueco], sueltos: usize, mundo: bool) -> Vec<String> {
        let mut reg = Vec::new();
        let mut args = Vec::new();
        for &t in lee {
            args.push(self.nombre_trozo(t));
            reg.push(self.region_trozo(t));
        }
        args.extend(extra.iter().cloned());
        let mut dev: Vec<String> = (0..sueltos).map(|_| self.nuevo_nombre()).collect();
        let r = dev.clone();
        for h in escribe.iter_mut() {
            reg.push(h.region.clone());
            args.push(h.nombre.clone());
            args.push(h.tok.clone());
            h.tok = self.nuevo_nombre();
            dev.push(h.tok.clone());
        }
        if mundo {
            args.push(self.f().mundo.clone());
            let n = self.nuevo_nombre();
            dev.push(n.clone());
            self.f().mundo = n;
        }
        let dev = if dev.len() == 1 { dev[0].clone() } else { format!("({})", dev.join(", ")) };
        self.linea(&format!("{dev} = call {nombre}<{}>({})", reg.join(", "), args.join(", ")));
        r
    }

    /// Llama a `c` una vez por parte de `h`. Sus parámetros son la parte, su trozo y las capturas.
    pub fn reparte(&mut self, c: &Cerrada, h: &mut Hueco, partes: u64) {
        let ancho = h.n / partes;
        let mut args = String::new();
        let mut reg = String::new();
        for &z in &c.capturas {
            let _ = write!(args, ", {}", self.nombre_trozo(z));
            let _ = write!(reg, ", {}", self.region_trozo(z));
        }
        let m = self.f().mundo.clone();
        let v: Vec<String> = (0..9).map(|_| self.nuevo_nombre()).collect();
        let r = h.region.clone();
        self.linea(&format!("({}, {}) = theta_while(max = {partes}:u64<wrap>, init = ({}, {m})) |{}, ({}, {})| {{", v[0], v[1], h.tok, v[2], v[3], v[4]));
        self.linea(&format!("  {} = u64.mul<wrap>({}, {ancho}:u64<wrap>)", v[5], v[2]));
        self.linea(&format!("  {} = slice.sub({}, {}, {ancho}:u64<wrap>)", v[6], h.nombre, v[5]));
        self.linea(&format!("  ({}, {}) = call {}<{r}{reg}>({}, {}, {}{args}, {})", v[7], v[8], c.nombre, v[2], v[6], v[3], v[4]));
        self.linea(&format!("  yield (continue = true, next_{} = {}, next_{} = {})", &v[3][1..], v[7], &v[4][1..], v[8]));
        self.linea("}");
        h.tok.clone_from(&v[0]);
        self.f().mundo.clone_from(&v[1]);
    }

    /// Deja la función a medias, como si no se hubiera empezado.
    pub fn marca(&self) -> (usize, usize, std::collections::BTreeSet<String>) {
        (self.funs.len(), self.hechas.len(), self.plantillas.clone())
    }
    pub fn vuelve(&mut self, m: (usize, usize, std::collections::BTreeSet<String>)) {
        self.funs.truncate(m.0);
        self.hechas.truncate(m.1);
        self.plantillas = m.2;
    }

    /// Si su cuenta usa valores que solo existen en la función donde se creó.
    pub fn depende(&self, t: &Tensor) -> bool {
        t.trozo().is_none() && t.n() > 0 && matches!(t.f, Fuente::Vaga(..)) && {
            let i = if t.n() == 1 { u(0) } else { var(Ty::U64, t.n()) };
            t.lee_lin(i).libres().iter().any(|&v| t.n() == 1 || v != num_var(i))
        }
    }

    /// Si se está escribiendo dentro de una función auxiliar, de un salto o de un bucle: un valor
    /// suelto de ahí no llega al final.
    pub fn dentro(&self) -> bool {
        self.funs.len() != 1 || self.funs[0].bloques.len() != 1
    }

    pub fn mundo(&mut self) -> &mut String {
        &mut self.f().mundo
    }

    pub fn pega(&mut self, t: &str) {
        self.f().bloques.last_mut().unwrap().texto.push_str(t);
    }
    pub fn ata(&mut self, v: Ex, nombre: &str) {
        let p = self.f().bloques.len() - 1;
        self.f().vars.insert(num_var(v), (p, nombre.into()));
    }
}

pub struct Cerrada {
    pub nombre: String,
    pub capturas: Vec<u32>,
    /// Los nombres de sus parámetros y de sus regiones, en orden.
    pub params: Vec<String>,
    pub regiones: Vec<String>,
}

/// Si es copiar una matriz traspuesta: la posición `l` de la salida, de `n`, `q·filas + r`, sale de
/// `q + r·paso`. En un solo bucle, el compilador la copia por bloques en registros. Tiene que haber
/// 8 filas y 8 columnas, que es el bloque.
fn es_giro(e: Ex, l: Ex, n: u64) -> bool {
    let N::Lee(_, i) = e.n() else { return false };
    let N::Lin(ts, _) = i.n() else { return false };
    let bin = |e: Ex, o: Bin| match e.n() {
        N::Bin(p, a, b) if p == o => b.cte().map(|c| (a, c)),
        _ => None,
    };
    let Some(filas) = ts.iter().find_map(|&(t, c)| bin(t, Bin::Rem).filter(|x| x.0 == l && c != 1 && x.1 >= 8).map(|x| x.1)) else { return false };
    ts.iter().any(|&(t, c)| {
        if c != 1 {
            return false;
        }
        // `l / filas`, y si después empieza otra matriz, `(l / filas) % q` o `(l % (q·filas)) / filas`.
        let (t, q) = bin(t, Bin::Rem).unwrap_or((t, i128::from(n) / filas));
        let Some((x, f)) = bin(t, Bin::Div) else { return false };
        let q = bin(x, Bin::Rem).filter(|x| x.0 == l).map_or(q, |x| x.1 / filas);
        f == filas && q >= 8 && (x == l || bin(x, Bin::Rem).is_some_and(|x| x.0 == l))
    })
}

/// Dónde aparece `p` en `t` como nombre entero.
fn palabras<'a>(t: &'a str, p: &'a str) -> impl Iterator<Item = usize> + 'a {
    let letra = |c: Option<u8>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'%');
    t.match_indices(p).map(|x| x.0).filter(move |&i| !letra(i.checked_sub(1).map(|i| t.as_bytes()[i])) && !letra(t.as_bytes().get(i + p.len()).copied()))
}

fn nombre_bin(o: Bin) -> &'static str {
    match o {
        Bin::Add => "add",
        Bin::Sub => "sub",
        Bin::Mul => "mul",
        Bin::Div => "div",
        Bin::Rem => "rem",
        Bin::Min => "min",
        Bin::Max => "max",
        Bin::Pow => "pow",
        Bin::And => "and",
        Bin::Or => "or",
        Bin::Xor => "xor",
        Bin::Shl => "shl",
        Bin::Shr => "shr",
    }
}
