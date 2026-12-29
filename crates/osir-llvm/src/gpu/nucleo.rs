//! El núcleo: un kernel de GPU sin dialecto.
//!
//! Entre el RVSDG y el texto de cada GPU. Todo lo que decide el significado (trampas, saturación, conversiones, `min` y `max` de
//! IEEE, límites de los slices) está aquí hecho con operaciones que no pueden fallar, y a quien escribe solo le queda decir cómo se
//! pone cada una. Se construye con una [`Obra`], que ya simplifica: constantes, neutros y cuentas repetidas.
//!
//! Los valores ([`Arg::V`]) se calculan una vez y no cambian. Lo que cambia (el acumulador de un bucle, el resultado de un `if`) va
//! en una variable, que se lee con [`Inst::LeeVar`]: quien escribe texto la declara como `var` y Vulkan como `OpVariable`.

use crate::metal::{MetalBuffer, MetalKernel, MetalKernelKind, MetalThreads};
use osir_core::{NodeId, ReduceOp, TypeExpr};
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Tipo {
    Bool,
    Int { signo: bool, bits: u32 },
    Real(u32),
    /// Un entero de 64 bits en dos `u32`, la mitad baja primero. Lo pone [`super::pasos::legaliza`] donde no hay de 64.
    Par,
    /// Un `record`, con el layout de C.
    Reg(Rc<str>),
}

pub(crate) const U32: Tipo = Tipo::Int { signo: false, bits: 32 };
pub(crate) const I32: Tipo = Tipo::Int { signo: true, bits: 32 };
pub(crate) const U64: Tipo = Tipo::Int { signo: false, bits: 64 };
pub(crate) const F32: Tipo = Tipo::Real(32);

impl Tipo {
    pub(crate) fn bits(&self) -> u32 {
        match self {
            Tipo::Bool => 1,
            Tipo::Int { bits, .. } | Tipo::Real(bits) => *bits,
            Tipo::Par => 64,
            Tipo::Reg(_) => 0,
        }
    }
    pub(crate) fn signo(&self) -> bool {
        matches!(self, Tipo::Int { signo: true, .. })
    }
    pub(crate) fn es_int(&self) -> bool {
        matches!(self, Tipo::Int { .. })
    }
    /// El entero sin signo del mismo ancho.
    pub(crate) fn sin_signo(&self) -> Tipo {
        Tipo::Int { signo: false, bits: self.bits() }
    }
}

/// Un valor calculado o una variable, según dónde aparezca.
pub(crate) type V = u32;

/// Los enteros, en complemento a dos y sin nada por encima de su ancho; los reales, sus bits. De un registro, solo el cero.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Cte {
    pub ty: Tipo,
    pub bits: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Arg {
    V(V),
    C(Cte),
}

impl From<V> for Arg {
    fn from(v: V) -> Self {
        Arg::V(v)
    }
}

pub(crate) fn mascara(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

pub(crate) fn cte(ty: &Tipo, v: i128) -> Arg {
    Arg::C(Cte { ty: ty.clone(), bits: v as u64 & mascara(ty.bits()) })
}
pub(crate) fn u32c(v: u32) -> Arg {
    cte(&U32, v as i128)
}
pub(crate) fn u64c(v: u64) -> Arg {
    cte(&U64, v as i128)
}
pub(crate) fn boolc(v: bool) -> Arg {
    cte(&Tipo::Bool, v as i128)
}
/// Una constante real desde un `f64`: potencias de dos y enteros pequeños, exactos en los tres anchos.
pub(crate) fn realc(ty: &Tipo, v: f64) -> Arg {
    let bits = match ty {
        Tipo::Real(16) => osir_core::half::f16_from_f64(v) as u64,
        Tipo::Real(32) => (v as f32).to_bits() as u64,
        _ => v.to_bits(),
    };
    Arg::C(Cte { ty: ty.clone(), bits })
}
/// El cero de un tipo; de un registro, todos sus campos a cero.
pub(crate) fn cero(ty: &Tipo) -> Arg {
    Arg::C(Cte { ty: ty.clone(), bits: 0 })
}

impl Cte {
    /// El valor de un entero, con su signo.
    pub(crate) fn valor(&self) -> i128 {
        let n = self.ty.bits();
        if self.ty.signo() && self.bits >> (n - 1) & 1 == 1 { self.bits as i128 - (1i128 << n) } else { self.bits as i128 }
    }
}

/// Una operación sin efectos y que da un valor para cualquier entrada, salvo lo que diga cada una. Quien baja el RVSDG se ocupa de
/// que lo que diga se cumpla (un divisor que no sea cero, por ejemplo), así que un paso puede adelantarlas sin mirar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Op {
    // Dos operandos del mismo tipo. Los enteros dan la vuelta; los reales redondean al más cercano.
    Suma,
    Resta,
    Mul,
    /// En enteros, el divisor no es cero ni se divide el menor entre -1.
    Div,
    /// El signo es el del dividendo. En reales es exacto, como `fmod`. En enteros, lo mismo que [`Op::Div`].
    Resto,
    /// De enteros. Los de reales se componen al bajarlos, porque IEEE 754-2019 ordena los ceros y deja pasar los NaN.
    Min,
    Max,
    Y,
    O,
    Xor,
    /// La cuenta es un `u32` menor que el ancho.
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// ¿La cuenta de estos enteros no cabe en su tipo?
    DesbordaSuma,
    DesbordaResta,
    DesbordaMul,
    // Un operando.
    Neg,
    No,
    Abs,
    Raiz,
    Suelo,
    Techo,
    Trunca,
    Exp,
    Log,
    /// Cuántos unos, y cuántos ceros por arriba y por abajo (el ancho entero si es cero). Del tipo del operando.
    Unos,
    CerosAltos,
    CerosBajos,
    Pow,
    /// `a·b + c` con un solo redondeo.
    Fma,
    /// `c ? a : b`.
    Elige,
    /// Al tipo del resultado. Entre enteros recorta o extiende; de real a entero, el valor ya está sin decimales y cabe.
    Conv,
    /// Los mismos bits con otro tipo del mismo ancho.
    Bits,
    Campo(u32),
    /// Un [`Tipo::Par`] desde sus mitades, y las mitades.
    Une,
    Baja,
    Alta,
    /// La mitad alta del producto de dos `u32`.
    MulAlta,
    /// Suma de los cuatro productos de los bytes de dos `u32`, cada operando con o sin signo.
    Punto4(bool, bool),
    Llama(super::ayudas::Ayuda),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Inst {
    /// Con `estricta`, el compilador de la GPU no puede juntarla ni reordenarla con otras.
    Haz { v: V, op: Op, args: Vec<Arg>, estricta: bool },
    /// Un elemento de un buffer. Sin `mirado`, el índice es de 64 bits y si se sale el valor es cero y hay trampa.
    Lee { v: V, buf: usize, i: Arg, mirado: bool },
    /// La palabra de 32 bits número `i` de un buffer de elementos de 8 o 16 bits, que se sabe que está.
    LeePalabra { v: V, buf: usize, i: Arg },
    /// Los cuatro elementos, o palabras, desde el `4·i`, que se sabe que están. De un buffer que el kernel no escribe.
    LeeCuatro { vs: [V; 4], buf: usize, i: Arg },
    Escribe { buf: usize, i: Arg, x: Arg },
    Trampa { c: Arg, codigo: u32 },
    Var { v: V, ini: Arg },
    LeeVar { v: V, de: V },
    PonVar { v: V, x: Arg },
    Si { c: Arg, si: Vec<Inst>, no: Vec<Inst> },
    /// `i` recorre `[desde, hasta)` de uno en uno.
    Para { i: V, desde: Arg, hasta: Arg, cuerpo: Vec<Inst> },
    /// Sale del `Para` que la tiene directamente en su cuerpo.
    Rompe { c: Arg },
    /// La memoria del grupo de trabajo ([`Nucleo::compartida`]).
    LeeGrupo { v: V, i: Arg },
    PonGrupo { i: Arg, x: Arg },
    Barrera,
    /// Lo que suma el grupo de trabajo entero, sin importar el orden, para quien tenga algo mejor que el árbol de siempre
    /// ([`super::ficha::Ficha::junta_enteros`]).
    Junta { v: V, x: Arg, op: ReduceOp },
}

/// Un buffer de la GPU.
#[derive(Clone, Debug)]
pub(crate) struct Buf {
    pub papel: MetalBuffer,
    pub elem: Tipo,
    /// Lo que hay en la memoria, con el tipo de OSIR.
    pub osir: TypeExpr,
    /// La lectura es atómica y sin orden.
    pub atomico: bool,
    /// El parámetro con su longitud, de los que se leen por un índice cualquiera.
    pub largo: Option<V>,
}

/// Qué escalar es un parámetro.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Papel {
    Cuenta,
    Largo(usize),
    Captura(String, TypeExpr),
    /// Un `u64` que el host pasa en 32 bits.
    CapturaU32(String),
}

#[derive(Clone, Debug)]
pub(crate) struct Nucleo {
    pub funcion: String,
    pub nombre: String,
    pub nodo: NodeId,
    pub clase: MetalKernelKind,
    pub hilos: MetalThreads,
    /// Hilos de cada grupo de trabajo.
    pub grupo: u32,
    pub bufs: Vec<Buf>,
    /// Cuántos son del bucle: la entrada, la salida y los parciales. Detrás va el de las trampas y luego los demás.
    pub propios: usize,
    pub params: Vec<(V, Papel)>,
    /// El tipo de cada valor y de cada variable.
    pub tipos: Vec<Tipo>,
    /// El índice global, el de dentro del grupo y el del grupo.
    pub gid: V,
    pub lid: V,
    pub wid: V,
    /// La memoria del grupo de trabajo: de qué y cuántos.
    pub compartida: Option<(Tipo, u32)>,
    pub cuerpo: Vec<Inst>,
}

impl Nucleo {
    /// ¿Puede parar?
    pub(crate) fn trampas(&self) -> bool {
        hay(&self.cuerpo, &|i| matches!(i, Inst::Trampa { .. } | Inst::Lee { mirado: false, .. }))
    }
    /// Lo que tiene que saber quien lo lanza, con el orden de sus buffers.
    pub(crate) fn kernel(&self, nombre: String) -> MetalKernel {
        let de = |b: usize| match &self.bufs[b].papel {
            MetalBuffer::Slice { name, .. } => name.clone(),
            _ => unreachable!("solo se mide un slice"),
        };
        let (propios, leidos) = self.bufs.split_at(self.propios);
        let mut buffers: Vec<MetalBuffer> = propios.iter().map(|b| b.papel.clone()).collect();
        buffers.extend(self.trampas().then_some(MetalBuffer::Trap));
        buffers.extend(leidos.iter().map(|b| b.papel.clone()));
        buffers.extend(self.params.iter().map(|(_, p)| match p {
            Papel::Cuenta => MetalBuffer::Count,
            Papel::Largo(b) => MetalBuffer::Len(de(*b)),
            Papel::Captura(x, _) => MetalBuffer::Capture(x.clone()),
            Papel::CapturaU32(x) => MetalBuffer::CaptureU32(x.clone()),
        }));
        MetalKernel { function: self.funcion.clone(), name: nombre, node: self.nodo, kind: self.clase.clone(), threads: self.hilos.clone(), buffers, lanes: 1, tile: 0 }
    }
}

/// ¿Alguna instrucción, también de dentro, cumple `f`?
pub(crate) fn hay(b: &[Inst], f: &dyn Fn(&Inst) -> bool) -> bool {
    b.iter().any(|i| {
        f(i) || match i {
            Inst::Si { si, no, .. } => hay(si, f) || hay(no, f),
            Inst::Para { cuerpo, .. } => hay(cuerpo, f),
            _ => false,
        }
    })
}

/// Los argumentos de una instrucción, sin los de los bloques que tenga dentro.
pub(crate) fn args(i: &Inst) -> Vec<&Arg> {
    match i {
        Inst::Haz { args, .. } => args.iter().collect(),
        Inst::Lee { i, .. } | Inst::LeePalabra { i, .. } | Inst::LeeCuatro { i, .. } | Inst::LeeGrupo { i, .. } => vec![i],
        Inst::Escribe { i, x, .. } | Inst::PonGrupo { i, x } => vec![i, x],
        Inst::Trampa { c, .. } | Inst::Si { c, .. } | Inst::Rompe { c } => vec![c],
        Inst::Var { ini, .. } => vec![ini],
        Inst::PonVar { x, .. } | Inst::Junta { x, .. } => vec![x],
        Inst::Para { desde, hasta, .. } => vec![desde, hasta],
        Inst::LeeVar { .. } | Inst::Barrera => vec![],
    }
}

type Clave = (Op, Vec<Arg>, Tipo, bool);

/// Construye un bloque de instrucciones dentro de otro. Cada operación pasa por [`Obra::haz`], que la simplifica.
pub(crate) struct Obra {
    pub tipos: Vec<Tipo>,
    /// De qué sale cada valor, para simplificar mirando un paso atrás.
    pub defs: HashMap<V, (Op, Vec<Arg>)>,
    pila: Vec<Vec<Inst>>,
    /// Las cuentas ya hechas que se ven desde aquí, un nivel por bloque abierto.
    vistas: Vec<HashMap<Clave, V>>,
}

impl Obra {
    pub(crate) fn nueva(tipos: Vec<Tipo>) -> Self {
        Obra { tipos, defs: HashMap::new(), pila: vec![vec![]], vistas: vec![HashMap::new()] }
    }

    pub(crate) fn valor(&mut self, ty: Tipo) -> V {
        self.tipos.push(ty);
        self.tipos.len() as V - 1
    }

    pub(crate) fn ty(&self, a: &Arg) -> Tipo {
        match a {
            Arg::V(v) => self.tipos[*v as usize].clone(),
            Arg::C(c) => c.ty.clone(),
        }
    }

    pub(crate) fn pon(&mut self, i: Inst) {
        self.pila.last_mut().expect("un bloque abierto").push(i);
    }

    pub(crate) fn abre(&mut self) {
        self.pila.push(vec![]);
        self.vistas.push(HashMap::new());
    }

    pub(crate) fn cierra(&mut self) -> Vec<Inst> {
        self.vistas.pop();
        self.pila.pop().expect("un bloque abierto")
    }

    pub(crate) fn fondo(&self) -> usize {
        self.pila.len()
    }
    /// Olvida los bloques que se quedaron a medias.
    pub(crate) fn vuelve(&mut self, fondo: usize) {
        self.pila.truncate(fondo);
        self.vistas.truncate(fondo);
    }

    /// Los tipos y las instrucciones de todo lo construido.
    pub(crate) fn acaba(mut self) -> (Vec<Tipo>, Vec<Inst>) {
        assert_eq!(self.pila.len(), 1, "queda un bloque abierto");
        (self.tipos, self.pila.pop().unwrap_or_default())
    }

    pub(crate) fn haz(&mut self, op: Op, args: &[Arg], ty: &Tipo) -> Arg {
        self.haz_como(op, args, ty, false)
    }

    pub(crate) fn haz_como(&mut self, op: Op, args: &[Arg], ty: &Tipo, estricta: bool) -> Arg {
        if let Some(a) = self.simplifica(op, args, ty) {
            return a;
        }
        if let Some((op, args)) = self.mas_barata(op, args) {
            return self.haz_como(op, &args, ty, estricta);
        }
        let clave = (op, args.to_vec(), ty.clone(), estricta);
        if let Some(v) = self.vistas.iter().rev().find_map(|m| m.get(&clave)) {
            return Arg::V(*v);
        }
        let v = self.valor(ty.clone());
        self.vistas.last_mut().expect("un bloque abierto").insert(clave, v);
        self.defs.insert(v, (op, args.to_vec()));
        self.pon(Inst::Haz { v, op, args: args.to_vec(), estricta });
        Arg::V(v)
    }

    /// La operación de dos operandos, con el tipo de ellos.
    pub(crate) fn dos(&mut self, op: Op, a: &Arg, b: &Arg) -> Arg {
        let t = self.ty(a);
        self.haz(op, &[a.clone(), b.clone()], &t)
    }
    pub(crate) fn uno(&mut self, op: Op, a: &Arg) -> Arg {
        let t = self.ty(a);
        self.haz(op, std::slice::from_ref(a), &t)
    }
    pub(crate) fn cmp(&mut self, op: Op, a: &Arg, b: &Arg) -> Arg {
        self.haz(op, &[a.clone(), b.clone()], &Tipo::Bool)
    }
    pub(crate) fn elige(&mut self, c: &Arg, a: &Arg, b: &Arg) -> Arg {
        let t = self.ty(a);
        self.haz(Op::Elige, &[c.clone(), a.clone(), b.clone()], &t)
    }
    pub(crate) fn conv(&mut self, a: &Arg, ty: &Tipo) -> Arg {
        self.haz(Op::Conv, std::slice::from_ref(a), ty)
    }
    pub(crate) fn bits(&mut self, a: &Arg, ty: &Tipo) -> Arg {
        self.haz(Op::Bits, std::slice::from_ref(a), ty)
    }
    pub(crate) fn o(&mut self, a: &Arg, b: &Arg) -> Arg {
        self.dos(Op::O, a, b)
    }
    pub(crate) fn y(&mut self, a: &Arg, b: &Arg) -> Arg {
        self.dos(Op::Y, a, b)
    }
    pub(crate) fn no(&mut self, a: &Arg) -> Arg {
        self.uno(Op::No, a)
    }

    /// Los bits de un real sin signo, comparados con los del infinito: mayor es un NaN, igual un infinito y menor un número. No
    /// se fía de las comparaciones de la GPU, que puede dar por hecho que no hay NaN.
    pub(crate) fn es(&mut self, op: Op, x: &Arg) -> Arg {
        let t = self.ty(x);
        let (u, m) = (t.sin_signo(), match t.bits() { 16 => 10, 32 => 23, _ => 52 });
        let abs = mascara(t.bits() - 1);
        let b = self.bits(x, &u);
        let b = self.y(&b, &cte(&u, abs as i128));
        self.cmp(op, &b, &cte(&u, (abs & !mascara(m)) as i128))
    }

    pub(crate) fn trampa(&mut self, c: &Arg, codigo: u32) {
        if *c != boolc(false) {
            self.pon(Inst::Trampa { c: c.clone(), codigo });
        }
    }

    pub(crate) fn lee(&mut self, buf: usize, i: &Arg, mirado: bool, ty: &Tipo) -> Arg {
        let v = self.valor(ty.clone());
        self.pon(Inst::Lee { v, buf, i: i.clone(), mirado });
        Arg::V(v)
    }

    pub(crate) fn var(&mut self, ini: &Arg) -> V {
        let v = self.valor(self.ty(ini));
        self.pon(Inst::Var { v, ini: ini.clone() });
        v
    }
    pub(crate) fn lee_var(&mut self, de: V) -> Arg {
        let v = self.valor(self.tipos[de as usize].clone());
        self.pon(Inst::LeeVar { v, de });
        Arg::V(v)
    }
    pub(crate) fn pon_var(&mut self, v: V, x: &Arg) {
        self.pon(Inst::PonVar { v, x: x.clone() });
    }

    /// Un `if` que da un valor. Si la condición ya se sabe, solo queda su rama.
    pub(crate) fn si(&mut self, c: &Arg, ty: &Tipo, a: impl FnOnce(&mut Self) -> Arg, b: impl FnOnce(&mut Self) -> Arg) -> Arg {
        match c {
            Arg::C(k) if k.bits != 0 => a(self),
            Arg::C(_) => b(self),
            _ => {
                let r = self.var(&cero(ty));
                self.abre();
                let x = a(self);
                self.pon_var(r, &x);
                let si = self.cierra();
                self.abre();
                let y = b(self);
                self.pon_var(r, &y);
                let no = self.cierra();
                self.pon(Inst::Si { c: c.clone(), si, no });
                self.lee_var(r)
            }
        }
    }

    pub(crate) fn para(&mut self, desde: &Arg, hasta: &Arg, f: impl FnOnce(&mut Self, &Arg)) {
        let i = self.valor(self.ty(hasta));
        self.abre();
        f(self, &Arg::V(i));
        let cuerpo = self.cierra();
        self.pon(Inst::Para { i, desde: desde.clone(), hasta: hasta.clone(), cuerpo });
    }

    /// La misma cuenta de enteros con otra operación que cuesta menos.
    fn mas_barata(&self, op: Op, args: &[Arg]) -> Option<(Op, Vec<Arg>)> {
        let def = |a: &Arg| if let Arg::V(v) = a { self.defs.get(v) } else { None };
        let t = self.ty(&args[0]);
        if !t.es_int() {
            return None;
        }
        // Dos conversiones seguidas, si la de en medio no pierde nada de lo que queda al final.
        if op == Op::Conv
            && let Some((Op::Conv, m)) = def(&args[0])
        {
            let de = self.ty(&m[0]);
            if de.es_int() && !de.signo() && (de.bits() < t.bits() || de.bits() == t.bits() && !t.signo()) {
                return Some((Op::Conv, m.clone()));
            }
        }
        let Some(Arg::C(k)) = args.get(1) else { return None };
        if t.signo() {
            return None;
        }
        // Potencias de dos sin signo, y dos desplazamientos seguidos.
        let pot = k.bits.is_power_of_two().then(|| k.bits.trailing_zeros());
        match (op, pot) {
            (Op::Mul, Some(n)) => Some((Op::Shl, vec![args[0].clone(), u32c(n)])),
            (Op::Div, Some(n)) => Some((Op::Shr, vec![args[0].clone(), u32c(n)])),
            (Op::Resto, Some(_)) => Some((Op::Y, vec![args[0].clone(), cte(&t, k.bits as i128 - 1)])),
            (Op::Shr, _) => match def(&args[0]) {
                Some((Op::Shr, m)) if let Arg::C(j) = &m[1] => {
                    let n = (j.bits + k.bits) as u32;
                    Some(if n >= t.bits() { (Op::Y, vec![m[0].clone(), cero(&t)]) } else { (Op::Shr, vec![m[0].clone(), u32c(n)]) })
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Lo que se sabe sin calcularlo. En reales, nada: un cero o un NaN lo cambiarían.
    fn simplifica(&self, op: Op, args: &[Arg], ty: &Tipo) -> Option<Arg> {
        use Op::*;
        let k = |i: usize| if let Arg::C(c) = &args[i] { Some(c) } else { None };
        let ta = self.ty(&args[0]);
        let entero = ta.es_int() || ta == Tipo::Bool;
        match (op, args) {
            (Conv, [a]) if ta == *ty => return Some(a.clone()),
            (Bits, [a]) if ta == *ty => return Some(a.clone()),
            (Elige, [_, a, b]) if a == b => return Some(a.clone()),
            (Elige, [_, a, b]) => {
                return match k(0) {
                    Some(c) => Some(if c.bits != 0 { a.clone() } else { b.clone() }),
                    // Un sí o no ya es su condición.
                    None if *a == boolc(true) && *b == boolc(false) => Some(args[0].clone()),
                    None => None,
                };
            }
            (Baja | Alta, [Arg::V(v)]) => {
                if let Some((Une, m)) = self.defs.get(v) {
                    return Some(m[usize::from(op == Alta)].clone());
                }
            }
            (Baja, [Arg::C(c)]) => return Some(u32c(c.bits as u32)),
            (Alta, [Arg::C(c)]) => return Some(u32c((c.bits >> 32) as u32)),
            (Une, [Arg::C(a), Arg::C(b)]) => return Some(Arg::C(Cte { ty: Tipo::Par, bits: a.bits | b.bits << 32 })),
            // Los dos `no` de un `no`, y de una comparación de enteros, la contraria.
            (No, [Arg::V(v)]) => {
                if let Some((No, m)) = self.defs.get(v) {
                    return Some(m[0].clone());
                }
            }
            _ => {}
        }
        if !entero {
            return None;
        }
        let n = ta.bits();
        let todo = mascara(n);
        let da = |v: i128| Some(cte(ty, v));
        if let (Some(a), Some(b)) = (k(0), args.get(1).and_then(|_| k(1))) {
            let (x, y) = (a.valor(), b.valor());
            let cabe = |v: i128| cte(&ta, v) == Arg::C(Cte { ty: ta.clone(), bits: v as u64 & todo }) && Cte { ty: ta.clone(), bits: v as u64 & todo }.valor() == v;
            return match op {
                Suma => da(x + y),
                Resta => da(x - y),
                Mul => da(x.wrapping_mul(y)),
                Div if y != 0 => da(x / y),
                Resto if y != 0 => da(x % y),
                Min => da(x.min(y)),
                Max => da(x.max(y)),
                Y => da((a.bits & b.bits) as i128),
                O => da((a.bits | b.bits) as i128),
                Xor => da((a.bits ^ b.bits) as i128),
                Shl => da(((a.bits as u128) << y) as i128),
                Shr => da(x >> y),
                Eq => Some(boolc(x == y)),
                Ne => Some(boolc(x != y)),
                Lt => Some(boolc(x < y)),
                Le => Some(boolc(x <= y)),
                Gt => Some(boolc(x > y)),
                Ge => Some(boolc(x >= y)),
                DesbordaSuma => Some(boolc(!cabe(x + y))),
                DesbordaResta => Some(boolc(!cabe(x - y))),
                DesbordaMul => Some(boolc(x.checked_mul(y).is_none_or(|p| !cabe(p)))),
                MulAlta => da((x * y) >> 32),
                _ => None,
            };
        }
        if let ([_], Some(a)) = (args, k(0)) {
            return match op {
                No if ta == Tipo::Bool => Some(boolc(a.bits == 0)),
                No => da(!a.bits as i128),
                Neg => da(-a.valor()),
                Conv if ty.es_int() => da(a.valor()),
                Bits if ty.es_int() => da(a.bits as i128),
                Unos => da(a.bits.count_ones() as i128),
                CerosAltos => da((a.bits << (64 - n)).leading_zeros().min(n) as i128),
                CerosBajos => da(a.bits.trailing_zeros().min(n) as i128),
                _ => None,
            };
        }
        let [a, b] = args else { return None };
        let c = k(1).map(|c| c.bits).or_else(|| if matches!(op, Suma | Mul | MulAlta | Y | O | Xor) { k(0).map(|c| c.bits) } else { None });
        let otro = if k(1).is_some() { a } else { b };
        match (op, c) {
            (Suma | Resta | O | Xor | Shl | Shr, Some(0)) => Some(otro.clone()),
            (Mul | Div, Some(1)) if ta != Tipo::Bool => Some(otro.clone()),
            (Mul | Y, Some(0)) => Some(cero(ty)),
            (Y, Some(m)) if m == todo => Some(otro.clone()),
            (O, Some(m)) if m == todo => Some(cte(ty, m as i128)),
            (Resto, Some(1)) => Some(cero(ty)),
            (MulAlta, Some(0 | 1)) => Some(cero(ty)),
            (Le, Some(m)) if m == todo && !ta.signo() && k(1).is_some() => Some(boolc(true)),
            (Gt, Some(m)) if m == todo && !ta.signo() && k(1).is_some() => Some(boolc(false)),
            (DesbordaSuma | DesbordaResta, Some(0)) if k(1).is_some() => Some(boolc(false)),
            (Lt, Some(0)) if !ta.signo() => Some(boolc(false)),
            (Ge, Some(0)) if !ta.signo() => Some(boolc(true)),
            (Y | O | Min | Max, _) if a == b => Some(a.clone()),
            (Xor | Resta, _) if a == b => Some(cero(ty)),
            (Eq | Le | Ge, _) if a == b => Some(boolc(true)),
            (Ne | Lt | Gt, _) if a == b => Some(boolc(false)),
            _ => None,
        }
    }
}
