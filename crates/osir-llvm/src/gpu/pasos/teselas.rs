//! Teselas: un hilo hace unas filas de entrada por unas de pesos en un solo recorrido, y cada lectura común se hace una vez.
//!
//! El kernel es `sale[e] = …` con `e = t·d + o`, y dentro del bucle hay una lectura que solo depende de `t` y otra que solo depende de
//! `o`. Se escriben los `T·R` cuerpos a la vez: cada elemento hace las mismas cuentas y en el mismo orden, así que salen los mismos bits.
//!
//! El host no se entera. Cada grupo de trabajo sigue teniendo tantos hilos como elementos, y trabaja uno de cada `T·R`. Una banda son `T`
//! filas de salida: `T·d` elementos, que hacen exactamente `d/R` hilos si `d` es múltiplo de `R`. Cada hilo hace dos cosas:
//!
//! ```text
//! si mi elemento no está en una banda de las que van por teselas: el cuerpo de siempre
//! si soy de los que trabajan y mi tesela está en una de esas bandas: la tesela
//! ```
//!
//! Van por teselas las bandas enteras, y solo si con el último elemento de todas ninguna lectura se sale: los índices no bajan cuando suben
//! `t`, `o` o un contador. Un cociente de `t` por algo de fuera tiene que ser el mismo en toda la banda. Lo que se decide es igual para todos
//! los hilos de una banda, y por eso cada elemento lo escribe uno y solo uno.

use super::*;

/// Con menos hilos trabajando, la GPU no se llena y sale peor. En un M4, que tiene sitio para 1.280 a la vez, un producto de 4 filas por
/// 1.024 salidas tarda un 12 % más con 512 hilos que con uno por salida, y uno de 16 por 768 ya va a la mitad con 1.536.
const MINIMO: u32 = 1024;

thread_local! {
    static DESDE: std::cell::Cell<u32> = const { std::cell::Cell::new(MINIMO) };
}

/// Cambia en este hilo los que tienen que trabajar como poco. Es para las pruebas, que van con pocas salidas.
pub fn desde(hilos: u32) {
    DESDE.with(|d| d.set(hilos));
}

/// Lo que vale una cuenta dentro de la tesela, sin tener que hacerla.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hoja {
    /// `e`, `e / d`, `(e / d)·d` y `e % d`.
    E,
    T,
    Td,
    O,
    /// `(e % d) >> k`, igual en todas las columnas de la tesela.
    Oc(u64),
    /// Lo mismo de `t` con el divisor `k`: `t / g`, `(t / g)·g` y `t % g`.
    Q(usize),
    Qg(usize),
    R(usize),
}

/// Cómo sale cada elemento de su fila y su columna.
struct Reparto<'a> {
    b: &'a [Inst],
    /// Lo que no depende del elemento, que se calcula antes.
    fijas: Vec<&'a Inst>,
    defs: HashMap<V, (Op, &'a [Arg])>,
    /// Ordenadas: de recorrerlas salen cuentas, y el código tiene que ser siempre el mismo.
    hojas: std::collections::BTreeMap<V, Hoja>,
    d: Option<Arg>,
    grupos: Vec<Arg>,
    cols: u32,
}

impl<'a> Reparto<'a> {
    /// Nada si el cuerpo no se puede repetir.
    fn nuevo(b: &'a [Inst], tipos: &[Tipo], gid: V, cols: u32) -> Option<Self> {
        if hay(b, &|x| matches!(x, Inst::Rompe { .. } | Inst::Barrera | Inst::LeeGrupo { .. } | Inst::PonGrupo { .. } | Inst::Junta { .. })) {
            return None;
        }
        let mut r = Reparto { b, fijas: vec![], defs: HashMap::new(), hojas: [(gid, Hoja::E)].into(), d: None, grupos: vec![], cols };
        let mut cambian = HashSet::from([gid]);
        for x in b {
            let Inst::Haz { v, op, args, .. } = x else {
                define(x, &mut |v| _ = cambian.insert(v));
                continue;
            };
            r.defs.insert(*v, (*op, args));
            if args.iter().all(|a| !matches!(a, Arg::V(v) if cambian.contains(v))) {
                r.fijas.push(x);
                continue;
            }
            cambian.insert(*v);
            // Pasado a un real o a un entero corto ya no es el índice, aunque luego se vuelva a ensanchar.
            let cabe = matches!(tipos[*v as usize], Tipo::Int { bits: 64, .. } | U32);
            if let Some(h) = r.hoja(*op, args, &cambian).filter(|_| cabe) {
                r.hojas.insert(*v, h);
            }
        }
        Some(r)
    }

    fn def(&self, a: &Arg) -> Option<(Op, &'a [Arg])> {
        if let Arg::V(v) = a { self.defs.get(v).copied() } else { None }
    }

    /// ¿Es `x == 0`? Da `x`.
    fn si_cero(&self, c: &Arg) -> Option<Arg> {
        match self.def(c)? {
            (Op::Eq, [x, Arg::C(k)]) if k.bits == 0 => Some(x.clone()),
            _ => None,
        }
    }

    /// El divisor, sin el uno que se le pone si es cero.
    fn divisor(&self, x: &Arg) -> Arg {
        match self.def(x) {
            Some((Op::Elige, [c, Arg::C(k), d])) if k.bits == 1 && self.si_cero(c).as_ref() == Some(d) => d.clone(),
            _ => x.clone(),
        }
    }

    fn hoja(&mut self, op: Op, a: &[Arg], cambian: &HashSet<V>) -> Option<Hoja> {
        let de = |r: &Self, a: &Arg| if let Arg::V(v) = a { r.hojas.get(v).copied() } else { None };
        // Con el divisor a cero se para, y entonces no hay teselas.
        if let (Op::Elige, [c, _, x]) = (op, a) {
            let h = de(self, x)?;
            let cero = self.si_cero(c)?;
            return (self.dividido(h) == Some(&cero)).then_some(h);
        }
        let h = de(self, &a[0]);
        if let (Op::Conv, Some(h)) = (op, h) {
            return Some(h);
        }
        let fijo = |x: &Arg| !matches!(x, Arg::V(v) if cambian.contains(v));
        if let (Some(Hoja::O), Op::Shr, Some(Arg::C(k))) = (h, op, a.get(1))
            && k.bits < 32
            && (1u64 << k.bits).is_multiple_of(self.cols.into())
        {
            return Some(Hoja::Oc(k.bits));
        }
        // `x / g`, `x % g`, y lo mismo con potencias de dos.
        if let (Some(h @ (Hoja::E | Hoja::T)), Some(k)) = (h, a.get(1).filter(|k| fijo(k))) {
            let dos = |n: u64| (n < 32).then(|| u64c(1 << n));
            let (g, cociente) = match (op, k) {
                (Op::Div, k) => (Some(self.divisor(k)), true),
                (Op::Resto, k) => (Some(self.divisor(k)), false),
                (Op::Shr, Arg::C(n)) => (dos(n.bits), true),
                (Op::Y, Arg::C(n)) if (n.bits + 1).is_power_of_two() => (dos((n.bits + 1).trailing_zeros().into()), false),
                _ => (None, false),
            };
            if let Some(g) = g {
                if h == Hoja::E {
                    return (*self.d.get_or_insert_with(|| g.clone()) == g).then_some(if cociente { Hoja::T } else { Hoja::O });
                }
                let i = self.grupos.iter().position(|x| *x == g).unwrap_or_else(|| {
                    self.grupos.push(g);
                    self.grupos.len() - 1
                });
                return Some(if cociente { Hoja::Q(i) } else { Hoja::R(i) });
            }
        }
        match (op, a) {
            (Op::Mul | Op::Shl, [x, y]) => {
                let (h, x) = de(self, x).map(|h| (h, y)).or_else(|| de(self, y).map(|h| (h, x)))?;
                let x = match (op, x) {
                    (Op::Shl, Arg::C(n)) if n.bits < 32 => u64c(1 << n.bits),
                    (Op::Shl, _) => return None,
                    _ => self.divisor(x),
                };
                let sale = match h {
                    Hoja::T => Hoja::Td,
                    Hoja::Q(i) => Hoja::Qg(i),
                    _ => return None,
                };
                (self.dividido(h) == Some(&x)).then_some(sale)
            }
            (Op::Resta, [x, y]) => match (de(self, x)?, de(self, y)?) {
                (Hoja::E, Hoja::Td) => Some(Hoja::O),
                (Hoja::T, Hoja::Qg(i)) => Some(Hoja::R(i)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Por qué se dividió para sacar esto.
    fn dividido(&self, h: Hoja) -> Option<&Arg> {
        match h {
            Hoja::T | Hoja::O | Hoja::Td => self.d.as_ref(),
            Hoja::Q(i) | Hoja::R(i) | Hoja::Qg(i) => Some(&self.grupos[i]),
            Hoja::E | Hoja::Oc(_) => None,
        }
    }

    fn valores_fijos(&self) -> HashSet<V> {
        self.fijas.iter().filter_map(|x| if let Inst::Haz { v, .. } = x { Some(*v) } else { None }).collect()
    }

    /// Los divisores de `t` en 32 bits, exigiendo que no sean cero.
    fn divisores(&self, c: &mut Copia, g: &mut Guarda) -> Vec<Arg> {
        self.grupos.iter().map(|x| {
            let x = c.arg(x);
            let x = g.en_32(&mut c.o, &x);
            let hay = c.o.cmp(Op::Ne, &x, &u32c(0));
            g.ok = c.o.y(&g.ok, &hay);
            c.o.elige(&hay, &x, &u32c(1))
        }).collect()
    }

    /// Lo más que vale cada hoja, con el último elemento, la última fila y la última columna.
    fn topes(&self, o: &mut Obra, g: &mut Guarda, ultimo: &Arg, ultima: &Arg, ultima_o: &Arg, grupos: &[Arg]) {
        for (v, h) in &self.hojas {
            let t = match h {
                Hoja::E | Hoja::Td => ultimo.clone(),
                Hoja::T | Hoja::Qg(_) => ultima.clone(),
                Hoja::O => ultima_o.clone(),
                Hoja::Oc(k) => o.dos(Op::Shr, ultima_o, &u32c(*k as u32)),
                Hoja::Q(i) => o.dos(Op::Div, ultima, &grupos[*i]),
                Hoja::R(i) => o.dos(Op::Resta, &grupos[*i], &u32c(1)),
            };
            g.topes.insert(*v, (t, boolc(true)));
        }
    }

    /// Donde ya se ha mirado que ningún divisor es cero.
    fn sin_ceros(&self, m: &mut Mapa) {
        for x in self.fijas.iter().copied().chain(self.b) {
            if let Inst::Haz { v, .. } = x
                && self.si_cero(&Arg::V(*v)).is_some_and(|x| self.d.as_ref() == Some(&x) || self.grupos.contains(&x))
            {
                m.insert(*v, boolc(false));
            }
        }
    }

    /// ¿Hay un bucle con una lectura que comparten las salidas de una fila y otra que comparten las filas?
    fn comparte(&self, n: &Nido) -> bool {
        self.b.iter().any(|x| {
            let Inst::Para { .. } = x else { return false };
            let (mut de_t, mut de_o) = (false, false);
            define(x, &mut |v| {
                if let Some((_, i, _)) = n.miradas.get(&v) {
                    let (t, o) = self.depende(n, i);
                    de_t |= t && !o;
                    de_o |= o && !t;
                }
            });
            de_t && de_o
        })
    }

    /// ¿Cambia de una fila a otra de la tesela? ¿Y de una columna a otra? Es un índice de [`Nido::acotado`].
    fn depende(&self, n: &Nido, a: &Arg) -> (bool, bool) {
        let Arg::V(v) = a else { return (false, false) };
        match (self.hojas.get(v), n.defs.get(v)) {
            (Some(Hoja::E), _) => (true, true),
            (Some(Hoja::T | Hoja::Td | Hoja::R(_)), _) => (true, false),
            (Some(Hoja::O), _) => (false, true),
            (Some(_), _) => (false, false),
            (None, Some((_, m))) if !n.fuera(a) => m.iter().map(|x| self.depende(n, x)).fold((false, false), |a, b| (a.0 | b.0, a.1 | b.1)),
            _ => (false, false),
        }
    }
}

/// Un kernel sin bucles, de cuatro en cuatro salidas seguidas: trabaja un hilo de cada cuatro. Lo que se saca de `e / d` se divide una
/// vez y no cuatro, y una lectura que las cuatro comparten se hace una vez. Como en las teselas, el host no se entera, y las salidas que
/// sobran, o todas si alguna lectura se puede salir, van por el cuerpo de siempre.
pub(super) fn cuartetos(n: &Nucleo, f: &'static Ficha) -> Option<Nucleo> {
    f.teselas?;
    if !matches!(n.clase, MetalKernelKind::For | MetalKernelKind::Map) || !n.grupo.is_multiple_of(4) || hay(&n.cuerpo, &|x| matches!(x, Inst::Para { .. })) {
        return None;
    }
    let (b, cuenta) = cuerpo_de(n, 4)?;
    let r = Reparto::nuevo(b, &n.tipos, n.gid, 1)?;
    let fijas = r.valores_fijos();
    let nido = Nido::de(b, &n.tipos, &r.hojas.keys().copied().collect(), &fijas)?;
    Some(copia_con(n, f, igual, igual_paso, |c| {
        r.fijas.iter().for_each(|x| c.inst(x));
        let (gid, lid, wid, cuantos) = (c.arg(&Arg::V(n.gid)), c.arg(&Arg::V(n.lid)), c.arg(&Arg::V(n.wid)), c.arg(&cuenta));
        let bastan = c.o.cmp(Op::Ge, &cuantos, &u32c(DESDE.with(|d| d.get()) * 4));
        let mut g = Guarda { ok: bastan, topes: HashMap::new(), vueltas: HashMap::new() };
        // Con cuatro columnas o más, un cuarteto cae en una fila o en dos.
        let d = r.d.as_ref().map(|d| {
            let d = c.arg(d);
            let d = g.en_32(&mut c.o, &d);
            let hay = c.o.cmp(Op::Ge, &d, &u32c(4));
            g.ok = c.o.y(&g.ok, &hay);
            c.o.elige(&hay, &d, &u32c(4))
        });
        let grupos = r.divisores(c, &mut g);
        let o = &mut c.o;
        let ultimo = o.dos(Op::Max, &cuantos, &u32c(1));
        let ultimo = o.dos(Op::Resta, &ultimo, &u32c(1));
        let (ultima, ultima_o) = match &d {
            None => (u32c(0), u32c(0)),
            Some(d) => {
                let u = o.dos(Op::Resta, d, &u32c(1));
                (o.dos(Op::Div, &ultimo, d), o.dos(Op::Min, &ultimo, &u))
            }
        };
        r.topes(o, &mut g, &ultimo, &ultima, &ultima_o, &grupos);
        g.mira(c, &nido);
        let enteros = c.o.dos(Op::Shr, &cuantos, &u32c(2));
        let enteros = c.o.elige(&g.ok, &enteros, &u32c(0));

        // El cuerpo de siempre, en las que no van de cuatro en cuatro.
        let hechas = c.o.dos(Op::Shl, &enteros, &u32c(2));
        let (hay, sin_hacer) = (c.o.cmp(Op::Lt, &gid, &cuantos), c.o.cmp(Op::Ge, &gid, &hechas));
        let toca = c.o.y(&hay, &sin_hacer);
        let antes = c.mapa.clone();
        let si = c.suelto(b);
        c.o.pon(Inst::Si { c: toca, si, no: vec![] });

        let trabaja = c.o.cmp(Op::Lt, &lid, &u32c(n.grupo / 4));
        c.o.abre();
        let k = c.o.dos(Op::Mul, &wid, &u32c(n.grupo / 4));
        let k = c.o.dos(Op::Suma, &k, &lid);
        let hace = c.o.cmp(Op::Lt, &k, &enteros);
        c.abre();
        let o = &mut c.o;
        let e0 = o.dos(Op::Shl, &k, &u32c(2));
        let fila = d.as_ref().map(|d| {
            let t = o.dos(Op::Div, &e0, d);
            let td = o.dos(Op::Mul, &t, d);
            let col = o.dos(Op::Resta, &e0, &td);
            // Si las filas son de un múltiplo de cuatro, el cuarteto está entero en una.
            (d, t, td, col, matches!(d, Arg::C(d) if d.bits % 4 == 0))
        });
        let mut mapas = vec![];
        for j in (0..4).map(u32c) {
            let e = o.dos(Op::Suma, &e0, &j);
            let (t, td, col) = match &fila {
                None => (u32c(0), u32c(0), u32c(0)),
                Some((d, t, td, col, justa)) => {
                    let c = o.dos(Op::Suma, col, &j);
                    if *justa || j == u32c(0) {
                        (t.clone(), td.clone(), c)
                    } else {
                        let pasa = o.cmp(Op::Ge, &c, d);
                        let (t1, td1, c1) = (o.dos(Op::Suma, t, &u32c(1)), o.dos(Op::Suma, td, d), o.dos(Op::Resta, &c, d));
                        (o.elige(&pasa, &t1, t), o.elige(&pasa, &td1, td), o.elige(&pasa, &c1, &c))
                    }
                }
            };
            let mut m = antes.clone();
            for (v, h) in &r.hojas {
                let x = match h {
                    Hoja::E => e.clone(),
                    Hoja::T => t.clone(),
                    Hoja::Td => td.clone(),
                    Hoja::O => col.clone(),
                    Hoja::Oc(k) => o.dos(Op::Shr, &col, &u32c(*k as u32)),
                    Hoja::Q(i) | Hoja::Qg(i) | Hoja::R(i) => {
                        let q = o.dos(Op::Div, &t, &grupos[*i]);
                        let qg = o.dos(Op::Mul, &q, &grupos[*i]);
                        match h {
                            Hoja::Q(_) => q,
                            Hoja::Qg(_) => qg,
                            _ => o.dos(Op::Resta, &t, &qg),
                        }
                    }
                };
                m.insert(*v, o.conv(&x, &n.tipos[*v as usize]));
            }
            r.sin_ceros(&mut m);
            mapas.push(m);
        }
        // El camino largo de las divisiones, una vez para las cuatro y no dentro de cada una: aunque no se use, ocupa registros.
        // Hasta saber si el corto vale, lo que se calcula con él no puede verse fuera: ni lo que se escribe ni los avisos de error.
        let k = corte(b);
        let (cuentas, escrituras) = b.split_at(k.unwrap_or(b.len()));
        let (avisos, cuentas): (Vec<&Inst>, Vec<&Inst>) = cuentas.iter().partition(|x| k.is_some() && matches!(x, Inst::Trampa { .. }));
        let mut valen = boolc(true);
        for x in cuentas.into_iter().filter(|x| !matches!(x, Inst::Haz { v, .. } if fijas.contains(v) || r.hojas.contains_key(v))) {
            let (v, args, corta, vale) = match x {
                Inst::Haz { v, op: Op::Llama(Ayuda::Divide), args, .. } if k.is_some() => (v, args, Ayuda::DivideCorta, Ayuda::DivideVale),
                Inst::Haz { v, op: Op::Llama(Ayuda::Inverso), args, .. } if k.is_some() => (v, args, Ayuda::InversoCorto, Ayuda::InversoVale),
                _ => {
                    c.rapida(&nido, &g, x, &mut mapas);
                    continue;
                }
            };
            for m in &mut mapas {
                c.para_una(m, |c| {
                    let args: Vec<Arg> = args.iter().map(|a| c.arg(a)).collect();
                    let r = c.o.haz(Op::Llama(corta), &args, &F32);
                    c.mapa.insert(*v, r);
                    let vale = c.o.haz(Op::Llama(vale), &args, &Tipo::Bool);
                    valen = c.o.y(&valen, &vale);
                });
            }
        }
        c.abre();
        avisos.into_iter().chain(escrituras).for_each(|x| c.rapida(&nido, &g, x, &mut mapas));
        let si = c.cierra();
        let mut no = vec![];
        if valen != boolc(true) {
            c.o.abre();
            let j = c.o.valor(U32);
            c.o.abre();
            let e = c.o.dos(Op::Suma, &e0, &Arg::V(j));
            c.mapa = antes;
            c.mapa.insert(n.gid, e);
            c.paso = despacio;
            c.bloque(b);
            c.paso = igual_paso;
            let cuerpo = c.o.cierra();
            c.o.pon(Inst::Para { i: j, desde: u32c(0), hasta: u32c(4), cuerpo });
            no = c.o.cierra();
        }
        match valen {
            Arg::C(_) => si.into_iter().for_each(|x| c.o.pon(x)),
            _ => c.o.pon(Inst::Si { c: valen, si, no }),
        }
        let si = c.cierra();
        c.o.pon(Inst::Si { c: hace, si, no: vec![] });
        let si = c.o.cierra();
        c.o.pon(Inst::Si { c: trabaja, si, no: vec![] });
    }))
}

/// Dónde empiezan las escrituras, si hay divisiones que puedan dejar el camino largo para una sola vez: todo lo que se ve desde fuera
/// tiene que poder esperar a que se sepa si el corto vale. Una lectura que puede salirse avisa en cuanto se hace, y no espera.
fn corte(b: &[Inst]) -> Option<usize> {
    let sale = |x: &Inst| matches!(x, Inst::Escribe { .. });
    let k = b.iter().position(sale).filter(|k| b[*k..].iter().all(sale))?;
    let divide = |x: &Inst| matches!(x, Inst::Haz { op: Op::Llama(Ayuda::Divide | Ayuda::Inverso), .. });
    let avisa = |x: &Inst| matches!(x, Inst::Trampa { .. } | Inst::Lee { mirado: false, .. });
    let espera = |x: &Inst| matches!(x, Inst::Trampa { .. }) || !hay(std::slice::from_ref(x), &avisa);
    let desde = b[..k].iter().position(divide)?;
    b[desde..k].iter().all(espera).then_some(k)
}

/// Las divisiones, por el camino que vale siempre.
fn despacio(c: &mut Copia, x: &Inst) -> bool {
    let Inst::Haz { v, op: Op::Llama(Ayuda::Divide | Ayuda::Inverso), args, .. } = x else { return false };
    let args: Vec<Arg> = args.iter().map(|a| c.arg(a)).collect();
    let r = ayudas::despacio(&mut c.o, &args);
    c.mapa.insert(*v, r);
    true
}

/// Lo que hace cada elemento y cuántos hay, si el kernel es solo eso y se puede repetir `veces`.
fn cuerpo_de(n: &Nucleo, veces: usize) -> Option<(&[Inst], Arg)> {
    let [Inst::Haz { v: dentro, op: Op::Lt, args, .. }, Inst::Si { c: Arg::V(si), si: b, no }] = n.cuerpo.as_slice() else { return None };
    (dentro == si && no.is_empty() && args[0] == Arg::V(n.gid) && cuantas(b) * veces <= MAX_NIDO).then(|| (b.as_slice(), args[1].clone()))
}

/// El kernel con sus teselas, o nada si no tiene esa forma.
pub(super) fn teselas(n: &Nucleo, f: &'static Ficha) -> Option<Nucleo> {
    let (cols, filas) = f.teselas?;
    let por = cols * filas;
    if !matches!(n.clase, MetalKernelKind::For | MetalKernelKind::Map) || !n.grupo.is_multiple_of(por) {
        return None;
    }
    let (b, cuenta) = cuerpo_de(n, por as usize)?;
    let r = Reparto::nuevo(b, &n.tipos, n.gid, cols)?;
    let d = r.d.clone()?;
    let fijas = r.valores_fijos();
    let nido = Nido::de(b, &n.tipos, &r.hojas.keys().copied().collect(), &fijas)?;
    if !r.comparte(&nido) {
        return None;
    }

    Some(copia_con(n, f, igual, igual_paso, |c| {
        r.fijas.iter().for_each(|x| c.inst(x));
        let (gid, lid, wid, cuantos) = (c.arg(&Arg::V(n.gid)), c.arg(&Arg::V(n.lid)), c.arg(&Arg::V(n.wid)), c.arg(&cuenta));

        // Si todo cabe, cuántas bandas hay.
        let (d, bien) = { let d = c.arg(&d); estrecha(&mut c.o, &d) };
        let o = &mut c.o;
        let hay = o.cmp(Op::Ne, &d, &u32c(0));
        let sobran = o.dos(Op::Resto, &d, &u32c(cols));
        let justas = o.cmp(Op::Eq, &sobran, &u32c(0));
        let tope = o.dos(Op::Div, &cuantos, &u32c(filas));
        let llega = o.cmp(Op::Le, &d, &tope);
        let bastan = o.cmp(Op::Ge, &cuantos, &u32c(DESDE.with(|d| d.get()) * por));
        let ok = [bien, hay, justas, llega, bastan].iter().fold(boolc(true), |a, b| o.y(&a, b));
        let d = o.elige(&ok, &d, &u32c(cols));
        let (de_banda, por_banda) = (o.dos(Op::Mul, &d, &u32c(filas)), o.dos(Op::Div, &d, &u32c(cols)));
        let bandas = o.dos(Op::Div, &cuantos, &de_banda);

        // Lo más que vale cada cosa.
        let mut g = Guarda { ok, topes: HashMap::new(), vueltas: HashMap::new() };
        let grupos = r.divisores(c, &mut g);
        let o = &mut c.o;
        let ultima = o.dos(Op::Mul, &bandas, &u32c(filas));
        let ultima = o.dos(Op::Resta, &ultima, &u32c(1));
        let ultimo = o.dos(Op::Resta, &cuantos, &u32c(1));
        let ultima_o = o.dos(Op::Resta, &d, &u32c(1));
        r.topes(o, &mut g, &ultimo, &ultima, &ultima_o, &grupos);
        g.mira(c, &nido);
        let bandas = c.o.elige(&g.ok, &bandas, &u32c(0));
        // ¿Va esta banda por teselas?
        let va = |o: &mut Obra, banda: &Arg| {
            let hay = o.cmp(Op::Lt, banda, &bandas);
            grupos.iter().fold(hay, |ok, g| {
                let t = o.dos(Op::Mul, banda, &u32c(filas));
                let u = o.dos(Op::Suma, &t, &u32c(filas - 1));
                let (x, y) = (o.dos(Op::Div, &t, g), o.dos(Op::Div, &u, g));
                let igual = o.cmp(Op::Eq, &x, &y);
                o.y(&ok, &igual)
            })
        };

        // El cuerpo de siempre, en lo que no va por teselas.
        let suya = c.o.dos(Op::Div, &gid, &de_banda);
        let hecho = va(&mut c.o, &suya);
        let sin_hacer = c.o.no(&hecho);
        let hay = c.o.cmp(Op::Lt, &gid, &cuantos);
        let toca = c.o.y(&hay, &sin_hacer);
        c.paso = vueltas;
        let antes = c.mapa.clone();
        let si = c.suelto(b);
        c.paso = igual_paso;
        c.o.pon(Inst::Si { c: toca, si, no: vec![] });

        // La tesela.
        let trabaja = c.o.cmp(Op::Lt, &lid, &u32c(n.grupo / por));
        c.o.abre();
        let k = c.o.dos(Op::Mul, &wid, &u32c(n.grupo / por));
        let k = c.o.dos(Op::Suma, &k, &lid);
        let banda = c.o.dos(Op::Div, &k, &por_banda);
        let hace = va(&mut c.o, &banda);
        c.abre();
        let o = &mut c.o;
        let t0 = o.dos(Op::Mul, &banda, &u32c(filas));
        let o0 = o.dos(Op::Mul, &banda, &por_banda);
        let o0 = o.dos(Op::Resta, &k, &o0);
        let o0 = o.dos(Op::Mul, &o0, &u32c(cols));
        let cocientes: Vec<Arg> = grupos.iter().map(|g| o.dos(Op::Div, &t0, g)).collect();
        let mut mapas = vec![];
        for (dt, dc) in (0..filas).flat_map(|t| (0..cols).map(move |o| (t, o))) {
            let (t, col) = (o.dos(Op::Suma, &t0, &u32c(dt)), o.dos(Op::Suma, &o0, &u32c(dc)));
            let td = o.dos(Op::Mul, &t, &d);
            let mut m = antes.clone();
            for (v, h) in &r.hojas {
                let x = match h {
                    Hoja::E => o.dos(Op::Suma, &td, &col),
                    Hoja::T => t.clone(),
                    Hoja::Td => td.clone(),
                    Hoja::O => col.clone(),
                    Hoja::Oc(k) => o.dos(Op::Shr, &o0, &u32c(*k as u32)),
                    Hoja::Q(i) => cocientes[*i].clone(),
                    Hoja::Qg(i) => o.dos(Op::Mul, &cocientes[*i], &grupos[*i]),
                    Hoja::R(i) => {
                        let q = o.dos(Op::Mul, &cocientes[*i], &grupos[*i]);
                        o.dos(Op::Resta, &t, &q)
                    }
                };
                m.insert(*v, o.conv(&x, &n.tipos[*v as usize]));
            }
            r.sin_ceros(&mut m);
            mapas.push(m);
        }
        for x in b.iter().filter(|x| !matches!(x, Inst::Haz { v, .. } if fijas.contains(v) || r.hojas.contains_key(v))) {
            c.rapida(&nido, &g, x, &mut mapas);
        }
        let si = c.cierra();
        c.o.pon(Inst::Si { c: hace, si, no: vec![] });
        let si = c.o.cierra();
        c.o.pon(Inst::Si { c: trabaja, si, no: vec![] });
    }))
}
