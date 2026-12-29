//! Cuatro vueltas seguidas de un bucle en una, y las cuatro lecturas contiguas de cada índice en una sola de 16 bytes, o de 8 con `f16`.
//!
//! Las cuentas son las mismas y en el mismo orden, así que salen los mismos bits. Un índice vale si sube de uno en uno con el contador.
//! Que empiece en un múltiplo de cuatro se mira una vez, antes de entrar: si alguno no lo hace, el bucle de cuatro no da ninguna vuelta y
//! lo hace todo el de siempre, que va detrás y es también el que acaba las que sobran.
//!
//! Solo bucles sin nada dentro y con todas las lecturas ya miradas ([`vueltas`], [`super::teselas`]). Las cuatro que se juntan las haría
//! también el bucle de siempre, y por eso están todas en el buffer.

use super::*;

const MAX_CUERPO: usize = 128;

struct Dentro<'a> {
    i: V,
    defs: HashMap<V, (Op, &'a [Arg])>,
    todo: HashSet<V>,
}

impl Dentro<'_> {
    /// Cuánto sube con cada vuelta, si sube siempre lo mismo.
    fn paso(&self, a: &Arg) -> Option<u32> {
        let Arg::V(v) = a else { return Some(0) };
        if *v == self.i {
            return Some(1);
        }
        if !self.todo.contains(v) {
            return Some(0);
        }
        let (op, m) = self.defs.get(v)?;
        let p: Vec<u32> = m.iter().map(|a| self.paso(a)).collect::<Option<_>>()?;
        let fijo = |k: usize| if let Arg::C(c) = &m[k] { Some(c.bits as u32) } else { None };
        match op {
            Op::Suma => Some(p[0].wrapping_add(p[1])),
            Op::Resta => Some(p[0].wrapping_sub(p[1])),
            _ if p.iter().all(|p| *p == 0) => Some(0),
            Op::Mul if let Some(k) = fijo(1) => Some(p[0].wrapping_mul(k)),
            Op::Mul if let Some(k) = fijo(0) => Some(p[1].wrapping_mul(k)),
            Op::Shl if let Some(k) = fijo(1) => p[0].checked_shl(k),
            _ => None,
        }
    }

    /// Lo que vale con el contador a `x`, calculado fuera del bucle.
    fn con(&self, c: &mut Copia, a: &Arg, x: &Arg) -> Arg {
        match a {
            Arg::V(v) if *v == self.i => x.clone(),
            Arg::V(v) if let Some((op, m)) = self.defs.get(v) => {
                let m: Vec<Arg> = m.iter().map(|a| self.con(c, a, x)).collect();
                let t = c.tipos[*v as usize].clone();
                c.o.haz(*op, &m, &t)
            }
            _ => c.arg(a),
        }
    }
}

/// Lo mismo sin la constante que se le suma al final, y esta.
fn sin_cte(o: &Obra, a: &Arg) -> (Arg, u32) {
    match a {
        Arg::V(v) if let Some((Op::Suma, m)) = o.defs.get(v) && let Arg::C(k) = &m[1] => {
            let (r, j) = sin_cte(o, &m[0]);
            (r, j.wrapping_add(k.bits as u32))
        }
        _ => (a.clone(), 0),
    }
}

pub(super) fn tandas(c: &mut Copia, inst: &Inst) -> bool {
    let Inst::Para { i, desde, hasta, cuerpo } = inst else { return false };
    let recto = |x: &Inst| matches!(x, Inst::Haz { .. } | Inst::LeeVar { .. } | Inst::PonVar { .. } | Inst::LeePalabra { .. } | Inst::Lee { mirado: true, .. });
    if c.tipos[*i as usize] != U32 || cuerpo.len() > MAX_CUERPO || !cuerpo.iter().all(recto) {
        return false;
    }
    let mut d = Dentro { i: *i, defs: HashMap::new(), todo: HashSet::new() };
    for x in cuerpo {
        define(x, &mut |v| _ = d.todo.insert(v));
        if let Inst::Haz { v, op, args, .. } = x {
            d.defs.insert(*v, (*op, args));
        }
    }
    // Cada índice que vale, y lo que se lee por él.
    let mut juntas: Vec<(usize, Arg, Tipo, Vec<V>)> = vec![];
    for x in cuerpo {
        let (v, buf, i, t) = match x {
            Inst::Lee { v, buf, i, .. } => (*v, *buf, i, c.tipos[*v as usize].clone()),
            Inst::LeePalabra { v, buf, i } => (*v, *buf, i, U32),
            _ => continue,
        };
        let b = &c.bufs[buf];
        let caben = matches!(t, Tipo::Real(16 | 32) | Tipo::Int { bits: 32, .. });
        let escrito = matches!(b.papel, MetalBuffer::Slice { write: true, .. } | MetalBuffer::Partial);
        if !caben || b.atomico || escrito || c.era(i) != U32 || d.paso(i) != Some(1) {
            continue;
        }
        match juntas.iter_mut().find(|(k, j, u, _)| *k == buf && j == i && *u == t) {
            Some((.., vs)) => vs.push(v),
            None => juntas.push((buf, i.clone(), t, vec![v])),
        }
    }
    if juntas.is_empty() {
        return false;
    }

    let (desde, hasta) = (c.arg(desde), c.arg(hasta));
    let mut ok = boolc(true);
    let (mut de, mut raices): (Vec<Arg>, Vec<(usize, Arg, u32)>) = (vec![], vec![]);
    juntas.retain(|(buf, i, ..)| {
        let i = d.con(c, i, &desde);
        // Dos que van a la par con un desfase que no es múltiplo de cuatro no pueden estar bien a la vez: vale la primera.
        let (raiz, k) = sin_cte(&c.o, &i);
        if raices.iter().any(|(b, r, j)| b == buf && *r == raiz && k.wrapping_sub(*j) % 4 != 0) {
            return false;
        }
        raices.push((*buf, raiz, k));
        let sobra = c.o.y(&i, &u32c(3));
        let bien = c.o.cmp(Op::Eq, &sobra, &u32c(0));
        ok = c.o.y(&ok, &bien);
        de.push(c.o.dos(Op::Shr, &i, &u32c(2)));
        true
    });
    let o = &mut c.o;
    let da = o.cmp(Op::Lt, &desde, &hasta);
    ok = o.y(&ok, &da);
    let largo = o.dos(Op::Resta, &hasta, &desde);
    let cuatros = o.dos(Op::Shr, &largo, &u32c(2));
    let cuatros = o.elige(&ok, &cuatros, &u32c(0));

    let j = o.valor(U32);
    o.abre();
    let base = o.dos(Op::Shl, &Arg::V(j), &u32c(2));
    let base = o.dos(Op::Suma, &desde, &base);
    let mut leidas = vec![];
    for ((buf, _, t, _), de) in juntas.iter().zip(&de) {
        let i = c.o.dos(Op::Suma, de, &Arg::V(j));
        let vs = [(); 4].map(|()| c.o.valor(t.clone()));
        c.o.pon(Inst::LeeCuatro { vs, buf: *buf, i });
        leidas.push(vs);
    }
    // Lo que guarda cada variable, que solo se escribe al final.
    let mut ahora: Vec<(V, Arg, bool)> = vec![];
    for k in 0..4 {
        let x = c.o.dos(Op::Suma, &base, &u32c(k as u32));
        c.mapa.insert(*i, x);
        for ((.., vs), leidas) in juntas.iter().zip(&leidas) {
            c.mapa.extend(vs.iter().map(|v| (*v, Arg::V(leidas[k]))));
        }
        for x in cuerpo {
            match x {
                Inst::Lee { v, .. } | Inst::LeePalabra { v, .. } if juntas.iter().any(|(.., vs)| vs.contains(v)) => {}
                Inst::LeeVar { v, de } => {
                    let x = match ahora.iter().find(|a| a.0 == *de) {
                        Some(a) => a.1.clone(),
                        None => {
                            let x = c.o.lee_var(c.var(*de));
                            ahora.push((*de, x.clone(), false));
                            x
                        }
                    };
                    c.mapa.insert(*v, x);
                }
                Inst::PonVar { v, x } => {
                    let x = c.arg(x);
                    match ahora.iter_mut().find(|a| a.0 == *v) {
                        Some(a) => (a.1, a.2) = (x, true),
                        None => ahora.push((*v, x, true)),
                    }
                }
                x => c.inst(x),
            }
        }
    }
    for (v, x, _) in ahora.iter().filter(|a| a.2) {
        c.o.pon_var(c.var(*v), x);
    }
    let dentro = c.o.cierra();
    c.o.pon(Inst::Para { i: j, desde: u32c(0), hasta: cuatros.clone(), cuerpo: dentro });

    let hechas = c.o.dos(Op::Shl, &cuatros, &u32c(2));
    let desde = c.o.dos(Op::Suma, &desde, &hechas);
    let i = c.define(*i);
    let cuerpo = c.suelto(cuerpo);
    c.o.pon(Inst::Para { i, desde, hasta, cuerpo });
    true
}
