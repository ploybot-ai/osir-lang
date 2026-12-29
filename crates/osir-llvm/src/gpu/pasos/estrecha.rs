//! Las cuentas de 64 bits cuyo resultado cabe en 32 se hacen en 32.
//!
//! Los índices de OSIR son de 64 bits, y donde no los hay cada uno son dos palabras: un producto pide su mitad alta y una división
//! recorre los 64 bits si alguna no es cero. Pero casi todo sale del número de elemento, que es de 32. Aquí se sigue lo más que puede
//! valer cada entero sin signo, y lo que cabe se calcula con la mitad baja. Es el mismo número: no hay nada que comprobar en marcha.
//!
//! De `x / d` se sabe además que `(x / d)·d` no pasa de `x`, y por eso `x - (x / d)·d` tampoco.

use super::*;

/// Lo que se sabe de los valores ya copiados.
#[derive(Default)]
pub(super) struct Topes {
    /// Lo más que vale. Si no está, lo más que cabe en su tipo.
    tope: HashMap<V, u64>,
    /// `v` es `x / d`, o cero: `v·d` no pasa de `x`. Con un divisor fijo y sin ese cero, lo más que puede quedar.
    cociente: HashMap<V, (Arg, Arg, Option<u64>)>,
    /// `v` es `(x / d)·d`: `x`, y lo que queda.
    producto: HashMap<V, (Arg, Option<u64>)>,
}

fn sin_signo(t: &Tipo) -> bool {
    t.es_int() && !t.signo()
}

const CORTO: u64 = u32::MAX as u64;

impl Copia<'_> {
    fn tope(&self, a: &Arg) -> u64 {
        match a {
            Arg::C(k) => k.bits,
            Arg::V(v) => self.topes.tope.get(v).copied().unwrap_or_else(|| mascara(self.o.tipos[*v as usize].bits())),
        }
    }

    fn cabe(&self, a: &Arg) -> bool {
        self.tope(a) <= CORTO
    }

    fn acota(&mut self, a: &Arg, tope: u64) {
        if let Arg::V(v) = a {
            let tope = tope.min(self.tope(a));
            self.topes.tope.insert(*v, tope);
        }
    }

    fn en_32(&mut self, op: Op, a: &[Arg], tope: u64) -> Arg {
        let a: Vec<Arg> = a.iter().map(|a| self.o.conv(a, &U32)).collect();
        let r = self.o.haz(op, &a, &U32);
        self.en_64(&r, tope)
    }

    /// Uno de 32 bits que vale `tope` como mucho, como uno de 64.
    fn en_64(&mut self, r: &Arg, tope: u64) -> Arg {
        self.acota(r, tope);
        self.o.conv(r, &U64)
    }

    /// El divisor, sin el uno que se le pone si es cero: con él a cero, `(x / 1)·0` tampoco pasa de `x`.
    fn sin_uno(&self, d: &Arg) -> Arg {
        let def = |a: &Arg| if let Arg::V(v) = a { self.o.defs.get(v) } else { None };
        match def(d) {
            Some((Op::Elige, m)) if m[1] == cte(&self.o.ty(d), 1) => match def(&m[0]) {
                Some((Op::Eq, z)) if z[0] == m[2] && matches!(&z[1], Arg::C(k) if k.bits == 0) => m[2].clone(),
                _ => d.clone(),
            },
            _ => d.clone(),
        }
    }
}

pub(super) fn estrecha(c: &mut Copia, inst: &Inst) -> bool {
    match inst {
        Inst::Para { i, desde, hasta, cuerpo } if sin_signo(&c.tipos[*i as usize]) => {
            let (desde, hasta) = (c.arg(desde), c.arg(hasta));
            let i = c.define(*i);
            // Dentro del bucle vale menos que el final.
            let tope = c.tope(&hasta).saturating_sub(1);
            c.topes.tope.insert(i, tope);
            let cuerpo = c.suelto(cuerpo);
            c.o.pon(Inst::Para { i, desde, hasta, cuerpo });
            true
        }
        Inst::Haz { v, op, args, estricta: false } if sin_signo(&c.tipos[*v as usize]) => {
            let t = c.tipos[*v as usize].clone();
            let a: Vec<Arg> = args.iter().map(|a| c.arg(a)).collect();
            let r = cuenta_justa(c, *op, &a, &t);
            c.mapa.insert(*v, r);
            true
        }
        // Lo que cabe no desborda.
        Inst::Haz { v, op: op @ (Op::DesbordaSuma | Op::DesbordaMul), args, .. } if sin_signo(&c.era(&args[0])) => {
            let (x, y) = (c.arg(&args[0]), c.arg(&args[1]));
            let (tx, ty) = (c.tope(&x), c.tope(&y));
            let r = if *op == Op::DesbordaSuma { tx.checked_add(ty) } else { tx.checked_mul(ty) };
            let justa = r.is_some_and(|r| r <= mascara(c.era(&args[0]).bits()));
            if justa {
                c.mapa.insert(*v, boolc(false));
            }
            justa
        }
        _ => false,
    }
}

/// La cuenta, en 32 bits si es de 64 y cabe, y lo que se sabe de ella.
fn cuenta_justa(c: &mut Copia, op: Op, a: &[Arg], t: &Tipo) -> Arg {
    let todo = mascara(t.bits());
    let dos = |k: &Arg| if let Arg::C(k) = k { (k.bits < 64).then(|| 1u64 << k.bits) } else { None };
    // `x >> k` y `x << k` son una división y un producto.
    let (como, por) = match (op, a.get(1)) {
        (Op::Shr, Some(k)) if let Some(k) = dos(k) => (Op::Div, Some(cte(t, k.into()))),
        (Op::Shl, Some(k)) if let Some(k) = dos(k) => (Op::Mul, Some(cte(t, k.into()))),
        (_, k) => (op, k.cloned()),
    };
    let x = c.tope(&a[usize::from(op == Op::Elige)]);
    let y = if a.len() > 1 { c.tope(&a[a.len() - 1]) } else { 0 };
    let k = por.as_ref().map_or(0, |k| c.tope(k));
    let de = |c: &Copia, a: &Arg| if let Arg::V(v) = a { c.topes.cociente.get(v).cloned() } else { None };
    let (mut cociente, mut producto) = (None, None);
    let suyo = |r: Option<u64>| r.filter(|r| *r <= todo).unwrap_or(todo);
    let tope = match como {
        Op::Conv if sin_signo(&c.o.ty(&a[0])) => x.min(todo),
        Op::Suma => suyo(x.checked_add(y)),
        Op::Mul => {
            // `(x / d)·d`, en cualquier orden.
            let k = por.clone().expect("dos factores");
            producto = [(&a[0], &k), (&k, &a[0])].into_iter().find_map(|(q, d)| de(c, q).filter(|(_, m, _)| m == d).map(|(x, _, r)| (x, r)));
            producto.as_ref().map_or(todo, |(x, _)| c.tope(x)).min(suyo(x.checked_mul(c.tope(&k))))
        }
        Op::Resta => match &a[1] {
            Arg::V(p) => c.topes.producto.get(p).filter(|(de, _)| *de == a[0]).map_or(todo, |(_, queda)| queda.map_or(x, |q| x.min(q))),
            Arg::C(_) => todo,
        },
        Op::Div => {
            let d = por.clone().expect("un divisor");
            let fijo = if let Arg::C(d) = &d { Some(d.bits).filter(|d| *d > 0) } else { None };
            cociente = Some((a[0].clone(), c.sin_uno(&d), fijo.map(|d| d - 1)));
            x / fijo.unwrap_or(1)
        }
        Op::Resto => x.min(k.saturating_sub(1)),
        Op::Shr => x,
        Op::Min | Op::Y => x.min(y),
        Op::Max => x.max(y),
        Op::O | Op::Xor => mascara(64 - x.max(y).leading_zeros()),
        Op::Elige => {
            // Con un cero en la otra rama sigue siendo un cociente.
            let nada = |a: &Arg| matches!(a, Arg::C(k) if k.bits == 0);
            cociente = if nada(&a[1]) { de(c, &a[2]) } else if nada(&a[2]) { de(c, &a[1]) } else { None }.map(|(x, d, _)| (x, d, None));
            x.max(y)
        }
        Op::Unos | Op::CerosAltos | Op::CerosBajos => 64,
        _ => todo,
    };

    let ancha = t.bits() == 64 && tope <= CORTO;
    let entran = |c: &Copia, a: &[Arg]| a.iter().all(|a| c.cabe(a));
    let r = match op {
        // La mitad baja del resultado sale de las mitades bajas.
        Op::Suma | Op::Resta | Op::Mul | Op::Y | Op::O | Op::Xor if ancha => c.en_32(op, a, tope),
        Op::Shl if ancha && dos(&a[1]).is_some_and(|k| k <= CORTO) => c.en_32(op, a, tope),
        Op::Shr if ancha && c.cabe(&a[0]) && dos(&a[1]).is_some_and(|k| k <= CORTO) => c.en_32(op, a, tope),
        Op::Min | Op::Max if ancha && entran(c, a) => c.en_32(op, a, tope),
        Op::Elige if ancha => {
            let (x, y) = (c.o.conv(&a[1], &U32), c.o.conv(&a[2], &U32));
            let r = c.o.elige(&a[0], &x, &y);
            c.en_64(&r, tope)
        }
        Op::Div | Op::Resto if t.bits() == 64 && entran(c, a) => c.en_32(op, a, tope),
        // Un divisor que no cabe es mayor que `x`.
        Op::Div | Op::Resto if t.bits() == 64 && c.cabe(&a[0]) => {
            let o = &mut c.o;
            let alta = o.dos(Op::Shr, &a[1], &u32c(32));
            let grande = o.cmp(Op::Ne, &alta, &u64c(0));
            let (x, d) = (o.conv(&a[0], &U32), o.conv(&a[1], &U32));
            let d = o.elige(&grande, &u32c(1), &d);
            let r = o.dos(op, &x, &d);
            let r = o.elige(&grande, &if op == Op::Div { u32c(0) } else { x }, &r);
            c.en_64(&r, tope)
        }
        _ => c.o.haz(op, a, t),
    };
    if let Arg::V(v) = r {
        c.acota(&r, tope);
        if let Some(q) = cociente {
            c.topes.cociente.insert(v, q);
        }
        if let Some(p) = producto {
            c.topes.producto.insert(v, p);
        }
    }
    r
}
