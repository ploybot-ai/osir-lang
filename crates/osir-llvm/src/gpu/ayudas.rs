//! Las cuentas largas que no tiene la GPU, como funciones: se escriben una vez aquí, con las operaciones del [`super::nucleo`], y
//! valen para cualquier dialecto. Cada una sale en el fichero solo si algún kernel la llama.

use super::ficha::Ficha;
use super::nucleo::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Ayuda {
    /// La mitad alta del producto de dos `u32`, sin enteros de 64 bits.
    MulAlta,
    /// Cociente y resto de dos `u64` partidos, sin signo.
    DivPar,
    RestoPar,
    /// `u64` partido a `f32`, al más cercano.
    ParAReal,
    /// `f32` sin decimales y en rango a `u64` partido.
    RealAPar,
    /// ¿Se sale el producto de dos enteros de 64 bits?
    DesbordaMul { signo: bool },
    /// El resto exacto de dos reales de 32 o 64 bits.
    Fmod(u32),
    /// La división y la raíz de `f32` bien redondeadas, con unas de la GPU que solo se acercan.
    Divide,
    /// Uno entre otro.
    Inverso,
    /// Lo que dan esas dos por el camino corto, y si vale. Quien hace varias divisiones deja el largo para una sola vez.
    DivideCorta,
    DivideVale,
    InversoCorto,
    InversoVale,
    /// La misma división, para cuando a esas dos no les vale lo que da la GPU.
    DivideDespacio,
    Raiz,
}

pub(crate) struct Funcion {
    pub ayuda: Ayuda,
    pub nombre: String,
    pub params: Vec<V>,
    pub vuelve: Tipo,
    pub tipos: Vec<Tipo>,
    pub cuerpo: Vec<Inst>,
    pub resultado: Arg,
}

impl Ayuda {
    pub(crate) fn nombre(self) -> String {
        match self {
            Ayuda::MulAlta => "osir_mul_alta".into(),
            Ayuda::DivPar => "osir_u64_div".into(),
            Ayuda::RestoPar => "osir_u64_rem".into(),
            Ayuda::ParAReal => "osir_u64_to_f32".into(),
            Ayuda::RealAPar => "osir_f32_to_u64".into(),
            Ayuda::DesbordaMul { signo } => format!("osir_{}64_mul_ovf", if signo { "i" } else { "u" }),
            Ayuda::Fmod(n) => format!("osir_frem_f{n}"),
            Ayuda::Divide => "osir_div_f32".into(),
            Ayuda::Inverso => "osir_inv_f32".into(),
            Ayuda::DivideCorta => "osir_div_corta_f32".into(),
            Ayuda::DivideVale => "osir_div_vale_f32".into(),
            Ayuda::InversoCorto => "osir_inv_corto_f32".into(),
            Ayuda::InversoVale => "osir_inv_vale_f32".into(),
            Ayuda::DivideDespacio => "osir_div_despacio_f32".into(),
            Ayuda::Raiz => "osir_sqrt_f32".into(),
        }
    }

    /// ¿Tiene otra versión, más corta, para cuando la `fma` de la GPU redondea una sola vez?
    pub(crate) fn con_fma(self) -> bool {
        matches!(self, Ayuda::Divide | Ayuda::Inverso | Ayuda::DivideCorta | Ayuda::DivideVale | Ayuda::InversoCorto | Ayuda::InversoVale)
    }

    /// ¿Necesita en WGSL el cero que el navegador no puede ver? Lo piden las cuentas protegidas y las de unos y ceros altos.
    pub(crate) fn pide_cero(self) -> bool {
        self.con_fma() || matches!(self, Ayuda::ParAReal | Ayuda::Fmod(_))
    }

    /// La función, con sus cuentas ya en lo que sabe hacer `f`. Con `fma`, la versión de [`Ayuda::con_fma`].
    pub(crate) fn funcion(self, f: &'static Ficha, fma: bool) -> Funcion {
        let mut o = Obra::nueva(vec![]);
        let pares = f.pares();
        let u64t = if pares { Tipo::Par } else { U64 };
        let (tys, vuelve) = match self {
            Ayuda::MulAlta => (vec![U32, U32], U32),
            Ayuda::DivPar | Ayuda::RestoPar => (vec![Tipo::Par, Tipo::Par], Tipo::Par),
            Ayuda::ParAReal => (vec![Tipo::Par], F32),
            Ayuda::RealAPar => (vec![F32], Tipo::Par),
            Ayuda::DesbordaMul { .. } => (vec![u64t.clone(), u64t], Tipo::Bool),
            Ayuda::Fmod(n) => (vec![Tipo::Real(n), Tipo::Real(n)], Tipo::Real(n)),
            Ayuda::Divide | Ayuda::DivideCorta | Ayuda::DivideDespacio => (vec![F32, F32], F32),
            Ayuda::Inverso | Ayuda::InversoCorto | Ayuda::Raiz => (vec![F32], F32),
            Ayuda::DivideVale => (vec![F32, F32], Tipo::Bool),
            Ayuda::InversoVale => (vec![F32], Tipo::Bool),
        };
        let params: Vec<V> = tys.into_iter().map(|t| o.valor(t)).collect();
        let a: Vec<Arg> = params.iter().map(|v| Arg::V(*v)).collect();
        let r = match self {
            Ayuda::MulAlta => mul_alta(&mut o, &a[0], &a[1]),
            Ayuda::DivPar => div_par(&mut o, &a[0], &a[1]).0,
            Ayuda::RestoPar => div_par(&mut o, &a[0], &a[1]).1,
            Ayuda::ParAReal => par_a_real(&mut o, &a[0]),
            Ayuda::RealAPar => real_a_par(&mut o, &a[0]),
            Ayuda::DesbordaMul { signo } => desborda_mul(&mut o, &a[0], &a[1], signo),
            Ayuda::Fmod(n) => fmod(&mut o, &a[0], &a[1], n),
            Ayuda::Divide | Ayuda::DivideCorta | Ayuda::DivideVale | Ayuda::Inverso | Ayuda::InversoCorto | Ayuda::InversoVale => {
                let (corta, vale) = match (a.as_slice(), fma) {
                    ([a, b], false) => divide(&mut o, a, b),
                    ([a, b], true) => divide_con_fma(&mut o, a, b),
                    (_, false) => inverso(&mut o, &a[0]),
                    (_, true) => inverso_con_fma(&mut o, &a[0]),
                };
                match self {
                    Ayuda::DivideCorta | Ayuda::InversoCorto => corta,
                    Ayuda::DivideVale | Ayuda::InversoVale => vale,
                    _ => o.si(&vale, &F32, |_| corta, |o| despacio(o, &a)),
                }
            }
            Ayuda::DivideDespacio => divide_despacio(&mut o, &a[0], &a[1]),
            Ayuda::Raiz => raiz(&mut o, &a[0]),
        };
        let (tipos, cuerpo) = o.acaba();
        let (tipos, cuerpo, resultado) = super::pasos::legaliza_funcion(f, &params, tipos, cuerpo, r);
        Funcion { ayuda: self, nombre: self.nombre(), params, vuelve, tipos, cuerpo, resultado }
    }
}

/// Lo mismo que [`Ayuda::Divide`], o que [`Ayuda::Inverso`] si solo hay un operando, por el camino que vale siempre.
pub(crate) fn despacio(o: &mut Obra, a: &[Arg]) -> Arg {
    let (de, entre) = if let [a, b] = a { (a.clone(), b.clone()) } else { (f32c(1.0), a[0].clone()) };
    o.haz(Op::Llama(Ayuda::DivideDespacio), &[de, entre], &F32)
}

/// La mitad baja de un entero de 64 bits, partido o no, la alta, y al revés.
fn baja(o: &mut Obra, x: &Arg) -> Arg {
    if o.ty(x) == Tipo::Par { o.haz(Op::Baja, std::slice::from_ref(x), &U32) } else { o.conv(x, &U32) }
}
fn alta(o: &mut Obra, x: &Arg) -> Arg {
    if o.ty(x) == Tipo::Par {
        return o.haz(Op::Alta, std::slice::from_ref(x), &U32);
    }
    let h = o.haz(Op::Shr, &[x.clone(), u32c(32)], &U64);
    o.conv(&h, &U32)
}
fn une(o: &mut Obra, lo: &Arg, hi: &Arg) -> Arg {
    o.haz(Op::Une, &[lo.clone(), hi.clone()], &Tipo::Par)
}
fn sh(o: &mut Obra, op: Op, x: &Arg, k: u32) -> Arg {
    o.dos(op, x, &u32c(k))
}

fn mul_alta(o: &mut Obra, a: &Arg, b: &Arg) -> Arg {
    let m = u32c(0xffff);
    let (a0, a1, b0, b1) = (o.y(a, &m), sh(o, Op::Shr, a, 16), o.y(b, &m), sh(o, Op::Shr, b, 16));
    let (p0, p1, p2, p3) = (o.dos(Op::Mul, &a0, &b0), o.dos(Op::Mul, &a0, &b1), o.dos(Op::Mul, &a1, &b0), o.dos(Op::Mul, &a1, &b1));
    let (h0, l1, l2) = (sh(o, Op::Shr, &p0, 16), o.y(&p1, &m), o.y(&p2, &m));
    let s = o.dos(Op::Suma, &h0, &l1);
    let medio = o.dos(Op::Suma, &s, &l2);
    let mut r = p3;
    for x in [&p1, &p2, &medio] {
        let h = sh(o, Op::Shr, x, 16);
        r = o.dos(Op::Suma, &r, &h);
    }
    r
}

/// Si las dos caben en 32 bits, la división de la GPU; si no, bit a bit.
fn div_par(o: &mut Obra, a: &Arg, b: &Arg) -> (Arg, Arg) {
    let (al, ah, bl, bh) = (baja(o, a), alta(o, a), baja(o, b), alta(o, b));
    let (q, r) = (o.var(&cero(&Tipo::Par)), o.var(&cero(&Tipo::Par)));
    let hs = o.o(&ah, &bh);
    let corto = o.cmp(Op::Eq, &hs, &u32c(0));
    o.abre();
    // Quien llama ya ha quitado el cero, pero el compilador de la GPU no lo sabe.
    let z = o.cmp(Op::Eq, &bl, &u32c(0));
    let d = o.elige(&z, &u32c(1), &bl);
    let (x, y) = (o.dos(Op::Div, &al, &d), o.dos(Op::Resto, &al, &d));
    let (x, y) = (une(o, &x, &u32c(0)), une(o, &y, &u32c(0)));
    o.pon_var(q, &x);
    o.pon_var(r, &y);
    let si = o.cierra();
    o.abre();
    let vars: Vec<V> = (0..4).map(|_| o.var(&u32c(0))).collect();
    o.para(&u32c(0), &u32c(64), |o, i| {
        let n = o.dos(Op::Resta, &u32c(63), i);
        let k = o.y(&n, &u32c(31));
        let es_alto = o.cmp(Op::Ge, &n, &u32c(32));
        let mitad = o.elige(&es_alto, &ah, &al);
        let m = o.dos(Op::Shr, &mitad, &k);
        let bit = o.y(&m, &u32c(1));
        let (rl, rh) = (o.lee_var(vars[2]), o.lee_var(vars[3]));
        let (rl2, sale) = (sh(o, Op::Shl, &rl, 1), sh(o, Op::Shr, &rl, 31));
        let rl = o.o(&rl2, &bit);
        let rh2 = sh(o, Op::Shl, &rh, 1);
        let rh = o.o(&rh2, &sale);
        // ¿resto >= divisor?
        let (mayor, igual, bajo) = (o.cmp(Op::Gt, &rh, &bh), o.cmp(Op::Eq, &rh, &bh), o.cmp(Op::Ge, &rl, &bl));
        let empata = o.y(&igual, &bajo);
        let cabe = o.o(&mayor, &empata);
        let llevo = o.cmp(Op::Lt, &rl, &bl);
        let llevo = o.elige(&llevo, &u32c(1), &u32c(0));
        let sl = o.dos(Op::Resta, &rl, &bl);
        let sh1 = o.dos(Op::Resta, &rh, &bh);
        let sh2 = o.dos(Op::Resta, &sh1, &llevo);
        let (nl, nh) = (o.elige(&cabe, &sl, &rl), o.elige(&cabe, &sh2, &rh));
        o.pon_var(vars[2], &nl);
        o.pon_var(vars[3], &nh);
        let uno = o.elige(&cabe, &u32c(1), &u32c(0));
        let uno = o.dos(Op::Shl, &uno, &k);
        for (v, alto) in [(vars[0], false), (vars[1], true)] {
            let x = o.lee_var(v);
            let y = o.o(&x, &uno);
            let z = if alto { o.elige(&es_alto, &y, &x) } else { o.elige(&es_alto, &x, &y) };
            o.pon_var(v, &z);
        }
    });
    let v: Vec<Arg> = vars.iter().map(|v| o.lee_var(*v)).collect();
    let (x, y) = (une(o, &v[0], &v[1]), une(o, &v[2], &v[3]));
    o.pon_var(q, &x);
    o.pon_var(r, &y);
    let no = o.cierra();
    o.pon(Inst::Si { c: corto, si, no });
    (o.lee_var(q), o.lee_var(r))
}

/// Los 24 bits de arriba, y el redondeo con el que sigue y si queda algo detrás.
fn par_a_real(o: &mut Obra, a: &Arg) -> Arg {
    let (l, h) = (baja(o, a), alta(o, a));
    let corto = o.cmp(Op::Eq, &h, &u32c(0));
    o.si(&corto, &F32, |o| o.conv(&l, &F32), |o| {
        // Todo a la izquierda: el uno más alto queda en el bit 63.
        let lz = o.uno(Op::CerosAltos, &h);
        let resto = o.dos(Op::Resta, &u32c(31), &lz);
        let sube = { let m = sh(o, Op::Shr, &l, 1); o.dos(Op::Shr, &m, &resto) };
        let alto = o.dos(Op::Shl, &h, &lz);
        let alto = o.o(&alto, &sube);
        let bajo = o.dos(Op::Shl, &l, &lz);
        // De los 32 de arriba valen 24; los otros 8 y los de abajo solo cuentan para redondear.
        let mant = sh(o, Op::Shr, &alto, 8);
        let resto = o.y(&alto, &u32c(0xff));
        let (mitad, pasa) = (o.cmp(Op::Eq, &resto, &u32c(0x80)), o.cmp(Op::Gt, &resto, &u32c(0x80)));
        let detras = o.cmp(Op::Ne, &bajo, &u32c(0));
        let impar = { let b = o.y(&mant, &u32c(1)); o.cmp(Op::Ne, &b, &u32c(0)) };
        let empata = { let q = o.o(&detras, &impar); o.y(&mitad, &q) };
        let arriba = o.o(&pasa, &empata);
        let uno = o.elige(&arriba, &u32c(1), &u32c(0));
        // El exponente, menos el uno implícito que trae `mant`; si al sumar se pasa de 24 bits, sube solo.
        let e = { let m = o.dos(Op::Resta, &u32c(63 + 126), &lz); sh(o, Op::Shl, &m, 23) };
        let x = o.dos(Op::Suma, &e, &mant);
        let x = o.dos(Op::Suma, &x, &uno);
        o.bits(&x, &F32)
    })
}

/// Por los bits: `mant · 2^(e - 150)`, que ya es un entero.
fn real_a_par(o: &mut Obra, x: &Arg) -> Arg {
    let b = o.bits(x, &U32);
    let e = { let m = sh(o, Op::Shr, &b, 23); o.y(&m, &u32c(0xff)) };
    let mant = { let m = o.y(&b, &u32c(0x7f_ffff)); o.o(&m, &u32c(0x80_0000)) };
    let menor = o.cmp(Op::Lt, &e, &u32c(127));
    let pequeno = o.cmp(Op::Lt, &e, &u32c(150));
    // Hacia abajo, menos de 24 sitios; hacia arriba, menos de 41.
    let k = { let m = o.dos(Op::Resta, &u32c(150), &e); o.y(&m, &u32c(31)) };
    let corto = o.dos(Op::Shr, &mant, &k);
    let n = { let m = o.dos(Op::Resta, &e, &u32c(150)); o.y(&m, &u32c(63)) };
    let s = o.y(&n, &u32c(31));
    let pasa = o.cmp(Op::Ge, &n, &u32c(32));
    let l = o.dos(Op::Shl, &mant, &s);
    let h = { let m = sh(o, Op::Shr, &mant, 1); let q = o.dos(Op::Xor, &s, &u32c(31)); o.dos(Op::Shr, &m, &q) };
    let (gl, gh) = (o.elige(&pasa, &u32c(0), &l), o.elige(&pasa, &l, &h));
    let (lo, hi) = (o.elige(&pequeno, &corto, &gl), o.elige(&pequeno, &u32c(0), &gh));
    let (lo, hi) = (o.elige(&menor, &u32c(0), &lo), o.elige(&menor, &u32c(0), &hi));
    une(o, &lo, &hi)
}

fn desborda_mul(o: &mut Obra, a: &Arg, b: &Arg, signo: bool) -> Arg {
    let (mut al, mut ah, mut bl, mut bh) = (baja(o, a), alta(o, a), baja(o, b), alta(o, b));
    let mut negativo = boolc(false);
    if signo {
        // Con los valores absolutos: el resultado no puede pasar de 2^63, ni llegar si es positivo.
        let (na, nb) = (sh(o, Op::Shr, &ah, 31), sh(o, Op::Shr, &bh, 31));
        (al, ah) = absoluto(o, &al, &ah, &na);
        (bl, bh) = absoluto(o, &bl, &bh, &nb);
        negativo = o.cmp(Op::Ne, &na, &nb);
    }
    let dos_altas = { let (x, y) = (o.cmp(Op::Ne, &ah, &u32c(0)), o.cmp(Op::Ne, &bh, &u32c(0))); o.y(&x, &y) };
    let alto = |o: &mut Obra, x: &Arg, y: &Arg| o.haz(Op::MulAlta, &[x.clone(), y.clone()], &U32);
    let (c1, c2) = (alto(o, &al, &bh), alto(o, &ah, &bl));
    let cruces = { let m = o.o(&c1, &c2); o.cmp(Op::Ne, &m, &u32c(0)) };
    let h = alto(o, &al, &bl);
    let (p1, p2) = (o.dos(Op::Mul, &al, &bh), o.dos(Op::Mul, &ah, &bl));
    let s1 = o.dos(Op::Suma, &h, &p1);
    let l1 = o.cmp(Op::Lt, &s1, &h);
    let s2 = o.dos(Op::Suma, &s1, &p2);
    let l2 = o.cmp(Op::Lt, &s2, &s1);
    let mut r = o.o(&dos_altas, &cruces);
    for x in [&l1, &l2] {
        r = o.o(&r, x);
    }
    if signo {
        let lo = o.dos(Op::Mul, &al, &bl);
        let pasa = o.cmp(Op::Gt, &s2, &u32c(0x8000_0000));
        let justo = o.cmp(Op::Eq, &s2, &u32c(0x8000_0000));
        // 2^63 justo solo cabe si es negativo.
        let mas = { let x = o.cmp(Op::Ne, &lo, &u32c(0)); let y = o.no(&negativo); o.o(&x, &y) };
        let mas = o.y(&justo, &mas);
        r = o.o(&r, &pasa);
        r = o.o(&r, &mas);
    }
    r
}

/// Las mitades del valor absoluto; `n` es 1 si es negativo.
fn absoluto(o: &mut Obra, l: &Arg, h: &Arg, n: &Arg) -> (Arg, Arg) {
    let m = o.dos(Op::Resta, &u32c(0), n);
    let (l, h) = (o.dos(Op::Xor, l, &m), o.dos(Op::Xor, h, &m));
    let r = o.dos(Op::Suma, &l, n);
    let c = o.cmp(Op::Lt, &r, &l);
    let c = o.elige(&c, &u32c(1), &u32c(0));
    let h = o.dos(Op::Suma, &h, &c);
    (r, h)
}

/// `x - trunc(x/y)·y` sin redondear: el resto de las mantisas, con los exponentes de por medio de 8 en 8 bits (de 11 en 11 en
/// `f64`), que es lo que sobra en el entero. Sale con el signo de `x`, también el cero.
fn fmod(o: &mut Obra, x: &Arg, y: &Arg, n: u32) -> Arg {
    let t = Tipo::Real(n);
    let u = t_entero(n);
    let (m, paso) = if n == 32 { (23u32, 8u32) } else { (52, 11) };
    let k = |v: u64| cte(&u, v as i128);
    let implicito = 1u64 << m;
    let inf = mascara(n - 1) & !(implicito - 1);
    let (bx, by) = (o.bits(x, &u), o.bits(y, &u));
    let (ax, ay) = (o.y(&bx, &k(mascara(n - 1))), o.y(&by, &k(mascara(n - 1))));
    let signo = o.y(&bx, &k(1 << (n - 1)));
    // NaN si `x` no es finito, `y` es cero o algo es NaN.
    let malo = {
        let (p, q, r) = (o.cmp(Op::Ge, &ax, &k(inf)), o.cmp(Op::Gt, &ay, &k(inf)), o.cmp(Op::Eq, &ay, &k(0)));
        let p = o.o(&p, &q);
        o.o(&p, &r)
    };
    let nan = Arg::C(Cte { ty: t.clone(), bits: inf | implicito >> 1 });
    o.si(&malo, &t, |_| nan, |o| {
        let menor = o.cmp(Op::Lt, &ax, &ay);
        o.si(&menor, &t, |_| x.clone(), |o| {
            // Mantisa y exponente; un subnormal no lleva el uno implícito y su exponente es el 1.
            let parte = |o: &mut Obra, a: &Arg| {
                let e = sh(o, Op::Shr, a, m);
                let sub = o.cmp(Op::Eq, &e, &k(0));
                let f = o.y(a, &k(implicito - 1));
                let g = o.o(&f, &k(implicito));
                (o.elige(&sub, &f, &g), o.elige(&sub, &k(1), &e))
            };
            let ((mx, ex), (my, ey)) = (parte(o, &ax), parte(o, &ay));
            let r = o.dos(Op::Resto, &mx, &my);
            let r = o.var(&r);
            let d = o.dos(Op::Resta, &ex, &ey);
            let d = o.conv(&d, &U32);
            let (vueltas, sobra) = (o.dos(Op::Div, &d, &u32c(paso)), o.dos(Op::Resto, &d, &u32c(paso)));
            let gira = |o: &mut Obra, por: &Arg| {
                let v = o.lee_var(r);
                let v = o.dos(Op::Shl, &v, por);
                let v = o.dos(Op::Resto, &v, &my);
                o.pon_var(r, &v);
            };
            o.para(&u32c(0), &vueltas, |o, _| gira(o, &u32c(paso)));
            gira(o, &sobra);
            let r = o.lee_var(r);
            // `r · 2^ey`: se sube hasta el uno implícito mientras el exponente dé.
            let lz = { let c = o.uno(Op::CerosAltos, &r); o.dos(Op::Resta, &c, &k(u64::from(n - 1 - m))) };
            let tope = o.dos(Op::Resta, &ey, &k(1));
            let sube = o.dos(Op::Min, &lz, &tope);
            let kk = o.conv(&sube, &U32);
            let mant = o.dos(Op::Shl, &r, &kk);
            let e = o.dos(Op::Resta, &ey, &sube);
            let sub = o.cmp(Op::Lt, &mant, &k(implicito));
            let normal = { let f = o.y(&mant, &k(implicito - 1)); let e = sh(o, Op::Shl, &e, m); o.o(&f, &e) };
            let b = o.elige(&sub, &mant, &normal);
            let b = o.o(&b, &signo);
            o.bits(&b, &t)
        })
    })
}

const IMPLICITO: u32 = 1 << 23;
/// Los bits de 1.0.
const UNO: u32 = 0x3f80_0000;
const INFINITO: u32 = 0x7f80_0000;
const NAN: u32 = 0x7fc0_0000;

/// ¿Es un `f32` normal? `b` son sus bits, sin el signo.
fn normal(o: &mut Obra, b: &Arg) -> Arg {
    let d = o.dos(Op::Resta, b, &u32c(IMPLICITO));
    o.cmp(Op::Lt, &d, &u32c(0x7f00_0000))
}
fn mantisa(o: &mut Obra, b: &Arg) -> Arg {
    let f = o.y(b, &u32c(IMPLICITO - 1));
    o.o(&f, &u32c(IMPLICITO))
}
fn f32c(x: f32) -> Arg {
    Arg::C(Cte { ty: F32, bits: x.to_bits().into() })
}

/// `q` son los bits de un cociente que se acerca y `resto` el doble de lo que sobra, módulo 2^32, con `m` la mantisa del divisor. Da si
/// `q` está a menos de una unidad y media del bueno y, entonces, lo que hay que sumarle.
fn una_unidad(o: &mut Obra, resto: &Arg, m: &Arg, m2: &Arg) -> (Arg, Arg) {
    let r = o.bits(resto, &I32);
    let lejos = { let a = o.uno(Op::Abs, &r); o.bits(&a, &U32) };
    let vale = { let m3 = o.dos(Op::Suma, m, m2); o.cmp(Op::Lt, &lejos, &m3) };
    let uno = { let s = o.dos(Op::Shr, &r, &u32c(31)); let s = o.bits(&s, &U32); o.o(&s, &u32c(1)) };
    let pasa = o.cmp(Op::Gt, &lejos, m);
    (vale, o.elige(&pasa, &uno, &u32c(0)))
}

/// La división bien redondeada de todos los días: con los exponentes lejos de los extremos y un `1 / b` de la GPU que acierte la última
/// unidad, que es lo normal. Entonces el cociente está a menos de una y media, y el resto exacto, en enteros, dice hacia dónde. El signo y
/// el exponente salen de sumar los bits. Lo demás, que es cuando lo segundo sale falso, va por [`divide_despacio`].
fn divide(o: &mut Obra, a: &Arg, b: &Arg) -> (Arg, Arg) {
    let (ba, bb) = (o.bits(a, &U32), o.bits(b, &U32));
    let (fa, fb) = (o.y(&ba, &u32c(IMPLICITO - 1)), o.y(&bb, &u32c(IMPLICITO - 1)));
    let menor = o.cmp(Op::Lt, &fa, &fb);
    // `x` en [1, 4) e `y` en [1, 2), para que `x / y` quede en [1, 2).
    let x = { let x = o.o(&fa, &u32c(UNO)); let d = o.elige(&menor, &u32c(IMPLICITO), &u32c(0)); o.dos(Op::Suma, &x, &d) };
    let y = o.o(&fb, &u32c(UNO));
    let q = { let (x, y) = (o.bits(&x, &F32), o.bits(&y, &F32)); let i = o.dos(Op::Div, &f32c(1.0), &y); let q = o.dos(Op::Mul, &x, &i); o.bits(&q, &U32) };
    let m = o.o(&fb, &u32c(IMPLICITO));
    let m2 = sh(o, Op::Shl, &m, 1);
    let resto = {
        let k = o.elige(&menor, &u32c(25), &u32c(24));
        let n = o.dos(Op::Shl, &fa, &k);
        let q = o.dos(Op::Resta, &q, &u32c(UNO - IMPLICITO));
        let p = o.dos(Op::Mul, &q, &m2);
        o.dos(Op::Resta, &n, &p)
    };
    let (vale, d) = una_unidad(o, &resto, &m, &m2);
    let cabe = lejos_de_los_extremos(o, &ba, &bb);
    let (ea, eb) = (o.dos(Op::Resta, &ba, &x), o.dos(Op::Resta, &bb, &y));
    let r = o.dos(Op::Suma, &q, &ea);
    let r = o.dos(Op::Resta, &r, &eb);
    let r = o.dos(Op::Suma, &r, &d);
    (o.bits(&r, &F32), o.y(&cabe, &vale))
}

/// Los dos exponentes de una vez: el de `a` entre 2^-63 y 2^65, y el de `b` entre 2^-31 y 2^33.
fn lejos_de_los_extremos(o: &mut Obra, ba: &Arg, bb: &Arg) -> Arg {
    let (x, y) = (sh(o, Op::Shl, ba, 1), sh(o, Op::Shl, bb, 1));
    let x = o.dos(Op::Resta, &x, &u32c(0x4000_0000));
    let x = sh(o, Op::Shr, &x, 1);
    let y = o.dos(Op::Resta, &y, &u32c(0x6000_0000));
    let rango = o.o(&x, &y);
    o.cmp(Op::Lt, &rango, &u32c(0x4000_0000))
}

/// `1 / b` con una `fma` que redondea una sola vez: dos vueltas de Newton dan el redondeado bien aunque la GPU falle ocho unidades, salvo
/// con la mantisa de `b` toda de unos (`benchmarks/gpu-comun/division_fma.c` las prueba todas). Entonces, como con un cero, un infinito, un
/// NaN o un `b` de los extremos, lo que sobra en la última vuelta no es menor que 2^-24.
///
/// El primer cociente va protegido: si se viera de dónde sale, `1 - (1 / b) · b` podría simplificarse a cero. Lo demás son `fma`, que ya no
/// se juntan con nada.
fn inverso_con_fma(o: &mut Obra, b: &Arg) -> (Arg, Arg) {
    let sobra = |o: &mut Obra, q: &Arg| {
        let n = o.uno(Op::Neg, q);
        o.haz(Op::Fma, &[n, b.clone(), f32c(1.0)], &F32)
    };
    let q = o.haz_como(Op::Div, &[f32c(1.0), b.clone()], &F32, true);
    let r = sobra(o, &q);
    let q = o.haz(Op::Fma, &[r, q.clone(), q], &F32);
    let r = sobra(o, &q);
    let y = o.haz(Op::Fma, &[r.clone(), q.clone(), q], &F32);
    let r = o.bits(&r, &U32);
    let r = o.y(&r, &u32c(u32::MAX >> 1));
    (y, o.cmp(Op::Lt, &r, &u32c(0x3380_0000)))
}

/// Con el inverso bien redondeado y el cociente a menos de una unidad y media, una vuelta más da el bueno (Markstein).
fn divide_con_fma(o: &mut Obra, a: &Arg, b: &Arg) -> (Arg, Arg) {
    let (y, vale) = inverso_con_fma(o, b);
    let q = o.haz_como(Op::Mul, &[a.clone(), y.clone()], &F32, true);
    let n = o.uno(Op::Neg, &q);
    let r = o.haz(Op::Fma, &[n, b.clone(), a.clone()], &F32);
    let q = o.haz(Op::Fma, &[r, y, q], &F32);
    let (ba, bb) = (o.bits(a, &U32), o.bits(b, &U32));
    let cabe = lejos_de_los_extremos(o, &ba, &bb);
    (q, o.y(&cabe, &vale))
}

/// Lo mismo con un uno arriba: no hay producto ni mantisas que comparar, y del doble de 2^47 no quedan bits en 32.
fn inverso(o: &mut Obra, b: &Arg) -> (Arg, Arg) {
    let bb = o.bits(b, &U32);
    let fb = o.y(&bb, &u32c(IMPLICITO - 1));
    let y = o.o(&fb, &u32c(UNO));
    let q = { let y = o.bits(&y, &F32); let q = o.dos(Op::Div, &f32c(1.0), &y); o.bits(&q, &U32) };
    let m = o.o(&fb, &u32c(IMPLICITO));
    let m2 = sh(o, Op::Shl, &m, 1);
    // `q` está en (1/2, 1], así que su mantisa tiene un exponente menos.
    let resto = { let q = o.dos(Op::Resta, &u32c(UNO - 2 * IMPLICITO), &q); o.dos(Op::Mul, &q, &m2) };
    let (vale, d) = una_unidad(o, &resto, &m, &m2);
    let cabe = { let x = sh(o, Op::Shl, &bb, 1); let x = o.dos(Op::Resta, &x, &u32c(0x0200_0000)); o.cmp(Op::Lt, &x, &u32c(0xfa00_0000)) };
    let eb = o.dos(Op::Resta, &bb, &y);
    let r = o.dos(Op::Resta, &q, &eb);
    let r = o.dos(Op::Suma, &r, &d);
    (o.bits(&r, &F32), o.y(&cabe, &vale))
}

/// El cociente de las mantisas tiene 24 bits justos. La GPU lo da con un error de pocas unidades, así que lo que sobra cabe en 32 bits
/// aunque el dividendo tenga 48: basta su mitad baja. Con ese resto exacto se corrige y se redondea; un empate no puede darse.
/// Con un subnormal por medio, en un operando o en el resultado, queda lo que dé la GPU, que también los puede tratar como cero.
fn divide_despacio(o: &mut Obra, a: &Arg, b: &Arg) -> Arg {
    let (ba, bb) = (o.bits(a, &U32), o.bits(b, &U32));
    let signo = { let s = o.dos(Op::Xor, &ba, &bb); o.y(&s, &u32c(1 << 31)) };
    let (x, y) = (o.y(&ba, &u32c(u32::MAX >> 1)), o.y(&bb, &u32c(u32::MAX >> 1)));
    let (ma, mb) = (mantisa(o, &x), mantisa(o, &y));
    let menor = o.cmp(Op::Lt, &ma, &mb);
    let uno = o.elige(&menor, &u32c(1), &u32c(0));
    // El exponente del resultado, con 256 de más para que no sea negativo.
    let e = { let (ex, ey) = (sh(o, Op::Shr, &x, 23), sh(o, Op::Shr, &y, 23)); let s = o.dos(Op::Suma, &ex, &u32c(383)); let s = o.dos(Op::Resta, &s, &ey); o.dos(Op::Resta, &s, &uno) };
    let normales = { let (p, q) = (normal(o, &x), normal(o, &y)); o.y(&p, &q) };
    let e1 = o.dos(Op::Resta, &e, &u32c(257));
    let cabe = o.cmp(Op::Lt, &e1, &u32c(254));
    let buena = o.y(&normales, &cabe);
    o.si(&buena, &F32, |o| {
        let (fa, fb) = (o.conv(&ma, &F32), o.conv(&mb, &F32));
        // Un cociente solo, el de uno: es el mismo para todo lo que se divide por `b`. Con él, `q` sale con menos de ocho de error.
        let uno_b = o.dos(Op::Div, &f32c(1.0), &fb);
        let q = { let q = o.dos(Op::Mul, &fa, &uno_b); let k = o.elige(&menor, &f32c(16777216.0), &f32c(8388608.0)); let q = o.dos(Op::Mul, &q, &k); o.conv(&q, &U32) };
        let k = o.dos(Op::Suma, &uno, &u32c(23));
        let n = o.dos(Op::Shl, &ma, &k);
        let resto = { let p = o.dos(Op::Mul, &q, &mb); o.dos(Op::Resta, &n, &p) };
        let d = { let r = o.bits(&resto, &I32); let r = o.conv(&r, &F32); let r = o.dos(Op::Mul, &r, &uno_b); let r = o.conv(&r, &I32); o.bits(&r, &U32) };
        let q = o.dos(Op::Suma, &q, &d);
        let resto = { let p = o.dos(Op::Mul, &d, &mb); let r = o.dos(Op::Resta, &resto, &p); let r = sh(o, Op::Shl, &r, 1); o.bits(&r, &I32) };
        let (hi, lo) = { let m = o.bits(&mb, &I32); let n = o.uno(Op::Neg, &m); (o.cmp(Op::Gt, &resto, &m), o.cmp(Op::Lt, &resto, &n)) };
        let q = ajusta(o, &q, &hi, &lo);
        let r = sh(o, Op::Shl, &e1, 23);
        let r = o.dos(Op::Suma, &r, &q);
        let r = o.o(&r, &signo);
        o.bits(&r, &F32)
    }, |o| {
        // Por los bits, que un navegador puede dar por hecho que no hay infinitos, NaN ni ceros con signo.
        let [za, zb] = [&x, &y].map(|v| o.cmp(Op::Eq, v, &u32c(0)));
        let [ia, ib] = [&x, &y].map(|v| o.cmp(Op::Eq, v, &u32c(INFINITO)));
        let [na, nb] = [&x, &y].map(|v| o.cmp(Op::Gt, v, &u32c(INFINITO)));
        let pasa = { let p = o.cmp(Op::Ge, &e, &u32c(511)); o.y(&normales, &p) };
        let r = { let r = o.dos(Op::Div, a, b); o.bits(&r, &U32) };
        let (cero, inf) = (o.o(&za, &ib), o.o(&zb, &ia));
        let inf = o.o(&inf, &pasa);
        // 0/0 e inf/inf son los únicos que dan cero e infinito a la vez.
        let nan = { let m = o.y(&cero, &inf); let n = o.o(&na, &nb); o.o(&m, &n) };
        let r = o.elige(&cero, &signo, &r);
        let r = { let i = o.o(&signo, &u32c(INFINITO)); o.elige(&inf, &i, &r) };
        let r = o.elige(&nan, &u32c(NAN), &r);
        o.bits(&r, &F32)
    })
}

/// Una unidad arriba o abajo.
fn ajusta(o: &mut Obra, q: &Arg, hi: &Arg, lo: &Arg) -> Arg {
    let (u, d) = (o.elige(hi, &u32c(1), &u32c(0)), o.elige(lo, &u32c(1), &u32c(0)));
    let q = o.dos(Op::Suma, q, &u);
    o.dos(Op::Resta, &q, &d)
}

/// Igual que [`divide_despacio`]: la raíz de la mantisa por 2^23 o 2^24, para que el exponente sea par, tiene 24 bits, y `q` es la buena si lo que
/// sobra está en `(-q, q]`.
fn raiz(o: &mut Obra, x: &Arg) -> Arg {
    let b = o.bits(x, &U32);
    let buena = normal(o, &b);
    o.si(&buena, &F32, |o| {
        let (m, e) = (mantisa(o, &b), sh(o, Op::Shr, &b, 23));
        let impar = { let i = o.dos(Op::Suma, &e, &u32c(1)); o.y(&i, &u32c(1)) };
        let n = { let k = o.dos(Op::Suma, &impar, &u32c(23)); o.dos(Op::Shl, &m, &k) };
        let q = {
            let c = o.cmp(Op::Ne, &impar, &u32c(0));
            let k = o.elige(&c, &f32c(16777216.0), &f32c(8388608.0));
            let f = o.conv(&m, &F32);
            let f = o.dos(Op::Mul, &f, &k);
            let f = o.uno(Op::Raiz, &f);
            o.conv(&f, &U32)
        };
        let resto = |o: &mut Obra, q: &Arg| { let p = o.dos(Op::Mul, q, q); let r = o.dos(Op::Resta, &n, &p); o.bits(&r, &I32) };
        let r = resto(o, &q);
        let d = { let (r, q2) = (o.conv(&r, &F32), sh(o, Op::Shl, &q, 1)); let q2 = o.conv(&q2, &F32); let r = o.dos(Op::Div, &r, &q2); let r = o.conv(&r, &I32); o.bits(&r, &U32) };
        let q = o.dos(Op::Suma, &q, &d);
        let r = resto(o, &q);
        let (hi, lo) = { let m = o.bits(&q, &I32); let n = o.uno(Op::Neg, &m); (o.cmp(Op::Gt, &r, &m), o.cmp(Op::Le, &r, &n)) };
        let q = ajusta(o, &q, &hi, &lo);
        let e = { let s = o.dos(Op::Suma, &e, &u32c(125)); let s = o.dos(Op::Resta, &s, &impar); let s = sh(o, Op::Shr, &s, 1); sh(o, Op::Shl, &s, 23) };
        let r = o.dos(Op::Suma, &e, &q);
        o.bits(&r, &F32)
    }, |o| {
        // Un cero, el infinito y un NaN son su raíz; un negativo no tiene.
        let abs = o.y(&b, &u32c(u32::MAX >> 1));
        let (cero, mayor, negativo) = (o.cmp(Op::Eq, &abs, &u32c(0)), o.cmp(Op::Ge, &abs, &u32c(INFINITO)), o.cmp(Op::Gt, &b, &u32c(1 << 31)));
        let igual = o.o(&cero, &mayor);
        let r = { let r = o.uno(Op::Raiz, x); o.bits(&r, &U32) };
        let r = o.elige(&igual, &b, &r);
        let r = o.elige(&negativo, &u32c(NAN), &r);
        o.bits(&r, &F32)
    })
}

fn t_entero(n: u32) -> Tipo {
    Tipo::Int { signo: false, bits: n }
}
