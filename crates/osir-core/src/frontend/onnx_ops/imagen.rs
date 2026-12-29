//! Cambiar de tamaño, muestrear y recortar imágenes, y quedarse con las mejores cajas.
//!
//! `Resize` se hace eje a eje: qué píxeles pesan en cada uno de salida, y cuánto, se calcula al
//! importar, porque las formas y las escalas ya se saben.
//!
//! Abrir una imagen (`ImageDecoder`) lo hace `lib/imagen`, que se copia entera en el módulo.

use super::emite::{Ix, Tensor, Variable, producto};
use super::expr::{Bin, Ex, Ty, fold, k, ki, lin, u, var};
use super::forma::{clave, corta, expande, ordena_claves, recoge};
use super::guion::{Guion, Mem};
use super::mates as m;
use super::modelo::{Attr, Dt, Nodo};
use super::{Cx, Hace, Op, R, Val, uno};
use std::collections::BTreeMap;

pub fn busca(op: &str) -> Option<Hace> {
    Some(match op {
        "Resize" | "Upsample" => escala,
        "GridSample" => muestrea,
        "AffineGrid" => rejilla,
        "RoiAlign" => alinea,
        "MaxRoiPool" => maximos,
        "NonMaxSuppression" => cajas,
        "ImageDecoder" => abre,
        _ => return None,
    })
}

/// En qué se calcula algo de ese tipo: en `f32`, o en `f64` si no cabe.
fn calculo(dt: Dt) -> Dt {
    if matches!(dt, Dt::F64 | Dt::I32 | Dt::I64 | Dt::U32 | Dt::U64) { Dt::F64 } else { Dt::F32 }
}

fn real(cx: &Cx, t: &Tensor) -> Tensor {
    let dt = calculo(t.dt);
    if t.dt == dt {
        return t.clone();
    }
    let (s, ty) = (t.clone(), super::ty_cuenta_de(dt));
    cx.em.vago(dt, t.forma.to_vec(), move |ix| s.lee(ix).como(ty))
}

fn vuelve(cx: &Cx, t: &Tensor, dt: Dt) -> Tensor {
    if t.dt == dt {
        return t.clone();
    }
    let (s, ty) = (t.clone(), super::ty_cuenta_de(dt));
    let mut r = cx.em.vago(dt, t.forma.to_vec(), move |ix| if ty.flotante() { s.lee(ix).como(ty) } else { s.lee(ix).satura(ty) });
    r.filas = t.filas.clone();
    r
}

// ----- Cambiar de tamaño -------------------------------------------------------------------------

/// Lo que pesa cada píxel de entrada en uno de salida.
type Pesos = Vec<(u64, f64)>;

struct Modo {
    modo: String,
    cerca: String,
    donde: String,
    a: f64,
    sin_fuera: bool,
    suave: bool,
}

impl Modo {
    /// Los píxeles de un eje de `n` que tocan a la posición `x`.
    fn pesos(&self, x: f64, n: u64, esc: f64) -> Pesos {
        let tope = |p: f64| p.clamp(0.0, (n - 1) as f64) as u64;
        if self.modo == "nearest" {
            let p = match self.cerca.as_str() {
                "floor" => x.floor(),
                "ceil" => x.ceil(),
                "simple" => if esc < 1.0 { x.ceil() } else { x.floor() },
                "round_prefer_ceil" => (x + 0.5).floor(),
                _ => (x - 0.5).ceil(),
            };
            return vec![(tope(p), 1.0)];
        }
        let s = if self.suave { esc.min(1.0) } else { 1.0 };
        let radio = if self.modo == "linear" { 1.0 } else { 2.0 };
        let (lo, hi) = ((x - radio / s).floor() as i64 + 1, (x + radio / s).ceil() as i64 - 1);
        let a = self.a;
        let nucleo = |d: f64| {
            let d = d.abs();
            match (radio == 1.0, d) {
                (true, _) => (1.0 - d).max(0.0),
                (_, d) if d <= 1.0 => ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0,
                (_, d) if d < 2.0 => ((a * d - 5.0 * a) * d + 8.0 * a) * d - 4.0 * a,
                _ => 0.0,
            }
        };
        let mut v: Vec<(i64, f64)> = (lo..=hi).map(|p| (p, nucleo((p as f64 - x) * s))).collect();
        if self.sin_fuera {
            v.retain(|p| (0..n as i64).contains(&p.0));
        }
        if self.sin_fuera || self.suave {
            let t: f64 = v.iter().map(|p| p.1).sum();
            v.iter_mut().for_each(|p| p.1 /= t);
        }
        // Lo que cae fuera cuenta como el píxel del borde.
        let mut r: Pesos = Vec::new();
        for (p, w) in v {
            let p = tope(p as f64);
            match r.last_mut() {
                Some(q) if q.0 == p => q.1 += w,
                _ => r.push((p, w)),
            }
        }
        r
    }
}

/// `t` con el eje `e` cambiado: cada posición nueva es la suma de las que diga `p`.
fn un_eje(cx: &Cx, t: &Tensor, e: usize, p: &[Pesos]) -> Tensor {
    let n = t.forma[e];
    let mut forma = t.forma.to_vec();
    forma[e] = p.len() as u64;
    if p.iter().all(|v| v.len() == 1 && v[0].1 == 1.0) {
        // Solo se copia: si las posiciones siguen un paso fijo, sin tabla.
        let q: Vec<u64> = p.iter().map(|v| v[0].0).collect();
        let paso = if q.len() > 1 { q[1] as i64 - q[0] as i64 } else { 1 };
        if q.windows(2).all(|w| w[1] as i64 - w[0] as i64 == paso) && paso > 0 {
            let mut c: Vec<(i64, i64, u64)> = t.forma.iter().map(|&d| (0, 1, d)).collect();
            c[e] = (q[0] as i64, paso, q.len() as u64);
            return corta(cx, t, &c);
        }
        let veces = q.len() as u64 / n;
        if veces > 1 && q.len() as u64 == veces * n && q.iter().enumerate().all(|(i, &x)| x == i as u64 / veces) {
            let mut f = t.forma.to_vec();
            f.insert(e + 1, 1);
            let x = t.con_forma(f.clone());
            f[e + 1] = veces;
            return expande(cx, &x, f).con_forma(forma);
        }
        let i = cx.em.cte_i64(vec![q.len() as u64], &q.iter().map(|&x| x as i64).collect::<Vec<_>>());
        return recoge(cx, t, &i, e);
    }
    let w = p.iter().map(|v| v[v.len() - 1].0 - v[0].0 + 1).max().unwrap_or(1);
    let ty = t.ty();
    let ini: Vec<u64> = p.iter().map(|v| v[0].0.min(n - w)).collect();
    let mut tabla = vec![0.0; p.len() * w as usize];
    for (o, v) in p.iter().enumerate() {
        for &(q, x) in v {
            tabla[o * w as usize + (q - ini[o]) as usize] += x;
        }
    }
    let ini = cx.em.constante(Dt::U64, vec![p.len() as u64], ini);
    let tabla = cx.em.constante(t.dt, vec![p.len() as u64 * w], tabla.iter().map(|&x| super::expr::de_f64(ty, x)).collect());
    let (t, r) = (t.clone(), t.r());
    cx.em.vago(t.dt, forma, move |ix| {
        let o = ix.co(e);
        let s = ini.lee_lin(o).min(u(n - w));
        let uno = |q: Ex| {
            let ix = Ix::de_tramos(&t.forma, vec![(0, e, ix.tramo(0, e)), (e, e + 1, s + q), (e + 1, r, ix.tramo(e + 1, r))]);
            tabla.lee_lin(lin([(o, w as i64), (q, 1)], 0)) * t.lee(&ix)
        };
        if w <= 8 { (1..w).fold(uno(u(0)), |a, q| a + uno(u(q))) } else { fold(Bin::Add, w, k(ty, 0.0), uno) }
    })
}

fn escala(o: &mut Op) -> R<Vec<Val>> {
    let t = o.t(0)?;
    let (ops, vieja) = (o.cx.opset(), o.quien() == "Upsample");
    let antigua = vieja || ops < 11;
    let (ir, ie) = if antigua { (9, 1) } else { (1, 2) };
    let hay = |o: &Op, i: usize| -> R<Option<Tensor>> { Ok(o.opt(i)?.filter(|t| t.n() > 0)) };
    let modo = Modo {
        modo: match o.texto("mode", "nearest").as_str() {
            "bilinear" => "linear".into(),
            x => x.into(),
        },
        cerca: if antigua { "simple".into() } else { o.texto("nearest_mode", "round_prefer_floor") },
        donde: if antigua { "asymmetric".into() } else { o.texto("coordinate_transformation_mode", "half_pixel") },
        a: o.real("cubic_coeff_a", -0.75),
        sin_fuera: o.int("exclude_outside", 0) != 0,
        suave: o.int("antialias", 0) != 0,
    };
    if !matches!(modo.modo.as_str(), "nearest" | "linear" | "cubic") || !matches!(modo.donde.as_str(), "half_pixel" | "half_pixel_symmetric" | "pytorch_half_pixel" | "align_corners" | "asymmetric" | "tf_crop_and_resize" | "tf_half_pixel_for_nn") {
        return Err(o.falta(format!("`{}` con `{}` no existe", modo.modo, modo.donde)));
    }
    let ejes: Vec<usize> = match o.ints("axes") {
        Some(v) => v.iter().map(|&a| o.eje(a, t.r())).collect::<R<_>>()?,
        None => (0..t.r()).collect(),
    };
    let recorte = modo.donde == "tf_crop_and_resize";
    let roi: Vec<f64> = if recorte {
        hay(o, ir)?.ok_or_else(|| o.falta("falta `roi`"))?.reales().ok_or_else(|| o.falta(format!("la entrada {ir} decide formas y tiene que ser constante")))?
    } else {
        vec![]
    };
    if recorte && roi.len() != 2 * ejes.len() {
        return Err(o.falta("`roi` no va con los ejes"));
    }
    // Por eje: cuánto se estira y cuánto mide al final.
    let mut nuevo: Vec<(f64, u64)> = Vec::new();
    let escalas = if let (true, Some(super::modelo::Attr::Fs(v))) = (vieja, o.attr("scales")) { Some(v.iter().map(|&x| f64::from(x)).collect()) } else { hay(o, ie)?.map(|_| o.opt_reales(ie).map_err(|_| o.falta(format!("la entrada {ie} decide formas y tiene que ser constante")))).transpose()?.flatten() };
    let tam = if antigua { None } else { hay(o, 3)?.map(|_| o.enteros(3)).transpose()? };
    let d = |i: usize| t.forma[ejes[i]];
    match (&escalas, &tam) {
        (Some(v), None) if v.len() == ejes.len() && v.iter().all(|&x| x > 0.0 && x.is_finite()) => {
            for (i, &s) in v.iter().enumerate() {
                let l = if recorte { roi[i + ejes.len()] - roi[i] } else { 1.0 };
                // En la precisión en que está escrita la escala: 0,7 · 10 son 7, no 6,99999998.
                nuevo.push((s, (d(i) as f64 * l * s) as f32 as u64));
            }
        }
        (None, Some(v)) if v.len() == ejes.len() && v.iter().all(|&x| x >= 0) => {
            let politica = o.texto("keep_aspect_ratio_policy", "stretch");
            let cada = || (0..v.len()).map(|i| v[i] as f64 / d(i) as f64);
            let igual = match politica.as_str() {
                "stretch" => None,
                "not_larger" => Some(cada().fold(f64::INFINITY, f64::min)),
                "not_smaller" => Some(cada().fold(0.0, f64::max)),
                _ => return Err(o.falta(format!("`keep_aspect_ratio_policy` = `{politica}` no existe"))),
            };
            for (i, &x) in v.iter().enumerate() {
                nuevo.push(igual.map_or((x as f64 / d(i) as f64, x as u64), |s| (s, (s * d(i) as f64 + 0.5).floor() as u64)));
            }
        }
        _ => return Err(o.falta("hace falta uno entre `scales` y `sizes`, con un valor por eje")),
    }
    let mut forma = t.forma.to_vec();
    ejes.iter().zip(&nuevo).for_each(|(&e, n)| forma[e] = n.1);
    super::modelo::elementos(&forma)?;
    if producto(&forma) == 0 || t.n() == 0 {
        return if producto(&forma) == 0 { uno(o.cx.em.constante(t.dt, forma, vec![])) } else { Err(o.falta("no hay datos que estirar")) };
    }
    let mut trabajo = Vec::new();
    let mut fuera: Vec<(usize, Vec<bool>)> = Vec::new();
    for (i, &e) in ejes.iter().enumerate() {
        let (n, (s, l)) = (t.forma[e], nuevo[i]);
        if l * n > 1 << 40 || l > 1 << 28 {
            return Err(o.falta(format!("de {n} a {l} es demasiado")));
        }
        let (nf, lf) = (n as f64, l as f64);
        let con_escala = escalas.is_some();
        // Con `sizes`, la razón exacta; con `scales`, la que da su precisión.
        let entre = |x: f64| if con_escala { f64::from(x as f32 / s as f32) } else { x / s };
        let mitad = |x: f64| entre(x + 0.5) - 0.5;
        let (ini, fin) = if recorte { (roi[i], roi[i + ejes.len()]) } else { (0.0, 1.0) };
        let mut p = Vec::with_capacity(l as usize);
        let mut f = Vec::new();
        for x in 0..l {
            let x = x as f64;
            let c = match modo.donde.as_str() {
                "align_corners" => if l > 1 { x * (nf - 1.0) / (lf - 1.0) } else { 0.0 },
                "asymmetric" => entre(x),
                "pytorch_half_pixel" if l <= 1 => 0.0,
                "tf_half_pixel_for_nn" => entre(x + 0.5),
                "half_pixel_symmetric" => nf / 2.0 * (1.0 - lf / (s * nf)) + mitad(x),
                "tf_crop_and_resize" => if l > 1 { ini * (nf - 1.0) + x * (fin - ini) * (nf - 1.0) / (lf - 1.0) } else { 0.5 * (ini + fin) * (nf - 1.0) },
                _ => mitad(x),
            };
            f.push(recorte && !(0.0..=nf - 1.0).contains(&c));
            p.push(modo.pesos(if c.is_finite() { c } else { 0.0 }, n, s));
        }
        if f.contains(&true) {
            fuera.push((e, f));
        }
        if l != n || p.iter().enumerate().any(|(i, v)| v[..] != [(i as u64, 1.0)]) {
            trabajo.push((e, p));
        }
    }
    // Lo que encoge, primero y desde fuera; lo que crece, después y desde dentro: así lo que más
    // cuesta se hace sobre menos datos y el último paso suma filas enteras.
    trabajo.sort_by_key(|(e, p)| if (p.len() as u64) < t.forma[*e] { (0, *e) } else { (1, usize::MAX - *e) });
    let suma = modo.modo != "nearest";
    let mut y = if suma && !trabajo.is_empty() { real(o.cx, &t) } else { t.clone() };
    for (e, p) in &trabajo {
        if suma && !o.cx.em.es_vista(&y) {
            y = o.cx.em.fijo(&y);
        }
        y = un_eje(o.cx, &y, *e, p);
    }
    let mut y = vuelve(o.cx, &y, t.dt);
    if !fuera.is_empty() {
        let v = super::elem::k_de(t.dt, o.real("extrapolation_value", 0.0));
        let fuera: Vec<(usize, Tensor)> = fuera.into_iter().map(|(e, f)| (e, o.cx.em.constante(Dt::Bool, vec![f.len() as u64], f.iter().map(|&x| u64::from(x)).collect()))).collect();
        let z = y.clone();
        y = o.cx.em.vago(t.dt, forma, move |ix| {
            let f = fuera.iter().map(|(e, t)| t.lee_lin(ix.co(*e))).reduce(|a, b| a | b).unwrap();
            f.si(v, z.lee(ix))
        });
    }
    uno(y)
}

// ----- Muestrear ---------------------------------------------------------------------------------

/// Una posición devuelta a `[a, b]` rebotando en los bordes.
fn rebota(x: Ex, a: Ex, b: Ex) -> Ex {
    let l = b - a;
    let doble = l + l;
    // La distancia dentro de una ida y vuelta.
    let d = (x - a).abs();
    let r = d - (d / doble).suelo() * doble;
    let dentro = x.ge(a) & x.le(b);
    let v = a + r.gt(l).si(doble - r, r);
    dentro.si(x, l.gt(l.k(0.0)).si(v, a))
}

fn muestrea(o: &mut Op) -> R<Vec<Val>> {
    let (x0, g0) = (o.t(0)?, o.t(1)?);
    let q = x0.r().saturating_sub(2);
    if q == 0 || q > 4 || g0.r() != q + 2 || g0.forma[0] != x0.forma[0] || g0.forma[q + 1] != q as u64 {
        return Err(o.falta(format!("las formas {:?} y {:?} no van juntas", x0.forma, g0.forma)));
    }
    let modo = o.texto("mode", "linear");
    let cubico = matches!(modo.as_str(), "cubic" | "bicubic");
    let cerca = modo == "nearest";
    if !cubico && !cerca && !matches!(modo.as_str(), "linear" | "bilinear") {
        return Err(o.falta(format!("`mode` = `{modo}` no existe")));
    }
    let borde = o.texto("padding_mode", "zeros");
    if !matches!(borde.as_str(), "zeros" | "border" | "reflection") {
        return Err(o.falta(format!("`padding_mode` = `{borde}` no existe")));
    }
    let esquinas = o.int("align_corners", 0) != 0;
    let (n, c, tam) = (x0.forma[0], x0.forma[1], x0.forma[2..].to_vec());
    let salida: Vec<u64> = [n, c].iter().chain(&g0.forma[1..=q]).copied().collect();
    let l = producto(&g0.forma[1..=q]);
    if producto(&salida) == 0 {
        return uno(o.cx.em.constante(x0.dt, salida, vec![]));
    }
    if producto(&tam) == 0 {
        return Err(o.falta("no hay datos"));
    }
    let x = if cerca { x0.clone() } else { real(o.cx, &x0) };
    let x = o.cx.em.fijo(&x);
    let g = real(o.cx, &g0);
    let ty = if cerca { g.ty() } else { x.ty() };
    // Dónde cae cada punto, en píxeles y ya devuelto dentro: `[lote, eje, punto]`.
    let g = g.con_forma(vec![n, l, q as u64]);
    let (tam2, borde2) = (tam.clone(), borde.clone());
    let donde = o.cx.em.vago(if ty == Ty::F64 { Dt::F64 } else { Dt::F32 }, vec![n, q as u64, l], move |ix| {
        let e = ix.co(1);
        let v = g.lee_co(&[ix.co(0), ix.co(2), u(q as u64 - 1) - e]).como(ty);
        // El tamaño del eje, elegido entre los pocos que hay.
        let d = (1..q).fold(k(ty, tam2[0] as f64), |a, i| e.igual(u(i as u64)).si(k(ty, tam2[i] as f64), a));
        let p = if esquinas { (v + 1.0) / 2.0 * (d - 1.0) } else { ((v + 1.0) * d - 1.0) / 2.0 };
        let p = if cerca { m::redondea_par(p) } else { p };
        let (a, b) = if esquinas { (d.k(0.0), d - 1.0) } else { (d.k(-0.5), d - 0.5) };
        match borde2.as_str() {
            // En el cúbico, lo que se lleva al borde es cada vecino, no el punto: como PyTorch.
            "border" if !cubico => p.max(p.k(0.0)).min(d - 1.0),
            "reflection" => rebota(p, a, b),
            _ => p,
        }
    });
    let donde = o.cx.em.fijo(&donde);
    let dt = x.dt;
    let y = o.cx.em.vago(dt, vec![n, c, l], move |ix| {
        let (b, ch, p) = (ix.co(0), ix.co(1), ix.co(2));
        // Por eje: qué posiciones, si existen y cuánto pesan.
        let ejes: Vec<Vec<(Ex, Ex, Ex)>> = (0..q)
            .map(|e| {
                let v = donde.lee_co(&[b, u(e as u64), p]);
                let (d, piso) = (tam[e], if cerca { v } else { v.suelo() });
                let i0 = piso.satura(Ty::I64);
                let sitio = |mas: i64| {
                    let i = i0 + i0.k(mas as f64);
                    let ult = i.k((d - 1) as f64);
                    match borde.as_str() {
                        "zeros" => {
                            let i = i.como(Ty::U64);
                            let ok = i.lt(u(d));
                            (ok.si(i, u(0)), ok)
                        }
                        "reflection" => {
                            // Los vecinos se pasan como mucho en dos: un rebote, y si no cabe, el borde.
                            let (a, z) = if esquinas { (i.k(0.0) - i, ult + ult - i) } else { (i.k(-1.0) - i, ult + ult + i.k(1.0) - i) };
                            let i = i.lt(i.k(0.0)).si(a, i.gt(ult).si(z, i));
                            (i.max(i.k(0.0)).min(ult).como(Ty::U64), super::expr::si())
                        }
                        _ => (i.max(i.k(0.0)).min(ult).como(Ty::U64), super::expr::si()),
                    }
                };
                let f = v - piso;
                let pesos: Vec<(i64, Ex)> = if cerca {
                    vec![(0, f)]
                } else if cubico {
                    let a = -0.75;
                    let lejos = |d: Ex| ((a * d - 5.0 * a) * d + 8.0 * a) * d - 4.0 * a;
                    let junto = |d: Ex| ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0;
                    vec![(-1, lejos(f + 1.0)), (0, junto(f)), (1, junto(1.0 - f)), (2, lejos(2.0 - f))]
                } else {
                    vec![(0, 1.0 - f), (1, f)]
                };
                pesos.into_iter().map(|(m, w)| (sitio(m).0, sitio(m).1, w)).collect()
            })
            .collect();
        fn suma(ejes: &[Vec<(Ex, Ex, Ex)>], co: &mut Vec<Ex>, ok: Ex, x: &Tensor, solo: bool) -> Ex {
            let Some((e, resto)) = ejes.split_first() else {
                let v = x.lee_co(co);
                return ok.si(v, v.k(0.0));
            };
            let mut r: Option<Ex> = None;
            for &(i, s, w) in e {
                co.push(i);
                let v = suma(resto, co, ok & s, x, solo);
                co.pop();
                let v = if solo { v } else { w * v };
                r = Some(r.map_or(v, |r| r + v));
            }
            r.unwrap()
        }
        suma(&ejes, &mut vec![b, ch], super::expr::si(), &x, cerca)
    });
    uno(vuelve(o.cx, &y.con_forma(salida), x0.dt))
}

fn rejilla(o: &mut Op) -> R<Vec<Val>> {
    let (t, s) = (o.t(0)?, o.enteros(1)?);
    let q = s.len().saturating_sub(2);
    if !(2..=3).contains(&q) || t.r() != 3 || t.forma[1..] != [q as u64, q as u64 + 1] || s.iter().any(|&x| x < 0) || s[0] as u64 != t.forma[0] {
        return Err(o.falta(format!("las formas {:?} y {s:?} no van juntas", t.forma)));
    }
    let esquinas = o.int("align_corners", 0) != 0;
    let mut forma = vec![t.forma[0]];
    forma.extend(s[2..].iter().map(|&x| x as u64));
    forma.push(q as u64);
    let dt = t.dt;
    let t = o.cx.em.fijo(&super::reduce::ancho(o.cx, &t));
    let ty = t.ty();
    let r = o.cx.em.vago(t.dt, forma.clone(), move |ix| {
        let (n, j) = (ix.co(0), ix.co(q + 1));
        let mut v = t.lee_co(&[n, j, u(q as u64)]);
        for e in 0..q {
            // La primera columna va con el último eje.
            let d = forma[q - e] as f64;
            let i = ix.co(q - e).como(ty);
            let x = if esquinas { if d > 1.0 { i * 2.0 / (d - 1.0) - 1.0 } else { i.k(0.0) } } else { (i * 2.0 + 1.0) / d - 1.0 };
            v = v + t.lee_co(&[n, j, u(e as u64)]) * x;
        }
        v
    });
    uno(super::reduce::como(o.cx, &r, dt))
}

// ----- Recortes ----------------------------------------------------------------------------------

/// Los recortes y de qué imagen es cada uno.
fn recortes(o: &mut Op, x0: &Tensor, r0: &Tensor) -> R<(Tensor, Tensor)> {
    if x0.r() != 4 || r0.r() != 2 {
        return Err(o.falta("hacen falta imágenes de cuatro dimensiones y recortes de dos"));
    }
    if producto(&x0.forma[1..]) == 0 || x0.forma[0] == 0 {
        return Err(o.falta("no hay datos"));
    }
    let (x, r) = (real(o.cx, x0), real(o.cx, r0));
    Ok((o.cx.em.fijo(&x), o.cx.em.fijo(&r)))
}

fn alinea(o: &mut Op) -> R<Vec<Val>> {
    let (x0, r0, bi) = (o.t(0)?, o.t(1)?, o.t(2)?);
    let (x, r) = recortes(o, &x0, &r0)?;
    let (c, h, w, nr) = (x.forma[1], x.forma[2], x.forma[3], r.forma[0]);
    let (oh, ow) = (o.int("output_height", 1).max(0) as u64, o.int("output_width", 1).max(0) as u64);
    let forma = vec![nr, c, oh, ow];
    if r.forma[1] != 4 || bi.n() != nr {
        return Err(o.falta("cada recorte tiene cuatro números y una imagen"));
    }
    if producto(&forma) == 0 {
        return uno(o.cx.em.constante(x0.dt, forma, vec![]));
    }
    let maximo = match o.texto("mode", "avg").as_str() {
        "avg" => false,
        "max" => true,
        m => return Err(o.falta(format!("`mode` = `{m}` no existe"))),
    };
    let defecto = if o.cx.opset() < 16 { "output_half_pixel" } else { "half_pixel" };
    let corre = if o.texto("coordinate_transformation_mode", defecto) == "half_pixel" { 0.5 } else { 0.0 };
    let (esc, cuantas) = (o.real("spatial_scale", 1.0), o.int("sampling_ratio", 0));
    let n = x.forma[0];
    let bi = o.cx.em.fijo(&bi);
    let (dt, ty) = (x.dt, x.ty());
    let hu = o.cx.em.hueco(ty, producto(&forma), None);
    // Con un número fijo de muestras, dónde cae cada una solo depende del recorte: se calcula una
    // vez para todos los canales. Por eje: los dos vecinos, el peso del segundo y si está dentro.
    let tablas = (cuantas > 0).then(|| {
        let mut tabla = |a: u64, sal: u64, d: u64| -> [Tensor; 4] {
            let m = cuantas as u64;
            let r = r.clone();
            let punto = move |ix: &Ix| {
                let (ri, j) = (ix.co(0), ix.co(1));
                let lee = |i: u64| r.lee_co(&[ri, u(i)]) * esc - corre;
                let (ini, fin) = (lee(a), lee(a + 2));
                let mide = if corre == 0.0 { (fin - ini).max(ini.k(1.0)) } else { fin - ini };
                let paso = mide / sal as f64;
                let cada = paso / u(m).como(ty);
                ini + (j / u(m)).como(ty) * paso + ((j % u(m)).como(ty) + 0.5) * cada
            };
            let f = vec![nr, sal * m];
            let v = o.cx.em.vago(dt, f.clone(), punto);
            let v = o.cx.em.fijo(&v);
            let (v1, v2, v3) = (v.clone(), v.clone(), v.clone());
            let corta = move |v: Ex| v.max(v.k(0.0)).min(v.k((d - 1) as f64));
            let abajo = move |v: Ex| corta(v).satura(Ty::U64).min(u(d - 1));
            let t = [
                o.cx.em.vago(Dt::U64, f.clone(), move |ix| abajo(v.lee(ix))),
                o.cx.em.vago(Dt::U64, f.clone(), move |ix| (abajo(v1.lee(ix)) + u(1)).min(u(d - 1))),
                o.cx.em.vago(dt, f.clone(), move |ix| corta(v2.lee(ix)) - abajo(v2.lee(ix)).como(ty)),
                o.cx.em.vago(Dt::Bool, f, move |ix| {
                    let v = v3.lee(ix);
                    v.ge(v.k(-1.0)) & v.le(v.k(d as f64))
                }),
            ];
            t.map(|t| o.cx.em.fijo(&t))
        };
        (tabla(1, oh, h), tabla(0, ow, w))
    });
    // La norma se queda con el mayor de los cuatro sumandos, no de las sumas.
    let mezcla = |[a, b, c, d]: [Ex; 4], py: Ex, px: Ex| {
        let (qy, qx) = (1.0 - py, 1.0 - px);
        if maximo { (qy * qx * a).max(qy * px * b).max((py * qx * c).max(py * px * d)) } else { qy * (qx * a + px * b) + py * (qx * c + px * d) }
    };
    let (mut hs, ()) = o.cx.em.guion(vec![hu], |g, z| {
        g.por_filas(z[0], nr * c, |g, f, s| {
            let (ri, ch) = (f / u(c), f % u(c));
            let bb = super::forma::indice(bi.lee_lin(ri), n);
            if let Some((ty_, tx)) = &tablas {
                let m = cuantas as u64;
                let base = g.sea(lin([(bb, (c * h * w) as i64), (ch, (h * w) as i64)], 0));
                g.veces(u(oh), &[], |g, ph, _| {
                    g.veces(u(ow), &[], |g, pw, _| {
                        let nada = if maximo { k(ty, f64::NEG_INFINITY) } else { k(ty, 0.0) };
                        let v = g.veces(u(m), &[nada], |g, a, e| {
                            let q = [ri, ph * u(m) + a];
                            let f0 = g.sea(base + ty_[0].lee_co(&q) * u(w));
                            let f1 = g.sea(base + ty_[1].lee_co(&q) * u(w));
                            let (py, oky) = (g.sea(ty_[2].lee_co(&q)), g.sea(ty_[3].lee_co(&q)));
                            g.veces(u(m), &[e[0]], |g, b, e| {
                                let q = [ri, pw * u(m) + b];
                                let (x0, x1) = (g.sea(tx[0].lee_co(&q)), g.sea(tx[1].lee_co(&q)));
                                let (px, okx) = (g.sea(tx[2].lee_co(&q)), tx[3].lee_co(&q));
                                let v = mezcla([f0 + x0, f0 + x1, f1 + x0, f1 + x1].map(|i| x.lee_lin(i)), py, px);
                                let v = (oky & okx).si(v, v.k(0.0));
                                vec![if maximo { e[0].max(v) } else { e[0] + v }]
                            })
                        })[0];
                        g.pon(s, ph * u(ow) + pw, if maximo { v } else { v / (m * m) as f64 });
                        vec![]
                    });
                    vec![]
                });
                return;
            }
            // Por eje: dónde empieza, cuánto mide cada casilla y cuántas muestras lleva.
            let eje = |g: &mut Guion, a: u64, sal: u64| {
                let lee = |i: u64| r.lee_co(&[ri, u(i)]) * esc - corre;
                let ini = g.sea(lee(a));
                let fin = g.sea(lee(a + 2));
                // En la forma antigua, un recorte mide al menos un píxel: como ONNX Runtime y PyTorch.
                let mide = if corre == 0.0 { (fin - ini).max(ini.k(1.0)) } else { fin - ini };
                let paso = g.sea(mide / sal as f64);
                let m = if cuantas > 0 { u(cuantas as u64) } else { paso.techo().max(paso.k(0.0)).satura(Ty::U64) };
                let m = g.sea(m);
                let cada = g.sea(paso / m.como(ty));
                (ini, paso, m, cada)
            };
            let (iy, by, my, cy) = eje(g, 1, oh);
            let (ix, bx, mx, cx) = eje(g, 0, ow);
            // Los dos vecinos de una muestra: posiciones, peso del segundo y si está dentro.
            let vecinos = |g: &mut Guion, v: Ex, d: u64| {
                let ok = v.ge(v.k(-1.0)) & v.le(v.k(d as f64));
                let ok = g.sea(ok);
                let v = v.max(v.k(0.0)).min(v.k((d - 1) as f64));
                let v = g.sea(v);
                let a = v.satura(Ty::U64).min(u(d - 1));
                let a = g.sea(a);
                let b = g.sea((a + u(1)).min(u(d - 1)));
                let p = g.sea(v - a.como(ty));
                (a, b, p, ok)
            };
            let base = g.sea(lin([(bb, (c * h * w) as i64), (ch, (h * w) as i64)], 0));
            g.veces(u(oh), &[], |g, ph, _| {
                g.veces(u(ow), &[], |g, pw, _| {
                    let nada = if maximo { k(ty, f64::NEG_INFINITY) } else { k(ty, 0.0) };
                    let v = g.veces(my, &[nada], |g, a, e| {
                        let y = iy + ph.como(ty) * by + (a.como(ty) + 0.5) * cy;
                        let (y0, y1, py, oky) = vecinos(g, y, h);
                        g.veces(mx, &[e[0]], |g, b, e| {
                            let xx = ix + pw.como(ty) * bx + (b.como(ty) + 0.5) * cx;
                            let (x0, x1, px, okx) = vecinos(g, xx, w);
                            let de = |yy: Ex, xx: Ex| x.lee_lin(base + yy * u(w) + xx);
                            let v = mezcla([de(y0, x0), de(y0, x1), de(y1, x0), de(y1, x1)], py, px);
                            let v = (oky & okx).si(v, v.k(0.0));
                            vec![if maximo { e[0].max(v) } else { e[0] + v }]
                        })
                    })[0];
                    let t = my * mx;
                    let v = if maximo { t.igual(u(0)).si(v.k(0.0), v) } else { t.igual(u(0)).si(v.k(0.0), v / t.max(u(1)).como(ty)) };
                    g.pon(s, ph * u(ow) + pw, v);
                    vec![]
                });
                vec![]
            });
        });
    });
    let f = o.cx.em.cierra(hs.pop().unwrap());
    let y = o.cx.em.tensor(dt, forma, f);
    uno(vuelve(o.cx, &y, x0.dt))
}

fn maximos(o: &mut Op) -> R<Vec<Val>> {
    let (x0, r0) = (o.t(0)?, o.t(1)?);
    let (x, r) = recortes(o, &x0, &r0)?;
    let (n, c, h, w, nr) = (x.forma[0], x.forma[1], x.forma[2], x.forma[3], r.forma[0]);
    let p = o.ints("pooled_shape").filter(|v| v.len() == 2 && v.iter().all(|&x| x > 0)).ok_or_else(|| o.falta("`pooled_shape` tiene que dar alto y ancho"))?;
    let (oh, ow) = (p[0] as u64, p[1] as u64);
    let forma = vec![nr, c, oh, ow];
    if r.forma[1] != 5 {
        return Err(o.falta("cada recorte tiene cinco números"));
    }
    if producto(&forma) == 0 {
        return uno(o.cx.em.constante(x0.dt, forma, vec![]));
    }
    let esc = o.real("spatial_scale", 1.0);
    let (dt, ty) = (x.dt, x.ty());
    let hu = o.cx.em.hueco(ty, producto(&forma), None);
    let (mut hs, ()) = o.cx.em.guion(vec![hu], |g, z| {
        g.por_filas(z[0], nr * c, |g, f, s| {
            let (ri, ch) = (f / u(c), f % u(c));
            let lee = |i: u64| r.lee_co(&[ri, u(i)]);
            let bb = lee(0).satura(Ty::U64).min(u(n - 1));
            let base = g.sea(lin([(bb, (c * h * w) as i64), (ch, (h * w) as i64)], 0));
            // Los bordes de la casilla `i` de un eje, dentro de la imagen.
            let eje = |g: &mut Guion, a: u64| {
                let en = |v: Ex| (v * esc + 0.5).suelo();
                let ini = g.sea(en(lee(a)));
                let l = en(lee(a + 2)) - ini + 1.0;
                (ini, g.sea(l.max(l.k(1.0))))
            };
            let (iy, ly) = eje(g, 2);
            let (ix, lx) = eje(g, 1);
            let casilla = |g: &mut Guion, i: Ex, (ini, l): (Ex, Ex), sal: u64, d: u64| {
                let i = i.como(ty);
                let a = (i * l / sal as f64).suelo() + ini;
                let b = ((i + 1.0) * l / sal as f64).techo() + ini;
                let en = |v: Ex| v.max(v.k(0.0)).satura(Ty::U64).min(u(d));
                (g.sea(en(a)), g.sea(en(b)))
            };
            g.veces(u(oh), &[], |g, ph, _| {
                let (y0, y1) = casilla(g, ph, (iy, ly), oh, h);
                g.veces(u(ow), &[], |g, pw, _| {
                    let (x0, x1) = casilla(g, pw, (ix, lx), ow, w);
                    let v = g.veces(y1.max(y0) - y0, &[k(ty, f64::NEG_INFINITY)], |g, a, e| {
                        g.veces(x1.max(x0) - x0, &[e[0]], |_, b, e| {
                            let y = (y0 + a).min(u(h - 1));
                            let xx = (x0 + b).min(u(w - 1));
                            vec![super::elem::extremo(e[0], x.lee_lin(base + y * u(w) + xx), true)]
                        })
                    })[0];
                    // Una casilla sin píxeles vale cero.
                    let nada = y1.le(y0) | x1.le(x0);
                    g.pon(s, ph * u(ow) + pw, nada.si(v.k(0.0), v));
                    vec![]
                });
                vec![]
            });
        });
    });
    let f = o.cx.em.cierra(hs.pop().unwrap());
    let y = o.cx.em.tensor(dt, forma, f);
    uno(vuelve(o.cx, &y, x0.dt))
}

// ----- Las mejores cajas -------------------------------------------------------------------------

fn cajas(o: &mut Op) -> R<Vec<Val>> {
    let (b0, p0) = (o.t(0)?, o.t(1)?);
    if b0.r() != 3 || p0.r() != 3 || b0.forma[2] != 4 || b0.forma[0] != p0.forma[0] || b0.forma[1] != p0.forma[2] {
        return Err(o.falta(format!("las formas {:?} y {:?} no van juntas", b0.forma, p0.forma)));
    }
    let (n, c, s) = (p0.forma[0], p0.forma[1], p0.forma[2]);
    let max = o.opt(2)?;
    let tope = match &max {
        None => 0,
        Some(t) => t.enteros().and_then(|v| v.first().copied()).map_or(s, |x| x.clamp(0, s as i64) as u64),
    };
    let filas = n * c;
    if tope * filas == 0 {
        return uno(o.cx.em.constante(Dt::I64, vec![0, 3], vec![]));
    }
    let max = max.unwrap().lee_lin(u(0)).como(Ty::I64);
    let max = max.max(max.k(0.0)).como(Ty::U64).min(u(tope));
    let umbral = o.opt(3)?.map_or(k(Ty::F32, 0.0), |t| t.lee_lin(u(0)).como(Ty::F32));
    let minimo = o.opt(4)?.map(|t| t.lee_lin(u(0)).como(Ty::F32));
    let centro = o.int("center_point_box", 0) != 0;
    // Cada caja como sus dos esquinas y su área.
    let b1 = o.cx.em.fijo(&b0);
    let caja = o.cx.em.vago(Dt::F32, vec![n, s, 4], move |ix| {
        let (nn, i, j) = (ix.co(0), ix.co(1), ix.co(2));
        let (par, lado) = (j % u(2), j / u(2));
        let (a, b) = (b1.lee_co(&[nn, i, par]), b1.lee_co(&[nn, i, par + u(2)]));
        let cero = lado.igual(u(0));
        if centro { cero.si(a - b / 2.0, a + b / 2.0) } else { cero.si(a.min(b), a.max(b)) }
    });
    let caja = o.cx.em.fijo(&caja);
    let nota = o.cx.em.vago(Dt::F32, vec![filas, s], {
        let p = p0.con_forma(vec![filas, s]);
        move |ix| {
            let v = p.lee(ix);
            v.es_nan().si(v.k(f64::NEG_INFINITY), v)
        }
    });
    let nota = o.cx.em.fijo(&nota);
    let nota2 = nota.clone();
    let orden = ordena_claves(o.cx, filas, s, s, &move |f, j| clave(nota2.lee_co(&[f, j])).unwrap() ^ ki(Ty::U32, i128::from(u32::MAX)));
    let orden = o.cx.em.fijo(&orden);
    let em = &mut o.cx.em;
    // Las elegidas de la clase en curso, con las coordenadas de todas seguidas.
    let eleg = em.hueco(Ty::F32, 5 * tope, None);
    let sal = em.hueco(Ty::I64, 3 * tope * filas, None);
    let (mut hs, total) = em.guion(vec![eleg, sal], |g, z| {
        let (el, sal): (Mem, Mem) = (z[0], z[1]);
        g.veces(u(filas), &[u(0)], |g, f, e| {
            let total = e[0];
            let nn = f / u(c);
            let van = g.mientras(u(s), &[u(0)], |g, q, e| {
                let van = e[0];
                let i = g.sea(orden.lee_co(&[f, q]).como(Ty::U64).min(u(s - 1)));
                let v = nota.lee_co(&[f, i]);
                // Lo que ORT y la referencia hacen: con la nota justa tampoco pasa.
                let pasa = van.lt(max) & minimo.map_or(v.gt(v.k(f64::NEG_INFINITY)), |m| v.gt(m));
                let pasa = g.sea(pasa);
                let r = g.si(
                    pasa,
                    |g| {
                        let co: Vec<Ex> = (0..4).map(|j| g.sea(caja.lee_co(&[nn, i, u(j)]))).collect();
                        let area = g.sea((co[2] - co[0]) * (co[3] - co[1]));
                        let choca = g.mientras(van, &[super::expr::no()], |g, j, _| {
                            let d: Vec<Ex> = (0..5).map(|t| g.lee(el, lin([(j, 1)], (t * tope) as i64))).collect();
                            let cero = k(Ty::F32, 0.0);
                            let alto = co[2].min(d[2]) - co[0].max(d[0]);
                            let ancho = co[3].min(d[3]) - co[1].max(d[1]);
                            let comun = alto * ancho;
                            let junta = area + d[4] - comun;
                            let hay = alto.gt(cero) & ancho.gt(cero) & area.gt(cero) & d[4].gt(cero) & junta.gt(cero);
                            let choca = g.sea(hay & (comun / junta).gt(umbral));
                            (!choca, vec![choca])
                        })[0];
                        g.si(
                            choca,
                            |_| vec![van],
                            |g| {
                                let en = van.min(u(tope - 1));
                                for (t, &v) in co.iter().chain([&area]).enumerate() {
                                    g.pon(el, lin([(en, 1)], (t as u64 * tope) as i64), v);
                                }
                                let a = (total + van).min(u(tope * filas - 1));
                                for (t, v) in [nn, f % u(c), i].into_iter().enumerate() {
                                    g.pon(sal, lin([(a, 3)], t as i64), v.como(Ty::I64));
                                }
                                vec![van + u(1)]
                            },
                        )
                    },
                    |_| vec![van],
                );
                (pasa, r)
            })[0];
            vec![total + van]
        })[0]
    });
    let f = em.cierra(hs.pop().unwrap());
    em.cierra(hs.pop().unwrap());
    let mut r = em.tensor(Dt::I64, vec![tope * filas, 3], f);
    r.var = Some(Variable { dim: 0, valor: total });
    uno(r)
}

// ----- Abrir imágenes ------------------------------------------------------------------------------

/// `lib/imagen`: BMP, PNM, PNG, JPEG, WebP, JPEG 2000 y TIFF.
const ABRE: [&str; 11] = [
    include_str!("../../../../../lib/imagen/comun.osir"),
    include_str!("../../../../../lib/imagen/sencillos.osir"),
    include_str!("../../../../../lib/imagen/inflate.osir"),
    include_str!("../../../../../lib/imagen/png.osir"),
    include_str!("../../../../../lib/imagen/jpeg.osir"),
    include_str!("../../../../../lib/imagen/webp_tablas.osir"),
    include_str!("../../../../../lib/imagen/webp.osir"),
    include_str!("../../../../../lib/imagen/vp8.osir"),
    include_str!("../../../../../lib/imagen/jp2.osir"),
    include_str!("../../../../../lib/imagen/tiff.osir"),
    include_str!("../../../../../lib/imagen/abre.osir"),
];

/// Dónde va, entre los atributos, lo que se sabe de la salida: un hueco es -1. Ningún atributo de
/// ONNX se llama así.
const MIDE: &str = "\0mide";

/// Los atributos de un `ImageDecoder`, con el nombre y las medidas que tiene que dar.
pub fn declara(cx: &Cx, n: &Nodo) -> R<BTreeMap<String, Attr>> {
    let mut a = n.attrs.clone();
    let y = n.salidas.first().cloned().unwrap_or_default();
    a.insert(MIDE.into(), Attr::Is(cx.declarada(&y)?.iter().map(|d| d.map_or(-1, |d| d as i64)).collect()));
    a.insert("\0nombre".into(), Attr::S(y.into_bytes()));
    Ok(a)
}

fn abre(o: &mut Op) -> R<Vec<Val>> {
    let x = o.t(0)?;
    if x.dt != Dt::U8 || x.r() != 1 {
        return Err(o.falta(format!("lee los bytes de un fichero, uint8 en una dimensión, y le llega {} {:?}", x.dt.nombre(), x.forma)));
    }
    let modo = match o.texto("pixel_format", "RGB").as_str() {
        "RGB" => 0,
        "BGR" => 1,
        "Grayscale" => 2,
        m => return Err(o.falta(format!("`pixel_format` vale `{m}`, y solo hay RGB, BGR y Grayscale"))),
    };
    let canales = if modo == 2 { 1 } else { 3 };
    let nombre = o.texto("\0nombre", "y");
    let mide = o.ints(MIDE).unwrap_or_default();
    let falta = || o.falta(format!("lo que mide la imagen se fija al importar: dilo con --shapes={nombre}:ALTOxANCHOx{canales}"));
    let &[alto, ancho, c] = mide.as_slice() else {
        return Err(if mide.is_empty() { falta() } else { o.falta(format!("`{nombre}` tiene que ser de alto x ancho x {canales}, y se declara de {} dimensiones", mide.len())) });
    };
    if c != -1 && c != canales {
        return Err(o.falta(format!("`{nombre}` se declara de {c} canales y salen {canales}")));
    }
    if alto < 1 || ancho < 1 {
        return Err(falta());
    }
    if o.cx.em.dentro() {
        return Err(o.falta("solo se admite fuera de `If`, `Loop` y `Scan`: desde dentro no se puede decir si la imagen se abrió"));
    }
    let forma = vec![alto as u64, ancho as u64, canales as u64];
    let n = super::modelo::elementos(&forma)?;
    let em = &mut o.cx.em;
    if x.n() == 0 {
        o.cx.imagenes.push((nombre, [u(0), u(0)]));
        return uno(em.vago(Dt::U8, forma, |_| k(Ty::U8, 0.0)));
    }
    em.plantilla("im_abre", |_| ABRE.iter().map(|t| t.split_once('\n').map_or("", |t| t.1).trim_start()).collect::<Vec<_>>().join("\n"));
    let z = em.fija(&x);
    let mut h = em.hueco(Ty::U8, n, None);
    let extra = [modo, alto, ancho].map(|v| format!("{v}:u64<wrap>"));
    let r = em.llama("im_abre", &[z], &extra, &mut [&mut h], 1, true);
    let mide = var(Ty::U64, 0);
    em.ata(mide, &r[0]);
    let f = em.cierra(h);
    let y = em.tensor(Dt::U8, forma, f);
    o.cx.imagenes.push((nombre, [mide / u(1 << 32), mide % u(1 << 32)]));
    uno(y)
}
