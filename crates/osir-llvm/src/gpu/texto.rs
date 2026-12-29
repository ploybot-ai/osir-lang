//! Escribir un [`Nucleo`] como texto. La estructura es la misma en todos los lenguajes; lo que cambia de uno a otro lo dice un
//! [`Idioma`].

use super::ayudas::{Ayuda, Funcion};
use super::ficha::Ficha;
use super::nucleo::*;
use osir_core::ReduceOp;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

/// Cómo se escribe cada cosa. Las expresiones ya vienen con sus paréntesis.
pub(crate) trait Idioma {
    fn tipo(&self, t: &Tipo) -> String;
    fn cte(&self, c: &Cte) -> String;
    /// `de` es el tipo del primer operando, o del segundo en [`Op::Elige`].
    fn op(&self, op: Op, a: &[String], de: &Tipo, t: &Tipo, estricta: bool) -> String;
    fn fija(&self, n: &str, t: &Tipo, x: &str) -> String;
    fn var(&self, n: &str, t: &Tipo, x: &str) -> String;
    fn lee(&self, buf: usize, i: &str) -> String;
    fn palabra(&self, buf: usize, i: &str) -> String;
    /// La línea que deja en `n` los cuatro de [`Inst::LeeCuatro`], de tipo `t`.
    fn cuatro(&self, n: &str, t: &Tipo, buf: usize, i: &str) -> String;
    fn escribe(&self, buf: usize, i: &str, x: &str) -> String;
    fn trampa(&self, c: &str, codigo: u32) -> String;
    /// La cabecera de un bucle, sin la llave.
    fn para(&self, i: &str, t: &Tipo, desde: &str, hasta: &str) -> String;
    fn grupo(&self, i: &str) -> String;
    fn barrera(&self) -> String;
    fn junta(&self, x: &str, op: ReduceOp) -> String;
}

/// Sin los paréntesis de fuera, que sobran cuando no hay nada al lado.
pub(crate) fn pela(x: &str) -> &str {
    let Some(d) = x.strip_prefix('(').and_then(|d| d.strip_suffix(')')) else { return x };
    let mut n = 0i32;
    for c in d.bytes() {
        n += i32::from(c == b'(') - i32::from(c == b')');
        if n < 0 {
            return x;
        }
    }
    d
}

/// Las expresiones de más letras se parten.
const LARGA: usize = 160;

pub(crate) struct Texto<'a, I> {
    i: &'a I,
    tipos: &'a [Tipo],
    /// Cómo se escribe cada valor: su nombre, o su cuenta entera si solo se usa una vez.
    valores: HashMap<V, String>,
    /// Los que se usan una sola vez, y en el mismo bloque.
    una: BTreeSet<V>,
    siguiente: u32,
    hondo: usize,
    pub sale: String,
}

impl<'a, I: Idioma> Texto<'a, I> {
    pub(crate) fn nuevo(i: &'a I, tipos: &'a [Tipo], hondo: usize) -> Self {
        Texto { i, tipos, valores: HashMap::new(), una: BTreeSet::new(), siguiente: 0, hondo, sale: String::new() }
    }

    pub(crate) fn nombra(&mut self, v: V, n: impl Into<String>) {
        self.valores.insert(v, n.into());
    }

    pub(crate) fn cuerpo(&mut self, b: &[Inst]) {
        let mut usos = HashMap::new();
        cuenta(b, &mut 0, &mut usos);
        self.una = usos.into_iter().filter(|(_, u)| *u == Uso::Una).map(|(v, _)| v).collect();
        self.bloque(b);
    }

    fn linea(&mut self, s: &str) {
        let _ = writeln!(self.sale, "{}{s}", "\t".repeat(self.hondo));
    }

    /// `t1`, `a2`, `j3`: ninguna de esas letras con un número es un tipo, como sí lo son `i32`, `u32` y `f16`.
    fn nuevo_nombre(&mut self, v: V, letra: char) -> String {
        self.siguiente += 1;
        let n = format!("{letra}{}", self.siguiente);
        self.valores.insert(v, n.clone());
        n
    }

    pub(crate) fn arg(&self, a: &Arg) -> String {
        match a {
            Arg::V(v) => self.valores[v].clone(),
            Arg::C(c) => self.i.cte(c),
        }
    }

    fn ty(&self, a: &Arg) -> Tipo {
        match a {
            Arg::V(v) => self.tipos[*v as usize].clone(),
            Arg::C(c) => c.ty.clone(),
        }
    }

    fn fija(&mut self, v: V, x: &str) {
        let n = self.nuevo_nombre(v, 't');
        let l = self.i.fija(&n, &self.tipos[v as usize], pela(x));
        self.linea(&l);
    }

    fn dentro(&mut self, b: &[Inst]) {
        self.hondo += 1;
        self.bloque(b);
        self.hondo -= 1;
    }

    fn bloque(&mut self, b: &[Inst]) {
        for i in b {
            match i {
                Inst::Haz { v, op, args, estricta } => {
                    let a: Vec<String> = args.iter().map(|a| self.arg(a)).collect();
                    let de = self.ty(&args[usize::from(*op == Op::Elige)]);
                    let x = self.i.op(*op, &a, &de, &self.tipos[*v as usize], *estricta);
                    if self.una.contains(v) && x.len() < LARGA {
                        self.valores.insert(*v, x);
                    } else {
                        self.fija(*v, &x);
                    }
                }
                Inst::Lee { v, buf, i, .. } => {
                    let x = self.i.lee(*buf, pela(&self.arg(i)));
                    self.fija(*v, &x);
                }
                Inst::LeePalabra { v, buf, i } => {
                    let x = self.i.palabra(*buf, pela(&self.arg(i)));
                    self.fija(*v, &x);
                }
                Inst::LeeCuatro { vs, buf, i } => {
                    self.siguiente += 1;
                    let n = format!("v{}", self.siguiente);
                    let l = self.i.cuatro(&n, &self.tipos[vs[0] as usize], *buf, pela(&self.arg(i)));
                    self.linea(&l);
                    self.valores.extend(vs.iter().zip(["x", "y", "z", "w"]).map(|(v, k)| (*v, format!("{n}.{k}"))));
                }
                Inst::Escribe { buf, i, x } => {
                    let l = self.i.escribe(*buf, pela(&self.arg(i)), pela(&self.arg(x)));
                    self.linea(&l);
                }
                Inst::Trampa { c, codigo } => {
                    let l = self.i.trampa(pela(&self.arg(c)), *codigo);
                    self.linea(&l);
                }
                Inst::Var { v, ini } => {
                    let x = self.arg(ini);
                    let n = self.nuevo_nombre(*v, 'a');
                    let l = self.i.var(&n, &self.tipos[*v as usize], &x);
                    self.linea(&l);
                }
                Inst::LeeVar { v, de } => {
                    let x = self.valores[de].clone();
                    self.fija(*v, &x);
                }
                Inst::PonVar { v, x } => {
                    let l = format!("{} = {};", self.valores[v], pela(&self.arg(x)));
                    self.linea(&l);
                }
                Inst::Si { c, si, no } => {
                    let c = self.arg(c);
                    let (c, si, no) = if si.is_empty() { (format!("!{c}"), no, si) } else { (c, si, no) };
                    self.linea(&format!("if ({}) {{", pela(&c)));
                    self.dentro(si);
                    if !no.is_empty() {
                        self.linea("} else {");
                        self.dentro(no);
                    }
                    self.linea("}");
                }
                Inst::Para { i, desde, hasta, cuerpo } => {
                    let (d, h) = (self.arg(desde), self.arg(hasta));
                    let n = self.nuevo_nombre(*i, 'j');
                    let l = self.i.para(&n, &self.tipos[*i as usize], &d, &h);
                    self.linea(&format!("{l} {{"));
                    self.dentro(cuerpo);
                    self.linea("}");
                }
                Inst::Rompe { c } => {
                    let l = format!("if ({}) {{ break; }}", pela(&self.arg(c)));
                    self.linea(&l);
                }
                Inst::LeeGrupo { v, i } => {
                    let x = self.i.grupo(&self.arg(i));
                    self.fija(*v, &x);
                }
                Inst::PonGrupo { i, x } => {
                    let l = format!("{} = {};", self.i.grupo(&self.arg(i)), self.arg(x));
                    self.linea(&l);
                }
                Inst::Barrera => {
                    let l = self.i.barrera();
                    self.linea(&l);
                }
                Inst::Junta { v, x, op } => {
                    let x = self.i.junta(&self.arg(x), *op);
                    self.fija(*v, &x);
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Uso {
    /// Definido en este bloque y sin usar todavía.
    En(u32),
    Una,
    Mas,
}

fn cuenta(b: &[Inst], ultimo: &mut u32, usos: &mut HashMap<V, Uso>) {
    *ultimo += 1;
    let yo = *ultimo;
    for i in b {
        // El final de un bucle se vuelve a mirar en cada vuelta: mejor con su nombre.
        let bucle = matches!(i, Inst::Para { .. });
        for a in args(i) {
            if let Arg::V(v) = a
                && let Some(u) = usos.get_mut(v)
            {
                *u = if *u == Uso::En(yo) && !bucle { Uso::Una } else { Uso::Mas };
            }
        }
        match i {
            Inst::Haz { v, .. } => {
                usos.insert(*v, Uso::En(yo));
            }
            Inst::Si { si, no, .. } => {
                cuenta(si, ultimo, usos);
                cuenta(no, ultimo, usos);
            }
            Inst::Para { cuerpo, .. } => cuenta(cuerpo, ultimo, usos),
            _ => {}
        }
    }
}

/// Todas las funciones de apoyo que hacen falta, cada una detrás de las que llama.
pub(crate) fn ayudas(f: &'static Ficha, usadas: &BTreeSet<Ayuda>) -> Vec<Funcion> {
    fn pon(f: &'static Ficha, a: Ayuda, hechas: &mut BTreeSet<Ayuda>, r: &mut Vec<Funcion>) {
        if hechas.insert(a) {
            let g = a.funcion(f, false);
            for b in llamadas(&g.cuerpo) {
                pon(f, b, hechas, r);
            }
            r.push(g);
        }
    }
    let (mut hechas, mut r) = (BTreeSet::new(), vec![]);
    for a in usadas {
        pon(f, *a, &mut hechas, &mut r);
    }
    r
}

pub(crate) fn llamadas(b: &[Inst]) -> BTreeSet<Ayuda> {
    fn mira(b: &[Inst], r: &mut BTreeSet<Ayuda>) {
        for i in b {
            match i {
                Inst::Haz { op: Op::Llama(a), .. } => {
                    r.insert(*a);
                }
                Inst::Si { si, no, .. } => {
                    mira(si, r);
                    mira(no, r);
                }
                Inst::Para { cuerpo, .. } => mira(cuerpo, r),
                _ => {}
            }
        }
    }
    let mut r = BTreeSet::new();
    mira(b, &mut r);
    r
}
