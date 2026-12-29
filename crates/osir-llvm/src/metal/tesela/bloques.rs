//! Un producto con `mma(blocks)`: una cadena por salida y teselas de 32 × 32 enteras en registros.
//!
//! Con `mma(auto)` cada salida lleva ocho cadenas, que hacen ocho grupos SIMD y luego se juntan en la memoria del grupo.
//! Con un `fold` largo sale bien; con uno de 64 a 600 vueltas, juntarlas cuesta más que las cuentas. Aquí un solo grupo SIMD
//! recorre el `fold` entero, de ocho en ocho vueltas, y tiene en registros los 4 × 4 bloques de 8 × 8 de su tesela.
//!
//! También entran las convoluciones, con sus divisiones para saber la fila y la columna y sus bordes: hechas en cada elemento
//! cuestan más que multiplicar. [`Valor`] parte cada entero del cuerpo en `fila + base + paso·v`:
//!
//! - `fila` solo depende de la fila de la tesela. Se calcula una vez, antes del bucle. Da igual que la tesela pase de una línea de
//!   la imagen a otra.
//! - `base` es lo mismo en las ocho vueltas del bloque. Se calcula una vez por bloque; ahí van las divisiones de la vuelta.
//! - `paso` es lo que avanza cada una de esas ocho vueltas `v`.
//!
//! Lo que no se puede partir así (una comparación con el borde, un `select`) se hace en cada elemento con esas tres partes.
//! Un índice fuera de su tabla no se lee: se apunta el mayor de todos y, si se pasa, la tesela se repite elemento a elemento, que es
//! quien atrapa.

use super::matrices::{Factor, Producto, Suma, es_temporal};
use super::*;

/// Lado de la tesela, en salidas.
pub(super) const LADO: u32 = 32;
const BLOQUES: u32 = LADO / 8;
const SIN_DESENROLLAR: &str = "#pragma clang loop unroll(disable)";

/// Un número escrito o una expresión de fuera del bucle.
#[derive(Clone, PartialEq, Eq)]
enum Fijo {
    Num(u64),
    De(String),
}

/// Un valor en las filas de la tesela y las ocho vueltas de un bloque.
#[derive(Clone)]
enum Valor {
    /// `fila + base + paso·v`, módulo 2^`bits`.
    Entero {
        bits: u32,
        /// Uno por cada fila que lleva el hilo, ya calculados fuera del bucle.
        fila: Option<Vec<String>>,
        base: Fijo,
        /// `base` no cambia en todo el `fold`.
        fuera: bool,
        paso: Fijo,
        /// `base` es múltiplo de este número (0: es cero).
        multiplo: u64,
        /// En todo el `fold`, `fila + a + b·k`.
        recta: Option<(Fijo, Fijo)>,
    },
    /// El mismo en todo el bloque.
    Logico(String),
}

/// Lo que se va sabiendo de un factor.
struct Bloque<'a> {
    /// Los valores de antes del `fold`, en cada una de las filas que lleva el hilo.
    filas: &'a [Elemento],
    valores: HashMap<String, Valor>,
}

/// Las líneas de antes del bucle, que se siguen escribiendo desde dentro.
struct Fuera {
    lineas: Vec<String>,
    vistos: Option<HashMap<(String, String), String>>,
    /// Lo que tiene que cumplirse para entrar en el bucle.
    si: Vec<String>,
}

fn mcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { mcd(b, a % b) }
}

fn ty_de(bits: u32) -> &'static str {
    if bits == 64 { "ulong" } else { "uint" }
}

fn tipo_de(bits: u32) -> TypeExpr {
    TypeExpr::Int { signed: false, width: if bits == 64 { IntWidth::W64 } else { IntWidth::W32 }, sem: IntSem::Wrap }
}

fn recorta(v: u64, bits: u32) -> u64 {
    if bits == 64 { v } else { v & 0xffff_ffff }
}

impl Fijo {
    fn cero(&self) -> bool {
        *self == Fijo::Num(0)
    }

    fn texto(&self, bits: u32) -> String {
        match self {
            Fijo::Num(v) if bits == 64 => format!("{v}ul"),
            Fijo::Num(v) => format!("{}u", recorta(*v, bits)),
            Fijo::De(e) => e.clone(),
        }
    }
}

/// El entero que escribe un literal.
fn literal(e: &Expr) -> Option<u64> {
    match e {
        Expr::Lit(Literal::UInt(v), _) => Some(*v),
        _ => None,
    }
}

impl Valor {
    fn numero(v: u64, bits: u32) -> Valor {
        let v = recorta(v, bits);
        Valor::Entero { bits, fila: None, base: Fijo::Num(v), fuera: true, paso: Fijo::Num(0), multiplo: v, recta: Some((Fijo::Num(v), Fijo::Num(0))) }
    }

    /// El valor en la fila número `i` del hilo y la vuelta `v` del bloque.
    fn en(&self, i: usize, v: &str) -> (String, TypeExpr) {
        match self {
            Valor::Logico(e) => (e.clone(), TypeExpr::Bool),
            Valor::Entero { bits, fila, base, paso, .. } => {
                let mut suma: Vec<String> = fila.iter().map(|f| f[i].clone()).collect();
                if !base.cero() {
                    suma.push(base.texto(*bits));
                }
                match paso {
                    Fijo::Num(0) => {}
                    Fijo::Num(1) => suma.push(v.to_string()),
                    p => suma.push(format!("{} * {v}", p.texto(*bits))),
                }
                let e = match suma.as_slice() {
                    [] => Fijo::Num(0).texto(*bits),
                    [uno] => uno.clone(),
                    _ => format!("({})", suma.join(" + ")),
                };
                (e, tipo_de(*bits))
            }
        }
    }
}

impl KernelBuilder<'_> {
    /// Escribe `e` antes del bucle y da su temporal.
    fn tmp_fuera(&mut self, fuera: &mut Fuera, ty: &str, e: String) -> String {
        std::mem::swap(&mut self.lines, &mut fuera.lineas);
        std::mem::swap(&mut self.vistos, &mut fuera.vistos);
        let v = self.tmp(ty, e);
        std::mem::swap(&mut self.vistos, &mut fuera.vistos);
        std::mem::swap(&mut self.lines, &mut fuera.lineas);
        v
    }

    /// `a op b`, dentro del bucle o fuera.
    fn cuenta(&mut self, fuera: &mut Fuera, (a, b): (&Fijo, &Fijo), op: char, bits: u32, de_fuera: bool) -> Fijo {
        match (a, op, b) {
            (Fijo::Num(x), _, Fijo::Num(y)) => {
                return Fijo::Num(recorta(
                    match op {
                        '+' => x.wrapping_add(*y),
                        '-' => x.wrapping_sub(*y),
                        _ => x.wrapping_mul(*y),
                    },
                    bits,
                ));
            }
            (Fijo::Num(0), '+', x) | (x, '+' | '-', Fijo::Num(0)) | (Fijo::Num(1), '*', x) | (x, '*', Fijo::Num(1)) => return x.clone(),
            (Fijo::Num(0), '*', _) | (_, '*', Fijo::Num(0)) => return Fijo::Num(0),
            _ => {}
        }
        let e = format!("({} {op} {})", a.texto(bits), b.texto(bits));
        Fijo::De(if de_fuera { self.tmp_fuera(fuera, ty_de(bits), e) } else { self.tmp(ty_de(bits), e) })
    }

    fn en_bloque(&mut self, e: &Expr, b: &Bloque, bits: u32) -> Option<Valor> {
        if let Some(v) = literal(e) {
            return Some(Valor::numero(v, bits));
        }
        let Expr::Var(n) = e else { return None };
        if let Some(v) = b.valores.get(n) {
            return Some(v.clone());
        }
        let (vs, t): (Vec<String>, TypeExpr) = match b.filas[0].locals.get(n) {
            Some((_, t)) => (b.filas.iter().map(|f| f.locals[n].0.clone()).collect(), t.clone()),
            // De fuera del bucle; un nombre del cuerpo que no se conoce no se puede leer aquí.
            None if self.outer.contains_key(n) => {
                let (v, t) = self.expr(e, None).ok()?;
                (vec![v], t)
            }
            None => return None,
        };
        let TypeExpr::Int { signed: false, width, .. } = t else { return None };
        let bits = int_bits(width);
        if !matches!(bits, 32 | 64) {
            return None;
        }
        let nada = Fijo::Num(0);
        Some(if vs.iter().all(|v| *v == vs[0]) {
            let v = Fijo::De(vs[0].clone());
            Valor::Entero { bits, fila: None, base: v.clone(), fuera: true, paso: nada.clone(), multiplo: 1, recta: Some((v, nada)) }
        } else {
            Valor::Entero { bits, fila: Some(vs), base: nada.clone(), fuera: true, paso: nada.clone(), multiplo: 0, recta: Some((nada.clone(), nada)) }
        })
    }

    /// El valor de un nodo de enteros o lógico, o `None` si no se puede partir en fila y vuelta.
    fn nodo_en_bloque(&mut self, kind: &NodeKind, b: &Bloque, fuera: &mut Fuera) -> Option<Valor> {
        match kind {
            NodeKind::PrimOp { name, args, .. } if name == "select" => {
                let [cond, si, no] = args.as_slice() else { return None };
                let Valor::Logico(c) = self.en_bloque(cond, b, 32)? else { return None };
                let ancho = [si, no].into_iter().any(|e| matches!(self.en_bloque(e, b, 32), Some(Valor::Entero { bits: 64, .. })));
                let bits = if ancho { 64 } else { 32 };
                match (self.en_bloque(si, b, bits)?, self.en_bloque(no, b, bits)?) {
                    (Valor::Logico(x), Valor::Logico(y)) => Some(Valor::Logico(self.tmp("bool", format!("({c} ? {x} : {y})")))),
                    (Valor::Entero { bits: b1, fila: None, base: x, paso: p, multiplo: mx, .. }, Valor::Entero { bits: b2, fila: None, base: y, paso: q, multiplo: my, .. })
                        if b1 == b2 && p == q =>
                    {
                        let base = Fijo::De(self.tmp(ty_de(b1), format!("({c} ? {} : {})", x.texto(b1), y.texto(b1))));
                        Some(Valor::Entero { bits: b1, fila: None, base, fuera: false, paso: p, multiplo: mcd(mx, my), recta: None })
                    }
                    _ => None,
                }
            }
            NodeKind::PrimOp { name, args, sem } => {
                let (ty, op) = name.split_once('.')?;
                if ty == "bool" {
                    let v = args
                        .iter()
                        .map(|e| match self.en_bloque(e, b, 32) {
                            Some(Valor::Logico(v)) => Some(v),
                            _ => None,
                        })
                        .collect::<Option<Vec<_>>>()?;
                    let t = match (op, v.as_slice()) {
                        ("and", [x, y]) => format!("({x} && {y})"),
                        ("or", [x, y]) => format!("({x} || {y})"),
                        ("not", [x]) => format!("(!{x})"),
                        _ => return None,
                    };
                    return Some(Valor::Logico(self.tmp("bool", t)));
                }
                let bits = match ty {
                    "u32" => 32,
                    "u64" => 64,
                    _ => return None,
                };
                // Sin vuelta (`wrap`) hay desbordamientos que comprobar en cada elemento.
                if matches!(sem, Some(OpSem::Int(s)) if *s != IntSem::Wrap) {
                    return None;
                }
                let [x, y] = args.as_slice() else { return None };
                self.primop_en_bloque(op, (x, y), bits, b, fuera)
            }
            _ => None,
        }
    }

    fn primop_en_bloque(&mut self, op: &str, (x, y): (&Expr, &Expr), bits: u32, b: &Bloque, fuera: &mut Fuera) -> Option<Valor> {
        // Los índices de una potencia de dos llegan escritos con desplazamientos y máscaras.
        let (op, vy) = match (op, literal(y)) {
            ("shl", Some(n)) if n < u64::from(bits) => ("mul", Valor::numero(1 << n, bits)),
            ("shr", Some(n)) if n < u64::from(bits) => ("div", Valor::numero(1 << n, bits)),
            ("and", Some(m)) if m < u64::from(u32::MAX) && (m + 1).is_power_of_two() => ("rem", Valor::numero(m + 1, bits)),
            _ => (op, self.en_bloque(y, b, bits)?),
        };
        let (
            Valor::Entero { bits: b1, fila: fx, base: bx, fuera: ox, paso: px, multiplo: mx, recta: rx },
            Valor::Entero { bits: b2, fila: fy, base: by, fuera: oy, paso: py, multiplo: my, recta: ry },
        ) = (self.en_bloque(x, b, bits)?, vy)
        else {
            return None;
        };
        if b1 != bits || b2 != bits {
            return None;
        }
        let c = ty_de(bits);
        match op {
            "add" | "sub" => {
                let s = if op == "add" { '+' } else { '-' };
                let fila = match (fx, fy) {
                    (None, None) => None,
                    (Some(a), None) => Some(a),
                    (None, Some(d)) if s == '+' => Some(d),
                    (a, Some(d)) => Some(
                        d.iter()
                            .enumerate()
                            .map(|(i, d)| self.tmp_fuera(fuera, c, a.as_ref().map_or(format!("(0u - {d})"), |a| format!("({} {s} {d})", a[i]))))
                            .collect(),
                    ),
                };
                let base = self.cuenta(fuera, (&bx, &by), s, bits, ox && oy);
                let paso = self.cuenta(fuera, (&px, &py), s, bits, true);
                let recta = match (rx, ry) {
                    (Some((a, p)), Some((d, q))) => Some((self.cuenta(fuera, (&a, &d), s, bits, true), self.cuenta(fuera, (&p, &q), s, bits, true))),
                    _ => None,
                };
                Some(Valor::Entero { bits, fila, base, fuera: ox && oy, paso, multiplo: mcd(mx, my), recta })
            }
            "mul" => {
                // Uno de los dos, el mismo en todo el `fold`.
                let fijo = |f: &Option<Vec<String>>, p: &Fijo, o: bool| f.is_none() && p.cero() && o;
                let (f, v, o, p, m, r, k, mk) = if fijo(&fy, &py, oy) {
                    (fx, bx, ox, px, mx, rx, by, my)
                } else if fijo(&fx, &px, ox) {
                    (fy, by, oy, py, my, ry, bx, mx)
                } else {
                    return None;
                };
                let fila = f.map(|f| f.iter().map(|a| self.tmp_fuera(fuera, c, format!("({a} * {})", k.texto(bits)))).collect());
                let base = self.cuenta(fuera, (&v, &k), '*', bits, o);
                let paso = self.cuenta(fuera, (&p, &k), '*', bits, true);
                let recta = r.map(|(a, q)| (self.cuenta(fuera, (&a, &k), '*', bits, true), self.cuenta(fuera, (&q, &k), '*', bits, true)));
                let multiplo = if m == 0 { 0 } else { m.checked_mul(mk).filter(|m| *m <= 1 << 31).unwrap_or(1) };
                Some(Valor::Entero { bits, fila, base, fuera: o, paso, multiplo, recta })
            }
            "div" | "rem" => {
                let (None, None, Fijo::Num(d @ 1..), Fijo::Num(paso)) = (&fx, &fy, &by, &px) else { return None };
                // El resto de la base es múltiplo de `g`: si las ocho vueltas avanzan menos, ninguna pasa del divisor.
                let g = mcd(mx, *d);
                if paso.checked_mul(7).is_none_or(|a| a >= g) {
                    return None;
                }
                let texto = bx.texto(bits);
                let (base, paso, multiplo) = if op == "div" {
                    (format!("({texto} / {})", by.texto(bits)), 0, if mx % d == 0 { mx / d } else { 1 })
                } else {
                    (format!("({texto} % {})", by.texto(bits)), *paso, g)
                };
                let base = Fijo::De(if ox { self.tmp_fuera(fuera, c, base) } else { self.tmp(c, base) });
                Some(Valor::Entero { bits, fila: None, base, fuera: ox, paso: Fijo::Num(paso), multiplo, recta: None })
            }
            "lt" | "le" | "gt" | "ge" | "eq" | "ne" if fx.is_none() && fy.is_none() && px.cero() && py.cero() => {
                let signo = match op {
                    "lt" => "<",
                    "le" => "<=",
                    "gt" => ">",
                    "ge" => ">=",
                    "eq" => "==",
                    _ => "!=",
                };
                Some(Valor::Logico(self.tmp("bool", format!("({} {signo} {})", bx.texto(bits), by.texto(bits)))))
            }
            _ => None,
        }
    }

    /// Los valores de los nodos de un factor en el bloque que empieza en `osir_b`, y los nodos que quedan para cada elemento.
    fn valores_en_bloque<'a>(&mut self, factor: &Factor, filas: &'a [Elemento], (kv, bits): (&str, u32), fuera: &mut Fuera) -> (Bloque<'a>, Vec<NodeId>) {
        let uno = Fijo::Num(1);
        let base = Fijo::De(if bits == 64 { "(ulong)osir_b".into() } else { "osir_b".into() });
        let vuelta = Valor::Entero { bits, fila: None, base, fuera: false, paso: uno.clone(), multiplo: 8, recta: Some((Fijo::Num(0), uno)) };
        let mut b = Bloque { filas, valores: HashMap::from([(kv.to_string(), vuelta)]) };
        let mut quedan = Vec::new();
        for nid in &factor.nodos {
            let node = self.m.node(*nid);
            let valor = match node.bindings.as_slice() {
                [_] => self.nodo_en_bloque(&node.kind, &b, fuera),
                _ => None,
            };
            match valor {
                Some(v) => {
                    b.valores.insert(node.bindings[0].clone(), v);
                }
                None => quedan.push(*nid),
            }
        }
        (b, quedan)
    }

    /// Las lecturas de un factor cuyo índice es una recta en todo el `fold` se comprueban antes del bucle: `(tabla, índice)`.
    fn lecturas_rectas(&mut self, factor: &Factor, b: &Bloque, fuera: &mut Fuera) -> Option<Vec<(String, String)>> {
        let mut exprs: Vec<&Expr> = vec![&factor.valor];
        for n in &factor.nodos {
            exprs.extend(operandos(&self.m.node(*n).kind).unwrap_or_default());
        }
        let mut rectas = Vec::new();
        for e in exprs {
            let Expr::Index(s, i) = e else { continue };
            let (Expr::Var(slice), Expr::Var(indice)) = (s.as_ref(), i.as_ref()) else { continue };
            let Some(Valor::Entero { bits, fila, recta: Some((a, p)), .. }) = self.en_bloque(i, b, 64) else { continue };
            let (buf, _) = self.read_slice(slice).ok()?;
            if self.fe3(slice) || self.atomic_slices.contains_key(&buf) {
                return None;
            }
            let (a, p) = (a.texto(bits), p.texto(bits));
            let suma = |f: &str| format!("(ulong)({f}) + (ulong)({a}) + (ulong)({p}) * (ulong)(osir_kk - 1u)");
            for f in fila.unwrap_or_else(|| vec!["0u".into()]) {
                if bits == 64 {
                    fuera.si.push(format!("max(ulong({f}), ulong({a})) < 4611686018427387904ul && ulong({p}) < 2147483648ul"));
                } else {
                    fuera.si.push(format!("{} <= 4294967295ul", suma(&f)));
                }
                fuera.si.push(format!("{} < {buf}_len", suma(&f)));
            }
            rectas.push((slice.clone(), indice.clone()));
        }
        Some(rectas)
    }

    /// Un factor en la fila número `i` del hilo y la vuelta `v` del bloque: el temporal.
    fn factor_en_bloque(&mut self, region: RegionId, factor: &Factor, b: &Bloque, quedan: &[NodeId], rectas: &[(String, String)], (i, v): (usize, &str)) -> Option<String> {
        self.locals.clone_from(&b.filas[i].locals);
        self.locals.extend(b.valores.iter().map(|(n, x)| (n.clone(), x.en(i, v))));
        self.preleidos.clear();
        for (slice, indice) in rectas {
            let (e, _) = self.en_bloque(&Expr::Var(indice.clone()), b, 64)?.en(i, v);
            let (buf, elem) = self.read_slice(slice).ok()?;
            let et = self.ty(&elem).ok()?;
            let x = self.tmp(&et, format!("{buf}[{e}]"));
            self.entra(&x, &elem);
            self.preleidos.insert((slice.clone(), e), (x, elem));
        }
        let x = self.nodos(region, quedan).and_then(|()| self.expr(&factor.valor, None));
        self.preleidos.clear();
        let (x, t) = x.ok()?;
        is_f32(&t).then_some(())?;
        // Un temporal propio: lo mira [`granos`].
        Some(if es_temporal(&x) { x } else { self.tmp("float", x) })
    }

    /// Una salida suelta con todas las comprobaciones: una sola cadena, en el orden del `fold`.
    pub(super) fn salida_en_cadena(&mut self, f: &Forma, p: &Producto, idx_var: &str, body: RegionId, out_ty: &TypeExpr) -> Option<()> {
        self.locals = HashMap::from([(idx_var.to_string(), ("idx".to_string(), TypeExpr::u64_wrap()))]);
        let antes: Vec<NodeId> = self.m.region(body).nodes.iter().copied().filter(|n| *n != p.fold && !f.despues.contains(n)).collect();
        self.nodos(body, &antes).ok()?;
        let el = Elemento { celda: Celda::default(), locals: self.locals.clone(), e: String::new() };
        let s = self.suma(p.fold)?;
        let (it, d, a) = (self.ty(&s.indice).ok()?, self.fresh(), self.fresh());
        self.push(format!("float {a} = 0.0f;"));
        self.push(format!("for ({it} {d} = 0; {d} < {}; ++{d}) {{", s.fin));
        self.depth += 1;
        let w = self.factor(p.fold, &p.peso, &el, &d, &s)?;
        let x = self.factor(p.fold, &p.entrada, &el, &d, &s)?;
        let mas = self.f32_call("fma", &[&w, &x, &a]);
        self.push(format!("{a} = {mas};"));
        self.depth -= 1;
        self.push("}");
        let total = self.reduce_step(ReduceOp::Add, &s.ty, &s.inicial, &a).ok()?;
        let total = self.tmp("float", total);
        let y = self.resultado(f, p.fold, &el, (total, &s.ty), body, out_ty)?;
        self.push(format!("out_buf[gid] = {y};"));
        Some(())
    }

    /// Las ocho vueltas desde `osir_b` o, en la última, las `osir_resto` que quedan. Da los temporales de pesos y de entrada.
    fn ocho_vueltas(&mut self, p: &Producto, s: &Suma, (ew, ex): (&[Elemento], &[Elemento]), resto: bool, fuera: &mut Fuera) -> Option<(Vec<String>, Vec<String>)> {
        let NodeKind::Fold { idx_var: kv, body: region, .. } = self.m.node(p.fold).kind.clone() else { return None };
        let bits = if self.ty(&s.indice).ok()? == "ulong" { 64 } else { 32 };
        // Pasadas las que quedan, se repite la última y no cuenta.
        let vuelta = |v: &str| if resto { format!("min({v}, osir_resto - 1u)") } else { v.to_string() };
        let cuenta = |x: &str, v: &str| if resto { format!("{v} < osir_resto ? {x} : 0.0f") } else { x.to_string() };
        let (mut ws, mut xs) = (Vec::new(), Vec::new());
        let (bx, qx) = self.valores_en_bloque(&p.entrada, ex, (&kv, bits), fuera);
        let rx = self.lecturas_rectas(&p.entrada, &bx, fuera)?;
        self.push(format!("simdgroup_float8x8 osir_x[{BLOQUES}];"));
        // La entrada: cada hilo, dos filas seguidas de la vuelta `osir_fm`.
        for i in 0..ex.len() {
            let x = self.factor_en_bloque(region, &p.entrada, &bx, &qx, &rx, (i, &vuelta("osir_fm")))?;
            self.push(format!("osir_x[{}].thread_elements()[{}] = {};", i / 2, i % 2, cuenta(&x, "osir_fm")));
            xs.push(x);
        }
        // Los pesos: cada hilo, dos vueltas seguidas de la fila `osir_fm`.
        let (bw, qw) = self.valores_en_bloque(&p.peso, ew, (&kv, bits), fuera);
        let rw = self.lecturas_rectas(&p.peso, &bw, fuera)?;
        for i in 0..ew.len() {
            self.push("{");
            self.depth += 1;
            let vistos = self.vistos.clone();
            self.push("simdgroup_float8x8 osir_w;");
            for (j, v) in ["osir_fn", "(osir_fn + 1u)"].into_iter().enumerate() {
                let w = self.factor_en_bloque(region, &p.peso, &bw, &qw, &rw, (i, &vuelta(v)))?;
                self.push(format!("osir_w.thread_elements()[{j}] = {};", cuenta(&w, v)));
                ws.push(w);
            }
            for j in 0..BLOQUES {
                self.push(format!("simdgroup_multiply_accumulate(osir_c[{i}][{j}], osir_w, osir_x[{j}], osir_c[{i}][{j}]);"));
            }
            self.vistos = vistos;
            self.depth -= 1;
            self.push("}");
        }
        Some((ws, xs))
    }

    /// Una tesela de 32 × 32. Da los temporales de pesos y de entrada, para [`granos`].
    pub(super) fn tesela_en_registros(&mut self, f: &Forma, p: &Producto, idx_var: &str, body: RegionId, out_ty: &TypeExpr) -> Option<(Vec<String>, Vec<String>)> {
        self.topes = Some(Default::default());
        let principio = self.lines.len();
        self.locals.clear();
        // Lo que solo cambia con la fila, una vez por tesela.
        let mut ew = Vec::new();
        for i in 0..BLOQUES {
            let o = self.fila_hasta("osir_o0", &format!("(ulong)({}u + osir_fm)", i * 8), false);
            ew.push(self.de_la_salida(f, (&o, "osir_ta"), idx_var, body)?);
        }
        let mut ex = Vec::new();
        for i in 0..2 * BLOQUES {
            let t = self.fila_hasta("osir_t0", &format!("(ulong)({}u + osir_fn)", i / 2 * 8 + i % 2), true);
            ex.push(self.de_la_salida(f, ("osir_oa", &t), idx_var, body)?);
        }
        self.locals.clone_from(&ex[0].locals);
        let s = self.suma(p.fold)?;
        self.push(format!("const uint osir_kk = (uint)({});", s.fin));
        let si = vec!["osir_layout_ok".into(), format!("(ulong)({0}) != 0ul && (ulong)({0}) <= 2147483647ul", s.fin)];
        let mut fuera = Fuera { lineas: std::mem::take(&mut self.lines), vistos: self.vistos.clone(), si };
        let dentro = self.vistos.clone();
        self.depth += 1;
        self.push(format!("simdgroup_float8x8 osir_c[{BLOQUES}][{BLOQUES}];"));
        self.push(format!("for (uint osir_i = 0u; osir_i < {BLOQUES}u; ++osir_i) for (uint osir_j = 0u; osir_j < {BLOQUES}u; ++osir_j) osir_c[osir_i][osir_j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"));
        self.push("uint osir_b = 0u;");
        self.push("for (; osir_b + 8u <= osir_kk; osir_b += 8u) {");
        self.depth += 1;
        let (mut ws, mut xs) = self.ocho_vueltas(p, &s, (&ew, &ex), false, &mut fuera)?;
        self.depth -= 1;
        self.push("}");
        self.vistos.clone_from(&dentro);
        let NodeKind::Fold { end, .. } = &self.m.node(p.fold).kind else { return None };
        if literal(end).is_none_or(|k| k % 8 != 0) {
            self.push("if (osir_b < osir_kk) {");
            self.depth += 1;
            self.push("const uint osir_resto = osir_kk - osir_b;");
            let (w, x) = self.ocho_vueltas(p, &s, (&ew, &ex), true, &mut fuera)?;
            ws.extend(w);
            xs.extend(x);
            self.depth -= 1;
            self.push("}");
            self.vistos.clone_from(&dentro);
        }
        // Lo que va detrás del producto, y a la salida. Las sumas pasan a una tabla y esto va en un bucle de verdad: desenrollado, Metal
        // mezcla las comprobaciones de los 32 elementos, no le caben en registros y tarda veinte veces más.
        self.push(format!("float osir_r[{}];", LADO));
        self.push(format!("for (uint osir_i = 0u; osir_i < {BLOQUES}u; ++osir_i) for (uint osir_j = 0u; osir_j < {BLOQUES}u; ++osir_j) for (uint osir_q = 0u; osir_q < 2u; ++osir_q) osir_r[(osir_i * {BLOQUES}u + osir_j) * 2u + osir_q] = osir_c[osir_i][osir_j].thread_elements()[osir_q];"));
        self.push(SIN_DESENROLLAR);
        self.push(format!("for (uint osir_j = 0u; osir_j < {BLOQUES}u; ++osir_j) {{"));
        self.depth += 1;
        let filas: Vec<String> = (0..2).map(|q| self.fila_hasta("osir_t0", &format!("(ulong)(osir_j * 8u + osir_fn + {q}u)"), true)).collect();
        self.push(SIN_DESENROLLAR);
        self.push(format!("for (uint osir_i = 0u; osir_i < {BLOQUES}u; ++osir_i) {{"));
        self.depth += 1;
        let o = self.fila_hasta("osir_o0", "(ulong)(osir_i * 8u + osir_fm)", false);
        for (q, t) in filas.iter().enumerate() {
            let el = self.de_la_salida(f, (&o, t), idx_var, body)?;
            let total = self.reduce_step(ReduceOp::Add, &s.ty, &s.inicial, &format!("osir_r[(osir_i * {BLOQUES}u + osir_j) * 2u + {q}u]")).ok()?;
            let total = self.tmp("float", total);
            let y = self.resultado(f, p.fold, &el, (total, &s.ty), body, out_ty)?;
            self.push(format!(
                "if (osir_o0 + (ulong)(osir_i * 8u + osir_fm) < osir_ob && osir_t0 + (ulong)(osir_j * 8u + osir_fn + {q}u) <= osir_tb) out_buf[(uint)({} - osir_lo)] = {y};",
                el.e
            ));
        }
        for _ in 0..2 {
            self.depth -= 1;
            self.push("}");
        }
        self.vistos = dentro;
        let topes = self.topes.take()?;
        for b in &topes {
            self.push(format!("sub |= uint(osir_tope_{b} > osir_fin_{b});"));
            fuera.lineas.insert(principio, format!("\t\t\tuint osir_tope_{b} = 0u; const uint osir_fin_{b} = (uint)(min({b}_len, 4294967296ul) - 1ul);"));
            fuera.si.push(format!("{b}_len != 0ul"));
        }
        self.push("osir_hecho = true;");
        self.depth -= 1;
        self.push("}");
        let bucle = std::mem::replace(&mut self.lines, fuera.lineas);
        let mut si: Vec<String> = Vec::new();
        for c in fuera.si {
            if !si.contains(&c) {
                si.push(c);
            }
        }
        self.push(format!("if (simd_all({})) {{", si.join(" && ")));
        self.lines.extend(bucle);
        Some((ws, xs))
    }
}
