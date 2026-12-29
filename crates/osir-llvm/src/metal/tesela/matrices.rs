//! Un producto de matrices con `mma(…)` en la GPU de Apple.
//!
//! Desde unas 9 filas de entrada, lo más rápido son sus instrucciones para matrices de 8 × 8
//! (`simdgroup_matrix`). Cada una suma sus ocho productos en cadena, con una `fma` por producto a partir
//! del valor que ya había: `fma(a7, b7, … fma(a0, b0, c))`. Las teselas de [`super`] reparten cada suma en
//! 32 cadenas, una por hilo, y así solo caben ocho columnas en cada una.
//!
//! Aquí cada salida lleva ocho cadenas. La vuelta `p` del `fold` va a la cadena `(p / 32) % 8`, y dentro
//! de ella en orden. Las ocho se suman de dos en dos: `((c0 + c4) + (c2 + c6)) + ((c1 + c5) + (c3 + c7))`.
//! Ese orden vale para todas las formas:
//!
//! - Con pocas filas de entrada, ocho hilos por salida ([`Filas::Cadenas`]). Cada hilo lee 32 vueltas
//!   seguidas, y con pesos de 4 bits los ocho juntos leen 128 bytes de un tirón.
//! - Con muchas, varios grupos SIMD abren juntos los pesos y la entrada en su memoria y los multiplican con
//!   las matrices ([`Filas::Matrices`]).
//! - Lo que no cabe en una tesela, o tiene algún número demasiado pequeño, elemento a elemento.
//!
//! Una fila da los mismos bits vaya sola o con otras cien.
//!
//! Apple no documenta en qué orden suman sus matrices. Está comprobado en el M4 con
//! `benchmarks/ejecutor/metal/orden_matrices.m`. Con otro orden, el resultado seguiría dentro de lo que
//! permite `reassoc`, pero podría cambiar según las filas que vayan juntas.

use super::*;

/// Cadenas de cada salida, y vueltas seguidas del `fold` que van a la misma.
const CADENAS: u32 = 8;
const TRAMO: u32 = 32;

/// Las formas de un producto. Cada una es un kernel, y todas dan los mismos bits.
pub(crate) const FORMAS: [Filas; 9] = [
    Filas::Cadenas { pesos: 2, entrada: 1 },
    Filas::Cadenas { pesos: 2, entrada: 2 },
    Filas::Cadenas { pesos: 2, entrada: 3 },
    Filas::Cadenas { pesos: 2, entrada: 4 },
    Filas::Matrices { pesos: 2, entrada: 1, ancho: 4, alto: 1 },
    Filas::Matrices { pesos: 2, entrada: 2, ancho: 4, alto: 1 },
    Filas::Matrices { pesos: 4, entrada: 2, ancho: 2, alto: 2 },
    Filas::Matrices { pesos: 4, entrada: 2, ancho: 4, alto: 2 },
    Filas::Matrices { pesos: 4, entrada: 2, ancho: 2, alto: 4 },
];

/// Desde cuántas filas de entrada y de pesos se usa cada una de las [`FORMAS`]; vale la última que corresponda, y si no
/// corresponde ninguna, la primera. Medido en un M4 con las matrices de Qwen3.5-0.8B (docs/07 §5.259). Con pocas filas de
/// pesos, las matrices de 8 × 8 dan muy pocos grupos para ocupar la GPU. La forma de tres filas también gana con cinco y seis:
/// deja menos huecos que la de cuatro.
pub(crate) const DESDE: [(u32, u32, usize); 10] = [
    (2, 1, 1),
    (3, 1, 2),
    (4, 1, 3),
    (5, 1, 2),
    (7, 1, 3),
    (5, 3072, 4),
    (9, 1024, 5),
    (17, 1024, 6),
    (17, 3072, 7),
    (33, 512, 8),
];

/// Selección cuando las teselas cortas usan [`KernelBuilder::matrices_directas`] (por defecto).
/// La forma `32 × 16` en registros (`FORMAS[5]`) mantiene alta ocupación y una sola pasada sobre `K`
/// hasta 48 filas para casi toda `N` (salvo `N ≥ 4096`/`6144` en 17..32 filas, donde ganan `32 × 32`
/// y `128 × 32`) y hasta 256 filas con `N < 1536` (1,02–1,85× frente a `64 × 64` en M4); a partir de
/// 49 filas con `N ≥ 1536`, o desde 257 filas con `N ≥ 512`, `64 × 64` (`FORMAS[8]`) aprovecha su
/// mayor reutilización de pesos.
pub(crate) const DESDE_CORTAS: [(u32, u32, usize); 12] = [
    (2, 1, 1),
    (3, 1, 2),
    (4, 1, 3),
    (5, 1, 2),
    (7, 1, 3),
    (5, 1, 4),
    (9, 64, 5),
    (17, 4096, 6),
    (17, 6144, 7),
    (33, 64, 5),
    (49, 1536, 8),
    (257, 512, 8),
];

/// El único `fold` de un cuerpo, que suma productos de un factor que solo cambia con `o` por otro que
/// solo cambia con `t`.
pub(super) struct Producto {
    pub(super) fold: NodeId,
    pub(super) peso: Factor,
    pub(super) entrada: Factor,
}

/// Un factor y los nodos del cuerpo del `fold` que hacen falta para calcularlo.
pub(super) struct Factor {
    pub(super) valor: Expr,
    pub(super) nodos: Vec<NodeId>,
}

pub(super) fn nombres(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::Var(v) => {
            out.insert(v.clone());
        }
        Expr::Lit(..) => {}
        Expr::Index(b, i) => {
            nombres(b, out);
            nombres(i, out);
        }
        Expr::Field(b, _) => nombres(b, out),
    }
}

fn factor(m: &Module, nodos: &[NodeId], valor: &Expr) -> Option<Factor> {
    let mut faltan = HashSet::new();
    nombres(valor, &mut faltan);
    let mut suyos = Vec::new();
    for nid in nodos.iter().rev() {
        let node = m.node(*nid);
        if node.bindings.iter().any(|b| faltan.contains(b)) {
            operandos(&node.kind)?.into_iter().for_each(|e| nombres(e, &mut faltan));
            suyos.push(*nid);
        }
    }
    suyos.reverse();
    Some(Factor { valor: valor.clone(), nodos: suyos })
}

/// Un `fold` que suma desde la vuelta 0, en `f32` y con permiso para cambiar el orden y juntar cada producto con la suma (`reassoc`
/// o `approx`).
pub(super) fn es_suma(kind: &NodeKind) -> Result<(), &'static str> {
    let NodeKind::Fold { op: ReduceOp::Add, acc_ty, start: Expr::Lit(Literal::UInt(0), _), .. } = kind else { return Err(NO_ES_SUMA) };
    if !is_f32(acc_ty) {
        return Err(NO_ES_SUMA);
    }
    if matches!(acc_ty, TypeExpr::Float { sem: FloatSem::Ieee754, .. }) || reduce_tree_ok(ReduceOp::Add, acc_ty).is_err() {
        return Err(EXACTA);
    }
    Ok(())
}

/// Los dos factores del producto que da el cuerpo de un `fold`.
pub(super) fn factores<'a>(m: &'a Module, reg: &'a Region) -> Result<(&'a Expr, &'a Expr), Motivo> {
    let [y] = terminator_exprs(&reg.term)[..] else { return Err(Motivo::suelto(NO_ES_PRODUCTO)) };
    let nid = reg.nodes.iter().copied().find(|n| matches!(y, Expr::Var(v) if m.node(*n).bindings[0] == *v)).ok_or(Motivo::suelto(NO_ES_PRODUCTO))?;
    let no = |que| Err(Motivo { que, nodo: Some(nid) });
    let NodeKind::PrimOp { name, sem: Some(OpSem::Float(sem)), args } = &m.node(nid).kind else { return no(NO_ES_PRODUCTO) };
    match args.as_slice() {
        [_, _] if name == "f32.mul" && *sem == FloatSem::Ieee754 => no(EXACTA),
        [a, b] if name == "f32.mul" => Ok((a, b)),
        _ => no(NO_ES_PRODUCTO),
    }
}

fn producto(m: &Module, f: &Forma, idx_var: &str) -> Result<Producto, Motivo> {
    let &[fold] = f.folds.as_slice() else { return Err(Motivo::suelto(VARIOS_FOLD)) };
    let no = |que| Motivo { que, nodo: Some(fold) };
    es_suma(&m.node(fold).kind).map_err(no)?;
    let NodeKind::Fold { idx_var: k, body, .. } = &m.node(fold).kind else { return Err(no(NO_ES_SUMA)) };
    let mut dep = HashMap::from([(idx_var.to_string(), Dep::de(DE_T | DE_O)), (k.clone(), Dep::de(DE_K))]);
    dep.extend(f.t.iter().map(|(v, _)| (v.clone(), Dep::de(DE_T))));
    dep.extend(f.o.iter().map(|(v, _)| (v.clone(), Dep::de(DE_O))));
    let reg = m.region(*body);
    for nid in f.antes.iter().chain(&reg.nodes) {
        let node = m.node(*nid);
        let no = Motivo { que: NO_CABE, nodo: Some(*nid) };
        let [b] = node.bindings.as_slice() else { return Err(no) };
        if !dep.contains_key(b) {
            let d = operandos(&node.kind).ok_or(no)?.into_iter().fold(Dep::default(), |d, e| d.mas(dep_expr(e, &dep)));
            dep.insert(b.clone(), d);
        }
    }
    let (a, b) = factores(m, reg).map_err(|f| f.o_en(fold))?;
    let de = |e| dep_expr(e, &dep).de & (DE_T | DE_O);
    let (peso, entrada) = match (de(a), de(b)) {
        (DE_O, DE_T) => (a, b),
        (DE_T, DE_O) => (b, a),
        _ => return Err(no("los factores del producto no son uno de la columna `e % n` de la salida y otro de la fila `e / n`")),
    };
    let factor = |e| factor(m, &reg.nodes, e).ok_or(no(NO_CABE));
    Ok(Producto { fold, peso: factor(peso)?, entrada: factor(entrada)? })
}

/// Los extremos y el valor inicial del `fold`, ya escritos.
pub(super) struct Suma {
    pub(super) fin: String,
    pub(super) inicial: String,
    pub(super) indice: TypeExpr,
    pub(super) ty: TypeExpr,
}

/// Comprueba qué elementos de una matriz de 8 × 8 lleva cada hilo, que Metal no lo promete.
const PROLOGO_BLOQUES: &str = "\tconst uint osir_fm = ((osir_lane / 4u) & 4u) | ((osir_lane / 2u) & 3u);\n\
     \tconst uint osir_fn = (((osir_lane / 4u) & 2u) << 1u) | ((osir_lane & 1u) << 1u);\n\
     \tosir_s[osir_lid] = float(osir_lid);\n\
     \tosir_s[osir_lid + 32u] = float(osir_lid + 32u);\n\
     \tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
     \tsimdgroup_float8x8 osir_check;\n\
     \tsimdgroup_load(osir_check, osir_s, 8);\n\
     \tconst bool osir_layout_ok = osir_check.thread_elements()[0] == float(8u * osir_fm + osir_fn) && osir_check.thread_elements()[1] == float(8u * osir_fm + osir_fn + 1u);\n";

const DESENROLLA: &str = "#pragma clang loop unroll(full)";

/// Con más líneas en una vuelta de [`KernelBuilder::tesela_de_cadenas`], sus 32 vueltas seguidas ya no caben en la caché de
/// instrucciones: con cuatro filas de entrada, un Q5_K tarda 158 µs en vez de 89 (M4). Se desenrollan de 16 en 16.
const VUELTA_LARGA: usize = 205;
/// Con vueltas densas de 1 o 2 filas de entrada que aún desenrollan de 32 en 32, construir el índice con `|` de bits disjuntos
/// permite a Clang/LLVM extraer las cargas y máscaras de cabecera del bloque fuera de las 32 vueltas (+11–48 % en Q5_K en M4).
const VUELTA_DENSA: usize = 190;

/// Con vueltas de a lo sumo tantas líneas en [`KernelBuilder::tesela_de_cadenas`], se emite una
/// cola para `osir_kk % TRAMO != 0` en el carril correspondiente y se evita caer a `salida_suelta`.
const VUELTA_COLA: usize = 80;

impl KernelBuilder<'_> {
    /// Los valores de la salida `(t, o)`: los nodos de antes del `fold`.
    pub(super) fn de_la_salida(&mut self, f: &Forma, (o, t): (&str, &str), idx_var: &str, body: RegionId) -> Option<Elemento> {
        let u64t = TypeExpr::u64_wrap();
        let e = self.tmp("ulong", format!("({t} * osir_n + {o})"));
        self.pon_cota(&e, "osir_lo".into(), "(osir_hi - 1ul)".into());
        self.locals = HashMap::from([(idx_var.to_string(), (e.clone(), u64t))]);
        for (var, v, lo, hi) in [(&f.t, t, "osir_ta", "osir_tb"), (&f.o, o, "osir_oa", "(osir_ob - 1ul)")] {
            if let Some((nombre, ty)) = var {
                let c = self.ty(ty).ok()?;
                let v = if c == "ulong" { v.to_string() } else { self.tmp(&c, format!("static_cast<{c}>({v})")) };
                // Cabe: `osir_ok` pide que toda la salida quepa en 32 bits.
                self.pon_cota(&v, lo.into(), hi.into());
                self.locals.insert(nombre.clone(), (v, ty.clone()));
            }
        }
        self.nodos(body, &f.antes).ok()?;
        Some(Elemento { celda: Celda::default(), locals: self.locals.clone(), e })
    }

    /// La fila de pesos o de entrada `mas` más allá de `ini`, sin pasar de la última.
    pub(super) fn fila_hasta(&mut self, ini: &str, mas: &str, de_t: bool) -> String {
        let (lo, hi) = if de_t { ("osir_ta", "osir_tb") } else { ("osir_oa", "(osir_ob - 1ul)") };
        let v = self.tmp("ulong", format!("min({ini} + {mas}, {hi})"));
        self.pon_cota(&v, lo.into(), hi.into());
        v
    }

    pub(super) fn suma(&mut self, fold: NodeId) -> Option<Suma> {
        let NodeKind::Fold { acc_ty, end, init, .. } = &self.m.node(fold).kind.clone() else { return None };
        let (fin, indice) = self.expr(end, Some(&TypeExpr::u64_wrap())).ok()?;
        let (inicial, _) = self.expr(init, Some(acc_ty)).ok()?;
        matches!(self.ty(&indice).ok()?.as_str(), "uint" | "ulong").then_some(())?;
        Some(Suma { fin, inicial, indice, ty: acc_ty.clone() })
    }

    /// Un factor de la vuelta `p` con los valores de `el`: el nombre de su temporal.
    pub(super) fn factor(&mut self, fold: NodeId, factor: &Factor, el: &Elemento, p: &str, s: &Suma) -> Option<String> {
        let NodeKind::Fold { idx_var, body, .. } = self.m.node(fold).kind.clone() else { return None };
        self.locals.clone_from(&el.locals);
        self.locals.insert(idx_var, (p.to_string(), s.indice.clone()));
        self.nodos(body, &factor.nodos).ok()?;
        let (v, t) = self.expr(&factor.valor, None).ok()?;
        is_f32(&t).then_some(())?;
        Some(if es_temporal(&v) { v } else { self.tmp("float", v) })
    }

    /// Los nodos de después del `fold` y lo que se escribe.
    pub(super) fn resultado(&mut self, f: &Forma, fold: NodeId, el: &Elemento, total: (String, &TypeExpr), body: RegionId, out_ty: &TypeExpr) -> Option<String> {
        self.locals.clone_from(&el.locals);
        self.locals.insert(self.m.node(fold).bindings[0].clone(), (total.0, total.1.clone()));
        self.nodos(body, &f.despues).ok()?;
        let ys = self.salida(body, &[Some(out_ty.clone())]).ok()?;
        let [(y, yt)] = ys.as_slice() else { return None };
        (self.ty(yt).ok()? == self.ty(out_ty).ok()?).then(|| y.clone())
    }

    /// Una salida, sin teselas y con todas las comprobaciones: el elemento `gid`.
    fn salida_suelta(&mut self, f: &Forma, p: &Producto, idx_var: &str, body: RegionId, out_ty: &TypeExpr) -> Option<()> {
        self.locals = HashMap::from([(idx_var.to_string(), ("idx".to_string(), TypeExpr::u64_wrap()))]);
        // También `t` y `o`, que en las teselas ya vienen dados.
        let antes: Vec<NodeId> = self.m.region(body).nodes.iter().copied().filter(|n| *n != p.fold && !f.despues.contains(n)).collect();
        self.nodos(body, &antes).ok()?;
        let el = Elemento { celda: Celda::default(), locals: self.locals.clone(), e: String::new() };
        let s = self.suma(p.fold)?;
        let (it, d) = (self.ty(&s.indice).ok()?, self.fresh());
        self.push(format!("float osir_a[{CADENAS}] = {{{}}};", vec!["0.0f"; CADENAS as usize].join(", ")));
        self.push(format!("for ({it} {d} = 0; {d} < {}; ++{d}) {{", s.fin));
        self.depth += 1;
        let w = self.factor(p.fold, &p.peso, &el, &d, &s)?;
        let x = self.factor(p.fold, &p.entrada, &el, &d, &s)?;
        let cadena = format!("osir_a[(uint)({d} / {TRAMO}u) % {CADENAS}u]");
        let mas = self.f32_call("fma", &[&w, &x, &cadena]);
        self.push(format!("{cadena} = {mas};"));
        self.depth -= 1;
        self.push("}");
        let mas = self.f32_call("add", &["osir_a[osir_i]", "osir_a[osir_i + osir_d]"]);
        self.push(format!("for (uint osir_d = {}u; osir_d != 0u; osir_d >>= 1u) for (uint osir_i = 0u; osir_i < osir_d; ++osir_i) osir_a[osir_i] = {mas};", CADENAS / 2));
        let total = self.reduce_step(ReduceOp::Add, &s.ty, &s.inicial, "osir_a[0]").ok()?;
        let total = self.tmp("float", total);
        let y = self.resultado(f, p.fold, &el, (total, &s.ty), body, out_ty)?;
        self.push(format!("out_buf[gid] = {y};"));
        Some(())
    }

    /// Las vueltas del `fold` que caben en una tesela, y la última.
    pub(super) fn guardas_del_fold(&mut self, s: &Suma, multiplo: bool) -> Option<String> {
        let (_, hi) = self.cota(&s.fin, &s.indice)?;
        self.guarda(format!("{hi} > 0ul"));
        self.guarda(format!("((ulong)({})) <= 0x7ffffffful", s.fin));
        if multiplo {
            self.guarda(format!("((ulong)({})) % {TRAMO}ul == 0ul", s.fin));
        }
        self.push(format!("const uint osir_kk = (uint)({});", s.fin));
        Some(format!("({hi} - 1ul)"))
    }

    /// Índice de vuelta a partir de una expresión `uint` ya construida (p. ej. con `|` sobre bits disjuntos).
    pub(super) fn vuelta_expr(&mut self, s: &Suma, expr_u32: &str, ultima: &str) -> Option<String> {
        let (it, d) = (self.ty(&s.indice).ok()?, self.fresh());
        self.push(format!("const {it} {d} = ({it})({expr_u32});"));
        self.pon_cota(&d, "0ul".into(), ultima.into());
        Some(d)
    }

    /// Ocho hilos por salida: `4·r` filas de pesos por `t` de entrada en un grupo SIMD.
    fn tesela_de_cadenas(&mut self, f: &Forma, p: &Producto, (r, t): (u32, u32), idx_var: &str, body: RegionId, out_ty: &TypeExpr) -> Option<()> {
        let filas_o: Vec<String> = (0..r).map(|i| self.fila_hasta("osir_o0", &format!("(ulong)(osir_lane / {CADENAS}u * {r}u + {i}u)"), false)).collect();
        let filas_t: Vec<String> = (0..t).map(|i| self.fila_hasta("osir_t0", &format!("{i}ul"), true)).collect();
        let mut els = Vec::new();
        for o in &filas_o {
            for t in &filas_t {
                els.push(self.de_la_salida(f, (o, t), idx_var, body)?);
            }
        }
        self.locals.clone_from(&els[0].locals);
        let s = self.suma(p.fold)?;
        let ultima = self.guardas_del_fold(&s, false)?;
        let accs: Vec<String> = els.iter().map(|_| self.fresh()).collect();
        for a in &accs {
            self.push(format!("float {a} = 0.0f;"));
        }
        let kk32_linea = self.lines.len();
        self.push(format!("const uint osir_kk32 = osir_kk & ~{}u;", TRAMO - 1));
        // Lo que se calcula dentro del bucle no vale fuera.
        let vistos = self.vistos.clone();
        let fuera_b = self.lines.len();
        self.push(format!("for (uint osir_b = osir_lane % {CADENAS}u * {TRAMO}u; osir_b < osir_kk32; osir_b += {}u) {{", CADENAS * TRAMO));
        self.depth += 1;
        let bucle = self.lines.len();
        self.push(DESENROLLA);
        self.push(format!("for (uint osir_j = 0u; osir_j < {TRAMO}u; ++osir_j) {{"));
        self.depth += 1;
        let idx_linea = self.lines.len();
        let d = self.vuelta_expr(&s, "osir_b + osir_j", &ultima)?;
        let t = t as usize;
        let xs: Vec<String> = (0..t).map(|i| self.factor(p.fold, &p.entrada, &els[i], &d, &s)).collect::<Option<_>>()?;
        for (i, suyas) in accs.chunks(t).enumerate() {
            let w = self.factor(p.fold, &p.peso, &els[i * t], &d, &s)?;
            for (a, x) in suyas.iter().zip(&xs) {
                let mas = self.f32_call("fma", &[&w, x, a]);
                self.push(format!("{a} = {mas};"));
            }
        }
        self.depth -= 1;
        self.push("}");
        let tam = self.lines.len() - bucle;
        if tam > VUELTA_LARGA {
            let medio = TRAMO / 2;
            let usa_or = CADENAS.is_power_of_two()
                && TRAMO.is_power_of_two()
                && medio.is_power_of_two()
                && self.lines[idx_linea].contains("osir_b + osir_j")
                && self.lines[idx_linea + 1..].iter().all(|l| !l.contains("osir_j"));
            if usa_or {
                let ind_f = "\t".repeat(self.depth - 1);
                let ind_i = "\t".repeat(self.depth);
                let shift_tramo = TRAMO.trailing_zeros();
                let shift_bloque = (CADENAS * TRAMO).trailing_zeros();
                let mask_cad = CADENAS - 1;
                let mask_i = medio - 1;
                self.lines[fuera_b] = format!(
                    "{ind_f}for (uint osir_blk = 0u; ((osir_blk << {shift_bloque}u) | ((osir_lane & {mask_cad}u) << {shift_tramo}u)) < osir_kk; ++osir_blk) {{\n\
                     {ind_i}const uint osir_b = (osir_blk << {shift_bloque}u) | ((osir_lane & {mask_cad}u) << {shift_tramo}u);"
                );
                self.lines[bucle] = format!("{ind_i}#pragma clang loop unroll(disable)\n{ind_i}for (uint osir_mitad = 0u; osir_mitad < {TRAMO}u; osir_mitad += {medio}u)\n{ind_i}{DESENROLLA}");
                self.lines[bucle + 1] = format!("{ind_i}for (uint osir_i = 0u; osir_i < {medio}u; ++osir_i) {{");
                self.lines[idx_linea] = self.lines[idx_linea].replace("osir_b + osir_j", &format!("osir_b | (osir_mitad & {medio}u) | (osir_i & {mask_i}u)"));
            } else {
                self.lines[bucle] = format!("#pragma clang loop unroll(disable)\nfor (uint osir_mitad = 0u; osir_mitad < {TRAMO}u; osir_mitad += {medio}u)\n{DESENROLLA}");
                self.lines[bucle + 1] = format!("for (uint osir_i = 0u; osir_i < {medio}u; ++osir_i) {{ const uint osir_j = osir_mitad + osir_i;");
            }
        } else if t <= 2 && tam >= VUELTA_DENSA && CADENAS.is_power_of_two() && TRAMO.is_power_of_two() {
            let ind_f = "\t".repeat(self.depth - 1);
            let ind_i = "\t".repeat(self.depth);
            let shift_tramo = TRAMO.trailing_zeros();
            let shift_bloque = (CADENAS * TRAMO).trailing_zeros();
            let mask_cad = CADENAS - 1;
            let mask_j = TRAMO - 1;
            self.lines[fuera_b] = format!(
                "{ind_f}for (uint osir_blk = 0u; ((osir_blk << {shift_bloque}u) | ((osir_lane & {mask_cad}u) << {shift_tramo}u)) < osir_kk; ++osir_blk) {{\n\
                 {ind_i}const uint osir_b = (osir_blk << {shift_bloque}u) | ((osir_lane & {mask_cad}u) << {shift_tramo}u);"
            );
            self.lines[idx_linea] = self.lines[idx_linea].replace("osir_b + osir_j", &format!("osir_b | (osir_j & {mask_j}u)"));
        }
        self.depth -= 1;
        self.push("}");
        if tam <= VUELTA_COLA {
            self.vistos = vistos.clone();
            self.push(format!(
                "if (osir_kk32 < osir_kk && (osir_lane % {CADENAS}u) == ((osir_kk32 / {TRAMO}u) % {CADENAS}u)) {{"
            ));
            self.depth += 1;
            self.push("for (uint osir_j = 0u; osir_j < osir_kk - osir_kk32; ++osir_j) {");
            self.depth += 1;
            let d = self.vuelta_expr(&s, "osir_kk32 + osir_j", &ultima)?;
            let xs: Vec<String> = (0..t).map(|i| self.factor(p.fold, &p.entrada, &els[i], &d, &s)).collect::<Option<_>>()?;
            for (i, suyas) in accs.chunks(t).enumerate() {
                let w = self.factor(p.fold, &p.peso, &els[i * t], &d, &s)?;
                for (a, x) in suyas.iter().zip(&xs) {
                    let mas = self.f32_call("fma", &[&w, x, a]);
                    self.push(format!("{a} = {mas};"));
                }
            }
            self.depth -= 1;
            self.push("}");
            self.depth -= 1;
            self.push("}");
        } else {
            self.guarda(format!("((ulong)({})) % {TRAMO}ul == 0ul", s.fin));
            self.lines[fuera_b] = self.lines[fuera_b].replace("osir_kk32", "osir_kk");
            self.lines.remove(kk32_linea);
        }
        self.vistos = vistos;
        let mut escribe = Vec::new();
        for (el, a) in els.iter().zip(&accs) {
            for o in [CADENAS / 2, CADENAS / 4, CADENAS / 8] {
                let otro = self.tmp("float", format!("osir_shfl_xor({a}, {o}u)"));
                let mas = self.f32_call("add", &[a, &otro]);
                self.push(format!("{a} = {mas};"));
            }
            let total = self.reduce_step(ReduceOp::Add, &s.ty, &s.inicial, a).ok()?;
            let total = self.tmp("float", total);
            let y = self.resultado(f, p.fold, el, (total, &s.ty), body, out_ty)?;
            escribe.push(format!("out_buf[(uint)({} - osir_lo)] = {y};", el.e));
        }
        self.push(format!("if (osir_lane % {CADENAS}u == 0u) {{ {} }}", escribe.join(" ")));
        Some(())
    }

    /// Una parte de los pesos o de la entrada, abierta en la memoria del grupo por bloques de 8 × 8. Da su temporal.
    #[allow(clippy::too_many_arguments)]
    fn abre(&mut self, f: &Forma, p: &Producto, s: &Suma, ultima: &str, de_t: bool, (filas, tramos): (u32, u32), hilos: u32, idx_var: &str, body: RegionId) -> Option<String> {
        // A cada hilo, un trozo de una fila: un tramo entero, medio o un cuarto, según cuántas filas haya.
        let medios = (hilos / (filas * tramos)).clamp(1, 4);
        let trozos = tramos * medios;
        let ancho_trozo = TRAMO / medios;
        let vistos = self.vistos.clone();
        self.push(format!("for (uint osir_tarea = osir_lid; osir_tarea < {}u; osir_tarea += {hilos}u) {{", filas * trozos));
        self.depth += 1;
        self.push(format!("const uint osir_f = osir_tarea / {trozos}u, osir_h = osir_tarea % {trozos}u / {medios}u, osir_i = osir_tarea % {medios}u * {ancho_trozo}u;"));
        self.push("if (osir_h >= osir_dos) continue;");
        let fila = self.fila_hasta(if de_t { "osir_t0" } else { "osir_o0" }, "(ulong)osir_f", de_t);
        let el = if de_t { self.de_la_salida(f, ("osir_oa", &fila), idx_var, body)? } else { self.de_la_salida(f, (&fila, "osir_ta"), idx_var, body)? };
        let d_expr = if ancho_trozo.is_power_of_two() && medios.is_power_of_two() {
            let shift = ancho_trozo.trailing_zeros();
            let mask_i = (medios - 1) << shift;
            let mask_j = ancho_trozo - 1;
            self.push(format!("const uint osir_b = ((osir_v + osir_h) << 8u) | ((osir_q & 7u) << 5u) | (osir_i & {mask_i}u);"));
            format!("osir_b | (osir_j & {mask_j}u)")
        } else {
            self.push(format!("const uint osir_b = (osir_v + osir_h) * {}u + osir_q * {TRAMO}u + osir_i;", CADENAS * TRAMO));
            "osir_b + osir_j".to_string()
        };
        self.push(DESENROLLA);
        self.push(format!("for (uint osir_j = 0u; osir_j < {ancho_trozo}u; ++osir_j) {{"));
        self.depth += 1;
        let d = self.vuelta_expr(s, &d_expr, ultima)?;
        let v = self.factor(p.fold, if de_t { &p.entrada } else { &p.peso }, &el, &d, s)?;
        // Las de 8 × 8 de una vuelta van juntas; `simdgroup_load` lee por filas.
        let (destino, fila, columna) = if de_t { ("osir_x", "osir_f % 8u", "osir_j % 8u") } else { ("osir_w", "osir_j % 8u", "osir_f % 8u") };
        self.push(format!(
            "{destino}[64u * ((osir_h * {}u + (osir_i + osir_j) / 8u) * {}u + osir_f / 8u) + {fila} * 8u + {columna}] = {v};",
            TRAMO / 8,
            filas / 8
        ));
        self.depth -= 1;
        self.push("}");
        self.depth -= 1;
        self.push("}");
        self.vistos = vistos;
        Some(v)
    }

    /// Ocho SIMD por grupo (`256` hilos), cada uno con una cadena en registros (`32 × 8·nt_t` salidas).
    /// El producto es `W · Xᵀ` directamente en registros sin pasar pesos ni entradas por memoria de grupo.
    /// `osir_fm`, `osir_fn` y `osir_layout_ok` se comprueban una sola vez antes del bucle de teselas.
    fn matrices_directas(
        &mut self,
        f: &Forma,
        p: &Producto,
        (nt_o, nt_t): (u32, u32),
        idx_var: &str,
        body: RegionId,
        out_ty: &TypeExpr,
    ) -> Option<(Vec<String>, Vec<String>)> {
        debug_assert_eq!(nt_o, 4);
        let vistos = self.vistos.clone();
        let el = self.de_la_salida(f, ("osir_oa", "osir_ta"), idx_var, body)?;
        self.locals.clone_from(&el.locals);
        let s = self.suma(p.fold)?;
        let ultima = self.guardas_del_fold(&s, true)?;
        self.push("sub |= uint(!osir_layout_ok);");
        if nt_t == 1 {
            self.push(format!("simdgroup_float8x8 osir_c[{nt_o}];"));
            self.push(format!("for (uint osir_r = 0u; osir_r < {nt_o}u; ++osir_r) osir_c[osir_r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"));
        } else {
            self.push(format!("simdgroup_float8x8 osir_c[{nt_o}][{nt_t}];"));
            self.push(format!("for (uint osir_r = 0u; osir_r < {nt_o}u; ++osir_r) for (uint osir_tr = 0u; osir_tr < {nt_t}u; ++osir_tr) osir_c[osir_r][osir_tr] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"));
        }
        let mut xs = Vec::with_capacity(nt_t as usize);
        for tr in 0..nt_t {
            let ts = [0u32, 1u32].map(|i| self.fila_hasta("osir_t0", &format!("(ulong)({}u + osir_fn + {i}u)", tr * 8), true));
            let pair = ts.iter().map(|t| self.de_la_salida(f, ("osir_oa", t), idx_var, body)).collect::<Option<Vec<_>>>()?;
            xs.push(pair);
        }
        let mut all_x = Vec::new();
        let mut all_w = Vec::new();
        let vistos_bucle = self.vistos.clone();
        self.push("for (uint osir_blk = 0u; ((osir_blk << 8u) | ((osir_sg & 7u) << 5u)) < osir_kk; ++osir_blk) {");
        self.depth += 1;
        self.push("const uint osir_b = (osir_blk << 8u) | ((osir_sg & 7u) << 5u);");
        if nt_t == 1 {
            self.push("simdgroup_float8x8 osir_x[4];");
        } else {
            self.push(format!("simdgroup_float8x8 osir_x[{nt_t}][4];"));
        }
        self.push(DESENROLLA);
        self.push("for (uint osir_i = 0u; osir_i < 4u; ++osir_i) {");
        self.depth += 1;
        let dx = self.vuelta_expr(&s, "osir_b | ((osir_i & 3u) << 3u) | (osir_fm & 7u)", &ultima)?;
        for (tr, pair) in xs.iter().enumerate() {
            for (i, el) in pair.iter().enumerate() {
                let x = self.factor(p.fold, &p.entrada, el, &dx, &s)?;
                if nt_t == 1 {
                    self.push(format!("osir_x[osir_i].thread_elements()[{i}] = {x};"));
                } else {
                    self.push(format!("osir_x[{tr}][osir_i].thread_elements()[{i}] = {x};"));
                }
                all_x.push(x);
            }
        }
        self.depth -= 1;
        self.push("}");
        self.vistos.clone_from(&vistos_bucle);
        self.push(DESENROLLA);
        self.push(format!("for (uint osir_r = 0u; osir_r < {nt_o}u; ++osir_r) {{"));
        self.depth += 1;
        let o = self.fila_hasta("osir_o0", "(ulong)(8u * osir_r + osir_fm)", false);
        let el_w = self.de_la_salida(f, (&o, "osir_ta"), idx_var, body)?;
        self.push(DESENROLLA);
        self.push("for (uint osir_i = 0u; osir_i < 4u; ++osir_i) {");
        self.depth += 1;
        self.push("simdgroup_float8x8 osir_w;");
        for i in 0..2u32 {
            let dw = self.vuelta_expr(&s, &format!("osir_b | ((osir_i & 3u) << 3u) | (osir_fn & 6u) | {i}u"), &ultima)?;
            let w = self.factor(p.fold, &p.peso, &el_w, &dw, &s)?;
            self.push(format!("osir_w.thread_elements()[{i}] = {w};"));
            all_w.push(w);
        }
        for tr in 0..nt_t {
            if nt_t == 1 {
                self.push("simdgroup_multiply_accumulate(osir_c[osir_r], osir_w, osir_x[osir_i], osir_c[osir_r]);");
            } else {
                self.push(format!("simdgroup_multiply_accumulate(osir_c[osir_r][{tr}], osir_w, osir_x[{tr}][osir_i], osir_c[osir_r][{tr}]);"));
            }
        }
        for _ in 0..3 {
            self.depth -= 1;
            self.push("}");
        }
        self.vistos = vistos;
        // Reducción sin conflictos de bancos (`stride = 36` floats por fila de `t`, `288` por cadena)
        // y escritura coalescente de 32 salidas consecutivas por grupo SIMD.
        self.push("const ulong osir_o = osir_o0 + (ulong)osir_lane;");
        for tr in 0..nt_t {
            let v_ep = self.vistos.clone();
            self.push("{");
            self.depth += 1;
            self.push("threadgroup_barrier(mem_flags::mem_threadgroup);");
            self.push(DESENROLLA);
            self.push(format!("for (uint osir_r = 0u; osir_r < {nt_o}u; ++osir_r) {{"));
            self.depth += 1;
            let c_ref = if nt_t == 1 { "osir_c[osir_r]".to_string() } else { format!("osir_c[osir_r][{tr}]") };
            self.push(format!("osir_s[osir_sg * 288u + osir_fn * 36u + osir_r * 8u + osir_fm] = {c_ref}.thread_elements()[0];"));
            self.push(format!("osir_s[osir_sg * 288u + (osir_fn + 1u) * 36u + osir_r * 8u + osir_fm] = {c_ref}.thread_elements()[1];"));
            self.depth -= 1;
            self.push("}");
            self.push("threadgroup_barrier(mem_flags::mem_threadgroup);");
            self.push(format!("const ulong osir_t = osir_t0 + (ulong)({}u + osir_sg);", tr * 8));
            self.push("if (osir_o < osir_ob && osir_t <= osir_tb) {");
            self.depth += 1;
            self.pon_cota("osir_o", "osir_oa".into(), "(osir_ob - 1ul)".into());
            self.pon_cota("osir_t", "osir_ta".into(), "osir_tb".into());
            let el = self.de_la_salida(f, ("osir_o", "osir_t"), idx_var, body)?;
            self.push("float osir_a[8];");
            self.push(DESENROLLA);
            self.push("for (uint i = 0u; i < 8u; ++i) osir_a[i] = osir_s[i * 288u + osir_sg * 36u + osir_lane];");
            self.push(DESENROLLA);
            self.push("for (uint d = 4u; d; d >>= 1u) for (uint j = 0u; j < d; ++j) osir_a[j] += osir_a[j + d];");
            let total = self.reduce_step(ReduceOp::Add, &s.ty, &s.inicial, "osir_a[0]").ok()?;
            let total = self.tmp("float", total);
            let y = self.resultado(f, p.fold, &el, (total, &s.ty), body, out_ty)?;
            self.push(format!("out_buf[(uint)({} - osir_lo)] = {y};", el.e));
            self.depth -= 1;
            self.push("}");
            self.depth -= 1;
            self.push("}");
            self.vistos = v_ep;
        }
        Some((all_w, all_x))
    }

    /// `ancho × alto` grupos SIMD, cada uno con `8·pesos × 8·entrada` salidas. Da los temporales de los dos factores.
    fn tesela_de_matrices(&mut self, f: &Forma, p: &Producto, (pesos, entrada, ancho, alto): (u32, u32, u32, u32), idx_var: &str, body: RegionId, out_ty: &TypeExpr) -> Option<(String, String)> {
        let (hilos, filas_o, filas_t, todas) = (32 * ancho * alto, 8 * pesos * ancho, 8 * entrada * alto, pesos * entrada);
        let vistos = self.vistos.clone();
        let el = self.de_la_salida(f, ("osir_oa", "osir_ta"), idx_var, body)?;
        self.locals.clone_from(&el.locals);
        let s = self.suma(p.fold)?;
        let ultima = self.guardas_del_fold(&s, true)?;
        let cero = "make_filled_simdgroup_matrix<float, 8, 8>(0.0f)";
        self.push(format!("float2 osir_su[3][{todas}], osir_fin[{todas}];"));
        self.push(format!("for (uint osir_c = 0u; osir_c < {CADENAS}u; ++osir_c) {{"));
        self.depth += 1;
        // Las cadenas, en el orden en que se suman: basta con guardar tres sumas a medias.
        self.push("const uint osir_q = (osir_c & 1u) << 2u | (osir_c & 2u) | osir_c >> 2u;");
        self.push(format!("const uint osir_vn = osir_kk / {TRAMO}u > osir_q ? (osir_kk / {TRAMO}u - osir_q + {}u) / {CADENAS}u : 0u;", CADENAS - 1));
        self.push(format!("simdgroup_float8x8 osir_m[{todas}];"));
        self.push(format!("for (uint osir_i = 0u; osir_i < {todas}u; ++osir_i) osir_m[osir_i] = {cero};"));
        let tramos = tramos_a_la_vez(filas_o, filas_t);
        self.push(format!("for (uint osir_v = 0u; osir_v < osir_vn; osir_v += {tramos}u) {{"));
        self.depth += 1;
        self.push(format!("const uint osir_dos = min(osir_vn - osir_v, {tramos}u);"));
        self.push("threadgroup_barrier(mem_flags::mem_threadgroup);");
        let w = self.abre(f, p, &s, &ultima, false, (filas_o, tramos), hilos, idx_var, body)?;
        let x = self.abre(f, p, &s, &ultima, true, (filas_t, tramos), hilos, idx_var, body)?;
        self.push("threadgroup_barrier(mem_flags::mem_threadgroup);");
        self.push(format!("threadgroup const float* osir_wp = osir_w + osir_sg % {ancho}u * {}u;", 64 * pesos));
        self.push(format!("threadgroup const float* osir_xp = osir_x + osir_sg / {ancho}u * {}u;", 64 * entrada));
        self.push(format!("for (uint osir_i = 0u; osir_i < osir_dos * {}u; ++osir_i, osir_wp += {}u, osir_xp += {}u) {{", TRAMO / 8, 8 * filas_o, 8 * filas_t));
        self.depth += 1;
        self.push(format!("simdgroup_float8x8 osir_wm[{pesos}], osir_xm[{entrada}];"));
        for (m, de, n) in [("osir_wm", "osir_wp", pesos), ("osir_xm", "osir_xp", entrada)] {
            for i in 0..n {
                self.push(format!("simdgroup_load({m}[{i}], {de} + {}u, 8);", 64 * i));
            }
        }
        for i in 0..todas {
            self.push(format!("simdgroup_multiply_accumulate(osir_m[{i}], osir_xm[{}], osir_wm[{}], osir_m[{i}]);", i / pesos, i % pesos));
        }
        self.depth -= 1;
        self.push("}");
        self.depth -= 1;
        self.push("}");
        // Fuera de las matrices: cada hilo, dos de sus 64 salidas.
        self.push(format!("for (uint osir_i = 0u; osir_i < {todas}u; ++osir_i) {{"));
        self.depth += 1;
        // Mantén las sumas parciales en la distribución opaca del SIMD. Solo
        // simdgroup_store conoce la posición de cada elemento en la salida.
        let registros = std::env::var("OSIR_METAL_ACUMULA").as_deref() != Ok("0");
        if registros {
            self.push("float2 osir_r = reinterpret_cast<thread float2&>(osir_m[osir_i].thread_elements());");
        } else {
            self.push("simdgroup_store(osir_m[osir_i], osir_s + osir_sg * 64u, 8);");
            self.push("simdgroup_barrier(mem_flags::mem_threadgroup);");
            self.push("float2 osir_r = float2(osir_s[osir_sg * 64u + osir_lane], osir_s[osir_sg * 64u + osir_lane + 32u]);");
            self.push("simdgroup_barrier(mem_flags::mem_threadgroup);");
        }
        self.push("uint osir_d = 0u;");
        self.push("for (; osir_d < 3u && (osir_c >> osir_d & 1u) != 0u; ++osir_d) osir_r = osir_su[osir_d][osir_i] + osir_r;");
        if registros {
            self.push("if (osir_d < 3u) osir_su[osir_d][osir_i] = osir_r; else {");
            self.push("    reinterpret_cast<thread float2&>(osir_m[osir_i].thread_elements()) = osir_r;");
            self.push("    simdgroup_store(osir_m[osir_i], osir_s + osir_sg * 64u, 8);");
            self.push("    simdgroup_barrier(mem_flags::mem_threadgroup);");
            self.push("    osir_fin[osir_i] = float2(osir_s[osir_sg * 64u + osir_lane], osir_s[osir_sg * 64u + osir_lane + 32u]);");
            self.push("    simdgroup_barrier(mem_flags::mem_threadgroup);");
            self.push("}");
        } else {
            self.push("if (osir_d < 3u) osir_su[osir_d][osir_i] = osir_r; else osir_fin[osir_i] = osir_r;");
        }
        self.depth -= 1;
        self.push("}");
        self.depth -= 1;
        self.push("}");
        self.vistos = vistos;
        self.push(format!("for (uint osir_i = 0u; osir_i < {}u; ++osir_i) {{", 2 * todas));
        self.depth += 1;
        self.push("const uint osir_f = osir_lane + osir_i % 2u * 32u;");
        self.push(format!("const ulong osir_o = osir_o0 + (ulong)(osir_sg % {ancho}u * {}u + osir_i / 2u % {pesos}u * 8u + osir_f % 8u);", 8 * pesos));
        self.push(format!("const ulong osir_t = osir_t0 + (ulong)(osir_sg / {ancho}u * {}u + osir_i / 2u / {pesos}u * 8u + osir_f / 8u);", 8 * entrada));
        self.push("if (osir_o >= osir_ob || osir_t > osir_tb) continue;");
        self.pon_cota("osir_o", "osir_oa".into(), "(osir_ob - 1ul)".into());
        self.pon_cota("osir_t", "osir_ta".into(), "osir_tb".into());
        let el = self.de_la_salida(f, ("osir_o", "osir_t"), idx_var, body)?;
        let total = self.tmp("float", "osir_fin[osir_i / 2u][osir_i % 2u]");
        let total = self.reduce_step(ReduceOp::Add, &s.ty, &s.inicial, &total).ok()?;
        let total = self.tmp("float", total);
        let y = self.resultado(f, p.fold, &el, (total, &s.ty), body, out_ty)?;
        self.push(format!("out_buf[(uint)({} - osir_lo)] = {y};", el.e));
        self.depth -= 1;
        self.push("}");
        Some((w, x))
    }
}

/// Los tramos que se abren juntos: dos, si caben en los 32 KB de un grupo.
const fn tramos_a_la_vez(pesos: u32, entrada: u32) -> u32 {
    if 2 * TRAMO * (pesos + entrada) * 4 <= 24 << 10 { 2 } else { 1 }
}

pub(super) fn es_temporal(v: &str) -> bool {
    v.strip_prefix('t').is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()))
}

impl FnLowerer<'_> {
    /// El kernel de un producto con una de las [`FORMAS`], o `None` si el cuerpo no es un producto así.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn matrices(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
        filas: Filas,
    ) -> Option<(String, MetalKernel, bool)> {
        let f = self.o_motivo(analiza(self.m, body, idx_var, false, true))?;
        let p = self.o_motivo(producto(self.m, &f, idx_var))?;
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        let bloques = filas == Filas::Bloques;
        if bloques {
            k.salida_en_cadena(&f, &p, idx_var, body, out_ty)?;
        } else {
            k.salida_suelta(&f, &p, idx_var, body, out_ty)?;
        }
        if !k.atomic_slices.is_empty() {
            return None;
        }
        const CORTE: &str = "// osir-corte";
        k.push(CORTE);
        let (n, _) = k.expr(&f.n, Some(&TypeExpr::u64_wrap())).ok()?;
        k.vistos = Some(HashMap::new());
        // Por bloques, los límites se miran dentro ([`super::bloques`]).
        k.spec = (!bloques).then(|| Spec::new(k.next));
        k.sin_cota = false;
        k.depth += 1;
        let fuera = std::mem::take(&mut k.lines);
        let cortas = std::env::var("OSIR_METAL_CORTAS").as_deref() != Ok("0");
        let directa_dims = match filas {
            Filas::Matrices { pesos: 2, entrada: 1, ancho: 4, alto: 1 } if cortas => Some((4u32, 1u32)),
            Filas::Matrices { pesos: 2, entrada: 2, ancho: 4, alto: 1 } if cortas => Some((4u32, 2u32)),
            Filas::Matrices { pesos: 4, entrada: 2, ancho: 2, alto: 2 } if cortas => Some((4u32, 4u32)),
            _ => None,
        };
        // `hilos` por grupo, con `r × t` salidas; cada `junto` hilos llevan `junto_r × junto_t`.
        let (hilos, r, t, junto, junto_r, junto_t, memoria, prueba, prologo_directo) = match (filas, directa_dims) {
            (Filas::Cadenas { pesos, entrada }, _) => {
                crate::layout::civic::verify_metal_matrix_tile(pesos, entrada, 1, 1, 1, false)?;
                k.tesela_de_cadenas(&f, &p, (pesos, entrada), idx_var, body, out_ty)?;
                let suyas = 32 / CADENAS * pesos;
                (64, 2 * suyas, entrada, 32, suyas, entrada, String::new(), None, String::new())
            }
            (Filas::Bloques, _) => {
                let factores = k.tesela_en_registros(&f, &p, idx_var, body, out_ty)?;
                let lado = super::bloques::LADO;
                (32, lado, lado, 32, lado, lado, "\tthreadgroup float osir_s[64];\n".to_string(), Some(factores), PROLOGO_BLOQUES.to_string())
            }
            (_, Some((nt_o, nt_t))) => {
                use crate::layout::civic::{TileCell, verify_read_staging, verify_write_coverage};
                let (o_tile, t_tile) = (8 * nt_o, 8 * nt_t);
                // Cada pasada del epílogo escribe 32 × 8 salidas con 256 hilos (`o = lid % 32`, `t = tr * 8 + lid / 32`).
                let cells = (0..nt_t as usize).flat_map(|tr| (0..256usize).map(move |id| TileCell::new(tr * 8 + id / 32, id % 32)));
                let lanes = (0..32usize).flat_map(|l| {
                    let row = ((l / 4) & 4) | ((l / 2) & 3);
                    let col = (((l / 4) & 2) << 1) | ((l & 1) << 1);
                    [TileCell::new(row, col), TileCell::new(row, col + 1)]
                });
                let tg_writes = (0..8usize).flat_map(|sg| {
                    (0..32usize).flat_map(move |l| {
                        let fm = ((l / 4) & 4) | ((l / 2) & 3);
                        let fn_ = (((l / 4) & 2) << 1) | ((l & 1) << 1);
                        (0..nt_o as usize).flat_map(move |r| {
                            [
                                (sg * 288 + fn_ * 36 + r * 8 + fm, (sg, fn_ * 32 + r * 8 + fm)),
                                (sg * 288 + (fn_ + 1) * 36 + r * 8 + fm, (sg, (fn_ + 1) * 32 + r * 8 + fm)),
                            ]
                        })
                    })
                });
                let tg_reads = (0..8usize).flat_map(|sg| {
                    (0..256usize).map(move |lid| {
                        let t_l = lid / 32;
                        let o_l = lid % 32;
                        (sg * 288 + t_l * 36 + o_l, (sg, t_l * 32 + o_l))
                    })
                });
                if !verify_write_coverage(o_tile, t_tile, cells)
                    || !verify_write_coverage(8, 8, lanes)
                    || !verify_read_staging(2304, tg_writes, tg_reads)
                {
                    return None;
                }
                let factores = k.matrices_directas(&f, &p, (nt_o, nt_t), idx_var, body, out_ty)?;
                let memoria = "\tthreadgroup float osir_s[2304];\n\tthreadgroup uint osir_dudas[8];\n".to_string();
                let prologo = "\tconst uint osir_fm = ((osir_lane / 4u) & 4u) | ((osir_lane / 2u) & 3u);\n\
                               \tconst uint osir_fn = (((osir_lane / 4u) & 2u) << 1u) | ((osir_lane & 1u) << 1u);\n\
                               \t// La distribución de thread_elements no forma parte del contrato de Metal: se comprueba una vez.\n\
                               \tif (osir_lid < 64u) osir_s[osir_lid] = float(osir_lid);\n\
                               \tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
                               \tsimdgroup_float8x8 osir_check;\n\
                               \tsimdgroup_load(osir_check, osir_s, 8);\n\
                               \tconst bool osir_layout_ok = osir_check.thread_elements()[0] == float(8u * osir_fm + osir_fn) && osir_check.thread_elements()[1] == float(8u * osir_fm + osir_fn + 1u);\n"
                    .to_string();
                (256, o_tile, t_tile, 256, o_tile, t_tile, memoria, Some(factores), prologo)
            }
            (Filas::Matrices { pesos, entrada, ancho, alto }, None) => {
                let (h, r, t) = (32 * ancho * alto, 8 * pesos * ancho, 8 * entrada * alto);
                let tramos = tramos_a_la_vez(r, t);
                crate::layout::civic::verify_metal_matrix_tile(pesos, entrada, ancho, alto, tramos, true)?;
                let (w, x) = k.tesela_de_matrices(&f, &p, (pesos, entrada, ancho, alto), idx_var, body, out_ty)?;
                let v = TRAMO * tramos;
                let memoria = format!("\tthreadgroup float osir_w[{}], osir_x[{}], osir_s[{}];\n\tthreadgroup uint osir_dudas[{}];\n", v * r, v * t, 2 * h, h / 32);
                (h, r, t, h, r, t, memoria, Some((vec![w], vec![x])), String::new())
            }
            _ => return None,
        };
        if !bloques {
            k.push("osir_hecho = true;");
        }
        // Las matrices no se ven desde [`granos`]: en su lugar mira la misma cadena escrita con `fma`,
        // citando todos los temporales de pesos y entrada para que `sin_sobras` vigile cada lectura.
        let testigo = match prueba {
            Some((ws, xs)) => {
                if ws.is_empty() || xs.is_empty() {
                    return None;
                }
                let a = k.fresh();
                let n_pares = ws.len().max(xs.len());
                let mut cuerpo = format!("\t\tfloat {a} = 0.0f;\n\t\tfor (;;) {{\n");
                let mut esperadas = Vec::with_capacity(n_pares);
                for i in 0..n_pares {
                    let (w, x) = (&ws[i % ws.len()], &xs[i % xs.len()]);
                    let mas = k.f32_call("fma", &[w, x, &a]);
                    let _ = writeln!(cuerpo, "\t\t\t{a} = {mas};");
                    esperadas.push(format!("{a} = fma({w}, {x}, {a});"));
                }
                cuerpo.push_str("\t\t}");
                Some((cuerpo, esperadas, a))
            }
            None => None,
        };
        k.depth -= 1;
        let dentro = std::mem::replace(&mut k.lines, fuera);
        let spec = k.spec.take();
        k.vistos = None;
        if spec.as_ref().map_or(!bloques, |spec| k.sin_cota || spec.accesos == 0) {
            return self.o_motivo(Err(Motivo::suelto("no se puede comprobar antes del bucle que todos los índices caben en sus tablas")));
        }
        let mut guardas: Vec<String> = Vec::new();
        for g in spec.map_or(vec!["true".into()], |s| s.guardas) {
            if !guardas.contains(&g) {
                guardas.push(g);
            }
        }
        k.push(format!("if ({}) {{", guardas.join(" && ")));
        k.lines.extend(dentro);
        k.push("}");
        k.finish();
        let corte = k.lines.iter().position(|l| l.trim_start() == CORTE)?;
        let siempre = k.lines[..corte].join("\n").replace("osir_fma(", "osir_fma_x(");
        let mut rapida = k.lines[corte + 1..].join("\n");
        if let Some((texto, ..)) = &testigo {
            rapida = format!("{rapida}\n{texto}");
        }
        // Sin saber que ningún paso puede dar un subnormal, no hay teselas de estas.
        let (mut rapida, duda) = self.o_motivo(granos::sin_sobras(&rapida, &k.capturas_f32()).ok_or(Motivo::suelto(SUBNORMALES)))?;
        if let Some((_, probadas, a)) = &testigo {
            let desde = rapida.find(&format!("\t\tfloat {a} = 0.0f;"))?;
            probadas.iter().all(|p| rapida[desde..].contains(p.as_str())).then_some(())?;
            rapida.truncate(desde);
        }
        let rapida = rapida.replace("osir_fma(", "osir_fma_d(");
        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);
        let cuantas = match &f.n {
            Expr::Lit(Literal::UInt(c), _) if bloques => c.to_string(),
            _ => self.o_motivo(dato(&k, &bufs, &n).ok_or(Motivo::suelto(N_CALCULADO)))?,
        };
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let base = if k.ranged { "osir_base" } else { "0ul" };
        *self.out.fila.borrow_mut() = Some(f.n.clone());
        let duda = if memoria.is_empty() || bloques {
            format!("\t\tif (simd_any({duda})) osir_hecho = false;\n")
        } else {
            let todas: Vec<String> = (0..hilos / 32).map(|i| format!("osir_dudas[{i}]")).collect();
            format!(
                "\t\tosir_dudas[osir_sg] = simd_any({duda}) ? 1u : 0u;\n\
                 \t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 \t\tif (({}) != 0u) osir_hecho = false;\n",
                todas.join(" | ")
            )
        };
        let fname = &self.func.name;
        let mut text = String::new();
        let _ = writeln!(
            text,
            "#ifndef OSIR_SHFL_XOR\n#define OSIR_SHFL_XOR\n\
             template <class T> static inline T osir_shfl_xor(T v, uint o) {{ return simd_shuffle_xor(v, ushort(o)); }}\n\
             #endif\n\
             // Generic Metal kernel lowered from RVSDG `par_for` in `{fname}`, con ocho cadenas por salida\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]]) {{\n\
             \t// osir-lanes 32: {que}\n\
             \t// osir-grupo {hilos} {r} {t} {cuantas}: hilos de cada grupo, y sus filas de pesos y de entrada\n\
             {memoria}\
             \tconst uint osir_lid = osir_tid % {junto}u, osir_lane = osir_tid % 32u, osir_sg = osir_lid / 32u;\n\
             \t(void)osir_sg;\n\
             {sub_decl}\
             {prologo_directo}\
             \tconst ulong osir_lo = {base};\n\
             \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
             \tconst ulong osir_n = (ulong)({n});\n\
             \tbool osir_ok = osir_n != 0ul && osir_n <= 4294967295ul && osir_hi <= 4294967295ul;\n\
             \t// Filas de entrada [ta, tb] y de pesos [oa, ob): una sola de entrada, o todas enteras.\n\
             \tconst ulong osir_ta = osir_ok ? (ulong)((uint)osir_lo / (uint)osir_n) : 0ul;\n\
             \tconst ulong osir_tb = osir_ok ? (ulong)((uint)(osir_hi - 1ul) / (uint)osir_n) : 0ul;\n\
             \tconst bool osir_una = osir_ta == osir_tb;\n\
             \tosir_ok = osir_ok && (osir_una || (osir_lo == osir_ta * osir_n && osir_hi == (osir_tb + 1ul) * osir_n));\n\
             \tconst ulong osir_oa = osir_una ? osir_lo - osir_ta * osir_n : 0ul;\n\
             \tconst ulong osir_ob = osir_una ? osir_hi - osir_ta * osir_n : osir_n;\n\
             \tconst ulong osir_no = (osir_ob - osir_oa + {mas_r}ul) / {junto_r}ul, osir_nt = (osir_tb - osir_ta + {junto_t}ul) / {junto_t}ul;\n\
             \t// Una tesela tras otra, o un elemento por hilo si no se puede ir por teselas.\n\
             \tconst ulong osir_fin_k = osir_ok ? osir_no * osir_nt : (ulong)n;\n\
             \tconst ulong osir_salto = osir_ok ? (ulong)((osir_hilos + {mas_junto}u) / {junto}u) : (ulong)osir_hilos;\n\
             \tfor (ulong osir_k = osir_ok ? (ulong)(osir_tid / {junto}u) : (ulong)osir_tid; osir_k < osir_fin_k; osir_k += osir_salto) {{\n\
             \t\tconst ulong osir_o0 = osir_ok ? osir_oa + (ulong)((uint)osir_k % (uint)osir_no) * {junto_r}ul : 0ul;\n\
             \t\tconst ulong osir_t0 = osir_ok ? osir_ta + (ulong)((uint)osir_k / (uint)osir_no) * {junto_t}ul : 0ul;\n\
             \t\tbool osir_hecho = false;\n\
             \t\tif (osir_ok) {{\n\
             \t\tconst uint osir_antes = sub;\n\
             \t\tuint osir_leido = 0xffffffffu;\n\
             \t\tsub = 0u;\n\
             {rapida}\n\
             {duda}\
             \t\tsub = osir_antes;\n\
             \t\t}}\n\
             \t\tfor (ulong osir_e = osir_ok ? (ulong)osir_lid : 0ul; !osir_hecho && osir_e < (osir_ok ? {salidas}ul : 1ul); osir_e += {junto}ul) {{\n\
             \t\tconst ulong osir_o = osir_o0 + osir_e % {junto_r}ul, osir_t = osir_t0 + osir_e / {junto_r}ul;\n\
             \t\tif (osir_ok && (osir_o >= osir_ob || osir_t > osir_tb)) continue;\n\
             \t\tconst uint gid = osir_ok ? (uint)(osir_t * osir_n + osir_o - osir_lo) : (uint)osir_k;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            desc = describe(&bufs),
            que = if memoria.is_empty() { "ocho hilos por salida" } else { "matrices de 8 x 8" },
            mas_r = junto_r - 1,
            mas_junto = junto - 1,
            salidas = junto_r * junto_t,
        );
        let kernel = MetalKernel {
            function: fname.clone(),
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 32,
            tile: r * t,
        };
        Some((text, kernel, k.subn))
    }
}
