//! Bucles por filas: `par_map`/`par_for` cuyo cuerpo separa el índice `e` en fila `e / C`
//! y columna `e % C`, con `C` literal. Si el cuerpo es una reducción estricta, `C` puede ser
//! cualquier valor de fuera del bucle.
//!
//! Con un solo bucle la columna vuelve a cero cada `C` elementos, así que LLVM no puede
//! vectorizar `s[e % C]` ni sacar del bucle lo que solo depende de la fila, y cada lectura
//! comprueba sus límites. Aquí hay un bucle de filas y otro de columnas: la división y el
//! resto desaparecen, lo que depende de la fila se calcula una vez y los límites de cada
//! lectura se comprueban una vez por fila.
//!
//! Con una suma por grupos en cada columna solo se gana lo de los límites ([`groups`]). Si las
//! filas las dice una lista, se piden a la memoria por adelantado ([`ahead`]).

use super::row_folds::Lane;
use super::*;

mod ahead;
mod groups;

/// Filas más cortas no llenan los registros de una vuelta vectorizada.
const MIN_WIDTH: u64 = 16;
/// Con una reducción en cada columna basta con llenar un registro.
const MIN_LANES: u64 = 8;

/// Papel de un valor del cuerpo.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    /// `e / C`.
    Quot,
    /// `(e / C) * C`.
    Base,
    /// `e % C`.
    Col,
    /// Solo depende de la fila.
    Row,
    /// Cambia con el elemento.
    Elem,
}

pub(super) struct Tile {
    /// Literal o valor de fuera del bucle.
    width: Expr,
    /// El cuerpo es una reducción estricta por columna, o una suma por grupos.
    folds: bool,
    /// Lo segundo.
    groups: bool,
    /// Nodos que no dependen de la columna o son la columna, en orden.
    roles: Vec<(NodeId, String, Role)>,
    /// Slices leídos en `s[e]`.
    by_index: Vec<Rc<SliceV>>,
}

fn vars_of(kind: &NodeKind) -> Vec<String> {
    let mut vars = Vec::new();
    for_each_expr_in_kind(kind, &mut |e| collect_expr_vars(e, &mut vars));
    vars
}

impl Em<'_> {
    /// ¿Escribe `lp` en memoria que su cuerpo no lee? La salida es un parámetro disjunto de
    /// los demás o un búfer de la función, y ninguna lectura usa el mismo puntero: un grafo
    /// con `reuse(buffers)` puede escribir donde lee.
    pub(super) fn writes_apart(&self, b: &Body, lp: &LoopParts, out: &SliceV) -> bool {
        if self.slice_private_to_loop(b, lp, &out.name) {
            return true;
        }
        if !out.attrs.noalias && !self.local_allocs.contains(&out.name) {
            return false;
        }
        let to = out.mem.ptrs();
        let mut names = Vec::new();
        names.extend(lp.in_slice.iter().filter_map(|e| if let Expr::Var(v) = e { Some(v.clone()) } else { None }));
        self.region_slices(lp.body, &mut names);
        names.iter().all(|n| match b.vals.get(n) {
            Some(V::Slice(sv)) => sv.mem.ptrs().iter().all(|p| !to.contains(p)),
            _ => true,
        })
    }

    /// Nombres que se indexan en la región y en las de dentro.
    fn region_slices(&self, rid: RegionId, names: &mut Vec<String>) {
        let reg = self.module.region(rid);
        let mut pairs = Vec::new();
        for &id in &reg.nodes {
            let kind = &self.module.node(id).kind;
            for_each_expr_in_kind(kind, &mut |e| index_pairs(e, &mut pairs));
            for r in child_regions(kind) {
                self.region_slices(r, names);
            }
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        names.extend(pairs.into_iter().map(|(s, _)| s));
    }

    /// Función de escalares a un escalar que solo calcula: LLVM la mete en el bucle.
    fn is_scalar_call(&self, callee: &str) -> bool {
        self.module.find_function(callee).is_some_and(|f| {
            f.params.iter().all(|(_, ty)| matches!(ty, TypeExpr::Bool | TypeExpr::Int { .. } | TypeExpr::Float { .. })) && f.returns.len() == 1 && self.region_is_streaming(f.body)
        })
    }

    pub(super) fn tile_of(&self, b: &Body, lp: &LoopParts, out: &SliceV) -> Option<Tile> {
        if !matches!(lp.kind, LoopKind::Map | LoopKind::For)
            || lp.init.is_some()
            || !lp.extra_accs.is_empty()
            || lp.segment.is_some()
            || lp.spans.is_some()
            || b.spec.is_some()
            || !b.fixed.is_empty()
            || self.whole
            || !self.writes_apart(b, lp, out)
        {
            return None;
        }
        let reg = self.module.region(lp.body);
        let idx = lp.idx_var.as_str();
        let mut role: HashMap<&str, Role> = HashMap::from([(idx, Role::Elem)]);
        if let Some(v) = &lp.elem_var {
            role.insert(v, Role::Elem);
        }
        let outer: HashSet<&String> = reg.nodes.iter().flat_map(|&id| &self.module.node(id).bindings).collect();
        let mut width: Option<Expr> = None;
        let mut same = |c: &Expr| {
            let ok = match c {
                Expr::Lit(Literal::UInt(c), _) => (MIN_LANES..=1 << 31).contains(c),
                Expr::Var(v) => v != idx && !outer.contains(v) && matches!(b.vals.get(v), Some(V::S(_, TypeExpr::Int { signed: false, width: IntWidth::W64, .. }))),
                _ => false,
            };
            ok && match (width.get_or_insert_with(|| c.clone()), c) {
                (Expr::Lit(a, _), Expr::Lit(c, _)) => a == c,
                (Expr::Var(a), Expr::Var(c)) => a == c,
                _ => false,
            }
        };
        let (mut folds, mut groups) = (false, false);
        let mut roles = Vec::new();
        let mut split = false;
        for &id in &reg.nodes {
            let node = self.module.node(id);
            let [dst] = node.bindings.as_slice() else { return None };
            let is = |v: &str, r: Role| role.get(v) == Some(&r);
            let mut r = None;
            if let NodeKind::PrimOp { name, args, sem } = &node.kind
                && matches!(sem, None | Some(OpSem::Int(IntSem::Wrap | IntSem::Trap)))
            {
                r = match (name.as_str(), args.as_slice()) {
                    ("u64.div", [Expr::Var(v), c]) if v == idx && same(c) => Some(Role::Quot),
                    ("u64.rem", [Expr::Var(v), c]) if v == idx && same(c) => Some(Role::Col),
                    ("u64.mul", [Expr::Var(v), c] | [c, Expr::Var(v)]) if is(v, Role::Quot) && same(c) => Some(Role::Base),
                    ("u64.sub", [Expr::Var(v), Expr::Var(w)]) if v == idx && is(w, Role::Base) => Some(Role::Col),
                    _ => None,
                };
            }
            split |= r.is_some();
            let r = r.unwrap_or_else(|| {
                let mut vars = vars_of(&node.kind);
                vars.extend(child_regions(&node.kind).into_iter().flat_map(|r| count_var_uses(self.module, r).into_keys()));
                let fixed = vars.iter().all(|v| !matches!(role.get(v.as_str()), Some(Role::Elem | Role::Col)));
                if fixed { Role::Row } else { Role::Elem }
            });
            let simple = match &node.kind {
                NodeKind::Const { .. } | NodeKind::Cast { .. } | NodeKind::PrimOp { .. } => true,
                NodeKind::Call { callee, region_args, .. } => region_args.is_empty() && self.is_scalar_call(callee),
                // Una reducción que solo depende de la fila se hace una vez por fila.
                NodeKind::Fold { .. } if r == Role::Row => true,
                NodeKind::Fold { op: ReduceOp::Add | ReduceOp::Mul, acc_ty: TypeExpr::Float { sem, .. }, .. } if !folds && (*sem == FloatSem::Ieee754 || self.across) => {
                    folds = true;
                    true
                }
                kind if !folds && self.sums_groups(kind) => {
                    (folds, groups) = (true, true);
                    true
                }
                _ => false,
            };
            if !simple {
                return None;
            }
            role.insert(dst, r);
            if r != Role::Elem {
                roles.push((id, dst.clone(), r));
            }
        }
        let width = width?;
        // Con grupos se calcula dónde cae la última columna, y no puede desbordar.
        let widths = if groups { MIN_LANES..=1 << 31 } else { MIN_WIDTH..=u64::MAX };
        if !split {
            return None;
        }
        match &width {
            Expr::Lit(Literal::UInt(c), _) if widths.contains(c) => {}
            Expr::Var(_) if !groups => {}
            _ => return None,
        }
        // Lecturas `s[e]`: dentro si el final del bucle lo está.
        let mut pairs = Vec::new();
        for &id in &reg.nodes {
            for_each_expr_in_kind(&self.module.node(id).kind, &mut |e| index_pairs(e, &mut pairs));
        }
        for e in terminator_exprs(&reg.term) {
            index_pairs(e, &mut pairs);
        }
        let mut by_index: Vec<Rc<SliceV>> = Vec::new();
        for (s, x) in pairs {
            let Some(V::Slice(sv)) = b.vals.get(&s) else { return None };
            if sv.atomic.is_some() {
                return None;
            }
            if x == idx && !by_index.iter().any(|o| o.name == sv.name) {
                by_index.push(sv.clone());
            }
        }
        Some(Tile { width, folds, groups, roles, by_index })
    }

    /// El bucle `[lo, hi)` por filas. `lo` puede caer a mitad de una fila: esa parte la
    /// hace el bucle de siempre. Con ancho dinámico, si `c < MIN_WIDTH` (incluido `c == 0`),
    /// corre el bucle sin partir.
    pub(super) fn gen_tiled(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), t: &Tile, input: Option<&Rc<SliceV>>, out: &Rc<SliceV>) -> LResult<()> {
        if t.folds {
            return self.gen_tiled_folds(b, lp, (lo, hi), t, input, out);
        }
        let lit_c = match t.width {
            Expr::Lit(Literal::UInt(c), _) => Some(c),
            _ => None,
        };
        let c_reg = self.index_reg(b, &t.width)?;
        let k = self.id();
        let (l_start, l_plain, l_rows, l_done) = (format!("tstart{k}"), format!("tplain{k}"), format!("trows{k}"), format!("tdone{k}"));
        if lit_c.is_none() {
            let wide = format!("%twide{k}");
            emit(b, format!("{wide} = icmp uge i64 {c_reg}, {MIN_WIDTH}"));
            emit(b, format!("br i1 {wide}, label %{l_start}, label %{l_plain}"));
            block(b, &l_plain);
            self.whole = true;
            let plain = self.gen_slice_loop_g(b, lp, Some(lo), Some(hi), None, None);
            self.whole = false;
            plain?;
            emit(b, format!("br label %{l_done}"));
            block(b, &l_start);
        }
        let mut from = lo.to_string();
        if lo != "0" {
            self.decl("declare i64 @llvm.umin.i64(i64, i64)".into());
            if let Some(c) = lit_c {
                let [up, q, r, e] = ["tup", "tq", "tr", "thead"].map(|n| self.tmp(n));
                emit(b, format!("{up} = add i64 {lo}, {}", c - 1));
                emit(b, format!("{q} = udiv i64 {up}, {c}"));
                emit(b, format!("{r} = mul i64 {q}, {c}"));
                emit(b, format!("{e} = call i64 @llvm.umin.i64(i64 {r}, i64 {hi})"));
                self.whole = true;
                let head = self.gen_slice_loop_g(b, lp, Some(lo), Some(&e), None, None);
                self.whole = false;
                head?;
                from = e;
            } else {
                // Sin desbordamiento para cualquier `lo <= hi` y `c >= MIN_WIDTH`.
                let [has, c0, rem, zero, step, avail, hlen, e] = ["thas", "tc0", "trem", "tz", "tstep", "tavail", "thlen", "thead"].map(|n| self.tmp(n));
                let l_head = format!("thead{k}");
                emit(b, format!("{has} = icmp ult i64 {lo}, {hi}"));
                emit(b, format!("br i1 {has}, label %{l_head}, label %{l_done}"));
                block(b, &l_head);
                emit(b, format!("{c0} = urem i64 {lo}, {c_reg}"));
                emit(b, format!("{rem} = sub nuw i64 {c_reg}, {c0}"));
                emit(b, format!("{zero} = icmp eq i64 {c0}, 0"));
                emit(b, format!("{step} = select i1 {zero}, i64 0, i64 {rem}"));
                emit(b, format!("{avail} = sub nuw i64 {hi}, {lo}"));
                emit(b, format!("{hlen} = call i64 @llvm.umin.i64(i64 {step}, i64 {avail})"));
                emit(b, format!("{e} = add nuw i64 {lo}, {hlen}"));
                self.whole = true;
                let head = self.gen_slice_loop_g(b, lp, Some(lo), Some(&e), None, None);
                self.whole = false;
                head?;
                from = e;
            }
        }
        let [some, q0, q1, end] = ["some", "q0", "q1", "end"].map(|n| format!("%t{n}{k}"));
        emit(b, format!("{some} = icmp ult i64 {from}, {hi}"));
        emit(b, format!("br i1 {some}, label %{l_rows}, label %{l_done}"));
        block(b, &l_rows);
        // Lo que se lee en `s[e]` cabe entero, o alguna vuelta atraparía.
        for sv in &t.by_index {
            let ok = self.tmp("hb");
            emit(b, format!("{ok} = icmp ule i64 {hi}, {}", sv.len));
            self.trap_unless(b, &ok);
        }
        emit(b, format!("{q0} = udiv i64 {from}, {c_reg}"));
        emit(b, format!("{q1} = udiv i64 {hi}, {c_reg}"));
        emit(b, format!("{end} = mul nuw i64 {q1}, {c_reg}"));
        let ahead = lit_c.map(|_| self.rows_ahead(b, lp, t, &q1));
        let f = self.loop_begin(b, &q0, &q1, "i64", false, &[], &[], lp.body);
        let row = f.iv.clone();
        if let (Some(c), Some(ahead)) = (lit_c, ahead.as_ref()) {
            self.ask_ahead(b, t, ahead, &row, c)?;
        }
        self.gen_tile_row(b, lp, t, &row, ("0", &c_reg), input, out)?;
        self.loop_end(b, f, &[]);
        // Fila final incompleta.
        let (l_tail, rest, any) = (format!("ttail{k}"), format!("%trest{k}"), format!("%tany{k}"));
        emit(b, format!("{rest} = sub nuw i64 {hi}, {end}"));
        emit(b, format!("{any} = icmp ne i64 {rest}, 0"));
        emit(b, format!("br i1 {any}, label %{l_tail}, label %{l_done}"));
        block(b, &l_tail);
        self.gen_tile_row(b, lp, t, &q1, ("0", &rest), input, out)?;
        emit(b, format!("br label %{l_done}"));
        block(b, &l_done);
        self.chosen.push(Strategy::RowLoops);
        Ok(())
    }

    /// Con una reducción por columna lo que cuesta es la reducción: un solo bucle de filas,
    /// con las incompletas dentro. Si el ancho no llena un registro, el bucle de siempre.
    fn gen_tiled_folds(&mut self, b: &mut Body, lp: &LoopParts, (lo, hi): (&str, &str), t: &Tile, input: Option<&Rc<SliceV>>, out: &Rc<SliceV>) -> LResult<()> {
        for f in ["umin", "umax"] {
            self.decl(format!("declare i64 @llvm.{f}.i64(i64, i64)"));
        }
        let c = self.index_reg(b, &t.width)?;
        let k = self.id();
        let [some, q0, q1, r, part, up, first, upto, c0, c1, next] = ["some", "q0", "q1", "r", "part", "up", "first", "upto", "c0", "c1", "next"].map(|n| format!("%t{n}{k}"));
        let [l_some, l_rows, l_plain, l_done] = ["tany", "tlines", "tplain", "tdone"].map(|n| format!("{n}{k}"));
        emit(b, format!("{some} = icmp ult i64 {lo}, {hi}"));
        emit(b, format!("br i1 {some}, label %{l_some}, label %{l_done}"));
        block(b, &l_some);
        let literal = matches!(t.width, Expr::Lit(..));
        if !literal {
            let wide = format!("%twide{k}");
            emit(b, format!("{wide} = icmp uge i64 {c}, {MIN_LANES}"));
            emit(b, format!("br i1 {wide}, label %{l_rows}, label %{l_plain}"));
            block(b, &l_plain);
            self.whole = true;
            let plain = self.gen_slice_loop_g(b, lp, Some(lo), Some(hi), None, None);
            self.whole = false;
            plain?;
            emit(b, format!("br label %{l_done}"));
            block(b, &l_rows);
        }
        for sv in &t.by_index {
            let ok = self.tmp("hb");
            emit(b, format!("{ok} = icmp ule i64 {hi}, {}", sv.len));
            self.trap_unless(b, &ok);
        }
        emit(b, format!("{q0} = udiv i64 {lo}, {c}"));
        emit(b, format!("{r} = urem i64 {hi}, {c}"));
        emit(b, format!("{part} = icmp ne i64 {r}, 0"));
        emit(b, format!("{up} = zext i1 {part} to i64"));
        emit(b, format!("{q1}.w = udiv i64 {hi}, {c}"));
        emit(b, format!("{q1} = add nuw i64 {q1}.w, {up}"));
        let f = self.loop_begin(b, &q0, &q1, "i64", false, &[], &[], lp.body);
        let row = f.iv.clone();
        // Columnas de la fila que caen en `[lo, hi)`.
        emit(b, format!("{first} = mul nuw i64 {row}, {c}"));
        emit(b, format!("{upto} = call i64 @llvm.umax.i64(i64 {first}, i64 {lo})"));
        emit(b, format!("{c0} = sub nuw i64 {upto}, {first}"));
        emit(b, format!("{next} = sub nuw i64 {hi}, {first}"));
        emit(b, format!("{c1} = call i64 @llvm.umin.i64(i64 {next}, i64 {c})"));
        self.gen_tile_row(b, lp, t, &row, (if lo == "0" { "0" } else { &c0 }, &c1), input, out)?;
        self.loop_end(b, f, &[]);
        emit(b, format!("br label %{l_done}"));
        block(b, &l_done);
        self.chosen.push(Strategy::RowLoops);
        Ok(())
    }

    /// Las columnas `[lo, n)` de la fila `q`.
    #[allow(clippy::too_many_arguments)]
    fn gen_tile_row(&mut self, b: &mut Body, lp: &LoopParts, t: &Tile, q: &str, (lo, n): (&str, &str), input: Option<&Rc<SliceV>>, out: &Rc<SliceV>) -> LResult<()> {
        let u64_ = TypeExpr::u64_wrap;
        let width = self.index_reg(b, &t.width)?;
        let start = self.tmp("trow");
        emit(b, format!("{start} = mul nuw i64 {q}, {width}"));
        let set = |b: &mut Body, id: NodeId, name: &String, v: V| {
            b.vals.insert(name.clone(), v.clone());
            b.fixed.insert(id, v);
        };
        for (id, name, role) in &t.roles {
            let v = match role {
                Role::Quot => V::S(q.to_string(), u64_()),
                Role::Base => V::S(start.clone(), u64_()),
                Role::Row => {
                    let node = self.module.node(*id).clone();
                    self.cur_node = Some(*id);
                    let mut vals = self.gen_node(b, &node)?;
                    vals.pop().ok_or_else(|| self.err("row value without result"))?
                }
                Role::Col | Role::Elem => continue,
            };
            set(b, *id, name, v);
        }
        let cols: Vec<(NodeId, String)> = t.roles.iter().filter(|(_, _, r)| *r == Role::Col).map(|(id, name, _)| (*id, name.clone())).collect();
        let mut lo = lo.to_string();
        if t.folds && !t.groups {
            let lane = Lane { cols: &cols, start: &start };
            if let Some(f) = self.row_fold_of(b, lp, out, Some(&lane))? {
                lo = self.gen_row_folds(b, lp, (&lo, n), &f, out, Some(&lane))?;
            }
        }
        let hoists = match cols.first() {
            Some((_, name)) => self.hoist_candidates(b, lp.body, name, &lo, false),
            None => Vec::new(),
        };
        if t.groups {
            // Los índices de una columna cualquiera, solo para saber qué se lee.
            let snap = (b.out.len(), b.vals.clone(), b.fixed.clone());
            for (id, name) in &cols {
                set(b, *id, name, V::S("%tcol".into(), u64_()));
            }
            let windows = self.column_windows(b, lp, &t.roles, "%tcol", &mut Vec::new());
            b.out.truncate(snap.0);
            (b.vals, b.fixed) = (snap.1, snap.2);
            self.check_last_column(b, &windows?, n);
        }
        let deferring = self.defers_traps(b, lp);
        let f = self.loop_begin(b, &lo, n, "i64", false, &[], &hoists, lp.body);
        let col = f.iv.clone();
        if deferring {
            self.defer_open(b);
        }
        let mut deferred = b.defer.take();
        for (id, name) in &cols {
            set(b, *id, name, V::S(col.clone(), u64_()));
        }
        let e = self.tmp("te");
        emit(b, format!("{e} = add nuw i64 {start}, {col}"));
        b.vals.insert(lp.idx_var.clone(), V::S(e.clone(), u64_()));
        for sv in &t.by_index {
            b.proven.insert((sv.name.clone(), e.clone()));
        }
        if let (Some(v), Some(sv)) = (&lp.elem_var, input) {
            let x = if matches!(sv.elem, TypeExpr::Named(_)) { V::Rec(sv.clone(), e.clone(), Vec::new()) } else { self.load_at(b, sv, None, &e)? };
            b.vals.insert(v.clone(), x);
        }
        let mut made = Vec::new();
        if t.groups {
            let windows = self.column_windows(b, lp, &t.roles, &col, &mut made)?;
            self.assume_windows(b, &windows);
        }
        b.depth += 1;
        b.defer = deferred;
        let vals = self.gen_region(b, lp.body);
        deferred = b.defer.take();
        b.depth -= 1;
        for id in t.roles.iter().map(|(id, ..)| id).chain(&made) {
            b.fixed.remove(id);
        }
        let vals: Vec<V> = vals?.into_iter().filter(|v| !matches!(v, V::Tok)).collect();
        match vals.as_slice() {
            [v @ V::S(w, ty)] => {
                if matches!(out.elem, TypeExpr::Named(_)) {
                    self.store_record(b, out, &e, v, self.nt == Some(true))?;
                } else {
                    self.store_at(b, out, &e, w, ty, self.nt == Some(true))?;
                }
            }
            [v] if matches!(out.elem, TypeExpr::Named(_)) => self.store_record(b, out, &e, v, self.nt == Some(true))?,
            _ => return Err(self.err("loop body must yield one value to write")),
        }
        let edges = (f.pre.clone(), f.ph_end.clone(), f.l_latch.clone());
        self.loop_end(b, f, &[]);
        if let Some(d) = deferred {
            self.defer_close(b, d, &edges.0, &edges.1, &edges.2);
        }
        b.pending.retain(|(_, _, r)| *r != lp.body);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn dynamic_width_tiles_hoist_row_bounds_and_keep_small_fallback() {
        let src = r#"module t v1
fn f<R0,R1,RY>(
    x: slice<R0,shr,f32<ieee754>>, b: slice<R1,shr,f32<ieee754>>,
    y: slice<RY,mut,f32<ieee754>>, w: u64<wrap>, c: u64<wrap>, sy: st<RY>
) -> (sy1: st<RY>) where disjoint(R0,RY), disjoint(R1,RY) {
    %s = par_for<RY>(out = (y,sy)) |%e| {
        %i = u64.div<wrap>(%e,c)
        %f = u64.mul<wrap>(%i,c)
        %j = u64.sub<wrap>(%e,%f)
        %row = u64.div<wrap>(%i,w)
        %base = u64.mul<wrap>(%row,c)
        %idx = u64.add<wrap>(%base,%j)
        %r = f32.add<ieee754>(x[%idx],b[%j])
        yield %r
    }
    return (%s)
}
"#;
        let m = osir_core::parser::parse_module(src).unwrap();
        let plan = osir_plan::plan_module(&m, osir_plan::PlanOptions::default());
        let ll = crate::emit_llvm_ir(&m, &plan).unwrap();
        assert!(ll.contains("icmp uge i64 %c, 16"), "debe guardar ancho dinámico >= 16:\n{ll}");
        assert!(ll.contains("tplain"), "debe conservar el bucle general para c < 16 (y c == 0)");
        assert!(ll.contains("trows"), "debe bajar a bucle por filas con ancho dinámico");
    }
}
