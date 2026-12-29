//! El traductor: de los bucles paralelos del RVSDG a [`Nucleo`]. Uno para todas las GPU.
//!
//! Aquí se decide qué significa cada operación (cuándo atrapa, dónde satura, qué da un NaN) y se rechaza lo que la [`Ficha`] dice
//! que la GPU no tiene. Cómo se calcula en esa GPU lo deciden los [`super::pasos`], y cómo se escribe, quien escribe.

use super::ayudas::Ayuda;
use super::ficha::Ficha;
use super::nucleo::*;
use crate::generic::LowerError;
use crate::metal::{
    CONSECUENCIA, GpuLimit, Limites, MetalBuffer, MetalKernelKind, MetalThreads, TRAP_DIV_BY_ZERO,
    TRAP_INT_OVERFLOW, TRAP_INVALID_CAST, TRAP_SHIFT_OVERFLOW, bits_cast_type, int_bits, int_parts, merge_types, pasa, prefix_type,
    prim_result_type, reduce_tree_ok,
};
use osir_core::facts::{child_regions, terminator_exprs};
use osir_core::half::{f16_from_f64, f16_from_int};
use osir_core::*;
use osir_plan::*;
use std::cell::RefCell;
use std::collections::HashMap;

type Baja<T> = Result<T, LowerError>;
type Tipos = HashMap<String, TypeExpr>;

/// Los kernels de un módulo, sin pasos ni dialecto.
pub(crate) fn modulo(m: &Module, plan: &ModulePlan, f: &'static Ficha) -> Baja<Vec<Nucleo>> {
    let mut salida = Salida { f, nucleos: vec![], limites: None };
    salida.modulo(m, plan)?;
    Ok(salida.nucleos)
}

/// Todo lo que la GPU no admite de un módulo: el mismo traductor, que apunta y sigue.
pub(crate) fn limites(m: &Module, plan: &ModulePlan, f: &'static Ficha) -> Vec<GpuLimit> {
    let mut salida = Salida { f, nucleos: vec![], limites: Some(Default::default()) };
    salida.modulo(m, plan).expect("con límites no se para");
    salida.limites.take().unwrap_or_default().into_inner().0
}

struct Salida {
    f: &'static Ficha,
    nucleos: Vec<Nucleo>,
    limites: Option<RefCell<Limites>>,
}

impl Salida {
    fn modulo(&mut self, m: &Module, plan: &ModulePlan) -> Baja<()> {
        for (func, fplan) in m.functions.iter().zip(&plan.functions) {
            let r = self.funcion(m, func, fplan);
            pasa(self.limites.as_ref(), &func.name, r)?;
        }
        Ok(())
    }

    fn funcion(&mut self, m: &Module, func: &FnDecl, fplan: &FunctionPlan) -> Baja<()> {
        let mayor = self.f.max_grupo;
        let grupo = fplan.gpu_threadgroup_size.unwrap_or(256).min(mayor);
        let f = self.f;
        let mut r = Recorre { m, f, func, grupo, nucleos: &mut self.nucleos, limites: self.limites.as_ref(), k_idx: 0, at: Some(func.span) };
        if fplan.kernel == Kernel::BatchDotF32 {
            let p = |i: usize| func.params.get(i).map(|(n, _)| n.clone()).unwrap_or_default();
            r.batch_dot(NodeId(0), func.name.clone(), [p(0), p(1), p(2), p(3)], f.consulta_en_grupo);
            return Ok(());
        }
        if !grupo.is_power_of_two() {
            return Err(r.err(format!("{} workgroup size {grupo} must be a power of two <= {mayor}", f.nombre)));
        }
        if func.where_clauses.iter().any(|w| matches!(w, WhereClause::Compress { .. })) {
            return Err(r.err("compressed slices require Metal or CPU"));
        }
        let mut types: Tipos = func.params.iter().cloned().collect();
        r.region(func.body, &mut types).map(|_| ()).map_err(|e| r.placed(e))
    }
}

/// El tipo de un registro o de un escalar, si la GPU lo tiene.
pub(crate) fn tipo(m: &Module, f: &Ficha, t: &TypeExpr) -> Result<Tipo, String> {
    Ok(match t {
        TypeExpr::Bool => Tipo::Bool,
        TypeExpr::Float { width: FloatWidth::F16, .. } => Tipo::Real(16),
        TypeExpr::Float { width: FloatWidth::F32, .. } => Tipo::Real(32),
        TypeExpr::Float { .. } if f.f64 => Tipo::Real(64),
        TypeExpr::Float { .. } => return Err(sin_f64(f)),
        TypeExpr::Int { width: IntWidth::W128, .. } => return Err(format!("128-bit integers are not supported on {}", f.nombre)),
        TypeExpr::Int { signed, width, .. } => Tipo::Int { signo: *signed, bits: int_bits(*width) },
        TypeExpr::Named(n) => {
            registro(m, f, n)?;
            Tipo::Reg(n.as_str().into())
        }
        other => return Err(format!("type `{other:?}` cannot be used inside a {} kernel", f.nombre)),
    })
}

fn sin_f64(f: &Ficha) -> String {
    format!("{} has no 64-bit floating point; lowering `f64` to `f32` would violate its numeric contract (use `f32`)", f.nombre)
}

/// Un registro va en memoria con el layout de C: todos sus campos tienen que caber en ella.
fn registro(m: &Module, f: &Ficha, n: &str) -> Result<(), String> {
    let d = m.find_type(n).ok_or_else(|| format!("unknown record type `{n}`"))?;
    for (campo, t) in &d.fields {
        let mal = |e: String| Err(format!("field `{campo}` of record `{n}`: {e}"));
        match t {
            TypeExpr::Bool => return mal(format!("{} storage buffers cannot store `bool` fields directly", f.nombre)),
            TypeExpr::Int { width: IntWidth::W8 | IntWidth::W16, .. } if !f.enteros_cortos => {
                return mal(format!("{} storage structs do not support 8-bit or 16-bit integer fields", f.nombre));
            }
            TypeExpr::Named(x) => registro(m, f, x)?,
            _ => {
                if let Err(e) = tipo(m, f, t) {
                    return mal(e);
                }
            }
        }
    }
    Ok(())
}

/// Lo que ocupa un tipo en memoria, como en C: bytes y alineamiento.
pub(crate) fn ocupa(m: &Module, t: &TypeExpr) -> (u32, u32) {
    match t {
        TypeExpr::Named(n) => {
            let campos = m.find_type(n).map_or(&[][..], |d| &d.fields);
            let (fin, al) = campos.iter().fold((0u32, 1), |(at, al), (_, t)| {
                let (n, a) = ocupa(m, t);
                (at.next_multiple_of(a) + n, al.max(a))
            });
            (fin.next_multiple_of(al), al)
        }
        TypeExpr::Float { width, .. } => {
            let n = match width {
                FloatWidth::F16 => 2,
                FloatWidth::F32 => 4,
                FloatWidth::F64 => 8,
            };
            (n, n)
        }
        TypeExpr::Int { width, .. } => (int_bits(*width) / 8, int_bits(*width) / 8),
        _ => (4, 4),
    }
}

/// El tipo de un elemento de un slice, si el kernel puede leerlo o escribirlo.
fn elemento(m: &Module, f: &Ficha, t: &TypeExpr, escribe: bool) -> Result<Tipo, String> {
    match t {
        TypeExpr::Bool => Err(format!("{} storage buffers cannot store `bool` elements directly (use `u32`)", f.nombre)),
        TypeExpr::Int { signed, width, .. } if escribe && !f.enteros_cortos && int_bits(*width) < 32 => {
            let (s, b) = (if *signed { "i" } else { "u" }, int_bits(*width));
            Err(format!("{} has no {b}-bit storage writes: writing to a `{s}{b}` slice would race across adjacent lanes", f.nombre))
        }
        TypeExpr::Float { .. } | TypeExpr::Int { .. } | TypeExpr::Named(_) => tipo(m, f, t),
        other => Err(format!("slice element `{other:?}` is not supported on {}", f.nombre)),
    }
}

fn atomico(f: &Ficha, cap: CapMode, t: &TypeExpr) -> Result<bool, String> {
    match (cap, t) {
        (CapMode::Atomic(AtomicOrd::Relaxed), TypeExpr::Int { width: IntWidth::W32, .. }) => Ok(true),
        (CapMode::Atomic(AtomicOrd::Relaxed), t) => Err(format!(
            "{} atomics are 32-bit integers: a kernel cannot read an `atomic(...)` slice of `{}`",
            f.nombre,
            osir_core::printer::fmt_type(t)
        )),
        (CapMode::Atomic(o), _) => {
            Err(format!("{} kernels read `atomic(...)` slices only with `relaxed` order, not `{}`", f.nombre, o.name()))
        }
        _ => Ok(false),
    }
}

enum Bucle {
    Map,
    For,
    Reduce { op: ReduceOp, acc_ty: TypeExpr, init: Expr },
}

/// Recorre lo que hace el host para saber el tipo de cada valor, y baja cada bucle paralelo que encuentra.
struct Recorre<'a> {
    m: &'a Module,
    f: &'static Ficha,
    func: &'a FnDecl,
    grupo: u32,
    nucleos: &'a mut Vec<Nucleo>,
    limites: Option<&'a RefCell<Limites>>,
    k_idx: usize,
    at: Option<Span>,
}

impl<'a> Recorre<'a> {
    fn err(&self, msg: impl Into<String>) -> LowerError {
        LowerError { function: self.func.name.clone(), message: msg.into(), at: self.at }
    }

    fn placed(&self, e: LowerError) -> LowerError {
        match self.at {
            Some(span) => e.at(span),
            None => e,
        }
    }

    fn pasa(&self, r: Baja<()>) -> Baja<()> {
        pasa(self.limites, &self.func.name, r.map_err(|e| self.placed(e)))
    }

    fn expr_ty(&self, e: &Expr, types: &Tipos) -> Option<TypeExpr> {
        match e {
            Expr::Var(n) => types.get(n).cloned(),
            Expr::Lit(_, t) => t.clone(),
            Expr::Index(b, _) => match self.expr_ty(b, types)? {
                TypeExpr::Slice { elem, .. } => Some(*elem),
                _ => None,
            },
            Expr::Field(b, f) => match self.expr_ty(b, types)? {
                TypeExpr::Named(n) => self.m.find_type(&n)?.fields.iter().find(|(x, _)| x == f).map(|(_, t)| t.clone()),
                _ => None,
            },
        }
    }

    fn slice_of(&self, e: &Expr, types: &Tipos, what: &str) -> Baja<(String, CapMode, TypeExpr)> {
        match e {
            Expr::Var(n) => match types.get(n) {
                Some(TypeExpr::Slice { cap, elem, .. }) => Ok((n.clone(), *cap, (**elem).clone())),
                _ => Err(self.err(format!("kernel {what} `{n}` is not a slice"))),
            },
            _ => Err(self.err(format!("kernel {what} must be a slice variable"))),
        }
    }

    fn next_name(&mut self, what: &str) -> String {
        let n = format!("{}_{what}_{}", self.func.name, self.k_idx);
        self.k_idx += 1;
        n
    }

    fn no_hay(&self, que: &str) -> Baja<()> {
        self.pasa(Err(self.err(format!("{que} is not lowered to {} yet", self.f.nombre))))
    }

    fn region(&mut self, rid: RegionId, types: &mut Tipos) -> Baja<Vec<Option<TypeExpr>>> {
        let m = self.m;
        for &nid in &m.region(rid).nodes {
            let node = m.node(nid);
            self.at = Some(node.span);
            let ramas: Vec<RegionId> = match &node.kind {
                NodeKind::Gamma { then_region, else_region, .. } => vec![*then_region, *else_region],
                NodeKind::Contract { fast, fallback, .. } => vec![*fast, *fallback],
                NodeKind::Variant { arms, otherwise, .. } => arms.iter().map(|(_, r)| *r).chain([*otherwise]).collect(),
                NodeKind::Alt { branches, .. } => branches.clone(),
                _ => vec![],
            };
            let tys: Vec<Option<TypeExpr>> = match &node.kind {
                _ if !ramas.is_empty() => {
                    let mut acc = Vec::new();
                    for r in ramas {
                        acc = merge_types(acc, self.region(r, &mut types.clone())?);
                    }
                    acc
                }
                NodeKind::ParMap { in_slice, out_slice, idx_var, elem_var, body, .. } => {
                    let r = self.par_loop(nid, Bucle::Map, Some((in_slice, elem_var)), out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::ParMapReduce { op, acc_ty, init, in_slice, out_slice, idx_var, elem_var, body, .. } => {
                    let lk = Bucle::Reduce { op: *op, acc_ty: acc_ty.clone(), init: init.clone() };
                    let r = self.par_loop(nid, lk, Some((in_slice, elem_var)), out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![Some(acc_ty.clone())]
                }
                NodeKind::ParFor { out_slice, idx_var, body, .. } => {
                    let r = self.par_loop(nid, Bucle::For, None, out_slice, idx_var, *body, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::ParCompact { .. } => {
                    self.no_hay("`par_compact`")?;
                    vec![Some(TypeExpr::u64_wrap())]
                }
                NodeKind::ParBlocks { .. } => {
                    self.no_hay("`par_blocks`")?;
                    vec![]
                }
                NodeKind::Call { callee, args, .. } if callee == BATCH_DOT_F32 => {
                    let r = self.batch_dot_call(nid, args, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::Call { callee, args, .. } if callee == RELU_F32 => {
                    let r = self.relu_call(nid, args, types);
                    self.pasa(r)?;
                    vec![]
                }
                NodeKind::ThetaWhile { inits, idx_var, acc_vars, body, .. } => {
                    let acc_tys: Vec<Option<TypeExpr>> = inits.iter().map(|e| self.expr_ty(e, types)).collect();
                    let mut dentro = types.clone();
                    dentro.insert(idx_var.clone(), TypeExpr::u64_wrap());
                    dentro.extend(acc_vars.iter().cloned().zip(&acc_tys).filter_map(|(v, t)| Some((v, t.clone()?))));
                    self.region(*body, &mut dentro)?;
                    acc_tys
                }
                NodeKind::ThetaSeq { in_slice, spans, segment, inits, idx_var, acc_vars, elem_var, body, .. } => {
                    if spans.is_some() {
                        self.no_hay("`theta_seq` with `spans`")?;
                    }
                    let mut dentro = types.clone();
                    if let Some((_, j)) = segment {
                        dentro.insert(j.clone(), TypeExpr::u64_wrap());
                    }
                    let acc_tys: Vec<Option<TypeExpr>> = inits.iter().map(|e| self.expr_ty(e, &dentro)).collect();
                    dentro.insert(idx_var.clone(), TypeExpr::u64_wrap());
                    dentro.extend(acc_vars.iter().cloned().zip(&acc_tys).filter_map(|(v, t)| Some((v, t.clone()?))));
                    if let Some(TypeExpr::Slice { elem, .. }) = self.expr_ty(in_slice, types) {
                        dentro.insert(elem_var.clone(), *elem);
                    }
                    self.region(*body, &mut dentro)?;
                    acc_tys
                }
                other => self.infer(other, types),
            };
            types.extend(node.bindings.iter().cloned().zip(tys).filter_map(|(b, t)| Some((b, t?))));
        }
        Ok(terminator_exprs(&m.region(rid).term).into_iter().map(|e| self.expr_ty(e, types)).collect())
    }

    fn infer(&self, kind: &NodeKind, types: &Tipos) -> Vec<Option<TypeExpr>> {
        let slice = |region: &str, cap, elem| TypeExpr::Slice { region: region.into(), cap, elem };
        let token = |r: &str| Some(TypeExpr::StateToken(r.into()));
        let parte = |s: &Expr| match self.expr_ty(s, types) {
            Some(TypeExpr::Slice { cap, elem, .. }) => Some((cap, elem)),
            _ => None,
        };
        match kind {
            NodeKind::Const { ty, .. } => vec![Some(ty.clone())],
            NodeKind::SliceLen { .. } => vec![Some(TypeExpr::u64_wrap())],
            NodeKind::Cast { target_ty, .. } => vec![Some(target_ty.clone())],
            NodeKind::PrimOp { name, sem, args } => {
                let at: Vec<Option<TypeExpr>> = args.iter().map(|a| self.expr_ty(a, types)).collect();
                vec![prim_result_type(name, sem.as_ref(), &at)]
            }
            NodeKind::FieldGet { base, field } => vec![self.expr_ty(&Expr::Field(Box::new(base.clone()), field.clone()), types)],
            NodeKind::RegionAlloc { region, elem_ty, .. } => {
                vec![Some(slice(region, CapMode::Mut, Box::new(elem_ty.clone()))), token(region)]
            }
            NodeKind::Load { slice, .. } | NodeKind::AtomicRmw { slice, .. } | NodeKind::AtomicCas { slice, .. } => {
                parte(slice).map_or(vec![], |(_, elem)| vec![Some(*elem)])
            }
            NodeKind::RegionSplit { slice: s, left, right, .. } => {
                parte(s).map_or(vec![], |(cap, elem)| vec![Some(slice(left, cap, elem.clone())), Some(slice(right, cap, elem))])
            }
            NodeKind::SliceSub { slice, .. } => vec![self.expr_ty(slice, types)],
            NodeKind::RegionFreeze { slice: s, frozen, .. } => {
                parte(s).map_or(vec![], |(_, elem)| vec![Some(slice(frozen, CapMode::Shr, elem)), token(frozen)])
            }
            NodeKind::RegionBytes { region, .. } => {
                let u8t = TypeExpr::Int { signed: false, width: IntWidth::W8, sem: IntSem::Wrap };
                vec![Some(slice(region, CapMode::Shr, Box::new(u8t))), token(region)]
            }
            NodeKind::RegionView { slice: s, view, elem_ty, .. } => parte(s).map_or(vec![], |(cap, _)| {
                let cap = if cap == CapMode::Shr { cap } else { CapMode::Mut };
                vec![Some(slice(view, cap, Box::new(elem_ty.clone()))), token(view)]
            }),
            NodeKind::Fold { acc_ty, .. } => vec![Some(acc_ty.clone())],
            NodeKind::Call { callee, .. } => {
                self.m.find_function(callee).map_or(vec![], |f| f.returns.iter().map(|(_, t)| Some(t.clone())).collect())
            }
            NodeKind::ForeignCall { callee, .. } => {
                self.m.find_foreign(callee).map_or(vec![], |f| f.returns.iter().map(|t| Some(t.clone())).collect())
            }
            _ => vec![],
        }
    }

    fn batch_dot_call(&mut self, nid: NodeId, args: &[Expr], types: &Tipos) -> Baja<()> {
        let [q, db, sc, dim, ..] = args else {
            return Err(self.err("`osir.batch_dot_f32` expects at least 4 arguments"));
        };
        let (q, db, sc) = (self.slice_of(q, types, "query")?.0, self.slice_of(db, types, "db")?.0, self.slice_of(sc, types, "scores")?.0);
        let Expr::Var(dim) = dim else {
            return Err(self.err("`osir.batch_dot_f32` dim must be a variable"));
        };
        let nombre = self.next_name("batch_dot");
        self.batch_dot(nid, nombre, [q, db, sc, dim.clone()], false);
        Ok(())
    }

    /// Cada hilo multiplica la consulta por su fila. Con `en_grupo`, la consulta se copia antes a la memoria del grupo.
    fn batch_dot(&mut self, nid: NodeId, nombre: String, [q, db, sc, dim]: [String; 4], en_grupo: bool) {
        const CABEN: u32 = 1024;
        let mut c = Cuerpo::nuevo(self.m, self.f, self.func, None, None);
        let (consulta, filas, notas) = (c.buf_f32(&q, false), c.buf_f32(&db, false), c.buf_f32(&sc, true));
        let n = c.cuenta();
        let d = c.param(U32, Papel::CapturaU32(dim));
        let (gid, lid, grupo) = (Arg::V(c.gid), Arg::V(c.lid), u32c(self.grupo));
        let o = &mut c.o;
        let cabe = if en_grupo { o.cmp(Op::Le, &d, &u32c(CABEN)) } else { boolc(false) };
        if en_grupo {
            o.abre();
            let falta = o.dos(Op::Suma, &d, &u32c(self.grupo - 1));
            let falta = o.dos(Op::Resta, &falta, &lid);
            let vueltas = o.dos(Op::Div, &falta, &grupo);
            o.para(&u32c(0), &vueltas, |o, k| {
                let at = o.dos(Op::Mul, k, &grupo);
                let at = o.dos(Op::Suma, &at, &lid);
                let x = o.lee(consulta, &at, true, &F32);
                o.pon(Inst::PonGrupo { i: at, x });
            });
            let si = o.cierra();
            o.pon(Inst::Si { c: cabe.clone(), si, no: vec![] });
            o.pon(Inst::Barrera);
        }
        let dentro = o.cmp(Op::Lt, &gid, &n);
        o.abre();
        let base = o.dos(Op::Mul, &gid, &d);
        let suma = |o: &mut Obra, copia: bool| {
            let acc = o.var(&cero(&F32));
            o.para(&u32c(0), &d, |o, j| {
                let x = if copia {
                    let v = o.valor(F32);
                    o.pon(Inst::LeeGrupo { v, i: j.clone() });
                    Arg::V(v)
                } else {
                    o.lee(consulta, j, true, &F32)
                };
                let at = o.dos(Op::Suma, &base, j);
                let y = o.lee(filas, &at, true, &F32);
                let a = o.lee_var(acc);
                let a = o.haz(Op::Fma, &[x, y, a], &F32);
                o.pon_var(acc, &a);
            });
            o.lee_var(acc)
        };
        let x = o.si(&cabe, &F32, |o| suma(o, true), |o| suma(o, false));
        o.pon(Inst::Escribe { buf: notas, i: gid, x });
        let si = o.cierra();
        o.pon(Inst::Si { c: dentro, si, no: vec![] });
        let compartida = en_grupo.then_some((F32, CABEN));
        self.acaba(c, nid, nombre, MetalKernelKind::BatchDot, MetalThreads::LenOf(sc), 3, compartida);
    }

    fn relu_call(&mut self, nid: NodeId, args: &[Expr], types: &Tipos) -> Baja<()> {
        let [x, y, ..] = args else {
            return Err(self.err("`osir.relu_f32` expects input and output slices"));
        };
        let (x, y) = (self.slice_of(x, types, "input")?.0, self.slice_of(y, types, "output")?.0);
        let nombre = self.next_name("relu");
        let mut c = Cuerpo::nuevo(self.m, self.f, self.func, None, None);
        let (entra, sale) = (c.buf_f32(&x, false), c.buf_f32(&y, true));
        let n = c.cuenta();
        let (gid, o) = (Arg::V(c.gid), &mut c.o);
        let dentro = o.cmp(Op::Lt, &gid, &n);
        o.abre();
        let v = o.lee(entra, &gid, true, &F32);
        let pos = o.cmp(Op::Gt, &v, &cero(&F32));
        let v = o.elige(&pos, &v, &cero(&F32));
        o.pon(Inst::Escribe { buf: sale, i: gid, x: v });
        let si = o.cierra();
        o.pon(Inst::Si { c: dentro, si, no: vec![] });
        self.acaba(c, nid, nombre, MetalKernelKind::Relu, MetalThreads::LenOf(x), 2, None);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn acaba(&mut self, c: Cuerpo, nodo: NodeId, nombre: String, clase: MetalKernelKind, hilos: MetalThreads, propios: usize, compartida: Option<(Tipo, u32)>) {
        let (tipos, cuerpo) = c.o.acaba();
        // La cuenta, las longitudes y las capturas, cada cosa en el orden en que se usa.
        let mut params = c.params;
        params.sort_by_key(|(_, p)| match p {
            Papel::Cuenta => 0,
            Papel::Largo(_) => 1,
            Papel::Captura(..) | Papel::CapturaU32(_) => 2,
        });
        self.nucleos.push(Nucleo {
            funcion: self.func.name.clone(),
            nombre,
            nodo,
            clase,
            hilos,
            grupo: self.grupo,
            bufs: c.bufs,
            propios,
            params,
            tipos,
            gid: c.gid,
            lid: c.lid,
            wid: c.wid,
            compartida,
            cuerpo,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn par_loop(&mut self, nid: NodeId, clase: Bucle, input: Option<(&Expr, &String)>, out_slice: &Expr, idx_var: &str, body: RegionId, types: &Tipos) -> Baja<()> {
        let (m, f) = (self.m, self.f);
        let (out_name, _, out_ty) = self.slice_of(out_slice, types, "output")?;
        let input = match input {
            Some((s, ev)) => Some((self.slice_of(s, types, "input")?, ev)),
            None => None,
        };
        if let Bucle::Reduce { op, acc_ty, .. } = &clase {
            self.pasa(reduce_tree_ok(*op, acc_ty).map_err(|e| self.err(e)))?;
        }
        let sale = elemento(m, f, &out_ty, true).map_err(|e| self.err(e))?;
        let mut c = Cuerpo::nuevo(m, f, self.func, Some(types), self.limites);
        c.at = self.at;
        let entra = match &input {
            Some(((n, cap, t), _)) => {
                let ty = elemento(m, f, t, false).map_err(|e| self.err(e))?;
                let at = atomico(f, *cap, t).map_err(|e| self.err(e))?;
                Some(c.buf(MetalBuffer::Slice { name: n.clone(), write: false }, ty, t.clone(), at))
            }
            None => None,
        };
        let out = c.buf(MetalBuffer::Slice { name: out_name.clone(), write: true }, sale.clone(), out_ty.clone(), false);
        let (que, hilos) = match (&clase, &input) {
            (Bucle::Map, Some(((i, ..), _))) => ("par_map", i),
            (Bucle::Reduce { .. }, Some(((i, ..), _))) => ("par_reduce", i),
            _ => ("par_for", &out_name),
        };
        let hilos = MetalThreads::LenOf(hilos.clone());
        let nombre = self.next_name(que);
        // Lo que lleva una reducción: el tipo del acumulador, el buffer de los parciales y lo que aporta este hilo.
        let mut reduce = None;
        if let Bucle::Reduce { op, acc_ty, .. } = &clase {
            let ty = elemento(m, f, acc_ty, true).map_err(|e| self.err(e))?;
            let parciales = c.buf(MetalBuffer::Partial, ty.clone(), acc_ty.clone(), false);
            let neutro = c.neutro(*op, acc_ty)?;
            let aporta = c.o.var(&neutro);
            reduce = Some((*op, acc_ty.clone(), ty, parciales, aporta));
        }
        let propios = c.bufs.len();

        let n = c.cuenta();
        let gid = Arg::V(c.gid);
        let dentro = c.o.cmp(Op::Lt, &gid, &n);
        c.o.abre();
        let idx = c.o.conv(&gid, &U64);
        c.locals.insert(idx_var.to_string(), (Dato::Es(idx), TypeExpr::u64_wrap()));
        if let (Some(b), Some(((_, _, t), ev))) = (entra, &input) {
            let ty = c.bufs[b].elem.clone();
            let v = c.o.lee(b, &gid, true, &ty);
            c.locals.insert((*ev).clone(), (Dato::Es(v), t.clone()));
        }
        let hints: Vec<Option<TypeExpr>> = [Some(out_ty.clone())].into_iter().chain(reduce.as_ref().map(|r| Some(r.1.clone()))).collect();
        let ys = c.body(body, &hints)?;
        if ys.len() != hints.len() {
            return Err(self.err(format!("loop body yields {} values, expected {}", ys.len(), hints.len())));
        }
        if c.o.ty(&ys[0]) != sale {
            return Err(self.err("value written to the output slice has the wrong type"));
        }
        c.o.pon(Inst::Escribe { buf: out, i: gid.clone(), x: ys[0].clone() });
        if let Some((_, _, ty, _, aporta)) = &reduce {
            if c.o.ty(&ys[1]) != *ty {
                return Err(self.err("accumulator contribution has the wrong type"));
            }
            c.o.pon_var(*aporta, &ys[1]);
        }
        let si = c.o.cierra();
        c.o.pon(Inst::Si { c: dentro, si, no: vec![] });

        let mut compartida = None;
        if let Some((op, acc_ty, ty, parciales, aporta)) = reduce {
            let x = c.o.lee_var(aporta);
            let total = if f.junta_enteros && ty.es_int() && ty.bits() == 32 && op != ReduceOp::Mul {
                let v = c.o.valor(ty.clone());
                c.o.pon(Inst::Junta { v, x, op });
                Arg::V(v)
            } else {
                compartida = Some((ty.clone(), self.grupo));
                c.arbol(op, &acc_ty, &ty, &x, self.grupo)?
            };
            let (lid, wid) = (Arg::V(c.lid), Arg::V(c.wid));
            let primero = c.o.cmp(Op::Eq, &lid, &u32c(0));
            let si = vec![Inst::Escribe { buf: parciales, i: wid, x: total }];
            c.o.pon(Inst::Si { c: primero, si, no: vec![] });
        }
        let clase = match clase {
            Bucle::Map => MetalKernelKind::Map,
            Bucle::For => MetalKernelKind::For,
            Bucle::Reduce { op, acc_ty, init } => MetalKernelKind::Reduce { op, acc_ty, init, threadgroup: self.grupo },
        };
        self.acaba(c, nid, nombre, clase, hilos, propios, compartida);
        Ok(())
    }
}

/// Lo que hay detrás de un nombre de OSIR dentro del kernel.
#[derive(Clone)]
enum Dato {
    Es(Arg),
    /// Un token de estado, que no ocupa nada.
    Token,
    /// No se pudo bajar: quien lo use falla sin decirlo otra vez.
    Nada,
}

struct Cuerpo<'a> {
    m: &'a Module,
    f: &'static Ficha,
    fn_name: &'a str,
    dentro_de: Option<String>,
    at: Option<Span>,
    /// Los valores del host que puede ver el kernel.
    fuera: Option<&'a Tipos>,
    limites: Option<&'a RefCell<Limites>>,
    locals: HashMap<String, (Dato, TypeExpr)>,
    bufs: Vec<Buf>,
    params: Vec<(V, Papel)>,
    gid: V,
    lid: V,
    wid: V,
    inline_depth: u32,
    o: Obra,
}

impl<'a> Cuerpo<'a> {
    fn nuevo(m: &'a Module, f: &'static Ficha, func: &'a FnDecl, fuera: Option<&'a Tipos>, limites: Option<&'a RefCell<Limites>>) -> Self {
        let o = Obra::nueva(vec![U32, U32, U32]);
        let (locals, bufs, params) = Default::default();
        Cuerpo { m, f, fn_name: &func.name, dentro_de: None, at: None, fuera, limites, locals, bufs, params, gid: 0, lid: 1, wid: 2, inline_depth: 0, o }
    }

    fn param(&mut self, ty: Tipo, papel: Papel) -> Arg {
        let v = self.o.valor(ty);
        self.params.push((v, papel));
        Arg::V(v)
    }

    fn cuenta(&mut self) -> Arg {
        self.param(U32, Papel::Cuenta)
    }

    fn buf(&mut self, papel: MetalBuffer, elem: Tipo, osir: TypeExpr, atomico: bool) -> usize {
        self.bufs.push(Buf { papel, elem, osir, atomico, largo: None });
        self.bufs.len() - 1
    }

    fn buf_f32(&mut self, n: &str, write: bool) -> usize {
        let t = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        self.buf(MetalBuffer::Slice { name: n.into(), write }, F32, t, false)
    }

    fn err(&self, msg: impl Into<String>) -> LowerError {
        LowerError { function: self.dentro_de.clone().unwrap_or_else(|| self.fn_name.into()), message: msg.into(), at: self.at }
    }

    fn ty(&self, t: &TypeExpr) -> Baja<Tipo> {
        tipo(self.m, self.f, t).map_err(|e| self.err(e))
    }

    /// El buffer de un slice que se lee, con su longitud.
    fn slice(&mut self, n: &str) -> Baja<(usize, Arg, TypeExpr)> {
        if let Some(i) = self.bufs.iter().position(|b| b.largo.is_some() && matches!(&b.papel, MetalBuffer::Slice { name, .. } if name == n)) {
            let b = &self.bufs[i];
            return Ok((i, Arg::V(b.largo.expect("la tiene")), b.osir.clone()));
        }
        let Some(TypeExpr::Slice { cap, elem, .. }) = self.fuera.and_then(|t| t.get(n)) else {
            return Err(self.err(format!("`{n}` is not a slice")));
        };
        let ty = elemento(self.m, self.f, elem, false).map_err(|e| self.err(e))?;
        let at = atomico(self.f, *cap, elem).map_err(|e| self.err(e))?;
        let i = self.buf(MetalBuffer::Slice { name: n.into(), write: false }, ty, (**elem).clone(), at);
        let Arg::V(l) = self.param(U64, Papel::Largo(i)) else { unreachable!() };
        self.bufs[i].largo = Some(l);
        Ok((i, Arg::V(l), (**elem).clone()))
    }

    fn arg(&self, d: &Dato) -> Baja<Arg> {
        match d {
            Dato::Es(a) => Ok(a.clone()),
            Dato::Token => Err(self.err("a state token is not a value")),
            Dato::Nada => Err(self.err(CONSECUENCIA)),
        }
    }

    /// Un valor, que no puede ser un token.
    fn valor(&mut self, e: &Expr, hint: Option<&TypeExpr>) -> Baja<(Arg, TypeExpr)> {
        let (d, t) = self.expr(e, hint)?;
        Ok((self.arg(&d)?, t))
    }

    fn expr(&mut self, e: &Expr, hint: Option<&TypeExpr>) -> Baja<(Dato, TypeExpr)> {
        match e {
            Expr::Var(n) => {
                if let Some((d, t)) = self.locals.get(n) {
                    return if matches!(d, Dato::Nada) { Err(self.err(CONSECUENCIA)) } else { Ok((d.clone(), t.clone())) };
                }
                if self.inline_depth > 0 {
                    return Err(self.err(format!("`{n}` is not defined in the called function")));
                }
                if let Some((v, Papel::Captura(_, t))) = self.params.iter().find(|(_, p)| matches!(p, Papel::Captura(x, _) if x == n)) {
                    return Ok((Dato::Es(Arg::V(*v)), t.clone()));
                }
                let t = self.fuera.and_then(|t| t.get(n)).ok_or_else(|| self.err(format!("cannot determine the type of captured value `{n}`")))?;
                if t.is_linear() || matches!(t, TypeExpr::Slice { .. }) {
                    return Err(self.err(format!("kernel body captures non-scalar value `{n}`")));
                }
                let ty = self.ty(t)?;
                Ok((Dato::Es(self.param(ty, Papel::Captura(n.clone(), t.clone()))), t.clone()))
            }
            Expr::Lit(lit, t) => {
                let t = t.clone().or_else(|| hint.cloned()).unwrap_or(match lit {
                    Literal::Bool(_) => TypeExpr::Bool,
                    Literal::UInt(_) => TypeExpr::u64_wrap(),
                    Literal::Float(_) => TypeExpr::f64_ieee(),
                });
                let ty = self.ty(&t)?;
                let bits = match (lit, &ty) {
                    (Literal::Bool(b), Tipo::Bool) => u64::from(*b),
                    (Literal::UInt(u), Tipo::Int { bits, .. }) => u & mascara(*bits),
                    (Literal::Float(x), Tipo::Real(16)) => f16_from_f64(*x).into(),
                    (Literal::UInt(u), Tipo::Real(16)) => f16_from_int(false, *u as u128).into(),
                    (Literal::Float(x), Tipo::Real(32)) => (*x as f32).to_bits().into(),
                    (Literal::UInt(u), Tipo::Real(32)) => (*u as f32).to_bits().into(),
                    (Literal::Float(x), Tipo::Real(_)) => x.to_bits(),
                    (Literal::UInt(u), Tipo::Real(_)) => (*u as f64).to_bits(),
                    _ => return Err(self.err(format!("literal {lit:?} cannot have type {t:?}"))),
                };
                Ok((Dato::Es(Arg::C(Cte { ty, bits })), t))
            }
            Expr::Index(base, idx) => {
                let Expr::Var(s) = base.as_ref() else {
                    return Err(self.err(format!("only slice variables can be indexed in a {} kernel", self.f.nombre)));
                };
                let (b, _, elem) = self.slice(s)?;
                let (i, it) = self.valor(idx, Some(&TypeExpr::u64_wrap()))?;
                if !matches!(it, TypeExpr::Int { .. }) {
                    return Err(self.err("slice index must be an integer"));
                }
                // Con signo, un índice negativo sale enorme y no cabe.
                let i = self.o.conv(&i, &U64);
                let ty = self.bufs[b].elem.clone();
                Ok((Dato::Es(self.o.lee(b, &i, false, &ty)), elem))
            }
            Expr::Field(base, f) => {
                let (b, bt) = self.valor(base, None)?;
                let TypeExpr::Named(n) = &bt else {
                    return Err(self.err(format!("field `{f}` of a non-record value")));
                };
                let campos = self.m.find_type(n).map_or(&[][..], |d| &d.fields);
                let Some(k) = campos.iter().position(|(x, _)| x == f) else {
                    return Err(self.err(format!("record `{n}` has no field `{f}`")));
                };
                let ty = self.ty(&campos[k].1)?;
                Ok((Dato::Es(self.o.haz(Op::Campo(k as u32), &[b], &ty)), campos[k].1.clone()))
            }
        }
    }

    /// Dos operandos: un literal sin tipo toma el del otro.
    fn pair(&mut self, l: &Expr, r: &Expr, hint: Option<&TypeExpr>) -> Baja<((Arg, TypeExpr), (Arg, TypeExpr))> {
        if matches!(l, Expr::Lit(_, None)) && !matches!(r, Expr::Lit(_, None)) {
            let b = self.valor(r, hint)?;
            Ok((self.valor(l, Some(&b.1))?, b))
        } else {
            let a = self.valor(l, hint)?;
            let b = self.valor(r, Some(&a.1))?;
            Ok((a, b))
        }
    }

    fn body(&mut self, rid: RegionId, hints: &[Option<TypeExpr>]) -> Baja<Vec<Arg>> {
        let ys = self.cuerpo(rid, hints)?;
        ys.iter().map(|(d, _)| self.arg(d)).collect()
    }

    fn cuerpo(&mut self, rid: RegionId, hints: &[Option<TypeExpr>]) -> Baja<Vec<(Dato, TypeExpr)>> {
        let m = self.m;
        for &nid in &m.region(rid).nodes {
            let fondo = self.o.fondo();
            if let Err(e) = self.nodo(nid) {
                pasa(self.limites, self.fn_name, Err(e))?;
                self.o.vuelve(fondo);
                self.sin_valor(nid);
                self.mira_dentro(nid);
            }
        }
        terminator_exprs(&m.region(rid).term).into_iter().enumerate().map(|(i, e)| self.expr(e, hints.get(i).and_then(|h| h.as_ref()))).collect()
    }

    /// Lo que ocupa el sitio de un valor que no se pudo bajar. Con un tipo que la GPU sí tiene, lo que lo use se sigue mirando.
    fn hueco(&self, t: Option<&TypeExpr>) -> (Dato, TypeExpr) {
        match t.and_then(|t| Some((self.ty(t).ok()?, t))) {
            Some((ty, t)) => (Dato::Es(cero(&ty)), t.clone()),
            None => (Dato::Nada, TypeExpr::Bool),
        }
    }

    fn sin_valor(&mut self, nid: NodeId) {
        let node = self.m.node(nid);
        for (i, b) in node.bindings.iter().enumerate() {
            let ty = match &node.kind {
                NodeKind::Const { ty, .. } | NodeKind::Cast { target_ty: ty, .. } => Some(ty),
                NodeKind::Fold { acc_ty, .. } if i == 0 => Some(acc_ty),
                NodeKind::Call { callee, .. } => self.m.find_function(callee).and_then(|f| f.returns.get(i)).map(|(_, t)| t),
                _ => None,
            };
            let v = self.hueco(ty);
            self.locals.insert(b.clone(), v);
        }
    }

    /// Un `fold` o una rama que falla por su tipo o su condición se queda sin mirar por dentro. Se mira ahora, para decirlo todo de
    /// una vez.
    fn mira_dentro(&mut self, nid: NodeId) {
        let kind = &self.m.node(nid).kind;
        let u64t = TypeExpr::u64_wrap();
        match kind {
            NodeKind::Gamma { .. } => {}
            NodeKind::Fold { idx_var, .. } => {
                self.locals.insert(idx_var.clone(), self.hueco(Some(&u64t)));
            }
            NodeKind::ThetaWhile { idx_var, acc_vars, inits, .. } => {
                self.locals.insert(idx_var.clone(), self.hueco(Some(&u64t)));
                for (v, e) in acc_vars.iter().zip(inits) {
                    let t = self.expr(e, None).ok().map(|(_, t)| t);
                    self.locals.insert(v.clone(), self.hueco(t.as_ref()));
                }
            }
            _ => return,
        }
        for r in child_regions(kind) {
            let fondo = self.o.fondo();
            let _ = self.cuerpo(r, &[]);
            self.o.vuelve(fondo);
        }
    }

    fn pon(&mut self, n: &str, a: Arg, t: TypeExpr) {
        self.locals.insert(n.to_string(), (Dato::Es(a), t));
    }

    fn nodo(&mut self, nid: NodeId) -> Baja<()> {
        let node = self.m.node(nid);
        self.at = Some(node.span);
        if matches!(&node.kind, NodeKind::ForeignCall { callee, .. } if callee == osir_core::counts::COUNT) {
            return Err(self.err(format!("`--count` instrumentation is not supported on {} yet", self.f.nombre)));
        }
        let b = node.bindings.first().ok_or_else(|| self.err("kernel body node without binding"))?;
        match &node.kind {
            NodeKind::Const { lit, ty } => {
                let (v, t) = self.valor(&Expr::Lit(lit.clone(), Some(ty.clone())), None)?;
                self.pon(b, v, t);
            }
            NodeKind::Cast { target_ty, value } => {
                let (v, src) = self.valor(value, Some(target_ty))?;
                let v = self.cast(&v, &src, target_ty)?;
                self.pon(b, v, target_ty.clone());
            }
            NodeKind::PrimOp { name, sem, args } => {
                let (v, t) = self.primop(name, sem.as_ref(), args)?;
                self.pon(b, v, t);
            }
            NodeKind::FieldGet { base, field } => {
                let (v, t) = self.valor(&Expr::Field(Box::new(base.clone()), field.clone()), None)?;
                self.pon(b, v, t);
            }
            NodeKind::SliceLen { slice: Expr::Var(s) } => {
                let (_, l, _) = self.slice(s)?;
                self.pon(b, l, TypeExpr::u64_wrap());
            }
            NodeKind::Gamma { cond, then_region, else_region } => self.gamma(&node.bindings, cond, *then_region, *else_region)?,
            NodeKind::Call { callee, args, .. } if self.m.find_function(callee).is_some() => self.inline_call(callee, args, &node.bindings)?,
            NodeKind::Fold { op, acc_ty, start, end, init, idx_var, body, lend } => {
                for (lb, tok) in node.bindings[1..].iter().zip(lend) {
                    let v = self.expr(tok, None)?;
                    self.locals.insert(lb.clone(), v);
                }
                let (fin, et) = self.valor(end, Some(&TypeExpr::u64_wrap()))?;
                let (ini, _) = self.valor(start, Some(&et))?;
                let (x0, _) = self.valor(init, Some(acc_ty))?;
                let ty = self.ty(acc_ty)?;
                let acc = self.o.var(&x0);
                let i = self.o.valor(self.o.ty(&fin));
                self.o.abre();
                self.pon(idx_var, Arg::V(i), et);
                let ys = self.body(*body, &[Some(acc_ty.clone())])?;
                let [y] = ys.as_slice() else {
                    return Err(self.err("`fold` body must yield exactly one value"));
                };
                if self.o.ty(y) != ty {
                    return Err(self.err("`fold` contribution has the wrong type"));
                }
                let a = self.o.lee_var(acc);
                let x = self.reduce_step(*op, acc_ty, &a, y)?;
                self.o.pon_var(acc, &x);
                let cuerpo = self.o.cierra();
                self.o.pon(Inst::Para { i, desde: ini, hasta: fin, cuerpo });
                let x = self.o.lee_var(acc);
                self.pon(b, x, acc_ty.clone());
            }
            NodeKind::ThetaWhile { max, inits, idx_var, acc_vars, body } => self.theta_while(&node.bindings, max, inits, idx_var, acc_vars, *body)?,
            other => return Err(self.err(format!("node `{other:?}` is not supported inside a {} kernel body", self.f.nombre))),
        }
        Ok(())
    }

    fn theta_while(&mut self, bindings: &[String], max: &Expr, inits: &[Expr], idx_var: &str, acc_vars: &[String], body: RegionId) -> Baja<()> {
        let (max, _) = self.valor(max, Some(&TypeExpr::u64_wrap()))?;
        let max = self.o.conv(&max, &U64);
        // La variable de cada acumulador, o nada si es un token.
        let mut accs: Vec<(Option<V>, TypeExpr)> = Vec::new();
        for e in inits {
            let (d, t) = self.expr(e, None)?;
            let v = if t.is_linear() { None } else { Some(self.o.var(&self.arg(&d)?)) };
            accs.push((v, t));
        }
        let i = self.o.valor(U64);
        self.o.abre();
        self.pon(idx_var, Arg::V(i), TypeExpr::u64_wrap());
        for (n, (v, t)) in acc_vars.iter().zip(&accs) {
            let d = v.map_or(Dato::Token, |v| Dato::Es(self.o.lee_var(v)));
            self.locals.insert(n.clone(), (d, t.clone()));
        }
        let hints: Vec<Option<TypeExpr>> = [Some(TypeExpr::Bool)].into_iter().chain(accs.iter().map(|(_, t)| Some(t.clone()))).collect();
        let ys = self.cuerpo(body, &hints)?;
        if ys.len() != hints.len() {
            return Err(self.err("`theta_while` body must yield `continue` and one value per accumulator"));
        }
        for ((y, _), (v, _)) in ys[1..].iter().zip(&accs) {
            if let Some(v) = v {
                let y = self.arg(y)?;
                self.o.pon_var(*v, &y);
            }
        }
        let sigue = self.arg(&ys[0].0)?;
        let c = self.o.no(&sigue);
        self.o.pon(Inst::Rompe { c });
        let cuerpo = self.o.cierra();
        self.o.pon(Inst::Para { i, desde: u64c(0), hasta: max, cuerpo });
        for (n, (v, t)) in bindings.iter().zip(accs) {
            let d = v.map_or(Dato::Token, |v| Dato::Es(self.o.lee_var(v)));
            self.locals.insert(n.clone(), (d, t));
        }
        Ok(())
    }

    fn gamma(&mut self, bindings: &[String], cond: &Expr, si: RegionId, no: RegionId) -> Baja<()> {
        let (c, ct) = self.valor(cond, Some(&TypeExpr::Bool))?;
        if ct != TypeExpr::Bool {
            return Err(self.err("`gamma` condition must be `bool`"));
        }
        self.o.abre();
        let a = self.cuerpo(si, &vec![None; bindings.len()])?;
        let antes = self.o.cierra();
        let hints: Vec<Option<TypeExpr>> = a.iter().map(|(_, t)| Some(t.clone())).collect();
        self.o.abre();
        let b = self.cuerpo(no, &hints)?;
        let despues = self.o.cierra();
        if a.len() != bindings.len() || b.len() != bindings.len() {
            return Err(self.err("`gamma` branches yield a different number of values"));
        }
        let (mut ramas, mut salen) = ([antes, despues], Vec::new());
        for ((x, t), (y, _)) in a.iter().zip(&b) {
            if t.is_linear() {
                salen.push(None);
                continue;
            }
            let (x, y) = (self.arg(x)?, self.arg(y)?);
            let ty = self.o.ty(&x);
            if ty != self.o.ty(&y) {
                return Err(self.err("`gamma` branches yield values of different types"));
            }
            let r = self.o.var(&cero(&ty));
            for (rama, x) in ramas.iter_mut().zip([x, y]) {
                rama.push(Inst::PonVar { v: r, x });
            }
            salen.push(Some(r));
        }
        let [si, no] = ramas;
        self.o.pon(Inst::Si { c, si, no });
        for ((n, r), (_, t)) in bindings.iter().zip(salen).zip(a) {
            let d = r.map_or(Dato::Token, |r| Dato::Es(self.o.lee_var(r)));
            self.locals.insert(n.clone(), (d, t));
        }
        Ok(())
    }

    fn inline_call(&mut self, callee: &str, args: &[Expr], bindings: &[String]) -> Baja<()> {
        let f = self.m.find_function(callee).ok_or_else(|| self.err(format!("unknown function `{callee}`")))?;
        if self.inline_depth >= 8 {
            return Err(self.err(format!("calls nested more than 8 deep inside a kernel (`{callee}`)")));
        }
        if f.params.len() != args.len() || f.returns.len() != bindings.len() {
            return Err(self.err(format!("call to `{callee}` has the wrong number of arguments or results")));
        }
        let mut params = HashMap::new();
        for ((p, t), a) in f.params.iter().zip(args) {
            if t.is_linear() || matches!(t, TypeExpr::Slice { .. }) {
                return Err(self.err(format!("`{callee}` takes a non-scalar parameter `{p}`: it cannot be called inside a kernel")));
            }
            let (v, _) = self.valor(a, Some(t))?;
            self.ty(t)?;
            params.insert(p.clone(), (Dato::Es(v), t.clone()));
        }
        let saved = std::mem::replace(&mut self.locals, params);
        let quien = self.dentro_de.replace(callee.to_string());
        self.inline_depth += 1;
        let hints: Vec<Option<TypeExpr>> = f.returns.iter().map(|(_, t)| Some(t.clone())).collect();
        let ys = self.cuerpo(f.body, &hints);
        self.inline_depth -= 1;
        self.dentro_de = quien;
        self.locals = saved;
        self.locals.extend(bindings.iter().cloned().zip(ys?));
        Ok(())
    }

    /// El neutro de una reducción. El de la suma de reales es -0, que no cambia ningún cero.
    fn neutro(&self, op: ReduceOp, t: &TypeExpr) -> Baja<Arg> {
        let ty = self.ty(t)?;
        Ok(match (op, &ty) {
            (ReduceOp::Add, Tipo::Real(_)) => realc(&ty, -0.0),
            (ReduceOp::Mul, Tipo::Real(_)) => realc(&ty, 1.0),
            (ReduceOp::Min, Tipo::Real(_)) => realc(&ty, f64::INFINITY),
            (ReduceOp::Max, Tipo::Real(_)) => realc(&ty, f64::NEG_INFINITY),
            (ReduceOp::Add | ReduceOp::BitOr | ReduceOp::BitXor, Tipo::Int { .. }) => cero(&ty),
            (ReduceOp::Mul, Tipo::Int { .. }) => cte(&ty, 1),
            (ReduceOp::Min, Tipo::Int { .. }) => cte(&ty, extremos(&ty).1),
            (ReduceOp::Max, Tipo::Int { .. }) => cte(&ty, extremos(&ty).0),
            (ReduceOp::BitAnd, Tipo::Int { .. }) => cte(&ty, -1),
            _ => return Err(self.err(format!("reduction `{op:?}` is not supported for `{}` in {}", osir_core::printer::fmt_type(t), self.f.nombre))),
        })
    }

    fn reduce_step(&mut self, op: ReduceOp, t: &TypeExpr, a: &Arg, b: &Arg) -> Baja<Arg> {
        let n = match op {
            ReduceOp::Add => "add",
            ReduceOp::Mul => "mul",
            ReduceOp::Min => "min",
            ReduceOp::Max => "max",
            ReduceOp::BitAnd => "and",
            ReduceOp::BitOr => "or",
            ReduceOp::BitXor => "xor",
        };
        let v = [a.clone(), b.clone()];
        match t {
            TypeExpr::Int { sem, .. } => self.int_op(n, *sem, &v),
            TypeExpr::Float { sem, .. } if matches!(op, ReduceOp::Add | ReduceOp::Mul | ReduceOp::Min | ReduceOp::Max) => self.float_op(n, *sem, &v),
            TypeExpr::Float { .. } => Err(self.err("bitwise reductions are not defined on floats")),
            _ => Err(self.err(format!("unsupported reduction type in {}", self.f.nombre))),
        }
    }

    /// Junta lo de cada hilo del grupo en árbol, con una barrera por nivel.
    fn arbol(&mut self, op: ReduceOp, t: &TypeExpr, ty: &Tipo, x: &Arg, grupo: u32) -> Baja<Arg> {
        let lid = Arg::V(self.lid);
        self.o.pon(Inst::PonGrupo { i: lid.clone(), x: x.clone() });
        self.o.pon(Inst::Barrera);
        let k = self.o.valor(U32);
        self.o.abre();
        let s = self.o.dos(Op::Shr, &u32c(grupo / 2), &Arg::V(k));
        let c = self.o.cmp(Op::Lt, &lid, &s);
        self.o.abre();
        let otro = self.o.dos(Op::Suma, &lid, &s);
        let [a, b] = [lid.clone(), otro].map(|i| {
            let v = self.o.valor(ty.clone());
            self.o.pon(Inst::LeeGrupo { v, i });
            Arg::V(v)
        });
        let r = self.reduce_step(op, t, &a, &b)?;
        self.o.pon(Inst::PonGrupo { i: lid, x: r });
        let si = self.o.cierra();
        self.o.pon(Inst::Si { c, si, no: vec![] });
        self.o.pon(Inst::Barrera);
        let cuerpo = self.o.cierra();
        self.o.pon(Inst::Para { i: k, desde: u32c(0), hasta: u32c(grupo.trailing_zeros()), cuerpo });
        let v = self.o.valor(ty.clone());
        self.o.pon(Inst::LeeGrupo { v, i: u32c(0) });
        Ok(Arg::V(v))
    }

    fn primop(&mut self, name: &str, sem: Option<&OpSem>, args: &[Expr]) -> Baja<(Arg, TypeExpr)> {
        if name == "select" {
            let [c, a, b] = args else {
                return Err(self.err("`select` takes 3 operands"));
            };
            let (c, ct) = self.valor(c, Some(&TypeExpr::Bool))?;
            if ct != TypeExpr::Bool {
                return Err(self.err("`select` condition must be `bool`"));
            }
            let ((a, at), (b, _)) = self.pair(a, b, None)?;
            let ty = self.o.ty(&a);
            if ty != self.o.ty(&b) {
                return Err(self.err("`select` operands have different types"));
            }
            // Ningún dialecto elige entre dos registros sin un `if`.
            let v = if matches!(ty, Tipo::Reg(_)) { self.o.si(&c, &ty, |_| a, |_| b) } else { self.o.elige(&c, &a, &b) };
            return Ok((v, at));
        }
        let nombre = self.f.nombre;
        let no_hay = |c: &Self| c.err(format!("unsupported primitive `{name}` in {nombre} kernel"));
        let Some((base, op)) = name.split_once('.').and_then(|(p, op)| Some((prefix_type(p)?, op))) else {
            return Err(no_hay(self));
        };
        if let (TypeExpr::Float { width, .. }, "from_bits" | "to_bits") = (&base, op) {
            let [a] = args else {
                return Err(self.err(format!("`{name}` takes 1 operand")));
            };
            let to = bits_cast_type(*width, op, sem);
            let from = bits_cast_type(*width, if op == "from_bits" { "to_bits" } else { "from_bits" }, None);
            self.ty(&base)?;
            let (x, _) = self.valor(a, Some(&from))?;
            let ty = self.ty(&to)?;
            return Ok((self.o.bits(&x, &ty), to));
        }
        let base = match (base, sem) {
            (TypeExpr::Float { width, .. }, Some(OpSem::Float(f))) => TypeExpr::Float { width, sem: *f },
            (TypeExpr::Int { signed, width, .. }, Some(OpSem::Int(s))) => TypeExpr::Int { signed, width, sem: *s },
            (b, _) => b,
        };
        let ty = self.ty(&base)?;
        // Antes que los operandos, que pueden haber fallado por lo mismo.
        if sem == Some(&OpSem::Float(FloatSem::Ieee754)) {
            self.sin_libm(op)?;
        }
        let ops: Vec<(Arg, TypeExpr)> = match args {
            [l, r] => {
                let (a, b) = self.pair(l, r, Some(&base))?;
                vec![a, b]
            }
            _ => args.iter().map(|a| self.valor(a, Some(&base))).collect::<Baja<_>>()?,
        };
        if ops.iter().any(|(a, _)| self.o.ty(a) != ty) {
            return Err(self.err(format!("operand type mismatch in `{name}`")));
        }
        let tys: Vec<Option<TypeExpr>> = ops.iter().map(|(_, t)| Some(t.clone())).collect();
        let rt = prim_result_type(name, sem, &tys).ok_or_else(|| no_hay(self))?;
        let v: Vec<Arg> = ops.into_iter().map(|(v, _)| v).collect();
        let cmp = match op {
            "eq" => Some(Op::Eq),
            "ne" => Some(Op::Ne),
            "lt" => Some(Op::Lt),
            "le" => Some(Op::Le),
            "gt" => Some(Op::Gt),
            "ge" => Some(Op::Ge),
            _ => None,
        };
        let o = &mut self.o;
        let r = match (&base, cmp, op, v.as_slice()) {
            (TypeExpr::Bool, Some(c @ (Op::Eq | Op::Ne)), _, [x, y]) => o.cmp(c, x, y),
            (TypeExpr::Bool, None, "not", [x]) => o.no(x),
            (TypeExpr::Bool, None, "and", [x, y]) => o.y(x, y),
            (TypeExpr::Bool, None, "or", [x, y]) => o.o(x, y),
            (TypeExpr::Bool, None, "xor", [x, y]) => o.cmp(Op::Ne, x, y),
            (TypeExpr::Bool, ..) => return Err(no_hay(self)),
            // Comparar un real consigo mismo es preguntar si es un NaN, y un navegador puede dar por hecho que no los hay.
            (TypeExpr::Float { .. }, Some(c), _, [x, y]) if x == y => {
                let nan = o.es(Op::Gt, x);
                match c {
                    Op::Ne => nan,
                    Op::Lt | Op::Gt => boolc(false),
                    _ => o.no(&nan),
                }
            }
            (_, Some(c), _, [x, y]) => o.cmp(c, x, y),
            (TypeExpr::Float { .. }, _, "is_nan", [x]) => o.es(Op::Gt, x),
            (TypeExpr::Float { .. }, _, "is_inf", [x]) => o.es(Op::Eq, x),
            (TypeExpr::Float { .. }, _, "is_finite", [x]) => o.es(Op::Lt, x),
            (TypeExpr::Float { sem, .. }, ..) => {
                let sem = if let TypeExpr::Float { sem, .. } = rt { sem } else { *sem };
                self.float_op(op, sem, &v)?
            }
            (TypeExpr::Int { sem, .. }, ..) => {
                let sem = if let TypeExpr::Int { sem, .. } = rt { sem } else { *sem };
                self.int_op(op, sem, &v)?
            }
            _ => return Err(no_hay(self)),
        };
        Ok((r, rt))
    }

    fn sin_libm(&self, op: &str) -> Baja<()> {
        match op {
            "exp" | "log" | "pow" => {
                Err(self.err(format!("`{op}` in `ieee754` would not give the same bits on {} as the CPU libm; use `approx(...)`", self.f.nombre)))
            }
            _ => Ok(()),
        }
    }

    fn float_op(&mut self, op: &str, sem: FloatSem, v: &[Arg]) -> Baja<Arg> {
        let ty = self.o.ty(&v[0]);
        let ieee = sem == FloatSem::Ieee754;
        if ieee {
            self.sin_libm(op)?;
        }
        // Ni CUDA sin su biblioteca, ni el C de AMD sin la suya, ni Vulkan las tienen en 64 bits, y en 32 darían un resultado con menos cifras.
        if ty.bits() == 64 && matches!(op, "exp" | "log" | "pow") {
            return Err(self.err(format!("`{op}` on `f64` is not lowered to {} yet", self.f.nombre)));
        }
        let hay = |o: Op, n: usize| (n == v.len()).then_some(o);
        let o = match op {
            "add" => hay(Op::Suma, 2),
            "sub" => hay(Op::Resta, 2),
            "mul" => hay(Op::Mul, 2),
            "div" => hay(Op::Div, 2),
            "rem" => hay(Op::Resto, 2),
            "min" => hay(Op::Lt, 2),
            "max" => hay(Op::Gt, 2),
            "neg" => hay(Op::Neg, 1),
            "abs" => hay(Op::Abs, 1),
            "sqrt" => hay(Op::Raiz, 1),
            "floor" => hay(Op::Suelo, 1),
            "ceil" => hay(Op::Techo, 1),
            "exp" => hay(Op::Exp, 1),
            "log" => hay(Op::Log, 1),
            "pow" => hay(Op::Pow, 2),
            "fma" => hay(Op::Fma, 3),
            _ => None,
        };
        let Some(que) = o else {
            return Err(self.err(format!("unsupported float primitive `{op}` in {} kernel", self.f.nombre)));
        };
        Ok(match que {
            Op::Lt | Op::Gt => self.extremo(que, &v[0], &v[1]),
            Op::Resto => self.resto(&v[0], &v[1]),
            Op::Div | Op::Raiz if ieee && !self.f.divide_exacto && ty.bits() <= 32 => self.redondea_bien(que, v),
            Op::Suma | Op::Resta | Op::Mul | Op::Div | Op::Fma => self.o.haz_como(que, v, &ty, ieee),
            _ => self.o.haz(que, v, &ty),
        })
    }

    /// `minimum` y `maximum` de IEEE 754-2019: un NaN pasa y -0 es menor que +0. Con una constante, por [`tope`] si se puede.
    fn extremo(&mut self, que: Op, a: &Arg, b: &Arg) -> Arg {
        let o = &mut self.o;
        let ty = o.ty(a);
        let u = ty.sin_signo();
        if let (x, Arg::C(k)) | (Arg::C(k), x) = (a, b)
            && let Some(r) = tope(o, que, x, k)
        {
            return r;
        }
        let (na, nb) = (o.es(Op::Gt, a), o.es(Op::Gt, b));
        let nan = o.o(&na, &nb);
        let (ba, bb) = (o.bits(a, &u), o.bits(b, &u));
        // Iguales son los mismos bits o dos ceros, y entonces solo cambia el signo.
        let ceros = o.dos(if que == Op::Lt { Op::O } else { Op::Y }, &ba, &bb);
        let ceros = o.bits(&ceros, &ty);
        let (gana, igual) = (o.cmp(que, a, b), o.cmp(Op::Eq, a, b));
        let r = o.elige(&gana, a, b);
        let r = o.elige(&igual, &ceros, &r);
        let suma = o.haz_como(Op::Suma, &[a.clone(), b.clone()], &ty, false);
        o.elige(&nan, &suma, &r)
    }

    /// Una división o una raíz `ieee754` donde las de la GPU no redondean bien. Las de `f16` salen de las de `f32`, que tiene bits de sobra
    /// para que redondear dos veces dé lo mismo que una. Ese segundo redondeo va protegido: con una suma detrás, un navegador se lo salta y
    /// suma el `f32`.
    fn redondea_bien(&mut self, que: Op, v: &[Arg]) -> Arg {
        let ty = self.o.ty(&v[0]);
        let mut a: Vec<Arg> = v.iter().map(|x| self.o.conv(x, &F32)).collect();
        // Entre una potencia de dos es multiplicar por la inversa, que es exacta.
        if let (Op::Div, Arg::C(k)) = (que, &a[1 % a.len()]) {
            let (e, m) = (k.bits as u32 >> 23 & 0xff, k.bits as u32 & 0x7f_ffff);
            if m == 0 && (1..254).contains(&e) {
                a[1] = Arg::C(Cte { ty: F32, bits: k.bits & 1 << 31 | u64::from(254 - e) << 23 });
                let r = self.o.haz_como(Op::Mul, &a, &F32, true);
                return self.o.haz_como(Op::Conv, &[r], &ty, true);
            }
        }
        let ayuda = match (que, &a[0]) {
            (Op::Div, Arg::C(k)) if k.bits == u64::from(1f32.to_bits()) => {
                a.remove(0);
                Ayuda::Inverso
            }
            (Op::Div, _) => Ayuda::Divide,
            _ => Ayuda::Raiz,
        };
        let r = self.o.haz(Op::Llama(ayuda), &a, &F32);
        self.o.haz_como(Op::Conv, &[r], &ty, true)
    }

    fn resto(&mut self, a: &Arg, b: &Arg) -> Arg {
        let ty = self.o.ty(a);
        // El resto de dos `f16` cabe siempre en `f16`: hacerlo en 32 no redondea.
        let t = if ty.bits() == 16 { F32 } else { ty.clone() };
        let (a, b) = (self.o.conv(a, &t), self.o.conv(b, &t));
        let op = if self.f.resto_exacto { Op::Resto } else { Op::Llama(Ayuda::Fmod(t.bits())) };
        let r = self.o.haz(op, &[a, b], &t);
        self.o.conv(&r, &ty)
    }

    fn int_op(&mut self, op: &str, sem: IntSem, v: &[Arg]) -> Baja<Arg> {
        let ty = self.o.ty(&v[0]);
        let (signo, bits) = (ty.signo(), ty.bits());
        let (min, max) = extremos(&ty);
        let k = |x: i128| cte(&ty, x);
        let o = &mut self.o;
        Ok(match (op, v) {
            ("and", [a, b]) => o.y(a, b),
            ("or", [a, b]) => o.o(a, b),
            ("xor", [a, b]) => o.dos(Op::Xor, a, b),
            ("not", [a]) => o.no(a),
            ("min", [a, b]) => o.dos(Op::Min, a, b),
            ("max", [a, b]) => o.dos(Op::Max, a, b),
            ("popcount", [a]) => o.uno(Op::Unos, a),
            ("clz", [a]) => o.uno(Op::CerosAltos, a),
            ("ctz", [a]) => o.uno(Op::CerosBajos, a),
            ("add" | "sub" | "mul", [a, b]) => {
                let (que, pasa) = match op {
                    "add" => (Op::Suma, Op::DesbordaSuma),
                    "sub" => (Op::Resta, Op::DesbordaResta),
                    _ => (Op::Mul, Op::DesbordaMul),
                };
                let r = o.dos(que, a, b);
                if sem == IntSem::Wrap {
                    return Ok(r);
                }
                let pasa = o.cmp(pasa, a, b);
                if sem == IntSem::Trap {
                    o.trampa(&pasa, TRAP_INT_OVERFLOW);
                    return Ok(r);
                }
                let tope = if signo {
                    // Al desbordar, el signo del resultado exacto lo dicen los operandos.
                    let s = if op == "mul" { o.dos(Op::Xor, a, b) } else { a.clone() };
                    let c = o.cmp(Op::Lt, &s, &k(0));
                    o.elige(&c, &k(min), &k(max))
                } else {
                    k(if op == "sub" { 0 } else { max })
                };
                o.elige(&pasa, &tope, &r)
            }
            ("div" | "rem", [a, b]) => {
                let que = if op == "div" { Op::Div } else { Op::Resto };
                let mut malo = o.cmp(Op::Eq, b, &k(0));
                let z = malo.clone();
                o.trampa(&z, TRAP_DIV_BY_ZERO);
                let mut d = o.elige(&z, &k(1), b);
                let mut tope = None;
                if signo {
                    let (x, y) = (o.cmp(Op::Eq, a, &k(min)), o.cmp(Op::Eq, b, &k(-1)));
                    let s = o.y(&x, &y);
                    d = o.elige(&s, &k(1), &d);
                    if op == "div" && sem == IntSem::Sat {
                        tope = Some(s);
                    } else {
                        if op == "div" {
                            o.trampa(&s, TRAP_INT_OVERFLOW);
                        }
                        malo = o.o(&malo, &s);
                    }
                }
                let mut q = o.dos(que, a, &d);
                if let Some(s) = tope {
                    q = o.elige(&s, &k(max), &q);
                }
                o.elige(&malo, &k(0), &q)
            }
            ("shl" | "shr", [a, b]) => {
                let n = match sem {
                    IntSem::Wrap => {
                        let n = o.y(b, &k(bits as i128 - 1));
                        o.conv(&n, &U32)
                    }
                    IntSem::Trap => {
                        let (x, y) = (o.cmp(Op::Lt, b, &k(0)), o.cmp(Op::Ge, b, &k(bits as i128)));
                        let malo = o.o(&x, &y);
                        o.trampa(&malo, TRAP_SHIFT_OVERFLOW);
                        let n = o.conv(b, &U32);
                        o.elige(&malo, &u32c(0), &n)
                    }
                    IntSem::Sat => return Err(self.err("shifts with `sat` semantics are not defined")),
                };
                o.haz(if op == "shl" { Op::Shl } else { Op::Shr }, &[a.clone(), n], &ty)
            }
            ("neg", [a]) => {
                let r = o.uno(Op::Neg, a);
                let malo = |o: &mut Obra| if signo { o.cmp(Op::Eq, a, &k(min)) } else { o.cmp(Op::Ne, a, &k(0)) };
                match sem {
                    IntSem::Wrap => r,
                    IntSem::Trap => {
                        let c = malo(o);
                        o.trampa(&c, TRAP_INT_OVERFLOW);
                        r
                    }
                    IntSem::Sat if signo => {
                        let c = malo(o);
                        o.elige(&c, &k(max), &r)
                    }
                    IntSem::Sat => k(0),
                }
            }
            ("abs", [a]) if !signo => a.clone(),
            ("abs", [a]) => {
                let r = o.uno(Op::Abs, a);
                if sem == IntSem::Wrap {
                    return Ok(r);
                }
                let c = o.cmp(Op::Eq, a, &k(min));
                if sem == IntSem::Trap {
                    o.trampa(&c, TRAP_INT_OVERFLOW);
                    return Ok(r);
                }
                o.elige(&c, &k(max), &r)
            }
            _ => return Err(self.err(format!("unsupported integer primitive `{op}` in {} kernel", self.f.nombre))),
        })
    }

    fn cast(&mut self, v: &Arg, src: &TypeExpr, dst: &TypeExpr) -> Baja<Arg> {
        let (st, dt) = (self.o.ty(v), self.ty(dst)?);
        let sem = int_parts(dst).map(|(.., s)| s);
        // Sin esto, un navegador puede seguir la cuenta con los bits que `f16` no tiene.
        let ieee = matches!(dst, TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Ieee754 });
        let o = &mut self.o;
        Ok(match (&st, &dt) {
            (Tipo::Bool, Tipo::Int { .. }) => o.elige(v, &cte(&dt, 1), &cte(&dt, 0)),
            (Tipo::Int { .. }, Tipo::Int { .. }) => {
                let r = o.conv(v, &dt);
                let ((slo, shi), (dlo, dhi)) = (extremos(&st), extremos(&dt));
                let bajo = if slo < dlo { o.cmp(Op::Lt, v, &cte(&st, dlo)) } else { boolc(false) };
                let alto = if shi > dhi { o.cmp(Op::Gt, v, &cte(&st, dhi)) } else { boolc(false) };
                match sem {
                    Some(IntSem::Trap) => {
                        let c = o.o(&bajo, &alto);
                        o.trampa(&c, TRAP_INVALID_CAST);
                        r
                    }
                    Some(IntSem::Sat) => {
                        let r = o.elige(&alto, &cte(&dt, dhi), &r);
                        o.elige(&bajo, &cte(&dt, dlo), &r)
                    }
                    _ => r,
                }
            }
            // A `f16` por `f32`: un entero que no sea exacto en `f32` ya no cabe en `f16`.
            (Tipo::Int { .. }, Tipo::Real(16)) => {
                let x = o.conv(v, &F32);
                o.haz_como(Op::Conv, &[x], &dt, ieee)
            }
            (Tipo::Int { .. }, Tipo::Real(_)) => o.conv(v, &dt),
            (Tipo::Real(_), Tipo::Int { signo, bits }) => {
                let t = if st.bits() == 16 { F32 } else { st.clone() };
                let x = o.conv(v, &t);
                let entero = o.uno(Op::Trunca, &x);
                let p = |k: u32| 2f64.powi(k as i32);
                let (lo, hi) = if *signo { (-p(bits - 1), p(bits - 1)) } else { (0.0, p(*bits)) };
                let nan = o.es(Op::Gt, &x);
                let (a, b) = (o.cmp(Op::Ge, &entero, &realc(&t, lo)), o.cmp(Op::Lt, &entero, &realc(&t, hi)));
                let dentro = o.y(&a, &b);
                let numero = o.no(&nan);
                let cabe = o.y(&numero, &dentro);
                let seguro = o.elige(&cabe, &entero, &cero(&t));
                let r = o.conv(&seguro, &dt);
                if sem == Some(IntSem::Sat) {
                    let (min, max) = extremos(&dt);
                    let menos = o.cmp(Op::Lt, &x, &cero(&t));
                    let tope = o.elige(&menos, &cte(&dt, min), &cte(&dt, max));
                    let tope = o.elige(&nan, &cero(&dt), &tope);
                    o.elige(&cabe, &r, &tope)
                } else {
                    let c = o.no(&cabe);
                    o.trampa(&c, TRAP_INVALID_CAST);
                    r
                }
            }
            (Tipo::Real(_), Tipo::Real(_)) => o.haz_como(Op::Conv, std::slice::from_ref(v), &dt, ieee),
            _ if st == dt => v.clone(),
            _ => {
                let t = |t| osir_core::printer::fmt_type(t);
                return Err(self.err(format!("cast from `{}` to `{}` is not supported in a {} kernel", t(src), t(dst), self.f.nombre)));
            }
        })
    }
}

/// El menor y el mayor de un entero.
pub(crate) fn extremos(t: &Tipo) -> (i128, i128) {
    if t.signo() { (-(1 << (t.bits() - 1)), (1 << (t.bits() - 1)) - 1) } else { (0, (1 << t.bits()) - 1) }
}

/// El mínimo de `x` y una constante positiva, o el máximo con una negativa o con cero, que es como se recorta un valor. Los bits de los
/// que se pasan van seguidos, desde el de detrás de la constante hasta el infinito, y basta con mirar si caen ahí: los ceros con su signo y
/// los NaN quedan fuera solos.
fn tope(o: &mut Obra, que: Op, x: &Arg, k: &Cte) -> Option<Arg> {
    let ty = k.ty.clone();
    let mantisa = match ty.bits() { 16 => 10, 32 => 23, _ => return None };
    let signo = 1u64 << (ty.bits() - 1);
    let infinito = (signo - 1) >> mantisa << mantisa;
    let negativa = k.bits & signo != 0;
    if k.bits & !signo > infinito {
        return None;
    }
    let (desde, hasta) = match (que, negativa) {
        (Op::Gt, true) => (k.bits + 1, signo | infinito),
        (Op::Gt, false) if k.bits == 0 => (signo, signo | infinito),
        (Op::Lt, false) => (k.bits + 1, infinito),
        (Op::Lt, true) if k.bits == signo => (0, infinito),
        _ => return None,
    };
    if desde > hasta {
        // Nada pasa del infinito.
        return None;
    }
    let u = ty.sin_signo();
    let c = |v: u64| Arg::C(Cte { ty: u.clone(), bits: v });
    let bits = o.bits(x, &u);
    let lejos = o.dos(Op::Resta, &bits, &c(desde));
    let pasa = o.cmp(Op::Le, &lejos, &c(hasta - desde));
    let r = o.elige(&pasa, &Arg::C(k.clone()), x);
    // Lo que sale de una cuenta ya es un NaN silencioso. Lo que viene de memoria puede no serlo.
    if matches!(x, Arg::V(v) if matches!(o.defs.get(v), Some((Op::Suma | Op::Resta | Op::Mul | Op::Div | Op::Fma, _)))) {
        return Some(r);
    }
    let nan = o.es(Op::Gt, x);
    let suma = o.haz(Op::Suma, &[x.clone(), Arg::C(k.clone())], &ty);
    Some(o.elige(&nan, &suma, &r))
}
