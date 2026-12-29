//! Lo que una GPU no admite de un programa, para `osirc verify --target` (spec/verifier-invariants.md §2.4).
//!
//! No hay una lista de límites que mantener al día: los pone el propio generador. Con [`Limites`]
//! apunta cada rechazo y sigue con lo demás, y lo que escribe se tira. Así, un programa sin límites
//! es exactamente uno del que se genera código.
use super::*;

/// Algo que la GPU no admite: el rechazo del generador y dónde más se repite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuLimit {
    /// La función donde está escrito y la primera operación afectada.
    pub error: LowerError,
    /// Otras operaciones de la misma función con el mismo problema, por orden.
    pub also: Vec<Span>,
    /// Si la función se usa desde un bucle de otra, cuáles.
    pub callers: BTreeSet<String>,
}

/// Los rechazos de un módulo. Uno por función y motivo: diez operaciones en `f64` son un solo fallo.
#[derive(Default)]
pub(crate) struct Limites(pub Vec<GpuLimit>);

/// Mensaje de lo que solo falla porque usa algo ya apuntado.
pub(crate) const CONSECUENCIA: &str = "";

/// El valor de una operación que no se pudo escribir.
pub(super) const SIN_VALOR: &str = "\0";

impl Limites {
    /// `de` es la función del bucle.
    fn apunta(&mut self, de: &str, error: LowerError) {
        if error.message == CONSECUENCIA {
            return;
        }
        let i = self.0.iter().position(|l| l.error.function == error.function && l.error.message == error.message);
        let l = match i {
            Some(i) => &mut self.0[i],
            None => {
                self.0.push(GpuLimit { error: error.clone(), also: Vec::new(), callers: BTreeSet::new() });
                self.0.last_mut().unwrap()
            }
        };
        if error.function != de {
            l.callers.insert(de.to_string());
        }
        if let Some(at) = error.at.filter(|at| l.error.at != Some(*at))
            && let Err(k) = l.also.binary_search_by_key(&(at.line, at.col), |s| (s.line, s.col))
        {
            l.also.insert(k, at);
        }
    }
}

/// Al generar código, un rechazo lo para todo. Con `limites`, se apunta y se sigue.
pub(crate) fn pasa(limites: Option<&RefCell<Limites>>, de: &str, r: MResult<()>) -> MResult<()> {
    let Some(l) = limites else { return r };
    if let Err(e) = r {
        l.borrow_mut().apunta(de, e);
    }
    Ok(())
}

/// Los de un bucle suelto, con la forma que tiene dentro de una biblioteca.
pub(super) fn de_un_bucle(m: &Module, func: &FnDecl, baja: impl FnOnce(&mut FnLowerer) -> MResult<()>) -> Vec<GpuLimit> {
    let mut mo = MetalOut { ranged: true, limites: Some(Default::default()), ..Default::default() };
    let mut fl = FnLowerer { m, func, tg: 256, out: &mut mo, k_idx: 0, at: None };
    let r = baja(&mut fl);
    fl.pasa(r).expect("con `limites` no se para");
    mo.limites.take().unwrap_or_default().into_inner().0
}

impl MetalOut {
    pub(crate) fn pasa(&self, de: &str, r: MResult<()>) -> MResult<()> {
        pasa(self.limites.as_ref(), de, r)
    }
}

impl KernelBuilder<'_> {
    pub(super) fn pasa(&self, r: MResult<()>) -> MResult<()> {
        pasa(self.limites, &self.fn_name, r)
    }

    /// Lo que ocupa el sitio de un valor que no se pudo escribir. Con un tipo que la GPU sí tiene, lo
    /// que lo use se sigue mirando; sin él, lo que lo use es consecuencia ([`CONSECUENCIA`]).
    pub(super) fn hueco(&self, ty: Option<&TypeExpr>) -> (String, TypeExpr) {
        match ty.filter(|t| self.ty(t).is_ok()) {
            Some(t) => ("0".into(), t.clone()),
            None => (SIN_VALOR.into(), TypeExpr::Bool),
        }
    }

    fn token(&self, e: Option<&Expr>) -> bool {
        matches!(e, Some(Expr::Var(v)) if self.locals.get(v).is_some_and(|(_, t)| t.is_linear()))
    }

    /// Los resultados de un nodo que no se pudo escribir. Los tokens siguen: que falle una escritura
    /// no dice nada de la siguiente.
    pub(super) fn sin_valor(&mut self, nid: NodeId) {
        let node = self.m.node(nid);
        for (i, b) in node.bindings.iter().enumerate() {
            let (token, ty) = match &node.kind {
                NodeKind::Store { .. } | NodeKind::ParFor { .. } => (true, None),
                NodeKind::Load { .. } => (i > 0, None),
                NodeKind::Fold { acc_ty, .. } => (i > 0, Some(acc_ty)),
                NodeKind::ThetaWhile { inits, .. } => (self.token(inits.get(i)), None),
                NodeKind::Const { ty, .. } | NodeKind::Cast { target_ty: ty, .. } => (false, Some(ty)),
                NodeKind::Call { callee, .. } => (false, self.m.find_function(callee).and_then(|f| f.returns.get(i)).map(|(_, t)| t)),
                _ => (false, None),
            };
            let v = if token { (String::new(), TypeExpr::StateToken(String::new())) } else { self.hueco(ty) };
            self.locals.insert(b.clone(), v);
        }
    }

    /// Un `fold` o una rama que falla por su tipo o su condición se queda sin mirar por dentro.
    /// Se mira ahora, para decirlo todo de una vez.
    pub(super) fn mira_dentro(&mut self, nid: NodeId) -> MResult<()> {
        let m = self.m;
        let kind = &m.node(nid).kind;
        match kind {
            NodeKind::Gamma { .. } => {}
            NodeKind::Fold { idx_var, end, .. } => {
                let ty = self.expr(end, Some(&TypeExpr::u64_wrap())).ok().map(|(_, t)| t);
                self.locals.insert(idx_var.clone(), self.hueco(ty.as_ref()));
            }
            NodeKind::ThetaWhile { idx_var, acc_vars, inits, .. } => {
                self.locals.insert(idx_var.clone(), self.hueco(Some(&TypeExpr::u64_wrap())));
                for (v, e) in acc_vars.iter().zip(inits) {
                    let valor = if self.token(Some(e)) {
                        (String::new(), TypeExpr::StateToken(String::new()))
                    } else {
                        let ty = self.expr(e, None).ok().map(|(_, t)| t);
                        self.hueco(ty.as_ref())
                    };
                    self.locals.insert(v.clone(), valor);
                }
            }
            _ => return Ok(()),
        }
        // Las que ya se han recorrido tienen aquí sus usos.
        for r in child_regions(kind).into_iter().filter(|r| !self.unicas_de.contains_key(r)).collect::<Vec<_>>() {
            self.nodos(r, &m.region(r).nodes)?;
        }
        Ok(())
    }
}
