//! `par_blocks` en la GPU: 32 hilos (un grupo SIMD en Metal, un warp en CUDA) por bloque.
//!
//! Los 32 recorren el mismo cuerpo a la vez. Se reparten las vueltas de los `fold` que se pueden
//! reordenar, con todos acabando con el mismo total, y las de los `par_for`, donde cada uno
//! escribe lo suyo; lo demás lo calculan todos por igual. Tras cada tanda de escrituras se
//! esperan, así que la siguiente lectura ve lo que escribieron los otros. El bloque se queda en
//! memoria de la GPU de una vuelta a otra: lo que se ahorra frente a un kernel por paso es volver
//! a pasar el estado entero de un búfer a otro.
//!
//! En CUDA, un `par_for` y el `fold` que va justo detrás y recorre lo que ese acaba de escribir van en un solo bucle: nadie lo vuelve a leer
//! de la memoria, y cada hilo pide las lecturas de varias vueltas antes de esperar a la primera ([`Tras`]). El `fold` suma en el mismo
//! orden que por su cuenta y da los mismos bits.
//!
//! En Metal, si el bloque cabe en los registros de sus hilos, se queda en ellos ([`registros`]). Si no,
//! el kernel no se puede repetir (ya ha escrito encima de lo que leyó), así que en Metal
//! las comprobaciones de subnormales son exactas a la primera. Todo `f32` que entra se mira al
//! leerlo, con un mínimo por lectura, y las operaciones ([`PRELUDIO`]) ya solo miran si su
//! resultado pudo ser subnormal.
use super::*;

mod registros;
use registros::Registros;

/// Lo que cambia en un kernel por bloques.
#[derive(Default)]
pub(super) struct Bloques {
    /// Variable OSIR del bloque -> (nombre MSL, tipo del elemento).
    de: HashMap<String, (String, TypeExpr)>,
    /// Subbloque MSL -> bloque raíz MSL del que proviene (`blk0`, `blk1`, …).
    origen: HashMap<String, String>,
    /// Contador de subbloques MSL creados con `slice.sub`.
    sub_idx: u32,
    /// Cuántas lecturas de cada bloque raíz (por nombre MSL) hay en todo el cuerpo del `par_blocks`.
    lecturas: HashMap<String, usize>,
    /// Dentro de un bucle repartido: cada hilo hace otra cosa y ahí no se reparte nada más.
    pub en_carril: bool,
    /// Se está traduciendo la versión con el bloque en registros.
    registros: Option<Registros>,
    /// Lo que acaba de escribir la vuelta en curso de un `par_for`, para el `fold` que va en su bucle.
    recien: Option<Recien>,
    /// Barreras mínimas de memoria `device` para las escrituras del `par_blocks`.
    barreras: PlanBarreras,
}

/// Un `fold` que va justo detrás de un `par_for` y, del bloque que ese escribe, solo lee el elemento de su vuelta.
pub(super) struct Tras {
    op: ReduceOp,
    acc_ty: TypeExpr,
    end: Expr,
    init: Expr,
    idx_var: String,
    body: RegionId,
    mismos: HashSet<String>,
    out_var: String,
}

/// Barreras necesarias antes y después de una escritura (`store` o `par_for`) sobre un bloque.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Barreras {
    antes: bool,
    despues: bool,
}

impl Barreras {
    const AMBAS: Barreras = Barreras { antes: true, despues: true };
}

/// Plan de barreras `mem_device` (o `osir_warp_sync` en CUDA) dentro de un `par_blocks`.
/// Los bloques siempre viven en espacio `device` (nunca en `threadgroup`), así que cada
/// sincronización es `mem_device` cuando hay riesgo real entre carriles o se omite del todo
/// cuando no lo hay.
#[derive(Default)]
struct PlanBarreras {
    /// Si es `true`, se conserva la barrera antes y después en todas las escrituras.
    conservador: bool,
    /// Barreras por región del cuerpo de cada `par_for` (única por nodo en el módulo).
    par_for: HashMap<RegionId, Barreras>,
    /// Barreras por nombre MSL del bloque (`blk{j}`) para los `store` sobre ese bloque.
    store: HashMap<String, Barreras>,
}

impl PlanBarreras {
    fn de_par_for(&self, body: RegionId) -> Barreras {
        if self.conservador {
            return Barreras::AMBAS;
        }
        self.par_for.get(&body).copied().unwrap_or(Barreras::AMBAS)
    }

    fn de_store(&self, buf: &str) -> Barreras {
        if self.conservador {
            return Barreras::AMBAS;
        }
        self.store.get(buf).copied().unwrap_or(Barreras::AMBAS)
    }
}

const ESC_CARRIL: u8 = 1 << 0;
const ESC_CERO: u8 = 1 << 1;
const LEE_CRUZADO: u8 = 1 << 2;
const LEE_CARRIL: u8 = 1 << 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Escritor {
    ParFor(u32, usize),
    Store(usize),
}

#[derive(Clone)]
struct EstadoBarreras {
    bits: Vec<u8>,
    pendientes: BTreeSet<Escritor>,
}

impl EstadoBarreras {
    fn nuevo(n: usize) -> Self {
        Self { bits: vec![0; n], pendientes: BTreeSet::new() }
    }

    fn limpia_todo(&mut self) {
        self.bits.fill(0);
        self.pendientes.clear();
    }

    fn une(&mut self, otro: &Self) -> bool {
        let mut cambio = false;
        for (a, b) in self.bits.iter_mut().zip(&otro.bits) {
            let u = *a | *b;
            if u != *a {
                *a = u;
                cambio = true;
            }
        }
        for &w in &otro.pendientes {
            if self.pendientes.insert(w) {
                cambio = true;
            }
        }
        cambio
    }
}

struct Planificador<'a> {
    m: &'a Module,
    /// Variable OSIR del bloque -> índice `0..nombres.len()`.
    indices: HashMap<String, usize>,
    /// Índice -> nombre MSL (`blk{j}`).
    nombres: Vec<String>,
    plan: PlanBarreras,
}

/// Análisis conservador de dependencias RAW/WAR/WAW entre los 32 carriles de un `par_blocks`.
fn planifica_barreras(m: &Module, body: RegionId, vars_bloque: &HashMap<String, String>) -> PlanBarreras {
    if vars_bloque.is_empty() {
        return PlanBarreras::default();
    }
    let mut pares: Vec<(&String, &String)> = vars_bloque.iter().collect();
    pares.sort_by_key(|(_, msl)| *msl);
    let mut indices = HashMap::with_capacity(pares.len());
    let mut nombres = Vec::with_capacity(pares.len());
    for (i, (var, msl)) in pares.into_iter().enumerate() {
        indices.insert(var.clone(), i);
        nombres.push(msl.clone());
    }
    let mut p = Planificador { m, indices, nombres, plan: PlanBarreras::default() };
    let mut estado = EstadoBarreras::nuevo(p.nombres.len());
    p.analiza_region(body, &mut estado);
    p.plan
}

impl Planificador<'_> {
    fn bloque_idx(&self, e: &Expr) -> Option<usize> {
        match e {
            Expr::Var(v) => self.indices.get(v).copied(),
            _ => None,
        }
    }

    fn expr_pasa_bloque(&self, e: &Expr) -> bool {
        match e {
            Expr::Var(v) => self.indices.contains_key(v),
            Expr::Field(base, _) => self.expr_pasa_bloque(base),
            Expr::Index(_, _) | Expr::Lit(_, _) => false,
        }
    }

    fn llama_puro(&self, callee: &str, visitando: &mut HashSet<String>) -> bool {
        let Some(f) = self.m.find_function(callee) else { return false };
        if !visitando.insert(callee.to_string()) {
            return false;
        }
        let ok = self.region_pura(f.body, visitando);
        visitando.remove(callee);
        ok
    }

    fn region_pura(&self, rid: RegionId, visitando: &mut HashSet<String>) -> bool {
        for &nid in &self.m.region(rid).nodes {
            let kind = &self.m.node(nid).kind;
            match kind {
                NodeKind::Store { .. }
                | NodeKind::ParFor { .. }
                | NodeKind::ParBlocks { .. }
                | NodeKind::SliceSub { .. }
                | NodeKind::AtomicRmw { .. }
                | NodeKind::AtomicCas { .. }
                | NodeKind::Io { .. }
                | NodeKind::RegionAlloc { .. } => return false,
                NodeKind::ForeignCall { callee, .. } => {
                    if callee != osir_core::counts::COUNT {
                        return false;
                    }
                }
                NodeKind::Call { callee, .. } => {
                    if !self.llama_puro(callee, visitando) {
                        return false;
                    }
                }
                _ => {
                    if child_regions(kind).into_iter().any(|c| !self.region_pura(c, visitando)) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Lectura cruzada del bloque `b`: si hay escrituras pendientes sobre `b`, les exige
    /// barrera `despues` para que este acceso observe lo escrito por otros carriles.
    fn lee_bloque_raw(&mut self, b: usize, estado: &mut EstadoBarreras) {
        if (estado.bits[b] & (ESC_CARRIL | ESC_CERO)) != 0 {
            let mut restantes = BTreeSet::new();
            for w in estado.pendientes.iter().copied() {
                let wb = match w {
                    Escritor::ParFor(rid, wb) => {
                        if wb == b {
                            self.plan.par_for.entry(RegionId(rid)).or_default().despues = true;
                        }
                        wb
                    }
                    Escritor::Store(wb) => {
                        if wb == b {
                            self.plan.store.entry(self.nombres[wb].clone()).or_default().despues = true;
                        }
                        wb
                    }
                };
                if wb != b {
                    restantes.insert(w);
                }
            }
            estado.pendientes = restantes;
            estado.bits[b] &= !(ESC_CARRIL | ESC_CERO);
        }
        estado.bits[b] |= LEE_CRUZADO;
    }

    fn lee_bloque_en(&mut self, slice: &Expr, estado: &mut EstadoBarreras) {
        if let Some(b) = self.bloque_idx(slice) {
            self.lee_bloque_raw(b, estado);
        } else {
            self.lee_expr(slice, estado);
        }
    }

    fn lee_expr(&mut self, e: &Expr, estado: &mut EstadoBarreras) {
        match e {
            Expr::Index(base, idx) => {
                self.lee_expr(idx, estado);
                self.lee_bloque_en(base, estado);
            }
            Expr::Field(base, _) => {
                if self.expr_pasa_bloque(base) {
                    self.plan.conservador = true;
                    return;
                }
                self.lee_expr(base, estado);
            }
            Expr::Var(_) | Expr::Lit(_, _) => {}
        }
    }

    fn analiza_bucle(&mut self, body: RegionId, estado: &mut EstadoBarreras) {
        let mut entrada = estado.clone();
        loop {
            if self.plan.conservador {
                return;
            }
            let mut salida = entrada.clone();
            self.analiza_region(body, &mut salida);
            if !entrada.une(&salida) {
                break;
            }
        }
        *estado = entrada;
    }

    fn recolecta_expr_par_for(
        &self,
        e: &Expr,
        par_for_body: RegionId,
        idx_var: &str,
        en_bucle: bool,
        cruzadas: &mut [bool],
        carril: &mut [bool],
    ) -> bool {
        match e {
            Expr::Index(base, idx) => {
                if !self.recolecta_expr_par_for(idx, par_for_body, idx_var, en_bucle, cruzadas, carril) {
                    return false;
                }
                if let Some(b) = self.bloque_idx(base) {
                    if !en_bucle && registros::es_la_vuelta(self.m, par_for_body, idx_var, idx) {
                        carril[b] = true;
                    } else {
                        cruzadas[b] = true;
                    }
                    true
                } else {
                    self.recolecta_expr_par_for(base, par_for_body, idx_var, en_bucle, cruzadas, carril)
                }
            }
            Expr::Field(base, _) => {
                if self.expr_pasa_bloque(base) {
                    return false;
                }
                self.recolecta_expr_par_for(base, par_for_body, idx_var, en_bucle, cruzadas, carril)
            }
            Expr::Var(_) | Expr::Lit(_, _) => true,
        }
    }

    fn recolecta_lecturas_par_for(
        &self,
        rid: RegionId,
        par_for_body: RegionId,
        idx_var: &str,
        en_bucle: bool,
        cruzadas: &mut [bool],
        carril: &mut [bool],
    ) -> bool {
        let reg = self.m.region(rid);
        for &nid in &reg.nodes {
            let kind = &self.m.node(nid).kind;
            match kind {
                NodeKind::Store { .. } | NodeKind::ParFor { .. } | NodeKind::ParBlocks { .. } => return false,
                NodeKind::ForeignCall { callee, args, .. } => {
                    if callee != osir_core::counts::COUNT {
                        return false;
                    }
                    if args.iter().any(|a| !self.recolecta_expr_par_for(a, par_for_body, idx_var, en_bucle, cruzadas, carril)) {
                        return false;
                    }
                }
                NodeKind::Call { callee, args, lend, .. } => {
                    if args.iter().chain(lend).any(|a| {
                        self.expr_pasa_bloque(a)
                            || !self.recolecta_expr_par_for(a, par_for_body, idx_var, en_bucle, cruzadas, carril)
                    }) {
                        return false;
                    }
                    if !self.llama_puro(callee, &mut HashSet::new()) {
                        return false;
                    }
                }
                NodeKind::SliceSub { slice, .. } => {
                    if self.expr_pasa_bloque(slice) {
                        return false;
                    }
                    let mut ok = true;
                    for_each_expr_in_kind(kind, &mut |e| {
                        ok &= self.recolecta_expr_par_for(e, par_for_body, idx_var, en_bucle, cruzadas, carril);
                    });
                    if !ok {
                        return false;
                    }
                }
                NodeKind::Load { slice, index, state, .. } => {
                    if !self.recolecta_expr_par_for(index, par_for_body, idx_var, en_bucle, cruzadas, carril)
                        || !self.recolecta_expr_par_for(state, par_for_body, idx_var, en_bucle, cruzadas, carril)
                    {
                        return false;
                    }
                    if let Some(b) = self.bloque_idx(slice) {
                        if !en_bucle && registros::es_la_vuelta(self.m, par_for_body, idx_var, index) {
                            carril[b] = true;
                        } else {
                            cruzadas[b] = true;
                        }
                    } else if !self.recolecta_expr_par_for(slice, par_for_body, idx_var, en_bucle, cruzadas, carril) {
                        return false;
                    }
                }
                NodeKind::Fold { start, end, init, lend, body, .. } => {
                    if [start, end, init].into_iter().chain(lend).any(|e| {
                        !self.recolecta_expr_par_for(e, par_for_body, idx_var, en_bucle, cruzadas, carril)
                    }) {
                        return false;
                    }
                    if !self.recolecta_lecturas_par_for(*body, par_for_body, idx_var, true, cruzadas, carril) {
                        return false;
                    }
                }
                NodeKind::ThetaWhile { max, inits, idx_var: w_idx, acc_vars, body, .. } => {
                    if std::iter::once(max).chain(inits).any(|e| {
                        !self.recolecta_expr_par_for(e, par_for_body, idx_var, en_bucle, cruzadas, carril)
                    }) {
                        return false;
                    }
                    let sombreado = en_bucle || w_idx == idx_var || acc_vars.iter().any(|a| a == idx_var);
                    if !self.recolecta_lecturas_par_for(*body, par_for_body, idx_var, sombreado, cruzadas, carril) {
                        return false;
                    }
                }
                _ => {
                    let mut ok = true;
                    for_each_expr_in_kind(kind, &mut |e| {
                        ok &= self.recolecta_expr_par_for(e, par_for_body, idx_var, en_bucle, cruzadas, carril);
                    });
                    if !ok {
                        return false;
                    }
                    for c in child_regions(kind) {
                        if !self.recolecta_lecturas_par_for(c, par_for_body, idx_var, en_bucle, cruzadas, carril) {
                            return false;
                        }
                    }
                }
            }
        }
        terminator_exprs(&reg.term)
            .into_iter()
            .all(|e| self.recolecta_expr_par_for(e, par_for_body, idx_var, en_bucle, cruzadas, carril))
    }

    fn analiza_region(&mut self, rid: RegionId, estado: &mut EstadoBarreras) {
        if self.plan.conservador {
            return;
        }
        let reg = self.m.region(rid);
        for &nid in &reg.nodes {
            if self.plan.conservador {
                return;
            }
            let kind = &self.m.node(nid).kind;
            match kind {
                NodeKind::ForeignCall { callee, args, .. } => {
                    if callee == osir_core::counts::COUNT {
                        for a in args {
                            self.lee_expr(a, estado);
                        }
                    } else {
                        self.plan.conservador = true;
                        return;
                    }
                }
                NodeKind::Call { callee, args, lend, .. } => {
                    for a in args.iter().chain(lend) {
                        self.lee_expr(a, estado);
                    }
                    if args.iter().chain(lend).any(|a| self.expr_pasa_bloque(a))
                        || !self.llama_puro(callee, &mut HashSet::new())
                    {
                        self.plan.conservador = true;
                        return;
                    }
                }
                NodeKind::SliceSub { slice, .. } => {
                    if self.expr_pasa_bloque(slice) {
                        self.plan.conservador = true;
                        return;
                    }
                    for_each_expr_in_kind(kind, &mut |e| self.lee_expr(e, estado));
                }
                NodeKind::Gamma { cond, then_region, else_region } => {
                    self.lee_expr(cond, estado);
                    let mut est_then = estado.clone();
                    let mut est_else = estado.clone();
                    self.analiza_region(*then_region, &mut est_then);
                    self.analiza_region(*else_region, &mut est_else);
                    est_then.une(&est_else);
                    *estado = est_then;
                }
                NodeKind::Fold { start, end, init, lend, body, .. } => {
                    self.lee_expr(start, estado);
                    self.lee_expr(end, estado);
                    self.lee_expr(init, estado);
                    for e in lend {
                        self.lee_expr(e, estado);
                    }
                    // Los `fold` se pueden repartir entre carriles y dar 0 o más vueltas.
                    self.analiza_bucle(*body, estado);
                }
                NodeKind::ThetaWhile { max, inits, body, .. } => {
                    self.lee_expr(max, estado);
                    for e in inits {
                        self.lee_expr(e, estado);
                    }
                    self.analiza_bucle(*body, estado);
                }
                NodeKind::Load { slice, index, state, .. } => {
                    self.lee_expr(index, estado);
                    self.lee_expr(state, estado);
                    self.lee_bloque_en(slice, estado);
                }
                NodeKind::Store { slice, index, value, state, .. } => {
                    let Some(b) = self.bloque_idx(slice) else {
                        self.plan.conservador = true;
                        return;
                    };
                    // En `store()`, `index` y `value` se evalúan antes de la barrera `antes`.
                    self.lee_expr(index, estado);
                    self.lee_expr(value, estado);
                    self.lee_expr(state, estado);
                    // `store` escribe en el carril 0: solo necesita `antes` por WAR o por un
                    // `par_for` previo (WAW entre distintos carriles). Dos `store` al mismo bloque
                    // ocurren ambos en el carril 0 en orden de programa.
                    let necesita_antes = (estado.bits[b] & (LEE_CRUZADO | LEE_CARRIL | ESC_CARRIL)) != 0;
                    let entry = self.plan.store.entry(self.nombres[b].clone()).or_default();
                    if necesita_antes {
                        entry.antes = true;
                        estado.limpia_todo();
                    }
                    estado.bits[b] |= ESC_CERO;
                    estado.pendientes.insert(Escritor::Store(b));
                }
                NodeKind::ParFor { out_slice, out_state, idx_var, body, .. } => {
                    let Some(b) = self.bloque_idx(out_slice) else {
                        self.plan.conservador = true;
                        return;
                    };
                    self.lee_expr(out_state, estado);
                    let n = self.nombres.len();
                    let mut lecturas_cruzadas = vec![false; n];
                    let mut lecturas_carril = vec![false; n];
                    if !self.recolecta_lecturas_par_for(*body, *body, idx_var, false, &mut lecturas_cruzadas, &mut lecturas_carril) {
                        self.plan.conservador = true;
                        return;
                    }
                    // Requiere barrera antes si:
                    // - Hay lectura cruzada previa de `b` (WAR) o un `store` previo en `b` (WAW/RAW).
                    // - Este cuerpo lee cruzadamente algún bloque escrito sin barrera (RAW).
                    // - Este cuerpo lee por carril algún bloque escrito por `store` en carril 0 (RAW).
                    let mut necesita_antes = (estado.bits[b] & (LEE_CRUZADO | ESC_CERO)) != 0;
                    for i in 0..n {
                        if lecturas_cruzadas[i] && (estado.bits[i] & (ESC_CARRIL | ESC_CERO)) != 0 {
                            necesita_antes = true;
                        }
                        if lecturas_carril[i] && (estado.bits[i] & ESC_CERO) != 0 {
                            necesita_antes = true;
                        }
                    }
                    let entry = self.plan.par_for.entry(*body).or_default();
                    if necesita_antes {
                        entry.antes = true;
                        estado.limpia_todo();
                    }
                    for i in 0..n {
                        if lecturas_cruzadas[i] {
                            estado.bits[i] |= LEE_CRUZADO;
                        }
                        if lecturas_carril[i] {
                            estado.bits[i] |= LEE_CARRIL;
                        }
                    }
                    estado.bits[b] |= ESC_CARRIL;
                    estado.pendientes.insert(Escritor::ParFor(body.0, b));
                }
                _ => {
                    if !child_regions(kind).is_empty() {
                        self.plan.conservador = true;
                        return;
                    }
                    for_each_expr_in_kind(kind, &mut |e| self.lee_expr(e, estado));
                }
            }
        }
        for e in terminator_exprs(&reg.term) {
            self.lee_expr(e, estado);
        }
    }
}

impl Bloques {
    /// El temporal `n` vale lo que `e`.
    pub(super) fn hereda(&mut self, e: &str, n: &str) {
        if let Some(r) = &mut self.registros {
            r.hereda(e, n);
        }
    }
}

/// El elemento que acaba de escribir un `par_for`: el bloque, los índices de OSIR que lo nombran y el valor.
struct Recien {
    buf: String,
    mismos: HashSet<String>,
    valor: String,
}

/// Propaga el bloque raíz MSL a cada subbloque creado con `slice.sub`.
fn origenes_bloques(m: &Module, r: RegionId, roots: &mut HashMap<String, String>) {
    for nid in &m.region(r).nodes {
        let node = m.node(*nid);
        if let NodeKind::SliceSub { slice: Expr::Var(src), .. } = &node.kind
            && let Some(root) = roots.get(src).cloned()
            && let Some(dst) = node.bindings.first()
        {
            roots.insert(dst.clone(), root);
        }
        child_regions(&node.kind).into_iter().for_each(|c| origenes_bloques(m, c, roots));
    }
}

/// Cuántas lecturas de cada slice hay en la región `r`.
fn cuenta_lecturas(m: &Module, r: RegionId, out: &mut HashMap<String, usize>) {
    fn mira(e: &Expr, out: &mut HashMap<String, usize>) {
        match e {
            Expr::Index(b, idx) => {
                if let Expr::Var(v) = b.as_ref() {
                    *out.entry(v.clone()).or_insert(0) += 1;
                } else {
                    mira(b, out);
                }
                mira(idx, out);
            }
            Expr::Field(b, _) => mira(b, out),
            Expr::Var(_) | Expr::Lit(_, _) => {}
        }
    }
    for nid in &m.region(r).nodes {
        let kind = &m.node(*nid).kind;
        if let NodeKind::Load { slice: Expr::Var(v), .. } = kind {
            *out.entry(v.clone()).or_insert(0) += 1;
        }
        for_each_expr_in_kind(kind, &mut |e| mira(e, out));
        child_regions(kind).into_iter().for_each(|c| cuenta_lecturas(m, c, out));
    }
    terminator_exprs(&m.region(r).term).into_iter().for_each(|e| mira(e, out));
}

/// Un `par_blocks`, sin sus tokens.
pub(crate) struct Bucle<'a> {
    pub count: &'a Expr,
    pub outs: &'a [BlockOut],
    pub idx_var: &'a str,
    pub body: RegionId,
}

/// Las operaciones de [`f32_prelude`] cuando ya se sabe que los operandos no son subnormales.
pub(crate) const PRELUDIO: &str = "\
// Con operandos normales o 0, solo puede cambiar un resultado que en IEEE es subnormal: aquí, un 0
// que no lo es de verdad. `fma`, como `osir_fma_x`.
static inline __attribute__((unused)) float osir_nadd(float a, float b, thread uint& s) { const float r = a + b; s = s | (uint(osir_mag(r) == 0u) & uint(a != -b)); return r; }
static inline __attribute__((unused)) float osir_nsub(float a, float b, thread uint& s) { const float r = a - b; s = s | (uint(osir_mag(r) == 0u) & uint(a != b)); return r; }
static inline __attribute__((unused)) float osir_nmul(float a, float b, thread uint& s) { const float r = a * b; s = s | (uint(osir_mag(r) == 0u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0u)); return r; }
static inline __attribute__((unused)) float osir_ndiv(float a, float b, thread uint& s) { const float r = a / b; s = s | (uint(osir_mag(r) == 0u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0x7f800000u)); return r; }
static inline __attribute__((unused)) float osir_nfma(float a, float b, float c, thread uint& s) { const float r = fma(a, b, c); const uint p = osir_mag(a) + osir_mag(b); s = s | (uint(p < 0x40000000u) & uint(osir_mag(c) < 0x18800000u) & uint(osir_mag(a) != 0u) & uint(osir_mag(b) != 0u)) | (uint(osir_mag(r) == 0u) & uint(osir_mag(c) != 0u) & (uint(p < 0x57800000u) | osir_tiny(c, 0x0c000000u))); return r; }

";

/// Kernel aislado de un `par_blocks`, para un lote.
pub(crate) fn block_loop(m: &Module, func: &FnDecl, b: &Bucle, types: &HashMap<String, TypeExpr>) -> MResult<Suelto> {
    let mut mo = MetalOut { ranged: true, ..Default::default() };
    let mut fl = FnLowerer { m, func, tg: 256, out: &mut mo, k_idx: 0, at: None };
    fl.par_blocks(NodeId(0), b, types)?;
    Ok(suelto(m, mo))
}

/// Todo por lo que [`block_loop`] no da un kernel.
pub(crate) fn block_limits(m: &Module, func: &FnDecl, b: &Bucle, types: &HashMap<String, TypeExpr>) -> Vec<GpuLimit> {
    limites::de_un_bucle(m, func, |fl| fl.par_blocks(NodeId(0), b, types))
}

impl FnLowerer<'_> {
    pub(super) fn par_blocks(&mut self, nid: NodeId, b: &Bucle, types: &HashMap<String, TypeExpr>) -> MResult<()> {
        let name = if self.out.ranged { "osir_loop".to_string() } else { self.next_name("par_blocks") };
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.limites = self.out.limites.as_ref();
        k.ranged = self.out.ranged;
        k.lanes = true;
        k.vueltas = desenrolla();
        k.locals.insert(b.idx_var.to_string(), ("idx".into(), TypeExpr::u64_wrap()));
        let mut bloques = Bloques::default();
        let (mut outs, mut bufs, mut partes) = (Vec::new(), Vec::new(), String::new());
        let mut vars_bloque = HashMap::new();
        for (j, o) in b.outs.iter().enumerate() {
            let (slice, elem) = self.slice_of(&o.slice, types, "output")?;
            let t = k.ty(&elem)?;
            let (w, _) = k.expr(&o.size, Some(&TypeExpr::u64_wrap()))?;
            let dev = if cuda() { "" } else { "device " };
            let restr = if cuda() { "" } else { "__restrict__ " };
            let _ = writeln!(partes, "\t{dev}{t}* {restr}const blk{j} = out{j} + (ulong)gid * {w};\n\tconst ulong blk{j}_len = {w};");
            bloques.de.insert(o.slice_var.clone(), (format!("blk{j}"), elem));
            vars_bloque.insert(o.slice_var.clone(), format!("blk{j}"));
            k.locals.insert(o.state_var.clone(), (String::new(), TypeExpr::StateToken(o.block.clone())));
            outs.push(t);
            bufs.push(MetalBuffer::Slice { name: slice, write: true });
        }
        bloques.barreras = planifica_barreras(self.m, b.body, &vars_bloque);
        let mut lecturas_vars = HashMap::new();
        cuenta_lecturas(self.m, b.body, &mut lecturas_vars);
        let mut roots: HashMap<String, String> = bloques.de.iter().map(|(v, (msl, _))| (v.clone(), msl.clone())).collect();
        origenes_bloques(self.m, b.body, &mut roots);
        for (var, root) in &roots {
            if let Some(&cnt) = lecturas_vars.get(var) {
                *bloques.lecturas.entry(root.clone()).or_insert(0) += cnt;
            }
        }
        bufs.push(MetalBuffer::Count);
        k.bloques = Some(bloques);
        k.body(b.body, &vec![None; b.outs.len()])?;
        k.finish();
        let fname = self.func.name.clone();
        let (sub_decl, mut sub_flag) = k.subn_wrap("\t");
        let mut mira = String::new();
        if k.subn {
            mira.push_str("\tuint osir_lo = 0xffffffffu;\n");
            let mut caps: Vec<String> = k.capturas_f32().into_iter().collect();
            caps.sort();
            caps.iter().for_each(|c| mira += &format!("\tosir_lo = min(osir_lo, osir_mag({c}) - 1u);\n"));
            sub_flag.insert_str(0, "\tsub = sub | uint(osir_lo < 0x007fffffu);\n");
        }
        let body = k.lines.join("\n");
        let prueba_tap = !cuda() && self.out.ranged && self.es_rms_suma_tap_fused(b.outs);
        let rapida = if prueba_tap { String::new() } else { self.en_registros(&mut k, b) };
        let mut text = String::new();
        if cuda() {
            let mut params: Vec<CudaParam> = outs.iter().enumerate().map(|(j, t)| (t.clone(), format!("out{j}"), false)).collect();
            params.push(("uint".into(), "n".into(), true));
            let (xp, xb) = k.extra_params_cuda()?;
            params.extend(xp);
            bufs.extend(xb);
            let (plist, pro) = cuda_params(&params);
            let _ = writeln!(
                text,
                "// Generic CUDA kernel lowered from RVSDG `par_blocks` in `{fname}`\n\
                 // Buffers: {desc}\n\
                 extern \"C\" __global__ void {name}(\n{plist}) {{\n{pro}\
                 \t// osir-lanes 32: un warp por bloque\n\
                 \tconst uint gid = osir_gid() / 32u;\n\
                 \tconst uint osir_lane = osir_gid() % 32u;\n\
                 \tif (gid >= n) return;\n\
                 {decls}{partes}{sub_decl}\t{{\n{body}\n\t}}\n\
                 {sub_flag}\
                 }}\n",
                desc = describe(&bufs),
                decls = k.decls("\t", None),
            );
        } else {
            let mut params = String::new();
            for (j, t) in outs.iter().enumerate() {
                let _ = writeln!(params, "\tdevice {t}* __restrict__ out{j} [[buffer({j})]],");
            }
            let _ = writeln!(params, "\tconstant uint& n [[buffer({})]],", outs.len());
            if prueba_tap {
                let prev_traps = k.traps;
                k.traps = true;
                let (tap_extra, tap_xb) = k.extra_params(bufs.len())?;
                k.traps = prev_traps;
                let mut tap_bufs = bufs.clone();
                tap_bufs.extend(tap_xb);
                let decls = k.decls("\t\t", None);
                let partes_loop: String = partes.lines().map(|l| format!("\t{l}\n")).collect();
                let tap_args = tesela::norma::TapArgs {
                    k: &k,
                    bufs: &tap_bufs,
                    extra: &tap_extra,
                    decls: &decls,
                    partes: &partes_loop,
                    sub_decl: &sub_decl,
                    mira: &mira,
                    sub_flag: &sub_flag,
                    siempre: &body,
                    shfl: SHFL,
                    name: &name,
                    outs: b.outs,
                    out_types: &outs,
                    nid,
                    count: b.count,
                };
                if let Some((tap_text, kernel, f32_ops)) = self.rms_suma_tap_fused(tap_args) {
                    self.out.f32_ops |= k.subn || f32_ops;
                    self.out.bloques = true;
                    self.out.body.push_str(&tap_text);
                    self.out.kernels.push(kernel);
                    return Ok(());
                }
            }
            let (extra, xb) = k.extra_params(bufs.len())?;
            bufs.extend(xb);
            let _ = writeln!(
                text,
                "{SHFL}// Generic Metal kernel lowered from RVSDG `par_blocks` in `{fname}`\n\
                 // Buffers: {desc}\n\
                 kernel void {name}(\n\
                 {params}{extra}\tuint osir_tid [[thread_position_in_grid]]) {{\n\
                 \t// osir-lanes 32: un grupo SIMD por bloque\n\
                 \tconst uint gid = osir_tid / 32u;\n\
                 \tconst uint osir_lane = osir_tid % 32u;\n\
                 \tif (gid >= n) return;\n\
                 {decls}{partes}{sub_decl}{mira}{antes}\t{{\n{body}\n\t}}\n\
                 {sub_flag}\
                 }}\n",
                desc = describe(&bufs),
                decls = k.decls("\t", None),
                antes = if rapida.is_empty() { String::new() } else { format!("\tbool osir_hecho = false;\n{rapida}\tif (!osir_hecho)\n") },
            );
        }
        self.out.f32_ops |= k.subn;
        self.out.bloques = true;
        self.out.body.push_str(&text);
        self.out.kernels.push(MetalKernel {
            function: fname,
            name,
            node: nid,
            kind: MetalKernelKind::Blocks,
            threads: MetalThreads::Value(b.count.clone()),
            buffers: bufs,
            lanes: 32,
            tile: 0,
        });
        Ok(())
    }
}

impl KernelBuilder<'_> {
    /// El bloque que se llama `v` en OSIR.
    pub(super) fn bloque(&self, v: &str) -> Option<(String, TypeExpr)> {
        self.bloques.as_ref()?.de.get(v).cloned()
    }

    fn salida_de(&self, e: &Expr) -> MResult<(String, TypeExpr)> {
        match e {
            Expr::Var(v) => self.bloque(v),
            _ => None,
        }
        .ok_or_else(|| self.err("only the blocks of a `par_blocks` can be written inside a kernel"))
    }

    /// Si este punto lo alcanzan los 32 hilos a la vez, y un bucle se puede repartir entre ellos.
    pub(super) fn todos(&self) -> bool {
        match &self.bloques {
            Some(b) => !b.en_carril,
            None => self.lane_depth == Some(self.depth),
        }
    }

    /// Ejecuta `f` como parte de un bucle repartido.
    pub(super) fn en_carril<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let antes = self.bloques.as_mut().map(|b| std::mem::replace(&mut b.en_carril, true));
        let r = f(self);
        if let (Some(b), Some(antes)) = (&mut self.bloques, antes) {
            b.en_carril = antes;
        }
        r
    }

    /// ¿Comprueba los `f32` al entrar (`osir_lo`) para omitir `osir_subn2` en cada operación?
    pub(super) fn usa_nops(&self) -> bool {
        (self.bloques.is_some() || self.mira_entradas) && !cuda()
    }

    /// Un `f32` que viene de memoria o de unos bits: en Metal, que no sea subnormal.
    pub(super) fn entra(&mut self, v: &str, t: &TypeExpr) {
        if self.usa_nops() && is_f32(t) {
            (self.subn, self.traps) = (true, true);
            if self.va_en_registros() {
                return self.mira_leido(v);
            }
            self.push(format!("osir_lo = min(osir_lo, osir_mag({v}) - 1u);"));
        }
    }

    /// Los 32 hilos se esperan: lo escrito antes lo ven todos, y nadie escribe encima de lo que
    /// otro aún está leyendo.
    fn espera(&mut self) {
        let l = if cuda() { "osir_warp_sync();" } else { "simdgroup_barrier(mem_flags::mem_device);" };
        if self.lines.last().is_none_or(|x| x.trim_start() != l) {
            self.push(l);
        }
    }

    fn espera_si(&mut self, hace_falta: bool) {
        if hace_falta {
            self.espera();
        }
    }

    /// ¿Se lee en algún punto del `par_blocks` el bloque raíz de `buf` (o el plan es conservador)?
    fn es_leido(&self, buf: &str) -> bool {
        self.bloques.as_ref().is_some_and(|b| {
            if b.barreras.conservador {
                return true;
            }
            let root = b.origen.get(buf).map(String::as_str).unwrap_or(buf);
            b.lecturas.get(root).copied().unwrap_or(0) > 0
        })
    }

    /// Un `slice.sub` sobre un bloque o subbloque de un `par_blocks`.
    pub(super) fn slice_sub_bloque(&mut self, dst: &str, slice: &Expr, at: &Expr, len: &Expr) -> MResult<()> {
        let (parent, elem) = self.salida_de(slice)?;
        let (av, _) = self.expr(at, Some(&TypeExpr::u64_wrap()))?;
        let (lv, _) = self.expr(len, Some(&TypeExpr::u64_wrap()))?;
        let a = self.tmp("ulong", format!("static_cast<ulong>({av})"));
        let l = self.tmp("ulong", format!("static_cast<ulong>({lv})"));
        let ty = self.ty(&elem)?;
        let dev = if cuda() { "" } else { "device " };
        let (sub_name, root) = {
            let b = self.bloques.as_mut().expect("bloques");
            let n = format!("sub{}", b.sub_idx);
            b.sub_idx += 1;
            let root = b.origen.get(&parent).cloned().unwrap_or_else(|| parent.clone());
            b.origen.insert(n.clone(), root.clone());
            b.de.insert(dst.to_string(), (n.clone(), elem.clone()));
            (n, root)
        };
        self.trap_if(&format!("{a} > {parent}_len || {l} > {parent}_len - {a}"), TRAP_INDEX_OUT_OF_BOUNDS);
        let ok = self.tmp("bool", format!("({a} <= {parent}_len && {l} <= {parent}_len - {a})"));
        self.push(format!("{dev}{ty}* const {sub_name} = {parent} + ({ok} ? {a} : 0ul); (void){sub_name};"));
        self.push(format!("const ulong {sub_name}_len = {ok} ? {l} : 0ul; (void){sub_name}_len;"));
        if self.va_en_registros() {
            self.anota_sub_registro(&sub_name, &root, &parent, &a, &l);
        }
        Ok(())
    }

    pub(super) fn store(&mut self, slice: &Expr, index: &Expr, value: &Expr) -> MResult<()> {
        let (buf, elem) = self.salida_de(slice)?;
        let (iv, it) = self.expr(index, Some(&TypeExpr::u64_wrap()))?;
        let i = self.tmp("ulong", format!("static_cast<ulong>({iv})"));
        let (v, vt) = self.expr(value, Some(&elem))?;
        if self.ty(&vt)? != self.ty(&elem)? {
            return Err(self.err("value written to a block has the wrong type"));
        }
        if self.va_en_registros() {
            // Nadie lee este bloque: no hay a quién esperar.
            if self.llenos().contains_key(&buf) {
                return Err(self.err("the block does not fit in registers"));
            }
            if let Some((_, hi)) = self.cota(&iv, &it) {
                self.guarda(format!("{hi} < {buf}_len"));
                self.push(format!("if (osir_lane == 0u) {{ {buf}[{i}] = {v}; }}"));
                return Ok(());
            }
            self.trap_if(&format!("{i} >= {buf}_len"), TRAP_INDEX_OUT_OF_BOUNDS);
            self.push(format!("if (osir_lane == 0u && {i} < {buf}_len) {{ {buf}[{i}] = {v}; }}"));
            return Ok(());
        }
        self.trap_if(&format!("{i} >= {buf}_len"), TRAP_INDEX_OUT_OF_BOUNDS);
        let bar = self.bloques.as_ref().map(|b| b.barreras.de_store(&buf)).unwrap_or(Barreras::AMBAS);
        let leido = self.es_leido(&buf);
        self.espera_si(bar.antes);
        self.push(format!("if (osir_lane == 0u && {i} < {buf}_len) {{ {buf}[{i}] = {v}; }}"));
        self.espera_si(bar.despues && leido);
        Ok(())
    }

    /// Un `par_for` sobre un bloque: el hilo `l` hace las vueltas `l`, `l + 32`... Como en un
    /// `fold`, van dos versiones: la rápida sabe de antemano que ningún índice se sale.
    pub(super) fn par_for_bloque(&mut self, out: &Expr, idx_var: &str, body: RegionId) -> MResult<()> {
        let salida = self.salida_de(out)?;
        if self.va_en_registros() {
            return self.par_for_en_registros(&salida, idx_var, body);
        }
        let bar = self.bloques.as_ref().map(|b| b.barreras.de_par_for(body)).unwrap_or(Barreras::AMBAS);
        let leido = self.es_leido(&salida.0);
        self.espera_si(bar.antes);
        let antes = std::mem::take(&mut self.lines);
        let locals = self.locals.clone();
        self.spec = Some(Spec::new(self.next));
        let r = self.en_carril(|k| k.vueltas_de_bloque(&salida, idx_var, body));
        let spec = self.spec.take().expect("spec");
        let rapida = std::mem::take(&mut self.lines);
        self.locals = locals.clone();
        r?;
        self.en_carril(|k| k.vueltas_de_bloque(&salida, idx_var, body))?;
        self.locals = locals;
        let lenta = std::mem::replace(&mut self.lines, antes);
        if spec.accesos == 0 {
            self.lines.extend(lenta);
        } else {
            let sangra = |v: Vec<String>| v.into_iter().map(|l| format!("\t{l}"));
            let mut guardas = spec.guardas;
            guardas.dedup();
            self.push(format!("if ({}) {{", guardas.join(" && ")));
            self.lines.extend(sangra(rapida));
            self.push("} else {");
            self.lines.extend(sangra(lenta));
            self.push("}");
        }
        self.espera_si(bar.despues && leido);
        Ok(())
    }

    fn vueltas_de_bloque(&mut self, salida: &(String, TypeExpr), idx_var: &str, body: RegionId) -> MResult<()> {
        let (buf, te) = (&salida.0, self.ty(&salida.1)?);
        let len = format!("{buf}_len");
        let (ct, n) = self.contador(&len);
        if self.spec.is_some()
            && self.vueltas >= 2
            && std::env::var_os("OSIR_GPU_SIN_VERSIONES").is_none()
            && lee_seguido(self.m, body, idx_var)
        {
            let c = self.fresh();
            if ct == "ulong" {
                self.guarda(format!("((ulong)({len})) <= 0x8000000000000000ul"));
            }
            let mas = 32 * (self.vueltas - 1);
            self.push(format!("{ct} {c} = osir_lane;"));
            for (cabeza, vueltas) in [
                (format!("for (; {c} < ({ct}){len} && ({ct}){len} - {c} > {mas}{n}; {c} += {}{n}) {{", mas + 32), self.vueltas),
                (format!("for (; {c} < ({ct}){len}; {c} += 32{n}) {{"), 1),
            ] {
                self.push(cabeza);
                self.depth += 1;
                let mut escribe = Vec::new();
                for i in 0..vueltas {
                    let d = self.tmp("ulong", format!("(ulong)({c} + {}{n})", 32 * i));
                    let y = self.vuelta_de_bloque(salida, &d, idx_var, body)?;
                    let y = self.tmp(&te, y);
                    escribe.push(format!("{buf}[{d}] = {y};"));
                }
                escribe.into_iter().for_each(|l| self.push(l));
                self.depth -= 1;
                self.push("}");
            }
            return Ok(());
        }
        let (c, d) = (self.fresh(), self.fresh());
        self.push(format!("for ({ct} {c} = osir_lane; {c} < ({ct}){len}; {c} += 32{n}) {{"));
        self.depth += 1;
        self.push(format!("const ulong {d} = {c};"));
        let y = self.vuelta_de_bloque(salida, &d, idx_var, body)?;
        self.push(format!("{buf}[{d}] = {y};"));
        self.depth -= 1;
        self.push("}");
        Ok(())
    }

    /// Lo que un `par_for` escribe en el elemento `d` de su bloque.
    fn vuelta_de_bloque(&mut self, (buf, elem): &(String, TypeExpr), d: &str, idx_var: &str, body: RegionId) -> MResult<String> {
        let u64t = TypeExpr::u64_wrap();
        if let Some((_, fin)) = self.cota(&format!("{buf}_len"), &u64t) {
            self.guarda(format!("{fin} >= 1ul"));
            self.pon_cota(d, "0ul".into(), format!("({fin} - 1ul)"));
            self.pon_resto(d, "0ul".into(), 1);
        }
        self.locals.insert(idx_var.to_string(), (d.to_string(), u64t));
        let ys = self.body(body, &[Some(elem.clone())])?;
        let [(y, yt)] = ys.as_slice() else {
            return Err(self.err("`par_for` body must yield exactly one value"));
        };
        if self.ty(yt)? != self.ty(elem)? {
            return Err(self.err("value written to a block has the wrong type"));
        }
        Ok(y.clone())
    }

    /// El nodo `f`, si es un `fold` que puede ir en el bucle del `par_for` que escribe `out` y devuelve `token`: se reparte entre los 32
    /// hilos como él, empieza en 0 y no lee de los bloques más que el elemento de su vuelta. Los dos, cortos y leyendo seguido, que es
    /// cuando desenrollar gana ([`lee_seguido`]).
    pub(super) fn fold_de_lo_escrito(&self, f: NodeId, out: &Expr, token: &str, body: RegionId, idx_var: &str) -> Option<Tras> {
        let (m, Expr::Var(y)) = (self.m, out) else { return None };
        let NodeKind::Fold { op, acc_ty, start, end, init, idx_var: j, body: suyo, lend } = &m.node(f).kind else { return None };
        let solo = self.va_en_registros() || self.vueltas < 2 || !self.todos() || self.inline_depth != 0 || self.wide || self.partes.is_some();
        if solo
            || std::env::var_os("OSIR_GPU_SIN_VERSIONES").is_some()
            || !lend.iter().any(|t| matches!(t, Expr::Var(t) if t == token))
            || !matches!(start, Expr::Lit(Literal::UInt(0), _))
            || reduce_tree_ok(*op, acc_ty).is_err()
            || !lee_seguido(m, body, idx_var)
            || !lee_seguido(m, *suyo, j)
        {
            return None;
        }
        let mut mismos = HashSet::from([j.clone()]);
        let mut bien = true;
        for n in &m.region(*suyo).nodes {
            let n = m.node(*n);
            for_each_expr_in_kind(&n.kind, &mut |e| bien &= self.solo_su_elemento(e, y, &mismos));
            if let NodeKind::Cast { value: Expr::Var(v), target_ty } = &n.kind
                && mismos.contains(v)
                && matches!(int_parts(target_ty), Some((false, 64, _)))
            {
                mismos.extend(n.bindings.first().cloned());
            }
        }
        bien &= terminator_exprs(&m.region(*suyo).term).into_iter().all(|e| self.solo_su_elemento(e, y, &mismos));
        bien.then(|| Tras { op: *op, acc_ty: acc_ty.clone(), end: end.clone(), init: init.clone(), idx_var: j.clone(), body: *suyo, mismos, out_var: y.clone() })
    }

    /// `e` no nombra ningún bloque, salvo `y` en uno de los índices `mismos`.
    fn solo_su_elemento(&self, e: &Expr, y: &str, mismos: &HashSet<String>) -> bool {
        match e {
            Expr::Index(b, i) if matches!(&**b, Expr::Var(b) if b == y) => matches!(&**i, Expr::Var(i) if mismos.contains(i)),
            Expr::Index(b, i) => self.solo_su_elemento(b, y, mismos) && self.solo_su_elemento(i, y, mismos),
            Expr::Field(b, _) => self.solo_su_elemento(b, y, mismos),
            Expr::Var(v) => self.bloque(v).is_none(),
            Expr::Lit(..) => true,
        }
    }

    /// Lo que vale `buf[idx]`, si lo acaba de escribir esta misma vuelta.
    pub(super) fn recien_escrito(&self, buf: &str, idx: &Expr) -> Option<String> {
        let r = self.bloques.as_ref()?.recien.as_ref()?;
        matches!(idx, Expr::Var(i) if r.buf == buf && r.mismos.contains(i)).then(|| r.valor.clone())
    }

    /// Un `par_for` sobre un bloque con el `fold` que lo recorre detrás, en un solo bucle. Da el total. Si al ejecutar el `fold` no va de
    /// punta a punta del bloque, van uno detrás de otro. `None`: no se pueden unir, y no ha escrito nada.
    pub(super) fn par_for_con_fold(&mut self, out: &Expr, idx_var: &str, body: RegionId, tras: &Tras) -> MResult<Option<String>> {
        let salida = self.salida_de(out)?;
        let (ev, et) = self.expr(&tras.end, Some(&TypeExpr::u64_wrap()))?;
        let it = self.ty(&et)?;
        if !matches!(it.as_str(), "ulong" | "uint") {
            return Ok(None);
        }
        let (iv, _) = self.expr(&tras.init, Some(&tras.acc_ty))?;
        let at = self.ty(&tras.acc_ty)?;
        let mut en_fold = HashMap::new();
        cuenta_lecturas(self.m, tras.body, &mut en_fold);
        let conservador = self.bloques.as_ref().is_some_and(|b| b.barreras.conservador);
        let totales = self.bloques.as_ref().and_then(|b| {
            let root = b.origen.get(&salida.0).map(String::as_str).unwrap_or(&salida.0);
            b.lecturas.get(root).copied()
        }).unwrap_or(0);
        let leido_fuera = conservador || totales > en_fold.get(&tras.out_var).copied().unwrap_or(0);
        if leido_fuera {
            self.espera();
        }
        let antes = std::mem::take(&mut self.lines);
        let locals = self.locals.clone();
        self.spec = Some(Spec::new(self.next));
        self.depth += 1;
        let acc = self.en_carril(|k| k.vueltas_con_fold(&salida, idx_var, body, tras, (&ev, &et, &it), &at));
        let spec = self.spec.take().expect("spec");
        self.locals = locals.clone();
        let acc = acc?;
        self.mariposa(tras.op, &tras.acc_ty, &at, &acc, &iv)?;
        self.depth -= 1;
        let juntos = std::mem::replace(&mut self.lines, antes);
        if spec.accesos == 0 {
            return Ok(None);
        }
        let mut guardas = vec![format!("(ulong)({ev}) == {}_len", salida.0)];
        guardas.extend(spec.guardas);
        guardas.dedup();
        let r = self.fresh();
        self.push(format!("{at} {r};"));
        self.push(format!("if ({}) {{", guardas.join(" && ")));
        self.lines.extend(juntos);
        self.depth += 1;
        self.push(format!("{r} = {acc};"));
        self.depth -= 1;
        self.push("} else {");
        self.depth += 1;
        self.par_for_bloque(out, idx_var, body)?;
        let cero = format!("static_cast<{it}>(0ul)");
        let acc = self.fold_versionado(tras.op, &tras.acc_ty, &cero, &ev, &et, &iv, &tras.idx_var, tras.body)?;
        self.push(format!("{r} = {acc};"));
        self.depth -= 1;
        self.push("}");
        self.locals = locals;
        if leido_fuera {
            self.espera();
        }
        Ok(Some(r))
    }

    /// El bucle de los dos: varias vueltas seguidas de cada hilo y, detrás, las que sobren de una en una. Las lecturas de una tanda van todas
    /// antes que lo que se escribe: cada vuelta solo lee del bloque su elemento, y así ninguna escritura las separa. Da el acumulador.
    fn vueltas_con_fold(
        &mut self,
        salida: &(String, TypeExpr),
        idx_var: &str,
        body: RegionId,
        tras: &Tras,
        (ev, et, it): (&str, &TypeExpr, &str),
        at: &str,
    ) -> MResult<String> {
        let (buf, te) = (&salida.0, self.ty(&salida.1)?);
        let len = format!("{buf}_len");
        let id = reduce_identity(tras.op, &tras.acc_ty, at).map_err(|e| self.err(e))?;
        let (acc, c) = (self.fresh(), self.fresh());
        self.push(format!("{at} {acc} = {id};"));
        let (ct, n) = self.contador(&len);
        if ct == "ulong" {
            self.guarda(format!("((ulong)({len})) <= 0x8000000000000000ul"));
        }
        let mas = 32 * (self.vueltas - 1);
        self.push(format!("{ct} {c} = osir_lane;"));
        for (cabeza, vueltas) in [
            (format!("for (; {c} < ({ct}){len} && ({ct}){len} - {c} > {mas}{n}; {c} += {}{n}) {{", mas + 32), self.vueltas),
            (format!("for (; {c} < ({ct}){len}; {c} += 32{n}) {{"), 1),
        ] {
            self.push(cabeza);
            self.depth += 1;
            let mut escribe = Vec::new();
            for i in 0..vueltas {
                let d = self.tmp("ulong", format!("(ulong)({c} + {}{n})", 32 * i));
                let y = self.vuelta_de_bloque(salida, &d, idx_var, body)?;
                let y = self.tmp(&te, y);
                let e = if it == "ulong" { d.clone() } else { self.tmp(it, format!("static_cast<{it}>({d})")) };
                let recien = Recien { buf: buf.clone(), mismos: tras.mismos.clone(), valor: y.clone() };
                self.bloques.as_mut().expect("par_blocks").recien = Some(recien);
                let cero = format!("static_cast<{it}>(0ul)");
                let r = self.vuelta_de_fold(tras.op, &tras.acc_ty, &acc, (&cero, ev), et, &e, &tras.idx_var, tras.body);
                self.bloques.as_mut().expect("par_blocks").recien = None;
                r?;
                escribe.push(format!("{buf}[{d}] = {y};"));
            }
            escribe.into_iter().for_each(|l| self.push(l));
            self.depth -= 1;
            self.push("}");
        }
        Ok(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(s: &str) -> Expr {
        Expr::Var(s.to_string())
    }

    fn f32_ieee() -> TypeExpr {
        TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 }
    }

    fn f32_re() -> TypeExpr {
        TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } }
    }

    fn u64_t() -> TypeExpr {
        TypeExpr::u64_wrap()
    }

    fn sl(reg: &str, elem: TypeExpr) -> TypeExpr {
        TypeExpr::Slice { region: reg.into(), cap: CapMode::Mut, elem: Box::new(elem) }
    }

    fn mk_func(m: &mut Module, params: Vec<(String, TypeExpr)>, rets: Vec<TypeExpr>, regions: Vec<&str>) -> (FnDecl, HashMap<String, TypeExpr>) {
        let sp = Span::default();
        let ret_exprs = (0..rets.len()).map(|i| var(&format!("r{i}"))).collect();
        let fn_body = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Return(ret_exprs),
            term_at: WrittenAt::default(),
        });
        let types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        let func = FnDecl {
            name: "prueba_bloques".into(),
            region_params: regions.into_iter().map(String::from).collect(),
            params,
            returns: rets.into_iter().map(|t| (None, t)).collect(),
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        };
        (func, types)
    }

    fn mk_par_for_cero(m: &mut Module, reg: &str, slice: &str, state: &str, idx: &str, out_bind: &str) -> (NodeId, RegionId) {
        let sp = Span::default();
        let body = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, Expr::Lit(Literal::Float(0.0), Some(f32_ieee())))]),
            term_at: WrittenAt::default(),
        });
        let nid = m.alloc_node(Node {
            bindings: vec![out_bind.into()],
            kind: NodeKind::ParFor {
                out_region: reg.into(),
                out_slice: var(slice),
                out_state: var(state),
                idx_var: idx.into(),
                body,
            },
            span: sp,
        });
        (nid, body)
    }

    fn mk_fold_lee(m: &mut Module, slice: &str, lend_state: &str, len: Expr, res_bind: &str, st_bind: &str) -> NodeId {
        let sp = Span::default();
        let idx = Expr::Index(Box::new(var(slice)), Box::new(var("j")));
        let cast_n = m.alloc_node(Node {
            bindings: vec!["vr".into()],
            kind: NodeKind::Cast { target_ty: f32_re(), value: idx },
            span: sp,
        });
        let fbody = m.alloc_region(Region {
            nodes: vec![cast_n],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("vr"))]),
            term_at: WrittenAt::default(),
        });
        m.alloc_node(Node {
            bindings: vec![res_bind.into(), st_bind.into()],
            kind: NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: f32_re(),
                start: Expr::Lit(Literal::UInt(0), Some(u64_t())),
                end: len,
                init: Expr::Lit(Literal::Float(0.0), Some(f32_re())),
                idx_var: "j".into(),
                body: fbody,
                lend: vec![var(lend_state)],
            },
            span: sp,
        })
    }

    #[test]
    fn barreras_eliminadas_en_escrituras_disjuntas_y_primera_ultima() {
        let sp = Span::default();
        let mut m = Module::new("b_disj".into(), 1);
        let (pf0, r0) = mk_par_for_cero(&mut m, "B0", "b0", "s0", "i", "s0a");
        let (pf1, r1) = mk_par_for_cero(&mut m, "B1", "b1", "s1", "i", "s1a");
        let st0 = m.alloc_node(Node {
            bindings: vec!["s0b".into()],
            kind: NodeKind::Store {
                region: "B0".into(),
                slice: var("b0"),
                index: Expr::Lit(Literal::UInt(0), Some(u64_t())),
                value: Expr::Lit(Literal::Float(1.0), Some(f32_ieee())),
                state: var("s0a"),
            },
            span: sp,
        });
        let st1 = m.alloc_node(Node {
            bindings: vec!["s1b".into()],
            kind: NodeKind::Store {
                region: "B1".into(),
                slice: var("b1"),
                index: Expr::Lit(Literal::UInt(0), Some(u64_t())),
                value: Expr::Lit(Literal::Float(2.0), Some(f32_ieee())),
                state: var("s1a"),
            },
            span: sp,
        });
        let body = m.alloc_region(Region {
            nodes: vec![pf0, pf1],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s0a")), (None, var("s1a"))]),
            term_at: WrittenAt::default(),
        });
        let outs = vec![
            BlockOut { region: "R0".into(), block: "B0".into(), slice: var("y0"), state: var("t0"), size: var("w"), slice_var: "b0".into(), state_var: "s0".into() },
            BlockOut { region: "R1".into(), block: "B1".into(), slice: var("y1"), state: var("t1"), size: var("w"), slice_var: "b1".into(), state_var: "s1".into() },
        ];
        let mut vars = HashMap::new();
        vars.insert("b0".into(), "blk0".into());
        vars.insert("b1".into(), "blk1".into());
        let plan = planifica_barreras(&m, body, &vars);
        assert!(!plan.conservador);
        assert_eq!(plan.de_par_for(r0), Barreras { antes: false, despues: false });
        assert_eq!(plan.de_par_for(r1), Barreras { antes: false, despues: false });

        let (func, types) = mk_func(
            &mut m,
            vec![
                ("y0".into(), sl("R0", f32_ieee())),
                ("y1".into(), sl("R1", f32_ieee())),
                ("t0".into(), TypeExpr::StateToken("R0".into())),
                ("t1".into(), TypeExpr::StateToken("R1".into())),
                ("w".into(), u64_t()),
            ],
            vec![TypeExpr::StateToken("R0".into()), TypeExpr::StateToken("R1".into())],
            vec!["R0", "R1"],
        );
        let s = block_loop(&m, &func, &Bucle { count: &var("w"), outs: &outs, idx_var: "g", body }, &types).expect("bucle");
        assert_eq!(s.src.matches("mem_device").count(), 0, "no debe haber barreras:\n{}", s.src);

        // `store` tras `par_for` en el mismo bloque exige barrera antes por WAW entre carriles.
        let body_waw = m.alloc_region(Region {
            nodes: vec![pf0, pf1, st0, st1],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s0b")), (None, var("s1b"))]),
            term_at: WrittenAt::default(),
        });
        let plan_waw = planifica_barreras(&m, body_waw, &vars);
        assert_eq!(plan_waw.de_par_for(r0), Barreras { antes: false, despues: false });
        assert_eq!(plan_waw.de_par_for(r1), Barreras { antes: false, despues: false });
        assert_eq!(plan_waw.de_store("blk0"), Barreras { antes: true, despues: false });
        // La barrera `antes` de `st0` ya sincroniza `pf1`, así que `st1` no necesita otra.
        assert_eq!(plan_waw.de_store("blk1"), Barreras { antes: false, despues: false });

        // Con `st0` y `st1` en ramas separadas de un `gamma`, cada bloque requiere su propia `antes`.
        let r_then = m.alloc_region(Region {
            nodes: vec![st0],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s0b")), (None, var("s1a"))]),
            term_at: WrittenAt::default(),
        });
        let r_else = m.alloc_region(Region {
            nodes: vec![st1],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s0a")), (None, var("s1b"))]),
            term_at: WrittenAt::default(),
        });
        let gm = m.alloc_node(Node {
            bindings: vec!["gs0".into(), "gs1".into()],
            kind: NodeKind::Gamma {
                cond: Expr::Lit(Literal::Bool(true), Some(TypeExpr::Bool)),
                then_region: r_then,
                else_region: r_else,
            },
            span: sp,
        });
        let body_gamma = m.alloc_region(Region {
            nodes: vec![pf0, pf1, gm],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("gs0")), (None, var("gs1"))]),
            term_at: WrittenAt::default(),
        });
        let plan_gamma = planifica_barreras(&m, body_gamma, &vars);
        assert_eq!(plan_gamma.de_store("blk0"), Barreras { antes: true, despues: false });
        assert_eq!(plan_gamma.de_store("blk1"), Barreras { antes: true, despues: false });
    }

    #[test]
    fn barreras_conservadas_en_bucle_con_fold_y_store_disjunto() {
        let sp = Span::default();
        let mut m = Module::new("b_delta".into(), 1);
        let f1 = mk_fold_lee(&mut m, "sb", "sa", var("dk"), "ks", "sa1");
        let pf_body = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, Expr::Index(Box::new(var("sb")), Box::new(var("i"))))]),
            term_at: WrittenAt::default(),
        });
        let pf = m.alloc_node(Node {
            bindings: vec!["sa2".into()],
            kind: NodeKind::ParFor {
                out_region: "BS".into(),
                out_slice: var("sb"),
                out_state: var("sa1"),
                idx_var: "i".into(),
                body: pf_body,
            },
            span: sp,
        });
        let f2 = mk_fold_lee(&mut m, "sb", "sa2", var("dk"), "qs", "sa3");
        let qsi = m.alloc_node(Node {
            bindings: vec!["qsi".into()],
            kind: NodeKind::Cast { target_ty: f32_ieee(), value: var("qs") },
            span: sp,
        });
        let st_ob = m.alloc_node(Node {
            bindings: vec!["so1".into()],
            kind: NodeKind::Store {
                region: "BO".into(),
                slice: var("ob"),
                index: var("t"),
                value: var("qsi"),
                state: var("so"),
            },
            span: sp,
        });
        let wb = m.alloc_region(Region {
            nodes: vec![f1, pf, f2, qsi, st_ob],
            hints: Vec::new(),
            term: Terminator::Yield(vec![
                (None, Expr::Lit(Literal::Bool(true), Some(TypeExpr::Bool))),
                (None, var("sa3")),
                (None, var("so1")),
            ]),
            term_at: WrittenAt::default(),
        });
        let wh = m.alloc_node(Node {
            bindings: vec!["sa9".into(), "so9".into()],
            kind: NodeKind::ThetaWhile {
                max: var("n"),
                inits: vec![var("s0"), var("o0")],
                idx_var: "t".into(),
                acc_vars: vec!["sa".into(), "so".into()],
                body: wb,
            },
            span: sp,
        });
        let body = m.alloc_region(Region {
            nodes: vec![wh],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("sa9")), (None, var("so9"))]),
            term_at: WrittenAt::default(),
        });
        let mut vars = HashMap::new();
        vars.insert("sb".into(), "blk0".into());
        vars.insert("ob".into(), "blk1".into());
        let plan = planifica_barreras(&m, body, &vars);
        assert!(!plan.conservador);
        // `sb` se lee en ambos `fold` (WAR antes y RAW después): ambas barreras obligatorias.
        assert_eq!(plan.de_par_for(pf_body), Barreras { antes: true, despues: true });
        // `ob` solo lo escribe el carril 0 y nadie lo lee: cero barreras.
        assert_eq!(plan.de_store("blk1"), Barreras { antes: false, despues: false });
    }

    #[test]
    fn barreras_en_par_for_con_lectura_cruzada_y_stores_seguidos() {
        let sp = Span::default();
        let mut m = Module::new("b_raw".into(), 1);
        let (pf0, r0) = mk_par_for_cero(&mut m, "B0", "b0", "s0", "i", "s0a");
        let rb1 = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, Expr::Index(Box::new(var("b0")), Box::new(Expr::Lit(Literal::UInt(0), Some(u64_t())))))]),
            term_at: WrittenAt::default(),
        });
        let pf1 = m.alloc_node(Node {
            bindings: vec!["s1a".into()],
            kind: NodeKind::ParFor {
                out_region: "B1".into(),
                out_slice: var("b1"),
                out_state: var("s1"),
                idx_var: "i".into(),
                body: rb1,
            },
            span: sp,
        });
        let st_a = m.alloc_node(Node {
            bindings: vec!["s2a".into()],
            kind: NodeKind::Store {
                region: "B2".into(),
                slice: var("b2"),
                index: Expr::Lit(Literal::UInt(0), Some(u64_t())),
                value: Expr::Lit(Literal::Float(1.0), Some(f32_ieee())),
                state: var("s2"),
            },
            span: sp,
        });
        let st_b = m.alloc_node(Node {
            bindings: vec!["s2b".into()],
            kind: NodeKind::Store {
                region: "B2".into(),
                slice: var("b2"),
                index: Expr::Lit(Literal::UInt(1), Some(u64_t())),
                value: Expr::Lit(Literal::Float(2.0), Some(f32_ieee())),
                state: var("s2a"),
            },
            span: sp,
        });
        let body = m.alloc_region(Region {
            nodes: vec![pf0, pf1, st_a, st_b],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s0a")), (None, var("s1a")), (None, var("s2b"))]),
            term_at: WrittenAt::default(),
        });
        let mut vars = HashMap::new();
        vars.insert("b0".into(), "blk0".into());
        vars.insert("b1".into(), "blk1".into());
        vars.insert("b2".into(), "blk2".into());
        let plan = planifica_barreras(&m, body, &vars);
        assert!(!plan.conservador);
        // `pf1` lee `b0[0]` (cruzada) tras escribir `b0` en `pf0`: una sola barrera antes de `pf1`.
        assert_eq!(plan.de_par_for(r0), Barreras { antes: false, despues: false });
        assert_eq!(plan.de_par_for(rb1), Barreras { antes: true, despues: false });
        // Dos `store` seguidos en el mismo bloque (carril 0) sin lecturas: cero barreras.
        assert_eq!(plan.de_store("blk2"), Barreras { antes: false, despues: false });
    }

    #[test]
    fn sombreado_acc_vars_en_theta_while_exige_barrera() {
        let sp = Span::default();
        let mut m = Module::new("b_shadow".into(), 1);
        let (pf0, r0) = mk_par_for_cero(&mut m, "B0", "b0", "s0", "i", "s0a");
        // Dentro de `pf1`, `theta_while` sombrea `i` mediante `acc_vars`, así que `b0[i]` es lectura cruzada.
        let wb = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Yield(vec![
                (None, Expr::Lit(Literal::Bool(false), Some(TypeExpr::Bool))),
                (None, Expr::Index(Box::new(var("b0")), Box::new(var("i")))),
            ]),
            term_at: WrittenAt::default(),
        });
        let wh = m.alloc_node(Node {
            bindings: vec!["acc_fin".into()],
            kind: NodeKind::ThetaWhile {
                max: Expr::Lit(Literal::UInt(1), Some(u64_t())),
                inits: vec![Expr::Lit(Literal::Float(0.0), Some(f32_ieee()))],
                idx_var: "k".into(),
                acc_vars: vec!["i".into()],
                body: wb,
            },
            span: sp,
        });
        let rb1 = m.alloc_region(Region {
            nodes: vec![wh],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("acc_fin"))]),
            term_at: WrittenAt::default(),
        });
        let pf1 = m.alloc_node(Node {
            bindings: vec!["s1a".into()],
            kind: NodeKind::ParFor {
                out_region: "B1".into(),
                out_slice: var("b1"),
                out_state: var("s1"),
                idx_var: "i".into(),
                body: rb1,
            },
            span: sp,
        });
        let body = m.alloc_region(Region {
            nodes: vec![pf0, pf1],
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("s0a")), (None, var("s1a"))]),
            term_at: WrittenAt::default(),
        });
        let mut vars = HashMap::new();
        vars.insert("b0".into(), "blk0".into());
        vars.insert("b1".into(), "blk1".into());
        let plan = planifica_barreras(&m, body, &vars);
        assert!(!plan.conservador);
        assert_eq!(plan.de_par_for(r0), Barreras { antes: false, despues: false });
        assert_eq!(plan.de_par_for(rb1), Barreras { antes: true, despues: false });
    }
}
