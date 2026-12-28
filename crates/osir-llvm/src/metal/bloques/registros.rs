//! Un `par_blocks` en Metal con el bloque en registros mientras dura.
//!
//! Si cada hilo del grupo SIMD solo toca del bloque los elementos que le tocan a él (el `l`, el `l + 32`…) y son pocos,
//! no hace falta que pasen por la memoria: los lee al empezar, los lleva en registros de una vuelta a la siguiente y los
//! escribe al acabar. Sobran además las esperas entre tandas. Las cuentas van en el mismo orden, así que dan los mismos
//! bits que sin registros. En la DeltaNet de Qwen3.5, cuatro veces y media más rápido en un M4 (docs/07).
//!
//! Como lo leído sigue en memoria hasta el final, aquí sí se puede repetir. Las comprobaciones de subnormales son
//! entonces las mínimas para saber si hay **duda**, y si la hay el bloque se hace otra vez con el código de siempre. De
//! cada `f32` se sabe un mínimo y su grano (como en [`super::granos`]):
//!
//! - Lo que se lee tiene que ser 0 o al menos 2^-51 ([`LEIDO`]). Un producto de dos de esos es 0 de verdad o al menos
//!   2^-102, múltiplo de 2^-125, y las sumas de productos también lo son: ninguna puede ser subnormal.
//! - De una `fma` que no se sepa, basta con que el resultado llegue a 2^-51. Aquí un 0 también es duda.
//! - En las demás se mira igual lo que entra, y si ni así se sabe llevan la comprobación exacta.
//!
//! También los límites de las lecturas se comprueban una sola vez, antes del bucle de fuera ([`Spec`]).
//!
//! Lo que se escribe en los otros bloques se vuelve a escribir igual al repetir: ningún índice ni ninguna condición
//! puede salir de un flotante, y si el cuerpo lee uno de esos bloques no hay versión en registros.
use super::*;

/// Cuántos elementos lleva cada hilo, una versión por cada uno: bloques de 32, 64, 128 y 256.
const POR_HILO: [u32; 4] = [1, 2, 4, 8];
/// Lo que tiene que valer como poco un `f32` leído que no sea 0, en potencias de 2.
const LEIDO: i32 = -51;
/// Lo que se sabe de un `f32` correcto cualquiera: que es 0 o normal.
const NORMAL: Hecho = Hecho { minimo: -126, grano: -149 };

const DESENROLLA: &str = "#pragma clang loop unroll(full)";

/// De un `f32`: si no es 0 vale al menos 2^`minimo`, y es múltiplo de 2^`grano`.
#[derive(Clone, Copy, PartialEq)]
struct Hecho {
    minimo: i32,
    grano: i32,
}

impl Hecho {
    const LEIDO: Hecho = Hecho { minimo: LEIDO, grano: LEIDO - 23 };

    /// Un resultado que, sin redondear, es múltiplo de 2^`grano` y 0 o al menos 2^`minimo`. `None` si puede ser subnormal.
    fn exacto(minimo: i32, grano: i32) -> Option<Hecho> {
        let minimo = minimo.max(grano);
        (minimo >= -126).then_some(Hecho { minimo, grano: grano.max(minimo - 23) })
    }
}

/// La vuelta de un bucle repartido.
struct Vuelta {
    /// El contador de los elementos del hilo.
    u: String,
    /// Los temporales de dentro son los de detrás de este.
    desde: u32,
    cuerpo: RegionId,
    idx: String,
}

/// Un subbloque creado con `slice.sub` antes del corte de registros: su nombre MSL, bloque raíz y tramo en el raíz.
struct SubReg {
    msl: String,
    root: String,
    at_root: String,
    len: String,
}

pub(in crate::metal) struct Registros {
    por_hilo: u32,
    /// Los bloques que van en registros, y si ya tienen dentro algo que valga.
    llenos: BTreeMap<String, bool>,
    escritos: HashSet<String>,
    sabido: Sabido,
    /// Con qué se calcula cada temporal.
    valores: HashMap<String, String>,
    vuelta: Option<Vuelta>,
    /// Subbloques `slice.sub` creados antes del corte, para comprobar longitudes y disjunción.
    subs: Vec<SubReg>,
}

/// Lo que se sabe en este punto. Lo aprendido dentro de una rama o de un bucle no vale fuera.
#[derive(Clone, Default)]
pub(in crate::metal) struct Sabido {
    hechos: HashMap<String, Hecho>,
    /// Lecturas repartidas que ya se han mirado, con el índice escrito sin temporales del bucle.
    miradas: HashSet<String>,
}

impl Registros {
    fn hecho(&self, v: &str) -> Hecho {
        if let Some(h) = self.sabido.hechos.get(v) {
            return *h;
        }
        let constante = v.strip_suffix('f').and_then(|v| v.parse::<f32>().ok());
        match constante {
            Some(0.0) => Hecho { minimo: 1 << 20, grano: 1 << 20 },
            Some(c) if c.is_normal() => {
                let exp = ((c.to_bits() >> 23) & 0xff) as i32 - 127;
                let mantisa = (c.to_bits() & 0x7f_ffff) | 0x80_0000;
                Hecho { minimo: exp, grano: exp - 23 + mantisa.trailing_zeros() as i32 }
            }
            _ => NORMAL,
        }
    }

    /// El temporal `n` vale lo que `e`.
    pub(in crate::metal) fn hereda(&mut self, e: &str, n: &str) {
        if let Some(h) = self.sabido.hechos.get(e) {
            self.sabido.hechos.insert(n.to_string(), *h);
        }
        self.valores.insert(n.to_string(), e.to_string());
    }

    /// `e` con los temporales de detrás de `desde` escritos por lo que valen. `None` si alguno no se sabe o sale muy largo.
    fn sin_temporales(&self, e: &str, desde: u32) -> Option<String> {
        let mut r = String::new();
        let mut resto = e;
        while !resto.is_empty() {
            let fin = resto.find(|c: char| !is_ident(c)).unwrap_or(resto.len());
            let (w, mas) = resto.split_at(fin.max(1));
            match w.strip_prefix('t').and_then(|k| k.parse::<u32>().ok()) {
                Some(k) if k > desde => r += &self.sin_temporales(self.valores.get(w)?, desde)?,
                _ => r += w,
            }
            if r.len() > COTA_MAX {
                return None;
            }
            resto = mas;
        }
        // El índice del bucle no llega a 256: cambiar de ancho no lo cambia.
        for t in ["uint", "ulong"] {
            let cambio = format!("static_cast<{t}>(@)");
            while r.contains(&cambio) {
                r = r.replace(&cambio, "@");
            }
        }
        Some(r)
    }
}

/// Qué tamaños de `POR_HILO` pueden coincidir con los bloques leídos del `par_blocks`.
/// Si algún bloque leído tiene tamaño constante, solo ese `POR_HILO` puede encajar (o ninguno
/// si difieren o quedan fuera de `{32, 64, 128, 256}`, evitando ramas muertas y presión extra
/// de registros). Si todos son dinámicos, se emiten los cuatro.
fn por_hilo_para(b: &Bucle, leidos: &HashSet<String>) -> &'static [u32] {
    let mut constante: Option<u64> = None;
    let mut hay = false;
    for o in b.outs.iter().filter(|o| leidos.contains(&o.slice_var)) {
        hay = true;
        if let Expr::Lit(Literal::UInt(w), _) = o.size {
            match constante {
                None => constante = Some(w),
                Some(prev) if prev == w => {}
                Some(_) => return &[],
            }
        }
    }
    if !hay {
        return &[];
    }
    match constante {
        None => &POR_HILO,
        Some(32) => &POR_HILO[0..1],
        Some(64) => &POR_HILO[1..2],
        Some(128) => &POR_HILO[2..3],
        Some(256) => &POR_HILO[3..4],
        Some(_) => &[],
    }
}

impl FnLowerer<'_> {
    /// Las versiones en registros del cuerpo que `k` acaba de traducir, o vacío si no se puede.
    pub(super) fn en_registros(&self, k: &mut KernelBuilder, b: &Bucle) -> String {
        let mut leidos = HashSet::new();
        bloques_leidos(self.m, b.body, &mut leidos);
        if cuda() || k.limites.is_some() {
            return String::new();
        }
        let mut escritos_vars = HashSet::new();
        bloques_escritos(self.m, b.body, &mut escritos_vars);
        let raiz_vars: HashSet<&str> = b.outs.iter().map(|o| o.slice_var.as_str()).collect();
        let mut sub_raiz: HashMap<String, String> = b.outs.iter().map(|o| (o.slice_var.clone(), o.slice_var.clone())).collect();
        let mut top_subs: HashMap<String, Vec<(usize, String)>> = HashMap::new();
        let mut anidados: HashSet<String> = HashSet::new();
        let reg = self.m.region(b.body);
        for (idx, &nid) in reg.nodes.iter().enumerate() {
            let node = self.m.node(nid);
            if let NodeKind::SliceSub { slice: Expr::Var(src), .. } = &node.kind
                && let Some(root) = sub_raiz.get(src).cloned()
                && let Some(dst) = node.bindings.first()
            {
                sub_raiz.insert(dst.clone(), root.clone());
                top_subs.entry(root).or_default().push((idx, dst.clone()));
            }
            for child in child_regions(&node.kind) {
                subs_anidados(self.m, child, &sub_raiz, &mut anidados);
            }
        }
        let mut suyos_vars: Vec<String> = Vec::new();
        let mut cut = 0usize;
        for o in b.outs {
            let v = &o.slice_var;
            if let Some(subs) = top_subs.get(v) {
                let alguno_leido = subs.iter().any(|(_, s)| leidos.contains(s));
                if !alguno_leido {
                    continue;
                }
                if anidados.contains(v) || leidos.contains(v) || escritos_vars.contains(v) {
                    return String::new();
                }
                for (idx, s) in subs {
                    cut = cut.max(*idx + 1);
                    if leidos.contains(s) {
                        suyos_vars.push(s.clone());
                    }
                }
            } else if leidos.contains(v) {
                if anidados.contains(v) {
                    return String::new();
                }
                suyos_vars.push(v.clone());
            }
        }
        if suyos_vars.is_empty() {
            return String::new();
        }
        if cut > 0 && !corte_puro(self.m, &reg.nodes[..cut]) {
            return String::new();
        }
        let solo_raices = suyos_vars.iter().all(|v| raiz_vars.contains(v.as_str()));
        let candidatos = if solo_raices { por_hilo_para(b, &leidos) } else { &POR_HILO };
        let por_hilo_lista: Vec<u32> = candidatos
            .iter()
            .copied()
            .filter(|&j| suyos_vars.len() == 1 || suyos_vars.len() * (j as usize) <= 16)
            .collect();
        if por_hilo_lista.is_empty() {
            return String::new();
        }
        let hechas = por_hilo_lista
            .into_iter()
            .map(|j| k.version_en_registros(j, &suyos_vars, if solo_raices { 0 } else { cut }, b))
            .collect::<MResult<Vec<_>>>();
        match hechas {
            Ok(v) if !v.is_empty() && solo_raices => {
                format!("\t{}\n", v.iter().map(|s| s.trim()).collect::<Vec<_>>().join(" else "))
            }
            Ok(v) => v.concat(),
            Err(_) => String::new(),
        }
    }
}

/// Los slices escritos por `store` o `par_for` en la región `r`.
fn bloques_escritos(m: &Module, r: RegionId, escritos: &mut HashSet<String>) {
    for nid in &m.region(r).nodes {
        let kind = &m.node(*nid).kind;
        match kind {
            NodeKind::Store { slice: Expr::Var(v), .. } | NodeKind::ParFor { out_slice: Expr::Var(v), .. } => {
                escritos.insert(v.clone());
            }
            _ => {}
        }
        child_regions(kind).into_iter().for_each(|c| bloques_escritos(m, c, escritos));
    }
}

/// Raíces que tienen algún `slice.sub` dentro de una región anidada (`gamma`, `theta_while`, `fold`…).
fn subs_anidados(m: &Module, r: RegionId, sub_raiz: &HashMap<String, String>, out: &mut HashSet<String>) {
    let mut local = sub_raiz.clone();
    for nid in &m.region(r).nodes {
        let node = m.node(*nid);
        if let NodeKind::SliceSub { slice: Expr::Var(src), .. } = &node.kind
            && let Some(root) = local.get(src).cloned()
        {
            out.insert(root.clone());
            if let Some(dst) = node.bindings.first() {
                local.insert(dst.clone(), root);
            }
        }
        child_regions(&node.kind).into_iter().for_each(|c| subs_anidados(m, c, &local, out));
    }
}

/// Comprueba que los nodos previos al corte de `slice.sub` son cálculo escalar puro sin lecturas de memoria ni control.
fn corte_puro(m: &Module, nodos: &[NodeId]) -> bool {
    fn expr_sin_indice(e: &Expr) -> bool {
        match e {
            Expr::Index(..) => false,
            Expr::Field(b, _) => expr_sin_indice(b),
            Expr::Var(_) | Expr::Lit(..) => true,
        }
    }
    nodos.iter().all(|nid| {
        let k = &m.node(*nid).kind;
        let ok = matches!(
            k,
            NodeKind::Const { .. }
                | NodeKind::PrimOp { .. }
                | NodeKind::Cast { .. }
                | NodeKind::FieldGet { .. }
                | NodeKind::SliceLen { .. }
                | NodeKind::SliceSub { .. }
        );
        let mut sin_idx = ok;
        for_each_expr_in_kind(k, &mut |e| sin_idx &= expr_sin_indice(e));
        sin_idx
    })
}

/// Los slices que se leen en la región `r`.
fn bloques_leidos(m: &Module, r: RegionId, leidos: &mut HashSet<String>) {
    fn mira(e: &Expr, leidos: &mut HashSet<String>) {
        if let Expr::Index(b, _) = e
            && let Expr::Var(v) = b.as_ref()
        {
            leidos.insert(v.clone());
        }
    }
    for nid in &m.region(r).nodes {
        let kind = &m.node(*nid).kind;
        if let NodeKind::Load { slice: Expr::Var(v), .. } = kind {
            leidos.insert(v.clone());
        }
        for_each_expr_in_kind(kind, &mut |e| mira(e, leidos));
        child_regions(kind).into_iter().for_each(|c| bloques_leidos(m, c, leidos));
    }
    terminator_exprs(&m.region(r).term).into_iter().for_each(|e| mira(e, leidos));
}

impl KernelBuilder<'_> {
    fn regs(&mut self) -> Option<&mut Registros> {
        self.bloques.as_mut()?.registros.as_mut()
    }

    /// ¿Se está traduciendo la versión en registros?
    pub(in crate::metal) fn va_en_registros(&self) -> bool {
        self.bloques.as_ref().is_some_and(|b| b.registros.is_some())
    }

    /// Registra un subbloque creado con `slice.sub` en la versión en registros para comprobar disjunción y tamaño.
    pub(super) fn anota_sub_registro(&mut self, msl: &str, root: &str, parent: &str, at: &str, len: &str) {
        let base_off = self.regs().and_then(|r| r.subs.iter().find(|s| s.msl == parent).map(|s| s.at_root.clone()));
        let at_root = match base_off {
            Some(off) => self.tmp("ulong", format!("({off} + {at})")),
            None => at.to_string(),
        };
        if let Some(r) = self.regs() {
            r.subs.push(SubReg { msl: msl.to_string(), root: root.to_string(), at_root, len: len.to_string() });
        }
    }

    fn version_en_registros(&mut self, por_hilo: u32, suyos_vars: &[String], cut: usize, b: &Bucle) -> MResult<String> {
        let (lineas, locals) = (std::mem::take(&mut self.lines), self.locals.clone());
        let saved_de = self.bloques.as_ref().expect("bloques").de.clone();
        let saved_origen = self.bloques.as_ref().expect("bloques").origen.clone();
        let saved_sub_idx = self.bloques.as_ref().expect("bloques").sub_idx;
        let regs = Registros {
            por_hilo,
            llenos: BTreeMap::new(),
            escritos: HashSet::new(),
            sabido: Sabido::default(),
            valores: HashMap::new(),
            vuelta: None,
            subs: Vec::new(),
        };
        self.bloques.as_mut().expect("bloques").registros = Some(regs);
        let restaura = |k: &mut Self, lineas: Vec<String>, locals: HashMap<String, (String, TypeExpr)>| {
            let blq = k.bloques.as_mut().expect("bloques");
            blq.registros = None;
            blq.de = saved_de;
            blq.origen = saved_origen;
            blq.sub_idx = saved_sub_idx;
            k.locals = locals;
            std::mem::replace(&mut k.lines, lineas)
        };
        if cut == 0 {
            let suyos: Vec<String> = suyos_vars.iter().filter_map(|v| Some(self.bloque(v)?.0)).collect();
            {
                let r = self.regs().expect("registros");
                for s in &suyos {
                    r.llenos.insert(s.clone(), false);
                }
            }
            for c in self.capturas_f32() {
                self.regs().expect("registros").sabido.hechos.insert(c, Hecho::LEIDO);
            }
            self.depth += 1;
            let hecho = self.body(b.body, &vec![None; b.outs.len()]).and_then(|_| self.guarda_registros(&suyos));
            self.depth -= 1;
            self.finish();
            let mut antes = String::new();
            for buf in &suyos {
                let (_, elem) = self.bloques.as_ref().and_then(|b| b.de.values().find(|(n, _)| n == buf)).cloned().expect("bloque");
                let _ = writeln!(antes, "\t\t{} {buf}_r[{por_hilo}];", self.ty(&elem)?);
            }
            let cuerpo = restaura(self, lineas, locals).join("\n");
            hecho?;
            let mut caps: Vec<String> = self.capturas_f32().into_iter().collect();
            caps.sort();
            for c in caps {
                let _ = writeln!(antes, "\t\tosir_leido = min(osir_leido, osir_mag({c}) - 1u);");
            }
            let mide: Vec<String> = suyos.iter().map(|s| format!("{s}_len == {}ul", 32 * por_hilo)).collect();
            return Ok(format!("\tif ({}) {{ // el bloque, en registros\n\t\tuint sub = 0u, osir_leido = 0xffffffffu;\n{antes}{cuerpo}\n\t}}\n", mide.join(" && ")));
        }

        // Con subbloques `slice.sub`: calcula primero los tramos escalares `0..cut`, verifica límites,
        // longitud `32 * por_hilo` y no solapamiento, y solo entonces promueve cada subbloque a registros.
        let reg_nodes = self.m.region(b.body).nodes.clone();
        self.depth += 1;
        let pre_res = self.nodos(b.body, &reg_nodes[..cut]);
        if let Err(e) = pre_res {
            self.depth -= 1;
            restaura(self, lineas, locals);
            return Err(e);
        }
        let suyos: Vec<String> = suyos_vars.iter().filter_map(|v| Some(self.bloque(v)?.0)).collect();
        if suyos.len() != suyos_vars.len() {
            self.depth -= 1;
            restaura(self, lineas, locals);
            return Err(self.err("sub-block not resolved before cut"));
        }
        let suyos_set: HashSet<&str> = suyos.iter().map(String::as_str).collect();
        let mut conds = vec!["sub == 0u".to_string()];
        for s in &suyos {
            conds.push(format!("{s}_len == {}ul", 32 * por_hilo));
        }
        {
            let r = self.regs().expect("registros");
            for i in 0..r.subs.len() {
                for j in (i + 1)..r.subs.len() {
                    let (a, c) = (&r.subs[i], &r.subs[j]);
                    if a.root == c.root && (suyos_set.contains(a.msl.as_str()) || suyos_set.contains(c.msl.as_str())) {
                        conds.push(format!("({} + {} <= {} || {} + {} <= {})", a.at_root, a.len, c.at_root, c.at_root, c.len, a.at_root));
                    }
                }
            }
            for s in &suyos {
                r.llenos.insert(s.clone(), false);
            }
        }
        for c in self.capturas_f32() {
            self.regs().expect("registros").sabido.hechos.insert(c, Hecho::LEIDO);
        }
        self.push(format!("if ({}) {{", conds.join(" && ")));
        self.depth += 1;
        for buf in &suyos {
            let (_, elem) = self.bloques.as_ref().and_then(|b| b.de.values().find(|(n, _)| n == buf)).cloned().expect("bloque");
            let ty = self.ty(&elem)?;
            self.push(format!("{ty} {buf}_r[{por_hilo}];"));
        }
        let caps_at = self.lines.len();
        let hecho = self
            .nodos(b.body, &reg_nodes[cut..])
            .and_then(|_| self.salida(b.body, &vec![None; b.outs.len()]))
            .and_then(|_| self.guarda_registros(&suyos));
        let mut caps: Vec<String> = self.capturas_f32().into_iter().collect();
        caps.sort();
        let caps_lines: Vec<String> = caps.into_iter().map(|c| format!("\t\t\tosir_leido = min(osir_leido, osir_mag({c}) - 1u);")).collect();
        self.lines.splice(caps_at..caps_at, caps_lines);
        self.depth -= 1;
        self.push("}");
        self.depth -= 1;
        self.finish();
        let cuerpo = restaura(self, lineas, locals).join("\n");
        hecho?;
        Ok(format!(
            "\tif (!osir_hecho) {{ // subbloques en registros ({} x {})\n\t\tuint sub = 0u, osir_leido = 0xffffffffu;\n{cuerpo}\n\t}}\n",
            suyos.len(),
            32 * por_hilo,
        ))
    }

    /// Al acabar: si no hay duda, los registros a su bloque.
    fn guarda_registros(&mut self, suyos: &[String]) -> MResult<()> {
        let regs = self.regs().expect("registros");
        let (j, escritos) = (regs.por_hilo, regs.escritos.clone());
        self.push(format!("if (!simd_any(sub != 0u || osir_leido < {}u)) {{", (((127 + LEIDO) as u32) << 23) - 1));
        self.depth += 1;
        for buf in suyos.iter().filter(|s| escritos.contains(*s)) {
            if j == 1 {
                self.push(format!("{buf}[osir_lane] = {buf}_r[0];"));
            } else {
                self.push(DESENROLLA);
                self.push(format!("for (uint osir_u = 0u; osir_u < {j}u; ++osir_u) {{ {buf}[osir_u * 32u + osir_lane] = {buf}_r[osir_u]; }}"));
            }
        }
        self.push("osir_hecho = true;");
        self.depth -= 1;
        self.push("}");
        Ok(())
    }

    /// `v` se ha leído: 0 o al menos 2^[`LEIDO`], o hay duda.
    pub(super) fn mira_leido(&mut self, v: &str) {
        let regs = self.regs().expect("registros");
        if let Some(Vuelta { desde, .. }) = &regs.vuelta
            && let Some(donde) = regs.sin_temporales(v, *desde)
            && donde.contains('[')
            && !regs.sabido.miradas.insert(donde)
        {
            regs.sabido.hechos.insert(v.to_string(), Hecho::LEIDO);
            return;
        }
        self.push(format!("osir_leido = min(osir_leido, osir_mag({v}) - 1u);"));
        self.regs().expect("registros").sabido.hechos.insert(v.to_string(), Hecho::LEIDO);
    }

    /// Lee los bloques que aún no están en registros. Va antes de lo primero que los use, y fuera de todo bucle.
    pub(in crate::metal) fn llena_registros(&mut self) {
        let Some(regs) = self.regs() else { return };
        let j = regs.por_hilo;
        let faltan: Vec<String> = regs.llenos.iter_mut().filter(|(_, l)| !**l).map(|(b, l)| (*l = true, b.clone()).1).collect();
        for buf in faltan {
            let f32_ = self.bloques.as_ref().is_some_and(|b| b.de.values().any(|(n, t)| *n == buf && is_f32(t)));
            if j == 1 {
                let mira = if f32_ { format!(" osir_leido = min(osir_leido, osir_mag({buf}_r[0]) - 1u);") } else { String::new() };
                self.push(format!("{buf}_r[0] = {buf}[osir_lane];{mira}"));
            } else {
                let mira = if f32_ { format!(" osir_leido = min(osir_leido, osir_mag({buf}_r[osir_u]) - 1u);") } else { String::new() };
                self.push(DESENROLLA);
                self.push(format!("for (uint osir_u = 0u; osir_u < {j}u; ++osir_u) {{ {buf}_r[osir_u] = {buf}[osir_u * 32u + osir_lane];{mira} }}"));
            }
        }
    }

    /// Lo que se sabe aquí, para volver a ello al salir de una rama o de un bucle.
    pub(in crate::metal) fn sabido(&self) -> Option<Sabido> {
        Some(self.bloques.as_ref()?.registros.as_ref()?.sabido.clone())
    }

    pub(in crate::metal) fn pon_sabido(&mut self, sabido: Option<Sabido>) {
        if let (Some(r), Some(s)) = (self.regs(), sabido) {
            r.sabido = s;
        }
    }

    /// Qué bloques están ya en registros, para las dos ramas de un `gamma`.
    pub(in crate::metal) fn llenos(&self) -> BTreeMap<String, bool> {
        self.bloques.as_ref().and_then(|b| b.registros.as_ref()).map(|r| r.llenos.clone()).unwrap_or_default()
    }

    pub(in crate::metal) fn pon_llenos(&mut self, llenos: BTreeMap<String, bool>) {
        if let Some(r) = self.regs() {
            r.llenos = llenos;
        }
    }

    /// `buf[i]` de un bloque: solo el elemento de esta vuelta.
    pub(in crate::metal) fn lee_registro(&mut self, buf: &str, elem: &TypeExpr, idx: &Expr) -> MResult<(String, TypeExpr)> {
        let m = self.m;
        let regs = self.regs().expect("registros");
        let Some(Vuelta { u, cuerpo, idx: mio, .. }) = regs.vuelta.as_ref().filter(|_| regs.llenos.contains_key(buf)) else {
            return Err(self.err("the block does not fit in registers"));
        };
        let lee = format!("{buf}_r[{u}]");
        if !es_la_vuelta(m, *cuerpo, mio, idx) {
            return Err(self.err("the block does not fit in registers"));
        }
        let v = self.tmp(&self.ty(elem)?, lee);
        if is_f32(elem) {
            self.regs().expect("registros").sabido.hechos.insert(v.clone(), Hecho::LEIDO);
        }
        Ok((v, elem.clone()))
    }

    /// Una operación `f32`, sin comprobar si no hace falta.
    pub(in crate::metal) fn f32_en_registros(&mut self, f: &str, args: &[&str]) -> String {
        let e = match (f, args) {
            ("add" | "sub" | "mul", [a, b]) => format!("({a} {} {b})", arith_sym(f)),
            ("fma", [a, b, c]) => format!("fma({a}, {b}, {c})"),
            ("eq" | "ne" | "lt" | "le" | "gt" | "ge", [a, b]) => return format!("({a} {} {b})", cmp_sym(f)),
            ("min", [a, b]) => return fmin_expr(a, b, false),
            ("max", [a, b]) => return fmin_expr(a, b, true),
            ("sqrt", [a]) => return format!("precise::sqrt({a})"),
            ("floor" | "ceil", [a]) => return format!("{f}({a})"),
            ("div", _) => return format!("osir_ndiv({}, sub)", args.join(", ")),
            _ => return format!("osir_{f}({}, sub)", args.join(", ")),
        };
        let regs = self.regs().expect("registros");
        let de = |h: &[Hecho]| match (f, h) {
            ("mul", [x, y]) => Hecho::exacto(x.minimo + y.minimo, x.grano + y.grano),
            (_, [x, y]) => Hecho::exacto(-1000, x.grano.min(y.grano)),
            (_, [x, y, z]) => Hecho::exacto(-1000, (x.grano + y.grano).min(z.grano)),
            _ => None,
        };
        let hechos: Vec<Hecho> = args.iter().map(|a| regs.hecho(a)).collect();
        let mejor: Vec<Hecho> = hechos.iter().map(|h| if h.minimo < LEIDO { Hecho::LEIDO } else { *h }).collect();
        let hecho = match (de(&hechos), de(&mejor)) {
            (Some(h), _) => h,
            (None, Some(h)) if f != "fma" => {
                for (a, _) in args.iter().zip(&hechos).filter(|(_, h)| h.minimo < LEIDO) {
                    self.mira_leido(a);
                }
                h
            }
            _ if f != "fma" => return format!("osir_n{f}({}, sub)", args.join(", ")),
            _ => {
                let r = self.tmp("float", e);
                self.push(format!("osir_leido = min(osir_leido, osir_mag({r}));"));
                self.regs().expect("registros").sabido.hechos.insert(r.clone(), Hecho::LEIDO);
                return r;
            }
        };
        self.regs().expect("registros").sabido.hechos.insert(e.clone(), hecho);
        e
    }

    /// Un `theta_while` en registros: los límites de lo que lee se comprueban una vez, con el índice en su intervalo.
    /// `f` recibe el contador, de 32 bits, y traduce el cuerpo.
    pub(in crate::metal) fn while_en_registros(&mut self, max: &str, f: impl FnOnce(&mut Self, &str) -> MResult<()>) -> MResult<()> {
        self.llena_registros();
        let sabido = self.sabido();
        let suya = self.spec.is_none();
        if suya {
            self.spec = Some(Spec::new(self.next));
        }
        let (c, d) = (self.fresh(), self.fresh());
        if let Some((_, fin)) = self.cota(max, &TypeExpr::u64_wrap()) {
            self.guarda(format!("{fin} >= 1ul && {fin} <= 0x7ffffffful"));
            self.pon_cota(&d, "0ul".into(), format!("({fin} - 1ul)"));
        } else {
            return Err(self.err("this `theta_while` does not fit in registers"));
        }
        let antes = std::mem::take(&mut self.lines);
        self.push(format!("for (uint {c} = 0u; {c} < (uint)({max}); ++{c}) {{"));
        self.depth += 1;
        self.push(format!("const ulong {d} = {c};"));
        let r = f(self, &d);
        self.depth -= 1;
        self.push("}");
        self.pon_sabido(sabido);
        let bucle = std::mem::replace(&mut self.lines, antes);
        let spec = if suya { self.spec.take() } else { None };
        r?;
        self.con_guardas(spec.map(|s| s.guardas).unwrap_or_default(), bucle);
        Ok(())
    }

    /// `bucle` si se cumplen las `guardas`, y si no, duda.
    fn con_guardas(&mut self, guardas: Vec<String>, bucle: Vec<String>) {
        let mut unicas: Vec<String> = Vec::new();
        sin_implicadas(guardas).into_iter().for_each(|g| if !unicas.contains(&g) { unicas.push(g) });
        if unicas.is_empty() {
            self.lines.extend(bucle);
            return;
        }
        self.push(format!("if ({}) {{", unicas.join(" && ")));
        self.lines.extend(bucle);
        self.push("} else { sub = 1u; }");
    }

    /// Las vueltas de un bucle repartido sobre `0..len`, con `len` = 32 · `por_hilo`.
    fn vueltas_en_registros(&mut self, len: &str, it: &str, cuerpo: RegionId, idx_var: &str, idx_ty: &TypeExpr, f: impl FnOnce(&mut Self, &str) -> MResult<()>) -> MResult<()> {
        let j = self.regs().expect("registros").por_hilo;
        let suya = self.spec.is_none();
        if suya {
            self.spec = Some(Spec::new(self.next));
        }
        let desde = self.next;
        let mide = format!("((ulong)({len})) == {}ul", 32 * j);
        let fuera = self.cota(len, &TypeExpr::u64_wrap()).is_some_and(|(a, b)| a == b);
        if fuera {
            self.guarda(mide.clone());
        }
        let (u, d) = (self.fresh(), self.fresh());
        let antes = std::mem::take(&mut self.lines);
        if j == 1 {
            self.push("{");
            self.depth += 1;
            self.push(format!("const uint {u} = 0u;"));
            self.push(format!("const {it} {d} = static_cast<{it}>(osir_lane);"));
        } else {
            self.push(DESENROLLA);
            self.push(format!("for (uint {u} = 0u; {u} < {j}u; ++{u}) {{"));
            self.depth += 1;
            self.push(format!("const {it} {d} = static_cast<{it}>({u} * 32u + osir_lane);"));
        }
        self.pon_cota(&d, "0ul".into(), format!("{}ul", 32 * j - 1));
        self.locals.insert(idx_var.to_string(), (d.clone(), idx_ty.clone()));
        let regs = self.regs().expect("registros");
        regs.valores.insert(d.clone(), "@".into());
        regs.vuelta = Some(Vuelta { u: u.clone(), desde, cuerpo, idx: idx_var.to_string() });
        let r = self.en_carril(|k| f(k, &u));
        self.regs().expect("registros").vuelta = None;
        self.depth -= 1;
        self.push("}");
        let bucle = std::mem::replace(&mut self.lines, antes);
        let spec = if suya { self.spec.take() } else { None };
        r?;
        let mut guardas = spec.map(|s| s.guardas).unwrap_or_default();
        if !fuera {
            guardas.push(mide);
        }
        self.con_guardas(guardas, bucle);
        Ok(())
    }

    /// Un `fold` que lee el bloque, repartido como el de [`KernelBuilder::fold`] y con las sumas en el mismo orden.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::metal) fn fold_en_registros(&mut self, op: ReduceOp, acc_ty: &TypeExpr, sv: &str, ev: &str, et: &TypeExpr, iv: &str, idx_var: &str, body: RegionId) -> MResult<String> {
        let (it, at) = (self.ty(et)?, self.ty(acc_ty)?);
        let desde_0 = matches!(sv, "static_cast<uint>(0ul)" | "static_cast<ulong>(0ul)" | "0ul" | "0u");
        if !self.todos() || self.inline_depth != 0 || !desde_0 || reduce_tree_ok(op, acc_ty).is_err() || !matches!(it.as_str(), "ulong" | "uint") || !fold_reads_contiguous(self.m, body, idx_var, self.wide) {
            return Err(self.err("this `fold` does not fit in registers"));
        }
        self.llena_registros();
        let id = reduce_identity(op, acc_ty, &at).map_err(|e| self.err(e))?;
        let acc = self.fresh();
        self.push(format!("{at} {acc} = {id};"));
        // Dentro, lo acumulado es múltiplo de 2^-126: lo es la identidad, y lo que se suma se mira hasta que lo sea. Si no se
        // pudiera, la suma llevaría su comprobación entera y no se apoyaría en esto.
        let acumula = op == ReduceOp::Add && is_f32(acc_ty);
        let entero = Hecho { minimo: -126, grano: -126 };
        if acumula {
            self.regs().expect("registros").sabido.hechos.insert(acc.clone(), entero);
        }
        let mut cabe = false;
        self.vueltas_en_registros(ev, &it, body, idx_var, et, |k, _| {
            let ys = k.body(body, &[Some(acc_ty.clone())])?;
            let [(y, yt)] = ys.as_slice() else {
                return Err(k.err("`fold` body must yield exactly one value"));
            };
            if k.ty(yt)? != at {
                return Err(k.err("`fold` contribution has the wrong type"));
            }
            let comb = k.reduce_step(op, acc_ty, &acc, y)?;
            cabe = acumula && k.regs().expect("registros").hecho(&comb).grano >= -126;
            k.push(format!("{acc} = {comb};"));
            Ok(())
        })?;
        let hechos = &mut self.regs().expect("registros").sabido.hechos;
        if cabe { hechos.insert(acc.clone(), entero) } else { hechos.remove(&acc) };
        let (o, otro) = (self.fresh(), self.fresh());
        self.push(DESENROLLA);
        self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {{"));
        self.depth += 1;
        let cambia = if matches!(at.as_str(), "long" | "ulong") { format!("as_type<{at}>(osir_shfl_xor(as_type<uint2>({acc}), {o}))") } else { format!("osir_shfl_xor({acc}, {o})") };
        self.push(format!("const {at} {otro} = {cambia};"));
        if cabe {
            self.regs().expect("registros").sabido.hechos.insert(otro.clone(), entero);
        }
        let comb = self.reduce_step(op, acc_ty, &acc, &otro)?;
        self.push(format!("{acc} = {comb};"));
        self.depth -= 1;
        self.push("}");
        let comb = self.reduce_step(op, acc_ty, iv, &acc)?;
        let total = self.tmp(&at, comb);
        Ok(total)
    }

    /// Un `par_for` sobre un bloque.
    pub(super) fn par_for_en_registros(&mut self, (buf, elem): &(String, TypeExpr), idx_var: &str, body: RegionId) -> MResult<()> {
        let mut lee = HashSet::new();
        bloques_leidos(self.m, body, &mut lee);
        let lee_bloque = lee.iter().any(|v| self.bloque(v).is_some());
        let suyo = self.regs().expect("registros").llenos.contains_key(buf);
        if lee_bloque {
            self.llena_registros();
        }
        self.vueltas_en_registros(&format!("{buf}_len"), "ulong", body, idx_var, &TypeExpr::u64_wrap(), |k, u| {
            let ys = k.body(body, &[Some(elem.clone())])?;
            let [(y, yt)] = ys.as_slice() else {
                return Err(k.err("`par_for` body must yield exactly one value"));
            };
            let t = k.ty(elem)?;
            if k.ty(yt)? != t {
                return Err(k.err("value written to a block has the wrong type"));
            }
            let y = k.tmp(&t, y);
            if !suyo {
                k.push(format!("{buf}[{u} * 32u + osir_lane] = {y};"));
                return Ok(());
            }
            if is_f32(elem) && k.regs().expect("registros").hecho(&y).minimo < LEIDO {
                k.mira_leido(&y);
            }
            k.push(format!("{buf}_r[{u}] = {y};"));
            Ok(())
        })?;
        let regs = self.regs().expect("registros");
        if suyo {
            regs.llenos.insert(buf.clone(), true);
            regs.escritos.insert(buf.clone());
        }
        Ok(())
    }

    /// En registros, de un flotante solo sale otro flotante: lo que se escribe y dónde no depende de una cuenta con dudas.
    pub(in crate::metal) fn solo_flotantes(&self, de: &TypeExpr, a: &TypeExpr) -> MResult<()> {
        if self.va_en_registros() && matches!(de, TypeExpr::Float { .. }) && !matches!(a, TypeExpr::Float { .. }) {
            return Err(self.err("an integer or a `bool` that comes from a float"));
        }
        Ok(())
    }

    /// ¿Lee este cuerpo alguno de los bloques?
    pub(in crate::metal) fn lee_bloques(&self, body: RegionId) -> bool {
        let mut lee = HashSet::new();
        bloques_leidos(self.m, body, &mut lee);
        lee.iter().any(|v| self.bloque(v).is_some())
    }

    /// Fusiona rachas de `fold` independientes sobre el mismo rango `0..end`, o rachas de
    /// `par_for` sobre subbloques en registros disjuntos, en un solo bucle con CSE (`vistos`)
    /// para compartir lecturas comunes y solapar las reducciones `simd_shuffle_xor`.
    pub(in crate::metal) fn fusiona_en_registros(&mut self, rest: &[NodeId]) -> MResult<Option<usize>> {
        if rest.len() < 2 || !self.todos() || self.inline_depth != 0 {
            return Ok(None);
        }
        let first = self.m.node(rest[0]);
        match &first.kind {
            NodeKind::Fold { .. } => self.fusiona_folds_en_registros(rest),
            NodeKind::ParFor { .. } => self.fusiona_par_fors_en_registros(rest),
            _ => Ok(None),
        }
    }

    fn fusiona_folds_en_registros(&mut self, rest: &[NodeId]) -> MResult<Option<usize>> {
        let m = self.m;
        let first = m.node(rest[0]);
        let NodeKind::Fold { op, acc_ty, start, end, idx_var: first_iv, body: first_body, .. } = &first.kind else {
            return Ok(None);
        };
        if self.dados.contains_key(&rest[0])
            || !matches!(start, Expr::Lit(Literal::UInt(0), _))
            || reduce_tree_ok(*op, acc_ty).is_err()
            || !self.lee_bloques(*first_body)
            || !fold_reads_contiguous(m, *first_body, first_iv, self.wide)
        {
            return Ok(None);
        }
        let mut prev_vals: HashSet<String> = HashSet::new();
        if let Some(b0) = first.bindings.first() {
            prev_vals.insert(b0.clone());
        }
        let mut count = 1usize;
        for &nid in &rest[1..] {
            if self.dados.contains_key(&nid) {
                break;
            }
            let node = m.node(nid);
            let NodeKind::Fold { op: op2, acc_ty: at2, start: s2, end: e2, init: i2, idx_var: iv2, body: b2, .. } = &node.kind else {
                break;
            };
            if op2 != op
                || at2 != acc_ty
                || s2 != start
                || e2 != end
                || !self.lee_bloques(*b2)
                || !fold_reads_contiguous(m, *b2, iv2, self.wide)
                || expr_nombra_alguno(i2, &prev_vals)
                || region_nombra_alguno(m, *b2, &prev_vals)
            {
                break;
            }
            if let Some(b) = node.bindings.first() {
                prev_vals.insert(b.clone());
            }
            count += 1;
        }
        if count < 2 {
            return Ok(None);
        }
        // Recoge metadatos de los `count` folds antes de mutar `self`.
        let nodes: Vec<Node> = rest[..count].iter().map(|&nid| m.node(nid).clone()).collect();
        let (op, acc_ty, end_expr) = match &nodes[0].kind {
            NodeKind::Fold { op, acc_ty, end, .. } => (*op, acc_ty.clone(), end.clone()),
            _ => unreachable!(),
        };
        let (ev, et) = self.expr(&end_expr, Some(&TypeExpr::u64_wrap()))?;
        let (it, at) = (self.ty(&et)?, self.ty(&acc_ty)?);
        if !matches!(it.as_str(), "ulong" | "uint") {
            return Ok(None);
        }
        self.llena_registros();
        // Enlaza los tokens `lend` de cada fold en orden y evalúa sus valores iniciales.
        let mut ivs = Vec::with_capacity(count);
        for node in &nodes {
            let NodeKind::Fold { init, lend, .. } = &node.kind else { unreachable!() };
            for (bnd, t) in node.bindings[1..].iter().zip(lend) {
                let (v, ty) = self.expr(t, None)?;
                self.bind(bnd, v, ty)?;
            }
            let (iv, _) = self.expr(init, Some(&acc_ty))?;
            ivs.push(iv);
        }
        let id = reduce_identity(op, &acc_ty, &at).map_err(|e| self.err(e))?;
        let acumula = op == ReduceOp::Add && is_f32(&acc_ty);
        let entero = Hecho { minimo: -126, grano: -126 };
        let mut accs = Vec::with_capacity(count);
        for _ in 0..count {
            let acc = self.fresh();
            self.push(format!("{at} {acc} = {id};"));
            if acumula {
                self.regs().expect("registros").sabido.hechos.insert(acc.clone(), entero);
            }
            accs.push(acc);
        }
        let j = self.regs().expect("registros").por_hilo;
        let suya = self.spec.is_none();
        if suya {
            self.spec = Some(Spec::new(self.next));
        }
        let desde = self.next;
        let mide = format!("((ulong)({ev})) == {}ul", 32 * j);
        let fuera = self.cota(&ev, &TypeExpr::u64_wrap()).is_some_and(|(a, b)| a == b);
        if fuera {
            self.guarda(mide.clone());
        }
        let (u, d) = (self.fresh(), self.fresh());
        let antes = std::mem::take(&mut self.lines);
        self.push(DESENROLLA);
        self.push(format!("for (uint {u} = 0u; {u} < {j}u; ++{u}) {{"));
        self.depth += 1;
        self.push(format!("const {it} {d} = static_cast<{it}>({u} * 32u + osir_lane);"));
        self.pon_cota(&d, "0ul".into(), format!("{}ul", 32 * j - 1));
        self.regs().expect("registros").valores.insert(d.clone(), "@".into());
        let saved_vistos = self.vistos.replace(HashMap::new());
        let mut cabes = vec![false; count];
        let body_res: MResult<()> = self.en_carril(|k| {
            for (idx, node) in nodes.iter().enumerate() {
                let NodeKind::Fold { idx_var, body, .. } = &node.kind else { unreachable!() };
                k.locals.insert(idx_var.clone(), (d.clone(), et.clone()));
                k.regs().expect("registros").vuelta = Some(Vuelta { u: u.clone(), desde, cuerpo: *body, idx: idx_var.clone() });
                let ys = k.body(*body, &[Some(acc_ty.clone())])?;
                let [(y, yt)] = ys.as_slice() else {
                    return Err(k.err("`fold` body must yield exactly one value"));
                };
                if k.ty(yt)? != at {
                    return Err(k.err("`fold` contribution has the wrong type"));
                }
                let comb = k.reduce_step(op, &acc_ty, &accs[idx], y)?;
                cabes[idx] = acumula && k.regs().expect("registros").hecho(&comb).grano >= -126;
                k.push(format!("{} = {comb};", accs[idx]));
            }
            Ok(())
        });
        self.vistos = saved_vistos;
        self.regs().expect("registros").vuelta = None;
        self.depth -= 1;
        self.push("}");
        let bucle = std::mem::replace(&mut self.lines, antes);
        let spec = if suya { self.spec.take() } else { None };
        body_res?;
        let mut guardas = spec.map(|s| s.guardas).unwrap_or_default();
        if !fuera {
            guardas.push(mide);
        }
        self.con_guardas(guardas, bucle);
        for (idx, acc) in accs.iter().enumerate() {
            let hechos = &mut self.regs().expect("registros").sabido.hechos;
            if cabes[idx] {
                hechos.insert(acc.clone(), entero);
            } else {
                hechos.remove(acc);
            }
        }
        // Una sola mariposa intercalada para todos los acumuladores del grupo.
        let o = self.fresh();
        self.push(DESENROLLA);
        self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {{"));
        self.depth += 1;
        for (idx, acc) in accs.iter().enumerate() {
            let otro = self.fresh();
            let cambia = if matches!(at.as_str(), "long" | "ulong") {
                format!("as_type<{at}>(osir_shfl_xor(as_type<uint2>({acc}), {o}))")
            } else {
                format!("osir_shfl_xor({acc}, {o})")
            };
            self.push(format!("const {at} {otro} = {cambia};"));
            if cabes[idx] {
                self.regs().expect("registros").sabido.hechos.insert(otro.clone(), entero);
            }
            let comb = self.reduce_step(op, &acc_ty, acc, &otro)?;
            self.push(format!("{acc} = {comb};"));
        }
        self.depth -= 1;
        self.push("}");
        for (idx, node) in nodes.iter().enumerate() {
            let comb = self.reduce_step(op, &acc_ty, &ivs[idx], &accs[idx])?;
            let total = self.tmp(&at, comb);
            self.locals.insert(node.bindings[0].clone(), (total, acc_ty.clone()));
        }
        Ok(Some(count))
    }

    fn fusiona_par_fors_en_registros(&mut self, rest: &[NodeId]) -> MResult<Option<usize>> {
        let m = self.m;
        let llenos_keys: HashSet<String> = self.llenos().into_keys().collect();
        let mut escritos_bufs: HashSet<String> = HashSet::new();
        let mut salidas: Vec<(String, TypeExpr)> = Vec::new();
        let mut lee_alguno = false;
        let mut pf_count = 0usize;
        for &nid in rest {
            let node = m.node(nid);
            let NodeKind::ParFor { out_slice, body, .. } = &node.kind else {
                break;
            };
            let Ok(salida) = self.salida_de(out_slice) else {
                break;
            };
            if !llenos_keys.contains(&salida.0) || escritos_bufs.contains(&salida.0) {
                break;
            }
            let mut lee = HashSet::new();
            bloques_leidos(m, *body, &mut lee);
            let conflicto = lee.iter().any(|v| self.bloque(v).is_some_and(|(b, _)| escritos_bufs.contains(&b)));
            if conflicto {
                break;
            }
            lee_alguno |= lee.iter().any(|v| self.bloque(v).is_some());
            escritos_bufs.insert(salida.0.clone());
            salidas.push(salida);
            pf_count += 1;
        }
        if pf_count == 0 {
            return Ok(None);
        }

        // Busca una racha inmediata de `fold` independientes sobre el mismo rango `0..end` que lean los
        // subbloques recién escritos en registros: se fusionan en el mismo bucle `for (u = 0..j)`.
        let mut fold_count = 0usize;
        let mut fold_meta: Option<(ReduceOp, TypeExpr, Expr)> = None;
        let mut fold_lee_escrito = false;
        let mut fold_lee_otro = false;
        let mut fold_prev: HashSet<String> = HashSet::new();
        for &nid in &rest[pf_count..] {
            if self.dados.contains_key(&nid) {
                break;
            }
            let node = m.node(nid);
            let NodeKind::Fold { op, acc_ty, start, end, init, idx_var, body, .. } = &node.kind else {
                break;
            };
            if !matches!(start, Expr::Lit(Literal::UInt(0), _))
                || reduce_tree_ok(*op, acc_ty).is_err()
                || !fold_reads_contiguous(m, *body, idx_var, self.wide)
                || expr_nombra_alguno(init, &fold_prev)
                || region_nombra_alguno(m, *body, &fold_prev)
            {
                break;
            }
            let mut lee = HashSet::new();
            bloques_leidos(m, *body, &mut lee);
            let mut usa_bloque = false;
            let mut solo_regs = true;
            let mut toca_escrito = false;
            let mut toca_otro = false;
            for v in &lee {
                if let Some((b, _)) = self.bloque(v) {
                    usa_bloque = true;
                    if !llenos_keys.contains(&b) {
                        solo_regs = false;
                        break;
                    }
                    if escritos_bufs.contains(&b) {
                        toca_escrito = true;
                    } else {
                        toca_otro = true;
                    }
                }
            }
            if !usa_bloque || !solo_regs {
                break;
            }
            if let Some((op0, at0, end0)) = &fold_meta {
                if op != op0 || acc_ty != at0 || end != end0 {
                    break;
                }
            } else {
                fold_meta = Some((*op, acc_ty.clone(), end.clone()));
            }
            fold_lee_escrito |= toca_escrito;
            fold_lee_otro |= toca_otro;
            if let Some(b) = node.bindings.first() {
                fold_prev.insert(b.clone());
            }
            fold_count += 1;
        }
        if !fold_lee_escrito {
            fold_count = 0;
            fold_meta = None;
        }
        // Si hay `fold` acoplados, comprueba que el tipo de índice del `end` es válido antes de mutar nada.
        let fold_info = if fold_count > 0 {
            let (op, acc_ty, end_expr) = fold_meta.expect("fold_meta");
            match self.expr(&end_expr, Some(&TypeExpr::u64_wrap())) {
                Ok((ev, et)) => match (self.ty(&et), self.ty(&acc_ty)) {
                    (Ok(it), Ok(at)) if matches!(it.as_str(), "ulong" | "uint") => Some((op, acc_ty, ev, et, it, at)),
                    _ => {
                        fold_count = 0;
                        None
                    }
                },
                Err(_) => {
                    fold_count = 0;
                    None
                }
            }
        } else {
            None
        };
        if fold_count == 0 && pf_count < 2 {
            return Ok(None);
        }

        let pf_nodes: Vec<Node> = rest[..pf_count].iter().map(|&nid| m.node(nid).clone()).collect();
        let fold_nodes: Vec<Node> = rest[pf_count..pf_count + fold_count].iter().map(|&nid| m.node(nid).clone()).collect();
        if lee_alguno || fold_lee_otro {
            self.llena_registros();
        }
        // Enlaza los tokens de estado de los `par_for` y los `lend` de los `fold` en orden.
        for node in &pf_nodes {
            let NodeKind::ParFor { out_state, .. } = &node.kind else { unreachable!() };
            let (v, t) = self.expr(out_state, None)?;
            self.bind(&node.bindings[0], v, t)?;
        }
        let mut ivs = Vec::with_capacity(fold_count);
        let mut accs = Vec::with_capacity(fold_count);
        let entero = Hecho { minimo: -126, grano: -126 };
        let acumula = fold_info.as_ref().is_some_and(|(op, acc_ty, ..)| *op == ReduceOp::Add && is_f32(acc_ty));
        if let Some((op, acc_ty, _, _, _, at)) = &fold_info {
            for node in &fold_nodes {
                let NodeKind::Fold { init, lend, .. } = &node.kind else { unreachable!() };
                for (bnd, t) in node.bindings[1..].iter().zip(lend) {
                    let (v, ty) = self.expr(t, None)?;
                    self.bind(bnd, v, ty)?;
                }
                let (iv, _) = self.expr(init, Some(acc_ty))?;
                ivs.push(iv);
            }
            let id = reduce_identity(*op, acc_ty, at).map_err(|e| self.err(e))?;
            for _ in 0..fold_count {
                let acc = self.fresh();
                self.push(format!("{at} {acc} = {id};"));
                if acumula {
                    self.regs().expect("registros").sabido.hechos.insert(acc.clone(), entero);
                }
                accs.push(acc);
            }
        }

        let j = self.regs().expect("registros").por_hilo;
        let suya = self.spec.is_none();
        if suya {
            self.spec = Some(Spec::new(self.next));
        }
        let desde = self.next;
        let mut mides_fuera = Vec::new();
        for (buf, _) in &salidas {
            let len = format!("{buf}_len");
            let mide = format!("((ulong)({len})) == {}ul", 32 * j);
            let fuera = self.cota(&len, &TypeExpr::u64_wrap()).is_some_and(|(a, b)| a == b);
            if fuera {
                self.guarda(mide);
            } else {
                mides_fuera.push(mide);
            }
        }
        if let Some((_, _, ev, ..)) = &fold_info {
            let mide = format!("((ulong)({ev})) == {}ul", 32 * j);
            let fuera = self.cota(ev, &TypeExpr::u64_wrap()).is_some_and(|(a, b)| a == b);
            if fuera {
                self.guarda(mide);
            } else {
                mides_fuera.push(mide);
            }
        }
        let (u, d) = (self.fresh(), self.fresh());
        let antes = std::mem::take(&mut self.lines);
        self.push(DESENROLLA);
        self.push(format!("for (uint {u} = 0u; {u} < {j}u; ++{u}) {{"));
        self.depth += 1;
        self.push(format!("const ulong {d} = static_cast<ulong>({u} * 32u + osir_lane);"));
        self.pon_cota(&d, "0ul".into(), format!("{}ul", 32 * j - 1));
        self.regs().expect("registros").valores.insert(d.clone(), "@".into());
        let d_fold = if let Some((_, _, _, _, it, _)) = &fold_info {
            if it == "ulong" {
                Some(d.clone())
            } else {
                let df = self.fresh();
                self.push(format!("const {it} {df} = static_cast<{it}>({u} * 32u + osir_lane);"));
                self.pon_cota(&df, "0ul".into(), format!("{}ul", 32 * j - 1));
                self.regs().expect("registros").valores.insert(df.clone(), "@".into());
                Some(df)
            }
        } else {
            None
        };
        let saved_vistos = self.vistos.replace(HashMap::new());
        let mut cabes = vec![false; fold_count];
        let body_res: MResult<()> = self.en_carril(|k| {
            for (idx, node) in pf_nodes.iter().enumerate() {
                let NodeKind::ParFor { idx_var, body, .. } = &node.kind else { unreachable!() };
                let (buf, elem) = &salidas[idx];
                k.locals.insert(idx_var.clone(), (d.clone(), TypeExpr::u64_wrap()));
                k.regs().expect("registros").vuelta = Some(Vuelta { u: u.clone(), desde, cuerpo: *body, idx: idx_var.clone() });
                let ys = k.body(*body, &[Some(elem.clone())])?;
                let [(y, yt)] = ys.as_slice() else {
                    return Err(k.err("`par_for` body must yield exactly one value"));
                };
                let t = k.ty(elem)?;
                if k.ty(yt)? != t {
                    return Err(k.err("value written to a block has the wrong type"));
                }
                let y = k.tmp(&t, y);
                if is_f32(elem) && k.regs().expect("registros").hecho(&y).minimo < LEIDO {
                    k.mira_leido(&y);
                }
                k.push(format!("{buf}_r[{u}] = {y};"));
            }
            if let Some((op, acc_ty, _, et, _, at)) = &fold_info {
                // Los `par_for` acaban de sobrescribir `buf_r[u]`: reinicia `vistos` para no
                // reutilizar lecturas previas del bloque, manteniendo CSE entre los `fold`.
                k.vistos = Some(HashMap::new());
                let df = d_fold.as_ref().expect("d_fold");
                for (idx, node) in fold_nodes.iter().enumerate() {
                    let NodeKind::Fold { idx_var, body, .. } = &node.kind else { unreachable!() };
                    k.locals.insert(idx_var.clone(), (df.clone(), et.clone()));
                    k.regs().expect("registros").vuelta = Some(Vuelta { u: u.clone(), desde, cuerpo: *body, idx: idx_var.clone() });
                    let ys = k.body(*body, &[Some(acc_ty.clone())])?;
                    let [(y, yt)] = ys.as_slice() else {
                        return Err(k.err("`fold` body must yield exactly one value"));
                    };
                    if k.ty(yt)? != *at {
                        return Err(k.err("`fold` contribution has the wrong type"));
                    }
                    let comb = k.reduce_step(*op, acc_ty, &accs[idx], y)?;
                    cabes[idx] = acumula && k.regs().expect("registros").hecho(&comb).grano >= -126;
                    k.push(format!("{} = {comb};", accs[idx]));
                }
            }
            Ok(())
        });
        self.vistos = saved_vistos;
        self.regs().expect("registros").vuelta = None;
        self.depth -= 1;
        self.push("}");
        let bucle = std::mem::replace(&mut self.lines, antes);
        let spec = if suya { self.spec.take() } else { None };
        body_res?;
        let mut guardas = spec.map(|s| s.guardas).unwrap_or_default();
        guardas.extend(mides_fuera);
        self.con_guardas(guardas, bucle);
        let regs = self.regs().expect("registros");
        for (buf, _) in &salidas {
            regs.llenos.insert(buf.clone(), true);
            regs.escritos.insert(buf.clone());
        }
        if let Some((op, acc_ty, _, _, _, at)) = &fold_info {
            for (idx, acc) in accs.iter().enumerate() {
                let hechos = &mut self.regs().expect("registros").sabido.hechos;
                if cabes[idx] {
                    hechos.insert(acc.clone(), entero);
                } else {
                    hechos.remove(acc);
                }
            }
            let o = self.fresh();
            self.push(DESENROLLA);
            self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {{"));
            self.depth += 1;
            for (idx, acc) in accs.iter().enumerate() {
                let otro = self.fresh();
                let cambia = if matches!(at.as_str(), "long" | "ulong") {
                    format!("as_type<{at}>(osir_shfl_xor(as_type<uint2>({acc}), {o}))")
                } else {
                    format!("osir_shfl_xor({acc}, {o})")
                };
                self.push(format!("const {at} {otro} = {cambia};"));
                if cabes[idx] {
                    self.regs().expect("registros").sabido.hechos.insert(otro.clone(), entero);
                }
                let comb = self.reduce_step(*op, acc_ty, acc, &otro)?;
                self.push(format!("{acc} = {comb};"));
            }
            self.depth -= 1;
            self.push("}");
            for (idx, node) in fold_nodes.iter().enumerate() {
                let comb = self.reduce_step(*op, acc_ty, &ivs[idx], &accs[idx])?;
                let total = self.tmp(at, comb);
                self.locals.insert(node.bindings[0].clone(), (total, acc_ty.clone()));
            }
        }
        Ok(Some(pf_count + fold_count))
    }
}

fn expr_nombra_alguno(e: &Expr, vars: &HashSet<String>) -> bool {
    match e {
        Expr::Var(v) => vars.contains(v),
        Expr::Lit(..) => false,
        Expr::Index(b, i) => expr_nombra_alguno(b, vars) || expr_nombra_alguno(i, vars),
        Expr::Field(b, _) => expr_nombra_alguno(b, vars),
    }
}

fn region_nombra_alguno(m: &Module, r: RegionId, vars: &HashSet<String>) -> bool {
    let reg = m.region(r);
    for &nid in &reg.nodes {
        let kind = &m.node(nid).kind;
        let mut usa = false;
        for_each_expr_in_kind(kind, &mut |e| usa |= expr_nombra_alguno(e, vars));
        if usa || child_regions(kind).into_iter().any(|c| region_nombra_alguno(m, c, vars)) {
            return true;
        }
    }
    terminator_exprs(&reg.term).into_iter().any(|e| expr_nombra_alguno(e, vars))
}

/// Las guardas sin las sumas `E <= 2^32 - 1` que ya cumple otra `E + … < n`: basta con que `n` no pase de 2^32, que es igual
/// para todos los hilos y la GPU lo mira una vez. Ninguna suma da la vuelta: son unos pocos números de 32 bits, y los
/// productos llevan su propia guarda.
fn sin_implicadas(guardas: Vec<String>) -> Vec<String> {
    const CABE: &str = " <= 4294967295ul";
    let lecturas: Vec<(String, String)> =
        guardas.iter().filter_map(|g| g.rsplit_once(" < ")).filter(|(_, n)| n.ends_with("_len")).map(|(e, n)| (e.to_string(), n.to_string())).collect();
    let mut salen = Vec::new();
    for g in guardas {
        // `(a + b)`, con temporales: las demás no dependen del hilo.
        let cabe = g.strip_suffix(CABE).filter(|e| temporales(e).next().is_some() && suma(e));
        let implica = cabe.and_then(|e| {
            lecturas.iter().find(|(f, _)| {
                let mut f = f.as_str();
                while f != e {
                    let Some(dentro) = f.strip_prefix('(').filter(|_| suma(f)).and_then(|r| r.rfind(" + ").map(|i| &r[..i])) else { return false };
                    f = dentro;
                }
                true
            })
        });
        salen.push(match implica {
            Some((_, n)) => format!("{n} <= 4294967296ul"),
            None => g,
        });
    }
    salen
}

/// ¿Es `e` una suma `(a + b)`, con `b` sin más sumas?
fn suma(e: &str) -> bool {
    e.ends_with(')') && e.rfind(" + ").is_some_and(|i| {
        let b = &e[i + 3..e.len() - 1];
        b.matches('(').count() == b.matches(')').count()
    })
}

/// ¿Es `e` el índice `idx` del bucle de `cuerpo`, quizá con otro ancho?
pub(super) fn es_la_vuelta(m: &Module, cuerpo: RegionId, idx: &str, e: &Expr) -> bool {
    let Expr::Var(v) = e else { return false };
    v == idx
        || m.region(cuerpo).nodes.iter().any(|n| {
            let n = m.node(*n);
            n.bindings.first() == Some(v)
                && matches!(&n.kind, NodeKind::Cast { target_ty: TypeExpr::Int { width, .. }, value } if int_bits(*width) >= 32 && es_la_vuelta(m, cuerpo, idx, value))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_out(slice_var: &str, size: Expr) -> BlockOut {
        BlockOut {
            region: "R".into(),
            block: "B".into(),
            slice: Expr::Var("y".into()),
            state: Expr::Var("sy".into()),
            size,
            slice_var: slice_var.into(),
            state_var: format!("{slice_var}_s"),
        }
    }

    fn lit_u64(n: u64) -> Expr {
        Expr::Lit(Literal::UInt(n), Some(TypeExpr::u64_wrap()))
    }

    #[test]
    fn por_hilo_especializa_tamanos_constantes() {
        let r = RegionId(0);
        let mut leidos = HashSet::new();
        leidos.insert("b0".into());

        // `head_dim = 128` -> solo `POR_HILO = 4`.
        let outs_128 = [mk_out("b0", lit_u64(128))];
        let b128 = Bucle { count: &lit_u64(1), outs: &outs_128, idx_var: "g", body: r };
        assert_eq!(por_hilo_para(&b128, &leidos), &[4]);

        // Bloque de 64 elementos -> solo `POR_HILO = 2`.
        let outs_64 = [mk_out("b0", lit_u64(64))];
        let b64 = Bucle { count: &lit_u64(1), outs: &outs_64, idx_var: "g", body: r };
        assert_eq!(por_hilo_para(&b64, &leidos), &[2]);

        // Tamaño fuera de {32, 64, 128, 256} (p. ej. 6656) -> ninguna versión muerta.
        let outs_6656 = [mk_out("b0", lit_u64(6656))];
        let b6656 = Bucle { count: &lit_u64(1), outs: &outs_6656, idx_var: "g", body: r };
        assert_eq!(por_hilo_para(&b6656, &leidos), &[]);

        // Dos bloques leídos con distinto tamaño constante -> ninguna versión en registros.
        leidos.insert("b1".into());
        let outs_mix = [mk_out("b0", lit_u64(64)), mk_out("b1", lit_u64(128))];
        let bmix = Bucle { count: &lit_u64(1), outs: &outs_mix, idx_var: "g", body: r };
        assert_eq!(por_hilo_para(&bmix, &leidos), &[]);

        // Uno constante (128) y otro dinámico (`dk`) -> solo puede encajar `POR_HILO = 4`.
        let outs_parcial = [mk_out("b0", lit_u64(128)), mk_out("b1", Expr::Var("dk".into()))];
        let bparcial = Bucle { count: &lit_u64(1), outs: &outs_parcial, idx_var: "g", body: r };
        assert_eq!(por_hilo_para(&bparcial, &leidos), &[4]);

        // Todos dinámicos -> mantiene `[1, 2, 4, 8]`.
        let outs_din = [mk_out("b0", Expr::Var("dk".into())), mk_out("b1", Expr::Var("dk".into()))];
        let bdin = Bucle { count: &lit_u64(1), outs: &outs_din, idx_var: "g", body: r };
        assert_eq!(por_hilo_para(&bdin, &leidos), &POR_HILO);
    }

    #[test]
    fn emite_solo_version_en_registros_de_128_y_sin_bucle_para_32() {
        let sp = Span::default();
        let var = |s: &str| Expr::Var(s.to_string());
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let u64_t = TypeExpr::u64_wrap();
        let sl = |reg: &str| TypeExpr::Slice { region: reg.into(), cap: CapMode::Mut, elem: Box::new(f32_ieee.clone()) };

        let emitir = |tam: u64| -> String {
            let mut m = Module::new("r_emit".into(), 1);
            let idx = Expr::Index(Box::new(var("sb")), Box::new(var("i")));
            let pf_body = m.alloc_region(Region {
                nodes: Vec::new(),
                hints: Vec::new(),
                term: Terminator::Yield(vec![(None, idx)]),
                term_at: WrittenAt::default(),
            });
            let pf = m.alloc_node(Node {
                bindings: vec!["s1".into()],
                kind: NodeKind::ParFor {
                    out_region: "B".into(),
                    out_slice: var("sb"),
                    out_state: var("s0"),
                    idx_var: "i".into(),
                    body: pf_body,
                },
                span: sp,
            });
            let body = m.alloc_region(Region {
                nodes: vec![pf],
                hints: Vec::new(),
                term: Terminator::Yield(vec![(None, var("s1"))]),
                term_at: WrittenAt::default(),
            });
            let fn_body = m.alloc_region(Region {
                nodes: Vec::new(),
                hints: Vec::new(),
                term: Terminator::Return(vec![var("t0")]),
                term_at: WrittenAt::default(),
            });
            let params = vec![
                ("s".into(), sl("R")),
                ("t0".into(), TypeExpr::StateToken("R".into())),
                ("n".into(), u64_t.clone()),
            ];
            let types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
            let func = FnDecl {
                name: "prueba_regs".into(),
                region_params: vec!["R".into()],
                params,
                returns: vec![(None, TypeExpr::StateToken("R".into()))],
                where_clauses: Vec::new(),
                body: fn_body,
                span: sp,
            };
            let outs = vec![BlockOut {
                region: "R".into(),
                block: "B".into(),
                slice: var("s"),
                state: var("t0"),
                size: lit_u64(tam),
                slice_var: "sb".into(),
                state_var: "s0".into(),
            }];
            block_loop(&m, &func, &Bucle { count: &var("n"), outs: &outs, idx_var: "g", body }, &types)
                .expect("bucle en registros")
                .src
        };

        let s128 = emitir(128);
        assert!(s128.contains("blk0_len == 128ul"), "{s128}");
        assert!(!s128.contains("blk0_len == 32ul"), "{s128}");
        assert!(!s128.contains("blk0_len == 64ul"), "{s128}");
        assert!(!s128.contains("blk0_len == 256ul"), "{s128}");
        assert!(s128.contains(DESENROLLA), "{s128}");
        assert!(s128.contains("float blk0_r[4];"), "{s128}");

        let s32 = emitir(32);
        assert!(s32.contains("blk0_len == 32ul"), "{s32}");
        assert!(!s32.contains("blk0_len == 128ul"), "{s32}");
        assert!(s32.contains("blk0_r[0] = blk0[osir_lane];"), "{s32}");
        assert!(s32.contains("blk0[osir_lane] = blk0_r[0];"), "{s32}");
        assert!(!s32.contains(DESENROLLA), "para 32 elementos no debe emitir pragma de bucle:\n{s32}");

        let s6656 = emitir(6656);
        assert!(!s6656.contains("el bloque, en registros"), "{s6656}");
    }
}
