//! ABI del reparto heterogéneo. El worker CPU siempre puede repetir el intervalo.
use super::en_cpu::{CpuReason, se_queda, va};
use super::*;
use crate::{MetalBuffer, metal};

const ARG: &str = "{ ptr, i64, i32, i32 }";

/// Cuántas vueltas dan los `fold` de un bucle, frente a [`metal::FEW_TURNS`].
enum Turns {
    /// Todos, pocas, y se sabe al compilar.
    Few,
    /// Estas, además de las que ya se sabe que son pocas: valores `i64` del anfitrión.
    Unknown(Vec<String>),
}

/// Una salida de un kernel. De un `par_blocks`, además, cuántos bloques son y los bytes de cada uno.
type Salida = Option<(String, String)>;

/// Estado del buffer de contadores `--count` que se vuelca al volver de `osir_rt_loop`.
pub(super) struct GpuCountFlush {
    pub buf: String,
    pub heap: bool,
    pub spec: metal::GpuCountSpec,
}

const LOOP: &str = "declare i64 @osir_rt_loop(i64, i64, i64, ptr, ptr, ptr, i64, ptr, ptr, ptr, ptr, i64, i64, i64)";

/// Los tipos de lo que captura un bucle, para el kernel. Si algo no puede ir a un dispositivo, su nombre.
fn capture_types(caps: &[(String, V)]) -> Result<HashMap<String, TypeExpr>, &str> {
    let mut types = HashMap::new();
    for (name, v) in caps {
        let ty = match v {
            V::Slice(s) if s.atomic.is_none() && matches!(s.mem, Mem::Scalar(_) | Mem::Aos { .. } | Mem::Fe3 { .. }) => {
                TypeExpr::Slice {
                    region: String::new(),
                    cap: CapMode::Shr,
                    elem: Box::new(s.elem.clone()),
                }
            }
            V::S(_, ty) => ty.clone(),
            _ => return Err(name),
        };
        types.insert(name.clone(), ty);
    }
    Ok(types)
}

fn no_cabe(name: &str) -> CpuReason {
    CpuReason::Other(format!("`{name}` cannot be passed to a GPU: it is an `atomic` slice or its records are stored by columns"))
}

fn muchos(n: usize) -> CpuReason {
    CpuReason::Other(format!("it needs {n} buffers and at most 30 can be passed to a GPU loop"))
}

fn sin_argumento() -> CpuReason {
    CpuReason::Other("it reads a compressed slice, a slice that it also writes or a record without a fixed layout".into())
}

fn sin_compilar() -> CpuReason {
    CpuReason::Other("the CUDA compiler rejected its kernel".into())
}

impl Em<'_> {
    fn device_blob(&mut self, data: &[u8]) -> String {
        self.device_blob_at(data, "")
    }

    fn device_blob_at(&mut self, data: &[u8], align: &str) -> String {
        let id = self.id();
        let name = format!("@{}.device.{id}", self.fname);
        let mut bytes = String::new();
        for &c in data {
            if (32..127).contains(&c) && c != b'"' && c != b'\\' {
                bytes.push(c as char);
            } else {
                let _ = write!(bytes, "\\{c:02X}");
            }
        }
        self.decl(format!(
            "{name} = private unnamed_addr constant [{} x i8] c\"{bytes}\\00\"{align}",
            data.len() + 1
        ));
        name
    }

    /// Un kernel de NVIDIA, con su código máquina detrás si `osirc` lo ha podido compilar (ver [`crate::cuda::blob`]).
    fn cuda_blob(&mut self, text: String) -> String {
        let (data, machine) = crate::cuda::blob(text);
        self.device_blob_at(&data, if machine { ", align 16" } else { "" })
    }

    /// Reduce los parciales del acelerador con la misma operación LLVM y
    /// el mismo elemento neutro que cada worker, nunca con el init del usuario.
    fn device_merge(&mut self, op: ReduceOp, ty: &TypeExpr, worker: &str) -> LResult<String> {
        let name = format!("{worker}.merge");
        let lt = self.lty(ty)?;
        let mt = mem_ty(ty).unwrap();
        let mut b = Body::default();
        block(&mut b, "entry");
        let zero = identity(op, ty).unwrap();
        let f = self.loop_begin(
            &mut b,
            "0",
            "%n",
            "i64",
            false,
            &[(zero, lt)],
            &[],
            self.module.functions_body_of(&self.fname),
        );
        emit(
            &mut b,
            format!("%p = getelementptr inbounds {mt}, ptr %src, i64 {}", f.iv),
        );
        emit(&mut b, format!("%v = load {mt}, ptr %p"));
        let value = if lt == "i1" {
            emit(&mut b, "%bit = icmp ne i8 %v, 0");
            "%bit"
        } else {
            "%v"
        };
        let next = self.reduce(&mut b, op, ty, &f.accs[0].0, value)?;
        let result = self.loop_end(&mut b, f, &[next]);
        let r = if lt == "i1" {
            emit(&mut b, format!("%byte = zext i1 {} to i8", result[0]));
            "%byte"
        } else {
            &result[0]
        };
        emit(&mut b, format!("store {mt} {r}, ptr %dst"));
        emit(&mut b, "ret void");
        self.extra.push_str(&finish_body(
            &b,
            &format!("define internal void {name}(ptr %src, i64 %n, ptr %dst) nounwind"),
        ));
        Ok(name)
    }

    /// `None` si no hay ningún `fold`, si alguno da muchas vueltas o lleva otro dentro, o si no se puede
    /// saber fuera del bucle cuántas da.
    fn fold_turns(&mut self, b: &mut Body, body: RegionId) -> Option<Turns> {
        let mut unknown: Vec<(String, TypeExpr)> = Vec::new();
        let mut any = false;
        for &id in &self.module.region(body).nodes {
            let kind = &self.module.node(id).kind;
            if child_regions(kind).into_iter().any(|r| self.region_has_fold(r)) { return None; }
            let NodeKind::Fold { end, .. } = kind else { continue };
            any = true;
            match end {
                Expr::Lit(Literal::UInt(n), _) if *n <= metal::FEW_TURNS => {}
                Expr::Var(v) => match b.vals.get(v) {
                    Some(V::S(r, ty)) if matches!(ty, TypeExpr::Int { signed: false, width: IntWidth::W32 | IntWidth::W64, .. }) => {
                        let count = (r.clone(), ty.clone());
                        if !unknown.contains(&count) { unknown.push(count); }
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
        if !any { return None; }
        if unknown.is_empty() { return Some(Turns::Few); }
        let counts = unknown.into_iter().map(|(r, ty)| if matches!(ty, TypeExpr::Int { width: IntWidth::W64, .. }) { r } else {
            let wide = self.tmp("turns");
            emit(b, format!("{wide} = zext i32 {r} to i64"));
            wide
        }).collect();
        Some(Turns::Unknown(counts))
    }

    /// Un entero sin signo de fuera del bucle, como `i64`.
    fn valor_u64(&mut self, b: &mut Body, e: &Expr) -> Option<String> {
        match e {
            Expr::Lit(Literal::UInt(n), _) => Some(n.to_string()),
            Expr::Var(v) => match b.vals.get(v)? {
                V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W64, .. }) => Some(r.clone()),
                V::S(r, TypeExpr::Int { signed: false, width: IntWidth::W32, .. }) => {
                    let (r, ancho) = (r.clone(), self.tmp("fila"));
                    emit(b, format!("{ancho} = zext i32 {r} to i64"));
                    Some(ancho)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn u32_const_table(&mut self, vals: &[u32]) -> String {
        if vals.is_empty() {
            return "null".to_string();
        }
        let id = self.id();
        let name = format!("@{}.gcnt_u32.{id}", self.fname);
        let elems: Vec<String> = vals.iter().map(|v| format!("i32 {v}")).collect();
        self.decl(format!(
            "{name} = private unnamed_addr constant [{} x i32] [{}]",
            vals.len(),
            elems.join(", ")
        ));
        name
    }

    fn u8_const_table(&mut self, vals: &[u8]) -> String {
        if vals.is_empty() {
            return "null".to_string();
        }
        let id = self.id();
        let name = format!("@{}.gcnt_u8.{id}", self.fname);
        let elems: Vec<String> = vals.iter().map(|v| format!("i8 {v}")).collect();
        self.decl(format!(
            "{name} = private unnamed_addr constant [{} x i8] [{}]",
            vals.len(),
            elems.join(", ")
        ));
        name
    }

    pub(super) fn emit_gpu_count_flush(&mut self, b: &mut Body, flush: GpuCountFlush) {
        let s_ptr = self.u32_const_table(&flush.spec.steps);
        let v_ids: Vec<u32> = flush.spec.values.iter().map(|&(id, _)| id).collect();
        let v_cls: Vec<u8> = flush.spec.values.iter().map(|&(_, cl)| cl).collect();
        let v_ptr = self.u32_const_table(&v_ids);
        let vc_ptr = self.u8_const_table(&v_cls);
        let p_ptr = self.u32_const_table(&flush.spec.pairs);
        self.decl("declare void @osir_cuenta_gpu_vuelca(ptr, ptr, i64, ptr, ptr, i64, ptr, i64)".into());
        emit(
            b,
            format!(
                "call void @osir_cuenta_gpu_vuelca(ptr {}, ptr {s_ptr}, i64 {}, ptr {v_ptr}, ptr {vc_ptr}, i64 {}, ptr {p_ptr}, i64 {})",
                flush.buf,
                flush.spec.steps.len(),
                flush.spec.values.len(),
                flush.spec.pairs.len(),
            ),
        );
        if flush.heap {
            emit(b, format!("call void @free(ptr {})", flush.buf));
        }
    }

    /// ¿Se puede escribir este `par_for` para la GPU?
    pub(super) fn device_fits(&self, b: &Body, lp: &LoopParts) -> bool {
        let Some(func) = self.module.find_function(&self.fname).filter(|_| lp.kind == LoopKind::For) else { return false };
        let usa = count_var_uses(self.module, lp.body);
        let caps: Vec<_> = b.vals.iter()
            .filter(|(n, _)| usa.contains_key(*n) || lp.out_slice == Expr::Var((*n).clone()))
            .map(|(n, v)| (n.clone(), v.clone())).collect();
        let Ok(types) = capture_types(&caps) else { return false };
        let _cuda = crate::cuda::ptx_compiler().map(|_| metal::CudaGuard::new());
        metal::ranged_loop(self.module, func, metal::LoopKind::For, None, &lp.out_slice, &lp.idx_var, lp.body, &types, metal::Hilos::Carriles)
            .is_ok_and(|k| k.buffers.len() <= 30)
    }

    pub(super) fn device_dispatch(
        &mut self,
        b: &mut Body,
        lp: &LoopParts,
        caps: &[(String, V)],
        parts: Option<&str>,
        worker: &str,
        total: &str,
    ) -> LResult<Option<(String, Option<GpuCountFlush>)>> {
        let Some(func) = self.module.find_function(&self.fname) else {
            return Ok(None);
        };
        let kind = match lp.kind {
            LoopKind::Map => metal::LoopKind::Map,
            LoopKind::Compact { write: true } if !self.region_relaxed_float(lp.body) => metal::LoopKind::Compact,
            LoopKind::Compact { write: true } => {
                return Ok(se_queda(lp.body, || CpuReason::Other("it uses `reassoc` or `approx`, and the CPU and the GPU could keep different elements".into())));
            }
            LoopKind::For => metal::LoopKind::For,
            LoopKind::Reduce(op) => metal::LoopKind::Reduce {
                op,
                acc_ty: lp.acc_ty.clone().unwrap(),
                init: lp.init.clone().unwrap(),
            },
            _ => return Ok(None),
        };
        let types = match capture_types(caps) {
            Ok(t) => t,
            Err(name) => return Ok(se_queda(lp.body, || no_cabe(name))),
        };
        let input = lp.in_slice.as_ref().zip(lp.elem_var.as_ref());
        // Con un compilador a PTX instalado (Linux con GPU NVIDIA), el kernel es CUDA.
        let ptx = crate::cuda::ptx_compiler();
        let _cuda = ptx.map(|_| metal::CudaGuard::new());
        let has_count = metal::region_has_count(self.module, lp.body);
        // Repartir un `fold` de pocas vueltas entre 32 hilos deja casi todos parados. Si no se sabe hasta
        // la llamada cuántas son, van las dos formas y se elige ahí.
        let turns = if !has_count && ptx.is_none() && matches!(kind, metal::LoopKind::For) { self.fold_turns(b, lp.body) } else { None };
        let es_for = matches!(kind, metal::LoopKind::For);
        let suelto = |kind, reparto| metal::ranged_loop(self.module, func, kind, input, &lp.out_slice, &lp.idx_var, lp.body, &types, reparto);
        // Un producto con `mma(…)`: varias formas, todas con los mismos bits. La que va depende de las filas.
        let mut matrices: Vec<metal::Suelto> = Vec::new();
        let mut filas_n = None;
        if !has_count && ptx.is_none() && es_for && self.module.schedules.get(&func.name).is_some_and(|s| s.mma.is_some()) {
            matrices = metal::FORMAS.iter()
                .map_while(|f| suelto(metal::LoopKind::For, metal::Hilos::Tesela(*f)).ok())
                .collect();
            let iguales = matrices.windows(2).all(|p| p[0].buffers == p[1].buffers);
            filas_n = matrices.first().and_then(|k| k.fila.clone()).and_then(|n| self.valor_u64(b, &n));
            if matrices.len() != metal::FORMAS.len() || !iguales || filas_n.is_none() {
                matrices.clear();
            }
        }
        // Un producto por filas: los elementos que comparten pesos o entrada, en el mismo grupo de hilos.
        // La forma depende de si hay una, dos o más filas de entrada, y se elige en la llamada.
        let mut teselas = None;
        if matrices.is_empty() && !has_count && ptx.is_none() && es_for && !matches!(turns, Some(Turns::Few))
            && let (Ok(una), Ok(varias)) = (
                suelto(metal::LoopKind::For, metal::Hilos::Tesela(metal::Filas::Una)),
                suelto(metal::LoopKind::For, metal::Hilos::Tesela(metal::Filas::Varias)),
            )
            && una.buffers == varias.buffers
            && let Some(fila) = una.fila.as_ref().and_then(|n| self.valor_u64(b, n))
        {
            let opcional = |filas| suelto(metal::LoopKind::For, metal::Hilos::Tesela(filas))
                .ok().filter(|d| d.buffers == una.buffers);
            let estrecha = opcional(metal::Filas::Estrecha);
            let dos = opcional(metal::Filas::Dos);
            teselas = Some((una, estrecha, dos, varias, fila));
        }
        let turns = if matrices.is_empty() { turns } else { None };
        let otras = matrices.split_off(matrices.len().min(1));
        let few = has_count || turns.as_ref().is_some_and(|t| matches!(t, Turns::Few));
        let (metal::Suelto { src, buffers, lanes, .. }, varias) = match (matrices.pop(), teselas) {
            (Some(una), _) => (una, None),
            (None, Some((una, estrecha, dos, varias, fila))) => (una, Some((estrecha, dos, varias, fila))),
            (None, None) => match suelto(kind.clone(), if few { metal::Hilos::Solo } else { metal::Hilos::Carriles }) {
                Ok(k) => (k, None),
                Err(_) => {
                    let limites = || metal::ranged_limits(self.module, func, kind, input, &lp.out_slice, &lp.idx_var, lp.body, &types);
                    return Ok(se_queda(lp.body, || CpuReason::Limits(limites())));
                }
            },
        };
        let son = buffers.len() + usize::from(matches!(lp.kind, LoopKind::Compact { .. }));
        if son > 30 {
            return Ok(se_queda(lp.body, || muchos(son)));
        }
        let count = buffers.len();
        let whole = |name: &String| (lp.out_slice == Expr::Var(name.clone())).then_some(None);
        let Some((array, gcnt_flush)) = self.device_args(b, &buffers, input.is_some(), lp.acc_ty.as_ref(), &whole)? else {
            return Ok(se_queda(lp.body, sin_argumento));
        };
        let merge = match lp.kind {
            LoopKind::Reduce(op) => self.device_merge(op, lp.acc_ty.as_ref().unwrap(), worker)?,
            _ => "null".to_owned(),
        };
        drop(_cuda);
        let shader = match ptx {
            Some(compile) => match compile(&src) {
                Some(code) => {
                    let lanes = if lanes == 32 { crate::cuda::LANES_MARK } else { "" };
                    let tile = crate::cuda::tile_mark(&src);
                    self.cuda_blob(format!("{}{lanes}{tile}{code}", crate::cuda::PTX_MARK))
                }
                None => return Ok(se_queda(lp.body, sin_compilar)),
            },
            None => self.device_blob(src.as_bytes()),
        };
        let por_teselas = varias.is_some();
        let shader = match &filas_n {
            Some(n) if !otras.is_empty() => {
                // Con `n` a cero no hay salida que calcular.
                let (n1, filas) = (self.tmp("n"), self.tmp("filas"));
                self.decl("declare i64 @llvm.umax.i64(i64, i64)".into());
                emit(b, format!("{n1} = call i64 @llvm.umax.i64(i64 {n}, i64 1)"));
                emit(b, format!("{filas} = udiv i64 {total}, {n1}"));
                let formas: Vec<String> = otras.iter().map(|k| self.device_blob(k.src.as_bytes())).collect();
                let mut emitir_tabla = |tabla: &[(u32, u32, usize)]| {
                    let mut elegido = shader.clone();
                    for &(desde, de_pesos, forma) in tabla {
                        let (mut vale, sig) = (self.tmp("filas"), self.tmp("shader"));
                        let k = &formas[forma - 1];
                        emit(b, format!("{vale} = icmp uge i64 {filas}, {desde}"));
                        if de_pesos > 1 {
                            let (pesos, ambas) = (self.tmp("pesos"), self.tmp("ambas"));
                            emit(b, format!("{pesos} = icmp uge i64 {n}, {de_pesos}"));
                            emit(b, format!("{ambas} = and i1 {vale}, {pesos}"));
                            vale = ambas;
                        }
                        emit(b, format!("{sig} = select i1 {vale}, ptr {k}, ptr {elegido}"));
                        elegido = sig;
                    }
                    elegido
                };
                let cortas = std::env::var("OSIR_METAL_CORTAS").as_deref() != Ok("0");
                let tiene_nax = otras.iter().any(|k| k.src.contains("osir-metal4"));
                if cortas && tiene_nax {
                    // En Metal 3/M4 se mantiene `DESDE_CORTAS`; en Metal 4 NAX se usa `DESDE`
                    // para aprovechar las teselas anchas 32x64 y 64x64 desde 17 y 33 filas.
                    let elegido_cortas = emitir_tabla(&metal::DESDE_CORTAS);
                    let elegido_nax = emitir_tabla(&metal::DESDE);
                    self.decl("declare i64 @osir_rt_gpu_query(i32)".into());
                    let (nax_q, es_nax, elegido) = (self.tmp("nax_q"), self.tmp("es_nax"), self.tmp("shader"));
                    emit(b, format!("{nax_q} = call i64 @osir_rt_gpu_query(i32 8)"));
                    emit(b, format!("{es_nax} = icmp ne i64 {nax_q}, 0"));
                    emit(b, format!("{elegido} = select i1 {es_nax}, ptr {elegido_nax}, ptr {elegido_cortas}"));
                    elegido
                } else {
                    let tabla: &[(u32, u32, usize)] = if cortas { &metal::DESDE_CORTAS } else { &metal::DESDE };
                    emitir_tabla(tabla)
                }
            }
            _ => shader,
        };
        let shader = match varias {
            Some((estrecha, dos, varias, fila)) => {
                // Con muy pocas salidas, juntar cuatro por grupo SIMD deja núcleos ociosos.
                // Solo en el caso de una fila. Para las demás se elige debajo.
                let shader = if let Some(estrecha) = estrecha {
                    let corta = self.device_blob(estrecha.src.as_bytes());
                    let (pocas, una) = (self.tmp("pocas"), self.tmp("una"));
                    emit(b, format!("{pocas} = icmp ule i64 {total}, 128"));
                    emit(b, format!("{una} = select i1 {pocas}, ptr {corta}, ptr {shader}"));
                    una
                } else { shader };
                let mut varias = self.device_blob(varias.src.as_bytes());
                if let Some(dos) = dos {
                    let par = self.device_blob(dos.src.as_bytes());
                    let (resto, dos_filas, seleccion) = (self.tmp("resto"), self.tmp("dos_filas"), self.tmp("tesela"));
                    // Solo se usa cuando total > fila. Evita el posible desbordamiento de 2 * fila.
                    emit(b, format!("{resto} = sub i64 {total}, {fila}"));
                    emit(b, format!("{dos_filas} = icmp eq i64 {resto}, {fila}"));
                    emit(b, format!("{seleccion} = select i1 {dos_filas}, ptr {par}, ptr {varias}"));
                    varias = seleccion;
                }
                let (son, elegido) = (self.tmp("varias"), self.tmp("shader"));
                emit(b, format!("{son} = icmp ugt i64 {total}, {fila}"));
                emit(b, format!("{elegido} = select i1 {son}, ptr {varias}, ptr {shader}"));
                elegido
            }
            None => shader,
        };
        let shader = match &turns {
            Some(Turns::Unknown(counts)) if lanes == 32 => {
                let alone = metal::ranged_loop(self.module, func, metal::LoopKind::For, input, &lp.out_slice, &lp.idx_var, lp.body, &types, metal::Hilos::Solo)
                    .map_err(|e| self.err(e.message))?;
                debug_assert_eq!(alone.buffers.len(), buffers.len());
                let alone = self.device_blob(alone.src.as_bytes());
                let mut few = String::new();
                for n in counts {
                    let c = self.tmp("few");
                    emit(b, format!("{c} = icmp ule i64 {n}, {}", metal::FEW_TURNS));
                    few = if few.is_empty() { c } else {
                        let both = self.tmp("few");
                        emit(b, format!("{both} = and i1 {few}, {c}"));
                        both
                    };
                }
                let chosen = self.tmp("shader");
                emit(b, format!("{chosen} = select i1 {few}, ptr {alone}, ptr {shader}"));
                chosen
            }
            _ => shader,
        };
        let (model, bytes) = match dot_inputs(self.module, lp, &buffers, &types)
            .or_else(|| neural_model(self.module, lp, &buffers, &types))
        {
            Some(data) => (self.device_blob(&data), data.len()),
            None => ("null".to_string(), 0),
        };
        self.decl(LOOP.into());
        let partials = parts.unwrap_or("null");
        // Dos llamadas con igual número de filas y distinto ancho del fold
        // pueden tener repartos óptimos muy diferentes.
        let width = self
            .module
            .region(lp.body)
            .nodes
            .iter()
            .find_map(|&node| match &self.module.node(node).kind {
                NodeKind::Fold { end: Expr::Var(v), .. } => match b.vals.get(v) {
                    Some(V::S(r, ty)) if *ty == TypeExpr::u64_wrap() => Some(r.clone()),
                    _ => None,
                },
                NodeKind::Fold {
                    end: Expr::Lit(Literal::UInt(n), _),
                    ..
                } => Some(n.to_string()),
                _ => None,
            })
            .unwrap_or_else(|| "0".into());
        let min = if self.region_has_fold(lp.body) { 4096 } else { 262144 };
        if metal::divides_in_software(&src) { self.chosen.push(Strategy::NarrowDivision); }
        if turns.is_some() { self.chosen.push(Strategy::ShortFolds); }
        if por_teselas { self.chosen.push(Strategy::GpuTiles); }
        if !otras.is_empty() { self.chosen.push(Strategy::GpuMatrices); }
        va(lp.body);
        Ok(Some((
            format!(
                "ptr {array}, i64 {count}, ptr {shader}, ptr {partials}, ptr {merge}, ptr {model}, i64 {bytes}, i64 {min}, i64 {width}"
            ),
            gcnt_flush,
        )))
    }

    /// La tabla de argumentos de un kernel, en la pila. `out` da las salidas del bucle.
    /// `None` si alguno no puede ir.
    fn device_args(
        &mut self,
        b: &mut Body,
        buffers: &[MetalBuffer],
        input: bool,
        partial: Option<&TypeExpr>,
        out: &dyn Fn(&String) -> Option<Salida>,
    ) -> LResult<Option<(String, Option<GpuCountFlush>)>> {
        let count = buffers.len();
        let mut args = Vec::new();
        let mut gcnt_flush = None;
        for (i, buf) in buffers.iter().enumerate() {
            let mut addr = "null".to_owned();
            let mut dynamic = None;
            let mut len = "0".to_owned();
            let (kind, size) = match buf {
                MetalBuffer::Slice { name, write } => {
                    let Some(V::Slice(s)) = b.vals.get(name) else {
                        return Ok(None);
                    };
                    if matches!(s.mem, Mem::Fe3 { .. }) { return Ok(None); }
                    let out = out(name);
                    if !write && out.is_some() {
                        return Ok(None);
                    }
                    addr = s.mem.ptrs()[0].clone();
                    len = s.len.clone();
                    if *write && let Some(Some((rows, bytes))) = &out {
                        len.clone_from(rows);
                        dynamic = Some(bytes.clone());
                    }
                    let size = match &s.elem {
                        TypeExpr::Named(n) => match c_layout(self.module, n) {
                            Some((sz, _)) => sz,
                            None => return Ok(None),
                        },
                        t => mem_ty(t).map_or(0, mem_bytes),
                    };
                    (
                        if *write {
                            2
                        } else if i == 0 && input {
                            1
                        } else {
                            0
                        },
                        size,
                    )
                }
                MetalBuffer::CodecPart { name, index } => {
                    let Some(V::Slice(s)) = b.vals.get(name) else { return Ok(None) };
                    let Mem::Fe3 { parts, .. } = &s.mem else { return Ok(None) };
                    let part = osir_core::codec_parts("float_exp3").unwrap()[*index];
                    addr = parts[*index].clone();
                    len = format!("%{name}.{}_len", part.name);
                    (0, mem_bytes(mem_ty(&TypeExpr::Int { signed: false, width: part.width, sem: IntSem::Wrap }).unwrap()))
                }
                MetalBuffer::Count => (3, 4),
                MetalBuffer::Trap => (5, 4),
                MetalBuffer::GpuCounts(spec) => {
                    let slots = spec.total_slots().max(1);
                    let gbuf = self.tmp("gcnt");
                    let heap = slots > 4096;
                    if heap {
                        self.decl("declare ptr @malloc(i64)".into());
                        self.decl("declare void @free(ptr)".into());
                        emit(b, format!("{gbuf} = call ptr @malloc(i64 {})", slots * 4));
                    } else {
                        let _ = writeln!(b.entry_allocas, "  {gbuf} = alloca [{slots} x i32], align 4");
                    }
                    self.decl("declare void @osir_cuenta_gpu_inicia(ptr, i64, i64, i64)".into());
                    emit(
                        b,
                        format!(
                            "call void @osir_cuenta_gpu_inicia(ptr {gbuf}, i64 {}, i64 {}, i64 {})",
                            spec.steps.len(),
                            spec.values.len(),
                            spec.pairs.len(),
                        ),
                    );
                    addr = gbuf.clone();
                    len = slots.to_string();
                    gcnt_flush = Some(GpuCountFlush { buf: gbuf, heap, spec: spec.clone() });
                    (7, 4)
                }
                MetalBuffer::Partial => (6, mem_ty(partial.unwrap()).map_or(0, mem_bytes)),
                MetalBuffer::Capture(name) | MetalBuffer::Len(name) | MetalBuffer::EscapeLast(name) => {
                    let (mut value, lt) = match (buf, b.vals.get(name)) {
                        (MetalBuffer::Capture(_), Some(V::S(r, ty))) => (r.clone(), self.lty(ty)?),
                        (MetalBuffer::EscapeLast(_), Some(V::Slice(s))) => {
                            let Mem::Fe3 { esc_last, .. } = &s.mem else { return Ok(None) };
                            (esc_last.clone(), "i64")
                        }
                        (MetalBuffer::Len(_), Some(V::Slice(s))) => (s.len.clone(), "i64"),
                        _ => return Ok(None),
                    };
                    let lt = if lt == "i1" {
                        let tmp = self.tmp("cap");
                        emit(b, format!("{tmp} = zext i1 {value} to i8"));
                        value = tmp;
                        "i8"
                    } else {
                        lt
                    };
                    addr = self.tmp("capture");
                    let _ = writeln!(b.entry_allocas, "  {addr} = alloca {lt}");
                    emit(b, format!("store {lt} {value}, ptr {addr}"));
                    (4, mem_bytes(lt))
                }
                _ => return Ok(None),
            };
            if size == 0 || size > u32::MAX as u64 {
                return Ok(None);
            }
            args.push([
                format!("ptr {addr}"),
                format!("i64 {len}"),
                format!("i32 {kind}"),
                format!("i32 {}", dynamic.unwrap_or_else(|| size.to_string())),
            ]);
        }
        let array = self.tmp("buffers");
        let _ = writeln!(b.entry_allocas, "  {array} = alloca [{count} x {ARG}]");
        for (i, arg) in args.iter().enumerate() {
            for (j, val) in arg.iter().enumerate() {
                let ptr = self.tmp("arg");
                emit(
                    b,
                    format!("{ptr} = getelementptr inbounds {ARG}, ptr {array}, i64 {i}, i32 {j}"),
                );
                emit(b, format!("store {val}, ptr {ptr}"));
            }
        }
        Ok(Some((array, gcnt_flush)))
    }

    /// `par_blocks`: solo dentro de un lote. Fuera, el reparto entre la GPU y la CPU repite en la CPU lo que falle
    /// en la GPU, y aquí la GPU ya habría escrito encima de lo que se vuelve a leer.
    pub(super) fn device_blocks(&mut self, b: &mut Body, bl: &Blocks, caps: &[(String, V)], total: &str) -> LResult<Option<(String, Option<GpuCountFlush>)>> {
        let Some(func) = self.module.find_function(&self.fname) else { return Ok(None) };
        let types = match capture_types(caps) {
            Ok(t) => t,
            Err(name) => return Ok(se_queda(bl.body, || no_cabe(name))),
        };
        let ptx = crate::cuda::ptx_compiler();
        let cuda = ptx.map(|_| metal::CudaGuard::new());
        let bucle = metal::Bucle { count: &bl.count, outs: &bl.outs, idx_var: &bl.idx_var, body: bl.body };
        let Ok(metal::Suelto { src, buffers, .. }) = metal::block_loop(self.module, func, &bucle, &types) else {
            return Ok(se_queda(bl.body, || CpuReason::Limits(metal::block_limits(self.module, func, &bucle, &types))));
        };
        drop(cuda);
        if buffers.len() > 30 {
            return Ok(se_queda(bl.body, || muchos(buffers.len())));
        }
        // Bytes de cada bloque, que tienen que caber en el campo de 32 bits.
        let mut sizes = HashMap::new();
        let mut fits = "true".to_string();
        for o in &bl.outs {
            let (Expr::Var(name), sv) = (&o.slice, self.slice_of(b, &o.slice)?) else { return Ok(None) };
            let Some(each) = (match &sv.elem {
                TypeExpr::Named(n) => c_layout(self.module, n).map(|(size, _)| size),
                t => mem_ty(t).map(mem_bytes),
            }) else {
                return Ok(se_queda(bl.body, sin_argumento));
            };
            let w = self.index_reg(b, &o.size)?;
            let (less, ok, all, bytes, size) = (self.tmp("bkless"), self.tmp("bkok"), self.tmp("bkok"), self.tmp("bkbytes"), self.tmp("bksize"));
            emit(b, format!("{less} = sub i64 {w}, 1"));
            emit(b, format!("{ok} = icmp ult i64 {less}, {}", i32::MAX as u64 / each.max(1)));
            emit(b, format!("{all} = and i1 {fits}, {ok}"));
            emit(b, format!("{bytes} = mul i64 {w}, {each}"));
            emit(b, format!("{size} = trunc i64 {bytes} to i32"));
            fits = all;
            sizes.insert(name.clone(), (total.to_string(), size));
        }
        let blocks = |name: &String| sizes.get(name).cloned().map(Some);
        let Some((array, gcnt_flush)) = self.device_args(b, &buffers, false, None, &blocks)? else {
            return Ok(se_queda(bl.body, sin_argumento));
        };
        let shader = match ptx {
            Some(compile) => match compile(&src) {
                Some(code) => self.cuda_blob(format!("{}{}{code}", crate::cuda::PTX_MARK, crate::cuda::LANES_MARK)),
                None => return Ok(se_queda(bl.body, sin_compilar)),
            },
            None => self.device_blob(src.as_bytes()),
        };
        let chosen = self.tmp("shader");
        emit(b, format!("{chosen} = select i1 {fits}, ptr {shader}, ptr null"));
        self.decl(LOOP.into());
        va(bl.body);
        // `bytes` 4: fuera de un lote, en la CPU (`BLOQUES` en el runtime).
        Ok(Some((
            format!("ptr {array}, i64 {}, ptr {chosen}, ptr null, ptr null, ptr null, i64 4, i64 {}, i64 0", buffers.len(), i64::MAX),
            gcnt_flush,
        )))
    }
}

// Subconjunto de Core ML NeuralNetwork (specificationVersion=4). Los campos
// protobuf son de Model.proto, FeatureTypes.proto y NeuralNetwork.proto.
// No se requiere un compilador de modelos externo.
fn varint(bytes: &mut Vec<u8>, mut n: usize) {
    while n >= 128 {
        bytes.push(n as u8 | 128);
        n >>= 7;
    }
    bytes.push(n as u8);
}
fn field(dst: &mut Vec<u8>, tag: usize, data: &[u8]) {
    varint(dst, tag * 8 + 2);
    varint(dst, data.len());
    dst.extend(data);
}
fn feature(desc: &mut Vec<u8>, tag: usize, name: &str) {
    // Tensor FLOAT32 [1,1,256,256].
    let mut array = Vec::new();
    field(&mut array, 1, &[1, 1, 128, 2, 128, 2]);
    array.push(16);
    varint(&mut array, 65568);
    let mut ty = Vec::new();
    field(&mut ty, 5, &array);
    let mut f = Vec::new();
    field(&mut f, 1, name.as_bytes());
    field(&mut f, 3, &ty);
    field(desc, tag, &f);
}

fn constant_layer(net: &mut Vec<u8>, name: &str, value: f32) {
    let mut weight = Vec::new();
    field(&mut weight, 1, &value.to_le_bytes());
    let mut data = Vec::new();
    field(&mut data, 1, &[1, 1, 1, 1]);
    field(&mut data, 2, &weight);
    let mut layer = Vec::new();
    field(&mut layer, 1, name.as_bytes());
    field(&mut layer, 3, name.as_bytes());
    field(&mut layer, 1070, &data); // loadConstantND
    field(net, 1, &layer);
}

fn neural_model(
    m: &Module,
    lp: &LoopParts,
    buffers: &[MetalBuffer],
    types: &HashMap<String, TypeExpr>,
) -> Option<Vec<u8>> {
    let reg = m.region(lp.body);
    let Terminator::Yield(ys) = &reg.term else { return None };
    let Expr::Var(result) = &ys.first()?.1 else { return None };
    if ys.iter().any(|(_, v)| v != &ys[0].1) {
        return None;
    }
    let f32_ty = |ty: &TypeExpr| {
        matches!(
            ty,
            TypeExpr::Float {
                width: FloatWidth::F32,
                ..
            }
        )
    };
    if lp.acc_ty.as_ref().is_some_and(|t| !f32_ty(t)) {
        return None;
    }
    let mut vars = HashMap::new();
    let mut slices = HashMap::new();
    let mut desc = Vec::new();
    let mut vector = false;
    for (i, buf) in buffers.iter().enumerate() {
        let key = format!("b{i}");
        match buf {
            MetalBuffer::Slice { name, write } => {
                let TypeExpr::Slice { elem, .. } = types.get(name)? else {
                    return None;
                };
                if !f32_ty(elem) {
                    return None;
                }
                if *write {
                    continue;
                }
                vector = true;
                if i == 0 && lp.in_slice.is_some() {
                    vars.insert(lp.elem_var.clone()?, key.clone());
                } else {
                    slices.insert(name.clone(), key.clone());
                }
            }
            MetalBuffer::Capture(name) if f32_ty(types.get(name)?) => {
                vars.insert(name.clone(), key.clone());
            }
            MetalBuffer::Capture(_) => return None,
            _ => continue,
        }
        feature(&mut desc, 1, &key);
    }
    if !vector || reg.nodes.is_empty() {
        return None;
    }
    let mut net = Vec::new();
    for (j, &id) in reg.nodes.iter().enumerate() {
        let node = m.node(id);
        if let NodeKind::Const {
            lit: Literal::Float(value),
            ty,
        } = &node.kind
        {
            let [v] = node.bindings.as_slice() else { return None };
            if !f32_ty(ty) || v == result || !value.is_finite() {
                return None;
            }
            let key = format!("c{j}");
            constant_layer(&mut net, &key, *value as f32);
            vars.insert(v.clone(), key);
            continue;
        }
        let NodeKind::PrimOp {
            name,
            args,
            sem: Some(OpSem::Float(FloatSem::Reassoc { .. } | FloatSem::Approx { .. })),
        } = &node.kind
        else {
            return None;
        };
        let op = match name.as_str() {
            "f32.add" => 880,
            "f32.mul" => 900,
            "f32.sub" => 905,
            _ => return None,
        };
        let [v] = node.bindings.as_slice() else { return None };
        if args.len() != 2 || (v == result) != (j + 1 == reg.nodes.len()) {
            return None;
        }
        let out = if v == result { "scores".into() } else { format!("v{j}") };
        let mut layer = Vec::new();
        field(&mut layer, 1, format!("op{j}").as_bytes());
        for (i, arg) in args.iter().enumerate() {
            let key;
            let from = match arg {
                Expr::Lit(Literal::Float(value), _) if value.is_finite() => {
                    key = format!("c{j}_{i}");
                    constant_layer(&mut net, &key, *value as f32);
                    &key
                }
                Expr::Var(x) => vars.get(x)?,
                Expr::Index(s, idx) if **idx == Expr::Var(lp.idx_var.clone()) => {
                    let Expr::Var(x) = &**s else { return None };
                    slices.get(x)?
                }
                _ => return None,
            };
            field(&mut layer, 2, from.as_bytes());
        }
        field(&mut layer, 3, out.as_bytes());
        field(&mut layer, op, &[]);
        field(&mut net, 1, &layer);
        vars.insert(v.clone(), out);
    }
    feature(&mut desc, 10, "scores");
    net.extend([40, 1, 48, 1]); // EXACT_ARRAY_MAPPING, RANK4_IMAGE_MAPPING
    let mut model = vec![8, 4];
    field(&mut model, 2, &desc);
    field(&mut model, 500, &net);
    Some(model)
}

// Reconocer la expresión completa, no solo la forma del tensor. El runtime
// comprueba las longitudes antes de pasar las filas al modelo de producto.
fn dot_inputs(
    m: &Module,
    lp: &LoopParts,
    buffers: &[MetalBuffer],
    types: &HashMap<String, TypeExpr>,
) -> Option<Vec<u8>> {
    if lp.kind != LoopKind::For {
        return None;
    }
    let outer = m.region(lp.body);
    let [base, fold] = outer.nodes.as_slice() else {
        return None;
    };
    let (base, fold) = (m.node(*base), m.node(*fold));
    let NodeKind::Fold {
        op: ReduceOp::Add,
        acc_ty:
            TypeExpr::Float {
                width: FloatWidth::F32,
                sem: FloatSem::Reassoc { .. },
            },
        start: Expr::Lit(Literal::UInt(0), _),
        end: Expr::Var(dim),
        init: Expr::Lit(Literal::Float(zero), _),
        idx_var,
        body,
        ..
    } = &fold.kind
    else {
        return None;
    };
    if *zero != 0.0 || types.get(dim)? != &TypeExpr::u64_wrap() {
        return None;
    }
    let var = |name: &String| Expr::Var(name.clone());
    let wraps = |node: &Node, op: &str, x: &String, y: &String| {
        matches!(&node.kind,
        NodeKind::PrimOp{name,sem:Some(OpSem::Int(IntSem::Wrap)),args} if name==op && args==&[var(x),var(y)])
    };
    let inner = m.region(*body);
    let [index, mul] = inner.nodes.as_slice() else {
        return None;
    };
    let (index, mul) = (m.node(*index), m.node(*mul));
    let yields = |term: &Terminator, v: &String| matches!(term,Terminator::Yield(ys) if matches!(ys.as_slice(),[(_,Expr::Var(x))] if x==v));
    if !wraps(base, "u64.mul", &lp.idx_var, dim)
        || !wraps(index, "u64.add", base.bindings.first()?, idx_var)
        || !yields(&inner.term, mul.bindings.first()?)
        || !yields(&outer.term, fold.bindings.first()?)
    {
        return None;
    }
    let NodeKind::PrimOp {
        name,
        sem: Some(OpSem::Float(FloatSem::Reassoc { .. })),
        args,
    } = &mul.kind
    else {
        return None;
    };
    if name != "f32.mul" {
        return None;
    }
    let [Expr::Index(q, i), Expr::Index(db, j)] = args.as_slice() else {
        return None;
    };
    if **i != var(idx_var) || **j != var(index.bindings.first()?) {
        return None;
    }
    let input = |expr: &Expr| {
        let Expr::Var(v) = expr else { return None };
        if !matches!(types.get(v)?,TypeExpr::Slice{elem,..} if matches!(**elem,TypeExpr::Float{width:FloatWidth::F32,..}))
        {
            return None;
        }
        buffers
            .iter()
            .position(|b| matches!(b,MetalBuffer::Slice{name,write:false} if name==v))
    };
    let d = buffers
        .iter()
        .position(|b| matches!(b,MetalBuffer::Capture(v) if v==dim))?;
    Some(vec![input(q)? as u8, input(db)? as u8, d as u8])
}
