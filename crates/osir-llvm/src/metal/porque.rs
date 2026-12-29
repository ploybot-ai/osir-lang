//! Cómo va en la GPU de Apple cada `par_for` de una función con `mma(…)`, para `osirc plan`.
//!
//! Como con los límites de la GPU ([`super::limites`]), no hay otra lista de condiciones que mantener al día: se intenta escribir
//! cada forma igual que al compilar una biblioteca, y quien renuncia dice por qué.
use super::*;
use osir_core::MmaPolicy;

pub(super) const NO_CABE: &str = "hay una operación que no cabe en una tesela (una rama, una escritura, una llamada)";
pub(super) const LARGO: &str = "dentro del `fold` hay otro de más de 8 vueltas, o que no se sabe al compilar cuántas da";
pub(super) const SIN_FOLD: &str = "no tiene ningún `fold`";
pub(super) const VARIOS_FOLD: &str = "tiene más de un `fold`";
pub(super) const SIN_FILAS: &str = "el índice de la salida no se parte en fila `e / n` y columna `e % n` con el mismo `n` de fuera del bucle";
pub(super) const NO_ES_SUMA: &str = "el `fold` no es una suma en `f32` desde la vuelta 0";
pub(super) const NO_ES_PRODUCTO: &str = "lo que suma el `fold` no es un `f32.mul`";
pub(super) const SUBNORMALES: &str = "no se puede comprobar en la tesela que ningún paso dé un subnormal, que esta GPU toma por cero";
pub(super) const N_CALCULADO: &str = "el número de columnas de la salida no está escrito ni es un argumento del bucle";
pub(super) const EXACTA: &str = "la suma o el producto son exactos (`ieee754`): sin `reassoc` o `approx` no se puede cambiar su orden";

/// Por qué un bucle no tiene la forma que se le pide.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Motivo {
    pub que: &'static str,
    /// Dónde, si es por una operación.
    pub nodo: Option<NodeId>,
}

impl Motivo {
    pub(super) fn suelto(que: &'static str) -> Motivo {
        Motivo { que, nodo: None }
    }

    /// Si no se sabe dónde, en `nodo`.
    pub(super) fn o_en(self, nodo: NodeId) -> Motivo {
        Motivo { nodo: self.nodo.or(Some(nodo)), ..self }
    }
}

impl FnLowerer<'_> {
    /// Guarda el motivo para quien lo pregunte y sigue sin él.
    pub(super) fn o_motivo<T>(&self, r: Result<T, Motivo>) -> Option<T> {
        r.map_err(|m| self.out.motivo.set(Some(m))).ok()
    }
}

/// Lo que se prueba con `mma(…)`, por orden: vale la primera lista en la que salen todas las formas.
pub(crate) fn intentos(politica: Option<&MmaPolicy>) -> &'static [&'static [Filas]] {
    match politica {
        Some(MmaPolicy::Blocks) => &[&[Filas::Bloques], &[Filas::Ventana]],
        Some(MmaPolicy::Auto | MmaPolicy::Shapes(_)) => &[&FORMAS],
        None => &[],
    }
}

/// Con cuántos buffers se puede lanzar un bucle suelto.
pub(crate) const BUFFERS: usize = 30;

/// Una forma que no vale: cuál, por qué y dónde.
type No = (&'static str, String, Option<Span>);

/// Un `par_for` y cómo va.
pub(crate) struct Bucle {
    salida: String,
    at: Span,
    va: Result<&'static str, Vec<No>>,
}

impl Bucle {
    pub(super) fn mira(m: &Module, func: &FnDecl, nid: NodeId, out: &Expr, idx: &str, body: RegionId, types: &HashMap<String, TypeExpr>) -> Bucle {
        let politica = m.schedules.get(&func.name).and_then(|s| s.mma.as_ref());
        let mut no = Vec::new();
        let va = intentos(politica).iter().find_map(|formas| {
            let (como, si) = match formas[0] {
                Filas::Bloques => ("como producto", "teselas de 32 x 32 en registros"),
                Filas::Ventana => ("como ventana por canal", "una ventana por canal, 4 x 8 píxeles por hilo"),
                _ => ("como producto", "matrices de 8 x 8, con la forma según las filas de cada llamada"),
            };
            match todas(m, func, formas, out, idx, body, types) {
                Ok(()) => Some(si),
                Err((que, at)) => {
                    no.push((como, que, at));
                    None
                }
            }
        });
        let salida = if let Expr::Var(v) = out { v.clone() } else { String::new() };
        Bucle { salida, at: m.node(nid).span, va: va.ok_or(no) }
    }
}

/// Si salen todas las formas, con los mismos argumentos y sin pasar de los que caben.
fn todas(
    m: &Module, func: &FnDecl, formas: &[Filas], out: &Expr, idx: &str, body: RegionId, types: &HashMap<String, TypeExpr>,
) -> Result<(), (String, Option<Span>)> {
    let mut buffers: Option<Vec<MetalBuffer>> = None;
    for forma in formas {
        let (k, motivo) = ranged_o_motivo(m, func, LoopKind::For, None, out, idx, body, types, Hilos::Tesela(*forma));
        let Ok(k) = k else {
            if let Some(Motivo { que, nodo }) = motivo {
                return Err((que.into(), nodo.map(|n| m.node(n).span)));
            }
            // Tiene la forma, pero no se puede escribir: por lo que la GPU no admite de ninguna manera, o por algo de la tesela.
            let limite = ranged_limits(m, func, LoopKind::For, None, out, idx, body, types).into_iter().next();
            return Err(limite.map_or(("tiene la forma, pero el generador no sabe escribir su tesela".into(), None), |l| {
                (format!("la GPU no lo admite: {}", l.error.message), l.error.at)
            }));
        };
        if k.buffers.len() > BUFFERS {
            return Err((format!("necesita {} argumentos y caben {BUFFERS}", k.buffers.len()), None));
        }
        if buffers.get_or_insert_with(|| k.buffers.clone()) != &k.buffers {
            return Err(("sus formas no llevan los mismos argumentos".into(), None));
        }
    }
    Ok(())
}

/// Los `par_for` de una función con `mma(…)`, por orden.
pub(crate) fn bucles(m: &Module, func: &FnDecl) -> Vec<Bucle> {
    let mut mo = MetalOut { ranged: true, limites: Some(Default::default()), explica: Some(Default::default()), ..Default::default() };
    // Lo que la GPU no admita del resto de la función no dice nada de estos bucles.
    let _ = emit_generic_metal_kernels(m, func, 256, &mut mo);
    mo.explica.take().unwrap_or_default().into_inner()
}

/// El texto de una función. `sitio` dice dónde está una operación.
pub(crate) fn texto(politica: &MmaPolicy, bucles: &[Bucle], sitio: impl Fn(Span) -> Option<String>) -> String {
    let pide = match politica {
        MmaPolicy::Blocks => "mma(blocks)",
        MmaPolicy::Auto => "mma(auto)",
        MmaPolicy::Shapes(_) => "mma(…)",
    };
    if bucles.is_empty() {
        return "#   no: la función no tiene ningún `par_for`\n".into();
    }
    let en = |at: Option<Span>| at.and_then(&sitio).map_or(String::new(), |s| format!(" ({s})"));
    let mut out = String::new();
    for b in bucles {
        let _ = write!(out, "#   bucle que escribe {}{}: ", b.salida, en(Some(b.at)));
        match &b.va {
            Ok(forma) => {
                let _ = writeln!(out, "sí, {forma}");
            }
            Err(no) if no.iter().all(|(_, que, at)| (que, at) == (&no[0].1, &no[0].2)) => {
                let _ = writeln!(out, "no, va como sin {pide}: {}{}", no[0].1, en(no[0].2));
            }
            Err(no) => {
                let _ = writeln!(out, "no, va como sin {pide}");
                for (como, que, at) in no {
                    let _ = writeln!(out, "#     {como}: {que}{}", en(*at));
                }
            }
        }
    }
    out
}
