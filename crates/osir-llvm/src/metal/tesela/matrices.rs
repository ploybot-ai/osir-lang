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
    (5, 512, 4),
    (9, 512, 5),
    (17, 512, 6),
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

/// Nombres MSL ya resueltos de un producto Q4F (`llm_linear_q4f_m`).
struct Q4fInfo {
    qw: String,
    qw_len: String,
    zp: String,
    zp_len: String,
    sc: String,
    sc_len: String,
    x: String,
    x_len: String,
    n: String,
    k: String,
    nw: String,
    ng: String,
}

fn def_de<'a>(m: &'a Module, nodes: &'a [NodeId], name: &str) -> Option<&'a NodeKind> {
    nodes.iter().find_map(|nid| {
        let node = m.node(*nid);
        matches!(node.bindings.as_slice(), [b] if b == name).then_some(&node.kind)
    })
}

fn quita_cast<'a>(m: &'a Module, nodes: &'a [NodeId], mut e: &'a Expr, pred: impl Fn(&TypeExpr) -> bool) -> &'a Expr {
    while let Expr::Var(v) = e {
        if let Some(NodeKind::Cast { target_ty, value }) = def_de(m, nodes, v)
            && pred(target_ty)
        {
            e = value;
        } else {
            break;
        }
    }
    e
}

/// Nombres MSL ya resueltos de un producto BF16 (`llm_linear_bf16_m`).
struct Bf16Info {
    w: String,
    w_len: String,
    x: String,
    x_len: String,
    n: String,
    k: String,
}

fn es_u16_ty(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Int { signed: false, width: IntWidth::W16, .. })
}

fn es_u32_ty(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Int { signed: false, width: IntWidth::W32, .. })
}

fn es_u64_ty(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })
}

fn es_f16_ty(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Float { width: FloatWidth::F16, .. })
}

fn es_f32_no_ieee(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { .. } | FloatSem::Approx { .. } })
}

fn es_lit_uint(e: &Expr, val: u64) -> bool {
    matches!(e, Expr::Lit(Literal::UInt(v), _) if *v == val)
}

fn es_slice_de(types: &HashMap<String, TypeExpr>, name: &str, pred: impl Fn(&TypeExpr) -> bool) -> bool {
    matches!(types.get(name), Some(TypeExpr::Slice { elem, .. }) if pred(elem))
}

fn prim_bin<'a>(m: &'a Module, nodes: &'a [NodeId], e: &'a Expr, op: &str, no_ieee: bool) -> Option<(&'a Expr, &'a Expr)> {
    let Expr::Var(v) = e else { return None };
    let NodeKind::PrimOp { name, sem, args } = def_de(m, nodes, v)? else { return None };
    if name != op || args.len() != 2 {
        return None;
    }
    if no_ieee && !matches!(sem, Some(OpSem::Float(s)) if *s != FloatSem::Ieee754) {
        return None;
    }
    Some((&args[0], &args[1]))
}

fn mul_o_por_cap<'a>(m: &'a Module, antes: &'a [NodeId], e: &'a Expr, fila_var: &str) -> Option<&'a str> {
    let (a, b) = prim_bin(m, antes, e, "u32.mul", false)?;
    match (a, b) {
        (Expr::Var(va), Expr::Var(vb)) if va == fila_var => Some(vb.as_str()),
        (Expr::Var(va), Expr::Var(vb)) if vb == fila_var => Some(va.as_str()),
        _ => None,
    }
}

fn busca_q_nibble<'a>(
    m: &'a Module,
    fold_nodes: &'a [NodeId],
    antes: &'a [NodeId],
    e: &'a Expr,
    p_var: &str,
    o_var: &str,
    types: &HashMap<String, TypeExpr>,
) -> Option<(&'a str, &'a str)> {
    let Expr::Var(v_qf) = e else { return None };
    let NodeKind::Cast { target_ty, value: q_expr } = def_de(m, fold_nodes, v_qf)? else { return None };
    if !is_f32(target_ty) {
        return None;
    }
    let (qa, qb) = prim_bin(m, fold_nodes, q_expr, "u32.and", false)?;
    let vs = if es_lit_uint(qb, 15) { qa } else if es_lit_uint(qa, 15) { qb } else { return None };
    let (v_expr, sh_expr) = prim_bin(m, fold_nodes, vs, "u32.shr", false)?;
    let (n4_expr, sh_lit) = prim_bin(m, fold_nodes, sh_expr, "u32.shl", false)?;
    if !es_lit_uint(sh_lit, 2) {
        return None;
    }
    let (na, nb) = prim_bin(m, fold_nodes, n4_expr, "u32.and", false)?;
    let p_ok = (matches!(na, Expr::Var(v) if v == p_var) && es_lit_uint(nb, 7))
        || (matches!(nb, Expr::Var(v) if v == p_var) && es_lit_uint(na, 7));
    if !p_ok {
        return None;
    }
    let Expr::Index(qw_base, wi64_expr) = quita_cast(m, fold_nodes, v_expr, es_u32_ty) else { return None };
    let Expr::Var(qw_var) = qw_base.as_ref() else { return None };
    if !es_slice_de(types, qw_var, es_u32_ty) {
        return None;
    }
    let wi_expr = quita_cast(m, fold_nodes, wi64_expr, es_u64_ty);
    let (wa, wb) = prim_bin(m, fold_nodes, wi_expr, "u32.add", false)?;
    let (wb_expr, j_expr) = match (prim_bin(m, fold_nodes, wb, "u32.shr", false), prim_bin(m, fold_nodes, wa, "u32.shr", false)) {
        (Some(_), _) => (wa, wb),
        (_, Some(_)) => (wb, wa),
        _ => return None,
    };
    let (jp, jlit) = prim_bin(m, fold_nodes, j_expr, "u32.shr", false)?;
    if !matches!(jp, Expr::Var(v) if v == p_var) || !es_lit_uint(jlit, 3) {
        return None;
    }
    let nw_var = mul_o_por_cap(m, antes, wb_expr, o_var)?;
    Some((qw_var.as_str(), nw_var))
}

fn busca_grupo_f16<'a>(
    m: &'a Module,
    fold_nodes: &'a [NodeId],
    antes: &'a [NodeId],
    e: &'a Expr,
    p_var: &str,
    o_var: &str,
    types: &HashMap<String, TypeExpr>,
) -> Option<(&'a str, &'a str)> {
    let Expr::Var(v_f) = e else { return None };
    let NodeKind::Cast { target_ty, value: h_expr } = def_de(m, fold_nodes, v_f)? else { return None };
    if !is_f32(target_ty) {
        return None;
    }
    let Expr::Index(sl_base, gi64_expr) = quita_cast(m, fold_nodes, h_expr, es_f16_ty) else { return None };
    let Expr::Var(sl_var) = sl_base.as_ref() else { return None };
    if !es_slice_de(types, sl_var, es_f16_ty) {
        return None;
    }
    let gi_expr = quita_cast(m, fold_nodes, gi64_expr, es_u64_ty);
    let (ga, gb) = prim_bin(m, fold_nodes, gi_expr, "u32.add", false)?;
    let (gb_expr, g_expr) = match (prim_bin(m, fold_nodes, gb, "u32.shr", false), prim_bin(m, fold_nodes, ga, "u32.shr", false)) {
        (Some(_), _) => (ga, gb),
        (_, Some(_)) => (gb, ga),
        _ => return None,
    };
    let (gp, glit) = prim_bin(m, fold_nodes, g_expr, "u32.shr", false)?;
    if !matches!(gp, Expr::Var(v) if v == p_var) || !es_lit_uint(glit, 8) {
        return None;
    }
    let ng_var = mul_o_por_cap(m, antes, gb_expr, o_var)?;
    Some((sl_var.as_str(), ng_var))
}

/// Reconoce estructuralmente un producto Q4F (`(q + z) * s * x`) y devuelve sus nombres MSL reales.
/// La ruta rápida Metal 4 NAX redondea las activaciones `f32` a `half` (controlada por `OSIR_METAL_NAX`
/// y validada empíricamente frente a Metal 3), por lo que solo se emite para `f32` no-IEEE (`reassoc`/`approx`).
/// En las variantes `matmul2d` (`64x64`, `32x64`, `16x32` y `8x32`), las activaciones subnormales/minúsculas
/// (`|x| < 2^-24`) se truncan intencionalmente a `0.0h`; solo el desbordamiento (`|x| > 65504`), `Inf` y `NaN`
/// activan el respaldo escalar.
#[allow(clippy::too_many_arguments)]
fn detectar_q4f(
    m: &Module,
    f: &Forma,
    p: &Producto,
    body: RegionId,
    out_ty: &TypeExpr,
    types: &HashMap<String, TypeExpr>,
    k: &KernelBuilder,
    bufs: &[MetalBuffer],
) -> Option<Q4fInfo> {
    if !is_f32(out_ty) {
        return None;
    }
    let NodeKind::Fold { op: ReduceOp::Add, acc_ty, start: Expr::Lit(Literal::UInt(0), _), end, init, idx_var: p_var, body: fold_body, lend } =
        &m.node(p.fold).kind
    else {
        return None;
    };
    if !lend.is_empty() || !es_f32_no_ieee(acc_ty) || !matches!(init, Expr::Lit(Literal::Float(v), _) if v.to_bits() == 0) {
        return None;
    }
    let [y] = terminator_exprs(&m.region(body).term)[..] else { return None };
    let [fold_bind] = m.node(p.fold).bindings.as_slice() else { return None };
    match f.despues.as_slice() {
        [] => {
            if !matches!(y, Expr::Var(v) if v == fold_bind) {
                return None;
            }
        }
        [nid] => {
            let node = m.node(*nid);
            let [cb] = node.bindings.as_slice() else { return None };
            let NodeKind::Cast { target_ty, value } = &node.kind else { return None };
            if !is_f32(target_ty) || !matches!(value, Expr::Var(v) if v == fold_bind) || !matches!(y, Expr::Var(v) if v == cb) {
                return None;
            }
        }
        _ => return None,
    }
    let (Some((t_var, _)), Some((o_var, _))) = (&f.t, &f.o) else { return None };
    let Expr::Var(k_var) = end else { return None };
    let Expr::Var(n_var) = &f.n else { return None };
    let fold_nodes = &m.region(*fold_body).nodes;

    // Entrada: `x[xb + p]` con `xb = t * k`.
    let Expr::Index(x_base, xi64_expr) = &p.entrada.valor else { return None };
    let Expr::Var(x_var) = x_base.as_ref() else { return None };
    if !es_slice_de(types, x_var, is_f32) {
        return None;
    }
    let xi_expr = quita_cast(m, fold_nodes, xi64_expr, es_u64_ty);
    let (xa, xb) = prim_bin(m, fold_nodes, xi_expr, "u32.add", false)?;
    let xb_expr = if matches!(xb, Expr::Var(v) if v == p_var) {
        xa
    } else if matches!(xa, Expr::Var(v) if v == p_var) {
        xb
    } else {
        return None;
    };
    let k_en_xb = mul_o_por_cap(m, &f.antes, xb_expr, t_var)?;
    if k_en_xb != k_var.as_str() {
        return None;
    }

    // Peso: `((q + z) * s)` (permitiendo ambos órdenes en suma y producto).
    let (ma, mb) = prim_bin(m, fold_nodes, &p.peso.valor, "f32.mul", true)?;
    let mut hallado = None;
    'busca: for (c_expr, s_expr) in [(ma, mb), (mb, ma)] {
        let Some((sc_var, ng_sc)) = busca_grupo_f16(m, fold_nodes, &f.antes, s_expr, p_var, o_var, types) else {
            continue;
        };
        let Some((aa, ab)) = prim_bin(m, fold_nodes, c_expr, "f32.add", true) else {
            continue;
        };
        for (qf_expr, z_expr) in [(aa, ab), (ab, aa)] {
            if let (Some((qw_var, nw_var)), Some((zp_var, ng_zp))) = (
                busca_q_nibble(m, fold_nodes, &f.antes, qf_expr, p_var, o_var, types),
                busca_grupo_f16(m, fold_nodes, &f.antes, z_expr, p_var, o_var, types),
            ) && ng_zp == ng_sc
            {
                hallado = Some((qw_var, zp_var, sc_var, nw_var, ng_sc));
                break 'busca;
            }
        }
    }
    let (qw_var, zp_var, sc_var, nw_var, ng_var) = hallado?;

    let busca_slice = |orig: &str| -> Option<(String, String)> {
        let (_, msl, _) = k.slices.iter().find(|(o, _, _)| o == orig)?;
        if k.fe3(orig) || k.atomic_slices.contains_key(msl) {
            return None;
        }
        bufs.iter().any(|b| *b == MetalBuffer::Slice { name: orig.to_string(), write: false }).then_some(())?;
        bufs.iter().any(|b| *b == MetalBuffer::Len(orig.to_string())).then_some(())?;
        Some((msl.clone(), format!("{msl}_len")))
    };
    let busca_cap = |orig: &str| -> Option<String> {
        let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
        (es_u32_ty(ty) || es_u64_ty(ty)).then_some(())?;
        bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
        Some(msl.clone())
    };
    let (qw, qw_len) = busca_slice(qw_var)?;
    let (zp, zp_len) = busca_slice(zp_var)?;
    let (sc, sc_len) = busca_slice(sc_var)?;
    let (x, x_len) = busca_slice(x_var)?;
    Some(Q4fInfo {
        qw,
        qw_len,
        zp,
        zp_len,
        sc,
        sc_len,
        x,
        x_len,
        n: busca_cap(n_var)?,
        k: busca_cap(k_var)?,
        nw: busca_cap(nw_var)?,
        ng: busca_cap(ng_var)?,
    })
}

/// Reconoce estructuralmente un producto BF16 (`f32.from_bits(u32.shl(u32(w[o*k+p]), 16)) * x[t*k+p]`)
/// y devuelve sus nombres MSL reales para el kernel Metal 4 NAX `bfloat × bfloat → float`.
#[allow(clippy::too_many_arguments)]
fn detectar_bf16(
    m: &Module,
    f: &Forma,
    p: &Producto,
    body: RegionId,
    out_ty: &TypeExpr,
    types: &HashMap<String, TypeExpr>,
    k: &KernelBuilder,
    bufs: &[MetalBuffer],
) -> Option<Bf16Info> {
    if !is_f32(out_ty) {
        return None;
    }
    let NodeKind::Fold {
        op: ReduceOp::Add,
        acc_ty,
        start: Expr::Lit(Literal::UInt(0), _),
        end,
        init,
        idx_var: p_var,
        body: fold_body,
        lend,
    } = &m.node(p.fold).kind
    else {
        return None;
    };
    if !lend.is_empty() || !es_f32_no_ieee(acc_ty) || !matches!(init, Expr::Lit(Literal::Float(v), _) if v.to_bits() == 0) {
        return None;
    }
    let [y] = terminator_exprs(&m.region(body).term)[..] else { return None };
    let [fold_bind] = m.node(p.fold).bindings.as_slice() else { return None };
    match f.despues.as_slice() {
        [] => {
            if !matches!(y, Expr::Var(v) if v == fold_bind) {
                return None;
            }
        }
        [nid] => {
            let node = m.node(*nid);
            let [cb] = node.bindings.as_slice() else { return None };
            let NodeKind::Cast { target_ty, value } = &node.kind else { return None };
            if !is_f32(target_ty) || !matches!(value, Expr::Var(v) if v == fold_bind) || !matches!(y, Expr::Var(v) if v == cb) {
                return None;
            }
        }
        _ => return None,
    }
    let (Some((t_var, _)), Some((o_var, _))) = (&f.t, &f.o) else { return None };
    let Expr::Var(k_var) = end else { return None };
    let Expr::Var(n_var) = &f.n else { return None };
    let fold_nodes = &m.region(*fold_body).nodes;

    // Entrada: `x[xb + p]` con `xb = t * k`.
    let Expr::Index(x_base, xi64_expr) = &p.entrada.valor else { return None };
    let Expr::Var(x_var) = x_base.as_ref() else { return None };
    if !es_slice_de(types, x_var, is_f32) {
        return None;
    }
    let xi_expr = quita_cast(m, fold_nodes, xi64_expr, es_u64_ty);
    let (xa, xb) = prim_bin(m, fold_nodes, xi_expr, "u32.add", false)?;
    let xb_expr = if matches!(xb, Expr::Var(v) if v == p_var) {
        xa
    } else if matches!(xa, Expr::Var(v) if v == p_var) {
        xb
    } else {
        return None;
    };
    if mul_o_por_cap(m, &f.antes, xb_expr, t_var)? != k_var.as_str() {
        return None;
    }

    // Peso: `f32.from_bits(u32.shl(cast<u32>(w[wb + p]), 16))` con `wb = o * k`.
    let Expr::Var(v_wf) = &p.peso.valor else { return None };
    let NodeKind::PrimOp { name: fb_name, args: fb_args, .. } = def_de(m, fold_nodes, v_wf)? else { return None };
    if fb_name != "f32.from_bits" || fb_args.len() != 1 {
        return None;
    }
    let (shl_a, shl_b) = prim_bin(m, fold_nodes, &fb_args[0], "u32.shl", false)?;
    if !es_lit_uint(shl_b, 16) {
        return None;
    }
    let Expr::Index(w_base, wi64_expr) = quita_cast(m, fold_nodes, shl_a, |t| es_u32_ty(t) || es_u16_ty(t)) else {
        return None;
    };
    let Expr::Var(w_var) = w_base.as_ref() else { return None };
    if !es_slice_de(types, w_var, es_u16_ty) {
        return None;
    }
    let wi_expr = quita_cast(m, fold_nodes, wi64_expr, es_u64_ty);
    let (wa, wb) = prim_bin(m, fold_nodes, wi_expr, "u32.add", false)?;
    let wb_expr = if matches!(wb, Expr::Var(v) if v == p_var) {
        wa
    } else if matches!(wa, Expr::Var(v) if v == p_var) {
        wb
    } else {
        return None;
    };
    if mul_o_por_cap(m, &f.antes, wb_expr, o_var)? != k_var.as_str() {
        return None;
    }

    let busca_slice = |orig: &str| -> Option<(String, String)> {
        let (_, msl, _) = k.slices.iter().find(|(o, _, _)| o == orig)?;
        if k.fe3(orig) || k.atomic_slices.contains_key(msl) {
            return None;
        }
        bufs.iter().any(|b| *b == MetalBuffer::Slice { name: orig.to_string(), write: false }).then_some(())?;
        bufs.iter().any(|b| *b == MetalBuffer::Len(orig.to_string())).then_some(())?;
        Some((msl.clone(), format!("{msl}_len")))
    };
    let busca_cap = |orig: &str| -> Option<String> {
        let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
        (es_u32_ty(ty) || es_u64_ty(ty)).then_some(())?;
        bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
        Some(msl.clone())
    };
    let (w, w_len) = busca_slice(w_var)?;
    let (x, x_len) = busca_slice(x_var)?;
    Some(Bf16Info { w, w_len, x, x_len, n: busca_cap(n_var)?, k: busca_cap(k_var)? })
}

fn nax_guardas_q4f(q: &Q4fInfo, extra_cond: &str) -> String {
    format!(
        "\t\tconst ulong osir_k_u = (ulong)({k});\n\
         \t\tconst uint osir_kk = (uint)osir_k_u;\n\
         \t\tconst ulong osir_nw_u = (ulong)({nw});\n\
         \t\tconst ulong osir_ng_u = (ulong)({ng});\n\
         \t\tconst bool osir_nax_ok = osir_ok && osir_k_u >= 256ul && osir_k_u <= 0x7ffffffful && (osir_k_u & 255ul) == 0ul\n\
         \t\t\t&& osir_nw_u == (osir_k_u >> 3u) && osir_ng_u == (osir_k_u >> 8u)\n\
         \t\t\t&& osir_ob > 0ul && osir_ob <= 0x7ffffffful{extra_cond}\n\
         \t\t\t&& (osir_tb * (ulong)({n}) + (osir_ob - 1ul)) <= 4294967295ul\n\
         \t\t\t&& osir_ob <= 4294967295ul / osir_nw_u\n\
         \t\t\t&& (osir_tb + 1ul) <= 4294967295ul / osir_k_u\n\
         \t\t\t&& osir_ob <= ({qw_len}) / osir_nw_u\n\
         \t\t\t&& osir_ob <= ({zp_len}) / osir_ng_u\n\
         \t\t\t&& osir_ob <= ({sc_len}) / osir_ng_u\n\
         \t\t\t&& (osir_tb + 1ul) <= ({x_len}) / osir_k_u;\n",
        n = q.n,
        k = q.k,
        nw = q.nw,
        ng = q.ng,
        qw_len = q.qw_len,
        zp_len = q.zp_len,
        sc_len = q.sc_len,
        x_len = q.x_len,
    )
}

fn emite_carga_xh_nax(x: &str, xbase: &str, elems: u32) -> String {
    let vec_elems = elems / 4;
    format!(
        "\t\t\t\tif (osir_x_aligned) {{\n\
         \t\t\t\t\tconst device float4* osir_x4 = (const device float4*)({x} + {xbase});\n\
         \t\t\t\t\tthreadgroup half4* osir_xh4 = (threadgroup half4*)osir_xhp;\n\
         \t\t\t\t\tfor (uint osir_j = 0u; osir_j < {vec_elems}u; ++osir_j) {{\n\
         \t\t\t\t\t\tconst float4 osir_xv = osir_x4[osir_j];\n\
         \t\t\t\t\t\tconst uint4 osir_xb = as_type<uint4>(osir_xv) & 0x7fffffffu;\n\
         \t\t\t\t\t\tosir_bad |= uint(max(max(osir_xb.x, osir_xb.y), max(osir_xb.z, osir_xb.w)) > 0x477fe000u);\n\
         \t\t\t\t\t\tosir_xh4[osir_j] = half4(osir_xv);\n\
         \t\t\t\t\t\tosir_psum += (osir_xv.x + osir_xv.y) + (osir_xv.z + osir_xv.w);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tfor (uint osir_j = 0u; osir_j < {elems}u; ++osir_j) {{\n\
         \t\t\t\t\t\tconst float osir_xv = {x}[{xbase} + (ulong)osir_j];\n\
         \t\t\t\t\t\tosir_bad |= uint((as_type<uint>(osir_xv) & 0x7fffffffu) > 0x477fe000u);\n\
         \t\t\t\t\t\tosir_xhp[osir_j] = half(osir_xv);\n\
         \t\t\t\t\t\tosir_psum += osir_xv;\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n"
    )
}

fn cuerpo_nax_64x64(q: &Q4fInfo) -> String {
    let guardas = nax_guardas_q4f(q, " && osir_o0 + 64ul <= osir_ob");
    let carga0 = emite_carga_xh_nax(&q.x, "osir_xbase0", 64);
    let carga1 = emite_carga_xh_nax(&q.x, "osir_xbase1", 64);
    format!(
        "{guardas}\
         \t\tif (osir_nax_ok) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconstexpr auto osir_desc_mul = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t64, 64, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
         \t\t\tconstexpr auto osir_desc_mac = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t64, 64, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc_mul, metal::execution_simdgroups<4>> osir_op_mul;\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc_mac, metal::execution_simdgroups<4>> osir_op_mac;\n\
         \t\t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tA(osir_xh, dextents<int, 2>(128, 64));\n\
         \t\t\ttensor<device uint4b_format, dextents<int, 2>, tensor_inline> osir_B((device uchar*)const_cast<device uint*>({qw}), dextents<int, 2>((int)osir_kk, (int)osir_ob));\n\
         \t\t\tauto osir_tB0 = osir_B.template slice<128, 64>(0, (int)osir_o0);\n\
         \t\t\tauto osir_cT = osir_op_mul.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\tauto osir_acc = osir_op_mul.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_acc.is_valid_element(osir_i)) osir_acc[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_row = osir_lid >> 1u;\n\
         \t\t\tconst uint osir_seg = osir_lid & 1u;\n\
         \t\t\tconst ulong osir_t_row = min(osir_t0 + (ulong)osir_row, osir_tb);\n\
         \t\t\tconst bool osir_x_aligned = (((ulong)(const device void*)({x})) & 15ul) == 0ul;\n\
         \t\t\tthreadgroup half* osir_xhp = osir_xh + osir_row * 128u + osir_seg * 64u;\n\
         \t\t\tfor (uint osir_g = 0u; osir_g < (uint)osir_ng_u; ++osir_g) {{\n\
         \t\t\t\tconst ulong osir_xbase0 = osir_t_row * osir_k_u + (ulong)osir_g * 256ul + (ulong)osir_seg * 64ul;\n\
         \t\t\t\tfloat osir_psum = 0.0f;\n\
         {carga0}\
         \t\t\t\tif (osir_lid < 64u) {{\n\
         \t\t\t\t\tconst ulong osir_col = osir_o0 + (ulong)osir_lid;\n\
         \t\t\t\t\tconst float osir_zv = (float){zp}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\t\tconst float osir_sv = (float){sc}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\t\tosir_bad |= uint((as_type<uint>(osir_zv) & 0x7fffffffu) > 0x477fe000u) | uint((as_type<uint>(osir_sv) & 0x7fffffffu) > 0x477fe000u);\n\
         \t\t\t\t\tosir_zp[osir_lid] = osir_zv;\n\
         \t\t\t\t\tosir_sc[osir_lid] = osir_sv;\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB1 = osir_B.template slice<128, 64>((int)(osir_g * 256u), (int)osir_o0);\n\
         \t\t\t\tosir_op_mul.run(osir_tA, osir_tB1, osir_cT);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tconst ulong osir_xbase1 = osir_xbase0 + 128ul;\n\
         {carga1}\
         \t\t\t\tosir_psum += simd_shuffle_xor(osir_psum, ushort(1));\n\
         \t\t\t\tif (osir_seg == 0u) osir_xsum[osir_row] = osir_psum;\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB2 = osir_B.template slice<128, 64>((int)(osir_g * 256u + 128u), (int)osir_o0);\n\
         \t\t\t\tosir_op_mac.run(osir_tA, osir_tB2, osir_cT);\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tauto osir_idx2 = osir_cT.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\t\tconst uint osir_c = (uint)osir_idx2[0];\n\
         \t\t\t\t\t\tconst uint osir_rt = (uint)osir_idx2[1];\n\
         \t\t\t\t\t\tosir_acc[osir_i] = fma(osir_sc[osir_c], fma(osir_zp[osir_c], osir_xsum[osir_rt], osir_cT[osir_i]), osir_acc[osir_i]);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tauto osir_idx2 = osir_acc.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)osir_idx2[0];\n\
         \t\t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)osir_idx2[1];\n\
         \t\t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) out_buf[(uint)(osir_t * osir_n + osir_o - osir_lo)] = osir_acc[osir_i];\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_hecho = true;\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t}}",
        qw = q.qw,
        zp = q.zp,
        sc = q.sc,
        x = q.x,
    )
}

fn cuerpo_nax_32x64(q: &Q4fInfo) -> String {
    let guardas = nax_guardas_q4f(q, " && osir_o0 + 64ul <= osir_ob");
    let carga = emite_carga_xh_nax(&q.x, "osir_xbase", 64);
    format!(
        "{guardas}\
         \t\tif (osir_nax_ok) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconstexpr auto osir_desc = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t32, 64, 256, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc, metal::execution_simdgroups<4>> osir_op;\n\
         \t\t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tA(osir_xh, dextents<int, 2>(256, 32));\n\
         \t\t\ttensor<device uint4b_format, dextents<int, 2>, tensor_inline> osir_B((device uchar*)const_cast<device uint*>({qw}), dextents<int, 2>((int)osir_kk, (int)osir_ob));\n\
         \t\t\tauto osir_tB0 = osir_B.template slice<256, 64>(0, (int)osir_o0);\n\
         \t\t\tauto osir_cT = osir_op.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\tauto osir_acc = osir_op.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_acc.is_valid_element(osir_i)) osir_acc[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_row = osir_lid >> 2u;\n\
         \t\t\tconst uint osir_seg = osir_lid & 3u;\n\
         \t\t\tconst ulong osir_t_row = min(osir_t0 + (ulong)osir_row, osir_tb);\n\
         \t\t\tconst bool osir_x_aligned = (((ulong)(const device void*)({x})) & 15ul) == 0ul;\n\
         \t\t\tthreadgroup half* osir_xhp = osir_xh + osir_row * 256u + osir_seg * 64u;\n\
         \t\t\tfor (uint osir_g = 0u; osir_g < (uint)osir_ng_u; ++osir_g) {{\n\
         \t\t\t\tconst ulong osir_xbase = osir_t_row * osir_k_u + (ulong)osir_g * 256ul + (ulong)osir_seg * 64ul;\n\
         \t\t\t\tfloat osir_psum = 0.0f;\n\
         {carga}\
         \t\t\t\tif (osir_lid < 64u) {{\n\
         \t\t\t\t\tconst ulong osir_col = osir_o0 + (ulong)osir_lid;\n\
         \t\t\t\t\tconst float osir_zv = (float){zp}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\t\tconst float osir_sv = (float){sc}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\t\tosir_bad |= uint((as_type<uint>(osir_zv) & 0x7fffffffu) > 0x477fe000u) | uint((as_type<uint>(osir_sv) & 0x7fffffffu) > 0x477fe000u);\n\
         \t\t\t\t\tosir_zp[osir_lid] = osir_zv;\n\
         \t\t\t\t\tosir_sc[osir_lid] = osir_sv;\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_psum += simd_shuffle_xor(osir_psum, ushort(1));\n\
         \t\t\t\tosir_psum += simd_shuffle_xor(osir_psum, ushort(2));\n\
         \t\t\t\tif (osir_seg == 0u) osir_xsum[osir_row] = osir_psum;\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB = osir_B.template slice<256, 64>((int)(osir_g * 256u), (int)osir_o0);\n\
         \t\t\t\tosir_op.run(osir_tA, osir_tB, osir_cT);\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tauto osir_idx2 = osir_cT.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\t\tconst uint osir_c = (uint)osir_idx2[0];\n\
         \t\t\t\t\t\tconst uint osir_rt = (uint)osir_idx2[1];\n\
         \t\t\t\t\t\tosir_acc[osir_i] = fma(osir_sc[osir_c], fma(osir_zp[osir_c], osir_xsum[osir_rt], osir_cT[osir_i]), osir_acc[osir_i]);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tauto osir_idx2 = osir_acc.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)osir_idx2[0];\n\
         \t\t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)osir_idx2[1];\n\
         \t\t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) out_buf[(uint)(osir_t * osir_n + osir_o - osir_lo)] = osir_acc[osir_i];\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_hecho = true;\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t}}",
        qw = q.qw,
        zp = q.zp,
        sc = q.sc,
        x = q.x,
    )
}

fn cuerpo_splitk_8x32(q: &Q4fInfo) -> String {
    let guardas = nax_guardas_q4f(q, " && osir_o0 + 32ul <= osir_ob");
    let carga0 = emite_carga_xh_nax(&q.x, "osir_xbase0", 32);
    let carga1 = emite_carga_xh_nax(&q.x, "osir_xbase1", 32);
    format!(
        "{guardas}\
         \t\tif (osir_nax_ok) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconstexpr auto osir_desc_mul = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t8, 32, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
         \t\t\tconstexpr auto osir_desc_mac = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t8, 32, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc_mul, metal::execution_simdgroup> osir_op_mul;\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc_mac, metal::execution_simdgroup> osir_op_mac;\n\
         \t\t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tA(osir_xh[osir_sg], dextents<int, 2>(128, 8));\n\
         \t\t\ttensor<device uint4b_format, dextents<int, 2>, tensor_inline> osir_B((device uchar*)const_cast<device uint*>({qw}), dextents<int, 2>((int)osir_kk, (int)osir_ob));\n\
         \t\t\tauto osir_tB0 = osir_B.template slice<128, 32>(0, (int)osir_o0);\n\
         \t\t\tauto osir_cT = osir_op_mul.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\tauto osir_acc = osir_op_mul.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_acc.is_valid_element(osir_i)) osir_acc[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_row = osir_lane >> 2u;\n\
         \t\t\tconst uint osir_seg = osir_lane & 3u;\n\
         \t\t\tconst ulong osir_t_row = min(osir_t0 + (ulong)osir_row, osir_tb);\n\
         \t\t\tconst bool osir_x_aligned = (((ulong)(const device void*)({x})) & 15ul) == 0ul;\n\
         \t\t\tthreadgroup half* osir_xhp = osir_xh[osir_sg] + osir_row * 128u + osir_seg * 32u;\n\
         \t\t\tfor (uint osir_g = osir_sg; osir_g < (uint)osir_ng_u; osir_g += 4u) {{\n\
         \t\t\t\tconst ulong osir_xbase0 = osir_t_row * osir_k_u + (ulong)osir_g * 256ul + (ulong)osir_seg * 32ul;\n\
         \t\t\t\tfloat osir_psum = 0.0f;\n\
         {carga0}\
         \t\t\t\tconst ulong osir_col = osir_o0 + (ulong)osir_lane;\n\
         \t\t\t\tconst float osir_zv = (float){zp}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\tconst float osir_sv = (float){sc}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\tosir_bad |= uint((as_type<uint>(osir_zv) & 0x7fffffffu) > 0x477fe000u) | uint((as_type<uint>(osir_sv) & 0x7fffffffu) > 0x477fe000u);\n\
         \t\t\t\tosir_zp[osir_sg][osir_lane] = osir_zv;\n\
         \t\t\t\tosir_sc[osir_sg][osir_lane] = osir_sv;\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB1 = osir_B.template slice<128, 32>((int)(osir_g * 256u), (int)osir_o0);\n\
         \t\t\t\tosir_op_mul.run(osir_tA, osir_tB1, osir_cT);\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tconst ulong osir_xbase1 = osir_xbase0 + 128ul;\n\
         {carga1}\
         \t\t\t\tosir_psum += simd_shuffle_xor(osir_psum, ushort(1));\n\
         \t\t\t\tosir_psum += simd_shuffle_xor(osir_psum, ushort(2));\n\
         \t\t\t\tif (osir_seg == 0u) osir_xsum[osir_sg][osir_row] = osir_psum;\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB2 = osir_B.template slice<128, 32>((int)(osir_g * 256u + 128u), (int)osir_o0);\n\
         \t\t\t\tosir_op_mac.run(osir_tA, osir_tB2, osir_cT);\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tauto osir_idx2 = osir_cT.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\t\tconst uint osir_c = (uint)osir_idx2[0];\n\
         \t\t\t\t\t\tconst uint osir_rt = (uint)osir_idx2[1];\n\
         \t\t\t\t\t\tosir_acc[osir_i] = fma(osir_sc[osir_sg][osir_c], fma(osir_zp[osir_sg][osir_c], osir_xsum[osir_sg][osir_rt], osir_cT[osir_i]), osir_acc[osir_i]);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> osir_tRed(osir_red[osir_sg], dextents<int, 2>(32, 8));\n\
         \t\t\tosir_acc.store(osir_tRed);\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\tfor (uint osir_e = osir_lid; osir_e < 256u; osir_e += 128u) {{\n\
         \t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)(osir_e & 31u);\n\
         \t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)(osir_e >> 5u);\n\
         \t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) {{\n\
         \t\t\t\t\t\tout_buf[(uint)(osir_t * osir_n + osir_o - osir_lo)] = (osir_red[0][osir_e] + osir_red[1][osir_e]) + (osir_red[2][osir_e] + osir_red[3][osir_e]);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_hecho = true;\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t}}",
        qw = q.qw,
        zp = q.zp,
        sc = q.sc,
        x = q.x,
    )
}

fn cuerpo_splitk_16x32(q: &Q4fInfo) -> String {
    let guardas = nax_guardas_q4f(q, " && osir_o0 + 32ul <= osir_ob");
    let carga0 = emite_carga_xh_nax(&q.x, "osir_xbase0", 64);
    let carga1 = emite_carga_xh_nax(&q.x, "osir_xbase1", 64);
    format!(
        "{guardas}\
         \t\tif (osir_nax_ok) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconstexpr auto osir_desc_mul = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t16, 32, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
         \t\t\tconstexpr auto osir_desc_mac = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t16, 32, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc_mul, metal::execution_simdgroup> osir_op_mul;\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc_mac, metal::execution_simdgroup> osir_op_mac;\n\
         \t\t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tA(osir_xh[osir_sg], dextents<int, 2>(128, 16));\n\
         \t\t\ttensor<device uint4b_format, dextents<int, 2>, tensor_inline> osir_B((device uchar*)const_cast<device uint*>({qw}), dextents<int, 2>((int)osir_kk, (int)osir_ob));\n\
         \t\t\tauto osir_tB0 = osir_B.template slice<128, 32>(0, (int)osir_o0);\n\
         \t\t\tauto osir_cT = osir_op_mul.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\tauto osir_acc = osir_op_mul.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_acc.is_valid_element(osir_i)) osir_acc[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_row = osir_lane >> 1u;\n\
         \t\t\tconst uint osir_seg = osir_lane & 1u;\n\
         \t\t\tconst ulong osir_t_row = min(osir_t0 + (ulong)osir_row, osir_tb);\n\
         \t\t\tconst bool osir_x_aligned = (((ulong)(const device void*)({x})) & 15ul) == 0ul;\n\
         \t\t\tthreadgroup half* osir_xhp = osir_xh[osir_sg] + osir_row * 128u + osir_seg * 64u;\n\
         \t\t\tfor (uint osir_g = osir_sg; osir_g < (uint)osir_ng_u; osir_g += 4u) {{\n\
         \t\t\t\tconst ulong osir_xbase0 = osir_t_row * osir_k_u + (ulong)osir_g * 256ul + (ulong)osir_seg * 64ul;\n\
         \t\t\t\tfloat osir_psum = 0.0f;\n\
         {carga0}\
         \t\t\t\tconst ulong osir_col = osir_o0 + (ulong)osir_lane;\n\
         \t\t\t\tconst float osir_zv = (float){zp}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\tconst float osir_sv = (float){sc}[osir_col * osir_ng_u + (ulong)osir_g];\n\
         \t\t\t\tosir_bad |= uint((as_type<uint>(osir_zv) & 0x7fffffffu) > 0x477fe000u) | uint((as_type<uint>(osir_sv) & 0x7fffffffu) > 0x477fe000u);\n\
         \t\t\t\tosir_zp[osir_sg][osir_lane] = osir_zv;\n\
         \t\t\t\tosir_sc[osir_sg][osir_lane] = osir_sv;\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB1 = osir_B.template slice<128, 32>((int)(osir_g * 256u), (int)osir_o0);\n\
         \t\t\t\tosir_op_mul.run(osir_tA, osir_tB1, osir_cT);\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tconst ulong osir_xbase1 = osir_xbase0 + 128ul;\n\
         {carga1}\
         \t\t\t\tosir_psum += simd_shuffle_xor(osir_psum, ushort(1));\n\
         \t\t\t\tif (osir_seg == 0u) osir_xsum[osir_sg][osir_row] = osir_psum;\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB2 = osir_B.template slice<128, 32>((int)(osir_g * 256u + 128u), (int)osir_o0);\n\
         \t\t\t\tosir_op_mac.run(osir_tA, osir_tB2, osir_cT);\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tauto osir_idx2 = osir_cT.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\t\tconst uint osir_c = (uint)osir_idx2[0];\n\
         \t\t\t\t\t\tconst uint osir_rt = (uint)osir_idx2[1];\n\
         \t\t\t\t\t\tosir_acc[osir_i] = fma(osir_sc[osir_sg][osir_c], fma(osir_zp[osir_sg][osir_c], osir_xsum[osir_sg][osir_rt], osir_cT[osir_i]), osir_acc[osir_i]);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> osir_tRed(osir_red[osir_sg], dextents<int, 2>(32, 16));\n\
         \t\t\tosir_acc.store(osir_tRed);\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\tfor (uint osir_e = osir_lid; osir_e < 512u; osir_e += 128u) {{\n\
         \t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)(osir_e & 31u);\n\
         \t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)(osir_e >> 5u);\n\
         \t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) {{\n\
         \t\t\t\t\t\tout_buf[(uint)(osir_t * osir_n + osir_o - osir_lo)] = (osir_red[0][osir_e] + osir_red[1][osir_e]) + (osir_red[2][osir_e] + osir_red[3][osir_e]);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_hecho = true;\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t}}",
        qw = q.qw,
        zp = q.zp,
        sc = q.sc,
        x = q.x,
    )
}

fn cuerpo_gemv_cadenas(entrada: u32, q: &Q4fInfo) -> String {
    let guardas = nax_guardas_q4f(q, "");
    let mut s = String::new();
    s.push_str(&guardas);
    let _ = writeln!(s, "\t\tif (osir_nax_ok) {{");
    let _ = writeln!(s, "\t\t\tuint osir_bad = 0u;");
    let _ = writeln!(s, "\t\t\tfloat osir_acc[4][{entrada}];");
    let _ = writeln!(s, "\t\t\tfor (uint osir_r = 0u; osir_r < 4u; ++osir_r) for (uint osir_t = 0u; osir_t < {entrada}u; ++osir_t) osir_acc[osir_r][osir_t] = 0.0f;");
    let _ = writeln!(s, "\t\t\tfor (uint osir_g = 0u; osir_g < (uint)osir_ng_u; ++osir_g) {{");
    let _ = writeln!(s, "\t\t\t\tconst ulong osir_gk = (ulong)osir_g * 256ul + (ulong)osir_lane * 8ul;");
    for ti in 0..entrada {
        let _ = writeln!(s, "\t\t\t\tconst ulong osir_tr{ti} = min(osir_t0 + {ti}ul, osir_tb);");
        let _ = writeln!(s, "\t\t\t\tconst ulong osir_xb{ti} = osir_tr{ti} * osir_k_u + osir_gk;");
        for j in 0..8u32 {
            let _ = writeln!(s, "\t\t\t\tconst float osir_x{ti}_{j} = {}[osir_xb{ti} + {j}ul];", q.x);
            let _ = writeln!(s, "\t\t\t\tosir_bad |= osir_tiny(osir_x{ti}_{j}, 0x24000000u) | uint(!(abs(osir_x{ti}_{j}) <= 65504.0f));");
        }
        let _ = writeln!(
            s,
            "\t\t\t\tconst float osir_xsum{ti} = ((osir_x{ti}_0 + osir_x{ti}_1) + (osir_x{ti}_2 + osir_x{ti}_3)) + ((osir_x{ti}_4 + osir_x{ti}_5) + (osir_x{ti}_6 + osir_x{ti}_7));"
        );
    }
    for ri in 0..4u32 {
        let _ = writeln!(s, "\t\t\t\tconst ulong osir_or{ri} = min(osir_o0 + (ulong)(osir_sg * 4u + {ri}u), osir_ob - 1ul);");
        let _ = writeln!(s, "\t\t\t\tconst uint osir_w{ri} = {}[osir_or{ri} * osir_nw_u + (ulong)osir_g * 32ul + (ulong)osir_lane];", q.qw);
        let _ = writeln!(s, "\t\t\t\tconst float osir_z{ri} = (float){}[osir_or{ri} * osir_ng_u + (ulong)osir_g];", q.zp);
        let _ = writeln!(s, "\t\t\t\tconst float osir_s{ri} = (float){}[osir_or{ri} * osir_ng_u + (ulong)osir_g];", q.sc);
        let _ = writeln!(s, "\t\t\t\tosir_bad |= uint(!(abs(osir_z{ri}) <= 65504.0f)) | uint(!(abs(osir_s{ri}) <= 65504.0f));");
        for j in 0..8u32 {
            let _ = writeln!(s, "\t\t\t\tconst float osir_q{ri}_{j} = float((osir_w{ri} >> {}u) & 15u);", j * 4);
        }
        for ti in 0..entrada {
            let _ = writeln!(s, "\t\t\t\tfloat osir_qx_{ri}_{ti} = 0.0f;");
            for j in 0..8u32 {
                let _ = writeln!(s, "\t\t\t\tosir_qx_{ri}_{ti} = fma(osir_q{ri}_{j}, osir_x{ti}_{j}, osir_qx_{ri}_{ti});");
            }
            let _ = writeln!(
                s,
                "\t\t\t\tosir_acc[{ri}][{ti}] = fma(osir_s{ri}, fma(osir_z{ri}, osir_xsum{ti}, osir_qx_{ri}_{ti}), osir_acc[{ri}][{ti}]);"
            );
        }
    }
    let _ = writeln!(s, "\t\t\t}}");
    let _ = writeln!(s, "\t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;");
    let _ = writeln!(s, "\t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;");
    let _ = writeln!(s, "\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);");
    let _ = writeln!(s, "\t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{");
    for ri in 0..4u32 {
        for ti in 0..entrada {
            let _ = writeln!(s, "\t\t\t\tconst float osir_sum_{ri}_{ti} = simd_sum(osir_acc[{ri}][{ti}]);");
            let _ = writeln!(
                s,
                "\t\t\t\tif (osir_lane == 0u) {{ const ulong osir_o = osir_o0 + (ulong)(osir_sg * 4u + {ri}u); const ulong osir_t = osir_t0 + {ti}ul; if (osir_o < osir_ob && osir_t <= osir_tb) out_buf[(uint)(osir_t * osir_n + osir_o - osir_lo)] = osir_sum_{ri}_{ti}; }}"
            );
        }
    }
    let _ = writeln!(s, "\t\t\t\tosir_hecho = true;");
    let _ = writeln!(s, "\t\t\t}}");
    let _ = writeln!(s, "\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);");
    let _ = write!(s, "\t\t}}");
    s
}

struct NaxVariante {
    macro_cond: Option<&'static str>,
    tag: &'static str,
    hilos: u32,
    r: u32,
    t: u32,
    memoria: String,
    rapida: String,
}

fn emite_cuerpo_nax_variante(v: &NaxVariante, sub_decl: &str, base: &str, n: &str, siempre: &str) -> String {
    let nax_hilos = v.hilos;
    let nax_r = v.r;
    let nax_t = v.t;
    let nax_memoria = &v.memoria;
    let nax_rapida = &v.rapida;
    format!(
        "{nax_memoria}\
         \tconst uint osir_lid = osir_tid % {nax_hilos}u, osir_lane = osir_tid % 32u, osir_sg = osir_lid / 32u;\n\
         \t(void)osir_sg;\n\
         {sub_decl}\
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
         \tconst ulong osir_no = (osir_ob - osir_oa + {nax_mas_r}ul) / {nax_r}ul, osir_nt = (osir_tb - osir_ta + {nax_t}ul) / {nax_t}ul;\n\
         \t// Una tesela tras otra, o un elemento por hilo si no se puede ir por teselas.\n\
         \tconst ulong osir_fin_k = osir_ok ? osir_no * osir_nt : (ulong)n;\n\
         \tconst ulong osir_salto = osir_ok ? (ulong)((osir_hilos + {nax_mas_junto}u) / {nax_hilos}u) : (ulong)osir_hilos;\n\
         \tfor (ulong osir_k = osir_ok ? (ulong)(osir_tid / {nax_hilos}u) : (ulong)osir_tid; osir_k < osir_fin_k; osir_k += osir_salto) {{\n\
         \t\t// Reordenamiento de teselas en bandas de 8 columnas (afín a JUNTAS = 8 en tesela.rs)\n\
         \t\t// para mantener los pesos calientes en la SLC de 48 MB entre teselas de t.\n\
         \t\tconst uint osir_no32 = (uint)osir_no;\n\
         \t\tconst uint osir_nt32 = (uint)osir_nt;\n\
         \t\tconst bool osir_swz = osir_ok && osir_no32 > 8u && osir_nt32 > 1u && osir_nt32 <= 0x0fffffffu;\n\
         \t\tconst uint osir_v = osir_swz ? ((uint)osir_k / (8u * osir_nt32)) * 8u : 0u;\n\
         \t\tconst uint osir_w = osir_swz ? ((osir_no32 - osir_v < 8u) ? (osir_no32 - osir_v) : 8u) : osir_no32;\n\
         \t\tconst uint osir_j = osir_ok ? ((uint)osir_k - osir_v * osir_nt32) : 0u;\n\
         \t\tconst uint osir_f = (osir_ok && osir_w > 0u) ? (osir_j / osir_w) : 0u;\n\
         \t\tconst ulong osir_o0 = osir_ok ? osir_oa + (ulong)(osir_v + osir_j - osir_f * osir_w) * {nax_r}ul : 0ul;\n\
         \t\tconst ulong osir_t0 = osir_ok ? osir_ta + (ulong)osir_f * {nax_t}ul : 0ul;\n\
         \t\tbool osir_hecho = false;\n\
         {nax_rapida}\n\
         \t\tfor (ulong osir_e = osir_ok ? (ulong)osir_lid : 0ul; !osir_hecho && osir_e < (osir_ok ? {nax_salidas}ul : 1ul); osir_e += {nax_hilos}ul) {{\n\
         \t\tconst ulong osir_o = osir_o0 + osir_e % {nax_r}ul, osir_t = osir_t0 + osir_e / {nax_r}ul;\n\
         \t\tif (osir_ok && (osir_o >= osir_ob || osir_t > osir_tb)) continue;\n\
         \t\tconst uint gid = osir_ok ? (uint)(osir_t * osir_n + osir_o - osir_lo) : (uint)osir_k;\n\
         \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
         \t\t(void)idx;\n\
         \t\t{{\n{siempre}\n\t\t}}\n\
         \t\t}}\n\
         \t}}",
        nax_mas_r = nax_r - 1,
        nax_mas_junto = nax_hilos - 1,
        nax_salidas = nax_r * nax_t,
    )
}

fn var_nax_8x32(q: &Q4fInfo) -> NaxVariante {
    NaxVariante {
        macro_cond: Some("OSIR_USE_NAX_8X32"),
        tag: "osir-grupo-nax8",
        hilos: 128,
        r: 32,
        t: 8,
        memoria: "\tthreadgroup half osir_xh[4][8 * 128] __attribute__((aligned(16)));\n\tthreadgroup float osir_xsum[4][8];\n\tthreadgroup float osir_zp[4][32];\n\tthreadgroup float osir_sc[4][32];\n\tthreadgroup float osir_red[4][256];\n\tthreadgroup uint osir_dudas[4];\n".to_string(),
        rapida: cuerpo_splitk_8x32(q),
    }
}

fn var_nax_16x32(q: &Q4fInfo) -> NaxVariante {
    NaxVariante {
        macro_cond: None,
        tag: "osir-grupo-nax",
        hilos: 128,
        r: 32,
        t: 16,
        memoria: "\tthreadgroup half osir_xh[4][16 * 128] __attribute__((aligned(16)));\n\tthreadgroup float osir_xsum[4][16];\n\tthreadgroup float osir_zp[4][32];\n\tthreadgroup float osir_sc[4][32];\n\tthreadgroup float osir_red[4][16 * 32];\n\tthreadgroup uint osir_dudas[4];\n".to_string(),
        rapida: cuerpo_splitk_16x32(q),
    }
}

fn nax_guardas_bf16(b: &Bf16Info, extra_cond: &str) -> String {
    format!(
        "\t\tconst ulong osir_k_u = (ulong)({k});\n\
         \t\tconst uint osir_kk = (uint)osir_k_u;\n\
         \t\tconst uint osir_ng_bf = (uint)(osir_k_u >> 7u);\n\
         \t\tconst bool osir_nax_ok = osir_ok && osir_k_u >= 128ul && osir_k_u <= 0x7ffffffful && (osir_k_u & 127ul) == 0ul\n\
         \t\t\t&& osir_ob > 0ul && osir_ob <= 0x7ffffffful{extra_cond}\n\
         \t\t\t&& (osir_tb * (ulong)({n}) + (osir_ob - 1ul)) <= 4294967295ul\n\
         \t\t\t&& osir_ob <= 4294967295ul / osir_k_u\n\
         \t\t\t&& (osir_tb + 1ul) <= 4294967295ul / osir_k_u\n\
         \t\t\t&& osir_ob <= ({w_len}) / osir_k_u\n\
         \t\t\t&& (osir_tb + 1ul) <= ({x_len}) / osir_k_u;\n",
        n = b.n,
        k = b.k,
        w_len = b.w_len,
        x_len = b.x_len,
    )
}

fn emite_carga_xb_nax(x: &str, xbase: &str, elems: u32) -> String {
    let vec_elems = elems / 4;
    format!(
        "\t\t\t\tif (osir_x_aligned) {{\n\
         \t\t\t\t\tconst device float4* osir_x4 = (const device float4*)({x} + {xbase});\n\
         \t\t\t\t\tthreadgroup bfloat4* osir_xb4 = (threadgroup bfloat4*)osir_xbp;\n\
         \t\t\t\t\tfor (uint osir_j = 0u; osir_j < {vec_elems}u; ++osir_j) {{\n\
         \t\t\t\t\t\tconst float4 osir_xv = osir_x4[osir_j];\n\
         \t\t\t\t\t\tosir_bad |= uint(!(abs(osir_xv.x) <= 3.38e38f)) | uint(!(abs(osir_xv.y) <= 3.38e38f)) | uint(!(abs(osir_xv.z) <= 3.38e38f)) | uint(!(abs(osir_xv.w) <= 3.38e38f));\n\
         \t\t\t\t\t\tosir_xb4[osir_j] = bfloat4(osir_xv);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tfor (uint osir_j = 0u; osir_j < {elems}u; ++osir_j) {{\n\
         \t\t\t\t\t\tconst float osir_xv = {x}[{xbase} + (ulong)osir_j];\n\
         \t\t\t\t\t\tosir_bad |= uint(!(abs(osir_xv) <= 3.38e38f));\n\
         \t\t\t\t\t\tosir_xbp[osir_j] = bfloat(osir_xv);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n"
    )
}

fn cuerpo_nax_bf16_splitk(b: &Bf16Info, m_tile: u32) -> String {
    let guardas = nax_guardas_bf16(b, " && osir_o0 + 32ul <= osir_ob");
    let (shift, seg_mask, elems, per_thread) = if m_tile == 8 { (2u32, 3u32, 32u32, 2u32) } else { (1u32, 1u32, 64u32, 4u32) };
    let carga = emite_carga_xb_nax(&b.x, "osir_xbase", elems);
    format!(
        "{guardas}\
         \t\tif (osir_nax_ok) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconstexpr auto osir_desc = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t{m_tile}, 32, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc, metal::execution_simdgroup> osir_op;\n\
         \t\t\ttensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> osir_tA(osir_xb[osir_sg], dextents<int, 2>(128, {m_tile}));\n\
         \t\t\ttensor<device bfloat, dextents<int, 2>, tensor_inline> osir_B((device bfloat*)const_cast<device ushort*>({w}), dextents<int, 2>((int)osir_kk, (int)osir_ob));\n\
         \t\t\tauto osir_tB0 = osir_B.template slice<128, 32>(0, (int)osir_o0);\n\
         \t\t\tauto osir_acc = osir_op.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_acc.is_valid_element(osir_i)) osir_acc[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_row = osir_lane >> {shift}u;\n\
         \t\t\tconst uint osir_seg = osir_lane & {seg_mask}u;\n\
         \t\t\tconst ulong osir_t_row = min(osir_t0 + (ulong)osir_row, osir_tb);\n\
         \t\t\tconst bool osir_x_aligned = (((ulong)(const device void*)({x})) & 15ul) == 0ul;\n\
         \t\t\tthreadgroup bfloat* osir_xbp = osir_xb[osir_sg] + osir_row * 128u + osir_seg * {elems}u;\n\
         \t\t\tfor (uint osir_g = osir_sg; osir_g < osir_ng_bf; osir_g += 4u) {{\n\
         \t\t\t\tconst ulong osir_xbase = osir_t_row * osir_k_u + (ulong)osir_g * 128ul + (ulong)osir_seg * {elems}ul;\n\
         {carga}\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB = osir_B.template slice<128, 32>((int)(osir_g * 128u), (int)osir_o0);\n\
         \t\t\t\tosir_op.run(osir_tA, osir_tB, osir_acc);\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> osir_tRed(osir_red[osir_sg], dextents<int, 2>(32, {m_tile}));\n\
         \t\t\tosir_acc.store(osir_tRed);\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\tfloat osir_vals[{per_thread}];\n\
         \t\t\t\tuint osir_bad_out = 0u;\n\
         \t\t\t\tfor (uint osir_j = 0u; osir_j < {per_thread}u; ++osir_j) {{\n\
         \t\t\t\t\tconst uint osir_e = osir_lid + osir_j * 128u;\n\
         \t\t\t\t\tconst float osir_v = (osir_red[0][osir_e] + osir_red[1][osir_e]) + (osir_red[2][osir_e] + osir_red[3][osir_e]);\n\
         \t\t\t\t\tosir_vals[osir_j] = osir_v;\n\
         \t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)(osir_e & 31u);\n\
         \t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)(osir_e >> 5u);\n\
         \t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) {{\n\
         \t\t\t\t\t\tosir_bad_out |= uint(!(abs(osir_v) <= 3.402823466e38f));\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tconst uint osir_duda_out = simd_any(osir_bad_out != 0u) ? 1u : 0u;\n\
         \t\t\t\tif (osir_lane == 0u) osir_dudas[4u + osir_sg] = osir_duda_out;\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tif ((osir_dudas[4] | osir_dudas[5] | osir_dudas[6] | osir_dudas[7]) == 0u) {{\n\
         \t\t\t\t\tfor (uint osir_j = 0u; osir_j < {per_thread}u; ++osir_j) {{\n\
         \t\t\t\t\t\tconst uint osir_e = osir_lid + osir_j * 128u;\n\
         \t\t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)(osir_e & 31u);\n\
         \t\t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)(osir_e >> 5u);\n\
         \t\t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) {{\n\
         \t\t\t\t\t\t\tout_buf[(uint)(osir_t * osir_n + osir_o - osir_lo)] = osir_vals[osir_j];\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t\tosir_hecho = true;\n\
         \t\t\t\t}}\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t}}",
        w = b.w,
        x = b.x,
    )
}

fn cuerpo_nax_bf16_32x64(b: &Bf16Info) -> String {
    let guardas = nax_guardas_bf16(b, " && osir_o0 + 64ul <= osir_ob");
    let carga = emite_carga_xb_nax(&b.x, "osir_xbase", 32);
    format!(
        "{guardas}\
         \t\tif (osir_nax_ok) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconstexpr auto osir_desc = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t\t32, 64, 128, false, true, false,\n\
         \t\t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         \t\t\tmpp::tensor_ops::matmul2d<osir_desc, metal::execution_simdgroups<4>> osir_op;\n\
         \t\t\ttensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> osir_tA(osir_xb, dextents<int, 2>(128, 32));\n\
         \t\t\ttensor<device bfloat, dextents<int, 2>, tensor_inline> osir_B((device bfloat*)const_cast<device ushort*>({w}), dextents<int, 2>((int)osir_kk, (int)osir_ob));\n\
         \t\t\tauto osir_tB0 = osir_B.template slice<128, 64>(0, (int)osir_o0);\n\
         \t\t\tauto osir_acc = osir_op.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tA)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tB0)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_acc.is_valid_element(osir_i)) osir_acc[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_row = osir_lid >> 2u;\n\
         \t\t\tconst uint osir_seg = osir_lid & 3u;\n\
         \t\t\tconst ulong osir_t_row = min(osir_t0 + (ulong)osir_row, osir_tb);\n\
         \t\t\tconst bool osir_x_aligned = (((ulong)(const device void*)({x})) & 15ul) == 0ul;\n\
         \t\t\tthreadgroup bfloat* osir_xbp = osir_xb + osir_row * 128u + osir_seg * 32u;\n\
         \t\t\tfor (uint osir_g = 0u; osir_g < osir_ng_bf; ++osir_g) {{\n\
         \t\t\t\tconst ulong osir_xbase = osir_t_row * osir_k_u + (ulong)osir_g * 128ul + (ulong)osir_seg * 32ul;\n\
         {carga}\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tauto osir_tB = osir_B.template slice<128, 64>((int)(osir_g * 128u), (int)osir_o0);\n\
         \t\t\t\tosir_op.run(osir_tA, osir_tB, osir_acc);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\tauto osir_idx2 = osir_acc.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)osir_idx2[0];\n\
         \t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)osir_idx2[1];\n\
         \t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) {{\n\
         \t\t\t\t\t\tosir_bad |= uint(!(abs(osir_acc[osir_i]) <= 3.402823466e38f));\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_acc.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_acc.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tauto osir_idx2 = osir_acc.get_multidimensional_index(osir_i);\n\
         \t\t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)osir_idx2[0];\n\
         \t\t\t\t\t\tconst ulong osir_t = osir_t0 + (ulong)osir_idx2[1];\n\
         \t\t\t\t\t\tif (osir_o < osir_ob && osir_t <= osir_tb) out_buf[(uint)(osir_t * osir_n + osir_o - osir_lo)] = osir_acc[osir_i];\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_hecho = true;\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t}}",
        w = b.w,
        x = b.x,
    )
}

fn var_nax_64x64(q: &Q4fInfo) -> NaxVariante {
    NaxVariante {
        macro_cond: Some("OSIR_USE_NAX_64X64"),
        tag: "osir-grupo-nax64",
        hilos: 128,
        r: 64,
        t: 64,
        memoria: "\tthreadgroup half osir_xh[64 * 128] __attribute__((aligned(16)));\n\tthreadgroup float osir_xsum[64];\n\tthreadgroup float osir_zp[64];\n\tthreadgroup float osir_sc[64];\n\tthreadgroup uint osir_dudas[4];\n".to_string(),
        rapida: cuerpo_nax_64x64(q),
    }
}

fn var_nax_32x64(q: &Q4fInfo) -> NaxVariante {
    NaxVariante {
        macro_cond: None,
        tag: "osir-grupo-nax",
        hilos: 128,
        r: 64,
        t: 32,
        memoria: "\tthreadgroup half osir_xh[32 * 256] __attribute__((aligned(16)));\n\tthreadgroup float osir_xsum[32];\n\tthreadgroup float osir_zp[64];\n\tthreadgroup float osir_sc[64];\n\tthreadgroup uint osir_dudas[4];\n".to_string(),
        rapida: cuerpo_nax_32x64(q),
    }
}

fn emite_nax_q4f(filas: Filas, q: &Q4fInfo) -> Option<(Option<NaxVariante>, NaxVariante)> {
    match filas {
        Filas::Cadenas { entrada, .. } if (1..=4).contains(&entrada) => Some((
            None,
            NaxVariante {
                macro_cond: None,
                tag: "osir-grupo-nax",
                hilos: 128,
                r: 16,
                t: entrada,
                memoria: "\tthreadgroup uint osir_dudas[4];\n".to_string(),
                rapida: cuerpo_gemv_cadenas(entrada, q),
            },
        )),
        Filas::Matrices { pesos: 2, entrada: 1, alto: 1, .. } => Some((Some(var_nax_8x32(q)), var_nax_16x32(q))),
        Filas::Matrices { pesos: 2, entrada: 2, alto: 1, .. } => Some((None, var_nax_16x32(q))),
        Filas::Matrices { pesos, entrada, alto, .. } if pesos >= 4 && entrada * alto >= 8 => Some((Some(var_nax_64x64(q)), var_nax_32x64(q))),
        Filas::Matrices { pesos, entrada, alto, .. } if pesos >= 4 || entrada * alto >= 4 => Some((None, var_nax_32x64(q))),
        _ => None,
    }
}

fn var_nax_bf16_8x32(b: &Bf16Info) -> NaxVariante {
    NaxVariante {
        macro_cond: None,
        tag: "osir-grupo-nax-bf16-8",
        hilos: 128,
        r: 32,
        t: 8,
        memoria: "\tthreadgroup bfloat osir_xb[4][8 * 128] __attribute__((aligned(16)));\n\tthreadgroup float osir_red[4][256];\n\tthreadgroup uint osir_dudas[8];\n".to_string(),
        rapida: cuerpo_nax_bf16_splitk(b, 8),
    }
}

fn var_nax_bf16_16x32(b: &Bf16Info) -> NaxVariante {
    NaxVariante {
        macro_cond: None,
        tag: "osir-grupo-nax-bf16-16",
        hilos: 128,
        r: 32,
        t: 16,
        memoria: "\tthreadgroup bfloat osir_xb[4][16 * 128] __attribute__((aligned(16)));\n\tthreadgroup float osir_red[4][512];\n\tthreadgroup uint osir_dudas[8];\n".to_string(),
        rapida: cuerpo_nax_bf16_splitk(b, 16),
    }
}

fn var_nax_bf16_32x64(b: &Bf16Info) -> NaxVariante {
    NaxVariante {
        macro_cond: None,
        tag: "osir-grupo-nax-bf16-32",
        hilos: 128,
        r: 64,
        t: 32,
        memoria: "\tthreadgroup bfloat osir_xb[32 * 128] __attribute__((aligned(16)));\n\tthreadgroup uint osir_dudas[4];\n".to_string(),
        rapida: cuerpo_nax_bf16_32x64(b),
    }
}

fn emite_nax_bf16(filas: Filas, b: &Bf16Info) -> Option<NaxVariante> {
    match filas {
        Filas::Matrices { pesos: 2, entrada: 1, alto: 1, .. } => Some(var_nax_bf16_8x32(b)),
        Filas::Matrices { pesos: 2, entrada: 2, alto: 1, .. } => Some(var_nax_bf16_16x32(b)),
        Filas::Matrices { pesos, .. } if pesos >= 4 => Some(var_nax_bf16_32x64(b)),
        _ => None,
    }
}

/// El único `fold` de un cuerpo, que suma productos de un factor que solo cambia con `o` por otro que
/// solo cambia con `t`.
struct Producto {
    fold: NodeId,
    peso: Factor,
    entrada: Factor,
}

/// Un factor y los nodos del cuerpo del `fold` que hacen falta para calcularlo.
struct Factor {
    valor: Expr,
    nodos: Vec<NodeId>,
}

fn nombres(e: &Expr, out: &mut HashSet<String>) {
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

fn producto(m: &Module, f: &Forma, idx_var: &str) -> Option<Producto> {
    let &[fold] = f.folds.as_slice() else { return None };
    let NodeKind::Fold { op: ReduceOp::Add, acc_ty, start: Expr::Lit(Literal::UInt(0), _), idx_var: k, body, .. } = &m.node(fold).kind else {
        return None;
    };
    // Cambiar el orden de la suma y juntar cada producto con ella pide permiso (`reassoc` o `approx`).
    if !is_f32(acc_ty) || matches!(acc_ty, TypeExpr::Float { sem: FloatSem::Ieee754, .. }) || reduce_tree_ok(ReduceOp::Add, acc_ty).is_err() {
        return None;
    }
    let mut dep = HashMap::from([(idx_var.to_string(), Dep::de(DE_T | DE_O)), (k.clone(), Dep::de(DE_K))]);
    dep.extend(f.t.iter().map(|(v, _)| (v.clone(), Dep::de(DE_T))));
    dep.extend(f.o.iter().map(|(v, _)| (v.clone(), Dep::de(DE_O))));
    let reg = m.region(*body);
    for nid in f.antes.iter().chain(&reg.nodes) {
        let node = m.node(*nid);
        let [b] = node.bindings.as_slice() else { return None };
        if !dep.contains_key(b) {
            let d = operandos(&node.kind)?.into_iter().fold(Dep::default(), |d, e| d.mas(dep_expr(e, &dep)));
            dep.insert(b.clone(), d);
        }
    }
    let [y] = terminator_exprs(&reg.term)[..] else { return None };
    let NodeKind::PrimOp { name, sem, args } = &m.node(*reg.nodes.iter().find(|n| matches!(y, Expr::Var(v) if m.node(**n).bindings[0] == *v))?).kind else {
        return None;
    };
    let ([a, b], "f32.mul", Some(OpSem::Float(s))) = (args.as_slice(), name.as_str(), sem) else { return None };
    if *s == FloatSem::Ieee754 {
        return None;
    }
    let de = |e| dep_expr(e, &dep).de & (DE_T | DE_O);
    let (peso, entrada) = match (de(a), de(b)) {
        (DE_O, DE_T) => (a, b),
        (DE_T, DE_O) => (b, a),
        _ => return None,
    };
    Some(Producto { fold, peso: factor(m, &reg.nodes, peso)?, entrada: factor(m, &reg.nodes, entrada)? })
}

/// Los extremos y el valor inicial del `fold`, ya escritos.
struct Suma {
    fin: String,
    inicial: String,
    indice: TypeExpr,
    ty: TypeExpr,
}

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
    fn de_la_salida(&mut self, f: &Forma, (o, t): (&str, &str), idx_var: &str, body: RegionId) -> Option<Elemento> {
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
    fn fila_hasta(&mut self, ini: &str, mas: &str, de_t: bool) -> String {
        let (lo, hi) = if de_t { ("osir_ta", "osir_tb") } else { ("osir_oa", "(osir_ob - 1ul)") };
        let v = self.tmp("ulong", format!("min({ini} + {mas}, {hi})"));
        self.pon_cota(&v, lo.into(), hi.into());
        v
    }

    fn suma(&mut self, fold: NodeId) -> Option<Suma> {
        let NodeKind::Fold { acc_ty, end, init, .. } = &self.m.node(fold).kind.clone() else { return None };
        let (fin, indice) = self.expr(end, Some(&TypeExpr::u64_wrap())).ok()?;
        let (inicial, _) = self.expr(init, Some(acc_ty)).ok()?;
        matches!(self.ty(&indice).ok()?.as_str(), "uint" | "ulong").then_some(())?;
        Some(Suma { fin, inicial, indice, ty: acc_ty.clone() })
    }

    /// Un factor de la vuelta `p` con los valores de `el`: el nombre de su temporal.
    fn factor(&mut self, fold: NodeId, factor: &Factor, el: &Elemento, p: &str, s: &Suma) -> Option<String> {
        let NodeKind::Fold { idx_var, body, .. } = self.m.node(fold).kind.clone() else { return None };
        self.locals.clone_from(&el.locals);
        self.locals.insert(idx_var, (p.to_string(), s.indice.clone()));
        self.nodos(body, &factor.nodos).ok()?;
        let (v, t) = self.expr(&factor.valor, None).ok()?;
        is_f32(&t).then_some(())?;
        Some(if es_temporal(&v) { v } else { self.tmp("float", v) })
    }

    /// Los nodos de después del `fold` y lo que se escribe.
    fn resultado(&mut self, f: &Forma, fold: NodeId, el: &Elemento, total: (String, &TypeExpr), body: RegionId, out_ty: &TypeExpr) -> Option<String> {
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
    fn guardas_del_fold(&mut self, s: &Suma, multiplo: bool) -> Option<String> {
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
    fn vuelta_expr(&mut self, s: &Suma, expr_u32: &str, ultima: &str) -> Option<String> {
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

fn es_temporal(v: &str) -> bool {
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
        let f = analiza(self.m, body, idx_var, false, true)?;
        let p = producto(self.m, &f, idx_var)?;
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        k.salida_suelta(&f, &p, idx_var, body, out_ty)?;
        if !k.atomic_slices.is_empty() {
            return None;
        }
        const CORTE: &str = "// osir-corte";
        k.push(CORTE);
        let (n, _) = k.expr(&f.n, Some(&TypeExpr::u64_wrap())).ok()?;
        k.vistos = Some(HashMap::new());
        k.spec = Some(Spec::new(k.next));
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
        k.push("osir_hecho = true;");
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
        let spec = k.spec.take()?;
        k.vistos = None;
        if k.sin_cota || spec.accesos == 0 {
            return None;
        }
        let mut guardas: Vec<String> = Vec::new();
        for g in spec.guardas {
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
        let (mut rapida, duda) = granos::sin_sobras(&rapida, &k.capturas_f32())?;
        if let Some((_, probadas, a)) = &testigo {
            let desde = rapida.find(&format!("\t\tfloat {a} = 0.0f;"))?;
            probadas.iter().all(|p| rapida[desde..].contains(p.as_str())).then_some(())?;
            rapida.truncate(desde);
        }
        let rapida = rapida.replace("osir_fma(", "osir_fma_d(");
        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);
        let cuantas = dato(&k, &bufs, &n)?;
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let base = if k.ranged { "osir_base" } else { "0ul" };
        *self.out.fila.borrow_mut() = Some(f.n.clone());
        let duda = if memoria.is_empty() {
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
        let q4f_nax = detectar_q4f(self.m, &f, &p, body, out_ty, types, &k, &bufs).and_then(|q| emite_nax_q4f(filas, &q));
        let bf16_nax = if q4f_nax.is_none() && !cuda() {
            detectar_bf16(self.m, &f, &p, body, out_ty, types, &k, &bufs).and_then(|b| emite_nax_bf16(filas, &b))
        } else {
            None
        };
        let usa_subn = k.subn || q4f_nax.is_some();
        let nax = q4f_nax.map(|(opt, base)| (false, opt, base)).or_else(|| bf16_nax.map(|base| (true, None, base)));
        let mut text = String::new();
        if let Some((es_bf16, opt_nax, base_nax)) = nax {
            let nax_cond = if es_bf16 { "#if defined(OSIR_NAX_ACTIVE) && defined(OSIR_USE_NAX_BF16)" } else { "#ifdef OSIR_NAX_ACTIVE" };
            let que_nax = if es_bf16 {
                "matrices bfloat NAX"
            } else if memoria.is_empty() {
                "ocho hilos por salida"
            } else {
                "matrices de 8 x 8"
            };
            let mut tags_nax = String::new();
            let cuerpo_nax = if let Some(ref opt) = opt_nax {
                let cond = opt.macro_cond.expect("variante opcional sin macro");
                let _ = writeln!(tags_nax, "\t// {} {} {} {} {cuantas}", opt.tag, opt.hilos, opt.r, opt.t);
                let _ = writeln!(tags_nax, "\t// {} {} {} {} {cuantas}", base_nax.tag, base_nax.hilos, base_nax.r, base_nax.t);
                format!(
                    "#if defined({cond})\n{}\n#else\n{}\n#endif",
                    emite_cuerpo_nax_variante(opt, &sub_decl, base, &n, &siempre),
                    emite_cuerpo_nax_variante(&base_nax, &sub_decl, base, &n, &siempre),
                )
            } else {
                let _ = writeln!(tags_nax, "\t// {} {} {} {} {cuantas}", base_nax.tag, base_nax.hilos, base_nax.r, base_nax.t);
                emite_cuerpo_nax_variante(&base_nax, &sub_decl, base, &n, &siempre)
            };
            let _ = writeln!(
                text,
                "#ifndef OSIR_SHFL_XOR\n#define OSIR_SHFL_XOR\n\
                 template <class T> static inline T osir_shfl_xor(T v, uint o) {{ return simd_shuffle_xor(v, ushort(o)); }}\n\
                 #endif\n\
                 #if defined(OSIR_USE_NAX) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)\n\
                 #if defined(__has_include) && __has_include(<metal_tensor>) && __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)\n\
                 #include <metal_tensor>\n\
                 #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
                 #ifndef OSIR_NAX_ACTIVE\n\
                 #define OSIR_NAX_ACTIVE 1\n\
                 #endif\n\
                 #endif\n\
                 #endif\n\
                 #if defined(OSIR_USE_NAX) && !defined(OSIR_NAX_ACTIVE)\n\
                 #error \"OSIR_USE_NAX definido sin OSIR_NAX_ACTIVE\"\n\
                 #endif\n\
                 // Generic Metal kernel lowered from RVSDG `par_for` in `{fname}`, con ocho cadenas por salida\n\
                 // Buffers: {desc}\n\
                 kernel void {name}(\n\
                 \tdevice {tout}* out_buf [[buffer(0)]],\n\
                 \tconstant uint& n [[buffer(1)]],\n\
                 {extra}\
                 \tuint osir_hilos [[threads_per_grid]],\n\
                 \tuint osir_tid [[thread_position_in_grid]]) {{\n\
                 \t// osir-metal4\n\
                 \t// osir-lanes 32: {que_nax}\n\
                 {tags_nax}\
                 \t// osir-grupo {hilos} {r} {t} {cuantas}: hilos de cada grupo, y sus filas de pesos y de entrada\n\
                 {nax_cond}\n\
                 {cuerpo_nax}\n\
                 #else\n\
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
                 #endif\n\
                 {sub_flag}\
                 }}\n",
                desc = describe(&bufs),
                mas_r = junto_r - 1,
                mas_junto = junto - 1,
                salidas = junto_r * junto_t,
            );
        } else {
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
        }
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
        Some((text, kernel, usa_subn))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_q4f_module() -> (Module, NodeId, RegionId, HashMap<String, TypeExpr>, TypeExpr) {
        let mut m = Module::new("q4f_nax_test".to_string(), 1);
        let sp = Span::default();
        let u32_t = TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap };
        let u64_t = TypeExpr::u64_wrap();
        let f16_t = TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Ieee754 };
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re4 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let sem_w = Some(OpSem::Int(IntSem::Wrap));
        let sem_f = Some(OpSem::Float(FloatSem::Reassoc { ulp: 4 }));
        let var = |s: &str| Expr::Var(s.to_string());
        let u32_lit = |v: u64| Expr::Lit(Literal::UInt(v), Some(u32_t.clone()));
        let add_node = |m: &mut Module, nodes: &mut Vec<NodeId>, b: &str, kind: NodeKind| {
            let id = m.alloc_node(Node { bindings: vec![b.to_string()], kind, span: sp });
            nodes.push(id);
            id
        };

        let mut fnodes = Vec::new();
        add_node(&mut m, &mut fnodes, "j", NodeKind::PrimOp { name: "u32.shr".into(), sem: sem_w.clone(), args: vec![var("p"), u32_lit(3)] });
        add_node(&mut m, &mut fnodes, "wi", NodeKind::PrimOp { name: "u32.add".into(), sem: sem_w.clone(), args: vec![var("wb"), var("j")] });
        add_node(&mut m, &mut fnodes, "wi64", NodeKind::Cast { target_ty: u64_t.clone(), value: var("wi") });
        add_node(&mut m, &mut fnodes, "v", NodeKind::Cast { target_ty: u32_t.clone(), value: Expr::Index(Box::new(var("qw")), Box::new(var("wi64"))) });
        add_node(&mut m, &mut fnodes, "n4", NodeKind::PrimOp { name: "u32.and".into(), sem: None, args: vec![var("p"), u32_lit(7)] });
        add_node(&mut m, &mut fnodes, "sh", NodeKind::PrimOp { name: "u32.shl".into(), sem: sem_w.clone(), args: vec![var("n4"), u32_lit(2)] });
        add_node(&mut m, &mut fnodes, "vs", NodeKind::PrimOp { name: "u32.shr".into(), sem: sem_w.clone(), args: vec![var("v"), var("sh")] });
        add_node(&mut m, &mut fnodes, "q", NodeKind::PrimOp { name: "u32.and".into(), sem: None, args: vec![var("vs"), u32_lit(15)] });
        add_node(&mut m, &mut fnodes, "qf", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("q") });
        add_node(&mut m, &mut fnodes, "g", NodeKind::PrimOp { name: "u32.shr".into(), sem: sem_w.clone(), args: vec![var("p"), u32_lit(8)] });
        add_node(&mut m, &mut fnodes, "gi", NodeKind::PrimOp { name: "u32.add".into(), sem: sem_w.clone(), args: vec![var("gb"), var("g")] });
        add_node(&mut m, &mut fnodes, "gi64", NodeKind::Cast { target_ty: u64_t.clone(), value: var("gi") });
        add_node(&mut m, &mut fnodes, "zh", NodeKind::Cast { target_ty: f16_t.clone(), value: Expr::Index(Box::new(var("zp")), Box::new(var("gi64"))) });
        add_node(&mut m, &mut fnodes, "sh16", NodeKind::Cast { target_ty: f16_t.clone(), value: Expr::Index(Box::new(var("sc")), Box::new(var("gi64"))) });
        add_node(&mut m, &mut fnodes, "z", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("zh") });
        add_node(&mut m, &mut fnodes, "s", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("sh16") });
        add_node(&mut m, &mut fnodes, "c", NodeKind::PrimOp { name: "f32.add".into(), sem: sem_f.clone(), args: vec![var("qf"), var("z")] });
        add_node(&mut m, &mut fnodes, "w", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("c"), var("s")] });
        add_node(&mut m, &mut fnodes, "xi", NodeKind::PrimOp { name: "u32.add".into(), sem: sem_w.clone(), args: vec![var("xb"), var("p")] });
        add_node(&mut m, &mut fnodes, "xi64", NodeKind::Cast { target_ty: u64_t.clone(), value: var("xi") });
        add_node(&mut m, &mut fnodes, "h", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("w"), Expr::Index(Box::new(var("x")), Box::new(var("xi64")))] });
        let fold_body = m.alloc_region(Region {
            nodes: fnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("h"))]),
            term_at: WrittenAt::default(),
        });

        let mut pnodes = Vec::new();
        add_node(&mut m, &mut pnodes, "e32", NodeKind::Cast { target_ty: u32_t.clone(), value: var("e") });
        add_node(&mut m, &mut pnodes, "t", NodeKind::PrimOp { name: "u32.div".into(), sem: sem_w.clone(), args: vec![var("e32"), var("n32")] });
        add_node(&mut m, &mut pnodes, "tb", NodeKind::PrimOp { name: "u32.mul".into(), sem: sem_w.clone(), args: vec![var("t"), var("n32")] });
        add_node(&mut m, &mut pnodes, "o", NodeKind::PrimOp { name: "u32.sub".into(), sem: sem_w.clone(), args: vec![var("e32"), var("tb")] });
        add_node(&mut m, &mut pnodes, "xb", NodeKind::PrimOp { name: "u32.mul".into(), sem: sem_w.clone(), args: vec![var("t"), var("k32")] });
        add_node(&mut m, &mut pnodes, "wb", NodeKind::PrimOp { name: "u32.mul".into(), sem: sem_w.clone(), args: vec![var("o"), var("nw")] });
        add_node(&mut m, &mut pnodes, "gb", NodeKind::PrimOp { name: "u32.mul".into(), sem: sem_w.clone(), args: vec![var("o"), var("ng")] });
        add_node(
            &mut m,
            &mut pnodes,
            "acc",
            NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: f32_re4.clone(),
                start: Expr::Lit(Literal::UInt(0), Some(u32_t.clone())),
                end: var("k32"),
                init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())),
                idx_var: "p".into(),
                body: fold_body,
                lend: Vec::new(),
            },
        );
        add_node(&mut m, &mut pnodes, "r", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("acc") });
        let par_body = m.alloc_region(Region {
            nodes: pnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("r"))]),
            term_at: WrittenAt::default(),
        });

        let mut bnodes = Vec::new();
        add_node(&mut m, &mut bnodes, "k32", NodeKind::Cast { target_ty: u32_t.clone(), value: var("k") });
        add_node(&mut m, &mut bnodes, "n32", NodeKind::Cast { target_ty: u32_t.clone(), value: var("n") });
        add_node(&mut m, &mut bnodes, "nw", NodeKind::PrimOp { name: "u32.shr".into(), sem: sem_w.clone(), args: vec![var("k32"), u32_lit(3)] });
        add_node(&mut m, &mut bnodes, "ng", NodeKind::PrimOp { name: "u32.shr".into(), sem: sem_w, args: vec![var("k32"), u32_lit(8)] });
        let par_nid = add_node(
            &mut m,
            &mut bnodes,
            "s1",
            NodeKind::ParFor {
                out_region: "RY".into(),
                out_slice: var("y"),
                out_state: var("sy"),
                idx_var: "e".into(),
                body: par_body,
            },
        );
        let fn_body = m.alloc_region(Region {
            nodes: bnodes,
            hints: Vec::new(),
            term: Terminator::Return(vec![var("s1")]),
            term_at: WrittenAt::default(),
        });
        let mk_sl = |reg: &str, cap, elem: TypeExpr| TypeExpr::Slice { region: reg.into(), cap, elem: Box::new(elem) };
        let params = vec![
            ("x".into(), mk_sl("RX", CapMode::Shr, f32_ieee.clone())),
            ("qw".into(), mk_sl("RQ", CapMode::Shr, u32_t.clone())),
            ("sc".into(), mk_sl("RS", CapMode::Shr, f16_t.clone())),
            ("zp".into(), mk_sl("RZ", CapMode::Shr, f16_t)),
            ("y".into(), mk_sl("RY", CapMode::Mut, f32_ieee.clone())),
            ("k".into(), u64_t.clone()),
            ("n".into(), u64_t),
            ("sy".into(), TypeExpr::StateToken("RY".into())),
        ];
        let mut types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        types.insert("k32".into(), u32_t.clone());
        types.insert("n32".into(), u32_t.clone());
        types.insert("nw".into(), u32_t.clone());
        types.insert("ng".into(), u32_t);
        m.functions.push(FnDecl {
            name: "llm_linear_q4f_m".into(),
            region_params: vec!["RX".into(), "RQ".into(), "RS".into(), "RZ".into(), "RY".into()],
            params,
            returns: vec![(None, TypeExpr::StateToken("RY".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        (m, par_nid, par_body, types, f32_ieee)
    }

    #[test]
    fn emite_q4f_nax_en_todas_las_formas() {
        let (m, par_nid, par_body, types, out_ty) = mk_q4f_module();
        let func = &m.functions[0];
        let threads = MetalThreads::LenOf("y".into());
        for (idx, &filas) in FORMAS.iter().enumerate() {
            let mut out = MetalOut::default();
            let fl = FnLowerer { m: &m, func, tg: 256, out: &mut out, k_idx: 0, at: None };
            let (msl, _kernel, _subn) = fl
                .matrices(par_nid, ("y", &out_ty), "e", par_body, &types, "osir_loop", &threads, filas)
                .expect("debe emitir kernel Q4F NAX");
            assert!(msl.contains("// osir-metal4"), "forma {idx}: falta osir-metal4");
            assert!(msl.contains("// osir-grupo-nax"), "forma {idx}: falta osir-grupo-nax");
            assert!(msl.contains("const bool osir_swz ="), "forma {idx}: falta reordenamiento Band-8 osir_swz");
            assert!(msl.contains("#ifdef OSIR_NAX_ACTIVE"), "forma {idx}: falta OSIR_NAX_ACTIVE");
            assert!(msl.contains("#else"), "forma {idx}: falta rama #else");
            assert!(
                !msl.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
                "forma {idx}: no se admiten caracteres cirílicos"
            );
            match idx {
                0..=3 => {
                    assert!(msl.contains("simd_sum"), "forma {idx}: falta simd_sum");
                    assert!(msl.contains("osir-grupo-nax 128 16"), "forma {idx}: grupo incorrecto");
                }
                4 => {
                    assert!(msl.contains("#if defined(OSIR_USE_NAX_8X32)"), "forma {idx}: falta guarda OSIR_USE_NAX_8X32");
                    assert!(msl.contains("osir-grupo-nax8 128 32 8"), "forma {idx}: falta osir-grupo-nax8");
                    assert!(msl.contains("osir-grupo-nax 128 32 16"), "forma {idx}: falta respaldo osir-grupo-nax 128 32 16");
                    assert!(msl.contains("matmul2d_descriptor(\n\t\t\t\t8, 32, 128") || msl.contains("matmul2d_descriptor(8, 32, 128"), "forma {idx}: falta descriptor 8x32x128");
                    assert!(msl.contains("matmul2d_descriptor(\n\t\t\t\t16, 32, 128") || msl.contains("matmul2d_descriptor(16, 32, 128"), "forma {idx}: falta descriptor respaldo 16x32x128");
                    assert!(msl.contains("execution_simdgroup"), "forma {idx}: falta execution_simdgroup");
                    assert!(msl.contains("threadgroup half osir_xh[4][8 * 128] __attribute__((aligned(16)));"), "forma {idx}: falta aligned(16) en 8x32");
                    assert!(msl.contains("threadgroup half osir_xh[4][16 * 128] __attribute__((aligned(16)));"), "forma {idx}: falta aligned(16) en respaldo 16x32");
                    assert!(msl.contains("threadgroup float osir_zp[4][32];"), "forma {idx}: falta osir_zp en TG");
                    assert!(msl.contains("threadgroup float osir_sc[4][32];"), "forma {idx}: falta osir_sc en TG");
                    assert!(msl.contains("const device float4*"), "forma {idx}: falta ruta float4");
                    assert!(msl.contains("half4"), "forma {idx}: falta ruta half4");
                    assert!(msl.contains("0x477fe000u"), "forma {idx}: falta umbral bitmask FP16 0x477fe000u");
                    assert!(!msl.contains("osir_tiny("), "forma {idx}: no debe usar osir_tiny en FP16");
                }
                5 => {
                    assert!(msl.contains("matmul2d_descriptor(\n\t\t\t\t16, 32, 128") || msl.contains("matmul2d_descriptor(16, 32, 128"), "forma {idx}: falta descriptor 16x32x128");
                    assert!(msl.contains("execution_simdgroup"), "forma {idx}: falta execution_simdgroup");
                    assert!(msl.contains("osir-grupo-nax 128 32 16"), "forma {idx}: grupo incorrecto");
                    assert!(msl.contains("threadgroup half osir_xh[4][16 * 128] __attribute__((aligned(16)));"), "forma {idx}: falta aligned(16) en 16x32");
                    assert!(msl.contains("threadgroup float osir_zp[4][32];"), "forma {idx}: falta osir_zp en TG");
                    assert!(msl.contains("threadgroup float osir_sc[4][32];"), "forma {idx}: falta osir_sc en TG");
                    assert!(msl.contains("const device float4*"), "forma {idx}: falta ruta float4");
                    assert!(msl.contains("half4"), "forma {idx}: falta ruta half4");
                    assert!(msl.contains("0x477fe000u"), "forma {idx}: falta umbral bitmask FP16 0x477fe000u");
                    assert!(!msl.contains("osir_tiny("), "forma {idx}: no debe usar osir_tiny en FP16");
                }
                6..=7 => {
                    assert!(msl.contains("matmul2d_descriptor(\n\t\t\t\t32, 64, 256") || msl.contains("matmul2d_descriptor(32, 64, 256"), "forma {idx}: falta descriptor 32x64x256");
                    assert!(msl.contains("execution_simdgroups<4>"), "forma {idx}: falta execution_simdgroups<4>");
                    assert!(msl.contains("osir-grupo-nax 128 64 32"), "forma {idx}: grupo incorrecto");
                    assert!(msl.contains("threadgroup half osir_xh[32 * 256] __attribute__((aligned(16)));"), "forma {idx}: falta aligned(16) en 32x64");
                    assert!(msl.contains("threadgroup float osir_zp[64];"), "forma {idx}: falta osir_zp en TG");
                    assert!(msl.contains("threadgroup float osir_sc[64];"), "forma {idx}: falta osir_sc en TG");
                    assert!(msl.contains("const device float4*"), "forma {idx}: falta ruta float4");
                    assert!(msl.contains("half4"), "forma {idx}: falta ruta half4");
                    assert!(msl.contains("0x477fe000u"), "forma {idx}: falta umbral bitmask FP16 0x477fe000u");
                    assert!(!msl.contains("osir_tiny("), "forma {idx}: no debe usar osir_tiny en FP16");
                }
                8 => {
                    assert!(msl.contains("#if defined(OSIR_USE_NAX_64X64)"), "forma {idx}: falta guarda OSIR_USE_NAX_64X64");
                    assert!(msl.contains("osir-grupo-nax64 128 64 64"), "forma {idx}: falta osir-grupo-nax64");
                    assert!(msl.contains("osir-grupo-nax 128 64 32"), "forma {idx}: falta respaldo osir-grupo-nax 128 64 32");
                    assert!(msl.contains("matmul2d_descriptor(\n\t\t\t\t64, 64, 128") || msl.contains("matmul2d_descriptor(64, 64, 128"), "forma {idx}: falta descriptor 64x64x128");
                    assert!(msl.contains("matmul2d_descriptor(\n\t\t\t\t32, 64, 256") || msl.contains("matmul2d_descriptor(32, 64, 256"), "forma {idx}: falta descriptor respaldo 32x64x256");
                    assert!(msl.contains("execution_simdgroups<4>"), "forma {idx}: falta execution_simdgroups<4>");
                    assert!(msl.contains("threadgroup half osir_xh[64 * 128] __attribute__((aligned(16)));"), "forma {idx}: falta aligned(16) en 64x64");
                    assert!(msl.contains("threadgroup half osir_xh[32 * 256] __attribute__((aligned(16)));"), "forma {idx}: falta aligned(16) en respaldo 32x64");
                    assert!(msl.contains("threadgroup float osir_zp[64];"), "forma {idx}: falta osir_zp en TG");
                    assert!(msl.contains("threadgroup float osir_sc[64];"), "forma {idx}: falta osir_sc en TG");
                    assert!(msl.contains("const device float4*"), "forma {idx}: falta ruta float4");
                    assert!(msl.contains("half4"), "forma {idx}: falta ruta half4");
                    assert!(msl.contains("0x477fe000u"), "forma {idx}: falta umbral bitmask FP16 0x477fe000u");
                    assert!(!msl.contains("osir_tiny("), "forma {idx}: no debe usar osir_tiny en FP16");
                }
                _ => unreachable!(),
            }
        }
    }

    fn mk_bf16_module() -> (Module, NodeId, RegionId, HashMap<String, TypeExpr>, TypeExpr) {
        let mut m = Module::new("bf16_nax_test".to_string(), 1);
        let sp = Span::default();
        let u16_t = TypeExpr::Int { signed: false, width: IntWidth::W16, sem: IntSem::Wrap };
        let u32_t = TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap };
        let u64_t = TypeExpr::u64_wrap();
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re4 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let sem_w = Some(OpSem::Int(IntSem::Wrap));
        let sem_f_ieee = Some(OpSem::Float(FloatSem::Ieee754));
        let sem_f_re4 = Some(OpSem::Float(FloatSem::Reassoc { ulp: 4 }));
        let var = |s: &str| Expr::Var(s.to_string());
        let u32_lit = |v: u64| Expr::Lit(Literal::UInt(v), Some(u32_t.clone()));
        let add_node = |m: &mut Module, nodes: &mut Vec<NodeId>, b: &str, kind: NodeKind| {
            let id = m.alloc_node(Node { bindings: vec![b.to_string()], kind, span: sp });
            nodes.push(id);
            id
        };

        let mut fnodes = Vec::new();
        add_node(&mut m, &mut fnodes, "wi", NodeKind::PrimOp { name: "u32.add".into(), sem: sem_w.clone(), args: vec![var("wb"), var("p")] });
        add_node(&mut m, &mut fnodes, "wi64", NodeKind::Cast { target_ty: u64_t.clone(), value: var("wi") });
        add_node(&mut m, &mut fnodes, "wu", NodeKind::Cast { target_ty: u32_t.clone(), value: Expr::Index(Box::new(var("w")), Box::new(var("wi64"))) });
        add_node(&mut m, &mut fnodes, "wbits", NodeKind::PrimOp { name: "u32.shl".into(), sem: sem_w.clone(), args: vec![var("wu"), u32_lit(16)] });
        add_node(&mut m, &mut fnodes, "wf", NodeKind::PrimOp { name: "f32.from_bits".into(), sem: sem_f_ieee, args: vec![var("wbits")] });
        add_node(&mut m, &mut fnodes, "xi", NodeKind::PrimOp { name: "u32.add".into(), sem: sem_w.clone(), args: vec![var("xb"), var("p")] });
        add_node(&mut m, &mut fnodes, "xi64", NodeKind::Cast { target_ty: u64_t.clone(), value: var("xi") });
        add_node(&mut m, &mut fnodes, "h", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f_re4, args: vec![var("wf"), Expr::Index(Box::new(var("x")), Box::new(var("xi64")))] });
        let fold_body = m.alloc_region(Region {
            nodes: fnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("h"))]),
            term_at: WrittenAt::default(),
        });

        let mut pnodes = Vec::new();
        add_node(&mut m, &mut pnodes, "e32", NodeKind::Cast { target_ty: u32_t.clone(), value: var("e") });
        add_node(&mut m, &mut pnodes, "t", NodeKind::PrimOp { name: "u32.div".into(), sem: sem_w.clone(), args: vec![var("e32"), var("n32")] });
        add_node(&mut m, &mut pnodes, "tb", NodeKind::PrimOp { name: "u32.mul".into(), sem: sem_w.clone(), args: vec![var("t"), var("n32")] });
        add_node(&mut m, &mut pnodes, "o", NodeKind::PrimOp { name: "u32.sub".into(), sem: sem_w.clone(), args: vec![var("e32"), var("tb")] });
        add_node(&mut m, &mut pnodes, "xb", NodeKind::PrimOp { name: "u32.mul".into(), sem: sem_w.clone(), args: vec![var("t"), var("k32")] });
        add_node(&mut m, &mut pnodes, "wb", NodeKind::PrimOp { name: "u32.mul".into(), sem: sem_w, args: vec![var("o"), var("k32")] });
        add_node(
            &mut m,
            &mut pnodes,
            "acc",
            NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: f32_re4.clone(),
                start: Expr::Lit(Literal::UInt(0), Some(u32_t.clone())),
                end: var("k32"),
                init: Expr::Lit(Literal::Float(0.0), Some(f32_re4)),
                idx_var: "p".into(),
                body: fold_body,
                lend: Vec::new(),
            },
        );
        add_node(&mut m, &mut pnodes, "r", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("acc") });
        let par_body = m.alloc_region(Region {
            nodes: pnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("r"))]),
            term_at: WrittenAt::default(),
        });

        let mut bnodes = Vec::new();
        add_node(&mut m, &mut bnodes, "k32", NodeKind::Cast { target_ty: u32_t.clone(), value: var("k") });
        add_node(&mut m, &mut bnodes, "n32", NodeKind::Cast { target_ty: u32_t.clone(), value: var("n") });
        let par_nid = add_node(
            &mut m,
            &mut bnodes,
            "s1",
            NodeKind::ParFor {
                out_region: "RY".into(),
                out_slice: var("y"),
                out_state: var("sy"),
                idx_var: "e".into(),
                body: par_body,
            },
        );
        let fn_body = m.alloc_region(Region {
            nodes: bnodes,
            hints: Vec::new(),
            term: Terminator::Return(vec![var("s1")]),
            term_at: WrittenAt::default(),
        });
        let mk_sl = |reg: &str, cap, elem: TypeExpr| TypeExpr::Slice { region: reg.into(), cap, elem: Box::new(elem) };
        let params = vec![
            ("x".into(), mk_sl("RX", CapMode::Shr, f32_ieee.clone())),
            ("w".into(), mk_sl("RW", CapMode::Shr, u16_t)),
            ("y".into(), mk_sl("RY", CapMode::Mut, f32_ieee.clone())),
            ("k".into(), u64_t.clone()),
            ("n".into(), u64_t),
            ("sy".into(), TypeExpr::StateToken("RY".into())),
        ];
        let mut types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        types.insert("k32".into(), u32_t.clone());
        types.insert("n32".into(), u32_t);
        m.functions.push(FnDecl {
            name: "llm_linear_bf16_m".into(),
            region_params: vec!["RX".into(), "RW".into(), "RY".into()],
            params,
            returns: vec![(None, TypeExpr::StateToken("RY".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        (m, par_nid, par_body, types, f32_ieee)
    }

    #[test]
    fn emite_bf16_nax_en_formas_matrices() {
        let (m, par_nid, par_body, types, out_ty) = mk_bf16_module();
        let func = &m.functions[0];
        let threads = MetalThreads::LenOf("y".into());
        for (idx, &filas) in FORMAS.iter().enumerate() {
            let mut out = MetalOut::default();
            let fl = FnLowerer { m: &m, func, tg: 256, out: &mut out, k_idx: 0, at: None };
            let (msl, _kernel, _subn) = fl
                .matrices(par_nid, ("y", &out_ty), "e", par_body, &types, "osir_loop", &threads, filas)
                .expect("debe emitir kernel BF16");
            assert!(!msl.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)), "forma {idx}: no se admiten caracteres cirílicos");
            match idx {
                0..=3 => {
                    assert!(!msl.contains("OSIR_USE_NAX_BF16"), "forma {idx}: debe seguir en Metal 3");
                }
                4 => {
                    assert!(msl.contains("#if defined(OSIR_NAX_ACTIVE) && defined(OSIR_USE_NAX_BF16)"), "forma {idx}: falta guarda OSIR_USE_NAX_BF16");
                    assert!(msl.contains("// osir-grupo-nax-bf16-8 128 32 8"), "forma {idx}: falta tag bf16-8");
                    assert!(msl.contains("// osir-grupo 256 32 8"), "forma {idx}: falta respaldo osir-grupo 256 32 8");
                    assert!(msl.contains("threadgroup bfloat osir_xb[4][8 * 128] __attribute__((aligned(16)));"), "forma {idx}: falta osir_xb 8x32");
                    assert!(msl.contains("threadgroup uint osir_dudas[8];"), "forma {idx}: falta osir_dudas[8]");
                    assert!(msl.contains("osir_bad_out"), "forma {idx}: falta verificación de finitud de salida");
                    assert!(msl.contains("device bfloat"), "forma {idx}: falta tensor device bfloat");
                }
                5 => {
                    assert!(msl.contains("#if defined(OSIR_NAX_ACTIVE) && defined(OSIR_USE_NAX_BF16)"), "forma {idx}: falta guarda OSIR_USE_NAX_BF16");
                    assert!(msl.contains("// osir-grupo-nax-bf16-16 128 32 16"), "forma {idx}: falta tag bf16-16");
                    assert!(msl.contains("// osir-grupo 256 32 16"), "forma {idx}: falta respaldo osir-grupo 256 32 16");
                    assert!(msl.contains("threadgroup bfloat osir_xb[4][16 * 128] __attribute__((aligned(16)));"), "forma {idx}: falta osir_xb 16x32");
                    assert!(msl.contains("threadgroup uint osir_dudas[8];"), "forma {idx}: falta osir_dudas[8]");
                    assert!(msl.contains("osir_bad_out"), "forma {idx}: falta verificación de finitud de salida");
                }
                6..=8 => {
                    assert!(msl.contains("#if defined(OSIR_NAX_ACTIVE) && defined(OSIR_USE_NAX_BF16)"), "forma {idx}: falta guarda OSIR_USE_NAX_BF16");
                    assert!(msl.contains("// osir-grupo-nax-bf16-32 128 64 32"), "forma {idx}: falta tag bf16-32");
                    let respaldo = match idx {
                        6 => "// osir-grupo 256 32 32",
                        7 => "// osir-grupo 256 128 32",
                        8 => "// osir-grupo 256 64 64",
                        _ => unreachable!(),
                    };
                    assert!(msl.contains(respaldo), "forma {idx}: falta respaldo {respaldo}");
                    assert!(msl.contains("threadgroup bfloat osir_xb[32 * 128] __attribute__((aligned(16)));"), "forma {idx}: falta osir_xb 32x64");
                    assert!(msl.contains("threadgroup uint osir_dudas[4];"), "forma {idx}: falta osir_dudas[4]");
                    assert!(msl.contains("execution_simdgroups<4>"), "forma {idx}: falta execution_simdgroups<4>");
                    assert!(msl.contains("3.402823466e38f"), "forma {idx}: falta verificación de finitud de salida");
                }
                _ => unreachable!(),
            }
        }
    }
}
