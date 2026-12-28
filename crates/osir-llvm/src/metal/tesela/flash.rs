//! Atención FlashAttention-2 fundida en Metal 4 NAX para `llm_bloque_flash_gate`.
//!
//! Usa `mpp::tensor_ops::matmul2d` con 4 grupos SIMD (128 hilos) y un bloque de
//! consulta de 32 × 128 frente a bloques de clave/valor de 64 × 128:
//! - `osir_sq`: 32 × 128 `half` = 8.192 B
//! - `osir_kv_raw`: 16.384 B (reutilizado para K, S, V y O)
//! - `osir_sp`: 32 × 64 `half` = 4.096 B
//! - estado softmax por fila y reducción de dudas = 400 B
//! Total: 29.072 B (28,4 KB <= 32 KB).
//!
//! Si `OSIR_USE_NAX_FA` no está activo, las cotas no se cumplen o aparece algún valor
//! no finito o fuera del rango `half`, corre el cuerpo RVSDG exacto elemento a elemento.
//! Los valores `f32` subnormales o diminutos (`|x| < 2^-24`) se truncan a `0.0h`.

use super::*;

/// Nombre de la función RVSDG que dispara la ruta rápida FlashAttention-2 NAX.
const FLASH_FN: &str = "llm_bloque_flash_gate";
/// Nombre de la función RVSDG que dispara la ruta rápida FlashDecoding GQA NAX.
const FLASH_SPLIT_FN: &str = "llm_bloque_flash_split";
/// Nombre de la función RVSDG que dispara la ruta rápida de fusión FlashDecoding + puerta sigmoide.
const FLASH_MERGE_GATE_FN: &str = "llm_bloque_flash_merge_gate";

/// Nombres MSL y de captura ya verificados para `llm_bloque_flash_gate`.
struct FlashInfo {
    q: String,
    q_len: String,
    k: String,
    k_len: String,
    v: String,
    v_len: String,
    r: String,
    r_len: String,
    nkv: String,
    dh: String,
    hd: String,
    hd_buf_idx: usize,
    grp: String,
    l: String,
    nt: String,
    p0: String,
    izq: String,
    der: String,
    ancho: String,
    pga: String,
    scale: String,
}

/// Nombres MSL y de captura ya verificados para `llm_bloque_flash_split`.
struct FlashSplitInfo {
    q: String,
    q_len: String,
    k: String,
    k_len: String,
    v: String,
    v_len: String,
    nkv: String,
    dh: String,
    ht_total: String,
    s_keys: String,
    grp: String,
    l: String,
    nt: String,
    p0: String,
    izq: String,
    der: String,
    scale: String,
}

/// Nombres MSL y de captura ya verificados para `llm_bloque_flash_merge_gate`.
struct FlashMergeGateInfo {
    part: String,
    part_len: String,
    r: String,
    r_len: String,
    hd: String,
    dh: String,
    nt: String,
    ns: String,
    stride: String,
    ancho: String,
    pga: String,
}

fn es_u64_ty(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })
}

fn es_slice_elem(types: &HashMap<String, TypeExpr>, name: &str, pred: impl Fn(&TypeExpr) -> bool) -> bool {
    matches!(types.get(name), Some(TypeExpr::Slice { elem, .. }) if pred(elem))
}

fn es_f16_ty(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Float { width: FloatWidth::F16, .. })
}

fn es_const_u64(e: &Expr, val: u64) -> bool {
    matches!(e, Expr::Lit(Literal::UInt(v), _) if *v == val)
}

fn busca_prim_var(m: &Module, body: RegionId, pred: impl Fn(&str, &[Expr]) -> bool) -> Option<String> {
    for nid in &m.region(body).nodes {
        let node = m.node(*nid);
        let [b] = node.bindings.as_slice() else { continue };
        if let NodeKind::PrimOp { name, args, .. } = &node.kind
            && pred(name.as_str(), args)
        {
            return Some(b.clone());
        }
    }
    None
}

/// Busca el enlace de `u64.div(nh, nkv)` en el cuerpo de la función antes del `par_for`.
fn busca_grp_var(m: &Module, body: RegionId, nh: &str, nkv: &str) -> Option<String> {
    busca_prim_var(m, body, |name, args| {
        name == "u64.div"
            && args.len() == 2
            && matches!((&args[0], &args[1]), (Expr::Var(a), Expr::Var(b)) if a == nh && b == nkv)
    })
}

/// Busca el enlace de `u64.mul(a, b)` en el cuerpo de la función antes del `par_for`.
fn busca_mul_var(m: &Module, body: RegionId, a: &str, b: &str) -> Option<String> {
    busca_prim_var(m, body, |name, args| {
        name == "u64.mul"
            && args.len() == 2
            && (matches!((&args[0], &args[1]), (Expr::Var(x), Expr::Var(y)) if x == a && y == b)
                || matches!((&args[0], &args[1]), (Expr::Var(x), Expr::Var(y)) if x == b && y == a))
    })
}

/// Busca el enlace `s_keys = ceil(ceil(l / 64) / ns) * 64` antes del `par_for`.
fn busca_s_keys_var(m: &Module, body: RegionId, l: &str, ns: &str) -> Option<String> {
    let nblk0 = busca_prim_var(m, body, |name, args| {
        name == "u64.add"
            && args.len() == 2
            && ((matches!(&args[0], Expr::Var(x) if x == l) && es_const_u64(&args[1], 63))
                || (matches!(&args[1], Expr::Var(x) if x == l) && es_const_u64(&args[0], 63)))
    })?;
    let nblk = busca_prim_var(m, body, |name, args| {
        args.len() == 2
            && matches!(&args[0], Expr::Var(x) if x == &nblk0)
            && ((name == "u64.div" && es_const_u64(&args[1], 64))
                || (name == "u64.shr" && es_const_u64(&args[1], 6)))
    })?;
    let ns1 = busca_prim_var(m, body, |name, args| {
        name == "u64.sub"
            && args.len() == 2
            && matches!(&args[0], Expr::Var(x) if x == ns)
            && es_const_u64(&args[1], 1)
    })?;
    let bps0 = busca_prim_var(m, body, |name, args| {
        name == "u64.add"
            && args.len() == 2
            && (matches!((&args[0], &args[1]), (Expr::Var(x), Expr::Var(y)) if x == &nblk && y == &ns1)
                || matches!((&args[0], &args[1]), (Expr::Var(x), Expr::Var(y)) if x == &ns1 && y == &nblk))
    })?;
    let bps = busca_prim_var(m, body, |name, args| {
        name == "u64.div"
            && args.len() == 2
            && matches!((&args[0], &args[1]), (Expr::Var(x), Expr::Var(y)) if x == &bps0 && y == ns)
    })?;
    busca_prim_var(m, body, |name, args| {
        args.len() == 2
            && ((name == "u64.mul"
                && ((matches!(&args[0], Expr::Var(x) if x == &bps) && es_const_u64(&args[1], 64))
                    || (matches!(&args[1], Expr::Var(x) if x == &bps) && es_const_u64(&args[0], 64))))
                || (name == "u64.shl"
                    && matches!(&args[0], Expr::Var(x) if x == &bps)
                    && es_const_u64(&args[1], 6)))
    })
}

impl FnLowerer<'_> {
    /// Emite el kernel Metal 4 NAX FlashAttention-2 o FlashDecoding GQA para
    /// `llm_bloque_flash_gate` / `llm_bloque_flash_split`, o `None` si no coincide.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn flash_attn(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<(String, MetalKernel, bool)> {
        if !is_f32(out_ty) {
            return None;
        }
        match self.func.name.as_str() {
            FLASH_FN => {}
            FLASH_SPLIT_FN => {
                return self.flash_attn_split(nid, (out_name, out_ty), idx_var, body, types, name, threads);
            }
            FLASH_MERGE_GATE_FN => {
                return self.flash_merge_gate(nid, (out_name, out_ty), idx_var, body, types, name, threads);
            }
            _ => return None,
        }
        // Firma: q, k, v, r, og, nh, nkv, dh, hd, l, nt, p0, izq, der, ancho, pga, scale, sy.
        if self.func.params.len() != 18 {
            return None;
        }
        let p = &self.func.params;
        let (q_orig, k_orig, v_orig, r_orig, og_orig) = (&p[0].0, &p[1].0, &p[2].0, &p[3].0, &p[4].0);
        let (nh_orig, nkv_orig, dh_orig, hd_orig) = (&p[5].0, &p[6].0, &p[7].0, &p[8].0);
        let (l_orig, nt_orig, p0_orig, izq_orig, der_orig) = (&p[9].0, &p[10].0, &p[11].0, &p[12].0, &p[13].0);
        let (ancho_orig, pga_orig, scale_orig) = (&p[14].0, &p[15].0, &p[16].0);
        if out_name != og_orig {
            return None;
        }
        if !es_slice_elem(types, q_orig, is_f32)
            || !es_slice_elem(types, k_orig, es_f16_ty)
            || !es_slice_elem(types, v_orig, es_f16_ty)
            || !es_slice_elem(types, r_orig, is_f32)
            || !es_slice_elem(types, og_orig, is_f32)
        {
            return None;
        }
        let grp_orig = busca_grp_var(self.m, self.func.body, nh_orig, nkv_orig)?;

        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        k.locals.insert(idx_var.to_string(), ("idx".into(), TypeExpr::u64_wrap()));
        let ys = k.body(body, &[Some(out_ty.clone())]).ok()?;
        let [(y, yt)] = ys.as_slice() else { return None };
        if k.lanes || k.ty(yt).ok()? != tout || !k.atomic_slices.is_empty() {
            return None;
        }
        k.push(format!("out_buf[gid] = {y};"));
        k.finish();
        let siempre = k.lines.join("\n");

        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        // Reservamos siempre el búfer `trap` para avisar con `OSIR_TRAP_SIEMPRE` al runtime.
        k.traps = true;
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);

        let busca_slice = |orig: &str| -> Option<(String, String)> {
            let (_, msl, _) = k.slices.iter().find(|(o, _, _)| o == orig)?;
            if k.fe3(orig) || k.atomic_slices.contains_key(msl) {
                return None;
            }
            bufs.iter().any(|b| *b == MetalBuffer::Slice { name: orig.to_string(), write: false }).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Len(orig.to_string())).then_some(())?;
            Some((msl.clone(), format!("{msl}_len")))
        };
        let busca_cap_u64 = |orig: &str| -> Option<String> {
            let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
            es_u64_ty(ty).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
            Some(msl.clone())
        };
        let busca_cap_f32 = |orig: &str| -> Option<String> {
            let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
            is_f32(ty).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
            Some(msl.clone())
        };

        let (q, q_len) = busca_slice(q_orig)?;
        let (kv_k, k_len) = busca_slice(k_orig)?;
        let (kv_v, v_len) = busca_slice(v_orig)?;
        let (r, r_len) = busca_slice(r_orig)?;
        let hd_buf_idx = bufs.iter().position(|b| *b == MetalBuffer::Capture(hd_orig.clone()))?;

        let info = FlashInfo {
            q,
            q_len,
            k: kv_k,
            k_len,
            v: kv_v,
            v_len,
            r,
            r_len,
            nkv: busca_cap_u64(nkv_orig)?,
            dh: busca_cap_u64(dh_orig)?,
            hd: busca_cap_u64(hd_orig)?,
            hd_buf_idx,
            grp: busca_cap_u64(&grp_orig)?,
            l: busca_cap_u64(l_orig)?,
            nt: busca_cap_u64(nt_orig)?,
            p0: busca_cap_u64(p0_orig)?,
            izq: busca_cap_u64(izq_orig)?,
            der: busca_cap_u64(der_orig)?,
            ancho: busca_cap_u64(ancho_orig)?,
            pga: busca_cap_u64(pga_orig)?,
            scale: busca_cap_f32(scale_orig)?,
        };

        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let cuerpo_nax = emite_cuerpo_flash_nax(&info);
        let siempre_name = format!("{name}_siempre");
        let fname = &self.func.name;
        let desc = describe(&bufs);
        let hd_idx = info.hd_buf_idx;

        let mut text = String::new();
        let _ = writeln!(
            text,
            "#include <metal_stdlib>\n\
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
             // Kernel FlashAttention-2 NAX bajado desde `par_for` en `{fname}`\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]],\n\
             \tuint osir_tgid [[threadgroup_position_in_grid]],\n\
             \tuint osir_num_tg [[threadgroups_per_grid]],\n\
             \tuint osir_tg_lid [[thread_index_in_threadgroup]],\n\
             \tuint osir_tg_size [[threads_per_threadgroup]]) {{\n\
             \t// osir-metal4\n\
             \t// osir-siempre\n\
             \t// osir-grupo-nax-fa 128 128 32 @{hd_idx}\n\
             \t// osir-grupo 256 128 32 @{hd_idx}\n\
             \tconst ulong osir_lo = {base};\n\
             #if defined(OSIR_NAX_ACTIVE) && defined(OSIR_USE_NAX_FA)\n\
             \t(void)osir_hilos;\n\
             \t(void)osir_tid;\n\
             {cuerpo_nax}\n\
             #else\n\
             \t(void)osir_tgid;\n\
             \t(void)osir_num_tg;\n\
             \t(void)osir_tg_lid;\n\
             \t(void)osir_tg_size;\n\
             {sub_decl}\
             \tfor (ulong osir_k = (ulong)osir_tid; osir_k < (ulong)n; osir_k += (ulong)osir_hilos) {{\n\
             \t\tconst uint gid = (uint)osir_k;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t}}\n\
             {sub_flag}\
             #endif\n\
             }}\n\
             kernel void {siempre_name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]],\n\
             \tuint osir_tgid [[threadgroup_position_in_grid]],\n\
             \tuint osir_num_tg [[threadgroups_per_grid]],\n\
             \tuint osir_tg_lid [[thread_index_in_threadgroup]],\n\
             \tuint osir_tg_size [[threads_per_threadgroup]]) {{\n\
             \t(void)osir_tgid;\n\
             \t(void)osir_num_tg;\n\
             \t(void)osir_tg_lid;\n\
             \t(void)osir_tg_size;\n\
             {sub_decl}\
             \tconst ulong osir_lo = {base};\n\
             \tfor (ulong osir_k = (ulong)osir_tid; osir_k < (ulong)n; osir_k += (ulong)osir_hilos) {{\n\
             \t\tconst uint gid = (uint)osir_k;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}"
        );

        let kernel = MetalKernel {
            function: fname.clone(),
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 32,
            tile: 32 * 128,
        };
        Some((text, kernel, k.subn))
    }

    /// Emite el kernel Metal 4 NAX FlashDecoding dividido y empaquetado por GQA
    /// para `llm_bloque_flash_split`, o `None` si no coincide con la firma esperada.
    #[allow(clippy::too_many_arguments)]
    fn flash_attn_split(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<(String, MetalKernel, bool)> {
        // Firma: q, k, v, part, nh, nkv, dh, l, nt, p0, izq, der, ns, scale, sp.
        if self.func.params.len() != 15 {
            return None;
        }
        let p = &self.func.params;
        let (q_orig, k_orig, v_orig, part_orig) = (&p[0].0, &p[1].0, &p[2].0, &p[3].0);
        let (nh_orig, nkv_orig, dh_orig) = (&p[4].0, &p[5].0, &p[6].0);
        let (l_orig, nt_orig, p0_orig, izq_orig, der_orig) = (&p[7].0, &p[8].0, &p[9].0, &p[10].0, &p[11].0);
        let (ns_orig, scale_orig) = (&p[12].0, &p[13].0);
        if out_name != part_orig {
            return None;
        }
        if !es_slice_elem(types, q_orig, is_f32)
            || !es_slice_elem(types, k_orig, es_f16_ty)
            || !es_slice_elem(types, v_orig, es_f16_ty)
            || !es_slice_elem(types, part_orig, is_f32)
            || !es_u64_ty(&p[4].1)
            || !es_u64_ty(&p[12].1)
        {
            return None;
        }
        let grp_orig = busca_grp_var(self.m, self.func.body, nh_orig, nkv_orig)?;
        let ht_total_orig = busca_mul_var(self.m, self.func.body, nh_orig, nt_orig)?;
        let s_keys_orig = busca_s_keys_var(self.m, self.func.body, l_orig, ns_orig)?;

        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        k.locals.insert(idx_var.to_string(), ("idx".into(), TypeExpr::u64_wrap()));
        let ys = k.body(body, &[Some(out_ty.clone())]).ok()?;
        let [(y, yt)] = ys.as_slice() else { return None };
        if k.lanes || k.ty(yt).ok()? != tout || !k.atomic_slices.is_empty() {
            return None;
        }
        k.push(format!("out_buf[gid] = {y};"));
        k.finish();
        let siempre = k.lines.join("\n");

        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        // Reservamos siempre el búfer `trap` para avisar con `OSIR_TRAP_SIEMPRE` al runtime.
        k.traps = true;
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);

        let busca_slice = |orig: &str| -> Option<(String, String)> {
            let (_, msl, _) = k.slices.iter().find(|(o, _, _)| o == orig)?;
            if k.fe3(orig) || k.atomic_slices.contains_key(msl) {
                return None;
            }
            bufs.iter().any(|b| *b == MetalBuffer::Slice { name: orig.to_string(), write: false }).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Len(orig.to_string())).then_some(())?;
            Some((msl.clone(), format!("{msl}_len")))
        };
        let busca_cap_u64 = |orig: &str| -> Option<String> {
            let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
            es_u64_ty(ty).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
            Some(msl.clone())
        };
        let busca_cap_f32 = |orig: &str| -> Option<String> {
            let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
            is_f32(ty).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
            Some(msl.clone())
        };

        let (q, q_len) = busca_slice(q_orig)?;
        let (kv_k, k_len) = busca_slice(k_orig)?;
        let (kv_v, v_len) = busca_slice(v_orig)?;

        let info = FlashSplitInfo {
            q,
            q_len,
            k: kv_k,
            k_len,
            v: kv_v,
            v_len,
            nkv: busca_cap_u64(nkv_orig)?,
            dh: busca_cap_u64(dh_orig)?,
            ht_total: busca_cap_u64(&ht_total_orig)?,
            s_keys: busca_cap_u64(&s_keys_orig)?,
            grp: busca_cap_u64(&grp_orig)?,
            l: busca_cap_u64(l_orig)?,
            nt: busca_cap_u64(nt_orig)?,
            p0: busca_cap_u64(p0_orig)?,
            izq: busca_cap_u64(izq_orig)?,
            der: busca_cap_u64(der_orig)?,
            scale: busca_cap_f32(scale_orig)?,
        };

        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let cuerpo_nax = emite_cuerpo_flash_split_nax(&info);
        let siempre_name = format!("{name}_siempre");
        let fname = &self.func.name;
        let desc = describe(&bufs);

        let mut text = String::new();
        let _ = writeln!(
            text,
            "#include <metal_stdlib>\n\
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
             // Kernel FlashDecoding GQA NAX bajado desde `par_for` en `{fname}`\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]],\n\
             \tuint osir_tgid [[threadgroup_position_in_grid]],\n\
             \tuint osir_num_tg [[threadgroups_per_grid]],\n\
             \tuint osir_tg_lid [[thread_index_in_threadgroup]],\n\
             \tuint osir_tg_size [[threads_per_threadgroup]]) {{\n\
             \t// osir-metal4\n\
             \t// osir-siempre\n\
             \t// osir-grupo-nax-fa 128 130 4 130\n\
             \t// osir-grupo 256 130 16 130\n\
             \tconst ulong osir_lo = {base};\n\
             #if defined(OSIR_NAX_ACTIVE) && defined(OSIR_USE_NAX_FA)\n\
             \t(void)osir_hilos;\n\
             \t(void)osir_tid;\n\
             {cuerpo_nax}\n\
             #else\n\
             \t(void)osir_tgid;\n\
             \t(void)osir_num_tg;\n\
             \t(void)osir_tg_lid;\n\
             \t(void)osir_tg_size;\n\
             {sub_decl}\
             \tfor (ulong osir_k = (ulong)osir_tid; osir_k < (ulong)n; osir_k += (ulong)osir_hilos) {{\n\
             \t\tconst uint gid = (uint)osir_k;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t}}\n\
             {sub_flag}\
             #endif\n\
             }}\n\
             kernel void {siempre_name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]],\n\
             \tuint osir_tgid [[threadgroup_position_in_grid]],\n\
             \tuint osir_num_tg [[threadgroups_per_grid]],\n\
             \tuint osir_tg_lid [[thread_index_in_threadgroup]],\n\
             \tuint osir_tg_size [[threads_per_threadgroup]]) {{\n\
             \t(void)osir_tgid;\n\
             \t(void)osir_num_tg;\n\
             \t(void)osir_tg_lid;\n\
             \t(void)osir_tg_size;\n\
             {sub_decl}\
             \tconst ulong osir_lo = {base};\n\
             \tfor (ulong osir_k = (ulong)osir_tid; osir_k < (ulong)n; osir_k += (ulong)osir_hilos) {{\n\
             \t\tconst uint gid = (uint)osir_k;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}"
        );

        let kernel = MetalKernel {
            function: fname.clone(),
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 32,
            tile: 4 * 130,
        };
        Some((text, kernel, k.subn))
    }

    /// Emite el kernel Metal de 1 grupo SIMD (32 hilos, sin barreras TG para `ns <= 32`)
    /// para `llm_bloque_flash_merge_gate`, con respaldo separado `osir_loop_siempre`.
    #[allow(clippy::too_many_arguments)]
    fn flash_merge_gate(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<(String, MetalKernel, bool)> {
        // Firma: part, r, og, nh, nt, dh, ns, ancho, pga, sy.
        if self.func.params.len() != 10 {
            return None;
        }
        let p = &self.func.params;
        let (part_orig, r_orig, og_orig) = (&p[0].0, &p[1].0, &p[2].0);
        let (nh_orig, nt_orig, dh_orig, ns_orig) = (&p[3].0, &p[4].0, &p[5].0, &p[6].0);
        let (ancho_orig, pga_orig) = (&p[7].0, &p[8].0);
        if out_name != og_orig {
            return None;
        }
        let es_slice_f32_ty = |t: &TypeExpr| matches!(t, TypeExpr::Slice { elem, .. } if is_f32(elem));
        // Verificamos tipos contra `self.func.params[i].1`, ya que `types` omite los parámetros
        // no capturados dentro del `par_for` (como `nh` y `og`).
        if !es_slice_f32_ty(&p[0].1)
            || !es_slice_f32_ty(&p[1].1)
            || !es_slice_f32_ty(&p[2].1)
            || !es_u64_ty(&p[3].1)
            || !es_u64_ty(&p[4].1)
            || !es_u64_ty(&p[5].1)
            || !es_u64_ty(&p[6].1)
            || !es_u64_ty(&p[7].1)
            || !es_u64_ty(&p[8].1)
        {
            return None;
        }
        let hd_orig = busca_mul_var(self.m, self.func.body, nh_orig, dh_orig)?;
        let ht_total_orig = busca_mul_var(self.m, self.func.body, nh_orig, nt_orig)?;
        let stride_orig = busca_prim_var(self.m, self.func.body, |op, args| {
            op == "u64.mul"
                && args.len() == 2
                && ((matches!(&args[0], Expr::Var(x) if x == &ht_total_orig) && es_const_u64(&args[1], 130))
                    || (matches!(&args[1], Expr::Var(x) if x == &ht_total_orig) && es_const_u64(&args[0], 130)))
        })?;

        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        k.locals.insert(idx_var.to_string(), ("idx".into(), TypeExpr::u64_wrap()));
        let ys = k.body(body, &[Some(out_ty.clone())]).ok()?;
        let [(y, yt)] = ys.as_slice() else { return None };
        if k.lanes || k.ty(yt).ok()? != tout || !k.atomic_slices.is_empty() {
            return None;
        }
        k.push(format!("out_buf[gid] = {y};"));
        k.finish();
        let siempre = k.lines.join("\n");

        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        // Reservamos siempre el búfer `trap` para avisar con `OSIR_TRAP_SIEMPRE` al runtime.
        k.traps = true;
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);
        if bufs.len() > 30 {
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
        let busca_cap_u64 = |orig: &str| -> Option<String> {
            let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
            es_u64_ty(ty).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
            Some(msl.clone())
        };

        let (part, part_len) = busca_slice(part_orig)?;
        let (r, r_len) = busca_slice(r_orig)?;

        let info = FlashMergeGateInfo {
            part,
            part_len,
            r,
            r_len,
            hd: busca_cap_u64(&hd_orig)?,
            dh: busca_cap_u64(dh_orig)?,
            nt: busca_cap_u64(nt_orig)?,
            ns: busca_cap_u64(ns_orig)?,
            stride: busca_cap_u64(&stride_orig)?,
            ancho: busca_cap_u64(ancho_orig)?,
            pga: busca_cap_u64(pga_orig)?,
        };

        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let cuerpo = emite_cuerpo_flash_merge_gate(&info);
        let siempre_name = format!("{name}_siempre");
        let fname = &self.func.name;
        let desc = describe(&bufs);

        let mut text = String::new();
        // `// osir-grupo 32 128 1 128`: 1 grupo SIMD de 32 hilos por cada `(h, t)` (128 floats en `og`).
        let _ = writeln!(
            text,
            "// Kernel FlashDecoding merge+gate de 1 grupo SIMD bajado desde `par_for` en `{fname}`\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]],\n\
             \tuint osir_tgid [[threadgroup_position_in_grid]],\n\
             \tuint osir_num_tg [[threadgroups_per_grid]],\n\
             \tuint osir_tg_lid [[thread_index_in_threadgroup]],\n\
             \tuint osir_tg_size [[threads_per_threadgroup]]) {{\n\
             \t// osir-siempre\n\
             \t// osir-lanes 32\n\
             \t// osir-grupo 32 128 1 128\n\
             \t(void)osir_hilos;\n\
             \t(void)osir_tid;\n\
             \tconst ulong osir_lo = {base};\n\
             {cuerpo}\n\
             }}\n\
             kernel void {siempre_name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]],\n\
             \tuint osir_tgid [[threadgroup_position_in_grid]],\n\
             \tuint osir_num_tg [[threadgroups_per_grid]],\n\
             \tuint osir_tg_lid [[thread_index_in_threadgroup]],\n\
             \tuint osir_tg_size [[threads_per_threadgroup]]) {{\n\
             \t(void)osir_tgid;\n\
             \t(void)osir_num_tg;\n\
             \t(void)osir_tg_lid;\n\
             \t(void)osir_tg_size;\n\
             {sub_decl}\
             \tconst ulong osir_lo = {base};\n\
             \tfor (ulong osir_k = (ulong)osir_tid; osir_k < (ulong)n; osir_k += (ulong)osir_hilos) {{\n\
             \t\tconst uint gid = (uint)osir_k;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}"
        );

        let kernel = MetalKernel {
            function: fname.clone(),
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 32,
            tile: 128,
        };
        Some((text, kernel, k.subn))
    }
}

/// Emite el cuerpo de FlashAttention-2 con `matmul2d` de Metal 4 NAX (32 × 64 × 128).
/// Si las cotas no se cumplen o aparece duda, marca `OSIR_TRAP_SIEMPRE` (1u << 30) y retorna
/// de forma uniforme en todo el grupo de hilos para repetir en `osir_loop_siempre`.
fn emite_cuerpo_flash_nax(f: &FlashInfo) -> String {
    format!(
        "\tthreadgroup half osir_sq[32 * 128] __attribute__((aligned(16)));\n\
         \tthreadgroup uchar osir_kv_raw[16384] __attribute__((aligned(16)));\n\
         \tthreadgroup half osir_sp[32 * 64] __attribute__((aligned(16)));\n\
         \tthreadgroup float osir_row_m[32];\n\
         \tthreadgroup float osir_row_l[32];\n\
         \tthreadgroup float osir_row_scale[32];\n\
         \tthreadgroup uint osir_dudas[4];\n\
         \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
         \tconst ulong osir_hd = (ulong)({hd});\n\
         \tconst ulong osir_nh = (osir_hd >> 7u);\n\
         \tconst ulong osir_nkv = (ulong)({nkv});\n\
         \tconst ulong osir_dh = (ulong)({dh});\n\
         \tconst ulong osir_grp = (ulong)({grp});\n\
         \tconst ulong osir_l = (ulong)({l});\n\
         \tconst ulong osir_nt = (ulong)({nt});\n\
         \tconst ulong osir_p0 = (ulong)({p0});\n\
         \tconst ulong osir_izq = (ulong)({izq});\n\
         \tconst ulong osir_der = (ulong)({der});\n\
         \tconst ulong osir_ancho = (ulong)({ancho});\n\
         \tconst ulong osir_pga = (ulong)({pga});\n\
         \tconst float osir_scale = (float)({scale});\n\
         \tconst bool osir_fa_dims =\n\
         \t\tosir_dh == 128ul &&\n\
         \t\tosir_tg_size == 128u && osir_num_tg > 0u &&\n\
         \t\tosir_hd > 0ul && (osir_hd & 127ul) == 0ul &&\n\
         \t\tosir_nh > 0ul && osir_nkv > 0ul &&\n\
         \t\t(osir_nh % osir_nkv) == 0ul &&\n\
         \t\tosir_grp == (osir_nh / osir_nkv) &&\n\
         \t\tosir_nt > 0ul && osir_l > 0ul &&\n\
         \t\tosir_nt <= 65536ul && osir_l <= 1048576ul &&\n\
         \t\tosir_nh <= 4096ul &&\n\
         \t\tosir_p0 <= 1073741824ul && osir_izq <= 1073741824ul && osir_der <= 1073741824ul &&\n\
         \t\tosir_lo == 0ul && osir_hi == osir_nt * osir_hd && osir_hi <= 4294967295ul &&\n\
         \t\tisfinite(osir_scale) && isfinite(osir_scale * 1.4426950408889634f);\n\
         \tconst bool osir_fa_ok = osir_fa_dims &&\n\
         \t\t({q_len} >= osir_nh * osir_nt * 128ul) &&\n\
         \t\t({k_len} >= osir_l * osir_nkv * 128ul) &&\n\
         \t\t({v_len} >= osir_l * osir_nkv * 128ul) &&\n\
         \t\t(osir_pga <= 4294967295ul && osir_ancho <= 4294967295ul) &&\n\
         \t\t(osir_pga + osir_hd <= 4294967295ul) &&\n\
         \t\t((osir_nt - 1ul) * osir_ancho + osir_pga + osir_hd <= {r_len});\n\
         \tif (osir_fa_ok) {{\n\
         \t\tconst uint osir_lid = osir_tg_lid;\n\
         \t\tconst uint osir_lane = osir_tg_lid % 32u;\n\
         \t\tconst uint osir_sg = osir_lid / 32u;\n\
         \t\tconst float osir_scale_log2 = osir_scale * 1.4426950408889634f;\n\
         \t\tconst ulong osir_total_tiles = osir_nh * ((osir_nt + 31ul) / 32ul);\n\
         \t\tconst bool osir_q_aligned = (((ulong)(const device void*)({q})) & 15ul) == 0ul;\n\
         \t\tconst bool osir_k_aligned = (((ulong)(const device void*)({k})) & 7ul) == 0ul;\n\
         \t\tconst bool osir_v_aligned = (((ulong)(const device void*)({v})) & 7ul) == 0ul;\n\
         \t\tconstexpr auto osir_desc_qk = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t32, 64, 128, false, true, false,\n\
         \t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
         \t\tconstexpr auto osir_desc_pv = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t32, 128, 64, false, false, false,\n\
         \t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         \t\tmpp::tensor_ops::matmul2d<osir_desc_qk, metal::execution_simdgroups<4>> osir_op_qk;\n\
         \t\tmpp::tensor_ops::matmul2d<osir_desc_pv, metal::execution_simdgroups<4>> osir_op_pv;\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tQ(osir_sq, dextents<int, 2>(128, 32));\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tK((threadgroup half*)osir_kv_raw, dextents<int, 2>(128, 64));\n\
         \t\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> osir_tS((threadgroup float*)osir_kv_raw, dextents<int, 2>(64, 32));\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tP(osir_sp, dextents<int, 2>(64, 32));\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tV((threadgroup half*)osir_kv_raw, dextents<int, 2>(128, 64));\n\
         \t\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> osir_tO((threadgroup float*)osir_kv_raw, dextents<int, 2>(128, 32));\n\
         \t\tthreadgroup float* osir_sbuf = (threadgroup float*)osir_kv_raw;\n\
         \t\tthreadgroup float* osir_obuf = (threadgroup float*)osir_kv_raw;\n\
         \t\tfor (ulong osir_k_tile = (ulong)osir_tgid; osir_k_tile < osir_total_tiles; osir_k_tile += (ulong)osir_num_tg) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconst ulong osir_h = osir_k_tile % osir_nh;\n\
         \t\t\tconst ulong osir_t0 = (osir_k_tile / osir_nh) * 32ul;\n\
         \t\t\tconst ulong osir_kv_h = osir_h / osir_grp;\n\
         \t\t\tconst uint osir_qrow = osir_lid >> 2u;\n\
         \t\t\tconst uint osir_qseg = osir_lid & 3u;\n\
         \t\t\tconst ulong osir_qt = osir_t0 + (ulong)osir_qrow;\n\
         \t\t\tthreadgroup half* osir_qhp = osir_sq + osir_qrow * 128u + osir_qseg * 32u;\n\
         \t\t\tif (osir_qt < osir_nt) {{\n\
         \t\t\t\tconst ulong osir_qbase = (osir_h * osir_nt + osir_qt) * 128ul + (ulong)(osir_qseg * 32u);\n\
         \t\t\t\tif (osir_q_aligned) {{\n\
         \t\t\t\t\tconst device float4* osir_q4 = (const device float4*)({q} + osir_qbase);\n\
         \t\t\t\t\tthreadgroup half4* osir_qh4 = (threadgroup half4*)osir_qhp;\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 8u; ++osir_d) {{\n\
         \t\t\t\t\t\tconst float4 osir_qv = osir_q4[osir_d];\n\
         \t\t\t\t\t\tosir_bad |= uint(!(abs(osir_qv.x) <= 65504.0f)) | uint(!(abs(osir_qv.y) <= 65504.0f)) | uint(!(abs(osir_qv.z) <= 65504.0f)) | uint(!(abs(osir_qv.w) <= 65504.0f));\n\
         \t\t\t\t\t\tosir_qh4[osir_d] = half4(osir_qv);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 32u; ++osir_d) {{\n\
         \t\t\t\t\t\tconst float osir_qv = {q}[osir_qbase + (ulong)osir_d];\n\
         \t\t\t\t\t\tosir_bad |= uint(!(abs(osir_qv) <= 65504.0f));\n\
         \t\t\t\t\t\tosir_qhp[osir_d] = half(osir_qv);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t}} else {{\n\
         \t\t\t\tthreadgroup half4* osir_qh4 = (threadgroup half4*)osir_qhp;\n\
         \t\t\t\tfor (uint osir_d = 0u; osir_d < 8u; ++osir_d) osir_qh4[osir_d] = half4(0.0h);\n\
         \t\t\t}}\n\
         \t\t\tif (osir_lid < 32u) {{\n\
         \t\t\t\tosir_row_m[osir_lid] = -INFINITY;\n\
         \t\t\t\tosir_row_l[osir_lid] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tauto osir_cS = osir_op_qk.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tQ)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tK)>, float>();\n\
         \t\t\tauto osir_cO = osir_op_pv.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tP)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tV)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_cO.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_cO.is_valid_element(osir_i)) osir_cO[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tconst ulong osir_tp_min = osir_t0 + osir_p0;\n\
         \t\t\tconst ulong osir_tp_max = min(osir_t0 + 31ul, osir_nt - 1ul) + osir_p0;\n\
         \t\t\tconst ulong osir_j_lo = (osir_izq > 0ul && osir_tp_min >= osir_izq) ? ((osir_tp_min - osir_izq + 1ul) & ~63ul) : 0ul;\n\
         \t\t\tconst ulong osir_j_hi = (osir_der <= osir_l && osir_tp_max <= osir_l - osir_der) ? (osir_tp_max + osir_der) : osir_l;\n\
         \t\t\tconst uint osir_krow = osir_lid >> 1u;\n\
         \t\t\tconst uint osir_kseg = osir_lid & 1u;\n\
         \t\t\tconst ulong osir_tp_row = osir_t0 + (ulong)osir_qrow + osir_p0;\n\
         \t\t\tfor (ulong osir_j0 = osir_j_lo; osir_j0 < osir_j_hi; osir_j0 += 64ul) {{\n\
         \t\t\t\tconst ulong osir_j_ld = osir_j0 + (ulong)osir_krow;\n\
         \t\t\t\tthreadgroup half* osir_khp = ((threadgroup half*)osir_kv_raw) + osir_krow * 128u + osir_kseg * 64u;\n\
         \t\t\t\tif (osir_j_ld < osir_l) {{\n\
         \t\t\t\t\tconst ulong osir_kbase = (osir_j_ld * osir_nkv + osir_kv_h) * 128ul + (ulong)(osir_kseg * 64u);\n\
         \t\t\t\t\tif (osir_k_aligned) {{\n\
         \t\t\t\t\t\tconst device half4* osir_k4 = (const device half4*)({k} + osir_kbase);\n\
         \t\t\t\t\t\tthreadgroup half4* osir_kh4 = (threadgroup half4*)osir_khp;\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half4 osir_kv = osir_k4[osir_d];\n\
         \t\t\t\t\t\t\tconst float4 osir_kf = float4(osir_kv);\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_kf.x) <= 65504.0f)) | uint(!(abs(osir_kf.y) <= 65504.0f)) | uint(!(abs(osir_kf.z) <= 65504.0f)) | uint(!(abs(osir_kf.w) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_kh4[osir_d] = osir_kv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}} else {{\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 64u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half osir_kv = {k}[osir_kbase + (ulong)osir_d];\n\
         \t\t\t\t\t\t\tconst float osir_kf = (float)osir_kv;\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_kf) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_khp[osir_d] = osir_kv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tthreadgroup half4* osir_kh4 = (threadgroup half4*)osir_khp;\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) osir_kh4[osir_d] = half4(0.0h);\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tosir_op_qk.run(osir_tQ, osir_tK, osir_cS);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tosir_cS.store(osir_tS);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tconst float osir_m_old = osir_row_m[osir_qrow];\n\
         \t\t\t\tfloat osir_sv_arr[16];\n\
         \t\t\t\tbool osir_vis_arr[16];\n\
         \t\t\t\tfloat osir_m_blk = -INFINITY;\n\
         \t\t\t\tfor (uint osir_cc = 0u; osir_cc < 16u; ++osir_cc) {{\n\
         \t\t\t\t\tconst uint osir_col = osir_qseg * 16u + osir_cc;\n\
         \t\t\t\t\tconst ulong osir_j = osir_j0 + (ulong)osir_col;\n\
         \t\t\t\t\tconst bool osir_vis = (osir_j < osir_l) && (osir_tp_row < osir_j + osir_izq) && (osir_j < osir_tp_row + osir_der);\n\
         \t\t\t\t\tconst float osir_sv = osir_vis ? (osir_sbuf[osir_qrow * 64u + osir_col] * osir_scale_log2) : -INFINITY;\n\
         \t\t\t\t\tosir_vis_arr[osir_cc] = osir_vis;\n\
         \t\t\t\t\tosir_sv_arr[osir_cc] = osir_sv;\n\
         \t\t\t\t\tif (osir_vis) osir_m_blk = max(osir_m_blk, osir_sv);\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_m_blk = max(osir_m_blk, simd_shuffle_xor(osir_m_blk, ushort(1)));\n\
         \t\t\t\tosir_m_blk = max(osir_m_blk, simd_shuffle_xor(osir_m_blk, ushort(2)));\n\
         \t\t\t\tconst float osir_m_new = max(osir_m_old, osir_m_blk);\n\
         \t\t\t\tconst float osir_scale_old = (osir_m_old == -INFINITY) ? 0.0f : fast::exp2(osir_m_old - osir_m_new);\n\
         \t\t\t\tfloat osir_l_blk = 0.0f;\n\
         \t\t\t\tfor (uint osir_cc = 0u; osir_cc < 16u; ++osir_cc) {{\n\
         \t\t\t\t\tconst float osir_pv = (!osir_vis_arr[osir_cc] || osir_m_new == -INFINITY) ? 0.0f : fast::exp2(osir_sv_arr[osir_cc] - osir_m_new);\n\
         \t\t\t\t\tosir_sp[osir_qrow * 64u + osir_qseg * 16u + osir_cc] = half(osir_pv);\n\
         \t\t\t\t\tosir_l_blk += osir_pv;\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_l_blk += simd_shuffle_xor(osir_l_blk, ushort(1));\n\
         \t\t\t\tosir_l_blk += simd_shuffle_xor(osir_l_blk, ushort(2));\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tif (osir_qseg == 0u) {{\n\
         \t\t\t\t\tosir_row_m[osir_qrow] = osir_m_new;\n\
         \t\t\t\t\tosir_row_l[osir_qrow] = osir_row_l[osir_qrow] * osir_scale_old + osir_l_blk;\n\
         \t\t\t\t\tosir_row_scale[osir_qrow] = osir_scale_old;\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_cO.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_cO.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tconst uint osir_rt = (uint)osir_cO.get_multidimensional_index(osir_i)[1];\n\
         \t\t\t\t\t\tosir_cO[osir_i] *= osir_row_scale[osir_rt];\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup half* osir_vhp = ((threadgroup half*)osir_kv_raw) + osir_krow * 128u + osir_kseg * 64u;\n\
         \t\t\t\tif (osir_j_ld < osir_l) {{\n\
         \t\t\t\t\tconst ulong osir_vbase = (osir_j_ld * osir_nkv + osir_kv_h) * 128ul + (ulong)(osir_kseg * 64u);\n\
         \t\t\t\t\tif (osir_v_aligned) {{\n\
         \t\t\t\t\t\tconst device half4* osir_v4 = (const device half4*)({v} + osir_vbase);\n\
         \t\t\t\t\t\tthreadgroup half4* osir_vh4 = (threadgroup half4*)osir_vhp;\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half4 osir_vv = osir_v4[osir_d];\n\
         \t\t\t\t\t\t\tconst float4 osir_vf = float4(osir_vv);\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_vf.x) <= 65504.0f)) | uint(!(abs(osir_vf.y) <= 65504.0f)) | uint(!(abs(osir_vf.z) <= 65504.0f)) | uint(!(abs(osir_vf.w) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_vh4[osir_d] = osir_vv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}} else {{\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 64u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half osir_vv = {v}[osir_vbase + (ulong)osir_d];\n\
         \t\t\t\t\t\t\tconst float osir_vf = (float)osir_vv;\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_vf) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_vhp[osir_d] = osir_vv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tthreadgroup half4* osir_vh4 = (threadgroup half4*)osir_vhp;\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) osir_vh4[osir_d] = half4(0.0h);\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tosir_op_pv.run(osir_tP, osir_tV, osir_cO);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\tif (osir_lid < 32u) osir_bad |= uint(!isfinite(osir_row_l[osir_lid]));\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\tosir_cO.store(osir_tO);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tif (osir_qt < osir_nt) {{\n\
         \t\t\t\t\tconst float osir_inv_l = (osir_row_l[osir_qrow] > 0.0f) ? (1.0f / osir_row_l[osir_qrow]) : 0.0f;\n\
         \t\t\t\t\tconst ulong osir_rbase = osir_qt * osir_ancho + osir_pga + osir_h * 128ul + (ulong)(osir_qseg * 32u);\n\
         \t\t\t\t\tconst ulong osir_obase = (osir_qt * osir_nh + osir_h) * 128ul + (ulong)(osir_qseg * 32u);\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 32u; ++osir_d) {{\n\
         \t\t\t\t\t\tconst float osir_ov = osir_obuf[osir_qrow * 128u + osir_qseg * 32u + osir_d];\n\
         \t\t\t\t\t\tconst float osir_gv = {r}[osir_rbase + (ulong)osir_d];\n\
         \t\t\t\t\t\tconst float osir_ng = min(max(-osir_gv, -87.0f), 88.0f);\n\
         \t\t\t\t\t\tout_buf[(uint)(osir_obase + (ulong)osir_d)] = (osir_ov * osir_inv_l) / (1.0f + exp(osir_ng));\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t}} else {{\n\
         \t\t\t\tif (osir_lid == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\t\t\treturn;\n\
         \t\t\t}}\n\
         \t\t\tif (osir_k_tile + (ulong)osir_num_tg < osir_total_tiles) {{\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t}}\n\
         \t}} else {{\n\
         \t\tif (osir_tgid == 0u && osir_tg_lid == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\treturn;\n\
         \t}}",
        q = f.q,
        q_len = f.q_len,
        k = f.k,
        k_len = f.k_len,
        v = f.v,
        v_len = f.v_len,
        r = f.r,
        r_len = f.r_len,
        nkv = f.nkv,
        dh = f.dh,
        hd = f.hd,
        grp = f.grp,
        l = f.l,
        nt = f.nt,
        p0 = f.p0,
        izq = f.izq,
        der = f.der,
        ancho = f.ancho,
        pga = f.pga,
        scale = f.scale,
    )
}

/// Emite el cuerpo de FlashDecoding dividido y empaquetado por GQA con `matmul2d`
/// de Metal 4 NAX (32 × 64 × 128), guardando `(O_parcial, m_ln, l_parcial)` en `part`.
/// Si las cotas no se cumplen o aparece duda, marca `OSIR_TRAP_SIEMPRE` (1u << 30) y retorna
/// de forma uniforme en todo el grupo de hilos para repetir en `osir_loop_siempre`.
fn emite_cuerpo_flash_split_nax(f: &FlashSplitInfo) -> String {
    format!(
        "\tthreadgroup half osir_sq[32 * 128] __attribute__((aligned(16)));\n\
         \tthreadgroup uchar osir_kv_raw[16384] __attribute__((aligned(16)));\n\
         \tthreadgroup half osir_sp[32 * 64] __attribute__((aligned(16)));\n\
         \tthreadgroup float osir_row_m[32];\n\
         \tthreadgroup float osir_row_l[32];\n\
         \tthreadgroup float osir_row_scale[32];\n\
         \tthreadgroup uint osir_dudas[4];\n\
         \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
         \tconst ulong osir_ht_total = (ulong)({ht_total});\n\
         \tconst ulong osir_s_keys = (ulong)({s_keys});\n\
         \tconst ulong osir_nkv = (ulong)({nkv});\n\
         \tconst ulong osir_dh = (ulong)({dh});\n\
         \tconst ulong osir_grp = (ulong)({grp});\n\
         \tconst ulong osir_l = (ulong)({l});\n\
         \tconst ulong osir_nt = (ulong)({nt});\n\
         \tconst ulong osir_p0 = (ulong)({p0});\n\
         \tconst ulong osir_izq = (ulong)({izq});\n\
         \tconst ulong osir_der = (ulong)({der});\n\
         \tconst float osir_scale = (float)({scale});\n\
         \tconst ulong osir_nh = (osir_nt > 0ul) ? (osir_ht_total / osir_nt) : 0ul;\n\
         \tconst ulong osir_split_stride = (osir_ht_total <= 33038209ul) ? (osir_ht_total * 130ul) : 0ul;\n\
         \tconst ulong osir_ns = (osir_split_stride > 0ul && (osir_hi % osir_split_stride) == 0ul) ? (osir_hi / osir_split_stride) : 0ul;\n\
         \tconst ulong osir_nblk = (osir_l <= 1048576ul) ? ((osir_l + 63ul) / 64ul) : 0ul;\n\
         \tconst ulong osir_bps_exp = (osir_ns > 0ul) ? ((osir_nblk + osir_ns - 1ul) / osir_ns) : 0ul;\n\
         \tconst bool osir_fa_dims =\n\
         \t\tosir_dh == 128ul &&\n\
         \t\tosir_tg_size == 128u && osir_num_tg > 0u &&\n\
         \t\tosir_nt > 0ul && osir_nt <= 65536ul &&\n\
         \t\tosir_ht_total > 0ul && (osir_ht_total % osir_nt) == 0ul &&\n\
         \t\tosir_nh > 0ul && osir_nh <= 4096ul &&\n\
         \t\tosir_nkv > 0ul && (osir_nh % osir_nkv) == 0ul &&\n\
         \t\tosir_grp == (osir_nh / osir_nkv) &&\n\
         \t\tosir_l > 0ul && osir_l <= 1048576ul &&\n\
         \t\tosir_p0 <= 1073741824ul && osir_izq <= 1073741824ul && osir_der <= 1073741824ul &&\n\
         \t\tosir_lo == 0ul &&\n\
         \t\tosir_split_stride > 0ul &&\n\
         \t\tosir_hi <= 4294967295ul &&\n\
         \t\t(osir_hi % osir_split_stride) == 0ul &&\n\
         \t\tosir_ns > 0ul && osir_ns <= 256ul &&\n\
         \t\tosir_s_keys == osir_bps_exp * 64ul &&\n\
         \t\tisfinite(osir_scale) && isfinite(osir_scale * 1.4426950408889634f);\n\
         \tconst bool osir_fa_ok = osir_fa_dims &&\n\
         \t\t({q_len} >= osir_nh * osir_nt * 128ul) &&\n\
         \t\t({k_len} >= osir_l * osir_nkv * 128ul) &&\n\
         \t\t({v_len} >= osir_l * osir_nkv * 128ul);\n\
         \tif (osir_fa_ok) {{\n\
         \t\tconst uint osir_lid = osir_tg_lid;\n\
         \t\tconst uint osir_lane = osir_tg_lid % 32u;\n\
         \t\tconst uint osir_sg = osir_lid / 32u;\n\
         \t\tconst float osir_scale_log2 = osir_scale * 1.4426950408889634f;\n\
         \t\tconst ulong osir_q_rows = osir_grp * osir_nt;\n\
         \t\tconst ulong osir_nqt = (osir_q_rows + 31ul) / 32ul;\n\
         \t\tconst ulong osir_q_tgs = osir_nkv * osir_nqt;\n\
         \t\tconst ulong osir_total_tiles = osir_ns * osir_q_tgs;\n\
         \t\tconst bool osir_q_aligned = (((ulong)(const device void*)({q})) & 15ul) == 0ul;\n\
         \t\tconst bool osir_k_aligned = (((ulong)(const device void*)({k})) & 7ul) == 0ul;\n\
         \t\tconst bool osir_v_aligned = (((ulong)(const device void*)({v})) & 7ul) == 0ul;\n\
         \t\tconstexpr auto osir_desc_qk = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t32, 64, 128, false, true, false,\n\
         \t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
         \t\tconstexpr auto osir_desc_pv = mpp::tensor_ops::matmul2d_descriptor(\n\
         \t\t\t32, 128, 64, false, false, false,\n\
         \t\t\tmpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         \t\tmpp::tensor_ops::matmul2d<osir_desc_qk, metal::execution_simdgroups<4>> osir_op_qk;\n\
         \t\tmpp::tensor_ops::matmul2d<osir_desc_pv, metal::execution_simdgroups<4>> osir_op_pv;\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tQ(osir_sq, dextents<int, 2>(128, 32));\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tK((threadgroup half*)osir_kv_raw, dextents<int, 2>(128, 64));\n\
         \t\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> osir_tS((threadgroup float*)osir_kv_raw, dextents<int, 2>(64, 32));\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tP(osir_sp, dextents<int, 2>(64, 32));\n\
         \t\ttensor<threadgroup half, dextents<int, 2>, tensor_inline> osir_tV((threadgroup half*)osir_kv_raw, dextents<int, 2>(128, 64));\n\
         \t\ttensor<threadgroup float, dextents<int, 2>, tensor_inline> osir_tO((threadgroup float*)osir_kv_raw, dextents<int, 2>(128, 32));\n\
         \t\tthreadgroup float* osir_sbuf = (threadgroup float*)osir_kv_raw;\n\
         \t\tthreadgroup float* osir_obuf = (threadgroup float*)osir_kv_raw;\n\
         \t\tfor (ulong osir_k_tile = (ulong)osir_tgid; osir_k_tile < osir_total_tiles; osir_k_tile += (ulong)osir_num_tg) {{\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tconst ulong osir_s_idx = osir_k_tile / osir_q_tgs;\n\
         \t\t\tconst ulong osir_rem_q = osir_k_tile % osir_q_tgs;\n\
         \t\t\tconst ulong osir_kv_h = osir_rem_q / osir_nqt;\n\
         \t\t\tconst ulong osir_qt = osir_rem_q % osir_nqt;\n\
         \t\t\tconst uint osir_qrow = osir_lid >> 2u;\n\
         \t\t\tconst uint osir_qseg = osir_lid & 3u;\n\
         \t\t\tconst ulong osir_r0 = osir_qt * 32ul;\n\
         \t\t\tconst ulong osir_ridx = osir_r0 + (ulong)osir_qrow;\n\
         \t\t\tconst ulong osir_h = (osir_ridx < osir_q_rows) ? (osir_kv_h * osir_grp + (osir_ridx / osir_nt)) : 0ul;\n\
         \t\t\tconst ulong osir_t = (osir_ridx < osir_q_rows) ? (osir_ridx % osir_nt) : 0ul;\n\
         \t\t\tthreadgroup half* osir_qhp = osir_sq + osir_qrow * 128u + osir_qseg * 32u;\n\
         \t\t\tif (osir_ridx < osir_q_rows) {{\n\
         \t\t\t\tconst ulong osir_qbase = (osir_h * osir_nt + osir_t) * 128ul + (ulong)(osir_qseg * 32u);\n\
         \t\t\t\tif (osir_q_aligned) {{\n\
         \t\t\t\t\tconst device float4* osir_q4 = (const device float4*)({q} + osir_qbase);\n\
         \t\t\t\t\tthreadgroup half4* osir_qh4 = (threadgroup half4*)osir_qhp;\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 8u; ++osir_d) {{\n\
         \t\t\t\t\t\tconst float4 osir_qv = osir_q4[osir_d];\n\
         \t\t\t\t\t\tosir_bad |= uint(!(abs(osir_qv.x) <= 65504.0f)) | uint(!(abs(osir_qv.y) <= 65504.0f)) | uint(!(abs(osir_qv.z) <= 65504.0f)) | uint(!(abs(osir_qv.w) <= 65504.0f));\n\
         \t\t\t\t\t\tosir_qh4[osir_d] = half4(osir_qv);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 32u; ++osir_d) {{\n\
         \t\t\t\t\t\tconst float osir_qv = {q}[osir_qbase + (ulong)osir_d];\n\
         \t\t\t\t\t\tosir_bad |= uint(!(abs(osir_qv) <= 65504.0f));\n\
         \t\t\t\t\t\tosir_qhp[osir_d] = half(osir_qv);\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t}} else {{\n\
         \t\t\t\tthreadgroup half4* osir_qh4 = (threadgroup half4*)osir_qhp;\n\
         \t\t\t\tfor (uint osir_d = 0u; osir_d < 8u; ++osir_d) osir_qh4[osir_d] = half4(0.0h);\n\
         \t\t\t}}\n\
         \t\t\tif (osir_lid < 32u) {{\n\
         \t\t\t\tosir_row_m[osir_lid] = -INFINITY;\n\
         \t\t\t\tosir_row_l[osir_lid] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tauto osir_cS = osir_op_qk.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tQ)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tK)>, float>();\n\
         \t\t\tauto osir_cO = osir_op_pv.template get_destination_cooperative_tensor<\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tP)>,\n\
         \t\t\t\tmetal::remove_addrspace_t<decltype(osir_tV)>, float>();\n\
         \t\t\t#pragma clang loop unroll(full)\n\
         \t\t\tfor (short osir_i = 0; osir_i < (short)osir_cO.get_capacity(); ++osir_i) {{\n\
         \t\t\t\tif (osir_cO.is_valid_element(osir_i)) osir_cO[osir_i] = 0.0f;\n\
         \t\t\t}}\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tconst ulong osir_js_lo = min(osir_l, osir_s_idx * osir_s_keys);\n\
         \t\t\tconst ulong osir_js_hi = min(osir_l, (osir_s_idx + 1ul) * osir_s_keys);\n\
         \t\t\tconst ulong osir_r1 = min(osir_r0 + 32ul, osir_q_rows);\n\
         \t\t\tulong osir_t_min = 0ul;\n\
         \t\t\tulong osir_t_max = osir_nt - 1ul;\n\
         \t\t\tif (osir_r1 > osir_r0 && (osir_r1 - osir_r0) < osir_nt && (osir_r0 / osir_nt) == ((osir_r1 - 1ul) / osir_nt)) {{\n\
         \t\t\t\tosir_t_min = osir_r0 % osir_nt;\n\
         \t\t\t\tosir_t_max = (osir_r1 - 1ul) % osir_nt;\n\
         \t\t\t}}\n\
         \t\t\tconst ulong osir_tp_min = osir_t_min + osir_p0;\n\
         \t\t\tconst ulong osir_tp_max = osir_t_max + osir_p0;\n\
         \t\t\tconst ulong osir_vis_lo = (osir_izq > 0ul && osir_tp_min >= osir_izq) ? ((osir_tp_min - osir_izq + 1ul) & ~63ul) : 0ul;\n\
         \t\t\tconst ulong osir_vis_hi = (osir_der <= osir_l && osir_tp_max <= osir_l - osir_der) ? (osir_tp_max + osir_der) : osir_l;\n\
         \t\t\tconst ulong osir_j_lo = max(osir_js_lo, osir_vis_lo);\n\
         \t\t\tconst ulong osir_j_hi = min(osir_js_hi, osir_vis_hi);\n\
         \t\t\tconst uint osir_krow = osir_lid >> 1u;\n\
         \t\t\tconst uint osir_kseg = osir_lid & 1u;\n\
         \t\t\tconst ulong osir_tp_row = osir_t + osir_p0;\n\
         \t\t\tfor (ulong osir_j0 = osir_j_lo; osir_j0 < osir_j_hi; osir_j0 += 64ul) {{\n\
         \t\t\t\tconst ulong osir_j_ld = osir_j0 + (ulong)osir_krow;\n\
         \t\t\t\tthreadgroup half* osir_khp = ((threadgroup half*)osir_kv_raw) + osir_krow * 128u + osir_kseg * 64u;\n\
         \t\t\t\tif (osir_j_ld < osir_j_hi) {{\n\
         \t\t\t\t\tconst ulong osir_kbase = (osir_j_ld * osir_nkv + osir_kv_h) * 128ul + (ulong)(osir_kseg * 64u);\n\
         \t\t\t\t\tif (osir_k_aligned) {{\n\
         \t\t\t\t\t\tconst device half4* osir_k4 = (const device half4*)({k} + osir_kbase);\n\
         \t\t\t\t\t\tthreadgroup half4* osir_kh4 = (threadgroup half4*)osir_khp;\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half4 osir_kv = osir_k4[osir_d];\n\
         \t\t\t\t\t\t\tconst float4 osir_kf = float4(osir_kv);\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_kf.x) <= 65504.0f)) | uint(!(abs(osir_kf.y) <= 65504.0f)) | uint(!(abs(osir_kf.z) <= 65504.0f)) | uint(!(abs(osir_kf.w) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_kh4[osir_d] = osir_kv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}} else {{\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 64u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half osir_kv = {k}[osir_kbase + (ulong)osir_d];\n\
         \t\t\t\t\t\t\tconst float osir_kf = (float)osir_kv;\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_kf) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_khp[osir_d] = osir_kv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tthreadgroup half4* osir_kh4 = (threadgroup half4*)osir_khp;\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) osir_kh4[osir_d] = half4(0.0h);\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tosir_op_qk.run(osir_tQ, osir_tK, osir_cS);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tosir_cS.store(osir_tS);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tconst float osir_m_old = osir_row_m[osir_qrow];\n\
         \t\t\t\tfloat osir_sv_arr[16];\n\
         \t\t\t\tbool osir_vis_arr[16];\n\
         \t\t\t\tfloat osir_m_blk = -INFINITY;\n\
         \t\t\t\tfor (uint osir_cc = 0u; osir_cc < 16u; ++osir_cc) {{\n\
         \t\t\t\t\tconst uint osir_col = osir_qseg * 16u + osir_cc;\n\
         \t\t\t\t\tconst ulong osir_j = osir_j0 + (ulong)osir_col;\n\
         \t\t\t\t\tconst bool osir_vis = (osir_ridx < osir_q_rows) && (osir_j < osir_j_hi) && (osir_tp_row < osir_j + osir_izq) && (osir_j < osir_tp_row + osir_der);\n\
         \t\t\t\t\tconst float osir_sv = osir_vis ? (osir_sbuf[osir_qrow * 64u + osir_col] * osir_scale_log2) : -INFINITY;\n\
         \t\t\t\t\tosir_vis_arr[osir_cc] = osir_vis;\n\
         \t\t\t\t\tosir_sv_arr[osir_cc] = osir_sv;\n\
         \t\t\t\t\tif (osir_vis) osir_m_blk = max(osir_m_blk, osir_sv);\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_m_blk = max(osir_m_blk, simd_shuffle_xor(osir_m_blk, ushort(1)));\n\
         \t\t\t\tosir_m_blk = max(osir_m_blk, simd_shuffle_xor(osir_m_blk, ushort(2)));\n\
         \t\t\t\tconst float osir_m_new = max(osir_m_old, osir_m_blk);\n\
         \t\t\t\tconst float osir_scale_old = (osir_m_old == -INFINITY) ? 0.0f : fast::exp2(osir_m_old - osir_m_new);\n\
         \t\t\t\tfloat osir_l_blk = 0.0f;\n\
         \t\t\t\tfor (uint osir_cc = 0u; osir_cc < 16u; ++osir_cc) {{\n\
         \t\t\t\t\tconst float osir_pv = (!osir_vis_arr[osir_cc] || osir_m_new == -INFINITY) ? 0.0f : fast::exp2(osir_sv_arr[osir_cc] - osir_m_new);\n\
         \t\t\t\t\tosir_sp[osir_qrow * 64u + osir_qseg * 16u + osir_cc] = half(osir_pv);\n\
         \t\t\t\t\tosir_l_blk += osir_pv;\n\
         \t\t\t\t}}\n\
         \t\t\t\tosir_l_blk += simd_shuffle_xor(osir_l_blk, ushort(1));\n\
         \t\t\t\tosir_l_blk += simd_shuffle_xor(osir_l_blk, ushort(2));\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tif (osir_qseg == 0u) {{\n\
         \t\t\t\t\tosir_row_m[osir_qrow] = osir_m_new;\n\
         \t\t\t\t\tosir_row_l[osir_qrow] = osir_row_l[osir_qrow] * osir_scale_old + osir_l_blk;\n\
         \t\t\t\t\tosir_row_scale[osir_qrow] = osir_scale_old;\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\t#pragma clang loop unroll(full)\n\
         \t\t\t\tfor (short osir_i = 0; osir_i < (short)osir_cO.get_capacity(); ++osir_i) {{\n\
         \t\t\t\t\tif (osir_cO.is_valid_element(osir_i)) {{\n\
         \t\t\t\t\t\tconst uint osir_rt = (uint)osir_cO.get_multidimensional_index(osir_i)[1];\n\
         \t\t\t\t\t\tosir_cO[osir_i] *= osir_row_scale[osir_rt];\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup half* osir_vhp = ((threadgroup half*)osir_kv_raw) + osir_krow * 128u + osir_kseg * 64u;\n\
         \t\t\t\tif (osir_j_ld < osir_j_hi) {{\n\
         \t\t\t\t\tconst ulong osir_vbase = (osir_j_ld * osir_nkv + osir_kv_h) * 128ul + (ulong)(osir_kseg * 64u);\n\
         \t\t\t\t\tif (osir_v_aligned) {{\n\
         \t\t\t\t\t\tconst device half4* osir_v4 = (const device half4*)({v} + osir_vbase);\n\
         \t\t\t\t\t\tthreadgroup half4* osir_vh4 = (threadgroup half4*)osir_vhp;\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half4 osir_vv = osir_v4[osir_d];\n\
         \t\t\t\t\t\t\tconst float4 osir_vf = float4(osir_vv);\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_vf.x) <= 65504.0f)) | uint(!(abs(osir_vf.y) <= 65504.0f)) | uint(!(abs(osir_vf.z) <= 65504.0f)) | uint(!(abs(osir_vf.w) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_vh4[osir_d] = osir_vv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}} else {{\n\
         \t\t\t\t\t\tfor (uint osir_d = 0u; osir_d < 64u; ++osir_d) {{\n\
         \t\t\t\t\t\t\tconst half osir_vv = {v}[osir_vbase + (ulong)osir_d];\n\
         \t\t\t\t\t\t\tconst float osir_vf = (float)osir_vv;\n\
         \t\t\t\t\t\t\tosir_bad |= uint(!(abs(osir_vf) <= 65504.0f));\n\
         \t\t\t\t\t\t\tosir_vhp[osir_d] = osir_vv;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}} else {{\n\
         \t\t\t\t\tthreadgroup half4* osir_vh4 = (threadgroup half4*)osir_vhp;\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 16u; ++osir_d) osir_vh4[osir_d] = half4(0.0h);\n\
         \t\t\t\t}}\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tosir_op_pv.run(osir_tP, osir_tV, osir_cO);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\tif (osir_lid < 32u) {{\n\
         \t\t\t\tconst float osir_l_chk = osir_row_l[osir_lid];\n\
         \t\t\t\tconst float osir_m_ln_chk = (osir_l_chk > 0.0f) ? (osir_row_m[osir_lid] * 0.6931471805599453f) : -1e38f;\n\
         \t\t\t\tosir_bad |= uint(!isfinite(osir_l_chk) || !isfinite(osir_m_ln_chk));\n\
         \t\t\t}}\n\
         \t\t\tconst uint osir_duda_sg = simd_any(osir_bad != 0u) ? 1u : 0u;\n\
         \t\t\tif (osir_lane == 0u) osir_dudas[osir_sg] = osir_duda_sg;\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tif ((osir_dudas[0] | osir_dudas[1] | osir_dudas[2] | osir_dudas[3]) == 0u) {{\n\
         \t\t\t\tosir_cO.store(osir_tO);\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tif (osir_ridx < osir_q_rows) {{\n\
         \t\t\t\t\tconst ulong osir_slot = (osir_s_idx * osir_nh + osir_h) * osir_nt + osir_t;\n\
         \t\t\t\t\tconst ulong osir_pbase = osir_slot * 130ul;\n\
         \t\t\t\t\tfor (uint osir_d = 0u; osir_d < 32u; ++osir_d) {{\n\
         \t\t\t\t\t\tout_buf[(uint)(osir_pbase + (ulong)(osir_qseg * 32u + osir_d))] =\n\
         \t\t\t\t\t\t\tosir_obuf[osir_qrow * 128u + osir_qseg * 32u + osir_d];\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t\tif (osir_qseg == 0u) {{\n\
         \t\t\t\t\t\tconst float osir_lval = osir_row_l[osir_qrow];\n\
         \t\t\t\t\t\tconst float osir_m_ln = (osir_lval > 0.0f) ? (osir_row_m[osir_qrow] * 0.6931471805599453f) : -1e38f;\n\
         \t\t\t\t\t\tout_buf[(uint)(osir_pbase + 128ul)] = osir_m_ln;\n\
         \t\t\t\t\t\tout_buf[(uint)(osir_pbase + 129ul)] = osir_lval;\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t}}\n\
         \t\t\t}} else {{\n\
         \t\t\t\tif (osir_lid == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\t\t\treturn;\n\
         \t\t\t}}\n\
         \t\t\tif (osir_k_tile + (ulong)osir_num_tg < osir_total_tiles) {{\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t}}\n\
         \t}} else {{\n\
         \t\tif (osir_tgid == 0u && osir_tg_lid == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\treturn;\n\
         \t}}",
        q = f.q,
        q_len = f.q_len,
        k = f.k,
        k_len = f.k_len,
        v = f.v,
        v_len = f.v_len,
        nkv = f.nkv,
        dh = f.dh,
        ht_total = f.ht_total,
        s_keys = f.s_keys,
        grp = f.grp,
        l = f.l,
        nt = f.nt,
        p0 = f.p0,
        izq = f.izq,
        der = f.der,
        scale = f.scale,
    )
}

/// Emite el cuerpo de `llm_bloque_flash_merge_gate` con 1 grupo SIMD (32 hilos) por `(h, t)`.
/// Cada carril procesa 4 canales consecutivos (`d = lane * 4 .. lane * 4 + 4`):
/// - `part` tiene paso 130 floats (`130 % 2 == 0`), así que las lecturas usan `float2` alineados a 8 B.
/// - `og` tiene paso 128 floats (`128 % 4 == 0`), así que las escrituras usan `float4` alineados a 16 B.
/// - `ns == 1`: omite `max`, `exp` y reducción; divide `O_0` por `l_0` y aplica la puerta sigmoide.
/// - `2 <= ns <= 32`: ruta en registros con `simd_max`/`simd_sum`/`simd_broadcast` (0 barreras TG).
/// - `32 < ns <= 256`: reducción por bloques de 32 guardando pesos en `threadgroup float osir_w[256]`.
/// Si las cotas no se cumplen o aparece algún valor no finito o desbordamiento, marca
/// `OSIR_TRAP_SIEMPRE` (1u << 30) y retorna de forma uniforme para repetir en `osir_loop_siempre`.
fn emite_cuerpo_flash_merge_gate(f: &FlashMergeGateInfo) -> String {
    format!(
        "\tthreadgroup float osir_w[256];\n\
         \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
         \tconst ulong osir_hd = (ulong)({hd});\n\
         \tconst ulong osir_dh = (ulong)({dh});\n\
         \tconst ulong osir_nt = (ulong)({nt});\n\
         \tconst ulong osir_ns = (ulong)({ns});\n\
         \tconst ulong osir_stride = (ulong)({stride});\n\
         \tconst ulong osir_ancho = (ulong)({ancho});\n\
         \tconst ulong osir_pga = (ulong)({pga});\n\
         \tconst ulong osir_nh = (osir_hd >> 7u);\n\
         \tconst ulong osir_ht_total = (osir_nh <= 4096ul && osir_nt <= 65536ul) ? (osir_nh * osir_nt) : 0ul;\n\
         \tconst bool osir_ok =\n\
         \t\tosir_dh == 128ul &&\n\
         \t\tosir_tg_size == 32u && osir_num_tg > 0u &&\n\
         \t\tosir_hd > 0ul && (osir_hd & 127ul) == 0ul &&\n\
         \t\tosir_nh > 0ul && osir_nh <= 4096ul &&\n\
         \t\tosir_nt > 0ul && osir_nt <= 65536ul &&\n\
         \t\tosir_ht_total > 0ul && osir_ht_total <= 33038209ul &&\n\
         \t\tosir_stride == osir_ht_total * 130ul &&\n\
         \t\tosir_ns >= 1ul && osir_ns <= 256ul &&\n\
         \t\tosir_lo == 0ul && osir_hi == osir_ht_total * 128ul && osir_hi <= 4294967295ul &&\n\
         \t\t({part_len} >= osir_ns * osir_stride) &&\n\
         \t\tosir_pga <= 4294967295ul && osir_ancho <= 4294967295ul && osir_hd <= 4294967295ul &&\n\
         \t\t(osir_pga + osir_hd <= 4294967295ul) &&\n\
         \t\t((osir_nt - 1ul) * osir_ancho + osir_pga + osir_hd <= {r_len}) &&\n\
         \t\t((((ulong)(const device void*)({part})) & 7ul) == 0ul) &&\n\
         \t\t((((ulong)(device void*)(out_buf)) & 15ul) == 0ul);\n\
         \tif (osir_ok) {{\n\
         \t\tconst uint osir_lane = osir_tg_lid;\n\
         \t\tconst uint osir_ns_u = (uint)osir_ns;\n\
         \t\tconst bool osir_r_aligned = ((((ulong)(const device void*)({r})) & 15ul) == 0ul) && ((osir_ancho & 3ul) == 0ul) && ((osir_pga & 3ul) == 0ul);\n\
         \t\tdevice float4* osir_out4 = (device float4*)(out_buf);\n\
         \t\tfor (ulong osir_ht_idx = (ulong)osir_tgid; osir_ht_idx < osir_ht_total; osir_ht_idx += (ulong)osir_num_tg) {{\n\
         \t\t\tconst ulong osir_t = osir_ht_idx / osir_nh;\n\
         \t\t\tconst ulong osir_h = osir_ht_idx % osir_nh;\n\
         \t\t\tconst ulong osir_obase = osir_ht_idx * 128ul;\n\
         \t\t\tconst ulong osir_ht = osir_h * osir_nt + osir_t;\n\
         \t\t\tconst ulong osir_htb = osir_ht * 130ul;\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tfloat4 osir_acc = float4(0.0f);\n\
         \t\t\tif (osir_ns_u == 1u) {{\n\
         \t\t\t\tconst float2 osir_ml = *(const device float2*)({part} + osir_htb + 128ul);\n\
         \t\t\t\tosir_bad |= uint(!isfinite(osir_ml.x) || !isfinite(osir_ml.y));\n\
         \t\t\t\tif (osir_ml.y > 0.0f) {{\n\
         \t\t\t\t\tconst float osir_inv_l = 1.0f / osir_ml.y;\n\
         \t\t\t\t\tosir_bad |= uint(!isfinite(osir_inv_l));\n\
         \t\t\t\t\tconst device float2* osir_p2 = (const device float2*)({part} + osir_htb);\n\
         \t\t\t\t\tconst float2 osir_v0 = osir_p2[osir_lane * 2u];\n\
         \t\t\t\t\tconst float2 osir_v1 = osir_p2[osir_lane * 2u + 1u];\n\
         \t\t\t\t\tosir_acc = float4(osir_v0.x * osir_inv_l, osir_v0.y * osir_inv_l, osir_v1.x * osir_inv_l, osir_v1.y * osir_inv_l);\n\
         \t\t\t\t}}\n\
         \t\t\t}} else if (osir_ns_u <= 32u) {{\n\
         \t\t\t\tfloat2 osir_ml = float2(-1e38f, 0.0f);\n\
         \t\t\t\tbool osir_pos = false;\n\
         \t\t\t\tif (osir_lane < osir_ns_u) {{\n\
         \t\t\t\t\tosir_ml = *(const device float2*)({part} + (ulong)osir_lane * osir_stride + osir_htb + 128ul);\n\
         \t\t\t\t\tosir_bad |= uint(!isfinite(osir_ml.x) || !isfinite(osir_ml.y));\n\
         \t\t\t\t\tosir_pos = (osir_ml.y > 0.0f);\n\
         \t\t\t\t}}\n\
         \t\t\t\tconst float osir_mv = osir_pos ? osir_ml.x : -1e38f;\n\
         \t\t\t\tconst float osir_mx = max(-1e38f, simd_max(osir_mv));\n\
         \t\t\t\tconst float osir_wv = osir_pos ? exp(min(max(osir_ml.x - osir_mx, -87.0f), 88.0f)) : 0.0f;\n\
         \t\t\t\tconst float osir_wl = osir_pos ? (osir_wv * osir_ml.y) : 0.0f;\n\
         \t\t\t\tconst float osir_den = simd_sum(osir_wl);\n\
         \t\t\t\tconst bool osir_hay = (osir_den > 0.0f);\n\
         \t\t\t\tconst float osir_ws = (osir_hay && osir_pos) ? (osir_wv / osir_den) : 0.0f;\n\
         \t\t\t\tosir_bad |= uint(!isfinite(osir_den) || !isfinite(osir_ws));\n\
         \t\t\t\tif (simd_any(osir_bad != 0u)) {{\n\
         \t\t\t\t\tif (osir_lane == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\t\t\t\treturn;\n\
         \t\t\t\t}}\n\
         \t\t\t\tfor (uint osir_s = 0u; osir_s < osir_ns_u; ++osir_s) {{\n\
         \t\t\t\t\tconst float osir_wcur = simd_broadcast(osir_ws, (ushort)osir_s);\n\
         \t\t\t\t\tif (osir_wcur == 0.0f) continue;\n\
         \t\t\t\t\tconst device float2* osir_p2 = (const device float2*)({part} + (ulong)osir_s * osir_stride + osir_htb);\n\
         \t\t\t\t\tconst float2 osir_v0 = osir_p2[osir_lane * 2u];\n\
         \t\t\t\t\tconst float2 osir_v1 = osir_p2[osir_lane * 2u + 1u];\n\
         \t\t\t\t\tosir_acc.x = fma(osir_wcur, osir_v0.x, osir_acc.x);\n\
         \t\t\t\t\tosir_acc.y = fma(osir_wcur, osir_v0.y, osir_acc.y);\n\
         \t\t\t\t\tosir_acc.z = fma(osir_wcur, osir_v1.x, osir_acc.z);\n\
         \t\t\t\t\tosir_acc.w = fma(osir_wcur, osir_v1.y, osir_acc.w);\n\
         \t\t\t\t}}\n\
         \t\t\t}} else {{\n\
         \t\t\t\tfloat osir_mx = -1e38f;\n\
         \t\t\t\tfor (uint osir_s0 = 0u; osir_s0 < osir_ns_u; osir_s0 += 32u) {{\n\
         \t\t\t\t\tconst uint osir_s = osir_s0 + osir_lane;\n\
         \t\t\t\t\tfloat osir_mv = -1e38f;\n\
         \t\t\t\t\tif (osir_s < osir_ns_u) {{\n\
         \t\t\t\t\t\tconst float2 osir_ml = *(const device float2*)({part} + (ulong)osir_s * osir_stride + osir_htb + 128ul);\n\
         \t\t\t\t\t\tosir_bad |= uint(!isfinite(osir_ml.x) || !isfinite(osir_ml.y));\n\
         \t\t\t\t\t\tif (osir_ml.y > 0.0f) osir_mv = osir_ml.x;\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t\tosir_mx = max(osir_mx, simd_max(osir_mv));\n\
         \t\t\t\t}}\n\
         \t\t\t\tfloat osir_den = 0.0f;\n\
         \t\t\t\tfor (uint osir_s0 = 0u; osir_s0 < osir_ns_u; osir_s0 += 32u) {{\n\
         \t\t\t\t\tconst uint osir_s = osir_s0 + osir_lane;\n\
         \t\t\t\t\tfloat osir_wl = 0.0f;\n\
         \t\t\t\t\tfloat osir_wv = 0.0f;\n\
         \t\t\t\t\tif (osir_s < osir_ns_u) {{\n\
         \t\t\t\t\t\tconst float2 osir_ml = *(const device float2*)({part} + (ulong)osir_s * osir_stride + osir_htb + 128ul);\n\
         \t\t\t\t\t\tif (osir_ml.y > 0.0f) {{\n\
         \t\t\t\t\t\t\tosir_wv = exp(min(max(osir_ml.x - osir_mx, -87.0f), 88.0f));\n\
         \t\t\t\t\t\t\tosir_wl = osir_wv * osir_ml.y;\n\
         \t\t\t\t\t\t}}\n\
         \t\t\t\t\t\tosir_w[osir_s] = osir_wv;\n\
         \t\t\t\t\t}}\n\
         \t\t\t\t\tosir_den += simd_sum(osir_wl);\n\
         \t\t\t\t}}\n\
         \t\t\t\tconst bool osir_hay = (osir_den > 0.0f);\n\
         \t\t\t\tconst float osir_inv_den = osir_hay ? (1.0f / osir_den) : 0.0f;\n\
         \t\t\t\tosir_bad |= uint(!isfinite(osir_den) || (osir_hay && !isfinite(osir_inv_den)));\n\
         \t\t\t\tif (simd_any(osir_bad != 0u)) {{\n\
         \t\t\t\t\tif (osir_lane == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\t\t\t\treturn;\n\
         \t\t\t\t}}\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t\tfor (uint osir_s = 0u; osir_s < osir_ns_u; ++osir_s) {{\n\
         \t\t\t\t\tconst float osir_wcur = osir_w[osir_s] * osir_inv_den;\n\
         \t\t\t\t\tosir_bad |= uint(!isfinite(osir_wcur));\n\
         \t\t\t\t\tif (osir_wcur == 0.0f) continue;\n\
         \t\t\t\t\tconst device float2* osir_p2 = (const device float2*)({part} + (ulong)osir_s * osir_stride + osir_htb);\n\
         \t\t\t\t\tconst float2 osir_v0 = osir_p2[osir_lane * 2u];\n\
         \t\t\t\t\tconst float2 osir_v1 = osir_p2[osir_lane * 2u + 1u];\n\
         \t\t\t\t\tosir_acc.x = fma(osir_wcur, osir_v0.x, osir_acc.x);\n\
         \t\t\t\t\tosir_acc.y = fma(osir_wcur, osir_v0.y, osir_acc.y);\n\
         \t\t\t\t\tosir_acc.z = fma(osir_wcur, osir_v1.x, osir_acc.z);\n\
         \t\t\t\t\tosir_acc.w = fma(osir_wcur, osir_v1.y, osir_acc.w);\n\
         \t\t\t\t}}\n\
         \t\t\t\tsimdgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t\tconst ulong osir_rbase = osir_t * osir_ancho + osir_pga + osir_h * 128ul + (ulong)(osir_lane * 4u);\n\
         \t\t\tfloat4 osir_gv;\n\
         \t\t\tif (osir_r_aligned) {{\n\
         \t\t\t\tosir_gv = *(const device float4*)({r} + osir_rbase);\n\
         \t\t\t}} else {{\n\
         \t\t\t\tosir_gv = float4({r}[osir_rbase], {r}[osir_rbase + 1ul], {r}[osir_rbase + 2ul], {r}[osir_rbase + 3ul]);\n\
         \t\t\t}}\n\
         \t\t\tosir_bad |= uint(!isfinite(osir_acc.x) || !isfinite(osir_acc.y) || !isfinite(osir_acc.z) || !isfinite(osir_acc.w));\n\
         \t\t\tosir_bad |= uint(!isfinite(osir_gv.x) || !isfinite(osir_gv.y) || !isfinite(osir_gv.z) || !isfinite(osir_gv.w));\n\
         \t\t\tconst float4 osir_out = float4(\n\
         \t\t\t\tosir_acc.x / (1.0f + exp(min(max(-osir_gv.x, -87.0f), 88.0f))),\n\
         \t\t\t\tosir_acc.y / (1.0f + exp(min(max(-osir_gv.y, -87.0f), 88.0f))),\n\
         \t\t\t\tosir_acc.z / (1.0f + exp(min(max(-osir_gv.z, -87.0f), 88.0f))),\n\
         \t\t\t\tosir_acc.w / (1.0f + exp(min(max(-osir_gv.w, -87.0f), 88.0f)))\n\
         \t\t\t);\n\
         \t\t\tosir_bad |= uint(!isfinite(osir_out.x) || !isfinite(osir_out.y) || !isfinite(osir_out.z) || !isfinite(osir_out.w));\n\
         \t\t\tif (simd_any(osir_bad != 0u)) {{\n\
         \t\t\t\tif (osir_lane == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\t\t\treturn;\n\
         \t\t\t}}\n\
         \t\t\tosir_out4[(uint)(osir_obase >> 2u) + osir_lane] = osir_out;\n\
         \t\t}}\n\
         \t}} else {{\n\
         \t\tif (osir_tgid == 0u && osir_tg_lid == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\treturn;\n\
         \t}}",
        part = f.part,
        part_len = f.part_len,
        r = f.r,
        r_len = f.r_len,
        hd = f.hd,
        dh = f.dh,
        nt = f.nt,
        ns = f.ns,
        stride = f.stride,
        ancho = f.ancho,
        pga = f.pga,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_flash_module() -> (Module, NodeId, RegionId, HashMap<String, TypeExpr>, TypeExpr) {
        let mut m = Module::new("flash_nax_test".to_string(), 1);
        let sp = Span::default();
        let u64_t = TypeExpr::u64_wrap();
        let f16_t = TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Ieee754 };
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re4 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let f32_ap = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { eps: 1e-4 } };
        let sem_w = Some(OpSem::Int(IntSem::Wrap));
        let sem_f = Some(OpSem::Float(FloatSem::Ieee754));
        let sem_r = Some(OpSem::Float(FloatSem::Reassoc { ulp: 4 }));
        let sem_a = Some(OpSem::Float(FloatSem::Approx { eps: 1e-4 }));
        let var = |s: &str| Expr::Var(s.to_string());
        let f_lit = |v: f64| Expr::Lit(Literal::Float(v), Some(f32_ieee.clone()));
        let add_node = |m: &mut Module, nodes: &mut Vec<NodeId>, b: &str, kind: NodeKind| {
            let id = m.alloc_node(Node { bindings: vec![b.to_string()], kind, span: sp });
            nodes.push(id);
            id
        };

        // Función auxiliar `llm_exp_rapido`.
        let mut enodes = Vec::new();
        add_node(&mut m, &mut enodes, "xc0", NodeKind::PrimOp { name: "f32.max".into(), sem: sem_f.clone(), args: vec![var("x"), f_lit(-87.0)] });
        add_node(&mut m, &mut enodes, "xc", NodeKind::PrimOp { name: "f32.min".into(), sem: sem_f.clone(), args: vec![var("xc0"), f_lit(88.0)] });
        add_node(&mut m, &mut enodes, "xa", NodeKind::Cast { target_ty: f32_ap.clone(), value: var("xc") });
        add_node(&mut m, &mut enodes, "ya", NodeKind::PrimOp { name: "f32.exp".into(), sem: sem_a, args: vec![var("xa")] });
        add_node(&mut m, &mut enodes, "y", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("ya") });
        let exp_body = m.alloc_region(Region {
            nodes: enodes,
            hints: Vec::new(),
            term: Terminator::Return(vec![var("y")]),
            term_at: WrittenAt::default(),
        });
        m.functions.push(FnDecl {
            name: "llm_exp_rapido".into(),
            region_params: Vec::new(),
            params: vec![("x".into(), f32_ieee.clone())],
            returns: vec![(Some("y".into()), f32_ieee.clone())],
            where_clauses: Vec::new(),
            body: exp_body,
            span: sp,
        });

        let mk_dot = |m: &mut Module, nodes: &mut Vec<NodeId>, pfx: &str| {
            let mut dnodes = Vec::new();
            add_node(m, &mut dnodes, "qi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("qb"), var("col")] });
            add_node(m, &mut dnodes, "ki", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}kb")), var("col")] });
            add_node(m, &mut dnodes, "qf", NodeKind::Cast { target_ty: f32_re4.clone(), value: Expr::Index(Box::new(var("q")), Box::new(var("qi"))) });
            add_node(m, &mut dnodes, "kf", NodeKind::Cast { target_ty: f32_re4.clone(), value: Expr::Index(Box::new(var("k")), Box::new(var("ki"))) });
            add_node(m, &mut dnodes, "pr", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_r.clone(), args: vec![var("qf"), var("kf")] });
            let dreg = m.alloc_region(Region {
                nodes: dnodes,
                hints: Vec::new(),
                term: Terminator::Yield(vec![(None, var("pr"))]),
                term_at: WrittenAt::default(),
            });
            add_node(m, nodes, &format!("{pfx}ji"), NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("j"), var("izq")] });
            add_node(m, nodes, &format!("{pfx}ta"), NodeKind::PrimOp { name: "u64.lt".into(), sem: None, args: vec![var("tp"), var(&format!("{pfx}ji"))] });
            add_node(m, nodes, &format!("{pfx}pr"), NodeKind::PrimOp { name: "u64.lt".into(), sem: None, args: vec![var("j"), var("td")] });
            add_node(m, nodes, &format!("{pfx}vis"), NodeKind::PrimOp { name: "bool.and".into(), sem: None, args: vec![var(&format!("{pfx}ta")), var(&format!("{pfx}pr"))] });
            add_node(m, nodes, &format!("{pfx}jr"), NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("j"), var("nkv")] });
            add_node(m, nodes, &format!("{pfx}jk"), NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}jr")), var("kv_h")] });
            add_node(m, nodes, &format!("{pfx}kb"), NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}jk")), var("dh")] });
            add_node(
                m,
                nodes,
                &format!("{pfx}dot"),
                NodeKind::Fold {
                    op: ReduceOp::Add,
                    acc_ty: f32_re4.clone(),
                    start: Expr::Lit(Literal::UInt(0), Some(u64_t.clone())),
                    end: var("dh"),
                    init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())),
                    idx_var: "col".into(),
                    body: dreg,
                    lend: Vec::new(),
                },
            );
            add_node(m, nodes, &format!("{pfx}df"), NodeKind::Cast { target_ty: f32_ieee.clone(), value: var(&format!("{pfx}dot")) });
            add_node(m, nodes, &format!("{pfx}sc"), NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var(&format!("{pfx}df")), var("scale")] });
        };

        // Pasada 1: max.
        let mut mnodes = Vec::new();
        mk_dot(&mut m, &mut mnodes, "m_");
        add_node(&mut m, &mut mnodes, "m_sv", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("m_vis"), var("m_sc"), f_lit(-1e38)] });
        let mreg = m.alloc_region(Region { nodes: mnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("m_sv"))]), term_at: WrittenAt::default() });

        // Pasada 2a: den.
        let mut lnodes = Vec::new();
        mk_dot(&mut m, &mut lnodes, "d_");
        add_node(&mut m, &mut lnodes, "d_dm", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![var("d_sc"), var("mx")] });
        add_node(&mut m, &mut lnodes, "d_ex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("d_dm")], lend: Vec::new() });
        add_node(&mut m, &mut lnodes, "d_w", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("d_vis"), var("d_ex"), f_lit(0.0)] });
        add_node(&mut m, &mut lnodes, "d_wr", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("d_w") });
        let lreg = m.alloc_region(Region { nodes: lnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("d_wr"))]), term_at: WrittenAt::default() });

        // Pasada 2b: num.
        let mut nnodes = Vec::new();
        mk_dot(&mut m, &mut nnodes, "n_");
        add_node(&mut m, &mut nnodes, "n_dm", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![var("n_sc"), var("mx")] });
        add_node(&mut m, &mut nnodes, "n_ex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("n_dm")], lend: Vec::new() });
        add_node(&mut m, &mut nnodes, "n_w", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("n_vis"), var("n_ex"), f_lit(0.0)] });
        add_node(&mut m, &mut nnodes, "n_vi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("n_kb"), var("d")] });
        add_node(&mut m, &mut nnodes, "n_vf", NodeKind::Cast { target_ty: f32_ieee.clone(), value: Expr::Index(Box::new(var("v")), Box::new(var("n_vi"))) });
        add_node(&mut m, &mut nnodes, "n_wv", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("n_w"), var("n_vf")] });
        add_node(&mut m, &mut nnodes, "n_wr", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("n_wv") });
        let nreg = m.alloc_region(Region { nodes: nnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("n_wr"))]), term_at: WrittenAt::default() });

        // Cuerpo del `par_for`.
        let mut pnodes = Vec::new();
        add_node(&mut m, &mut pnodes, "t", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("e"), var("hd")] });
        add_node(&mut m, &mut pnodes, "rem", NodeKind::PrimOp { name: "u64.rem".into(), sem: sem_w.clone(), args: vec![var("e"), var("hd")] });
        add_node(&mut m, &mut pnodes, "h", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("rem"), var("dh")] });
        add_node(&mut m, &mut pnodes, "d", NodeKind::PrimOp { name: "u64.rem".into(), sem: sem_w.clone(), args: vec![var("rem"), var("dh")] });
        add_node(&mut m, &mut pnodes, "kv_h", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("h"), var("grp")] });
        add_node(&mut m, &mut pnodes, "ht0", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("h"), var("nt")] });
        add_node(&mut m, &mut pnodes, "ht", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("ht0"), var("t")] });
        add_node(&mut m, &mut pnodes, "qb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("ht"), var("dh")] });
        add_node(&mut m, &mut pnodes, "tp", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("t"), var("p0")] });
        add_node(&mut m, &mut pnodes, "td", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("tp"), var("der")] });
        add_node(&mut m, &mut pnodes, "mx", NodeKind::Fold { op: ReduceOp::Max, acc_ty: f32_ieee.clone(), start: Expr::Lit(Literal::UInt(0), Some(u64_t.clone())), end: var("l"), init: f_lit(-1e38), idx_var: "j".into(), body: mreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "den", NodeKind::Fold { op: ReduceOp::Add, acc_ty: f32_re4.clone(), start: Expr::Lit(Literal::UInt(0), Some(u64_t.clone())), end: var("l"), init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())), idx_var: "j".into(), body: lreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "num", NodeKind::Fold { op: ReduceOp::Add, acc_ty: f32_re4.clone(), start: Expr::Lit(Literal::UInt(0), Some(u64_t.clone())), end: var("l"), init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())), idx_var: "j".into(), body: nreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "nf", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("num") });
        add_node(&mut m, &mut pnodes, "dd", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("den") });
        add_node(&mut m, &mut pnodes, "hay", NodeKind::PrimOp { name: "f32.gt".into(), sem: None, args: vec![var("dd"), f_lit(0.0)] });
        add_node(&mut m, &mut pnodes, "qout", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f.clone(), args: vec![var("nf"), var("dd")] });
        add_node(&mut m, &mut pnodes, "yv", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("hay"), var("qout"), f_lit(0.0)] });
        add_node(&mut m, &mut pnodes, "gt", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("t"), var("ancho")] });
        add_node(&mut m, &mut pnodes, "go", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("gt"), var("pga")] });
        add_node(&mut m, &mut pnodes, "gh", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("h"), var("dh")] });
        add_node(&mut m, &mut pnodes, "gho", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("go"), var("gh")] });
        add_node(&mut m, &mut pnodes, "gi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("gho"), var("d")] });
        add_node(&mut m, &mut pnodes, "ng", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![f_lit(0.0), Expr::Index(Box::new(var("r")), Box::new(var("gi")))] });
        add_node(&mut m, &mut pnodes, "gex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("ng")], lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "gden", NodeKind::PrimOp { name: "f32.add".into(), sem: sem_f.clone(), args: vec![var("gex"), f_lit(1.0)] });
        add_node(&mut m, &mut pnodes, "out", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f, args: vec![var("yv"), var("gden")] });
        let par_body = m.alloc_region(Region {
            nodes: pnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("out"))]),
            term_at: WrittenAt::default(),
        });

        let mut bnodes = Vec::new();
        add_node(&mut m, &mut bnodes, "grp", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w, args: vec![var("nh"), var("nkv")] });
        let par_nid = add_node(
            &mut m,
            &mut bnodes,
            "s1",
            NodeKind::ParFor {
                out_region: "RY".into(),
                out_slice: var("og"),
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
            ("q".into(), mk_sl("RQ", CapMode::Shr, f32_ieee.clone())),
            ("k".into(), mk_sl("RK", CapMode::Shr, f16_t.clone())),
            ("v".into(), mk_sl("RV", CapMode::Shr, f16_t)),
            ("r".into(), mk_sl("RG", CapMode::Shr, f32_ieee.clone())),
            ("og".into(), mk_sl("RY", CapMode::Mut, f32_ieee.clone())),
            ("nh".into(), u64_t.clone()),
            ("nkv".into(), u64_t.clone()),
            ("dh".into(), u64_t.clone()),
            ("hd".into(), u64_t.clone()),
            ("l".into(), u64_t.clone()),
            ("nt".into(), u64_t.clone()),
            ("p0".into(), u64_t.clone()),
            ("izq".into(), u64_t.clone()),
            ("der".into(), u64_t.clone()),
            ("ancho".into(), u64_t.clone()),
            ("pga".into(), u64_t.clone()),
            ("scale".into(), f32_ieee.clone()),
            ("sy".into(), TypeExpr::StateToken("RY".into())),
        ];
        let mut types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        types.insert("grp".into(), u64_t);
        m.functions.push(FnDecl {
            name: FLASH_FN.into(),
            region_params: vec!["RQ".into(), "RK".into(), "RV".into(), "RG".into(), "RY".into()],
            params,
            returns: vec![(None, TypeExpr::StateToken("RY".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        (m, par_nid, par_body, types, f32_ieee)
    }

    #[test]
    fn emite_flash_attn_nax() {
        let (m, par_nid, par_body, types, out_ty) = mk_flash_module();
        let func = &m.functions[1];
        let threads = MetalThreads::LenOf("og".into());
        let mut out = MetalOut::default();
        let fl = FnLowerer { m: &m, func, tg: 256, out: &mut out, k_idx: 0, at: None };
        let (msl, kernel, _subn) = fl
            .flash_attn(par_nid, ("og", &out_ty), "e", par_body, &types, "osir_loop", &threads)
            .expect("debe emitir kernel FlashAttention-2 NAX");
        assert!(msl.contains("// osir-metal4"), "falta marca osir-metal4");
        assert!(msl.contains("// osir-siempre"), "falta marca osir-siempre");
        assert!(msl.contains("kernel void osir_loop_siempre("), "falta kernel osir_loop_siempre");
        assert!(msl.contains("0x40000000u"), "falta bit OSIR_TRAP_SIEMPRE");
        assert!(kernel.buffers.contains(&MetalBuffer::Trap), "falta buffer trap");
        let hd_idx = kernel.buffers.iter().position(|b| *b == MetalBuffer::Capture("hd".into())).expect("captura hd");
        assert!(msl.contains(&format!("// osir-grupo-nax-fa 128 128 32 @{hd_idx}")), "falta marca osir-grupo-nax-fa con @{hd_idx}");
        assert!(msl.contains(&format!("// osir-grupo 256 128 32 @{hd_idx}")), "falta marca osir-grupo de respaldo con @{hd_idx}");
        let (fast, _fallback) = msl.split_once("kernel void osir_loop_siempre(").expect("separación de respaldo");
        let (nax_if, _non_nax_else) = fast.split_once("#else").expect("rama #else en osir_loop");
        assert!(!nax_if.contains("osir_zv") && !nax_if.contains("osir_z"), "la rama NAX no debe declarar osir_z");
        assert!(!nax_if.contains("uint sub =") && !nax_if.contains("osir_menor"), "la rama NAX no debe declarar sub/osir_menor");
        assert!(!nax_if.contains("osir_e < 4096ul"), "la rama NAX no debe incluir respaldo en línea");
        assert!(!nax_if.contains("for (ulong osir_k = (ulong)osir_tid;"), "la rama NAX no debe incluir bucle de respaldo");
        assert!(msl.contains("OSIR_USE_NAX_FA"), "falta guarda OSIR_USE_NAX_FA");
        assert!(msl.contains("osir_kv_raw[16384]"), "falta memoria TG compartida de 16 KB");
        assert!(msl.contains("fast::exp2"), "falta exp2 rápido en softmax en línea");
        assert!(msl.contains("osir_tg_size == 128u && osir_num_tg > 0u"), "falta guarda de tamaño de grupo de hilos");
        assert!(msl.contains("isfinite(osir_scale * 1.4426950408889634f)"), "falta guarda de finitud de scale * log2(e)");
        assert!(msl.contains("min(max(-osir_gv, -87.0f), 88.0f)"), "falta acotado compatible con NaN en la puerta sigmoide");
        assert!(msl.contains("#else"), "falta rama #else");
        assert!(
            !msl.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
            "no se admiten caracteres cirílicos"
        );
    }

    fn mk_flash_split_module() -> (Module, NodeId, RegionId, HashMap<String, TypeExpr>, TypeExpr) {
        let mut m = Module::new("flash_split_nax_test".to_string(), 1);
        let sp = Span::default();
        let u64_t = TypeExpr::u64_wrap();
        let f16_t = TypeExpr::Float { width: FloatWidth::F16, sem: FloatSem::Ieee754 };
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re4 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let f32_ap = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { eps: 1e-4 } };
        let sem_w = Some(OpSem::Int(IntSem::Wrap));
        let sem_f = Some(OpSem::Float(FloatSem::Ieee754));
        let sem_r = Some(OpSem::Float(FloatSem::Reassoc { ulp: 4 }));
        let sem_a = Some(OpSem::Float(FloatSem::Approx { eps: 1e-4 }));
        let var = |s: &str| Expr::Var(s.to_string());
        let u_lit = |v: u64| Expr::Lit(Literal::UInt(v), Some(u64_t.clone()));
        let f_lit = |v: f64| Expr::Lit(Literal::Float(v), Some(f32_ieee.clone()));
        let add_node = |m: &mut Module, nodes: &mut Vec<NodeId>, b: &str, kind: NodeKind| {
            let id = m.alloc_node(Node { bindings: vec![b.to_string()], kind, span: sp });
            nodes.push(id);
            id
        };

        // Función auxiliar `llm_exp_rapido`.
        let mut enodes = Vec::new();
        add_node(&mut m, &mut enodes, "xc0", NodeKind::PrimOp { name: "f32.max".into(), sem: sem_f.clone(), args: vec![var("x"), f_lit(-87.0)] });
        add_node(&mut m, &mut enodes, "xc", NodeKind::PrimOp { name: "f32.min".into(), sem: sem_f.clone(), args: vec![var("xc0"), f_lit(88.0)] });
        add_node(&mut m, &mut enodes, "xa", NodeKind::Cast { target_ty: f32_ap.clone(), value: var("xc") });
        add_node(&mut m, &mut enodes, "ya", NodeKind::PrimOp { name: "f32.exp".into(), sem: sem_a, args: vec![var("xa")] });
        add_node(&mut m, &mut enodes, "y", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("ya") });
        let exp_body = m.alloc_region(Region {
            nodes: enodes,
            hints: Vec::new(),
            term: Terminator::Return(vec![var("y")]),
            term_at: WrittenAt::default(),
        });
        m.functions.push(FnDecl {
            name: "llm_exp_rapido".into(),
            region_params: Vec::new(),
            params: vec![("x".into(), f32_ieee.clone())],
            returns: vec![(Some("y".into()), f32_ieee.clone())],
            where_clauses: Vec::new(),
            body: exp_body,
            span: sp,
        });

        let mk_dot = |m: &mut Module, nodes: &mut Vec<NodeId>, pfx: &str| {
            let mut dnodes = Vec::new();
            add_node(m, &mut dnodes, "qi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("qb"), var("dc")] });
            add_node(m, &mut dnodes, "ki", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}kb")), var("dc")] });
            add_node(m, &mut dnodes, "qf", NodeKind::Cast { target_ty: f32_re4.clone(), value: Expr::Index(Box::new(var("q")), Box::new(var("qi"))) });
            add_node(m, &mut dnodes, "kf", NodeKind::Cast { target_ty: f32_re4.clone(), value: Expr::Index(Box::new(var("k")), Box::new(var("ki"))) });
            add_node(m, &mut dnodes, "pr", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_r.clone(), args: vec![var("qf"), var("kf")] });
            let dreg = m.alloc_region(Region {
                nodes: dnodes,
                hints: Vec::new(),
                term: Terminator::Yield(vec![(None, var("pr"))]),
                term_at: WrittenAt::default(),
            });
            add_node(m, nodes, &format!("{pfx}j"), NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("j_lo"), var("off")] });
            add_node(m, nodes, &format!("{pfx}ji"), NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}j")), var("izq")] });
            add_node(m, nodes, &format!("{pfx}ta"), NodeKind::PrimOp { name: "u64.lt".into(), sem: None, args: vec![var("tp"), var(&format!("{pfx}ji"))] });
            add_node(m, nodes, &format!("{pfx}pr"), NodeKind::PrimOp { name: "u64.lt".into(), sem: None, args: vec![var(&format!("{pfx}j")), var("td")] });
            add_node(m, nodes, &format!("{pfx}vis"), NodeKind::PrimOp { name: "bool.and".into(), sem: None, args: vec![var(&format!("{pfx}ta")), var(&format!("{pfx}pr"))] });
            add_node(m, nodes, &format!("{pfx}jr"), NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}j")), var("nkv")] });
            add_node(m, nodes, &format!("{pfx}jk"), NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}jr")), var("kv_h")] });
            add_node(m, nodes, &format!("{pfx}kb"), NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var(&format!("{pfx}jk")), var("dh")] });
            add_node(
                m,
                nodes,
                &format!("{pfx}dot"),
                NodeKind::Fold {
                    op: ReduceOp::Add,
                    acc_ty: f32_re4.clone(),
                    start: u_lit(0),
                    end: var("dh"),
                    init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())),
                    idx_var: "dc".into(),
                    body: dreg,
                    lend: Vec::new(),
                },
            );
            add_node(m, nodes, &format!("{pfx}df"), NodeKind::Cast { target_ty: f32_ieee.clone(), value: var(&format!("{pfx}dot")) });
            add_node(m, nodes, &format!("{pfx}sc"), NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var(&format!("{pfx}df")), var("scale")] });
        };

        let mut mnodes = Vec::new();
        mk_dot(&mut m, &mut mnodes, "m_");
        add_node(&mut m, &mut mnodes, "m_sv", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("m_vis"), var("m_sc"), f_lit(-1e38)] });
        let mreg = m.alloc_region(Region { nodes: mnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("m_sv"))]), term_at: WrittenAt::default() });

        let mut lnodes = Vec::new();
        mk_dot(&mut m, &mut lnodes, "d_");
        add_node(&mut m, &mut lnodes, "d_dm", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![var("d_sc"), var("mx")] });
        add_node(&mut m, &mut lnodes, "d_ex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("d_dm")], lend: Vec::new() });
        add_node(&mut m, &mut lnodes, "d_w", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("d_vis"), var("d_ex"), f_lit(0.0)] });
        add_node(&mut m, &mut lnodes, "d_wr", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("d_w") });
        let lreg = m.alloc_region(Region { nodes: lnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("d_wr"))]), term_at: WrittenAt::default() });

        let mut nnodes = Vec::new();
        mk_dot(&mut m, &mut nnodes, "n_");
        add_node(&mut m, &mut nnodes, "n_dm", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![var("n_sc"), var("mx")] });
        add_node(&mut m, &mut nnodes, "n_ex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("n_dm")], lend: Vec::new() });
        add_node(&mut m, &mut nnodes, "n_w", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("n_vis"), var("n_ex"), f_lit(0.0)] });
        add_node(&mut m, &mut nnodes, "n_vi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("n_kb"), var("v_col")] });
        add_node(&mut m, &mut nnodes, "n_vf", NodeKind::Cast { target_ty: f32_ieee.clone(), value: Expr::Index(Box::new(var("v")), Box::new(var("n_vi"))) });
        add_node(&mut m, &mut nnodes, "n_wv", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("n_w"), var("n_vf")] });
        add_node(&mut m, &mut nnodes, "n_wr", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("n_wv") });
        let nreg = m.alloc_region(Region { nodes: nnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("n_wr"))]), term_at: WrittenAt::default() });

        let mut pnodes = Vec::new();
        add_node(&mut m, &mut pnodes, "slot", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("e"), u_lit(130)] });
        add_node(&mut m, &mut pnodes, "col", NodeKind::PrimOp { name: "u64.rem".into(), sem: sem_w.clone(), args: vec![var("e"), u_lit(130)] });
        add_node(&mut m, &mut pnodes, "s_idx", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("slot"), var("ht_total")] });
        add_node(&mut m, &mut pnodes, "ht", NodeKind::PrimOp { name: "u64.rem".into(), sem: sem_w.clone(), args: vec![var("slot"), var("ht_total")] });
        add_node(&mut m, &mut pnodes, "h", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("ht"), var("nt")] });
        add_node(&mut m, &mut pnodes, "t", NodeKind::PrimOp { name: "u64.rem".into(), sem: sem_w.clone(), args: vec![var("ht"), var("nt")] });
        add_node(&mut m, &mut pnodes, "kv_h", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("h"), var("grp")] });
        add_node(&mut m, &mut pnodes, "qb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("ht"), var("dh")] });
        add_node(&mut m, &mut pnodes, "tp", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("t"), var("p0")] });
        add_node(&mut m, &mut pnodes, "td", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("tp"), var("der")] });
        add_node(&mut m, &mut pnodes, "j_lo0", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("s_idx"), var("s_keys")] });
        add_node(&mut m, &mut pnodes, "j_lo", NodeKind::PrimOp { name: "u64.min".into(), sem: sem_w.clone(), args: vec![var("l"), var("j_lo0")] });
        add_node(&mut m, &mut pnodes, "s_next", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("s_idx"), u_lit(1)] });
        add_node(&mut m, &mut pnodes, "j_hi0", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("s_next"), var("s_keys")] });
        add_node(&mut m, &mut pnodes, "j_hi", NodeKind::PrimOp { name: "u64.min".into(), sem: sem_w.clone(), args: vec![var("l"), var("j_hi0")] });
        add_node(&mut m, &mut pnodes, "hay_j", NodeKind::PrimOp { name: "u64.gt".into(), sem: None, args: vec![var("j_hi"), var("j_lo")] });
        add_node(&mut m, &mut pnodes, "j_diff", NodeKind::PrimOp { name: "u64.sub".into(), sem: sem_w.clone(), args: vec![var("j_hi"), var("j_lo")] });
        add_node(&mut m, &mut pnodes, "j_len", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("hay_j"), var("j_diff"), u_lit(0)] });
        add_node(&mut m, &mut pnodes, "col_ok", NodeKind::PrimOp { name: "u64.lt".into(), sem: None, args: vec![var("col"), u_lit(128)] });
        add_node(&mut m, &mut pnodes, "v_col", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("col_ok"), var("col"), u_lit(0)] });
        add_node(&mut m, &mut pnodes, "mx", NodeKind::Fold { op: ReduceOp::Max, acc_ty: f32_ieee.clone(), start: u_lit(0), end: var("j_len"), init: f_lit(-1e38), idx_var: "off".into(), body: mreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "den", NodeKind::Fold { op: ReduceOp::Add, acc_ty: f32_re4.clone(), start: u_lit(0), end: var("j_len"), init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())), idx_var: "off".into(), body: lreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "num", NodeKind::Fold { op: ReduceOp::Add, acc_ty: f32_re4.clone(), start: u_lit(0), end: var("j_len"), init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())), idx_var: "off".into(), body: nreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "nf", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("num") });
        add_node(&mut m, &mut pnodes, "dd", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("den") });
        add_node(&mut m, &mut pnodes, "es_m", NodeKind::PrimOp { name: "u64.eq".into(), sem: None, args: vec![var("col"), u_lit(128)] });
        add_node(&mut m, &mut pnodes, "es_l", NodeKind::PrimOp { name: "u64.eq".into(), sem: None, args: vec![var("col"), u_lit(129)] });
        add_node(&mut m, &mut pnodes, "o_m", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("es_m"), var("mx"), var("nf")] });
        add_node(&mut m, &mut pnodes, "out", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("es_l"), var("dd"), var("o_m")] });
        let par_body = m.alloc_region(Region {
            nodes: pnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("out"))]),
            term_at: WrittenAt::default(),
        });

        let mut bnodes = Vec::new();
        add_node(&mut m, &mut bnodes, "grp", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("nh"), var("nkv")] });
        add_node(&mut m, &mut bnodes, "ht_total", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("nh"), var("nt")] });
        add_node(&mut m, &mut bnodes, "nblk0", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("l"), u_lit(63)] });
        add_node(&mut m, &mut bnodes, "nblk", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("nblk0"), u_lit(64)] });
        add_node(&mut m, &mut bnodes, "ns1", NodeKind::PrimOp { name: "u64.sub".into(), sem: sem_w.clone(), args: vec![var("ns"), u_lit(1)] });
        add_node(&mut m, &mut bnodes, "bps0", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("nblk"), var("ns1")] });
        add_node(&mut m, &mut bnodes, "b_per_s", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("bps0"), var("ns")] });
        add_node(&mut m, &mut bnodes, "s_keys", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w, args: vec![var("b_per_s"), u_lit(64)] });
        let par_nid = add_node(
            &mut m,
            &mut bnodes,
            "s1",
            NodeKind::ParFor {
                out_region: "RP".into(),
                out_slice: var("part"),
                out_state: var("sp"),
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
            ("q".into(), mk_sl("RQ", CapMode::Shr, f32_ieee.clone())),
            ("k".into(), mk_sl("RK", CapMode::Shr, f16_t.clone())),
            ("v".into(), mk_sl("RV", CapMode::Shr, f16_t)),
            ("part".into(), mk_sl("RP", CapMode::Mut, f32_ieee.clone())),
            ("nh".into(), u64_t.clone()),
            ("nkv".into(), u64_t.clone()),
            ("dh".into(), u64_t.clone()),
            ("l".into(), u64_t.clone()),
            ("nt".into(), u64_t.clone()),
            ("p0".into(), u64_t.clone()),
            ("izq".into(), u64_t.clone()),
            ("der".into(), u64_t.clone()),
            ("ns".into(), u64_t.clone()),
            ("scale".into(), f32_ieee.clone()),
            ("sp".into(), TypeExpr::StateToken("RP".into())),
        ];
        let mut types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        // `nh` y `ns` solo se usan antes del `par_for`; no están en `capture_types(caps)`.
        types.remove("nh");
        types.remove("ns");
        for b in ["grp", "ht_total", "nblk0", "nblk", "ns1", "bps0", "b_per_s", "s_keys"] {
            types.insert(b.into(), u64_t.clone());
        }
        m.functions.push(FnDecl {
            name: FLASH_SPLIT_FN.into(),
            region_params: vec!["RQ".into(), "RK".into(), "RV".into(), "RP".into()],
            params,
            returns: vec![(None, TypeExpr::StateToken("RP".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        (m, par_nid, par_body, types, f32_ieee)
    }

    #[test]
    fn emite_flash_split_nax() {
        let (m, par_nid, par_body, types, out_ty) = mk_flash_split_module();
        let func = &m.functions[1];
        let threads = MetalThreads::LenOf("part".into());
        let mut out = MetalOut::default();
        let fl = FnLowerer { m: &m, func, tg: 256, out: &mut out, k_idx: 0, at: None };
        let (msl, kernel, _subn) = fl
            .flash_attn(par_nid, ("part", &out_ty), "e", par_body, &types, "osir_loop", &threads)
            .expect("debe emitir kernel FlashDecoding GQA NAX");
        assert!(msl.contains("// osir-metal4"), "falta marca osir-metal4");
        assert!(msl.contains("// osir-siempre"), "falta marca osir-siempre");
        assert!(msl.contains("kernel void osir_loop_siempre("), "falta kernel osir_loop_siempre");
        assert!(msl.contains("0x40000000u"), "falta bit OSIR_TRAP_SIEMPRE");
        assert!(kernel.buffers.contains(&MetalBuffer::Trap), "falta buffer trap");
        assert!(msl.contains("// osir-grupo-nax-fa 128 130 4 130"), "falta marca osir-grupo-nax-fa");
        let (fast, _fallback) = msl.split_once("kernel void osir_loop_siempre(").expect("separación de respaldo");
        let (nax_if, _non_nax_else) = fast.split_once("#else").expect("rama #else en osir_loop");
        assert!(!nax_if.contains("osir_zv") && !nax_if.contains("osir_z"), "la rama NAX no debe declarar osir_z");
        assert!(!nax_if.contains("uint sub =") && !nax_if.contains("osir_menor"), "la rama NAX no debe declarar sub/osir_menor");
        assert!(!nax_if.contains("osir_e < 4160ul"), "la rama NAX no debe incluir respaldo en línea");
        assert!(!nax_if.contains("for (ulong osir_k = (ulong)osir_tid;"), "la rama NAX no debe incluir bucle de respaldo");
        assert!(msl.contains("// osir-grupo 256 130 16 130"), "falta marca osir-grupo de respaldo");
        assert!(msl.contains("OSIR_USE_NAX_FA"), "falta guarda OSIR_USE_NAX_FA");
        assert!(msl.contains("osir_kv_raw[16384]"), "falta memoria TG compartida de 16 KB");
        assert!(msl.contains("0.6931471805599453f"), "falta conversión de log2(m) a logaritmo natural");
        assert!(msl.contains("osir_tg_size == 128u && osir_num_tg > 0u"), "falta guarda de tamaño de grupo de hilos");
        assert!(msl.contains("isfinite(osir_scale * 1.4426950408889634f)"), "falta guarda de finitud de scale * log2(e)");
        assert!(msl.contains("osir_ht_total <= 33038209ul"), "falta guarda contra desbordamiento de ht_total * 130");
        assert!(msl.contains("osir_ridx < osir_q_rows"), "falta guarda de filas válidas en empaquetado GQA");
        assert!(msl.contains("osir_j_ld < osir_j_hi"), "falta guarda de cota superior del reparto al cargar K/V");
        assert!(msl.contains("osir_pbase + 128ul"), "falta escritura de m_ln en columna 128");
        assert!(msl.contains("osir_pbase + 129ul"), "falta escritura de l_s en columna 129");
        assert!(msl.contains("#else"), "falta rama #else");
        assert!(
            !msl.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
            "no se admiten caracteres cirílicos"
        );
    }

    fn mk_flash_merge_gate_module() -> (Module, NodeId, RegionId, HashMap<String, TypeExpr>, TypeExpr) {
        let mut m = Module::new("flash_merge_gate_test".to_string(), 1);
        let sp = Span::default();
        let u64_t = TypeExpr::u64_wrap();
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re4 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let f32_ap = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Approx { eps: 1e-4 } };
        let sem_w = Some(OpSem::Int(IntSem::Wrap));
        let sem_f = Some(OpSem::Float(FloatSem::Ieee754));
        let sem_a = Some(OpSem::Float(FloatSem::Approx { eps: 1e-4 }));
        let var = |s: &str| Expr::Var(s.to_string());
        let u_lit = |v: u64| Expr::Lit(Literal::UInt(v), Some(u64_t.clone()));
        let f_lit = |v: f64| Expr::Lit(Literal::Float(v), Some(f32_ieee.clone()));
        let add_node = |m: &mut Module, nodes: &mut Vec<NodeId>, b: &str, kind: NodeKind| {
            let id = m.alloc_node(Node { bindings: vec![b.to_string()], kind, span: sp });
            nodes.push(id);
            id
        };

        // Función auxiliar `llm_exp_rapido`.
        let mut enodes = Vec::new();
        add_node(&mut m, &mut enodes, "xc0", NodeKind::PrimOp { name: "f32.max".into(), sem: sem_f.clone(), args: vec![var("x"), f_lit(-87.0)] });
        add_node(&mut m, &mut enodes, "xc", NodeKind::PrimOp { name: "f32.min".into(), sem: sem_f.clone(), args: vec![var("xc0"), f_lit(88.0)] });
        add_node(&mut m, &mut enodes, "xa", NodeKind::Cast { target_ty: f32_ap.clone(), value: var("xc") });
        add_node(&mut m, &mut enodes, "ya", NodeKind::PrimOp { name: "f32.exp".into(), sem: sem_a, args: vec![var("xa")] });
        add_node(&mut m, &mut enodes, "y", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("ya") });
        let exp_body = m.alloc_region(Region {
            nodes: enodes,
            hints: Vec::new(),
            term: Terminator::Return(vec![var("y")]),
            term_at: WrittenAt::default(),
        });
        m.functions.push(FnDecl {
            name: "llm_exp_rapido".into(),
            region_params: Vec::new(),
            params: vec![("x".into(), f32_ieee.clone())],
            returns: vec![(Some("y".into()), f32_ieee.clone())],
            where_clauses: Vec::new(),
            body: exp_body,
            span: sp,
        });

        let mut mnodes = Vec::new();
        add_node(&mut m, &mut mnodes, "m_sb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("s"), var("stride")] });
        add_node(&mut m, &mut mnodes, "m_base", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("m_sb"), var("htb")] });
        add_node(&mut m, &mut mnodes, "m_mi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("m_base"), u_lit(128)] });
        add_node(&mut m, &mut mnodes, "m_li", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("m_base"), u_lit(129)] });
        add_node(&mut m, &mut mnodes, "m_pos", NodeKind::PrimOp { name: "f32.gt".into(), sem: None, args: vec![Expr::Index(Box::new(var("part")), Box::new(var("m_li"))), f_lit(0.0)] });
        add_node(&mut m, &mut mnodes, "m_mv", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("m_pos"), Expr::Index(Box::new(var("part")), Box::new(var("m_mi"))), f_lit(-1e38)] });
        let mreg = m.alloc_region(Region { nodes: mnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("m_mv"))]), term_at: WrittenAt::default() });

        let mut lnodes = Vec::new();
        add_node(&mut m, &mut lnodes, "d_sb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("s"), var("stride")] });
        add_node(&mut m, &mut lnodes, "d_base", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("d_sb"), var("htb")] });
        add_node(&mut m, &mut lnodes, "d_mi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("d_base"), u_lit(128)] });
        add_node(&mut m, &mut lnodes, "d_li", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("d_base"), u_lit(129)] });
        add_node(&mut m, &mut lnodes, "d_pos", NodeKind::PrimOp { name: "f32.gt".into(), sem: None, args: vec![Expr::Index(Box::new(var("part")), Box::new(var("d_li"))), f_lit(0.0)] });
        add_node(&mut m, &mut lnodes, "d_dm", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![Expr::Index(Box::new(var("part")), Box::new(var("d_mi"))), var("mx")] });
        add_node(&mut m, &mut lnodes, "d_ex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("d_dm")], lend: Vec::new() });
        add_node(&mut m, &mut lnodes, "d_w", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("d_pos"), var("d_ex"), f_lit(0.0)] });
        add_node(&mut m, &mut lnodes, "d_wl", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("d_w"), Expr::Index(Box::new(var("part")), Box::new(var("d_li")))] });
        add_node(&mut m, &mut lnodes, "d_rv", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("d_wl") });
        let lreg = m.alloc_region(Region { nodes: lnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("d_rv"))]), term_at: WrittenAt::default() });

        let mut nnodes = Vec::new();
        add_node(&mut m, &mut nnodes, "n_sb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("s"), var("stride")] });
        add_node(&mut m, &mut nnodes, "n_base", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("n_sb"), var("htb")] });
        add_node(&mut m, &mut nnodes, "n_mi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("n_base"), u_lit(128)] });
        add_node(&mut m, &mut nnodes, "n_li", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("n_base"), u_lit(129)] });
        add_node(&mut m, &mut nnodes, "n_oi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("n_base"), var("d")] });
        add_node(&mut m, &mut nnodes, "n_pos", NodeKind::PrimOp { name: "f32.gt".into(), sem: None, args: vec![Expr::Index(Box::new(var("part")), Box::new(var("n_li"))), f_lit(0.0)] });
        add_node(&mut m, &mut nnodes, "n_dm", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![Expr::Index(Box::new(var("part")), Box::new(var("n_mi"))), var("mx")] });
        add_node(&mut m, &mut nnodes, "n_ex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("n_dm")], lend: Vec::new() });
        add_node(&mut m, &mut nnodes, "n_w", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("n_pos"), var("n_ex"), f_lit(0.0)] });
        add_node(&mut m, &mut nnodes, "n_wo", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("n_w"), Expr::Index(Box::new(var("part")), Box::new(var("n_oi")))] });
        add_node(&mut m, &mut nnodes, "n_rv", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("n_wo") });
        let nreg = m.alloc_region(Region { nodes: nnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("n_rv"))]), term_at: WrittenAt::default() });

        let mut pnodes = Vec::new();
        add_node(&mut m, &mut pnodes, "t", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("e"), var("hd")] });
        add_node(&mut m, &mut pnodes, "rem", NodeKind::PrimOp { name: "u64.rem".into(), sem: sem_w.clone(), args: vec![var("e"), var("hd")] });
        add_node(&mut m, &mut pnodes, "h", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("rem"), var("dh")] });
        add_node(&mut m, &mut pnodes, "d", NodeKind::PrimOp { name: "u64.rem".into(), sem: sem_w.clone(), args: vec![var("rem"), var("dh")] });
        add_node(&mut m, &mut pnodes, "hb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("h"), var("nt")] });
        add_node(&mut m, &mut pnodes, "ht", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("hb"), var("t")] });
        add_node(&mut m, &mut pnodes, "htb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("ht"), u_lit(130)] });
        add_node(&mut m, &mut pnodes, "mx", NodeKind::Fold { op: ReduceOp::Max, acc_ty: f32_ieee.clone(), start: u_lit(0), end: var("ns"), init: f_lit(-1e38), idx_var: "s".into(), body: mreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "den", NodeKind::Fold { op: ReduceOp::Add, acc_ty: f32_re4.clone(), start: u_lit(0), end: var("ns"), init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())), idx_var: "s".into(), body: lreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "num", NodeKind::Fold { op: ReduceOp::Add, acc_ty: f32_re4.clone(), start: u_lit(0), end: var("ns"), init: Expr::Lit(Literal::Float(0.0), Some(f32_re4.clone())), idx_var: "s".into(), body: nreg, lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "nf", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("num") });
        add_node(&mut m, &mut pnodes, "dd", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("den") });
        add_node(&mut m, &mut pnodes, "hay", NodeKind::PrimOp { name: "f32.gt".into(), sem: None, args: vec![var("dd"), f_lit(0.0)] });
        add_node(&mut m, &mut pnodes, "qout", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f.clone(), args: vec![var("nf"), var("dd")] });
        add_node(&mut m, &mut pnodes, "yv", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("hay"), var("qout"), f_lit(0.0)] });
        add_node(&mut m, &mut pnodes, "gt", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("t"), var("ancho")] });
        add_node(&mut m, &mut pnodes, "go", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("gt"), var("pga")] });
        add_node(&mut m, &mut pnodes, "gh", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("h"), var("dh")] });
        add_node(&mut m, &mut pnodes, "gho", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("go"), var("gh")] });
        add_node(&mut m, &mut pnodes, "gi", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("gho"), var("d")] });
        add_node(&mut m, &mut pnodes, "ng", NodeKind::PrimOp { name: "f32.sub".into(), sem: sem_f.clone(), args: vec![f_lit(0.0), Expr::Index(Box::new(var("r")), Box::new(var("gi")))] });
        add_node(&mut m, &mut pnodes, "gex", NodeKind::Call { callee: "llm_exp_rapido".into(), region_args: Vec::new(), args: vec![var("ng")], lend: Vec::new() });
        add_node(&mut m, &mut pnodes, "gden", NodeKind::PrimOp { name: "f32.add".into(), sem: sem_f.clone(), args: vec![var("gex"), f_lit(1.0)] });
        add_node(&mut m, &mut pnodes, "out", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f, args: vec![var("yv"), var("gden")] });
        let par_body = m.alloc_region(Region {
            nodes: pnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var("out"))]),
            term_at: WrittenAt::default(),
        });

        let mut bnodes = Vec::new();
        add_node(&mut m, &mut bnodes, "hd", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("nh"), var("dh")] });
        add_node(&mut m, &mut bnodes, "ht_total", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("nh"), var("nt")] });
        add_node(&mut m, &mut bnodes, "stride", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w, args: vec![var("ht_total"), u_lit(130)] });
        let par_nid = add_node(
            &mut m,
            &mut bnodes,
            "s1",
            NodeKind::ParFor {
                out_region: "RY".into(),
                out_slice: var("og"),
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
        let mk_sl = |reg: &str, cap| TypeExpr::Slice { region: reg.into(), cap, elem: Box::new(f32_ieee.clone()) };
        let params = vec![
            ("part".into(), mk_sl("RP", CapMode::Shr)),
            ("r".into(), mk_sl("RG", CapMode::Shr)),
            ("og".into(), mk_sl("RY", CapMode::Mut)),
            ("nh".into(), u64_t.clone()),
            ("nt".into(), u64_t.clone()),
            ("dh".into(), u64_t.clone()),
            ("ns".into(), u64_t.clone()),
            ("ancho".into(), u64_t.clone()),
            ("pga".into(), u64_t.clone()),
            ("sy".into(), TypeExpr::StateToken("RY".into())),
        ];
        let mut types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        // Simula `capture_types(caps)`: `nh`, `og` y `sy` no están capturados dentro del `par_for`.
        types.remove("nh");
        types.remove("og");
        types.remove("sy");
        for b in ["hd", "ht_total", "stride"] {
            types.insert(b.into(), u64_t.clone());
        }
        m.functions.push(FnDecl {
            name: FLASH_MERGE_GATE_FN.into(),
            region_params: vec!["RP".into(), "RG".into(), "RY".into()],
            params,
            returns: vec![(None, TypeExpr::StateToken("RY".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        (m, par_nid, par_body, types, f32_ieee)
    }

    #[test]
    fn emite_flash_merge_gate() {
        let (m, par_nid, par_body, types, out_ty) = mk_flash_merge_gate_module();
        let func = &m.functions[1];
        let threads = MetalThreads::LenOf("og".into());
        let mut out = MetalOut { ranged: true, ..Default::default() };
        let fl = FnLowerer { m: &m, func, tg: 256, out: &mut out, k_idx: 0, at: None };
        let (msl, kernel, _subn) = fl
            .flash_attn(par_nid, ("og", &out_ty), "e", par_body, &types, "osir_loop", &threads)
            .expect("debe emitir kernel FlashDecoding merge+gate");
        assert!(kernel.buffers.len() <= 30, "excede límite de 30 búferes de Metal: {}", kernel.buffers.len());
        assert!(kernel.buffers.contains(&MetalBuffer::Trap), "falta buffer trap");
        assert_eq!(kernel.lanes, 32);
        assert_eq!(kernel.tile, 128);
        assert!(msl.contains("// osir-siempre"), "falta marca osir-siempre");
        assert!(msl.contains("// osir-lanes 32"), "falta marca osir-lanes 32");
        assert!(msl.contains("// osir-grupo 32 128 1 128"), "falta marca osir-grupo 32 128 1 128");
        assert!(msl.contains("kernel void osir_loop_siempre("), "falta kernel osir_loop_siempre");
        assert!(msl.contains("0x40000000u"), "falta bit OSIR_TRAP_SIEMPRE");
        let (fast, fallback) = msl.split_once("kernel void osir_loop_siempre(").expect("separación de respaldo");
        assert!(!fast.contains("osir_zv") && !fast.contains("osir_z"), "osir_loop no debe declarar osir_z");
        assert!(!fast.contains("uint sub =") && !fast.contains("osir_menor"), "osir_loop no debe declarar sub/osir_menor");
        assert!(!fast.contains("for (ulong osir_k ="), "osir_loop no debe incluir bucle de respaldo");
        assert!(
            !fast.contains("const uint gid") && !fast.contains("[gid]") && !fast.contains("(gid)"),
            "osir_loop no debe referenciar gid"
        );
        assert!(fast.contains("osir_tg_size == 32u && osir_num_tg > 0u"), "falta guarda de 32 hilos por grupo");
        assert!(fast.contains("if (osir_ns_u == 1u)"), "falta ruta rápida ns == 1");
        assert!(fast.contains("else if (osir_ns_u <= 32u)"), "falta ruta SIMD en registros para 2 <= ns <= 32");
        assert!(fast.contains("threadgroup float osir_w[256];"), "falta buffer TG para 32 < ns <= 256");
        assert!(fast.contains("simd_max("), "falta simd_max");
        assert!(fast.contains("simd_sum("), "falta simd_sum");
        assert!(fast.contains("simd_broadcast("), "falta simd_broadcast");
        assert!(fast.contains("float2"), "part debe leerse con float2 alineado a 8 B");
        assert!(fast.contains("min(max(-osir_gv.x, -87.0f), 88.0f)"), "falta acotado en sigmoide");
        assert!(fast.contains("min(max(osir_ml.x - osir_mx, -87.0f), 88.0f)"), "falta acotado en exp de mezcla");
        let gid_pos = fallback.find("const uint gid = (uint)osir_k;").expect("falta declaración de gid en respaldo");
        let idx_pos = fallback.find("const ulong idx = osir_lo + (ulong)gid;").expect("falta declaración de idx en respaldo");
        assert!(idx_pos > gid_pos, "idx debe declararse después de gid en osir_loop_siempre");
        assert!(
            !msl.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)),
            "no se admiten caracteres cirílicos"
        );
    }
}
