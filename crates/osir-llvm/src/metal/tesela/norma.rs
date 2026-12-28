//! RMSNorm y RMSNorm+residual fundidas en una sola pasada con caché en registros `float4`
//! para `llm_rms_norm_fused` y `llm_rms_suma_fused` en Metal.
//!
//! Cada grupo de 1024 hilos (32 grupos SIMD de 32 carriles) procesa una fila completa de
//! `d <= 8192` elementos (`d % 4 == 0`), con a lo sumo dos `float4` por hilo (`osir_r0`, `osir_r1`):
//! - Carga `x` una sola vez en `osir_r0` y `osir_r1` (sin arreglos locales ni derrames a pila).
//! - Acumula `ss = sum(vf^2)` con el mismo umbral de `q35_row_inv` (`eps >= 1e-12 -> 1e-18`),
//!   reduce por `simd_sum` -> `threadgroup float osir_part[32]` -> `simd_sum(osir_part[osir_lane])`,
//!   y calcula `inv = 1 / sqrt(tot/d + eps)`.
//! - Calcula `x * inv * w` (o `a + x * inv * w`) en `osir_r0`/`osir_r1` comprobando subnormales,
//!   valores no finitos y cancelaciones/subdesbordamientos a cero.
//! - Reduce `osir_bad` en `threadgroup atomic_uint osir_duda_tg` antes de escribir en `out_buf`.
//!   Si algún hilo marca duda o no se cumplen las cotas, marca `OSIR_TRAP_SIEMPRE` y retorna;
//!   el runtime repite en `osir_loop_siempre` con el cuerpo exacto `siempre`.

use super::*;

/// Función RVSDG para RMSNorm fundida en una pasada.
const NORM_FN: &str = "llm_rms_norm_fused";
/// Función RVSDG para RMSNorm + residual fundida en una pasada.
const SUMA_FN: &str = "llm_rms_suma_fused";
/// Función RVSDG para RMSNorm + residual + copia a `tap` fundida en una pasada (`par_blocks`).
const SUMA_TAP_FN: &str = "llm_rms_suma_tap_fused";

/// Nombres MSL ya verificados para emitir el kernel fundido.
struct NormaInfo {
    a: Option<(String, String)>,
    x: String,
    x_len: String,
    w: String,
    w_len: String,
    d: String,
    eps: String,
}

/// Piezas ya preparadas por `bloques::par_blocks` para emitir `llm_rms_suma_tap_fused`.
pub(in crate::metal) struct TapArgs<'a, 'k> {
    pub k: &'a KernelBuilder<'k>,
    pub bufs: &'a [MetalBuffer],
    pub extra: &'a str,
    pub decls: &'a str,
    pub partes: &'a str,
    pub sub_decl: &'a str,
    pub mira: &'a str,
    pub sub_flag: &'a str,
    pub siempre: &'a str,
    pub shfl: &'a str,
    pub name: &'a str,
    pub outs: &'a [BlockOut],
    pub out_types: &'a [String],
    pub nid: NodeId,
    pub count: &'a Expr,
}

fn es_u64_ty(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Int { signed: false, width: IntWidth::W64, .. })
}

fn es_slice_f32(t: &TypeExpr) -> bool {
    matches!(t, TypeExpr::Slice { elem, .. } if is_f32(elem))
}

impl FnLowerer<'_> {
    /// Emite el kernel Metal de una sola pasada con `float4` en registros para
    /// `llm_rms_norm_fused` o `llm_rms_suma_fused`, o `None` si no coincide.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rms_norm_fused(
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
        let p = &self.func.params;
        // Verificamos tipos contra `self.func.params[i].1`, no contra `types`
        // (`capture_types(caps)` omite los parámetros no capturados dentro del `par_for`).
        let (a_orig, x_orig, w_orig, y_orig, d_orig, eps_orig) = match self.func.name.as_str() {
            NORM_FN if p.len() == 6 => {
                if !es_slice_f32(&p[0].1)
                    || !es_slice_f32(&p[1].1)
                    || !es_slice_f32(&p[2].1)
                    || !es_u64_ty(&p[3].1)
                    || !is_f32(&p[4].1)
                {
                    return None;
                }
                (None, &p[0].0, &p[1].0, &p[2].0, &p[3].0, &p[4].0)
            }
            SUMA_FN if p.len() == 7 => {
                if !es_slice_f32(&p[0].1)
                    || !es_slice_f32(&p[1].1)
                    || !es_slice_f32(&p[2].1)
                    || !es_slice_f32(&p[3].1)
                    || !es_u64_ty(&p[4].1)
                    || !is_f32(&p[5].1)
                {
                    return None;
                }
                (Some(&p[0].0), &p[1].0, &p[2].0, &p[3].0, &p[4].0, &p[5].0)
            }
            _ => return None,
        };
        if out_name != y_orig {
            return None;
        }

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
        let busca_cap = |orig: &str, pred: fn(&TypeExpr) -> bool| -> Option<String> {
            let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
            pred(ty).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
            Some(msl.clone())
        };

        let a = match a_orig {
            Some(ao) => Some(busca_slice(ao)?),
            None => None,
        };
        let (x, x_len) = busca_slice(x_orig)?;
        let (w, w_len) = busca_slice(w_orig)?;
        let d = busca_cap(d_orig, es_u64_ty)?;
        let d_buf_idx = bufs.iter().position(|b| *b == MetalBuffer::Capture(d_orig.clone()))?;
        let eps = busca_cap(eps_orig, is_f32)?;

        let info = NormaInfo { a, x, x_len, w, w_len, d, eps };
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let cuerpo = emite_cuerpo_norma(&info);
        let fname = &self.func.name;
        let desc = describe(&bufs);
        let siempre_name = format!("{name}_siempre");

        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Kernel RMSNorm fundida en una pasada bajado desde `par_for` en `{fname}`\n\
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
             \t// osir-lanes 256\n\
             \t// osir-grupo 1024 65536 1 @{d_buf_idx}\n\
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
            lanes: 256,
            tile: 65536,
        };
        // La ruta rápida usa `osir_mag`, `osir_tiny` y `osir_subn` de `f32_prelude()`.
        Some((text, kernel, true))
    }

    /// Comprueba si un `par_blocks` corresponde a `llm_rms_suma_tap_fused` (dos salidas `f32`
    /// del mismo ancho `d` y `d` como parámetro escalar `u64`).
    pub(in crate::metal) fn es_rms_suma_tap_fused(&self, outs: &[BlockOut]) -> bool {
        let p = &self.func.params;
        if self.func.name != SUMA_TAP_FN || p.len() != 9 || outs.len() != 2 {
            return false;
        }
        if !es_slice_f32(&p[0].1)
            || !es_slice_f32(&p[1].1)
            || !es_slice_f32(&p[2].1)
            || !es_slice_f32(&p[3].1)
            || !es_slice_f32(&p[4].1)
            || !es_u64_ty(&p[5].1)
            || !is_f32(&p[6].1)
        {
            return false;
        }
        let d_name = &p[5].0;
        let same_size = |e: &Expr| matches!(e, Expr::Var(v) if v == d_name);
        let y_ok = matches!(&outs[0].slice, Expr::Var(v) if v == &p[3].0) && same_size(&outs[0].size);
        let tap_ok = matches!(&outs[1].slice, Expr::Var(v) if v == &p[4].0) && same_size(&outs[1].size);
        y_ok && tap_ok
    }

    /// Emite el kernel Metal dual-output (1024 hilos, una pasada, `float4` en registros) para
    /// `llm_rms_suma_tap_fused` con respaldo separado `osir_loop_siempre`.
    /// En modo lote (`lote`), `OSIR_TRAP_SIEMPRE` aborta el lote y reintenta fuera de él;
    /// allí `osir_rt_loop` (`runtime/osir_dot.c:1532`) ejecuta `par_blocks` (`bytes = 4`) en la CPU.
    /// Si se invoca vía `metal_loop` fuera de lote, el runtime redespacha `osir_loop_siempre`.
    pub(in crate::metal) fn rms_suma_tap_fused(&self, args: TapArgs<'_, '_>) -> Option<(String, MetalKernel, bool)> {
        if !self.es_rms_suma_tap_fused(args.outs) || args.out_types.len() != 2 || args.bufs.len() > 30 {
            return None;
        }
        if !args.bufs.contains(&MetalBuffer::Trap) {
            return None;
        }
        let p = &self.func.params;
        let (a_orig, x_orig, w_orig, d_orig, eps_orig) = (&p[0].0, &p[1].0, &p[2].0, &p[5].0, &p[6].0);
        let k = args.k;
        let bufs = args.bufs;
        let busca_slice = |orig: &str| -> Option<(String, String)> {
            let (_, msl, _) = k.slices.iter().find(|(o, _, _)| o == orig)?;
            if k.fe3(orig) || k.atomic_slices.contains_key(msl) {
                return None;
            }
            bufs.iter().any(|b| *b == MetalBuffer::Slice { name: orig.to_string(), write: false }).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Len(orig.to_string())).then_some(())?;
            Some((msl.clone(), format!("{msl}_len")))
        };
        let busca_cap = |orig: &str, pred: fn(&TypeExpr) -> bool| -> Option<String> {
            let (_, msl, ty) = k.captures.iter().find(|(o, _, _)| o == orig)?;
            pred(ty).then_some(())?;
            bufs.iter().any(|b| *b == MetalBuffer::Capture(orig.to_string())).then_some(())?;
            Some(msl.clone())
        };
        let a = Some(busca_slice(a_orig)?);
        let (x, x_len) = busca_slice(x_orig)?;
        let (w, w_len) = busca_slice(w_orig)?;
        let d = busca_cap(d_orig, es_u64_ty)?;
        let eps = busca_cap(eps_orig, is_f32)?;

        let info = NormaInfo { a, x, x_len, w, w_len, d, eps };
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let cuerpo = emite_cuerpo_norma_impl(&info, true);
        let fname = &self.func.name;
        let desc = describe(bufs);
        let name = args.name;
        let siempre_name = format!("{name}_siempre");
        let (t0, t1) = (&args.out_types[0], &args.out_types[1]);
        let extra = args.extra;
        let shfl = args.shfl;
        let decls = args.decls;
        let sub_decl = args.sub_decl;
        let mira = args.mira;
        let partes = args.partes;
        let siempre = args.siempre;
        let sub_flag = args.sub_flag;

        let mut text = String::new();
        let _ = writeln!(
            text,
            "{shfl}// Kernel RMSNorm+residual+tap fundida en una pasada bajado desde `par_blocks` en `{fname}`\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {t0}* out0 [[buffer(0)]],\n\
             \tdevice {t1}* out1 [[buffer(1)]],\n\
             \tconstant uint& n [[buffer(2)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]],\n\
             \tuint osir_tgid [[threadgroup_position_in_grid]],\n\
             \tuint osir_num_tg [[threadgroups_per_grid]],\n\
             \tuint osir_tg_lid [[thread_index_in_threadgroup]],\n\
             \tuint osir_tg_size [[threads_per_threadgroup]]) {{\n\
             \t// osir-siempre\n\
             \t// osir-lanes 256\n\
             \t// osir-grupo 1024 1 1 1\n\
             \t(void)osir_hilos;\n\
             \t(void)osir_tid;\n\
             \tconst ulong osir_lo = {base};\n\
             {cuerpo}\n\
             }}\n\
             kernel void {siempre_name}(\n\
             \tdevice {t0}* out0 [[buffer(0)]],\n\
             \tdevice {t1}* out1 [[buffer(1)]],\n\
             \tconstant uint& n [[buffer(2)]],\n\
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
             \tconst uint osir_lane = osir_tid & 31u;\n\
             \tconst ulong osir_nw = (ulong)(osir_hilos >> 5u);\n\
             {sub_decl}{mira}\
             \tfor (ulong osir_k = (ulong)(osir_tid >> 5u); osir_k < (ulong)n; osir_k += osir_nw) {{\n\
             \t\tconst uint gid = (uint)osir_k;\n\
             {decls}{partes}\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}"
        );

        let kernel = MetalKernel {
            function: fname.clone(),
            name: name.to_string(),
            node: args.nid,
            kind: MetalKernelKind::Blocks,
            threads: MetalThreads::Value(args.count.clone()),
            buffers: bufs.to_vec(),
            lanes: 256,
            tile: 1,
        };
        Some((text, kernel, true))
    }
}

/// Comprueba en `osir_bad` si alguna componente de un `uint4` de magnitudes es subnormal o no finita.
fn chk_vec4_bits(mag_var: &str) -> String {
    format!(
        "uint({mag_var}.x - 1u < 0x007fffffu) | uint({mag_var}.x >= 0x7f800000u)\
         | uint({mag_var}.y - 1u < 0x007fffffu) | uint({mag_var}.y >= 0x7f800000u)\
         | uint({mag_var}.z - 1u < 0x007fffffu) | uint({mag_var}.z >= 0x7f800000u)\
         | uint({mag_var}.w - 1u < 0x007fffffu) | uint({mag_var}.w >= 0x7f800000u)"
    )
}

/// Emite la carga y validación de un `float4` de entrada en `reg`, acumulando su cuadrado en `osir_ss`.
fn emite_carga_slot(reg: &str, idx: &str) -> String {
    let chk_x = chk_vec4_bits("osir_xm");
    format!(
        "\t\t\tif ({idx} < osir_d4) {{\n\
         \t\t\t\t{reg} = osir_x4[osir_row_base4 + {idx}];\n\
         \t\t\t\tconst uint4 osir_xm = as_type<uint4>({reg}) & 0x7fffffffu;\n\
         \t\t\t\tosir_bad |= {chk_x};\n\
         \t\t\t\tconst float osir_v0 = (fabs({reg}.x) < osir_thresh) ? 0.0f : {reg}.x;\n\
         \t\t\t\tconst float osir_v1 = (fabs({reg}.y) < osir_thresh) ? 0.0f : {reg}.y;\n\
         \t\t\t\tconst float osir_v2 = (fabs({reg}.z) < osir_thresh) ? 0.0f : {reg}.z;\n\
         \t\t\t\tconst float osir_v3 = (fabs({reg}.w) < osir_thresh) ? 0.0f : {reg}.w;\n\
         \t\t\t\tosir_bad |= osir_tiny(osir_v0, 0x20000000u) | osir_tiny(osir_v1, 0x20000000u)\n\
         \t\t\t\t\t| osir_tiny(osir_v2, 0x20000000u) | osir_tiny(osir_v3, 0x20000000u);\n\
         \t\t\t\tosir_ss += osir_v0 * osir_v0;\n\
         \t\t\t\tosir_ss += osir_v1 * osir_v1;\n\
         \t\t\t\tosir_ss += osir_v2 * osir_v2;\n\
         \t\t\t\tosir_ss += osir_v3 * osir_v3;\n\
         \t\t\t}}\n"
    )
}

/// Emite la normalización en sitio de un `float4` (`reg = x * inv * w`, o `a + x * inv * w`).
fn emite_norm_slot(reg: &str, idx: &str, con_suma: bool) -> String {
    let chk_w = chk_vec4_bits("osir_wm");
    let epilogo = if con_suma {
        let chk_a = chk_vec4_bits("osir_am");
        format!(
            "\t\t\t\tconst float4 osir_av = osir_a4[osir_row_base4 + {idx}];\n\
             \t\t\t\tconst uint4 osir_am = as_type<uint4>(osir_av) & 0x7fffffffu;\n\
             \t\t\t\tosir_bad |= {chk_a};\n\
             \t\t\t\tconst float osir_rx = osir_av.x + osir_p2x;\n\
             \t\t\t\tconst float osir_ry = osir_av.y + osir_p2y;\n\
             \t\t\t\tconst float osir_rz = osir_av.z + osir_p2z;\n\
             \t\t\t\tconst float osir_rw = osir_av.w + osir_p2w;\n\
             \t\t\t\tosir_bad |= osir_subn(osir_rx) | uint(osir_mag(osir_rx) >= 0x7f800000u) | (uint(osir_mag(osir_rx) == 0u) & uint(osir_av.x != -osir_p2x));\n\
             \t\t\t\tosir_bad |= osir_subn(osir_ry) | uint(osir_mag(osir_ry) >= 0x7f800000u) | (uint(osir_mag(osir_ry) == 0u) & uint(osir_av.y != -osir_p2y));\n\
             \t\t\t\tosir_bad |= osir_subn(osir_rz) | uint(osir_mag(osir_rz) >= 0x7f800000u) | (uint(osir_mag(osir_rz) == 0u) & uint(osir_av.z != -osir_p2z));\n\
             \t\t\t\tosir_bad |= osir_subn(osir_rw) | uint(osir_mag(osir_rw) >= 0x7f800000u) | (uint(osir_mag(osir_rw) == 0u) & uint(osir_av.w != -osir_p2w));\n\
             \t\t\t\t{reg} = float4(osir_rx, osir_ry, osir_rz, osir_rw);"
        )
    } else {
        format!("\t\t\t\t{reg} = float4(osir_p2x, osir_p2y, osir_p2z, osir_p2w);")
    };
    format!(
        "\t\t\tif ({idx} < osir_d4) {{\n\
         \t\t\t\tconst float4 osir_wv = osir_w4[{idx}];\n\
         \t\t\t\tconst uint4 osir_wm = as_type<uint4>(osir_wv) & 0x7fffffffu;\n\
         \t\t\t\tosir_bad |= {chk_w};\n\
         \t\t\t\tconst float osir_p1x = {reg}.x * osir_inv;\n\
         \t\t\t\tconst float osir_p1y = {reg}.y * osir_inv;\n\
         \t\t\t\tconst float osir_p1z = {reg}.z * osir_inv;\n\
         \t\t\t\tconst float osir_p1w = {reg}.w * osir_inv;\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p1x) | uint(osir_mag(osir_p1x) >= 0x7f800000u) | (uint(osir_mag(osir_p1x) == 0u) & uint(osir_mag({reg}.x) != 0u) & uint(osir_mag(osir_inv) != 0u));\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p1y) | uint(osir_mag(osir_p1y) >= 0x7f800000u) | (uint(osir_mag(osir_p1y) == 0u) & uint(osir_mag({reg}.y) != 0u) & uint(osir_mag(osir_inv) != 0u));\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p1z) | uint(osir_mag(osir_p1z) >= 0x7f800000u) | (uint(osir_mag(osir_p1z) == 0u) & uint(osir_mag({reg}.z) != 0u) & uint(osir_mag(osir_inv) != 0u));\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p1w) | uint(osir_mag(osir_p1w) >= 0x7f800000u) | (uint(osir_mag(osir_p1w) == 0u) & uint(osir_mag({reg}.w) != 0u) & uint(osir_mag(osir_inv) != 0u));\n\
         \t\t\t\tconst float osir_p2x = osir_p1x * osir_wv.x;\n\
         \t\t\t\tconst float osir_p2y = osir_p1y * osir_wv.y;\n\
         \t\t\t\tconst float osir_p2z = osir_p1z * osir_wv.z;\n\
         \t\t\t\tconst float osir_p2w = osir_p1w * osir_wv.w;\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p2x) | uint(osir_mag(osir_p2x) >= 0x7f800000u) | (uint(osir_mag(osir_p2x) == 0u) & uint(osir_mag(osir_p1x) != 0u) & uint(osir_mag(osir_wv.x) != 0u));\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p2y) | uint(osir_mag(osir_p2y) >= 0x7f800000u) | (uint(osir_mag(osir_p2y) == 0u) & uint(osir_mag(osir_p1y) != 0u) & uint(osir_mag(osir_wv.y) != 0u));\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p2z) | uint(osir_mag(osir_p2z) >= 0x7f800000u) | (uint(osir_mag(osir_p2z) == 0u) & uint(osir_mag(osir_p1z) != 0u) & uint(osir_mag(osir_wv.z) != 0u));\n\
         \t\t\t\tosir_bad |= osir_subn(osir_p2w) | uint(osir_mag(osir_p2w) >= 0x7f800000u) | (uint(osir_mag(osir_p2w) == 0u) & uint(osir_mag(osir_p1w) != 0u) & uint(osir_mag(osir_wv.w) != 0u));\n\
         {epilogo}\n\
         \t\t\t}}\n"
    )
}

fn emite_cuerpo_norma(f: &NormaInfo) -> String {
    emite_cuerpo_norma_impl(f, false)
}

/// Emite el cuerpo de la ruta rápida `float4` en dos registros (`osir_r0`, `osir_r1`).
/// Si `dual_out` es `true` (`par_blocks` de `llm_rms_suma_tap_fused`), `n` es el número de filas
/// (`nt`) y el mismo resultado se escribe en `out0` y `out1`.
/// Si las cotas no se cumplen o aparece duda en la fila, marca `OSIR_TRAP_SIEMPRE` (1u << 30)
/// y sale de forma uniforme en todo el grupo de hilos para repetir en `osir_loop_siempre`.
fn emite_cuerpo_norma_impl(f: &NormaInfo, dual_out: bool) -> String {
    let con_suma = f.a.is_some();
    let (a_len_ok, a_ptr_ok, a_decl) = match &f.a {
        Some((a, a_len)) => (
            format!("\t\t({a_len} >= osir_hi) &&\n"),
            format!("\t\t((((ulong)(const device void*)({a})) & 15ul) == 0ul) &&\n"),
            format!("\t\tconst device float4* osir_a4 = (const device float4*)({a});\n"),
        ),
        None => (String::new(), String::new(), String::new()),
    };
    let (hi_decl, hi_ok, nt_decl, out_ptr_ok, out_decl, out_store0, out_store1) = if dual_out {
        (
            "\tconst ulong osir_hi = (ulong)n * osir_d;\n",
            "\t\tosir_lo == 0ul && osir_hi <= 4294967295ul &&\n",
            "\t\tconst uint osir_nt = n;\n",
            "\t\t((((ulong)(device void*)(out0)) & 15ul) == 0ul) &&\n\
             \t\t((((ulong)(device void*)(out1)) & 15ul) == 0ul);\n",
            "\t\tdevice float4* osir_out0_4 = (device float4*)(out0);\n\
             \t\tdevice float4* osir_out1_4 = (device float4*)(out1);\n",
            "\t\t\t\tif (osir_idx0 < osir_d4) { osir_out0_4[osir_row_base4 + osir_idx0] = osir_r0; osir_out1_4[osir_row_base4 + osir_idx0] = osir_r0; }",
            "\t\t\t\tif (osir_idx1 < osir_d4) { osir_out0_4[osir_row_base4 + osir_idx1] = osir_r1; osir_out1_4[osir_row_base4 + osir_idx1] = osir_r1; }",
        )
    } else {
        (
            "\tconst ulong osir_hi = osir_lo + (ulong)n;\n",
            "\t\tosir_lo == 0ul && osir_hi <= 4294967295ul && (((uint)osir_hi % (uint)osir_d) == 0u) &&\n",
            "\t\tconst uint osir_nt = (uint)osir_hi / osir_d_u;\n",
            "\t\t((((ulong)(device void*)(out_buf)) & 15ul) == 0ul);\n",
            "\t\tdevice float4* osir_out4 = (device float4*)(out_buf);\n",
            "\t\t\t\tif (osir_idx0 < osir_d4) osir_out4[osir_row_base4 + osir_idx0] = osir_r0;",
            "\t\t\t\tif (osir_idx1 < osir_d4) osir_out4[osir_row_base4 + osir_idx1] = osir_r1;",
        )
    };
    let carga0 = emite_carga_slot("osir_r0", "osir_idx0");
    let carga1 = emite_carga_slot("osir_r1", "osir_idx1");
    let norm0 = emite_norm_slot("osir_r0", "osir_idx0", con_suma);
    let norm1 = emite_norm_slot("osir_r1", "osir_idx1", con_suma);
    format!(
        "\tthreadgroup float osir_part[32];\n\
         \tthreadgroup atomic_uint osir_duda_tg;\n\
         \tconst ulong osir_d = (ulong)({d});\n\
         {hi_decl}\
         \tconst float osir_eps = (float)({eps});\n\
         \tconst bool osir_ok =\n\
         \t\tn > 0u &&\n\
         \t\tosir_d > 0ul && osir_d <= 8192ul && (osir_d & 3ul) == 0ul &&\n\
         \t\tosir_tg_size == 1024u && osir_num_tg > 0u &&\n\
         {hi_ok}\
         \t\t({x_len} >= osir_hi) &&\n\
         \t\t({w_len} >= osir_d) &&\n\
         {a_len_ok}\
         \t\tisfinite(osir_eps) && osir_eps >= 0.0f && osir_subn(osir_eps) == 0u &&\n\
         \t\t((((ulong)(const device void*)({x})) & 15ul) == 0ul) &&\n\
         \t\t((((ulong)(const device void*)({w})) & 15ul) == 0ul) &&\n\
         {a_ptr_ok}\
         {out_ptr_ok}\
         \tif (osir_ok) {{\n\
         \t\tconst uint osir_lid = osir_tg_lid;\n\
         \t\tconst uint osir_sg = osir_lid >> 5u;\n\
         \t\tconst uint osir_lane = osir_lid & 31u;\n\
         \t\tconst uint osir_idx0 = osir_lid;\n\
         \t\tconst uint osir_idx1 = osir_lid + 1024u;\n\
         \t\tconst uint osir_d_u = (uint)osir_d;\n\
         \t\tconst uint osir_d4 = osir_d_u >> 2u;\n\
         {nt_decl}\
         \t\tconst float osir_df = (float)osir_d_u;\n\
         \t\tconst float osir_thresh = (osir_eps >= 1.0e-12f) ? 1.0e-18f : 0.0f;\n\
         \t\tconst device float4* osir_x4 = (const device float4*)({x});\n\
         \t\tconst device float4* osir_w4 = (const device float4*)({w});\n\
         {a_decl}\
         {out_decl}\
         \t\tfor (ulong osir_row = (ulong)osir_tgid; osir_row < (ulong)osir_nt; osir_row += (ulong)osir_num_tg) {{\n\
         \t\t\tconst uint osir_row_base = (uint)(osir_row * osir_d);\n\
         \t\t\tconst uint osir_row_base4 = osir_row_base >> 2u;\n\
         \t\t\tuint osir_bad = 0u;\n\
         \t\t\tfloat osir_ss = 0.0f;\n\
         \t\t\tfloat4 osir_r0 = float4(0.0f);\n\
         \t\t\tfloat4 osir_r1 = float4(0.0f);\n\
         {carga0}\
         {carga1}\
         \t\t\tconst float osir_sg_ss = simd_sum(osir_ss);\n\
         \t\t\tif (osir_lane == 0u) osir_part[osir_sg] = osir_sg_ss;\n\
         \t\t\tif (osir_lid == 0u) atomic_store_explicit(&osir_duda_tg, 0u, memory_order_relaxed);\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tconst float osir_tot = simd_sum(osir_part[osir_lane]);\n\
         \t\t\tconst float osir_m = osir_tot / osir_df;\n\
         \t\t\tconst float osir_me = osir_m + osir_eps;\n\
         \t\t\tconst float osir_rt = precise::sqrt(osir_me);\n\
         \t\t\tconst float osir_inv = 1.0f / osir_rt;\n\
         \t\t\tosir_bad |= uint(osir_mag(osir_tot) >= 0x7f800000u) | osir_subn(osir_tot);\n\
         \t\t\tosir_bad |= uint(osir_mag(osir_m) >= 0x7f800000u) | osir_subn(osir_m)\n\
         \t\t\t\t| (uint(osir_mag(osir_m) == 0u) & uint(osir_mag(osir_tot) != 0u));\n\
         \t\t\tosir_bad |= uint(osir_mag(osir_me) >= 0x7f800000u) | osir_subn(osir_me)\n\
         \t\t\t\t| (uint(osir_mag(osir_me) == 0u) & uint(osir_m != -osir_eps));\n\
         \t\t\tosir_bad |= uint(osir_mag(osir_rt) >= 0x7f800000u) | osir_subn(osir_rt);\n\
         \t\t\tosir_bad |= uint(osir_mag(osir_inv) >= 0x7f800000u) | osir_subn(osir_inv)\n\
         \t\t\t\t| (uint(osir_mag(osir_inv) == 0u) & uint(osir_mag(osir_rt) != 0x7f800000u));\n\
         {norm0}\
         {norm1}\
         \t\t\tconst bool osir_sg_duda = simd_any(osir_bad != 0u);\n\
         \t\t\tif (osir_lane == 0u && osir_sg_duda) atomic_store_explicit(&osir_duda_tg, 1u, memory_order_relaxed);\n\
         \t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\tconst bool osir_hecho = (atomic_load_explicit(&osir_duda_tg, memory_order_relaxed) == 0u);\n\
         \t\t\tif (osir_hecho) {{\n\
         {out_store0}\n\
         {out_store1}\n\
         \t\t\t}} else {{\n\
         \t\t\t\tif (osir_lid == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\t\t\treturn;\n\
         \t\t\t}}\n\
         \t\t\tif (osir_row + (ulong)osir_num_tg < (ulong)osir_nt) {{\n\
         \t\t\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \t\t\t}}\n\
         \t\t}}\n\
         \t}} else {{\n\
         \t\tif (osir_tgid == 0u && osir_tg_lid == 0u) atomic_fetch_or_explicit(trap, 0x40000000u, memory_order_relaxed);\n\
         \t\treturn;\n\
         \t}}",
        d = f.d,
        eps = f.eps,
        x = f.x,
        x_len = f.x_len,
        w = f.w,
        w_len = f.w_len,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add_node(m: &mut Module, nodes: &mut Vec<NodeId>, bind: &str, kind: NodeKind) -> NodeId {
        let nid = m.alloc_node(Node {
            bindings: vec![bind.to_string()],
            kind,
            span: Span::default(),
        });
        nodes.push(nid);
        nid
    }

    fn mk_norm_module(con_suma: bool) -> (Module, NodeId, RegionId, HashMap<String, TypeExpr>, TypeExpr) {
        let sp = Span::default();
        let mut m = Module::new("norma_test".to_string(), 1);
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re4 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let u64_t = TypeExpr::u64_wrap();
        let sem_w = Some(OpSem::Int(IntSem::Wrap));
        let sem_f = Some(OpSem::Float(FloatSem::Ieee754));
        let sem_re = Some(OpSem::Float(FloatSem::Reassoc { ulp: 4 }));
        let var = |s: &str| Expr::Var(s.to_string());
        let u_lit = |v: u64| Expr::Lit(Literal::UInt(v), Some(u64_t.clone()));
        let f_lit = |v: f64| Expr::Lit(Literal::Float(v), Some(f32_ieee.clone()));

        let mut fnodes = Vec::new();
        add_node(&mut m, &mut fnodes, "xj", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("xb"), var("j")] });
        add_node(&mut m, &mut fnodes, "xv", NodeKind::Cast { target_ty: f32_ieee.clone(), value: Expr::Index(Box::new(var("x")), Box::new(var("xj"))) });
        add_node(&mut m, &mut fnodes, "av", NodeKind::PrimOp { name: "f32.abs".into(), sem: sem_f.clone(), args: vec![var("xv")] });
        add_node(&mut m, &mut fnodes, "tiny", NodeKind::PrimOp { name: "f32.lt".into(), sem: sem_f.clone(), args: vec![var("av"), var("thresh")] });
        add_node(&mut m, &mut fnodes, "vf", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("tiny"), f_lit(0.0), var("xv")] });
        add_node(&mut m, &mut fnodes, "v", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("vf") });
        add_node(&mut m, &mut fnodes, "sq", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_re, args: vec![var("v"), var("v")] });
        let freg = m.alloc_region(Region { nodes: fnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("sq"))]), term_at: WrittenAt::default() });

        let mut pnodes = Vec::new();
        add_node(&mut m, &mut pnodes, "t", NodeKind::PrimOp { name: "u64.div".into(), sem: sem_w.clone(), args: vec![var("e"), var("d")] });
        add_node(&mut m, &mut pnodes, "xb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w.clone(), args: vec![var("t"), var("d")] });
        add_node(&mut m, &mut pnodes, "i", NodeKind::PrimOp { name: "u64.sub".into(), sem: sem_w, args: vec![var("e"), var("xb")] });
        add_node(
            &mut m,
            &mut pnodes,
            "ss",
            NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: f32_re4.clone(),
                start: u_lit(0),
                end: var("d"),
                init: Expr::Lit(Literal::Float(0.0), Some(f32_re4)),
                idx_var: "j".into(),
                body: freg,
                lend: Vec::new(),
            },
        );
        add_node(&mut m, &mut pnodes, "s", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("ss") });
        add_node(&mut m, &mut pnodes, "m", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f.clone(), args: vec![var("s"), var("df")] });
        add_node(&mut m, &mut pnodes, "me", NodeKind::PrimOp { name: "f32.add".into(), sem: sem_f.clone(), args: vec![var("m"), var("eps")] });
        add_node(&mut m, &mut pnodes, "rt", NodeKind::PrimOp { name: "f32.sqrt".into(), sem: sem_f.clone(), args: vec![var("me")] });
        add_node(&mut m, &mut pnodes, "inv", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f.clone(), args: vec![f_lit(1.0), var("rt")] });
        add_node(&mut m, &mut pnodes, "b", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![Expr::Index(Box::new(var("x")), Box::new(var("e"))), var("inv")] });
        add_node(&mut m, &mut pnodes, "c", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("b"), Expr::Index(Box::new(var("w")), Box::new(var("i")))] });
        let out_var = if con_suma {
            add_node(&mut m, &mut pnodes, "res", NodeKind::PrimOp { name: "f32.add".into(), sem: sem_f.clone(), args: vec![Expr::Index(Box::new(var("a")), Box::new(var("e"))), var("c")] });
            "res"
        } else {
            "c"
        };
        let par_body = m.alloc_region(Region {
            nodes: pnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(None, var(out_var))]),
            term_at: WrittenAt::default(),
        });

        let mut bnodes = Vec::new();
        add_node(&mut m, &mut bnodes, "df", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("d") });
        add_node(&mut m, &mut bnodes, "use_th", NodeKind::PrimOp { name: "f32.ge".into(), sem: sem_f, args: vec![var("eps"), f_lit(1e-12)] });
        add_node(&mut m, &mut bnodes, "thresh", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("use_th"), f_lit(1e-18), f_lit(0.0)] });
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
        let mk_sl = |reg: &str, cap| TypeExpr::Slice { region: reg.into(), cap, elem: Box::new(f32_ieee.clone()) };
        let mut params = Vec::new();
        let mut region_params = Vec::new();
        if con_suma {
            region_params.push("RA".into());
            params.push(("a".into(), mk_sl("RA", CapMode::Shr)));
        }
        region_params.extend(["RX".into(), "RW".into(), "RY".into()]);
        params.extend([
            ("x".into(), mk_sl("RX", CapMode::Shr)),
            ("w".into(), mk_sl("RW", CapMode::Shr)),
            ("y".into(), mk_sl("RY", CapMode::Mut)),
            ("d".into(), u64_t),
            ("eps".into(), f32_ieee.clone()),
            ("sy".into(), TypeExpr::StateToken("RY".into())),
        ]);
        // Simula `capture_types(caps)`: solo las variables capturadas dentro del `par_for`.
        let mut types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        types.remove("y");
        types.remove("sy");
        types.insert("df".into(), f32_ieee.clone());
        types.insert("thresh".into(), f32_ieee.clone());
        m.functions.push(FnDecl {
            name: if con_suma { SUMA_FN } else { NORM_FN }.into(),
            region_params,
            params,
            returns: vec![(None, TypeExpr::StateToken("RY".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        (m, par_nid, par_body, types, f32_ieee)
    }

    #[test]
    fn emite_rms_norm_fused() {
        let (m, par_nid, par_body, types, out_ty) = mk_norm_module(false);
        let func = &m.functions[0];
        let threads = MetalThreads::LenOf("y".into());
        let mut out = MetalOut { ranged: true, ..Default::default() };
        let fl = FnLowerer { m: &m, func, tg: 256, out: &mut out, k_idx: 0, at: None };
        let (msl, kernel, subn) = fl
            .rms_norm_fused(par_nid, ("y", &out_ty), "e", par_body, &types, "osir_loop", &threads)
            .expect("debe emitir kernel RMSNorm fundida");
        assert!(subn, "debe activar f32_prelude");
        let d_idx = kernel.buffers.iter().position(|b| *b == MetalBuffer::Capture("d".into())).expect("captura d");
        assert_eq!(kernel.lanes, 256);
        assert!(msl.contains(&format!("// osir-grupo 1024 65536 1 @{d_idx}")), "{msl}");
        assert!(msl.contains("// osir-lanes 256"), "{msl}");
        assert!(msl.contains("// osir-siempre"), "{msl}");
        assert!(msl.contains("kernel void osir_loop_siempre("), "{msl}");
        let (fast, fallback) = msl.split_once("kernel void osir_loop_siempre(").expect("separación de respaldo");
        assert!(!fast.contains("osir_zv") && !fast.contains("osir_z"), "osir_loop no debe declarar osir_z sin usarlo");
        assert!(!fast.contains("uint sub =") && !fast.contains("osir_menor"), "osir_loop no debe declarar sub/osir_menor sin usarlos");
        assert!(!fast.contains("for (ulong osir_k = (ulong)osir_tid;"), "osir_loop no debe incluir bucle de respaldo en línea");
        assert!(!fast.contains("osir_e < osir_d"), "osir_loop no debe incluir respaldo por fila en línea");
        assert!(fallback.contains("for (ulong osir_k = (ulong)osir_tid;"), "osir_loop_siempre debe incluir respaldo");
        assert!(msl.contains("0x40000000u"), "{msl}");
        assert!(kernel.buffers.contains(&MetalBuffer::Trap), "debe incluir buffer trap");
        assert!(msl.contains("osir_tg_size == 1024u"), "{msl}");
        assert!(msl.contains("((uint)osir_hi % (uint)osir_d) == 0u"), "{msl}");
        assert!(msl.contains("const uint osir_nt = (uint)osir_hi / osir_d_u;"), "{msl}");
        assert!(msl.contains("osir_r0"), "{msl}");
        assert!(msl.contains("osir_r1"), "{msl}");
        assert!(msl.contains("osir_duda_tg"), "{msl}");
        assert!(msl.contains("simd_sum(osir_part[osir_lane])"), "{msl}");
        assert!(!msl.contains("osir_reg[8]"), "no debe usar arreglo local osir_reg[8]");
        assert!(!msl.contains("osir_a4"), "no debe leer buffer residual en norm sin suma");
        assert!(!msl.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)), "no se admiten caracteres cirílicos");
    }

    #[test]
    fn emite_rms_suma_fused() {
        let (m, par_nid, par_body, types, out_ty) = mk_norm_module(true);
        let func = &m.functions[0];
        let threads = MetalThreads::LenOf("y".into());
        let mut out = MetalOut { ranged: true, ..Default::default() };
        let fl = FnLowerer { m: &m, func, tg: 256, out: &mut out, k_idx: 0, at: None };
        let (msl, kernel, subn) = fl
            .rms_norm_fused(par_nid, ("y", &out_ty), "e", par_body, &types, "osir_loop", &threads)
            .expect("debe emitir kernel RMSNorm+residual fundida");
        assert!(subn, "debe activar f32_prelude");
        let d_idx = kernel.buffers.iter().position(|b| *b == MetalBuffer::Capture("d".into())).expect("captura d");
        assert_eq!(kernel.lanes, 256);
        assert!(msl.contains(&format!("// osir-grupo 1024 65536 1 @{d_idx}")), "{msl}");
        assert!(msl.contains("// osir-lanes 256"), "{msl}");
        assert!(msl.contains("// osir-siempre"), "{msl}");
        assert!(msl.contains("kernel void osir_loop_siempre("), "{msl}");
        let (fast, fallback) = msl.split_once("kernel void osir_loop_siempre(").expect("separación de respaldo");
        assert!(!fast.contains("osir_zv") && !fast.contains("osir_z"), "osir_loop no debe declarar osir_z sin usarlo");
        assert!(!fast.contains("uint sub =") && !fast.contains("osir_menor"), "osir_loop no debe declarar sub/osir_menor sin usarlos");
        assert!(!fast.contains("for (ulong osir_k = (ulong)osir_tid;"), "osir_loop no debe incluir bucle de respaldo en línea");
        assert!(!fast.contains("osir_e < osir_d"), "osir_loop no debe incluir respaldo por fila en línea");
        assert!(fallback.contains("for (ulong osir_k = (ulong)osir_tid;"), "osir_loop_siempre debe incluir respaldo");
        assert!(msl.contains("0x40000000u"), "{msl}");
        assert!(kernel.buffers.contains(&MetalBuffer::Trap), "debe incluir buffer trap");
        assert!(msl.contains("osir_tg_size == 1024u"), "{msl}");
        assert!(msl.contains("((uint)osir_hi % (uint)osir_d) == 0u"), "{msl}");
        assert!(msl.contains("const uint osir_nt = (uint)osir_hi / osir_d_u;"), "{msl}");
        assert!(msl.contains("osir_r0"), "{msl}");
        assert!(msl.contains("osir_r1"), "{msl}");
        assert!(msl.contains("osir_duda_tg"), "{msl}");
        assert!(msl.contains("simd_sum(osir_part[osir_lane])"), "{msl}");
        assert!(!msl.contains("osir_reg[8]"), "no debe usar arreglo local osir_reg[8]");
        assert!(msl.contains("osir_a4"), "debe leer buffer residual en suma fundida");
        assert!(!msl.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)), "no se admiten caracteres cirílicos");
    }

    #[test]
    fn emite_rms_suma_tap_fused() {
        let sp = Span::default();
        let mut m = Module::new("norma_tap_test".to_string(), 1);
        let f32_ieee = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Ieee754 };
        let f32_re4 = TypeExpr::Float { width: FloatWidth::F32, sem: FloatSem::Reassoc { ulp: 4 } };
        let u64_t = TypeExpr::u64_wrap();
        let sem_w = Some(OpSem::Int(IntSem::Wrap));
        let sem_f = Some(OpSem::Float(FloatSem::Ieee754));
        let sem_re = Some(OpSem::Float(FloatSem::Reassoc { ulp: 4 }));
        let var = |s: &str| Expr::Var(s.to_string());
        let u_lit = |v: u64| Expr::Lit(Literal::UInt(v), Some(u64_t.clone()));
        let f_lit = |v: f64| Expr::Lit(Literal::Float(v), Some(f32_ieee.clone()));

        let mut fnodes = Vec::new();
        add_node(&mut m, &mut fnodes, "xj", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("xb"), var("j")] });
        add_node(&mut m, &mut fnodes, "xv", NodeKind::Cast { target_ty: f32_ieee.clone(), value: Expr::Index(Box::new(var("x")), Box::new(var("xj"))) });
        add_node(&mut m, &mut fnodes, "av", NodeKind::PrimOp { name: "f32.abs".into(), sem: sem_f.clone(), args: vec![var("xv")] });
        add_node(&mut m, &mut fnodes, "tiny", NodeKind::PrimOp { name: "f32.lt".into(), sem: sem_f.clone(), args: vec![var("av"), var("thresh")] });
        add_node(&mut m, &mut fnodes, "vf", NodeKind::PrimOp { name: "select".into(), sem: None, args: vec![var("tiny"), f_lit(0.0), var("xv")] });
        add_node(&mut m, &mut fnodes, "v", NodeKind::Cast { target_ty: f32_re4.clone(), value: var("vf") });
        add_node(&mut m, &mut fnodes, "sq", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_re, args: vec![var("v"), var("v")] });
        let freg = m.alloc_region(Region { nodes: fnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("sq"))]), term_at: WrittenAt::default() });

        let mk_pf_body = |m: &mut Module| {
            let mut pnodes = Vec::new();
            add_node(m, &mut pnodes, "e", NodeKind::PrimOp { name: "u64.add".into(), sem: sem_w.clone(), args: vec![var("xb"), var("i")] });
            add_node(m, &mut pnodes, "b", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![Expr::Index(Box::new(var("x")), Box::new(var("e"))), var("inv")] });
            add_node(m, &mut pnodes, "c", NodeKind::PrimOp { name: "f32.mul".into(), sem: sem_f.clone(), args: vec![var("b"), Expr::Index(Box::new(var("w")), Box::new(var("i")))] });
            add_node(m, &mut pnodes, "res", NodeKind::PrimOp { name: "f32.add".into(), sem: sem_f.clone(), args: vec![Expr::Index(Box::new(var("a")), Box::new(var("e"))), var("c")] });
            m.alloc_region(Region { nodes: pnodes, hints: Vec::new(), term: Terminator::Yield(vec![(None, var("res"))]), term_at: WrittenAt::default() })
        };
        let pf_y = mk_pf_body(&mut m);
        let pf_t = mk_pf_body(&mut m);

        let mut bnodes = Vec::new();
        add_node(&mut m, &mut bnodes, "xb", NodeKind::PrimOp { name: "u64.mul".into(), sem: sem_w, args: vec![var("t"), var("d")] });
        add_node(
            &mut m,
            &mut bnodes,
            "ss",
            NodeKind::Fold {
                op: ReduceOp::Add,
                acc_ty: f32_re4.clone(),
                start: u_lit(0),
                end: var("d"),
                init: Expr::Lit(Literal::Float(0.0), Some(f32_re4)),
                idx_var: "j".into(),
                body: freg,
                lend: Vec::new(),
            },
        );
        add_node(&mut m, &mut bnodes, "s", NodeKind::Cast { target_ty: f32_ieee.clone(), value: var("ss") });
        add_node(&mut m, &mut bnodes, "m", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f.clone(), args: vec![var("s"), var("df")] });
        add_node(&mut m, &mut bnodes, "me", NodeKind::PrimOp { name: "f32.add".into(), sem: sem_f.clone(), args: vec![var("m"), var("eps")] });
        add_node(&mut m, &mut bnodes, "rt", NodeKind::PrimOp { name: "f32.sqrt".into(), sem: sem_f.clone(), args: vec![var("me")] });
        add_node(&mut m, &mut bnodes, "inv", NodeKind::PrimOp { name: "f32.div".into(), sem: sem_f.clone(), args: vec![f_lit(1.0), var("rt")] });
        add_node(&mut m, &mut bnodes, "syb1", NodeKind::ParFor { out_region: "BY".into(), out_slice: var("yb"), out_state: var("syb"), idx_var: "i".into(), body: pf_y });
        add_node(&mut m, &mut bnodes, "stb1", NodeKind::ParFor { out_region: "BT".into(), out_slice: var("tb"), out_state: var("stb"), idx_var: "i".into(), body: pf_t });
        let body = m.alloc_region(Region {
            nodes: bnodes,
            hints: Vec::new(),
            term: Terminator::Yield(vec![(Some("next_syb".into()), var("syb1")), (Some("next_stb".into()), var("stb1"))]),
            term_at: WrittenAt::default(),
        });
        let fn_body = m.alloc_region(Region {
            nodes: Vec::new(),
            hints: Vec::new(),
            term: Terminator::Return(vec![var("sy1"), var("st1")]),
            term_at: WrittenAt::default(),
        });
        let mk_sl = |reg: &str, cap| TypeExpr::Slice { region: reg.into(), cap, elem: Box::new(f32_ieee.clone()) };
        let params = vec![
            ("a".into(), mk_sl("RA", CapMode::Shr)),
            ("x".into(), mk_sl("RX", CapMode::Shr)),
            ("w".into(), mk_sl("RW", CapMode::Shr)),
            ("y".into(), mk_sl("RY", CapMode::Mut)),
            ("tap".into(), mk_sl("RT", CapMode::Mut)),
            ("d".into(), u64_t.clone()),
            ("eps".into(), f32_ieee.clone()),
            ("sy".into(), TypeExpr::StateToken("RY".into())),
            ("st_tap".into(), TypeExpr::StateToken("RT".into())),
        ];
        let mut types: HashMap<String, TypeExpr> = params.iter().cloned().collect();
        types.insert("df".into(), f32_ieee.clone());
        types.insert("thresh".into(), f32_ieee.clone());
        types.insert("nt".into(), u64_t);
        m.functions.push(FnDecl {
            name: SUMA_TAP_FN.into(),
            region_params: vec!["RA".into(), "RX".into(), "RW".into(), "RY".into(), "RT".into()],
            params,
            returns: vec![(None, TypeExpr::StateToken("RY".into())), (None, TypeExpr::StateToken("RT".into()))],
            where_clauses: Vec::new(),
            body: fn_body,
            span: sp,
        });
        let outs = vec![
            BlockOut { region: "RY".into(), block: "BY".into(), slice: var("y"), state: var("sy"), size: var("d"), slice_var: "yb".into(), state_var: "syb".into() },
            BlockOut { region: "RT".into(), block: "BT".into(), slice: var("tap"), state: var("st_tap"), size: var("d"), slice_var: "tb".into(), state_var: "stb".into() },
        ];
        let s = crate::metal::bloques::block_loop(&m, &m.functions[0], &crate::metal::bloques::Bucle { count: &var("nt"), outs: &outs, idx_var: "t", body }, &types)
            .expect("debe emitir kernel dual-output RMSNorm+residual+tap");
        assert!(s.buffers.len() <= 30, "excede límite de 30 búferes de Metal: {}", s.buffers.len());
        assert!(s.buffers.contains(&MetalBuffer::Trap), "debe incluir buffer trap");
        assert!(s.src.contains("// osir-grupo 1024 1 1 1"), "{}", s.src);
        assert!(s.src.contains("// osir-lanes 256"), "{}", s.src);
        assert!(s.src.contains("// osir-siempre"), "{}", s.src);
        assert!(s.src.contains("kernel void osir_loop_siempre("), "{}", s.src);
        let (fast, fallback) = s.src.split_once("kernel void osir_loop_siempre(").expect("separación de respaldo");
        assert!(fast.contains("const ulong osir_hi = (ulong)n * osir_d;"), "{fast}");
        assert!(fast.contains("const uint osir_nt = n;"), "{fast}");
        assert!(fast.contains("osir_out0_4[osir_row_base4 + osir_idx0] = osir_r0;"), "{fast}");
        assert!(fast.contains("osir_out1_4[osir_row_base4 + osir_idx0] = osir_r0;"), "{fast}");
        assert!(fast.contains("osir_out0_4[osir_row_base4 + osir_idx1] = osir_r1;"), "{fast}");
        assert!(fast.contains("osir_out1_4[osir_row_base4 + osir_idx1] = osir_r1;"), "{fast}");
        assert!(fast.contains("((((ulong)(device void*)(out0)) & 15ul) == 0ul)"), "{fast}");
        assert!(fast.contains("((((ulong)(device void*)(out1)) & 15ul) == 0ul)"), "{fast}");
        assert!(!fast.contains("for (ulong osir_k ="), "osir_loop no debe incluir respaldo en línea");
        assert!(!fast.contains("osir_zv") && !fast.contains("osir_z"), "osir_loop no debe declarar osir_z sin usarlo");
        assert!(!fast.contains("osir_reg[8]"), "no debe usar arreglo local osir_reg[8]");
        assert!(fallback.contains("for (ulong osir_k ="), "osir_loop_siempre debe incluir respaldo");
        let gid_pos = fallback.find("const uint gid = (uint)osir_k;").expect("debe declarar gid en el bucle de respaldo");
        let idx_pos = fallback.find("const ulong idx =").expect("debe declarar idx en el bucle de respaldo");
        assert!(idx_pos > gid_pos, "idx debe declararse después de gid dentro del bucle:\n{fallback}");
        assert!(s.src.contains("0x40000000u"), "{}", s.src);
        assert!(!s.src.chars().any(|c| ('\u{0400}'..='\u{04FF}').contains(&c)), "no se admiten caracteres cirílicos");
    }
}
