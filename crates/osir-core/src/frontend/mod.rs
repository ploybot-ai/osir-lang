//! Frontend declarativo de modelos → `OSIR-Core v1` (`osirc import-model`).
//!
//! Detecta e importa automáticamente:
//! - HuggingFace `config.json` (Llama, Mistral, Qwen2/3/3.5/4, DeepSeek-V2/V3 MLA, Gemma/Glimmer, MoE, MTP)
//! - Metadatos binarios **GGUF v2/v3** (`.gguf`)
//! - Grafos binarios **ONNX** (`.onnx`, protobuf)
//!
//! Emite siempre IR `OSIR-Core v1` puro (sin cambios de sintaxis), verificable con `osir-verify`,
//! listo para fusión `graph-space`, compilación CPU/GPU y generación automática de gradientes LoRA
//! vía [`crate::autodiff`].

pub mod emit;
pub mod gguf;
pub mod hf_json;
pub mod onnx;
pub mod onnx_ops;
pub mod spec;

pub use emit::{emit_module, emit_source};
pub use spec::{
    Activation, ArchFamily, EmitOptions, HybridConfig, MlaConfig, ModelSpec, MoeConfig,
    NumericContract, OnnxGraphSpec, OnnxNodeSpec,
};

use crate::ir::Module;

/// Detecta el formato de `bytes` (GGUF, JSON de HuggingFace u ONNX binario), construye su
/// [`ModelSpec`] y emite el [`Module`] `OSIR-Core v1` correspondiente.
pub fn import_model_bytes(
    name_hint: &str,
    bytes: &[u8],
    opts: &EmitOptions,
) -> Result<(ModelSpec, Module), String> {
    let spec = parse_model_bytes(name_hint, bytes)?;
    let module = emit_module(&spec, opts)?;
    Ok((spec, module))
}

/// Un modelo importado, con lo que hay que saber para llamarlo.
pub struct Imported {
    pub module: Module,
    /// Qué es cada parámetro, si no se deduce de su nombre.
    pub notes: Vec<String>,
    /// Los pesos que se quedaron como parámetros, en formato safetensors.
    pub weights: Option<Vec<u8>>,
    /// Lo que se ha quitado con [`EmitOptions::simplify`].
    pub simplified: Option<String>,
}

/// Como [`import_model_bytes`], y además grafos ONNX que solo se pueden convertir con las formas
/// fijas. `shapes` (`x:1x3x224x224,lote:1`) da las que el fichero deja abiertas; si se da, el grafo
/// va directamente por ese camino.
pub fn import_model(name_hint: &str, bytes: &[u8], opts: &EmitOptions, shapes: Option<&str>) -> Result<Imported, String> {
    if opts.simplify && shapes.is_none() {
        return Err("--simplify solo vale para un ONNX con las formas fijas: dalas con --shapes (`--shapes=auto` usa las del fichero)".into());
    }
    let fixed = || -> Result<Imported, String> {
        let shapes = onnx_ops::lee_formas(shapes.unwrap_or_default())?;
        let name = opts.module_name.as_deref().map_or_else(|| format!("model.{}", emit::sanitize_ident(name_hint, "m_")), |s| emit::sanitize_ident(s, "m_"));
        let r = onnx_ops::importa(bytes, &name, &opts.contract.osir_sem(), &shapes, opts.simplify)?;
        let module = crate::parser::parse_module(&r.fuente).map_err(|e| format!("ONNX: interno: el módulo generado no se lee: {e:?}\n{}", r.fuente))?;
        Ok(Imported { module, notes: r.notas, weights: Some(onnx_ops::safetensors(&r.pesos)), simplified: r.simplificado })
    };
    if shapes.is_some() {
        return fixed();
    }
    match import_model_bytes(name_hint, bytes, opts) {
        Ok((_, module)) => Ok(Imported { module, notes: vec![], weights: None, simplified: None }),
        Err(e) if bytes.starts_with(b"GGUF") || bytes.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{') => Err(e),
        Err(_) => fixed(),
    }
}

/// Parsea `bytes` en un [`ModelSpec`] detectando automáticamente el formato de origen.
pub fn parse_model_bytes(name_hint: &str, bytes: &[u8]) -> Result<ModelSpec, String> {
    if bytes.starts_with(b"GGUF") {
        return gguf::parse_gguf(bytes, name_hint);
    }
    let trimmed = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&[][..], |i| &bytes[i..]);
    if trimmed.starts_with(b"{") {
        let text =
            std::str::from_utf8(bytes).map_err(|_| "config.json no es UTF-8 válido".to_string())?;
        return hf_json::parse_hf_config(text, name_hint);
    }
    onnx::parse_onnx(bytes, name_hint)
}
