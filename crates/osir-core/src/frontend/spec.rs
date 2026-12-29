//! Especificación declarativa unificada de modelos para el frontend → `OSIR-Core v1`.
//!
//! Independiente del formato de origen (HuggingFace `config.json`, GGUF v2/v3 o ONNX):
//! todos los importadores producen un [`ModelSpec`] que [`super::emit`] baja a IR `OSIR-Core v1`
//! estándar (sin cambios de sintaxis), verificable por `osir-verify` y diferenciable por `autodiff`.

use std::collections::BTreeMap;

/// Familia arquitectónica detectada.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchFamily {
    Llama,
    Qwen2,
    Qwen3,
    Qwen35Hybrid,
    Qwen3Moe,
    DeepSeekMla,
    Gemma,
    OnnxGraph,
    Custom(String),
}

/// Tipo de activación del bloque MLP / FFN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    SwiGlu,
    GeGlu,
    Relu,
}

/// Contrato numérico de las operaciones generadas en `OSIR-Core v1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NumericContract {
    Ieee754,
    Reassoc(u32),
    Approx(f64),
}

impl NumericContract {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "ieee754" => Ok(Self::Ieee754),
            "reassoc" => Ok(Self::Reassoc(4)),
            "approx" => Ok(Self::Approx(0.001)),
            _ => Err(format!(
                "contrato numérico desconocido `{s}`; usa ieee754, reassoc o approx"
            )),
        }
    }

    pub fn osir_sem(self) -> String {
        match self {
            Self::Ieee754 => "ieee754".into(),
            Self::Reassoc(ulp) => format!("reassoc(ulp={ulp})"),
            Self::Approx(eps) => format!("approx(eps={eps})"),
        }
    }
}

/// Configuración de Multi-Head Latent Attention (MLA, DeepSeek-V2/V3).
#[derive(Clone, Debug, PartialEq)]
pub struct MlaConfig {
    pub kv_lora_rank: u64,
    pub q_lora_rank: u64,
    pub qk_nope_head_dim: u64,
    pub qk_rope_head_dim: u64,
    pub v_head_dim: u64,
}

/// Configuración de Mixture of Experts (MoE).
#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    pub num_experts: u64,
    pub num_experts_per_tok: u64,
    pub moe_intermediate_size: u64,
    pub shared_expert_intermediate_size: Option<u64>,
}

/// Configuración de capas híbridas con Gated DeltaNet / recurrencia lineal (Qwen3.5 / Qwen4).
#[derive(Clone, Debug, PartialEq)]
pub struct HybridConfig {
    pub full_attention_interval: u64,
    pub linear_key_head_dim: u64,
    pub linear_value_head_dim: u64,
    pub conv_kernel: u64,
}

/// Nodo individual de un grafo ONNX importado.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxNodeSpec {
    pub op_type: String,
    /// Dominio del operador; vacío es `ai.onnx`.
    pub domain: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub eps: f64,
    pub alpha: f64,
    pub beta: f64,
    pub trans_a: bool,
    pub trans_b: bool,
    /// `axis`, si el nodo lo trae: lo que vale si falta depende de la versión.
    pub axis: Option<i64>,
    pub stash_type: i64,
    pub approximate: String,
    /// Todos los atributos que trae, para rechazar los que el operador no tenga en cuenta.
    pub attrs: Vec<String>,
}

/// Grafo ONNX importado.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxGraphSpec {
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<OnnxNodeSpec>,
    /// Versión de `ai.onnx`; 0 si el fichero no la dice.
    pub opset: i64,
    /// Forma de los tensores que la declaran: números, nombres de dimensión o `?`.
    pub shapes: BTreeMap<String, Vec<String>>,
}

/// Descripción declarativa completa de un modelo o grafo a emitir como `OSIR-Core v1`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    pub name: String,
    pub family: ArchFamily,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub sliding_window: Option<u64>,
    pub qk_norm: bool,
    pub gated_attention: bool,
    pub activation: Activation,
    pub mla: Option<MlaConfig>,
    pub moe: Option<MoeConfig>,
    pub hybrid: Option<HybridConfig>,
    pub mtp_heads: u64,
    pub onnx: Option<OnnxGraphSpec>,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            name: "model".into(),
            family: ArchFamily::Llama,
            vocab_size: 32000,
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            sliding_window: None,
            qk_norm: false,
            gated_attention: false,
            activation: Activation::SwiGlu,
            mla: None,
            moe: None,
            hybrid: None,
            mtp_heads: 0,
            onnx: None,
        }
    }
}

/// Opciones de emisión del frontend declarativo → `OSIR-Core v1`.
#[derive(Clone, Debug)]
pub struct EmitOptions {
    pub module_name: Option<String>,
    pub contract: NumericContract,
    pub use_mma: bool,
    /// Si se indica, genera un bloque `lora_linear` de rango `r` y su pasada inversa
    /// verificada `lora_linear_grad` usando `osir_core::autodiff`.
    pub lora_rank: Option<u64>,
    /// En un ONNX con las formas fijas, quita antes los canales, los tensores y los nodos que no
    /// aportan nada. Supone que dentro de la red no hay infinitos ni NaN.
    pub simplify: bool,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            module_name: None,
            contract: NumericContract::Ieee754,
            use_mma: false,
            lora_rank: None,
            simplify: false,
        }
    }
}
