//! Backend SPIR-V 1.3 de OSIR (`--target=spirv`).
//!
//! Escribe los kernels de [`crate::gpu`] en el binario de Vulkan (`.spv`: modelo `Logical GLSL450`, `GLCompute`) y en su ensamblador
//! (`.spvasm`), sin dependencias. Qué significa cada operación ya viene resuelto; aquí queda lo del formato:
//! - Los bloques. Una variable es un `OpVariable` del principio de la función, y un bucle o un `if`, los suyos con su `Merge`.
//! - La memoria. Cada buffer es un `StorageBuffer`, y los escalares van juntos en el último: la cuenta, las longitudes y las
//!   capturas, cada una alineada a su tamaño. Un registro tiene un tipo en memoria, con el sitio de cada campo, y otro sin él.
//! - Las capacidades (`Int64`, `Float64`, `Int8`, …) se declaran solo si el módulo las usa.
//! - Las cuentas `ieee754` llevan `NoContraction`, que impide juntarlas en una FMA.

use crate::generic::LowerError;
use crate::gpu::ayudas::Ayuda;
use crate::gpu::ficha::{self, Ficha};
use crate::gpu::nucleo::*;
use crate::gpu::{baja, pasos, texto};
use crate::metal::{GpuLimit, MetalBuffer, MetalKernel, MetalKernelKind};
use osir_core::*;
use osir_plan::*;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

// --- Constantes oficiales de la especificación SPIR-V 1.3 ---
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_3: u32 = 0x0001_0300;

/// Cada instrucción con su número y su nombre en el ensamblador.
macro_rules! instrucciones {
    ($($c:ident = $n:literal $t:literal)*) => {
        $(const $c: u16 = $n;)*

        fn op_name(op: u16) -> &'static str {
            match op {
                $($c => $t,)*
                _ => "OpUnknown",
            }
        }
    };
}

instrucciones! {
    OP_NAME = 5 "OpName"
    OP_EXTENSION = 10 "OpExtension"
    OP_EXT_INST_IMPORT = 11 "OpExtInstImport"
    OP_EXT_INST = 12 "OpExtInst"
    OP_MEMORY_MODEL = 14 "OpMemoryModel"
    OP_ENTRY_POINT = 15 "OpEntryPoint"
    OP_EXECUTION_MODE = 16 "OpExecutionMode"
    OP_CAPABILITY = 17 "OpCapability"
    OP_TYPE_VOID = 19 "OpTypeVoid"
    OP_TYPE_BOOL = 20 "OpTypeBool"
    OP_TYPE_INT = 21 "OpTypeInt"
    OP_TYPE_FLOAT = 22 "OpTypeFloat"
    OP_TYPE_VECTOR = 23 "OpTypeVector"
    OP_TYPE_ARRAY = 28 "OpTypeArray"
    OP_TYPE_RUNTIME_ARRAY = 29 "OpTypeRuntimeArray"
    OP_TYPE_STRUCT = 30 "OpTypeStruct"
    OP_TYPE_POINTER = 32 "OpTypePointer"
    OP_TYPE_FUNCTION = 33 "OpTypeFunction"
    OP_CONSTANT_TRUE = 41 "OpConstantTrue"
    OP_CONSTANT_FALSE = 42 "OpConstantFalse"
    OP_SPEC_CONSTANT_FALSE = 49 "OpSpecConstantFalse"
    OP_CONSTANT = 43 "OpConstant"
    OP_CONSTANT_COMPOSITE = 44 "OpConstantComposite"
    OP_CONSTANT_NULL = 46 "OpConstantNull"
    OP_FUNCTION = 54 "OpFunction"
    OP_FUNCTION_PARAMETER = 55 "OpFunctionParameter"
    OP_FUNCTION_END = 56 "OpFunctionEnd"
    OP_FUNCTION_CALL = 57 "OpFunctionCall"
    OP_VARIABLE = 59 "OpVariable"
    OP_LOAD = 61 "OpLoad"
    OP_STORE = 62 "OpStore"
    OP_ACCESS_CHAIN = 65 "OpAccessChain"
    OP_DECORATE = 71 "OpDecorate"
    OP_MEMBER_DECORATE = 72 "OpMemberDecorate"
    OP_COMPOSITE_CONSTRUCT = 80 "OpCompositeConstruct"
    OP_COMPOSITE_EXTRACT = 81 "OpCompositeExtract"
    OP_CONVERT_F_TO_U = 109 "OpConvertFToU"
    OP_CONVERT_F_TO_S = 110 "OpConvertFToS"
    OP_CONVERT_S_TO_F = 111 "OpConvertSToF"
    OP_CONVERT_U_TO_F = 112 "OpConvertUToF"
    OP_U_CONVERT = 113 "OpUConvert"
    OP_S_CONVERT = 114 "OpSConvert"
    OP_F_CONVERT = 115 "OpFConvert"
    OP_BITCAST = 124 "OpBitcast"
    OP_S_NEGATE = 126 "OpSNegate"
    OP_F_NEGATE = 127 "OpFNegate"
    OP_I_ADD = 128 "OpIAdd"
    OP_F_ADD = 129 "OpFAdd"
    OP_I_SUB = 130 "OpISub"
    OP_F_SUB = 131 "OpFSub"
    OP_I_MUL = 132 "OpIMul"
    OP_F_MUL = 133 "OpFMul"
    OP_U_DIV = 134 "OpUDiv"
    OP_S_DIV = 135 "OpSDiv"
    OP_F_DIV = 136 "OpFDiv"
    OP_U_MOD = 137 "OpUMod"
    OP_LOGICAL_EQUAL = 164 "OpLogicalEqual"
    OP_LOGICAL_NOT_EQUAL = 165 "OpLogicalNotEqual"
    OP_LOGICAL_OR = 166 "OpLogicalOr"
    OP_LOGICAL_AND = 167 "OpLogicalAnd"
    OP_LOGICAL_NOT = 168 "OpLogicalNot"
    OP_SELECT = 169 "OpSelect"
    OP_I_EQUAL = 170 "OpIEqual"
    OP_I_NOT_EQUAL = 171 "OpINotEqual"
    OP_U_GREATER_THAN = 172 "OpUGreaterThan"
    OP_S_GREATER_THAN = 173 "OpSGreaterThan"
    OP_U_GREATER_THAN_EQUAL = 174 "OpUGreaterThanEqual"
    OP_S_GREATER_THAN_EQUAL = 175 "OpSGreaterThanEqual"
    OP_U_LESS_THAN = 176 "OpULessThan"
    OP_S_LESS_THAN = 177 "OpSLessThan"
    OP_U_LESS_THAN_EQUAL = 178 "OpULessThanEqual"
    OP_S_LESS_THAN_EQUAL = 179 "OpSLessThanEqual"
    OP_F_ORD_EQUAL = 180 "OpFOrdEqual"
    OP_F_UNORD_NOT_EQUAL = 183 "OpFUnordNotEqual"
    OP_F_ORD_LESS_THAN = 184 "OpFOrdLessThan"
    OP_F_ORD_GREATER_THAN = 186 "OpFOrdGreaterThan"
    OP_F_ORD_LESS_THAN_EQUAL = 188 "OpFOrdLessThanEqual"
    OP_F_ORD_GREATER_THAN_EQUAL = 190 "OpFOrdGreaterThanEqual"
    OP_SHIFT_RIGHT_LOGICAL = 194 "OpShiftRightLogical"
    OP_SHIFT_RIGHT_ARITHMETIC = 195 "OpShiftRightArithmetic"
    OP_SHIFT_LEFT_LOGICAL = 196 "OpShiftLeftLogical"
    OP_BITWISE_OR = 197 "OpBitwiseOr"
    OP_BITWISE_XOR = 198 "OpBitwiseXor"
    OP_BITWISE_AND = 199 "OpBitwiseAnd"
    OP_NOT = 200 "OpNot"
    OP_BIT_COUNT = 205 "OpBitCount"
    OP_CONTROL_BARRIER = 224 "OpControlBarrier"
    OP_ATOMIC_LOAD = 227 "OpAtomicLoad"
    OP_ATOMIC_OR = 240 "OpAtomicOr"
    OP_LOOP_MERGE = 246 "OpLoopMerge"
    OP_SELECTION_MERGE = 247 "OpSelectionMerge"
    OP_LABEL = 248 "OpLabel"
    OP_BRANCH = 249 "OpBranch"
    OP_BRANCH_CONDITIONAL = 250 "OpBranchConditional"
    OP_RETURN = 253 "OpReturn"
    OP_RETURN_VALUE = 254 "OpReturnValue"
    OP_S_DOT = 4450 "OpSDotKHR"
    OP_U_DOT = 4451 "OpUDotKHR"
    OP_SU_DOT = 4452 "OpSUDotKHR"
}

// GLSL.std.450 extended instructions
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_TRUNC: u32 = 3;
const GLSL_POW: u32 = 26;
const GLSL_EXP: u32 = 27;
const GLSL_LOG: u32 = 28;
const GLSL_SQRT: u32 = 31;
const GLSL_FMA: u32 = 50;
const GLSL_FIND_ILSB: u32 = 73;
const GLSL_FIND_UMSB: u32 = 75;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_FLOAT64: u32 = 10;
const CAP_INT64: u32 = 11;
const CAP_INT16: u32 = 22;
const CAP_INT8: u32 = 39;
const CAP_STORAGE_16: u32 = 4433;
const CAP_STORAGE_8: u32 = 4448;
const CAP_DOT_BYTES: u32 = 6018;
const CAP_DOT: u32 = 6019;

// Addressing / Memory / Execution
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_GL_COMPUTE: u32 = 5;
const MODE_LOCAL_SIZE: u32 = 17;

// Storage Classes
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
/// La constante que enciende quien lanza cuando la `fma` de su GPU redondea una sola vez. Acorta las divisiones `ieee754`, con los mismos
/// bits. Si no dice nada, van con enteros, que vale en cualquiera.
pub const SPIRV_FMA_EXACTA: u32 = 0;

const DEC_SPEC_ID: u32 = 1;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_ALIASED: u32 = 20;
const DEC_NO_CONTRACTION: u32 = 23;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

// BuiltIns
const BI_WORKGROUP_ID: u32 = 26;
const BI_GLOBAL_INVOCATION_ID: u32 = 28;
const BI_LOCAL_INVOCATION_INDEX: u32 = 29;

// Scopes & Memory Semantics
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SEM_NONE: u32 = 0;
const SEM_WORKGROUP_ACQ_REL: u32 = 0x108; // AcquireRelease | WorkgroupMemory

/// Resultado completo de compilar un módulo OSIR a SPIR-V 1.3.
#[derive(Debug, Clone)]
pub struct SpirvModule {
    pub words: Vec<u32>,
    pub kernels: Vec<MetalKernel>,
}

impl SpirvModule {
    /// Bytes little-endian del fichero `.spv`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Ensamblador SPIR-V legible (`.spvasm`) del flujo de instrucciones exacto.
    pub fn to_text(&self) -> String {
        disassemble_spirv(&self.words)
    }
}

/// Emite el módulo SPIR-V binario + metadatos de núcleos.
pub fn emit_spirv_gpu_module(module: &Module, plan: &ModulePlan) -> Result<SpirvModule, LowerError> {
    escribe(module, plan, &ficha::SPIRV)
}

/// Lo mismo para una GPU con Vulkan que solo tenga lo obligatorio: los enteros de 64, de 16 y de 8 bits van en palabras de 32, y no
/// hay `f64`. Es la misma traducción con otra ficha.
pub fn emit_spirv_gpu_basico(module: &Module, plan: &ModulePlan) -> Result<SpirvModule, LowerError> {
    escribe(module, plan, &ficha::SPIRV_BASICO)
}

fn escribe(module: &Module, plan: &ModulePlan, f: &'static Ficha) -> Result<SpirvModule, LowerError> {
    let nucleos: Vec<Nucleo> = baja::modulo(module, plan, f)?.iter().map(|n| pasos::prepara(n, f)).collect();
    let mut b = SpirvBuilder::new(module, f);
    for (i, n) in nucleos.iter().enumerate() {
        b.kernel(i, n);
    }
    Ok(b.finish())
}

/// Emite la representación textual SPIR-V (`.spvasm`) de un módulo.
pub fn emit_spirv_gpu_text(module: &Module, plan: &ModulePlan) -> Result<String, LowerError> {
    emit_spirv_gpu_module(module, plan).map(|m| m.to_text())
}

/// Todos los límites que SPIR-V no admite en `module` (el mismo traductor que [`emit_spirv_gpu_module`]).
pub fn spirv_limits(module: &Module, plan: &ModulePlan) -> Vec<GpuLimit> {
    baja::limites(module, plan, &ficha::SPIRV)
}

// ---------------------------------------------------------------------------
// Constructor de instrucciones y secciones SPIR-V (§2.4)
// ---------------------------------------------------------------------------

#[derive(Clone, Hash, PartialEq, Eq)]
enum TyKey {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vec(u32, u32),
    Arr(u32, u32),
    RuntimeArr(u32),
    /// La memoria en que está y a qué apunta.
    Ptr(u32, u32),
    Fn(u32, Vec<u32>),
}

#[derive(Clone, Hash, PartialEq, Eq)]
enum ConstKey {
    Bool(bool),
    /// [`SPIRV_FMA_EXACTA`].
    FmaExacta,
    /// El tipo y los bits.
    U32(u32, u32),
    U64(u32, u64),
    Nulo(u32),
}

fn push_inst(buf: &mut Vec<u32>, op: u16, operands: &[u32]) {
    let wc = (operands.len() + 1) as u32;
    buf.push((wc << 16) | u32::from(op));
    buf.extend_from_slice(operands);
}

fn encode_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

struct SpirvBuilder<'a> {
    m: &'a Module,
    f: &'static Ficha,
    next_id: u32,
    caps: BTreeSet<u32>,
    exts: BTreeSet<&'static str>,
    glsl_ext: u32,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    functions: Vec<u32>,
    ty_cache: HashMap<TyKey, u32>,
    const_cache: HashMap<ConstKey, u32>,
    /// Los registros, en memoria (`true`) y fuera de ella.
    record_tys: HashMap<(String, bool), u32>,
    /// `gid`, `lid` y `wid`.
    builtins: HashMap<u32, u32>,
    ayudas: HashMap<Ayuda, u32>,
    kernels: Vec<MetalKernel>,
}

impl<'a> SpirvBuilder<'a> {
    fn new(m: &'a Module, f: &'static Ficha) -> Self {
        Self {
            m,
            f,
            next_id: 2, // %1 reservado para GLSL.std.450
            caps: BTreeSet::from([CAP_SHADER]),
            exts: BTreeSet::new(),
            glsl_ext: 1,
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            functions: Vec::new(),
            ty_cache: HashMap::new(),
            const_cache: HashMap::new(),
            record_tys: HashMap::new(),
            builtins: HashMap::new(),
            ayudas: HashMap::new(),
            kernels: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn name(&mut self, id: u32, s: &str) {
        let mut ops = vec![id];
        ops.extend(encode_str(s));
        push_inst(&mut self.names, OP_NAME, &ops);
    }

    fn decorate(&mut self, id: u32, dec: u32, extra: &[u32]) {
        push_inst(&mut self.decorations, OP_DECORATE, &[&[id, dec], extra].concat());
    }

    fn member_decorate(&mut self, st: u32, member: u32, dec: u32, extra: &[u32]) {
        push_inst(&mut self.decorations, OP_MEMBER_DECORATE, &[&[st, member, dec], extra].concat());
    }

    /// Un tipo que se declara una sola vez.
    fn tipo_unico(&mut self, k: TyKey, op: u16, ops: &[u32]) -> u32 {
        if let Some(&id) = self.ty_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, op, &[&[id], ops].concat());
        self.ty_cache.insert(k, id);
        id
    }

    fn ty_void(&mut self) -> u32 {
        self.tipo_unico(TyKey::Void, OP_TYPE_VOID, &[])
    }

    fn ty_bool(&mut self) -> u32 {
        self.tipo_unico(TyKey::Bool, OP_TYPE_BOOL, &[])
    }

    fn ty_int(&mut self, bits: u32, signed: bool) -> u32 {
        self.caps.extend(match bits {
            8 => Some(CAP_INT8),
            16 => Some(CAP_INT16),
            64 => Some(CAP_INT64),
            _ => None,
        });
        self.tipo_unico(TyKey::Int(bits, signed), OP_TYPE_INT, &[bits, signed.into()])
    }

    fn ty_float(&mut self, bits: u32) -> u32 {
        self.caps.extend(match bits {
            16 => Some(CAP_FLOAT16),
            64 => Some(CAP_FLOAT64),
            _ => None,
        });
        self.tipo_unico(TyKey::Float(bits), OP_TYPE_FLOAT, &[bits])
    }

    fn ty_vec(&mut self, elem: u32, n: u32) -> u32 {
        self.tipo_unico(TyKey::Vec(elem, n), OP_TYPE_VECTOR, &[elem, n])
    }

    fn ty_array(&mut self, elem: u32, len: u32) -> u32 {
        let len = self.const_u32(len);
        self.tipo_unico(TyKey::Arr(elem, len), OP_TYPE_ARRAY, &[elem, len])
    }

    fn ty_runtime_array(&mut self, elem: u32, stride: u32) -> u32 {
        let antes = self.ty_cache.contains_key(&TyKey::RuntimeArr(elem));
        let id = self.tipo_unico(TyKey::RuntimeArr(elem), OP_TYPE_RUNTIME_ARRAY, &[elem]);
        if !antes {
            self.decorate(id, DEC_ARRAY_STRIDE, &[stride]);
        }
        id
    }

    fn ty_ptr(&mut self, sc: u32, pointee: u32) -> u32 {
        self.tipo_unico(TyKey::Ptr(sc, pointee), OP_TYPE_POINTER, &[sc, pointee])
    }

    fn ty_fn(&mut self, vuelve: u32, params: Vec<u32>) -> u32 {
        let ops = [&[vuelve], &params[..]].concat();
        self.tipo_unico(TyKey::Fn(vuelve, params), OP_TYPE_FUNCTION, &ops)
    }

    fn ty_struct(&mut self, fields: &[u32], offsets: &[u32]) -> u32 {
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_STRUCT, &[&[id], fields].concat());
        for (i, &off) in offsets.iter().enumerate() {
            self.member_decorate(id, i as u32, DEC_OFFSET, &[off]);
        }
        id
    }

    /// El tipo de un valor.
    fn ty(&mut self, t: &Tipo) -> u32 {
        match t {
            Tipo::Bool => self.ty_bool(),
            Tipo::Int { signo, bits } => self.ty_int(*bits, *signo),
            Tipo::Real(n) => self.ty_float(*n),
            Tipo::Par => {
                let u = self.ty_int(32, false);
                self.ty_vec(u, 2)
            }
            Tipo::Reg(n) => self.registro(n, false),
        }
    }

    fn registro(&mut self, n: &str, memoria: bool) -> u32 {
        if let Some(&id) = self.record_tys.get(&(n.to_string(), memoria)) {
            return id;
        }
        let campos = campos(self.m, n);
        let tys: Vec<u32> = campos.iter().map(|t| if memoria { self.en_memoria(t) } else { self.ty(&pasos::campo(self.m, self.f, t)) }).collect();
        let mut at = 0u32;
        let sitios: Vec<u32> = campos
            .iter()
            .map(|t| {
                let (n, al) = baja::ocupa(self.m, t);
                at = at.next_multiple_of(al) + n;
                at - n
            })
            .collect();
        let id = self.ty_struct(&tys, if memoria { &sitios } else { &[] });
        self.name(id, n);
        self.record_tys.insert((n.to_string(), memoria), id);
        id
    }

    /// El tipo en que se guarda en memoria.
    fn en_memoria(&mut self, t: &TypeExpr) -> u32 {
        if let TypeExpr::Named(n) = t {
            return self.registro(n, true);
        }
        match baja::ocupa(self.m, t).0 {
            1 => {
                self.caps.insert(CAP_STORAGE_8);
                self.exts.insert("SPV_KHR_8bit_storage");
            }
            2 => {
                self.caps.insert(CAP_STORAGE_16);
                self.exts.insert("SPV_KHR_16bit_storage");
            }
            _ => {}
        }
        // `bool` no tiene forma en memoria.
        let t = if *t == TypeExpr::Bool { U32 } else { pasos::campo(self.m, self.f, t) };
        self.ty(&t)
    }

    fn const_bool(&mut self, v: bool) -> u32 {
        let tb = self.ty_bool();
        self.constante(ConstKey::Bool(v), if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, tb, &[])
    }

    fn constante(&mut self, k: ConstKey, op: u16, ty: u32, ops: &[u32]) -> u32 {
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, op, &[&[ty, id], ops].concat());
        self.const_cache.insert(k, id);
        id
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let t = self.ty_int(32, false);
        self.constante(ConstKey::U32(t, v), OP_CONSTANT, t, &[v])
    }

    fn cte(&mut self, c: &Cte) -> u32 {
        let ty = self.ty(&c.ty);
        match &c.ty {
            Tipo::Bool => self.const_bool(c.bits != 0),
            Tipo::Reg(_) => self.constante(ConstKey::Nulo(ty), OP_CONSTANT_NULL, ty, &[]),
            Tipo::Par if c.bits == 0 => self.constante(ConstKey::Nulo(ty), OP_CONSTANT_NULL, ty, &[]),
            Tipo::Par => {
                let m = [self.const_u32(c.bits as u32), self.const_u32((c.bits >> 32) as u32)];
                self.constante(ConstKey::U64(ty, c.bits), OP_CONSTANT_COMPOSITE, ty, &m)
            }
            t if t.bits() == 64 => self.constante(ConstKey::U64(ty, c.bits), OP_CONSTANT, ty, &[c.bits as u32, (c.bits >> 32) as u32]),
            // Los cortos con signo van extendidos a 32 bits.
            t => {
                let b = if t.signo() { c.valor() as u32 } else { c.bits as u32 };
                self.constante(ConstKey::U32(ty, b), OP_CONSTANT, ty, &[b])
            }
        }
    }

    /// La variable de entrada `bi`: un `uvec3` o, el índice de dentro del grupo, un `u32`.
    fn builtin(&mut self, bi: u32) -> u32 {
        if let Some(&id) = self.builtins.get(&bi) {
            return id;
        }
        let mut t = self.ty_int(32, false);
        if bi != BI_LOCAL_INVOCATION_INDEX {
            t = self.ty_vec(t, 3);
        }
        let p = self.ty_ptr(SC_INPUT, t);
        let id = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[p, id, SC_INPUT]);
        self.decorate(id, DEC_BUILT_IN, &[bi]);
        self.builtins.insert(bi, id);
        id
    }

    /// Un buffer con lo que haya en `ty`, que ya lleva el sitio de cada cosa.
    fn storage_var(&mut self, ty: u32, binding: u32, name: &str) -> u32 {
        self.decorate(ty, DEC_BLOCK, &[]);
        let ptr = self.ty_ptr(SC_STORAGE_BUFFER, ty);
        let var = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[ptr, var, SC_STORAGE_BUFFER]);
        self.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
        self.decorate(var, DEC_BINDING, &[binding]);
        self.name(var, name);
        var
    }

    fn storage_array(&mut self, elem: u32, stride: u32, binding: u32, name: &str) -> u32 {
        let arr = self.ty_runtime_array(elem, stride);
        let blk = self.ty_struct(&[arr], &[0]);
        self.storage_var(blk, binding, name)
    }

    fn finish(self) -> SpirvModule {
        let mut words = Vec::with_capacity(
            5 + self.caps.len() * 2
                + self.exts.len() * 8
                + 8
                + self.entry_points.len()
                + self.exec_modes.len()
                + self.names.len()
                + self.decorations.len()
                + self.types_consts.len()
                + self.functions.len(),
        );
        // 1. Cabecera SPIR-V 1.3
        words.extend([SPIRV_MAGIC, SPIRV_VERSION_1_3, 0, self.next_id, 0]);
        // 2. Capacidades
        for &c in &self.caps {
            push_inst(&mut words, OP_CAPABILITY, &[c]);
        }
        // 3. Extensiones
        for &ext in &self.exts {
            let enc = encode_str(ext);
            push_inst(&mut words, OP_EXTENSION, &enc);
        }
        // 4. ExtInstImport GLSL.std.450
        let mut imp = vec![self.glsl_ext];
        imp.extend(encode_str("GLSL.std.450"));
        push_inst(&mut words, OP_EXT_INST_IMPORT, &imp);
        // 5. Modelo de memoria
        push_inst(&mut words, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
        // 6..11. Resto de secciones en orden §2.4
        words.extend_from_slice(&self.entry_points);
        words.extend_from_slice(&self.exec_modes);
        words.extend_from_slice(&self.names);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts);
        words.extend_from_slice(&self.functions);
        SpirvModule { words, kernels: self.kernels }
    }

    // --- Un kernel ---

    fn kernel(&mut self, i: usize, n: &Nucleo) {
        for a in texto::ayudas(self.f, &texto::llamadas(&n.cuerpo)) {
            self.funcion(&a);
        }
        let mut k = n.kernel(n.nombre.clone());
        if let Some(i) = k.buffers.iter().position(|b| *b == MetalBuffer::Trap) {
            k.buffers.remove(i);
            k.buffers.insert(n.bufs.len(), MetalBuffer::Trap);
        }
        let pfx = format!("k{i}");
        let u32_t = self.ty_int(32, false);
        let (mut trap, mut bufs, mut leidos, mut binding) = (0, vec![], 0, 0u32);
        for (j, b) in n.bufs.iter().enumerate() {
            let nombre = match &b.papel {
                MetalBuffer::Partial => "partial".to_string(),
                MetalBuffer::Slice { write: true, .. } => "out".into(),
                _ if j >= n.propios => {
                    leidos += 1;
                    format!("sl{}", leidos - 1)
                }
                _ if n.clase == MetalKernelKind::BatchDot => ["query", "db"][j].into(),
                _ => "in".into(),
            };
            // Sin memoria de 8 y 16 bits, por palabras.
            let palabras = b.elem.es_int() && b.elem.bits() < 32 && !self.f.enteros_cortos;
            let (t, paso) = if palabras { (u32_t, 4) } else { (self.en_memoria(&b.osir), baja::ocupa(self.m, &b.osir).0) };
            let var = self.storage_array(t, paso, binding, &format!("{pfx}_{nombre}"));
            // Los mismos bytes, de 16 en 16: lo que no llena los últimos solo se lee de uno en uno.
            let cuatro = hay(&n.cuerpo, &|x| matches!(x, Inst::LeeCuatro { buf, .. } if *buf == j)).then(|| {
                let (t, paso) = if b.elem.es_int() && b.elem.bits() < 32 { (u32_t, 4) } else { (t, paso) };
                let v4 = self.ty_vec(t, 4);
                self.storage_array(v4, 4 * paso, binding, &format!("{pfx}_{nombre}_x4"))
            });
            let palabra = if !palabras && hay(&n.cuerpo, &|x| matches!(x, Inst::LeePalabra { buf, .. } if *buf == j)) {
                self.storage_array(u32_t, 4, binding, &format!("{pfx}_{nombre}_w"))
            } else {
                var
            };
            let varias = BTreeSet::from_iter([var, palabra].into_iter().chain(cuatro));
            if varias.len() > 1 {
                varias.iter().for_each(|v| self.decorate(*v, DEC_ALIASED, &[]));
            }
            bufs.push(Buffer { var, palabra, cuatro, osir: b.osir.clone(), atomico: b.atomico });
            binding += 1;
        }
        // El de las trampas, detrás de todos los demás.
        if n.trampas() {
            trap = self.storage_array(u32_t, 4, binding, &format!("{pfx}_trap"));
            binding += 1;
        }

        // Los escalares.
        let (mut tys, mut sitios, mut at) = (vec![], vec![], 0u32);
        let osir = |p: &Papel| match p {
            Papel::Cuenta | Papel::CapturaU32(_) => TypeExpr::Int { signed: false, width: IntWidth::W32, sem: IntSem::Wrap },
            Papel::Largo(_) => TypeExpr::u64_wrap(),
            Papel::Captura(_, t) => t.clone(),
        };
        for (_, p) in &n.params {
            let t = osir(p);
            let (n, al) = baja::ocupa(self.m, &t);
            tys.push(self.en_memoria(&t));
            at = at.next_multiple_of(al);
            sitios.push(at);
            at += n;
        }
        let blk = self.ty_struct(&tys, &sitios);
        let params = self.storage_var(blk, binding, &format!("{pfx}_params"));

        let grupo = n.compartida.as_ref().map(|(t, k)| {
            let t = self.ty(t);
            let arr = self.ty_array(t, *k);
            let p = self.ty_ptr(SC_WORKGROUP, arr);
            let var = self.id();
            push_inst(&mut self.types_consts, OP_VARIABLE, &[p, var, SC_WORKGROUP]);
            (var, t)
        });

        let usa = |v: V| hay(&n.cuerpo, &|i| args(i).contains(&&Arg::V(v)));
        let entradas: Vec<(V, u32)> = [(n.gid, BI_GLOBAL_INVOCATION_ID), (n.lid, BI_LOCAL_INVOCATION_INDEX), (n.wid, BI_WORKGROUP_ID)].into_iter().filter(|(v, _)| usa(*v)).collect();
        let vars: Vec<u32> = entradas.iter().map(|(_, b)| self.builtin(*b)).collect();
        let fn_id = self.id();
        self.name(fn_id, &n.nombre);
        let ep = [&[EXEC_GL_COMPUTE, fn_id], &encode_str(&n.nombre)[..], &vars].concat();
        push_inst(&mut self.entry_points, OP_ENTRY_POINT, &ep);
        push_inst(&mut self.exec_modes, OP_EXECUTION_MODE, &[fn_id, MODE_LOCAL_SIZE, n.grupo, 1, 1]);

        let mut c = Cuerpo { b: self, tipos: &n.tipos, ids: HashMap::new(), vars: vec![], code: vec![], bufs, trap, grupo, salidas: vec![] };
        for ((v, bi), var) in entradas.iter().zip(vars) {
            let u = c.b.ty_int(32, false);
            let id = if *bi == BI_LOCAL_INVOCATION_INDEX {
                c.da(OP_LOAD, u, &[var])
            } else {
                let t3 = c.b.ty_vec(u, 3);
                let x = c.da(OP_LOAD, t3, &[var]);
                c.da(OP_COMPOSITE_EXTRACT, u, &[x, 0])
            };
            c.ids.insert(*v, id);
        }
        for (j, (v, p)) in n.params.iter().enumerate() {
            if usa(*v) {
                let j = c.b.const_u32(j as u32);
                let id = c.carga(params, &[j], &osir(p), false);
                c.ids.insert(*v, id);
            }
        }
        c.bloque(&n.cuerpo);
        push_inst(&mut c.code, OP_RETURN, &[]);
        let (vars, code) = (c.vars, c.code);
        let void = self.ty_void();
        let fn_ty = self.ty_fn(void, vec![]);
        self.pon_funcion(void, fn_id, fn_ty, &[], &vars, &code);
        self.kernels.push(k);
    }

    fn pon_funcion(&mut self, vuelve: u32, id: u32, ty: u32, params: &[u32], vars: &[u32], code: &[u32]) {
        let entra = self.id();
        let f = &mut self.functions;
        push_inst(f, OP_FUNCTION, &[vuelve, id, 0, ty]);
        f.extend_from_slice(params);
        push_inst(f, OP_LABEL, &[entra]);
        f.extend_from_slice(vars);
        f.extend_from_slice(code);
        push_inst(f, OP_FUNCTION_END, &[]);
    }

    fn funcion(&mut self, a: &crate::gpu::ayudas::Funcion) {
        if self.ayudas.contains_key(&a.ayuda) {
            return;
        }
        let id = if a.ayuda.con_fma() {
            let fma = self.escribe(&a.ayuda.funcion(self.f, true), "_fma");
            let enteros = self.escribe(a, "_enteros");
            self.escoge(a, fma, enteros)
        } else {
            self.escribe(a, "")
        };
        self.ayudas.insert(a.ayuda, id);
    }

    /// La función que llama a una u otra según [`SPIRV_FMA_EXACTA`]. Al crear el kernel ya se sabe, y la otra desaparece.
    fn escoge(&mut self, a: &crate::gpu::ayudas::Funcion, fma: u32, enteros: u32) -> u32 {
        let id = self.id();
        self.name(id, &a.nombre);
        let tb = self.ty_bool();
        let nueva = !self.const_cache.contains_key(&ConstKey::FmaExacta);
        let cual = self.constante(ConstKey::FmaExacta, OP_SPEC_CONSTANT_FALSE, tb, &[]);
        if nueva {
            self.name(cual, "osir_fma_exacta");
            self.decorate(cual, DEC_SPEC_ID, &[SPIRV_FMA_EXACTA]);
        }
        let vuelve = self.ty(&a.vuelve);
        let mut c = Cuerpo { b: self, tipos: &a.tipos, ids: HashMap::new(), vars: vec![], code: vec![], bufs: vec![], trap: 0, grupo: None, salidas: vec![] };
        let (mut params, mut tys, mut args) = (vec![], vec![], vec![]);
        for v in &a.params {
            let (t, p) = (c.b.ty(&a.tipos[*v as usize]), c.b.id());
            push_inst(&mut params, OP_FUNCTION_PARAMETER, &[t, p]);
            args.push(p);
            tys.push(t);
        }
        let var = c.variable(&a.vuelve);
        let [si, no, fin] = [(); 3].map(|()| c.b.id());
        push_inst(&mut c.code, OP_SELECTION_MERGE, &[fin, 0]);
        push_inst(&mut c.code, OP_BRANCH_CONDITIONAL, &[cual, si, no]);
        for (lado, f) in [(si, fma), (no, enteros)] {
            c.etiqueta(lado);
            let r = c.da(OP_FUNCTION_CALL, vuelve, &[&[f], args.as_slice()].concat());
            push_inst(&mut c.code, OP_STORE, &[var, r]);
            c.salta(fin);
        }
        c.etiqueta(fin);
        let r = c.da(OP_LOAD, vuelve, &[var]);
        push_inst(&mut c.code, OP_RETURN_VALUE, &[r]);
        let (vars, code) = (c.vars, c.code);
        let fn_ty = self.ty_fn(vuelve, tys);
        self.pon_funcion(vuelve, id, fn_ty, &params, &vars, &code);
        id
    }

    fn escribe(&mut self, a: &crate::gpu::ayudas::Funcion, cola: &str) -> u32 {
        let id = self.id();
        self.name(id, &format!("{}{cola}", a.nombre));
        let mut c = Cuerpo { b: self, tipos: &a.tipos, ids: HashMap::new(), vars: vec![], code: vec![], bufs: vec![], trap: 0, grupo: None, salidas: vec![] };
        let (mut params, mut tys) = (vec![], vec![]);
        for v in &a.params {
            let (t, p) = (c.b.ty(&a.tipos[*v as usize]), c.b.id());
            push_inst(&mut params, OP_FUNCTION_PARAMETER, &[t, p]);
            c.ids.insert(*v, p);
            tys.push(t);
        }
        c.bloque(&a.cuerpo);
        let r = c.arg(&a.resultado);
        push_inst(&mut c.code, OP_RETURN_VALUE, &[r]);
        let (vars, code) = (c.vars, c.code);
        let vuelve = self.ty(&a.vuelve);
        let fn_ty = self.ty_fn(vuelve, tys);
        self.pon_funcion(vuelve, id, fn_ty, &params, &vars, &code);
        id
    }
}

fn campos(m: &Module, n: &str) -> Vec<TypeExpr> {
    m.find_type(n).map_or(&[][..], |d| &d.fields).iter().map(|(_, t)| t.clone()).collect()
}

#[derive(Clone)]
struct Buffer {
    var: u32,
    /// Otra variable en el mismo sitio, de palabras de 32 bits, si se lee así y lo que guarda es más corto. Si no, la misma.
    palabra: u32,
    /// Otra más, de vectores de cuatro.
    cuatro: Option<u32>,
    osir: TypeExpr,
    atomico: bool,
}

/// Lo de dentro de una función.
struct Cuerpo<'b, 'a> {
    b: &'b mut SpirvBuilder<'a>,
    tipos: &'b [Tipo],
    ids: HashMap<V, u32>,
    /// Los `OpVariable`, que van al principio.
    vars: Vec<u32>,
    code: Vec<u32>,
    bufs: Vec<Buffer>,
    trap: u32,
    /// La memoria del grupo de trabajo y el tipo de cada elemento.
    grupo: Option<(u32, u32)>,
    /// Dónde se sale de cada bucle abierto.
    salidas: Vec<u32>,
}

impl Cuerpo<'_, '_> {
    /// Una instrucción que da un valor de tipo `ty`.
    fn da(&mut self, op: u16, ty: u32, ops: &[u32]) -> u32 {
        let id = self.b.id();
        push_inst(&mut self.code, op, &[&[ty, id], ops].concat());
        id
    }

    fn glsl(&mut self, ty: u32, cual: u32, ops: &[u32]) -> u32 {
        let ext = self.b.glsl_ext;
        self.da(OP_EXT_INST, ty, &[&[ext, cual], ops].concat())
    }

    fn arg(&mut self, a: &Arg) -> u32 {
        match a {
            Arg::V(v) => self.ids[v],
            Arg::C(c) => self.b.cte(c),
        }
    }

    fn de(&self, a: &Arg) -> Tipo {
        match a {
            Arg::V(v) => self.tipos[*v as usize].clone(),
            Arg::C(c) => c.ty.clone(),
        }
    }

    fn etiqueta(&mut self, id: u32) {
        push_inst(&mut self.code, OP_LABEL, &[id]);
    }

    fn salta(&mut self, a: u32) {
        push_inst(&mut self.code, OP_BRANCH, &[a]);
    }

    fn puntero(&mut self, sc: u32, ty: u32, var: u32, camino: &[u32]) -> u32 {
        let p = self.b.ty_ptr(sc, ty);
        self.da(OP_ACCESS_CHAIN, p, &[&[var], camino].concat())
    }

    /// Lee un valor de un `StorageBuffer`; un registro, campo a campo.
    fn carga(&mut self, var: u32, camino: &[u32], t: &TypeExpr, atomico: bool) -> u32 {
        if let TypeExpr::Named(n) = t {
            let mut partes = vec![];
            for (i, t) in campos(self.b.m, n).iter().enumerate() {
                let i = self.b.const_u32(i as u32);
                partes.push(self.carga(var, &[camino, &[i]].concat(), t, atomico));
            }
            let ty = self.b.registro(n, false);
            return self.da(OP_COMPOSITE_CONSTRUCT, ty, &partes);
        }
        let ty = self.b.en_memoria(t);
        let p = self.puntero(SC_STORAGE_BUFFER, ty, var, camino);
        let x = if atomico {
            let (sc, sm) = (self.b.const_u32(SCOPE_DEVICE), self.b.const_u32(SEM_NONE));
            self.da(OP_ATOMIC_LOAD, ty, &[p, sc, sm])
        } else {
            self.da(OP_LOAD, ty, &[p])
        };
        if *t != TypeExpr::Bool {
            return x;
        }
        let (b, cero) = (self.b.ty_bool(), self.b.const_u32(0));
        self.da(OP_I_NOT_EQUAL, b, &[x, cero])
    }

    fn guarda(&mut self, var: u32, camino: &[u32], t: &TypeExpr, x: u32) {
        if let TypeExpr::Named(n) = t {
            for (i, t) in campos(self.b.m, n).iter().enumerate() {
                let ty = pasos::campo(self.b.m, self.b.f, t);
                let ty = self.b.ty(&ty);
                let parte = self.da(OP_COMPOSITE_EXTRACT, ty, &[x, i as u32]);
                let i = self.b.const_u32(i as u32);
                self.guarda(var, &[camino, &[i]].concat(), t, parte);
            }
            return;
        }
        let ty = self.b.en_memoria(t);
        let p = self.puntero(SC_STORAGE_BUFFER, ty, var, camino);
        push_inst(&mut self.code, OP_STORE, &[p, x]);
    }

    fn si(&mut self, c: u32, si: impl FnOnce(&mut Self), no: Option<&[Inst]>) {
        let [a, b, fin] = [self.b.id(), self.b.id(), self.b.id()];
        push_inst(&mut self.code, OP_SELECTION_MERGE, &[fin, 0]);
        push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[c, a, if no.is_some() { b } else { fin }]);
        self.etiqueta(a);
        si(self);
        if let Some(no) = no {
            self.salta(fin);
            self.etiqueta(b);
            self.bloque(no);
        }
        self.salta(fin);
        self.etiqueta(fin);
    }

    fn bloque(&mut self, b: &[Inst]) {
        for i in b {
            self.inst(i);
        }
    }

    fn inst(&mut self, i: &Inst) {
        let u32_t = self.b.ty_int(32, false);
        match i {
            Inst::Haz { v, op, args, estricta } => {
                let a: Vec<u32> = args.iter().map(|a| self.arg(a)).collect();
                let de = self.de(&args[usize::from(*op == Op::Elige)]);
                let t = self.tipos[*v as usize].clone();
                let id = self.op(*op, &a, &de, &t);
                // Solo tiene sentido en una cuenta; una FMA suelta siempre la lleva, para que no se parta en dos.
                if *op == Op::Fma || *estricta && matches!(op, Op::Suma | Op::Resta | Op::Mul | Op::Div | Op::Neg) {
                    self.b.decorate(id, DEC_NO_CONTRACTION, &[]);
                }
                self.ids.insert(*v, id);
            }
            Inst::Lee { v, buf, i, .. } => {
                let (cero, i) = (self.b.const_u32(0), self.arg(i));
                let Buffer { var, osir: t, atomico, .. } = self.bufs[*buf].clone();
                let id = self.carga(var, &[cero, i], &t, atomico);
                self.ids.insert(*v, id);
            }
            Inst::LeePalabra { v, buf, i } => {
                let (cero, i) = (self.b.const_u32(0), self.arg(i));
                let p = self.puntero(SC_STORAGE_BUFFER, u32_t, self.bufs[*buf].palabra, &[cero, i]);
                let id = self.da(OP_LOAD, u32_t, &[p]);
                self.ids.insert(*v, id);
            }
            Inst::LeeCuatro { vs, buf, i } => {
                let (cero, i) = (self.b.const_u32(0), self.arg(i));
                let t = self.b.ty(&self.tipos[vs[0] as usize]);
                let v4 = self.b.ty_vec(t, 4);
                let p = self.puntero(SC_STORAGE_BUFFER, v4, self.bufs[*buf].cuatro.expect("declarado de cuatro en cuatro"), &[cero, i]);
                let x = self.da(OP_LOAD, v4, &[p]);
                for (k, v) in vs.iter().enumerate() {
                    let id = self.da(OP_COMPOSITE_EXTRACT, t, &[x, k as u32]);
                    self.ids.insert(*v, id);
                }
            }
            Inst::Escribe { buf, i, x } => {
                let (cero, i, x) = (self.b.const_u32(0), self.arg(i), self.arg(x));
                let Buffer { var, osir: t, .. } = self.bufs[*buf].clone();
                self.guarda(var, &[cero, i], &t, x);
            }
            Inst::Trampa { c, codigo } => {
                let c = self.arg(c);
                self.si(c, |s| {
                    let cero = s.b.const_u32(0);
                    let p = s.puntero(SC_STORAGE_BUFFER, u32_t, s.trap, &[cero, cero]);
                    let k = [SCOPE_DEVICE, SEM_NONE, *codigo].map(|x| s.b.const_u32(x));
                    s.da(OP_ATOMIC_OR, u32_t, &[p, k[0], k[1], k[2]]);
                }, None);
            }
            Inst::Var { v, ini } => {
                let x = self.arg(ini);
                let id = self.variable(&self.tipos[*v as usize].clone());
                self.ids.insert(*v, id);
                push_inst(&mut self.code, OP_STORE, &[id, x]);
            }
            Inst::LeeVar { v, de } => {
                let t = self.b.ty(&self.tipos[*v as usize]);
                let id = self.da(OP_LOAD, t, &[self.ids[de]]);
                self.ids.insert(*v, id);
            }
            Inst::PonVar { v, x } => {
                let x = self.arg(x);
                push_inst(&mut self.code, OP_STORE, &[self.ids[v], x]);
            }
            Inst::Si { c, si, no } => {
                let c = self.arg(c);
                self.si(c, |s| s.bloque(si), Some(no.as_slice()).filter(|n| !n.is_empty()));
            }
            Inst::Para { i, desde, hasta, cuerpo } => {
                let (desde, hasta) = (self.arg(desde), self.arg(hasta));
                let t = self.tipos[*i as usize].clone();
                let var = self.variable(&t);
                push_inst(&mut self.code, OP_STORE, &[var, desde]);
                let [cabeza, mira, dentro, sigue, fin] = [(); 5].map(|()| self.b.id());
                self.salta(cabeza);
                self.etiqueta(cabeza);
                push_inst(&mut self.code, OP_LOOP_MERGE, &[fin, sigue, 0]);
                self.salta(mira);
                self.etiqueta(mira);
                let ty = self.b.ty(&t);
                let x = self.da(OP_LOAD, ty, &[var]);
                let c = self.op(Op::Lt, &[x, hasta], &t, &Tipo::Bool);
                push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[c, dentro, fin]);
                self.etiqueta(dentro);
                self.ids.insert(*i, x);
                self.salidas.push(fin);
                self.bloque(cuerpo);
                self.salidas.pop();
                self.salta(sigue);
                self.etiqueta(sigue);
                let uno = if t == Tipo::Par { u64c(1) } else { cte(&t, 1) };
                let uno = match uno {
                    Arg::C(k) => self.b.cte(&Cte { ty: t.clone(), ..k }),
                    Arg::V(_) => unreachable!(),
                };
                let y = self.op(Op::Suma, &[x, uno], &t, &t);
                push_inst(&mut self.code, OP_STORE, &[var, y]);
                self.salta(cabeza);
                self.etiqueta(fin);
            }
            Inst::Rompe { c } => {
                let c = self.arg(c);
                let fuera = *self.salidas.last().expect("dentro de un bucle");
                let [sale, sigue] = [self.b.id(), self.b.id()];
                push_inst(&mut self.code, OP_SELECTION_MERGE, &[sigue, 0]);
                push_inst(&mut self.code, OP_BRANCH_CONDITIONAL, &[c, sale, sigue]);
                self.etiqueta(sale);
                self.salta(fuera);
                self.etiqueta(sigue);
            }
            Inst::LeeGrupo { v, i } => {
                let ((var, t), i) = (self.grupo.expect("hay memoria del grupo"), self.arg(i));
                let p = self.puntero(SC_WORKGROUP, t, var, &[i]);
                let id = self.da(OP_LOAD, t, &[p]);
                self.ids.insert(*v, id);
            }
            Inst::PonGrupo { i, x } => {
                let ((var, t), i, x) = (self.grupo.expect("hay memoria del grupo"), self.arg(i), self.arg(x));
                let p = self.puntero(SC_WORKGROUP, t, var, &[i]);
                push_inst(&mut self.code, OP_STORE, &[p, x]);
            }
            Inst::Barrera => {
                let (g, s) = (self.b.const_u32(SCOPE_WORKGROUP), self.b.const_u32(SEM_WORKGROUP_ACQ_REL));
                push_inst(&mut self.code, OP_CONTROL_BARRIER, &[g, g, s]);
            }
            Inst::Junta { .. } => unreachable!("la ficha de Vulkan junta con un árbol"),
        }
    }

    fn variable(&mut self, t: &Tipo) -> u32 {
        let t = self.b.ty(t);
        let (p, id) = (self.b.ty_ptr(SC_FUNCTION, t), self.b.id());
        push_inst(&mut self.vars, OP_VARIABLE, &[p, id, SC_FUNCTION]);
        id
    }

    /// `de` es el tipo del primer operando, o del segundo en [`Op::Elige`].
    fn op(&mut self, op: Op, a: &[u32], de: &Tipo, t: &Tipo) -> u32 {
        let ty = self.b.ty(t);
        let (entero, signo, si_no) = (de.es_int(), de.signo(), *de == Tipo::Bool);
        let por = |b: u16, i: u16, r: u16| if si_no { b } else if entero { i } else { r };
        let orden = |u: u16, s: u16, r: u16| if !entero { r } else if signo { s } else { u };
        if *de == Tipo::Par && matches!(op, Op::Lt | Op::Suma) {
            return self.par(op, a, ty);
        }
        let cual = match op {
            Op::Suma => por(0, OP_I_ADD, OP_F_ADD),
            Op::Resta => por(0, OP_I_SUB, OP_F_SUB),
            Op::Mul => por(0, OP_I_MUL, OP_F_MUL),
            Op::Div => orden(OP_U_DIV, OP_S_DIV, OP_F_DIV),
            Op::Resto if !signo => OP_U_MOD,
            // Vulkan no garantiza `OpSRem` con operandos negativos.
            Op::Resto => {
                let q = self.da(OP_S_DIV, ty, a);
                let p = self.da(OP_I_MUL, ty, &[q, a[1]]);
                return self.da(OP_I_SUB, ty, &[a[0], p]);
            }
            Op::Y => por(OP_LOGICAL_AND, OP_BITWISE_AND, 0),
            Op::O => por(OP_LOGICAL_OR, OP_BITWISE_OR, 0),
            Op::Xor => por(OP_LOGICAL_NOT_EQUAL, OP_BITWISE_XOR, 0),
            Op::Shl => OP_SHIFT_LEFT_LOGICAL,
            Op::Shr => orden(OP_SHIFT_RIGHT_LOGICAL, OP_SHIFT_RIGHT_ARITHMETIC, 0),
            Op::Eq => por(OP_LOGICAL_EQUAL, OP_I_EQUAL, OP_F_ORD_EQUAL),
            Op::Ne => por(OP_LOGICAL_NOT_EQUAL, OP_I_NOT_EQUAL, OP_F_UNORD_NOT_EQUAL),
            Op::Lt => orden(OP_U_LESS_THAN, OP_S_LESS_THAN, OP_F_ORD_LESS_THAN),
            Op::Le => orden(OP_U_LESS_THAN_EQUAL, OP_S_LESS_THAN_EQUAL, OP_F_ORD_LESS_THAN_EQUAL),
            Op::Gt => orden(OP_U_GREATER_THAN, OP_S_GREATER_THAN, OP_F_ORD_GREATER_THAN),
            Op::Ge => orden(OP_U_GREATER_THAN_EQUAL, OP_S_GREATER_THAN_EQUAL, OP_F_ORD_GREATER_THAN_EQUAL),
            Op::Neg => por(0, OP_S_NEGATE, OP_F_NEGATE),
            Op::No => por(OP_LOGICAL_NOT, OP_NOT, 0),
            Op::Elige => OP_SELECT,
            Op::Min | Op::Max | Op::Abs if entero => {
                // Con una comparación valen para cualquier ancho.
                let b = self.b.ty_bool();
                let (x, y) = if op == Op::Abs {
                    let Arg::C(k) = cero(de) else { unreachable!() };
                    let (z, n) = (self.b.cte(&k), self.da(OP_S_NEGATE, ty, a));
                    return { let c = self.da(OP_S_LESS_THAN, b, &[a[0], z]); self.da(OP_SELECT, ty, &[c, n, a[0]]) };
                } else if op == Op::Min { (a[0], a[1]) } else { (a[1], a[0]) };
                let c = self.da(orden(OP_U_LESS_THAN, OP_S_LESS_THAN, 0), b, &[a[0], a[1]]);
                return self.da(OP_SELECT, ty, &[c, x, y]);
            }
            Op::Abs => return self.glsl(ty, GLSL_FABS, a),
            Op::Raiz => return self.glsl(ty, GLSL_SQRT, a),
            Op::Suelo => return self.glsl(ty, GLSL_FLOOR, a),
            Op::Techo => return self.glsl(ty, GLSL_CEIL, a),
            Op::Trunca => return self.glsl(ty, GLSL_TRUNC, a),
            Op::Exp => return self.glsl(ty, GLSL_EXP, a),
            Op::Log => return self.glsl(ty, GLSL_LOG, a),
            Op::Pow => return self.glsl(ty, GLSL_POW, a),
            Op::Fma => return self.glsl(ty, GLSL_FMA, a),
            Op::Unos => OP_BIT_COUNT,
            // El bit más alto y el más bajo, que en un cero son -1.
            Op::CerosAltos => {
                let (x, k) = (self.glsl(ty, GLSL_FIND_UMSB, a), self.b.cte(&Cte { ty: t.clone(), bits: 31 }));
                return self.da(OP_I_SUB, ty, &[k, x]);
            }
            Op::CerosBajos => {
                let (x, k, b) = (self.glsl(ty, GLSL_FIND_ILSB, a), [32, u64::from(u32::MAX)].map(|bits| self.b.cte(&Cte { ty: t.clone(), bits })), self.b.ty_bool());
                let c = self.da(OP_I_EQUAL, b, &[x, k[1]]);
                return self.da(OP_SELECT, ty, &[c, k[0], x]);
            }
            Op::Conv => return self.conv(a[0], de, t, ty),
            // `OpBitcast` pide el mismo tamaño: un `f16` va a una palabra con otro detrás, a cero.
            Op::Bits if de.bits() != t.bits() => {
                let h = self.b.ty(&Tipo::Real(16));
                let par = self.b.ty_vec(h, 2);
                return if de.bits() == 16 {
                    let z = self.b.cte(&Cte { ty: Tipo::Real(16), bits: 0 });
                    let x = self.da(OP_COMPOSITE_CONSTRUCT, par, &[a[0], z]);
                    self.da(OP_BITCAST, ty, &[x])
                } else {
                    let x = self.da(OP_BITCAST, par, &[a[0]]);
                    self.da(OP_COMPOSITE_EXTRACT, ty, &[x, 0])
                };
            }
            Op::Bits => OP_BITCAST,
            Op::Campo(k) => return self.da(OP_COMPOSITE_EXTRACT, ty, &[a[0], k]),
            Op::Une => OP_COMPOSITE_CONSTRUCT,
            Op::Baja => return self.da(OP_COMPOSITE_EXTRACT, ty, &[a[0], 0]),
            Op::Alta => return self.da(OP_COMPOSITE_EXTRACT, ty, &[a[0], 1]),
            // Con enteros de 8 bits no hace falta ninguna extensión.
            Op::Punto4(x, y) if self.b.f.enteros_cortos => {
                let con = x || y;
                let v4 = { let e = self.b.ty_int(32, con); self.b.ty_vec(e, 4) };
                let mut abre = |k: usize, signo: bool| {
                    let [corto, largo] = [8, 32].map(|n| { let e = self.b.ty_int(n, signo); self.b.ty_vec(e, 4) });
                    let b = self.da(OP_BITCAST, corto, &[a[k]]);
                    let w = self.da(if signo { OP_S_CONVERT } else { OP_U_CONVERT }, largo, &[b]);
                    if signo == con { w } else { self.da(OP_BITCAST, v4, &[w]) }
                };
                let (p, q) = (abre(0, x), abre(1, y));
                let p = self.da(OP_I_MUL, v4, &[p, q]);
                let mut suma = self.da(OP_COMPOSITE_EXTRACT, ty, &[p, 0]);
                for k in 1..4 {
                    let uno = self.da(OP_COMPOSITE_EXTRACT, ty, &[p, k]);
                    suma = self.da(OP_I_ADD, ty, &[suma, uno]);
                }
                return suma;
            }
            Op::Punto4(x, y) => {
                self.b.caps.extend([CAP_DOT, CAP_DOT_BYTES]);
                self.b.exts.insert("SPV_KHR_integer_dot_product");
                // El último operando dice que cada palabra son cuatro bytes. En la mixta, el que tiene signo va delante.
                let (cual, m) = match (x, y) {
                    (true, true) => (OP_S_DOT, [a[0], a[1], 0]),
                    (false, false) => (OP_U_DOT, [a[0], a[1], 0]),
                    (true, false) => (OP_SU_DOT, [a[0], a[1], 0]),
                    (false, true) => (OP_SU_DOT, [a[1], a[0], 0]),
                };
                return self.da(cual, ty, &m);
            }
            Op::Llama(x) => {
                let f = self.b.ayudas[&x];
                return self.da(OP_FUNCTION_CALL, ty, &[&[f], a].concat());
            }
            Op::Min | Op::Max | Op::MulAlta | Op::DesbordaSuma | Op::DesbordaResta | Op::DesbordaMul => unreachable!("lo quitan los pasos"),
        };
        self.da(cual, ty, a)
    }

    /// Lo único que le hace falta a un contador de 64 bits partido.
    fn par(&mut self, op: Op, a: &[u32], ty: u32) -> u32 {
        let (u, b) = (self.b.ty_int(32, false), self.b.ty_bool());
        let m: Vec<u32> = a.iter().flat_map(|x| [(*x, 0), (*x, 1)]).map(|(x, k)| self.da(OP_COMPOSITE_EXTRACT, u, &[x, k])).collect();
        if op == Op::Lt {
            let (alta, igual, baja) = (self.da(OP_U_LESS_THAN, b, &[m[1], m[3]]), self.da(OP_I_EQUAL, b, &[m[1], m[3]]), self.da(OP_U_LESS_THAN, b, &[m[0], m[2]]));
            let e = self.da(OP_LOGICAL_AND, b, &[igual, baja]);
            return self.da(OP_LOGICAL_OR, b, &[alta, e]);
        }
        let l = self.da(OP_I_ADD, u, &[m[0], m[2]]);
        let c = self.da(OP_U_LESS_THAN, b, &[l, m[0]]);
        let (uno, cero) = (self.b.const_u32(1), self.b.const_u32(0));
        let c = self.da(OP_SELECT, u, &[c, uno, cero]);
        let h = self.da(OP_I_ADD, u, &[m[1], m[3]]);
        let h = self.da(OP_I_ADD, u, &[h, c]);
        self.da(OP_COMPOSITE_CONSTRUCT, ty, &[l, h])
    }

    fn conv(&mut self, x: u32, de: &Tipo, t: &Tipo, ty: u32) -> u32 {
        match (de, t) {
            (Tipo::Int { signo, bits: a }, Tipo::Int { signo: s, bits: b }) => {
                // La conversión da un entero del signo del origen; el del destino es otra lectura de los mismos bits.
                let x = if a == b {
                    x
                } else {
                    let medio = self.b.ty_int(*b, *signo);
                    self.da(if *signo { OP_S_CONVERT } else { OP_U_CONVERT }, medio, &[x])
                };
                if signo == s { x } else { self.da(OP_BITCAST, ty, &[x]) }
            }
            (Tipo::Int { signo, .. }, _) => self.da(if *signo { OP_CONVERT_S_TO_F } else { OP_CONVERT_U_TO_F }, ty, &[x]),
            (_, Tipo::Int { signo, .. }) => self.da(if *signo { OP_CONVERT_F_TO_S } else { OP_CONVERT_F_TO_U }, ty, &[x]),
            _ => self.da(OP_F_CONVERT, ty, &[x]),
        }
    }
}

// ---------------------------------------------------------------------------
// Desensamblador legible (.spvasm) y validador estructural SPIR-V §2.4
// ---------------------------------------------------------------------------

fn decode_str(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        for b in w.to_le_bytes() {
            if b == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), i + 1);
            }
            bytes.push(b);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), words.len())
}

fn cap_name(c: u32) -> &'static str {
    match c {
        CAP_SHADER => "Shader",
        CAP_FLOAT16 => "Float16",
        CAP_FLOAT64 => "Float64",
        CAP_INT64 => "Int64",
        CAP_INT16 => "Int16",
        CAP_INT8 => "Int8",
        CAP_STORAGE_16 => "StorageBuffer16BitAccess",
        CAP_STORAGE_8 => "StorageBuffer8BitAccess",
        CAP_DOT_BYTES => "DotProductInput4x8BitPacked",
        CAP_DOT => "DotProduct",
        _ => "Unknown",
    }
}

fn dec_name(d: u32) -> &'static str {
    match d {
        DEC_SPEC_ID => "SpecId",
        DEC_BLOCK => "Block",
        DEC_ARRAY_STRIDE => "ArrayStride",
        DEC_BUILT_IN => "BuiltIn",
        DEC_ALIASED => "Aliased",
        DEC_NO_CONTRACTION => "NoContraction",
        DEC_BINDING => "Binding",
        DEC_DESCRIPTOR_SET => "DescriptorSet",
        DEC_OFFSET => "Offset",
        _ => "Unknown",
    }
}

fn sc_name(sc: u32) -> &'static str {
    match sc {
        SC_INPUT => "Input",
        SC_WORKGROUP => "Workgroup",
        SC_FUNCTION => "Function",
        SC_STORAGE_BUFFER => "StorageBuffer",
        _ => "Unknown",
    }
}

/// Desensambla un módulo SPIR-V binario en texto legible estilo `spirv-dis`.
pub fn disassemble_spirv(words: &[u32]) -> String {
    if words.len() < 5 {
        return "; invalid SPIR-V module\n".into();
    }
    let mut out = String::new();
    let maj = (words[1] >> 16) & 0xff;
    let min = (words[1] >> 8) & 0xff;
    let _ = writeln!(out, "; SPIR-V");
    let _ = writeln!(out, "; Version: {maj}.{min}");
    let _ = writeln!(out, "; Generator: osirc");
    let _ = writeln!(out, "; Bound: {}", words[3]);
    let _ = writeln!(out, "; Schema: {}", words[4]);

    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        let ops = &words[i + 1..i + wc];
        match op {
            OP_CAPABILITY if ops.len() == 1 => { let _ = writeln!(out, "               OpCapability {}", cap_name(ops[0])); }
            OP_EXTENSION => {
                let (s, _) = decode_str(ops);
                let _ = writeln!(out, "               OpExtension \"{s}\"");
            }
            OP_EXT_INST_IMPORT if ops.len() >= 2 => {
                let (s, _) = decode_str(&ops[1..]);
                let _ = writeln!(out, "{:>12} = OpExtInstImport \"{s}\"", format!("%{}", ops[0]));
            }
            OP_MEMORY_MODEL if ops.len() == 2 => {
                let _ = writeln!(out, "               OpMemoryModel Logical GLSL450");
            }
            OP_ENTRY_POINT if ops.len() >= 3 => {
                let (name, used) = decode_str(&ops[2..]);
                let ifaces: Vec<String> = ops[2 + used..].iter().map(|id| format!("%{id}")).collect();
                let tail = if ifaces.is_empty() { String::new() } else { format!(" {}", ifaces.join(" ")) };
                let _ = writeln!(out, "               OpEntryPoint GLCompute %{} \"{name}\"{tail}", ops[1]);
            }
            OP_EXECUTION_MODE if ops.len() == 5 && ops[1] == MODE_LOCAL_SIZE => {
                let _ = writeln!(out, "               OpExecutionMode %{} LocalSize {} {} {}", ops[0], ops[2], ops[3], ops[4]);
            }
            OP_NAME if ops.len() >= 2 => {
                let (s, _) = decode_str(&ops[1..]);
                let _ = writeln!(out, "               OpName %{} \"{s}\"", ops[0]);
            }
            OP_DECORATE if ops.len() >= 2 => {
                let extra: Vec<String> = ops[2..].iter().map(|x| x.to_string()).collect();
                let tail = if extra.is_empty() { String::new() } else { format!(" {}", extra.join(" ")) };
                let _ = writeln!(out, "               OpDecorate %{} {}{tail}", ops[0], dec_name(ops[1]));
            }
            OP_MEMBER_DECORATE if ops.len() >= 3 => {
                let extra: Vec<String> = ops[3..].iter().map(|x| x.to_string()).collect();
                let tail = if extra.is_empty() { String::new() } else { format!(" {}", extra.join(" ")) };
                let _ = writeln!(out, "               OpMemberDecorate %{} {} {}{tail}", ops[0], ops[1], dec_name(ops[2]));
            }
            OP_TYPE_VOID | OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY | OP_TYPE_STRUCT | OP_TYPE_POINTER | OP_TYPE_FUNCTION => {
                let res = ops[0];
                let rest: Vec<String> = match op {
                    OP_TYPE_INT | OP_TYPE_FLOAT => ops[1..].iter().map(|x| x.to_string()).collect(),
                    OP_TYPE_POINTER => vec![sc_name(ops[1]).to_string(), format!("%{}", ops[2])],
                    OP_TYPE_VECTOR => vec![format!("%{}", ops[1]), ops[2].to_string()],
                    _ => ops[1..].iter().map(|x| format!("%{x}")).collect(),
                };
                let tail = if rest.is_empty() { String::new() } else { format!(" {}", rest.join(" ")) };
                let _ = writeln!(out, "{:>12} = {}{tail}", format!("%{res}"), op_name(op));
            }
            OP_LABEL => {
                let _ = writeln!(out, "{:>12} = OpLabel", format!("%{}", ops[0]));
            }
            OP_FUNCTION => {
                let _ = writeln!(out, "{:>12} = OpFunction %{} None %{}", format!("%{}", ops[1]), ops[0], ops[3]);
            }
            OP_FUNCTION_END | OP_RETURN => {
                let _ = writeln!(out, "               {}", op_name(op));
            }
            OP_STORE | OP_RETURN_VALUE | OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_CONTROL_BARRIER => {
                let args: Vec<String> = ops.iter().enumerate().map(|(k, x)| {
                    if (op == OP_SELECTION_MERGE && k == 1) || (op == OP_LOOP_MERGE && k == 2) {
                        "None".to_string()
                    } else {
                        format!("%{x}")
                    }
                }).collect();
                let _ = writeln!(out, "               {} {}", op_name(op), args.join(" "));
            }
            OP_VARIABLE => {
                let _ = writeln!(out, "{:>12} = OpVariable %{} {}", format!("%{}", ops[1]), ops[0], sc_name(ops[2]));
            }
            OP_CONSTANT => {
                let vals: Vec<String> = ops[2..].iter().map(|x| format!("0x{x:08x}")).collect();
                let _ = writeln!(out, "{:>12} = OpConstant %{} {}", format!("%{}", ops[1]), ops[0], vals.join(" "));
            }
            _ if ops.len() >= 2 => {
                let args: Vec<String> = ops[2..].iter().map(|x| format!("%{x}")).collect();
                let tail = if args.is_empty() { String::new() } else { format!(" {}", args.join(" ")) };
                let _ = writeln!(out, "{:>12} = {} %{}{tail}", format!("%{}", ops[1]), op_name(op), ops[0]);
            }
            _ => {
                let _ = writeln!(out, "               {}", op_name(op));
            }
        }
        i += wc;
    }
    out
}

/// Validador estructural del flujo SPIR-V 1.3 (§2.4): comprueba cabecera, orden de secciones,
/// límites de IDs, unicidad de definiciones SSA, terminadores de bloques, `OpSelectionMerge` y `OpLoopMerge`.
pub fn validate_spirv(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err("SPIR-V stream shorter than 5-word header".into());
    }
    if words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic 0x{:08x}", words[0]));
    }
    if words[1] != SPIRV_VERSION_1_3 {
        return Err(format!("unexpected SPIR-V version 0x{:08x}", words[1]));
    }
    let bound = words[3];
    if bound == 0 {
        return Err("SPIR-V bound must be > 0".into());
    }
    let mut section = 0u8;
    let mut defined = BTreeSet::<u32>::new();
    let mut in_fn = false;
    let mut in_block = false;
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("invalid instruction word count {wc} at word {i}"));
        }
        let ops = &words[i + 1..i + wc];
        let sec = match op {
            OP_CAPABILITY => 1,
            OP_EXTENSION => 2,
            OP_EXT_INST_IMPORT => 3,
            OP_MEMORY_MODEL => 4,
            OP_ENTRY_POINT => 5,
            OP_EXECUTION_MODE => 6,
            OP_NAME => 7,
            OP_DECORATE | OP_MEMBER_DECORATE => 8,
            OP_TYPE_VOID..=OP_TYPE_FUNCTION | OP_CONSTANT_TRUE..=OP_CONSTANT_NULL | OP_SPEC_CONSTANT_FALSE => 9,
            OP_VARIABLE if !in_fn => 9,
            OP_FUNCTION => 10,
            _ if in_fn => 10,
            _ => return Err(format!("unexpected opcode {op} outside function at word {i}")),
        };
        if sec < section {
            return Err(format!("SPIR-V §2.4 section order violation: op {op} (sec {sec}) after sec {section}"));
        }
        section = sec;

        let result_id = match op {
            OP_EXT_INST_IMPORT | OP_TYPE_VOID..=OP_TYPE_FUNCTION | OP_LABEL => ops.first().copied(),
            OP_CONSTANT_TRUE..=OP_CONSTANT_NULL | OP_SPEC_CONSTANT_FALSE | OP_FUNCTION..=OP_FUNCTION_PARAMETER | OP_FUNCTION_CALL | OP_VARIABLE | OP_LOAD
            | OP_ACCESS_CHAIN | OP_COMPOSITE_CONSTRUCT..=OP_COMPOSITE_EXTRACT | OP_CONVERT_F_TO_U..=OP_BIT_COUNT | OP_ATOMIC_LOAD | OP_ATOMIC_OR
            | OP_EXT_INST | OP_S_DOT..=OP_SU_DOT => ops.get(1).copied(),
            _ => None,
        };
        if let Some(id) = result_id {
            if id == 0 || id >= bound {
                return Err(format!("result id %{id} out of bound {bound} at word {i}"));
            }
            if !defined.insert(id) {
                return Err(format!("duplicate SSA definition %{id} at word {i}"));
            }
        }
        match op {
            OP_FUNCTION => {
                if in_fn { return Err("nested OpFunction".into()); }
                in_fn = true;
                in_block = false;
            }
            OP_FUNCTION_END => {
                if !in_fn || in_block { return Err("OpFunctionEnd with unterminated block".into()); }
                in_fn = false;
            }
            OP_LABEL => {
                if !in_fn || in_block { return Err("OpLabel in invalid position".into()); }
                in_block = true;
            }
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_RETURN | OP_RETURN_VALUE => {
                if !in_block { return Err("terminator outside basic block".into()); }
                in_block = false;
            }
            _ => {}
        }
        i += wc;
    }
    if in_fn {
        return Err("unclosed OpFunction".into());
    }
    Ok(())
}
