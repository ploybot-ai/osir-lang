//! El modelo ONNX completo: nodos con todos sus atributos, pesos con sus datos y subgrafos.
//!
//! [`super::super::onnx`] lee lo justo para el camino de formas libres; aquí se guarda todo. Los
//! ficheros vienen de fuera: cada lectura comprueba su tamaño y ninguna reserva sale de un número
//! del fichero sin compararlo antes con los bytes que hay.

use super::super::onnx::ProtoReader;
use std::collections::BTreeMap;
use std::rc::Rc;

/// Tipo de elemento de `TensorProto.DataType`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Dt {
    F32,
    U8,
    I8,
    U16,
    I16,
    I32,
    I64,
    Texto,
    Bool,
    F16,
    F64,
    U32,
    U64,
    Bf16,
    F8E4M3Fn,
    F8E4M3Fnuz,
    F8E5M2,
    F8E5M2Fnuz,
    U4,
    I4,
    F4E2M1,
    F8E8M0,
    U2,
    I2,
}

impl Dt {
    pub fn de(n: i64) -> Result<Dt, String> {
        use Dt::*;
        Ok(match n {
            1 => F32,
            2 => U8,
            3 => I8,
            4 => U16,
            5 => I16,
            6 => I32,
            7 => I64,
            8 => Texto,
            9 => Bool,
            10 => F16,
            11 => F64,
            12 => U32,
            13 => U64,
            16 => Bf16,
            17 => F8E4M3Fn,
            18 => F8E4M3Fnuz,
            19 => F8E5M2,
            20 => F8E5M2Fnuz,
            21 => U4,
            22 => I4,
            23 => F4E2M1,
            24 => F8E8M0,
            25 => U2,
            26 => I2,
            14 | 15 => return Err("ONNX: los tensores de números complejos no están admitidos".into()),
            _ => return Err(format!("ONNX: tipo de elemento desconocido ({n})")),
        })
    }

    pub fn nombre(self) -> &'static str {
        use Dt::*;
        match self {
            F32 => "float32",
            U8 => "uint8",
            I8 => "int8",
            U16 => "uint16",
            I16 => "int16",
            I32 => "int32",
            I64 => "int64",
            Texto => "string",
            Bool => "bool",
            F16 => "float16",
            F64 => "float64",
            U32 => "uint32",
            U64 => "uint64",
            Bf16 => "bfloat16",
            F8E4M3Fn => "float8e4m3fn",
            F8E4M3Fnuz => "float8e4m3fnuz",
            F8E5M2 => "float8e5m2",
            F8E5M2Fnuz => "float8e5m2fnuz",
            U4 => "uint4",
            I4 => "int4",
            F4E2M1 => "float4e2m1",
            F8E8M0 => "float8e8m0",
            U2 => "uint2",
            I2 => "int2",
        }
    }

    /// Bits por elemento dentro del fichero.
    fn bits(self) -> usize {
        use Dt::*;
        match self {
            F32 | I32 | U32 => 32,
            I64 | U64 | F64 => 64,
            U16 | I16 | F16 | Bf16 => 16,
            U4 | I4 | F4E2M1 => 4,
            U2 | I2 => 2,
            _ => 8,
        }
    }

    pub fn es_flotante(self) -> bool {
        matches!(self, Dt::F32 | Dt::F64 | Dt::F16 | Dt::Bf16)
    }

    pub fn es_minifloat(self) -> bool {
        use Dt::*;
        matches!(self, F8E4M3Fn | F8E4M3Fnuz | F8E5M2 | F8E5M2Fnuz | F4E2M1 | F8E8M0)
    }

    pub fn con_signo(self) -> bool {
        use Dt::*;
        self.es_flotante() || matches!(self, I8 | I16 | I32 | I64 | I4 | I2)
    }
}

/// Un peso o una constante. `bits` guarda cada elemento con el ancho de su tipo, sin signo.
#[derive(Clone, Debug)]
pub struct Datos {
    pub dt: Dt,
    pub dims: Vec<u64>,
    pub bits: Rc<Vec<u64>>,
    pub textos: Rc<Vec<Vec<u8>>>,
}

#[derive(Clone, Debug)]
pub enum Attr {
    F(f32),
    I(i64),
    S(Vec<u8>),
    T(Datos),
    G(Rc<Grafo>),
    Fs(Vec<f32>),
    Is(Vec<i64>),
    Ss(Vec<Vec<u8>>),
    /// `TypeProto`: secuencia u opcional, y su tipo de elemento.
    Tipo(Tipo),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tipo {
    Tensor(Option<Dt>, Option<Vec<Option<u64>>>),
    Secuencia(Box<Tipo>),
    Opcional(Box<Tipo>),
    Nada,
}

#[derive(Clone, Debug)]
pub struct Nodo {
    pub op: String,
    pub dominio: String,
    pub nombre: String,
    pub entradas: Vec<String>,
    pub salidas: Vec<String>,
    pub attrs: BTreeMap<String, Attr>,
}

#[derive(Clone, Debug)]
pub struct Entrada {
    pub nombre: String,
    pub tipo: Tipo,
    /// Los nombres de las dimensiones simbólicas, en su sitio.
    pub simbolos: Vec<Option<String>>,
}

#[derive(Clone, Debug, Default)]
pub struct Grafo {
    pub nombre: String,
    pub nodos: Vec<Nodo>,
    pub entradas: Vec<Entrada>,
    pub salidas: Vec<String>,
    /// Lo que el fichero dice de sus salidas y de los valores intermedios.
    pub declara: Vec<Entrada>,
    pub pesos: Vec<(String, Datos)>,
}

/// Una función propia del modelo (`FunctionProto`).
#[derive(Clone, Debug)]
pub struct Funcion {
    pub nombre: String,
    pub dominio: String,
    pub entradas: Vec<String>,
    pub salidas: Vec<String>,
    pub attrs: Vec<String>,
    pub defecto: BTreeMap<String, Attr>,
    pub declara: Vec<Entrada>,
    pub nodos: Vec<Nodo>,
}

#[derive(Clone, Debug)]
pub struct Modelo {
    pub grafo: Grafo,
    pub opsets: BTreeMap<String, i64>,
    pub funciones: Vec<Funcion>,
}

/// Cuántos subgrafos puede haber uno dentro de otro.
const HONDURA: usize = 32;

fn campos<'a>(data: &'a [u8], mut f: impl FnMut(u64, u64, &mut ProtoReader<'a>) -> Result<bool, String>) -> Result<(), String> {
    let mut r = ProtoReader::new(data);
    while !r.eof() {
        let tag = r.varint()?;
        if !f(tag >> 3, tag & 7, &mut r)? {
            r.skip(tag & 7)?;
        }
    }
    Ok(())
}

/// Un campo repetido de enteros: suelto o empaquetado.
fn enteros(wire: u64, r: &mut ProtoReader, out: &mut Vec<i64>) -> Result<bool, String> {
    match wire {
        0 => out.push(r.varint()? as i64),
        2 => {
            let mut d = ProtoReader::new(r.bytes()?);
            while !d.eof() {
                out.push(d.varint()? as i64);
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Un campo repetido de números de ancho fijo (4 u 8 bytes).
fn fijos(wire: u64, r: &mut ProtoReader, ancho: usize, out: &mut Vec<u64>) -> Result<bool, String> {
    let b = match wire {
        2 => r.bytes()?,
        5 if ancho == 4 => r.take(4)?,
        1 if ancho == 8 => r.take(8)?,
        _ => return Ok(false),
    };
    if b.len() % ancho != 0 {
        return Err("ONNX: lista de números cortada".into());
    }
    out.extend(b.chunks_exact(ancho).map(|c| c.iter().rev().fold(0u64, |a, &x| a << 8 | u64::from(x))));
    Ok(true)
}

pub fn elementos(dims: &[u64]) -> Result<u64, String> {
    // Con una dimensión a cero no hay elementos, por grandes que sean las demás.
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter()
        .try_fold(1u64, |a, &d| a.checked_mul(d))
        .filter(|&n| n <= 1 << 40)
        .ok_or_else(|| format!("ONNX: la forma {dims:?} es demasiado grande"))
}

fn tensor(data: &[u8]) -> Result<(String, Datos), String> {
    let (mut dims, mut tipo, mut nombre) = (Vec::new(), 0, String::new());
    let (mut fl, mut i32s, mut i64s, mut dob, mut u64s) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut textos, mut raw, mut fuera) = (Vec::new(), None, false);
    campos(data, |c, w, r| {
        Ok(match (c, w) {
            (1, _) => enteros(w, r, &mut dims)?,
            (2, 0) => {
                tipo = r.varint()? as i64;
                true
            }
            (4, _) => fijos(w, r, 4, &mut fl)?,
            (5, _) => enteros(w, r, &mut i32s)?,
            (6, 2) => {
                textos.push(r.bytes()?.to_vec());
                true
            }
            (7, _) => enteros(w, r, &mut i64s)?,
            (8, 2) => {
                nombre = r.string()?;
                true
            }
            (9, 2) => {
                raw = Some(r.bytes()?);
                true
            }
            (10, _) => fijos(w, r, 8, &mut dob)?,
            (11, _) => enteros(w, r, &mut u64s)?,
            (13, 2) => {
                r.bytes()?;
                fuera = true;
                true
            }
            (14, 0) => {
                fuera |= r.varint()? == 1;
                true
            }
            _ => false,
        })
    })?;
    let dt = Dt::de(tipo).map_err(|e| format!("{e}, en el peso `{nombre}`"))?;
    if fuera {
        return Err(format!("ONNX: el peso `{nombre}` está en otro fichero, y `import-model` solo lee uno"));
    }
    let dims = dims.iter().map(|&d| u64::try_from(d).map_err(|_| format!("ONNX: el peso `{nombre}` tiene una dimensión negativa"))).collect::<Result<Vec<_>, _>>()?;
    let n = elementos(&dims)?;
    let mal = |hay: usize| format!("ONNX: el peso `{nombre}` tiene {hay} elementos y su forma {dims:?} pide {n}");
    if dt == Dt::Texto {
        if textos.len() as u64 != n {
            return Err(mal(textos.len()));
        }
        return Ok((nombre, Datos { dt, dims, bits: Rc::default(), textos: Rc::new(textos) }));
    }
    let b = dt.bits();
    // Los tipos de menos de un byte van varios por byte, el primero abajo.
    let suelta = |bytes: &mut dyn Iterator<Item = u8>| -> Vec<u64> {
        bytes.flat_map(|x| (0..8 / b).map(move |i| u64::from(x >> (i * b)) & ((1 << b) - 1))).take(n as usize).collect()
    };
    let bits: Vec<u64> = match raw {
        Some(raw) => {
            if (raw.len() as u64) != (n * b as u64).div_ceil(8) {
                return Err(mal(raw.len() * 8 / b));
            }
            if b < 8 { suelta(&mut raw.iter().copied()) } else { raw.chunks_exact(b / 8).map(|c| c.iter().rev().fold(0, |a, &x| a << 8 | u64::from(x))).collect() }
        }
        None if b < 8 => suelta(&mut i32s.iter().map(|&x| x as u8)),
        None => match dt {
            Dt::F32 => fl,
            Dt::F64 => dob,
            Dt::I64 => i64s.iter().map(|&x| x as u64).collect(),
            Dt::U32 | Dt::U64 => u64s.iter().map(|&x| x as u64).collect(),
            _ => i32s.iter().map(|&x| x as u64 & mascara(b)).collect(),
        },
    };
    if bits.len() as u64 != n {
        return Err(mal(bits.len()));
    }
    Ok((nombre, Datos { dt, dims, bits: Rc::new(bits), textos: Rc::default() }))
}

pub fn mascara(bits: usize) -> u64 {
    if bits >= 64 { u64::MAX } else { (1 << bits) - 1 }
}

fn tipo(data: &[u8], simbolos: &mut Vec<Option<String>>, hondura: usize) -> Result<Tipo, String> {
    if hondura > HONDURA {
        return Err("ONNX: tipo con demasiados niveles".into());
    }
    let mut t = Tipo::Nada;
    campos(data, |c, w, r| {
        match (c, w) {
            // Tensor (1) o tensor disperso (8), que no se admite.
            (1, 2) => {
                let (mut dt, mut forma) = (None, None);
                campos(r.bytes()?, |c, w, r| {
                    match (c, w) {
                        (1, 0) => dt = Some(r.varint()? as i64),
                        (2, 2) => {
                            let mut dims = Vec::new();
                            simbolos.clear();
                            campos(r.bytes()?, |c, w, r| {
                                if (c, w) != (1, 2) {
                                    return Ok(false);
                                }
                                let (mut n, mut s) = (None, None);
                                campos(r.bytes()?, |c, w, r| {
                                    match (c, w) {
                                        (1, 0) => n = u64::try_from(r.varint()? as i64).ok(),
                                        (2, 2) => s = Some(r.string()?),
                                        _ => return Ok(false),
                                    }
                                    Ok(true)
                                })?;
                                dims.push(n);
                                simbolos.push(s);
                                Ok(true)
                            })?;
                            forma = Some(dims);
                        }
                        _ => return Ok(false),
                    }
                    Ok(true)
                })?;
                t = Tipo::Tensor(dt.filter(|&d| d != 0).map(Dt::de).transpose()?, forma);
            }
            (4 | 9, 2) => {
                let mut dentro = Tipo::Nada;
                campos(r.bytes()?, |c, w, r| {
                    if (c, w) != (1, 2) {
                        return Ok(false);
                    }
                    dentro = tipo(r.bytes()?, simbolos, hondura + 1)?;
                    Ok(true)
                })?;
                t = if c == 4 { Tipo::Secuencia(Box::new(dentro)) } else { Tipo::Opcional(Box::new(dentro)) };
            }
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(t)
}

fn atributo(data: &[u8], hondura: usize) -> Result<(String, Option<Attr>), String> {
    let (mut nombre, mut clase, mut refe) = (String::new(), 0, String::new());
    let (mut f, mut i, mut s) = (0f32, 0i64, Vec::new());
    let (mut t, mut g, mut tp) = (None, None, None);
    let (mut fs, mut is, mut ss) = (vec![], vec![], vec![]);
    campos(data, |c, w, r| {
        match (c, w) {
            (1, 2) => nombre = r.string()?,
            (2, 5) => f = f32::from_le_bytes(r.take(4)?.try_into().unwrap()),
            (3, 0) => i = r.varint()? as i64,
            (4, 2) => s = r.bytes()?.to_vec(),
            (5, 2) => t = Some(tensor(r.bytes()?)?.1),
            (6, 2) => g = Some(Rc::new(grafo(r.bytes()?, hondura + 1)?)),
            (7, _) => return fijos(w, r, 4, &mut fs),
            (8, _) => return enteros(w, r, &mut is),
            (9, 2) => ss.push(r.bytes()?.to_vec()),
            (14, 2) => tp = Some(tipo(r.bytes()?, &mut Vec::new(), 0)?),
            (20, 0) => clase = r.varint()?,
            (21, 2) => refe = r.string()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if !refe.is_empty() {
        // Dentro de una función propia: el valor lo pone quien la llama.
        return Ok((nombre, Some(Attr::S([b"\0ref:", refe.as_bytes()].concat()))));
    }
    // Los ficheros antiguos no traen la clase: se deduce de lo que hay.
    if clase == 0 {
        clase = match () {
            _ if t.is_some() => 4,
            _ if g.is_some() => 5,
            _ if !fs.is_empty() => 6,
            _ if !is.is_empty() => 7,
            _ if !ss.is_empty() => 8,
            _ if !s.is_empty() => 3,
            _ if f != 0.0 => 1,
            _ => 2,
        };
    }
    let falta = || format!("ONNX: el atributo `{nombre}` no trae su valor");
    let a = match clase {
        1 => Attr::F(f),
        2 => Attr::I(i),
        3 => Attr::S(s),
        4 => Attr::T(t.ok_or_else(falta)?),
        5 => Attr::G(g.ok_or_else(falta)?),
        6 => Attr::Fs(fs.iter().map(|&b| f32::from_bits(b as u32)).collect()),
        7 => Attr::Is(is),
        8 => Attr::Ss(ss),
        13 => Attr::Tipo(tp.ok_or_else(falta)?),
        _ => return Err(format!("ONNX: el atributo `{nombre}` es de una clase que no se admite ({clase})")),
    };
    Ok((nombre, Some(a)))
}

fn nodo(data: &[u8], hondura: usize) -> Result<Nodo, String> {
    let mut n = Nodo { op: String::new(), dominio: String::new(), nombre: String::new(), entradas: vec![], salidas: vec![], attrs: BTreeMap::new() };
    campos(data, |c, w, r| {
        if w != 2 {
            return Ok(false);
        }
        match c {
            1 => n.entradas.push(r.string()?),
            2 => n.salidas.push(r.string()?),
            3 => n.nombre = r.string()?,
            4 => n.op = r.string()?,
            5 => {
                let (k, a) = atributo(r.bytes()?, hondura)?;
                if let Some(a) = a {
                    n.attrs.insert(k, a);
                }
            }
            7 => n.dominio = r.string()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if n.dominio == "ai.onnx" {
        n.dominio.clear();
    }
    Ok(n)
}

fn entrada(data: &[u8]) -> Result<Entrada, String> {
    let mut e = Entrada { nombre: String::new(), tipo: Tipo::Nada, simbolos: vec![] };
    campos(data, |c, w, r| {
        match (c, w) {
            (1, 2) => e.nombre = r.string()?,
            (2, 2) => e.tipo = tipo(r.bytes()?, &mut e.simbolos, 0)?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(e)
}

fn grafo(data: &[u8], hondura: usize) -> Result<Grafo, String> {
    if hondura > HONDURA {
        return Err("ONNX: demasiados subgrafos uno dentro de otro".into());
    }
    let mut g = Grafo::default();
    campos(data, |c, w, r| {
        if w != 2 {
            return Ok(false);
        }
        match c {
            1 => g.nodos.push(nodo(r.bytes()?, hondura)?),
            2 => g.nombre = r.string()?,
            5 => g.pesos.push(tensor(r.bytes()?)?),
            11 => g.entradas.push(entrada(r.bytes()?)?),
            12 => {
                let e = entrada(r.bytes()?)?;
                g.salidas.push(e.nombre.clone());
                g.declara.push(e);
            }
            13 => g.declara.push(entrada(r.bytes()?)?),
            15 => return Err("ONNX: los pesos dispersos no están admitidos".into()),
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(g)
}

fn opset(data: &[u8], out: &mut BTreeMap<String, i64>) -> Result<(), String> {
    let (mut dominio, mut version) = (String::new(), 0);
    campos(data, |c, w, r| {
        match (c, w) {
            (1, 2) => dominio = r.string()?,
            (2, 0) => version = r.varint()? as i64,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    if dominio == "ai.onnx" {
        dominio.clear();
    }
    out.insert(dominio, version);
    Ok(())
}

fn funcion(data: &[u8]) -> Result<Funcion, String> {
    let mut f = Funcion { nombre: String::new(), dominio: String::new(), entradas: vec![], salidas: vec![], attrs: vec![], defecto: BTreeMap::new(), declara: vec![], nodos: vec![] };
    campos(data, |c, w, r| {
        if w != 2 {
            return Ok(false);
        }
        match c {
            1 => f.nombre = r.string()?,
            4 => f.entradas.push(r.string()?),
            5 => f.salidas.push(r.string()?),
            6 => f.attrs.push(r.string()?),
            7 => f.nodos.push(nodo(r.bytes()?, 1)?),
            10 => f.dominio = r.string()?,
            11 => {
                if let (k, Some(a)) = atributo(r.bytes()?, 1)? {
                    f.defecto.insert(k, a);
                }
            }
            12 => f.declara.push(entrada(r.bytes()?)?),
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(f)
}

/// Lee un `ModelProto` entero.
pub fn lee(bytes: &[u8]) -> Result<Modelo, String> {
    let (mut g, mut opsets, mut funciones) = (None, BTreeMap::new(), Vec::new());
    campos(bytes, |c, w, r| {
        match (c, w) {
            (7, 2) => g = Some(grafo(r.bytes()?, 0)?),
            (8, 2) => opset(r.bytes()?, &mut opsets)?,
            (25, 2) => funciones.push(funcion(r.bytes()?)?),
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    let grafo = g.ok_or("ONNX inválido: falta `ModelProto.graph` (campo 7)")?;
    Ok(Modelo { grafo, opsets, funciones })
}
