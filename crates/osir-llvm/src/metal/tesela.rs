//! Teselas de un producto por filas: un warp (o grupo SIMD) calcula R×T elementos de la
//! salida en un solo recorrido.
//!
//! En un `par_for` con `t = e / n` y `o = e % n`, el `fold` de un producto de matrices lee
//! unos datos que solo dependen de `o` (los pesos) y otros que solo dependen de `t` (la
//! entrada). Con un warp por elemento, los pesos se leen T veces y la entrada n. Aquí un
//! warp lleva R valores de `o` y T de `t`: los R×T elementos comparten el bucle y cada
//! lectura (y cada cuenta) común se hace una vez.
//!
//! - Vale para cualquier cuerpo con esa forma, sin mirar qué calcula: se traduce una vez por
//!   elemento, y [`KernelBuilder::tmp`] reutiliza el temporal si la expresión ya está escrita.
//! - Cada elemento hace las mismas operaciones y en el mismo orden que con un warp para él
//!   solo: el resultado es el mismo bit a bit, sea cual sea la tesela.
//! - Un cociente de `t` por algo de fuera (`t / g`) es igual en todo un grupo de filas: la
//!   cabeza de claves de una consulta, o el trozo del que sale un extremo del bucle. Lo que
//!   dependa de `t` solo por ahí cuenta como común. Las teselas avanzan de T en T filas, o de
//!   menos si así no cruzan de un grupo a otro, y al entrar comprueban que coincide.
//! - Un elemento puede llevar varias sumas, como la de los códigos y la de los mínimos de un producto
//!   cuantizado: cada una con su bucle, uno detrás de otro. Con las filas por grupos, solo una.
//! - Los bordes repiten la última fila al leer. En CUDA solo escribe la celda original.
//! - Si algún índice no se puede acotar, los límites no se cumplen o el tramo de la salida no
//!   son filas enteras, corre el cuerpo de siempre, elemento a elemento, que atrapa igual.

mod bloques;
pub(crate) mod matrices;
mod ventana;

use super::porque::{EXACTA, LARGO, Motivo, N_CALCULADO, NO_CABE, NO_ES_PRODUCTO, NO_ES_SUMA, SIN_FILAS, SIN_FOLD, SUBNORMALES, VARIOS_FOLD};
use super::*;
use crate::layout::civic::{BandPartition as Reparto, TileCell as Celda, verify_write_coverage as cubre};

/// Tamaño de las teselas de un kernel.
struct Tamano {
    /// Valores de `o` por warp cuando solo hay una fila de entrada.
    una: u32,
    /// Con varias: valores de `o` por warp y de `t` en cada versión, de menor a mayor `t`.
    formas: Vec<(u32, u32)>,
    /// En el bucle, todas las filas de entrada de una de pesos antes de pasar a la siguiente.
    por_pesos: bool,
    /// Pocos hilos por salida. Sin esto, el `fold` se reparte entre los 32 hilos del warp, que al
    /// final suman sus partes.
    partes: Option<Partes>,
    /// Solo una de las versiones: la de una fila de entrada (`false`) o la de varias (`true`). En Metal
    /// van en kernels separados, porque los registros los fija la mayor y frenan a la otra.
    sola: Option<bool>,
}

/// Las teselas de los productos en Metal: una o cuatro filas de pesos por una de entrada, cuatro por dos o cuatro. En el M4, con
/// 1.024 columnas y pesos de 4 bits, 37 → 21 µs y, con 32 filas de entrada, 1.115 → 263 (docs/07 §5.223).
/// Con más de cuatro de entrada no caben los registros y tarda el doble; con dos u ocho de pesos, algo más.
const EN_METAL: (u32, u32) = (4, 4);

/// Teselas de un grupo de hilos de Metal: 256 hilos de 32 en 32 (`runtime/osir_dot.m`). Van en el
/// mismo núcleo de la GPU y comparten su caché.
const JUNTAS: u32 = 8;

/// Las teselas de un kernel, o `None` si no compensan. Con las filas por `grupos`, como las cabezas
/// de una atención, pocos hilos por salida: 4 en CUDA, donde el token de Glimmer sale 1,10× más rápido en
/// una L4 con 4 y 8 conversaciones de 20.000 (docs/07 §5.134), y 2 en Metal (docs/07 §5.111). En lo demás, en CUDA, 8 por hasta 4 y 4 por hasta 8: en la L4
/// el token de Glimmer sale 1,11× más rápido con 8 y 12 conversaciones, y un 1 % más lento con 4
/// (docs/07 §5.107). En Metal, las de [`EN_METAL`], cada una en su kernel y sin comprobar cada cuenta
/// ([`granos`]): en uno solo y comprobándolas todas, perdían (docs/07 §5.101). Las de por grupos tampoco
/// las comprueban: la atención de Qwen3.5 tarda allí la mitad (docs/07 §5.230).
/// `OSIR_GPU_TESELA=UNA/R:T1,T2...` las fija al compilar y `0` las quita, para medir. Con más
/// `/R:T...`, cada número de filas de entrada lleva sus filas de pesos: `8/8:2,4/4:8` son 8 por
/// hasta 4 y 4 por hasta 8. Cada R tiene que dividir a la mayor. Con `;p` al final, el bucle va por
/// filas de pesos y no por filas de entrada: mismos bits, otros registros vivos.
/// Con `;hU` al final, un hilo por salida: cada uno hace el `fold` entero, de U en U vueltas, de una
/// fila de pesos y las T de entrada, y el warp lleva 32 de pesos: `UNA` y `R` son 1. No hay sumas
/// entre hilos, que con un `fold` corto cuestan más que las cuentas. Con `;hUxS`, S hilos por salida:
/// cada uno hace uno de cada S bloques de U vueltas, y el warp lleva 32/S filas de pesos.
/// `OSIR_GPU_TESELA_LOTES` es lo mismo, solo para las que van por grupos; `0` las quita.
fn tamano(grupos: bool) -> Option<Tamano> {
    let de_grupos = if grupos { std::env::var("OSIR_GPU_TESELA_LOTES").ok() } else { None };
    let leido = de_grupos.or_else(|| std::env::var("OSIR_GPU_TESELA").ok());
    let texto = match leido.as_deref() {
        Some(t) => t,
        None if grupos && cuda() => "1/1:2,4,8,16;h8x4",
        None if grupos => "1/1:2,4,8;h4x2",
        None if cuda() => "8/8:2,4/4:8",
        None => return None,
    };
    let num = |t: &str| t.trim().parse::<u32>().ok().filter(|n| (1..=32).contains(n));
    let (texto, por_pesos, partes) = match texto.split_once(';') {
        None => (texto, false, None),
        Some((t, "p")) => (t, true, None),
        Some((t, h)) => {
            let (u, s) = h.strip_prefix('h')?.split_once('x').unwrap_or((&h[1..], "1"));
            (t, false, Some(Partes { u: num(u)?, s: num(s).filter(|s| s.is_power_of_two())? }))
        }
    };
    let (una, resto) = texto.split_once('/')?;
    let mut formas = Vec::new();
    for grupo in resto.split('/') {
        let (r, ts) = grupo.split_once(':')?;
        for t in ts.split(',') {
            formas.push((num(r)?, num(t)?));
        }
    }
    formas.sort_unstable_by_key(|&(_, t)| t);
    formas.dedup();
    let mayor = formas.iter().map(|f| f.0).max()?;
    let vale = formas.windows(2).all(|p| p[0].1 < p[1].1) && formas.iter().all(|f| mayor % f.0 == 0);
    Some(Tamano { una: num(una)?, formas, por_pesos, partes, sola: None }).filter(|t| vale && (partes.is_none() || (t.una, mayor) == (1, 1)))
}

#[test]
fn reparto_entre_warps_y_subgrupos() {
    let mixto = Reparto::verify(8, &[(8, 2), (8, 4), (4, 8)], None).unwrap();
    assert_eq!(mixto.bandas, [(2, 1), (4, 1), (8, 2)]);
    assert!(Reparto::verify(8, &[(8, 2), (3, 4)], None).is_none());
    assert!(Reparto::verify(8, &[(8, 4), (4, 4)], None).is_none());
    assert!(Reparto::verify(8, &[(8, 2), (8, 8)], Some(4)).is_some());
    assert!(Reparto::verify(8, &[(8, 2), (4, 8)], Some(4)).is_none());
    assert!(Reparto::verify(8, &[(8, 2)], Some(0)).is_none());
}

/// Las cuentas del kernel cuando no todas las versiones llevan las mismas filas de pesos. Cada
/// bloque de `mayor` filas de pesos junta las teselas de todas las filas de entrada: primero las de
/// los pasos enteros y luego la del resto. Así, las que leen los mismos pesos van seguidas.
struct Mixta {
    /// Cuántas teselas hay, y sus declaraciones.
    antes: String,
    /// Dónde cae la tesela `osir_k`.
    cada: String,
}

/// `paso` es fijo, el de la última versión, salvo si las filas van por grupos.
fn mixta(una: u32, reparto: &Reparto, paso: &str, fijo: bool, una_r: &str) -> Mixta {
    let mayor = reparto.ancho;
    // Teselas por bloque con `x` filas de entrada: las de la primera versión en que caben.
    let por_bloque = |x: &str| -> String {
        let (&(_, ultima), resto) = reparto.bandas.split_last().expect("alguna versión");
        let casos: String = resto.iter().map(|&(t, piezas)| format!("{x} <= {t}ul ? {piezas}ul : ")).collect();
        format!("{casos}{ultima}ul")
    };
    let por_bloque_max = format!("{}ul", reparto.bandas.last().unwrap().1);
    Mixta {
        antes: format!(
            "\tconst ulong osir_m = {una_r} ? {una}ul : {mayor}ul;\n\
             \tconst ulong osir_enteros = (osir_tb - osir_ta + 1ul) / {paso};\n\
             \tconst ulong osir_resto = (osir_tb - osir_ta + 1ul) % {paso};\n\
             \tconst ulong osir_pe = {una_r} ? 1ul : {};\n\
             \tconst ulong osir_pr = osir_resto == 0ul ? 0ul : {una_r} ? 1ul : {};\n\
             \tconst ulong osir_nt = osir_enteros * osir_pe + osir_pr;\n\
             \tconst ulong osir_total = osir_ok ? (osir_ob - osir_oa + osir_m - 1ul) / osir_m * osir_nt : (ulong)n;\n",
            if fijo { por_bloque_max } else { por_bloque(paso) },
            por_bloque("osir_resto"),
        ),
        cada: format!(
            "\t\tconst ulong osir_j = osir_k % osir_nt;\n\
             \t\tconst bool osir_entera = osir_j < osir_enteros * osir_pe;\n\
             \t\tconst ulong osir_jo = osir_entera ? osir_j % osir_pe : osir_j - osir_enteros * osir_pe;\n\
             \t\tconst ulong osir_r = osir_m / (osir_entera ? osir_pe : osir_pr);\n\
             \t\tconst ulong osir_o0 = osir_oa + osir_k / osir_nt * osir_m + osir_jo * osir_r;\n\
             \t\tconst ulong osir_t0 = osir_ta + (osir_entera ? osir_j / osir_pe : osir_enteros) * {paso};\n\
             \t\tif (osir_ok && osir_o0 >= osir_ob) continue;\n"
        ),
    }
}

/// De qué depende un valor del cuerpo. `DE_G`: de `t`, pero solo a través de cocientes `t / g`.
const DE_T: u8 = 1;
const DE_O: u8 = 2;
const DE_K: u8 = 4;
const DE_G: u8 = 8;

#[derive(Clone, Default)]
struct Dep {
    de: u8,
    /// Los cocientes `t / g` por los que pasa, por nombre.
    grupos: BTreeSet<String>,
}

impl Dep {
    fn de(de: u8) -> Self {
        Dep { de, ..Dep::default() }
    }

    fn mas(mut self, otra: Dep) -> Self {
        self.de |= otra.de;
        self.grupos.extend(otra.grupos);
        self
    }

    /// Sin contar los cocientes, que en una tesela son constantes.
    fn sin_grupos(&self) -> u8 {
        self.de & !DE_G
    }
}

/// Un cuerpo que se puede teselar.
struct Forma {
    /// El `n` de `t = e / n` y `o = e % n`: un valor de fuera del bucle.
    n: Expr,
    /// Variable y tipo de `t` y de `o` (si el cuerpo los nombra).
    t: Option<(String, TypeExpr)>,
    o: Option<(String, TypeExpr)>,
    /// El cuerpo pasa `e` a 32 bits: solo vale si todos los índices caben.
    e32: bool,
    antes: Vec<NodeId>,
    /// Una suma por elemento, o varias seguidas si se piden.
    folds: Vec<NodeId>,
    /// Lo que usa el resultado de alguna.
    despues: Vec<NodeId>,
    /// Cocientes de `t` que tienen que coincidir en las T filas de la tesela.
    iguales: BTreeSet<String>,
    /// Los `g` y los `m` de los que son `t / g` o `(t % m) / g`: si el paso los divide a todos, no
    /// cruza de un grupo a otro.
    grupos: Vec<Expr>,
}

fn dep_expr(e: &Expr, dep: &HashMap<String, Dep>) -> Dep {
    match e {
        Expr::Var(v) => dep.get(v).cloned().unwrap_or_default(),
        Expr::Lit(..) => Dep::default(),
        Expr::Index(_, i) => dep_expr(i, dep),
        Expr::Field(b, _) => dep_expr(b, dep),
    }
}

/// Operandos de un nodo sin regiones ni efectos; `None` si es de otra clase.
fn operandos(k: &NodeKind) -> Option<Vec<&Expr>> {
    match k {
        NodeKind::Const { .. } | NodeKind::SliceLen { .. } => Some(vec![]),
        NodeKind::Cast { value, .. } => Some(vec![value]),
        NodeKind::PrimOp { args, .. } => Some(args.iter().collect()),
        NodeKind::FieldGet { base, .. } => Some(vec![base]),
        _ => None,
    }
}

/// Apunta en `out` de qué depende cada índice de las lecturas de `e`.
fn dep_lecturas(e: &Expr, dep: &HashMap<String, Dep>, out: &mut Vec<Dep>) {
    match e {
        Expr::Index(b, i) => {
            out.push(dep_expr(i, dep));
            dep_lecturas(b, dep, out);
            dep_lecturas(i, dep, out);
        }
        Expr::Field(b, _) => dep_lecturas(b, dep, out),
        _ => {}
    }
}

/// Vueltas de un `fold` corto de extremos fijos, que en una tesela se desenrolla.
pub(super) fn corto(start: &Expr, end: &Expr) -> Option<std::ops::Range<u64>> {
    match (start, end) {
        (Expr::Lit(Literal::UInt(a), _), Expr::Lit(Literal::UInt(b), _)) if a < b && b - a <= 8 => Some(*a..*b),
        _ => None,
    }
}

/// Recorre el cuerpo de un `fold`: apunta de qué depende cada lectura y da la dependencia de
/// su `yield`, o qué nodo no cabe en una tesela.
fn recorre(m: &Module, body: RegionId, mut dep: HashMap<String, Dep>, lecturas: &mut Vec<Dep>) -> Result<Dep, Motivo> {
    let reg = m.region(body);
    for nid in &reg.nodes {
        let node = m.node(*nid);
        let d = match &node.kind {
            NodeKind::Fold { start, end, init, idx_var, body, .. } => {
                dep_lecturas(init, &dep, lecturas);
                let mut dentro = dep.clone();
                dentro.insert(idx_var.clone(), Dep::default());
                let mut d = dep_expr(init, &dep);
                for _ in corto(start, end).ok_or(Motivo { que: LARGO, nodo: Some(*nid) })? {
                    d = d.mas(recorre(m, *body, dentro.clone(), lecturas)?);
                }
                d
            }
            k => operandos(k).ok_or(Motivo { que: NO_CABE, nodo: Some(*nid) })?.into_iter().fold(Dep::default(), |d, a| {
                dep_lecturas(a, &dep, lecturas);
                d.mas(dep_expr(a, &dep))
            }),
        };
        for b in &node.bindings {
            dep.insert(b.clone(), d.clone());
        }
    }
    Ok(terminator_exprs(&reg.term).into_iter().fold(Dep::default(), |d, e| {
        dep_lecturas(e, &dep, lecturas);
        d.mas(dep_expr(e, &dep))
    }))
}

/// Si el `fold` lee algo que solo cambia con `o` y algo que solo cambia con `t`, y nada que
/// cambie con los dos, los cocientes de `t` que hacen falta iguales para compartir lecturas.
fn comparte(m: &Module, body: RegionId, idx_var: &str, dep: &HashMap<String, Dep>) -> Result<BTreeSet<String>, Motivo> {
    let mut dep = dep.clone();
    dep.insert(idx_var.to_string(), Dep::de(DE_K));
    let mut lecturas = Vec::new();
    recorre(m, body, dep, &mut lecturas)?;
    let hay = |de: u8| lecturas.iter().any(|d| d.sin_grupos() == de);
    if lecturas.iter().any(|d| d.de & (DE_T | DE_O) == DE_T | DE_O) {
        return Err(Motivo::suelto("una lectura del `fold` cambia a la vez con la fila `e / n` y con la columna `e % n` de la salida"));
    }
    if !hay(DE_O | DE_K) || !hay(DE_T | DE_K) {
        return Err(Motivo::suelto("el `fold` no lee unos datos que solo cambien con la fila de la salida y otros que solo cambien con la columna"));
    }
    Ok(lecturas.into_iter().filter(|d| d.de & DE_T == 0).flat_map(|d| d.grupos).collect())
}

/// Si `e` es `t` o un resto suyo, los divisores de esos restos.
fn resto_de<'a, 'b>(e: &Expr, restos: &'b HashMap<&String, Vec<&'a Expr>>) -> Option<&'b Vec<&'a Expr>> {
    match e {
        Expr::Var(v) => restos.get(v),
        _ => None,
    }
}

/// Si `e` lee alguna de esas variables.
fn nombra(e: &Expr, de: &HashSet<&String>) -> bool {
    match e {
        Expr::Var(v) => de.contains(v),
        Expr::Lit(..) => false,
        Expr::Index(b, i) => nombra(b, de) || nombra(i, de),
        Expr::Field(b, _) => nombra(b, de),
    }
}

/// `varias`: si admite más de una suma. `matriz`: si el `fold` no se va a repartir entre los 32 hilos ([`matrices`]).
fn analiza(m: &Module, body: RegionId, idx_var: &str, varias: bool, matriz: bool) -> Result<Forma, Motivo> {
    let con_grupos = !std::env::var("OSIR_GPU_TESELA_LOTES").is_ok_and(|v| v == "0");
    let reg = m.region(body);
    let dentro: HashSet<&String> = reg.nodes.iter().flat_map(|n| &m.node(*n).bindings).collect();
    let mut dep = HashMap::from([(idx_var.to_string(), Dep::de(DE_T | DE_O))]);
    // `e` con otro tipo, y `t·n`.
    let mut es_e = HashSet::from([idx_var.to_string()]);
    let mut tn: HashSet<String> = HashSet::new();
    let (mut n, mut t, mut o, mut e32) = (None::<Expr>, None, None, false);
    let (mut folds, mut de_fold) = (Vec::new(), HashSet::<&String>::new());
    let (mut antes, mut despues, mut iguales) = (Vec::new(), Vec::new(), BTreeSet::new());
    // `t` y sus restos, con los `m` que ningún paso debe cruzar; y lo mismo para cada cociente.
    let mut restos: HashMap<&String, Vec<&Expr>> = HashMap::new();
    let mut cocientes = Vec::new();
    let var_en = |e: &Expr, s: &HashSet<String>| matches!(e, Expr::Var(v) if s.contains(v));
    let de_fuera = |e: &Expr| match e {
        Expr::Var(v) => !dentro.contains(v) && v != idx_var,
        Expr::Lit(Literal::UInt(_), _) => true,
        _ => false,
    };
    for nid in &reg.nodes {
        let node = m.node(*nid);
        let no = |que| Motivo { que, nodo: Some(*nid) };
        let [b] = node.bindings.as_slice() else { return Err(no(NO_CABE)) };
        if let NodeKind::Fold { start, end, init, idx_var: k, body: fb, .. } = &node.kind {
            let extremos = dep_expr(start, &dep).mas(dep_expr(end, &dep));
            if !folds.is_empty() && !varias {
                return Err(no(VARIOS_FOLD));
            }
            // Si no se sabe qué es la fila o qué es la columna, lo que falle desde aquí es por eso.
            let o_filas = |que| no(if t.is_none() || o.is_none() { SIN_FILAS } else { que });
            if extremos.sin_grupos() != 0 {
                return Err(o_filas("las vueltas del `fold` cambian de una salida a otra"));
            }
            if dep_expr(init, &dep).de != 0 {
                return Err(o_filas("el valor inicial del `fold` cambia de una salida a otra"));
            }
            if !(matriz || fold_reads_contiguous(m, *fb, k, false)) {
                return Err(no("el `fold` no lee sus datos seguidos"));
            }
            iguales.extend(comparte(m, *fb, k, &dep).map_err(|m| if m.nodo.is_some() { m } else { o_filas(m.que) })?);
            iguales.extend(extremos.grupos);
            folds.push(*nid);
            de_fold.insert(b);
            dep.insert(b.clone(), Dep::de(DE_T | DE_O));
            continue;
        }
        let mut d = operandos(&node.kind).ok_or(no(NO_CABE))?.into_iter().fold(Dep::default(), |d, a| d.mas(dep_expr(a, &dep)));
        let mut dado = false;
        match &node.kind {
            NodeKind::Cast { target_ty: TypeExpr::Int { signed: false, width, .. }, value } if var_en(value, &es_e) => {
                e32 |= int_bits(*width) < 64;
                if int_bits(*width) < 32 {
                    return Err(no("el índice de la salida pasa por menos de 32 bits"));
                }
                es_e.insert(b.clone());
            }
            NodeKind::PrimOp { name, args, .. } if args.len() == 2 => {
                let (ty, op) = name.split_once('.').ok_or(no(NO_CABE))?;
                let es_n = |e: &Expr| n.as_ref().is_none_or(|n| n == e) && de_fuera(e);
                let es_t = |e: &Expr| matches!((e, &t), (Expr::Var(v), Some((t, _))) if v == t);
                match op {
                    "div" if t.is_none() && var_en(&args[0], &es_e) && es_n(&args[1]) => {
                        n = Some(args[1].clone());
                        t = Some((b.clone(), prefix_type(ty).ok_or(no(NO_CABE))?));
                        (d, dado) = (Dep::de(DE_T), true);
                        restos.insert(b, vec![]);
                    }
                    "rem" if o.is_none() && var_en(&args[0], &es_e) && es_n(&args[1]) => {
                        n = Some(args[1].clone());
                        o = Some((b.clone(), prefix_type(ty).ok_or(no(NO_CABE))?));
                        (d, dado) = (Dep::de(DE_O), true);
                    }
                    "rem" if de_fuera(&args[1]) && resto_de(&args[0], &restos).is_some() => {
                        let ms = [resto_de(&args[0], &restos).ok_or(no(NO_CABE))?.as_slice(), &[&args[1]]].concat();
                        restos.insert(b, ms);
                    }
                    // Un cociente de `t`: igual en todo un grupo de filas.
                    "div" if con_grupos && dep_expr(&args[0], &dep).sin_grupos() == DE_T && de_fuera(&args[1]) => {
                        if let Some(ms) = resto_de(&args[0], &restos) {
                            cocientes.push((b, [ms.as_slice(), &[&args[1]]].concat()));
                        }
                        d = Dep { de: DE_G, grupos: BTreeSet::from([b.clone()]) };
                    }
                    "mul" if n.is_some() => {
                        if es_t(&args[0]) && es_n(&args[1]) || es_t(&args[1]) && es_n(&args[0]) {
                            tn.insert(b.clone());
                        }
                    }
                    "sub" if o.is_none() && var_en(&args[0], &es_e) && var_en(&args[1], &tn) => {
                        o = Some((b.clone(), prefix_type(ty).ok_or(no(NO_CABE))?));
                        (d, dado) = (Dep::de(DE_O), true);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        dep.insert(b.clone(), d);
        if !dado {
            // Con varias sumas, lo que no depende de ninguna va delante de todas.
            let usa = operandos(&node.kind).ok_or(no(NO_CABE))?.into_iter().any(|e| nombra(e, &de_fold));
            if usa || (!varias && !folds.is_empty()) {
                de_fold.insert(b);
                despues.push(*nid);
            } else {
                antes.push(*nid);
            }
        }
    }
    let mut grupos: Vec<Expr> = Vec::new();
    for g in cocientes.into_iter().filter(|(b, _)| iguales.contains(*b)).flat_map(|(_, g)| g) {
        if !grupos.contains(g) {
            grupos.push(g.clone());
        }
    }
    if folds.is_empty() {
        return Err(Motivo::suelto(SIN_FOLD));
    }
    Ok(Forma { n: n.ok_or(Motivo::suelto(SIN_FILAS))?, t, o, e32, antes, folds, despues, iguales, grupos })
}

/// Un número o un argumento del kernel (`@` y su buffer), para que lo lea el runtime.
fn dato(k: &KernelBuilder, bufs: &[MetalBuffer], mut v: &str) -> Option<String> {
    loop {
        v = v.trim();
        if let Some(s) = v.strip_prefix("((ulong)(").and_then(|s| s.strip_suffix("))")) {
            v = s;
        } else if let Some(s) = v.strip_prefix("static_cast<ulong>(").and_then(|s| s.strip_suffix(')')) {
            v = s;
        } else if let Some(s) = v.strip_prefix("static_cast<uint>(").and_then(|s| s.strip_suffix(')')) {
            v = s;
        } else if let Some(s) = v.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
            v = s;
        } else {
            break;
        }
    }
    let num = v.strip_suffix("ul").or_else(|| v.strip_suffix('u')).unwrap_or(v);
    if !num.is_empty() && num.bytes().all(|c| c.is_ascii_digit()) {
        return Some(num.to_string());
    }
    let nombre = &k.captures.iter().find(|(_, msl, _)| msl == v)?.0;
    Some(format!("@{}", bufs.iter().position(|b| *b == MetalBuffer::Capture(nombre.clone()))?))
}

impl FnLowerer<'_> {
    /// El kernel con teselas de un `par_for`, o `None` si su cuerpo no tiene esa forma.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn teselas(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<(String, MetalKernel, bool)> {
        // En CUDA, lo de varias sumas reordena lo de antes de ellas: solo si con una no basta.
        if self.out.tesela == Some(Filas::Ventana) {
            return self.ventana(nid, (out_name, out_ty), idx_var, body, types, name, threads);
        }
        if let Some(filas @ (Filas::Cadenas { .. } | Filas::Matrices { .. } | Filas::Bloques)) = self.out.tesela {
            return self.matrices(nid, (out_name, out_ty), idx_var, body, types, name, threads, filas);
        }
        let f = analiza(self.m, body, idx_var, self.out.tesela.is_some(), false)
            .ok()
            .or_else(|| if cuda() { analiza(self.m, body, idx_var, true, false).ok().filter(|f| f.iguales.is_empty()) } else { None })?;
        let Tamano { mut una, formas: mut varias, por_pesos, partes, sola } = match self.out.tesela {
            // Con la variable, las que diga, todas en un kernel.
            Some(_) if !f.iguales.is_empty() || std::env::var_os("OSIR_GPU_TESELA").is_some() => return None,
            Some(filas) => {
                let (r, t) = match filas {
                    Filas::Estrecha => (1, 1),
                    Filas::Una => (EN_METAL.0, 1),
                    Filas::Dos => (EN_METAL.0, 2),
                    Filas::Varias => EN_METAL,
                    Filas::Cadenas { .. } | Filas::Matrices { .. } | Filas::Bloques | Filas::Ventana => return None,
                };
                Tamano { una: r, formas: vec![(r, t)], por_pesos: true, partes: None, sola: Some(t > 1) }
            }
            None => tamano(!f.iguales.is_empty())?,
        };
        if let Some(p) = partes {
            una = 32u32.checked_div(p.s)?;
            varias.iter_mut().for_each(|v| v.0 = una);
        }
        let reparto = Reparto::verify(una, &varias, partes.map(|p| p.s))?;
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        let tout = k.ty(out_ty).ok()?;
        let hints = [Some(out_ty.clone())];
        // 1. El cuerpo de siempre, para lo que no cabe en una tesela.
        k.locals.insert(idx_var.to_string(), ("idx".into(), TypeExpr::u64_wrap()));
        k.lane_depth = Some(k.depth);
        k.partes = partes;
        // Con la versión sola, esto es para casos raros: basta la que lo comprueba todo.
        k.una_version = sola.is_some();
        let ys = k.body(body, &hints).ok()?;
        k.una_version = false;
        let [(y, yt)] = ys.as_slice() else { return None };
        if !k.lanes || k.ty(yt).ok()? != tout || !k.atomic_slices.is_empty() {
            return None;
        }
        k.push(if partes.is_none() { format!("if (osir_lane == 0u) {{ out_buf[gid] = {y}; }}") } else { format!("out_buf[gid] = {y};") });
        const CORTE: &str = "// osir-corte";
        k.push(CORTE);
        // 2. Una versión por cada T.
        let (n, _) = k.expr(&f.n, Some(&TypeExpr::u64_wrap())).ok()?;
        let grupos: Vec<String> =
            f.grupos.iter().map(|g| Some(k.expr(g, Some(&TypeExpr::u64_wrap())).ok()?.0)).collect::<Option<_>>()?;
        let formas: Vec<(u32, u32)> = std::iter::once((una, 1)).chain(varias.iter().copied()).collect();
        for (i, &(r, t)) in formas.iter().enumerate() {
            if let Some(v) = sola {
                if v == (i > 0) {
                    k.tesela_de_metal(&f, (r, t), idx_var, body, out_ty)?;
                }
                continue;
            }
            k.push(match i {
                0 if grupos.is_empty() => "if (osir_una) {".to_string(),
                0 => "if (osir_una || osir_paso == 1ul) {".to_string(),
                _ if i + 1 == formas.len() => "} else {".to_string(),
                _ => format!("}} else if (osir_filas <= {t}ul) {{"),
            });
            k.depth += 1;
            k.tesela(&f, (if partes.is_none() { r } else { 1 }, t), (por_pesos, partes), idx_var, body, out_ty)?;
            k.depth -= 1;
        }
        if sola.is_none() {
            k.push("}");
        }
        k.finish();
        let corte = k.lines.iter().position(|l| l.trim_start() == CORTE)?;
        let mut versiones = k.lines[corte + 1..].join("\n");
        let mut siempre = k.lines[..corte].join("\n");
        if k.subn && (sola.is_some() || (partes.is_some() && !cuda())) {
            // La tesela solo mira lo que lee; si algo es muy pequeño, sus elementos van otra vez, uno a
            // uno y con la comprobación exacta (ver [`super::granos`]).
            match granos::sin_sobras(&versiones, &k.capturas_f32()) {
                Some((v, duda)) => {
                    versiones = format!(
                        "\t\tconst uint osir_antes = sub;\n\t\tuint osir_leido = 0xffffffffu;\n\t\tsub = 0u;\n{}\n\
                         \t\tif (simd_any({duda})) osir_hecho = false;\n\t\tsub = osir_antes;",
                        v.replace("osir_fma(", "osir_fma_d("),
                    );
                    siempre = siempre.replace("osir_fma(", "osir_fma_x(");
                }
                None if sola.is_some() => return None,
                None => {}
            }
        }
        // 3. El kernel.
        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let fname = self.func.name.clone();
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        let &(r, tm) = varias.last()?;
        // El bucle de `osir_k` lo cubre todo con cualquier número de grupos; uno por tesela es lo justo.
        let tile = match sola {
            Some(true) => r * tm,
            _ => formas.iter().map(|f| f.0).min()?,
        };
        let igual = varias.iter().all(|f| f.0 == r);
        let (cabecera, hilo) = if cuda() {
            let mut params: Vec<CudaParam> = vec![(tout.clone(), "out_buf".into(), false), ("uint".into(), "n".into(), true)];
            let (xp, xb) = k.extra_params_cuda().ok()?;
            params.extend(xp);
            bufs.extend(xb);
            let (lista, pro) = cuda_params(&params);
            (format!("extern \"C\" __global__ void {name}(\n{lista}) {{\n{pro}"), "osir_gid()")
        } else {
            let (extra, xb) = k.extra_params(bufs.len()).ok()?;
            bufs.extend(xb);
            let texto = format!(
                "#ifndef OSIR_SHFL_XOR\n#define OSIR_SHFL_XOR\n\
                 template <class T> static inline T osir_shfl_xor(T v, uint o) {{ return simd_shuffle_xor(v, ushort(o)); }}\n\
                 #endif\n\
                 kernel void {name}(\n\
                 \tdevice {tout}* out_buf [[buffer(0)]],\n\
                 \tconstant uint& n [[buffer(1)]],\n\
                 {extra}\tuint osir_tid [[thread_position_in_grid]]) {{\n"
            );
            (texto, "osir_tid")
        };
        // Con qué cuenta el runtime los warps justos (ver [`crate::cuda::tile_mark`]). Si algún
        // valor no es un número ni un argumento, uno por cada `tile` elementos.
        let datos: Option<String> = std::iter::once(&n).chain(&grupos).map(|v| Some(format!(" {}", dato(&k, &bufs, v)?))).collect();
        let datos = datos.filter(|_| cuda()).map_or(String::new(), |d| {
            let lista = |v: &mut dyn Iterator<Item = u32>| v.map(|x| x.to_string()).collect::<Vec<_>>().join(",");
            let rs = if igual { r.to_string() } else { lista(&mut varias.iter().map(|f| f.0)) };
            format!(" {una} {rs} {}{d}", lista(&mut varias.iter().map(|f| f.1)))
        });
        // De cada R, la versión con más filas de entrada.
        let hasta: Vec<String> = varias
            .iter()
            .enumerate()
            .filter(|(i, f)| varias.get(i + 1).is_none_or(|g| g.0 != f.0))
            .map(|(_, (r, t))| format!("{r} por hasta {t}"))
            .collect();
        let hasta = if sola == Some(false) { vec!["ninguna".to_string()] } else { hasta };
        let marca = format!(
            "\t// osir-lanes 32: un warp por tesela\n\t// osir-tile {tile}{datos}: {una} filas de pesos con una de entrada, o {}{}",
            hasta.join(", "),
            partes.map_or(String::new(), |p| format!("; hilos por salida: {}", p.s))
        );
        // En CUDA, los warps lanzados de verdad: con cualquier número se calcula todo.
        let nw = if cuda() {
            format!("osir_hilos() >= 32u ? (ulong)(osir_hilos() / 32u) : ((ulong)n + {}ul) / {tile}ul", tile - 1)
        } else {
            format!("((ulong)n + {}ul) / {tile}ul", tile - 1)
        };
        let base = if k.ranged { "osir_base" } else { "0ul" };
        // La GPU de Apple divide los `ulong` por software: con la versión sola, todo en 32 bits.
        let caben = match sola {
            Some(_) => " && osir_n <= 4294967295ul && osir_hi <= 4294967295ul",
            None if f.e32 => " && osir_hi <= 4294967296ul",
            None => "",
        };
        *self.out.fila.borrow_mut() = Some(f.n.clone());
        // Con grupos, `t` avanza de `osir_paso` en `osir_paso`: el mayor que no cruza de uno a otro. De
        // uno en uno van tantas filas de pesos como con una sola de entrada.
        let (mut decl_g, mut ok_g, mut decl_paso) = (String::new(), String::new(), String::new());
        let (mut paso, mut una_r, mut filas) = (format!("{tm}ul"), "osir_una", "osir_tb - osir_t0 + 1ul");
        if !grupos.is_empty() {
            for (i, g) in grupos.iter().enumerate() {
                let _ = writeln!(decl_g, "\tconst ulong osir_g{i} = (ulong)({g});");
                let _ = write!(ok_g, " && osir_g{i} != 0ul");
            }
            decl_paso.push_str("\tconst ulong osir_paso = !osir_ok ? 1ul : ");
            for (_, t) in varias.iter().rev() {
                let cabe: String = (0..grupos.len()).map(|i| format!("osir_g{i} % {t}ul == 0ul && ")).collect();
                let _ = write!(decl_paso, "{cabe}osir_ta % {t}ul == 0ul ? {t}ul : ");
            }
            decl_paso.push_str("1ul;\n");
            paso = "osir_paso".to_string();
            una_r = "osir_una || osir_paso == 1ul";
            filas = "osir_tb - osir_t0 < osir_paso ? osir_tb - osir_t0 + 1ul : osir_paso";
        }
        let Mixta { antes, cada } = if matches!(self.out.tesela, Some(Filas::Estrecha | Filas::Una | Filas::Dos)) {
            // Una sola tesela en el eje de entrada. Incluso en un tramo que empiece en otra fila,
            // el grupo SIMD solo tiene que avanzar por los pesos. Si corta una fila, va por elementos.
            Mixta {
                antes: format!("\tconst ulong osir_r = {r}ul;\n\
                                \tconst ulong osir_total = osir_ok ? (osir_ob - osir_oa + osir_r - 1ul) / osir_r : (ulong)n;\n"),
                cada: "\t\tconst ulong osir_o0 = osir_oa + osir_k * osir_r;\n\
                       \t\tconst ulong osir_t0 = osir_ta;\n".into(),
            }
        } else if igual {
            Mixta {
                antes: format!(
                    "\tconst ulong osir_r = {una_r} ? {una}ul : {r}ul;\n\
                     \tconst ulong osir_nt = (osir_tb - osir_ta + {paso}) / {paso};\n\
                     \tconst ulong osir_total = osir_ok ? (osir_ob - osir_oa + osir_r - 1ul) / osir_r * osir_nt : (ulong)n;\n{}",
                    if sola.is_some() { "\tconst uint osir_no = osir_ok ? (uint)((osir_ob - osir_oa + osir_r - 1ul) / osir_r) : 1u;\n" } else { "" }
                ),
                // Los 8 grupos SIMD que van juntos leen las mismas filas de entrada, con 8 teselas de pesos
                // vecinas; en la última tanda, las que queden. Con más de 8, `8 * osir_nt` cabe en 32 bits.
                cada: if sola.is_some() {
                    format!(
                        "\t\tconst uint osir_v = osir_no > {JUNTAS}u ? (uint)osir_k / ({JUNTAS}u * (uint)osir_nt) * {JUNTAS}u : 0u;\n\
                         \t\tconst uint osir_w = osir_no - osir_v < {JUNTAS}u ? osir_no - osir_v : {JUNTAS}u;\n\
                         \t\tconst uint osir_j = (uint)osir_k - osir_v * (uint)osir_nt, osir_f = osir_j / osir_w;\n\
                         \t\tconst ulong osir_o0 = osir_oa + (ulong)(osir_v + osir_j - osir_f * osir_w) * osir_r;\n\
                         \t\tconst ulong osir_t0 = osir_ta + (ulong)osir_f * {paso};\n"
                    )
                } else { format!(
                    "\t\tconst ulong osir_o0 = osir_oa + osir_k / osir_nt * osir_r;\n\
                     \t\tconst ulong osir_t0 = osir_ta + osir_k % osir_nt * {paso};\n"
                ) },
            }
        } else {
            mixta(una, &reparto, &paso, grupos.is_empty(), &format!("({una_r})"))
        };
        // Con pocos hilos por salida, cada grupo de `s` lleva una fila de pesos. Los 32 llegan siempre a
        // las sumas entre hilos: el grupo sin fila repite la última, y solo escribe el primero de cada uno.
        let (cada, suyas, mia, salta, uno_a_uno) = match partes {
            None => (cada, "osir_r", "", "", "(uint)osir_k"),
            Some(p) => (
                cada.replace("osir_o0 =", "osir_o1 =").replace("* osir_r;", &format!("* osir_r + (ulong)(osir_lane / {}u);", p.s))
                    + "\t\tconst ulong osir_o0 = !osir_ok || osir_o1 < osir_ob ? osir_o1 : osir_ob - 1ul;\n",
                "1ul",
                "\t\tconst bool osir_mia = !osir_ok || (osir_o1 < osir_ob && osir_lane % OSIR_Su == 0u);\n",
                "\t\tif (!osir_mia || (!osir_ok && osir_k * 32ul + osir_lane >= (ulong)n)) continue;\n",
                "(uint)(osir_k * 32ul + osir_lane)",
            ),
        };
        let mia = mia.replace("OSIR_S", &partes.map_or(1, |p| p.s).to_string());
        let antes = if partes.is_none() { antes } else { antes.replace(": (ulong)n;", ": ((ulong)n + 31ul) / 32ul;") };
        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Generic {gpu} kernel lowered from RVSDG `par_for` in `{fname}`, por teselas\n\
             // Buffers: {desc}\n\
             {cabecera}{marca}\n\
             \tconst uint osir_lane = {hilo} % 32u;\n\
             \tconst ulong osir_warp = (ulong)({hilo} / 32u);\n\
             \tconst ulong osir_nw = {nw};\n\
             \tif (osir_warp >= osir_nw) return;\n\
             {sub_decl}\
             \tconst ulong osir_lo = {base};\n\
             \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
             \tconst ulong osir_n = (ulong)({n});\n\
             {decl_g}\
             \tbool osir_ok = osir_n != 0ul{ok_g}{caben};\n\
             \t// Filas de entrada [ta, tb] y de pesos [oa, ob): una sola de entrada, o todas enteras.\n\
             \tconst ulong osir_ta = osir_ok ? {ta} : 0ul;\n\
             \tconst ulong osir_tb = osir_ok ? {tb} : 0ul;\n\
             \tconst bool osir_una = osir_ta == osir_tb;\n\
             \tosir_ok = osir_ok && {enteras};\n\
             \tconst ulong osir_oa = osir_una ? osir_lo - osir_ta * osir_n : 0ul;\n\
             \tconst ulong osir_ob = osir_una ? osir_hi - osir_ta * osir_n : osir_n;\n\
             {decl_paso}\
             {antes}\
             \tfor (ulong osir_k = osir_warp; osir_k < osir_total; osir_k += osir_nw) {{\n\
             {cada}{mia}\
             \t\tbool osir_hecho = false;\n\
             \t\tif (osir_ok) {{\n\
             \t\tconst ulong osir_filas = {filas};\n\
             {versiones}\n\
             \t\t}}\n\
             {salta}\
             \t\tfor (ulong osir_i = 0ul; !osir_hecho && osir_i < (osir_ok ? {suyas} * {paso} : 1ul); ++osir_i) {{\n\
             \t\tconst ulong osir_o = osir_o0 + osir_i % {suyas}, osir_t = osir_t0 + osir_i / {suyas};\n\
             \t\tif (osir_ok && (osir_o >= osir_ob || osir_t > osir_tb)) continue;\n\
             \t\tconst uint gid = osir_ok ? (uint)(osir_t * osir_n + osir_o - osir_lo) : {uno_a_uno};\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            gpu = if cuda() { "CUDA" } else { "Metal" },
            desc = describe(&bufs),
            ta = if sola.is_some() { "(ulong)((uint)osir_lo / (uint)osir_n)" } else { "osir_lo / osir_n" },
            tb = if sola.is_some() { "(ulong)((uint)(osir_hi - 1ul) / (uint)osir_n)" } else { "(osir_hi - 1ul) / osir_n" },
            enteras = match sola {
                Some(false) => "osir_una",
                Some(true) if tm == 2 => "(osir_una || (osir_tb == osir_ta + 1ul && osir_lo == osir_ta * osir_n && osir_hi == (osir_tb + 1ul) * osir_n))",
                Some(true) => "(osir_una || (osir_lo == osir_ta * osir_n && osir_hi == (osir_tb + 1ul) * osir_n))",
                None => "(osir_una || (osir_lo % osir_n == 0ul && osir_hi % osir_n == 0ul))",
            },
        );
        let kernel = MetalKernel {
            function: fname,
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 32,
            tile,
        };
        Some((text, kernel, k.subn))
    }
}

#[test]
fn comprueba_mapa_local_incluso_en_las_colas() {
    let c = Celda::new;
    let cuatro = [c(1, 1), c(0, 0), c(1, 0), c(0, 1)];
    assert!(cubre(2, 2, cuatro.into_iter()));
    assert!(!cubre(2, 2, cuatro.into_iter().skip(1)));
    assert!(!cubre(2, 2, cuatro.into_iter().chain([c(1, 1)])));
    assert!(!cubre(2, 2, cuatro.into_iter().skip(1).chain([c(2, 0)])));
    assert!(cubre(32, 1, (0..32).map(|p| c(0, p))));
    assert!(c(1, 1).write_stmt("x").contains("1ul <= osir_tb - osir_t0 && 1ul < osir_ob - osir_o0"));
}

/// Un elemento de la tesela: sus valores y su posición `e` en la salida.
struct Elemento {
    celda: Celda,
    locals: HashMap<String, (String, TypeExpr)>,
    e: String,
}

/// Un `fold` de la tesela, con lo que lleva sumado cada elemento.
struct Suma {
    op: ReduceOp,
    ty: TypeExpr,
    nombre: String,
    accs: Vec<String>,
    /// El valor inicial, si aún falta: entonces la suma la tienen los 32 hilos, y escribe uno.
    inicial: Option<String>,
}

impl KernelBuilder<'_> {
    /// Un `fold` corto dentro de una tesela, desenrollado: las mismas operaciones y en el mismo
    /// orden que su bucle, con temporales que los elementos pueden compartir.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn desenrolla(
        &mut self,
        op: ReduceOp,
        acc_ty: &TypeExpr,
        vueltas: std::ops::Range<u64>,
        et: &TypeExpr,
        iv: &str,
        idx_var: &str,
        body: RegionId,
    ) -> MResult<String> {
        let (it, at) = (self.ty(et)?, self.ty(acc_ty)?);
        let mut acc = self.tmp(&at, iv);
        for d in vueltas {
            self.locals.insert(idx_var.to_string(), (format!("static_cast<{it}>({d}ul)"), et.clone()));
            let ys = self.body(body, &[Some(acc_ty.clone())])?;
            let [(y, yt)] = ys.as_slice() else {
                return Err(self.err("`fold` body must yield exactly one value"));
            };
            if self.ty(yt)? != at {
                return Err(self.err("`fold` contribution has the wrong type"));
            }
            let suma = self.reduce_step(op, acc_ty, &acc, y)?;
            acc = self.tmp(&at, suma);
        }
        Ok(acc)
    }

    /// El código de una tesela de `r` valores de `o` por `t` de `t`, a partir de `osir_o0` y
    /// `osir_t0`. Pone `osir_hecho` si se cumplen sus condiciones; si no, no escribe nada.
    fn tesela(
        &mut self,
        f: &Forma,
        (r, t): (u32, u32),
        (por_pesos, partes): (bool, Option<Partes>),
        idx_var: &str,
        body: RegionId,
        out_ty: &TypeExpr,
    ) -> Option<()> {
        let u64t = TypeExpr::u64_wrap();
        self.vistos = Some(HashMap::new());
        let fila = |k: &mut Self, i: u32, ini: &str, mas: &str, fin: &str| {
            k.tmp("ulong", if i == 0 { ini.to_string() } else { format!("({ini} + {i}ul {mas} ? {ini} + {i}ul : {fin})") })
        };
        let filas_t: Vec<String> = (0..t).map(|i| fila(self, i, "osir_t0", "<= osir_tb", "osir_tb")).collect();
        let filas_o: Vec<String> = (0..r).map(|i| fila(self, i, "osir_o0", "< osir_ob", "osir_ob - 1ul")).collect();
        // Lo de antes del `fold`, para cada elemento. Los cocientes que han de ser iguales toman
        // todos el valor de la primera fila, y la guarda comprueba que es también el suyo.
        let mut elementos = Vec::new();
        let (mut primero, mut coinciden) = (HashMap::<&String, String>::new(), Vec::new());
        for (dt, ti) in filas_t.iter().enumerate() {
            for (peso, oi) in filas_o.iter().enumerate() {
                let e = self.tmp("ulong", format!("({ti} * osir_n + {oi})"));
                self.locals = HashMap::from([(idx_var.to_string(), (e.clone(), u64t.clone()))]);
                for (var, v) in [(&f.t, ti), (&f.o, oi)] {
                    if let Some((nombre, ty)) = var {
                        let c = self.ty(ty).ok()?;
                        let v = if c == "ulong" { v.clone() } else { self.tmp(&c, format!("static_cast<{c}>({v})")) };
                        self.locals.insert(nombre.clone(), (v, ty.clone()));
                    }
                }
                for nid in &f.antes {
                    self.nodos(body, &[*nid]).ok()?;
                    for b in self.m.node(*nid).bindings.iter().filter(|b| f.iguales.contains(*b)) {
                        let local = self.locals.get_mut(b)?;
                        let v = primero.entry(b).or_insert_with(|| local.0.clone());
                        let igual = format!("{} == {v}", local.0);
                        if local.0 != *v && !coinciden.contains(&igual) {
                            coinciden.push(igual);
                        }
                        local.0.clone_from(v);
                    }
                }
                elementos.push(Elemento { celda: Celda { dt, peso }, locals: self.locals.clone(), e });
            }
        }
        // Si el mapa no se demuestra, queda la versión por elementos.
        if cuda() && !cubre(r, t, elementos.iter().map(|el| el.celda)) {
            return None;
        }
        // Cada suma: su bucle, con todos los elementos dentro y sin comprobar límites (ver [`Spec`]).
        let (mut sumas, mut bucles, mut guardas) = (Vec::new(), Vec::new(), coinciden);
        for fold in &f.folds {
            let fold = self.m.node(*fold).clone();
            let NodeKind::Fold { op, acc_ty, start, end, init, idx_var: kv, body: fb, .. } = &fold.kind else { return None };
            self.locals.clone_from(&elementos.last()?.locals);
            let (ev, et) = self.expr(end, Some(&u64t)).ok()?;
            let (sv, _) = self.expr(start, Some(&et)).ok()?;
            let (iv, _) = self.expr(init, Some(acc_ty)).ok()?;
            let (it, at) = (self.ty(&et).ok()?, self.ty(acc_ty).ok()?);
            let suma = |accs, inicial| Suma { op: *op, ty: acc_ty.clone(), nombre: fold.bindings[0].clone(), accs, inicial };
            if let Some(p) = partes {
                let accs = self.bucles_por_partes(&elementos, p, (op, acc_ty), (&sv, &ev, &iv), &et, kv, *fb, guardas)?;
                return self.escribe_tesela(&elementos, &[suma(accs, None)], &f.despues, body, out_ty);
            }
            let id = reduce_identity(*op, acc_ty, &at).ok()?;
            let antes = std::mem::take(&mut self.lines);
            let vistos = self.vistos.clone();
            self.spec = Some(Spec::new(self.next));
            self.sin_cota = false;
            self.depth += 1;
            let accs: Vec<String> = elementos.iter().map(|_| self.fresh()).collect();
            for a in &accs {
                self.push(format!("{at} {a} = {id};"));
            }
            let acumuladores = std::mem::take(&mut self.lines);
            let (c, d) = (self.fresh(), self.fresh());
            let (ct, n) = self.contador(&ev);
            self.push(format!("for ({ct} {c} = ({ct})({sv}) + osir_lane; {c} < ({ct})({ev}); {c} += 32{n}) {{"));
            self.depth += 1;
            self.push(format!("const {it} {d} = ({it}){c};"));
            if let (Some((lo, _)), Some((_, eh))) = (self.cota(&sv, &et), self.cota(&ev, &et)) {
                self.guarda(format!("{eh} >= 1ul"));
                self.pon_cota(&d, lo, format!("({eh} - 1ul)"));
                self.pon_resto(&d, "0ul".into(), 1);
            }
            let mut orden: Vec<_> = elementos.iter().zip(&accs).collect();
            if por_pesos {
                orden = (0..r as usize).flat_map(|o| orden.iter().skip(o).step_by(r as usize).copied()).collect();
            }
            for (el, acc) in orden {
                self.locals.clone_from(&el.locals);
                self.locals.insert(kv.clone(), (d.clone(), et.clone()));
                let ys = self.body(*fb, &[Some(acc_ty.clone())]).ok()?;
                let [(y, yt)] = ys.as_slice() else { return None };
                if self.ty(yt).ok()? != at {
                    return None;
                }
                let suma = self.reduce_step(*op, acc_ty, acc, y).ok()?;
                self.push(format!("{acc} = {suma};"));
            }
            self.depth -= 1;
            self.push("}");
            let spec = self.spec.take()?;
            let bucle = std::mem::take(&mut self.lines);
            self.vistos = vistos;
            if self.sin_cota || spec.accesos == 0 {
                return None;
            }
            let de_4 = if cuda() { lecturas_de_4(&bucle, &spec) } else { None };
            for g in std::iter::once(format!("((ulong)({ev})) > ((ulong)({sv}))")).chain(spec.guardas) {
                if !guardas.contains(&g) {
                    guardas.push(g);
                }
            }
            self.depth -= 1;
            self.lines = antes;
            bucles.push((acumuladores, bucle, de_4));
            sumas.push(suma(accs, Some(iv)));
        }
        self.push(format!("if ({}) {{", guardas.join(" && ")));
        self.depth += 1;
        for (suma, (acumuladores, bucle, de_4)) in sumas.iter().zip(bucles) {
            self.lines.extend(acumuladores);
            match de_4 {
                Some((lineas, alineado)) => {
                    self.push(format!("if ({alineado}) {{"));
                    self.lines.extend(lineas);
                    self.push("} else {");
                    self.lines.extend(bucle);
                    self.push("}");
                }
                None => self.lines.extend(bucle),
            }
            // La misma mariposa que con un warp por elemento, y después el resto del cuerpo.
            let (o, at) = (self.fresh(), self.ty(&suma.ty).ok()?);
            self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {{"));
            self.depth += 1;
            for acc in &suma.accs {
                let otro = self.fresh();
                self.push(format!("const {at} {otro} = osir_shfl_xor({acc}, {o});"));
                let mas = self.reduce_step(suma.op, &suma.ty, acc, &otro).ok()?;
                self.push(format!("{acc} = {mas};"));
            }
            self.depth -= 1;
            self.push("}");
        }
        self.escribe_tesela(&elementos, &sumas, &f.despues, body, out_ty)
    }

    /// Una tesela de Metal, como [`Self::tesela`]: `r` filas de pesos por `t` de entrada en 32 hilos. Aquí
    /// las condiciones no son las de sus filas sino las de todas, de la primera a la última: hay muchas
    /// menos, y en un producto de mil columnas mirarlas era un tercio del tiempo. Y cada elemento
    /// puede llevar varias sumas.
    fn tesela_de_metal(&mut self, f: &Forma, (r, t): (u32, u32), idx_var: &str, body: RegionId, out_ty: &TypeExpr) -> Option<()> {
        let u64t = TypeExpr::u64_wrap();
        self.vistos = Some(HashMap::new());
        self.spec = Some(Spec::new(self.next));
        self.sin_cota = false;
        self.depth += 1;
        let fuera = std::mem::take(&mut self.lines);
        let fila = |k: &mut Self, i: u32, ini: &str, mas: &str, fin: &str, (lo, hi): (&str, &str)| {
            let v = k.tmp("ulong", if i == 0 { ini.to_string() } else { format!("({ini} + {i}ul {mas} ? {ini} + {i}ul : {fin})") });
            k.pon_cota(&v, lo.into(), hi.into());
            v
        };
        let (cota_t, cota_o) = (("osir_ta", "osir_tb"), ("osir_oa", "(osir_ob - 1ul)"));
        let filas_t: Vec<String> = (0..t).map(|i| fila(self, i, "osir_t0", "<= osir_tb", "osir_tb", cota_t)).collect();
        let filas_o: Vec<String> = (0..r).map(|i| fila(self, i, "osir_o0", "< osir_ob", "osir_ob - 1ul", cota_o)).collect();
        // Todas las filas de entrada de una de pesos antes de pasar a la siguiente.
        let mut elementos = Vec::new();
        for oi in &filas_o {
            for ti in &filas_t {
                let e = self.tmp("ulong", format!("({ti} * osir_n + {oi})"));
                self.pon_cota(&e, "osir_lo".into(), "(osir_hi - 1ul)".into());
                self.locals = HashMap::from([(idx_var.to_string(), (e.clone(), u64t.clone()))]);
                for (var, v, (lo, hi)) in [(&f.t, ti, cota_t), (&f.o, oi, cota_o)] {
                    if let Some((nombre, ty)) = var {
                        let c = self.ty(ty).ok()?;
                        let v = if c == "ulong" { v.clone() } else { self.tmp(&c, format!("static_cast<{c}>({v})")) };
                        // Cabe: `osir_ok` pide que toda la salida quepa en 32 bits.
                        self.pon_cota(&v, lo.into(), hi.into());
                        self.locals.insert(nombre.clone(), (v, ty.clone()));
                    }
                }
                self.nodos(body, &f.antes).ok()?;
                elementos.push(Elemento { celda: Celda::default(), locals: self.locals.clone(), e });
            }
        }
        for fold in &f.folds {
            let fold = self.m.node(*fold).clone();
            let NodeKind::Fold { op, acc_ty, start, end, init, idx_var: kv, body: fb, .. } = &fold.kind else { return None };
            self.locals.clone_from(&elementos[0].locals);
            let (ev, et) = self.expr(end, Some(&u64t)).ok()?;
            let (sv, _) = self.expr(start, Some(&et)).ok()?;
            let (iv, _) = self.expr(init, Some(acc_ty)).ok()?;
            let (it, at) = (self.ty(&et).ok()?, self.ty(acc_ty).ok()?);
            let ((lo, _), (_, eh)) = (self.cota(&sv, &et)?, self.cota(&ev, &et)?);
            self.guarda(format!("{eh} > {lo}"));
            let id = reduce_identity(*op, acc_ty, &at).ok()?;
            let accs: Vec<String> = elementos.iter().map(|_| self.fresh()).collect();
            for a in &accs {
                self.push(format!("{at} {a} = {id};"));
            }
            // Lo que se calcula dentro del bucle no vale fuera.
            let vistos = self.vistos.clone();
            let (c, d) = (self.fresh(), self.fresh());
            let (ct, n) = self.contador(&ev);
            self.push(format!("for ({ct} {c} = ({ct})({sv}) + osir_lane; {c} < ({ct})({ev}); {c} += 32{n}) {{"));
            self.depth += 1;
            self.push(format!("const {it} {d} = ({it}){c};"));
            self.pon_cota(&d, lo, format!("({eh} - 1ul)"));
            self.pon_resto(&d, "0ul".into(), 1);
            for (el, acc) in elementos.iter().zip(&accs) {
                self.locals.clone_from(&el.locals);
                self.locals.insert(kv.clone(), (d.clone(), et.clone()));
                let ys = self.body(*fb, &[Some(acc_ty.clone())]).ok()?;
                let [(y, yt)] = ys.as_slice() else { return None };
                if self.ty(yt).ok()? != at {
                    return None;
                }
                let suma = self.reduce_step(*op, acc_ty, acc, y).ok()?;
                self.push(format!("{acc} = {suma};"));
            }
            self.depth -= 1;
            self.push("}");
            self.vistos = vistos;
            let o = self.fresh();
            self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {{"));
            self.depth += 1;
            for acc in &accs {
                let otro = self.fresh();
                self.push(format!("const {at} {otro} = osir_shfl_xor({acc}, {o});"));
                let suma = self.reduce_step(*op, acc_ty, acc, &otro).ok()?;
                self.push(format!("{acc} = {suma};"));
            }
            self.depth -= 1;
            self.push("}");
            for (el, acc) in elementos.iter_mut().zip(&accs) {
                let suma = self.reduce_step(*op, acc_ty, &iv, acc).ok()?;
                let total = self.tmp(&at, suma);
                el.locals.insert(fold.bindings[0].clone(), (total, acc_ty.clone()));
            }
        }
        let spec = self.spec.take()?;
        if self.sin_cota || spec.accesos == 0 {
            return None;
        }
        let mut escribe = Vec::new();
        for el in &elementos {
            self.locals.clone_from(&el.locals);
            self.nodos(body, &f.despues).ok()?;
            let ys = self.salida(body, &[Some(out_ty.clone())]).ok()?;
            let [(y, yt)] = ys.as_slice() else { return None };
            if self.ty(yt).ok()? != self.ty(out_ty).ok()? {
                return None;
            }
            escribe.push(format!("out_buf[(uint)({} - osir_lo)] = {y};", el.e));
        }
        self.push(format!("if (osir_lane == 0u) {{ {} }}", escribe.join(" ")));
        self.push("osir_hecho = true;");
        self.depth -= 1;
        let dentro = std::mem::replace(&mut self.lines, fuera);
        let mut guardas: Vec<String> = Vec::new();
        for g in spec.guardas {
            if !guardas.contains(&g) {
                guardas.push(g);
            }
        }
        self.push(format!("if ({}) {{", guardas.join(" && ")));
        self.lines.extend(dentro);
        self.push("}");
        self.vistos = None;
        Some(())
    }

    /// El resto del cuerpo de cada elemento, con el resultado de sus `fold`, y las escrituras.
    /// Cierra el `if` de las guardas.
    fn escribe_tesela(&mut self, elementos: &[Elemento], sumas: &[Suma], despues: &[NodeId], body: RegionId, out_ty: &TypeExpr) -> Option<()> {
        let mut escribe = Vec::new();
        for (i, el) in elementos.iter().enumerate() {
            let mut totales = Vec::new();
            for s in sumas {
                let total = match &s.inicial {
                    Some(iv) => {
                        let suma = self.reduce_step(s.op, &s.ty, iv, &s.accs[i]).ok()?;
                        let at = self.ty(&s.ty).ok()?;
                        self.tmp(&at, suma)
                    }
                    None => s.accs[i].clone(),
                };
                totales.push((s.nombre.clone(), (total, s.ty.clone())));
            }
            self.locals.clone_from(&el.locals);
            self.locals.extend(totales);
            self.nodos(body, despues).ok()?;
            let ys = self.salida(body, &[Some(out_ty.clone())]).ok()?;
            let [(y, yt)] = ys.as_slice() else { return None };
            if self.ty(yt).ok()? != self.ty(out_ty).ok()? {
                return None;
            }
            escribe.push(if cuda() {
                el.celda.write_stmt(y)
            } else {
                format!("out_buf[(uint)({} - osir_lo)] = {y};", el.e)
            });
        }
        let quien = if sumas.iter().any(|s| s.inicial.is_some()) { "osir_lane == 0u" } else { "osir_mia" };
        self.push(format!("if ({quien}) {{ {} }}", escribe.join(" ")));
        self.push("osir_hecho = true;");
        self.depth -= 1;
        self.push("}");
        self.vistos = None;
        Some(())
    }

    /// Los bucles de una tesela con pocos hilos por salida, dentro del `if` de sus guardas: cada hilo su
    /// parte, de `u` en `u` vueltas y luego las que falten, en el orden del `fold`. Va fila de entrada a
    /// fila de entrada, para tener vivos a la vez los datos comunes y los de una sola.
    #[allow(clippy::too_many_arguments)]
    fn bucles_por_partes(
        &mut self,
        elementos: &[Elemento],
        partes: Partes,
        (op, acc_ty): (&ReduceOp, &TypeExpr),
        (sv, ev, iv): (&str, &str, &str),
        et: &TypeExpr,
        kv: &str,
        fb: RegionId,
        mut guardas: Vec<String>,
    ) -> Option<Vec<String>> {
        let (it, at) = (self.ty(et).ok()?, self.ty(acc_ty).ok()?);
        let accs: Vec<String> = elementos.iter().map(|_| self.fresh()).collect();
        let c = self.fresh();
        let fuera = std::mem::take(&mut self.lines);
        guardas.push(format!("((ulong)({ev})) > ((ulong)({sv}))"));
        self.depth += 1;
        let (mut bucles, mut tipo) = (Vec::new(), "ulong");
        for u in if partes.u > 1 { vec![partes.u, 1] } else { vec![1] } {
            let vistos = self.vistos.clone();
            self.spec = Some(Spec::new(self.next));
            self.sin_cota = false;
            // El bloque que falte al final es de la parte que se queda en él.
            let paso = if u == partes.u { partes.paso() } else { 1 };
            let (ct, n) = self.contador(ev);
            tipo = ct;
            let cabe = if u > 1 { format!(" && ({ct})({ev}) - {c} >= {u}{n}") } else { String::new() };
            self.push(format!("for (; {c} < ({ct})({ev}){cabe}; {c} += {paso}{n}) {{"));
            self.depth += 1;
            let ds: Vec<String> = (0..u).map(|_| self.fresh()).collect();
            for (i, d) in ds.iter().enumerate() {
                self.push(format!("const {it} {d} = ({it})({c} + {i}{n});"));
                if let (Some((lo, _)), Some((_, eh))) = (self.cota(sv, et), self.cota(ev, et)) {
                    self.guarda(format!("{eh} >= 1ul"));
                    self.pon_cota(d, lo, format!("({eh} - 1ul)"));
                    self.pon_resto(d, format!("((ulong)({sv}) + {i}ul)"), u64::from(u));
                }
                if i > 0 && let Some(sp) = self.spec.as_mut() {
                    sp.sumas.insert(d.clone(), (ds[0].clone(), i as u64));
                }
            }
            for (el, acc) in elementos.iter().zip(&accs) {
                for d in &ds {
                    self.locals.clone_from(&el.locals);
                    self.locals.insert(kv.to_string(), (d.clone(), et.clone()));
                    let ys = self.body(fb, &[Some(acc_ty.clone())]).ok()?;
                    let [(y, yt)] = ys.as_slice() else { return None };
                    if self.ty(yt).ok()? != at {
                        return None;
                    }
                    let suma = self.reduce_step(*op, acc_ty, acc, y).ok()?;
                    self.push(format!("{acc} = {suma};"));
                }
            }
            self.depth -= 1;
            self.push("}");
            let spec = self.spec.take()?;
            let bucle = std::mem::take(&mut self.lines);
            self.vistos = vistos;
            if self.sin_cota || spec.accesos == 0 {
                return None;
            }
            bucles.push((if cuda() { lecturas_de_4(&bucle, &spec) } else { None }, bucle));
            for g in spec.guardas {
                if !guardas.contains(&g) {
                    guardas.push(g);
                }
            }
        }
        self.depth -= 1;
        self.lines = fuera;
        // Con sumas entre hilos entran los 32 o ninguno.
        let mut cond = guardas.join(" && ");
        if partes.s > 1 {
            let (todos, o) = (self.fresh(), self.fresh());
            self.push(format!("uint {todos} = ({cond}) ? 1u : 0u;"));
            self.push(format!("for (uint {o} = 16u; {o} > 0u; {o} >>= 1u) {todos} &= osir_shfl_xor({todos}, {o});"));
            cond = format!("{todos} != 0u");
        }
        self.push(format!("if ({cond}) {{"));
        self.depth += 1;
        let primero = if partes.s > 1 { reduce_identity(*op, acc_ty, &at).ok()? } else { iv.to_string() };
        for a in &accs {
            self.push(format!("{at} {a} = {primero};"));
        }
        self.push(format!("{tipo} {c} = {};", partes.primera(sv, &format!("osir_lane % {}u", partes.s))));
        for (de_4, bucle) in bucles {
            let Some((lineas, alineado)) = de_4 else {
                self.lines.extend(bucle);
                continue;
            };
            self.push(format!("if ({alineado}) {{"));
            self.lines.extend(lineas);
            self.push("} else {");
            self.lines.extend(bucle);
            self.push("}");
        }
        if partes.s > 1 {
            let o = self.fresh();
            self.push(format!("for (uint {o} = 1u; {o} < {}u; {o} <<= 1u) {{", partes.s));
            self.depth += 1;
            for a in &accs {
                let suma = self.reduce_step(*op, acc_ty, a, &format!("osir_shfl_xor({a}, {o})")).ok()?;
                self.push(format!("{a} = {suma};"));
            }
            self.depth -= 1;
            self.push("}");
            for a in &accs {
                let suma = self.reduce_step(*op, acc_ty, iv, a).ok()?;
                self.push(format!("{a} = {suma};"));
            }
        }
        Some(accs)
    }
}

/// Filas por hilo y columnas por grupo en [`FnLowerer::filas_sin_bucles`].
const SIN_BUCLES_FILAS: u32 = 16;
const SIN_BUCLES_HILOS: u32 = 256;

/// Un `par_for` sin bucles internos cuyos elementos `e = t·n + o` comparten varias lecturas
/// que solo dependen de la columna `o` y leen varias posiciones dependientes de la fila `t`.
struct FormaSinBucles {
    n: Expr,
    t: (String, TypeExpr),
    o: (String, TypeExpr),
    solo_o: Vec<NodeId>,
    con_t: Vec<NodeId>,
    prelecturas: Vec<(String, Expr)>,
    usa_idx: bool,
}

/// Comprueba que una función auxiliar llamada desde un `par_for` sin bucles sea pura y sin bucles ni efectos.
fn funcion_pura_sin_bucles(m: &Module, nombre: &str, vistas: &mut HashSet<String>) -> bool {
    if !vistas.insert(nombre.to_string()) {
        return true;
    }
    let Some(f) = m.find_function(nombre) else { return false };
    fn region_ok(m: &Module, r: RegionId, vistas: &mut HashSet<String>) -> bool {
        for &nid in &m.region(r).nodes {
            let k = &m.node(nid).kind;
            match k {
                NodeKind::Const { .. }
                | NodeKind::Cast { .. }
                | NodeKind::PrimOp { .. }
                | NodeKind::FieldGet { .. }
                | NodeKind::SliceLen { .. } => {}
                NodeKind::Call { callee, .. } => {
                    if !funcion_pura_sin_bucles(m, callee, vistas) {
                        return false;
                    }
                }
                NodeKind::Gamma { then_region, else_region, .. } => {
                    if !region_ok(m, *then_region, vistas) || !region_ok(m, *else_region, vistas) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }
    region_ok(m, f.body, vistas)
}

/// Recoge lecturas de slices en `e` (de dentro hacia fuera) para contar las de solo-columna y
/// las que dependen de la fila, y anotar las de solo-columna que viven dentro de un nodo dependiente de `t`.
fn recoge_lecturas_sin_bucles(
    e: &Expr,
    dep: &HashMap<String, Dep>,
    lecturas_o: &mut usize,
    lecturas_t: &mut usize,
    prelecturas: &mut Vec<(String, Expr)>,
    en_con_t: bool,
) {
    match e {
        Expr::Index(base, idx) => {
            recoge_lecturas_sin_bucles(base, dep, lecturas_o, lecturas_t, prelecturas, en_con_t);
            recoge_lecturas_sin_bucles(idx, dep, lecturas_o, lecturas_t, prelecturas, en_con_t);
            let di = dep_expr(idx, dep);
            if di.de & DE_T != 0 {
                *lecturas_t += 1;
            } else {
                if di.de & DE_O != 0 {
                    *lecturas_o += 1;
                }
                if en_con_t
                    && let Expr::Var(sname) = base.as_ref()
                    && !prelecturas.iter().any(|(s, x)| s == sname && x == idx.as_ref())
                {
                    prelecturas.push((sname.clone(), (**idx).clone()));
                }
            }
        }
        Expr::Field(base, _) => recoge_lecturas_sin_bucles(base, dep, lecturas_o, lecturas_t, prelecturas, en_con_t),
        _ => {}
    }
}

/// Reconoce un `par_for` sin bucles ni ramas de nivel superior con `t = e / n`, `o = e % n`
/// (o `e - t·n`), al menos dos lecturas que solo dependen de `o` y al menos dos que dependen de `t`.
fn analiza_sin_bucles(m: &Module, body: RegionId, idx_var: &str) -> Option<FormaSinBucles> {
    let reg = m.region(body);
    let dentro: HashSet<&String> = reg.nodes.iter().flat_map(|n| &m.node(*n).bindings).collect();
    let mut dep = HashMap::from([(idx_var.to_string(), Dep::de(DE_T | DE_O))]);
    let mut es_e = HashSet::from([idx_var.to_string()]);
    let mut tn = HashSet::<String>::new();
    let mut prescindibles = HashSet::<NodeId>::new();
    let (mut n, mut t, mut o) = (None::<Expr>, None::<(String, TypeExpr)>, None::<(String, TypeExpr)>);
    let (mut solo_o, mut con_t) = (Vec::<NodeId>::new(), Vec::<NodeId>::new());
    let (mut lecturas_o, mut lecturas_t) = (0usize, 0usize);
    let mut prelecturas = Vec::<(String, Expr)>::new();
    let var_en = |e: &Expr, s: &HashSet<String>| matches!(e, Expr::Var(v) if s.contains(v));
    let de_fuera = |e: &Expr| match e {
        Expr::Var(v) => !dentro.contains(v) && v != idx_var,
        Expr::Lit(Literal::UInt(_), _) => true,
        _ => false,
    };
    let es_entero_u32_u64 = |ty: &TypeExpr| {
        matches!(ty, TypeExpr::Int { signed: false, width: IntWidth::W32 | IntWidth::W64, .. })
    };
    let mut vistas_fn = HashSet::new();
    for &nid in &reg.nodes {
        let node = m.node(nid);
        let [b] = node.bindings.as_slice() else { return None };
        let args: Vec<&Expr> = match &node.kind {
            NodeKind::Call { callee, args, .. } => {
                if !funcion_pura_sin_bucles(m, callee, &mut vistas_fn) {
                    return None;
                }
                args.iter().collect()
            }
            k => operandos(k)?,
        };
        let mut d = args.iter().fold(Dep::default(), |acc, a| acc.mas(dep_expr(a, &dep)));
        let mut dado = false;
        match &node.kind {
            NodeKind::Cast { target_ty: TypeExpr::Int { signed: false, width, sem }, value } if var_en(value, &es_e) => {
                if int_bits(*width) < 32 {
                    return None;
                }
                es_e.insert(b.clone());
                if *sem == IntSem::Wrap {
                    prescindibles.insert(nid);
                }
            }
            NodeKind::PrimOp { name, sem, args } if args.len() == 2 => {
                let (ty, op) = name.split_once('.')?;
                let es_n = |e: &Expr| n.as_ref().is_none_or(|n| n == e) && de_fuera(e);
                let es_t = |e: &Expr| matches!((e, &t), (Expr::Var(v), Some((tv, _))) if v == tv);
                match op {
                    "div" if t.is_none() && var_en(&args[0], &es_e) && es_n(&args[1]) => {
                        let ty_e = prefix_type(ty)?;
                        if !es_entero_u32_u64(&ty_e) {
                            return None;
                        }
                        n = Some(args[1].clone());
                        t = Some((b.clone(), ty_e));
                        (d, dado) = (Dep::de(DE_T), true);
                    }
                    "rem" if o.is_none() && var_en(&args[0], &es_e) && es_n(&args[1]) => {
                        let ty_e = prefix_type(ty)?;
                        if !es_entero_u32_u64(&ty_e) {
                            return None;
                        }
                        n = Some(args[1].clone());
                        o = Some((b.clone(), ty_e));
                        (d, dado) = (Dep::de(DE_O), true);
                    }
                    "mul" if n.is_some() => {
                        if es_t(&args[0]) && es_n(&args[1]) || es_t(&args[1]) && es_n(&args[0]) {
                            tn.insert(b.clone());
                            if matches!(sem, None | Some(OpSem::Int(IntSem::Wrap))) {
                                prescindibles.insert(nid);
                            }
                        }
                    }
                    "sub" if o.is_none() && var_en(&args[0], &es_e) && var_en(&args[1], &tn) => {
                        let ty_e = prefix_type(ty)?;
                        if !es_entero_u32_u64(&ty_e) {
                            return None;
                        }
                        o = Some((b.clone(), ty_e));
                        (d, dado) = (Dep::de(DE_O), true);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        dep.insert(b.clone(), d.clone());
        if !dado {
            let en_con_t = d.de & DE_T != 0;
            for a in &args {
                recoge_lecturas_sin_bucles(a, &dep, &mut lecturas_o, &mut lecturas_t, &mut prelecturas, en_con_t);
            }
            if en_con_t {
                con_t.push(nid);
            } else {
                solo_o.push(nid);
            }
        }
    }
    for e in terminator_exprs(&reg.term) {
        recoge_lecturas_sin_bucles(e, &dep, &mut lecturas_o, &mut lecturas_t, &mut prelecturas, true);
    }
    let (n, t, o) = (n?, t?, o?);
    if lecturas_o < 3 || lecturas_t < 3 || prelecturas.len() > 32 {
        return None;
    }
    // Omite los cast/mul auxiliares de `e -> (t, o)` (`wrap`, sin trampas) que ya nadie lee.
    let mut vivos = HashSet::<String>::new();
    let marca_expr = |e: &Expr, vivos: &mut HashSet<String>| {
        fn rec(e: &Expr, vivos: &mut HashSet<String>) {
            match e {
                Expr::Var(v) => {
                    vivos.insert(v.clone());
                }
                Expr::Index(b, i) => {
                    rec(b, vivos);
                    rec(i, vivos);
                }
                Expr::Field(b, _) => rec(b, vivos),
                Expr::Lit(..) => {}
            }
        }
        rec(e, vivos);
    };
    for e in terminator_exprs(&reg.term) {
        marca_expr(e, &mut vivos);
    }
    for (_, idx_e) in &prelecturas {
        marca_expr(idx_e, &mut vivos);
    }
    let mut con_t_vivo = Vec::with_capacity(con_t.len());
    for &nid in con_t.iter().rev() {
        let node = m.node(nid);
        let b = &node.bindings[0];
        if prescindibles.contains(&nid) && !vivos.contains(b) {
            continue;
        }
        con_t_vivo.push(nid);
        for_each_expr_in_kind(&node.kind, &mut |e| marca_expr(e, &mut vivos));
    }
    con_t_vivo.reverse();
    let usa_idx = vivos.contains(idx_var);
    Some(FormaSinBucles { n, t, o, solo_o, con_t: con_t_vivo, prelecturas, usa_idx })
}

impl FnLowerer<'_> {
    /// Tesela en 2D un `par_for` sin bucles en Metal: cada grupo de 256 hilos lleva 256 columnas y
    /// 16 filas seguidas. Lo que solo depende de la columna (pesos, desplazamientos) se carga una vez
    /// por cada 16 filas, las comprobaciones de límites del bucle de filas se sacan fuera mediante
    /// `Spec`, y la ventana de filas consecutivas permanece en caché L1 / registros.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn filas_sin_bucles(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<(String, MetalKernel, bool, bool)> {
        let f = analiza_sin_bucles(self.m, body, idx_var)?;
        let u64t = TypeExpr::u64_wrap();
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.mira_entradas = region_usa_mira_entradas(self.m, body);
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        let hints = [Some(out_ty.clone())];

        const CORTE_1: &str = "// osir-sb-1";
        const CORTE_2: &str = "// osir-sb-2";
        const CORTE_3: &str = "// osir-sb-3";

        // 1. Cuerpo elemento a elemento para tramos que no caben en 32 bits o parten filas.
        k.locals.insert(idx_var.to_string(), ("idx".into(), u64t.clone()));
        let ys = k.body(body, &hints).ok()?;
        let [(y, yt)] = ys.as_slice() else { return None };
        if k.lanes || k.ty(yt).ok()? != tout || !k.atomic_slices.is_empty() {
            return None;
        }
        k.push(format!("out_buf[gid] = {y};"));
        k.push(CORTE_1);

        // 2. Cálculos y lecturas que solo dependen de la columna `osir_o` (una vez cada 16 filas).
        k.locals.clear();
        let (n_msl, _) = k.expr(&f.n, Some(&u64t)).ok()?;
        k.depth = 3;
        let (o_name, o_ty) = &f.o;
        let oc = k.ty(o_ty).ok()?;
        let ov = if oc == "ulong" {
            "osir_o".to_string()
        } else {
            k.tmp(&oc, format!("static_cast<{oc}>(osir_o)"))
        };
        k.locals.insert(o_name.clone(), (ov, o_ty.clone()));
        k.nodos(body, &f.solo_o).ok()?;
        for (sname, idx_expr) in &f.prelecturas {
            let (iv, _) = k.expr(idx_expr, Some(&u64t)).ok()?;
            if !k.preleidos.contains_key(&(sname.clone(), iv.clone())) {
                let val = k
                    .expr(&Expr::Index(Box::new(Expr::Var(sname.clone())), Box::new(idx_expr.clone())), None)
                    .ok()?;
                k.preleidos.insert((sname.clone(), iv), val);
            }
        }
        let base_locals = k.locals.clone();
        k.push(CORTE_2);

        // 3. Cuerpo por fila (versión rápida con `Spec`: sin comprobaciones de límites dentro).
        k.depth = 5;
        k.locals.clone_from(&base_locals);
        k.spec = Some(Spec::new(k.next));
        k.sin_cota = false;
        k.pon_cota("osir_t", "osir_t0".into(), "osir_t1".into());
        if f.usa_idx {
            let e = k.tmp("ulong", "osir_t * osir_n + osir_o");
            k.pon_cota(&e, "osir_ini".into(), "(osir_fin - 1ul)".into());
            k.locals.insert(idx_var.to_string(), (e, u64t.clone()));
        }
        let (t_name, t_ty) = &f.t;
        let tc = k.ty(t_ty).ok()?;
        let tv = if tc == "ulong" {
            "osir_t".to_string()
        } else {
            let v = k.tmp(&tc, format!("static_cast<{tc}>(osir_t)"));
            k.pon_cota(&v, "osir_t0".into(), "osir_t1".into());
            v
        };
        k.locals.insert(t_name.clone(), (tv, t_ty.clone()));
        k.nodos(body, &f.con_t).ok()?;
        let ys_fast = k.salida(body, &hints).ok()?;
        let [(yf, yft)] = ys_fast.as_slice() else { return None };
        if k.ty(yft).ok()? != tout {
            return None;
        }
        k.push(format!("out_buf[(uint)(osir_t * osir_n + osir_o - osir_ini)] = {yf};"));
        let spec = k.spec.take()?;
        if k.sin_cota || spec.accesos == 0 {
            return None;
        }
        let mut guardas = Vec::new();
        for g in spec.guardas {
            if !guardas.contains(&g) {
                guardas.push(g);
            }
        }
        if guardas.is_empty() {
            return None;
        }
        k.push(CORTE_3);

        // 4. Cuerpo por fila (versión con comprobaciones de límites si falla alguna guarda).
        k.depth = 5;
        k.locals.clone_from(&base_locals);
        if f.usa_idx {
            let e = k.tmp("ulong", "osir_t * osir_n + osir_o");
            k.locals.insert(idx_var.to_string(), (e, u64t.clone()));
        }
        let tv_slow = if tc == "ulong" {
            "osir_t".to_string()
        } else {
            k.tmp(&tc, format!("static_cast<{tc}>(osir_t)"))
        };
        k.locals.insert(t_name.clone(), (tv_slow, t_ty.clone()));
        k.nodos(body, &f.con_t).ok()?;
        let ys_slow = k.salida(body, &hints).ok()?;
        let [(ys_v, yst)] = ys_slow.as_slice() else { return None };
        if k.ty(yst).ok()? != tout {
            return None;
        }
        k.push(format!("out_buf[(uint)(osir_t * osir_n + osir_o - osir_ini)] = {ys_v};"));

        k.preleidos.clear();
        k.finish();

        let p1 = k.lines.iter().position(|l| l.trim_start() == CORTE_1)?;
        let p2 = k.lines.iter().position(|l| l.trim_start() == CORTE_2)?;
        let p3 = k.lines.iter().position(|l| l.trim_start() == CORTE_3)?;
        let siempre = k.lines[..p1].join("\n");
        let solo_o = k.lines[p1 + 1..p2].join("\n");
        let fast = k.lines[p2 + 1..p3].join("\n");
        let slow = k.lines[p3 + 1..].join("\n");

        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);
        let cuantas = dato(&k, &bufs, &n_msl)?;
        let (sub_decl, mut sub_flag) = k.subn_wrap("\t");
        let usa_bloques = k.mira_entradas && k.subn;
        let mut mira = String::new();
        if usa_bloques {
            mira.push_str("\tuint osir_lo = 0xffffffffu;\n");
            let mut caps: Vec<String> = k.capturas_f32().into_iter().collect();
            caps.sort();
            caps.iter().for_each(|c| mira += &format!("\tosir_lo = min(osir_lo, osir_mag({c}) - 1u);\n"));
            sub_flag.insert_str(0, "\tsub = sub | uint(osir_lo < 0x007fffffu);\n");
        }
        let hilos: u32 = match &f.n {
            Expr::Lit(Literal::UInt(c), _) if *c <= 64 => 64,
            Expr::Lit(Literal::UInt(c), _) if *c <= 128 => 128,
            _ => SIN_BUCLES_HILOS,
        };
        let min_cols: u64 = u64::from((hilos / 2).max(32));
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let fname = self.func.name.clone();
        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Generic Metal kernel lowered from RVSDG `par_for` in `{fname}`, por teselas de filas\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {tout}* __restrict__ out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]]) {{\n\
             \t// osir-grupo {hilos} {hilos} {SIN_BUCLES_FILAS} {cuantas}: hilos de cada grupo, columnas y filas por tesela\n\
             {sub_decl}{mira}\
             \tconst uint osir_lid = osir_tid % {hilos}u;\n\
             \tconst ulong osir_ini = {base};\n\
             \tconst ulong osir_fin = osir_ini + (ulong)n;\n\
             \tconst ulong osir_n = (ulong)({n_msl});\n\
             \tbool osir_ok = n != 0u && osir_n != 0ul && osir_n <= 4294967295ul && osir_fin <= 4294967295ul;\n\
             \tconst ulong osir_ta = osir_ok ? (ulong)((uint)osir_ini / (uint)osir_n) : 0ul;\n\
             \tconst ulong osir_tb = osir_ok ? (ulong)((uint)(osir_fin - 1ul) / (uint)osir_n) : 0ul;\n\
             \tconst bool osir_una = osir_ta == osir_tb;\n\
             \tosir_ok = osir_ok && (osir_una || (osir_ini == osir_ta * osir_n && osir_fin == (osir_tb + 1ul) * osir_n));\n\
             \tconst ulong osir_oa = osir_una ? osir_ini - osir_ta * osir_n : 0ul;\n\
             \tconst ulong osir_ob = osir_una ? osir_fin - osir_ta * osir_n : osir_n;\n\
             \tosir_ok = osir_ok && (osir_ob - osir_oa >= {min_cols}ul);\n\
             \tif (osir_ok) {{\n\
             \t\tconst ulong osir_no = (osir_ob - osir_oa + {mas_h}ul) / {hilos}ul;\n\
             \t\tconst ulong osir_nt = (osir_tb - osir_ta + {SIN_BUCLES_FILAS}ul) / {SIN_BUCLES_FILAS}ul;\n\
             \t\tconst ulong osir_fin_k = osir_no * osir_nt;\n\
             \t\tconst ulong osir_salto = (ulong)((osir_hilos + {mas_h}u) / {hilos}u);\n\
             \t\tfor (ulong osir_k = (ulong)(osir_tid / {hilos}u); osir_k < osir_fin_k; osir_k += osir_salto) {{\n\
             \t\t\tconst ulong osir_o = osir_oa + (ulong)((uint)osir_k % (uint)osir_no) * {hilos}ul + (ulong)osir_lid;\n\
             \t\t\tconst ulong osir_t0 = osir_ta + (ulong)((uint)osir_k / (uint)osir_no) * {SIN_BUCLES_FILAS}ul;\n\
             \t\t\tif (osir_o < osir_ob && osir_t0 <= osir_tb) {{\n\
             \t\t\t\tconst ulong osir_t1 = osir_t0 + {mas_f}ul <= osir_tb ? osir_t0 + {mas_f}ul : osir_tb;\n\
             {solo_o}\n\
             \t\t\t\tif ({guardas}) {{\n\
             \t\t\t\t\t#pragma clang loop unroll(disable)\n\
             \t\t\t\t\tfor (ulong osir_t = osir_t0; osir_t <= osir_t1; ++osir_t) {{\n\
             {fast}\n\
             \t\t\t\t\t}}\n\
             \t\t\t\t}} else {{\n\
             \t\t\t\t\tfor (ulong osir_t = osir_t0; osir_t <= osir_t1; ++osir_t) {{\n\
             {slow}\n\
             \t\t\t\t\t}}\n\
             \t\t\t\t}}\n\
             \t\t\t}}\n\
             \t\t}}\n\
             \t}} else {{\n\
             \t\tfor (ulong osir_k = (ulong)osir_tid; osir_k < (ulong)n; osir_k += (ulong)osir_hilos) {{\n\
             \t\t\tconst uint gid = (uint)osir_k;\n\
             \t\t\tconst ulong idx = osir_ini + (ulong)gid;\n\
             \t\t\t(void)idx;\n\
             \t\t\t{{\n{siempre}\n\t\t\t}}\n\
             \t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            desc = describe(&bufs),
            mas_h = hilos - 1,
            mas_f = SIN_BUCLES_FILAS - 1,
            guardas = guardas.join(" && "),
        );
        let kernel = MetalKernel {
            function: fname,
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 1,
            tile: 0,
        };
        Some((text, kernel, k.subn, usa_bloques))
    }

    /// Agrupa de cuatro en cuatro elementos consecutivos un `par_for` sin bucles ni ramas en Metal:
    /// amortiza una división de fila `e / n` entre 4 elementos, saca fuera las comprobaciones de
    /// límites mediante `Spec` y deja cargas y escrituras seguidas vectorizables (`float4`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn par_for_por_cuatro(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<(String, MetalKernel, bool, bool)> {
        let f = analiza_por_cuatro(self.m, body, idx_var)?;
        let u64t = TypeExpr::u64_wrap();
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.mira_entradas = region_usa_mira_entradas(self.m, body);
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        let hints = [Some(out_ty.clone())];

        const CORTE_1: &str = "// osir-c4-1";
        const CORTE_2: &str = "// osir-c4-2";
        const CORTE_3: &str = "// osir-c4-3";

        // 1. Cuerpo elemento a elemento (tramos cortos < 256 o colas/fronteras de fila).
        k.locals.insert(idx_var.to_string(), ("idx".into(), u64t.clone()));
        let ys = k.body(body, &hints).ok()?;
        let [(y, yt)] = ys.as_slice() else { return None };
        if k.lanes || k.ty(yt).ok()? != tout || !k.atomic_slices.is_empty() {
            return None;
        }
        k.push(format!("out_buf[gid] = {y};"));
        k.push(CORTE_1);

        // 2. Cálculos que solo dependen de la fila `osir_t` (una vez cada 4 elementos).
        k.locals.clear();
        let n_msl = match &f.div {
            Some(d) => Some(k.expr(&d.n, Some(&u64t)).ok()?.0),
            None => None,
        };
        k.depth = 3;
        if let Some(d) = &f.div {
            let tc = k.ty(&d.t.1).ok()?;
            let tv = if tc == "ulong" {
                "osir_t".to_string()
            } else {
                k.tmp(&tc, format!("static_cast<{tc}>(osir_t)"))
            };
            k.locals.insert(d.t.0.clone(), (tv, d.t.1.clone()));
        }
        k.nodos(body, &f.solo_t).ok()?;
        let base_locals = k.locals.clone();
        k.push(CORTE_2);

        // 3. Bucle de 4 elementos sin comprobaciones de límites (`Spec`).
        k.depth = 5;
        k.locals.clone_from(&base_locals);
        k.spec = Some(Spec::new(k.next));
        k.sin_cota = false;
        k.pon_cota("osir_e", "osir_e0".into(), "(osir_e0 + 3ul)".into());
        k.locals.insert(idx_var.to_string(), ("osir_e".into(), u64t.clone()));
        if let Some(d) = &f.div
            && let Some((o_name, o_ty)) = &d.o
        {
            let oc = k.ty(o_ty).ok()?;
            let ov = if oc == "ulong" {
                "osir_o".to_string()
            } else {
                let v = k.tmp(&oc, format!("static_cast<{oc}>(osir_o)"));
                k.pon_cota(&v, "osir_o0".into(), "(osir_o0 + 3ul)".into());
                v
            };
            k.pon_cota("osir_o", "osir_o0".into(), "(osir_o0 + 3ul)".into());
            k.locals.insert(o_name.clone(), (ov, o_ty.clone()));
        }
        k.nodos(body, &f.con_k).ok()?;
        let ys_fast = k.salida(body, &hints).ok()?;
        let [(yf, yft)] = ys_fast.as_slice() else { return None };
        if k.ty(yft).ok()? != tout {
            return None;
        }
        k.push(format!("out_buf[(uint)osir_g0 + osir_j] = {yf};"));
        let spec = k.spec.take()?;
        if k.sin_cota || spec.accesos == 0 {
            return None;
        }
        let mut guardas = Vec::new();
        for g in spec.guardas {
            if !guardas.contains(&g) {
                guardas.push(g);
            }
        }
        if guardas.is_empty() {
            return None;
        }
        k.push(CORTE_3);

        // 4. Bucle de 4 elementos con comprobaciones (si falla alguna guarda de `Spec`).
        k.depth = 5;
        k.locals.clone_from(&base_locals);
        k.locals.insert(idx_var.to_string(), ("osir_e".into(), u64t.clone()));
        if let Some(d) = &f.div
            && let Some((o_name, o_ty)) = &d.o
        {
            let oc = k.ty(o_ty).ok()?;
            let ov = if oc == "ulong" {
                "osir_o".to_string()
            } else {
                k.tmp(&oc, format!("static_cast<{oc}>(osir_o)"))
            };
            k.locals.insert(o_name.clone(), (ov, o_ty.clone()));
        }
        k.nodos(body, &f.con_k).ok()?;
        let ys_slow = k.salida(body, &hints).ok()?;
        let [(ys_v, yst)] = ys_slow.as_slice() else { return None };
        if k.ty(yst).ok()? != tout {
            return None;
        }
        k.push(format!("out_buf[(uint)osir_g0 + osir_j] = {ys_v};"));

        k.finish();

        let p1 = k.lines.iter().position(|l| l.trim_start() == CORTE_1)?;
        let p2 = k.lines.iter().position(|l| l.trim_start() == CORTE_2)?;
        let p3 = k.lines.iter().position(|l| l.trim_start() == CORTE_3)?;
        let siempre = k.lines[..p1].join("\n");
        let solo_t = k.lines[p1 + 1..p2].join("\n");
        let fast = k.lines[p2 + 1..p3].join("\n");
        let slow = k.lines[p3 + 1..].join("\n");

        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);
        let (sub_decl, mut sub_flag) = k.subn_wrap("\t");
        let usa_bloques = k.mira_entradas && k.subn;
        let mut mira = String::new();
        if usa_bloques {
            mira.push_str("\tuint osir_lo = 0xffffffffu;\n");
            let mut caps: Vec<String> = k.capturas_f32().into_iter().collect();
            caps.sort();
            caps.iter().for_each(|c| mira += &format!("\tosir_lo = min(osir_lo, osir_mag({c}) - 1u);\n"));
            sub_flag.insert_str(0, "\tsub = sub | uint(osir_lo < 0x007fffffu);\n");
        }
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let fname = self.func.name.clone();
        let (n_decl, misma_cond, fila_vars, o_decl) = match (&f.div, &n_msl) {
            (Some(d), Some(nm)) => (
                format!("\tconst ulong osir_n = (ulong)({nm});\n"),
                "osir_g0 + 3ul < (ulong)n && osir_n != 0ul && osir_n <= 4294967295ul && osir_e0 <= 4294967292ul && ((ulong)((uint)osir_e0 % (uint)osir_n) + 3ul < osir_n)",
                "\t\t\t\tconst ulong osir_t = (ulong)((uint)osir_e0 / (uint)osir_n);\n\
                 \t\t\t\tconst ulong osir_o0 = osir_e0 - osir_t * osir_n;\n\
                 \t\t\t\t(void)osir_o0;\n",
                if d.o.is_some() { "\t\t\t\t\t\tconst ulong osir_o = osir_o0 + (ulong)osir_j;\n" } else { "" },
            ),
            _ => (
                String::new(),
                "osir_g0 + 3ul < (ulong)n && osir_e0 <= 18446744073709551612ul",
                "",
                "",
            ),
        };
        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Generic Metal kernel lowered from RVSDG `par_for` in `{fname}`, de cuatro en cuatro\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {tout}* __restrict__ out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]]) {{\n\
             \t// osir-grupo 64 256 1 0: hilos de cada grupo, elementos por grupo\n\
             {sub_decl}{mira}\
             \tconst ulong osir_ini = {base};\n\
             {n_decl}\
             \tif (n < 256u) {{\n\
             \t\tfor (ulong osir_k = (ulong)osir_tid; osir_k < (ulong)n; osir_k += (ulong)osir_hilos) {{\n\
             \t\t\tconst uint gid = (uint)osir_k;\n\
             \t\t\tconst ulong idx = osir_ini + (ulong)gid;\n\
             \t\t\t(void)idx;\n\
             \t\t\t{{\n{siempre}\n\t\t\t}}\n\
             \t\t}}\n\
             \t}} else {{\n\
             \t\tfor (ulong osir_g0 = (ulong)osir_tid * 4ul; osir_g0 < (ulong)n; osir_g0 += (ulong)osir_hilos * 4ul) {{\n\
             \t\t\tconst ulong osir_e0 = osir_ini + osir_g0;\n\
             \t\t\tif ({misma_cond}) {{\n\
             {fila_vars}{solo_t}\n\
             \t\t\t\tif ({guardas}) {{\n\
             \t\t\t\t\t#pragma clang loop unroll(full)\n\
             \t\t\t\t\tfor (uint osir_j = 0u; osir_j < 4u; ++osir_j) {{\n\
             \t\t\t\t\t\tconst ulong osir_e = osir_e0 + (ulong)osir_j;\n\
             \t\t\t\t\t\t(void)osir_e;\n\
             {o_decl}{fast}\n\
             \t\t\t\t\t}}\n\
             \t\t\t\t}} else {{\n\
             \t\t\t\t\tfor (uint osir_j = 0u; osir_j < 4u; ++osir_j) {{\n\
             \t\t\t\t\t\tconst ulong osir_e = osir_e0 + (ulong)osir_j;\n\
             \t\t\t\t\t\t(void)osir_e;\n\
             {o_decl}{slow}\n\
             \t\t\t\t\t}}\n\
             \t\t\t\t}}\n\
             \t\t\t}} else {{\n\
             \t\t\t\tfor (uint osir_j = 0u; osir_j < 4u && osir_g0 + (ulong)osir_j < (ulong)n; ++osir_j) {{\n\
             \t\t\t\t\tconst uint gid = (uint)osir_g0 + osir_j;\n\
             \t\t\t\t\tconst ulong idx = osir_ini + (ulong)gid;\n\
             \t\t\t\t\t(void)idx;\n\
             \t\t\t\t\t{{\n{siempre}\n\t\t\t\t\t}}\n\
             \t\t\t\t}}\n\
             \t\t\t}}\n\
             \t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            desc = describe(&bufs),
            guardas = guardas.join(" && "),
        );
        let kernel = MetalKernel {
            function: fname,
            name: name.to_string(),
            node: nid,
            kind: MetalKernelKind::For,
            threads: threads.clone(),
            buffers: bufs,
            lanes: 1,
            tile: 0,
        };
        Some((text, kernel, k.subn, usa_bloques))
    }
}

struct DivPorCuatro {
    n: Expr,
    t: (String, TypeExpr),
    o: Option<(String, TypeExpr)>,
}

struct FormaPorCuatro {
    div: Option<DivPorCuatro>,
    solo_t: Vec<NodeId>,
    con_k: Vec<NodeId>,
}

fn cuenta_lecturas_expr(e: &Expr, lecturas: &mut usize) {
    match e {
        Expr::Index(b, i) => {
            *lecturas += 1;
            cuenta_lecturas_expr(b, lecturas);
            cuenta_lecturas_expr(i, lecturas);
        }
        Expr::Field(b, _) => cuenta_lecturas_expr(b, lecturas),
        _ => {}
    }
}

/// Límite de nodos y lecturas para desenrollar 4× un `par_for` sin disparar registros ni compilación JIT.
const MAX_NODOS_POR_CUATRO: usize = 96;
const MAX_LECTURAS_POR_CUATRO: usize = 24;

/// Reconoce un `par_for` sin bucles ni ramas que lee al menos un slice, separando si existe
/// la división de fila `t = e / n` (y resto `o = e % n` o `e - t·n`) y los nodos que solo
/// dependen de `t` para evaluarlos una vez cada 4 elementos consecutivos.
fn analiza_por_cuatro(m: &Module, body: RegionId, idx_var: &str) -> Option<FormaPorCuatro> {
    let reg = m.region(body);
    if reg.nodes.len() > MAX_NODOS_POR_CUATRO {
        return None;
    }
    let dentro: HashSet<&String> = reg.nodes.iter().flat_map(|n| &m.node(*n).bindings).collect();
    let mut dep = HashMap::from([(idx_var.to_string(), Dep::de(DE_O))]);
    let mut es_e = HashSet::from([idx_var.to_string()]);
    let mut tn = HashSet::<String>::new();
    let (mut n, mut t, mut o) = (None::<Expr>, None::<(String, TypeExpr)>, None::<(String, TypeExpr)>);
    let (mut solo_t, mut con_k) = (Vec::<NodeId>::new(), Vec::<NodeId>::new());
    let mut lecturas = 0usize;
    let var_en = |e: &Expr, s: &HashSet<String>| matches!(e, Expr::Var(v) if s.contains(v));
    let de_fuera = |e: &Expr| match e {
        Expr::Var(v) => !dentro.contains(v) && v != idx_var,
        Expr::Lit(Literal::UInt(_), _) => true,
        _ => false,
    };
    let es_entero_u32_u64 = |ty: &TypeExpr| {
        matches!(ty, TypeExpr::Int { signed: false, width: IntWidth::W32 | IntWidth::W64, .. })
    };
    let mut vistas_fn = HashSet::new();
    for &nid in &reg.nodes {
        let node = m.node(nid);
        let [b] = node.bindings.as_slice() else { return None };
        let args: Vec<&Expr> = match &node.kind {
            NodeKind::Call { callee, args, .. } => {
                if !funcion_pura_sin_bucles(m, callee, &mut vistas_fn) {
                    return None;
                }
                args.iter().collect()
            }
            k => operandos(k)?,
        };
        let mut d = args.iter().fold(Dep::default(), |acc, a| acc.mas(dep_expr(a, &dep)));
        let mut dado = false;
        match &node.kind {
            NodeKind::Cast { target_ty: TypeExpr::Int { signed: false, width, .. }, value } if var_en(value, &es_e) => {
                if int_bits(*width) < 32 {
                    return None;
                }
                es_e.insert(b.clone());
            }
            NodeKind::PrimOp { name, args, .. } if args.len() == 2 => {
                let (ty, op) = name.split_once('.')?;
                let es_n = |e: &Expr| n.as_ref().is_none_or(|n| n == e) && de_fuera(e);
                let es_t = |e: &Expr| matches!((e, &t), (Expr::Var(v), Some((tv, _))) if v == tv);
                match op {
                    "div" if t.is_none() && var_en(&args[0], &es_e) && es_n(&args[1]) => {
                        let ty_e = prefix_type(ty)?;
                        if !es_entero_u32_u64(&ty_e) {
                            return None;
                        }
                        n = Some(args[1].clone());
                        t = Some((b.clone(), ty_e));
                        (d, dado) = (Dep::de(DE_T), true);
                    }
                    "rem" if o.is_none() && t.is_some() && var_en(&args[0], &es_e) && es_n(&args[1]) => {
                        let ty_e = prefix_type(ty)?;
                        if !es_entero_u32_u64(&ty_e) {
                            return None;
                        }
                        o = Some((b.clone(), ty_e));
                        (d, dado) = (Dep::de(DE_O), true);
                    }
                    "mul" if n.is_some() && (es_t(&args[0]) && es_n(&args[1]) || es_t(&args[1]) && es_n(&args[0])) => {
                        tn.insert(b.clone());
                    }
                    "sub" if o.is_none() && t.is_some() && var_en(&args[0], &es_e) && var_en(&args[1], &tn) => {
                        let ty_e = prefix_type(ty)?;
                        if !es_entero_u32_u64(&ty_e) {
                            return None;
                        }
                        o = Some((b.clone(), ty_e));
                        (d, dado) = (Dep::de(DE_O), true);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        for a in &args {
            cuenta_lecturas_expr(a, &mut lecturas);
        }
        dep.insert(b.clone(), d.clone());
        if !dado {
            // Si `solo_t` lee memoria sin cotas, la comprobación se mantiene antes del bucle de 4.
            if t.is_some() && d.de & DE_O == 0 {
                solo_t.push(nid);
            } else {
                con_k.push(nid);
            }
        }
    }
    for e in terminator_exprs(&reg.term) {
        cuenta_lecturas_expr(e, &mut lecturas);
    }
    if lecturas == 0 || lecturas > MAX_LECTURAS_POR_CUATRO {
        return None;
    }
    let div = match (n, t) {
        (Some(n), Some(t)) => Some(DivPorCuatro { n, t, o }),
        _ => None,
    };
    Some(FormaPorCuatro { div, solo_t, con_k })
}

#[test]
fn dato_acepta_literales_con_cast_y_capturas() {
    let m = osir_core::parser::parse_module("module t v1 fn f() -> () { return () }").unwrap();
    let types = HashMap::new();
    let records = RefCell::new(BTreeSet::new());
    let mut k = KernelBuilder::new(&m, "f", &types, &records);
    k.captures.push(("n".into(), "cap0".into(), TypeExpr::u64_wrap()));
    let bufs = vec![MetalBuffer::Count, MetalBuffer::Capture("n".into())];
    assert_eq!(dato(&k, &bufs, "static_cast<ulong>(1024ul)").as_deref(), Some("1024"));
    assert_eq!(dato(&k, &bufs, "((ulong)(256ul))").as_deref(), Some("256"));
    assert_eq!(dato(&k, &bufs, "64ul").as_deref(), Some("64"));
    assert_eq!(dato(&k, &bufs, "static_cast<uint>(32u)").as_deref(), Some("32"));
    assert_eq!(dato(&k, &bufs, "cap0").as_deref(), Some("@1"));
}

#[test]
fn contract_tensor_con_mma_baja_a_matrices_metal() {
    let src = "module t v1
schedule s { mma(auto) }
tensor p = contract_tensor(specialize(512, 1024), frozen prepare(tile=16))
optimize p using s
";
    let m = osir_core::parser::parse_module(src).unwrap();
    let f = m.find_function("p").unwrap();
    let NodeKind::ParFor { out_slice, idx_var, body, .. } = &m.node(m.region(f.body).nodes[0]).kind else {
        panic!("expected par_for");
    };
    let types: HashMap<String, TypeExpr> = f.params.iter().cloned().collect();
    for forma in matrices::FORMAS {
        let k = ranged_loop(&m, f, LoopKind::For, None, out_slice, idx_var, *body, &types, Hilos::Tesela(forma))
            .expect("contract_tensor con mma(auto) debe bajar a todas las formas Metal");
        assert!(k.src.contains(" 1024:"), "osir-grupo debe llevar el ancho literal 1024:\n{}", &k.src[..k.src.len().min(600)]);
    }
    let mat = ranged_loop(&m, f, LoopKind::For, None, out_slice, idx_var, *body, &types, Hilos::Tesela(matrices::FORMAS[5])).unwrap();
    assert!(mat.src.contains("simdgroup_float8x8"));
}

#[test]
fn filas_sin_bucles_acepta_ancho_literal_64_y_256() {
    let mk = |c: u64| format!(
        "module t v1
fn dw<R0,R1,R2,RY>(x: slice<R0,shr,f32<ieee754>>, w: slice<R1,shr,f32<ieee754>>, b: slice<R2,shr,f32<ieee754>>, y: slice<RY,mut,f32<ieee754>>, fila: u64<wrap>, sy: st<RY>) -> (sy1: st<RY>) where disjoint(R0,RY), disjoint(R1,RY), disjoint(R2,RY) {{
    %s = par_for<RY>(out = (y,sy)) |%e| {{
        %i = u64.div<wrap>(%e,{c}:u64<wrap>)
        %f = u64.mul<wrap>(%i,{c}:u64<wrap>)
        %j = u64.sub<wrap>(%e,%f)
        %p0 = u64.mul<wrap>(%i,{c}:u64<wrap>)
        %p1 = u64.add<wrap>(%p0,fila)
        %p2 = u64.add<wrap>(%p1,fila)
        %x0 = u64.add<wrap>(%p0,%j)
        %x1 = u64.add<wrap>(%p1,%j)
        %x2 = u64.add<wrap>(%p2,%j)
        %w1 = u64.add<wrap>(%j,{c}:u64<wrap>)
        %w2 = u64.add<wrap>(%j,{c2}:u64<wrap>)
        %a0 = f32.fma<reassoc(ulp=4)>(x[%x0],w[%j],b[%j])
        %a1 = f32.fma<reassoc(ulp=4)>(x[%x1],w[%w1],%a0)
        %a2 = f32.fma<reassoc(ulp=4)>(x[%x2],w[%w2],%a1)
        %r = cast<f32<ieee754>>(%a2)
        yield %r
    }}
    return (%s)
}}", c = c, c2 = c * 2
    );
    for (c, hilos) in [(64, 64), (128, 128), (256, 256)] {
        let m = osir_core::parser::parse_module(&mk(c)).unwrap();
        let f = m.find_function("dw").unwrap();
        let NodeKind::ParFor { out_slice, idx_var, body, .. } = &m.node(m.region(f.body).nodes[0]).kind else {
            panic!("expected par_for");
        };
        let types: HashMap<String, TypeExpr> = f.params.iter().cloned().collect();
        let k = ranged_loop(&m, f, LoopKind::For, None, out_slice, idx_var, *body, &types, Hilos::Carriles).unwrap();
        assert!(k.src.contains("por teselas de filas"), "C={c} debe bajar a filas_sin_bucles");
        assert!(k.src.contains(&format!("osir-grupo {hilos} {hilos} 16 {c}:")), "osir-grupo esperado para C={c}");
    }
}
