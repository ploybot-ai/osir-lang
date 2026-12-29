//! Una ventana por canal con `mma(blocks)`: cada hilo hace 4 × 8 píxeles seguidos de un canal.
//!
//! `y[(fila·ancho + columna)·n + canal]` es la suma de los `ky × kx` puntos de alrededor, cada uno por su peso. No es un producto de
//! matrices, porque los pesos y la imagen cambian los dos con el canal. Pero los píxeles vecinos leen casi los mismos puntos, y los
//! mismos pesos. De uno en uno, una ventana de 9 × 9 son 162 lecturas por salida; en la tesela, 16.
//!
//! Vale si la imagen solo se lee en función de `paso·fila + dy`, `paso·columna + dx` y el canal: entonces el punto `(dy, dx)` de un píxel es
//! el `(dy − paso, dx)` del de abajo. Los pesos dependen de la vuelta y del canal. Cada salida lleva una cadena, en el orden del
//! `fold`: los mismos bits que de una en una.

use super::matrices::{Factor, es_suma, es_temporal, factores, nombres};
use super::*;

const FILAS: u64 = 4;
const COLUMNAS: u64 = 8;
/// La ventana más grande: sus columnas van todas en registros.
const MAYOR: u64 = 15;

/// Lo que es cada variable del cuerpo que solo sirve para saber de qué píxel se trata.
#[derive(Clone, Copy, PartialEq)]
enum Que {
    /// El índice de la salida.
    E,
    /// El píxel, `e / n`, y ese por `n`.
    T,
    TN,
    /// El canal.
    O,
    Fila,
    FilaW,
    Columna,
    /// La fila y la columna por el paso.
    FilaS(u64),
    ColumnaS(u64),
}

/// Lo mismo dentro del `fold`.
#[derive(Clone, Copy, PartialEq)]
enum Punto {
    K,
    Dy,
    DyK,
    Dx,
    Y,
    X,
}

type Sabe<Q> = HashMap<String, (Q, TypeExpr)>;

struct Ventana {
    n: Expr,
    ancho: Expr,
    fold: NodeId,
    ky: u64,
    kx: u64,
    /// De una fila a la siguiente, y de una columna a la siguiente, cuánto se mueve la ventana.
    sy: u64,
    sx: u64,
    sabe: Sabe<Que>,
    puntos: Sabe<Punto>,
    /// Lo demás de antes del `fold`, y lo de después.
    antes: Vec<NodeId>,
    despues: Vec<NodeId>,
    peso: Factor,
    entrada: Factor,
}

fn literal(e: &Expr) -> Option<u64> {
    match e {
        Expr::Lit(Literal::UInt(v), _) => Some(*v),
        _ => None,
    }
}

/// Los dos operandos y la operación, con los desplazamientos y las máscaras de una potencia de dos como lo que son.
fn entera(kind: &NodeKind) -> Option<(&str, &Expr, &Expr, Option<u64>)> {
    let NodeKind::PrimOp { name, args, .. } = kind else { return None };
    let ("u32" | "u64", op) = name.split_once('.')? else { return None };
    let [a, b] = args.as_slice() else { return None };
    Some(match (op, literal(b)) {
        ("shl", Some(s @ 0..=31)) => ("mul", a, b, Some(1 << s)),
        ("shr", Some(s @ 0..=31)) => ("div", a, b, Some(1 << s)),
        ("and", Some(m @ 0..=0x7fff_ffff)) if (m + 1).is_power_of_two() => ("rem", a, b, Some(m + 1)),
        (op, v) => (op, a, b, v),
    })
}

/// El tipo de un nodo que es un entero sin signo de 32 o 64 bits.
fn natural(kind: &NodeKind) -> Option<TypeExpr> {
    let t = match kind {
        NodeKind::Cast { target_ty, .. } => target_ty.clone(),
        NodeKind::PrimOp { name, .. } => prefix_type(name.split_once('.')?.0)?,
        _ => return None,
    };
    matches!(&t, TypeExpr::Int { signed: false, width, .. } if matches!(int_bits(*width), 32 | 64)).then_some(t)
}

/// Los nodos de los que sale `valor`, sin pasar de lo que ya se sabe.
fn factor(m: &Module, nodos: &[NodeId], valor: &Expr, puntos: &Sabe<Punto>) -> Option<Factor> {
    let mut faltan = HashSet::new();
    nombres(valor, &mut faltan);
    let mut suyos = Vec::new();
    for nid in nodos.iter().rev() {
        let node = m.node(*nid);
        if node.bindings.iter().any(|b| faltan.contains(b) && !puntos.contains_key(b)) {
            operandos(&node.kind)?.into_iter().for_each(|e| nombres(e, &mut faltan));
            suyos.push(*nid);
        }
    }
    suyos.reverse();
    Some(Factor { valor: valor.clone(), nodos: suyos })
}

fn analiza(m: &Module, body: RegionId, idx_var: &str) -> Result<Ventana, Motivo> {
    let nodos = &m.region(body).nodes;
    let mut folds = nodos.iter().enumerate().filter(|(_, n)| matches!(m.node(**n).kind, NodeKind::Fold { .. }));
    let (corte, &fold) = folds.next().ok_or(Motivo::suelto(SIN_FOLD))?;
    if let Some((_, otro)) = folds.next() {
        return Err(Motivo { que: VARIOS_FOLD, nodo: Some(*otro) });
    }
    let del_cuerpo: HashSet<&String> = nodos.iter().flat_map(|n| &m.node(*n).bindings).collect();
    let de_fuera = |e: &Expr| match e {
        Expr::Var(v) => !del_cuerpo.contains(v) && v != idx_var,
        e => literal(e).is_some(),
    };
    let mut sabe: Sabe<Que> = HashMap::from([(idx_var.to_string(), (Que::E, TypeExpr::u64_wrap()))]);
    let (mut n, mut ancho) = (None::<Expr>, None::<Expr>);
    let mut antes = Vec::new();
    // Lo que depende del píxel y no es ninguna de esas: no puede entrar en el `fold`.
    let mut del_pixel: HashSet<String> = HashSet::new();
    for nid in &nodos[..corte] {
        let node = m.node(*nid);
        let no = Motivo { que: NO_CABE, nodo: Some(*nid) };
        let [b] = node.bindings.as_slice() else { return Err(no) };
        let es = |e: &Expr| match e {
            Expr::Var(v) => sabe.get(v).map(|(q, _)| *q),
            _ => None,
        };
        let igual = |x: &Option<Expr>, e: &Expr| x.as_ref() == Some(e);
        let que = match (&node.kind, entera(&node.kind)) {
            (NodeKind::Cast { value, .. }, _) if natural(&node.kind).is_some() => es(value),
            (_, Some((op, x, y, num))) => match (op, es(x), es(y)) {
                // `n` y el ancho van escritos igual en todas partes: una potencia de dos con `shr` no se reconoce.
                ("div", Some(Que::E), None) if num == literal(y) && de_fuera(y) && n.is_none() => {
                    n = Some(y.clone());
                    Some(Que::T)
                }
                ("div", Some(Que::T), None) if num == literal(y) && de_fuera(y) && ancho.is_none() => {
                    ancho = Some(y.clone());
                    Some(Que::Fila)
                }
                ("mul", Some(Que::T), None) if igual(&n, y) => Some(Que::TN),
                ("mul", None, Some(Que::T)) if igual(&n, x) => Some(Que::TN),
                ("sub", Some(Que::E), Some(Que::TN)) => Some(Que::O),
                ("rem", Some(Que::E), None) if igual(&n, y) => Some(Que::O),
                ("mul", Some(Que::Fila), None) if igual(&ancho, y) => Some(Que::FilaW),
                ("mul", None, Some(Que::Fila)) if igual(&ancho, x) => Some(Que::FilaW),
                ("sub", Some(Que::T), Some(Que::FilaW)) => Some(Que::Columna),
                ("rem", Some(Que::T), None) if igual(&ancho, y) => Some(Que::Columna),
                ("mul", Some(Que::Fila), None) if num.is_some_and(|s| (1..=2).contains(&s)) => num.map(Que::FilaS),
                ("mul", Some(Que::Columna), None) if num.is_some_and(|s| (1..=2).contains(&s)) => num.map(Que::ColumnaS),
                _ => None,
            },
            _ => None,
        };
        if let Some(q) = que {
            sabe.insert(b.clone(), (q, natural(&node.kind).ok_or(no)?));
            continue;
        }
        for e in operandos(&node.kind).ok_or(no)? {
            let mut de = HashSet::new();
            nombres(e, &mut de);
            if de.iter().any(|v| del_pixel.contains(v) || sabe.get(v).is_some_and(|(q, _)| *q != Que::O)) {
                del_pixel.insert(b.clone());
            }
        }
        antes.push(*nid);
    }
    let no = |que| Motivo { que, nodo: Some(fold) };
    es_suma(&m.node(fold).kind).map_err(no)?;
    let NodeKind::Fold { start, end, idx_var: k, body: region, .. } = &m.node(fold).kind else { return Err(no(NO_ES_SUMA)) };
    let vueltas = literal(end).ok_or(no("las vueltas del `fold` no están escritas en el programa: el tamaño de la ventana no se sabe al compilar"))?;
    let reg = m.region(*region);
    let ancho_k = match (start, end) {
        (Expr::Lit(_, Some(t)), _) | (_, Expr::Lit(_, Some(t))) => t.clone(),
        _ => TypeExpr::u64_wrap(),
    };
    let mut puntos: Sabe<Punto> = HashMap::from([(k.clone(), (Punto::K, ancho_k))]);
    let (mut kx, mut sy, mut sx) = (None::<u64>, None::<u64>, None::<u64>);
    // 1: depende de la vuelta; 2: del punto de la imagen; 4: del píxel, que no vale.
    let mut dep: HashMap<String, u8> = HashMap::new();
    let mira = |e: &Expr, dep: &HashMap<String, u8>, puntos: &Sabe<Punto>| {
        let mut de = HashSet::new();
        nombres(e, &mut de);
        de.iter().fold(0u8, |d, v| {
            d | match (dep.get(v), puntos.get(v), sabe.get(v)) {
                (Some(x), ..) => *x,
                (_, Some((Punto::Y | Punto::X, _)), _) => 2,
                (_, Some(_), _) => 1,
                (_, _, Some((q, _))) if *q != Que::O => 4,
                _ if del_pixel.contains(v) => 4,
                _ => 0,
            }
        })
    };
    for nid in &reg.nodes {
        let node = m.node(*nid);
        let no = Motivo { que: NO_CABE, nodo: Some(*nid) };
        let [b] = node.bindings.as_slice() else { return Err(no) };
        let punto = entera(&node.kind).and_then(|(op, x, y, num)| {
            let es = |e: &Expr| match e {
                Expr::Var(v) => puntos.get(v).map(|(p, _)| *p),
                _ => None,
            };
            let que = |e: &Expr| match e {
                Expr::Var(v) => sabe.get(v).map(|(q, _)| *q),
                _ => None,
            };
            let pon = |x: &mut Option<u64>, v: u64| *x.get_or_insert(v) == v;
            let mut suma = |a: &Expr, d: &Expr| match (que(a), es(d)) {
                (Some(Que::Fila), Some(Punto::Dy)) if pon(&mut sy, 1) => Some(Punto::Y),
                (Some(Que::FilaS(s)), Some(Punto::Dy)) if pon(&mut sy, s) => Some(Punto::Y),
                (Some(Que::Columna), Some(Punto::Dx)) if pon(&mut sx, 1) => Some(Punto::X),
                (Some(Que::ColumnaS(s)), Some(Punto::Dx)) if pon(&mut sx, s) => Some(Punto::X),
                _ => None,
            };
            match (op, es(x), es(y)) {
                ("div", Some(Punto::K), _) if num.is_some_and(|v| pon(&mut kx, v)) => Some(Punto::Dy),
                ("rem", Some(Punto::K), _) if num.is_some_and(|v| pon(&mut kx, v)) => Some(Punto::Dx),
                ("mul", Some(Punto::Dy), _) if num.is_some() && num == kx => Some(Punto::DyK),
                ("sub", Some(Punto::K), Some(Punto::DyK)) => Some(Punto::Dx),
                ("add", ..) => suma(x, y).or_else(|| suma(y, x)),
                _ => None,
            }
        });
        if let Some(p) = punto {
            puntos.insert(b.clone(), (p, natural(&node.kind).ok_or(no)?));
            continue;
        }
        let d = operandos(&node.kind).ok_or(no)?.into_iter().fold(0, |d, e| d | mira(e, &dep, &puntos));
        dep.insert(b.clone(), d);
    }
    let (a, b) = factores(m, reg).map_err(|f| f.o_en(fold))?;
    // Lo que falta por reconocer va antes: sin ello, los factores tampoco salen.
    const SIN_PIXEL: &str = "el índice de la salida no se parte en `(fila·ancho + columna)·n + canal`";
    let (n, ancho) = n.zip(ancho).ok_or(Motivo::suelto(SIN_PIXEL))?;
    let kx = kx.ok_or(no("la vuelta del `fold` no se parte en fila y columna de la ventana con un ancho escrito en el programa"))?;
    let (sy, sx) = sy.zip(sx).ok_or(no("la imagen no se lee en `paso·fila + dy` y `paso·columna + dx`, con paso 1 o 2"))?;
    let ky = vueltas / kx;
    if vueltas % kx != 0 || !(1..=MAYOR).contains(&kx) || !(1..=MAYOR).contains(&ky) {
        return Err(no("la ventana pasa de 15 x 15 o sus vueltas no son filas enteras"));
    }
    let (peso, entrada) = match (mira(a, &dep, &puntos), mira(b, &dep, &puntos)) {
        (1, 2) => (a, b),
        (2, 1) => (b, a),
        _ if !sabe.values().any(|(q, _)| *q == Que::O) => return Err(Motivo::suelto(SIN_PIXEL)),
        _ => return Err(no("los factores no son un peso que solo cambia con la vuelta y el canal, y un punto de la imagen")),
    };
    let factor = |e| factor(m, &reg.nodes, e, &puntos).ok_or(no(NO_CABE));
    let (peso, entrada) = (factor(peso)?, factor(entrada)?);
    Ok(Ventana {
        n,
        ancho,
        fold,
        ky,
        kx,
        sy,
        sx,
        peso,
        entrada,
        sabe,
        puntos,
        antes,
        despues: nodos[corte + 1..].to_vec(),
    })
}

impl KernelBuilder<'_> {
    /// Da a cada nombre de `sabe` el valor que diga `v`, con su tipo.
    fn da_valor<Q: Copy>(&mut self, sabe: &Sabe<Q>, v: impl Fn(Q) -> Option<String>) -> Option<()> {
        for (nombre, (q, t)) in sabe {
            if let Some(e) = v(*q) {
                let c = self.ty(t).ok()?;
                self.locals.insert(nombre.clone(), (format!("({c})({e})"), t.clone()));
            }
        }
        Some(())
    }

    fn factor_de_ventana(&mut self, region: RegionId, f: &Factor) -> Option<String> {
        self.nodos(region, &f.nodos).ok()?;
        let (v, t) = self.expr(&f.valor, None).ok()?;
        is_f32(&t).then_some(())?;
        Some(if es_temporal(&v) { v } else { self.tmp("float", v) })
    }

    /// Lo que se escribe, con la suma ya hecha en `a`.
    fn sale_ventana(&mut self, v: &Ventana, body: RegionId, a: &str, out_ty: &TypeExpr) -> Option<String> {
        let NodeKind::Fold { acc_ty, init, .. } = &self.m.node(v.fold).kind.clone() else { return None };
        let (inicial, _) = self.expr(init, Some(acc_ty)).ok()?;
        let total = self.reduce_step(ReduceOp::Add, acc_ty, &inicial, a).ok()?;
        let total = self.tmp("float", total);
        self.locals.insert(self.m.node(v.fold).bindings[0].clone(), (total, acc_ty.clone()));
        self.nodos(body, &v.despues).ok()?;
        let ys = self.salida(body, &[Some(out_ty.clone())]).ok()?;
        let [(y, yt)] = ys.as_slice() else { return None };
        (self.ty(yt).ok()? == self.ty(out_ty).ok()?).then(|| y.clone())
    }

    /// La tesela que empieza en la fila `osir_r0` y la columna `osir_q0` del canal `osir_c`.
    fn tesela_de_ventana(&mut self, v: &Ventana, body: RegionId, out_ty: &TypeExpr) -> Option<()> {
        let NodeKind::Fold { body: region, .. } = self.m.node(v.fold).kind else { return None };
        self.topes = Some(Default::default());
        let principio = self.lines.len();
        self.locals.clear();
        let canal = |q: Que| (q == Que::O).then(|| "osir_c".to_string());
        self.da_valor(&v.sabe, canal)?;
        // Lo de antes que solo depende del canal.
        let usa: Vec<NodeId> = v.antes.iter().copied().filter(|n| {
            let b = &self.m.node(*n).bindings[0];
            [&v.peso, &v.entrada].iter().any(|f| f.usa(self.m, b))
        }).collect();
        self.nodos(body, &self.con_lo_suyo(&v.antes, &usa)).ok()?;
        let base = self.locals.clone();
        // Cada una en su línea y con nombre de temporal: así las sigue [`granos`].
        let sumas: Vec<String> = (0..FILAS * COLUMNAS).map(|_| self.fresh()).collect();
        for a in &sumas {
            self.push(format!("float {a} = 0.0f;"));
        }
        let filas = v.sy * (FILAS - 1) + v.ky;
        self.push(format!("for (uint osir_d = 0u; osir_d < {filas}u; ++osir_d) {{"));
        self.depth += 1;
        let fuera = self.vistos.clone();
        // Los puntos de esta fila de la imagen que usa alguna columna.
        let mut xs = Vec::new();
        for j in 0..v.sx * (COLUMNAS - 1) + v.kx {
            self.locals.clone_from(&base);
            self.da_valor(&v.puntos, |p| match p {
                Punto::Y => Some(format!("{}u * osir_r0 + osir_d", v.sy)),
                Punto::X => Some(format!("{}u * osir_q0 + {j}u", v.sx)),
                _ => None,
            })?;
            xs.push(self.factor_de_ventana(region, &v.entrada)?);
        }
        let dentro = self.vistos.clone();
        for r in 0..FILAS {
            let desde = v.sy * r;
            self.push(format!("if (osir_d >= {desde}u && osir_d < {}u) {{", desde + v.ky));
            self.depth += 1;
            let dy = self.tmp("uint", format!("(osir_d - {desde}u)"));
            for j in 0..v.kx {
                self.locals.clone_from(&base);
                self.da_valor(&v.puntos, |p| match p {
                    Punto::K => Some(format!("{dy} * {}u + {j}u", v.kx)),
                    Punto::Dy => Some(dy.clone()),
                    Punto::DyK => Some(format!("{dy} * {}u", v.kx)),
                    Punto::Dx => Some(format!("{j}u")),
                    _ => None,
                })?;
                let w = self.factor_de_ventana(region, &v.peso)?;
                for q in 0..COLUMNAS {
                    let a = &sumas[(r * COLUMNAS + q) as usize];
                    let mas = self.f32_call("fma", &[&w, &xs[(v.sx * q + j) as usize], a]);
                    self.push(format!("{a} = {mas};"));
                }
            }
            self.vistos.clone_from(&dentro);
            self.depth -= 1;
            self.push("}");
        }
        self.depth -= 1;
        self.push("}");
        self.vistos.clone_from(&fuera);
        // Como en [`super::bloques`]: lo de después, en un bucle de verdad.
        self.push(format!("const float osir_r[{}] = {{ {} }};", FILAS * COLUMNAS, sumas.join(", ")));
        self.push("#pragma clang loop unroll(disable)");
        self.push(format!("for (uint osir_i = 0u; osir_i < {}u; ++osir_i) {{", FILAS * COLUMNAS));
        self.depth += 1;
        self.push(format!("const uint osir_f = osir_r0 + osir_i / {COLUMNAS}u, osir_q = osir_q0 + osir_i % {COLUMNAS}u;"));
        self.push("if (osir_f >= osir_fb || osir_q >= osir_w) continue;");
        self.push("const ulong osir_idx = (ulong)(osir_f * osir_w + osir_q) * osir_n + (ulong)osir_c;");
        self.locals.clear();
        self.da_valor(&v.sabe, |q| {
            Some(match q {
                Que::E => "osir_idx".into(),
                Que::T => "osir_f * osir_w + osir_q".into(),
                Que::TN => "(ulong)(osir_f * osir_w + osir_q) * osir_n".into(),
                Que::O => "osir_c".into(),
                Que::Fila => "osir_f".into(),
                Que::FilaW => "osir_f * osir_w".into(),
                Que::Columna => "osir_q".into(),
                Que::FilaS(s) => format!("osir_f * {s}u"),
                Que::ColumnaS(s) => format!("osir_q * {s}u"),
            })
        })?;
        self.nodos(body, &v.antes).ok()?;
        let y = self.sale_ventana(v, body, "osir_r[osir_i]", out_ty)?;
        self.push(format!("out_buf[(uint)(osir_idx - osir_lo)] = {y};"));
        self.depth -= 1;
        self.push("}");
        self.vistos = fuera;
        let topes = self.topes.take()?;
        let mut si = Vec::new();
        for b in &topes {
            self.push(format!("sub |= uint(osir_tope_{b} > osir_fin_{b});"));
            self.lines.insert(principio, format!("\t\t\tuint osir_tope_{b} = 0u; const uint osir_fin_{b} = (uint)(min({b}_len, 4294967296ul) - 1ul);"));
            si.push(format!("{b}_len != 0ul"));
        }
        self.push("osir_hecho = true;");
        self.lines.insert(principio, format!("\t\tif ({}) {{", if si.is_empty() { "true".into() } else { si.join(" && ") }));
        self.push("}");
        Some(())
    }

    /// De `todos`, los de `pide` y aquellos de los que salen.
    fn con_lo_suyo(&self, todos: &[NodeId], pide: &[NodeId]) -> Vec<NodeId> {
        let mut faltan = HashSet::new();
        let mut suyos = Vec::new();
        for n in todos.iter().rev() {
            let node = self.m.node(*n);
            if pide.contains(n) || faltan.contains(&node.bindings[0]) {
                operandos(&node.kind).unwrap_or_default().into_iter().for_each(|e| nombres(e, &mut faltan));
                suyos.push(*n);
            }
        }
        suyos.reverse();
        suyos
    }

    /// Una salida con todas las comprobaciones: una cadena, en el orden del `fold`.
    fn salida_de_ventana(&mut self, v: &Ventana, idx_var: &str, body: RegionId, out_ty: &TypeExpr) -> Option<()> {
        let NodeKind::Fold { end, body: region, idx_var: kv, .. } = self.m.node(v.fold).kind.clone() else { return None };
        self.locals = HashMap::from([(idx_var.to_string(), ("idx".to_string(), TypeExpr::u64_wrap()))]);
        let nodos = &self.m.region(body).nodes;
        let corte = nodos.iter().position(|n| *n == v.fold)?;
        self.nodos(body, &nodos[..corte]).ok()?;
        let base = self.locals.clone();
        let a = self.fresh();
        let (d, tipo) = (self.fresh(), v.puntos[&kv].1.clone());
        let c = self.ty(&tipo).ok()?;
        let (fin, _) = self.expr(&end, Some(&tipo)).ok()?;
        self.push(format!("float {a} = 0.0f;"));
        self.push(format!("for ({c} {d} = 0; {d} < {fin}; ++{d}) {{"));
        self.depth += 1;
        self.locals.insert(kv, (d, tipo));
        // Aquí también lo que en la tesela se da por sabido.
        let suyos: Vec<NodeId> = self.m.region(region).nodes.iter().copied().filter(|n| v.puntos.contains_key(&self.m.node(*n).bindings[0])).collect();
        self.nodos(region, &suyos).ok()?;
        let w = self.factor_de_ventana(region, &v.peso)?;
        let x = self.factor_de_ventana(region, &v.entrada)?;
        let mas = self.f32_call("fma", &[&w, &x, &a]);
        self.push(format!("{a} = {mas};"));
        self.depth -= 1;
        self.push("}");
        self.locals = base;
        let y = self.sale_ventana(v, body, &a, out_ty)?;
        self.push(format!("out_buf[gid] = {y};"));
        Some(())
    }
}

impl Factor {
    /// Si algún nodo suyo, o su valor, nombra a `b`.
    fn usa(&self, m: &Module, b: &str) -> bool {
        let mut de = HashSet::new();
        nombres(&self.valor, &mut de);
        for n in &self.nodos {
            operandos(&m.node(*n).kind).unwrap_or_default().into_iter().for_each(|e| nombres(e, &mut de));
        }
        de.contains(b)
    }
}

impl FnLowerer<'_> {
    /// El kernel de una ventana por canal, o `None` si el cuerpo no es eso.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ventana(
        &self,
        nid: NodeId,
        (out_name, out_ty): (&str, &TypeExpr),
        idx_var: &str,
        body: RegionId,
        types: &HashMap<String, TypeExpr>,
        name: &str,
        threads: &MetalThreads,
    ) -> Option<(String, MetalKernel, bool)> {
        let v = self.o_motivo(analiza(self.m, body, idx_var))?;
        let mut k = KernelBuilder::new(self.m, &self.func.name, types, &self.out.records);
        k.ranged = self.out.ranged;
        k.una_version = true;
        let tout = k.ty(out_ty).ok()?;
        k.salida_de_ventana(&v, idx_var, body, out_ty)?;
        if !k.atomic_slices.is_empty() {
            return None;
        }
        const CORTE: &str = "// osir-corte";
        k.push(CORTE);
        k.locals.clear();
        let u64t = TypeExpr::u64_wrap();
        let (n, _) = k.expr(&v.n, Some(&u64t)).ok()?;
        let (ancho, _) = k.expr(&v.ancho, Some(&u64t)).ok()?;
        k.vistos = Some(HashMap::new());
        k.depth += 1;
        k.tesela_de_ventana(&v, body, out_ty)?;
        k.depth -= 1;
        k.vistos = None;
        k.finish();
        let corte = k.lines.iter().position(|l| l.trim_start() == CORTE)?;
        let siempre = k.lines[..corte].join("\n").replace("osir_fma(", "osir_fma_x(");
        let (rapida, duda) = self.o_motivo(granos::sin_sobras(&k.lines[corte + 1..].join("\n"), &k.capturas_f32()).ok_or(Motivo::suelto(SUBNORMALES)))?;
        let rapida = rapida.replace("osir_fma(", "osir_fma_d(");
        let mut bufs = vec![MetalBuffer::Slice { name: out_name.to_string(), write: true }, MetalBuffer::Count];
        let (extra, xb) = k.extra_params(bufs.len()).ok()?;
        bufs.extend(xb);
        let cuantas = match literal(&v.n) {
            Some(c) => c.to_string(),
            None => self.o_motivo(dato(&k, &bufs, &n).ok_or(Motivo::suelto(N_CALCULADO)))?,
        };
        let (sub_decl, sub_flag) = k.subn_wrap("\t");
        *self.out.fila.borrow_mut() = Some(v.n.clone());
        let base = if k.ranged { "osir_base" } else { "0ul" };
        let fname = &self.func.name;
        let mut text = String::new();
        let _ = writeln!(
            text,
            "// Generic Metal kernel lowered from RVSDG `par_for` in `{fname}`, una ventana por canal\n\
             // Buffers: {desc}\n\
             kernel void {name}(\n\
             \tdevice {tout}* out_buf [[buffer(0)]],\n\
             \tconstant uint& n [[buffer(1)]],\n\
             {extra}\
             \tuint osir_hilos [[threads_per_grid]],\n\
             \tuint osir_tid [[thread_position_in_grid]]) {{\n\
             \t// osir-grupo 64 64 32 {cuantas}: hilos de cada grupo, y sus canales y píxeles\n\
             {sub_decl}\
             \tconst ulong osir_lo = {base};\n\
             \tconst ulong osir_hi = osir_lo + (ulong)n;\n\
             \tconst ulong osir_n = (ulong)({n}), osir_w64 = (ulong)({ancho});\n\
             \t// Solo filas enteras de la imagen, y que todo quepa en 32 bits.\n\
             \tbool osir_ok = osir_n != 0ul && osir_w64 != 0ul && osir_hi <= 4294967295ul && osir_n <= osir_hi && osir_w64 <= osir_hi && osir_n * osir_w64 <= osir_hi;\n\
             \tconst uint osir_w = osir_ok ? (uint)osir_w64 : 1u, osir_nw = osir_ok ? (uint)(osir_n * osir_w64) : 1u;\n\
             \tosir_ok = osir_ok && (uint)osir_lo % osir_nw == 0u && (uint)osir_hi % osir_nw == 0u;\n\
             \tconst uint osir_fa = (uint)osir_lo / osir_nw, osir_fb = (uint)osir_hi / osir_nw;\n\
             \tconst uint osir_nc = (osir_w + {mas_q}u) / {COLUMNAS}u, osir_nf = (osir_fb - osir_fa + {mas_r}u) / {FILAS}u;\n\
             \t// Una tesela tras otra, o un elemento por hilo si no se puede ir por teselas.\n\
             \tconst ulong osir_fin_k = osir_ok ? osir_n * (ulong)osir_nc * (ulong)osir_nf : (ulong)n;\n\
             \tfor (ulong osir_k = (ulong)osir_tid; osir_k < osir_fin_k; osir_k += (ulong)osir_hilos) {{\n\
             \t\tconst uint osir_c = osir_ok ? (uint)osir_k % (uint)osir_n : 0u, osir_p = osir_ok ? (uint)osir_k / (uint)osir_n : 0u;\n\
             \t\tconst uint osir_r0 = osir_fa + osir_p / osir_nc * {FILAS}u, osir_q0 = osir_p % osir_nc * {COLUMNAS}u;\n\
             \t\tbool osir_hecho = false;\n\
             \t\tif (osir_ok) {{\n\
             \t\tconst uint osir_antes = sub;\n\
             \t\tuint osir_leido = 0xffffffffu;\n\
             \t\tsub = 0u;\n\
             {rapida}\n\
             \t\tif ({duda}) osir_hecho = false;\n\
             \t\tsub = osir_antes;\n\
             \t\t}}\n\
             \t\tfor (uint osir_e = 0u; !osir_hecho && osir_e < (osir_ok ? {salidas}u : 1u); ++osir_e) {{\n\
             \t\tconst uint osir_f = osir_r0 + osir_e / {COLUMNAS}u, osir_q = osir_q0 + osir_e % {COLUMNAS}u;\n\
             \t\tif (osir_ok && (osir_f >= osir_fb || osir_q >= osir_w)) continue;\n\
             \t\tconst uint gid = osir_ok ? (uint)((ulong)(osir_f * osir_w + osir_q) * osir_n + (ulong)osir_c - osir_lo) : (uint)osir_k;\n\
             \t\tconst ulong idx = osir_lo + (ulong)gid;\n\
             \t\t(void)idx;\n\
             \t\t{{\n{siempre}\n\t\t}}\n\
             \t\t}}\n\
             \t}}\n\
             {sub_flag}\
             }}\n",
            desc = describe(&bufs),
            mas_q = COLUMNAS - 1,
            mas_r = FILAS - 1,
            salidas = FILAS * COLUMNAS,
        );
        let kernel = MetalKernel { function: fname.clone(), name: name.to_string(), node: nid, kind: MetalKernelKind::For, threads: threads.clone(), buffers: bufs, lanes: 1, tile: 0 };
        Some((text, kernel, k.subn))
    }
}
