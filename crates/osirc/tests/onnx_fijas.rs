//! Modelos ONNX con las formas fijas: `osirc import-model --shapes=auto`. Cada caso se importa, se
//! compila y se ejecuta, y se compara con una cuenta de referencia hecha aquí.
#![cfg(unix)]

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

// Los tipos de ONNX que se usan.
const F32: u64 = 1;
const U8: u64 = 2;
const I32: u64 = 6;
const I64: u64 = 7;
const BOOL: u64 = 9;

fn varint(b: &mut Vec<u8>, mut v: u64) {
    while v > 127 {
        b.push(v as u8 | 128);
        v >>= 7;
    }
    b.push(v as u8);
}

fn trozo(b: &mut Vec<u8>, campo: u64, d: &[u8]) {
    varint(b, campo << 3 | 2);
    varint(b, d.len() as u64);
    b.extend_from_slice(d);
}

fn entero(b: &mut Vec<u8>, campo: u64, v: u64) {
    varint(b, campo << 3);
    varint(b, v);
}

#[derive(Clone)]
struct T {
    tipo: u64,
    forma: Vec<u64>,
    datos: Vec<u8>,
}

fn f(forma: &[u64], x: &[f32]) -> T {
    assert_eq!(forma.iter().product::<u64>(), x.len() as u64);
    T { tipo: F32, forma: forma.to_vec(), datos: x.iter().flat_map(|v| v.to_le_bytes()).collect() }
}

fn i(x: &[i64]) -> T {
    T { tipo: I64, forma: vec![x.len() as u64], datos: x.iter().flat_map(|v| v.to_le_bytes()).collect() }
}

fn bytes(tipo: u64, forma: &[u64], x: &[u8]) -> T {
    T { tipo, forma: forma.to_vec(), datos: x.to_vec() }
}

impl T {
    /// Un solo valor, sin dimensiones.
    fn solo(mut self) -> T {
        self.forma.clear();
        self
    }

    fn proto(&self, nombre: &str) -> Vec<u8> {
        let mut b = Vec::new();
        for &d in &self.forma {
            entero(&mut b, 1, d);
        }
        entero(&mut b, 2, self.tipo);
        trozo(&mut b, 8, nombre.as_bytes());
        trozo(&mut b, 9, &self.datos);
        b
    }
}

fn at(nombre: &str, tipo: u64, resto: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    let mut b = Vec::new();
    trozo(&mut b, 1, nombre.as_bytes());
    resto(&mut b);
    entero(&mut b, 20, tipo);
    b
}

fn ai(n: &str, v: i64) -> Vec<u8> {
    at(n, 2, |b| entero(b, 3, v as u64))
}

fn ais(n: &str, v: &[i64]) -> Vec<u8> {
    at(n, 7, |b| v.iter().for_each(|&v| entero(b, 8, v as u64)))
}

fn af(n: &str, v: f32) -> Vec<u8> {
    at(n, 1, |b| {
        varint(b, 2 << 3 | 5);
        b.extend_from_slice(&v.to_le_bytes());
    })
}

fn texto(n: &str, v: &str) -> Vec<u8> {
    at(n, 3, |b| trozo(b, 4, v.as_bytes()))
}

fn ag(n: &str, g: &[u8]) -> Vec<u8> {
    at(n, 5, |b| trozo(b, 6, g))
}

fn nodo(op: &str, entran: &[&str], salen: &[&str], ats: &[Vec<u8>]) -> Vec<u8> {
    let mut b = Vec::new();
    entran.iter().for_each(|x| trozo(&mut b, 1, x.as_bytes()));
    salen.iter().for_each(|x| trozo(&mut b, 2, x.as_bytes()));
    trozo(&mut b, 4, op.as_bytes());
    ats.iter().for_each(|x| trozo(&mut b, 5, x));
    b
}

/// Una entrada o salida con su tipo y su forma; sin ellos, solo el nombre.
fn valor(nombre: &str, tipo: Option<(u64, &[u64])>) -> Vec<u8> {
    let mut b = Vec::new();
    trozo(&mut b, 1, nombre.as_bytes());
    if let Some((tipo, forma)) = tipo {
        let (mut fo, mut te, mut ti) = (Vec::new(), Vec::new(), Vec::new());
        for &d in forma {
            let mut x = Vec::new();
            entero(&mut x, 1, d);
            trozo(&mut fo, 1, &x);
        }
        entero(&mut te, 1, tipo);
        trozo(&mut te, 2, &fo);
        trozo(&mut ti, 1, &te);
        trozo(&mut b, 2, &ti);
    }
    b
}

fn grafo(nodos: &[Vec<u8>], pesos: &[(&str, T)], entran: &[Vec<u8>], salen: &[&str]) -> Vec<u8> {
    let mut g = Vec::new();
    nodos.iter().for_each(|x| trozo(&mut g, 1, x));
    trozo(&mut g, 2, b"g");
    pesos.iter().for_each(|(n, t)| trozo(&mut g, 5, &t.proto(n)));
    entran.iter().for_each(|x| trozo(&mut g, 11, x));
    salen.iter().for_each(|x| trozo(&mut g, 12, &valor(x, None)));
    g
}

/// El modelo con sus entradas y sus pesos. Las salidas son `y0`, `y1`…
struct Modelo<'a> {
    opset: u64,
    nodos: Vec<Vec<u8>>,
    entran: Vec<(&'a str, T)>,
    pesos: Vec<(&'a str, T)>,
    salen: Vec<&'a str>,
}

impl Modelo<'_> {
    fn proto(&self) -> Vec<u8> {
        let entran: Vec<_> = self.entran.iter().map(|(n, t)| valor(n, Some((t.tipo, &t.forma)))).collect();
        let (mut m, mut v) = (Vec::new(), Vec::new());
        entero(&mut m, 1, 10);
        trozo(&mut m, 7, &grafo(&self.nodos, &self.pesos, &entran, &self.salen));
        entero(&mut v, 2, self.opset);
        trozo(&mut m, 8, &v);
        m
    }
}

/// Un nodo solo, con sus salidas.
fn uno<'a>(opset: u64, op: &str, ats: &[Vec<u8>], entran: &[(&'a str, T)], pesos: &[(&'a str, T)], salen: &[&'a str]) -> Modelo<'a> {
    let nombres: Vec<&str> = entran.iter().chain(pesos).map(|x| x.0).collect();
    Modelo { opset, nodos: vec![nodo(op, &nombres, salen, ats)], entran: entran.to_vec(), pesos: pesos.to_vec(), salen: salen.to_vec() }
}

fn osirc(args: &[&str], dir: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_osirc")).current_dir(dir).args(args).output().unwrap()
}

/// El programa que carga la biblioteca y le pasa cada fichero como un trozo de memoria.
fn anfitrion() -> &'static Path {
    static P: OnceLock<(tempfile::TempDir, std::path::PathBuf)> = OnceLock::new();
    &P.get_or_init(|| {
        let mut c = String::from(
            "#include <dlfcn.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\ntypedef void *V; typedef unsigned long long U;\n\
             int main(int n, char **a) {\n  V h = dlopen(a[1], RTLD_NOW), p[16]; U l[16]; long b[16]; char f[64]; int k = (n - 2);\n  if (!h) { puts(dlerror()); return 3; }\n\
             \x20 V g = dlsym(h, \"onnx_forward\");\n  for (int i = 0; i < k; ++i) {\n    sprintf(f, \"%d.bin\", i); FILE *e = fopen(f, \"rb\"); fseek(e, 0, SEEK_END); b[i] = ftell(e); rewind(e);\n\
             \x20   posix_memalign(&p[i], 64, b[i] + 64); if (fread(p[i], 1, b[i], e) != b[i]) return 4; fclose(e); l[i] = b[i] / atoi(a[i + 2]);\n  }\n  switch (k) {\n",
        );
        for k in 1..=16 {
            let (t, v): (Vec<_>, Vec<_>) = (0..k).map(|j| ("V, U", format!("p[{j}], l[{j}]"))).unzip();
            c += &format!("    case {k}: ((void (*)({}))g)({}); break;\n", t.join(", "), v.join(", "));
        }
        c += "  }\n  for (int i = 0; i < k; ++i) { sprintf(f, \"%d.bin\", i); FILE *e = fopen(f, \"wb\"); fwrite(p[i], 1, b[i], e); fclose(e); }\n  return 0;\n}\n";
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("h.c"), c).unwrap();
        let o = Command::new("clang").current_dir(d.path()).args(["-w", "-O1", "h.c", "-o", "h", "-ldl"]).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let p = d.path().join("h");
        (d, p)
    })
    .1
}

/// Los pesos de un fichero safetensors, por su nombre.
fn safetensors(b: &[u8]) -> HashMap<String, Vec<u8>> {
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let cabecera = std::str::from_utf8(&b[8..8 + n]).unwrap();
    let mut r = HashMap::new();
    for x in cabecera.split("\"data_offsets\"").collect::<Vec<_>>().windows(2) {
        let nombre = &x[0][..x[0].rfind("\"dtype\"").unwrap()];
        let nombre = nombre[..nombre.rfind('"').unwrap()].rsplit('"').next().unwrap();
        let v: Vec<usize> = x[1][x[1].find('[').unwrap() + 1..x[1].find(']').unwrap()].split(',').map(|x| x.trim().parse().unwrap()).collect();
        r.insert(nombre.to_string(), b[8 + n + v[0]..8 + n + v[1]].to_vec());
    }
    r
}

/// Lo que sale, con el texto del programa y los tamaños que solo se saben al ejecutar.
struct Sale {
    osir: String,
    y: Vec<Vec<u8>>,
    n: Vec<u64>,
}

impl Sale {
    fn f32(&self, k: usize) -> Vec<f32> {
        self.y[k].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }
    fn i64(&self, k: usize) -> Vec<i64> {
        self.y[k].as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()
    }
    fn i32(&self, k: usize) -> Vec<i32> {
        self.y[k].as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
    }
    fn cerca(&self, que: &str, k: usize, bien: &[f64]) {
        let y = self.f32(k);
        assert_eq!(y.len(), bien.len(), "{que}");
        for (i, (s, b)) in y.iter().zip(bien).enumerate() {
            assert!((f64::from(*s) - b).abs() < 3e-6 * b.abs().max(1.0) || s.is_nan() && b.is_nan(), "{que} [{i}]: {s} y debe dar {b}");
        }
    }
}

fn corre(m: &Modelo, opciones: &[&str]) -> Sale {
    let d = tempfile::tempdir().unwrap();
    let d = d.path();
    std::fs::write(d.join("m.onnx"), m.proto()).unwrap();
    let mut a = vec!["import-model", "--weights=m.st", "m.onnx", "-o", "m.osir"];
    if !opciones.iter().any(|o| o.starts_with("--shapes=")) {
        a.push("--shapes=auto");
    }
    a.extend(opciones);
    let o = osirc(&a, d);
    assert!(o.status.success(), "import-model: {}", String::from_utf8_lossy(&o.stderr));
    let osir = std::fs::read_to_string(d.join("m.osir")).unwrap();
    let o = osirc(&["build-lib", "--advice=off", "--threads=3", "m.osir", "-o", "m.so"], d);
    assert!(o.status.success(), "build-lib: {}\n{osir}", String::from_utf8_lossy(&o.stderr));
    let pesos = std::fs::read(d.join("m.st")).map(|b| safetensors(&b)).unwrap_or_default();
    // Cada parámetro: `nombre: slice<…, T<…>>`, y en la cabecera, de qué es.
    let firma = &osir[osir.find("fn onnx_forward").unwrap()..];
    let firma = &firma[firma.find(">(").unwrap() + 2..firma.find(") ->").unwrap()];
    let (mut lados, mut salidas, mut n) = (Vec::new(), Vec::new(), None);
    for p in firma.split(": slice<").collect::<Vec<_>>().windows(2) {
        let nombre = p[0].rsplit([' ', ',']).next().unwrap();
        let ty = p[1].split(", ").nth(2).unwrap();
        let lado = ty[1..].split('<').next().unwrap().parse::<usize>().unwrap() / 8;
        let nota = osir.lines().find(|l| l.trim_start_matches([';', ' ']).starts_with(&format!("{nombre}: "))).unwrap();
        let dims = |s: &str| -> usize { s[s.rfind('[').unwrap() + 1..s.rfind(']').unwrap()].split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse::<usize>().unwrap()).product() };
        let b = if nombre == "n_salidas" {
            n = Some(lados.len());
            vec![0x4d; 8 * dims(nota)]
        } else if nota.contains(": salida ") {
            salidas.push(lados.len());
            vec![0x4d; lado * dims(nota.split(';').nth(1).unwrap())]
        } else if let Some((_, t)) = m.entran.iter().find(|x| nota.contains(&format!(": `{}`", x.0))) {
            t.datos.clone()
        } else {
            pesos.get(nombre).cloned().unwrap_or(vec![7, 0, 0, 0, 0, 0, 0, 0])
        };
        std::fs::write(d.join(format!("{}.bin", lados.len())), b).unwrap();
        lados.push(lado.to_string());
    }
    let o = Command::new(anfitrion()).current_dir(d).arg(d.join("m.so")).args(&lados).output().unwrap();
    assert!(o.status.success(), "{:?} {}\n{osir}", o.status, String::from_utf8_lossy(&o.stdout));
    let lee = |k: usize| std::fs::read(d.join(format!("{k}.bin"))).unwrap();
    let n = n.map_or(vec![], |k| lee(k).as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect());
    Sale { y: salidas.into_iter().map(lee).collect(), osir, n }
}

/// Enteros pequeños al azar: sus productos y sus sumas son exactos en `f32`.
fn azar(n: usize, semilla: u64) -> Vec<f32> {
    let mut s = semilla.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 % 17.0 - 8.0
        })
        .collect()
}

fn doble(x: &[f32]) -> Vec<f64> {
    x.iter().map(|v| f64::from(*v)).collect()
}

const DOS: [&[&str]; 2] = [&[], &["--contract=reassoc"]];

#[test]
fn los_productos_de_todas_las_formas_dan_lo_mismo_que_la_cuenta() {
    // Con enteros pequeños el orden de las sumas da igual: los dos contratos, exactos.
    let (n, k) = (96usize, 50usize);
    for (que, fuera, m) in [("vector", vec![], 1), ("una fila", vec![1], 1), ("dos filas", vec![2], 2), ("lotes", vec![3, 7], 21), ("muchas", vec![70], 70)] {
        let (a, b, c) = (azar(m * k, 1), azar(k * n, 2), azar(k * 3, 3));
        let forma: Vec<u64> = fuera.iter().copied().chain([k as u64]).collect();
        let bien = |b: &[f32], n: usize| -> Vec<f32> { (0..m * n).map(|i| (0..k).map(|j| a[i / n * k + j] * b[j * n + i % n]).sum()).collect() };
        let (kn, k3) = ([k as u64, n as u64], [k as u64, 3]);
        for ops in DOS {
            let nodos = vec![nodo("MatMul", &["a", "b"], &["y"], &[]), nodo("MatMul", &["a", "p"], &["z"], &[]), nodo("MatMul", &["a", "c"], &["w"], &[])];
            let mo = Modelo { opset: 13, nodos, entran: vec![("a", f(&forma, &a)), ("b", f(&kn, &b)), ("c", f(&k3, &c))], pesos: vec![("p", f(&kn, &b))], salen: vec!["y", "z", "w"] };
            let s = corre(&mo, ops);
            // El peso va en paneles de 16 columnas desde el fichero, salvo con una fila sola, que
            // lo recorre como está.
            assert_eq!(s.osir.contains("en paneles de 16 columnas"), m > 1, "{que}");
            assert_eq!(s.f32(0), bien(&b, n), "{que} {ops:?}");
            assert_eq!(s.f32(1), bien(&b, n), "{que}, peso {ops:?}");
            assert_eq!(s.f32(2), bien(&c, 3), "{que}, tres columnas {ops:?}");
        }
    }
}

#[test]
fn dos_productos_seguidos_pasan_por_uno_intermedio() {
    let (a, b, c) = (azar(12, 22), azar(20, 23), azar(10, 24));
    let h: Vec<f32> = (0..15).map(|i| (0..4).map(|j| a[i / 5 * 4 + j] * b[j * 5 + i % 5]).sum()).collect();
    let bien: Vec<f32> = (0..6).map(|i| (0..5).map(|j| h[i / 2 * 5 + j] * c[j * 2 + i % 2]).sum()).collect();
    let nodos = vec![nodo("MatMul", &["a", "b"], &["h"], &[]), nodo("MatMul", &["h", "c"], &["y"], &[])];
    let m = Modelo { opset: 13, nodos, entran: vec![("a", f(&[3, 4], &a)), ("b", f(&[4, 5], &b)), ("c", f(&[5, 2], &c))], pesos: vec![], salen: vec!["y"] };
    assert_eq!(corre(&m, &[]).f32(0), bien);
}

#[test]
fn el_resto_del_cuerpo_se_aplica_a_toda_la_salida_de_un_producto() {
    // Producto, sesgo y función: con las sumas en la salida, el resto va después, por franjas de
    // filas. Más de 1 MiB de salida, y formas que no llenan ni un bloque.
    for (m, k, n) in [(300, 3, 912), (37, 20, 50), (33, 40, 16), (9, 5, 17), (64, 64, 64)] {
        let (a, b, c) = (azar(m * k, 4), azar(k * n, 5), azar(n, 6));
        let d = |x: usize, y: usize| [x as u64, y as u64];
        let nodos = vec![nodo("Gemm", &["a", "b", "c"], &["h"], &[af("alpha", 2.0)]), nodo("Relu", &["h"], &["y"], &[])];
        let mo = Modelo { opset: 13, nodos, entran: vec![("a", f(&d(m, k), &a)), ("b", f(&d(k, n), &b)), ("c", f(&[n as u64], &c))], pesos: vec![], salen: vec!["y"] };
        let bien: Vec<f32> = (0..m * n).map(|i| (2.0 * (0..k).map(|j| a[i / n * k + j] * b[j * n + i % n]).sum::<f32>() + c[i % n]).max(0.0)).collect();
        for ops in DOS {
            assert!(corre(&mo, ops).f32(0) == bien, "{m} × {k} × {n} {ops:?}");
        }
    }
}

#[test]
fn las_convoluciones_dan_la_cuenta_directa() {
    let (h, w) = (11usize, 9usize);
    // Grupos, filtro, paso, dilatación y relleno (arriba, izquierda, abajo, derecha).
    type Caso = (usize, usize, usize, [usize; 2], [usize; 2], [usize; 2], [usize; 4]);
    let casos: [Caso; 5] = [
        (1, 4, 8, [3, 3], [1, 1], [1, 1], [1, 1, 1, 1]),
        (1, 3, 16, [1, 1], [1, 1], [1, 1], [0; 4]),
        (4, 4, 4, [3, 2], [2, 1], [1, 2], [0, 2, 1, 1]),
        (2, 4, 6, [5, 3], [1, 2], [2, 1], [4, 0, 4, 2]),
        (1, 1, 1, [11, 9], [1, 1], [1, 1], [0; 4]),
    ];
    for (g, ci, co, q, paso, dil, r) in casos {
        let (x, k, b) = (azar(2 * ci * h * w, 7), azar(co * (ci / g) * q[0] * q[1], 8), azar(co, 9));
        let (oh, ow) = ((h + r[0] + r[2] - dil[0] * (q[0] - 1) - 1) / paso[0] + 1, (w + r[1] + r[3] - dil[1] * (q[1] - 1) - 1) / paso[1] + 1);
        let mut bien = Vec::new();
        for i in 0..2 * co * oh * ow {
            let (l, c, y, z) = (i / (co * oh * ow), i / (oh * ow) % co, i / ow % oh, i % ow);
            let mut s = b[c];
            for d in 0..ci / g {
                for u in 0..q[0] * q[1] {
                    let (a, e) = ((y * paso[0] + u / q[1] * dil[0]).wrapping_sub(r[0]), (z * paso[1] + u % q[1] * dil[1]).wrapping_sub(r[1]));
                    if a < h && e < w {
                        s += k[(c * (ci / g) + d) * q[0] * q[1] + u] * x[((l * ci + c / (co / g) * (ci / g) + d) * h + a) * w + e];
                    }
                }
            }
            bien.push(s);
        }
        let v = |x: &[usize]| x.iter().map(|&x| x as i64).collect::<Vec<_>>();
        let d = |x: &[usize]| x.iter().map(|&x| x as u64).collect::<Vec<_>>();
        let ats = [ai("group", g as i64), ais("strides", &v(&paso)), ais("dilations", &v(&dil)), ais("pads", &v(&r))];
        for ops in DOS {
            let m = uno(11, "Conv", &ats, &[("x", f(&d(&[2, ci, h, w]), &x))], &[("k", f(&d(&[co, ci / g, q[0], q[1]]), &k)), ("b", f(&[co as u64], &b))], &["y"]);
            assert_eq!(corre(&m, ops).f32(0), bien, "grupos {g}, filtro {q:?} {ops:?}");
        }
    }
}

#[test]
fn la_normalizacion_y_el_reparto_van_por_los_ejes_que_dicen() {
    let x: Vec<f32> = azar(24, 10).iter().map(|v| v * 0.375 + 0.1).collect();
    let g = [1.5f32, -0.5, 2.0, 0.25];
    let d = doble(&x);
    // Por filas de `n` seguidos: los resta su media y los divide entre su desviación.
    let capa = |n: usize| -> (Vec<f64>, Vec<f64>) {
        let m: Vec<f64> = d.chunks(n).map(|c| c.iter().sum::<f64>() / n as f64).collect();
        let v: Vec<f64> = d.chunks(n).zip(&m).map(|(c, m)| c.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n as f64).collect();
        ((0..24).map(|i| (d[i] - m[i / n]) / (v[i / n] + 1e-5).sqrt() * f64::from(g[i % 4])).collect(), m)
    };
    let (e, m) = capa(24);
    let xt = ("x", f(&[2, 3, 4], &x));
    let (gt, vacio) = (("g", f(&[4], &g)), [] as [(&str, T); 0]);
    let s = corre(&uno(17, "LayerNormalization", &[ai("axis", 0)], &[xt.clone(), gt.clone()], &vacio, &["y", "m"]), &[]);
    s.cerca("LayerNormalization axis=0", 0, &e);
    s.cerca("su media", 1, &m);
    let (e, m) = capa(4);
    let s = corre(&uno(17, "LayerNormalization", &[], &[xt.clone(), gt.clone()], &vacio, &["y", "m"]), &[]);
    s.cerca("LayerNormalization", 0, &e);
    s.cerca("sus medias", 1, &m);
    // Con `stash_type` de 64 bits, la cuenta se hace en 64 y las medias salen en 64.
    let grande: Vec<f32> = d.iter().map(|x| (x * 0.001 + 1000.0) as f32).collect();
    let (dg, uno_) = (doble(&grande), ("g", f(&[1], &[1.0])));
    let m = dg.iter().sum::<f64>() / 24.0;
    let v = dg.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 24.0;
    let s = corre(&uno(17, "LayerNormalization", &[ai("axis", 0), ai("stash_type", 11), af("epsilon", 0.0)], &[("x", f(&[2, 3, 4], &grande)), uno_], &vacio, &["y", "m"]), &[]);
    s.cerca("stash_type de 64 bits", 0, &dg.iter().map(|x| (x - m) / v.sqrt()).collect::<Vec<_>>());
    assert!((f64::from_le_bytes(s.y[1][..].try_into().unwrap()) - m).abs() < 1e-11, "{m}");
    let r = (d.iter().map(|x| x * x).sum::<f64>() / 24.0 + 1e-5).sqrt();
    let s = corre(&uno(23, "RMSNormalization", &[ai("axis", 0)], &[xt.clone(), gt], &vacio, &["y"]), &[]);
    s.cerca("RMSNormalization axis=0", 0, &d.iter().enumerate().map(|(i, x)| x / r * f64::from(g[i % 4])).collect::<Vec<_>>());
    // Los que comparten reparto con `i`, según el eje.
    let reparto = |de: &dyn Fn(usize) -> usize| -> Vec<f64> { (0..24).map(|i| d[i].exp() / (0..24).filter(|&j| de(i) == de(j)).map(|j| d[j].exp()).sum::<f64>()).collect() };
    for (que, opset, ats, bien) in [
        ("eje 1", 13, vec![ai("axis", 1)], reparto(&|i| i / 12 * 4 + i % 4)),
        ("eje 0", 13, vec![ai("axis", 0)], reparto(&|i| i % 12)),
        ("último", 13, vec![], reparto(&|i| i / 4)),
        // Antes de la versión 13, el eje que falta es el 1 y junta los que le siguen.
        ("versión 11", 11, vec![], reparto(&|i| i / 12)),
        ("versión 11, eje 0", 11, vec![ai("axis", 0)], reparto(&|_| 0)),
    ] {
        for ops in DOS {
            corre(&uno(opset, "Softmax", &ats, std::slice::from_ref(&xt), &vacio, &["y"]), ops).cerca(&format!("Softmax, {que}"), 0, &bien);
        }
        let ln: Vec<f64> = bien.iter().map(|x| x.ln()).collect();
        corre(&uno(opset, "LogSoftmax", &ats, std::slice::from_ref(&xt), &vacio, &["y"]), &[]).cerca(&format!("LogSoftmax, {que}"), 0, &ln);
    }
}

#[test]
fn reducir_da_igual_por_filas_por_columnas_y_por_varios_ejes() {
    let forma = [3usize, 21, 2, 9];
    let n = forma.iter().product::<usize>();
    let x = azar(n, 11);
    let en = |i: usize| [i / 378, i / 18 % 21, i / 9 % 2, i % 9];
    for ejes in [vec![0], vec![1], vec![3], vec![0, 2], vec![1, 3], vec![0, 1, 2, 3]] {
        let sale: Vec<usize> = (0..4).map(|a| if ejes.contains(&a) { 1 } else { forma[a] }).collect();
        let mut grupos = vec![Vec::new(); sale.iter().product()];
        for (i, v) in x.iter().enumerate() {
            let c = en(i);
            grupos[(0..4).fold(0, |s, a| s * sale[a] + if ejes.contains(&a) { 0 } else { c[a] })].push(f64::from(*v));
        }
        let hace = |f: &dyn Fn(&[f64]) -> f64| grupos.iter().map(|g| f(g)).collect::<Vec<_>>();
        let ops = ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceL2", "ReduceSumSquare"];
        let salen = ["y0", "y1", "y2", "y3", "y4", "y5"];
        let nodos = ops.iter().zip(salen).map(|(o, y)| nodo(o, &["x", "e"], &[y], &[])).collect();
        let ejes_ = i(&ejes.iter().map(|&e| e as i64).collect::<Vec<_>>());
        let m = Modelo { opset: 18, nodos, entran: vec![("x", f(&forma.map(|d| d as u64), &x))], pesos: vec![("e", ejes_)], salen: salen.to_vec() };
        for op in DOS {
            let s = corre(&m, op);
            s.cerca("suma", 0, &hace(&|g| g.iter().sum()));
            s.cerca("media", 1, &hace(&|g| g.iter().sum::<f64>() / g.len() as f64));
            s.cerca("mayor", 2, &hace(&|g| g.iter().copied().fold(f64::MIN, f64::max)));
            s.cerca("menor", 3, &hace(&|g| g.iter().copied().fold(f64::MAX, f64::min)));
            s.cerca("norma", 4, &hace(&|g| g.iter().map(|x| x * x).sum::<f64>().sqrt()));
            s.cerca("cuadrados", 5, &hace(&|g| g.iter().map(|x| x * x).sum()));
        }
    }
}

#[test]
fn ordenar_respeta_los_empates_los_ceros_y_los_nan() {
    // Con repetidos, −0 y 0 iguales, y los NaN por encima de todo. 131 no llena los bloques.
    for n in [1usize, 7, 8, 9, 64, 131, 700] {
        let mut x = azar(n, 12);
        for (j, v) in [(3, -0.0), (5, f32::NAN), (6, 0.0), (20, f32::NEG_INFINITY), (99, f32::INFINITY), (100, f32::NAN)] {
            if j < n {
                x[j] = v;
            }
        }
        let peso = |v: f32| if v.is_nan() { (1, 0.0) } else { (0, v + 0.0) };
        let mut sube: Vec<usize> = (0..n).collect();
        sube.sort_by(|&a, &b| peso(x[a]).partial_cmp(&peso(x[b])).unwrap());
        let mut baja: Vec<usize> = (0..n).collect();
        baja.sort_by(|&a, &b| peso(x[b]).partial_cmp(&peso(x[a])).unwrap());
        for k in [1, n.min(10), n / 2 + 1, n] {
            let k = k.min(n);
            for (mayor, orden) in [(1, &baja), (0, &sube)] {
                let s = corre(&uno(11, "TopK", &[ai("largest", mayor)], &[("x", f(&[n as u64], &x))], &[("k", i(&[k as i64]))], &["v", "i"]), &[]);
                assert_eq!(s.i64(1), orden[..k].iter().map(|&j| j as i64).collect::<Vec<_>>(), "{n}, {k}, {mayor}");
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&s.f32(0)), bits(&orden[..k].iter().map(|&j| x[j]).collect::<Vec<_>>()), "{n}, {k}, {mayor}");
            }
        }
    }
    // `Unique` con el orden de aparición y con los valores ordenados.
    let x = [2.0f32, 1.0, 1.0, 3.0, 4.0, 3.0];
    for (ord, v, pri, inv, cu) in [(1, [1.0f32, 2.0, 3.0, 4.0], [1i64, 0, 3, 4], [1i64, 0, 0, 2, 3, 2], [2i64, 1, 2, 1]), (0, [2.0, 1.0, 3.0, 4.0], [0, 1, 3, 4], [0, 1, 1, 2, 3, 2], [1, 2, 2, 1])] {
        let s = corre(&uno(11, "Unique", &[ai("sorted", ord)], &[("x", f(&[6], &x))], &[], &["y", "p", "i", "c"]), &[]);
        assert!(s.n.iter().all(|&n| n == 4), "{:?}", s.n);
        assert_eq!((&s.f32(0)[..4], &s.i64(1)[..4], &s.i64(2)[..], &s.i64(3)[..4]), (&v[..], &pri[..], &inv[..], &cu[..]));
    }
}

#[test]
fn cuantizar_redondea_al_par_y_satura() {
    let x = [0.5f32, 1.5, 2.5, -0.5, -1.5, 254.5, 255.5, 1e9, -1e9, 0.499_999_97, 8_388_607.5, -2.5];
    let nodos = vec![nodo("QuantizeLinear", &["x", "s", "z"], &["y"], &[]), nodo("Round", &["x"], &["r"], &[]), nodo("DequantizeLinear", &["y", "s", "z"], &["w"], &[])];
    let pesos = vec![("s", f(&[1], &[1.0]).solo()), ("z", bytes(U8, &[], &[3]))];
    let s = corre(&Modelo { opset: 13, nodos, entran: vec![("x", f(&[12], &x))], pesos, salen: vec!["y", "r", "w"] }, &[]);
    let par: Vec<f32> = x.iter().map(|v| v.round_ties_even()).collect();
    assert_eq!(s.f32(1).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), par.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let q: Vec<u8> = par.iter().map(|v| (v + 3.0).clamp(0.0, 255.0) as u8).collect();
    assert_eq!(s.y[0], q);
    assert_eq!(s.f32(2), q.iter().map(|&v| f32::from(v) - 3.0).collect::<Vec<_>>());
}

#[test]
fn mover_datos_no_cambia_ningun_valor() {
    let forma = [5usize, 9, 11];
    let x: Vec<f32> = (0..495).map(|v| v as f32).collect();
    let xt = || ("x", f(&[5, 9, 11], &x));
    for p in [[0usize, 2, 1], [2, 0, 1], [1, 0, 2], [2, 1, 0]] {
        let d = p.map(|a| forma[a]);
        let bien: Vec<f32> = (0..495)
            .map(|i| {
                let c = [i / (d[1] * d[2]), i / d[2] % d[1], i % d[2]];
                let mut q = [0; 3];
                (0..3).for_each(|a| q[p[a]] = c[a]);
                x[(q[0] * 9 + q[1]) * 11 + q[2]]
            })
            .collect();
        assert_eq!(corre(&uno(13, "Transpose", &[ais("perm", &p.map(|a| a as i64))], &[xt()], &[], &["y"]), &[]).f32(0), bien, "{p:?}");
    }
    // Grupos de dos y de tres, que se entrelazan.
    for b in [2usize, 3] {
        let (c, h, w) = (2usize, 5usize, 13usize);
        let x = azar(b * b * c * h * w, 25);
        let bien: Vec<f32> = (0..x.len())
            .map(|i| {
                let (q, y, z) = (i / (h * b * w * b), i / (w * b) % (h * b), i % (w * b));
                x[(((y % b * b + z % b) * c + q) * h + y / b) * w + z / b]
            })
            .collect();
        let forma = [1, b * b * c, h, w].map(|d| d as u64);
        let m = uno(13, "DepthToSpace", &[ai("blocksize", b as i64)], &[("x", f(&forma, &x))], &[], &["y"]);
        assert_eq!(corre(&m, &[]).f32(0), bien, "grupos de {b}");
    }
    // Rellenos por los dos lados, más anchos que un registro.
    for (modo, de) in [
        ("reflect", (|v, n| if v < 0 { -v } else if v >= n { 2 * n - 2 - v } else { v }) as fn(i64, i64) -> i64),
        ("edge", |v, n| v.clamp(0, n - 1)),
        ("wrap", |v, n| v.rem_euclid(n)),
        ("constant", |v, n| if v < 0 || v >= n { -1 } else { v }),
    ] {
        let bien: Vec<f32> = (0..5 * 16 * 21)
            .map(|i| {
                let (a, b, c) = (i / (16 * 21), de(i / 21 % 16 - 4, 9), de(i % 21 - 7, 11));
                if b < 0 || c < 0 { 0.0 } else { x[((a * 9 + b) * 11 + c) as usize] }
            })
            .collect();
        let m = uno(19, "Pad", &[texto("mode", modo)], &[xt()], &[("p", i(&[0, 4, 7, 0, 3, 3]))], &["y"]);
        assert_eq!(corre(&m, &[]).f32(0), bien, "{modo}");
    }
    let mut s = corre(&uno(13, "Slice", &[], &[xt()], &[("a", i(&[-1, 1])), ("b", i(&[i64::MIN, 9])), ("e", i(&[2, 1])), ("p", i(&[-3, 2]))], &["y"]), &[]);
    let bien: Vec<f32> = (0..5 * 4 * 4).map(|i| x[(i / 16 * 9 + 1 + i / 4 % 4 * 2) * 11 + 10 - i % 4 * 3]).collect();
    assert_eq!(s.f32(0), bien);
    s = corre(&uno(16, "ScatterND", &[texto("reduction", "add")], &[xt()], &[("i", T { forma: vec![3, 2], ..i(&[0, 0, 4, 8, 0, 0]) }), ("u", f(&[3, 11], &[1.0; 33]))], &["y"]), &[]);
    let suma = |j: usize| [2.0, 0.0, 1.0][if j < 11 { 0 } else if j < 484 { 1 } else { 2 }];
    assert_eq!(s.f32(0), x.iter().enumerate().map(|(j, v)| v + suma(j)).collect::<Vec<_>>());
}

#[test]
fn las_operaciones_con_grafos_dentro_llevan_su_estado() {
    // Diez vueltas o hasta que pase de 40: suma `x` y guarda cada paso.
    let cuerpo = grafo(
        &[nodo("Add", &["a", "x"], &["b"], &[]), nodo("Less", &["b", "t"], &["s"], &[]), nodo("Identity", &["b"], &["p"], &[])],
        &[("t", f(&[1], &[40.0]).solo())],
        &[valor("v", Some((I64, &[]))), valor("c", Some((BOOL, &[]))), valor("a", Some((F32, &[])))],
        &["s", "b", "p"],
    );
    let nodos = vec![nodo("Loop", &["n", "", "i"], &["y", "z"], &[ag("body", &cuerpo)])];
    for (x, vueltas) in [(9.0f32, 5u64), (1.0, 10)] {
        let m = Modelo { opset: 16, nodos: nodos.clone(), entran: vec![("x", f(&[1], &[x]).solo()), ("i", f(&[1], &[0.0]).solo())], pesos: vec![("n", i(&[10]).solo())], salen: vec!["y", "z"] };
        let s = corre(&m, &[]);
        assert_eq!((s.f32(0), &s.n[..]), (vec![x * vueltas as f32], &[vueltas][..]));
        assert_eq!(s.f32(1)[..vueltas as usize], (1..=vueltas).map(|k| x * k as f32).collect::<Vec<_>>());
    }
    let rama = |op: &str| grafo(&[nodo(op, &["x"], &["r"], &[])], &[], &[], &["r"]);
    for (c, bien) in [(1u8, [2.0f32, 3.0]), (0, [-2.0, -3.0])] {
        let nodos = vec![nodo("If", &["c"], &["y"], &[ag("then_branch", &rama("Identity")), ag("else_branch", &rama("Neg"))])];
        let m = Modelo { opset: 16, nodos, entran: vec![("c", bytes(BOOL, &[], &[c])), ("x", f(&[2], &[2.0, 3.0]))], pesos: vec![], salen: vec!["y"] };
        assert_eq!(corre(&m, &[]).f32(0), bien);
    }
}

#[test]
fn una_red_recurrente_sigue_la_formula() {
    let (t, l, e, h) = (6usize, 2usize, 5usize, 4usize);
    let peque = |n, s| azar(n, s).iter().map(|v| v * 0.0625).collect::<Vec<f32>>();
    let (x, w, r, b) = (peque(t * l * e, 13), peque(4 * h * e, 14), peque(4 * h * h, 15), peque(8 * h, 16));
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let (mut ho, mut co, mut y) = (vec![0.0f64; l * h], vec![0.0f64; l * h], Vec::new());
    for s in 0..t {
        let antes = ho.clone();
        for i in 0..l * h {
            let (q, j) = (i / h, i % h);
            // Las puertas van en el orden entrada, salida, olvido y celda.
            let g = |p: usize| {
                let f = p * h + j;
                (0..e).map(|a| f64::from(w[f * e + a]) * f64::from(x[(s * l + q) * e + a])).sum::<f64>()
                    + (0..h).map(|a| f64::from(r[f * h + a]) * antes[q * h + a]).sum::<f64>()
                    + f64::from(b[f])
                    + f64::from(b[4 * h + f])
            };
            co[i] = sig(g(2)) * co[i] + sig(g(0)) * g(3).tanh();
            ho[i] = sig(g(1)) * co[i].tanh();
        }
        y.extend_from_slice(&ho);
    }
    let d = |x: &[usize]| x.iter().map(|&x| x as u64).collect::<Vec<_>>();
    let pesos = [("w", f(&d(&[1, 4 * h, e]), &w)), ("r", f(&d(&[1, 4 * h, h]), &r)), ("b", f(&d(&[1, 8 * h]), &b))];
    for ops in DOS {
        let s = corre(&uno(14, "LSTM", &[ai("hidden_size", h as i64)], &[("x", f(&d(&[t, l, e]), &x))], &pesos, &["y", "h", "c"]), ops);
        s.cerca("todos los pasos", 0, &y);
        s.cerca("el último", 1, &ho);
        s.cerca("la celda", 2, &co);
    }
}

#[test]
fn la_transformada_da_la_suma_directa() {
    for n in [8usize, 12, 17, 45] {
        let x: Vec<f32> = azar(n, 17).iter().map(|v| v * 0.125).collect();
        let bien: Vec<f64> = (0..2 * n)
            .map(|i| {
                let a = |j: usize| -2.0 * std::f64::consts::PI * ((i / 2 * j) % n) as f64 / n as f64;
                (0..n).map(|j| f64::from(x[j]) * if i % 2 == 0 { a(j).cos() } else { a(j).sin() }).sum()
            })
            .collect();
        let m = uno(20, "DFT", &[], &[("x", f(&[1, n as u64, 1], &x))], &[], &["y"]);
        corre(&m, &["--contract=reassoc"]).cerca(&format!("de {n}"), 0, &bien);
    }
}

#[test]
fn recortar_y_elegir_cajas() {
    // Sobre un plano `2·f + c`, la interpolación da el valor justo en el centro de cada casilla.
    let x: Vec<f32> = (0..2 * 100).map(|i| (i % 100 / 10 * 2 + i % 10) as f32 + (i / 100 * 50) as f32).collect();
    let caja = [1.0f32, 2.0, 5.0, 8.0];
    let bien: Vec<f64> = (0..2 * 6).map(|i| 2.0 * (2.0 + (f64::from(i / 2 % 3) + 0.5) * 2.0 - 0.5) + 1.0 + (f64::from(i % 2) + 0.5) * 2.0 - 0.5 + f64::from(i / 6 * 50)).collect();
    for muestras in [2, 0] {
        let ats = [ai("output_height", 3), ai("output_width", 2), ai("sampling_ratio", muestras)];
        let s = corre(&uno(16, "RoiAlign", &ats, &[("x", f(&[1, 2, 10, 10], &x)), ("r", f(&[1, 4], &caja))], &[("i", i(&[0]))], &["y"]), &[]);
        s.cerca(&format!("RoiAlign con {muestras}"), 0, &bien);
    }
    // La segunda caja se solapa con la primera, que tiene menos nota; la tercera va aparte.
    let cajas = f(&[1, 3, 4], &[0.0, 0.0, 1.0, 1.0, 0.0, 0.1, 1.0, 1.1, 0.0, 10.0, 1.0, 11.0]);
    let limite = [("m", i(&[3])), ("u", f(&[1], &[0.5]))];
    let s = corre(&uno(11, "NonMaxSuppression", &[], &[("b", cajas), ("p", f(&[1, 1, 3], &[0.6, 0.9, 0.5]))], &limite, &["y"]), &[]);
    assert_eq!((s.n[0], &s.i64(0)[..6]), (2, &[0, 0, 1, 0, 0, 2][..]));
}

/// La misma imagen de 9 x 12 en cada formato: qué es, el resumen de los píxeles RGB que da Pillow y el fichero.
/// Menos las tres últimas, que pierden, todas son `[20x, 25y, 7xy]`.
const IMAGENES: [(&str, u64, &str); 9] = [
    ("BMP", 0x48ca30a76b60adad, "424d7a0100000000000036000000280000000c00000009000000010018000000000044010000c40e0000c40e0000000000000000000000c80038c81470c828a8c83ce0c85018c86450c87888c88cc0c8a0f8c8b430c8c868c8dc00af0031af1462af2893af3cc4af50f5af6426af7857af8c88afa0b9afb4eaafc81bafdc0096002a96145496287e963ca89650d29664fc967826968c5096a07a96b4a496c8ce96dc007d00237d14467d28697d3c8c7d50af7d64d27d78f57d8c187da03b7db45e7dc8817ddc0064001c641438642854643c7064508c6464a86478c4648ce064a0fc64b41864c83464dc004b00154b142a4b283f4b3c544b50694b647e4b78934b8ca84ba0bd4bb4d24bc8e74bdc0032000e32141c32282a323c38325046326454327862328c7032a07e32b48c32c89a32dc0019000719140e192815193c1c19502319642a197831198c3819a03f19b44619c84d19dc00000000001400002800003c00005000006400007800008c0000a00000b40000c80000dc"),
    ("PPM", 0x48ca30a76b60adad, "50360a313220390a3235350a0000001400002800003c00005000006400007800008c0000a00000b40000c80000dc000000190014190728190e3c191550191c64192378192a8c1931a01938b4193fc81946dc194d00320014320e28321c3c322a5032386432467832548c3262a03270b4327ec8328cdc329a004b00144b15284b2a3c4b3f504b54644b69784b7e8c4b93a04ba8b44bbdc84bd2dc4be700640014641c2864383c645450647064648c7864a88c64c4a064e0b464fcc86418dc6434007d00147d23287d463c7d69507d8c647daf787dd28c7df5a07d18b47d3bc87d5edc7d8100960014962a2896543c967e5096a86496d27896fc8c9626a09650b4967ac896a4dc96ce00af0014af3128af623caf9350afc464aff578af268caf57a0af88b4afb9c8afeadcaf1b00c80014c83828c8703cc8a850c8e064c81878c8508cc888a0c8c0b4c8f8c8c830dcc868"),
    ("PNG", 0x48ca30a76b60adad, "89504e470d0a1a0a0000000d494844520000000c00000009080200000089da5a030000004b4944415478da63646060102184581824191818d8f123b8223e3c085991282e84a648062bc254a48c8adc181894b12ad26260d06260b08031b47029324446581559303018323058c0902f0053130aa2cee422ef0000000049454e44ae426082"),
    ("TIFF", 0x48ca30a76b60adad, "49492a0068010000800020414810a2043c811420464811e2048c8128204b48132204dc8100032000a0640e280c83878190a940321c3206446780c8a9181918a8032385a0647ec80c919b81926800651c1903850320e0f0642a280c8706419118f0322a2306462500c8e0b4191f9903246370649a0012e384b0a8a0962a1e12c7e5025950c84b349e0967e4612d26a025aa1684b5eb2096d26e12dce0086050c81c14190703c32150a06438190c88c3c191508c323114064702d0c8fc6419030dc320d0007d8e1f446283e918787d34940fb983eabcf07d69230faf5501f430b43e8ed907d2f370fa810025a3896150a12c541e258fc504b2a0c896691e12cfc462584ca04b14168963d3212ca46e2599c0057c715e31142bcc43c57a4ca0af621915ef53c2bc4c4615e2b940579105a15e5c990579d46e15e0d8008b0286407014190380786415028190700c8640303c19028118641105019060168641f064190181b8640d0808000a0000010300010000000c0000000101030001000000090000000201030003000000e601000003010300010000000500000006010300010000000200000011010400010000000800000015010300010000000300000016010300010000000900000017010400010000005f0100001c010300010000000100000000000000080008000800"),
    ("WebP sin pérdida", 0x48ca30a76b60adad, "524946464e000000574542505650384c420000002f0b000200b93244f43f76c58fe87f4041db368c698c3fd53f044381b4b6954aa2dd19403bd94d6836b3310184d10dd0fd403648f02a9a010a9a0b809d900c000e1f"),
    ("JPEG 2000", 0x48ca30a76b60adad, "0000000c6a5020200d0a870a00000014667479706a703220000000006a7032200000002d6a7032680000001669686472000000090000000c0003070700000000000f636f6c7201000000000010000001266a703263ff4fff51002f00000000000c0000000900000000000000000000000c0000000900000000000000000003070101070101070101ff52000c00000001000304040001ff5c000d4040484850484850484850ff640025000143726561746564206279204f70656e4a5045472076657273696f6e20322e352e34ff90000a0000000000a50001ff93df80280940b8d78ddf802006429eebdf803007b508a5ee27c07c218008ff7f80cfc0123ed0381f38200b75bd3f0b1dc7097fc3ea04001592cdd780c7da151f6834fcc200141f3e5a5e1a10c460bf0f4341496ff913af107db933577fc1f385002c5f7a4e7f80c7da231f685cfcc3002483848f0e4043898cf8a5322b9b02ff7f249cbfb6c0f6c91a955a902f01113a8628cff2c40fff7fffd9"),
    ("JPEG", 0xa220eb156b98adf8, "ffd8ffe000104a46494600010100000100010000ffdb0043000d090a0b0a080d0b0a0b0e0e0d0f13201513121213271c1e17202e2931302e292d2c333a4a3e333646372c2d405741464c4e525352323e5a615a50604a51524fffdb0043010e0e0e131113261515264f352d354f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4fffc00011080009000c03012200021101031101ffc4001500010100000000000000000000000000000504ffc40021100001030109000000000000000000000001000205030411212333728191f0ffc4001501010100000000000000000000000000000004ffc4001e110001040105000000000000000000000001000203051104122131a1ffda000c03010002110311003f000a3e0410096e09ba504c0c19439372bec3a4cdc136df74a47ea0b6304019e3dca55584bb7b5fffd9"),
    ("JPEG progresivo", 0x3099018901151ac6, "ffd8ffe000104a46494600010100000100010000ffdb0043000d090a0b0a080d0b0a0b0e0e0d0f13201513121213271c1e17202e2931302e292d2c333a4a3e333646372c2d405741464c4e525352323e5a615a50604a51524fffdb0043010e0e0e131113261515264f352d354f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4fffc20011080009000c03011100021101031101ffc4001500010100000000000000000000000000000403ffc4001801000203000000000000000000000000000205010306ffda000c03010002100310000001040b8595eacf3819ff00ffc4001810000203000000000000000000000000000003010231ffda00080101000105025a08414c3fffc4001811000301010000000000000000000000000002032131ffda0008010301013f0195c5be111387ffc4001d1100020201050000000000000000000000000102031132414371a1ffda0008010201013f018624b2c72ad6de9c6bb2dd6cffc400161000030000000000000000000000000000001031ffda0008010100063f0223ffc400191001000203000000000000000000000000000111316171ffda0008010100013f21d2828c5d43ffda000c030100020003000000108e9fffc4001811000301010000000000000000000000000001113141ffda0008010301013f109c487f468ccfffc4001b110100020203000000000000000000000001002111b18191a1ffda0008010201013f1039bd114b3c81eae1e6d335b44fffc4001b1001010001050000000000000000000000010021118191a1f0ffda0008010100013f10041708e71ddd2e9af38bffd9"),
    ("WebP", 0x99dcf181f9af0b57, "5249464664000000574542505650382058000000d001009d012a0c00090002804225b00274010eb1b1da0000fef9fd7234d6728fd635d67384c5527d4c84721753258f5833fe394bf6959d0adff36c6b7c3086f6ed6189a7d3ffc1bd06fe07fb2f394e4b5fe5710ebcfa0000"),
];

#[test]
fn abrir_imagenes_da_los_pixeles_de_cada_formato() {
    let resume = |b: &[u8]| b.iter().fold(0xcbf2_9ce4_8422_2325u64, |r, &x| (r ^ u64::from(x)).wrapping_mul(0x100_0000_01b3));
    let lee = |k: usize| -> Vec<u8> { (0..IMAGENES[k].2.len() / 2).map(|i| u8::from_str_radix(&IMAGENES[k].2[2 * i..2 * i + 2], 16).unwrap()).collect() };
    // Detrás de cada imagen sobran bytes a cero, como cuando la entrada se hace para la más grande.
    let entra = |mut b: Vec<u8>, n: usize| {
        b.resize(n, 0);
        bytes(U8, &[n as u64], &b)
    };
    let nombres = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
    let mut entran: Vec<(&str, T)> = (0..9).map(|k| (nombres[k], entra(lee(k), 640 + k))).collect();
    // Un PNG al que le cambia un bit de los datos.
    let mut rota = lee(2);
    let n = rota.len();
    rota[n / 2] ^= 4;
    entran.push(("j", entra(rota, n)));
    let mut nodos: Vec<Vec<u8>> = (0..9).map(|k| nodo("ImageDecoder", &[nombres[k]], &[["o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8"][k]], &[])).collect();
    nodos.push(nodo("ImageDecoder", &["g"], &["bgr"], &[texto("pixel_format", "BGR")]));
    nodos.push(nodo("ImageDecoder", &["a"], &["gris"], &[texto("pixel_format", "Grayscale")]));
    nodos.push(nodo("ImageDecoder", &["j"], &["rota"], &[]));
    nodos.push(nodo("ImageDecoder", &["c"], &["otra"], &[]));
    // Todas juntas, y detrás la que no se abre y la que no mide lo que dice el modelo.
    nodos.push(nodo("Concat", &["o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8", "bgr", "rota"], &["y"], &[ai("axis", 0)]));
    nodos.push(nodo("Cast", &["otra"], &["z"], &[ai("to", F32 as i64)]));
    let m = Modelo { opset: 20, nodos, entran, pesos: vec![], salen: vec!["y", "gris", "z"] };
    let formas: Vec<String> = (0..9).map(|k| format!("o{k}")).chain(["bgr".into(), "rota".into()]).map(|n| format!("{n}:9x12x3")).collect();
    let s = corre(&m, &[&format!("--shapes={},gris:9x12x1,otra:9x13x3", formas.join(","))]);
    let partes: Vec<&[u8]> = s.y[0].chunks(9 * 12 * 3).collect();
    let bien: Vec<u8> = (0..9u32).flat_map(|y| (0..12u32).flat_map(move |x| [20 * x, 25 * y, 7 * x * y].map(|v| v as u8))).collect();
    for (k, (nombre, suma, _)) in IMAGENES.iter().enumerate() {
        assert!(k > 5 || partes[k] == bien, "{nombre}");
        assert_eq!(resume(partes[k]), *suma, "{nombre}");
    }
    assert!(partes[9].chunks(3).zip(partes[6].chunks(3)).all(|(a, b)| [a[2], a[1], a[0]] == b));
    assert!(partes[10].iter().all(|&v| v == 0) && s.f32(2).iter().all(|&v| v == 0.0));
    assert_eq!(resume(&s.y[1]), 0xd2de_50de_0325_8bb9);
    let mide: Vec<[u64; 2]> = s.n.chunks(2).map(|c| [c[0], c[1]]).collect();
    assert_eq!(mide, [[[9, 12]; 11].as_slice(), &[[0, 0], [9, 12]]].concat());
}

#[test]
fn el_azar_depende_solo_de_la_semilla() {
    let nodos = vec![nodo("RandomUniform", &[], &["y"], &[ais("shape", &[4000]), af("low", -1.0), af("high", 3.0)]), nodo("RandomNormal", &[], &["z"], &[ais("shape", &[4000])])];
    let m = Modelo { opset: 22, nodos, entran: vec![], pesos: vec![], salen: vec!["y", "z"] };
    let (a, b) = (corre(&m, &[]), corre(&m, &[]));
    assert_eq!(a.y, b.y);
    let media = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
    let (u, n) = (a.f32(0), a.f32(1));
    assert!(u.iter().all(|v| (-1.0..3.0).contains(v)) && (media(&u) - 1.0).abs() < 0.1, "{}", media(&u));
    let var = n.iter().map(|v| v * v).sum::<f32>() / 4000.0;
    assert!(media(&n).abs() < 0.1 && (var - 1.0).abs() < 0.15, "{} {var}", media(&n));
}

#[test]
fn los_enteros_y_los_bits_no_pasan_por_flotantes() {
    let a: [i32; 6] = [i32::MAX, -7, 7, i32::MIN + 1, 16_777_217, -1];
    let b: [i32; 6] = [1, 2, -2, -1, 1, 3];
    let e = |x: &[i32]| T { tipo: I32, forma: vec![6], datos: x.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let salen = ["y0", "y1", "y2", "y3", "y4"];
    let nodos = ["Add", "Div", "Mod", "BitwiseXor", "Max"].iter().zip(salen).map(|(o, y)| nodo(o, &["a", "b"], &[y], &[])).collect();
    let s = corre(&Modelo { opset: 18, nodos, entran: vec![("a", e(&a)), ("b", e(&b))], pesos: vec![], salen: salen.to_vec() }, &[]);
    let hace = |f: fn(i32, i32) -> i32| a.iter().zip(b).map(|(&a, b)| f(a, b)).collect::<Vec<_>>();
    assert_eq!(s.i32(0), hace(i32::wrapping_add));
    assert_eq!(s.i32(1), hace(|a, b| a / b));
    // `Mod` de enteros lleva el signo del divisor.
    assert_eq!(s.i32(2), hace(|a, b| ((i64::from(a) % i64::from(b) + i64::from(b)) % i64::from(b)) as i32));
    assert_eq!(s.i32(3), hace(|a, b| a ^ b));
    assert_eq!(s.i32(4), hace(i32::max));
}

fn importa_mal(b: &[u8]) -> Option<String> {
    importa_mal_con(b, &[])
}

fn importa_mal_con(b: &[u8], opciones: &[&str]) -> Option<String> {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("m.onnx"), b).unwrap();
    let o = osirc(&[&["import-model", "--shapes=auto", "m.onnx", "-o", "m.osir"], opciones].concat(), d.path());
    let e = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.code().is_some_and(|c| c < 100) && !e.contains("panicked") && !e.contains("internal compiler error"), "{:?} {e}", o.status);
    (!o.status.success()).then_some(e)
}

#[test]
fn lo_que_no_se_puede_hacer_se_dice() {
    let x = || ("x", f(&[3, 4], &azar(12, 18)));
    for (dice, m) in [
        ("--shapes=y:ALTOxANCHOx3", uno(20, "ImageDecoder", &[], &[("x", bytes(U8, &[4], &[1, 2, 3, 4]))], &[], &["y"])),
        ("--shapes=y:ALTOxANCHOx1", uno(20, "ImageDecoder", &[texto("pixel_format", "Grayscale")], &[("x", bytes(U8, &[4], &[1, 2, 3, 4]))], &[], &["y"])),
        ("CMYK", uno(20, "ImageDecoder", &[texto("pixel_format", "CMYK")], &[("x", bytes(U8, &[4], &[1, 2, 3, 4]))], &[], &["y"])),
        ("uint8", uno(20, "ImageDecoder", &[], &[x()], &[], &["y"])),
        ("NoExiste", uno(20, "NoExiste", &[], &[x()], &[], &["y"])),
        ("MatMul", uno(13, "MatMul", &[], &[x(), ("w", f(&[3, 4], &azar(12, 19)))], &[], &["y"])),
        ("Reshape", uno(13, "Reshape", &[], &[x()], &[("s", i(&[5, -1]))], &["y"])),
        ("Concat", uno(13, "Concat", &[ai("axis", 7)], &[x()], &[], &["y"])),
        ("stash_type", uno(17, "LayerNormalization", &[ai("stash_type", 7)], &[x(), ("g", f(&[4], &[1.0; 4]))], &[], &["y"])),
        ("Gelu", uno(20, "Gelu", &[texto("approximate", "otra")], &[x()], &[], &["y"])),
    ] {
        let e = importa_mal(&m.proto()).unwrap_or_else(|| panic!("lo acepta: {dice}"));
        assert!(e.contains(dice), "`{dice}` no sale en: {e}");
    }
}

#[test]
fn un_fichero_estropeado_no_rompe_el_importador() {
    let nodos = vec![nodo("Conv", &["x", "k"], &["h"], &[ais("pads", &[1, 1, 1, 1])]), nodo("Reshape", &["h", "s"], &["g"], &[]), nodo("Softmax", &["g"], &["y"], &[ai("axis", 1)])];
    let pesos = vec![("k", f(&[2, 1, 3, 3], &azar(18, 20))), ("s", i(&[1, -1]))];
    let bien = Modelo { opset: 13, nodos, entran: vec![("x", f(&[1, 1, 4, 4], &azar(16, 21)))], pesos, salen: vec!["y"] }.proto();
    assert!(importa_mal(&bien).is_none());
    let mut s = 1u64;
    for v in 0..160 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let mut b = bien.clone();
        let j = (s >> 33) as usize % b.len();
        match v % 3 {
            0 => b.truncate(j),
            1 => b[j] ^= 1 << (s >> 20 & 7),
            _ => b[j] = 255,
        }
        importa_mal(&b);
    }
}

// ----- `--simplify` -----------------------------------------------------------------------------

/// Cuántos canales y nodos dice que ha quitado, y cuántos números de pesos quedan de los que había.
fn quitado(s: &Sale) -> [u64; 4] {
    let l = s.osir.lines().find(|l| l.contains("Simplificado")).expect("falta el resumen");
    let n: Vec<u64> = l.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
    if l.contains("no había nada") { [0; 4] } else { [n[0], n[1], n[4], n[3]] }
}

/// Lo mismo con la opción y sin ella. Con enteros pequeños tiene que ser exacto.
fn compara(que: &str, m: &Modelo, error: f64) -> [u64; 4] {
    let mut r = [0; 4];
    for ops in DOS {
        let bien = corre(m, ops);
        assert!(!bien.osir.contains("Simplificado"), "{que}: sin la opción no se toca nada");
        let s = corre(m, &[ops, &["--simplify"]].concat());
        r = quitado(&s);
        // En orden solo se mueven ceros: los números son los mismos.
        let error = if ops.is_empty() { 0.0 } else { error };
        for k in 0..m.salen.len() {
            let (a, b) = (bien.f32(k), s.f32(k));
            assert_eq!(a.len(), b.len(), "{que} {ops:?}");
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert!(a == b || f64::from((a - b).abs()) <= error * f64::from(a.abs()).max(1.0), "{que} {ops:?} salida {k} [{i}]: {b} y sin simplificar {a}");
            }
        }
    }
    r
}

/// Un peso `[sale, entra, k, k]` con las salidas y las entradas que se digan a cero.
fn nucleo(sale: usize, entra: usize, k: usize, semilla: u64, cero_sale: &[usize], cero_entra: &[usize]) -> T {
    let mut w = azar(sale * entra * k * k, semilla);
    for (i, x) in w.iter_mut().enumerate() {
        let (s, e) = (i / (entra * k * k), i / (k * k) % entra);
        if cero_sale.contains(&s) || cero_entra.contains(&e) {
            *x = 0.0;
        }
    }
    f(&[sale as u64, entra as u64, k as u64, k as u64], &w)
}

fn pads(p: i64) -> Vec<u8> {
    ais("pads", &[p; 4])
}

#[test]
fn simplify_quita_los_canales_que_no_aportan() {
    // Dos salidas a cero, una con sesgo positivo y otra negativo, y una entrada que no lee nadie.
    let mo = |ultima: Vec<Vec<u8>>, con_borde: bool| Modelo {
        opset: 13,
        nodos: [vec![nodo("Conv", &["x", "w", "b"], &["a"], &[pads(1)]), nodo("Relu", &["a"], &["r"], &[]), nodo("Conv", &["r", "v", "d"], &["y"], &[pads(i64::from(con_borde))])], ultima].concat(),
        entran: vec![("x", f(&[2, 3, 9, 7], &azar(2 * 3 * 63, 1)))],
        pesos: vec![("w", nucleo(8, 3, 3, 2, &[1, 5], &[])), ("b", f(&[8], &[1.0, 4.0, -2.0, 0.0, 3.0, -4.0, 1.0, 2.0])), ("v", nucleo(4, 8, 3, 3, &[], &[6])), ("d", f(&[4], &azar(4, 4)))],
        salen: vec!["y"],
    };
    // Sin borde, los tres canales se van; el valor constante pasa al sesgo.
    let r = compara("sin borde", &mo(vec![], false), 0.0);
    assert_eq!(r, [3, 0, 5 * 27 + 5 + 4 * 5 * 9 + 4, 8 * 27 + 8 + 4 * 8 * 9 + 4]);
    // Con borde, el constante distinto de cero no es igual en toda la imagen y se queda.
    assert_eq!(compara("con borde", &mo(vec![], true), 0.0)[0], 2);
    // Dos lectores con el mismo peso: se corta una vez y lo siguen compartiendo.
    let mut m = mo(vec![nodo("Neg", &["r"], &["q"], &[]), nodo("Conv", &["q", "v"], &["z"], &[])], false);
    m.salen.push("z");
    assert_eq!(compara("peso compartido", &m, 0.0), [3, 0, 5 * 27 + 5 + 4 * 5 * 9 + 4 + 4, 8 * 27 + 8 + 4 * 8 * 9 + 4]);
    // Si alguien más mira el tensor de una forma que no se conoce, no se toca.
    let mut m = mo(vec![nodo("Softmax", &["r"], &["z"], &[ai("axis", 1)])], false);
    m.salen.push("z");
    assert_eq!(compara("otro lector", &m, 1e-6)[0], 0);
    // Ni si es una salida.
    let mut m = mo(vec![], false);
    m.salen.push("r");
    assert_eq!(compara("es una salida", &m, 0.0)[0], 0);
}

#[test]
fn simplify_sigue_los_canales_por_toda_la_red() {
    // Un residuo con atención por canal, normalización, convolución por canal, dos ramas juntas y un
    // cambio de tamaño que dice cuántos canales hay.
    let c = 8;
    let cero = &[2, 7];
    let n = vec![
        nodo("Conv", &["x", "w0", "b0"], &["a"], &[]),
        nodo("BatchNormalization", &["a", "e", "s", "m", "v"], &["n"], &[]),
        nodo("HardSwish", &["n"], &["h"], &[]),
        nodo("Conv", &["h", "wd", "bd"], &["d"], &[ai("group", c as i64), pads(1)]),
        nodo("GlobalAveragePool", &["d"], &["g"], &[]),
        nodo("Conv", &["g", "w1"], &["s1"], &[]),
        nodo("HardSigmoid", &["s1"], &["s2"], &[]),
        nodo("Mul", &["d", "s2"], &["p"], &[]),
        nodo("Add", &["p", "d"], &["q"], &[]),
        nodo("Resize", &["q", "", "", "tam"], &["t"], &[texto("mode", "nearest"), texto("coordinate_transformation_mode", "asymmetric"), texto("nearest_mode", "floor")]),
        nodo("Conv", &["t", "w2"], &["f1"], &[]),
        nodo("PRelu", &["t", "pe"], &["f2"], &[]),
        nodo("Concat", &["f1", "f2"], &["j"], &[ai("axis", 1)]),
        nodo("Add", &["sc", "j"], &["k"], &[]),
        nodo("Conv", &["k", "w3", "b3"], &["y"], &[pads(1)]),
    ];
    let escala: Vec<f32> = (0..c).map(|i| if i == 4 { 0.0 } else { 1.0 + i as f32 }).collect();
    let m = Modelo {
        opset: 14,
        nodos: n,
        entran: vec![("x", f(&[1, 3, 6, 5], &azar(90, 1)))],
        pesos: vec![
            ("w0", nucleo(c, 3, 1, 2, cero, &[])),
            ("b0", f(&[8], &[1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 3.0, 0.0])),
            ("e", f(&[8], &escala)),
            ("s", f(&[8], &[0.0; 8])),
            ("m", f(&[8], &[0.0; 8])),
            ("v", f(&[8], &[1.0; 8])),
            ("wd", nucleo(c, 1, 3, 5, &[], &[])),
            ("bd", f(&[8], &[0.0; 8])),
            ("w1", nucleo(c, c, 1, 6, &[1], &[])),
            ("tam", i(&[1, 8, 12, 10])),
            ("w2", nucleo(4, c, 1, 7, &[3], &[0])),
            ("pe", f(&[8, 1, 1], &azar(8, 8))),
            ("sc", f(&[1, 12, 1, 1], &[0.0; 12])),
            ("w3", nucleo(2, 12, 3, 9, &[], &[11])),
            ("b3", f(&[2], &[1.0, -1.0])),
        ],
        salen: vec!["y"],
    };
    // Los canales 2 y 7 salen a cero y el 4 lo anula la normalización: tres en todo el residuo, uno en
    // `f1` y los cuatro en la unión. Los tamaños del `Resize` también bajan.
    assert_eq!(compara("la red entera", &m, 2e-5), [8, 0, 293, 482]);
}

#[test]
fn simplify_quita_ramas_enteras_y_nodos_repetidos() {
    let nodos = |suma: &str| {
        vec![
            nodo("Conv", &["x", "w"], &["a"], &[pads(1)]),
            // Una rama con todos los pesos a cero y su sesgo: siempre lo mismo.
            nodo("Conv", &["a", "c1", "b1"], &["r1"], &[pads(1)]),
            nodo("Sigmoid", &["r1"], &["r2"], &[]),
            nodo("Conv", &["r2", "c2", "b2"], &["r3"], &[]),
            nodo(suma, &["a", "r3"], &["s"], &[]),
            // Dos veces la misma cuenta, y otra cuya salida se ve desde fuera.
            nodo("Tanh", &["s"], &["t1"], &[]),
            nodo("Tanh", &["s"], &["t2"], &[]),
            nodo("Tanh", &["s"], &["z"], &[]),
            nodo("Sub", &["t1", "s"], &["u1"], &[]),
            nodo("Sub", &["t2", "s"], &["u2"], &[]),
            nodo("Add", &["u1", "u2"], &["y"], &[]),
        ]
    };
    for suma in ["Add", "Mul"] {
        let m = Modelo {
            opset: 14,
            nodos: nodos(suma),
            entran: vec![("x", f(&[1, 2, 5, 5], &azar(50, 1)))],
            pesos: vec![("w", nucleo(4, 2, 3, 2, &[], &[])), ("c1", nucleo(4, 4, 3, 0, &[0, 1, 2, 3], &[])), ("b1", f(&[4], &[1.0, 2.0, -1.0, 0.0])), ("c2", nucleo(4, 4, 1, 0, &[0, 1, 2, 3], &[])), ("b2", f(&[4], &[3.0, 1.0, 2.0, 5.0]))],
            salen: vec!["y", "z"],
        };
        let r = compara(suma, &m, 1e-6);
        // Tres nodos de la rama, y de los repetidos, un `Tanh` y un `Sub`.
        assert_eq!((r[1], r[2]), (5, 4 * 2 * 9 + 4), "{suma}");
    }
}

#[test]
fn simplify_sigue_el_valor_exacto_de_lo_constante() {
    // Los canales 0 y 2 de `c`, `d` y `h`, y todos los de `k`, valen siempre lo mismo, y no es cero.
    let m = Modelo {
        opset: 14,
        nodos: vec![
            nodo("Conv", &["x", "wc", "bc"], &["c"], &[]),
            nodo("Conv", &["x", "wd", "bc"], &["d"], &[]),
            nodo("Conv", &["x", "wh", "bc"], &["h"], &[]),
            nodo("Conv", &["x", "wk", "bc"], &["k"], &[]),
            // La normalización cambia el valor.
            nodo("BatchNormalization", &["c", "e", "s", "m", "v"], &["n"], &[]),
            nodo("Conv", &["n", "w1"], &["y0"], &[]),
            // En el borde, la media con ceros ya no es la misma.
            nodo("AveragePool", &["d"], &["p"], &[ais("kernel_shape", &[3, 3]), pads(1), ai("count_include_pad", 1)]),
            nodo("Conv", &["p", "w1"], &["y1"], &[]),
            // Aquí `k` es quien da el tamaño: no se puede cambiar por un número por canal.
            nodo("Conv", &["x", "wg"], &["g"], &[]),
            nodo("Add", &["k", "g"], &["y2"], &[]),
            // Aquí el tamaño lo da `h`, y `k` sobra.
            nodo("Mul", &["h", "k"], &["y3"], &[]),
            // La misma operación con otro atributo no es la misma.
            nodo("LeakyRelu", &["x"], &["l1"], &[af("alpha", 0.5)]),
            nodo("LeakyRelu", &["x"], &["l2"], &[af("alpha", 0.25)]),
            nodo("Sub", &["l1", "l2"], &["y4"], &[]),
        ],
        entran: vec![("x", f(&[1, 2, 4, 4], &azar(32, 1)))],
        pesos: vec![
            ("wc", nucleo(4, 2, 1, 2, &[0, 2], &[])),
            ("wd", nucleo(4, 2, 1, 6, &[0, 2], &[])),
            ("wh", nucleo(4, 2, 1, 7, &[0, 2], &[])),
            ("wk", nucleo(4, 2, 1, 3, &[0, 1, 2, 3], &[])),
            ("bc", f(&[4], &[3.0, 1.0, -2.0, 5.0])),
            ("e", f(&[4], &[4.0, 1.0, 6.0, 3.0])),
            ("s", f(&[4], &[1.0, 0.0, 2.0, 1.0])),
            ("m", f(&[4], &[1.0, 2.0, 0.0, 0.0])),
            ("v", f(&[4], &[4.0, 1.0, 4.0, 1.0])),
            ("w1", nucleo(3, 4, 1, 4, &[], &[])),
            ("wg", nucleo(4, 2, 4, 5, &[], &[])),
        ],
        salen: vec!["y0", "y1", "y2", "y3", "y4"],
    };
    // Se van los dos canales de `c`, que no pasan por ningún borde.
    assert_eq!(compara("valores constantes", &m, 1e-5)[0], 2);
}

#[test]
fn simplify_no_toca_lo_que_no_entiende() {
    let x = || vec![("x", f(&[1, 4, 6, 6], &azar(144, 1)))];
    let base = |fin: Vec<Vec<u8>>, pesos: Vec<(&'static str, T)>, salen: Vec<&'static str>| Modelo {
        opset: 14,
        nodos: [vec![nodo("Conv", &["x", "w", "b"], &["a"], &[])], fin].concat(),
        entran: x(),
        pesos: [vec![("w", nucleo(6, 4, 1, 2, &[1, 2], &[])), ("b", f(&[6], &[1.0, 2.0, 0.0, 1.0, 0.0, 3.0]))], pesos].concat(),
        salen,
    };
    // Una forma que se lee al importar, una vuelta por otra disposición, grupos y un subgrafo.
    let casos = vec![
        ("Shape", vec![nodo("Conv", &["a", "v"], &["c"], &[]), nodo("Shape", &["a"], &["f"], &[]), nodo("Reshape", &["a", "f"], &["d"], &[]), nodo("ReduceSum", &["d", "ej"], &["e"], &[]), nodo("Add", &["c", "e"], &["y"], &[])], vec![("v", nucleo(6, 6, 1, 3, &[], &[])), ("ej", i(&[1]))]),
        ("Transpose", vec![nodo("Transpose", &["a"], &["t"], &[ais("perm", &[0, 2, 3, 1])]), nodo("Transpose", &["t"], &["y"], &[ais("perm", &[0, 3, 1, 2])])], vec![]),
        ("grupos", vec![nodo("Conv", &["a", "v"], &["y"], &[ai("group", 2)])], vec![("v", nucleo(4, 3, 1, 3, &[], &[]))]),
        ("reduce los canales", vec![nodo("ReduceMean", &["a"], &["y"], &[ais("axes", &[1])])], vec![]),
        ("un peso infinito", vec![nodo("Conv", &["a", "v"], &["y"], &[])], vec![("v", {
            let mut v = nucleo(2, 6, 1, 3, &[], &[]);
            v.datos[0..4].copy_from_slice(&f32::MAX.to_le_bytes());
            v.datos[4..8].copy_from_slice(&f32::INFINITY.to_le_bytes());
            v
        })]),
    ];
    for (que, fin, pesos) in casos {
        let m = base(fin, pesos, vec!["y"]);
        let s = corre(&m, &["--contract=reassoc", "--simplify"]);
        assert_eq!(quitado(&s)[0], 0, "{que}");
        let bien = corre(&m, &["--contract=reassoc"]);
        assert!(bien.f32(0).iter().zip(&s.f32(0)).all(|(a, b)| a == b || a.is_nan() && b.is_nan()), "{que}");
    }
    // Lo que lee un subgrafo se ve desde fuera.
    let (si, no) = (grafo(&[nodo("Relu", &["a"], &["o"], &[])], &[], &[], &["o"]), grafo(&[nodo("Neg", &["a"], &["o"], &[])], &[], &[], &["o"]));
    let m = base(vec![nodo("Conv", &["a", "v"], &["c"], &[]), nodo("If", &["cond"], &["i"], &[ag("then_branch", &si), ag("else_branch", &no)]), nodo("Add", &["c", "i"], &["y"], &[])], vec![("v", nucleo(6, 6, 1, 3, &[], &[])), ("cond", bytes(BOOL, &[1], &[1]))], vec!["y"]);
    assert_eq!(compara("subgrafo", &m, 1e-6)[0], 0);
    // Y sin las formas fijas la opción no vale para nada: se dice.
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("m.onnx"), m.proto()).unwrap();
    let o = osirc(&["import-model", "--simplify", "m.onnx", "-o", "m.osir"], d.path());
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("--shapes"), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn simplify_aguanta_un_fichero_estropeado() {
    let red = red(3).proto();
    assert!(importa_mal_con(&red, &["--simplify"]).is_none());
    // Sin entradas, con grupos y bordes imposibles.
    for n in [
        nodo("BatchNormalization", &[], &["y"], &[]),
        nodo("Conv", &["x", "w"], &["y"], &[ai("group", i64::MAX)]),
        nodo("Conv", &["x", "w"], &["y"], &[ai("group", -1)]),
        nodo("Conv", &["x", "w"], &["y"], &[ais("pads", &[i64::MAX; 4]), ais("dilations", &[i64::MAX; 2])]),
    ] {
        let m = Modelo { opset: 14, nodos: vec![n], entran: vec![("x", f(&[1, 4, 3, 3], &azar(36, 1)))], pesos: vec![("w", nucleo(4, 4, 3, 2, &[1], &[2]))], salen: vec!["y"] };
        assert!(importa_mal_con(&m.proto(), &["--simplify"]).is_some());
    }
    let mut s = 7u64;
    for v in 0..160 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let mut b = red.clone();
        let j = (s >> 33) as usize % b.len();
        match v % 3 {
            0 => b.truncate(j),
            1 => b[j] ^= 1 << (s >> 20 & 7),
            _ => b[j] = 255,
        }
        importa_mal_con(&b, &["--simplify"]);
    }
}

/// Una red al azar de convoluciones, ramas y activaciones, con filas y columnas a cero.
fn red(semilla: u64) -> Modelo<'static> {
    let mut s = semilla.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut da = move |n: usize| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 33) as usize % n
    };
    let nombre = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let mut nodos = Vec::new();
    let mut pesos: Vec<(&'static str, T)> = Vec::new();
    let c0 = 1 + da(4);
    // Los tensores que hay: su nombre, sus canales y si guardan el tamaño de la entrada.
    let mut hay: Vec<(&'static str, usize)> = vec![("x", c0)];
    for k in 0..7 + da(8) {
        let (e, c) = hay[hay.len() - 1 - da(hay.len().min(3))];
        let sale = nombre(format!("t{k}"));
        let mut peso = |que: &str, t: T| {
            let n = nombre(format!("{que}{k}"));
            pesos.push((n, t));
            n
        };
        let mut algunos = |n: usize| -> Vec<usize> { (0..n).filter(|_| da(3) == 0).collect() };
        match (k * 7 + algunos(9).len() * 5 + c) % 11 {
            0..=3 => {
                let (n, nu) = ([2, 3, 6, 5][k % 4], [1, 3][algunos(2).len() % 2]);
                let (cs, ce) = (algunos(n), algunos(c));
                let w = peso("w", nucleo(n, c, nu, semilla + k as u64, &cs, &ce));
                let b = peso("b", f(&[n as u64], &azar(n, semilla * 3 + k as u64)));
                nodos.push(nodo("Conv", &[e, w, b], &[sale], &[pads(nu as i64 / 2)]));
                hay.push((sale, n));
                continue;
            }
            4 => {
                let cs = algunos(c);
                let w = peso("w", nucleo(c, 1, 3, semilla + k as u64, &cs, &[]));
                nodos.push(nodo("Conv", &[e, w], &[sale], &[pads(1), ai("group", c as i64)]));
            }
            5 | 6 => nodos.push(nodo(["Relu", "HardSwish", "Clip", "Abs"][k % 4], &[e], &[sale], &[])),
            7 => {
                let p = peso("p", f(&[c as u64, 1, 1], &azar(c, semilla + 9)));
                nodos.push(nodo(["Mul", "Add"][k % 2], &if k % 3 == 0 { [p, e] } else { [e, p] }, &[sale], &[]));
            }
            8 => {
                let g = nombre(format!("g{k}"));
                nodos.push(nodo("GlobalMaxPool", &[e], &[g], &[]));
                nodos.push(nodo(["Mul", "Add"][k % 2], &[e, g], &[sale], &[]));
            }
            9 => {
                let (o, d) = hay[algunos(hay.len()).first().copied().unwrap_or(0)];
                nodos.push(nodo("Concat", &[e, o], &[sale], &[ai("axis", 1)]));
                hay.push((sale, c + d));
                continue;
            }
            _ => {
                let o = hay.iter().rev().find(|h| h.1 == c && h.0 != e).map_or(e, |h| h.0);
                nodos.push(nodo(["Add", "Mul", "Max"][k % 3], &[e, o], &[sale], &[]));
            }
        }
        hay.push((sale, c));
    }
    let (e, c) = *hay.last().unwrap();
    pesos.push(("wf", nucleo(2, c, 1, semilla + 77, &[], &[0])));
    nodos.push(nodo("Conv", &[e, "wf"], &["y"], &[]));
    Modelo { opset: 14, nodos, entran: vec![("x", f(&[1, c0 as u64, 5, 4], &azar(c0 * 20, semilla + 5)))], pesos, salen: vec!["y"] }
}

#[test]
fn simplify_da_lo_mismo_en_redes_al_azar() {
    // `OSIR_SEMILLAS=desde..hasta` prueba otras.
    let v = std::env::var("OSIR_SEMILLAS").unwrap_or("1..17".into());
    let (a, b) = v.split_once("..").map(|(a, b)| (a.parse::<u64>().unwrap(), b.parse::<u64>().unwrap())).unwrap();
    let sig = std::sync::atomic::AtomicU64::new(a);
    let (mas, canales) = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0));
    std::thread::scope(|h| {
        for _ in 0..4 {
            h.spawn(|| {
                loop {
                    let k = sig.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= b {
                        break;
                    }
                    let r = compara(&format!("semilla {k}"), &red(k), 1e-4);
                    mas.fetch_add(u64::from(r[0] > 0), std::sync::atomic::Ordering::Relaxed);
                    canales.fetch_add(r[0], std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
    });
    let (mas, canales) = (mas.into_inner(), canales.into_inner());
    println!("{mas} de {} redes con algo que quitar, {canales} canales", b - a);
    assert!(mas * 2 > b - a, "{mas} de {}", b - a);
}
