//! `osirc build-exe` sin C: si el programa solo usa la E/S básica, el compilador escribe esas
//! funciones y el `main` (`io_basica.ll`) y no hay nada más que enlazar que la biblioteca del
//! sistema. Con cualquier otra operación se sigue enlazando `runtime/osir_io.c`.

use std::collections::{HashMap, HashSet};

const BASIC: &str = include_str!("io_basica.ll");

/// Un sistema: lo suyo en LLVM y sus constantes.
struct System {
    ll: &'static str,
    values: &'static [(&'static str, &'static str)],
}

const MACOS: System = System {
    ll: include_str!("io_macos.ll"),
    values: &[
        ("$ERRNO_FN", "__error"),
        ("$EAGAIN", "35"),
        ("$ENAMETOOLONG", "63"),
        ("$O_READ", "16777216"),
        ("$O_WRITE", "16778753"),
        ("$O_BOTH", "16778754"),
        ("$O_NEW", "16779777"),
        ("$O_DIRECT", "0"),
    ],
};

/// En Linux solo `O_DIRECT` cambia con el procesador; se elige al compilar `osirc`.
const LINUX: System = System {
    ll: include_str!("io_linux.ll"),
    values: &[
        ("$ERRNO_FN", "__errno_location"),
        ("$EAGAIN", "11"),
        ("$ENAMETOOLONG", "36"),
        ("$O_READ", "524288"),
        ("$O_WRITE", "524865"),
        ("$O_BOTH", "524866"),
        ("$O_NEW", "524481"),
        ("$O_DIRECT", if cfg!(target_arch = "aarch64") { "65536" } else { "16384" }),
    ],
};

/// El símbolo que define o declara una línea de primer nivel.
pub fn symbol(line: &str) -> Option<&str> {
    let at = line.find('@')?;
    names(&line[at..]).next()
}

/// Los `@nombres` de un texto.
fn names(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices('@').filter_map(|(i, _)| {
        let rest = &text[i + 1..];
        let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'))).unwrap_or(rest.len());
        (end > 0).then(|| &rest[..end])
    })
}

/// Las piezas de un módulo: cada función entera y cada línea suelta.
pub fn pieces(ll: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut inside = false;
    let mut at = 0;
    for line in ll.split_inclusive('\n') {
        at += line.len();
        inside = if inside { line.trim_end() != "}" } else { line.starts_with("define ") && line.trim_end().ends_with('{') };
        if !inside {
            out.push(&ll[start..at]);
            start = at;
        }
    }
    out.push(&ll[start..]);
    out
}

/// El módulo con solo lo que alcanza `root`.
pub fn reachable(ll: &str, root: &str) -> String {
    let pieces = pieces(ll);
    let is_symbol = |p: &str| p.starts_with("define ") || p.starts_with("declare ") || p.starts_with('@');
    let mut of: HashMap<&str, usize> = HashMap::new();
    let mut todo = Vec::new();
    for (i, p) in pieces.iter().enumerate() {
        match symbol(p).filter(|_| is_symbol(p)) {
            // `@llvm.used` y parecidos nombran lo que hay que guardar aunque nadie lo llame.
            Some(s) if s == root || p.starts_with("@llvm.") => todo.push(i),
            Some(s) => {
                of.insert(s, i);
            }
            // Atributos, metadatos y cabecera se quedan, con lo que nombren.
            None => todo.push(i),
        }
    }
    let mut keep: HashSet<usize> = HashSet::new();
    while let Some(i) = todo.pop() {
        if keep.insert(i) {
            todo.extend(names(pieces[i]).filter_map(|n| of.get(n).copied()));
        }
    }
    pieces.iter().enumerate().filter(|(i, _)| keep.contains(i)).map(|(_, p)| *p).collect()
}

/// El módulo sin el cuerpo de una función, que pondrá otro objeto al enlazar.
pub fn only_declared(ll: &str, function: &str) -> Option<String> {
    let mut found = false;
    let out = pieces(ll)
        .into_iter()
        .map(|p| {
            if !p.starts_with("define ") || symbol(p) != Some(function) {
                return p.to_string();
            }
            found = true;
            let header = p.lines().next().unwrap_or_default().trim_end().trim_end_matches('{');
            header.replacen("define ", "declare ", 1).replacen(" internal ", " ", 1).replace(" local_unnamed_addr", "").replace(" alwaysinline", "") + "\n"
        })
        .collect();
    found.then_some(out)
}

/// Una función de un módulo y lo que usa. Solo ella se ve desde fuera.
pub fn alone(ll: &str, function: &str) -> Option<String> {
    let mut found = false;
    let out = pieces(&reachable(ll, function))
        .into_iter()
        .map(|p| match symbol(p) {
            Some(s) if p.starts_with("define ") && s == function => {
                found = true;
                p.replacen("define internal ", "define ", 1)
            }
            Some(_) if p.starts_with("define ") && !p.starts_with("define internal ") && !p.starts_with("define private ") => p.replacen("define ", "define internal ", 1),
            _ => p.to_string(),
        })
        .collect();
    found.then_some(out)
}

/// El módulo con la E/S y el `main` del compilador, o `None` si usa algo que solo está en C.
pub fn basic_io(ll: &str) -> Option<String> {
    if cfg!(target_os = "macos") {
        basic_io_for(ll, &MACOS)
    } else if cfg!(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))) {
        basic_io_for(ll, &LINUX)
    } else {
        None
    }
}

fn basic_io_for(ll: &str, system: &System) -> Option<String> {
    let mut basic = format!("{BASIC}\n{}", system.ll);
    for (name, value) in system.values {
        basic = basic.replace(name, value);
    }
    let wants = |n: &str| n.starts_with("osir_io_");
    let ours: HashSet<&str> = pieces(&basic).into_iter().filter(|p| p.starts_with("define ")).filter_map(symbol).collect();
    if names(ll).any(|n| wants(n) && !ours.contains(n)) {
        return None;
    }
    // Una función definida aquí no se declara, y una declaración repetida sobra.
    let rest: Vec<&str> = pieces(ll).into_iter().filter(|p| !(p.starts_with("declare ") && symbol(p).is_some_and(wants))).collect();
    let known: HashSet<&str> = rest.iter().filter(|p| p.starts_with("declare ")).filter_map(|p| symbol(p)).collect();
    let mut out: String = rest.concat();
    for (name, text) in [
        ("calloc", "declare noalias ptr @calloc(i64, i64) nounwind\n"),
        ("llvm.memset.p0.i64", "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)\n"),
    ] {
        if !known.contains(name) {
            out.push_str(text);
        }
    }
    for p in pieces(&basic) {
        if !(p.starts_with("declare ") && symbol(p).is_some_and(|s| known.contains(s))) {
            out.push_str(p);
        }
    }
    Some(reachable(&out, "main"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LL: &str = "; cabecera\n@tabla = internal constant [1 x ptr] [ptr @c]\n@llvm.used = appending global [1 x ptr] [ptr @d]\ndeclare void @x()\ndeclare void @y()\n\ndefine void @a() {\n  call void @b()\n  ret void\n}\n\ndefine internal void @b() {\n  %p = load ptr, ptr @tabla\n  ret void\n}\n\ndefine void @c() {\n  call void @x()\n  ret void\n}\n\ndefine void @d() {\n  ret void\n}\n\ndefine void @nadie() {\n  call void @y()\n  ret void\n}\n";

    #[test]
    fn only_what_the_root_reaches_stays() {
        let out = reachable(LL, "a");
        for kept in ["; cabecera", "@a()", "@b()", "@c()", "@d()", "declare void @x()"] {
            assert!(out.contains(kept), "falta {kept} en:\n{out}");
        }
        assert!(!out.contains("@nadie") && !out.contains("@y"), "{out}");
        assert_eq!(reachable(&out, "a"), out);
    }

    #[test]
    fn a_program_beyond_the_basics_keeps_the_c_runtime() {
        let with = |call: &str| format!("define i32 @osir_main(ptr %a, i64 %n, ptr %i, i64 %m) {{\n  {call}\n  ret i32 0\n}}\ndeclare i32 @osir_io_close(i32) nounwind\n");
        for system in [&MACOS, &LINUX] {
            assert!(basic_io_for(&with("call i64 @osir_io_poll(ptr %a, i64 0, i64 0, ptr %a)"), system).is_none());
            let out = basic_io_for(&with("call i32 @osir_io_close(i32 3)"), system).unwrap();
            assert!(out.contains("define i32 @main(") && out.contains("define internal i32 @osir_io_close("), "{out}");
            assert!(!out.contains("declare i32 @osir_io_close") && !out.contains("@osir_io_write"), "{out}");
            assert!(!out.contains("$O_") && !out.contains("$E"), "{out}");
        }
    }
}
