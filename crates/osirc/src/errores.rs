//! Cómo se cuentan los errores: en qué fichero, en qué línea y, con `--format=json`, para una
//! herramienta. El formato está en spec/verifier-invariants.md §3.
use crate::lineas::Textos;
use osir_core::parser::{ParseError, UnitMode, syntax_errors};
use osir_core::{Module, Span};
use osir_llvm::LowerError;
use osir_verify::{Diagnostic, Severity};

/// Errores de sintaxis que se enseñan de una vez.
const A_LA_VEZ: usize = 20;

/// De dónde salió el programa.
#[derive(Clone, Copy)]
pub struct Fuentes<'a> {
    pub programa: &'a str,
    pub recetas: Option<&'a str>,
}

impl Fuentes<'_> {
    /// Todos los errores de sintaxis, a partir del primero.
    pub fn sintaxis(&self, src: &str, recetas: &str, units: UnitMode, primero: ParseError) -> Vec<Diagnostic> {
        let textos = Textos::sin_leer(self.programa, self.recetas);
        let todos = syntax_errors(src, recetas, units, primero);
        let sobran = todos.len().saturating_sub(A_LA_VEZ);
        let mut salen: Vec<_> = todos.into_iter().take(A_LA_VEZ).map(|(receta, e)| {
            let (file, span) = textos.donde(receta, e.span);
            Diagnostic { file: Some(file), ..Diagnostic::syntax(e.message, span) }
        }).collect();
        if let (Some(d), 1..) = (salen.last_mut(), sobran) {
            d.expected = format!("There are {sobran} more syntax errors.");
        }
        salen
    }

    /// Cada diagnóstico con su fichero y con la línea que tiene en él.
    pub fn situar<'d>(&self, m: &Module, diags: impl IntoIterator<Item = &'d Diagnostic>) -> Vec<Diagnostic> {
        let mut diags = diags.into_iter().peekable();
        if diags.peek().is_none() {
            return Vec::new();
        }
        let textos = Textos::sin_leer(self.programa, self.recetas);
        diags.map(|d| {
            let receta = m.library_functions.contains(&d.function);
            let mut d = d.clone();
            let file;
            (file, d.span) = textos.donde(receta, d.span);
            for r in &mut d.related {
                r.span = textos.donde(receta, r.span).1;
            }
            d.file = Some(file);
            d
        }).collect()
    }

    /// Enseña por stderr por qué no se puede compilar.
    pub fn contar(&self, m: &Module, diags: &[Diagnostic]) {
        for d in self.situar(m, diags) {
            eprintln!("{}", linea(&d));
        }
    }

    /// Un error al generar el código, con la línea de la operación o, si no se sabe, la de la función.
    pub fn al_generar(&self, m: &Module, e: &LowerError) -> String {
        let Some(span) = e.at.or_else(|| m.find_function(&e.function).map(|f| f.span)) else { return e.to_string() };
        let (file, Span { line, col }) = Textos::sin_leer(self.programa, self.recetas).donde(m.library_functions.contains(&e.function), span);
        format!("{file}:{line}:{col}: {e}")
    }

    /// Dónde está una operación, para `osirc plan`: `línea 12`, con el fichero delante si no es el del programa. Nada si no se sabe.
    pub fn sitio(&self, m: &Module, funcion: &str, span: Span) -> Option<String> {
        if span == Span::default() {
            return None;
        }
        let (file, Span { line, .. }) = Textos::sin_leer(self.programa, self.recetas).donde(m.library_functions.contains(funcion), span);
        Some(if file == self.programa { format!("línea {line}") } else { format!("{file}, línea {line}") })
    }
}

/// `fichero:línea:columna: error [E104] función: mensaje — qué hacer (otros sitios)`.
pub fn linea(d: &Diagnostic) -> String {
    let que = match d.severity {
        Severity::Error => "error",
        Severity::Warning => "aviso",
        Severity::Info => "nota",
    };
    let sitio = d.file.as_deref().map(|f| format!("{f}:")).unwrap_or_default();
    if d.is_syntax() {
        return format!("parse error at {sitio}{}:{}: {}{}", d.span.line, d.span.col, d.message, consejo(d));
    }
    format!("{sitio}{}:{}: {que} [{}] {}: {}{}", d.span.line, d.span.col, d.code, d.function, d.message, consejo(d))
}

/// Lo que va detrás del mensaje: qué hacer y dónde más se nota.
pub fn consejo(d: &Diagnostic) -> String {
    let mut out = if d.expected.is_empty() { String::new() } else { format!(" — {}", d.expected) };
    let mut antes = "";
    for (k, r) in d.related.iter().enumerate() {
        out += if k == 0 { " (" } else { ", " };
        if r.what != antes {
            out += &format!("{} ", r.what);
            antes = r.what;
        }
        out += &format!("{}:{}", r.span.line, r.span.col);
    }
    if !d.related.is_empty() {
        out.push(')');
    }
    out
}

pub fn json(diags: &[Diagnostic]) -> String {
    format!("[{}]", diags.iter().map(Diagnostic::to_json).collect::<Vec<_>>().join(","))
}
