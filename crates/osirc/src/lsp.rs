//! `osirc lsp`: el servidor de lenguaje para los editores (spec/editores.md). Habla LSP por la
//! entrada y la salida estándar.
//!
//! Un hilo lee los mensajes, otro busca consejos y este hace lo demás, por turnos. Mientras nadie
//! escribe no hace nada. Compilar no pasa por aquí.
mod analisis;
mod arreglos;
mod info;
mod programa;
mod recorte;
mod repaso;
mod texto;

use crate::consejos::{Consejo, Nivel};
use crate::formato::formatea;
use crate::observa::json::{J, obj};
use analisis::{Ajustes, Analisis, subraya};
use arreglos::Arreglo;
use info::Cursor;
use osir_core::Span;
use osir_core::parser::UnitMode;
use osir_core::parser::source::pieces;
use osir_verify::{Diagnostic, Severity};
use programa::{Carpeta, pedidas};
use repaso::{Resultado, Trabajo};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, Read, Write};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};
use std::{env, fs, io, thread};
use texto::{Texto, declaraciones};

/// Cuánto se espera desde la última tecla.
const PAUSA: Duration = Duration::from_millis(150);
/// El analizador es recursivo, y un programa a medio escribir puede anidar mucho.
const PILA: usize = 64 << 20;

enum Evento {
    Mensaje(J),
    Consejos(Resultado),
    Fin,
}

pub fn ejecutar() -> i32 {
    let sirve = thread::Builder::new().stack_size(PILA).spawn(|| {
        let (manda, recibe) = channel();
        let (pide, encargos) = channel();
        let a_mi = manda.clone();
        let lee = thread::spawn(move || lee(&mut io::stdin().lock(), &a_mi));
        let repasa = thread::Builder::new().stack_size(PILA).spawn(move || {
            repaso::trabaja(&encargos, |r| drop(manda.send(Evento::Consejos(r))));
        });
        // Con el proceso acaban los dos.
        drop((lee, repasa));
        Servidor::nuevo(pide).atiende(&recibe)
    });
    match sirve.map(thread::JoinHandle::join) {
        Ok(Ok(codigo)) => codigo,
        _ => 70,
    }
}

/// `Content-Length: N`, una línea en blanco y el mensaje.
fn lee(entrada: &mut impl BufRead, manda: &Sender<Evento>) {
    loop {
        let mut largo = None;
        loop {
            let mut linea = String::new();
            if !entrada.read_line(&mut linea).is_ok_and(|n| n > 0) {
                let _ = manda.send(Evento::Fin);
                return;
            }
            let linea = linea.trim();
            if linea.is_empty() {
                break;
            }
            if let Some((clave, valor)) = linea.split_once(':')
                && clave.eq_ignore_ascii_case("content-length")
            {
                largo = valor.trim().parse().ok();
            }
        }
        let Some(largo) = largo else { continue };
        let mut cuerpo = Vec::new();
        if !entrada.take(largo).read_to_end(&mut cuerpo).is_ok_and(|n| n as u64 == largo) {
            let _ = manda.send(Evento::Fin);
            return;
        }
        match std::str::from_utf8(&cuerpo).map_err(|e| e.to_string()).and_then(J::leer) {
            Ok(m) => {
                if manda.send(Evento::Mensaje(m)).is_err() {
                    return;
                }
            }
            Err(e) => eprintln!("osirc lsp: un mensaje no es JSON: {e}"),
        }
    }
}

struct Abierto {
    uri: String,
    ruta: PathBuf,
    texto: Texto,
    analisis: Option<Analisis>,
    /// El texto que se analizó, o nada si hay que volver a hacerlo.
    analizado: bool,
    /// Los consejos, en posiciones del documento.
    consejos: Vec<Consejo>,
    /// El último encargo de consejos: los de los anteriores no valen.
    encargo: u64,
}

struct Servidor {
    pide: Sender<Trabajo>,
    abiertos: Vec<Abierto>,
    carpeta: Option<Carpeta>,
    raiz: Option<PathBuf>,
    ajustes: Ajustes,
    /// Los hilos que ha pedido el usuario. Sin ellos, los de `osir.json`.
    hilos: Option<u32>,
    /// Cuándo toca mirar lo que ha cambiado.
    revisar: Option<Instant>,
    /// Cuántos análisis van.
    n: u64,
    /// El editor sabe repintar las estrategias cuando llegan.
    repinta: bool,
    iniciado: bool,
    cerrando: bool,
}

type Respuesta = Result<J, (i32, String)>;

impl Servidor {
    fn nuevo(pide: Sender<Trabajo>) -> Self {
        Self {
            pide, abiertos: vec![], carpeta: None, raiz: None, ajustes: Ajustes::default(), hilos: None,
            revisar: None, n: 0, repinta: false, iniciado: false, cerrando: false,
        }
    }

    fn atiende(&mut self, recibe: &Receiver<Evento>) -> i32 {
        let mut cola: VecDeque<Evento> = VecDeque::new();
        loop {
            // Todo lo que haya llegado, para ver a tiempo lo que ya no hace falta.
            cola.extend(recibe.try_iter());
            let evento = match cola.pop_front() {
                Some(e) => e,
                None => match self.revisar.map(|r| recibe.recv_timeout(r.saturating_duration_since(Instant::now()))) {
                    None => recibe.recv().unwrap_or(Evento::Fin),
                    Some(Ok(e)) => e,
                    Some(Err(RecvTimeoutError::Timeout)) => {
                        self.revisa();
                        continue;
                    }
                    Some(Err(RecvTimeoutError::Disconnected)) => Evento::Fin,
                },
            };
            match evento {
                Evento::Fin => return i32::from(!self.cerrando),
                Evento::Consejos(r) => self.llegan_consejos(r),
                Evento::Mensaje(m) => {
                    let metodo = m.txt("method").unwrap_or_default().to_string();
                    let nada = J::Nada;
                    let datos = m.get("params").unwrap_or(&nada);
                    match m.get("id") {
                        // La respuesta a algo que pidió el servidor.
                        Some(_) if metodo.is_empty() => {}
                        Some(id) => {
                            let cancelada = cola.iter().any(|e| matches!(e, Evento::Mensaje(m) if m.txt("method") == Some("$/cancelRequest")
                                && m.get("params").and_then(|p| p.get("id")) == Some(id)));
                            let r = if cancelada { Err((-32800, "cancelada".into())) } else { self.pregunta(&metodo, datos) };
                            responde(id, r);
                        }
                        None if metodo == "exit" => return i32::from(!self.cerrando),
                        None => self.aviso(&metodo, datos),
                    }
                }
            }
        }
    }

    fn pregunta(&mut self, metodo: &str, d: &J) -> Respuesta {
        if metodo == "initialize" {
            return Ok(self.inicia(d));
        }
        if !self.iniciado {
            return Err((-32002, "falta `initialize`".into()));
        }
        if self.cerrando {
            return Err((-32600, "el servidor se está cerrando".into()));
        }
        if metodo == "shutdown" {
            self.cerrando = true;
            return Ok(J::Nada);
        }
        // Un fallo del compilador con un programa a medias no puede cerrar el editor.
        catch_unwind(AssertUnwindSafe(|| self.de_documento(metodo, d))).unwrap_or_else(|_| Err((-32603, format!("fallo interno en {metodo}"))))
    }

    fn de_documento(&mut self, metodo: &str, d: &J) -> Respuesta {
        let conocido = matches!(
            metodo,
            "textDocument/hover" | "textDocument/definition" | "textDocument/documentHighlight" | "textDocument/documentSymbol"
                | "textDocument/formatting" | "textDocument/codeAction" | "textDocument/inlayHint"
        );
        if !conocido {
            return Err((-32601, format!("no se conoce {metodo}")));
        }
        let uri = d.get("textDocument").and_then(|t| t.txt("uri")).unwrap_or_default();
        let Some(k) = self.abiertos.iter().position(|a| a.uri == uri) else { return Ok(J::Nada) };
        match metodo {
            "textDocument/formatting" => return Ok(formato(&self.abiertos[k].texto)),
            "textDocument/documentSymbol" => return Ok(simbolos(&self.abiertos[k].texto)),
            _ => {}
        }
        if metodo != "textDocument/documentHighlight" {
            self.al_dia(k);
        }
        let Abierto { ruta, texto, analisis, consejos, uri, .. } = &mut self.abiertos[k];
        let byte = d.get("position").and_then(|p| texto.donde(p));
        let cursor = byte.and_then(|b| Cursor::en(ruta, texto, b));
        Ok(match metodo {
            "textDocument/hover" => cursor.and_then(|c| {
                let que = c.explica(analisis.as_mut())?;
                Some(obj! {"contents": obj! {"kind": "markdown", "value": que}, "range": texto.rango(c.rango())})
            }).unwrap_or(J::Nada),
            "textDocument/documentHighlight" => {
                J::Lista(cursor.map(|c| c.iguales()).unwrap_or_default().into_iter().map(|r| obj! {"range": texto.rango(r)}).collect())
            }
            "textDocument/definition" => {
                let Some(c) = cursor else { return Ok(J::Nada) };
                let sitios = match (c.declaracion(analisis.as_ref()), c.nombre()) {
                    (Some(s), _) => vec![s],
                    (None, Some(n)) => {
                        let n = n.to_string();
                        self.en_la_carpeta(&n)
                    }
                    _ => vec![],
                };
                J::Lista(sitios.into_iter().filter_map(|(ruta, at)| self.sitio(&ruta, at)).collect())
            }
            "textDocument/inlayHint" => {
                let r = d.get("range").and_then(|r| texto.bytes(r)).unwrap_or(0..texto.texto.len());
                estrategias(texto, consejos, &r)
            }
            _ => {
                let r = d.get("range").and_then(|r| texto.bytes(r)).unwrap_or(0..0);
                let (uri, solo) = (uri.clone(), d.get("context").map(|c| c.lista("only")).unwrap_or_default());
                if !solo.is_empty() && !solo.iter().any(|s| s == "quickfix" || s.is_empty()) {
                    return Ok(J::Lista(vec![]));
                }
                self.cambios(k, &uri, &r)
            }
        })
    }

    fn inicia(&mut self, d: &J) -> J {
        let carpeta = match d.get("workspaceFolders") {
            Some(J::Lista(v)) => v.first().and_then(|f| f.txt("uri")).map(str::to_string),
            _ => None,
        };
        self.raiz = carpeta.or_else(|| d.txt("rootUri").map(str::to_string)).and_then(|u| ruta(&u)).or_else(|| d.txt("rootPath").map(PathBuf::from));
        self.repinta = d.get("capabilities").and_then(|c| c.get("workspace")?.get("inlayHint")?.get("refreshSupport")).is_some_and(|b| *b == J::Si(true));
        if let Some(o) = d.get("initializationOptions") {
            self.configura(o);
        }
        self.iniciado = true;
        obj! {
            "capabilities": obj! {
                "textDocumentSync": obj! {"openClose": true, "change": 2, "save": true},
                "hoverProvider": true,
                "definitionProvider": true,
                "documentHighlightProvider": true,
                "documentSymbolProvider": true,
                "documentFormattingProvider": true,
                "inlayHintProvider": true,
                "codeActionProvider": obj! {"codeActionKinds": vec!["quickfix"]},
            },
            "serverInfo": obj! {"name": "osirc", "version": env!("CARGO_PKG_VERSION")},
        }
    }

    /// `threads`, `target`, `recipes`, `advice` y `units`, como las opciones de `osirc`. Lo que no
    /// venga se queda como estaba.
    fn configura(&mut self, o: &J) {
        let o = o.get("osir").unwrap_or(o);
        match o.get("threads") {
            Some(J::Num(n)) => self.hilos = (*n >= 1.0).then_some(*n as u32),
            Some(J::Nada) => self.hilos = None,
            _ => {}
        }
        if let Some(t) = o.txt("target").filter(|t| matches!(*t, "cpu" | "metal" | "cuda" | "ptx" | "wgsl" | "webgpu" | "spirv" | "hip" | "auto")) {
            self.ajustes.destino = t.into();
            if t == "auto" {
                crate::nvidia::install(false);
            }
        }
        if o.get("recipes").is_some() {
            self.ajustes.recetas = o.lista("recipes");
        }
        if let Some(J::Si(b)) = o.get("advice") {
            self.ajustes.consejos = *b;
        }
        match o.txt("units") {
            Some("off") => self.ajustes.unidades = UnitMode::Off,
            Some(_) => self.ajustes.unidades = UnitMode::Check,
            None => {}
        }
    }

    fn aviso(&mut self, metodo: &str, d: &J) {
        let documento = d.get("textDocument");
        let uri = documento.and_then(|t| t.txt("uri")).unwrap_or_default().to_string();
        let k = self.abiertos.iter().position(|a| a.uri == uri);
        match (metodo, k) {
            ("textDocument/didOpen", _) => {
                let Some(t) = documento.and_then(|t| t.txt("text")) else { return };
                self.abiertos.retain(|a| a.uri != uri);
                let nuevo = Abierto {
                    ruta: ruta(&uri).unwrap_or_else(|| PathBuf::from(&uri)), uri, texto: Texto::nuevo(t.to_string()),
                    analisis: None, analizado: false, consejos: vec![], encargo: 0,
                };
                self.toca(&nuevo.ruta, Duration::ZERO);
                self.abiertos.push(nuevo);
            }
            ("textDocument/didChange", Some(k)) => {
                let Some(J::Lista(cambios)) = d.get("contentChanges") else { return };
                let a = &mut self.abiertos[k];
                let antes = a.texto.texto.clone();
                cambios.iter().for_each(|c| a.texto.cambia(c));
                recoloca(&mut a.consejos, &antes, &a.texto.texto);
                let ruta = a.ruta.clone();
                self.toca(&ruta, PAUSA);
            }
            ("textDocument/didClose", Some(k)) => {
                let a = self.abiertos.remove(k);
                publica(&a.uri, vec![]);
                self.toca(&a.ruta, PAUSA);
            }
            ("workspace/didChangeConfiguration", _) => {
                let antes = (self.ajustes.clone(), self.hilos);
                self.configura(d.get("settings").unwrap_or(&J::Nada));
                if antes != (self.ajustes.clone(), self.hilos) {
                    self.todo();
                }
            }
            // Puede haber funciones nuevas, u otro `osir.json`.
            ("workspace/didChangeWatchedFiles" | "textDocument/didSave", _) => {
                self.carpeta = None;
                if metodo.starts_with("workspace") {
                    self.todo();
                }
            }
            _ => {}
        }
    }

    /// Hay que volver a analizar todos los documentos.
    fn todo(&mut self) {
        self.abiertos.iter_mut().for_each(|a| a.analizado = false);
        self.revisar = Some(Instant::now());
    }

    /// Ha cambiado un fichero: él y los que forman un programa con él.
    fn toca(&mut self, ruta: &Path, dentro_de: Duration) {
        for a in &mut self.abiertos {
            a.analizado &= a.ruta != ruta && !a.analisis.as_ref().is_some_and(|x| x.programa.linea(ruta, 1).is_some());
        }
        self.revisar = Some(Instant::now() + dentro_de);
    }

    fn revisa(&mut self) {
        self.revisar = None;
        for k in 0..self.abiertos.len() {
            self.al_dia(k);
        }
    }

    /// Analiza el documento si hace falta, y enseña sus errores.
    fn al_dia(&mut self, k: usize) {
        if std::mem::replace(&mut self.abiertos[k].analizado, true) {
            return;
        }
        let nuevo = catch_unwind(AssertUnwindSafe(|| self.analiza(k)));
        if nuevo.is_err() {
            let que = format!("osirc ha fallado al analizar {}. Es un error del compilador: no quita que el programa esté bien o mal.", self.abiertos[k].ruta.display());
            avisa("window/logMessage", obj! {"type": 1u32, "message": que});
        }
        let analisis = nuevo.ok();
        self.n += 1;
        self.abiertos[k].encargo = self.n;
        let hilos = self.hilos.or(analisis.as_ref().and_then(|a| a.programa.hilos)).unwrap_or(1);
        // Con quien las llama, que también tiene que seguir valiendo.
        let suyas = |a: &Analisis, m: &osir_core::Module| recorte::recorta(m, |n| {
            a.propias.contains(n) || m.find_function(n).is_some_and(|f| recorte::llama(m, f).iter().any(|x| a.propias.contains(*x)))
        });
        let encargo = analisis.as_ref().filter(|a| self.ajustes.consejos && !a.hallazgos.iter().any(|h| h.d.severity == Severity::Error)).and_then(|a| {
            Some(Trabajo {
                uri: self.abiertos[k].uri.clone(), n: self.n, funciones: a.propias.iter().cloned().collect(), hilos,
                modulo: suyas(a, a.modulo.as_ref()?),
            })
        });
        self.abiertos[k].analisis = analisis;
        match encargo {
            Some(t) => drop(self.pide.send(t)),
            // Con errores no se sabe si los de antes siguen valiendo.
            None => self.abiertos[k].consejos.clear(),
        }
        self.enseña(k);
    }

    fn analiza(&mut self, k: usize) -> Analisis {
        let doc = self.abiertos[k].ruta.clone();
        let raiz = self.raiz.clone().unwrap_or_else(|| raiz_de(&doc));
        let mut carpeta = self.carpeta.take().filter(|c| c.raiz() == raiz).unwrap_or_else(|| Carpeta::nueva(&raiz));
        let leer = |r: &Path| lee_de(&self.abiertos, r);
        let programa = carpeta.programa(&doc, &pedidas(&raiz, &self.ajustes.recetas), &leer);
        let a = Analisis::nuevo(programa, &doc, &self.ajustes, |p| carpeta.con_recetas(p, &leer));
        self.carpeta = Some(carpeta);
        a
    }

    /// Dónde se declara un nombre que no está en el programa. Puede haber varios sitios.
    fn en_la_carpeta(&mut self, nombre: &str) -> Vec<(PathBuf, Span)> {
        let leer = |r: &Path| lee_de(&self.abiertos, r);
        self.carpeta.as_mut().map(|c| c.declaran(nombre, &leer)).unwrap_or_default()
    }

    fn sitio(&self, ruta: &Path, at: Span) -> Option<J> {
        let t = Texto::nuevo(lee_de(&self.abiertos, ruta)?);
        let b = t.sitio(at);
        let largo = t.texto[b..].find(|c: char| !(c.is_alphanumeric() || matches!(c, '%' | '_' | '\''))).unwrap_or(0);
        Some(obj! {"uri": self.uri(ruta), "range": t.rango(b..b + largo)})
    }

    fn uri(&self, ruta: &Path) -> String {
        self.abiertos.iter().find(|a| a.ruta == ruta).map_or_else(|| uri(ruta), |a| a.uri.clone())
    }

    fn llegan_consejos(&mut self, r: Resultado) {
        // Si el texto ya ha cambiado, vendrán otros.
        let Some(k) = self.abiertos.iter().position(|a| a.uri == r.uri && a.encargo == r.n && a.analizado) else { return };
        let a = &mut self.abiertos[k];
        let Some(x) = &a.analisis else { return };
        let Some(m) = &x.modulo else { return };
        let nuevos: Vec<Consejo> = r.consejos.into_iter().filter_map(|mut c| {
            let (ruta, span) = x.programa.donde(m.library_functions.contains(&c.funcion), c.span)?;
            c.span = span;
            (ruta == a.ruta).then_some(c)
        }).collect();
        if r.fin {
            a.consejos = nuevos;
        } else {
            // Mientras faltan, los de antes que siguen en su sitio.
            let funciones: Vec<String> = nuevos.iter().map(|c| c.funcion.clone()).collect();
            a.consejos.retain(|c| !funciones.contains(&c.funcion));
            a.consejos.extend(nuevos);
        }
        a.consejos.sort_by_key(|c| (c.span.line, c.span.col, c.nivel, c.codigo));
        // Dos funciones de la misma plantilla están en el mismo sitio.
        a.consejos.dedup_by(|x, y| (x.span.line, x.span.col, x.codigo, &x.estrategia) == (y.span.line, y.span.col, y.codigo, &y.estrategia));
        self.enseña(k);
        if self.repinta {
            pide("workspace/inlayHint/refresh");
        }
    }

    fn enseña(&self, k: usize) {
        let a = &self.abiertos[k];
        let errores = self.errores(k).into_iter().map(|(_, j)| j);
        let consejos = a.consejos.iter().filter(|c| c.nivel != Nivel::Aplicada).map(|c| de_consejo(&a.texto, c));
        publica(&a.uri, errores.chain(consejos).collect());
    }

    /// Los diagnósticos del compilador, en posiciones del documento, y como los pide el editor.
    fn errores(&self, k: usize) -> Vec<(Diagnostic, J)> {
        let Abierto { texto, analisis, ruta, .. } = &self.abiertos[k];
        let Some(x) = analisis else { return vec![] };
        let p = pieces(&texto.texto).0;
        let de_plantilla = analisis::de_plantilla(&x.programa);
        let mut out: Vec<(Diagnostic, J)> = Vec::new();
        for h in &x.hallazgos {
            let mut d = h.d.clone();
            let suyo = match de_plantilla.get(&d.function) {
                Some(at) if !h.receta => x.programa.donde(false, *at),
                _ => x.programa.donde(h.receta, d.span),
            };
            let otros: Vec<J> = d.related.iter().filter_map(|r| {
                let (ruta, at) = x.programa.donde(h.receta, r.span)?;
                Some(obj! {"location": self.sitio(ruta, at)?, "message": relacion(r.what)})
            }).collect();
            let r = match suyo {
                Some((r, at)) if r == ruta => {
                    d.span = at;
                    subraya(texto, &p, &d)
                }
                // Un fichero que no se entiende deja sin comprobar los que van con él.
                Some((r, at)) if d.is_syntax() => {
                    d.message = format!("No se puede comprobar: {}:{}:{}: {}", r.display(), at.line, at.col, d.message);
                    p.first().map_or(0..0, |x| x.start..x.end())
                }
                _ => continue,
            };
            let mensaje = if d.expected.is_empty() { d.message.clone() } else { format!("{}\n{}", d.message, d.expected) };
            let severidad = match d.severity {
                Severity::Error => 1u32,
                Severity::Warning => 2,
                Severity::Info => 3,
            };
            let j = obj! {
                "range": texto.rango(r), "severity": severidad, "code": d.code, "source": "osir", "message": mensaje,
                "tags": (d.code == "W201").then(|| vec![1u32]),
                "relatedInformation": (!otros.is_empty()).then_some(J::Lista(otros)),
            };
            out.push((d, j));
        }
        out
    }

    /// Los arreglos de lo que hay en ese trozo. Solo se ofrecen los que dejan el programa mejor.
    fn cambios(&mut self, k: usize, uri: &str, r: &Range<usize>) -> J {
        let toca = |t: &Texto, at: Span| {
            let b = t.sitio(at);
            let linea = t.texto[b..].find('\n').map_or(t.texto.len(), |n| b + n);
            b <= r.end && r.start <= linea
        };
        let t = &self.abiertos[k].texto;
        let mut hay: Vec<(Arreglo, Option<J>)> = Vec::new();
        for (d, j) in self.errores(k) {
            if toca(t, d.span) {
                hay.extend(arreglos::de_error(t, &d).into_iter().map(|a| (a, Some(j.clone()))));
            }
        }
        for c in self.abiertos[k].consejos.iter().filter(|c| c.nivel != Nivel::Aplicada && toca(t, c.span)) {
            hay.extend(arreglos::de_consejo(t, c).map(|a| (a, Some(de_consejo(t, c)))));
        }
        let mut out = Vec::new();
        for (a, j) in hay {
            if !self.mejora(k, &a) {
                continue;
            }
            let t = &self.abiertos[k].texto;
            let ediciones: Vec<J> = a.cambios.iter().map(|(r, nuevo)| obj! {"range": t.rango(r.clone()), "newText": nuevo.as_str()}).collect();
            out.push(obj! {
                "title": a.titulo, "kind": "quickfix", "isPreferred": a.preferido.then_some(true),
                "diagnostics": j.map(|j| J::Lista(vec![j])),
                "edit": obj! {"changes": J::Obj(vec![(uri.to_string(), J::Lista(ediciones))])},
            });
        }
        J::Lista(out)
    }

    /// ¿Queda el programa sin errores, o con menos?
    fn mejora(&mut self, k: usize, a: &Arreglo) -> bool {
        let cuenta = |x: &Analisis| x.hallazgos.iter().filter(|h| h.d.severity == Severity::Error).count();
        let antes = self.abiertos[k].analisis.as_ref().map_or(0, cuenta);
        let nuevo = a.aplica(&self.abiertos[k].texto.texto);
        let viejo = std::mem::replace(&mut self.abiertos[k].texto, Texto::nuevo(nuevo));
        let despues = catch_unwind(AssertUnwindSafe(|| cuenta(&self.analiza(k))));
        self.abiertos[k].texto = viejo;
        despues.is_ok_and(|n| n < antes || n == 0)
    }
}

fn relacion(que: &str) -> &'static str {
    match que {
        "also at" => "Lo mismo aquí",
        "bound at" => "Se le da nombre aquí",
        "consumed at" => "Ya se gastó aquí",
        "because of" => "Por esto",
        _ => "Relacionado",
    }
}

/// Un aviso o una nota de `osirc advise`.
fn de_consejo(t: &Texto, c: &Consejo) -> J {
    let p = pieces(&t.texto).0;
    let falso = Diagnostic { code: c.codigo, ..Diagnostic::syntax(String::new(), c.span) };
    let mut mensaje = format!("{}\n{}", c.mensaje, c.estrategia);
    if let Some(o) = &c.operacion {
        mensaje += &format!("\n\n{}", o.trim_end());
    }
    if let Some(r) = &c.requiere {
        mensaje += &format!("\n\nRequiere: {r}");
    }
    obj! {
        "range": t.rango(subraya(t, &p, &falso)), "severity": if c.nivel == Nivel::Aviso { 3u32 } else { 4 },
        "code": c.codigo, "source": "osir advise", "message": mensaje,
    }
}

/// Lo que el compilador ya hace por su cuenta, al final de cada línea.
fn estrategias(t: &Texto, consejos: &[Consejo], r: &Range<usize>) -> J {
    let mut lineas: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for c in consejos.iter().filter(|c| c.nivel == Nivel::Aplicada) {
        let v = lineas.entry(c.span.line).or_default();
        if !v.contains(&c.estrategia.as_str()) {
            v.push(&c.estrategia);
        }
    }
    J::Lista(lineas.into_iter().filter_map(|(linea, v)| {
        let fin = t.sitio(Span { line: linea, col: 1 }) + t.linea(linea - 1).trim_end().len();
        let sitio = t.rango(fin..fin);
        (r.start <= fin && fin <= r.end).then(|| obj! {
            "position": sitio.get("start").cloned(), "label": format!("⚡ {}", v.join(" · ")), "paddingLeft": true,
            "tooltip": "El compilador ya aplica esto aquí (osirc advise)",
        })
    }).collect())
}

fn formato(t: &Texto) -> J {
    match formatea(&t.texto) {
        Ok(nuevo) if nuevo != t.texto => J::Lista(vec![obj! {"range": t.rango(0..t.texto.len()), "newText": nuevo}]),
        Ok(_) => J::Lista(vec![]),
        // Con los corchetes sin cerrar no se sabe a qué nivel va cada línea.
        Err(_) => J::Nada,
    }
}

fn simbolos(t: &Texto) -> J {
    let p = pieces(&t.texto).0;
    J::Lista(declaraciones(&p).iter().filter_map(|d| {
        let n = p[d.nombre?];
        // Los números son los de `SymbolKind`.
        let clase = match d.clase {
            "fn" | "foreign" | "specialize" | "tensor" | "pipeline" | "quantities" => 12u32,
            "type" => 23,
            "template" => 26,
            _ => 14,
        };
        Some(obj! {
            "name": n.text, "detail": d.clase, "kind": clase,
            "range": t.rango(p[d.desde].start..p[d.hasta - 1].end()), "selectionRange": t.rango(n.start..n.end()),
        })
    }).collect())
}

/// Mueve los consejos con sus líneas. Los de las líneas que han cambiado se quitan.
fn recoloca(consejos: &mut Vec<Consejo>, antes: &str, ahora: &str) {
    if consejos.is_empty() {
        return;
    }
    let (a, b): (Vec<&str>, Vec<&str>) = (antes.lines().collect(), ahora.lines().collect());
    let delante = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let detras = a.iter().rev().zip(b.iter().rev()).take(a.len().min(b.len()) - delante).take_while(|(x, y)| x == y).count();
    consejos.retain_mut(|c| {
        if c.span.line > a.len() - detras {
            c.span.line = c.span.line + b.len() - a.len();
            return true;
        }
        c.span.line <= delante
    });
}

fn lee_de(abiertos: &[Abierto], ruta: &Path) -> Option<String> {
    abiertos.iter().find(|a| a.ruta == ruta).map(|a| a.texto.texto.clone()).or_else(|| fs::read_to_string(ruta).ok())
}

/// Sin carpeta abierta: la del repositorio o, si no hay, la del fichero.
fn raiz_de(doc: &Path) -> PathBuf {
    let marca = |d: &&Path| d.join(".git").exists() || d.join(crate::paquete::FILE).exists();
    let dirs = || doc.ancestors().skip(1);
    dirs().find(marca).or_else(|| dirs().next()).map_or_else(|| env::current_dir().unwrap_or_default(), Path::to_path_buf)
}

/// La ruta de un `file://`, o nada si el documento no está en el disco.
fn ruta(uri: &str) -> Option<PathBuf> {
    let r = uri.strip_prefix("file://")?;
    let r = &r[r.find('/')?..];
    let mut bytes = Vec::with_capacity(r.len());
    let mut quedan = r.as_bytes();
    while let Some((&b, resto)) = quedan.split_first() {
        let hexa = |n: &[u8]| u8::from_str_radix(std::str::from_utf8(n).ok()?, 16).ok();
        match resto.get(..2).filter(|_| b == b'%').and_then(hexa) {
            Some(x) => {
                bytes.push(x);
                quedan = &resto[2..];
            }
            None => {
                bytes.push(b);
                quedan = resto;
            }
        }
    }
    let r = PathBuf::from(String::from_utf8(bytes).ok()?);
    Some(fs::canonicalize(&r).unwrap_or(r))
}

fn uri(ruta: &Path) -> String {
    let mut out = String::from("file://");
    for b in ruta.to_string_lossy().bytes() {
        match b {
            b'/' | b'.' | b'-' | b'_' | b'~' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' => out.push(b as char),
            _ => out += &format!("%{b:02X}"),
        }
    }
    out
}

fn publica(uri: &str, diagnosticos: Vec<J>) {
    avisa("textDocument/publishDiagnostics", obj! {"uri": uri, "diagnostics": J::Lista(diagnosticos)});
}

fn responde(id: &J, r: Respuesta) {
    let mut m = vec![("jsonrpc".to_string(), J::from("2.0")), ("id".into(), id.clone())];
    m.push(match r {
        // Un resultado vacío también tiene que salir.
        Ok(j) => ("result".into(), j),
        Err((codigo, que)) => ("error".into(), obj! {"code": codigo, "message": que}),
    });
    escribe(&J::Obj(m));
}

fn avisa(metodo: &str, datos: J) {
    escribe(&obj! {"jsonrpc": "2.0", "method": metodo, "params": datos});
}

/// Algo que se pide al editor y cuya respuesta no importa.
fn pide(metodo: &str) {
    escribe(&obj! {"jsonrpc": "2.0", "id": metodo, "method": metodo});
}

fn escribe(m: &J) {
    let cuerpo = m.to_string();
    let mut o = io::stdout().lock();
    // Si el editor se ha ido, la entrada también se cierra.
    let _ = write!(o, "Content-Length: {}\r\n\r\n{cuerpo}", cuerpo.len()).and_then(|()| o.flush());
}
