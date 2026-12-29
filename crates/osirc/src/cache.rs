//! Caché local de objetos de build-lib. El enlace se repite para cada ruta de salida.
use crate::partes;
use crate::tune::{RUNTIME, arch_flags};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::{env, fs};
use tempfile::NamedTempFile;

type Flags<'a> = BTreeMap<&'a str, &'a str>;
// Para esta CPU, como el resto de osirc (`tune::arch_flags`). -fPIC: los objetos van a
// una biblioteca compartida; sin él, en Linux el `_Thread_local` del runtime sale con
// TPOFF32 y el enlace con -shared falla (en macOS ya es PIC por defecto).
pub fn compile_flags() -> Vec<&'static str> {
    [&["-O3", "-fPIC"][..], arch_flags(), &["-Wno-override-module", "-c"]].concat()
}
pub const DYNAMIC: &str = "-Wl,-undefined,dynamic_lookup";
/// `exp`, `log`, `pow` y las demás. Sin esto, en Linux sus símbolos se quedan sin versión y el cargador
/// los une a las de antes de glibc 2.27, que dan lo mismo y tardan hasta un tercio más. Va detrás de los
/// objetos, y solo deja rastro en la biblioteca que las usa.
pub const MATH: &[&str] =
    if cfg!(target_os = "linux") { &["-Wl,--push-state,--as-needed", "-lm", "-Wl,--pop-state"] } else { &[] };

pub fn directory(flags: &Flags) -> Option<PathBuf> {
    flags.get("--cache-dir").map(PathBuf::from).or_else(|| {
        env::var_os("OSIRC_CACHE")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
    })
}

/// Dónde guardar los objetos del runtime cuando no se pide caché. El runtime es el
/// mismo para todas las bibliotecas y compilarlo con -O3 costaba más que el módulo:
/// se compila una vez por versión de osirc y de clang. `OSIRC_RUNTIME_CACHE=0` lo
/// desactiva y `OSIRC_RUNTIME_CACHE=DIR` elige el directorio.
pub fn runtime_directory() -> Option<PathBuf> {
    if let Some(v) = env::var_os("OSIRC_RUNTIME_CACHE").filter(|v| !v.is_empty()) {
        return (v != "0").then(|| PathBuf::from(v));
    }
    Some(user_cache()?.join("runtime"))
}

/// `~/Library/Caches/osirc` en macOS; `$XDG_CACHE_HOME/osirc` (o `~/.cache/osirc`) en Linux.
pub fn user_cache() -> Option<PathBuf> {
    let home = PathBuf::from(env::var_os("HOME").filter(|h| !h.is_empty())?);
    let base = if cfg!(target_os = "macos") {
        home.join("Library/Caches")
    } else {
        env::var_os("XDG_CACHE_HOME")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".cache"))
    };
    Some(base.join("osirc"))
}

/// Runtime de E/S (`io.*`, spec/io.md).
pub const IO_RUNTIME: &str = include_str!("../../../runtime/osir_io.c");

/// Lo que el runtime de E/S lleva de más según el programa: hablar con otros equipos (`OSIR_IO_NODES`) y
/// traer datos mientras la GPU calcula (`OSIR_IO_TANDA`). Quien no lo usa lleva el de siempre.
fn io_uses(ll: &str) -> (bool, bool) {
    let calls = |f: &str| ll.contains(&format!("@osir_io_{f}("));
    let gather = calls("allgather") || calls("allgather_start");
    let batch = ll.contains("@osir_rt_lote_inicio(") && (gather || calls("read_start") || calls("read_ahead"));
    (gather || calls("connect"), batch)
}

/// Qué runtime de E/S necesita `ll`.
pub fn io_runtime(ll: &str) -> &'static str {
    match io_uses(ll) {
        (false, false) => IO_RUNTIME,
        (true, false) => concat!("#define OSIR_IO_NODES 1\n", include_str!("../../../runtime/osir_io.c")),
        (false, true) => concat!("#define OSIR_IO_TANDA 1\n", include_str!("../../../runtime/osir_io.c")),
        (true, true) => concat!("#define OSIR_IO_NODES 1\n#define OSIR_IO_TANDA 1\n", include_str!("../../../runtime/osir_io.c")),
    }
}

/// Objeto de un runtime en C ([`RUNTIME`] o [`IO_RUNTIME`]) para una biblioteca, en `dir`, compilado si
/// falta.
pub fn runtime_object(dir: &Path, source: &str) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    object(dir, toolchain(dir, true, false)?, "c", source, true, &[])
}

/// Lo mismo para un ejecutable, que optimiza el runtime junto con el programa.
pub fn exe_object(dir: &Path, source: &str) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let mut flags = exe_flags();
    flags.extend(["-pthread", "-DOSIR_IO_MAIN", "-c"]);
    object_with(dir, toolchain(dir, true, false)?, "c", source, &flags)
}

/// Con qué se compila un ejecutable.
pub fn exe_flags() -> Vec<&'static str> {
    [&["-O3", "-flto=thin"][..], arch_flags(), &["-Wno-override-module"]].concat()
}

// Longitudes explícitas para distinguir secuencias con el mismo texto concatenado.
fn field(hash: &mut Sha256, data: impl AsRef<[u8]>) {
    let bytes = data.as_ref();
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn toolchain(dir: &Path, threaded: bool, dynamic: bool) -> io::Result<Sha256> {
    // -### expande native y muestra versión, triple efectivo, SDK y opciones de cc1
    // sin ejecutar el compilador. Nombres fijos para no incluir rutas temporales.
    // Las opciones de cc1 llevan el directorio actual (-fdebug-compilation-dir): el
    // sondeo y la compilación se hacen desde la caché para que la clave no dependa
    // de dónde se llama a osirc.
    let mut probe = Command::new("clang");
    probe.current_dir(dir).args(compile_flags());
    if threaded {
        probe.arg("-pthread");
    }
    let output = probe.args(["-###", "-x", "ir", "-", "-o", "-"]).output()?;
    if !output.status.success() || !String::from_utf8_lossy(&output.stderr).contains("-triple") {
        return Err(io::Error::other("no se pudo identificar clang y su triple"));
    }
    let mut hash = Sha256::new();
    for part in [
        "osirc-cache-v1",
        env!("CARGO_PKG_VERSION"),
        option_env!("OSIRC_COMMIT").unwrap_or("unknown"),
        RUNTIME,
        "-shared",
    ] {
        field(&mut hash, part);
    }
    for arg in compile_flags() {
        field(&mut hash, arg);
    }
    field(&mut hash, [threaded as u8, dynamic as u8]);
    if dynamic {
        field(&mut hash, DYNAMIC);
    }
    field(&mut hash, output.stderr);
    Ok(hash)
}

pub(super) fn publish(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut tmp = NamedTempFile::new_in(path.parent().unwrap())?;
    tmp.write_all(bytes)?;
    tmp.persist(path)?;
    Ok(())
}

fn checksum(key: &str, bytes: &[u8]) -> String {
    format!(
        "{:x}",
        Sha256::new()
            .chain_update(key)
            .chain_update(bytes)
            .finalize()
    )
}

// Only the registry class and device id are stable. In particular, busy
// times and retain counts change on every use of Metal.
fn metal_identity(registry: &str) -> Option<&str> {
    let line = registry.lines().find(|line| line.contains("<class AGXAccelerator"))?;
    let (_, class) = line.split_once("<class ")?;
    let (identity, _) = class.split_once(", registered")?;
    let (_, id) = identity.split_once(", id 0x")?;
    u64::from_str_radix(id, 16).ok()?;
    Some(identity)
}

#[test]
fn metal_cache_key_ignores_activity_but_distinguishes_devices() {
    let a = "<class AGXAcceleratorG1, id 0x1234, registered, busy 0>";
    assert_eq!(metal_identity(a), Some("AGXAcceleratorG1, id 0x1234"));
    assert_eq!(metal_identity(a), metal_identity(&a.replace("busy 0", "busy 1")));
    assert_ne!(metal_identity(a), metal_identity(&a.replace("1234", "5678")));
    assert_eq!(metal_identity("unavailable"), None);
}

// A mixed result must describe the actual driver, visible devices and
// transfer policy. Probe only for explicit offline mixed calibration.
fn device_key(base: &mut Sha256) -> io::Result<()> {
    let probe = |cmd: &str, args: &[&str]| -> io::Result<String> {
        let out = Command::new(cmd).args(args).output()?;
        let id = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() || id.trim().is_empty() {
            return Err(io::Error::other("missing GPU identity"));
        }
        Ok(id.into_owned())
    };
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        // Apple Silicon ships the Metal driver with the OS build.
        field(base, probe("/usr/sbin/sysctl", &["-n", "hw.model", "machdep.cpu.brand_string", "kern.osversion"])?);
        let registry = probe("/usr/sbin/ioreg", &["-r", "-c", "AGXAccelerator", "-d", "1"])?;
        field(base, metal_identity(&registry).ok_or_else(|| io::Error::other("missing Metal accelerator"))?);
    } else if cfg!(target_os = "linux") {
        let devices = probe("nvidia-smi", &[
            "--query-gpu=uuid,driver_version,compute_cap", "--format=csv,noheader"
        ])?;
        if devices.lines().any(|line| !line.starts_with("GPU-") || line.contains("N/A") || line.split(',').count() != 3) {
            return Err(io::Error::other("incomplete CUDA device identity"));
        }
        field(base, devices);
    } else {
        return Err(io::Error::other("unknown device identity"));
    }
    for key in ["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "OSIR_CUDA_ARCH",
                "OSIR_GPU_MEMORY", "OSIR_TRACE_SHARING", "OSIR_NPU_FP16"] {
        field(base, format!("{key}={:?}",env::var_os(key)));
    }
    field(base, device_source()?.0);
    Ok(())
}

/// Per-build namespace for graph decisions. The graph source includes all
/// ordered alternatives, shapes and hints. Share one toolchain probe across
/// graphs in this invocation; never load executable code from this cache.
pub(super) struct Decisions {
    dir: PathBuf,
    base: Sha256,
}

impl Decisions {
    pub fn new(
        dir: &Path,
        src: &str,
        recipes: &str,
        opts: osir_plan::PlanOptions,
    ) -> io::Result<Self> {
        let dir = dir.join("graphs-v1");
        fs::create_dir_all(&dir)?;
        let mut base = toolchain(&dir, true, false)?;
        field(&mut base, "osirc-graph-decisions-v6");
        if matches!(opts.target, osir_plan::TargetDevice::Auto { .. }) {
            device_key(&mut base)?;
        }
        field(
            &mut base,
            crate::tune::signature("graph", opts.cpu_threads)?,
        );
        if src.contains("affinity") || recipes.contains("affinity") {
            field(&mut base, crate::tune::affinity_key());
        }
        field(&mut base, format!("{opts:?}"));
        field(&mut base, src);
        field(&mut base, recipes);
        Ok(Self { dir, base })
    }

    // `samples`: the author's data, when a quality limit depends on it.
    fn key(&self, name: &str, samples: &[Vec<u8>]) -> String {
        let mut h = self.base.clone();
        field(&mut h, name);
        for data in samples {
            field(&mut h, data);
        }
        format!("{:x}", h.finalize())
    }

    pub fn read(&self, name: &str, samples: &[Vec<u8>], alternatives: usize) -> Option<usize> {
        let key = self.key(name, samples);
        let path = self.dir.join(&key);
        let info = path.metadata().ok()?;
        if !info.is_file() || info.len() > 96 {
            return None;
        }
        let text = fs::read_to_string(path).ok()?;
        let (id, sum) = text.split_once(' ')?;
        let index = id.parse::<usize>().ok()?;
        (index <= alternatives && checksum(&key, id.as_bytes()) == sum).then_some(index)
    }

    pub fn write(&self, name: &str, samples: &[Vec<u8>], index: usize) -> io::Result<()> {
        let key = self.key(name, samples);
        let sum = checksum(&key, index.to_string().as_bytes());
        publish(&self.dir.join(key), format!("{index} {sum}").as_bytes())
    }
}

fn object(
    dir: &Path,
    hash: Sha256,
    lang: &str,
    source: &str,
    threaded: bool,
    extra: &[&str],
) -> io::Result<PathBuf> {
    let threads: &[&str] = if threaded { &["-pthread"] } else { &[] };
    object_with(dir, hash, lang, source, &[&compile_flags(), threads, extra].concat())
}

fn object_with(dir: &Path, mut hash: Sha256, lang: &str, source: &str, flags: &[&str]) -> io::Result<PathBuf> {
    let dir = &std::path::absolute(dir)?;
    field(&mut hash, lang);
    field(&mut hash, source);
    for arg in flags {
        field(&mut hash, arg);
    }
    let key = format!("{:x}", hash.finalize());
    let path = dir.join(format!("{key}.o"));
    let sum = path.with_extension("sha256");
    if let Ok(bytes) = fs::read(&path)
        && !bytes.is_empty()
        && fs::read_to_string(&sum).is_ok_and(|s| s == checksum(&key, &bytes))
    {
        return Ok(path);
    }

    // El nombre del fichero fuente puede quedar grabado en el .o.
    let mut input = tempfile::tempfile()?;
    input.write_all(source.as_bytes())?;
    std::io::Seek::rewind(&mut input)?;
    let tmp = tempfile::Builder::new().suffix(".o").tempfile_in(dir)?;
    let mut clang = Command::new("clang");
    let status = clang
        .current_dir(dir)
        .args(flags)
        .args(["-x", lang, "-", "-o"])
        .arg(tmp.path())
        .stdin(input)
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!("clang: {status}")));
    }
    let bytes = fs::read(tmp.path())?;
    if bytes.is_empty() {
        return Err(io::Error::other("clang produjo un objeto vacío"));
    }
    // Dos escritores pueden coincidir. Cada rename publica un fichero completo.
    // Una pareja incompleta o incoherente se trata como fallo de caché.
    tmp.persist(&path)?;
    publish(&sum, checksum(&key, &bytes).as_bytes())?;
    Ok(path)
}

pub fn build(
    dir: &Path,
    flags: &Flags,
    ir: &str,
    ll: &str,
    lib: &Path,
    dynamic: bool,
    threaded: bool,
    trozos: Option<usize>,
) -> io::Result<ExitStatus> {
    fs::create_dir_all(dir)?;
    let base = toolchain(dir, threaded, dynamic)?;
    // Un trozo sale solo de su texto: los que no han cambiado no se vuelven a compilar.
    let modulo = match partes::reparte(ll, trozos, false) {
        Some(r) => {
            let textos = r.textos(ll);
            partes::a_la_vez(&partes::por_tamano(&textos), |i| object(dir, base.clone(), "ir", &textos[i], threaded, &[]))?
        }
        None => vec![entero(dir, base.clone(), flags, ir, ll, threaded)?],
    };
    let mut link = Command::new("clang");
    link.args(["-shared", "-O3"])
        .args(arch_flags())
        .args(modulo)
        .arg("-o")
        .arg(lib);
    if dynamic {
        link.arg(DYNAMIC);
    }
    if threaded {
        link.arg("-pthread")
            .arg(object(dir, base.clone(), "c", RUNTIME, true, &[])?);
    }
    // `io.*` llama a `runtime/osir_io.c`; solo entra si el módulo lo usa.
    if ll.contains("@osir_io_") {
        link.arg("-pthread").arg(object(dir, base, "c", io_runtime(ll), true, &[])?);
    }
    link_library(&mut link, ll, Some(dir))
}

fn entero(dir: &Path, mut hash: Sha256, flags: &Flags, ir: &str, ll: &str, threaded: bool) -> io::Result<PathBuf> {
    field(&mut hash, ir);
    for (&name, &value) in flags {
        // Ni el directorio ni los avisos cambian la biblioteca. Los datos de calidad
        // solo eligen entre variantes, y el IR ya es el de la elegida.
        if matches!(name, "--cache-dir" | "--advice" | "--samples" | "--parts") {
            continue;
        }
        field(&mut hash, name);
        field(&mut hash, value);
        if matches!(name, "--cpu-profile" | "--dot-relu-profile") {
            field(&mut hash, fs::read(value).unwrap_or_default());
        }
        if name == "--gpu-profile" {
            for path in value.split(',') {
                field(&mut hash, fs::read(path).unwrap_or_default());
            }
        }
    }
    object(dir, hash, "ir", ll, threaded, &[])
}

// Runtime de dispositivos (producto escalar, ReLU y bucles con `--target=auto`): C y,
// en macOS, Objective-C con el shader Metal y el modelo de Core ML incrustados.
fn device_source() -> io::Result<(Vec<u8>, &'static str, &'static [&'static str])> {
    let mut src = Vec::new();
    src.write_all(include_bytes!("../../../runtime/osir_dot.c"))?;
    if cfg!(target_os = "linux") {
        src.write_all(include_bytes!("../../../runtime/osir_cuda.c"))?;
    }
    if !cfg!(target_os = "macos") {
        return Ok((src, "c", &[]));
    }
    writeln!(
        src,
        "\nstatic const char shader[] = {:?};",
        osir_llvm::runtime_dot_metal()
    )?;
    src.write_all(include_bytes!("../../../runtime/osir_dot.m"))?;
    writeln!(src, "static const unsigned char model_bytes[] = {{")?;
    for byte in include_bytes!("../../../runtime/dot.mlmodel") {
        write!(src, "{byte},")?;
    }
    writeln!(src, "}};")?;
    src.write_all(include_bytes!("../../../runtime/osir_neural.m"))?;
    Ok((src, "objective-c", &["-fobjc-arc"]))
}

// Se enlaza después de recuperar los objetos de caché, siempre con el runtime actual.
// Con `dir`, el runtime de dispositivos también sale de la caché.
pub fn link_library(
    clang: &mut Command,
    ll: &str,
    dir: Option<&Path>,
) -> io::Result<ExitStatus> {
    if ll.contains("call void @osir_rt_dot(")
        || ll.contains("call void @osir_rt_relu(")
        || ll.contains("call i64 @osir_rt_loop(")
        || ll.contains("call i64 @osir_rt_loop_cached(")
        || ll.contains("call ptr @osir_rt_device_borrow(")
        || ll.contains("declare i64 @osir_rt_gpu_query(")
        // Las que declara el propio programa, para agrupar kernels o dejar memoria en la GPU. Sin
        // GPU siguen haciendo falta: contestan que no hay.
        || ll.contains("@osir_rt_lote_inicio(")
        || ll.contains("@osir_rt_residente(")
    {
        let (mut src, lang, extra) = device_source()?;
        // Con `--observe`, el mismo runtime con las cuentas de la GPU (OBS en osir_dot.c).
        if ll.contains("@osir_obs_entra(") {
            src.splice(0..0, *b"#define OSIR_OBS 1\n");
        }
        // Y con `--count`, lo que trae las cuentas de dentro de un kernel (CUENTA).
        if ll.contains("@osir_cuenta_gpu_inicia(") {
            src.splice(0..0, *b"#define OSIR_CONTAR 1\n");
        }
        let (nodes, batch) = io_uses(ll);
        if batch {
            src.splice(0..0, *b"#define OSIR_IO_TANDA 1\n");
            if nodes {
                src.splice(0..0, *b"#define OSIR_IO_NODES 1\n");
            }
        }
        if cfg!(target_os = "macos") {
            clang.args([
                "-framework",
                "CoreML",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-fobjc-arc",
            ]);
        }
        if cfg!(target_os = "linux") {
            clang.args(["-ldl", "-pthread"]);
        }
        let cached = dir.and_then(|d| {
            let source = String::from_utf8(src.clone()).ok()?;
            fs::create_dir_all(d).ok()?;
            object(d, toolchain(d, true, false).ok()?, lang, &source, true, extra).ok()
        });
        if let Some(obj) = cached {
            clang.arg(obj);
        } else {
            let mut file = tempfile::tempfile()?;
            file.write_all(&src)?;
            std::io::Seek::rewind(&mut file)?;
            clang.args(extra).args(["-x", lang, "-"]).stdin(file);
        }
    }
    // El Neural Engine con los pesos dentro del modelo (docs/50): solo para el programa que lo declara.
    if ll.contains("@osir_rt_npu_") {
        const NEURAL: &str = include_str!("../../../runtime/osir_coreml.m");
        let mac = cfg!(target_os = "macos");
        let (lang, extra): (&str, &[&str]) = if mac { ("objective-c", &["-fobjc-arc"]) } else { ("c", &[]) };
        let ruta = match dir {
            Some(d) => d.to_path_buf(),
            None => std::env::temp_dir(),
        };
        fs::create_dir_all(&ruta)?;
        clang.arg(object(&ruta, toolchain(&ruta, true, false)?, lang, NEURAL, true, extra)?);
        if mac {
            clang.args(["-framework", "CoreML", "-framework", "CoreVideo", "-framework", "Foundation", "-fobjc-arc"]);
        }
    }
    clang.args(MATH).status()
}
