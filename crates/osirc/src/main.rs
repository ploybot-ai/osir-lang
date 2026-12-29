//! Compilador OSIR. Consulta osirc --help para ver los comandos.
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod arranque;
mod cache;
mod cli;
mod consejos;
mod correr;
mod cuentas;
mod errores;
mod escenarios;
mod formato;
mod instalar;
mod limites;
mod lineas;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod lsp;
mod nvidia;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod observa;
#[cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]
mod optimizar;
mod paquete;
mod partes;
mod sin_c;
mod tiempos;
mod tune;
mod tune_constants;
mod trials;
mod tune_cpu;
mod tune_gather;
mod tune_gpu;
mod tune_graph;
mod tune_shapes;
mod tune_resources;
mod wasm;

use osir_bindings::{JavaOptions, RustOptions, emit_c_header, emit_java_ffm, emit_java_ffm_with, emit_rust};
use osir_core::print_module;
use osir_ext_tensor::{
    QuantMatVecSpec, QuantScheme, emit_llama_block_metal, emit_qmatvec_cpu_llvm,
    emit_qmatvec_i4_cpu_llvm_mt, emit_qmatvec_metal_gpu,
};
use osir_import_llvm::import_llvm_ir;
use osir_llvm::generic::{GenericLlvmEmitter, Strategy};
use osir_llvm::{emit_cuda_gpu_kernels, emit_llvm_ir, emit_metal_gpu};
use osir_plan::{GpuBackend, PlanOptions, plan_module};
use osir_verify::{Severity, VerifyOutput, verify_module};
use std::env;
use std::fs;
use std::process;
use tiempos::Tiempos;

/// Optimiza y **vuelve a verificar** el resultado: una pasada de `osir-opt` que rompa
/// alguna invariante (tokens lineales, ámbito, disjunción) es un error interno del
/// compilador y nunca debe llegar al backend.
/// `osirc build-exe` (spec/io.md §1): el `main` del módulo se llama `osir_main` en el
/// objeto y el `main` de C de `runtime/osir_io.c` le pasa los argumentos.
fn build_exe(module: &osir_core::Module, ll: &str, exe_out: &str, observe: bool, otra: Option<&str>, lineas: Option<&lineas::Lineas>, cuentas: Option<&cuentas::Cuentas>, trozos: Option<usize>) -> Result<process::ExitStatus, String> {
    use osir_core::TypeExpr;
    let u8w = TypeExpr::Int { signed: false, width: osir_core::IntWidth::W8, sem: osir_core::IntSem::Wrap };
    let u32w = TypeExpr::Int { signed: false, width: osir_core::IntWidth::W32, sem: osir_core::IntSem::Wrap };
    let f = module.find_function("main").ok_or("build-exe: el módulo no define `main`")?;
    let ok = matches!(f.params.as_slice(),
        [(_, TypeExpr::Slice { elem: a, .. }), (_, TypeExpr::Slice { elem: i, .. }), (_, TypeExpr::StateToken(r)), (_, TypeExpr::StateToken(w))]
            if **a == u8w && **i == TypeExpr::u64_wrap() && r != "world" && w == "world")
        && matches!(f.returns.as_slice(), [(_, c), (_, TypeExpr::StateToken(r)), (_, TypeExpr::StateToken(w))] if *c == u32w && r != "world" && w == "world");
    if !ok {
        return Err("build-exe: `main` tiene que ser main<A>(argv: slice<A, shr, u8<wrap>>, argi: slice<A, shr, u64<wrap>>, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa': st<A>, w': st<world>)".into());
    }
    if ll.contains("@osir_main(") {
        return Err("build-exe: el módulo no puede definir `osir_main`".into());
    }
    let ll = ll.replace("define i32 @main(", "define i32 @osir_main(").replace("@main(", "@osir_main(");
    let ll = sin_c::reachable(&ll, "osir_main");
    let own = sin_c::basic_io(&ll);
    let needs_io = own.is_none();
    let ll = own.unwrap_or(ll);
    // Las líneas alargan el texto, y con ellas el código tiene que salir igual.
    let reparto = partes::reparte(&ll, trozos, true);
    let ll = lineas.map(|l| l.anotar(&ll, &[("osir_main", "main")])).unwrap_or(ll);
    let ll_tmp = format!("{exe_out}.tmp.ll");
    let write = |p: &str, s: &str| fs::write(p, s).map_err(|e| format!("error writing {p}: {e}"));
    let objetos = match &reparto {
        Some(r) => match partes::compila(&r.textos(&ll), &[&cache::exe_flags()[..], &["-pthread"]].concat(), exe_out) {
            Ok(Ok(o)) => Some(o),
            Ok(Err(fin)) => return Ok(fin),
            Err(e) => return Err(format!("error compiling {exe_out} in parts: {e}")),
        },
        None => None,
    };
    let mut clang = process::Command::new("clang");
    clang.args(cache::exe_flags()).args(tune::linker_arch_flag()).arg("-pthread");
    match &objetos {
        Some(o) => clang.args(&o.0),
        None => {
            write(&ll_tmp, &ll)?;
            clang.arg(&ll_tmp)
        }
    };
    clang.args(["-o", exe_out]).args(otra);
    // El objeto que sale de optimizar al enlazar se borra solo, salvo que se diga dónde dejarlo.
    let lto_tmp = format!("{exe_out}.tmp.lto");
    let guarda = lineas.is_some() && cfg!(target_os = "macos");
    if guarda {
        clang.arg(format!("-Wl,-object_path_lto,{lto_tmp}"));
    }
    // Los runtimes son los mismos en todos los programas: salen de la caché del usuario. Si no se
    // puede usar, se compilan aquí.
    let rt_cache = cache::runtime_directory();
    let mut sources = vec![];
    for (needed, name, source) in [
        (needs_io, "io", cache::io_runtime(&ll)),
        (ll.contains("@osir_rt_"), "rt", tune::RUNTIME),
    ] {
        if !needed {
            continue;
        }
        if let Some(obj) = rt_cache.as_deref().and_then(|d| cache::exe_object(d, source).ok()) {
            clang.arg(obj);
        } else {
            let tmp = format!("{exe_out}.{name}.c");
            write(&tmp, source)?;
            clang.args(["-DOSIR_IO_MAIN", &tmp]);
            sources.push(tmp);
        }
    }
    if observe {
        let tmp = format!("{exe_out}.obs.c");
        write(&tmp, optimizar::observar::RUNTIME)?;
        clang.arg(&tmp);
        sources.push(tmp);
    }
    if let Some(c) = cuentas {
        let tmp = format!("{exe_out}.cuenta.c");
        write(&tmp, cuentas::RUNTIME)?;
        clang.args(c.opciones()).arg(&tmp);
        sources.push(tmp);
        c.guardar(std::path::Path::new(exe_out)).map_err(|e| format!("error writing {exe_out}.counts: {e}"))?;
    } else {
        cuentas::olvidar(std::path::Path::new(exe_out));
    }
    let status = cache::link_library(&mut clang, &ll, rt_cache.as_deref());
    for tmp in sources.iter().chain([&ll_tmp]) {
        let _ = fs::remove_file(tmp);
    }
    if let Some(l) = lineas
        && status.as_ref().is_ok_and(|s| s.success())
        && let Err(e) = lineas::recoger(l, std::path::Path::new(exe_out))
    {
        eprintln!("aviso: {exe_out} queda sin líneas: {e}");
    }
    if guarda {
        let _ = fs::remove_file(&lto_tmp).or_else(|_| fs::remove_dir_all(&lto_tmp));
    }
    status.map_err(|e| format!("failed to invoke clang: {e}"))
}

/// `--replace=FUNCIÓN:FICHERO`: el módulo solo declara la función, y la pone el fichero que se
/// devuelve al enlazar.
fn sustituye(ll: String, pedida: Option<&str>, salida: &str) -> Result<(String, Option<String>), String> {
    let Some((funcion, fichero)) = pedida.and_then(|p| p.split_once(':')) else { return Ok((ll, None)) };
    let quita = sin_c::only_declared(&ll, funcion).ok_or_else(|| format!("--replace: el módulo no tiene ninguna función «{funcion}»"))?;
    if !fichero.ends_with(".ll") {
        return Ok((quita, Some(fichero.to_string())));
    }
    // De otro módulo entero solo se toma la función y lo que use, sin que choque con lo de este.
    let texto = fs::read_to_string(fichero).map_err(|e| format!("{fichero}: {e}"))?;
    let suya = sin_c::alone(&texto, funcion).ok_or_else(|| format!("--replace: {fichero} no define «{funcion}»"))?;
    let tmp = format!("{salida}.otra.ll");
    fs::write(&tmp, suya).map_err(|e| format!("error writing {tmp}: {e}"))?;
    Ok((quita, Some(tmp)))
}

fn borra_sustituta(otra: Option<&str>, salida: &str) {
    if let Some(o) = otra.filter(|o| **o == format!("{salida}.otra.ll")) {
        let _ = fs::remove_file(o);
    }
}

/// Conserva solo `name` y las funciones locales a las que llama transitivamente (para `emit-gpu --function`).
fn filter_module_for_function(module: &osir_core::Module, name: &str) -> Result<osir_core::Module, String> {
    use osir_core::facts::child_regions;
    use osir_core::NodeKind;
    use std::collections::{HashSet, VecDeque};

    if module.find_function(name).is_none() {
        let mut hay: Vec<&str> = module.functions.iter().map(|f| f.name.as_str()).collect();
        hay.sort_unstable();
        hay.truncate(12);
        return Err(format!("el módulo no define la función «{name}» (hay: {})", hay.join(", ")));
    }
    let mut keep = HashSet::new();
    let mut queue = VecDeque::new();
    keep.insert(name.to_string());
    queue.push_back(name.to_string());
    fn scan(m: &osir_core::Module, r: osir_core::RegionId, keep: &mut HashSet<String>, queue: &mut VecDeque<String>) {
        for &nid in &m.region(r).nodes {
            let kind = &m.node(nid).kind;
            if let NodeKind::Call { callee, .. } = kind
                && m.find_function(callee).is_some()
                && keep.insert(callee.clone())
            {
                queue.push_back(callee.clone());
            }
            for child in child_regions(kind) {
                scan(m, child, keep, queue);
            }
        }
    }
    while let Some(fname) = queue.pop_front() {
        if let Some(f) = module.find_function(&fname) {
            scan(module, f.body, &mut keep, &mut queue);
        }
    }
    let mut out = module.clone();
    out.functions.retain(|f| keep.contains(&f.name));
    out.schedules.retain(|k, _| keep.contains(k));
    Ok(out)
}

fn parse_fusion_mode(flag: Option<&str>, decided: Option<&str>) -> osir_opt::par_for_fusion::FusionMode {
    match flag.or(decided) {
        Some("1to1") => osir_opt::par_for_fusion::FusionMode::Exact1to1,
        Some("safe") => osir_opt::par_for_fusion::FusionMode::safe_rematerialize(),
        Some("auto") => osir_opt::par_for_fusion::FusionMode::default(),
        _ => osir_opt::par_for_fusion::FusionMode::None,
    }
}

fn optimize_and_reverify(
    res: VerifyOutput,
    opts: osir_opt::OptOptions,
    report_stats: bool,
    tiempos: &Tiempos,
) -> VerifyOutput {
    let mut module = res.module;
    let stats = tiempos.medir("optimizar", || osir_opt::optimize_module_with(&mut module, opts));
    if report_stats
        && (stats.par_maps_fused > 0
            || stats.par_fors_fused > 0
            || stats.algebraic_rewrites > 0
            || stats.common_subexpressions > 0
            || stats.dead_nodes_removed > 0)
    {
        eprintln!(
            "osir-opt: fused_par_maps={}, fused_par_fors={}, algebraic_rewrites={}, common_subexpressions={}, dead_nodes_removed={}",
            stats.par_maps_fused, stats.par_fors_fused, stats.algebraic_rewrites, stats.common_subexpressions, stats.dead_nodes_removed
        );
    }
    let re = tiempos.medir("verificar", || verify_module(module));
    if re.has_errors() {
        eprintln!("internal compiler error: osir-opt produced IR that fails verification (retry with --no-opt):");
        for d in re.diagnostics.iter().filter(|d| d.severity == Severity::Error) {
            eprintln!("  [{}] {}", d.code, d.message);
        }
        tiempos.salir(70);
    }
    re
}

fn main() {
    if let Some(codigo) = correr::vigila() {
        process::exit(codigo);
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Some(codigo) = observa::espera() {
        process::exit(codigo);
    }
    if std::panic::catch_unwind(run).is_err() {
        process::exit(70);
    }
}

fn run() {
    let mut args: Vec<_> = env::args().skip(1).collect();
    // `osirc launch PAQUETE -- COMANDO ...` e `install PAQUETE -- PROGRAMA ...`: lo que va tras `--` es el programa.
    // En `osirc run FICHERO -- ARGUMENTOS ...`, los argumentos de su `main`.
    let comando = match args.iter().position(|a| a == "--") {
        Some(i) if args.first().is_some_and(|c| matches!(c.as_str(), "launch" | "install" | "run" | "observe" | "compare" | "gpu")) => Some(args.split_off(i).split_off(1)),
        _ => None,
    };
    let cli = match cli::parse(&args) {
        Ok(Some(cli)) => cli,
        Ok(None) => return,
        Err(e) => {
            eprintln!("{e}");
            process::exit(2);
        }
    };
    let cmd = cli.cmd;
    let mut flags = cli.flags;
    // Para quien no llama al compilador, como `osirc install` o el motor de modelos: el perfil de la tarjeta sale del entorno.
    let gpu_profile = env::var("OSIR_GPU_PROFILE").ok().filter(|p| !p.is_empty() && matches!(cmd, "plan" | "emit-gpu" | "emit-llvm" | "build-lib"));
    if let Some(path) = &gpu_profile {
        flags.entry("--gpu-profile").or_insert(path);
    }
    let flags = flags;
    let tiempos = Tiempos::nuevos(flags.contains_key("--time-passes"));
    if cmd == "fmt" {
        tiempos.salir(formato::ejecutar(&cli.inputs, flags.contains_key("--check"), flags.contains_key("--stdin")));
    }
    if cmd == "lsp" {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        tiempos.salir(lsp::ejecutar());
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            eprintln!("osirc lsp solo funciona en Linux y macOS");
            tiempos.salir(1);
        }
    }
    if cmd == "tune-trials" {
        let input = std::io::stdin().lock();
        match trials::choose(cli.input.unwrap(), input) {
            Ok(choice) => println!("{choice}"),
            Err(e) => {
                eprintln!("tune-trials: {e}");
                tiempos.salir(1);
            }
        }
        tiempos.salir(0);
    }
    if cmd == "launch" {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let codigo = if let Some(que) = flags.get("--check") {
                arranque::comprobar(que, flags.get("--health").copied())
            } else {
                arranque::launch(
                    arranque::Opciones {
                        paquete: cli.input.unwrap(),
                        sub: flags.get("--path").copied(),
                        dir: flags.get("--dir").copied(),
                        hilos: flags.contains_key("--threads").then_some(cli.threads),
                        programa: flags.get("--program").copied(),
                        health: flags.get("--health").copied(),
                        listo: flags
                            .get("--ready-tcp")
                            .map(|a| arranque::Sonda::Tcp(a.to_string()))
                            .or_else(|| flags.get("--ready-http").map(|a| arranque::Sonda::http(a))),
                        comando: comando.unwrap_or_default(),
                        perfiles: flags.get("--profiles").copied(),
                        perfil: flags.get("--profile").copied(),
                    },
                    &tiempos,
                )
            };
            tiempos.salir(codigo);
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = comando;
            eprintln!("osirc launch solo funciona en Linux y macOS");
            tiempos.salir(1);
        }
    }
    if matches!(cmd, "observe" | "look" | "compare" | "gpu" | "machine" | "mcp") {
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        tiempos.salir(observa::ejecutar(observa::Peticion { cmd, entrada: cli.input, flags: &flags, args: comando.unwrap_or_default(), salida: cli.output.as_deref() }));
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            eprintln!("osirc {cmd} solo funciona en Linux y macOS");
            tiempos.salir(1);
        }
    }
    if matches!(cmd, "install" | "uninstall" | "list" | "env") {
        let prefix = flags.get("--prefix").copied();
        let result = match cmd {
            "list" => instalar::list(prefix),
            "env" => instalar::environment(prefix, flags.get("--append-to").copied()),
            "install" => {
                let threads = flags.contains_key("--threads").then_some(cli.threads);
                instalar::install(cli.input.unwrap(), flags.get("--ref").copied(), flags.get("--path").copied(), prefix, threads, flags.get("--target").copied(), comando.as_deref(), &tiempos)
            }
            _ => instalar::uninstall(cli.input.unwrap(), prefix),
        };
        if let Err(e) = result {
            eprintln!("{e}");
            tiempos.salir(1);
        }
        return;
    }
    let json_mode = flags.contains_key("--format");
    let baseline_mode = flags.contains_key("--baseline");
    let no_opt_mode = flags.contains_key("--no-opt");
    // Un perfil de `osirc optimize` decide también los hilos y el destino, así que se lee antes que
    // nada. Si no vale para este programa y este equipo, se compila como sin él.
    let program = flags.get("--cpu-profile").and_then(|p| Some((*p, optimizar::perfil::open(p)?)));
    let program_profile = program.is_some();
    let program = program.filter(|_| !baseline_mode && !no_opt_mode && cmd != "tune-cpu").and_then(|(path, p)| {
        let asked = flags.contains_key("--threads").then_some(cli.threads);
        let read = |p: &str| fs::read_to_string(p);
        p.and_then(|p| {
            let source = optimizar::perfil::source_key(&read(cli.input.unwrap())?, &read_recipes(flags.get("--recipes").copied()).map_err(std::io::Error::other)?);
            let d = p.accepted(asked, &source)?;
            Ok((p, d))
        }).map_err(|e| eprintln!("warning: ignoring program profile {path}: {e}; using the source values")).ok()
    });
    let decided = program.as_ref().map(|(_, d)| d.clone()).unwrap_or_default();
    let target_arg = match flags.get("--target") {
        // Para `optimize`, `auto` es otra versión que probar. La referencia es la de siempre.
        Some(_) if cmd == "optimize" => "cpu",
        _ if cmd == "tune-gpu" => "ptx",
        Some(&"cuda") => "ptx",
        Some(&"webgpu") => "wgsl",
        Some(t) => t,
        None if decided.auto_target => "auto",
        None => "cpu",
    };
    let auto_lib = matches!(cmd, "build-lib" | "build-exe") && target_arg == "auto" && !baseline_mode;
    let auto_verify = cmd == "verify" && target_arg == "auto";
    if auto_lib || auto_verify || (matches!(cmd, "plan" | "advise") && target_arg == "auto") {
        nvidia::install(auto_lib);
    }
    let threads_arg = if (auto_lib || auto_verify) && !flags.contains_key("--threads") {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32)
    } else {
        cli.threads
    };
    // Sin nada que decidir, el perfil no cambia tampoco los hilos.
    let threads_arg = program.as_ref().filter(|(_, d)| *d != Default::default()).map_or(threads_arg, |(p, d)| d.threads.unwrap_or(p.threads));
    let lang_arg = flags.get("--lang").copied().unwrap_or("java-ffm");
    let class_arg = flags.get("--class").copied().unwrap_or("OsirKernel");
    let out_path = cli.output;

    let plan_opts = if baseline_mode {
        PlanOptions::baseline_ablation()
    } else {
        let Some(base) = PlanOptions::for_target(target_arg) else {
            eprintln!("unknown target '{target_arg}' (expected cpu|wasm32|metal|ptx|wgsl|spirv|hip|auto)");
            tiempos.salir(2);
        };
        PlanOptions {
            fuse_dot_relu: !no_opt_mode && flags.contains_key("--fuse-dot-relu"),
            runtime_table: flags.contains_key("--runtime-table"),
            enable_region_disjoint_opt: base.enable_region_disjoint_opt && !flags.contains_key("--no-disjoint"),
            ..base.with_cpu_threads(threads_arg)
        }
    };

    let cpu_profile = flags.get("--cpu-profile").copied().filter(|_| !program_profile || cmd == "tune-cpu");
    let profile = flags.get("--dot-relu-profile").copied();
    if (cmd == "tune-cpu" || cpu_profile.is_some())
        && (target_arg != "cpu" || plan_opts.fuse_dot_relu || profile.is_some()
            || !(1..=64).contains(&threads_arg))
    {
        eprintln!("El ajuste de CPU requiere destino cpu, de 1 a 64 hilos y ninguna opción de fusión.");
        tiempos.salir(2);
    }
    if program_profile && (flags.get("--target").is_some_and(|t| *t != "cpu") || plan_opts.fuse_dot_relu || profile.is_some()) {
        eprintln!("Un perfil de osirc optimize ya decide el destino y no se combina con otras opciones de fusión.");
        tiempos.salir(2);
    }
    if cmd == "tune-dot-relu" {
        let shapes = flags["--shapes"];
        let output = out_path.as_deref().unwrap();
        if let Err(e) = tune::calibrate(shapes, output, plan_opts, &tiempos) {
            eprintln!("calibration error: {e}");
            tiempos.salir(1);
        }
        return;
    }
    if profile.is_some() && (plan_opts.fuse_dot_relu || target_arg != "cpu"
        || !matches!(cmd, "plan" | "emit-gpu" | "emit-llvm" | "build-lib")) {
        eprintln!("--dot-relu-profile requires CPU plan, emit-llvm or build-lib without --fuse-dot-relu");
        tiempos.salir(2);
    }
    let winners = profile.filter(|_| !(baseline_mode || no_opt_mode)).map(|path| {
        tiempos.medir("cargar perfil", || tune::load(path, plan_opts.cpu_threads)).unwrap_or_else(|e| {
            eprintln!("warning: ignoring dot-ReLU profile {path}: {e}; using separate passes");
            Vec::new()
        })
    });

    if cmd == "emit-llm-engine" {
        let code = if target_arg == "metal" {
            tiempos.medir("bajar a Metal", emit_llama_block_metal)
        } else {
            tiempos.medir("bajar a LLVM", || emit_qmatvec_i4_cpu_llvm_mt(threads_arg))
        };
        if let Some(path) = out_path {
            fs::write(&path, code).unwrap_or_else(|e| {
                eprintln!("error writing {path}: {e}");
                tiempos.salir(1);
            });
        } else {
            print!("{code}");
        }
        return;
    }

    if cmd == "emit-qmatvec" {
        let spec = QuantMatVecSpec {
            name: "qmatvec_i8_f32".to_string(),
            scheme: QuantScheme::Int8RowwiseF32,
            rows: 4096,
            cols: 4096,
        };
        let code = if target_arg == "metal" {
            tiempos.medir("bajar a Metal", || emit_qmatvec_metal_gpu(&spec))
        } else {
            tiempos.medir("bajar a LLVM", || emit_qmatvec_cpu_llvm(&spec))
        };
        if let Some(path) = out_path {
            fs::write(&path, code).unwrap_or_else(|e| {
                eprintln!("error writing {path}: {e}");
                tiempos.salir(1);
            });
        } else {
            print!("{code}");
        }
        return;
    }

    let input_path = cli.input.unwrap();
    if cmd == "import-model" {
        let bytes = tiempos.medir("leer", || fs::read(input_path)).unwrap_or_else(|e| {
            eprintln!("error reading {input_path}: {e}");
            tiempos.salir(1);
        });
        let contract = match flags.get("--contract").copied() {
            Some(s) => osir_core::frontend::NumericContract::parse(s).unwrap_or_else(|e| {
                eprintln!("{e}");
                tiempos.salir(2);
            }),
            None => osir_core::frontend::NumericContract::Ieee754,
        };
        let lora_rank = flags
            .get("--lora-rank")
            .and_then(|s| s.parse::<u64>().ok());
        let opts = osir_core::frontend::EmitOptions {
            module_name: flags.get("--module").map(|s| (*s).to_string()),
            contract,
            use_mma: flags.contains_key("--mma"),
            lora_rank,
            simplify: flags.contains_key("--simplify"),
        };
        let hint = std::path::Path::new(input_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        let imported = tiempos
            .medir("importar modelo", || {
                osir_core::frontend::import_model(hint, &bytes, &opts, flags.get("--shapes").copied())
            })
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                tiempos.salir(1);
            });
        if let Some(s) = &imported.simplified {
            eprintln!("{s}");
        }
        if let Some(path) = flags.get("--weights") {
            let Some(w) = &imported.weights else {
                eprintln!("--weights: este modelo se importa sin sus pesos");
                tiempos.salir(1);
            };
            fs::write(path, w).unwrap_or_else(|e| {
                eprintln!("error writing {path}: {e}");
                tiempos.salir(1);
            });
        }
        let notes: String = imported.notes.iter().map(|n| format!("; {}\n", n.replace('\n', " "))).collect();
        let verified = tiempos.medir("verificar", || verify_module(imported.module));
        if verified.has_errors() {
            eprintln!("internal compiler error: import-model produced IR that fails verification:");
            for d in verified.diagnostics.iter().filter(|d| d.severity == Severity::Error) {
                eprintln!("  [{}] {}", d.code, d.message);
            }
            tiempos.salir(70);
        }
        let printed = notes + &tiempos.medir("imprimir IR", || print_module(&verified.module));
        if let Some(path) = out_path {
            fs::write(&path, printed).unwrap_or_else(|e| {
                eprintln!("error writing {path}: {e}");
                tiempos.salir(1);
            });
        } else {
            print!("{printed}");
        }
        return;
    }
    let src = tiempos.medir("leer", || fs::read_to_string(input_path)).unwrap_or_else(|e| {
        eprintln!("error reading {input_path}: {e}");
        tiempos.salir(1);
    });

    if cmd == "import-llvm" {
        let imported = tiempos.medir("parsear", || import_llvm_ir("imported.llvm_l0", &src)).unwrap_or_else(|e| {
            eprintln!("{e}");
            tiempos.salir(1);
        });
        let verified = tiempos.medir("verificar", || verify_module(imported));
        if verified.has_errors() {
            for d in &verified.diagnostics {
                eprintln!("[{}] {}", d.code, d.message);
            }
            tiempos.salir(1);
        }
        println!("{}", tiempos.medir("imprimir IR", || print_module(&verified.module)));
        return;
    }

    let recipes = read_recipes(flags.get("--recipes").copied()).unwrap_or_else(|e| {
        eprintln!("{e}");
        tiempos.salir(1);
    });
    use osir_core::parser::{UnitMode, parse_for_cpu, parse_with_units};
    let units = match flags.get("--units").copied() {
        Some("off") => UnitMode::Off,
        Some("observe") => UnitMode::Observe,
        _ => UnitMode::Check,
    };
    let fuentes = errores::Fuentes { programa: input_path, recetas: flags.get("--recipes").copied() };
    if cmd == "run" {
        let unidades = flags.get("--units").map(|u| u.to_string());
        let fuente = correr::Fuente { osir: src, recetas: recipes, unidades };
        tiempos.salir(correr::run(fuente, units, &correr::Orden { flags: &flags, ruta: input_path, args: comando }, &tiempos));
    }

    let cpu_graphs = matches!(cmd, "build-lib" | "emit-llvm" | "build-exe" | "plan" | "optimize")
        && target_arg == "cpu" && !baseline_mode && !no_opt_mode
        && !flags.contains_key("--config") && !plan_opts.runtime_table;
    let parse = |choices: &tune_constants::Choices| tiempos.medir("parsear", || {
        let parse = if cpu_graphs { parse_for_cpu } else { parse_with_units };
        parse(&src, &recipes, choices, units)
    }).unwrap_or_else(|e| {
        let diags = fuentes.sintaxis(&src, &recipes, units, e);
        if json_mode && matches!(cmd, "verify" | "advise") {
            println!("{}", errores::json(&diags));
        } else {
            diags.iter().for_each(|d| eprintln!("{}", errores::linea(d)));
        }
        tiempos.salir(1);
    });
    let (mut module, mut reports) = parse(&Default::default());
    // Un perfil de constantes decide antes de expandir las plantillas, no en el plan.
    let constants = cpu_profile.filter(|_| cmd != "tune-cpu")
        .and_then(|path| Some((path, tune_constants::load(path, plan_opts.cpu_threads, &module.tuned_constants)?)));
    let cpu_profile = cpu_profile.filter(|_| constants.is_none());
    let mut constant_choices = decided.constants.clone();
    match constants {
        Some((_, Ok(choices))) if !choices.is_empty() && !baseline_mode && !no_opt_mode => {
            (module, reports) = parse(&choices);
            constant_choices = choices;
        }
        Some((path, Err(e))) => eprintln!("warning: ignoring constant profile {path}: {e}; using the source values"),
        _ => {}
    }
    if let Err(e) = decided.fits(&module) {
        eprintln!("--cpu-profile: {e}");
        tiempos.salir(1);
    }
    if !decided.constants.is_empty() {
        (module, reports) = parse(&decided.constants);
    }

    for report in reports {
        eprintln!("units {} {} {}", report.function, report.status, report.detail);
    }

    let mixed = (auto_lib || cmd == "plan" && target_arg == "auto")
        && !baseline_mode && !no_opt_mode && !flags.contains_key("--config")
        && !plan_opts.runtime_table && module.schedules.values().any(|s| s.gpu_share == Some(0) && !s.algorithms.is_empty());
    let (mut module, graphs) = if (cpu_graphs || mixed)
        && module.schedules.values().any(|s| !s.algorithms.is_empty())
    {
        let verified = verify_module(module);
        if verified.has_errors() {
            fuentes.contar(&verified.module, &verified.diagnostics);
            tiempos.salir(1);
        }
        tiempos.medir("autotune graphs", || tune_graph::select(&src, &recipes, verified.module, plan_opts, units, cache::directory(&flags).as_deref(),
            flags.get("--samples").map(std::path::Path::new), &decided.graphs, &constant_choices))
    } else { (module, Default::default()) };

    if let Err(e) = decided.aplica_cache(&mut module) {
        eprintln!("--cpu-profile: {e}");
        tiempos.salir(1);
    }

    // Separate profile keys even when only the external recipe changed.
    let src = if recipes.is_empty() { src } else { format!("{src}\0{recipes}") };

    // `emit-llvm`, `build-lib` y `emit-bindings` con `--config --scenario` generan el
    // código del escenario: el módulo con sus pistas y sus hilos y destino. El LLVM y la
    // cabecera C llevan su huella. Sin `--config` no cambia nada.
    let (mut module, plan_opts, mark, selected_profile) = match (cmd, flags.get("--config")) {
        ("plan", _) | (_, None) => (module, plan_opts, None, None),
        (_, Some(path)) => {
            let (config, mut profiles) = escenarios::load(path, &module).unwrap_or_else(|e| {
                eprintln!("{e}");
                tiempos.salir(1);
            });
            if flags.contains_key("--all-scenarios") {
                if let Err(e) = escenarios::build_all(&args, &config, out_path.as_deref().unwrap()) {
                    eprintln!("{e}");
                    tiempos.salir(1);
                }
                return;
            }
            let name = flags["--scenario"];
            let Some(s) = config.scenario(name) else {
                let names: Vec<&str> = config.scenarios.iter().map(|s| s.name.as_str()).collect();
                eprintln!("No hay escenario «{name}» en {path}: hay {}", names.join(", "));
                tiempos.salir(2);
            };
            let mark = escenarios::Mark::new(&module, s, &config);
            (s.apply(&module), s.options(plan_opts), Some(mark), s.cpu_profile.as_ref().and_then(|n| profiles.remove(n)))
        }
    };

    let trozos = partes::opcion(flags.get("--parts").copied()).unwrap_or_else(|e| {
        eprintln!("{e}");
        tiempos.salir(2);
    });

    // Plan, bindings y código nativo deben elegir la misma ABI sobre el mismo IR.
    // `plan --config` prepara cada escenario con sus propias opciones.
    let cuentas = std::cell::RefCell::new(None);
    let prepare_with = |module: osir_core::Module, plan_opts: PlanOptions, data: Option<&str>| {
        let mut res = tiempos.medir("verificar", || verify_module(module));
        if res.has_errors() {
            fuentes.contar(&res.module, &res.diagnostics);
            tiempos.salir(1);
        }
        // Los avisos van a stderr y no cambian lo que se genera (spec/advise.md).
        if matches!(cmd, "build-lib" | "build-exe") && !baseline_mode && !no_opt_mode && flags.get("--advice") != Some(&"off") {
            fuentes.contar(&res.module, &tiempos.medir("buscar avisos", || res.lints()));
            let avisos = tiempos.medir("buscar optimizaciones", || consejos::al_compilar(&res.module, plan_opts.cpu_threads, input_path));
            eprint!("{avisos}");
        }
        // En módulos escalares la optimización no cambia ni layout ni kernels.
        let needs_ir = matches!(cmd, "emit-llvm" | "build-lib" | "build-exe" | "optimize")
            || !res.module.types.is_empty()
            || res.module.schedules.values().any(|s| s.motion != Default::default() || s.egraph_cpu.is_some())
            || res.module.functions.iter().any(|f| {
                f.params.iter().any(|(_, ty)| matches!(ty, osir_core::TypeExpr::Slice { .. }))
            });
        if needs_ir && !baseline_mode && !no_opt_mode {
            let fusion_mode = parse_fusion_mode(
                flags.get("--fuse-loops").copied(),
                decided.fuse_loops.as_deref(),
            );
            res = optimize_and_reverify(
                res,
                osir_opt::OptOptions { par_for_fusion: fusion_mode },
                matches!(cmd, "build-lib" | "build-exe"),
                &tiempos,
            );
        }
        // El último uso de un temporal puede cambiar al fusionar. Asignar
        // sus reservas únicamente sobre el IR definitivo y ya verificado.
        if target_arg == "cpu" && !baseline_mode && !no_opt_mode && !flags.contains_key("--ignore-cpu-hints") {
            decided.resources.apply(&mut res.module);
        }
        let mut plan = tiempos.medir("planificar", || match &winners {
            Some(shapes) => osir_plan::plan_with_dot_relu_profile(&res.module, plan_opts, shapes),
            None => plan_module(&res.module, plan_opts),
        });
        let hints_off = if baseline_mode {
            Some("--baseline")
        } else if no_opt_mode {
            Some("--no-opt")
        } else if flags.contains_key("--ignore-cpu-hints") {
            Some("--ignore-cpu-hints")
        } else {
            None
        };
        if let Some(why) = hints_off {
            for p in &mut plan.functions {
                p.drop_cpu_hints(why);
                if baseline_mode || no_opt_mode {
                    p.auto_scan = false;
                    p.auto_gemm = false;
                }
            }
        }
        if !baseline_mode && !no_opt_mode {
            tune::use_native_sme(&mut plan);
        }
        if let Err(e) = optimizar::apply(&decided, &src, &res.module, &mut plan) {
            eprintln!("--cpu-profile: {e}");
            tiempos.salir(1);
        }
        if let Some(spec) = flags.get("--variant")
            && let Err(e) = apply_variant_force(&res.module, &mut plan, spec)
        {
            eprintln!("{e}");
            tiempos.salir(1);
        }
        if let Some(path) = cpu_profile.filter(|_| !baseline_mode && !no_opt_mode)
            && let Err(e) = tiempos.medir("cargar perfil", || tune_cpu::apply(path, &src, &res.module, &mut plan))
        {
            eprintln!("warning: ignoring CPU profile {path}: {e}; using default schedule");
        }
        if let Some(data) = data.filter(|_| !baseline_mode && !no_opt_mode) {
            if plan_opts.fuse_dot_relu {
                eprintln!("cpu_profile requiere que se desactive la fusión explícita");
                tiempos.salir(2);
            }
            if let Err(e) = tune_cpu::apply_text(data, &src, &res.module, &mut plan) {
                eprintln!("Perfil de CPU del escenario incompatible: {e}");
                tiempos.salir(1);
            }
        }
        // Con el plan ya hecho: los avisos no cambian ni los hilos ni lo que decide un perfil.
        if let Some(pedido) = flags.get("--count") {
            match cuentas::Cuentas::poner(&mut res.module, pedido, input_path, flags.get("--recipes").copied()) {
                Ok(c) => *cuentas.borrow_mut() = Some(c),
                Err(e) => {
                    eprintln!("{e}");
                    tiempos.salir(1);
                }
            }
        }
        (res.module, plan)
    };
    let prepare = |module: osir_core::Module| prepare_with(module, plan_opts, selected_profile.as_deref());
    let bajar = |module: &osir_core::Module, plan: &osir_plan::ModulePlan| {
        tiempos.medir("bajar a LLVM", || lineas::bajar(module, plan, flags.contains_key("--lines"), input_path, flags.get("--recipes").copied()))
    };

    if let Some(paths) = flags.get("--gpu-profile") {
        for path in paths.split(',') {
            match tune_gpu::apply(path, &mut module) {
                Ok(Some(note)) if cmd == "plan" && !json_mode => println!("{note}"),
                Ok(Some(_)) => {}
                // Con el del entorno se compilan también módulos que no tienen esa función.
                Ok(None) if gpu_profile.as_deref() == Some(paths) => {}
                Ok(None) => eprintln!("warning: ignoring GPU profile {path}: el módulo no tiene la función que se midió"),
                Err(e) => eprintln!("warning: ignoring GPU profile {path}: {e}; using mma(auto)"),
            }
        }
    }

    match cmd {
        "tune-gpu" => {
            let path = out_path.as_deref().unwrap();
            if fs::canonicalize(path).is_ok_and(|p| fs::canonicalize(input_path).is_ok_and(|q| p == q)) {
                eprintln!("GPU profile output must differ from the input module");
                tiempos.salir(2);
            }
            let number = |name: &str, default: u64| flags.get(name).map_or(default, |v| v.parse().unwrap());
            let options = tune_gpu::Options {
                function: flags["--function"],
                params: flags.get("--params").copied().unwrap_or(""),
                rows: flags.get("--rows").copied().unwrap_or("1,4,8,16,32,64,128,256"),
                batches: number("--batches", 8),
                budget: std::time::Duration::from_secs(number("--budget", 300)),
                candidates: number("--max-candidates", 16) as usize,
                copies: number("--input-copies", 1),
                min_blocks: number("--min-resident-blocks", 0) as u32,
                sustain_ms: number("--sustain-ms", 0),
            };
            let recipes = flags.get("--recipes").copied();
            if let Err(e) = tiempos.medir("calibrar GPU", || tune_gpu::calibrate(&module, input_path, recipes, &options, path)) {
                eprintln!("GPU calibration failed: {e}");
                tiempos.salir(1);
            }
        }
        "tune-cpu" => {
            let name = flags["--function"];
            let path = out_path.as_deref().unwrap();
            if fs::canonicalize(path).is_ok_and(|p| fs::canonicalize(input_path).is_ok_and(|q| p == q)) {
                eprintln!("CPU profile output must differ from the input module");
                tiempos.salir(2);
            }
            let (m, _) = prepare(module);
            if let Err(e) = tiempos.medir("calibrar CPU (LLVM y clang)", || {
                if flags.contains_key("--constants") {
                    tune_constants::calibrate(&m, input_path, flags.get("--recipes").copied(), name, path, plan_opts.cpu_threads)
                } else if flags.contains_key("--program-calls") {
                    tune_shapes::program::calibrate_program(&m,&src,name,&flags,path,plan_opts)
                } else if flags.contains_key("--previous-profile") || flags.contains_key("--program-flow") {
                    Err(std::io::Error::other("program options require --program-calls"))
                } else if m.find_function(name).is_some_and(|f| osir_plan::row_kernel(&m, f).is_none()) {
                    tune_shapes::calibrate(&m, &src, name, &flags, path, plan_opts)
                } else if ["--workload", "--objective", "--graph-space", "--graph-budget", "--cache-dir"].iter().any(|k| flags.contains_key(k)) {
                    Err(std::io::Error::other("graph options require an unscheduled f32 graph"))
                } else {
                    tune_cpu::calibrate(&m, &src, name, flags["--shapes"], path, plan_opts)
                }
            }) {
                eprintln!("CPU calibration failed: {e}");
                tiempos.salir(1);
            }
        }
        "optimize" => {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            {
                let (m, plan) = prepare(module);
                let result = emit_llvm_ir(&m, &plan).map_err(|e| std::io::Error::other(e.to_string())).and_then(|ll| {
                    optimizar::optimize(&m, &ll, &optimizar::buscar::Orden {
                        source: input_path,
                        recipes: flags.get("--recipes").copied(),
                        units: flags.get("--units").copied(),
                        workload: flags["--workload"],
                        graph_space: flags.get("--graph-space").copied(),
                        objective: flags.get("--objective").and_then(|o| optimizar::Objetivo::parse(o)).unwrap_or(optimizar::Objetivo::Latencia),
                        memory: flags.get("--memory").and_then(|v| optimizar::bytes(v)),
                        budget: flags.get("--budget").and_then(|v| optimizar::duration(v)).unwrap_or(std::time::Duration::from_secs(600)),
                        threads: plan_opts.cpu_threads,
                        auto_target: flags.get("--target") == Some(&"auto"),
                        only: flags.get("--only").and_then(|v| optimizar::only(v)),
                        explain: flags.contains_key("--explain"),
                        output: out_path.as_deref(),
                        text: src.split_once('\0').unwrap_or((&src, "")),
                        graphs: &graphs,
                    })
                });
                if let Err(e) = result {
                    eprintln!("optimize: {e}");
                    tiempos.salir(1);
                }
            }
            #[cfg(not(any(target_os = "macos", target_os = "linux")))]
            {
                eprintln!("osirc optimize solo funciona en Linux y macOS");
                tiempos.salir(1);
            }
        }
        "parse" => {
            println!("{}", tiempos.medir("imprimir IR", || print_module(&module)));
        }
        "grad" => {
            let verified = tiempos.medir("verificar", || verify_module(module));
            if verified.has_errors() {
                fuentes.contar(&verified.module, &verified.diagnostics);
                tiempos.salir(1);
            }
            let fn_name = flags["--function"].to_string();
            let wrt: Vec<String> = flags["--wrt"]
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let grad_name = flags.get("--name").map(|s| (*s).to_string());
            let mut differentiated = verified.module;
            let opts = osir_core::autodiff::GradOptions {
                fn_name,
                wrt,
                grad_name,
            };
            if let Err(e) = tiempos.medir("autodiff", || {
                osir_core::autodiff::add_reverse_diff(&mut differentiated, &opts)
            }) {
                eprintln!("{e}");
                tiempos.salir(1);
            }
            let re = tiempos.medir("verificar gradiente", || verify_module(differentiated));
            if re.has_errors() {
                eprintln!("internal compiler error: osirc grad produced IR that fails verification:");
                for d in re.diagnostics.iter().filter(|d| d.severity == Severity::Error) {
                    eprintln!("  [{}] {}", d.code, d.message);
                }
                tiempos.salir(70);
            }
            let printed = tiempos.medir("imprimir IR", || print_module(&re.module));
            if let Some(path) = out_path {
                fs::write(&path, printed).unwrap_or_else(|e| {
                    eprintln!("error writing {path}: {e}");
                    tiempos.salir(1);
                });
            } else {
                print!("{printed}");
            }
        }
        "verify" => {
            let res = tiempos.medir("verificar", || verify_module(module));
            // Con errores, los avisos solo distraen: medio programa puede parecer sin usar.
            let lints = if res.has_errors() { Vec::new() } else { tiempos.medir("buscar avisos", || res.lints()) };
            // Un bucle que una GPU no admite es un error si se pidió esa GPU, y una nota si se deja elegir.
            let gpu = if res.has_errors() || matches!(target_arg, "cpu" | "wasm32") { Vec::new() } else if target_arg == "auto" {
                let (m, mut plan) = prepare(res.module.clone());
                mark_dynamic_devices(&m, &mut plan, false);
                tiempos.medir("buscar límites", || osir_llvm::cpu_loops(&m, &plan)).map_or_else(|e| vec![limites::sin_codigo(&m, e)], |l| limites::notas(&m, l))
            } else {
                let plan = plan_module(&res.module, plan_opts);
                let backend = match plan.options.target {
                    osir_plan::TargetDevice::Gpu(b) => b,
                    _ => GpuBackend::Metal,
                };
                limites::errores(&res.module, tiempos.medir("buscar límites", || osir_llvm::gpu_limits_for(&res.module, &plan, backend)))
            };
            let sin_gpu = gpu.iter().any(|d| d.severity == Severity::Error);
            let pendientes = if flags.contains_key("--traps") && !res.has_errors() {
                tiempos.medir("comprobar accesos y divisiones", || res.pending_traps())
            } else { Vec::new() };
            let todos = fuentes.situar(&res.module, res.diagnostics.iter().chain(&lints).chain(&gpu).chain(&pendientes));
            if json_mode {
                println!("{}", errores::json(&todos));
            } else {
                for d in &todos {
                    let sev = match d.severity {
                        Severity::Error => "ERROR",
                        Severity::Warning => "WARN",
                        Severity::Info => "INFO",
                    };
                    // Con un solo fichero sobra decir cuál es.
                    let file = d.file.as_deref().filter(|f| *f != input_path).map(|f| format!("{f}:")).unwrap_or_default();
                    println!("{sev} [{}] {file}{}:{} ({}): {}{}", d.code, d.span.line, d.span.col, d.function, d.message, errores::consejo(d));
                }
            }
            if res.has_errors() || sin_gpu || flags.contains_key("--strict") && !lints.is_empty() {
                tiempos.salir(1);
            }
        }
        "advise" => {
            let res = tiempos.medir("verificar", || verify_module(module));
            if res.has_errors() {
                if json_mode {
                    println!("{}", errores::json(&fuentes.situar(&res.module, &res.diagnostics)));
                } else {
                    fuentes.contar(&res.module, &res.diagnostics);
                }
                tiempos.salir(1);
            }
            let maquina = std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32);
            let consejos = tiempos.medir("buscar optimizaciones", || consejos::analizar(&res.module, plan_opts, maquina));
            print!("{}", consejos::informe(&consejos, &res.module.name, input_path, json_mode));
        }
        "plan" if flags.contains_key("--config") => {
            let path = flags["--config"];
            let (config, profiles) = escenarios::load(path, &module).unwrap_or_else(|e| {
                eprintln!("{e}");
                tiempos.salir(1);
            });
            let (only, note) = match flags.get("--binary") {
                Some(bin) => {
                    let (s, note) = escenarios::binary_scenario(bin, &module, &config, path).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        tiempos.salir(1);
                    });
                    (Some(s), Some(note))
                }
                None => (flags.get("--scenario").map(|s| s.to_string()), None),
            };
            if let Some(name) = &only
                && config.scenario(name).is_none()
            {
                let names: Vec<&str> = config.scenarios.iter().map(|s| s.name.as_str()).collect();
                eprintln!("No hay escenario «{name}» en {path}: hay {}", names.join(", "));
                tiempos.salir(2);
            }
            let out = escenarios::plan(
                &module,
                &config,
                path,
                only.as_deref(),
                note.as_deref(),
                plan_opts,
                &|m, opts, name| prepare_with(m, opts, name.map(|n| profiles[n].as_str())),
                &tiempos,
            );
            print!("{out}");
            print_row_demand(&module);
        }
        "plan" => {
            let (module, mut plan) = prepare(module);
            // Las versiones por tamaño las decide el backend CPU al bajar la función: se
            // baja de verdad (como en `emit-llvm`) y se enseña lo que decidió.
            let mut adaptive = std::collections::HashSet::new();
            let mut graph_allocations = Vec::new();
            let mut cpu_paths = std::collections::BTreeSet::new();
            let arch = plan.options.arch;
            plan.explain(&module, |f, p| {
                tiempos.medir("bajar a LLVM", || {
                    osir_llvm::with_cpu_arch(arch, || GenericLlvmEmitter::emit_function(&module, f, p)).map(|l| {
                        for &(_, strategy) in &l.strategies {
                            if matches!(strategy, Strategy::Gemv | Strategy::PanelPack | Strategy::GroupDot
                                | Strategy::RowSegments | Strategy::EightRows)
                            {
                                cpu_paths.insert((f.name.clone(), strategy));
                            }
                        }
                        if module.schedules.get(&f.name).is_some_and(|s| s.inferred_temporaries) {
                            graph_allocations.push((f.name.clone(), l.heap_sites));
                        }
                        if (p.storage.layout || p.storage.compress || p.storage.compressed_bytes != 0)
                            && l.strategies.iter().any(|(_, strategy)| matches!(strategy, Strategy::Pack | Strategy::StreamSpans))
                        {
                            adaptive.insert(f.name.clone());
                        }
                        l.size_versions
                    })
                })
            });
            println!("{}", plan.to_yaml());
            for c in &module.tuned_constants {
                let all: Vec<_> = c.values.iter().map(u64::to_string).collect();
                println!("# constante {} = {} de autotune({})", c.name, c.chosen, all.join(", "));
            }
            if let Some((p, d)) = &program {
                print!("{}", p.explain(d));
            }
            print!("{}", plan.explain_text());
            for (name, strategy) in cpu_paths {
                println!("# {name}: {}", strategy.describe());
            }
            for (name, policy) in &module.schedules {
                let s = policy.storage;
                if !s.layout && !s.compress && s.compressed_bytes == 0 {
                    continue;
                }
                if adaptive.contains(name) {
                    let layout = if s.layout { "layout(auto) con posiciones fijas o grupos contiguos" } else { "posiciones fijas" };
                    let codec = if s.compress { "compress(auto) con bloques directos o diccionario exacto" } else { "bloques directos" };
                    println!("# {name}: {layout}, {codec}, bloques privados, ABI sin cambios");
                    if s.compressed_bytes != 0 {
                        let scope = if s.compressed_with_input {
                            "por hilo, con copia de la entrada para comparar"
                        } else {
                            "compartidos, solo salida e índice con ahorro neto, expulsión LRU"
                        };
                        println!("# {name}: reuse(compressed), hasta {} bytes {scope}", s.compressed_bytes);
                    }
                } else {
                    println!("# {name}: representación original (sin productor paralelo de bloques apto en CPU o pistas desactivadas)");
                }
            }
            print_row_demand(&module);
            for profile in &plan.graph_profiles {
                for report in &profile.reports {
                    println!("#   {}: {report}", profile.name);
                }
            }
            for (name, sites) in graph_allocations {
                println!("#   {name}: {sites} heap sites in emitted LLVM");
            }
            if plan.options.runtime_table {
                print!("{}", runtime_table_text(&module, &plan));
            }
            print!("{}", variant_text(&module, &plan));
            print!("{}", osir_llvm::mma_metal_text(&module, |f, at| fuentes.sitio(&module, f, at)));
            print!("{}", osir_llvm::mma_text(&module));
        }
        "emit-llvm" => {
            let (module, plan) = prepare(module);
            let (mut ll, lineas) = bajar(&module, &plan).unwrap_or_else(|e| {
                eprintln!("{}", fuentes.al_generar(&module, &e));
                tiempos.salir(1);
            });
            if let Some(m) = &mark {
                ll.push_str(&m.llvm());
            }
            if let Some(l) = &lineas {
                ll = l.anotar(&ll, &[]);
            }
            if let Some(path) = out_path {
                fs::write(&path, ll).unwrap_or_else(|e| {
                    eprintln!("error writing {path}: {e}");
                    tiempos.salir(1);
                });
            } else {
                print!("{ll}");
            }
        }
        "emit-gpu" => {
            let module = match flags.get("--function").copied() {
                Some(name) => filter_module_for_function(&module, name).unwrap_or_else(|e| {
                    eprintln!("emit-gpu: {e}");
                    tiempos.salir(1);
                }),
                None => module,
            };
            let mut res = tiempos.medir("verificar", || verify_module(module));
            if res.has_errors() {
                fuentes.contar(&res.module, &res.diagnostics);
                tiempos.salir(1);
            }
            let fusion_mode = parse_fusion_mode(
                flags.get("--fuse-loops").copied(),
                decided.fuse_loops.as_deref(),
            );
            if fusion_mode != osir_opt::par_for_fusion::FusionMode::None {
                res = optimize_and_reverify(
                    res,
                    osir_opt::OptOptions { par_for_fusion: fusion_mode },
                    false,
                    &tiempos,
                );
            }
            let gpu_opts = if target_arg == "cpu" {
                PlanOptions::for_gpu(GpuBackend::Metal)
            } else {
                plan_opts
            };
            let plan = tiempos.medir("planificar", || plan_module(&res.module, gpu_opts));
            let backend = match plan.options.target {
                osir_plan::TargetDevice::Gpu(b) => b,
                _ => GpuBackend::Metal,
            };
            let fail = || -> ! {
                // El generador para en lo primero que no admite. Aquí se dicen todos.
                for l in osir_llvm::gpu_limits_for(&res.module, &plan, backend) {
                    eprintln!("{}", fuentes.al_generar(&res.module, &l.error));
                }
                tiempos.salir(1);
            };
            match backend {
                GpuBackend::SpirV => {
                    let spv = tiempos
                        .medir("bajar a SPIR-V", || osir_llvm::emit_spirv_gpu_module(&res.module, &plan))
                        .unwrap_or_else(|_| fail());
                    if let Some(path) = out_path {
                        let written = if path.ends_with(".spv") {
                            fs::write(&path, spv.to_bytes())
                        } else {
                            fs::write(&path, spv.to_text())
                        };
                        written.unwrap_or_else(|e| {
                            eprintln!("error writing {path}: {e}");
                            tiempos.salir(1);
                        });
                    } else {
                        print!("{}", spv.to_text());
                    }
                }
                GpuBackend::Wgsl => {
                    let src = tiempos
                        .medir("bajar a WGSL", || osir_llvm::emit_wgsl_gpu(&res.module, &plan))
                        .unwrap_or_else(|_| fail());
                    if let Some(path) = out_path {
                        fs::write(&path, src).unwrap_or_else(|e| {
                            eprintln!("error writing {path}: {e}");
                            tiempos.salir(1);
                        });
                    } else {
                        print!("{src}");
                    }
                }
                GpuBackend::CudaPtx | GpuBackend::Hip => {
                    let baja = || if backend == GpuBackend::Hip { osir_llvm::emit_hip_gpu_kernels(&res.module, &plan) } else { emit_cuda_gpu_kernels(&res.module, &plan) };
                    let src = tiempos
                        .medir(if backend == GpuBackend::Hip { "bajar a HIP" } else { "bajar a CUDA" }, || baja().map(|(s, _)| s))
                        .unwrap_or_else(|_| fail());
                    if let Some(path) = out_path {
                        fs::write(&path, src).unwrap_or_else(|e| {
                            eprintln!("error writing {path}: {e}");
                            tiempos.salir(1);
                        });
                    } else {
                        print!("{src}");
                    }
                }
                GpuBackend::Metal => {
                    let src = tiempos
                        .medir("bajar a Metal", || emit_metal_gpu(&res.module, &plan))
                        .unwrap_or_else(|_| fail());
                    if let Some(path) = out_path {
                        fs::write(&path, src).unwrap_or_else(|e| {
                            eprintln!("error writing {path}: {e}");
                            tiempos.salir(1);
                        });
                    } else {
                        print!("{src}");
                    }
                }
            }
        }
        "emit-bindings" => {
            let (module, plan) = prepare(module);
            let binding_src = match lang_arg {
                "java-ffm" => tiempos.medir("generar enlaces", || emit_java_ffm(&module, &plan, class_arg)),
                "c" => {
                    let h = tiempos.medir("generar enlaces", || emit_c_header(&module, &plan));
                    mark.as_ref().map_or(h.clone(), |m| m.c_header(&h))
                }
                other => {
                    eprintln!("unknown binding lang '{other}' (expected java-ffm|c)");
                    tiempos.salir(2);
                }
            };
            if let Some(path) = out_path {
                fs::write(&path, binding_src).unwrap_or_else(|e| {
                    eprintln!("error writing {path}: {e}");
                    tiempos.salir(1);
                });
            } else {
                print!("{binding_src}");
            }
        }
        "build-exe" => {
            let (module, mut plan) = prepare(module);
            mark_dynamic_devices(&module, &mut plan, baseline_mode);
            let (ll, lineas) = bajar(&module, &plan).unwrap_or_else(|e| {
                eprintln!("{}", fuentes.al_generar(&module, &e));
                tiempos.salir(1);
            });
            let exe_out = out_path.unwrap_or_else(|| module.name.replace('.', "_"));
            let (ll, otra) = sustituye(ll, flags.get("--replace").copied(), &exe_out).unwrap_or_else(|e| {
                eprintln!("{e}");
                tiempos.salir(1);
            });
            let observe = flags.contains_key("--observe");
            let ll = if observe { optimizar::observar::instrument(&module, &plan, &ll) } else { ll };
            let status = tiempos.medir("clang", || build_exe(&module, &ll, &exe_out, observe, otra.as_deref(), lineas.as_ref(), cuentas.borrow().as_ref(), trozos)).unwrap_or_else(|e| {
                eprintln!("{e}");
                tiempos.salir(1);
            });
            borra_sustituta(otra.as_deref(), &exe_out);
            if !status.success() {
                eprintln!("clang failed with status {status}");
                tiempos.salir(1);
            }
            println!("Built native program: {exe_out}");
        }
        "build-lib" => {
            let (module, mut plan) = prepare(module);
            mark_dynamic_devices(&module, &mut plan, baseline_mode);
            let (mut ll, lineas) = bajar(&module, &plan).unwrap_or_else(|e| {
                eprintln!("{}", fuentes.al_generar(&module, &e));
                tiempos.salir(1);
            });
            if let Some(m) = &mark {
                ll.push_str(&m.llvm());
            }
            if plan.options.arch == osir_plan::CpuArch::Wasm32 {
                let wasm_out = out_path.unwrap_or_else(|| format!("{}.wasm", module.name.replace('.', "_")));
                let relaxed = flags.contains_key("--wasm-relaxed-simd");
                if let Err(e) = tiempos.medir("clang wasm32", || wasm::build_wasm(&ll, &wasm_out, relaxed)) {
                    eprintln!("{e}");
                    tiempos.salir(1);
                }
                println!("Built WebAssembly module: {wasm_out}");
                return;
            }
            let lib_out = out_path.unwrap_or_else(|| {
                if cfg!(target_os = "macos") {
                    format!("lib{}.dylib", module.name.replace('.', "_"))
                } else if cfg!(target_os = "windows") {
                    format!("{}.dll", module.name.replace('.', "_"))
                } else {
                    format!("lib{}.so", module.name.replace('.', "_"))
                }
            });
            let lib = std::path::Path::new(&lib_out);
            let header = lib.with_extension("h");
            let java = flags.contains_key("--java").then(|| lib.with_file_name(format!("{class_arg}.java")));
            let rust = flags.contains_key("--rust").then(|| lib.with_extension("rs"));
            if header == lib || java.as_deref() == Some(lib) || rust.as_deref() == Some(lib) {
                eprintln!("La biblioteca y sus enlaces necesitan rutas distintas.");
                tiempos.salir(2);
            }
            let dynamic = cfg!(target_os = "macos") && !module.foreigns.is_empty();
            let needs_rt = ll.contains("@osir_rt_");
            let observe = flags.contains_key("--observe");
            if observe {
                ll = optimizar::observar::instrument(&module, &plan, &ll);
            }
            let otra;
            (ll, otra) = sustituye(ll, flags.get("--replace").copied(), &lib_out).unwrap_or_else(|e| {
                eprintln!("{e}");
                tiempos.salir(1);
            });
            let cuentas_ref = cuentas.borrow();
            // Con líneas o cuentas no se usa la caché: el objeto lleva rutas o avisos de conteo.
            let status = if let Some(dir) = cache::directory(&flags).filter(|_| !observe && lineas.is_none() && otra.is_none() && cuentas_ref.is_none()) {
                tiempos.medir("clang", || {
                    cache::build(&dir, &flags, &print_module(&module), &ll, lib, dynamic, needs_rt, trozos)
                })
            } else {
                let ll_tmp = format!("{lib_out}.tmp.ll");
                let anotado = lineas.as_ref().map(|l| l.anotar(&ll, &[]));
                let reparto = partes::reparte(&ll, trozos, false);
                let objetos = reparto.map(|r| {
                    let textos = r.textos(anotado.as_ref().unwrap_or(&ll));
                    match tiempos.medir("clang", || partes::compila(&textos, &cache::compile_flags(), &lib_out)) {
                        Ok(Ok(o)) => o,
                        Ok(Err(fin)) => {
                            eprintln!("clang failed with status {fin}");
                            tiempos.salir(1);
                        }
                        Err(e) => {
                            eprintln!("error compiling {lib_out} in parts: {e}");
                            tiempos.salir(1);
                        }
                    }
                });
                if objetos.is_none() {
                    fs::write(&ll_tmp, anotado.as_ref().unwrap_or(&ll)).unwrap_or_else(|e| {
                        eprintln!("error writing temp LLVM IR {ll_tmp}: {e}");
                        tiempos.salir(1);
                    });
                }
                // Las líneas se recogen del objeto, así que tiene que seguir ahí después de enlazar.
                let obj_tmp = format!("{lib_out}.tmp.o");
                let entrada = if let Some(o) = &objetos {
                    o.0.clone()
                } else if lineas.is_some() {
                    let hecho = process::Command::new("clang").args(cache::compile_flags()).args([&ll_tmp, "-o", &obj_tmp]).status();
                    if !hecho.is_ok_and(|s| s.success()) {
                        eprintln!("clang no pudo compilar {ll_tmp}");
                        tiempos.salir(1);
                    }
                    vec![obj_tmp.clone().into()]
                } else {
                    vec![ll_tmp.clone().into()]
                };
                let mut clang = process::Command::new("clang");
                // El IR lleva el triple del destino; clang avisaba de que lo cambia por el
                // suyo en cada biblioteca.
                clang.args(["-shared", "-O3", "-fPIC"]).args(tune::arch_flags());
                clang.arg("-Wno-override-module").args(entrada).args(["-o", &lib_out]).args(&otra);
                // Con hilos el IR llama al pool de `runtime/osir_rt.c`: hay que enlazarlo en
                // la propia biblioteca o el enlazador no encuentra `osir_rt_par_for_parts`.
                // Las funciones `foreign "C"` las aporta el programa que carga la biblioteca;
                // en macOS una `.dylib` no puede dejar símbolos sin definir salvo que se pida.
                if dynamic {
                    clang.arg(cache::DYNAMIC);
                }
                // El runtime es el mismo en todas las bibliotecas: su objeto sale de la
                // caché del usuario. Si no se puede usar, se compila aquí como antes.
                let rt_cache = cache::runtime_directory();
                let rt_obj = needs_rt
                    .then_some(rt_cache.as_deref())
                    .flatten()
                    .and_then(|dir| tiempos.medir("runtime", || cache::runtime_object(dir, tune::RUNTIME)).ok());
                let rt_tmp = format!("{lib_out}.rt.c");
                let rt_inline = needs_rt && rt_obj.is_none();
                if let Some(obj) = &rt_obj {
                    clang.arg("-pthread").arg(obj);
                } else if rt_inline {
                    fs::write(&rt_tmp, tune::RUNTIME).unwrap_or_else(|e| {
                        eprintln!("error writing runtime source {rt_tmp}: {e}");
                        tiempos.salir(1);
                    });
                    clang.args(["-pthread", &rt_tmp]);
                }
                // `io.*` llama a `runtime/osir_io.c`; solo entra si el módulo lo usa.
                let io_tmp = format!("{lib_out}.io.c");
                let needs_io = ll.contains("@osir_io_");
                let io_obj = needs_io
                    .then_some(rt_cache.as_deref())
                    .flatten()
                    .and_then(|dir| tiempos.medir("runtime", || cache::runtime_object(dir, cache::io_runtime(&ll))).ok());
                let io_inline = needs_io && io_obj.is_none();
                if let Some(obj) = &io_obj {
                    clang.arg("-pthread").arg(obj);
                } else if io_inline {
                    fs::write(&io_tmp, cache::io_runtime(&ll)).unwrap_or_else(|e| {
                        eprintln!("error writing I/O runtime source {io_tmp}: {e}");
                        tiempos.salir(1);
                    });
                    clang.args(["-fPIC", "-pthread", &io_tmp]);
                }
                let obs_tmp = format!("{lib_out}.obs.c");
                if observe {
                    fs::write(&obs_tmp, optimizar::observar::RUNTIME).unwrap_or_else(|e| {
                        eprintln!("error writing {obs_tmp}: {e}");
                        tiempos.salir(1);
                    });
                    clang.args(["-pthread", &obs_tmp]);
                }
                let cuenta_tmp = format!("{lib_out}.cuenta.c");
                if let Some(c) = cuentas_ref.as_ref() {
                    fs::write(&cuenta_tmp, cuentas::RUNTIME).unwrap_or_else(|e| {
                        eprintln!("error writing {cuenta_tmp}: {e}");
                        tiempos.salir(1);
                    });
                    clang.arg("-fPIC").arg("-pthread").args(c.opciones()).arg(&cuenta_tmp);
                    if let Err(e) = c.guardar(lib) {
                        eprintln!("error writing {}.counts: {e}", lib.display());
                        tiempos.salir(1);
                    }
                } else {
                    cuentas::olvidar(lib);
                }
                let status = tiempos.medir("clang", || {
                    cache::link_library(&mut clang, &ll, rt_cache.as_deref())
                });
                if io_inline {
                    let _ = fs::remove_file(&io_tmp);
                }
                if observe {
                    let _ = fs::remove_file(&obs_tmp);
                }
                if cuentas_ref.is_some() {
                    let _ = fs::remove_file(&cuenta_tmp);
                }
                if let Some(l) = &lineas {
                    if status.as_ref().is_ok_and(|s| s.success())
                        && let Err(e) = lineas::recoger(l, lib)
                    {
                        eprintln!("aviso: {lib_out} queda sin líneas: {e}");
                    }
                    let _ = fs::remove_file(&obj_tmp);
                }
                let _ = fs::remove_file(&ll_tmp);
                if rt_inline {
                    let _ = fs::remove_file(&rt_tmp);
                }
                status
            };
            borra_sustituta(otra.as_deref(), &lib_out);
            let status = status.unwrap_or_else(|e| {
                eprintln!("failed to invoke clang: {e}");
                tiempos.salir(1);
            });
            if !status.success() {
                eprintln!("clang failed with status {status}");
                tiempos.salir(1);
            }
            let write = |path: &std::path::Path, code: String| {
                fs::write(path, code).unwrap_or_else(|e| {
                    eprintln!("Error al escribir {}: {e}", path.display());
                    tiempos.salir(1);
                });
            };
            let mut h = emit_c_header(&module, &plan);
            if ll.contains("call void @osir_rt_dot(") {
                h.push_str(include_str!("../../../runtime/osir_dot.h"));
            }
            write(&header, mark.as_ref().map_or(h.clone(), |m| m.c_header(&h)));
            if let Some(path) = java {
                let opts = JavaOptions {
                    package: flags.get("--java-package").copied(),
                    library: flags.get("--java-library").copied(),
                };
                write(&path, emit_java_ffm_with(&module, &plan, class_arg, &opts));
            }
            if let Some(path) = rust {
                // Sin --class, el tipo se llama como el módulo en CamelCase.
                let name = match flags.get("--class") {
                    Some(c) => c.to_string(),
                    None => module
                        .name
                        .rsplit('.')
                        .next()
                        .unwrap_or("Osir")
                        .split('_')
                        .filter(|w| !w.is_empty())
                        .map(|w| w[..1].to_ascii_uppercase() + &w[1..])
                        .collect(),
                };
                let opts = RustOptions { library: flags.get("--rust-library").copied() };
                write(&path, emit_rust(&module, &plan, &name, &opts));
            }
            println!("Built native shared library: {lib_out}");
        }
        other => {
            eprintln!("unknown subcommand '{other}'");
            tiempos.salir(2);
        }
    }
}

/// Con `--target=auto`, las funciones que eligen el dispositivo al ejecutar.
pub(crate) fn mark_dynamic_devices(module: &osir_core::Module, plan: &mut osir_plan::ModulePlan, baseline: bool) {
    let auto = !baseline && matches!(plan.options.target, osir_plan::TargetDevice::Auto { .. });
    for f in &mut plan.functions {
        f.dynamic_devices = auto && tune_graph::dynamic_devices(module, &f.fn_name);
    }
    osir_plan::mark_loop_env(module, plan);
}

/// Lo que `osirc plan --runtime-table` cuenta de la tabla de decisiones en ejecución:
/// cada umbral con su valor por defecto y su clave, y las dos funciones de la API.
fn runtime_table_text(module: &osir_core::Module, plan: &osir_plan::ModulePlan) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("#\n# Tabla de decisiones en ejecución (--runtime-table)\n");
    let (cargar, exportar) = osir_plan::runtime_table_api(module);
    match osir_llvm::runtime_table_sites(module, plan) {
        Err(e) => {
            let _ = writeln!(out, "#   no se pudo bajar el módulo: {e}");
        }
        Ok(sites) => {
            let _ = writeln!(
                out,
                "#   huella {:#018x}; {} umbrales; API: {cargar}(tabla, len), {exportar}(tabla, cap)",
                osir_llvm::runtime_table_fingerprint(module),
                sites.len()
            );
            if sites.is_empty() {
                let _ = writeln!(out, "#   ningún bucle compara su tamaño con un umbral que se pueda cambiar sin cambiar el resultado");
            }
            for s in &sites {
                let _ = writeln!(
                    out,
                    "#   {}.{}  {} = {}  (clave {:#018x}): {}",
                    s.function,
                    s.ordinal,
                    s.kind.name(),
                    s.default,
                    s.key,
                    s.kind.describe()
                );
            }
        }
    }
    out
}

/// Lo que `osirc plan` cuenta de los `variant`: cada sitio con su número en la ABI, sus
/// condiciones y cómo se elige, o la rama fijada con `--variant`.
fn variant_text(module: &osir_core::Module, plan: &osir_plan::ModulePlan) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let mut abi = 0usize;
    for (f, p) in module.functions.iter().zip(&plan.functions) {
        let sites = osir_core::variant_sites(module, f);
        if sites.is_empty() {
            continue;
        }
        if out.is_empty() {
            let (elegida, forzar) = osir_plan::variant_api(module);
            let _ = writeln!(out, "#\n# `variant` (ramas del autor según la máquina; API: {elegida}(sitio), {forzar}(sitio, rama))");
        }
        for nid in sites {
            let osir_core::NodeKind::Variant { arms, once, .. } = &module.node(nid).kind else { continue };
            let how = if *once { "una vez por proceso" } else { "en cada llamada" };
            match p.variant_force {
                Some(k) => {
                    let _ = writeln!(out, "#   {}: rama {k} fijada al compilar (--variant); no se comprueba nada", f.name);
                }
                None => {
                    let _ = writeln!(out, "#   {} (sitio {abi}): se elige {how}", f.name);
                    for (i, (c, _)) in arms.iter().enumerate() {
                        let _ = writeln!(out, "#     rama {i}: {}", osir_core::printer::fmt_bool(c));
                    }
                    let _ = writeln!(out, "#     rama {}: else", arms.len());
                    abi += 1;
                }
            }
        }
    }
    out
}

/// `--variant=f:k,g:j`: rama fijada al compilar por función.
fn apply_variant_force(module: &osir_core::Module, plan: &mut osir_plan::ModulePlan, spec: &str) -> Result<(), String> {
    for item in spec.split(',').filter(|s| !s.is_empty()) {
        let (f, k) = item.split_once(':').ok_or_else(|| format!("--variant espera FUNCIÓN:RAMA, no «{item}»"))?;
        let k: usize = k.parse().map_err(|_| format!("--variant: «{k}» no es un número de rama"))?;
        let idx = module.functions.iter().position(|x| x.name == f).ok_or_else(|| format!("--variant: no hay ninguna función «{f}»"))?;
        let sites = osir_core::variant_sites(module, &module.functions[idx]);
        if sites.is_empty() {
            return Err(format!("--variant: la función «{f}» no tiene ningún `variant`"));
        }
        for nid in sites {
            if let osir_core::NodeKind::Variant { arms, .. } = &module.node(nid).kind
                && k > arms.len()
            {
                return Err(format!("--variant: «{f}» tiene un `variant` con {} ramas (0 a {}, la última es else)", arms.len() + 1, arms.len()));
            }
        }
        plan.functions[idx].variant_force = Some(k);
    }
    Ok(())
}

/// Varias bibliotecas, en orden: los algoritmos y lo que decide cada modelo.
fn read_recipes(paths: Option<&str>) -> Result<String, String> {
    let Some(paths) = paths else { return Ok(String::new()) };
    let paths = if std::path::Path::new(paths).exists() { vec![paths] } else { paths.split(',').collect() };
    let texts: Result<Vec<_>, _> = paths.into_iter().map(|path| fs::read_to_string(path).map_err(|e| format!("error reading {path}: {e}"))).collect();
    Ok(texts?.join("\n"))
}

fn print_row_demand(module: &osir_core::Module) {
    if !module.row_demand.is_empty() {
        println!("# Row demand propagation");
        for decision in &module.row_demand {
            println!("#   {decision}");
        }
    }
}
