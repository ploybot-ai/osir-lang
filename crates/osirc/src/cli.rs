//! La ayuda y la validación comparten la lista de opciones de cada comando.
use std::collections::BTreeMap;

const CODES: &str = "Códigos de salida:
   0  Éxito
   1  Error del programa, de lectura o escritura, de parseo, verificación, bajada o clang
   2  Uso incorrecto (comando u opción desconocidos, falta el fichero o un valor)
  70  Error interno del compilador";

type Options = &'static [(&'static str, &'static str)];
const COMMON: Options = &[
    ("--help", "Muestra esta ayuda"),
    (
        "--time-passes",
        "Escribe tiempos por fase y memoria máxima en stderr",
    ),
];
const OUTPUT: Options = &[("-o FICHERO", "Ruta de salida")];
const RECIPES: Options = &[
    ("--recipes=FICHERO,...", "Declaraciones OSIR compartidas antes del cuerpo del módulo, en orden"),
    ("--units=check|observe|off", "Comprueba unidades (por defecto), informa sin rechazar o desactiva el análisis dimensional"),
];
const SAMPLES: Options = &[(
    "--samples=DIR",
    "Datos reales para los límites de calidad de `strategy` (FUNCIÓN.x.f32, .params.f32, .rows.u32)",
)];
const SERVERS: Options = &[
    ("--load=CARGA", "Compara dos servidores de modelos con la API de OpenAI y la misma carga: chat, o lo que cambie de ella, como users=4,turns=3,system=100,document=400,new=50,answer=48 (las cuatro últimas, en tokens). Tras --, los argumentos, con {puerto} donde va el puerto; en vez de un programa vale http://EQUIPO:PUERTO"),
    ("--with-args=ARGS", "Con --load, los argumentos de la otra versión, todos. Sin --with, es el mismo programa"),
    ("--with-env=NOMBRE=VALOR,...", "Con --load, variables de entorno de la otra versión"),
    ("--texts=FICHERO,...", "Con --load, de dónde salen los documentos y los mensajes"),
    ("--request=JSON", "Con --load, lo que se añade a cada petición, como {\"ignore_eos\": true}"),
    ("--path=RUTA", "Con --load y --bodies, en vez de hablar manda peticiones a esa ruta del servidor, la que sea; de la carga solo vale users"),
    ("--bodies=FICHERO", "Con --path, las peticiones: un JSON por línea, o una lista. En cada ronda van todas"),
    ("--one-at-a-time", "Con --load, no tener los dos servidores en memoria a la vez (por defecto, si no caben)"),
];
const THREADS: Options = &[("--threads=N", "Número de hilos de CPU (por defecto 1)")];
const TARGET: Options = &[(
    "--target=cpu|wasm32|metal|ptx|wgsl|spirv|hip|auto",
    "Destino del plan (por defecto cpu)",
)];
const EXE_TARGET: Options = &[(
    "--target=cpu|auto",
    "Con auto, los bucles compatibles van también en la GPU, como en build-lib (por defecto cpu)",
)];
const TEMPLATE: Options = &[(
    "--target=cpu|metal",
    "Emite LLVM para CPU o Metal para GPU (por defecto cpu)",
)];
const OPT: Options = &[
    ("--baseline", "Usa el plan de referencia sin optimizaciones"),
    ("--no-opt", "Desactiva la optimización del módulo"),
    (
        "--no-disjoint",
        "No usa los hechos de disjunción (sin noalias), para medir lo que aportan",
    ),
    ("--ignore-cpu-hints", "Descarta las pistas de CPU"),
    ("--fuse-dot-relu", "Fusiona el producto escalar y ReLU"),
    (
        "--runtime-table",
        "Umbrales de tamaño en una tabla que el programa carga en ejecución",
    ),
    (
        "--variant=FUNCIÓN:RAMA,...",
        "Fija la rama de cada `variant` de la función al compilar (else, la última)",
    ),
    (
        "--fuse-loops=none|1to1|safe|auto",
        "Fusiona bucles par_for productor-consumidor y elimina buffers locales (por defecto none)",
    ),
];
const LINES: Options = &[(
    "--lines",
    "Guarda aparte de qué línea de OSIR sale cada instrucción, para osirc observe y los depuradores. El código no cambia",
)];
const COUNT: Options = &[(
    "--count=QUÉ,...",
    "Cuenta cuántas veces pasa por esas líneas y con qué valores: FUNCIÓN, FUNCIÓN:%VALOR, LÍNEA, LÍNEA-LÍNEA, FICHERO:LÍNEA o all. Compila otro programa, más lento; el resultado es el mismo",
)];
const REPLACE: Options = &[(
    "--replace=FUNCIÓN:FICHERO",
    "Usa la función de ese fichero (.c, .ll, .s u .o) en vez de la del módulo. Para probar otra versión: osirc compare la mide",
)];
const VIEW: Options = &[
    ("--last=SEGUNDOS", "Solo lo que ha pasado en los últimos segundos (por defecto, desde el arranque)"),
    ("--top=N", "Cuántas líneas de código enseña (por defecto 12)"),
    ("--asm=FUNCIÓN", "Enseña también su código máquina, con el tiempo de cada instrucción"),
    ("--phases=FUNCIÓN", "Reparte el tiempo de esa función entre sus bucles, lo que llama y las piezas que le pone el compilador"),
    ("--format=json", "Lo mismo en JSON"),
];
const COMPILED: Options = &[
    ("--recipes=FICHERO,...", "Para compilar un .osir: declaraciones compartidas"),
    ("--units=check|observe|off", "Para compilar un .osir: análisis de unidades"),
    ("--threads=N", "Para compilar un .osir: número de hilos de CPU (por defecto 1)"),
    ("--target=cpu|auto", "Para compilar un .osir: con auto los bucles compatibles van también en la GPU"),
    ("--cpu-profile=FICHERO", "Para compilar un .osir: perfil de tune-cpu o de optimize"),
    ("--stdin=FICHERO", "Lo que recibe el programa por la entrada estándar"),
];
const ADVICE: Options = &[(
    "--advice=warn|off",
    "Avisa en stderr de optimizaciones que se pueden aplicar (por defecto) o calla",
)];
const PARTS: Options = &[(
    "--parts=N",
    "En cuántos trozos se compila a la vez, de 1 a 64. Con auto, que es lo que hace si no se dice, los que pida el tamaño del programa: uno si es corto",
)];
const PROFILE: Options = &[
    (
        "--cpu-profile=FICHERO",
        "Carga un perfil de osirc optimize, o de tune-cpu (1 a 64 hilos)",
    ),
    (
        "--dot-relu-profile=FICHERO",
        "Carga un perfil de tune-dot-relu",
    ),
    (
        "--gpu-profile=FICHERO",
        "Carga perfiles de tune-gpu, separados por comas, para la GPU en que se midieron (por defecto OSIR_GPU_PROFILE)",
    ),
];
const CPU_PROFILE: Options = &[(
    "--cpu-profile=FICHERO",
    "Carga un perfil de osirc optimize, o de tune-cpu (1 a 64 hilos)",
)];
const OBSERVE: Options = &[(
    "--observe",
    "Pone avisos en las funciones: al acabar, el programa escribe en OSIR_OBSERVE lo que ha hecho (spec/optimize.md)",
)];
const OPTIMIZE: Options = &[
    ("--workload=FICHERO", "La carga real en JSON (osir_workload 1): cómo se ejecuta y cuánto pesa cada caso"),
    ("--objective=latency|p95|throughput|serving|memory", "Lo que se quiere mejorar (por defecto latency); serving es latencia y ritmo por igual"),
    ("--memory=N", "Memoria máxima del programa, por ejemplo 22GB o 512MiB: lo que pase no vale"),
    ("--budget=TIEMPO", "Cuánto puede tardar, por ejemplo 90s, 30m o 2h (por defecto 10m)"),
    ("--threads=N", "Hilos como mucho, y los de la referencia (por defecto, los de esta máquina)"),
    ("--target=cpu|auto", "Con auto prueba también a repartir con la GPU (por defecto cpu)"),
    ("--graph-space=classic|memory|stages|full|fusion|search", "En grafos sin política, calibra ese espacio, activa fusión grafo+tesela+memoria (fusion) o compara todos (search)"),
    ("--only=EJES", "Busca solo en esto: options, threads, target, constants, graphs, variants, kernels, fusion o cache, con comas (por defecto todos salvo cache)"),
    ("--explain", "Solo ejecuta la carga una vez, y dice qué ha visto y qué probaría"),
    ("-o PERFIL", "Perfil con lo que ha ganado, para --cpu-profile"),
];
const CONFIG: Options = &[
    (
        "--config=FICHERO",
        "Escenarios en JSON (osir_config 1): qué decide cada uno",
    ),
    (
        "--scenario=NOMBRE",
        "Solo ese escenario, con su plan completo (requiere --config)",
    ),
    (
        "--binary=FICHERO",
        "El escenario con que se compiló ese binario (requiere --config)",
    ),
];
const BUILD_CONFIG: Options = &[
    (
        "--config=FICHERO",
        "Escenarios en JSON (osir_config 1); requiere --scenario",
    ),
    (
        "--scenario=NOMBRE",
        "Genera el código de ese escenario, con su huella",
    ),
];
const CLASS: Options = &[(
    "--class=NOMBRE",
    "Nombre de clase Java (por defecto OsirKernel)",
)];
const TUNE: Options = &[
    (
        "--shapes=DxN,...",
        "Dimensiones que se medirán, por ejemplo 4x16384,16384x4",
    ),
    ("--target=cpu", "Calibra en la CPU local"),
    ("-o FICHERO", "Guarda el perfil de calibración"),
];

const INSTALL: Options = &[
    ("--target=cpu|auto", "Destino predeterminado para bibliotecas sin target ni scenario (por defecto cpu)"),
    (
        "--ref=REV",
        "Rama, etiqueta o commit completo (también <repositorio>@REV; con 1.2.0 se prueba además v1.2.0)",
    ),
    (
        "--path=DIR",
        "Subdirectorio del repositorio que es el paquete (su osir.json, o sus .osir)",
    ),
    (
        "--prefix=DIR",
        "Dónde se instala (por defecto OSIR_HOME, o ~/.osir)",
    ),
    (
        "--threads=N",
        "Hilos de las bibliotecas que no fijan los suyos (por defecto 1)",
    ),
];
const LAUNCH: Options = &[
    (
        "--path=DIR",
        "Subdirectorio del repositorio que es el paquete, si usa ficheros de fuera de él",
    ),
    (
        "--dir=DIR",
        "Dónde se guarda lo compilado (por defecto OSIR_LAUNCH_DIR, o la caché del usuario)",
    ),
    (
        "--threads=N",
        "Hilos de las bibliotecas que no fijan los suyos (por defecto, las CPU que tiene el proceso)",
    ),
    (
        "--program=NOMBRE",
        "Programa del paquete que se ejecuta, si tiene más de uno",
    ),
    (
        "--health=DIRECCIÓN",
        "Dónde se sirven /livez, /readyz y /status (por defecto OSIR_HEALTH_ADDR, o 127.0.0.1:8081)",
    ),
    (
        "--ready-tcp=HOST:PUERTO",
        "Listo cuando el programa acepta conexiones en esa dirección",
    ),
    (
        "--ready-http=HOST:PUERTO/RUTA",
        "Listo mientras esa ruta del programa responda 2xx",
    ),
    (
        "--profile=NOMBRE[,NOMBRE]",
        "Perfiles de osir-launch.json que se aplican, en orden (por defecto OSIR_PROFILE)",
    ),
    (
        "--profiles=FICHERO",
        "Fichero de perfiles (por defecto OSIR_PROFILES_FILE, o osir-launch.json del paquete)",
    ),
    (
        "--check=live|ready",
        "Pregunta a un osirc launch en marcha; sale con 0 si responde 200 (para HEALTHCHECK)",
    ),
];
const UNINSTALL: Options = &[(
    "--prefix=DIR",
    "Dónde se instaló (por defecto OSIR_HOME, o ~/.osir)",
)];

struct Command {
    name: &'static str,
    description: &'static str,
    input: &'static str,
    groups: &'static [Options],
}

const OSIR: &str = "<fichero.osir>";
const COMMANDS: &[Command] = &[
    Command {
        name: "parse",
        description: "Analiza e imprime el módulo OSIR.",
        input: OSIR,
        groups: &[RECIPES],
    },
    Command {
        name: "verify",
        description: "Verifica el módulo y muestra diagnósticos.",
        input: OSIR,
        groups: &[
            RECIPES,
            &[
                ("--format=json", "Emite diagnósticos en JSON"),
                ("--target=metal|cuda|ptx|wgsl|webgpu|spirv|hip|auto", "Dice además qué no admite esa GPU. Con auto, qué bucles se quedan en la CPU y por qué"),
                ("--traps", "Informa de accesos y divisiones enteras sin demostrar (I702)"),
                ("--strict", "Termina con error también si hay avisos W201, W202, W203 o W701 (spec/verifier-invariants.md)"),
            ],
        ],
    },
    Command {
        name: "fmt",
        description: "Pone en limpio la sangría y los espacios de uno o varios programas, o de todos los de una carpeta (spec/editores.md). No parte líneas ni cambia lo que se compila.",
        input: "<fichero.osir|carpeta>...",
        groups: &[&[
            ("--check", "No escribe nada: enumera los que cambiarían y, si hay alguno, termina con 1"),
            ("--stdin", "Lee el programa por la entrada estándar y lo escribe por la salida"),
        ]],
    },
    Command {
        name: "lsp",
        description: "Servidor de lenguaje para editores (LSP por la entrada y la salida estándar): errores, tipos, regiones, unidades, consejos y arreglos mientras se escribe (spec/editores.md).",
        input: "",
        groups: &[&[("--stdio", "No cambia nada: algunos editores la añaden siempre")]],
    },
    Command {
        name: "plan",
        description: "Muestra el plan YAML y explica sus decisiones.",
        input: OSIR,
        groups: &[RECIPES, SAMPLES, OPT, TARGET, THREADS, PROFILE, CONFIG],
    },
    Command {
        name: "advise",
        description: "Dice dónde aplica una estrategia de optimización y qué operación recomienda.",
        input: OSIR,
        groups: &[
            RECIPES,
            THREADS,
            &[("--target=cpu|auto", "Con auto, dice también lo que hace en los bucles que pueden ir a la GPU (por defecto cpu)")],
            &[("--format=json", "Emite los consejos en JSON")],
        ],
    },
    Command {
        name: "emit-llvm",
        description: "Genera IR de LLVM.",
        input: OSIR,
        groups: &[RECIPES, SAMPLES, OPT, TARGET, THREADS, PROFILE, BUILD_CONFIG, LINES, OUTPUT],
    },
    Command {
        name: "emit-gpu",
        description: "Genera código Metal, CUDA C, WebGPU/WGSL o SPIR-V.",
        input: OSIR,
        groups: &[
            RECIPES,
            &[("--target=metal|auto|cuda|ptx|wgsl|webgpu|spirv|hip", "Destino de GPU (por defecto metal; cuda/ptx generan CUDA C, wgsl/webgpu generan WGSL, spirv emite .spv binario si -o termina en .spv o .spvasm; hip genera HIP C para AMD)")],
            &[("--function=NOMBRE", "Solo genera código para esta función y las que llame, saltando el resto del módulo")],
            &[("--gpu-profile=FICHERO", "Carga perfiles de tune-gpu, separados por comas, para la GPU en que se midieron (por defecto OSIR_GPU_PROFILE)")],
            &[("--fuse-loops=none|1to1|safe|auto", "Fusiona bucles par_for productor-consumidor y elimina buffers locales (por defecto none)")],
            OUTPUT,
        ],
    },
    Command {
        name: "emit-bindings",
        description: "Genera una cabecera C o enlaces Java FFM.",
        input: OSIR,
        groups: &[
            RECIPES,
            &[(
                "--lang=java-ffm|c",
                "Lenguaje de salida (por defecto java-ffm)",
            )],
            CLASS,
            OPT,
            TARGET,
            THREADS,
            BUILD_CONFIG,
            OUTPUT,
        ],
    },
    Command {
        name: "build-exe",
        description: "Compila con clang un programa: el módulo tiene que definir main<A>(argv, argi, sa: st<A>, w: st<world>) -> (code: u32<wrap>, sa', w') (spec/io.md).",
        input: OSIR,
        groups: &[
            RECIPES,
            OPT,
            EXE_TARGET,
            THREADS,
            LINES,
            COUNT,
            REPLACE,
            ADVICE,
            PARTS,
            CPU_PROFILE,
            OBSERVE,
            BUILD_CONFIG,
            &[(
                "-o PROGRAMA",
                "Ruta del programa (por defecto, el nombre del módulo)",
            )],
        ],
    },
    Command {
        name: "build-lib",
        description: "Compila con clang y genera la biblioteca y su cabecera .h en el mismo directorio (o un módulo .wasm con --target=wasm32). Con --target=auto ajusta los hilos y reparte bucles compatibles entre CPU, Metal y Neural Engine (OSIR_NPU_FP16=1).",
        input: OSIR,
        groups: &[
            RECIPES,
            OPT,
            TARGET,
            THREADS,
            LINES,
            COUNT,
            REPLACE,
            ADVICE,
            PARTS,
            SAMPLES,
            PROFILE,
            OBSERVE,
            &[("--all-scenarios", "Compila una biblioteca en un subdirectorio por escenario de --config")],
            BUILD_CONFIG,
            &[
                (
                    "--wasm-relaxed-simd",
                    "Con --target=wasm32, usa el FMA y el producto de bytes relajados de WebAssembly SIMD (sin él conserva fmul+fadd y el SIMD normal)",
                ),
                (
                    "--cache-dir=DIR",
                    "Reutiliza objetos en DIR (por defecto OSIRC_CACHE, si está definida). Sin ella, el runtime se guarda en la caché del usuario (OSIRC_RUNTIME_CACHE=0 lo desactiva)",
                ),
                (
                    "-o BIBLIOTECA",
                    "Ruta de la biblioteca (por defecto se usa el nombre del módulo)",
                ),
                (
                    "--java",
                    "Genera también <Clase>.java junto a la biblioteca",
                ),
                (
                    "--java-library=RUTA",
                    "Ruta final de la biblioteca: la clase Java la carga con new <Clase>(arena)",
                ),
                (
                    "--java-package=NOMBRE",
                    "Paquete Java de la clase (por defecto, el paquete sin nombre)",
                ),
                (
                    "--rust",
                    "Genera también lib<nombre>.rs junto a la biblioteca: un módulo Rust sin dependencias que la carga con dlopen",
                ),
                (
                    "--rust-library=RUTA",
                    "Ruta final de la biblioteca: el módulo Rust la carga con <Clase>::load()",
                ),
            ],
            CLASS,
        ],
    },
    Command {
        name: "run",
        description: "Ejecuta una función sin esperar a compilarla (spec/run.md). Un programa con `main` empieza interpretado mientras se compila, y las siguientes veces va ya compilado. Es una opción aparte.",
        input: OSIR,
        groups: &[
            RECIPES,
            &[
                ("--function=NOMBRE", "Función que se ejecuta, si el módulo tiene más de una y ninguna es `main`"),
                (
                    "--args=NOMBRE=VALOR,...",
                    "Argumentos: un número, o @FICHERO (binario), zeros:N o [v1,v2,...] para un slice",
                ),
                ("--out=NOMBRE=FICHERO,...", "Guarda en binario los slices que escribe la función"),
                ("--repeat=N", "Ejecuta N veces y muestra la mediana y el p95"),
                (
                    "--native=auto|off|only",
                    "Pasa a código nativo si el trabajo dura (por defecto), nunca, o ejecuta solo en nativo",
                ),
                ("--explain", "Dice qué bucles van por bloques y cuáles vuelta a vuelta, y por qué"),
            ],
        ],
    },
    Command {
        name: "observe",
        description: "Ejecuta un programa y dice por dónde va, en qué líneas se le va el tiempo, en qué espera y cómo está el equipo (spec/observe.md). El programa no cambia. Un .osir se compila antes con --lines. El informe va a stderr, o a -o.",
        input: "<programa>",
        groups: &[
            &[
                ("--background", "Lo deja en segundo plano y dice el nombre de la sesión, para verla con osirc look"),
                ("--every=SEGUNDOS", "Enseña cómo va cada tantos segundos"),
                ("--repeat=N", "Lo ejecuta N veces seguidas y suma lo visto. Para programas que duran muy poco. Lo que escribe no va a la consola"),
                ("--stdout=FICHERO", "Adónde va lo que escribe el programa; /dev/null para no guardarlo"),
                ("--period-us=N", "Cada cuánto se mira, en microsegundos (por defecto 1000, mínimo 100)"),
                ("--memory", "Interpone malloc/calloc/realloc/free y muestra reservas, pico vivo y posibles fugas por línea"),
            ],
            COUNT,
            VIEW,
            COMPILED,
            OUTPUT,
        ],
    },
    Command {
        name: "look",
        description: "Mira por dónde va un programa lanzado con osirc observe, sin pararlo. last es la última sesión y all las enumera.",
        input: "<sesión|last|all>",
        groups: &[
            VIEW,
            &[
                ("--wait=SEGUNDOS", "Espera antes de mirar, o hasta que acabe si acaba antes"),
                ("--pid=N", "Otro proceso de la misma sesión"),
                ("--diff=SESIÓN", "Compara esta sesión con otra línea a línea y función a función"),
                ("--counts-from=SESIÓN", "Cruza las muestras de CPU con las cuentas de otra sesión para ver el tiempo medio por pasada"),
                ("--stop", "Termina el programa y enseña lo que se vio"),
            ],
        ],
    },
    Command {
        name: "compare",
        description: "Mide otra versión de un programa, de una biblioteca o de una sola función frente a la actual, con la misma entrada y por turnos, y comprueba que el resultado sea el mismo. Para una biblioteca, tras -- va la orden que la usa, con {} donde va su ruta.",
        input: "<actual|sesión>",
        groups: &[
            &[
                ("--with=FICHERO", "La otra versión: un ejecutable, una biblioteca o un .osir. Con --function, también .c, .ll, .s u .o"),
                ("--function=NOMBRE", "Cambia solo esa función. Sin --with, dice cómo hay que declararla"),
                ("--outputs=FICHERO,...", "Ficheros que escribe el programa y que tienen que salir iguales"),
                ("--rounds=N", "Cuántas veces se ejecuta cada una (por defecto 15, y 10 con --load; hacen falta 6 para concluir)"),
                ("--max-seconds=N", "Tiempo para medir (por defecto 30, y 120 con --load)"),
                ("--format=json", "El resultado en JSON"),
            ],
            SERVERS,
            COMPILED,
        ],
    },
    Command {
        name: "gpu",
        description: "Qué hace la GPU mientras trabaja el programa: el tiempo de cada núcleo, por fases si es un servidor de modelos; qué ha acabado en la CPU, de qué función y por qué; y qué frena a la GPU. Tras --, los argumentos, con {puerto} donde va el puerto si es un servidor.",
        input: "PROGRAMA",
        groups: &[&[
            ("--source=FICHERO", "El .osir del que sale un ejecutable (por defecto, el que esté a su lado con el mismo nombre y .osir detrás)"),
            ("--load=CARGA", "De un servidor, la carga: users=4,system=100,document=400,new=50,answer=48. Lee preguntas de system y document tokens, y escribe respuestas de answer a preguntas de new"),
            ("--texts=FICHERO,...", "De dónde salen las preguntas"),
            ("--request=JSON", "Lo que se añade a cada petición, como {\"ignore_eos\": true}"),
            ("--max-seconds=S", "Cuánto mirar (por defecto 60)"),
            ("--format=json", "Lo mismo en JSON"),
        ]],
    },
    Command {
        name: "machine",
        description: "Qué procesador es y cómo está el equipo ahora: núcleos ocupados, memoria, temperatura, GPU y qué otros programas compiten.",
        input: "",
        groups: &[&[("--format=json", "Lo mismo en JSON")]],
    },
    Command {
        name: "mcp",
        description: "Servidor MCP por la entrada y la salida estándar, para que un agente use observe, look, compare y machine.",
        input: "",
        groups: &[],
    },
    Command {
        name: "install",
        description: "Instala un paquete OSIR de GitHub: programas, bibliotecas, cabeceras C y clases Java. Después de --, un programa del paquete que se ejecuta una vez al acabar de compilar, para dejar algo ya calculado.",
        input: "<repositorio>",
        groups: &[INSTALL],
    },
    Command {
        name: "launch",
        description: "Compila un paquete para la CPU, los hilos y la memoria de esta máquina la primera vez, lo guarda y ejecuta su programa, con sondas de vida y de listo.",
        input: "<paquete>",
        groups: &[LAUNCH],
    },
    Command {
        name: "list",
        description: "Enumera los paquetes instalados en el prefijo.",
        input: "",
        groups: &[UNINSTALL],
    },
    Command {
        name: "env",
        description: "Muestra cómo cargar el entorno o añade la línea al perfil indicado.",
        input: "",
        groups: &[UNINSTALL, &[("--append-to=FICHERO", "Añade la orden al perfil de shell que indiques")]],
    },
    Command {
        name: "uninstall",
        description: "Desinstala un paquete instalado con osirc install.",
        input: "<paquete>",
        groups: &[UNINSTALL],
    },
    Command {
        name: "grad",
        description: "Genera automáticamente la función de gradientes inversos (autodiff sobre RVSDG) en OSIR-Core v1 puro y verificado.",
        input: OSIR,
        groups: &[
            RECIPES,
            &[
                ("--function=NOMBRE", "Función a diferenciar en modo inverso"),
                ("--wrt=P1,P2,...", "Parámetros respecto a los cuales derivar (escalares o slices shr)"),
                ("--name=NOMBRE", "Nombre de la función generada (por defecto <función>_grad)"),
            ],
            OUTPUT,
        ],
    },
    Command {
        name: "import-model",
        description: "Importa un modelo declarativo (HuggingFace config.json, GGUF v2/v3 o grafo ONNX) y emite un módulo OSIR-Core v1 verificado.",
        input: "<config.json|modelo.gguf|grafo.onnx>",
        groups: &[
            &[
                ("--contract=ieee754|reassoc|approx", "Contrato numérico de los núcleos generados (por defecto ieee754, con las sumas en orden; con reassoc los productos y las convoluciones tardan mucho menos)"),
                ("--module=NOMBRE", "Nombre del módulo OSIR generado"),
                ("--mma", "Añade la política `mma(auto)` sobre las proyecciones lineales"),
                ("--shapes=x:1x3x224x224,lote:1", "Formas fijas para un ONNX: la de una entrada, la de la imagen que da un ImageDecoder o el tamaño de una dimensión con nombre (`auto`: las del fichero)"),
                ("--weights=FICHERO", "Guarda en safetensors los pesos del ONNX que quedan como parámetros"),
                ("--simplify", "Con --shapes, quita antes los canales, los tensores y los nodos que no aportan nada, y dice cuáles. Supone que dentro de la red no hay infinitos ni NaN"),
                ("--lora-rank=R", "Emite `lora_linear` de rango R y genera automáticamente `lora_linear_grad` con autodiff"),
            ],
            OUTPUT,
        ],
    },
    Command {
        name: "import-llvm",
        description: "Importa IR de LLVM y lo imprime como OSIR.",
        input: "<fichero.ll>",
        groups: &[],
    },
    Command {
        name: "optimize",
        description: "Decide para el programa entero con su carga real: la ejecuta, ve dónde se va el tiempo, prueba hilos, constantes, ramas, núcleos por tamaño y opciones del programa, y guarda lo que gana. Sin una mejora demostrada, el perfil no cambia nada (spec/optimize.md).",
        input: OSIR,
        groups: &[RECIPES, OPTIMIZE],
    },
    Command {
        name: "tune-gpu",
        description: "Mide en la GPU de NVIDIA de esta máquina las formas de un producto con mma(auto) y guarda las que ganan.",
        input: OSIR,
        groups: &[
            RECIPES,
            &[("--target=cuda", "La GPU que se calibra; es la única por ahora"),
              ("--function=NOMBRE", "Función que se medirá"),
              ("--params=NOMBRE=N,...", "Los u64 de la función: filas de pesos y columnas"),
              ("--rows=N,...", "Filas de entrada que se miden (por defecto, 1,4,8,16,32,64,128,256)"),
              ("--batches=N", "Lotes, si los pesos cambian de unas filas de entrada a otras: --rows son las de cada uno (8)"),
              ("--budget=SEGUNDOS", "Tiempo total, con las compilaciones (300)"),
              ("--min-resident-blocks=N", "Descarta alternativas que estimen menos bloques residentes por procesador (1 a 16). Conserva mma(auto)"),
              ("--input-copies=N", "Alterna entre N copias residentes de las entradas (1 a 16, por defecto 1)"),
              ("--sustain-ms=N", "Trabajo continuo antes de medir cada finalista, en ms (1 a 5000)"),
              ("--max-candidates=N", "Formas de la primera ronda, de 1 a 64 (16)")],
            &[("-o FICHERO", "Guarda el perfil de calibración")],
        ],
    },
    Command {
        name: "tune-cpu",
        description: "Calibra una reducción por filas o un grafo f32 sin política en la CPU local. En grafos, las formas son ancho de entrada x filas.",
        input: OSIR,
        groups: &[
            RECIPES,
            &[("--function=NOMBRE", "Función que se medirá"),
              ("--constants", "Mide las constantes autotune(...) de las plantillas con --function, sin --shapes"),
              ("--workload=NOMBRE", "Secuencia declarada para el grafo, en lugar de --shapes"),
              ("--objective=median|p95|throughput", "Objetivo temporal para grafos"),
              ("--graph-space=classic|memory|stages|full", "Espacio de comparación en grafos"),
              ("--program-calls=N", "Validar el despacho para N secuencias de formas y funciones separadas por coma"),
              ("--program-flow=independent|chain", "Secuencia de llamadas independientes o salida como entrada siguiente"),
              ("--previous-profile=FICHERO", "Control anterior compatible para --program-calls"),
              ("--graph-budget=MS,BYTES,N", "Tiempo, bytes de LLVM y núcleos del grafo"),
              ("--cache-dir=DIR", "Reutiliza perfiles completos de grafos compatibles")],
            TUNE,
            THREADS,
        ],
    },
    Command {
        name: "tune-trials",
        description: "Lee tiempos por stdin. Una línea por forma y ronda, muestras de cada variante separadas por |. screen elige finalista, validate valida un par y program compara programas completos contra el primero (cribado y tres rondas por forma).",
        input: "<screen|validate|program>",
        groups: &[],
    },
    Command {
        name: "tune-dot-relu",
        description: "Calibra la fusión de producto escalar y ReLU.",
        input: "",
        groups: &[TUNE, THREADS],
    },
    Command {
        name: "emit-llm-engine",
        description: "Genera la plantilla del motor LLM.",
        input: "",
        groups: &[TEMPLATE, THREADS, OUTPUT],
    },
    Command {
        name: "emit-qmatvec",
        description: "Genera el producto matriz-vector cuantizado.",
        input: "",
        groups: &[
            TEMPLATE,
            &[(
                "--threads=N",
                "Aceptado por compatibilidad (plantilla fija)",
            )],
            OUTPUT,
        ],
    },
];

impl Command {
    fn options(&self) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
        self.groups
            .iter()
            .copied()
            .chain([COMMON])
            .flat_map(|group| group.iter().copied())
    }

    fn help(&self) {
        let required = match self.name {
            "tune-cpu" => " --function=NOMBRE (--shapes=DxN,... | --workload=NOMBRE | --constants) -o PERFIL",
            "tune-gpu" => " --function=NOMBRE --params=NOMBRE=N,... -o PERFIL",
            "tune-dot-relu" => " --shapes=DxN,... -o PERFIL",
            "optimize" => " --workload=FICHERO (-o PERFIL | --explain)",
            _ => "",
        };
        let trailing = match self.name {
            "launch" => " [-- COMANDO ARGUMENTOS...]",
            "install" => " [-- PROGRAMA ARGUMENTOS...]",
            "run" => " [-- ARGUMENTOS DE main...]",
            "observe" | "compare" | "gpu" => " [-- ARGUMENTOS...]",
            _ => "",
        };
        println!(
            "Uso: osirc {}{required} [opciones] {}{trailing}\n{}\n\nOpciones:",
            self.name, self.input, self.description
        );
        for (flag, description) in self.options() {
            println!("  {flag:34} {description}");
        }
        println!("\n{CODES}");
    }
}

pub struct Args<'a> {
    pub cmd: &'a str,
    pub input: Option<&'a str>,
    /// Todos los que se piden: solo `fmt` admite más de uno.
    pub inputs: Vec<&'a str>,
    pub output: Option<String>,
    pub threads: u32,
    pub flags: BTreeMap<&'a str, &'a str>,
}

pub fn parse(args: &[String]) -> Result<Option<Args<'_>>, String> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err("Falta el comando. Consulta osirc --help".into());
    };
    match cmd.as_str() {
        "--help" if rest.is_empty() => {
            println!(
                "Uso: osirc <comando> [opciones] [fichero]\n     osirc --help | --version\n\nComandos:"
            );
            for c in COMMANDS {
                println!("  {:18} {}", c.name, c.description);
            }
            println!(
                "\nUsa osirc <comando> --help para ver sus opciones.\n--time-passes muestra tiempos y memoria en stderr.\n--version muestra la versión y el commit si está disponible.\n\n{CODES}"
            );
            return Ok(None);
        }
        "--version" if rest.is_empty() => {
            print!("osirc {}", env!("CARGO_PKG_VERSION"));
            if let Some(hash) = option_env!("OSIRC_COMMIT") {
                print!(" ({hash})");
            }
            println!();
            return Ok(None);
        }
        _ => {}
    }
    let Some(c) = COMMANDS.iter().find(|c| c.name == cmd) else {
        return Err(format!(
            "Comando u opción desconocidos «{cmd}». Consulta osirc --help"
        ));
    };
    parse_command(c, rest)
        .map_err(|e| format!("{e}\nConsulta osirc {cmd} --help para ver las opciones válidas."))
}

fn parse_command<'a>(c: &Command, rest: &'a [String]) -> Result<Option<Args<'a>>, String> {
    let mut parsed = Args {
        cmd: c.name,
        input: None,
        inputs: Vec::new(),
        output: None,
        threads: 1,
        flags: BTreeMap::new(),
    };
    let mut iter = rest.iter().map(String::as_str);
    while let Some(arg) = iter.next() {
        if !arg.starts_with('-') {
            // Los guiones de benchmarks antiguos pasan «dummy» a las plantillas.
            if arg == "dummy" && matches!(c.name, "emit-llm-engine" | "emit-qmatvec") {
                continue;
            }
            if c.input.is_empty() || parsed.input.replace(arg).is_some() && c.name != "fmt" {
                return Err(format!("Argumento inesperado «{arg}»"));
            }
            parsed.inputs.push(arg);
            continue;
        }
        let (key, mut value) = arg.split_once('=').unwrap_or((arg, ""));
        let Some((syntax, _)) = c
            .options()
            .find(|(s, _)| s.split(['=', ' ']).next() == Some(key))
        else {
            let suggestion = c
                .options()
                .map(|(syntax, _)| {
                    let prefix = syntax
                        .chars()
                        .zip(key.chars())
                        .take_while(|(a, b)| a == b)
                        .count();
                    (prefix, syntax)
                })
                .max()
                .filter(|(prefix, _)| *prefix > 2)
                .map(|(_, syntax)| format!(" ¿Quisiste decir {syntax}?"))
                .unwrap_or_default();
            return Err(format!("Opción desconocida «{arg}».{suggestion}"));
        };
        if key == "-o" && arg == key {
            let path = iter
                .next()
                .filter(|s| !s.is_empty() && !s.starts_with('-'))
                .ok_or("Falta el fichero de salida de -o")?;
            if parsed.output.replace(path.into()).is_some() {
                return Err("Opción -o repetida".into());
            }
            continue;
        }
        if let Some((_, values)) = syntax.split_once('=') {
            // `optimize` admite también `--workload FICHERO`.
            if c.name == "optimize" && arg == key {
                value = iter.next().filter(|v| !v.starts_with("--")).unwrap_or_default();
            }
            if value.is_empty()
                || (values.contains('|') || matches!(values, "json" | "cpu"))
                    && !values.split('|').any(|v| v == value)
            {
                return Err(format!("Valor incorrecto para {syntax}"));
            }
        } else if arg != syntax {
            return Err(format!("Usa {syntax}"));
        }
        if parsed.flags.insert(key, value).is_some() {
            return Err(format!("Opción repetida «{key}»"));
        }
    }
    let flags = &parsed.flags;
    if flags.contains_key("--help") {
        c.help();
        return Ok(None);
    }
    // `launch --check` pregunta a otro proceso: no lleva paquete.
    let check = c.name == "launch" && flags.contains_key("--check");
    let stdin = c.name == "fmt" && flags.contains_key("--stdin");
    if stdin && parsed.input.is_some() {
        return Err("--stdin no lleva ficheros".into());
    }
    if !c.input.is_empty() && parsed.input.is_none() && !check && !stdin {
        return Err(format!("Falta el fichero {}", c.input));
    }
    if flags.contains_key("--ready-tcp") && flags.contains_key("--ready-http") {
        return Err("--ready-tcp y --ready-http no se combinan: elige una".into());
    }
    if let Some(n) = flags.get("--threads") {
        parsed.threads = n
            .parse()
            .ok()
            .filter(|&n| n > 0)
            .ok_or("--threads debe ser un entero positivo")?;
    }
    if c.name == "import-model" {
        if let Some(ct) = flags.get("--contract")
            && osir_core::frontend::NumericContract::parse(ct).is_err()
        {
            return Err("--contract admite ieee754, reassoc o approx".into());
        }
        if let Some(r) = flags.get("--lora-rank")
            && !r.parse::<u64>().is_ok_and(|n| (1..=4096).contains(&n))
        {
            return Err("--lora-rank debe ser un entero entre 1 y 4096".into());
        }
    }
    if c.name == "grad" {
        if !flags.contains_key("--function") {
            return Err("Falta --function=NOMBRE".into());
        }
        if flags.get("--wrt").is_none_or(|s| s.split(',').all(|p| p.trim().is_empty())) {
            return Err("Falta --wrt=P1,P2,...".into());
        }
    }
    if c.name == "optimize" {
        if !flags.contains_key("--workload") {
            return Err("Falta --workload=FICHERO".into());
        }
        if parsed.output.is_some() == flags.contains_key("--explain") {
            return Err("Indica -o PERFIL, o --explain para ver solo qué probaría".into());
        }
        if flags.get("--memory").is_some_and(|v| super::optimizar::bytes(v).is_none()) {
            return Err("--memory es un número con su unidad: KB, MB, GB, KiB, MiB o GiB".into());
        }
        if flags.get("--budget").is_some_and(|v| super::optimizar::duration(v).is_none()) {
            return Err("--budget es un número con su unidad: 90s, 30m o 2h".into());
        }
        if let Some(mode) = flags.get("--graph-space") {
            if !matches!(*mode, "classic" | "memory" | "stages" | "full" | "fusion" | "search") {
                return Err("optimize --graph-space admite classic, memory, stages, full, fusion o search".into());
            }
            if *mode == "fusion" && flags.get("--only").is_some_and(|s| !s.split(',').any(|e| e == "fusion")) {
                return Err("--graph-space=fusion necesita fusion en --only".into());
            }
            if *mode != "fusion" && flags.get("--only").is_some_and(|s| !s.split(',').any(|e| e == "kernels")) {
                return Err("--graph-space necesita kernels en --only".into());
            }
        }
        if flags.get("--only").is_some_and(|v| super::optimizar::only(v).is_none()) {
            return Err(format!("--only lleva, con comas y sin repetir: {}", super::optimizar::AXES.join(", ")));
        }
        if !flags.contains_key("--threads") {
            parsed.threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(64) as u32);
        }
        if parsed.threads > 64 {
            return Err("optimize admite de 1 a 64 hilos".into());
        }
    }
    if c.name == "compare" && !flags.contains_key("--load") && let Some(f) = SERVERS.iter().map(|o| o.0.split('=').next().unwrap_or(o.0)).find(|f| flags.contains_key(f)) {
        return Err(format!("{f} solo vale con --load"));
    }
    if c.name == "compare" && flags.contains_key("--load") {
        if let Some(f) = ["--function", "--outputs"].iter().find(|f| flags.contains_key(*f)) {
            return Err(format!("{f} no se combina con --load"));
        }
    } else if c.name == "compare" && !flags.contains_key("--with") && !flags.contains_key("--function") {
        return Err("Falta --with=FICHERO, o --function=NOMBRE para ver cómo se declara".into());
    }
    if let Some(mode) = flags.get("--fuse-loops")
        && !matches!(*mode, "none" | "1to1" | "safe" | "auto")
    {
        return Err("--fuse-loops admite none, 1to1, safe o auto".into());
    }
    if flags.contains_key("--observe") && (flags.contains_key("--lines") || flags.contains_key("--replace")) {
        return Err("--observe pone avisos en el código: no se combina con --lines ni con --replace".into());
    }
    if flags.contains_key("--count") && (flags.contains_key("--observe") || flags.get("--target").is_some_and(|t| !matches!(*t, "cpu" | "auto"))) {
        return Err("--count solo se admite con --target=cpu o --target=auto, y no se combina con --observe".into());
    }
    if flags.get("--replace").is_some_and(|r| !r.split_once(':').is_some_and(|(f, p)| !f.is_empty() && !p.is_empty())) {
        return Err("--replace es FUNCIÓN:FICHERO".into());
    }
    for flag in ["--scenario", "--binary", "--all-scenarios"] {
        if flags.contains_key(flag) && !flags.contains_key("--config") {
            return Err(format!("{flag} requiere --config"));
        }
    }
    if flags.contains_key("--binary") && flags.contains_key("--scenario") {
        return Err("--binary ya dice el escenario: no se combina con --scenario".into());
    }
    if flags.contains_key("--all-scenarios") && (flags.contains_key("--scenario") || parsed.output.is_none()) {
        return Err("--all-scenarios requiere -o y excluye --scenario".into());
    }
    if c.name != "plan" && flags.contains_key("--config") && !flags.contains_key("--scenario") && !flags.contains_key("--all-scenarios") {
        return Err(format!("{} --config requiere --scenario: el código es de un escenario", c.name));
    }
    if flags.contains_key("--config") {
        // El perfil CPU, los hilos y el destino pertenecen al escenario.
        let fixed = [
            ("--threads", "los hilos los fija cada escenario (machine.threads)"),
            ("--target", "el destino lo fija cada escenario (machine.target)"),
            ("--cpu-profile", "usa cpu_profile dentro del escenario"),
            ("--dot-relu-profile", "los perfiles aún no se combinan con escenarios"),
        ];
        if let Some((flag, why)) = fixed.iter().find(|(f, _)| flags.contains_key(f)) {
            return Err(format!("{flag} no se puede usar con --config: {why}"));
        }
    }
    if c.name == "build-lib" {
        if flags.contains_key("--wasm-relaxed-simd") && flags.get("--target") != Some(&"wasm32") {
            return Err("--wasm-relaxed-simd requiere --target=wasm32".into());
        }
        if flags.get("--target") == Some(&"wasm32") {
            if flags.contains_key("--threads") && parsed.threads > 1 {
                return Err("--target=wasm32 solo admite 1 hilo".into());
            }
            for flag in ["--java", "--rust", "--observe", "--lines", "--count", "--replace"] {
                if flags.contains_key(flag) {
                    return Err(format!("{flag} no se combina con --target=wasm32"));
                }
            }
        }
        for flag in ["--java-library", "--java-package"] {
            if flags.contains_key(flag) && !flags.contains_key("--java") {
                return Err(format!("{flag} requiere --java"));
            }
        }
        if flags.contains_key("--rust-library") && !flags.contains_key("--rust") {
            return Err("--rust-library requiere --rust".into());
        }
        if let Some(package) = flags.get("--java-package")
            && !package.split('.').all(java_identifier)
        {
            return Err("Nombre de paquete Java incorrecto".into());
        }
    }
    if c.name == "build-lib"
        && let Some(class) = flags.get("--class")
    {
        if !flags.contains_key("--java") && !flags.contains_key("--rust") {
            return Err("--class requiere --java o --rust en build-lib".into());
        }
        if !java_identifier(class) {
            return Err("Nombre de clase Java incorrecto".into());
        }
        if flags.contains_key("--rust") && (class.contains('$') || !class.starts_with(|c: char| c.is_ascii_uppercase())) {
            return Err("Para --rust, --class es un nombre de tipo Rust: empieza por mayúscula y sin «$»".into());
        }
    }
    if c.name == "emit-llvm" && flags.get("--target") == Some(&"wasm32") && flags.contains_key("--threads") && parsed.threads > 1 {
        return Err("--target=wasm32 solo admite 1 hilo".into());
    }
    if c.name == "tune-trials" && !matches!(parsed.input, Some("screen" | "validate" | "program")) {
        return Err("tune-trials requiere screen, validate o program".into());
    }
    if c.name == "tune-gpu" {
        if parsed.output.is_none() {
            return Err("Falta -o PERFIL".into());
        }
        if !flags.contains_key("--function") {
            return Err("Falta --function=NOMBRE".into());
        }
        if flags.get("--target").is_some_and(|t| *t != "cuda") {
            return Err("tune-gpu solo calibra --target=cuda".into());
        }
        for (name, max) in [("--budget", 86400u64), ("--max-candidates", 64), ("--batches", 4096), ("--min-resident-blocks", 16), ("--input-copies", 16), ("--sustain-ms", 5000)] {
            if flags.get(name).is_some_and(|v| !v.parse::<u64>().is_ok_and(|n| (1..=max).contains(&n))) {
                return Err(format!("{name} es un número de 1 a {max}"));
            }
        }
        super::tune_gpu::parse_params(flags.get("--params").unwrap_or(&"")).map_err(|e| format!("--params: {e}"))?;
        super::tune_gpu::parse_rows(flags.get("--rows").unwrap_or(&"1")).map_err(|e| format!("--rows: {e}"))?;
    }
    if matches!(c.name, "tune-cpu" | "tune-dot-relu") {
        if parsed.output.is_none() {
            return Err("Falta -o PERFIL".into());
        }
        if c.name == "tune-cpu" && !flags.contains_key("--function") {
            return Err("Falta --function=NOMBRE".into());
        }
        if flags.contains_key("--constants") {
            if let Some(k) = ["--shapes", "--workload", "--program-calls", "--objective", "--graph-space", "--graph-budget", "--cache-dir"].iter().find(|k| flags.contains_key(**k)) {
                return Err(format!("--constants no admite {k}"));
            }
        } else if flags.contains_key("--workload") {
            if flags.contains_key("--shapes") { return Err("Indica --workload o --shapes".into()); }
        } else {
            super::tune::parse_shapes(flags.get("--shapes").ok_or("Falta --shapes=DxN,...")?)
                .map_err(|e| format!("--shapes: {e}"))?;
        }
    }
    Ok(Some(parsed))
}

/// Identificador Java: letra, `_` o `$`, y después también cifras. Las palabras
/// reservadas no valen, y `_` solo tampoco.
pub fn java_identifier(name: &str) -> bool {
    const RESERVED: &[&str] = &[
        "_", "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const",
        "continue", "default", "do", "double", "else", "enum", "extends", "false", "final", "finally",
        "float", "for", "goto", "if", "implements", "import", "instanceof", "int", "interface", "long",
        "native", "new", "null", "package", "private", "protected", "public", "return", "short", "static",
        "strictfp", "super", "switch", "synchronized", "this", "throw", "throws", "transient", "true",
        "try", "void", "volatile", "while",
    ];
    !name.is_empty()
        && !RESERVED.contains(&name)
        && name.chars().enumerate().all(|(i, ch)| {
            ch == '_' || ch == '$' || ch.is_alphabetic() || (i > 0 && ch.is_ascii_digit())
        })
}
