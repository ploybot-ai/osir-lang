# OSIR 1.2

OSIR es un lenguaje intermedio para cálculo numérico e inferencia. Permite declarar qué regiones de memoria son independientes y qué cambios de redondeo acepta cada operación. El compilador comprueba los contratos y explica qué optimizaciones aplica. El servidor de modelos está escrito en el propio lenguaje.

[English](README.md) · [Especificación v1](spec/osir-v1.md) · [Recetas de optimización](spec/recipes.md) · [Licencias](LICENSING.md)

## Entrenar entre varios equipos

La [guía de entrenamiento P2P](examples/entrena/P2P.md) explica cómo ajustar un modelo con LoRA entre personas de confianza. Una coordina la sesión y las demás pueden entrar, aportar cálculo y salir. Cada equipo necesita los mismos datos de ajuste y capacidad para ejecutar el modelo base congelado. La [prueba local](examples/entrena/P2P.md#prueba-local-sin-descargar-pesos) permite simular desconexiones sin descargar pesos.

[Descarga OSIR 1.2.0](https://github.com/ploybot-ai/osir-lang/releases/tag/v1.2.0) y añade el directorio `bin` del paquete descomprimido al PATH, o compila desde el código fuente.

## Primer programa

En macOS o Linux, con Rust y Cargo (edición 2024, probado con Rust 1.99), Clang y el enlazador del sistema, ejecuta desde la raíz del repositorio lo siguiente.

```sh
cargo build --locked --release -p osirc
export PATH="$PWD/target/release:$PATH"
osirc run '--args=x=[7,8]' examples/rolling_hash.osir
```

El [intérprete](spec/run.md) devuelve `h = 1186`. Para comparar la ejecución interpretada y la nativa, cuenta los primos menores que 3000. Las dos dan 430.

```sh
mkdir -p build
osirc run examples/observa/primos.osir -- 3000
osirc build-exe examples/observa/primos.osir -o build/primos
build/primos 3000
osirc plan examples/demand.osir
```

El último comando muestra qué filas necesita un grafo de atención. Para comprobar el compilador y el intérprete ejecuta `cargo test --locked --workspace`. Algunas pruebas necesitan abrir puertos locales y lanzar procesos.

## Importar un modelo ONNX

`osirc import-model` convierte un grafo ONNX en un módulo OSIR que se puede leer, compilar y llamar desde C, Python, Java o Rust. Admite las 209 operaciones vigentes de `ai.onnx`, con algunos límites, y no necesita ONNX Runtime.

```sh
osirc import-model --shapes=auto --contract=reassoc --weights=model.safetensors model.onnx -o model.osir
osirc build-lib model.osir -o libmodel.so
```

Las formas se fijan al importar. Lee antes la [guía y sus límites](spec/onnx.md). Con `--simplify` se quitan los canales que no aportan nada a la salida. Esa opción e `ImageDecoder` necesitan la versión 1.2.0 o posterior.

## Generar código para la GPU

`osirc emit-gpu` escribe los kernels de un programa para Metal, CUDA, WebGPU, Vulkan (SPIR-V) o AMD (HIP), según `--target`. Las [reglas numéricas](spec/numeric-semantics.md) dicen qué garantiza cada uno. El código de HIP compila, pero está sin probar en una tarjeta.

## Comprimir ficheros

`lz4-osir` y `zstd-osir` están escritos en OSIR y se entienden con `lz4` y `zstd`. Se instalan juntos con `osirc install osir-lz4` u `osirc install osir-zstd`. La [guía del paquete](lib/compress/README.es.md) explica cómo usarlos y cómo llamar a la biblioteca LZ4 desde C, Java y Rust.

## Inferencia y depuración

- [Ejecutor de modelos](engine/README.md). Instala `osir-llm` y consulta los modelos disponibles con `osir-llm --lista`. El servidor nativo funciona sin Python.
- [MCP del compilador](docs/46-depurar-con-mcp.md). Conecta tu agente a `osirc mcp` para analizar programas.
- [Entrenamiento nativo distribuido](docs/51-entrenamiento-repartido.md). Compara un proceso con varios.
- [Inferencia distribuida](docs/48-cluster.md). Ejecuta Glimmer por filas o prueba el ejemplo de Qwen3.5 por capas. Usa solo una red privada de confianza. El protocolo entre equipos carece de cifrado y autenticación.

La gramática v1 es estable. El motor de inferencia, la inferencia distribuida y el entrenamiento distribuido son experimentales. El compilador y su runtime se distribuyen con Apache-2.0 WITH LLVM-exception y el resto del código propio con Apache-2.0. Los pesos se obtienen por separado.
