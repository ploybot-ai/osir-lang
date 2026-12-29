# OSIR 1.2

**Write a numerical program once, inspect the compiler’s decisions and run it locally.** OSIR is a typed intermediate language for numerical kernels and inference. Its compiler checks memory regions, effects and numerical contracts. The included LLM server is itself written in OSIR.

[Español](README.es.md) · [Language specification](spec/osir-v1.md) · [Inference](engine/README.md) · [Distributed inference](docs/48-cluster.md) · [MCP](docs/46-depurar-con-mcp.md) · [Licensing](LICENSING.md)

## Train together

Try [distributed LoRA fine-tuning](examples/entrena/P2P.md) on a private network. One participant coordinates the run. Others can join, contribute compute and leave. Each needs the same training data and a machine capable of running the frozen base model. The [local recovery demo](examples/entrena/P2P.md#prueba-local-sin-descargar-pesos) generates a tiny model and checks the recovered state against a single-process run.

[Download OSIR 1.2.0](https://github.com/ploybot-ai/osir-lang/releases/tag/v1.2.0) or build from source. For a prebuilt package, unpack it and add its `bin` directory to your PATH.

## Run your first program

Use macOS or Linux with Rust and Cargo (edition 2024, tested with Rust 1.99), Clang and a native linker. Run these commands from the repository root.

```sh
cargo build --locked --release -p osirc
export PATH="$PWD/target/release:$PATH"
osirc run '--args=x=[7,8]' examples/rolling_hash.osir
```

The interpreter prints `h = 1186`. Open the [source](examples/rolling_hash.osir) to see the arithmetic contract. Next, compile a program that counts primes below 3,000 and run it both ways.

```sh
mkdir -p build
osirc run examples/observa/primos.osir -- 3000
osirc build-exe examples/observa/primos.osir -o build/primos
build/primos 3000
```

Both return 430. To inspect how OSIR handles a tensor graph, try `osirc plan examples/demand.osir`.

## Import an ONNX model

`osirc import-model` turns an ONNX graph into an OSIR module that you can read, compile and call from C, Python, Java or Rust. It covers the 209 current `ai.onnx` operators, with some limits, and does not need ONNX Runtime.

```sh
osirc import-model --shapes=auto --contract=reassoc --weights=model.safetensors model.onnx -o model.osir
osirc build-lib model.osir -o libmodel.so
```

Shapes are fixed at import time. Read the [guide and current limits](spec/onnx.md) (in Spanish) before relying on it. `--simplify` removes channels that contribute nothing to the output. That option and `ImageDecoder` need version 1.2.0 or later.

## What you can run

| Component | Entry point | Start here |
| --- | --- | --- |
| Compiler and verifier | `osirc verify`, `build-exe`, `build-lib` | [Language v1](spec/osir-v1.md) and [optimization recipes](spec/recipes.md) |
| ONNX importer | `osirc import-model` | [Import and compile a graph](spec/onnx.md) |
| GPU kernels | `osirc emit-gpu --target=metal\|cuda\|webgpu\|spirv\|hip` | [Numerical rules on each GPU](spec/numeric-semantics.md) |
| Interpreter | `osirc run` | [Interpreter and native fallback](spec/run.md) |
| Native LLM runner and HTTP server | `osir-llm` | [Build and serve a model](engine/README.md) |
| LZ4 and Zstandard | `lz4-osir`, `zstd-osir` | [Install the compression package](lib/compress/README.md) |
| Compiler MCP server | `osirc mcp` | [Connect a client](docs/46-depurar-con-mcp.md) |
| Distributed training | `solo`, `reparte`, `p2p.py` | [Native training](docs/51-entrenamiento-repartido.md) and [LoRA](examples/entrena/P2P.md) |
| Distributed inference | `osir-llm-cluster` | [Run Glimmer across processes](docs/48-cluster.md) |

The v1 language has a stable grammar. Accelerator backends vary by platform and operation. Inference, clustering and distributed training are experimental. Use trusted inputs and keep cluster traffic on a private network. The native inference cluster protocol has no authentication or encryption.

## Tests

```sh
cargo test --locked --workspace
```

Some integration tests compile native code, start subprocesses and bind loopback sockets. Model and cluster tests are described in the linked guides. Most reference material and diagnostic messages are in Spanish.

## License

The compiler and runtime use Apache-2.0 WITH LLVM-exception. Other original OSIR code uses Apache-2.0. See [scope and terms](LICENSING.md). Pretrained weights are external.
