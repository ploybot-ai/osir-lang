# Escenarios de despliegue en JSON (`osir_config` 1)

Un fichero `--config` describe varios despliegues del mismo programa, por ejemplo uno para 80 clientes y otro para 10 000. El programa y su resultado no cambian (EPI-HINT): un escenario solo cambia las pistas de tamaño y las opciones de la máquina con las que decide el compilador. Lo leen `osirc plan`, que explica qué decide cada escenario, y `emit-llvm`, `build-lib` y `emit-bindings`, que generan el código de uno (pasos 1 a 4 de PLAN.md, «Escenarios de despliegue parametrizables (JSON)»). El ejemplo completo está en [`examples/escenarios/`](../examples/escenarios/).

```bash
osirc plan examples/escenarios/pedidos.osir --config=examples/escenarios/pedidos.json
osirc plan examples/escenarios/pedidos.osir --config=examples/escenarios/pedidos.json --scenario=pyme
osirc build-lib examples/escenarios/pedidos.osir --config=examples/escenarios/pedidos.json --scenario=pyme -o libpedidos_pyme.dylib
osirc plan examples/escenarios/pedidos.osir --config=examples/escenarios/pedidos.json --binary=libpedidos_pyme.dylib
```

## Magnitudes con nombre en el código

El código pone nombre a sus magnitudes en `hint.volume`:

```
%n = slice.len(out)
hint.volume(%n, 1..10000000, name = "pedidos")
```

- El nombre es una letra o `_` seguida de letras, cifras o `_`. Va después de `typical` si lo hay, y cada campo aparece una sola vez.
- El mismo nombre puede aparecer en varias funciones: el escenario les da el mismo valor a todas.
- Sin `--config` el nombre no cambia nada: el LLVM, el Metal y las decisiones del plan son los de la pista sin nombre. El plan solo cambia en el texto de la pista.

## Formato

```json
{
  "osir_config": 1,
  "module": "billing.orders",
  "magnitudes": { "pedidos": "clientes * pedidos_por_cliente" },
  "scenarios": {
    "pyme": {
      "description": "80 clientes",
      "values": {
        "clientes": { "typical": 80, "range": [1, 500] },
        "pedidos_por_cliente": 25,
        "caracteristicas": 4
      },
      "machine": { "threads": 4, "memory_gb": 8, "target": "cpu" },
      "goal": "latency"
    }
  }
}
```

| Clave | Tipo | Obligatoria | Qué es |
| --- | --- | --- | --- |
| `osir_config` | entero | sí | Versión del esquema. Este compilador entiende la 1. |
| `module` | cadena | no | Nombre del módulo OSIR. Si está, tiene que coincidir con el del programa. |
| `magnitudes` | objeto | no | Magnitudes del código que se derivan de otros valores: nombre → expresión. |
| `scenarios` | objeto | sí | Al menos un escenario. El nombre lleva letras, cifras, `_` o `-`. |

Cada escenario:

| Clave | Tipo | Qué es |
| --- | --- | --- |
| `description` | cadena | Texto libre para el plan. |
| `values` | objeto | Valor de cada magnitud del código y de cada valor que usan las derivadas. |
| `machine.threads` | entero de 1 a 64 | Hilos de CPU. Sin él, 1, como `--threads`. |
| `machine.target` | `cpu`, `wasm32`, `metal`, `ptx`, `wgsl`, `spirv`, `hip` o `auto` | Destino, como `--target`. Sin él, `cpu`. |
| `machine.memory_gb` | número mayor que 0 | Se acepta, pero ninguna decisión lo lee todavía y el plan lo dice. |
| `goal` | `latency` o `throughput` | Igual: se acepta y el plan dice que no lo usa nada todavía. |

Un valor es un entero (rango y típico iguales a él) o un objeto `{"range": [mín, máx], "typical": t}`. El rango incluye los extremos. `typical` es opcional y tiene que caer dentro del rango.

Las expresiones de `magnitudes` admiten nombres, enteros sin signo, `+`, `*` y paréntesis. Como solo hay sumas y productos de enteros sin signo, el rango de la derivada sale de los extremos: `clientes * pedidos_por_cliente` con `clientes` en `1..500` (típico 80) y `pedidos_por_cliente = 25` da `25..12500`, típico 2000. El típico de una derivada existe si lo tienen todos los valores que usa. Una derivada puede usar otra, sin ciclos.

## Qué hace un escenario

Para cada escenario, `osirc plan`:

1. Copia el módulo y pone el rango y el típico del escenario en cada `hint.volume` con nombre. Las magnitudes a las que el escenario no da valor se quedan como en el código.
2. Prepara el plan con los hilos y el destino del escenario. El resto de opciones (`--baseline`, `--no-opt`, `--ignore-cpu-hints`, `--fuse-dot-relu`) son las de la línea de órdenes.
3. Baja cada función CPU con el backend de verdad, como `osirc plan` sin `--config`.

Así el plan de un escenario es, byte a byte, el de `osirc plan` sobre el fuente con esas pistas escritas a mano y esos `--threads` y `--target` (lo comprueba `crates/osirc/tests/escenarios.rs`). Por cada función enseña:

- **Destino:** CPU con sus hilos, o la GPU. Con `auto`, la regla de siempre: la primera pista de tamaño del cuerpo frente a 500 000 elementos.
- **Versiones por tamaño:** las K del `fold` que emite el backend con el rango del escenario.
- **Escritura no temporal:** el umbral que compara el LLVM emitido (se elige en cada llamada) frente al rango de la longitud de la salida. Si el rango del escenario (`hint.volume`) cae entero a un lado del umbral, el backend emite solo esa versión, normal o no temporal, y el plan lo dice («solo se emite la normal»). Con `hint.typical_range` no poda: un tamaño fuera de lo típico sigue teniendo su versión. El backend cuenta lo que emitió en la misma bajada (docs/07 §5.38).
- **Reparto entre hilos** de las funciones de filas: el runtime reparte si el trabajo da para dos particiones de `PAR_MIN_PART_WORK` iteraciones ponderadas. Es la misma cuenta que usa `tune-cpu`.
- **Formas que calibra `tune-cpu`:** las de dentro de la volumetría.

Sin `--scenario` enseña todos los escenarios y al final una tabla con las decisiones que cambian entre ellos. Con `--scenario=NOMBRE` enseña ese escenario y su plan completo (YAML y explicación). La cabecera lleva la huella FNV-1a de 64 bits del fichero.

## Código de un escenario

`emit-llvm`, `build-lib` y `emit-bindings` con `--config=F.json --scenario=NOMBRE` generan el código de ese escenario: el módulo con sus pistas y sus hilos y su destino, como en `osirc plan`. Es el código de esos comandos sobre el fuente con las pistas del escenario escritas a mano y esos `--threads` y `--target`, más la huella (lo comprueba `crates/osirc/tests/escenarios.rs`). En `build-lib` se puede escoger también `--all-scenarios`.

La huella es una constante exportada, `osir_scenario_<módulo>` (con `_` en lugar de los puntos), con el texto `osir_scenario:1;module=billing.orders;scenario=pyme;config=<huella del JSON>`. La cabecera C la declara como `extern const char osir_scenario_billing_orders[];`, para que el programa que carga la biblioteca pueda leerla. Con perfiles, la huella incluye también sus longitudes y contenidos, en orden de primera aparición. Cambiar solo el perfil altera la huella.

`osirc plan F.osir --config=F.json --binary=LIB` busca la huella en el binario, dice de qué escenario es y si el JSON es el mismo con que se compiló, y enseña el plan de ese escenario como `--scenario`. Es un error que el binario no lleve huella, que sea de otro módulo o que su escenario ya no esté en el fichero.

**Fuera del rango.** Las versiones por tamaño que caen fuera del rango del escenario no se emiten, como con una pista del código (`hint.volume`, docs/07 §5.14). Las K que quitan van todas a una sola versión compacta: el `fold` desenrollado hasta la mayor de ellas, con una guarda por paso. Si llegan datos con esa K, el resultado es correcto y va a 0,83–1,07× de la versión fija (docs/07 §5.37). Antes iban a la versión general, a 0,25–0,68× (§5.35). La compacta ocupa algo menos de la mitad que las versiones que sustituye. Una K mayor que 7 fuera del rango va a la general, como sin escenario.

## Perfiles de CPU y estrategias por escenario

```json
{
  "osir_config": 1,
  "scenarios": {
    "local": {
      "machine": {"threads": 2},
      "cpu_profile": "mlp.profile",
      "strategies": [{"function":"dense_relu","cpu":"serial","dim":9,"rows":513}]
    },
    "general": {"machine": {"threads": 4}}
  }
}
```

Con el JSON guardado en `build/mlp.json` se puede comprobar la selección y
generar las dos bibliotecas con sus cabeceras.

```sh
C=target/debug/osirc
"$C" tune-cpu --threads=2 --function=dense_relu --shapes=8x513 examples/mlp_relu.osir -o build/mlp.profile
"$C" plan --config=build/mlp.json --scenario=local examples/mlp_relu.osir
"$C" build-lib --config=build/mlp.json --all-scenarios examples/mlp_relu.osir -o build/libmlp.dylib
```

`cpu_profile` designa un fichero de hasta 64 KiB, relativo al directorio
del JSON y contenido en él. Requiere destino CPU. Se comprueban las mismas
claves de compatibilidad que en `--cpu-profile`. Si el perfil solicitado es
incompatible, la compilación del escenario falla. Las rutas de control
`--baseline` y `--no-opt` omiten la aplicación del perfil.

Cada entrada de `strategies` equivale a una pista `hint.strategy` en la
función indicada. Admite `default`, `serial` o `split` con `dim` y `rows`
enteros positivos de 32 bits. Se rechazan funciones ausentes y formas
repetidas, incluidas las ya declaradas por el autor. Las pistas explícitas
tienen prioridad sobre el perfil.

`--all-scenarios` requiere `-o` y genera, en este ejemplo,
`build/local/libmlp.dylib` y `build/general/libmlp.dylib`. Cada compilación
es independiente. Si una falla, se detiene el lote y se conservan las que
ya han terminado.

## Validación

Todo error es un error, no un aviso, y sale como `fichero:línea:columna: mensaje` con código de salida 1:

- JSON mal formado, también una clave repetida en el mismo objeto.
- Falta `osir_config` o no es 1.
- Una clave desconocida, en cualquier nivel. Si se parece a una conocida, el mensaje la sugiere.
- Un nombre de `magnitudes` que no existe en el código, o un valor de `values` que no es del código ni lo usa ninguna derivada.
- Un valor para una magnitud que se deriva en `magnitudes`.
- Un rango vacío (`mín > máx`), un típico fuera del rango o un número que no es un entero sin signo de 64 bits.
- Un escenario que no da valor a algo que usa una derivada, un ciclo entre derivadas o una derivada que se desborda.
- Una magnitud que, en un escenario, se sale del rango que declara el código: hay que ampliar uno de los dos.

`--threads`, `--target`, `--cpu-profile` y `--dot-relu-profile` no se combinan con `--config` (código de salida 2): los hilos y el destino los fija cada escenario, y el perfil CPU se declara en ese mismo escenario.
