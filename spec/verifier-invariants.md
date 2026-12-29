# Invariantes del Verificador (`osir-verify`) y Diagnósticos Estructurados

> **Objetivo:** Permitir verificación rápida ($O(N)$–$O(N \log N)$ en el número de nodos) y devolver diagnósticos estructurados en JSON para que tanto humanos como sistemas de IA puedan reparar módulos OSIR automáticamente (Sección 9).

---

## 1. Invariantes globales que `osir-verify` garantiza

Todo módulo que devuelve `VerifyResult::Ok` satisface simultáneamente:

| ID | Invariante | Complejidad | Qué previene |
| --- | --- | :---: | --- |
| **INV-1** | **Aciclicidad de regiones:** El grafo $(V, E_v \cup E_s)$ de toda región es un DAG sin ciclos (los ciclos solo existen mediante nodos `theta_seq` / recursión explícita). | $O(V+E)$ | Dependencias circulares mal formadas |
| **INV-2** | **Definición única y alcance léxico:** Todo `%id` se define exactamente una vez y solo se usa dentro de su región o subregiones hijas. | $O(V+E)$ | Referencias colgantes o redefiniciones |
| **INV-3** | **Tipado exacto sin conversiones implícitas:** Toda operación coincide exactamente en tipos y semántica numérica (`wrap`/`trap`/`sat`, `ieee754`/`reassoc`). | $O(V+E)$ | Pérdida silenciosa de precisión u overflow ambiguo |
| **INV-4** | **Linealidad estricta de tokens:** Todo `st<R>` y `eff<E>` se consume exactamente una vez (salvo lectura compartida encapsulada en `par_map`). | $O(V+E)$ | Reordenación ilegal de escrituras o efectos |
| **INV-5** | **Consistencia de regiones:** Ninguna restricción `disjoint(R, R)` (contradictoria) es derivable en $\Delta$ (`E210`); ningún `layout_free` escapa a `foreign`. | $O(|R|^3 + V)$ | Aliasing falso o corrupción ABI |
| **INV-6** | **Seguridad epistémica:** No existe ningún `contract<proven>` sin prueba verificada; todo `claim` no probado ha sido bajado a `guarded`; todo `pred` es puro. | $O(V)$ | Alucinaciones de IA convertidas en UB |
| **INV-7** | **Equivalencia de firmas en ramas:** `gamma`, `contract` y `alt` devuelven exactamente los mismos tipos y tokens en todas sus ramas. | $O(V)$ | Estados inconsistentes al fusionar control |

### 1.1 Precisión de INV-3: representación frente a semántica numérica

- **Representación** (flotante/entero/`bool`, ancho y signo): debe coincidir exactamente en todo operando, índice, escritura, argumento y retorno.
- **Semántica numérica** (`ieee754`/`reassoc`/`approx`, `wrap`/`trap`/`sat`): se exige igualdad estricta en los flujos de valores (`return`, argumentos de `call`/`foreign.call`, `init`/`accum`/`next_acc` de los bucles, brazos de `select` y ramas de `gamma`/`contract`/`alt`).
- La semántica de una primitiva la fija **su propia anotación** (`f64.mul<reassoc(ulp=4)>(a, b)` acepta operandos `f64<ieee754>`): relajar la semántica es siempre explícito en la operación. Escribir en un slice solo exige la misma representación.
- Un literal sin tipo (`0.0`, `2`) adopta el tipo esperado si su valor cabe exactamente en él.

---

## 2. Catálogo de códigos de diagnóstico (para humanos e IA)

Los códigos `A…` no son del verificador: son consejos de optimización ([`advise.md`](advise.md)).

| Código | Severidad | Nombre | Causa y acción de reparación sugerida |
| --- | :---: | --- | --- |
| `E001` | Error | `SYNTAX_ERROR` | El texto no se puede leer. En una pasada salen los de todas las funciones y tipos ([§2.3](#23-un-fallo-un-error)). |
| `E101` | Error | `CYCLE_IN_REGION` | Ciclo de dependencias dentro de un DAG de región. Usar `theta_seq` para iteración. Si no hay ciclo, el verificador reordena los nodos de la región en orden topológico (el orden textual no importa). |
| `E102` | Error | `UNDEFINED_SSA_ID` | Uso de `%id` no definido en el alcance, o llamada a una función que no existe. Si hay un nombre parecido, lo propone; si el valor está dentro de otra región, lo dice. |
| `E103` | Error | `DUPLICATE_SSA_ID` | Redefinición de `%id` en la misma región. |
| `E104` | Error | `TYPE_MISMATCH` | Discrepancia de tipo o semántica numérica (ej. `f64<ieee754>` vs. `f64<reassoc(ulp=4)>`), u operación no definida para la semántica (`shl`/`shr` con `sat`). Insertar `cast<...>` explícito. |
| `E105` | Error | `UNKNOWN_PRIMITIVE` | Primitiva (`f64.foo`) o test de predicado fuera del vocabulario de OSIR-Core. |
| `E106` | Error | `DUPLICATE_NAME` | Dos funciones (OSIR o externas), dos parámetros, dos regiones de una firma o dos campos de un registro con el mismo nombre, o dos tipos con el mismo nombre y distinto contenido. Repetir la misma declaración de tipo se admite: pasa al juntar ficheros. |
| `E107` | Error | `INVALID_TYPE` | Un tipo sin declarar en una firma, un campo o un `region.alloc`; un registro que se contiene a sí mismo o guarda algo que no es un escalar ni otro registro; un índice de 128 bits. |
| `E201` | Error | `LINEAR_TOKEN_REUSED` | Token `st<R>` o `eff<E>` consumido más de una vez. Encadenar el token devuelto `s'` o usar `region.split`. |
| `E202` | Error | `LINEAR_TOKEN_DROPPED` | Token lineal no consumido ni devuelto por `return`/`yield`. |
| `E203` | Error | `REGIONS_NOT_DISJOINT` | `par_map`/`par_map_reduce` requiere `disjoint(R_in, R_out)` demostrable en $\Delta$, y `par_blocks`, que lo sean todas sus salidas. |
| `E204` | Error | `LENGTH_RELATION_UNPROVEN` | No se pudo demostrar la comparación de longitudes o la condición escalar exigida por un bucle o una llamada. Acreditar la relación entre los argumentos reales o añadir una precondición `where` suficiente al llamador. Ver [§5.1](type-and-effect-rules.md#51-demostración-de-las-precondiciones). |
| `E205` | Error | `FOREIGN_REGION_ESCAPE_REQUIRED` | Intento de pasar una región `own`/`mut` a `foreign.call` sin prestarla (`lend`) ni `region.escape(R -> world)`. |
| `E206` | Error | `REGION_NAME_REUSED` | `region.alloc<R>` (o una región nueva de `region.split`, `region.freeze` o `par_blocks`) con un nombre de región que ya existe en el ámbito: la región fresca se declararía disjunta de sí misma o de un parámetro. Usar un nombre nuevo. |
| `E207` | Error | `INDEXED_READ_UNORDERED` | Una lectura `a[k]` (en un cuerpo o en el predicado de un contrato) lee una región que la función también escribe (con `store`, con un bucle o como búfer de una lectura `io.*`), o cuya disjunción con las regiones escritas no está en $\Delta$. Lo que se sabe de una región vale para sus partes y vistas, también las de un cuerpo interior; un nombre que en dos ramas sale de regiones distintas no hereda de ninguna. Las lecturas indexadas no llevan token y no se ordenan respecto a las escrituras: añadir `where disjoint(R_a, R_w)` o leer con `load` encadenando el token. |
| `E208` | Error | `REGION_JOIN_MISMATCH` | `region.join<R1, R2 -> R>` no deshace un `region.split<R -> R1, R2>` (otras regiones u otro orden), o `region.unview<V -> R>` con una `V` que no es una vista de `R`. |
| `E209` | Error | `SUBREGION_UNPROVEN` | La llamada exige `subregion(A, B)`. Acreditar la inclusión de las regiones reales mediante `where` o una división con `region.split`. |
| `E210` | Error | `IMPOSSIBLE_WHERE` | Ninguna llamada puede cumplir el `where`: `disjoint(R, R)`, una región dentro de otras dos que se declaran disjuntas, o longitudes contradictorias como `len(x) > 8, len(x) < 4`. Es seguro: si sale, no hay solución. Lo que solo se ve combinando varios `!=` no se detecta. |
| `E301` | Error | `LAYOUT_FREE_ESCAPES_FOREIGN` | Un `record<layout_free>` cruza una frontera `foreign`. Materializar como `record<repr_c>`. |
| `E401` | Error | `IMPURE_PARALLEL_BODY` | El cuerpo de `par_map`/`par_map_reduce`/`par_for`/`fold` usa `st<world>`, `eff<io>` o `foreign.call`. También un `par_blocks`, un `par_map`, una reserva o E/S dentro de un `par_blocks` ([§3.1b](type-and-effect-rules.md)). |
| `E501` | Error | `IMPURE_CONTRACT_PREDICATE` | El predicado `pred` de un `contract` tiene efectos o escrituras. |
| `E502` | Error | `BRANCH_SIGNATURE_MISMATCH` | Las ramas de `gamma`, `contract` o `alt` difieren en tipos o tokens devueltos. |
| `E503` | Error | `UNVERIFIED_PROVEN_CONTRACT` | Se emitió `contract<proven>` sin certificado verificable. Cambiar a `contract<claim>` o `contract<guarded>`. |
| `E504` | Error | `UNVERIFIED_ALT_EQUIVALENCE` | Esquema de equivalencia en `alt` no reconocido o certificado inválido. |
| `E505` | Error | `ILL_TYPED_SIZE_HINT` | `hint.volume` o `hint.typical_range` no nombra un valor entero sin signo ya definido en la región. |
| `E506` | Error | `ALT_SELECT_NOT_SIZE` | La regla `select` de `alt` elige una rama que no existe, o una condición compara algo que no es un tamaño: lee memoria, un campo, un valor no entero o usa un test primitivo. Solo admite `slice.len`, parámetros enteros, constantes enteras y cuentas enteras entre ellos. |
| `E509` | Error | `VARIANT_IN_LOOP` | Un `variant` dentro de un bucle (`par_map`, `par_for`, `par_map_reduce`, `par_compact`, `fold`, `theta_seq`, `theta_while`): su condición se evaluaría por elemento. Se elige fuera del bucle ([`variant.md`](variant.md)). |
| `E510` | Error | `VARIANT_CONDITION_NOT_ALLOWED` | Una condición de `variant` lee algo que no admite: memoria, flotantes, tests primitivos, o un tamaño en un `variant once` ([`variant.md`](variant.md)). |
| `E601` | Error | `IO_ERROR_UNUSED` | El código de error de un `io.*` no se usa ([`io.md`](io.md) §2). |
| `E603` | Error | `IO_WAIT_MISMATCH` | `io.write_wait<P -> R>` o `io.read_wait<P -> R>` con una `P` que no es pendiente de `R` ([`io.md`](io.md) §3.1). |
| `E801` | Error | `UNSUPPORTED_ON_GPU` | Solo con `--target=metal` o `cuda`: esa GPU no admite algo de un bucle paralelo ([§2.4](#24-qué-no-admite-cada-gpu)). |
| `E802` | Error | `NO_CODE` | Solo con `--target=auto`: el programa es correcto, pero el generador tampoco puede compilarlo para la CPU. |
| `W104` | Warning | `CLAIM_LOWERED_TO_GUARDED` | `contract<claim>` no pudo probarse estáticamente; rebajado a `guarded` (seguro, con chequeo en ejecución). |
| `W201` | Warning | `UNUSED_VALUE` | Un valor calculado que nadie usa ([§2.1](#21-avisos-sobre-código-sin-efecto)). |
| `W202` | Warning | `EQUAL_OPERANDS` | Una operación entera con los dos operandos iguales y resultado conocido (`x - x`, `x < x`), o un `select` con los dos valores iguales. |
| `W203` | Warning | `POSITIONAL_YIELD` | Un `theta_seq` da sin nombres el valor escrito y un acumulador del mismo tipo: si se cambian de sitio, verifica igual. Usar `yield (write_out = …, next_acc = …)`. |
| `I702` | Info | `UNPROVEN_TRAP` | Solo con `verify --traps` o `osir_verifica` con `trampas`. Falta demostrar la seguridad de un acceso o una división o resto entero. No cuenta para `--strict`. |
| `W701` | Warning | `GUARANTEED_TRAP` | Una operación que para el programa siempre que se ejecuta ([§2.2](#22-avisos-de-paradas-seguras)). |
| `I101` | Info | `CLAIM_PROMOTED_TO_PROVEN` | `contract<claim>` demostrado estáticamente desde $\Delta$; promovido a `proven` sin coste en ejecución. |
| `I801` | Info | `LOOP_STAYS_ON_CPU` | Solo con `--target=auto`: un bucle paralelo que no tendrá versión para la GPU, y por qué ([§2.4](#24-qué-no-admite-cada-gpu)). |

### 2.1 Avisos sobre código sin efecto

`W201`, `W202` y `W203` señalan código que verifica pero casi seguro no hace lo que se quería. Salen con `osirc verify`, y en stderr con `build-lib` y `build-exe`, salvo con `--advice=off`, `--no-opt` o `--baseline`. **No cambian nada de lo que se genera,** ni la clave de `--cache-dir`, y las demás órdenes ni siquiera los buscan.

- `osirc verify --strict` termina con código 1 si hay alguno. `W104` no cuenta. El repositorio entero pasa así, y lo exige la prueba `avisos`.
- **Para decir que es a propósito,** el nombre empieza por `%_`: `%_resto = …`.
- **`W201` no salta** si la operación puede parar el programa (`trap`, división entera, lectura `a[i]`), porque eso puede ser lo que se busca. Tampoco al descartar con un `cast` el error de un `io.*` o lo que devuelve una función externa.
- **`W202` no mira flotantes:** `x != x` es la forma de buscar un NaN.
- **No se mira lo que el autor no escribe:** ni las funciones de `--recipes` ni las que genera una declaración `tensor`, `pipeline` o similar.
- Con algún error, los avisos no salen.

### 2.2 Avisos de paradas seguras

`W701` señala una operación que para el programa **siempre que se ejecuta**: `u64.div` entre 0, `x[4]` con `len(x) == 4` o `200 + 100` en `u8<trap>`. Sale en los mismos sitios que los avisos de §2.1, cuenta para `--strict` y tampoco cambia lo que se genera.

- **Qué mira:** índices, `slice.sub`, `region.split`, `region.view`, los bloques de un `par_blocks`, los tramos de `io.*`, división, desplazamientos, desbordamientos con `trap`, conversiones, `segment` y la lectura en un `theta_seq` de lo que aún no ha escrito.
- **Qué sabe:** entre qué valores está cada entero y, si es otro más una constante, cuál (`len(x) + 1`). Lo saca de `where`, de las constantes, de los límites de los bucles y de la condición de cada rama.
- **En un bucle** mira además la primera y la última vuelta. Por eso ve `0..len(x) + 1` y `x[i - 1]` sin condición. El mensaje dice en qué vuelta para.
- **Dentro de una rama** el aviso dice que para si se entra en ella. Si se sabe que no se entra nunca, no avisa.
- **Para parar a propósito,** el resultado se llama `%_…` y no se usa: `%_para = u64.div<wrap>(1:u64<wrap>, 0:u64<wrap>)`.
- **Sin aviso no hay garantía:** lo que solo puede pasar con algunas entradas, como `x[n]` con un `n` cualquiera, no se avisa.

### 2.3 Un fallo, un error

Un fallo se cuenta una vez, donde está. **Lo que solo se debe a él no da más errores:** se añade al primero como otro sitio donde se nota.

- **El mismo error en varios sitios** sale una vez, con los demás detrás: `(also at 16:3)`.
- **El resultado de una operación con un error de tipos** no sirve para acusar a las siguientes.
- **Varios argumentos mal en una llamada** son un error. Si lo que está mal son las regiones, dice cómo se escribe: ``Write `copia<X, Y>(...)`.``
- **Todo lo que le falta al `where`** de una función en `disjoint` va en un error, con la cláusula entera para copiar.
- **Dos fallos distintos siguen siendo dos errores,** y un programa con fallos siempre conserva al menos uno. Al corregirlo puede aparecer otro que el primero tapaba.
- **Sintaxis:** tras el primer error se sigue leyendo en la función o el tipo siguiente. No se sigue en las políticas ni en los grafos, porque dependen de lo anterior, ni dentro de una `template`. Salen 20 como mucho.
- **En qué fichero:** con `--recipes` y en los programas que une `osirc install`, cada error lleva su fichero y su línea en él. Quien una los ficheros por su cuenta lo consigue con una línea `;@file RUTA LÍNEA` delante de cada uno, la misma que usa [`observe`](observe.md).
- **Al generar código** (`lowering error`) también sale la línea de la operación.

### 2.4 Qué no admite cada GPU

Sin `--target`, `osirc verify` mira solo el lenguaje: un programa correcto puede no caber en una GPU. Con `--target` dice además eso, y no genera nada.

| Orden | Qué dice | Termina con |
|---|---|---|
| `verify --target=metal`, `cuda`, `ptx`, `wgsl`, `webgpu`, `spirv` o `hip` | `E801` por cada cosa que esa GPU no admite, en su línea | 1 si hay alguna |
| `verify --target=auto` | `I801` por cada bucle que `build-lib --target=auto` dejará en la CPU, y por qué | 0, también con `--strict`. 1 si no compila ni para la CPU (`E802`) |

```
$ osirc verify --target=metal m.osir
ERROR [E801] 12:5 (dos): `exp` in `ieee754` would not give the same bits on Metal as the CPU libm; use `approx(...)` (also at 22:5)
ERROR [E801] 14:5 (dos): Metal has no 64-bit floating point; lowering `f64` to `float` would violate its numeric contract (use `f32`) (also at 23:5, 24:5)
$ osirc verify --target=auto m.osir
INFO [I801] 21:3 (dos): This loop stays on the CPU: `exp` in `ieee754` would not give … (because of 22:5, 23:5, 24:5)
```

- **No hay una lista de límites aparte.** Los pone el mismo generador de `emit-gpu`, que con `verify` los apunta y sigue. Por eso un programa sin `E801` es exactamente uno del que `emit-gpu` genera código para esa GPU.
- **Salen todos a la vez,** uno por función y motivo, con las demás líneas detrás. `emit-gpu` también los dice todos.
- **Los límites principales.** Metal: `f64`, enteros de 128 bits y más de 31 argumentos por bucle. CUDA: enteros de 128 bits y `exp`, `log` y `pow` en `f64`. WGSL (`webgpu`): `f64`, enteros de 128 bits, escrituras en slices de 8/16 bits o `bool`, más de 8 buffers de almacenamiento por núcleo (los escalares se empaquetan aparte en un `uniform`), `par_compact`, `par_blocks`, `theta_seq` con `spans` y compresión. SPIR-V: enteros de 128 bits, `bool` en almacenamiento, `exp`/`log`/`pow` en `f64`, `par_compact`, `par_blocks`, `theta_seq` con `spans` y compresión (admite `f64`, `f16` y `i8`/`i16`/`i64` nativos). HIP (AMD): los de SPIR-V. En las cinco: `exp`, `log` y `pow` en `ieee754`, sumas en árbol sin `reassoc` ni `approx`, y llamar desde un bucle a una función que recibe un slice.
- **Un bucle también se queda en la CPU por cómo se reparte el trabajo:** está dentro de otro, va en la misma pasada que la comprobación de su `contract` o se calcula con un método que solo tiene la CPU.
- **Con `auto`, la GPU es la del equipo:** CUDA si es Linux con una tarjeta de NVIDIA que `clang` sepa atender, y Metal en otro caso. No dice cuántos elementos hacen falta para que compense: eso se decide al ejecutar.

---

## 3. Formato JSON de diagnóstico estructurado (bucle de reparación para IA)

Cuando `osirc verify --format=json` detecta errores o advertencias, emite objetos deterministas que una IA puede consumir directamente sin parsear texto libre:

```json
{
  "code": "E201",
  "severity": "error",
  "module": "t",
  "function": "dos",
  "node_id": 3,
  "file": "m.osir",
  "span": { "line": 16, "col": 3 },
  "message": "Linear token `sx` was already consumed.",
  "expected": "Use `%s1`, the current token of that state.",
  "related_nodes": [2, 3],
  "related_spans": [{ "what": "consumed at", "line": 15, "col": 3 }]
}
```

- **`file`:** el fichero, con la ruta que se dio al compilar. `span` es la línea dentro de él.
- **`related_nodes`:** el nodo del error y los demás que tienen que ver con él.
- **`related_spans`:** dónde están y qué pasa en cada uno: `also at` (el mismo error), `consumed at`, `bound at`, `yields at` (el `yield` de cada rama)…
- **Los errores de sintaxis** salen en la misma lista, con `E001`. `osirc advise --format=json` usa este formato cuando el programa no verifica.
