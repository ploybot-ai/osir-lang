# Semántica Numérica Exacta y Casos de Borde (OSIR-Core v1)

> **Principio (Sección 7):** Ninguna optimización puede cambiar un resultado numérico observable sin un contrato explícito en el tipo. `OSIR-Core` elimina la ambigüedad de `poison`/`undef` y de `-ffast-math` global.

---

## 1. Aritmética entera (`iN<ω>`, `uN<ω>`)

| Modo `ω` | Comportamiento en desbordamiento | División por cero / `MIN / -1` | Lowering a LLVM IR |
| --- | --- | --- | --- |
| `wrap` | Aritmética modular exacta en complemento a dos ($\bmod 2^N$) | Trampa determinista (`trap(DIV_BY_ZERO)` / `trap(INT_OVERFLOW)`) | `add`/`sub`/`mul` sin `nsw`/`nuw`; guarda de divisor $\neq 0$ (eliminable si probado) |
| `trap` | Trampa determinista (`trap(INT_OVERFLOW)`) | Trampa determinista | Intrínseco `@llvm.sadd.with.overflow` + salto a `trap`; solo se baja a `add nsw` si el verificador probó ausencia de overflow o bajo `guarded`. En bucles paralelos puros, sin saltos ([§1.1](#11-cuándo-se-atrapa-en-un-bucle-paralelo)) |
| `sat` | Saturación a `[MIN, MAX]` del tipo | Trampa determinista en divisor 0; `MIN / -1` satura a `MAX` | Intrínseco `@llvm.sadd.sat` / `@llvm.uadd.sat` |

**Desplazamientos (`shl`, `shr`):** Si la cantidad de desplazamiento $k \ge N$ (o $k < 0$), el modo `wrap` enmascara $k \bmod N$ y el modo `trap` dispara `trap(SHIFT_OVERFLOW)`. Nunca produce UB silencioso. `shr` es aritmético en tipos con signo y lógico en tipos sin signo. Los desplazamientos con `sat` no están definidos: el verificador los rechaza (`E104`).

**Resto (`rem`):** el signo sigue al dividendo (como C). Divisor 0 atrapa en todos los modos; `MIN rem -1 = 0` en todos los modos (el resultado matemático es representable).

**`neg` / `abs`:** desbordan en `neg(MIN)`, `abs(MIN)` (con signo) y `neg(x != 0)` (sin signo): `wrap` da el valor modular, `trap` atrapa y `sat` satura (`MAX` con signo, `0` sin signo). `abs` sin signo es la identidad.

**`min` / `max` / bit a bit:** nunca desbordan; mismo resultado en los tres modos.

**Cuentas de bits (`popcount`, `clz`, `ctz`):** `T.popcount(x)` cuenta los bits a 1, `T.clz(x)` los ceros por la izquierda y `T.ctz(x)` los ceros por la derecha, sobre los $N$ bits del complemento a dos de `x` (también con signo: `i8.popcount(-1) = 8`). Están definidas para 0: `clz(0) = ctz(0) = N`. El resultado tiene el tipo de `x` y nunca desborda ($\le 128$), así que es el mismo en los tres modos. En LLVM bajan a `llvm.ctpop`, `llvm.ctlz` y `llvm.cttz` con `is_zero_poison = false`; en Metal, a `popcount`, `clz` y `ctz`.

**Reinterpretar bits (`from_bits`, `to_bits`):** `fN.from_bits(x)` toma un `uN` del mismo ancho (`f16`↔`u16`, `f32`↔`u32`, `f64`↔`u64`) y devuelve el `fN` con esos bits; `fN.to_bits(x)` hace lo contrario. No redondean ni cambian ningún bit, tampoco el payload de un NaN ni el signo de `-0.0`, así que dan lo mismo en todas las semánticas. El resultado de `from_bits` es `fN<ieee754>` salvo que se anote otra (`f32.from_bits<reassoc(ulp=4)>(b)`), y el de `to_bits`, `uN<wrap>` salvo anotación entera. Otro ancho u operando con signo: `E104`. Sirven para leer `bf16` guardado como `u16`: `f32.from_bits(cast<u32<wrap>>(h) << 16)`. En LLVM bajan a `bitcast`; en Metal, a `as_type`.

### 1.1 Cuándo se atrapa en un bucle paralelo

En `par_map`, `par_for` y `par_map_reduce` no hay orden entre las vueltas, así que tampoco lo hay entre una trampa y las escrituras de las demás. Lo garantizado es esto:

- Si alguna vuelta desborda, divide por cero o convierte un valor que no cabe, la ejecución atrapa.
- Atrapa antes de cualquier efecto posterior al bucle.
- El contenido de la salida del bucle no está definido tras la trampa.

La CPU lo aprovecha cuando el cuerpo solo tiene `const`, `cast`, operaciones puras y lecturas `s[%i]` con la variable del bucle. En ese caso acumula los fallos y los comprueba al terminar, sin un salto por elemento, y LLVM puede vectorizar. Vale para `add`, `sub`, `neg`, `abs`, `shl`, `shr` y `cast` de hasta 64 bits y para `mul` de hasta 32. En x86-64 también para `div` y `rem` de hasta 32 bits, que se calculan en coma flotante con cociente exacto. Con cualquier otro nodo, con `mul` de 64 bits o con un acumulador `+` o `*` de tipo `trap`, el bucle conserva los saltos. `osirc advise` indica los bucles que acumulan los fallos.

`theta_seq`, `fold` y `theta_while` sí tienen orden: atrapan en la vuelta exacta.

**Índices con `trap`.** Si un bucle lee `s[base + i]`, `s[base - i]`, `s[base - i - k]`, `s[i + k]` o `s[i - k]`, con `base` de fuera y `k` literal, la CPU comprueba al entrar que todas las posiciones caben en `s`. Esa comprobación ya descarta un desbordamiento a mitad del bucle, y otra descarta que la primera vuelta dé la vuelta a 2^64 y caiga dentro. Con las dos, `trap` cuesta lo mismo que `wrap` y el bucle se puede vectorizar.

**Índices con paso.** Lo mismo vale para `s[i * p + a + …]`, con `p` y los sumandos de fuera del bucle. Un sumando puede ser también un producto `u * v` calculado dentro del cuerpo, y `p` puede ser 1. Hay dos formas exactas de comprobarlo al entrar:

- **Si las sumas son `trap`**, las posiciones solo crecen: basta con que la última vuelta no desborde y caiga dentro. El producto `i * p` puede ser `wrap` si el bucle empieza en 0.
- **Si las sumas son `wrap`**, las posiciones avanzan de `p` en `p` módulo 2^64, y un paso desde 2^63 va hacia atrás. Ningún paso puede saltarse el hueco entre `len(s)` y 2^64, así que basta con la primera posición y lo que se avanza en total. El producto puede ser `trap` si el bucle empieza en 0 y `p` es un literal menor que 2^32.

Con sumas de los dos modos en el mismo índice, o con restas y paso a la vez, la comprobación sigue en cada vuelta.

---

## 2. Aritmética en coma flotante (`fM<φ>`)

| Modo `φ` | Reglas observables | Reasociación / FMA / Vectorización de reducción | Lowering a LLVM IR |
| --- | --- | --- | --- |
| `ieee754` | IEEE 754-2019 estricto, redondeo *round-to-nearest-even*, preservación exacta de `-0.0`, `±∞`, `NaN` (cualquier `qNaN` silencioso en operaciones estándar; el payload concreto de NaN no es observable salvo `bitcast` explícito) | **Prohibido** reasociar sumas/productos o contraer `a*b+c` a FMA | Operaciones FP estrictas sin flags *fast-math*; `par_reduce` mantiene orden secuencial |
| `reassoc(ulp=k)` | Permite reasociación y reducción en árbol (SIMD/paralela) y FMA, siempre que los operandos sean finitos; si entra `NaN` o `±∞`, debe propagar `NaN`/`±∞` (no puede inventar finitos ni UB) | **Permitido** árbol de reducción SIMD/hilos y FMA | Flags `reassoc contract` (nunca `nnan`/`ninf` a menos que exista guarda `is_finite` dominante!) |
| `approx(eps=e)` | Solo bajo contrato explícito; permite aproximaciones (ej. `rsqrt`, `rcp`) con error relativo acotado por `e` | **Permitido** | `afn reassoc contract` (nunca `nnan`/`ninf` sin guarda) |

**`min` / `max` flotantes** siguen `minimum` / `maximum` de IEEE 754-2019.
Si algún operando es NaN el resultado es NaN, y `-0.0 < +0.0`. Lo mismo
vale para las reducciones. Al ser asociativas y conmutativas pueden
repartirse entre hilos incluso con `ieee754`. El emisor puede usar
`llvm.minimum` / `llvm.maximum` o una secuencia equivalente que conserve
los NaN y los signos de cero.

En x86-64 con AVX2, un máximo IEEE de 8 a 64 elementos f32 en un grafo
repartido por filas puede usar una clave i32 por elemento. Los positivos
conservan sus bits. En los negativos se invierten los 31 bits de magnitud,
lo que invierte su orden y coloca −0 justo antes de +0. Se asigna a
cualquier NaN la clave `0x7fffffff`, mayor que la de +∞. Se codifica
también el valor inicial. Tras el máximo con signo se aplica la misma
inversión a las claves negativas. La clave de NaN da un NaN silencioso.

En una fila no vacía de cuadrados f32, cada producto ya redondeado
es positivo, +0, +∞ o un NaN silencioso. Incluso el cuadrado de −0 da
+0. Para esos números, el orden de los bits de magnitud como u32
coincide con el orden numérico. Borrar el signo de un NaN de cualquier
signo deja una magnitud mayor que `0x7f800000` (+∞). Por tanto, en el
máximo interno de `softmax` se puede reducir `to_bits(abs(x*x))` desde
cero y reinterpretar el resultado como f32. Se conservan el orden y
el redondeo de la suma de exponenciales.

**`exp`, `log` y `pow` con `approx(eps=e)`:** en la CPU son polinomios sin saltos cuyo grado depende de `e`, con error relativo menor que `e` y los casos especiales de C99 (NaN, infinitos, ceros y bases negativas). Si `e` pide más cifras de las que da el polinomio (6 en `f32`; en `f64`, 15 en `exp`, 14 en `log` y 12 en `pow`), se llama a la biblioteca de C.

**Tests (`is_finite`, `is_nan`, `is_inf`) y comparaciones:** las comparaciones son ordenadas salvo `!=` (`une`): cualquier comparación con NaN es falsa excepto `!=`, que es verdadera.

**Regla crítica de seguridad FP:** OSIR **nunca** emite `nnan` ni `ninf` en LLVM IR por un simple `reassoc(ulp=k)`, porque en LLVM `nnan`/`ninf` producen `poison` (y UB si se ramifica sobre ellos). Solo se emiten dentro de la rama `fast` de un `contract<proven|guarded>` cuyo predicado incluye `is_finite(...)`. Hay una excepción: en x86-64, las reducciones `min`/`max` llevan un acumulador con `nnan` y, aparte, si apareció algún NaN. Si apareció, ese acumulador se descarta con un `select` y el resultado es NaN.

---

## 2.1 Conversiones (`cast<T>(x)`)

| Origen → destino | Valor representable | No representable |
| --- | --- | --- |
| entero → entero | se conserva | `wrap`: módulo $2^N$; `trap`: atrapa; `sat`: satura al rango del destino (el modo es el del **destino**) |
| `bool` → entero | `false`→0, `true`→1 | — |
| entero → flotante | redondeo al más cercano (empate a par) | — (siempre representable salvo redondeo) |
| flotante → entero | trunca hacia cero | NaN o fuera de rango tras truncar: `wrap`/`trap` atrapan; `sat` satura (NaN → 0), como `fptosi.sat` |
| flotante → flotante | `fpext` exacto / `fptrunc` redondeado al más cercano | desbordamiento → `±∞` (IEEE) |
| mismo tipo, otra semántica | sin cambio de bits | — |

## 2.2 `f16` (IEEE 754 binary16)

- Cada operación (`add`, `sub`, `mul`, `div`, `rem`, `sqrt`, `fma`, `min`, `max`, ...) da el resultado exacto redondeado **una vez** a `f16` (al más cercano, empate a par), como `f32` y `f64`. `fma` también se redondea una sola vez.
- Equivalencia que se puede usar al implementarlo: calcular `+ - * / sqrt` en `f32` o `f64` y redondear después a `f16` da el mismo resultado (el doble redondeo es inocuo porque 24 ≥ 2·11 + 2). `rem`, `min`, `max`, `abs`, `neg`, `floor` y `ceil` son exactos. `exp`, `log` y `pow` se calculan como en `f32` y se redondean a `f16`.
- Los literales y las conversiones a `f16` redondean una vez desde el valor exacto (`cast<f16>(x: f64)` no pasa por `f32`). De `f16` a entero se aplica la tabla de §2.1.
- **AVX512-FP16 y clang 18.** En las CPU que lo tienen, `osirc` lo usa si el clang instalado lo compila. El 18 se cuelga con casi cualquier operación vectorial entre un `f16` y una constante, y entonces `osirc` trabaja como en las demás CPU x86-64 y pasa `-mno-avx512fp16`. Quien compile por su cuenta el IR de `osirc emit-llvm` en una de esas CPU tiene que dar la misma opción. Los bits no cambian.
- En x86-64 sin AVX512-FP16, LLVM opera en `f32` y su `fma` redondea dos veces: `f16.fma(1.0009765625, 0.49951171875, 1025)` daba 1026 en vez de 1025. El backend la calcula con redondeo a impar. Las comparaciones, `min`, `max`, `neg`, `abs`, `select` y las conversiones trabajan con los bits como enteros, para que se vectoricen.
- En el backend LLVM es el tipo `half` (en Apple M, instrucciones nativas y vectores `8h`); en la frontera C, `_Float16`. Java FFM no tiene `ValueLayout` para `f16` por valor: los bindings Java omiten esas funciones (un slice de `f16` sí cruza).

## 2.3 Ejecución en GPU (Metal)

Un kernel Metal da los mismos bits que el intérprete. Con `reassoc`/`approx` da un resultado dentro de su tolerancia, porque puede reasociar y usar `fma`. Las pruebas `g3_metal_*` lo comprueban en la GPU real (`crates/osirc/tests/differential.rs`).

- **Lo que se rechaza al compilar.** Se rechazan `f64`, porque Metal no lo tiene. También `exp`, `log` y `pow` en `ieee754`, porque la biblioteca de Metal no da los bits de la libm de la CPU; con `approx` sí se aceptan. Y las reducciones en árbol de `+`/`*` sobre flotantes `ieee754` o enteros `trap`/`sat`, porque el árbol cambia el orden de la suma, y con `trap`/`sat` el orden decide dónde se desborda. `min`/`max`/`and`/`or`/`xor` y los enteros `wrap` sí se reparten.
- **El buffer `trap`.** Cada kernel que puede atrapar recibe un `atomic_uint` que el host pone a 0. Cada hilo hace un `atomic_fetch_or` con su motivo: 1 = índice fuera de rango, 2 = desbordamiento entero, 4 = división por cero, 8 = desplazamiento fuera de rango y 16 = conversión no representable. Si al acabar es distinto de 0, la llamada atrapa como en el intérprete, y las salidas no se usan.
- **Subnormales `f32`.** La GPU de Apple trata los `float` subnormales como cero al entrar y al salir de cada operación (DAZ/FTZ); `half` sí los conserva. Cada operación `f32` que por eso podría dar otro resultado pone el bit `1 << 31` del buffer `trap` (`GPU_FALLBACK_SUBNORMAL`), y entonces el host repite la llamada en la CPU. La comprobación es exacta y barata: en una suma basta con que las entradas sean 0 o tengan |x| ≥ 2⁻¹⁰², y en un producto con que sean 0 o tengan |x| ≥ 2⁻⁶³. Fuera de esos rangos, que en la práctica son rarísimos, se va a la CPU aunque el resultado hubiera salido bien.
- **Conversiones entre `half` y `float`.** El compilador Metal usa versiones más baratas que no son IEEE cuando sabe que un valor viene de `half` o acaba en `half`, aunque se compile en `math_mode(safe)`. Por ejemplo, hace `sqrt(float(h))` en `half` y multiplica por la inversa en `h / 3.25`. Para impedirlo, el backend pasa cada conversión y cada divisor `half` por `| osir_z`, un cero que el compilador no puede ver porque se lee de una variable `volatile`.
- **Comprobaciones de desbordamiento de enteros de 8 a 32 bits.** Se hacen con la cuenta exacta en 64 bits (`long`/`ulong`) y una comparación con los límites del tipo. Si el resultado completo solo lo lee la comprobación (el valor envuelto no se usa), el compilador Metal estrechaba la cuenta y la comprobación salía mal: `u16.mul<trap>(9, 9)` atrapaba y `u16.mul<trap>(256, 256)` no. Por eso un operando pasa por `osir_z` (un cero que el compilador no conoce), como en las conversiones de `half` de abajo. Lo encontró el *fuzzing* G3 y lo fija la prueba `g3_metal_narrow_overflow_checks_survive_dead_results`.
- **División y resto de 64 bits.** La GPU de Apple no los tiene y los hace por software: unas cinco veces más de lo que cuesta leer y escribir el número, también con un divisor constante. El kernel mira si los dos números caben en 32 bits. Si caben, usa la división de 32, que da lo mismo; si no, llama a la de 64, que va en una función aparte porque escrita en la misma rama se pagaría siempre. No hay que cambiar nada en el programa. `osirc advise --target=auto` dice en qué bucles pasa. En CUDA y en la CPU no se hace: LLVM ya lo decide para cada procesador.
- **`fold` de pocas vueltas.** Cada elemento de un `par_for` con `fold` se reparte entre los 32 hilos de un grupo SIMD. Con 32 vueltas o menos va con un solo hilo por elemento. Si el número de vueltas se sabe al llamar, van los dos kernels y se elige ahí. No depende de cuántos elementos haya, para que un elemento dé los mismos bits solo que con otros. En `reassoc` y `approx` cambia el orden de la suma respecto a repartirla, dentro de la tolerancia. Solo en `--target=auto` con Metal.
- **Productos por filas.** En un `par_for` con `t = e / n` y `o = e % n` cuyos `fold` leen unos datos que solo dependen de `o` (los pesos) y otros que solo dependen de `t` (la entrada), el número de salidas por grupo SIMD se elige en la llamada. Con una fila de entrada y hasta 128 salidas se usa 1 × 1 para repartir el trabajo entre más núcleos. Con una fila más ancha se usa 4 × 1, con dos filas completas 4 × 2 y con más filas 4 × 4. Las variantes de 1 × 1 y 4 × 2 requieren los mismos búferes que las demás. Si falta alguna, se mantiene 4 × 1 para una fila y 4 × 4 para varias. Cada lectura común se hace una vez. Cada salida hace las mismas operaciones en el mismo orden, así que da los mismos bits sola que con otras. Si algún índice no se puede acotar, o un valor es tan pequeño que hay duda, ese grupo repite sus salidas una a una. Admite varios `fold` por elemento. Un índice como `(p >> 5) * 36 + (p & 31)` cuenta como lectura seguida, porque el compilador mira qué posiciones da en las primeras 64 vueltas y qué parte del tramo aprovechan. Unos pesos por paneles, que los leen seguidos las filas vecinas y no una fila, no cuentan. `OSIR_GPU_TESELA=0` al compilar lo quita. Lo fija `metal_row_products_share_their_reads_and_keep_their_bits`. Solo en `--target=auto` con Metal.
- **Productos con `mma(auto)`.** Piden otro orden de suma: la vuelta `p` va, con una `fma`, a la cadena `(p / 32) mod 8`, y al final las ocho se suman de dos en dos (0 con 4, 1 con 5…; luego 0 con 2; luego 0 con 1). Es el mismo con cualquier forma de tesela, con y sin las matrices de 8 × 8, así que una fila da los mismos bits sola que con otras. La CPU sigue sumando como antes: allí `mma` no cambia nada. Con números pequeños dudosos se repite el elemento en el mismo orden ([formas](recipes.md#mma-en-una-gpu-de-apple)). Lo fija `metal_matrix_products_give_the_same_bits_with_any_number_of_rows`.
- **Contadores de 32 bits.** En la GPU de Apple, llevar la cuenta de un bucle y calcular un índice en 64 bits puede costar más que la operación. Un `fold` repartido, o un `par_for` de un `par_blocks`, tiene una versión que comprueba los límites una vez, antes de empezar: esa cuenta en 32 bits si el final es menor que 2³¹, y si no va la otra. Los índices que calcula el programa siguen teniendo el tipo que les da: con `u32`, el núcleo de `q35_gdn_columnas` tarda un tercio menos que con `u64`. No cambia ningún resultado. En CUDA no se hace porque está sin medir.
- **Subnormales en un `par_blocks`.** El kernel mira los números al leerlos y lo que puede perderse en cada operación. No repite la cuenta: si hay un subnormal, el lote falla y se repite en la CPU. La versión con el bloque en registros ([§3.1b, punto 8](type-and-effect-rules.md)) sí la repite antes, en la GPU, con el código de siempre.
- **Registros.** En la GPU son `struct` con el layout de C (AoS): los campos van en el orden de la declaración con su alineación natural, y los registros anidados van dentro. Vale para `repr_c` y para `layout_free`.
- **Cabecera.** Cada fichero empieza con `#pragma METAL fp math_mode(safe)` y `#pragma METAL fp contract(off)`. Así la semántica no depende de las opciones con que el host compile el `.metal`, ni siquiera del fast-math, que Metal activa por defecto. Eso solo cubre los operadores, así que cada función `f32` pide su variante por el nombre: `sqrt` y `rem` salen siempre como `precise::sqrt` y `precise::fmod`, que son exactas; `exp`, `log` y `pow`, como `fast::` si `eps` es 0,0001 o más, y como `precise::` si es menor. Las `fma` permitidas por `reassoc`/`approx` se escriben explícitamente. En CUDA y en Metal, una suma `f32` de productos con esa licencia sale como una cadena con una `fma` por producto, que sigue sobre el acumulador si es lo que se reduce: `acc + ((a·b + c·d) + e·f)` es `fma(e, f, fma(c, d, fma(a, b, acc)))`. Una suma que lee alguien más se calcula una vez y entra en la cadena como un valor. La cadena depende solo del cuerpo del bucle, así que un elemento da los mismos bits vaya solo o en una tesela. `OSIR_GPU_FMA=0` la quita al compilar. En Metal, una `fma` dentro de un bucle se comprueba en dos vueltas. La primera solo mira si hay duda: que |a| y |b| sean 0 o ≥ 2⁻⁶³, y |c|, 0 o ≥ 2⁻⁷⁸. Si la hay, la GPU repite esa fila con la comprobación exacta, y solo si algún paso puede dar un subnormal la llamada va a la CPU. La primera vuelta es todavía más barata si se sabe el tamaño de todos los factores: se mira cada `f32` que se lee, una sola vez, y basta con que sea 0 o tenga |x| ≥ 2⁻⁴⁰. Con eso, el compilador calcula de qué potencia de dos es múltiplo cada resultado, y si es de 2⁻¹²⁶ o más no puede ser subnormal y no se comprueba. Vale cuando el bucle solo escribe su elemento de la salida; en los demás, y fuera de un bucle, un factor por debajo de 2⁻⁶³ manda directamente a la CPU. Lo fija `g3_metal_small_products_are_retried_on_the_gpu_first`. Hay una excepción más barata: en un `fold` de `+` que empieza en 0 (o en un entero) y solo suma productos con un factor convertido desde un entero, basta con que el otro factor sea 0 o tenga |x| ≥ 2⁻¹⁰³. Cada producto es entonces múltiplo de 2⁻¹²⁶, la suma también, y ningún paso puede dar un subnormal. Lo fija `g3_metal_integer_products_only_check_the_other_factor`.
- **Interfaz.** `osir_llvm::emit_metal_gpu_kernels` devuelve el MSL y, por cada kernel, su nombre, el nodo del que sale, los hilos que lanza y el papel de cada buffer (`MetalBuffer`). En cada kernel, el comentario `// Buffers:` dice lo mismo.

## 2.4 Ejecución en las demás GPU

WebGPU, SPIR-V y HIP (AMD) salen de una misma descripción del kernel, con las mismas trampas que en Metal y los mismos bits que el intérprete. Estas son las excepciones:

- **Subnormales.** WGSL y SPIR-V dejan que la GPU los trate como cero, y el kernel no avisa. En HIP se calculan como manda IEEE 754.
- **`fma`.** WGSL y Vulkan no garantizan que se redondee una sola vez.
- **División, raíz y resto de `f32` y `f16`.** Ni WGSL ni SPIR-V dan los bits de IEEE. El kernel los corrige, salvo con subnormales. Si la `fma` de la GPU redondea una sola vez, quien lanza puede decirlo y la corrección es más corta, con los mismos bits: en WGSL, el bloque opcional `fma_exacta`, que se activa cambiando las líneas que van tras `// @osir-si-no` por las que empiezan con `//| `; en SPIR-V, la constante de especialización 0 (`osir_fma_exacta`), apagada si no se fija. En Vulkan, la división y la raíz de `f64` quedan como las dé la tarjeta.
- **WebGPU.** El host tiene que pedir `strictMath` donde el navegador lo admita. Sin él puede suponer que no hay NaN ni infinitos al comparar.
- **HIP.** Hay que compilar con `-ffp-contract=off`, porque de serie junta producto y suma. Está sin ejecutar en una tarjeta.

---

## 3. Validación de Gate G2: 10 casos de borde especificados sin ambigüedad

Para cerrar **Fase 3 (Gate G2)**, se fija el comportamiento exacto de 10 casos de borde críticos:

1. **Aliasing en `par_map` (`R_in == R_out`):** Rechazado estáticamente por `osir-verify` con `E203` (`REGIONS_NOT_DISJOINT`). El usuario/IA debe usar `theta_seq` o `region.split`.
2. **Doble consumo de token `st<R>`:** Rechazado con `E201` (`LINEAR_TOKEN_REUSED`). Garantiza que dos escrituras a la misma región nunca queden sin orden relativo.
3. **`record<layout_free>` pasado a `foreign.call "C"`:** Rechazado con `E301` (`LAYOUT_FREE_ESCAPES_FOREIGN`). Exige copia/conversión explícita a `record<repr_c>`.
4. **IA emite `contract<proven>` sin prueba:** Rechazado con `E503` (`UNVERIFIED_PROVEN_CONTRACT`).
5. **IA emite `contract<claim>` falso en ejecución (ej. entra un `NaN` en `evaluate_orders`):** `osir-verify` rebaja `claim` → `guarded` (`W104`). En ejecución, la guarda evalúa `false`, salta a `fallback` y devuelve el resultado exacto IEEE 754 (cero UB).
6. **Overflow en `i32<trap>` dentro de bucle:** Si el verificador no demuestra que no hay overflow, emite `@llvm.sadd.with.overflow` y dispara `trap(INT_OVERFLOW)` determinista. En un bucle con orden (`theta_seq`, `fold`), en la iteración exacta del desbordamiento, sin reordenarse por encima de efectos `eff<io>` previos. En uno paralelo, como tarde al terminar el bucle y antes de cualquier efecto posterior ([§1.1](#11-cuándo-se-atrapa-en-un-bucle-paralelo)).
7. **Llamada externa C (`st<world>`) junto a región propia (`own(R_out)`):** Como `own(R_out) => disjoint(R_out, world)`, el verificador permite mantener `R_out` en registros o planificar la llamada antes/después del bucle sin recargar `R_out`. Si la función C necesitara un puntero a `R_out`, el emisor debe insertar `region.escape(R_out -> world)`, tras lo cual el verificador invalida `disjoint(R_out, world)`.
8. **Longitud distinta de slices en `par_map_reduce`:** Si `len(in) == len(out)` no está en `where` ni dominado por una guarda, `osir-verify` rechaza con `E204` (`LENGTH_RELATION_UNPROVEN`).
9. **Reducción `par_map_reduce` sobre `f64<ieee754>`:** Válido en `OSIR-Core`, pero `OSIR-Plan` tiene prohibido reasociar la suma; paraleliza el `map` si conviene y reduce estrictamente de índice `0` a `n-1`.
10. **Pista `hint.selectivity(active, 0.99)` completamente falsa (en realidad 0.01):** `OSIR-Plan` puede generar un plan subóptimo (ej. *branchless* en vez de rama), pero el resultado observable y la traza de efectos son **bit a bit idénticos** (Propiedad 1 de solidez epistémica).
