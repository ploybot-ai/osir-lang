# Editores: `osirc fmt`, `osirc lsp` y las gramáticas

`osirc` pone en limpio los programas y hace de servidor de lenguaje para cualquier editor que
hable LSP. Los colores los dan una gramática de TextMate (VS Code) y otra de Tree-sitter (los
demás). Están en `editors/`, con cómo se instala cada una.

Compilar no pasa por nada de esto: `verify`, `emit-llvm`, `emit-gpu` y `build-lib` dan byte a
byte lo mismo que sin ello.

## 1. `osirc fmt`

```sh
osirc fmt programa.osir lib/          # escribe solo los que cambian
osirc fmt --check .                   # no escribe: los enumera y, si hay alguno, sale con 1
osirc fmt --stdin < programa.osir     # de la entrada a la salida, para editores
```

De una carpeta coge los `.osir` y los `.osirlib`, sin entrar en `target`, `node_modules` ni lo que
empieza por punto.

- **Sangría:** dos espacios por nivel. El `where` de una función va al margen y sus condiciones,
  alineadas; lo de dentro de un `template` va también al margen.
- **Espacios:** uno entre palabras, a los lados de `=` con nombres, de `->`, `&` y las
  comparaciones, y después de cada coma. Ninguno dentro de los paréntesis.
- **Líneas:** ni las parte ni las junta. Como mucho deja una en blanco seguida.
- **Lo que se respeta:** lo que el autor ha puesto en columna, los comentarios, las marcas `;@file`
  y lo que se escribe de dos formas (`tile=8` y `tile = 8`, `x:u64` y `x: u64`).

Antes de escribir comprueba que los símbolos y los comentarios son los mismos. Si el texto no se
puede leer o le falta un corchete, dice dónde y no toca el fichero. Pasarlo dos veces no cambia nada.

**Los perfiles se guardan con el texto del programa.** Tras pasar `fmt` hay que repetir
`tune-cpu` y `optimize`, que con otro texto no valen. Por eso no se ha pasado a los programas del
repositorio: es una decisión de cada uno.

## 2. `osirc lsp`

Habla LSP 3.17 por la entrada y la salida estándar. Funciona en macOS y Linux.

| En el editor | Qué da |
|---|---|
| Errores y avisos | Los de `osirc verify`, 150 ms después de dejar de teclear, con sus líneas relacionadas. Si el programa se queda a medias, los de sintaxis |
| Límites de la GPU | Los de `osirc verify --target`, con `target` |
| Al pasar por un nombre | Su tipo, de dónde sale, con qué regiones es disjunta la suya, su unidad y, en un registro, dónde está cada campo |
| Ir a la definición | De valores, funciones, tipos y plantillas, también en otros ficheros |
| Marcar los usos | De un valor, dentro de su función |
| Símbolos | Funciones, tipos y las demás declaraciones |
| Arreglos | Cambiar un nombre, añadir un `where`, poner las regiones que son, marcar o quitar lo que no se usa y lo que propone un consejo |
| Consejos | Los de `osirc advise` de cada función (sin `A203`, que es de todo el módulo). `⚡` al final de la línea dice qué estrategia se aplica ya |
| Dar formato | Lo mismo que `osirc fmt` |

**Un arreglo solo se ofrece si funciona.** Antes de enseñarlo se aplica a una copia y se verifica:
tiene que quitar el error sin poner otro. Un consejo que pediría un `where` que alguien no cumple
al llamar no sale.

### Qué ficheros forman el programa

OSIR no tiene `import`: los ficheros los junta quien compila. El servidor lo resuelve así:

1. Si un `osir.json` de la carpeta nombra el fichero, el programa son los de esa biblioteca o ese
   programa, con sus `overrides` y sus hilos. Si lo nombran varios, el más pequeño, que tarda menos.
2. Si no, se busca en la carpeta abierta quién define lo que falta. Si hay más de uno, gana el que
   está más cerca, y si no se puede decidir queda el error de siempre.
3. Las recetas (`.osirlib`) se cargan si el fichero tiene declaraciones de cálculo que las piden, o
   si están en `recipes`.

No mira en las carpetas que `.gitignore` excluye por su nombre. Los errores salen en cada fichero abierto, y son los suyos.

### Ajustes

Van en `initializationOptions` o en `workspace/didChangeConfiguration`, sueltos o dentro de `osir`.

| Ajuste | Valor | Por defecto |
|---|---|---|
| `target` | `cpu`, `metal`, `cuda`, `wgsl`, `spirv`, `hip` o `auto` | `cpu` |
| `threads` | Los hilos para los que se dan los consejos | Los de `osir.json`, o 1 |
| `recipes` | Rutas de `.osirlib` que se cargan siempre | Ninguna |
| `advice` | `false` quita los consejos y las marcas `⚡` | `true` |
| `units` | `off` deja de comprobar las unidades | `check` |

### Lo que cuesta

El servidor es otro proceso, y solo trabaja cuando se cambia algo. De cada fichero verifica sus
funciones; de las demás solo mira la firma. Los consejos los busca otro hilo, función a función y
sin repetir las que no han cambiado, así que no retrasan a los errores.
Medidas.

### Límites

- No completa nombres, no renombra y no busca usos en otros ficheros.
- Los consejos son para la CPU, también con `target` en una GPU. Los de la GPU los da
  `osirc advise --target=auto`.
- Los mensajes del verificador están en inglés, como en `osirc verify`.

## 3. Gramáticas

La de Tree-sitter (`editors/tree-sitter`) no enumera operaciones: `u64.add` y una que se añada
mañana se leen igual, así que solo hay que tocarla si cambia [`grammar.ebnf`](grammar.ebnf).
Acepta más de lo que admite `osirc`, que es quien da los errores.

```sh
node editors/tree-sitter/test/comprueba.mjs     # conflictos, ejemplos, consultas y todos los .osir
node editors/vscode/test/colores.mjs            # los colores, con el motor de VS Code si está
```

La primera calcula las tablas LALR(1) de `grammar.js` sin instalar Tree-sitter, y comprueba que
`src/` sale de ella. `src/` lo escribe `tree-sitter generate` y se guarda para que los editores
puedan compilar el parser con solo un compilador de C. Al cambiar `grammar.js` hay que repetirlo.
