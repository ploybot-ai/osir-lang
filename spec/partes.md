# Compilar en trozos: `--parts`

`clang` optimiza cada módulo con un solo hilo. `build-lib` y `build-exe` reparten los programas grandes en
varios módulos y los compilan a la vez. El resultado es un único binario, con las mismas funciones a la vista
y la misma cabecera.

```sh
osirc build-exe servidor.osir -o servidor              # auto: los trozos que pida el tamaño
osirc build-exe --parts=1 servidor.osir -o servidor    # entero, en un solo módulo
```

## 1. Cuántos trozos

| `--parts` | Qué hace |
|---|---|
| `auto`, o sin la opción | Uno si las funciones ocupan menos de 1 MiB de LLVM. Si no, uno por cada 512 KiB, y como mucho unos 24 |
| `1` | El módulo entero, como antes de esta opción |
| De 2 a 64 | Unos `N` trozos. Pueden ser algunos más o menos, porque lo que va junto no se separa |

El reparto sale del texto del LLVM, no del equipo: el binario es el mismo con dos núcleos que con veinte. A la
vez se compilan tantos trozos como núcleos puede usar el proceso, contando los límites de un contenedor.
`--lines` no cambia el reparto, así que las instrucciones siguen siendo las mismas con líneas y sin ellas.

## 2. Qué va junto

Partir un módulo quita a LLVM parte de lo que ve. Estas reglas le dejan lo que usa para integrar una función en
otra:

1. Una función privada a la que solo llama otra va en su mismo trozo. En un ejecutable vale para cualquier
   función, porque desde fuera solo se ve `main`.
2. Una función corta (hasta 32 KiB de LLVM) a la que se llama desde varios trozos lleva una copia en cada uno. Si
   es privada, es una función más de ese trozo, y LLVM la especializa para sus argumentos. Si se ve desde fuera,
   la copia es `available_externally`: sirve para integrarla y no añade código.
3. Las que siempre se integran (`alwaysinline`) y las constantes cortas también se copian donde se usan.
4. Lo demás se declara. El cuerpo de un bucle repartido entre hilos se pasa por su dirección, así que nunca se
   integra y puede ir en otro trozo.

Lo que se ve desde fuera y las variables se definen una sola vez. Lo privado que se usa desde otro trozo sin
copiarlo pasa a `hidden`: no se ve fuera del binario. Si su nombre no lleva punto, se le añade `.p`, para que una
función propia llamada `read` no ocupe el sitio de la de C.

Si el módulo lleva algo que el compilador no escribe hoy (`module asm`, `comdat`, alias), va entero.

## 3. Caché

Con `--cache-dir` u `OSIRC_CACHE`, cada trozo se guarda por su texto. Al cambiar una función solo se vuelve a
compilar el suyo, y los que lleven una copia de ella.

## 4. Límites

- Se pueden perder integraciones de funciones largas que solo se llaman una vez si las dos no caben en un trozo.
  Queda una llamada donde antes no la había; los bucles de dentro salen igual.
- LLVM deduce menos sobre lo que hace una función que está en otro trozo.
- En los tipos `reassoc`, integrar o no una función puede cambiar el orden de las sumas, como al cambiar de versión de
  `clang`. Los `ieee754` dan siempre lo mismo.
- No se aplica a `--target=wasm32` ni a `osirc run`.
