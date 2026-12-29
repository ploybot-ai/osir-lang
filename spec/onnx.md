# Importar un modelo ONNX

`osirc import-model` traduce un grafo ONNX a un módulo OSIR que se puede leer, compilar y llamar desde C, Python, Java o Rust. No necesita ONNX Runtime ni Python.

```sh
osirc import-model --shapes=auto --contract=reassoc --weights=model.safetensors model.onnx -o model.osir
osirc build-lib model.osir -o libmodel.so
```

En macOS la biblioteca es `libmodel.dylib`. El fichero `model.osir` empieza con un comentario que dice qué entradas, salidas y pesos espera la función
`onnx_forward`, en qué orden y con qué forma. `build-lib` escribe además `libmodel.h` con su declaración en C.

## Opciones

| Opción | Qué hace |
|---|---|
| `--shapes=auto` | Fija las formas que trae el fichero. |
| `--shapes=x:1x3x224x224,lote:1` | Da la forma de una entrada o el tamaño de una dimensión con nombre. |
| `--contract=ieee754` | Es el valor por defecto. Suma en orden, y por eso los productos y las convoluciones tardan mucho más. |
| `--contract=reassoc` | Permite reordenar las sumas, como hacen los ejecutores de ONNX habituales. |
| `--weights=FICHERO` | Guarda en Safetensors los pesos que quedan como parámetros, con los nombres del comentario. Los pequeños van dentro del programa. |
| `--simplify` | Quita antes lo que no aporta nada a la salida ([abajo](#quitar-lo-que-no-aporta-con---simplify)). Apagada si no se pide. |

Sin `--shapes`, un grafo sencillo se importa con las dimensiones abiertas y los demás piden que se fijen.

## Llamarlo desde Python

Con un grafo de una entrada `x` de 2 × 4 y una salida `y` de 2 × 3, con sus pesos dentro del programa:

```python
import ctypes
import numpy as np

x = np.array([[1, 2, 3, 4], [-1, 0, 1, 0.5]], np.float32)
y = np.zeros((2, 3), np.float32)
lib = ctypes.CDLL("./libmodel.so")
arg = lambda a: (a.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(a.size))
lib.onnx_forward(*arg(x), *arg(y))
print(y)
```

Los pesos que quedan como parámetros se pasan igual, después de las salidas y en el orden del comentario. Algunos se guardan ya reordenados en paneles:
hay que usar los del fichero de `--weights` y no los del ONNX.

## Qué admite

Conoce las 209 operaciones vigentes de `ai.onnx` (opset 30), con los límites de esta lista. Si un modelo usa algo que no se conoce, la importación acaba con
un error que lo nombra y no escribe ningún programa.

- **Formas.** Se fijan al importar. Si una salida cambia de tamaño al ejecutar, como en `NonZero` o `Unique`, se reserva el máximo y `n_salidas` dice cuánto vale.
- **Pesos.** Tienen que ir dentro del `.onnx`. `import-model` no lee los que se guardan en otro fichero (`external_data`).
- **Textos.** Tienen que conocerse al importar.
- **Números complejos.** No se admiten.
- **`DequantizePacked`.** No lee `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, `iq3_s`, `iq1_s`, `iq1_m`, `nvfp4`, `q1_0` ni `q2_0`.
- **`Resize`.** Con `align_corners` al reducir da otro resultado en dos casos oficiales. `roi` tiene que ser constante.
- **`MelWeightMatrix`.** Sus parámetros tienen que ser constantes.
- **`ImageDecoder`.** El tamaño de la imagen se fija al importar ([abajo](#abrir-imágenes-con-imagedecoder)).
- **Otros dominios.** `ai.onnx.ml`, las operaciones de entrenamiento y `com.microsoft` no están.

## Quitar lo que no aporta, con `--simplify`

Muchas redes publicadas llevan canales que no sirven para nada: al entrenar se quedaron con todos sus pesos a cero, y se siguen calculando.

```sh
osirc import-model --shapes=auto --contract=reassoc --simplify --weights=model.safetensors model.onnx -o model.osir
```

```text
Simplificado: fuera 690 canales y 0 nodos (0 repetidos). Los pesos pasan de 2453416 a 1923574 números.
```

Quita cuatro cosas:

- **Canales que valen siempre lo mismo**, y todo lo que sale de ellos. Lo que aportaban pasa al sesgo de quien los lee.
- **Canales que no lee nadie**, porque quien los recibe los multiplica por cero.
- **Tensores enteros que valen siempre lo mismo.** El mensaje dice qué nodos los calculaban: suele ser una rama que no aprendió nada.
- **Nodos repetidos**, con la misma operación y las mismas entradas.

Qué hay que saber antes de usarla:

- **Da por hecho que dentro de la red no aparecen infinitos ni NaN.** Cero por infinito es NaN, y al quitar ese canal el NaN ya no sale.
- **Con `--contract=ieee754`** solo quita ceros y los números salen iguales. Lo único que puede cambiar es el signo de un cero.
- **Con `--contract=reassoc`** pasa también constantes al sesgo, y puede cambiar el redondeo.
- **Los pesos cambian.** Usa el fichero de `--weights` de esa misma importación, no el de otra hecha sin la opción.
- **Necesita `--shapes`**, y solo vale para ONNX.

Las entradas y las salidas del modelo no cambian de forma. Solo mira los pesos en `f32` y los canales en la segunda dimensión, que es donde los llevan las
convoluciones. Los sigue por `Conv`, `ConvTranspose`, `BatchNormalization`, `Concat`, `Resize`, las medias y los máximos por zonas y las operaciones elemento a
elemento. Con cualquier otra (`Reshape`, `Transpose`, `MatMul`, `Shape`, un subgrafo…) deja los canales como están. En un modelo de lenguaje no suele encontrar
nada. En cuatro redes de OCR y un M4, tres necesitaron entre un 6 y un 10 % menos de ciclos; en la cuarta no se vio diferencia clara.

## Abrir imágenes con `ImageDecoder`

La especificación deja que cada imagen mida lo que quiera. Aquí las formas son fijas: si el modelo no declara el alto y el ancho de la salida, se dan con su nombre.

```sh
osirc import-model --shapes=datos:500000,imagen:480x640x3 model.onnx -o model.osir
```

- **La entrada** mide lo que se diga, 500.000 bytes en este caso. Si el fichero ocupa menos, el resto va a cero.
- **`n_salidas`** da el alto y el ancho de verdad de cada imagen. Son 0 y 0 si no se pudo abrir. Si no son los del modelo, la imagen queda a cero: hay que
  mirarlos siempre, porque una imagen negra es un resultado válido.
- **Dentro de `If`, `Loop` o `Scan`** no se admite, porque desde ahí no se puede dar ese aviso. En `SequenceMap` sí.

| Formato | Qué no se abre |
|---|---|
| BMP | Con un JPEG o un PNG dentro, o con la compresión Huffman de OS/2 |
| PNM | PFM |
| PNG | Todo se abre; de un PNG animado sale la imagen fija |
| JPEG | Codificación aritmética, sin pérdida, 12 bits y el marcador DNL |
| WebP | Animado, salvo que el primer cuadro ocupe todo el lienzo: se abre ese cuadro |
| JPEG 2000 | HTJ2K, cabeceras empaquetadas (PPM y PPT), CMYK, más de 4 componentes o de 16 bits |
| TIFF | BigTIFF, 12 bits, coma flotante, CIELab, JPEG antiguo (6), LZW antiguo, Zstandard, WebP y el predictor 3 |

En PNG, TIFF y JPEG 2000 de 16 bits por canal se toma el byte alto. La transparencia se descarta. Un fichero cortado no se abre. De un TIFF con varias páginas sale la primera, girada
según su etiqueta de orientación, y la orientación EXIF de los demás formatos no se aplica. Los píxeles son los de Pillow, que es con lo que ONNX define la
operación; en JPEG 2000 con pérdida y en TIFF en YCbCr pueden diferir en 1.

## Modelos de lenguaje

Para un Qwen3.5 en ONNX usa `osir-llm`, que tiene su propio lector ([guía](../engine/README.md)). Toma los pesos del ONNX y no ejecuta el grafo. Tiene que estar en
4 bits por bloques de 32 (`MatMulNBits`), con `config.json` y `tokenizer.json` al lado o en la carpeta de encima.
