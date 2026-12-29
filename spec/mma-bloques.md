# `mma(blocks)`: productos cortos, convoluciones y ventanas por canal en Metal

Es una opción de un `schedule` para las GPU de Apple, al lado de [`mma(auto)`](recipes.md). Va bien cuando el `fold` es corto o el factor de la entrada sale de
una ventana de una imagen.

```osir
schedule teselas { mma(blocks) }
optimize convolucion using teselas
```

Con `mma(auto)`, juntar ocho cadenas cuesta más que las cuentas si el `fold` da
menos de unas 600 vueltas. Con `mma(blocks)`, cada salida lleva una sola cadena, en el orden del `fold`, y un grupo SIMD tiene en registros una tesela de
32 × 32 salidas. Es otra suma que la de `mma(auto)`: cambia el último bit, y tampoco depende del número de filas. En NVIDIA equivale a `mma(auto)`.

También entran así las convoluciones escritas como un producto: el factor de la entrada puede sacar de `t` y de la vuelta la fila y la columna de una imagen, con
divisiones, comparaciones y `select` para los bordes. Cada índice se parte en lo que pone la fila de la tesela, que se calcula una vez, y lo que pone la vuelta, una
vez cada ocho. Para que se pueda, el índice tiene que ser una suma de las dos cosas: conviene no recortar la fila ni la columna, sino elegir al final con
`select(dentro, índice, 0)`. Lo que no se pueda partir se calcula en cada elemento, con los mismos bits. También ayuda que los divisores de la vuelta sean múltiplos
de 8 (los canales de la imagen) y estén escritos en el programa.

Una convolución con una ventana por canal no es un producto de matrices, porque los pesos y la imagen cambian los dos con el canal, pero también
entra: cada hilo hace 4 × 8 píxeles seguidos de un canal y aprovecha las lecturas que comparten. Hace falta que la salida sea
`(fila·ancho + columna)·n + canal`, que la vuelta se parta con un ancho de ventana escrito en el programa (hasta 15 × 15) y que la imagen solo se lea en
función de `paso·fila + dy`, `paso·columna + dx` y el canal, con paso 1 o 2. Con otra forma se calcula elemento a elemento, como siempre.

Dentro de una tesela nada atrapa: un índice fuera de su tabla no se lee, y la tesela se repite elemento a elemento, que es quien atrapa.

`osirc plan` dice, por cada bucle de una función con `mma(…)`, qué tesela lleva en una GPU de Apple o por qué ninguna, con la línea de la operación que lo
impide. Se decide igual en cualquier máquina, sin GPU, y solo cuenta para lo que lanza la GPU, es decir, al compilar con `--target=auto`:

```
# convolucion: teselas de matrices (GPU de Apple, con --target=auto)
#   bucle que escribe y (línea 11): no, va como sin mma(blocks)
#     como producto: una lectura del `fold` cambia a la vez con la fila `e / n` y con la columna `e % n` de la salida (línea 22)
#     como ventana por canal: la imagen no se lee en `paso·fila + dy` y `paso·columna + dx`, con paso 1 o 2 (línea 22)
```

Un «sí» es del bucle entero: en una llamada concreta, lo que no quepa en una tesela se sigue calculando elemento a elemento. Debajo va lo de NVIDIA,
que es otra decisión y puede ser la contraria.

No se mezcla con `mma(auto)` ni con formas escritas, y sin permiso para reordenar la suma (`reassoc` o `approx`) no se aplica.
