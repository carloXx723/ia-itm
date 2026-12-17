# Juego de movimiento con aprendizaje automático

El personaje se puede mover por toda la ventana. Una pelota lo persigue y otras dos se desplazan horizontalmente, rebotando en los bordes. El modo manual registra los movimientos que haces y también los frames en que sueltas las teclas; luego el modelo aprende a elegir una dirección o quedarse quieto.

Hay dos variantes:

| Archivo | Modelo |
| --- | --- |
| `juego_pygame_mlp1.py` | Perceptrón multicapa (`MLPClassifier`) |
| `juego_pygame_arbol_decision.py` | Árbol de decisión (`DecisionTreeClassifier`) |
| `juego_pygame_base.py` | Juego compartido, captura de muestras y flujo común de entrenamiento |

Cada archivo de juego define su propio clasificador y usa `JuegoBase` para compartir la ventana, los controles y la captura de datos. Mantén los tres archivos en la misma carpeta.

## Requisitos e instalación (Windows)

Se recomienda Python 3.14 con Pygame Community Edition (`pygame-ce`), scikit-learn y Matplotlib. Desde PowerShell, en la carpeta del proyecto:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pygame-ce scikit-learn matplotlib
```

`pygame-ce` se importa en el código como `pygame`. Es una alternativa a la versión original de Pygame, que puede intentar compilarse desde el código fuente con Python 3.14.

Conserva también la carpeta `assets/` del proyecto junto a los archivos Python para cargar los gráficos.

## Ejecutar

Versión MLP:

```powershell
.\.venv\Scripts\python.exe .\juego_pygame_mlp1.py
```

Versión de árbol:

```powershell
.\.venv\Scripts\python.exe .\juego_pygame_arbol_decision.py
```

Cada ejecución empieza sin un modelo entrenado; los datos y el modelo se guardan en memoria durante esa sesión.

## Controles

### Durante el juego

| Teclas | Acción |
| --- | --- |
| Flechas o `W`, `A`, `S`, `D` | Mover el personaje en ocho direcciones. |
| Soltar todas las teclas | Registrar la acción «quieto». Mantén esta pausa durante el entrenamiento. |
| `P` o `Esc` | Volver al menú conservando los datos recogidos. |
| `F` | Alternar pantalla completa. |
| `Q` | Salir. |

El personaje se mantiene dentro de la ventana. El contador visible registra cada contacto con una pelota; los choques no pausan ni reinician la partida.

### En el menú

| Tecla | Acción |
| --- | --- |
| `M` | Empezar una demostración manual nueva; borra los datos y el modelo de la sesión. |
| `R` | Continuar grabando muestras manuales conservando los datos actuales (requiere volver a entrenar con `T`). |
| `T` | Entrenar el modelo elegido con los datos recogidos. |
| `A` | Probar el modo automático; requiere entrenamiento y reinicia el escenario desde la posición inicial. |
| `C` | Exportar los datos a un CSV. |
| `G` | Mostrar una gráfica de las posiciones y acciones enseñadas. |
| `F` | Alternar pantalla completa. |
| `Q` | Salir. |

## Flujo de entrenamiento recomendado

1. Inicia el juego y pulsa `M`.
2. Usa las flechas o WASD para enseñar los movimientos que quieres que el personaje reproduzca. Mantén cada dirección varios frames.
3. Suelta las teclas para enseñar que debe quedarse quieto. Para replicar la prueba descrita por el profesor, puedes enseñar aproximadamente 400 frames de movimiento suave y después dejarlo quieto aproximadamente 2000 frames. A 45 FPS son unos 9 y 44 segundos, respectivamente.
4. Vuelve al menú con `P` o `Esc` y pulsa `T`.
5. Si el entrenamiento termina correctamente, pulsa `A`. El escenario reinicia y el modelo predice una acción a partir de la posición del personaje y las posiciones relativas de las tres pelotas. Antes de aplicar cada acción, el juego comprueba que el siguiente paso quede cerca de una posición registrada manualmente; si la acción más probable sale de la trayectoria enseñada, prueba la siguiente predicción compatible.
6. Pulsa `C` antes de salir si quieres guardar el conjunto de entrenamiento.

Conviene enseñar cada dirección que se quiera usar durante al menos cinco frames y reunir al menos 80 frames en total (las acciones accidentales con menos de cinco frames se ignoran automáticamente al entrenar). Para mejores resultados, enseña la quietud en la zona donde quieras que el personaje se quede.

## Cómo funciona el modelo

Cada ejemplo contiene diez características: posición normalizada del personaje, desplazamiento relativo de la pelota perseguidora y de cada obstáculo, y velocidad horizontal de los dos obstáculos. La etiqueta es una de nueve acciones: quieto, cuatro direcciones cardinales o cuatro diagonales.

Antes de entrenar, `juego_pygame_base.py` divide los datos en entrenamiento y prueba, y equilibra las clases del conjunto de entrenamiento para que una pausa larga no haga que el modelo aprenda a predecir siempre «quieto». La implementación MLP vive en `juego_pygame_mlp1.py`: estandariza las características usando únicamente los datos de entrenamiento, sobremuestrea las acciones minoritarias y tiene dos capas ocultas de 32 y 16 neuronas. La implementación del árbol vive en `juego_pygame_arbol_decision.py`: no requiere escalado, usa pesos balanceados por clase (`class_weight="balanced"`) y limita su profundidad a doce. El valor de accuracy que se muestra es una comprobación básica en la partición de prueba.

En automático, el estado muestra la acción seleccionada y su confianza. «Quieto» sigue siendo una de las acciones que el modelo puede aprender y predecir; si ninguna acción con probabilidad positiva continúa cerca del recorrido enseñado y el modelo predecía un movimiento, se elige el movimiento válido más alineado con esa dirección.

## CSV y limitaciones

- `C` guarda `datos_mlp.csv` en la versión MLP y `datos_arbol.csv` en la versión de árbol. Exportar reemplaza el archivo con ese nombre.
- Los CSV contienen las muestras de la sesión actual. El programa no carga automáticamente un CSV ni restaura el modelo al iniciar.
- El `datos_mlp.csv` antiguo del proyecto tiene el formato anterior de evasión/salto y no es compatible con los nuevos ejemplos de movimiento. Haz una copia si necesitas conservarlo antes de usar `C`.
