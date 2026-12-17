# Guía de Estudio: Modelos de IA de tus Proyectos

Esta guía resume **qué entra, cómo se procesan los datos, qué parámetros usa cada modelo (y qué significa cada uno) y qué sale**, ajustada exactamente a los proyectos reales que tienes en `c:\Proyectos\IA`:

1. **`pygame/`** — Juego de movimiento con aprendizaje automático (`ModeloMLP` y `ModeloArbol`).
2. **`CNNDesastres/`** — Clasificación de desastres naturales en video y webcam (`CNNDesastres.ipynb` + `reconocer_desastre_video.py`).
3. **`CNNCaras/`** — Detección y reconocimiento facial con rechazo de desconocidos (`extraer.py` + `CNNcaras.ipynb` + `reconocer_cara.py`).

---

## Resumen Rápido de los Proyectos y Modelos

| Proyecto | Carpeta / Archivo(s) | Tipo de Modelo | Tarea | Entrada Principal | Salida Principal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Proyecto 1A** | `pygame/juego_pygame_mlp1.py` (+ `juego_pygame_base.py`) | **MLP** (`MLPClassifier`) | Clasificación tabular (9 acciones) | Vector de **10 features** numéricas | Clase `0..8` (`probabilidades` → dirección o quieto) |
| **Proyecto 1B** | `pygame/juego_pygame_arbol_decision.py` (+ `juego_pygame_base.py`) | **Árbol de Decisión** (`DecisionTreeClassifier`) | Clasificación tabular (9 acciones) | Vector de **10 features** numéricas | Clase `0..8` (`probabilidades` → dirección o quieto) |
| **Proyecto 2** | `CNNDesastres/CNNDesastres.ipynb` + `reconocer_desastre_video.py` | **CNN** (`Sequential` en Keras → **TFLite**) | Clasificación de video/webcam (5 clases) | Tensor `(128, 128, 3)` normalizado | 5 probabilidades (`softmax`) → clase de desastre |
| **Proyecto 3** | `CNNCaras/CNNcaras.ipynb` + `extraer.py` + `reconocer_cara.py` | **Haar Cascade + CNN** (`Sequential` en Keras → **TFLite**) | Reconocimiento facial (4 clases con rechazo) | Recorte facial `(128, 128, 3)` normalizado | 4 probabilidades (`softmax`) + umbral (`0.8376`) → identidad o `desconocido` |

---

## Proyecto 1: Juego de Movimiento en Pygame (`pygame/`)

Los archivos `juego_pygame_mlp1.py` y `juego_pygame_arbol_decision.py` comparten el motor, la ventana (`1080×720` a `45 FPS`), la captura de muestras y el flujo de entrenamiento definidos en `juego_pygame_base.py` (`JuegoBase`). El agente aprende por **aprendizaje supervisado (imitación)** a moverse y esquivar una pelota perseguidora y dos obstáculos que rebotan horizontalmente, copiando las acciones del modo manual (`M` / `R`).

### 1. ¿Qué entra al modelo? (`X` — 10 características en `Sample`)
En cada frame de grabación manual, `_obtener_features()` construye un vector de **10 números flotantes**:
- **`jugador_x`, `jugador_y` (2 features):** Posición del jugador normalizada en `[0, 1]` respecto al área útil de la ventana (`jugador.x / (w - jugador.width)`, `jugador.y / (h - jugador.height)`).
- **`perseguidor_dx`, `perseguidor_dy` (2 features):** Desplazamiento relativo normalizado de la pelota perseguidora respecto al jugador (`(perseguidor.center - jugador.center) / w o h`).
- **`obstaculo_1_dx`, `obstaculo_1_dy`, `obstaculo_1_vx` (3 features):** Distancia relativa (`dx, dy`) del obstáculo horizontal 1 y su velocidad en `x` normalizada (`velocidad / (12 * scale)`).
- **`obstaculo_2_dx`, `obstaculo_2_dy`, `obstaculo_2_vx` (3 features):** Distancia relativa (`dx, dy`) del obstáculo horizontal 2 y su velocidad en `x` normalizada.

> **¿Por qué 10 features y no velocidades en `y`?** Los dos obstáculos se desplazan únicamente de forma horizontal (`vx`) rebotando en los bordes izquierdo y derecho, y el perseguidor avanza a velocidad constante (`2.2 * scale`) apuntando al jugador, por lo que su dirección ya queda implícita en `(perseguidor_dx, perseguidor_dy)`.

### 2. ¿Cómo se procesan los datos? (`entrenar_modelo` en `juego_pygame_base.py`)
1. **Recolección y filtrado:** Requiere mínimo **80 frames** grabados en modo manual. Descarta acciones accidentales con menos de **5 frames** (y exige seguir teniendo $\ge 80$ muestras tras filtrar).
2. **División Train / Test (`train_test_split`):**
   - `test_size=0.2` (**80%** entrenamiento, **20%** prueba), `random_state=42`, `stratify=y` (mantiene la proporción de cada acción).
3. **Manejo del desbalanceo (muy importante cuando hay muchas pausas `quieto`):**
   - **En `ModeloMLP` (`maneja_desbalanceo` es `False`):** `JuegoBase` hace **sobremuestreo (oversampling)** en `X_train, y_train` repitiendo muestras de las clases minoritarias hasta igualar la cantidad de la clase mayoritaria (sin tocar `X_test`).
   - **En `ModeloArbol` (`maneja_desbalanceo = True`):** No sobremuestrea los datos; delega el balanceo al parámetro `class_weight="balanced"` del árbol.
4. **Escalado:**
   - **`ModeloMLP` SÍ escala:** Aplica `StandardScaler().fit_transform(X_train)` al entrenar y `escalador.transform(...)` al evaluar o predecir. Las redes neuronales necesitan entradas en escalas comparables para que los gradientes converjan bien.
   - **`ModeloArbol` NO escala:** Un árbol de decisión solo evalúa umbrales (`feature_i <= umbral`), por lo que escalar o desplazar variables no altera las particiones.
5. **Exportación opcional (`C`):** Guarda `datos_mlp.csv` o `datos_arbol.csv` en `pygame/`. *(Nota: `datos_arbol.csv` tiene `1,159` muestras con el formato actual de 10 features; `datos_mlp.csv` conserva el formato antiguo de 3 columnas `velocidad_bala,distancia,salto` del juego previo).*

---

### 3. Modelo 1A: Red Neuronal Multicapa (`ModeloMLP` en `juego_pygame_mlp1.py`)

Un **Perceptrón Multicapa (MLP)** aprende combinaciones no lineales de las 10 features a través de capas densas conectadas entre sí.

#### Parámetros usados y qué significa cada uno:
- `hidden_layer_sizes=(32, 16)`: Define **2 capas ocultas**, la primera con **32 neuronas** y la segunda con **16 neuronas** (arquitectura compacta y rápida para inferencia frame a frame a 45 FPS).
- `activation="relu"`: Función de activación **ReLU** ($\max(0, z)$). Introduce no linealidad para aprender fronteras de decisión complejas y evita el desvanecimiento del gradiente.
- `solver="adam"`: Optimizador **Adam** (Adaptive Moment Estimation); ajusta automáticamente el tamaño de paso por parámetro usando promedios móviles de gradientes.
- `max_iter=1000`: Máximo de **1000 épocas** (iteraciones completas sobre el conjunto de entrenamiento) si no converge antes.
- `random_state=42`: Fija los pesos iniciales para reproducibilidad.

---

### 4. Modelo 1B: Árbol de Decisión (`ModeloArbol` en `juego_pygame_arbol_decision.py`)

Un **Árbol de Decisión** construye reglas jerárquicas tipo `if / else` sobre las 10 features hasta llegar a una hoja que devuelve probabilidades por clase.

#### Parámetros usados y qué significa cada uno:
- `criterion` (por defecto `"gini"`): Mide la **impureza de Gini** para elegir qué feature y umbral separan mejor las acciones en cada nodo.
- `max_depth=12`: **Profundidad máxima** de 12 niveles para evitar que el árbol memorice frames aislados (**overfitting**).
- `min_samples_leaf=2`: Exige al menos **2 muestras** en cada hoja terminal para suavizar divisiones ruidosas.
- `class_weight="balanced"`: Ajusta automáticamente el peso de cada clase de forma inversamente proporcional a su frecuencia, compensando que `"quieto"` aparezca muchos más frames que las diagonales.
- `random_state=42`: Semilla fija para desempates en divisiones equivalentes.

### 5. ¿Qué sale del modelo? (`ACCIONES` e inferencia en `JuegoBase`)
- **Salida (`y`):** Entero entre **`0` y `8`** (9 clases definidas en `JuegoBase.ACCIONES`):
  - `0`: `quieto` `(0, 0)`
  - `1`: `arriba` `(0, -1)` | `2`: `arriba-derecha` `(1, -1)` | `3`: `derecha` `(1, 0)` | `4`: `abajo-derecha` `(1, 1)`
  - `5`: `abajo` `(0, 1)` | `6`: `abajo-izquierda` `(-1, 1)` | `7`: `izquierda` `(-1, 0)` | `8`: `arriba-izquierda` `(-1, -1)`
- **Métrica al entrenar:** Muestra `Accuracy test` (`clf.score(X_test, y_test)`).
- **Inferencia en modo automático (`A` → `decision_automatica()`):**
  1. Calcula `predict_proba(X)[0]` para obtener la probabilidad de cada acción aprendida.
  2. Suma un bono de inercia de `+0.08` a `self.ultima_accion` (si no es `quieto` y tiene probabilidad `> 0`) para evitar cambios bruscos frame a frame.
  3. Verifica con `_siguiente_paso_ensenado()` que la acción propuesta mantenga al personaje dentro de `3 * velocidad_jugador` de alguna posición enseñada manualmente; si ninguna acción con probabilidad positiva cumple esa cercanía, selecciona el movimiento válido más alineado direccionalmente mediante producto punto.

---

## Proyecto 2: CNN para Clasificación de Desastres Naturales (`CNNDesastres/`)

Entrena una **Red Neuronal Convolucional (CNN)** en TensorFlow/Keras para clasificar **5 categorías de desastres naturales** a partir de videos en `./datasets` (`CNNDesastres.ipynb`), y la ejecuta en tiempo real sobre webcam o archivos `.mp4` mediante **TFLite** (`reconocer_desastre_video.py`).

### 1. ¿Qué entra al modelo?
- **Dataset (`CNNDesastres/datasets/`):** **21 videos `.mp4`** repartidos en **5 carpetas (clases)**:
  - `0`: `incendio` (5 videos → **305** fotogramas muestreados)
  - `1`: `sindesastre` (3 videos → **240** fotogramas)
  - `2`: `tornado` (5 videos → **357** fotogramas)
  - `3`: `tsunami` (4 videos → **207** fotogramas)
  - `4`: `volcan` (4 videos → **207** fotogramas)
  - **Total muestreado:** **1,316 fotogramas**.
- **Forma del tensor de entrada:** `(N, 128, 128, 3)` → imágenes RGB de `128 × 128` píxeles.

### 2. ¿Cómo se procesan los datos?
1. **Muestreo equilibrado de video:** Se extrae 1 fotograma cada `VIDEO_FRAME_STEP = 10` (ajustando el paso en videos muy largos o muy cortos) con un tope de `MAX_FRAMES_PER_VIDEO = 80` fotogramas por archivo, de modo que videos largos no dominen sobre los cortos.
2. **Conversión y normalización:** De BGR (OpenCV) a **RGB**, redimensionado a `128×128` (`cv2.INTER_AREA`), conversión a `float32` y división entre `255.0` → rango **`[0, 1]`**.
3. **Partición estratificada (`train_test_split`):**
   - Primer split 80% / 20% (`SEED = 42`, `stratify=y`): `1,052` entrenamiento+validación y `264` prueba (`test`).
   - Segundo split 80% / 20% (`random_state=13`, `stratify=y_train_full`): **`841` train** y **`211` validación**.
   - *(Nota: con solo 3–5 videos por clase, dividir fotogramas estratificadamente permite aprender de todos los videos disponibles; para medir generalización estricta a escenarios inéditos, se recomienda añadir más videos independientes por clase y evaluar con videos nuevos).*
4. **Etiquetas y pesos:** Etiquetas enteras `0..4` (para `sparse_categorical_crossentropy`, sin necesidad de one-hot) y cálculo de `compute_class_weight('balanced')` pasado como `class_weight` para compensar diferencias entre clases.

### 3. Arquitectura de la CNN (`build_cnn` — `1,142,021` parámetros)
1. **Aumento de datos (solo en entrenamiento):** `RandomFlip('horizontal')` para ganar invarianza izquierda-derecha sin deformar el fenómeno.
2. **Bloque Convolucional 1:**
   - `Conv2D(32, (3, 3), padding='same')`: 32 filtros de `3×3` para bordes, colores (fuego, agua, humo) y texturas básicas.
   - `LeakyReLU(negative_slope=0.1)`: Deja pasar el `10%` de los valores negativos para evitar neuronas muertas.
   - `MaxPooling2D((2, 2), padding='same')`: Reduce el mapa a `64×64`.
   - `Dropout(0.5)`: Apaga el **50%** de activaciones al azar durante entrenamiento para frenar el sobreajuste.
3. **Bloque Convolucional 2:** `Conv2D(64, (3, 3), padding='same')` → `LeakyReLU(0.1)` → `MaxPooling2D((2, 2), padding='same')` (reduce a `32×32`).
4. **Bloque Convolucional 3:** `Conv2D(128, (3, 3), padding='same')` → `LeakyReLU(0.1)` → `MaxPooling2D((2, 2), padding='same')` (reduce a `16×16×128`).
5. **Cabeza Densa:**
   - `Flatten()`: Aplana `16 × 16 × 128` en un vector de **`32,768`** características.
   - `Dense(32)` → `LeakyReLU(0.1)` → `Dropout(0.5)`: Combina las características con regularización del 50%.
   - `Dense(5, activation='softmax')`: **Salida** con 5 probabilidades que suman 1.

### 4. Hiperparámetros y Compilación
- `learning_rate = 5e-4` (`0.0005`) con optimizador **`Adam`**.
- `loss = 'sparse_categorical_crossentropy'` (acepta etiquetas enteras directamente).
- `epochs = 20`, `batch_size = 32`, `class_weight = class_weights`.

### 5. ¿Qué sale del modelo? (Entrenamiento e Inferencia en Tiempo Real)
- **Archivos exportados:** `modelo_desastres.keras` y `clases_desastres.json` (`classes` + `image_size: [128, 128]`).
- **Resultados en Test (264 fotogramas):**
  - **Accuracy en test:** **`95.83%`** | **Test loss:** `0.1167`.
  - **F1-score por clase:** `incendio` (`0.96`), `sindesastre` (`0.99`), `tornado` (`0.96`), `tsunami` (`0.98`), `volcan` (`0.90`).
- **Inferencia en vivo (`reconocer_desastre_video.py`):**
  - **Captura sin retrasos (`LectorCamara`):** Lee fotogramas en un hilo en segundo plano buscando primero `'SplitCam Vertical'` (DirectShow / MSMF) y permite usar archivos con `--video` o guardar con `--guardar`.
  - **Aceleración con TFLite (`cargar_interprete_rapido`):** Elimina `RandomFlip` y convierte el modelo a TFLite en memoria (`num_threads=4`, delegado XNNPACK), bajando la latencia de **~934 ms/frame** (Keras directo) a **~2.33 ms/frame** (~**31.3 FPS** en vivo).
  - **Suavizado temporal y panel visual:** Promedia las probabilidades de los últimos `5` frames (`deque`, configurable con `--suavizado`) y dibuja el panel con porcentajes y barras de las 5 clases.

---

## Proyecto 3: CNN para Reconocimiento Facial (`CNNCaras/`)

Pipeline completo de visión por computadora en tres etapas: **extracción automática de rostros** (`extraer.py`), **entrenamiento con partición por video y calibración de desconocidos** (`CNNcaras.ipynb`), e **inferencia en tiempo real con Haar Cascade + TFLite** (`reconocer_cara.py`).

### 1. Extracción de rostros (`extraer.py`) y qué entra al modelo
1. **Detector clásico previo:** `extraer.py` usa **`haarcascade_frontalface_alt.xml`** (`detectMultiScale(gray, 1.3, 5)`) para localizar rostros en los videos dentro de `CNNCaras/datasets/<persona>/` cada `CADA_N_FOTOGRAMAS = 10` fotogramas, los recorta a **`128×128`** y los guarda como `<persona>__<fuente>__<indice>.jpg` para conservar el video de origen.
2. **Dataset (`CNNCaras/datasets/`):** **1,538 imágenes** RGB (`128×128×3`) en **4 clases**:
   - `0`: `brandon` (277)
   - `1`: `desconocido` (592) — clase negativa obligatoria con rostros ajenos a las personas conocidas
   - `2`: `illia` (63)
   - `3`: `pereira` (606)

### 2. ¿Cómo se procesan los datos? (`CNNcaras.ipynb`)
1. **Partición por grupo de video (`obtener_grupo`):** A diferencia de `CNNDesastres`, aquí **sí** se agrupan las imágenes por su video de origen (`persona::fuente`) para evitar **fuga de datos** entre entrenamiento, validación y prueba (`1,152` entrenamiento, `227` validación, `159` prueba).
2. **Normalización y pesos:** Píxeles `float32 / 255.0` en `[0, 1]`, etiquetas enteras y `compute_class_weight('balanced')` (por ejemplo, `illia` recibe peso `9.29` por tener solo 63 muestras frente a `0.565` de `pereira`).

### 3. Arquitectura de la CNN (`construir_cnn` — `111,172` parámetros)
Usa una arquitectura **mucho más ligera** que `CNNDesastres` (`111,172` vs `1,142,021` parámetros):
1. **Aumento de datos (solo en entrenamiento):** `RandomFlip('horizontal')` → `RandomRotation(0.08)` → `RandomZoom(0.10)`.
2. **3 Bloques Convolucionales:** Cada uno con `Conv2D(32/64/128, (3, 3), padding='same', activation='relu')` → **`BatchNormalization(momentum=0.85)`** → `MaxPooling2D((2, 2))`.
3. **Cabeza con `GlobalAveragePooling2D`:**
   - **`GlobalAveragePooling2D()`**: Promedia cada uno de los `128` mapas `16×16` a un único valor → vector de **`128`** elementos (en lugar de `32,768` con `Flatten()`), lo que reduce en más de un **90%** los parámetros del modelo.
   - `Dropout(0.4)` → `Dense(128, activation='relu')` → `Dropout(0.3)` → `Dense(4, activation='softmax')`.

### 4. Hiperparámetros, Callbacks y Calibración de Rechazo
- **Optimizador y pérdida:** `Adam(learning_rate=1e-3)` y `sparse_categorical_crossentropy`, `TAMANO_LOTE = 32`, hasta `EPOCAS = 35`.
- **Callbacks:**
  - `EarlyStopping(monitor='val_loss', patience=8, start_from_epoch=10, restore_best_weights=True)`: Detuvo el entrenamiento en la época `21` y restauró los pesos de la época **`13`**.
  - `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)`: Reduce el `learning_rate` a la mitad cuando `val_loss` se estanca.
- **Calibración del umbral (`calibrar_umbral_desconocidos`):** Sobre el conjunto de validación busca el umbral de confianza que maximiza el reconocimiento correcto manteniendo la tasa de falsos positivos de desconocidos (FPR) $\le 5\%$ (`OBJETIVO_FPR_DESCONOCIDOS = 0.05`). Resultado guardado: **`threshold = 0.8376`** (`FPR` en validación: `4.24%`).

### 5. ¿Qué sale del modelo?
- **Archivos exportados:** `modelo_caras.keras` y `personas.json` (`schema_version: 2`, `classes`, `threshold: 0.837643...`, `target_unknown_false_accept_rate: 0.05`).
- **Resultados en Test (159 imágenes de videos no vistos):**
  - `Accuracy softmax sin rechazo`: `15.09%` | `Accuracy con rechazo calibrado`: **`51.57%`** (`Test loss: 5.6155`).
  - *¿Por qué es menor que la exactitud de entrenamiento (`~98%`)?* Porque la partición es estricta por **video completo** y hay muy pocos videos independientes por persona (`brandon` quedó con 2 muestras en test y `pereira` con 3, y `64/123` desconocidos superaron el umbral), mostrando un caso claro de **sobreajuste al fondo/iluminación del video** cuando hay pocas fuentes distintas.
- **Inferencia en vivo (`reconocer_cara.py`):**
  - Captura con `LectorCamara` desde `'SplitCam Vertical'`.
  - Detecta rostros con `haarcascade_frontalface_alt.xml` (`minSize=(60, 60)`), convierte cada recorte a RGB `128×128` y ejecuta el intérprete **TFLite** en memoria (`cargar_interprete_rapido`).
  - Aplica `clasificar_probabilidades()`: si la clase predicha es `desconocido` o su confianza es `< 0.8376`, dibuja recuadro **rojo** (`Desconocido`); en caso contrario, dibuja recuadro **verde** con nombre y porcentaje.

---

## Puntos Clave para Examen / Exposición Oral

1. **¿Por qué `ModeloMLP` necesita `StandardScaler` + sobremuestreo y `ModeloArbol` no?**
   - El MLP calcula sumas ponderadas ($w \cdot x + b$) y actualiza pesos con gradientes; escalas distintas (`[0, 1]` vs velocidades negativas/positivas) desestabilizan el entrenamiento, y el desbalanceo hace que domine `"quieto"`. El Árbol solo corta por umbrales (`x_i <= u`) y usa `class_weight="balanced"`.
2. **¿Por qué `CNNDesastres` (`1,142,021` parámetros) tiene 10 veces más parámetros que `CNNCaras` (`111,172`) si ambos reciben imágenes `128×128×3`?**
   - Porque `CNNDesastres` usa `Flatten()` (`16 × 16 × 128 = 32,768` entradas a la capa densa), mientras que `CNNCaras` usa `GlobalAveragePooling2D()` (reduce ese mapa a solo `128` valores promedio).
3. **¿Por qué ambos scripts en vivo (`reconocer_desastre_video.py` y `reconocer_cara.py`) convierten el `.keras` a TFLite en memoria?**
   - Ejecutar el modelo Keras directamente cuadro a cuadro en CPU tardaba ~`934 ms` por frame (~1 FPS) y trababa la cámara; el intérprete TFLite con XNNPACK elimina capas de aumento (`Random*`) y reduce la inferencia a ~`2.3 ms` por frame (~31 FPS fluidos).
4. **¿Cuál es la diferencia práctica entre la partición de `CNNDesastres` y la de `CNNCaras`?**
   - `CNNDesastres` usa `train_test_split` estratificado sobre los `1,316` fotogramas (`95.83%` en test) para aprovechar los 21 videos disponibles, mientras `CNNCaras` agrupa estrictamente por video (`obtener_grupo`) para evitar fuga de datos (`51.57%` en test), evidenciando cuánto influye tener pocas fuentes de video independientes.
5. **¿Para qué sirve calibrar el umbral en `CNNCaras` (`0.8376`) en vez de usar solo `argmax`?**
   - `softmax` siempre obliga a que las probabilidades sumen 1; sin un umbral mínimo, una persona nueva o un falso recorte puede salir clasificado como alguien conocido con `55%` o `70%`. Exigir `confianza >= 0.8376` rechaza predicciones ambiguas como `Desconocido`.
