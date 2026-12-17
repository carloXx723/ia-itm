import argparse
import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:
    enumerate_cameras = None


# ==============================================================================
# 1. CONFIGURACIÓN GENERAL Y RUTAS
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / 'modelo_desastres.keras'
LABELS_PATH = ROOT_DIR / 'clases_desastres.json'
DEFAULT_IMAGE_SIZE = (128, 128)        # Respaldo si el modelo no declara input_shape fijo
CAMARA_PREFERIDA = 'SplitCam Vertical' # Misma cámara virtual usada en CNNCaras
MAX_DISPLAY_W = 960
MAX_DISPLAY_H = 540
WINDOW_NAME = 'Detección de desastres - CNN'


# ==============================================================================
# 2. CAPTURA DE VIDEO EN SEGUNDO PLANO (SIN RETRASO DE BÚFER)
# ==============================================================================
class LectorCamara:
    """Lee fotogramas en segundo plano para entregar siempre el cuadro más reciente."""

    def __init__(self, cap: cv2.VideoCapture, primer_frame: np.ndarray, es_video: bool = False):
        self.cap = cap
        self.es_video = es_video
        self.width = int(primer_frame.shape[1])
        self.height = int(primer_frame.shape[0])
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.fps <= 0:
            self.fps = 30.0
        self._lock = threading.Lock()
        self._frame = primer_frame
        self._seq = 1                  # Contador incremental para saber cuándo hay un frame nuevo
        self._activo = True
        self._hilo = None
        # En cámara en vivo, un hilo dedica todo su tiempo a vaciar el búfer y guardar solo el último frame
        if not es_video:
            self._hilo = threading.Thread(target=self._bucle_lectura, daemon=True)
            self._hilo.start()

    def _bucle_lectura(self) -> None:
        while self._activo:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._seq += 1

    def leer(self) -> tuple[bool, np.ndarray | None, int]:
        if self.es_video:
            # Si es archivo de video, leemos secuencialmente cuadro por cuadro
            if self._frame is not None:
                f = self._frame
                self._frame = None
                return True, f, self._seq
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return False, None, self._seq
            self._seq += 1
            return True, frame, self._seq

        # En webcam, devolvemos una copia segura del fotograma más reciente
        with self._lock:
            return True, self._frame.copy(), self._seq

    def liberar(self) -> None:
        self._activo = False
        if self._hilo is not None:
            self._hilo.join(timeout=1.0)
        self.cap.release()


# ==============================================================================
# 3. CONVERSIÓN A TFLITE E INFERENCIA RÁPIDA (~2.3 ms/frame)
# ==============================================================================
def obtener_tamano_entrada(modelo, metadata: dict) -> tuple[int, int]:
    """Obtiene (ancho, alto) esperados por el modelo o desde clases_desastres.json."""
    input_shape = getattr(modelo, 'input_shape', None)
    if isinstance(input_shape, (list, tuple)) and len(input_shape) >= 4:
        img_h, img_w = input_shape[1], input_shape[2]
        if img_h is not None and img_w is not None:
            return int(img_w), int(img_h)
    meta_size = metadata.get('image_size')
    if isinstance(meta_size, list) and len(meta_size) == 2:
        return int(meta_size[1]), int(meta_size[0])
    return DEFAULT_IMAGE_SIZE


def cargar_interprete_rapido(model_path: Path, metadata: dict):
    """Convierte el modelo Keras a TFLite en memoria para inferencia en pocos ms."""
    modelo_keras = tf.keras.models.load_model(model_path, compile=False)
    img_w, img_h = obtener_tamano_entrada(modelo_keras, metadata)

    # Quitamos capas de aumento de datos (RandomFlip/Rotation/Zoom) que solo aplican al entrenar
    capas_inferencia = [
        capa for capa in modelo_keras.layers
        if not capa.__class__.__name__.startswith('Random')
    ]
    modelo_limpio = tf.keras.Sequential([
        tf.keras.Input(shape=(img_h, img_w, 3)),
        *capas_inferencia,
    ])

    # Convertir a TFLite reduce la latencia de ~934 ms (Keras directo) a ~2.3 ms por fotograma
    convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo_limpio)
    modelo_tflite = convertidor.convert()

    interprete = tf.lite.Interpreter(model_content=modelo_tflite, num_threads=4)
    interprete.allocate_tensors()
    entrada_idx = interprete.get_input_details()[0]['index']
    salida_idx = interprete.get_output_details()[0]['index']
    numero_salidas = int(interprete.get_output_details()[0]['shape'][-1])
    return interprete, entrada_idx, salida_idx, (img_w, img_h), numero_salidas


def predecir_rapido(
    interprete,
    entrada_idx: int,
    salida_idx: int,
    fotograma_bgr: np.ndarray,
    img_size: tuple[int, int],
) -> np.ndarray:
    """Preprocesa un frame BGR (RGB, 128×128, [0, 1]) y devuelve el vector de 5 probabilidades."""
    fotograma_rgb = cv2.cvtColor(fotograma_bgr, cv2.COLOR_BGR2RGB)
    redimensionado = cv2.resize(fotograma_rgb, img_size, interpolation=cv2.INTER_AREA)
    # expand_dims agrega la dimensión de lote (batch=1): (128, 128, 3) -> (1, 128, 128, 3)
    entrada = np.expand_dims(redimensionado.astype(np.float32) / 255.0, axis=0)
    interprete.set_tensor(entrada_idx, entrada)
    interprete.invoke()
    return interprete.get_tensor(salida_idx)[0].copy()


# ==============================================================================
# 4. INTERFAZ VISUAL EN PANTALLA (PANEL DE PROBABILIDADES)
# ==============================================================================
def dibujar_panel_probabilidades(frame, probs, clases):
    """Dibuja un panel semitransparente en la esquina superior derecha con las probabilidades."""
    h, w = frame.shape[:2]

    panel_w = min(310, max(200, w - 32))
    row_h = 34
    pad = 14
    margin = 16
    panel_h = pad * 2 + row_h * len(clases)

    x1 = max(0, w - panel_w - margin)
    y1 = margin
    x2 = max(x1 + 1, w - margin)
    y2 = min(h, y1 + panel_h)

    # Mezclamos solo la región (ROI) del panel para mantener 30+ FPS sin copiar todo el frame
    roi = frame[y1:y2, x1:x2]
    fondo = np.full_like(roi, (20, 20, 20))
    cv2.addWeighted(fondo, 0.72, roi, 0.28, 0, roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

    top_idx = int(np.argmax(probs))
    bar_max_w = max(20, (x2 - x1) - pad * 2)

    for i, (nombre, prob) in enumerate(zip(clases, probs)):
        y_text = y1 + pad + i * row_h + 14
        if y_text + 14 > y2:
            break
        es_top = i == top_idx
        color_texto = (80, 255, 140) if es_top else (230, 230, 230)
        color_barra = (80, 255, 140) if es_top else (180, 180, 180)

        etiqueta = f'{nombre}: {prob * 100:5.1f}%'
        cv2.putText(
            frame,
            etiqueta,
            (x1 + pad, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color_texto,
            2 if es_top else 1,
            cv2.LINE_AA,
        )

        # Barra de progreso proporcional a la probabilidad (0.0 a 1.0)
        y_bar = y_text + 8
        cv2.rectangle(
            frame,
            (x1 + pad, y_bar),
            (x1 + pad + bar_max_w, y_bar + 6),
            (60, 60, 60),
            -1,
        )
        bar_w = int(bar_max_w * float(np.clip(prob, 0.0, 1.0)))
        if bar_w > 0:
            cv2.rectangle(
                frame,
                (x1 + pad, y_bar),
                (x1 + pad + bar_w, y_bar + 6),
                color_barra,
                -1,
            )


# ==============================================================================
# 5. DETECCIÓN Y APERTURA DE CÁMARA / VIDEO
# ==============================================================================
def probar_captura(index: int, backend: int):
    """Intenta abrir una cámara y verificar que realmente entregue un fotograma válido."""
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None, None

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)
    ret, frame = cap.read()
    if ret and frame is not None:
        return cap, frame

    cap.release()
    return None, None


def abrir_fuente(
    cam_index: int | None = None,
    cam_nombre: str | None = None,
    video_path: str | None = None,
) -> LectorCamara:
    """Abre un video, la cámara indicada por nombre/índice o busca SplitCam Vertical."""
    if video_path:
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f'No se encontró el video: {path}')
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f'No se pudo abrir el video: {path}')
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            raise RuntimeError(f'El video no contiene fotogramas legibles: {path}')
        return LectorCamara(cap, frame, es_video=True)

    backends = [
        ('DirectShow', cv2.CAP_DSHOW),
        ('MSMF', cv2.CAP_MSMF),
        ('Predeterminado', cv2.CAP_ANY),
    ]

    # 1) Busca primero por nombre parcial (por defecto 'SplitCam Vertical')
    objetivo = cam_nombre if cam_nombre is not None else CAMARA_PREFERIDA
    if cam_index is None and objetivo and enumerate_cameras is not None:
        objetivo_lower = objetivo.lower()
        for nombre_backend, backend in backends[:2]:
            for cam in enumerate_cameras(backend):
                if objetivo_lower in cam.name.lower():
                    cap, frame = probar_captura(cam.index, backend)
                    if cap is not None:
                        print(
                            f'Cámara iniciada: {cam.name} '
                            f'(índice {cam.index}, backend {nombre_backend}).'
                        )
                        return LectorCamara(cap, frame)

    # 2) Respaldo: prueba índices numéricos en orden
    indices = [cam_index] if cam_index is not None else [0, 1, 2, 3]
    for idx in indices:
        for nombre_backend, backend in backends:
            cap, frame = probar_captura(idx, backend)
            if cap is not None:
                print(f'Cámara iniciada (índice {idx}, backend {nombre_backend}).')
                return LectorCamara(cap, frame)

    raise RuntimeError(
        'No se pudo capturar video de ninguna cámara.\n'
        'Verifica que SplitCam esté activo, que ninguna otra app bloquee la cámara '
        'o prueba con un video usando: py reconocer_desastre_video.py --video "ruta_al_video.mp4"'
    )


# ==============================================================================
# 6. BUCLE PRINCIPAL DE INFERENCIA EN VIVO
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description='Clasifica en vivo los fotogramas de la webcam o de un video.'
    )
    parser.add_argument('--camara', type=int, default=None, help='Índice de cámara (ej. 0, 1)')
    parser.add_argument('--nombre', type=str, default=None, help='Nombre parcial de la cámara a usar')
    parser.add_argument('--video', type=str, default=None, help='Ruta opcional a un video .mp4')
    parser.add_argument('--guardar', type=str, default=None, help='Ruta de salida (.mp4) para guardar el video anotado.')
    parser.add_argument('--sin-ventana', action='store_true', help='No mostrar ventana gráfica.')
    parser.add_argument('--cada', type=int, default=1, help='Procesar un fotograma cada N fotogramas (por defecto: 1).')
    parser.add_argument('--suavizado', type=int, default=5, help='Ventana de suavizado temporal en fotogramas (por defecto: 5).')
    args = parser.parse_args()

    if args.cada < 1:
        parser.error('--cada debe ser un entero mayor o igual a 1.')
    if args.suavizado < 1:
        parser.error('--suavizado debe ser un entero mayor o igual a 1.')
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError(
            'Faltan modelo_desastres.keras o clases_desastres.json. '
            'Primero ejecuta CNNDesastres.ipynb hasta el final.'
        )

    # Carga de etiquetas y verificación de coherencia con la salida del modelo
    metadata = json.loads(LABELS_PATH.read_text(encoding='utf-8'))
    clases = metadata.get('classes') if isinstance(metadata, dict) else None
    if not isinstance(clases, list) or not clases or not all(isinstance(c, str) for c in clases):
        raise ValueError(f'Metadatos inválidos en {LABELS_PATH}. Vuelve a entrenar el modelo.')

    interprete, entrada_idx, salida_idx, img_size, numero_salidas = cargar_interprete_rapido(
        MODEL_PATH, metadata
    )
    if numero_salidas != len(clases):
        raise ValueError(
            f'El modelo devuelve {numero_salidas} clases, pero el archivo de etiquetas '
            f'define {len(clases)}. Vuelve a entrenar el modelo.'
        )

    lector = abrir_fuente(
        cam_index=args.camara,
        cam_nombre=args.nombre,
        video_path=args.video,
    )

    mostrar_ventana = not args.sin_ventana
    if mostrar_ventana:
        # Ajuste proporcional de la ventana para que videos grandes quepan en pantalla
        escala = min(MAX_DISPLAY_W / max(1, lector.width), MAX_DISPLAY_H / max(1, lector.height), 1.0)
        disp_w = max(320, int(lector.width * escala))
        disp_h = max(240, int(lector.height * escala))
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)

    writer = None
    if args.guardar is not None:
        out_path = Path(args.guardar)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(out_path), fourcc, lector.fps, (lector.width, lector.height))

    print('Clasificación activa. Presiona ESC o "q" para salir.')
    ultimo_seq = -1
    indice_fotograma = 0
    cantidad_procesada = 0
    # deque mantiene un historial deslizante de los últimos N frames para estabilizar la predicción
    historial = deque(maxlen=args.suavizado)
    probs_suavizadas = None

    try:
        while True:
            ret, fotograma, seq = lector.leer()
            if not ret or fotograma is None:
                break

            nuevo_cuadro = seq != ultimo_seq
            if nuevo_cuadro:
                ultimo_seq = seq
                if indice_fotograma % args.cada == 0:
                    probabilidades = predecir_rapido(
                        interprete,
                        entrada_idx,
                        salida_idx,
                        fotograma,
                        img_size,
                    )
                    historial.append(probabilidades)
                    probs_suavizadas = np.mean(historial, axis=0)
                    cantidad_procesada += 1
                indice_fotograma += 1

                if probs_suavizadas is not None:
                    dibujar_panel_probabilidades(fotograma, probs_suavizadas, clases)

                if writer is not None:
                    writer.write(fotograma)

                if mostrar_ventana:
                    cv2.imshow(WINDOW_NAME, fotograma)

            if mostrar_ventana:
                tecla = cv2.waitKey(15 if lector.es_video else 1) & 0xFF
                if tecla == 27 or tecla == ord('q'):
                    break
            elif not nuevo_cuadro:
                time.sleep(0.005)
    finally:
        lector.liberar()
        if writer is not None:
            writer.release()
        if mostrar_ventana:
            cv2.destroyAllWindows()

    if cantidad_procesada == 0:
        raise ValueError('No se pudo analizar ningún fotograma.')
    print(f'Fotogramas analizados: {cantidad_procesada}')
    if probs_suavizadas is not None:
        indice_top = int(np.argmax(probs_suavizadas))
        print(
            f'Última predicción: {clases[indice_top]} '
            f'({float(probs_suavizadas[indice_top]):.1%})'
        )
    if args.guardar is not None:
        print(f'Video evaluado guardado en: {args.guardar}')


if __name__ == '__main__':
    main()
