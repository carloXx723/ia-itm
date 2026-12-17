import argparse
import json
import threading
import time
import cv2 as cv
import numpy as np
import tensorflow as tf

try:
    from cv2_enumerate_cameras import enumerate_cameras
except ImportError:
    enumerate_cameras = None

# ==============================================================================
# 1. CONFIGURACIÓN (debe coincidir con CNNcaras.ipynb y extraer.py)
# ==============================================================================
CASCADE_PATH = './haarcascade_frontalface_alt.xml'
MODEL_PATH = './modelo_caras.keras'
CLASSES_PATH = './personas.json'
CAMARA_PREFERIDA = 'SplitCam Vertical'
IMG_SIZE = (128, 128)       # (ancho, alto)
CLASE_DESCONOCIDO = 'desconocido'


# ==============================================================================
# 2. LECTOR ASÍNCRONO DE CÁMARA / VIDEO
# ==============================================================================
class LectorCamara:
    """Lee fotogramas en segundo plano para entregar siempre el cuadro más reciente."""

    def __init__(self, cap: cv.VideoCapture, primer_frame: np.ndarray, es_video: bool = False):
        self.cap = cap
        self.es_video = es_video
        self._lock = threading.Lock()
        self._frame = primer_frame
        self._seq = 1
        self._activo = True
        self._hilo = None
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
            if self._frame is not None:
                f = self._frame
                self._frame = None
                return True, f, self._seq
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return False, None, self._seq
            self._seq += 1
            return True, frame, self._seq

        with self._lock:
            return True, self._frame.copy(), self._seq

    def liberar(self) -> None:
        self._activo = False
        if self._hilo is not None:
            self._hilo.join(timeout=1.0)
        self.cap.release()


# ==============================================================================
# 3. INFERENCIA RÁPIDA CON TFLITE Y REGLA DE RECHAZO POR UMBRAL
# ==============================================================================
def cargar_interprete_rapido(model_path: str):
    """Convierte el modelo Keras a TFLite en memoria para inferencia en pocos ms."""
    modelo_keras = tf.keras.models.load_model(model_path, compile=False)
    # Quitar capas de aumento de datos (RandomFlip/Rotation/Zoom) que solo aplican al entrenar
    capas_inferencia = [
        capa for capa in modelo_keras.layers
        if not capa.__class__.__name__.startswith('Random')
    ]
    modelo_limpio = tf.keras.Sequential([
        tf.keras.Input(shape=(IMG_SIZE[1], IMG_SIZE[0], 3)),
        *capas_inferencia,
    ])
    convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo_limpio)
    modelo_tflite = convertidor.convert()

    interprete = tf.lite.Interpreter(model_content=modelo_tflite, num_threads=4)
    interprete.allocate_tensors()
    entrada_idx = interprete.get_input_details()[0]['index']
    salida_idx = interprete.get_output_details()[0]['index']
    return interprete, entrada_idx, salida_idx


def predecir_rapido(interprete, entrada_idx: int, salida_idx: int, rostro_rgb: np.ndarray) -> np.ndarray:
    """Ejecuta una inferencia TFLite sobre un recorte RGB redimensionado."""
    rostro_resized = cv.resize(rostro_rgb, IMG_SIZE)
    rostro_input = np.expand_dims(rostro_resized.astype(np.float32) / 255.0, axis=0)
    interprete.set_tensor(entrada_idx, rostro_input)
    interprete.invoke()
    return interprete.get_tensor(salida_idx)[0]


def clasificar_probabilidades(
    probabilidades: np.ndarray,
    personas: list[str],
    umbral_confianza: float,
) -> tuple[str, float]:
    """Rechaza la clase explícita desconocido y predicciones conocidas débiles."""
    pred_idx = int(np.argmax(probabilidades))
    confianza = float(probabilidades[pred_idx])
    identidad = personas[pred_idx]

    if identidad == CLASE_DESCONOCIDO or confianza < umbral_confianza:
        return CLASE_DESCONOCIDO, confianza
    return identidad, confianza


# ==============================================================================
# 4. DETECCIÓN Y APERTURA DE CÁMARA O VIDEO
# ==============================================================================
def probar_captura(index: int, backend: int):
    """Intenta abrir una cámara y leer un fotograma válido."""
    cap = cv.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None, None
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv.CAP_PROP_FPS, 30)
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
    """Abre un video, la cámara indicada por nombre/índice o busca una funcional."""
    if video_path:
        cap = cv.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f'No se pudo abrir el video: {video_path}')
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            raise RuntimeError(f'El video no contiene fotogramas legibles: {video_path}')
        return LectorCamara(cap, frame, es_video=True)

    backends = [
        ('DirectShow', cv.CAP_DSHOW),
        ('MSMF', cv.CAP_MSMF),
        ('Predeterminado', cv.CAP_ANY),
    ]

    objetivo = cam_nombre if cam_nombre is not None else CAMARA_PREFERIDA
    if cam_index is None and objetivo and enumerate_cameras is not None:
        objetivo_lower = objetivo.lower()
        for nombre_backend, backend in backends[:2]:
            for cam in enumerate_cameras(backend):
                if objetivo_lower in cam.name.lower():
                    cap, frame = probar_captura(cam.index, backend)
                    if cap is not None:
                        print(f'Cámara iniciada: {cam.name} (índice {cam.index}, backend {nombre_backend}).')
                        return LectorCamara(cap, frame)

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
        'o prueba con un video usando: py reconocer_cara.py --video "ruta_al_video.mp4"'
    )


# ==============================================================================
# 5. BUCLE EN TIEMPO REAL (HAAR CASCADE + CLASIFICACIÓN CNN TFLITE)
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description='Reconocimiento facial en tiempo real.')
    parser.add_argument('--camara', type=int, default=None, help='Índice de cámara (ej. 0, 1)')
    parser.add_argument('--nombre', type=str, default=None, help='Nombre parcial de la cámara a usar')
    parser.add_argument('--video', type=str, default=None, help='Ruta opcional a un video .mp4')
    args = parser.parse_args()

    with open(CLASSES_PATH, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    if (
        not isinstance(metadata, dict)
        or metadata.get('schema_version') != 2
        or not isinstance(metadata.get('classes'), list)
    ):
        raise ValueError(
            'El modelo o personas.json no incluye soporte para desconocidos. '
            'Añade datos a datasets/desconocido y vuelve a ejecutar CNNcaras.ipynb.'
        )

    personas = metadata['classes']
    if CLASE_DESCONOCIDO not in personas:
        raise ValueError(
            'personas.json debe incluir la clase "desconocido". '
            'Añade datos negativos y vuelve a entrenar el modelo.'
        )

    umbral_confianza = metadata.get('threshold')
    if (
        isinstance(umbral_confianza, bool)
        or not isinstance(umbral_confianza, (int, float))
        or not np.isfinite(umbral_confianza)
        or not 0.0 <= umbral_confianza <= 1.0
    ):
        raise ValueError('personas.json contiene un umbral de confianza inválido.')

    interprete, entrada_idx, salida_idx = cargar_interprete_rapido(MODEL_PATH)
    numero_salidas = int(interprete.get_output_details()[0]['shape'][-1])
    if numero_salidas != len(personas):
        raise ValueError(
            f'El modelo tiene {numero_salidas} salidas, pero personas.json '
            f'define {len(personas)} clases. Vuelve a entrenar el modelo.'
        )

    rostro_cascade = cv.CascadeClassifier(CASCADE_PATH)
    if rostro_cascade.empty():
        raise FileNotFoundError(f'No se pudo cargar el clasificador: {CASCADE_PATH}')

    lector = abrir_fuente(
        cam_index=args.camara,
        cam_nombre=args.nombre,
        video_path=args.video,
    )
    print('Reconocimiento activo. Presiona ESC o "q" para salir.')

    ultimo_seq = -1
    ultimas_detecciones = []

    try:
        while True:
            ret, frame, seq = lector.leer()
            if not ret or frame is None:
                break

            if seq != ultimo_seq:
                ultimo_seq = seq
                # Paso 1: Detectar bounding boxes de rostros en gris con Haar Cascade (mínimo 60×60 px)
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                rostros = rostro_cascade.detectMultiScale(
                    gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60)
                )
                nuevas = []
                for (x, y, w, h) in rostros:
                    # Paso 2: Recortar el rostro en RGB, clasificar con TFLite y aplicar umbral de rechazo
                    rostro_rgb = cv.cvtColor(frame[y:y+h, x:x+w], cv.COLOR_BGR2RGB)
                    probs = predecir_rapido(interprete, entrada_idx, salida_idx, rostro_rgb)
                    identidad, confianza = clasificar_probabilidades(
                        probs,
                        personas,
                        float(umbral_confianza),
                    )

                    # Verde si supera el umbral y es conocido; rojo si es desconocido o baja confianza
                    if identidad != CLASE_DESCONOCIDO:
                        etiqueta = f'{identidad} ({confianza:.0%})'
                        color = (0, 255, 0)
                    else:
                        etiqueta = f'Desconocido ({confianza:.0%})'
                        color = (0, 0, 255)
                    nuevas.append((x, y, w, h, etiqueta, color))
                ultimas_detecciones = nuevas

            for (x, y, w, h, etiqueta, color) in ultimas_detecciones:
                cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv.putText(
                    frame, etiqueta, (x, max(y - 10, 20)),
                    cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv.LINE_AA
                )

            cv.imshow('Reconocimiento facial', frame)
            key = cv.waitKey(15 if lector.es_video else 1) & 0xFF
            if key == 27 or key == ord('q'):  # ESC o 'q'
                break
    finally:
        lector.liberar()
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()
