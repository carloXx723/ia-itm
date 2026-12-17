import argparse
import os
import re
import cv2 as cv

# ==============================================================================
# 1. CONFIGURACIÓN GENERAL (coincide con CNNcaras.ipynb y reconocer_cara.py)
# ==============================================================================
CASCADE_PATH = './haarcascade_frontalface_alt.xml'
DATASETS_DIR = './datasets'
CADA_N_FOTOGRAMAS = 10      # Procesa y guarda solo cada N fotogramas
TAMANO_ROSTRO = (128, 128)  # Tamaño uniforme para la CNN (ancho, alto)
EXTENSIONES_VIDEO = ('.mp4', '.mov', '.avi', '.mkv')


# ==============================================================================
# 2. EXTRACCIÓN Y NUMERACIÓN DE RECORTES FACIALES CON HAAR CASCADE
# ==============================================================================
def siguiente_indice(output_dir: str, persona: str) -> int:
    """Devuelve el siguiente índice disponible para no sobrescribir recortes previos."""
    patron = re.compile(
        rf'^{re.escape(persona)}(?:__.*__|_)(\d+)\.jpg$',
        re.IGNORECASE,
    )
    max_idx = 0
    for nombre in os.listdir(output_dir):
        match = patron.match(nombre)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return max_idx + 1


def extraer_de_video(
    video_path: str,
    output_dir: str,
    persona: str,
    fuente: str,
    rostro: cv.CascadeClassifier,
    start_idx: int,
    cada_n: int,
    mostrar: bool = False,
) -> tuple[int, int, bool]:
    """Extrae rostros recortados a TAMANO_ROSTRO cada N fotogramas de un video."""
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        print(f'  [AVISO] No se pudo abrir el video: {video_path}')
        return start_idx, 0, False

    frame_count = 0
    saved_idx = start_idx
    guardadas = 0
    img = None
    aborted = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % cada_n == 0:
                # Haar Cascade opera sobre escala de grises; detectMultiScale busca rostros en varias escalas
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                rostros = rostro.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in rostros:
                    # Recorta la región del rostro y la redimensiona a 128×128
                    img = cv.resize(frame[y:y+h, x:x+w], TAMANO_ROSTRO)
                    # Nombre con fuente (<persona>__<video>__<indice>) para que CNNcaras agrupe por video
                    ruta_salida = os.path.join(
                        output_dir,
                        f'{persona}__{fuente}__{saved_idx:06d}.jpg',
                    )
                    if cv.imwrite(ruta_salida, img):
                        saved_idx += 1
                        guardadas += 1

            if mostrar:
                cv.imshow('rostros', frame)
                if img is not None:
                    cv.imshow('cara', img)
                if cv.waitKey(1) == 27:  # ESC
                    aborted = True
                    break
    finally:
        cap.release()

    return saved_idx, guardadas, aborted


# ==============================================================================
# 3. RECORRIDO DE CARPETAS Y PROCESAMIENTO DE VIDEOS POR PERSONA
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description='Extrae rostros desde los videos .mp4 dentro de cada carpeta de datasets.'
    )
    parser.add_argument('--datasets', default=DATASETS_DIR, help='Carpeta raíz de personas')
    parser.add_argument('--cada-n', type=int, default=CADA_N_FOTOGRAMAS, help='Procesar cada N fotogramas')
    parser.add_argument('--mostrar', action='store_true', help='Mostrar ventanas de vista previa')
    args = parser.parse_args()

    rostro = cv.CascadeClassifier(CASCADE_PATH)
    if rostro.empty():
        raise FileNotFoundError(f'No se pudo cargar el clasificador: {CASCADE_PATH}')

    if not os.path.isdir(args.datasets):
        raise FileNotFoundError(f'No existe el directorio de datasets: {args.datasets}')

    total_guardadas = 0
    aborted = False

    try:
        personas = sorted(
            d for d in os.listdir(args.datasets)
            if os.path.isdir(os.path.join(args.datasets, d))
        )

        for persona in personas:
            persona_dir = os.path.join(args.datasets, persona)
            videos = sorted(
                f for f in os.listdir(persona_dir)
                if f.lower().endswith(EXTENSIONES_VIDEO)
            )
            if not videos:
                continue

            print(f'\nProcesando persona: {persona} ({len(videos)} videos)')
            next_idx = siguiente_indice(persona_dir, persona)
            guardadas_persona = 0

            for video in videos:
                video_path = os.path.join(persona_dir, video)
                fuente = re.sub(
                    r'[^A-Za-z0-9_-]+',
                    '_',
                    os.path.splitext(video)[0],
                ).strip('_') or 'video'
                next_idx, guardadas, aborted = extraer_de_video(
                    video_path=video_path,
                    output_dir=persona_dir,
                    persona=persona,
                    fuente=fuente,
                    rostro=rostro,
                    start_idx=next_idx,
                    cada_n=args.cada_n,
                    mostrar=args.mostrar,
                )
                guardadas_persona += guardadas
                print(f'  - {video}: {guardadas} rostros guardados')
                if aborted:
                    break

            total_guardadas += guardadas_persona
            print(f'Total {persona}: {guardadas_persona} rostros nuevos')
            if aborted:
                break
    finally:
        if args.mostrar:
            cv.destroyAllWindows()

    print(f'\nExtracción finalizada. Total de rostros guardados: {total_guardadas}')


if __name__ == '__main__':
    main()
