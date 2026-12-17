import os
import csv
import random
from math import hypot
from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol, Sequence, Tuple

import pygame
from sklearn.model_selection import train_test_split

# Opcional: para graficar los datos en 2D y 3D
import matplotlib
# Configuramos backend para ventanas interactivas (TkAgg funciona en la mayoría de sistemas)
try:
    matplotlib.use("TkAgg")
except Exception:
    try:
        matplotlib.use("Qt5Agg")
    except Exception:
        pass  # Usa el backend por defecto
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401, necesario para activar 3D en matplotlib

# Activamos modo interactivo para que las ventanas no bloqueen el juego
plt.ion()


# Ventana base y factor de escala
BASE_W, BASE_H = 1080, 720
WINDOW_FRACTION = 0.97
EXTRA_SCALE = 1.1


class Clasificador(Protocol):
    classes_: Sequence[int]

    def fit(self, X: List[List[float]], y: List[int]) -> object: ...

    def score(self, X: List[List[float]], y: List[int]) -> float: ...

    def predict_proba(self, X: List[List[float]]) -> Sequence[Sequence[float]]: ...


@dataclass
class Sample:
    """Representa 1 frame grabado: 10 features del entorno + 1 etiqueta de acción (0..8)."""

    jugador_x: float
    jugador_y: float
    perseguidor_dx: float
    perseguidor_dy: float
    obstaculo_1_dx: float
    obstaculo_1_dy: float
    obstaculo_1_vx: float
    obstaculo_2_dx: float
    obstaculo_2_dy: float
    obstaculo_2_vx: float
    accion: int

    def features(self) -> List[float]:
        """Devuelve el vector de 10 características numéricas en el orden esperado por el modelo."""
        return [
            self.jugador_x,
            self.jugador_y,
            self.perseguidor_dx,
            self.perseguidor_dy,
            self.obstaculo_1_dx,
            self.obstaculo_1_dy,
            self.obstaculo_1_vx,
            self.obstaculo_2_dx,
            self.obstaculo_2_dy,
            self.obstaculo_2_vx,
        ]


class JuegoBase:
    # Mapeo de las 9 clases de salida: id -> (dx, dy, nombre legible)
    ACCIONES = {
        0: (0, 0, "quieto"),
        1: (0, -1, "arriba"),
        2: (1, -1, "arriba-derecha"),
        3: (1, 0, "derecha"),
        4: (1, 1, "abajo-derecha"),
        5: (0, 1, "abajo"),
        6: (-1, 1, "abajo-izquierda"),
        7: (-1, 0, "izquierda"),
        8: (-1, -1, "arriba-izquierda"),
    }

    def __init__(
        self,
        tipo_modelo: str,
        crear_clasificador: Callable[[], Clasificador],
    ) -> None:
        if tipo_modelo not in ("mlp", "arbol"):
            raise ValueError("tipo_modelo debe ser 'mlp' o 'arbol'.")
        self.tipo_modelo = tipo_modelo
        self.nombre_modelo = "MLP" if tipo_modelo == "mlp" else "Árbol de decisión"
        self.crear_clasificador = crear_clasificador
        pygame.init()

        # Ventana fija (sin redimensionamiento automático) para evitar
        # problemas en pantallas muy grandes / 2K / 4K.
        self._flags = 0
        self._fullscreen = False

        # Tamaño fijo de ventana
        start_w = BASE_W
        start_h = BASE_H
        self.pantalla = pygame.display.set_mode((start_w, start_h), self._flags)
        pygame.display.set_caption(f"Juego de movimiento - {self.nombre_modelo}")

        # Colores
        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)

        # Estado global
        self.corriendo = True
        self.modo_auto = False

        # Datos / modelo
        self.datos_modelo: List[Sample] = []
        self.modelo: Optional[Clasificador] = None
        self.modelo_entrenado = False
        # Debug / info del modelo en tiempo real
        self.ultima_confianza: Optional[float] = None
        self.ultima_accion = 0
        self.posiciones_entrenamiento: List[Tuple[float, float]] = []
        self.colisiones = 0
        self._colision_activa = False

        # Geometría / física (se rellenan en _apply_resolution)
        self.w, self.h = start_w, start_h
        self.scale = 1.0
        self.margin = 50
        self.ground_y = self.h - 100
        self.player_size = (32, 48)
        self.bullet_size = (24, 24)
        self.ship_size = (64, 64)
        # Velocidad de desplazamiento del fondo
        self.fondo_speed = 3

        self.current_frame = 0
        self.frame_speed = 10
        self.frame_count = 0
        self.velocidad_jugador = 5.0

        self.velocidad_perseguidor = 2.2
        self.velocidades_obstaculos = [8.0, -11.0]
        self.perseguidor_x = float(start_w - 100)
        self.perseguidor_y = float(self.ground_y + 10)
        self.fondo_x1 = 0
        self.fondo_x2 = start_w

        self._apply_resolution(start_w, start_h, reset_positions=True)
        self._reset_estado_juego()

    # ----------------- resolución / assets -----------------
    def _apply_resolution(self, w: int, h: int, reset_positions: bool) -> None:
        self.w, self.h = int(w), int(h)

        self.scale = min(self.w / BASE_W, self.h / BASE_H) * EXTRA_SCALE
        self.scale = max(1.0, self.scale)

        self.margin = int(50 * self.scale)
        ground_offset = int(100 * self.scale)
        self.ground_y = self.h - ground_offset

        self.player_size = (int(32 * self.scale), int(48 * self.scale))
        self.bullet_size = (int(24 * self.scale), int(24 * self.scale))
        self.ship_size = (int(64 * self.scale), int(64 * self.scale))
        self.fondo_speed = max(1, int(2 * self.scale))

        self.velocidad_jugador = 5.0 * self.scale
        self.velocidad_perseguidor = 2.2 * self.scale
        self.velocidades_obstaculos = [8.0 * self.scale, -11.0 * self.scale]

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))

        self._cargar_assets()

        if reset_positions or not hasattr(self, "jugador"):
            self.jugador = pygame.Rect(
                (self.w - self.player_size[0]) // 2,
                (self.h - self.player_size[1]) // 2,
                self.player_size[0],
                self.player_size[1],
            )
            self.perseguidor = pygame.Rect(
                self.w - self.margin,
                self.ground_y + int(10 * self.scale),
                self.bullet_size[0],
                self.bullet_size[1],
            )
            self.obstaculos = [
                pygame.Rect(
                    self.w // 4,
                    self.h // 3,
                    self.bullet_size[0],
                    self.bullet_size[1],
                ),
                pygame.Rect(
                    (self.w * 3) // 4,
                    (self.h * 2) // 3,
                    self.bullet_size[0],
                    self.bullet_size[1],
                ),
            ]
            self.nave = pygame.Rect(
                self.w - int(100 * self.scale),
                self.ground_y,
                self.ship_size[0],
                self.ship_size[1],
            )

    def _cargar_assets(self) -> None:
        def safe_load(path: str, size: Tuple[int, int], fallback_color=(200, 200, 200, 255)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except Exception:
                surf = pygame.Surface(size, pygame.SRCALPHA)
                surf.fill(fallback_color)
                return surf

        base = os.path.dirname(__file__)
        self.jugador_frames = [
            safe_load(os.path.join(base, "assets/sprites/mono_frame_1.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_2.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_3.png"), self.player_size),
            safe_load(os.path.join(base, "assets/sprites/mono_frame_4.png"), self.player_size),
        ]
        self.bala_img = safe_load(
            os.path.join(base, "assets/sprites/purple_ball.png"),
            self.bullet_size,
            (160, 120, 255, 255),
        )
        self.fondo_img = safe_load(
            os.path.join(base, "assets/game/fondo2.png"),
            (self.w, self.h),
            (40, 40, 40, 255),
        )
        self.nave_img = safe_load(
            os.path.join(base, "assets/game/ufo.png"),
            self.ship_size,
            (140, 255, 200, 255),
        )

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            w = info.current_w or self.w
            h = info.current_h or self.h
            self.pantalla = pygame.display.set_mode((w, h), pygame.FULLSCREEN)
            self._apply_resolution(w, h, reset_positions=True)
        else:
            # Volver a ventana fija BASE_W x BASE_H
            self.pantalla = pygame.display.set_mode((BASE_W, BASE_H), self._flags)
            self._apply_resolution(BASE_W, BASE_H, reset_positions=True)
        self._reset_estado_juego()

    # ----------------- estado juego / modelo -----------------
    def _reset_estado_juego(self) -> None:
        self.jugador.center = (self.w // 2, self.h // 2)
        self.perseguidor_x = float(self.w - self.margin - self.bullet_size[0])
        self.perseguidor_y = float(self.h // 2)
        self.perseguidor.topleft = (round(self.perseguidor_x), round(self.perseguidor_y))
        self.obstaculos[0].topleft = (self.w // 4, self.h // 3)
        self.obstaculos[1].topleft = ((self.w * 3) // 4, (self.h * 2) // 3)
        self.velocidades_obstaculos = [8.0 * self.scale, -11.0 * self.scale]
        self.fondo_x1 = 0
        self.fondo_x2 = self.w
        self.colisiones = 0
        self._colision_activa = False

    def _reset_modelo(self) -> None:
        self.modelo = None
        self.modelo_entrenado = False
        self.posiciones_entrenamiento.clear()

    # ----------------- export / gráficas -----------------

    def exportar_datos_csv(self) -> str:
        """
        Exporta el contenido de self.datos_modelo a un CSV sencillo.
        Devuelve un mensaje con la ruta del archivo o el motivo del fallo.
        """
        if not self.datos_modelo:
            return "No hay datos para exportar."

        base = os.path.dirname(__file__)
        nombre_csv = f"datos_{self.tipo_modelo}.csv"
        ruta = os.path.join(base, nombre_csv)

        try:
            with open(ruta, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "jugador_x",
                        "jugador_y",
                        "perseguidor_dx",
                        "perseguidor_dy",
                        "obstaculo_1_dx",
                        "obstaculo_1_dy",
                        "obstaculo_1_vx",
                        "obstaculo_2_dx",
                        "obstaculo_2_dy",
                        "obstaculo_2_vx",
                        "accion",
                    ]
                )
                for s in self.datos_modelo:
                    writer.writerow([*s.features(), s.accion])
        except Exception as e:
            return f"Error al guardar CSV: {e}"

        return f"CSV guardado en {nombre_csv} ({len(self.datos_modelo)} filas)."

    def graficar_datos_2d(self) -> str:
        if not self.datos_modelo:
            return "No hay datos para graficar."

        xs = [s.jugador_x for s in self.datos_modelo]
        ys = [s.jugador_y for s in self.datos_modelo]
        cs = [s.accion for s in self.datos_modelo]
        fig_num = plt.figure("Posiciones de entrenamiento", figsize=(8, 6)).number
        plt.figure(fig_num)
        plt.clf()

        ax = plt.gca()
        ax.scatter(xs, ys, c=cs, cmap="tab10", alpha=0.6, edgecolors="k", s=20)
        ax.set_xlabel("Posición horizontal normalizada")
        ax.set_ylabel("Posición vertical normalizada")
        ax.set_title("Posiciones enseñadas (color = acción)")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show(block=False)
        plt.draw()
        return "Mostrando posiciones de entrenamiento."

    def graficar_datos_3d(self) -> str:
        if not self.datos_modelo:
            return "No hay datos para graficar."

        xs = [s.jugador_x for s in self.datos_modelo]
        ys = [s.jugador_y for s in self.datos_modelo]
        zs = list(range(len(self.datos_modelo)))
        cs = [s.accion for s in self.datos_modelo]
        fig = plt.figure("Trayectoria de entrenamiento - 3D", figsize=(8, 6))
        plt.clf()
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(xs, ys, zs, c=cs, cmap="tab10", alpha=0.6, s=20)
        ax.set_xlabel("X normalizada")
        ax.set_ylabel("Y normalizada")
        ax.set_zlabel("Frame grabado")
        ax.set_title("Trayectoria enseñada (color = acción)")
        plt.tight_layout()
        plt.show(block=False)
        plt.draw()
        return "Mostrando trayectoria de entrenamiento."

    # ----------------- movimiento y pelotas (extracción de 10 features) -----------------
    def _obtener_features(self) -> List[float]:
        """Extrae las 10 variables normalizadas del estado actual para entrenar o predecir."""
        obstaculo_1, obstaculo_2 = self.obstaculos
        return [
            # Posición absoluta normalizada en [0, 1] del jugador dentro del área jugable
            self.jugador.x / max(1, self.w - self.jugador.width),
            self.jugador.y / max(1, self.h - self.jugador.height),
            # Distancia relativa normalizada al perseguidor (qué tan cerca y desde qué dirección viene)
            (self.perseguidor.centerx - self.jugador.centerx) / self.w,
            (self.perseguidor.centery - self.jugador.centery) / self.h,
            # Distancia relativa y velocidad horizontal normalizada de los dos obstáculos rebotantes
            (obstaculo_1.centerx - self.jugador.centerx) / self.w,
            (obstaculo_1.centery - self.jugador.centery) / self.h,
            self.velocidades_obstaculos[0] / (12 * self.scale),
            (obstaculo_2.centerx - self.jugador.centerx) / self.w,
            (obstaculo_2.centery - self.jugador.centery) / self.h,
            self.velocidades_obstaculos[1] / (12 * self.scale),
        ]

    def _actualizar_pelotas(self) -> None:
        dx = self.jugador.centerx - self.perseguidor.centerx
        dy = self.jugador.centery - self.perseguidor.centery
        distancia = hypot(dx, dy)
        if distancia:
            self.perseguidor_x += self.velocidad_perseguidor * dx / distancia
            self.perseguidor_y += self.velocidad_perseguidor * dy / distancia
            self.perseguidor.topleft = (
                round(self.perseguidor_x),
                round(self.perseguidor_y),
            )

        for indice, (obstaculo, velocidad) in enumerate(
            zip(self.obstaculos, self.velocidades_obstaculos)
        ):
            obstaculo.x += round(velocidad)
            if obstaculo.left <= 0 or obstaculo.right >= self.w:
                obstaculo.clamp_ip(self.pantalla.get_rect())
                self.velocidades_obstaculos[indice] *= -1

    def _accion_teclado(self) -> int:
        keys = pygame.key.get_pressed()
        dx = int(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - int(
            keys[pygame.K_LEFT] or keys[pygame.K_a]
        )
        dy = int(keys[pygame.K_DOWN] or keys[pygame.K_s]) - int(
            keys[pygame.K_UP] or keys[pygame.K_w]
        )
        for accion, (accion_x, accion_y, _) in self.ACCIONES.items():
            if (dx, dy) == (accion_x, accion_y):
                return accion
        return 0

    def _mover_jugador(self, accion: int) -> None:
        dx, dy, _ = self.ACCIONES[accion]
        self.jugador.x += round(dx * self.velocidad_jugador)
        self.jugador.y += round(dy * self.velocidad_jugador)
        self.jugador.clamp_ip(self.pantalla.get_rect())

    # ----------------- datos / ML (entrenamiento e inferencia automática) -----------------
    def registrar_decision_manual(self, accion: int) -> None:
        # Las features se capturan ANTES de mover al jugador en este frame (par estado -> acción)
        features = self._obtener_features()
        self.datos_modelo.append(Sample(*features, accion))

    def entrenar_modelo(self) -> Tuple[bool, str]:
        if len(self.datos_modelo) < 80:
            return False, "Necesitas al menos 80 frames grabados en modo MANUAL."

        # Filtra acciones accidentales (< 5 frames) para que stratify no falle y no entren ruidos
        conteos_brutos = {
            accion: sum(1 for s in self.datos_modelo if s.accion == accion)
            for accion in {s.accion for s in self.datos_modelo}
        }
        acciones_descartadas = {
            accion for accion, total in conteos_brutos.items() if total < 5
        }
        samples = [
            s for s in self.datos_modelo if s.accion not in acciones_descartadas
        ]
        if len(samples) < 80:
            return (
                False,
                "Tras descartar acciones de < 5 frames quedan menos de 80 muestras.",
            )

        X = [s.features() for s in samples]
        y = [s.accion for s in samples]
        # Partición estratificada 80% train / 20% test para evaluar generalización
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf = self.crear_clasificador()
        # Si el modelo no maneja desbalanceo por sí solo (MLP), sobremuestrea SOLO X_train
        if not getattr(clf, "maneja_desbalanceo", False):
            indices_por_accion = {
                accion: [i for i, etiqueta in enumerate(y_train) if etiqueta == accion]
                for accion in set(y_train)
            }
            objetivo_por_accion = max(
                len(indices) for indices in indices_por_accion.values()
            )
            rng = random.Random(42)
            indices_balanceados = []
            for indices in indices_por_accion.values():
                if len(indices) >= objetivo_por_accion:
                    indices_balanceados.extend(indices)
                else:
                    repeticiones, resto = divmod(objetivo_por_accion, len(indices))
                    indices_balanceados.extend(
                        indices * repeticiones + rng.sample(indices, resto)
                    )
            rng.shuffle(indices_balanceados)
            X_train = [X_train[i] for i in indices_balanceados]
            y_train = [y_train[i] for i in indices_balanceados]
        clf.fit(X_train, y_train)
        acc = clf.score(X_test, y_test)
        self._reset_modelo()
        self.modelo = clf
        self.modelo_entrenado = True
        # Guarda las posiciones enseñadas para restringir el modo automático cerca de la ruta demostrada
        self.posiciones_entrenamiento = list(
            {(sample.jugador_x, sample.jugador_y) for sample in samples}
        )
        nombre = "MLP" if self.tipo_modelo == "mlp" else "Árbol de decisión"
        nota_filtro = ""
        if acciones_descartadas:
            descartadas = len(self.datos_modelo) - len(samples)
            nota_filtro = f" (ignorados {descartadas} frames < 5 por acción)"
        return True, f"{nombre} entrenado. Accuracy test ≈ {acc:.3f}{nota_filtro}"

    def _siguiente_paso_ensenado(self, accion: int, x: float, y: float) -> bool:
        if not self.posiciones_entrenamiento:
            return False
        dx, dy, _ = self.ACCIONES[accion]
        x_siguiente = x + dx * self.velocidad_jugador / max(
            1, self.w - self.jugador.width
        )
        y_siguiente = y + dy * self.velocidad_jugador / max(
            1, self.h - self.jugador.height
        )
        x_siguiente = max(0.0, min(1.0, x_siguiente))
        y_siguiente = max(0.0, min(1.0, y_siguiente))
        tolerancia = 3 * self.velocidad_jugador
        return min(
            hypot(
                (x_siguiente - px) * max(1, self.w - self.jugador.width),
                (y_siguiente - py) * max(1, self.h - self.jugador.height),
            )
            for px, py in self.posiciones_entrenamiento
        ) <= tolerancia

    def decision_automatica(self) -> int:
        """Elige la acción automática combinando probabilidades del modelo y cercanía a la ruta enseñada."""
        if not self.modelo_entrenado or self.modelo is None:
            return 0
        X = [self._obtener_features()]
        clases = list(self.modelo.classes_)
        probabilidades = self.modelo.predict_proba(X)[0]

        # Bono de inercia (+0.08) para sostener movimientos continuos y evitar oscilaciones
        def puntuacion(indice: int) -> float:
            prob = float(probabilidades[indice])
            if (
                prob > 0.0
                and self.ultima_accion != 0
                and int(clases[indice]) == self.ultima_accion
            ):
                return prob + 0.08
            return prob

        orden = sorted(
            range(len(clases)),
            key=puntuacion,
            reverse=True,
        )

        # Selecciona la acción más probable cuyo siguiente paso quede dentro de la zona enseñada
        x, y = self._obtener_features()[:2]
        for indice in orden:
            if probabilidades[indice] <= 0.0:
                break
            accion = int(clases[indice])
            if accion in self.ACCIONES and self._siguiente_paso_ensenado(accion, x, y):
                self.ultima_accion = accion
                self.ultima_confianza = float(probabilidades[indice])
                return accion

        # Si el modelo da probabilidad 0.0 al resto de clases (p. ej. árbol de decisión),
        # buscamos un movimiento válido alineado con la dirección más probable en lugar de congelar en 0.
        accion_principal = int(clases[orden[0]])
        confianza_principal = float(probabilidades[orden[0]])
        if accion_principal in self.ACCIONES and accion_principal != 0:
            dx_p, dy_p, _ = self.ACCIONES[accion_principal]
            mejor_accion = None
            mejor_alineacion = float("-inf")
            for accion, (dx, dy, _) in self.ACCIONES.items():
                if accion == 0 or not self._siguiente_paso_ensenado(accion, x, y):
                    continue
                alineacion = (dx * dx_p + dy * dy_p) / hypot(dx, dy)
                if alineacion > mejor_alineacion:
                    mejor_alineacion = alineacion
                    mejor_accion = accion
            if mejor_accion is not None:
                self.ultima_accion = mejor_accion
                self.ultima_confianza = confianza_principal
                return mejor_accion

        self.ultima_accion = 0
        self.ultima_confianza = 0.0
        return 0

    # ----------------- menú -----------------
    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        titulo = self.fuente.render("MENÚ", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(60 * self.scale)))

        opciones = [
            "M - Manual (reinicia dataset y modelo)",
            "R - Reanudar manual (añade muestras sin borrar)",
            f"A - Auto ({self.nombre_modelo}; requiere entrenar)",
            f"T - Entrenar {self.nombre_modelo}",
            "C - Exportar datos a CSV",
            "G - Graficar posiciones enseñadas",
            "F - Fullscreen (toggle)",
            "Q - Salir",
        ]
        x0 = int(80 * self.scale)
        y = int(140 * self.scale)
        line_h = self.fuente.get_linesize()
        pad = max(6, int(6 * self.scale))
        for op in opciones:
            t = self.fuente.render(op, True, self.BLANCO)
            self.pantalla.blit(t, (x0, y))
            y += line_h + pad

        y += int(8 * self.scale)
        estado = self.fuente_chica.render(
            f"Muestras grabadas: {len(self.datos_modelo)} | Modelo entrenado: {'sí' if self.modelo_entrenado else 'no'}",
            True,
            self.GRIS,
        )
        self.pantalla.blit(estado, (x0, y))
        y += self.fuente_chica.get_linesize()

        if msg:
            mm = self.fuente_chica.render(msg, True, self.AMARILLO)
            self.pantalla.blit(mm, (x0, y + int(12 * self.scale)))

        pygame.display.flip()

    def mostrar_menu(self) -> None:
        msg = ""
        esperando = True
        while esperando and self.corriendo:
            self._dibujar_menu(msg)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                    break
                # Ya no reaccionamos a cambios de tamaño de ventana,
                # la ventana es fija.
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
                        self.modo_auto = False
                        self.datos_modelo.clear()
                        self._reset_modelo()
                        self._reset_estado_juego()
                        esperando = False
                        break
                    if e.key == pygame.K_r:
                        self.modo_auto = False
                        self._reset_modelo()
                        self._reset_estado_juego()
                        esperando = False
                        break
                    if e.key == pygame.K_a:
                        if not self.modelo_entrenado:
                            msg = "Primero reúne datos en MANUAL y entrena (T)."
                        else:
                            self.modo_auto = True
                            self._reset_estado_juego()
                            esperando = False
                            break
                    if e.key == pygame.K_t:
                        ok, info = self.entrenar_modelo()
                        msg = info if ok else f"Error: {info}"
                    if e.key == pygame.K_c:
                        msg = self.exportar_datos_csv()
                    if e.key == pygame.K_g:
                        msg = self.graficar_datos_2d()
                    if e.key == pygame.K_f:
                        self._toggle_fullscreen()
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False
                        return

    # ----------------- render / loop -----------------
    def _update_frame(self) -> None:
        self.fondo_x1 -= self.fondo_speed
        self.fondo_x2 -= self.fondo_speed
        if self.fondo_x1 <= -self.w:
            self.fondo_x1 = self.w
        if self.fondo_x2 <= -self.w:
            self.fondo_x2 = self.w
        self.pantalla.blit(self.fondo_img, (self.fondo_x1, 0))
        self.pantalla.blit(self.fondo_img, (self.fondo_x2, 0))

        self.frame_count += 1
        if self.frame_count >= self.frame_speed:
            self.current_frame = (self.current_frame + 1) % len(self.jugador_frames)
            self.frame_count = 0

        self.pantalla.blit(self.jugador_frames[self.current_frame], (self.jugador.x, self.jugador.y))
        self._actualizar_pelotas()
        self.pantalla.blit(self.bala_img, self.perseguidor)
        for obstaculo in self.obstaculos:
            self.pantalla.blit(self.bala_img, obstaculo)

        colision_actual = self.jugador.colliderect(self.perseguidor) or any(
            self.jugador.colliderect(obstaculo) for obstaculo in self.obstaculos
        )
        if colision_actual and not self._colision_activa:
            self.colisiones += 1
        self._colision_activa = colision_actual

        if self.modo_auto:
            accion = self.ACCIONES[self.ultima_accion][2]
            texto_estado = (
                f"{self.nombre_modelo}: "
                f"{accion} ({self.ultima_confianza or 0:.2f}) | "
                f"Colisiones: {self.colisiones}"
            )
            color_estado = self.AMARILLO
        else:
            texto_estado = f"MANUAL | Colisiones: {self.colisiones}"
            color_estado = self.BLANCO
        txt = self.fuente_chica.render(texto_estado, True, color_estado)
        self.pantalla.blit(txt, (10, 10))

    def loop(self) -> None:
        reloj = pygame.time.Clock()
        self.mostrar_menu()

        while self.corriendo:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                # La ventana es de tamaño fijo: ignoramos eventos VIDEORESIZE.
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_q:
                        self.corriendo = False
                    elif e.key in (pygame.K_ESCAPE, pygame.K_p):
                        self.mostrar_menu()
                    elif e.key == pygame.K_f:
                        self._toggle_fullscreen()

            if not self.corriendo:
                break

            if self.modo_auto:
                accion = self.decision_automatica()
            else:
                accion = self._accion_teclado()
                self.registrar_decision_manual(accion)

            self._mover_jugador(accion)
            self._update_frame()
            pygame.display.flip()
            # Aumentamos FPS para que todo el juego se sienta más rápido.
            reloj.tick(45)

        pygame.quit()



