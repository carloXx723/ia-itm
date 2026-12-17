from typing import List, Sequence

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from juego_pygame_base import JuegoBase


class ModeloMLP:
    """Perceptrón Multicapa (MLP) con estandarización previa para predecir la acción del jugador."""

    def __init__(self) -> None:
        self.escalador: StandardScaler | None = None
        self.clasificador: MLPClassifier | None = None

    def fit(self, X: List[List[float]], y: List[int]) -> "ModeloMLP":
        # 1. Estandarización (media=0, desviación estándar=1) ajustada SOLO con X_train:
        #    las redes neuronales son sensibles a diferencias de escala entre features.
        escalador = StandardScaler()
        X_escalado = escalador.fit_transform(X)

        # 2. Red neuronal densa de 2 capas ocultas (32 y 16 neuronas):
        #    - activation="relu": no linealidad max(0, z) rápida y sin desvanecimiento del gradiente
        #    - solver="adam": optimizador adaptativo eficiente para entrenamiento tabular
        #    - max_iter=1000: límite de épocas antes de detenerse si no converge antes
        clasificador = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            max_iter=1000,
            random_state=42,
        )
        clasificador.fit(X_escalado, y)
        self.escalador = escalador
        self.clasificador = clasificador
        return self

    def _exigir_entrenado(self) -> tuple[StandardScaler, MLPClassifier]:
        if self.escalador is None or self.clasificador is None:
            raise RuntimeError("El MLP todavía no está entrenado.")
        return self.escalador, self.clasificador

    @property
    def classes_(self) -> Sequence[int]:
        _, clasificador = self._exigir_entrenado()
        return clasificador.classes_

    def score(self, X: List[List[float]], y: List[int]) -> float:
        # Evalúa usando el escalador entrenado (nunca hace fit sobre X_test)
        escalador, clasificador = self._exigir_entrenado()
        return float(clasificador.score(escalador.transform(X), y))

    def predict_proba(self, X: List[List[float]]) -> Sequence[Sequence[float]]:
        # Devuelve las probabilidades por clase (0..8) para el frame actual
        escalador, clasificador = self._exigir_entrenado()
        return clasificador.predict_proba(escalador.transform(X))


def main() -> None:
    JuegoBase("mlp", ModeloMLP).loop()


if __name__ == "__main__":
    main()
