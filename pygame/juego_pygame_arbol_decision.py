from typing import List, Sequence

from sklearn.tree import DecisionTreeClassifier

from juego_pygame_base import JuegoBase


class ModeloArbol:
    """Árbol de decisión con pesos balanceados para predecir la acción sin requerir escalado."""

    # Indica a JuegoBase que este modelo compensa el desbalanceo con class_weight="balanced"
    maneja_desbalanceo = True

    def __init__(self) -> None:
        self.clasificador: DecisionTreeClassifier | None = None

    def fit(self, X: List[List[float]], y: List[int]) -> "ModeloArbol":
        # Los árboles dividen por umbrales (feature_i <= u), por lo que NO necesitan StandardScaler:
        # - max_depth=12: limita la profundidad para evitar sobreajuste a frames exactos
        # - min_samples_leaf=2: exige al menos 2 muestras por hoja terminal
        # - class_weight="balanced": compensa que 'quieto' aparezca mucho más que otras direcciones
        clasificador = DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        )
        clasificador.fit(X, y)
        self.clasificador = clasificador
        return self

    def _exigir_entrenado(self) -> DecisionTreeClassifier:
        if self.clasificador is None:
            raise RuntimeError("El árbol de decisión todavía no está entrenado.")
        return self.clasificador

    @property
    def classes_(self) -> Sequence[int]:
        return self._exigir_entrenado().classes_

    def score(self, X: List[List[float]], y: List[int]) -> float:
        return float(self._exigir_entrenado().score(X, y))

    def predict_proba(self, X: List[List[float]]) -> Sequence[Sequence[float]]:
        # Proporción de clases en la hoja alcanzada para cada muestra
        return self._exigir_entrenado().predict_proba(X)


def main() -> None:
    JuegoBase("arbol", ModeloArbol).loop()


if __name__ == "__main__":
    main()
