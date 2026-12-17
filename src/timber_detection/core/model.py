from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator

from ultralytics import YOLO

from .paths import DEFAULT_MODEL_PATH, resolve_path

DEFAULT_IMGSZ = 640
DEFAULT_CONF = 0.4
DEFAULT_MAX_DET = 1680
DEFAULT_BATCH = 4


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> YOLO:
    model_file = resolve_path(model_path, must_exist=True)
    if not model_file.exists():
        raise FileNotFoundError(f"Arquivo de pesos não encontrado: {model_file}")
    return YOLO(str(model_file))


class BaseDetector(ABC):
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        *,
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = DEFAULT_CONF,
        max_det: int = DEFAULT_MAX_DET,
        batch: int = DEFAULT_BATCH,
    ) -> None:
        self.model_path = resolve_path(model_path, must_exist=True)
        self.imgsz = imgsz
        self.conf = conf
        self.max_det = max_det
        self.batch = batch
        self._model: YOLO | None = None

    @property
    def model(self) -> YOLO:
        if self._model is None:
            self._model = load_model(self.model_path)
        return self._model

    def predict(self, source: str | Path, *, batch: int | None = None) -> Iterator[Any]:
        source_path = resolve_path(source, must_exist=True)
        if not source_path.exists():
            raise FileNotFoundError(f"Caminho de entrada não encontrado: {source_path}")

        return self.model.predict(
            source=str(source_path),
            imgsz=self.imgsz,
            conf=self.conf,
            max_det=self.max_det,
            stream=True,
            verbose=False,
            batch=self.batch if batch is None else batch,
        )

    @abstractmethod
    def run(self, source: str | Path, output_dir: str | Path | None = None) -> Path:
        """Executa o pipeline de detecção sobre a fonte informada."""
