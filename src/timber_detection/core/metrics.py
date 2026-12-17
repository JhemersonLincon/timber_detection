from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class DiameterStats:
    num_toras: int
    diameters: np.ndarray
    diam_medio: float | None
    diam_mediana: float | None
    diam_q1: float | None
    diam_q3: float | None


def compute_diameter_stats(boxes: Any) -> DiameterStats:
    num_toras = len(boxes) if boxes is not None else 0
    if num_toras == 0:
        return DiameterStats(
            num_toras=0,
            diameters=np.empty(0, dtype=np.float64),
            diam_medio=None,
            diam_mediana=None,
            diam_q1=None,
            diam_q3=None,
        )

    xywh = boxes.xywh.cpu().numpy()
    diameters = (xywh[:, 2] + xywh[:, 3]) / 2.0
    q1, mediana, q3 = np.percentile(diameters, [25, 50, 75])

    return DiameterStats(
        num_toras=num_toras,
        diameters=diameters,
        diam_medio=round(float(np.mean(diameters)), 2),
        diam_mediana=round(float(mediana), 2),
        diam_q1=round(float(q1), 2),
        diam_q3=round(float(q3), 2),
    )

def compute_style(result):
    h, w = result.orig_shape
    base = min(h, w)

    if len(result.boxes):
        wh = result.boxes.xywh[:, 2:].cpu().numpy()
        log_size = float(np.median(wh.min(axis=1)))  # shortest side, median
    else:
        log_size = base * 0.1

    ideal_font = min(log_size * 0.18, base * 0.025)

    return (
        int(np.clip(round(ideal_font), 8, 64)), # font size
        int(np.clip(round(min(log_size / 40, base / 200)), 1, 6)), # line width
    )

def annotate_result(
    result: Any,
    num_toras: int,
    *,
    font_size: float = 0.40,
    line_width: int = 3,
) -> np.ndarray:
    annotated_image = result.plot(
        labels=True,
        conf=True,
        font_size=font_size,
        line_width=line_width,
    )

    # cv.putText(
    #     annotated_image,
    #     f"Toras: {num_toras}",
    #     (40, 120),
    #     cv.FONT_HERSHEY_COMPLEX_SMALL,
    #     3,
    #     (255, 0, 0),
    #     2,
    # )
    return annotated_image
