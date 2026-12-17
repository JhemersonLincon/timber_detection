from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

from ..core import (
    DEFAULT_VIDEO_RESULTS_DIR,
    BaseDetector,
    annotate_result,
    compute_diameter_stats,
    resolve_path,
    save_distribution_plot,
)


def _read_video_metadata(video_path: Path) -> tuple[float, int, int, int]:
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")
    try:
        fps = float(cap.get(cv.CAP_PROP_FPS))
        width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if fps <= 0:
        fps = 30.0
    return fps, width, height, total_frames


class VideoDetector(BaseDetector):
    def run(
        self,
        source: str | Path,
        output_dir: str | Path | None = None,
    ) -> Path:
        video_path = resolve_path(source, must_exist=True)
        if not video_path.is_file():
            raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {video_path}")

        results_path = resolve_path(
            DEFAULT_VIDEO_RESULTS_DIR if output_dir is None else output_dir,
            must_exist=False,
        )
        results_path.mkdir(parents=True, exist_ok=True)
        output_video_path = results_path / f"{video_path.stem}_rotulado.mp4"

        fps, width, height, total_frames = _read_video_metadata(video_path)
        results_stream = self.predict(video_path, batch=1)

        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        writer = cv.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

        records: list[dict] = []
        mean_diameters_per_frame: list[float] = []
        all_diameters: list[np.ndarray] = []

        try:
            for frame_idx, result in enumerate(results_stream, start=1):
                stats = compute_diameter_stats(result.boxes)
                annotated_frame = annotate_result(result, stats.num_toras)
                writer.write(annotated_frame)

                if stats.num_toras > 0 and stats.diam_medio is not None:
                    mean_diameters_per_frame.append(stats.diam_medio)
                    all_diameters.append(stats.diameters)

                records.append(
                    {
                        "frame": frame_idx,
                        "num_toras": stats.num_toras,
                        "diametro_medio_px": stats.diam_medio,
                        "diametro_mediana_px": stats.diam_mediana,
                        "diametro_q1_px": stats.diam_q1,
                        "diametro_q3_px": stats.diam_q3,
                    }
                )
                total_label = str(total_frames) if total_frames > 0 else "?"
                diam_msg = f"{stats.diam_medio:.1f} px" if stats.diam_medio is not None else "N/A"
                print(f"[{frame_idx}/{total_label}] {video_path.name} | toras={stats.num_toras} | diâmetro médio={diam_msg}")
        finally:
            writer.release()

        pd.DataFrame(records).to_csv(results_path / "metrics.csv", index=False)
        save_distribution_plot(
            output_path=results_path / "distribuicao_geral.png",
            mean_diameters=mean_diameters_per_frame,
            all_diameters=all_diameters,
            unit_label="Frame",
            unit_label_plural="frames",
        )

        print(f"\nConcluído! Vídeo e métricas salvos em: {results_path}")
        return results_path
