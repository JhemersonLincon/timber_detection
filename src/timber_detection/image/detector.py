from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

from ..core import (
    DEFAULT_IMAGE_RESULTS_DIR,
    BaseDetector,
    compute_style,
    annotate_result,
    compute_diameter_stats,
    resolve_path,
    save_distribution_plot,
)


class ImageDetector(BaseDetector):
    def run(
        self,
        source: str | Path,
        output_dir: str | Path | None = None,
    ) -> Path:
        source_path = resolve_path(source, must_exist=True)
        if not source_path.exists():
            raise FileNotFoundError(f"Caminho de imagens não encontrado: {source_path}")

        results_path = resolve_path(
            DEFAULT_IMAGE_RESULTS_DIR if output_dir is None else output_dir,
            must_exist=False,
        )
        labeled_dir = results_path / "imagens_rotuladas"
        labeled_dir.mkdir(parents=True, exist_ok=True)

        total = (
            sum(1 for item in source_path.iterdir() if item.is_file())
            if source_path.is_dir()
            else 1
        )
        results_stream = self.predict(source_path)

        records: list[dict] = []
        mean_diameters_per_image: list[float] = []
        all_diameters: list[np.ndarray] = []

        for processed, result in enumerate(results_stream, start=1):
            stats = compute_diameter_stats(result.boxes)
            original_path = Path(result.path)
            labeled_path = labeled_dir / f"{original_path.stem}.jpg"
            font_size, line_width = compute_style(result=result)
            annotated_image = annotate_result(result, stats.num_toras, font_size=font_size, line_width=line_width)
            cv.imwrite(str(labeled_path), annotated_image)

            if stats.num_toras > 0 and stats.diam_medio is not None:
                mean_diameters_per_image.append(stats.diam_medio)
                all_diameters.append(stats.diameters)

            records.append(
                {
                    "caminho_imagem": str(original_path),
                    "caminho_imagem_rotulada": str(labeled_path),
                    "num_toras": stats.num_toras,
                    "diametro_medio_px": stats.diam_medio,
                    "diametro_mediana_px": stats.diam_mediana,
                    "diametro_q1_px": stats.diam_q1,
                    "diametro_q3_px": stats.diam_q3,
                }
            )
            diam_msg = f"{stats.diam_medio:.1f} px" if stats.diam_medio is not None else "N/A"
            print(f"[{processed}/{total}] {original_path.name} | toras={stats.num_toras} | diâmetro médio={diam_msg}")

        pd.DataFrame(records).to_csv(results_path / "metrics.csv", index=False)
        save_distribution_plot(
            output_path=results_path / "distribuicao_geral.png",
            mean_diameters=mean_diameters_per_image,
            all_diameters=all_diameters,
            unit_label="Imagem",
            unit_label_plural="imagens",
        )

        print(f"\nConcluído! Resultados salvos em: {results_path}")
        return results_path
