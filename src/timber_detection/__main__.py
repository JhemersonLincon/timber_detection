import argparse
from collections.abc import Sequence

from .core import (
    DEFAULT_BATCH,
    DEFAULT_CONF,
    DEFAULT_IMAGE_RESULTS_DIR,
    DEFAULT_IMAGE_SOURCE,
    DEFAULT_IMGSZ,
    DEFAULT_MAX_DET,
    DEFAULT_MODEL_PATH,
    DEFAULT_VIDEO_RESULTS_DIR,
    BaseDetector,
)
from .image import ImageDetector
from .video import VideoDetector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="timber_detection",
        description="Detecção, contagem e estimativa de diâmetro de toras de madeira com YOLO.",
    )
    parser.add_argument(
        "mode",
        choices=["image", "video"],
        help="Modo de execução: 'image' (imagem ou pasta de imagens) ou 'video' (arquivo de vídeo).",
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help=f"Caminho da entrada (para 'image', padrão: {DEFAULT_IMAGE_SOURCE}; obrigatório para 'video').",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help=f"Caminho para os pesos do modelo YOLO (padrão: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            f"Diretório de saída dos resultados "
            f"(padrão: {DEFAULT_IMAGE_RESULTS_DIR} para image; {DEFAULT_VIDEO_RESULTS_DIR} para video)."
        ),
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Resolução de inferência (padrão: {DEFAULT_IMGSZ}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF,
        help=f"Limiar mínimo de confiança (padrão: {DEFAULT_CONF}).",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=DEFAULT_MAX_DET,
        help=f"Número máximo de detecções por imagem/frame (padrão: {DEFAULT_MAX_DET}).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Tamanho do lote na inferência de imagens (padrão: {DEFAULT_BATCH}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    source = args.source
    if source is None:
        if args.mode == "image":
            source = DEFAULT_IMAGE_SOURCE
        else:
            parser.error("O argumento 'source' é obrigatório no modo 'video'.")

    detector: BaseDetector = (
        ImageDetector(
            model_path=args.model,
            imgsz=args.imgsz,
            conf=args.conf,
            max_det=args.max_det,
            batch=args.batch,
        )
        if args.mode == "image"
        else VideoDetector(
            model_path=args.model,
            imgsz=args.imgsz,
            conf=args.conf,
            max_det=args.max_det,
        )
    )
    detector.run(source=source, output_dir=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
