from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = Path("weights/best.pt")
DEFAULT_IMAGE_SOURCE = Path("data/test_images")
DEFAULT_IMAGE_RESULTS_DIR = Path("data/results/image")
DEFAULT_VIDEO_RESULTS_DIR = Path("data/results/video")


def resolve_path(raw_path: str | Path, *, must_exist: bool = False) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    cwd_candidate = Path.cwd() / path
    if not must_exist or cwd_candidate.exists():
        return cwd_candidate

    root_candidate = PROJECT_ROOT / path
    if root_candidate.exists():
        return root_candidate

    return cwd_candidate
