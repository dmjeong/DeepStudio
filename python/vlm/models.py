"""The two image-language backbones supported by the desktop review worker."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ReviewModel:
    title: str
    repository: str
    revision: str
    architecture: str
    text_width: int
    text_layers: int
    budgets: tuple[int, ...]
    default_budget: int


DEFAULT_MODEL_KEY = "gemma-4-e4b"
MODELS = {
    DEFAULT_MODEL_KEY: ReviewModel("Gemma 4 E4B Instruct", "google/gemma-4-E4B-it",
        "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "gemma4", 2560, 42,
        (70, 140, 280, 560), 280),
    "ministral-3-3b": ReviewModel("Ministral 3 3B Instruct", "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        "ef287ce8b4b5f858eaf679e9d6402265beb8624f", "mistral3", 3072, 26,
        (256, 384, 512, 768), 512),
}


def read_adapter(folder, model_key):
    try:
        meta = json.loads((Path(folder) / "review.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("학습 결과 폴더의 review.json을 읽을 수 없습니다.") from exc
    if not isinstance(meta, dict) or meta.get("schema") != 2 or meta.get("model_key") not in MODELS:
        raise ValueError("이전 버전 또는 지원하지 않는 어댑터입니다. 선택한 모델로 새로 학습하세요.")
    if meta["model_key"] != model_key:
        raise ValueError(f"이 어댑터는 {MODELS[meta['model_key']].title}용입니다. VLM 모델 선택을 확인하세요.")
    if meta.get("revision") != MODELS[model_key].revision:
        raise ValueError("어댑터가 요구하는 원본 모델 버전이 다릅니다.")
    return meta
