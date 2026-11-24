"""首次下载 BERT：uv run python -m project2.download_model。"""

from .settings import MODEL_DIR, MODEL_ID


def download_model():
    from transformers import AutoModel

    model = AutoModel.from_pretrained(MODEL_ID, use_safetensors=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR, safe_serialization=True)
    print(f"Model saved to: {MODEL_DIR}")
    return MODEL_DIR


if __name__ == "__main__":
    download_model()
