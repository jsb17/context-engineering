# modules/vector_db/embeddings_hf.py: 허깅페이스 임베딩 모델 사용하여 벡터화

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config import settings


# 임베딩 모델: 서버 시작 후 1번만 로딩(캐시)
embed_model = None

def get_embed_model():
    """
    허깅페이스로부터 임베딩 모델 로드
    """
    global embed_model
    
    if embed_model is None:
        from sentence_transformers import SentenceTransformer
        embed_model = SentenceTransformer(settings.HF_EMBED_MODEL)

    return embed_model


def embed_text(
        text: str
    ) -> list[float]:
    """
    text 형태의 청크를 임베딩화 -> 벡터 리스트 반환
    """
    model = get_embed_model()
    vector = model.encode([text], normalize_embeddings=True)[0]

    return vector.tolist()