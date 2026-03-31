# modules/config.py: 전역 설정

import os

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    애플리케이션 전역 설정
     - 애플리케이션 실행 시 .env 파일을 자동으로 읽음
     - 환경변수 > .env > 기본값 순서로 적용
    """

    # ======================
    # Ollama Cloud 설정
    # ======================

    # Ollama API 서버 주소 
    OLLAMA_BASE_URL: str = "https://ollama.com"

    # Ollama API Key 
    OLLAMA_API_KEY: str 

    # 사용할 언어 모델 이름
    OLLAMA_CHAT_MODEL: str = "ministral-3:14b" 


    # ======================
    # 임베딩 모델 설정
    # ======================

    # 사용할 임베딩 모델 이름
    HF_EMBED_MODEL: str = "intfloat/multilingual-e5-small"


    # ======================
    # Qdrant 설정
    # ======================

    # Qdrant 서버 주소
    QDRANT_URL: str

    # Qdrant 컬랙션 이름
    QDRANT_COLLECTION: str = "Documents"
    

    class Config:
        # .env 파일 자동 로드
        env_file = os.path.join(
            os.path.dirname(__file__),
            "..",
            ".env"
        )
        env_file_encoding = "utf-8"


# 설정 인스턴스 (전역에서 import 해서 사용)
settings = Settings()