# modules/language_model/ollama.py: 언어 모델 답변 생성(Ollama API 사용)

import sys
import json
import requests
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config import settings


def _auth_headers() -> dict:
    """
    Ollama API 요청에 필요한 인증 헤더(Content-Type + API Key)를 생성
    """
    h = {"Content-Type": "application/json"}
    if settings.OLLAMA_API_KEY:
        h["Authorization"] = f"Bearer {settings.OLLAMA_API_KEY}"
    return h


def ollama_chat_stream(
        prompt: str, 
        model: str | None = None,
    ) -> Iterator[str]:
    """
    Ollama Cloud API 사용하여 답변 생성 및 스트리밍 방식으로 반환
    """
    url = f"{settings.OLLAMA_BASE_URL}/api/generate"
    model = model or settings.OLLAMA_CHAT_MODEL
    print(f"[ollama_chat_stream()] generate model={model} url={url}", flush=True)

    with requests.post(
        url,
        headers = _auth_headers(),
        json = {
            "model": model, 
            "prompt": prompt, 
            "stream": True,
            "options": { 
                "temperature": 0,
                "top_p": 1,
                "top_k": 40,
                "repeat_penalty": 1.0,
                "seed": 42
            }
        },
        stream = True,
        timeout = 300,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            obj = json.loads(line)
            delta = obj.get("response", "")
            if delta:
                yield delta
            if obj.get("done", False):
                break


def ollama_list_models() -> list[str]:
    """
    Ollama Cloud API에서 사용 가능한 모델 목록 반환
    """
    url = f"{settings.OLLAMA_BASE_URL}/api/tags"

    with requests.get(
        url,
        headers = _auth_headers(),
        timeout = 60,
    ) as r:
        r.raise_for_status()
        data = r.json()

    models = [
        model["name"]
        for model in data.get("models", [])
    ]
    return sorted(models)