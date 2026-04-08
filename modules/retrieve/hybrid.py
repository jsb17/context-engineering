# modules/retrieve/hybrid.py: RAG Hybrid 검색 관련 함수

import re
import sys
import math
from pathlib import Path
from datetime import datetime
from collections import Counter

from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.vector_db.embeddings_hf import embed_text


def _normalize_text(
        text: str
    ) -> list[str]:
    text = re.sub(r"[^\w가-힣\s]", " ", text.lower())
    return [token for token in text.split() if token]


def _cosine_similarity(
        vec1: list[float], 
        vec2: list[float]
    ) -> float:
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def _extract_date_from_title(title: str):
    """
    파일명에서 다양한 날짜 형식 추출
    지원 형식:
    - YYYYMMDD (20220801)
    - YYYY.MM.DD (2020.03.01)
    - YYMMDD (191201)
    - YY.MM.DD (26.02.05)
    - (20.06.01) 같은 괄호 포함
    """

    if not title:
        return None

    patterns = [
        # YYYYMMDD
        (r"(20\d{6})", "%Y%m%d"),

        # YYYY.MM.DD 또는 YYYY-MM-DD
        (r"(20\d{2})[.\-](\d{2})[.\-](\d{2})", "%Y.%m.%d"),

        # YYMMDD
        (r"(\d{6})", "%y%m%d"),

        # YY.MM.DD 또는 YY-MM-DD
        (r"(\d{2})[.\-](\d{2})[.\-](\d{2})", "%y.%m.%d"),
    ]

    for pattern, date_format in patterns:
        match = re.search(pattern, title)
        if match:
            try:
                date_str = match.group(0)

                # 구분자 통일 (., - → .)
                date_str = re.sub(r"[-]", ".", date_str)

                return datetime.strptime(date_str, date_format)
            except:
                continue

    return None


def hybrid_search_documents(
        client: QdrantClient,
        collection_name: str,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:
    """
    간단한 하이브리드 검색
    - Dense score: 임베딩 코사인 유사도
    - Sparse-like score: 질의어 토큰 겹침 비율
    - 최종 점수 = 0.7 * dense + 0.3 * keyword
    """
    query_vector = embed_text(query)
    query_tokens = _normalize_text(query)

    points, _ = client.scroll(
        collection_name=collection_name,
        with_payload=True,
        with_vectors=True,
        limit=1000,
    )

    results = []
    for point in points:
        payload = point.payload or {}

        chunk_text = payload.get("text")
        doc_title = payload.get("doc_title")
        doc_date = _extract_date_from_title(doc_title)

        if not chunk_text:
            continue

        doc_vector = point.vector
        if isinstance(doc_vector, dict):
            doc_vector = doc_vector.get("default") or next(iter(doc_vector.values()), None)

        if not doc_vector:
            continue

        dense_score = _cosine_similarity(query_vector, doc_vector)
        chunk_tokens = _normalize_text(chunk_text)

        if chunk_tokens:
            chunk_counter = Counter(chunk_tokens)
            overlap = sum(chunk_counter[token] for token in query_tokens)
            keyword_score = overlap / max(len(query_tokens), 1)
        else:
            keyword_score = 0.0

        final_score = 0.7 * dense_score + 0.3 * keyword_score

        result_item = {
            "doc_title": doc_title,
            "chunk_text": chunk_text,
            "score": final_score,
        }
        
        if doc_date:
            now = datetime.now()
            days_diff = (now - doc_date).days

            # 최신일수록 높은 점수 (0~1 범위로 정규화)
            recency_score = 1 / (1 + max(days_diff, 0))
            final_score += 0.1 * recency_score

            result_item["score"] = final_score
            result_item["doc_date"] = doc_date

        results.append(result_item)

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def format_retrieved_docs(results: list[dict]) -> str:
    if not results:
        return "검색된 문서가 없습니다."

    lines = []
    for idx, item in enumerate(results, start=1):
        # lines.append(
        #     f"문서 {idx} | 파일명: {item['doc_title']} | score: {item['score']:.4f}\n"
        #     f"{item['chunk_text']}"
        # )
        if item.get("doc_date"):
            date_str = item["doc_date"].strftime("%Y-%m-%d")
            lines.append(
                f"문서 {idx} | 파일명: {item['doc_title']} | 날짜: {date_str} | score: {item['score']:.4f}\n"
                f"{item['chunk_text']}"
            )
        else:
            lines.append(
                f"문서 {idx} | 파일명: {item['doc_title']} | score: {item['score']:.4f}\n"
                f"{item['chunk_text']}"
            )
    return "\n\n".join(lines)