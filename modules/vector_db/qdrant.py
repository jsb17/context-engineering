# modules/vector_db/qdrant.py: Qdrant VDB 관련 저장/삭제/조회 함수

import sys
import zlib
from pathlib import Path
from datetime import datetime

from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams, PointStruct

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config import settings


qdrant_client = None

def get_qdrant_client() -> QdrantClient:
    """
    Qdrant에 요청을 보내기 위한 객체(QdrantClient)를 반환
    """
    global qdrant_client

    if qdrant_client is None:
        qdrant_client = QdrantClient(url=settings.QDRANT_URL)

    return qdrant_client


def ensure_qdrant_collection(
        client: QdrantClient,
        collection_name: str,
        vector_size: int,
    ):
    """
    Qdrant Collection이 없을 경우 새로 생성
     - vector_size = 사용 중인 임베딩 모델의 dimension(해당 모델이 반환한 vector 길이)
     - distance = 임베딩 유사도 검색 시 COSINE 기반 거리 계산
    """
    # 컬렉션 존재 여부 확인
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        # 컬렉션 생성
        client.create_collection(
            collection_name = collection_name,
            vectors_config = VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        # payload index 생성
        for field in ["doc_id", "doc_title", "chunk_idx", "text", "created_at"]:
            client.create_payload_index(
                collection_name = collection_name,
                field_name = field,
                field_schema = "keyword",
            )


def upsert_vectors_to_qdrant(
        client: QdrantClient, 
        collection_name: str,
        point_id: str, 
        dense_vec: list[float], 
        payload: dict
    ):
    """
    만들어진 벡터(dense_vec)를 VDB에 Upsert
    """
    payload = {**payload}

    client.upsert(
        collection_name = collection_name,
        points=[
            PointStruct(
                id = point_id,  # 보통 UUID 문자열 추천
                vector = dense_vec,
                payload = payload
            )
        ]
    )


def qdrant_indexing_pipeline(
        client: QdrantClient,
        collection_name: str,
        file_name: str,
        vector_size: int,
        chunks: list[str],
        emb_vectors: list[float],
    ):
    """
    벡터화 된 문서를 Qdrant에 저장/인덱싱(검색 구조 생성)
     - 1개의 문서당 1번 호출
    """
    # Qdrant 컬렉션 존재 여부 확인/생성
    ensure_qdrant_collection(
        client = client,
        collection_name = collection_name,
        vector_size = vector_size
    )

    # Qdrant 컬렉션에 벡터 저장
    doc_id = zlib.crc32(file_name.encode("utf-8"))  # 0 ~ 2^32-1

    for i, emb_v in enumerate(emb_vectors):
        upsert_vectors_to_qdrant(
            client = client, 
            collection_name = collection_name,
            point_id = doc_id * 10000 + i,  # doc당 최대 100000 chunk까지 저장 가능
            dense_vec = emb_v, 
            payload = {
                "doc_id": doc_id,
                "doc_title": file_name,
                "chunk_idx": i,
                "text": chunks[i],
                "created_at": datetime.now(),
            }
        )
    print(f"[qdrant_indexing_pipeline()] total upsert points={i+1}", flush=True)
    

def list_indexed_files(
        client: QdrantClient,
        collection_name: str,
    ) -> list[str]:
    """
    Qdrant에 저장된 문서 목록 조회
    """
    points, _ = client.scroll(
        collection_name = collection_name,
        with_payload = True,
        with_vectors = False,
        limit = 1000,
    )

    return sorted({
        p.payload["doc_title"]
        for p in points
        if p.payload and "doc_title" in p.payload
    })


def delete_chunks_by_doc_title(
        client: QdrantClient,
        collection_name: str,
        file_name: str,
    ):
    """
    doc_title(문서명) 기준으로 관련 청크 전체 삭제
    """
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_title",
                        match=models.MatchValue(value=file_name)
                    )
                ]
            )
        )
    )