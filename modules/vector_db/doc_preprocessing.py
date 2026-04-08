# modules/vector_db/doc_preprocessing.py: 문서 로드 → 텍스트 클리닝 → 청킹

import re
from io import BytesIO
from pathlib import Path

import tiktoken
from docx import Document
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def count_tokens(
        text: str, 
    ) -> int:
    """
    토큰 수 계산 및 반환 
     - 빠르고 간단한 계산을 위해 토크나이저는 하나로 고정 후 대략적 추정 계산
    """
    enc = tiktoken.get_encoding("cl100k_base")  # GPT-4 계열이 사용하는 토크나이저, BPE(Byte Pair Encoding) 방식
    return len(enc.encode(text))


def read_file_from_bytes(
        file_bytes: bytes, 
        file_name: str,
    ) -> str:
    """
    파일(bytes 기반)을 읽어 문자열로 반환
     - .md, .txt, .pdf, .docx 지원
    """
    suffix = file_name.lower().split(".")[-1]

    # 1. 텍스트 파일
    if suffix in ["md", "txt"]:
        return file_bytes.decode("utf-8", errors="ignore")

    # 2. PDF
    elif suffix == "pdf":
        reader = PdfReader(BytesIO(file_bytes))
        texts = []

        for page in reader.pages:
            text = page.extract_text() or ""
            texts.append(text)

        return "\n".join(texts)

    # 3. DOCX
    elif suffix == "docx":
        doc = Document(BytesIO(file_bytes))
        texts = []

        # 본문 문단
        for p in doc.paragraphs:
            t = p.text.strip()
            if t:
                texts.append(t)

        # 표 내용
        for table in doc.tables:
            for row in table.rows:
                row_texts = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        row_texts.append(cell_text)
                if row_texts:
                    texts.append(" | ".join(row_texts))

        return "\n".join(texts)

    # 4. DOC
    elif suffix == "doc":
        raise ValueError("⛔ .doc 파일은 지원되지 않습니다. .docx로 변환해주세요.")

    else:
        raise ValueError("⛔ 지원하지 않는 파일 형식입니다.")
    

def clean_text(
        text: str
    ) -> str:
    """
    문서를 임베딩하기 전, 기본적인 정제 수행
    """
    # 앞뒤 공백 제거
    text = text.strip()

    # 너무 많은 줄바꿈 정리 (3줄 이상 → 2줄)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 탭 문자 제거
    text = text.replace("\t", " ")

    # 연속 공백 정리
    text = re.sub(r" {2,}", " ", text)

    return text


def chunk_text(
        text: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> list[str]:
    """
    클리닝된 텍스트를 청킹 => 청크 리스트 반환
     ** 청킹 시, 임베딩 모델의 최대 토큰까지 채우지 말고 의미가 잘 유지되는 적당한 크기로 자르는 게 정답
     - chunk_size: 청크 최대 토큰 수
     - chunk_overlap: 청크 간 겹칠 토큰 수
     - RecursiveCharacterTextSplitter: 의미 단위(문단/문장 등)를 최대한 유지하면서 chunk_size 안에서 청킹
        (즉, 문단이 chunk_size보다 작더라도 의미 단위 분할이 우선)
     - tokenizer(cl100k_base): tiktoken의 OpenAI 계열(BPE 계열) tokenizer 기준으로 토큰 수를 계산
        (실제 임베딩 모델의 tokenizer와 완전 동일하지는 않지만, RAG용 청킹에서는 충분히 정확한 근사치로 계산됨)
    """
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(  # 자동 토크나이저 로드
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],  # 의미 단위: 문단 → 문장 → 단어 → 글자
    )

    chunks = splitter.split_text(text)

    print(f"[chunk_text()] total chunks={len(chunks)}", flush=True)
    print(f"[chunk_text()] first chunk ex={chunks[0][:30]}...\nlast chunk ex={chunks[-1][:30]}...", flush=True)
    if not chunks:
        raise ValueError(f"⛔ chunk가 존재하지 않습니다: {chunks}")

    return chunks


def preprocess_document_from_bytes(
        file_bytes: bytes,
        file_name: str,
    ) -> list[str]:
    """
    문서 로드 → 클리닝 → 청킹 과정을 한 번에 수행하는 파이프라인
    """
    raw_text = read_file_from_bytes(
        file_bytes = file_bytes, 
        file_name = file_name,
    ) 
    cleaned_text = clean_text(raw_text)
    chunks = chunk_text(cleaned_text)

    return chunks