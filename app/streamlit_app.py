# app/streamlit_app.py: Streamlit UI

import sys
import zlib
import time
from pathlib import Path
from datetime import datetime

import streamlit as st
from streamlit_sortables import sort_items

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config import settings
from modules.language_model.ollama import *
from modules.vector_db.doc_preprocessing import *
from modules.vector_db.embeddings_hf import *
from modules.vector_db.qdrant import *


# ----------------------------
# Default Values
# ----------------------------
CONTEXT_COMPONENTS = {
    "시스템 프롬프트": "너는 사내 문서 기반 질의응답을 수행하는 AI 어시스턴트다. 반드시 주어진 정보만 바탕으로 답변하라.",
    "문서 검색 결과": "문서 1: 연차는 근속 기간에 따라 부여된다.\n문서 2: 입사 1년 미만 직원은 월차 규정을 따른다.",
    "도구 호출 결과": "사내 검색 툴 결과:\n- HR 정책 문서 검색 완료\n- 관련 규정 2건 조회됨",
    "사용자 입력": "",
}

CONTEXT_COMPONENTS_KEYS = list(CONTEXT_COMPONENTS.keys())


# ----------------------------
# Session State Init
# ----------------------------
if "documents" not in st.session_state:
    st.session_state.documents = []

if "enabled_contexts" not in st.session_state:
    st.session_state.enabled_contexts = {
        key: (key == "사용자 입력")
        for key in CONTEXT_COMPONENTS_KEYS
    }

if "context_order" not in st.session_state:
    st.session_state.context_order = [
        key for key, enabled in st.session_state.enabled_contexts.items() if enabled
    ]

if "context_values" not in st.session_state:
    st.session_state.context_values = CONTEXT_COMPONENTS.copy()


# ----------------------------
# Helpers
# ----------------------------
def build_final_context() -> str:
    """
    최종 컨텍스트 구성
    """
    parts = []
    for key in st.session_state.context_order:
        if st.session_state.enabled_contexts.get(key, False):
            value = st.session_state.context_values.get(key, "").strip()
            if value:
                parts.append(f"[{key}]\n{value}")
    return "\n\n".join(parts)


# ----------------------------
# Sidebar: document manager
# ----------------------------
with st.sidebar:
    st.title("📚 문서 관리")
    st.markdown("")

    uploaded_files = st.file_uploader(
        "문서 업로드",
        accept_multiple_files=True,
        type=["pdf", "txt", "md", "docx"]
    )
    if uploaded_files:
        for file in uploaded_files:
            t0 = time.time()
            if file.name not in st.session_state.documents:
                st.session_state.documents.append(file.name)
            
            file_bytes = file.getvalue()
            chunks = preprocess_document_from_bytes(
                file_bytes=file_bytes,
                file_name=file.name,
            )
            print(f"[/register] chunks={len(chunks)}", flush=True)
            print(f"[/register] 예시 청크: \n{chunks[0][:30]}, \n{chunks[-1][:30]}", flush=True)
            if not chunks:
                st.error(f"chunk 개수: {len(chunks)}")

            # 임베딩 모델/첫 임베딩
            print("[/register] embedding first chunk...", flush=True)
            first_emb = embed_text(chunks[0])
            print(f"[/register] first_emb_dim={len(first_emb)}", flush=True)

            # 컬렉션 생성/확인
            print("[/register] ensure_collection...", flush=True)
            ensure_collection(vector_size=len(first_emb))

            client = get_client()

            # ⚠️ 여기도 점검 필요: COLLECTION 오타/값
            cname = settings.QDRANT_COLLECTION
            print("[/register] upsert to:", cname, flush=True)

            points = []
            memo_ids = []

            doc_id = zlib.crc32(file.name.encode("utf-8"))  # 0 ~ 2^32-1

            for i, chunk in enumerate(chunks):
                if i % 20 == 0:
                    print(f"[/register] embedding chunk {i}/{len(chunks)}", flush=True)
                emb = first_emb if i == 0 else embed_text(chunk)
                point_id = doc_id * 100000 + i   # file당 최대 100000 chunk까지 안전(원하면 더 키워도 됨)
                points.append(
                    PointStruct(
                        id=point_id,
                        vector=emb,
                        payload={
                            "doc_id": doc_id,
                            "doc_title": file.name,
                            "chunk_idx": i,
                            "text": chunk,
                            "created_at": datetime.now(),
                        },
                    )
                )
                memo_ids.append(doc_id)

            print(f"[/register] upsert points={len(points)} ...", flush=True)
            client.upsert(collection_name=cname, points=points)

            print(f"[/register] done in {time.time()-t0:.2f}s", flush=True)
            # return {"ok": True, "stored_chunks": len(memo_ids), "memo_ids": memo_ids}
            st.success(f"✔️ {file.name} 문서가 목록에 추가되었습니다.")

    st.markdown("")
    st.markdown("현재 업로드된 문서")
    indexed_docs = list_indexed_files()
    docs_to_delete = []
    for idx, doc_name in enumerate(indexed_docs):
        col1, col2 = st.columns([5, 1])
        with col1:
            st.write(f"📄 {doc_name}")
        with col2:
            if st.button("🗑️", key=f"delete_doc_{idx}"):
                docs_to_delete.append(doc_name)

    if docs_to_delete:
        for doc_name in docs_to_delete:
            delete_chunks_by_file_name(doc_name)

        # 선택사항: 세션 상태 문서 목록도 같이 정리
        st.session_state.documents = [
            d for d in st.session_state.documents if d not in docs_to_delete
        ]

        st.rerun()


# ----------------------------
# Main UI
# ----------------------------
st.set_page_config(page_title="🚗 Context Engineering Playground", layout="wide")
st.title("🚗 Context Engineering Playground")


st.divider()
st.subheader("1️⃣ 언어 모델 선택")

models = ollama_list_models()

if models:
    if settings.OLLAMA_CHAT_MODEL in models:
        default_index = models.index(settings.OLLAMA_CHAT_MODEL)
    else:
        default_index = 0  

    selected_model = st.selectbox(
        "엔지니어링에 사용할 모델을 선택하세요.",
        options = models,
        index = default_index,
        key="selected_model",  # st.session_state.selected_model
    )
else:
    st.error("⛔ 선택 가능한 모델 목록이 없습니다. API 키 또는 네트워크 상태를 확인하세요.")
    st.stop()


st.divider()
st.subheader("2️⃣ 컨텍스트 요소 선택")
st.caption("엔지니어링에 사용할 컨텍스트를 선택하세요.")

checkbox_cols = st.columns(len(CONTEXT_COMPONENTS_KEYS))
for i, context_key in enumerate(CONTEXT_COMPONENTS_KEYS):
    with checkbox_cols[i]:

        is_user_input = (context_key == "사용자 입력")

        checked = st.checkbox(
            context_key,
            value = st.session_state.enabled_contexts[context_key],
            key = f"checkbox_{context_key}",  # 체크박스 구분 위한 고유 ID
            disabled = is_user_input,
        )
        st.session_state.enabled_contexts[context_key] = True if is_user_input else checked

# 현재 선택된 컨텍스트만 추출
selected_contexts = [
    context_key for context_key in CONTEXT_COMPONENTS_KEYS
    if st.session_state.enabled_contexts.get(context_key, False)
]

# 기존 순서 유지 + 새로 선택된 항목만 뒤에 추가
previous_order = st.session_state.context_order[:]
st.session_state.context_order = [
    context_key for context_key in previous_order
    if context_key in selected_contexts
] + [
    context_key for context_key in selected_contexts
    if context_key not in previous_order
]


st.divider()
st.subheader("3️⃣ 컨텍스트 순서 조정")
st.caption("드래그하여 컨텍스트를 원하는 순서대로 조정하세요.")

if st.session_state.context_order:
    sortable_key = "context_sortable_" + "_".join(st.session_state.context_order) 
    sorted_contexts = sort_items(
        items=st.session_state.context_order,
        direction="vertical",
        key=sortable_key
    )
    st.session_state.context_order = sorted_contexts
else:
    st.info("선택된 컨텍스트가 없습니다.")


st.divider()
st.subheader("4️⃣ 컨텍스트 입력")
st.caption("내용을 직접 입력하여 컨텍스트 엔지니어링을 수행할 수 있습니다.")

visible_count = 0
total_context_tokens = 0

for key in st.session_state.context_order:
    visible_count += 1
    st.markdown(f"##### {key}")
    st.session_state.context_values[key] = st.text_area(
        f"{key} 입력란",
        value=st.session_state.context_values.get(key, CONTEXT_COMPONENTS[key]),
        height=150,
        key=f"text_area_{key}",
        label_visibility="collapsed"
    )

    token_count = count_tokens(st.session_state.context_values[key])
    total_context_tokens += token_count
    st.caption(f"{key} 토큰 수: {token_count}")


if st.button("답변 생성", type="primary", use_container_width=True):
    final_context = build_final_context()

    st.divider()
    st.markdown("### 📦 최종 컨텍스트")
    st.code(final_context, language="text")
    st.caption(f"최종 컨텍스트 토큰 수: {total_context_tokens}")

    start_time = time.time() 
    with st.spinner("⏳ LLM 응답 생성 중..."):
        answer_chunks = []
        for chunk in ollama_chat_stream(
            prompt=final_context,
            model=st.session_state.selected_model,
        ):
            answer_chunks.append(chunk)

        answer = "".join(answer_chunks)
        # answer = ollama_chat_stream(
        #     prompt = final_context, 
        #     model = st.session_state.selected_model,
        # )
    elapsed_time = time.time() - start_time
    total_answer_tokens = count_tokens(answer)

    st.divider()
    st.markdown("### 🤖 모델 답변")
    st.write(answer)
    col1, col2 = st.columns(2)
    with col1: st.write(f"🔸 답변 토큰 수: {total_answer_tokens}")
    with col2: st.write(f"⏱️ 답변 생성 시간: {elapsed_time:.2f}초")