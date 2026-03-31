# app/streamlit_app.py: Streamlit UI

import sys
import time
from pathlib import Path

import streamlit as st
from streamlit_sortables import sort_items

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config import settings
from modules.language_model.ollama import *
from modules.vector_db.doc_preprocessing import *
from modules.vector_db.embeddings_hf import embed_text
from modules.vector_db.qdrant import *
from modules.retrieve.hybrid import *


# ----------------------------
# Default Values
# ----------------------------
CONTEXT_COMPONENTS = {
    "시스템 프롬프트": "너는 사내 문서 기반 질의응답을 수행하는 AI 어시스턴트다. 반드시 주어진 정보만 바탕으로 답변하라.",
    "문서 검색 결과": "",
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

if "doc_search_top_k" not in st.session_state:
    st.session_state.doc_search_top_k = 3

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
    st.divider()

    collection_name = settings.QDRANT_COLLECTION
    client = get_qdrant_client()

    uploaded_files = st.file_uploader(
        "언어 모델이 참고할 문서를 업로드하세요.",
        accept_multiple_files = True,
        type = ["pdf", "docx", "txt", "md"],
        help = "업로드한 문서는 청킹 및 임베딩 되어 벡터 DB에 저장됩니다."
    )

    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.documents:
                st.session_state.documents.append(file.name)
            
            # 문서 로드 및 청킹
            chunks = preprocess_document_from_bytes(
                file_bytes = file.getvalue(),
                file_name = file.name,
            )

            # 임베딩 모델 로드 및 청크 임베딩
            emb_vectors = []
            t0 = time.time()
            for i, chunk in enumerate(chunks):
                emb_vectors.append(embed_text(chunk))
                if i % 20 == 0:
                    print(f"[streamlit_app] embedding chunk... {i}/{len(chunks)}", flush=True)
                elif i == len(chunks)-1:
                    if len(chunks) != len(emb_vectors):
                        raise ValueError("⛔ chunks와 vectors의 길이가 동일하지 않습니다.")
                    print(f"[streamlit_app] embedding chunk complete in {time.time()-t0:.2f}s", flush=True)
                    print(f"[streamlit_app] embedding model dimension={len(emb_vectors[0])}", flush=True)

            # 임베딩 벡터 저장/인덱싱(Qdrant)
            t0 = time.time()
            qdrant_indexing_pipeline(
                client = client,
                collection_name = collection_name,
                file_name = file.name,
                vector_size = len(emb_vectors[0]),
                chunks = chunks,
                emb_vectors = emb_vectors,
            )
            print(f"[streamlit_app] qdrant indexing pipeline complete in {time.time()-t0:.2f}s", flush=True)
        st.success(f"✅ 문서 업로드 완료")

    st.divider()
    st.markdown("현재 업로드된 문서")

    indexed_docs = list_indexed_files(
        client = client,
        collection_name = collection_name,
    )

    for idx, doc_name in enumerate(indexed_docs):
        col1, col2 = st.columns([5, 1])
        with col1:
            st.write(f"📄 {doc_name}")
        with col2:
            if st.button(f"X", key=f"delete_doc_{idx}"):
                delete_chunks_by_doc_title(
                    client = client, 
                    collection_name = collection_name,
                    file_name = doc_name
                )
                st.success(f"✅ {doc_name} 삭제 완료")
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

    if key == "문서 검색 결과":
        search_col1, search_col2 = st.columns([1, 4])

        with search_col1:
            st.session_state.doc_search_top_k = st.number_input(
                "검색 문서 개수",
                min_value=1,
                max_value=10,
                value=st.session_state.doc_search_top_k,
                step=1,
                key="doc_search_top_k_input",
            )

        with search_col2:
            st.write("")
            st.write("")
            if st.button("검색", key="doc_search_button", use_container_width=True):
                user_query = st.session_state.get(
                    "text_area_사용자 입력",
                    st.session_state.context_values.get("사용자 입력", "")
                ).strip()

                if not user_query:
                    st.toast("사용자 입력을 먼저 작성해주세요.", icon="⚠️")
                else:
                    with st.spinner("🔎 문서를 검색하는 중입니다..."):
                        retrieved_docs = hybrid_search_documents(
                            client=client,
                            collection_name=collection_name,
                            query=user_query,
                            top_k=st.session_state.doc_search_top_k,
                        )
                        formatted_docs = format_retrieved_docs(retrieved_docs)

                        # st.session_state.context_values["문서 검색 결과"] = format_retrieved_docs(retrieved_docs)

                        # 1. 내부 컨텍스트 값 갱신
                        st.session_state.context_values["문서 검색 결과"] = formatted_docs

                        # 2. text_area widget 값도 직접 갱신
                        st.session_state["text_area_문서 검색 결과"] = formatted_docs

                        # 3. 로그 출력
                        print("[streamlit_app] ===== 문서 검색 결과 =====", flush=True)
                        print(formatted_docs, flush=True)
                        print("[streamlit_app] =========================", flush=True)

                        # 4. 바로 화면 갱신
                        st.rerun()

        # st.session_state.context_values[key] = st.text_area(
        #     f"{key} 입력란",
        #     value=st.session_state.context_values.get(key, CONTEXT_COMPONENTS[key]),
        #     height=220,
        #     key=f"text_area_{key}",
        #     label_visibility="collapsed"
        # )
        if f"text_area_{key}" not in st.session_state:
            st.session_state[f"text_area_{key}"] = st.session_state.context_values.get(
                key, CONTEXT_COMPONENTS[key]
            )

        st.session_state.context_values[key] = st.text_area(
            f"{key} 입력란",
            height=220,
            key=f"text_area_{key}",
            label_visibility="collapsed"
        )

    else:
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
    elapsed_time = time.time() - start_time
    total_answer_tokens = count_tokens(answer)

    st.divider()
    st.markdown("### 🤖 모델 답변")
    st.write(answer)
    col1, col2 = st.columns(2)
    with col1: st.write(f"🔸 답변 토큰 수: {total_answer_tokens}")
    with col2: st.write(f"⏱️ 답변 생성 시간: {elapsed_time:.2f}초")