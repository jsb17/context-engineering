import streamlit as st
from streamlit_sortables import sort_items
import tiktoken
from typing import Dict, List

st.set_page_config(page_title="Context Engineering Playground", layout="wide")

# ----------------------------
# Default values
# ----------------------------
DEFAULT_CONTEXTS = {
    "시스템 프롬프트": "너는 사내 문서 기반 질의응답을 수행하는 AI 어시스턴트다. 반드시 주어진 정보만 바탕으로 답변하라.",
    "RAG": "문서 1: 연차는 근속 기간에 따라 부여된다.\n문서 2: 입사 1년 미만 직원은 월차 규정을 따른다.",
    "메모리": "이전 대화 요약: 사용자는 연차/휴가 정책 관련 질문을 자주 한다.",
    "툴 실행 결과": "사내 검색 툴 결과:\n- HR 정책 문서 검색 완료\n- 관련 규정 2건 조회됨"
}

ALL_CONTEXT_KEYS = list(DEFAULT_CONTEXTS.keys())

# ----------------------------
# Session state init
# ----------------------------
if "documents" not in st.session_state:
    st.session_state.documents = [
        "hr_policy_v1.pdf",
        "employee_handbook.pdf",
        "vacation_rules.txt",
    ]

if "enabled_contexts" not in st.session_state:
    st.session_state.enabled_contexts = {
        "시스템 프롬프트": True,
        "RAG": True,
        "메모리": False,
        "툴 실행 결과": False,
    }

if "context_values" not in st.session_state:
    st.session_state.context_values = DEFAULT_CONTEXTS.copy()

if "context_order" not in st.session_state:
    st.session_state.context_order = [
        key for key, enabled in st.session_state.enabled_contexts.items() if enabled
    ]

if "user_question" not in st.session_state:
    st.session_state.user_question = ""

# ----------------------------
# Helpers
# ----------------------------
def count_tokens(text: str, model_name: str = "gpt-4o-mini") -> int:
    try:
        enc = tiktoken.encoding_for_model(model_name)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def get_active_contexts_in_order() -> List[str]:
    enabled = [
        key for key in ALL_CONTEXT_KEYS
        if st.session_state.enabled_contexts.get(key, False)
    ]

    # 기존 order 유지 + 새로 추가된 항목 뒤에 붙이기
    current_order = [k for k in st.session_state.context_order if k in enabled]
    for k in enabled:
        if k not in current_order:
            current_order.append(k)

    st.session_state.context_order = current_order
    return current_order


def build_final_context() -> str:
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
    st.title("문서 관리")

    uploaded_files = st.file_uploader(
        "문서 업로드",
        accept_multiple_files=True,
        type=["pdf", "txt", "md", "docx"]
    )

    if uploaded_files:
        for file in uploaded_files:
            if file.name not in st.session_state.documents:
                st.session_state.documents.append(file.name)
        st.success("업로드된 문서가 목록에 추가되었습니다.")

    st.markdown("### 현재 업로드된 문서")

    docs_to_delete = []
    for idx, doc_name in enumerate(st.session_state.documents):
        col1, col2 = st.columns([5, 1])
        with col1:
            st.write(f"📄 {doc_name}")
        with col2:
            if st.button("🗑️", key=f"delete_doc_{idx}"):
                docs_to_delete.append(doc_name)

    if docs_to_delete:
        st.session_state.documents = [
            d for d in st.session_state.documents if d not in docs_to_delete
        ]
        st.rerun()

# ----------------------------
# Main UI
# ----------------------------
st.title("Context Engineering Playground")

st.subheader("1) 컨텍스트 요소 선택")

checkbox_cols = st.columns(4)
for i, key in enumerate(ALL_CONTEXT_KEYS):
    with checkbox_cols[i]:
        st.session_state.enabled_contexts[key] = st.checkbox(
            key,
            value=st.session_state.enabled_contexts.get(key, False),
            key=f"checkbox_{key}"
        )

active_contexts = get_active_contexts_in_order()

st.divider()
st.subheader("2) 컨텍스트 순서 조정")

st.caption("드래그해서 순서를 바꿀 수 있어.")
if active_contexts:
    new_order = sort_items(
        active_contexts,
        direction="vertical",
        key="context_sortable"
    )
    st.session_state.context_order = new_order
else:
    st.info("선택된 컨텍스트가 없습니다.")

st.divider()
st.subheader("3) 컨텍스트 입력")

visible_count = 0
total_context_tokens = 0

for key in st.session_state.context_order:
    if st.session_state.enabled_contexts.get(key, False):
        visible_count += 1
        st.markdown(f"### {key}")
        st.session_state.context_values[key] = st.text_area(
            f"{key} 입력란",
            value=st.session_state.context_values.get(key, DEFAULT_CONTEXTS[key]),
            height=150,
            key=f"text_area_{key}",
            label_visibility="collapsed"
        )

        token_count = count_tokens(st.session_state.context_values[key])
        total_context_tokens += token_count
        st.caption(f"{key} 토큰 수: {token_count}")

st.divider()
col1, col2 = st.columns(2)
with col1:
    st.metric("현재 표시된 입력란 수", visible_count)
with col2:
    st.metric("총 컨텍스트 토큰 수", total_context_tokens)

st.divider()
st.subheader("4) 사용자 질문")

st.session_state.user_question = st.text_area(
    "질문 입력",
    value=st.session_state.user_question,
    height=120,
    placeholder="예: 우리 회사의 연차 사용 기준은 어떻게 되나요?"
)

question_tokens = count_tokens(st.session_state.user_question)
st.caption(f"질문 토큰 수: {question_tokens}")

if st.button("답변 생성", type="primary", use_container_width=True):
    final_context = build_final_context()
    final_prompt = f"{final_context}\n\n[사용자 질문]\n{st.session_state.user_question}"

    st.success("답변 생성 요청용 입력이 준비되었습니다.")
    st.markdown("### 최종 조립된 프롬프트 미리보기")
    st.code(final_prompt, language="text")

    st.markdown("### 예시 응답 영역")
    st.write("여기에 나중에 LLM 호출 결과를 연결하면 됩니다.")