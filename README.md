# 🧠 Context Engineering

[![Python](https://img.shields.io/badge/Python-3.12.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Version](https://img.shields.io/badge/Version-0.1.0-orange)](https://gitlab.am.micube.dev/sebin07/2026_context-engineering.git)

> 컨텍스트 설계 방식에 따라
> 언어 모델의 답변 품질이 어떻게 달라지는지 실험합니다.

<br>


## 📌 프로젝트 개요

이 프로젝트는 AI Agent 시스템에서 중요한 요소인 컨텍스트 엔지니어링(Context Engineering)을 중심으로 다음을 실험합니다:

- 컨텍스트 구성 요소(시스템 프롬프트, RAG, 도구 호출 결과 등)가 답변 품질에 미치는 영향
- 컨텍스트 순서 및 구조에 따른 모델 응답 변화
- 서로 다른 모델 간 동일 컨텍스트에 대한 반응 차이
- 정보 충돌, 길이 증가, 구조 변화 등 다양한 조건에서의 모델 동작

👉 즉,  
"같은 모델이라도 어떤 컨텍스트를 어떻게 주느냐에 따라 결과가 얼마나 달라지는가"를 검증하는 것이 목적입니다.

<br>


## 🧪 실험 방법

본 프로젝트는 **Context Engineering Playground**를 제공하여,  
사용자가 직접 UI를 통해 컨텍스트를 조합하고 실험할 수 있습니다.

![alt text](assets/image-top.png)
![alt text](assets/image-down.png)

### <Playground 주요 기능>

#### 1. 문서 업로드
- 언어 모델이 참고할 문서를 업로드할 수 있습니다. (PDF / DOCX / TXT / MD)
- 업로드한 문서는 자동으로 청킹 및 임베딩 되어 벡터 DB(Qdrant)에 저장됩니다.

#### 2. 문서 조회 및 삭제
- 업로드 된 문서 목록을 확인할 수 있습니다.
- [X] 버튼을 클릭하여 업로드 된 문서를 삭제할 수 있습니다. (삭제 시 벡터 DB에서도 함께 제거됩니다.)

#### 3. 언어 모델 선택
- 실험에 사용할 언어 모델을 선택할 수 있습니다.
- 모델은 Ollama Cloud API를 사용하여 호출합니다.

#### 4. 컨텍스트 요소 선택 및 입력
- 사용할 컨텍스트 요소(시스템 프롬프트, 문서 검색 결과, 도구 호출 결과)를 체크 박스로 선택하고 직접 내용을 입력/수정할 수 있습니다.
- [문서 검색 결과]는 [사용자 입력]이 존재할 경우, "검색" 버튼을 클릭하여 사용자 입력과 유사도가 높은 문서를 검색(RAG)하여 생성할 수 있습니다.
- 모델 답변 생성을 위해서는 사용자 입력이 필수로 선택되어야 합니다.

#### 5. 컨텍스트 순서 조정
- 컨텍스트 요소를 Drag & Drop하여 원하는 순서로 조정할 수 있습니다. 

#### 6. 답변 생성
- 맨 하단의 "답변 생성" 버튼을 클릭하여, 현재 구성된 컨텍스트를 기반으로 모델 답변을 생성할 수 있습니다.
- 최종 구성된 컨텍스트 및 모델 답변, 답변 토큰 수, 답변 생성 시간을 확인할 수 있습니다.

<br>


## 🗂️ 프로젝트 구조
```
context-engineering/
├── assets/                 # README 및 문서에 사용하는 이미지/리소스 파일
├── .streamlit/
    └── config.toml         # Streamlit UI 설정 (테마, 서버 옵션 등)
├── app/
    └── streamlit_app.py    # 컨텍스트 엔지니어링 실험용 Streamlit UI
├── modules/  
    ├── __init__.py
    ├── config.py           # 전역 설정 관리 (.env, 환경 변수 등)
    ├── language_model/ 
        └──  ollama.py      # LLM 호출 및 응답 생성 (Ollama 연동)
    ├── retrieve/ 
        ├── hybrid.py       # Hybrid RAG (Keyword + Embedding)
    ├── vector_db/
        ├── doc_preprocessing.py    # 문서 로딩 및 청킹
        ├── embeddings_hf.py        # HuggingFace 임베딩 모델 로드 및 벡터 변환
        └── qdrant.py               # Qdrant VDB 관련 저장/삭제/조회 
├── Dockerfile              # 이미지 빌드 스크립트
├── docker-compose.yml      # 컨테이너 서비스 구성 및 실행 정의
├── .dockerignore           # Docker 빌드 시 제외 파일 목록
├── .gitignore              # Git 추적 제외 파일 목록
├── .env.example            # 환경 변수 예시 파일
├── README.md               # 프로젝트 설명 문서
├── environment.yml         # Conda 환경 설정 파일
└── requirements.txt        # Python 패키지 의존성 목록
```
<br>


## ⚙️ 도커 컨테이너 실행 방법

### 1. 저장소 클론 및 폴더 위치 변경
`git clone https://gitlab.am.micube.dev/sebin07/2026_context-engineering.git` <br>
`cd 2026_context-engineering`

### 2. 환경 변수 설정(`.env`)
- OLLAMA_BASE_URL
- OLLAMA_API_KEY
- QDRANT_URL

### 3. 도커 이미지 빌드
`docker-compose build`

### 4. 도커 컨테이너 실행(background)
`docker-compose up -d`