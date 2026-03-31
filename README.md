# 🧠 Context Engineering

[![Python](https://img.shields.io/badge/Python-3.12.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Version](https://img.shields.io/badge/Version-0.1.0-orange)](https://gitlab.am.micube.dev/sebin07/2026_context-engineering.git)

> 동일 모델 내에서 컨텍스트 구성 변화가 응답 품질에 미치는 영향을 측정하고,
> 이 경향이 서로 다른 모델에서도 재현 되는지 검증한다.

## 🗂️ 프로젝트 구조
```
context-engineering/
├── app/
    └── streamlit_app.py
├── modules/  
    ├── __init__.py
    ├── config.py
    ├── language_model/ 
        └──  ollama.py
    ├── vector_db/
        ├── doc_preprocessing.py
        ├── embeddings_hf.py
        └── qdrant.py
├── .env.example
├── .gitignore
├── README.md
├── environment.yml
└── requirements.txt
```