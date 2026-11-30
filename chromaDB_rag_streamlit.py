import os
import streamlit as st
import torch
import chromadb

from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI


# =========================
# 0) 기본 설정
# =========================
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR = "./mychroma"          # Streamlit 배포용 상대경로
COLLECTION_NAME = "HYWU-RuleDocuments"
TOP_K = 3
LLM_MODEL = "gpt-5.5"

SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요. "
    "가능하면 먼저 간단히 요약하고, 필요한 경우 조건별로 설명해 주세요. "
    "제공된 내용에서 확인하기 어려운 경우에는 임의로 추측하지 말고 "
    "'제공된 자료만으로는 확인하기 어렵습니다'라고 답변해 주세요."
)


# =========================
# 1) Streamlit 화면 설정
# =========================
st.set_page_config(
    page_title="한양여대 학칙 RAG 챗봇",
    page_icon="📘",
    layout="wide"
)

st.title("📘 한양여자대학교 학칙 RAG 챗봇")
st.write("학칙 및 규정 문서를 기반으로 질문에 답변하는 RAG 서비스입니다.")


# =========================
# 2) API 키 및 OpenAI 클라이언트 설정
# =========================
def get_secret_value(key: str, default: str | None = None):
    """
    Streamlit Cloud에서는 st.secrets에서 값을 가져오고,
    로컬 실행에서는 .env 또는 환경변수에서 값을 가져오기 위한 함수
    """
    try:
        return st.secrets[key]
    except Exception:
        return os.environ.get(key, default)


OPENAI_API_KEY = get_secret_value("OPENAI_API_KEY")
OPENAI_BASE_URL = get_secret_value(
    "OPENAI_BASE_URL",
    "https://factchat-cloud.mindlogic.ai/v1/gateway"
)

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY가 설정되어 있지 않습니다. Streamlit Secrets 또는 .env 파일을 확인하세요.")
    st.stop()

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL
)


# =========================
# 3) 임베딩 모델 로드
# =========================
@st.cache_resource
def load_embedding_model():
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    model.eval()
    return tokenizer, model


with st.spinner("임베딩 모델을 불러오는 중입니다. 잠시만 기다려 주세요..."):
    tokenizer, embed_model = load_embedding_model()


def embed_text(text: str) -> list[float]:
    """
    텍스트 1개를 임베딩 벡터로 변환
    기존 chromaDB_RAG.py 코드와 동일하게 mean pooling 사용
    """
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()

    return vec.tolist()


# =========================
# 4) ChromaDB 컬렉션 로드
# =========================
@st.cache_resource
def load_chroma_collection():
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    return collection


try:
    collection = load_chroma_collection()
    doc_count = collection.count()
except Exception as e:
    st.error("ChromaDB 컬렉션을 불러오지 못했습니다.")
    st.write("확인할 내용:")
    st.write("- `mychroma` 폴더가 프로젝트 안에 있는지 확인")
    st.write("- 컬렉션 이름이 `HYWU-RuleDocuments`인지 확인")
    st.write("- GitHub에 `mychroma` 폴더가 정상적으로 업로드되었는지 확인")
    st.exception(e)
    st.stop()


# =========================
# 5) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = []

    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append(
            {
                "id": doc_id,
                "content": text,
                "metadata": meta,
                "distance": dist,
            }
        )

    return docs


# =========================
# 6) RAG 실행 함수
# =========================
def rag_chain(question: str):
    docs = retrieve(question)
    context = "\n\n".join(d["content"] for d in docs)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
        },
    ]

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
    )

    answer = response.choices[0].message.content

    usage = response.usage

    return answer, docs, usage


# =========================
# 7) 사이드바 정보
# =========================
with st.sidebar:
    st.header("서비스 정보")
    st.write(f"임베딩 모델: `{EMBED_MODEL_NAME}`")
    st.write(f"컬렉션 이름: `{COLLECTION_NAME}`")
    st.write(f"검색 문서 수 TOP_K: `{TOP_K}`")
    st.write(f"저장된 문서 수: `{doc_count}`")
    st.write("---")
    st.write("질문 예시")
    st.caption("졸업 요건은 무엇인가요?")
    st.caption("휴학 신청은 어떻게 하나요?")
    st.caption("성적 평가 기준을 알려주세요.")


# =========================
# 8) 질문 입력 화면
# =========================
question = st.text_input(
    "질문을 입력하세요",
    placeholder="예: 졸업 요건은 무엇인가요?"
)

run_button = st.button("질문하기")


# =========================
# 9) 결과 출력
# =========================
if run_button:
    if not question.strip():
        st.warning("질문을 입력해 주세요.")
    else:
        with st.spinner("관련 문서를 검색하고 답변을 생성하는 중입니다..."):
            try:
                answer, docs, usage = rag_chain(question)

                st.subheader("답변")
                st.write(answer)

                st.subheader("검색된 참고 문서")
                for i, doc in enumerate(docs, start=1):
                    with st.expander(f"참고 문서 {i} / distance: {doc['distance']:.4f}"):
                        st.write(doc["content"])

                        if doc["metadata"]:
                            st.write("metadata")
                            st.json(doc["metadata"])

                st.subheader("토큰 사용량")
                st.write(
                    f"입력 토큰: {usage.prompt_tokens} / "
                    f"출력 토큰: {usage.completion_tokens} / "
                    f"전체 토큰: {usage.total_tokens}"
                )

            except Exception as e:
                st.error("답변 생성 중 오류가 발생했습니다.")
                st.exception(e)
