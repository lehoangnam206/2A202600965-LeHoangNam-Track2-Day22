"""
Step 2 - LangSmith Prompt Hub and deterministic A/B routing.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langsmith import Client, traceable

from qa_pairs import SAMPLE_QUESTIONS
from utils.data_loader import build_vectorstore, load_knowledge_base, split_text
from utils.llm_factory import get_embeddings, get_llm


PROMPT_V1_NAME = "vinuni-day22-rag-prompt-v1"
PROMPT_V2_NAME = "vinuni-day22-rag-prompt-v2"

SYSTEM_V1 = (
    "You are a friendly AI assistant. Use only the context below to answer. "
    "Keep the answer concise in 2-4 sentences. If the context does not contain "
    "the answer, say that the information is not available in the provided context.\n\n"
    "Context:\n{context}"
)

SYSTEM_V2 = (
    "You are an expert information analyst. Read the context carefully, identify "
    "the relevant facts, and answer in a structured way: main answer, supporting "
    "evidence from the context, and confidence level. Do not add facts that are "
    "not supported by the context.\n\n"
    "Context:\n{context}"
)

PROMPT_V1 = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_V1),
    ("human", "{question}"),
])
PROMPT_V2 = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_V2),
    ("human", "{question}"),
])


def push_prompts_to_hub(client: Client):
    """Upload both prompt templates to LangSmith Prompt Hub."""
    try:
        url = client.push_prompt(
            PROMPT_V1_NAME,
            object=PROMPT_V1,
            description="V1 - concise friendly RAG prompt",
        )
        print(f"Uploaded V1: {url}")
    except Exception as exc:
        print(f"Could not upload V1: {exc}")

    try:
        url = client.push_prompt(
            PROMPT_V2_NAME,
            object=PROMPT_V2,
            description="V2 - structured expert RAG prompt",
        )
        print(f"Uploaded V2: {url}")
    except Exception as exc:
        print(f"Could not upload V2: {exc}")


def pull_prompts_from_hub(client: Client) -> dict:
    """Pull prompts from LangSmith Prompt Hub, with local fallback for demos."""
    prompts = {}
    try:
        prompts[PROMPT_V1_NAME] = client.pull_prompt(PROMPT_V1_NAME)
        print(f"Pulled '{PROMPT_V1_NAME}' from Hub")
    except Exception as exc:
        prompts[PROMPT_V1_NAME] = PROMPT_V1
        print(f"Using local fallback for '{PROMPT_V1_NAME}': {exc}")

    try:
        prompts[PROMPT_V2_NAME] = client.pull_prompt(PROMPT_V2_NAME)
        print(f"Pulled '{PROMPT_V2_NAME}' from Hub")
    except Exception as exc:
        prompts[PROMPT_V2_NAME] = PROMPT_V2
        print(f"Using local fallback for '{PROMPT_V2_NAME}': {exc}")

    return prompts


def get_prompt_version(request_id: str) -> str:
    """Route a request id deterministically to V1 or V2 using MD5 parity."""
    hash_int = int(hashlib.md5(request_id.encode("utf-8")).hexdigest(), 16)
    return PROMPT_V1_NAME if hash_int % 2 == 0 else PROMPT_V2_NAME


@traceable(name="ab-rag-query", tags=["ab-test", "step2"])
def ask_ab(retriever, llm, prompt, question: str, version: str) -> dict:
    """Run one RAG request with the routed prompt version."""
    docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in docs]
    answer = (prompt | llm | StrOutputParser()).invoke({
        "context": "\n\n".join(contexts),
        "question": question,
    })
    return {
        "question": question,
        "answer": answer,
        "version": version,
        "contexts": contexts,
    }


def setup_vectorstore():
    embeddings = get_embeddings()
    text = load_knowledge_base()
    chunks = split_text(text, chunk_size=500, chunk_overlap=50)
    return build_vectorstore(chunks, embeddings)


def main():
    print("=" * 60)
    print("  Step 2: Prompt Hub & A/B Routing")
    print("=" * 60)

    if not config.validate():
        sys.exit(1)

    client = Client(api_key=config.LANGSMITH_API_KEY)
    push_prompts_to_hub(client)
    prompts = pull_prompts_from_hub(client)

    vectorstore = setup_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = get_llm()

    v1_count, v2_count = 0, 0
    for i, question in enumerate(SAMPLE_QUESTIONS):
        request_id = f"req-{i:04d}"
        version_key = get_prompt_version(request_id)
        version_tag = "v1" if version_key == PROMPT_V1_NAME else "v2"
        prompt = prompts[version_key]

        result = ask_ab(retriever, llm, prompt, question, version_tag)
        if version_tag == "v1":
            v1_count += 1
        else:
            v2_count += 1

        print(f"[{i + 1:02d}] [prompt-{version_tag}] {question[:55]}...")
        print(f"       A: {result['answer'][:90]}\n")

    print(f"\nRouting: V1={v1_count} questions | V2={v2_count} questions | Total={len(SAMPLE_QUESTIONS)}")
    print("Step 2 complete. Check Prompt Hub and LangSmith traces.")


if __name__ == "__main__":
    main()
