import os
from langchain_openai import ChatOpenAI
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Best free model on OpenRouter (LLaMA 3.3 70B)
OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free"

CONTEXTUALIZE_PROMPT = (
    "Given the chat history and the latest user question, "
    "reformulate the question as a standalone question if it references prior context. "
    "Otherwise return it as-is. Do NOT answer the question."
)

SYSTEM_PROMPT = """You are an expert AI assistant that answers questions strictly based on the uploaded PDF documents.

Rules:
- Answer ONLY from the context provided below.
- If the answer is not found, say: "I couldn't find this in the uploaded documents."
- Be precise, helpful, and cite the source document/page when relevant.

Context:
{context}"""


def create_rag_chain(retriever):
    llm = ChatOpenAI(
        model=OPENROUTER_MODEL,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0.1,
        default_headers={
            "HTTP-Referer": "https://github.com/ShreyashPatil530/rag-pdf-qa-bot",
            "X-Title": "RAG PDF Q&A Bot",
        },
    )

    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", CONTEXTUALIZE_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_prompt)

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)

    return create_retrieval_chain(history_aware_retriever, qa_chain)


def build_history(chat_history: list) -> list:
    messages = []
    for msg in chat_history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))
    return messages
