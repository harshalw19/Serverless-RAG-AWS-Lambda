import os
import re
from pathlib import Path

from pinecone import Pinecone, TextQuery
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-2-lite-v1:0")
BASE_DIR = Path(__file__).resolve().parent
PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
INDEX_NAME = "hw-ppf-chat-index"
NAMESPACE = "resume"

# Open the Pinecone doc index created from the resume.
pc = Pinecone(api_key=PINECONE_API_KEY)
if not pc.has_index(INDEX_NAME):
    raise ValueError(f"Pinecone index '{INDEX_NAME}' does not exist.")
index = pc.index(INDEX_NAME)

model = init_chat_model(
    MODEL_ID,
    model_provider="bedrock_converse",
    temperature=0,
)

prompt = ChatPromptTemplate.from_template(
    """
Answer the question using ONLY the context below. If the message is a generic greeting, respond politely. If the context doesn't contain the answer, say "I can only provide information about Harshal. Please ask me something related to Harshal."

Keep the answer concise and quote facts directly. Use correct grammar and punctuation. Format the answer as readable Markdown: use separate paragraphs for separate ideas, put each list item on its own line, and leave a blank line between paragraphs. Avoid one long run-on paragraph and excessive blank lines.

Context:
{context}

Question: {question}
"""
)


def format_response(response: str) -> str:
    """Normalize whitespace while preserving Markdown paragraph and list breaks."""
    response = response.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in response.splitlines()]
    response = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", response).strip()


def rag_answer(question: str) -> str:
    results = index.documents.search(
        namespace=NAMESPACE,
        top_k=3,
        score_by=[TextQuery(query=question, fields=["chunk_text"])],
        include_fields=["chunk_text", "title"],
    )

    context = "\n\n".join(
        match.get("chunk_text", "")
        for match in results.matches
        if match.get("chunk_text")
    )

    if not context:
        context = "No relevant resume context was found in the Pinecone index."

    chain = prompt | model
    response = chain.invoke({"context": context, "question": question}).content
    return format_response(response)


if __name__ == "__main__":
    sample_questions = [
        "Where is Harshal Based?",
        "How many years of experience does Harshal have?",
        "What is Kubernetes?",
        "What was the last question I asked?",
    ]

    for question in sample_questions:
        print(rag_answer(question))
