import importlib.util
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fastapi.middleware.cors import CORSMiddleware



PROJECT_DIR = Path(__file__).resolve().parent
MODULE_PATH = PROJECT_DIR / "rag-aws.py"

spec = importlib.util.spec_from_file_location("rag_aws_module", MODULE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to load module from {MODULE_PATH}")

rag_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag_module)


class QuestionRequest(BaseModel):
    question: str


app = FastAPI(title="Harshal RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

@app.get("/")
async def root():
    return {
        "status": "ok",
        "message": "Harshal RAG API is running.",
    }


@app.post("/ask")
async def ask_question(payload: QuestionRequest):
    question = payload.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = rag_module.rag_answer(question)
    return {
        "question": question,
        "answer": answer,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
