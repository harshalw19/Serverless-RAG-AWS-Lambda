from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum
from pydantic import BaseModel

import rag_aws
from settings import get_cors_origins


class QuestionRequest(BaseModel):
    question: str


app = FastAPI(title="Harshal RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/")
async def root():
    return {
        "status": "ok",
        "message": "Harshal RAG API is running.",
    }


@app.post("/ask")
def ask_question(payload: QuestionRequest):
    # Plain `def` (not async): rag_answer makes blocking Pinecone and Bedrock
    # calls, so FastAPI runs it in a worker thread instead of the event loop.
    question = payload.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = rag_aws.rag_answer(question)
    return {
        "question": question,
        "answer": answer,
    }


# AWS Lambda entry point (configure the function handler as "app.handler").
# Works behind API Gateway (REST or HTTP API) and Lambda Function URLs.
handler = Mangum(app, lifespan="off")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
