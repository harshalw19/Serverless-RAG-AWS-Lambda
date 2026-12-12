# Serverless-RAG-AWS-Lambda
Serverless RAG using AWS Bedrock, Lambda, etc.

Resume Q&A API: FastAPI + Amazon Bedrock (Nova 2 Lite via LangChain) + Pinecone
(integrated embeddings). Runs locally with uvicorn and on AWS Lambda through Mangum.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # fill in PINECONE_API_KEY and AWS_REGION
python app.py          # or: uvicorn app:app --reload
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"Where is Harshal based?"}'
```

Bedrock calls use your normal AWS credentials (profile or env vars).

## Lambda

- Handler: `app.handler`
- Package: `requirements.txt` plus the `*.py` files
- Environment variables:

| Variable | Purpose | Default |
| --- | --- | --- |
| `PINECONE_API_KEY_SSM_PARAM` | Name of an SSM SecureString holding the Pinecone key (recommended on Lambda) | none |
| `PINECONE_API_KEY` | Pinecone key as a plain env var (takes precedence; fine locally) | none |
| `PINECONE_INDEX_NAME` | Pinecone index | `hw-ppf-chat-index` |
| `PINECONE_NAMESPACE` | Pinecone namespace | `resume` |
| `MODEL_ID` | Bedrock model / inference profile | `us.amazon.nova-2-lite-v1:0` |
| `CORS_ALLOW_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:5500` |

The function's IAM role needs `bedrock:InvokeModel` on the model, and
`ssm:GetParameter` (plus `kms:Decrypt` for a customer-managed key) on the
Pinecone parameter if you use SSM.

## Re-index the resume

```bash
python index_pinecone.py
```
