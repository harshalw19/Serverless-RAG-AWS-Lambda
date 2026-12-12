"""Runtime configuration shared by the API, the RAG chain and the indexing script.

Everything is read from environment variables so the same code runs locally
(values from a .env file) and on AWS Lambda (values from the function config).
"""

import os
from functools import lru_cache

from dotenv import load_dotenv

# No-op on Lambda (there is no .env file in the package); handy locally.
load_dotenv()

INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "hw-ppf-chat-index")
NAMESPACE = os.environ.get("PINECONE_NAMESPACE", "resume")
MODEL_ID = os.environ.get("MODEL_ID", "us.amazon.nova-2-lite-v1:0")


@lru_cache(maxsize=1)
def get_pinecone_api_key() -> str:
    """Return the Pinecone API key.

    Lookup order:
    1. PINECONE_API_KEY (plain env var, convenient for local runs).
    2. PINECONE_API_KEY_SSM_PARAM: name of an SSM Parameter Store
       SecureString holding the key (recommended on Lambda). The value is
       fetched once per container and cached for warm invocations.
    """
    key = os.environ.get("PINECONE_API_KEY")
    if key:
        return key

    param_name = os.environ.get("PINECONE_API_KEY_SSM_PARAM")
    if param_name:
        import boto3  # Imported lazily: only needed for the SSM path.

        ssm = boto3.client("ssm")
        response = ssm.get_parameter(Name=param_name, WithDecryption=True)
        return response["Parameter"]["Value"]

    raise RuntimeError(
        "Pinecone API key not configured. Set PINECONE_API_KEY, or set "
        "PINECONE_API_KEY_SSM_PARAM to the name of an SSM SecureString parameter."
    )


def get_cors_origins() -> list[str]:
    """Comma-separated CORS_ALLOW_ORIGINS, defaulting to the local frontend."""
    raw = os.environ.get("CORS_ALLOW_ORIGINS", "http://localhost:5500")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]
