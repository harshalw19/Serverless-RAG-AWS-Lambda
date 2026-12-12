from pinecone import Pinecone

from settings import INDEX_NAME, get_pinecone_api_key

client = Pinecone(api_key=get_pinecone_api_key())
index = client.index(INDEX_NAME)


if __name__ == "__main__":
    print(f"Connected to Pinecone index: {INDEX_NAME}")
