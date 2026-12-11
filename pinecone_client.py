import os

from pinecone import Pinecone

index_name = os.getenv("PINECONE_INDEX_NAME", "hw-ppf-chat-index")
client = Pinecone(api_key="pcsk_wokRV_5H9WMiidumkBgrZm41gvFiyBGoteqgwihbRAGJ71MjmQzctbQpsXQqxQvS9AFGc")
index = client.Index(index_name)


if __name__ == "__main__":
    print(f"Connected to Pinecone index: {index_name}")