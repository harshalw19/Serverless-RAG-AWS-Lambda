from pinecone import Pinecone
from langchain_text_splitters import RecursiveCharacterTextSplitter

from settings import INDEX_NAME, NAMESPACE, get_pinecone_api_key

# Load documents
with open("resume.txt", "r", encoding="utf-8") as f:
    docs = [f.read()]

# Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=10000,
    chunk_overlap=50,
)
chunks = splitter.create_documents(docs)

# Connect to Pinecone
pc = Pinecone(api_key=get_pinecone_api_key())
if not pc.has_index(INDEX_NAME):
    raise ValueError(f"Pinecone index '{INDEX_NAME}' does not exist.")

index = pc.index(INDEX_NAME)

# Prepare schema-matching document records. The live index uses server-side embedding
# on the `chunk_text` field and stores `title` as a searchable string field.
documents = []
for i, chunk in enumerate(chunks):
    documents.append({
        "_id": f"resume-chunk-{i}",
        "title": f"Resume Chunk {i + 1}",
        "chunk_text": chunk.page_content,
    })

index.documents.upsert(namespace=NAMESPACE, documents=documents)

print(f"Successfully indexed {len(documents)} chunks in Pinecone!")
