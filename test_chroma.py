
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# Connect to existing ChromaDB
vector_db = Chroma(
    collection_name="cold-chain-sop",
    embedding_function=embeddings,
    persist_directory="./data/chroma_db"
)

# Test retrieval
query = "What should be done when cargo temperature exceeds the safe limit?"

results = vector_db.similarity_search(query, k=3)

print("\nRetrieved SOP documents:\n")

for i, doc in enumerate(results, start=1):
    print(f"\nResult {i}:")
    print(doc.page_content)
    print("Metadata:", doc.metadata)
