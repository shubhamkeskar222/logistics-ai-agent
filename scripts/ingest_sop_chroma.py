
import os
import hashlib
import json
from pathlib import Path

import pandas as pd
import pypdf

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ==========================================
# 1. PATH RESOLUTION & SETUP
# ==========================================

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "true"

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent

load_dotenv(project_root / ".env")

# Policy documents directory
policy_dir = project_root / "data" / "policy"
policy_dir.mkdir(parents=True, exist_ok=True)

# Persistent ChromaDB directory
chroma_path = Path(
    os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
)

if not chroma_path.is_absolute():
    chroma_path = project_root / chroma_path

chroma_path.mkdir(parents=True, exist_ok=True)

# Hash cache
cache_dir = project_root / "data" / "cache"
cache_dir.mkdir(parents=True, exist_ok=True)

HASH_CACHE_FILE = cache_dir / "chroma_ingestion_hash_cache.json"

hash_cache = {}

if HASH_CACHE_FILE.exists():

    try:

        with open(HASH_CACHE_FILE, "r", encoding="utf-8") as f:
            hash_cache = json.load(f)

    except (json.JSONDecodeError, OSError) as e:

        print(f"Warning: Could not read hash cache: {e}")
        hash_cache = {}


# ==========================================
# 2. LOCAL EMBEDDING MODEL
# ==========================================

embedding_model = os.getenv(
    "Local_Embedding_Model",
    "BAAI/bge-m3"
).strip()

print(f"Loading embedding model: {embedding_model}")

embeddings = HuggingFaceEmbeddings(
    model_name=embedding_model,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# ==========================================
# 3. CHROMADB INITIALIZATION
# ==========================================

COLLECTION_NAME = "cold-chain-sop"

print(f"Connecting to ChromaDB: {chroma_path}")

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(chroma_path)
)

print("ChromaDB initialized successfully.")


# ==========================================
# 4. DOCUMENT PARSING AND CHUNKING
# ==========================================

def parse_and_chunk_document(doc_path: Path) -> list[Document]:

    ext = doc_path.suffix.lower()

    raw_chunks = []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=60
    )

    # Markdown
    if ext == ".md":

        headers_to_split_on = [
            ("#", "Header_1"),
            ("##", "Header_2"),
            ("###", "Header_3")
        ]

        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on
        )

        raw_text = doc_path.read_text(encoding="utf-8")

        header_docs = md_splitter.split_text(raw_text)

        raw_chunks = text_splitter.split_documents(header_docs)

    # Text
    elif ext == ".txt":

        raw_text = doc_path.read_text(encoding="utf-8")

        raw_docs = [
            Document(page_content=raw_text)
        ]

        raw_chunks = text_splitter.split_documents(raw_docs)

    # PDF
    elif ext == ".pdf":

        pdf_docs = []

        try:

            with open(doc_path, "rb") as f:

                reader = pypdf.PdfReader(f)

                for page_num, page in enumerate(reader.pages):

                    page_text = page.extract_text()

                    if page_text and page_text.strip():

                        pdf_docs.append(
                            Document(
                                page_content=page_text,
                                metadata={
                                    "page_number": page_num + 1
                                }
                            )
                        )

            raw_chunks = text_splitter.split_documents(pdf_docs)

        except Exception as e:

            print(f"PDF parsing error ({doc_path.name}): {e}")

            return []

    # CSV and Excel
    elif ext in [".csv", ".xlsx"]:

        try:

            df = (
                pd.read_csv(doc_path)
                if ext == ".csv"
                else pd.read_excel(doc_path)
            )

        except Exception as e:

            print(f"Table reading error ({doc_path.name}): {e}")

            return []

        for idx, row in df.iterrows():

            row_dict = row.to_dict()

            row_items = [
                f"{str(col)}: {str(val)}"
                for col, val in row_dict.items()
                if pd.notna(val) and str(val).strip() != ""
            ]

            if row_items:

                row_text = " | ".join(row_items)

                raw_chunks.append(
                    Document(
                        page_content=row_text,
                        metadata={
                            "row_index": int(idx)
                        }
                    )
                )

    # Remove empty chunks
    valid_chunks = []

    for chunk in raw_chunks:

        clean_text = chunk.page_content.strip()

        if clean_text:

            chunk.page_content = clean_text

            valid_chunks.append(chunk)

    return valid_chunks


# ==========================================
# 5. DISCOVER POLICY DOCUMENTS
# ==========================================

target_patterns = [
    "*.md",
    "*.txt",
    "*.pdf",
    "*.csv",
    "*.xlsx"
]

current_files = {}

for pattern in target_patterns:

    for file_path in policy_dir.glob(pattern):

        current_files[file_path.name] = file_path

print(
    f"Found {len(current_files)} policy document(s) "
    f"in {policy_dir}"
)


# ==========================================
# 6. INCREMENTAL INGESTION
# ==========================================

updated_cache = {}

cache_modified = False

cached_filenames = set(hash_cache.keys())

current_filenames = set(current_files.keys())

deleted_files = cached_filenames - current_filenames


# ==========================================
# 6A. HANDLE DELETED DOCUMENTS
# ==========================================

for deleted_file in deleted_files:

    print(f"Deleted document detected: {deleted_file}")

    try:

        vector_store.delete(
            where={"source_file": deleted_file}
        )

        cache_modified = True

        print(f"Removed vectors for: {deleted_file}")

    except Exception as e:

        print(f"Failed to remove {deleted_file}: {e}")

        # Retain failed deletion in cache so it can retry
        updated_cache[deleted_file] = hash_cache[deleted_file]


# ==========================================
# 6B. PROCESS NEW OR MODIFIED DOCUMENTS
# ==========================================

for file_name, file_path in current_files.items():

    file_bytes = file_path.read_bytes()

    file_hash = hashlib.md5(file_bytes).hexdigest()

    # Skip unchanged documents
    if hash_cache.get(file_name) == file_hash:

        updated_cache[file_name] = file_hash

        print(f"Skipped unchanged document: {file_name}")

        continue

    print(f"Processing document: {file_name}")

    try:

        # Extract and chunk document
        chunks = parse_and_chunk_document(file_path)

        # Remove old vectors before replacing the document
        vector_store.delete(
            where={"source_file": file_name}
        )

        # Handle empty documents
        if not chunks:

            print(f"No valid chunks found: {file_name}")

            # Do not retain the old hash.
            # The document will be retried next time.
            cache_modified = True

            continue

        explicit_ids = []

        # Add metadata
        for idx, chunk in enumerate(chunks):

            chunk.metadata["source_file"] = file_name

            chunk.metadata["file_format"] = (
                file_path.suffix.replace(".", "").upper()
            )

            chunk.metadata["document_type"] = "Compliance Asset"

            explicit_ids.append(
                f"{file_name}-chunk-{idx}"
            )

        # Batch ingestion
        batch_size = 100

        total_chunks = len(chunks)

        print(f"Adding {total_chunks} chunks...")

        for i in range(0, total_chunks, batch_size):

            batch_docs = chunks[i:i + batch_size]

            batch_ids = explicit_ids[i:i + batch_size]

            vector_store.add_documents(
                documents=batch_docs,
                ids=batch_ids
            )

        # Update cache only after all batches succeed
        updated_cache[file_name] = file_hash

        cache_modified = True

        print(f"Successfully ingested: {file_name}")

    except Exception as e:

        print(f"Ingestion failed for {file_name}: {e}")

        # Do not update hash.
        # Next execution will retry this document.


# ==========================================
# 7. SAVE INGESTION CACHE
# ==========================================

if cache_modified:

    temp_cache_file = HASH_CACHE_FILE.with_suffix(".tmp")

    try:

        with open(temp_cache_file, "w", encoding="utf-8") as f:

            json.dump(
                updated_cache,
                f,
                indent=4
            )

        # Replace cache atomically
        temp_cache_file.replace(HASH_CACHE_FILE)

        print("Ingestion cache updated successfully.")

    except OSError as e:

        print(f"Failed to save ingestion cache: {e}")

else:

    print("No document changes detected.")


# ==========================================
# 8. FINAL STATUS
# ==========================================

print("\n==========================================")
print("SOP INGESTION SUMMARY")
print("==========================================")

print(f"Policy documents discovered: {len(current_files)}")
print(f"Documents tracked in cache: {len(updated_cache)}")
print(f"ChromaDB collection: {COLLECTION_NAME}")
print(f"ChromaDB location: {chroma_path}")

print("SOP ingestion process finished.")
