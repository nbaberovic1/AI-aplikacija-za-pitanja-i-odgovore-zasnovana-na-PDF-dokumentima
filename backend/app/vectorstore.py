import os
import shutil
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from app.config import VECTOR_DB_DIR

if os.path.exists(VECTOR_DB_DIR):
    shutil.rmtree(VECTOR_DB_DIR)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True, "batch_size": 16}
)

vector_store = Chroma(
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"},
    persist_directory=str(VECTOR_DB_DIR)
)
