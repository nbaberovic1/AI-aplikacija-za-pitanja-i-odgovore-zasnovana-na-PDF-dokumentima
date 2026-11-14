from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.endpoints.rag import router as rag_router

app = FastAPI(
    title="Multimodal RAG API",
    description="Backend service for analyzing PDF documents and images using Gemini LLM",
    version="1.0.0"
)

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Configure CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Register API routers under the /api/v1 prefix
app.include_router(rag_router, prefix="/api/v1", tags=["RAG"])


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "service": "Multimodal RAG API"}