from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(
        ..., 
        min_length=2, 
        description="User query related to the uploaded document"
    )
    session_id: str = Field(
        ..., 
        description="Unique UUID identifier for the user session"
    )
    top_k: int = Field(
        default=3, 
        ge=1, 
        le=10, 
        description="Number of relevant chunks to retrieve from the vector store"
    )
"""
class SourceResponse(BaseModel):
    doc_id: str
    file_name: str
    page: str | int
    content_type: str
    score: float
"""

class QueryResponse(BaseModel):
    answer: str
    has_answer: bool = True
    used_pages: list[int] = []


class IngestResponse(BaseModel):
    message: str
    status: str
    session_id: str
    doc_id: str
    file_name: str
    total_pages: int
    total_chunks: int
    images_extracted: int

class DeleteSessionResponse(BaseModel):
    message: str = Field(...)
    session_id: str = Field(...)