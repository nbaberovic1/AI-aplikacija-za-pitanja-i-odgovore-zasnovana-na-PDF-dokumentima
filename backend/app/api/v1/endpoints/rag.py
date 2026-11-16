import uuid
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from app.schemas.rag import QueryRequest, QueryResponse, IngestResponse, DeleteSessionResponse
from app.services.ingestion import save_and_process_uploaded_pdf
from app.services.rag_chain import rag_query
from app.services.session import delete_session_data

router = APIRouter()

@router.post(
    "/upload", 
    response_model=IngestResponse, 
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a PDF document for a session"
)
async def upload_document(
    file: UploadFile = File(...),
    session_id: str = Form(...)
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Only PDF files are allowed."
        )

    try:
        result = save_and_process_uploaded_pdf(
            file = file,
            session_id=session_id
        )

        return IngestResponse(
            message ="Document processed and indexed successfully.",
            status = result.get("status", "success"),
            session_id = session_id,
            file_name = file.filename,
            total_chunks = result.get("total_chunks", 0),
            doc_id = result.get("doc_id", str(uuid.uuid4())),
            total_pages = result.get("total_pages", 0),
            images_extracted = result.get("images_extracted", 0)
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the document: {str(e)}"
        )

@router.post(
    "/query", 
    response_model=QueryResponse, 
    status_code=status.HTTP_200_OK,
    summary="Query the RAG chain for a specific session"
)
async def query_rag(payload: QueryRequest):
    try:
        result = rag_query(
            query=payload.query, 
            session_id=payload.session_id, 
            top_k=payload.top_k
        )
        
        return QueryResponse(
            answer=result["answer"],
            has_answer=result["has_answer"],
            used_pages=result["used_pages"]
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while generating the answer: {str(e)}"
        )

@router.delete(
    "/session/{session_id}",
    response_model=DeleteSessionResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete all data and storage for a specific session",
)
async def clear_session(session_id: str):
    try:
        delete_session_data(session_id)
        return DeleteSessionResponse(
            message="Session vectors and associated file storage (images & pdfs) deleted successfully.",
            session_id=session_id
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while cleaning up session data: {str(e)}"
        )