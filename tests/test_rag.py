from pathlib import Path
import uuid
from app.vectorstore import vector_store

def test_upload_invalid_file_type(client, test_session_id):
    response = client.post(
        "/api/v1/upload",
        files={"file": ("test.txt", b"Hello text content", "text/plain")},
        data={"session_id": test_session_id},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported file format. Only PDF files are allowed."

def test_upload_pdf_success(client, sample_pdf_path, test_session_id):
    with open(sample_pdf_path(), "rb") as f:
        response = client.post(
            "/api/v1/upload",
            files={"file": ("sample.pdf", f, "application/pdf")},
            data={"session_id": test_session_id},
        )

    assert response.status_code == 201
    data = response.json()
    assert data["session_id"] == test_session_id
    assert data["status"] == "success"
    assert data["images_extracted"] == 1

    pdf_session_dir = Path("backend/storage/pdfs") / test_session_id
    images_session_dir = Path("backend/storage/images") / test_session_id

    assert pdf_session_dir.exists() and pdf_session_dir.is_dir()
    assert images_session_dir.exists() and images_session_dir.is_dir()
    assert len(list(pdf_session_dir.glob("*"))) == 1
    assert len(list(images_session_dir.glob("*"))) == 1

    chroma_results = vector_store.get(where={"session_id": test_session_id})
    
    assert chroma_results["ids"] is not None
    assert len(chroma_results["ids"]) > 0

def test_query_rag_success(client, ingested_session):
    response = client.post(
        "/api/v1/query",
        json={
            "session_id": ingested_session,
            "query": "What is the main topic of this document?",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert isinstance(data["answer"], str)
    assert "used_pages" in data
    assert isinstance(data["used_pages"], list)
    assert "has_answer" in data
    assert data["has_answer"] == True

def test_delete_session_success(client, ingested_session):
    """Tests if the DELETE endpoint successfully removes the session associated resources."""
    pdf_dir = Path("backend/storage/pdfs") / ingested_session
    images_dir = Path("backend/storage/images") / ingested_session

    assert pdf_dir.exists() or images_dir.exists()

    response = client.delete(f"/api/v1/session/{ingested_session}")
    assert response.status_code == 200

    assert not pdf_dir.exists()
    assert not images_dir.exists()

    chroma_results = vector_store.get(where={"session_id": ingested_session})
    assert len(chroma_results["ids"]) == 0

def test_session_isolation(client, ingested_session):
    """Tests that querying with a different session ID does not return data from another session."""
    isolated_session_id = f"isolated-{uuid.uuid4().hex[:8]}"

    response = client.post(
        "/api/v1/query",
        json={
            "query": "Šta je glavna tema ovog dokumenta?",
            "session_id": isolated_session_id
        },
    )

    assert response.status_code == 200

    data = response.json()
    if "used_pages" in data:
        assert len(data["used_pages"]) == 0
    if "has_answer" in data:
        assert data["has_answer"] is False

def test_query_nonexistent_session(client):
    """Tests that querying with a non-existent session ID returns an appropriate response."""
    fake_session_id = f"nonexistent-{uuid.uuid4().hex[:8]}"

    response = client.post(
        "/api/v1/query",
        json={
            "session_id": fake_session_id,
            "query": "Ima li ovdje ikakvih podataka?",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "has_answer" in data
    assert data["has_answer"] is False
    assert "used_pages" in data
    assert len(data["used_pages"]) == 0

def test_delete_nonexistent_session(client):
    """Tests that deleting a non-existent session does not raise FileNotFoundError / 500."""
    fake_session_id = f"nonexistent-{uuid.uuid4().hex[:8]}"

    response = client.delete(f"/api/v1/session/{fake_session_id}")

    assert response.status_code == 200
