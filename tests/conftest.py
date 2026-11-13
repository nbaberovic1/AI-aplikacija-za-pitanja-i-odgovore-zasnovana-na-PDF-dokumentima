import sys
import pytest
from pathlib import Path
from fastapi.testclient import TestClient
import uuid

backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.main import app

@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture(scope="session")
def test_session_id(client):
    session_id = f"session-{uuid.uuid4().hex[:8]}"
    yield session_id
    
    client.delete(f"api/v1/session/{session_id}")

@pytest.fixture
def sample_pdf_path():

    def get_sample_pdf_path(filename: str = "sample.pdf") -> Path:
        path = Path(__file__).resolve().parent / "test_storage" / "pdfs" / filename
        if not path.exists():
            pytest.fail(
                f"Test fixture PDF missing at path: {path}. "
                "Please add a PDF file inside 'tests/test_storage/pdfs/' directory."
            )
        return path

    yield get_sample_pdf_path

@pytest.fixture(scope="function")
def ingested_session(client, sample_pdf_path):
    """
    Fixture to create a session with an ingested PDF for testing.
    """
    session_id = f"session-{uuid.uuid4().hex[:8]}"

    with open(sample_pdf_path("sample_small.pdf"), "rb") as f:
        response = client.post(
            "/api/v1/upload",
            files={"file": ("sample_small.pdf", f, "application/pdf")},
            data={"session_id": session_id},
        )
    assert response.status_code == 201, f"Setup ingestija nije uspjela: {response.text}"

    yield session_id

    client.delete(f"/api/v1/session/{session_id}")