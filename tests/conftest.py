import sys
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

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
    session_id = "session-id"
    yield session_id
    
    client.delete(f"/api/v1/endpoints/session/{session_id}")


@pytest.fixture(scope="session")
def sample_pdf_path():
    path = Path(__file__).resolve().parent / "test_storage" / "pdfs" / "sample.pdf"
    if not path.exists():
        pytest.fail(
            f"Test fixture PDF missing at path: {path}. "
            "Please add a 'sample.pdf' file inside 'tests/test_storage/pdfs/' directory."
        )
    return path