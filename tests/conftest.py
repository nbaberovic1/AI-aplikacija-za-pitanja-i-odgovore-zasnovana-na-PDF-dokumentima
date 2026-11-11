import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def sample_pdf_path():
    path = Path(__file__).resolve().parent / "test_storage" / "pdfs" / "sample.pdf"
    if not path.exists():
        pytest.fail(
            f"Test fixture PDF missing at path: {path}. "
            "Please add a 'sample.pdf' file inside 'tests/test_storage/pdfs/' directory."
        )
    return path