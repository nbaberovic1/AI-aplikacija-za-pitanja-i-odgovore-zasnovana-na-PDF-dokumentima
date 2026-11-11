from pathlib import Path

TEST_SESSION_ID = "session-id"


def test_upload_invalid_file_type(client):
    response = client.post(
        "/api/v1/upload",
        files={"file": ("test.txt", b"Hello text content", "text/plain")},
        data={"session_id": TEST_SESSION_ID},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported file format. Only PDF files are allowed."