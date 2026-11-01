import os
import pytest
import backend.app.services.ingestion
from pathlib import Path
from unittest.mock import patch, mock_open
from fastapi import UploadFile
from backend.app.services.ingestion import save_and_process_uploaded_pdf
from backend.app.config import PDFS_DIR

PDF_PATH = os.path.join(PDFS_DIR, "attention_paper.pdf")  

@patch("backend.app.services.ingestion.vector_store")
@patch("backend.app.services.ingestion.vision_llm")
def test_save_and_process_uploaded_pdf(mock_vision_llm, mock_vector_store, tmp_path, monkeypatch):

    mock_vision_llm.invoke.return_value.content = "Ovo je lažni opis slike za test."

    tmp_pdf_dir = tmp_path / "pdfs"
    tmp_img_dir = tmp_path / "images"
    tmp_pdf_dir.mkdir()
    tmp_img_dir.mkdir()

    monkeypatch.setattr("backend.app.services.ingestion.PDFS_DIR", str(tmp_pdf_dir))
    monkeypatch.setattr("backend.app.services.ingestion.IMAGES_DIR", str(tmp_img_dir))

    with open(PDF_PATH, "rb") as pdf_file:
        upload_file = UploadFile(filename=Path(PDF_PATH).name, file=pdf_file)

        result = save_and_process_uploaded_pdf(file=upload_file, session_id="12345")

    assert result["status"] == "success"
    assert result["total_pages"] == 15
    assert result["total_chunks"] == 69
    assert result["doc_id"] == "12345_attention_paper"       
    assert result["file_name"] == Path(PDF_PATH).name
    assert result["images_extracted"] == 6

    assert mock_vision_llm.invoke.called
    assert mock_vector_store.add_documents.called

    saved_images = list(tmp_img_dir.glob("*"))
    assert len(saved_images) == 6