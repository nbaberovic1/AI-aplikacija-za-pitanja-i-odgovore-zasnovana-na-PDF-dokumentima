import os
import pymupdf
import pytest
import backend.app.services.ingestion as ingestion
from pathlib import Path
from unittest.mock import patch, mock_open
from fastapi import UploadFile
#from backend.app.config import PDFS_DIR

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_STORAGE_DIR = os.path.join(TESTS_DIR, "test_storage")
TEST_PDFS_DIR = os.path.join(TEST_STORAGE_DIR, "pdfs")

PDF_PATH = os.path.join(TEST_PDFS_DIR, "attention_paper.pdf")
PDF_S_PATH = os.path.join(TEST_PDFS_DIR, "12345_attention_paper.pdf")  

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

        result = ingestion.save_and_process_uploaded_pdf(file=upload_file, session_id="12345")

    assert result["status"] == "success"
    assert result["total_pages"] == 15
    assert result["total_chunks"] == 69
    assert result["doc_id"] == "12345_attention_paper"       
    assert result["file_name"] == Path(PDF_PATH).name
    assert result["images_extracted"] == 6

    assert mock_vision_llm.invoke.called
    assert mock_vector_store.add_documents.called

    saved_images = list(Path(os.path.join(tmp_img_dir, "12345")).glob("*"))
    assert len(saved_images) == 6

def test_save_pdf(tmp_path, monkeypatch):
    tmp_pdf_dir = tmp_path / "pdfs"
    tmp_pdf_dir.mkdir()
    monkeypatch.setattr("backend.app.services.ingestion.PDFS_DIR", str(tmp_pdf_dir))
    with open(PDF_PATH, "rb") as pdf_file:
            upload_file = UploadFile(filename=Path(PDF_PATH).name, file=pdf_file)
    
            destination_path = ingestion.save_pdf(file=upload_file, session_id="12345")

    assert os.path.exists(destination_path)
    assert Path(destination_path).name == "12345_attention_paper.pdf"
    try:
        pdf_doc = pymupdf.open(destination_path)
        num_pages = len(pdf_doc)
        assert num_pages == 15
    except Exception as e:
        pytest.fail(f"Error occurred while opening PDF: {e}")

def test_extract_structured_text_from_pdf():

    chunked_documents, chunk_ids = ingestion.extract_structured_text_from_pdf(PDF_S_PATH, session_id="12345")
    assert len(chunked_documents) == 63
    assert len(chunk_ids) == 63

    chunk_0_metadata = chunked_documents[0].metadata
    assert chunk_0_metadata["session_id"] == "12345"
    assert chunk_0_metadata["doc_id"] == "12345_attention_paper"
    assert chunk_0_metadata["page"] == 1
    assert chunk_0_metadata["content_type"] == "structured_text"
    assert chunk_0_metadata["file_name"] == "attention_paper.pdf"

    assert chunk_ids[0] == "p1_structured_text_chunk_0"

def test_extract_visuals_from_pdf(tmp_path, monkeypatch):
    tmp_img_dir = tmp_path / "images"
    tmp_img_dir.mkdir()

    monkeypatch.setattr("backend.app.services.ingestion.IMAGES_DIR", str(tmp_img_dir))

    visuals, num_pages = ingestion.extract_visuals_from_pdf(PDF_S_PATH, "12345")

    assert num_pages == 15
    assert len(visuals) == 6
    assert visuals[0]["doc_id"] == "12345_attention_paper"
    assert os.path.exists(visuals[0]["path"])
    assert visuals[0]["file_name"] == "attention_paper.pdf"
    assert visuals[0]["page"] == 3
    assert visuals[0]["type"] == "image"

    saved_images = list(Path(os.path.join(tmp_img_dir, "12345")).glob("*"))
    assert len(saved_images) == 6

@patch("backend.app.services.ingestion.vision_llm")
def test_summarize_visuals(mock_vision_llm, tmp_path, monkeypatch):
    mock_vision_llm.invoke.return_value.content = "Ovo je slika (testni opis)."
     
    tmp_img_dir = tmp_path / "images"
    tmp_img_dir.mkdir()
    
    monkeypatch.setattr("backend.app.services.ingestion.IMAGES_DIR", str(tmp_img_dir))
    
    visuals, num_pages = ingestion.extract_visuals_from_pdf(PDF_S_PATH, "12345")
    image_documents, image_ids = ingestion.summarize_visuals(visuals, session_id="12345")

    assert len(image_documents) == 6
    assert len(image_ids) == 6

    for doc in image_documents:
        assert doc.metadata["session_id"] == "12345"
        assert doc.metadata["doc_id"] == "12345_attention_paper"
        assert doc.metadata["file_name"] == "attention_paper.pdf"
        assert doc.page_content == f"[VIZUELNI SADRŽAJ]: Ovo je slika (testni opis)."
        assert os.path.exists(doc.metadata["image_url"][1:])

    assert image_ids[0].startswith("p3_image_xref")

def test_save_and_process_uploaded_pdf_error(monkeypatch):

    monkeypatch.setattr("backend.app.services.ingestion.PDFS_DIR", str(PDF_PATH))
    with open(PDF_PATH, "rb") as pdf_file:
        upload_file = UploadFile(filename=Path(PDF_PATH).name, file=pdf_file)
    
        result = ingestion.save_and_process_uploaded_pdf(file=upload_file, session_id="12345")

    assert result["status"] == "error"

