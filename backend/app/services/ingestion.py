import pymupdf
import requests
import os
import numpy as np
import pymupdf4llm
from pathlib import Path
from app.config import STORAGE_DIR, PDFS_DIR
from fastapi import UploadFile

def save_pdf(file: UploadFile, session_id: str) -> str:
    original_name = Path(file.filename).stem
    ext = Path(file.filename).suffix or ".pdf"
        
    unique_filename = f"{session_id}_{original_name}{ext}"
    destination_path = os.path.join(PDFS_DIR, unique_filename)
    
    with open(destination_path, "wb") as buffer:
        buffer.write(file.file.read())

    return destination_path

def process_pdf(file_path: str, session_id: str) -> dict:


    
    return {
    }

def save_and_process_uploaded_pdf(file: UploadFile, session_id: str) -> dict:
    destination_path = save_pdf(file, session_id)
    return process_pdf(destination_path, session_id)
