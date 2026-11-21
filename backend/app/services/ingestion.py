import time
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
import pymupdf
import os
import numpy as np
import pymupdf4llm
from pathlib import Path
from app.config import IMAGES_DIR, PDFS_DIR
from app.vectorstore import vector_store
from fastapi import UploadFile
from langchain_core.documents import Document
from tqdm import tqdm
from PIL import Image
import base64
from langchain_core.messages import HumanMessage
import io
from app.llm import vision_llm

def save_pdf(file: UploadFile, session_id: str) -> str:
    original_name = Path(file.filename).stem
    ext = Path(file.filename).suffix or ".pdf"
        
    unique_filename = f"{session_id}_{original_name}{ext}"
    session_dir = os.path.join(PDFS_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    destination_path = os.path.join(session_dir, unique_filename)
    
    with open(destination_path, "wb") as buffer:
        buffer.write(file.file.read())

    return destination_path

def extract_structured_text_from_pdf(filepath: str, session_id: str) -> list:
    #Extraction of text and tables by page into Markdown format
    pages = pymupdf4llm.to_markdown(
        doc=filepath,
        page_chunks=True,   
        write_images=False  
    )

    raw_documents = []
    # Extracting the original filename
    file_name = Path(filepath).name.split("_",1)[-1]  

    # Conversion into LangChain Document objects with metadata
    for page in pages:
        text_content = page.get("text", "")

        if not text_content.strip():
            continue

        doc = Document(
            page_content=text_content,
            metadata={
                "session_id": session_id,
                "doc_id": Path(filepath).stem,
                "page": page.get("metadata", {}).get("page_number", 1),
                "content_type": "structured_text",
                "file_name": file_name
            }
        )
        raw_documents.append(doc)

    markdown_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN,
        chunk_size=1000,
        chunk_overlap=150
    )

    chunked_documents = markdown_splitter.split_documents(raw_documents)

    chunk_ids = []
    for idx, doc in enumerate(chunked_documents):
        page = doc.metadata.get("page", 1)
        doc.metadata["index"] = idx
        chunk_ids.append(f"p{page}_structured_text_chunk_{idx}")

    return chunked_documents, chunk_ids

def extract_visuals_from_pdf(filepath: str, session_id: str) -> list:

    pdf_doc = pymupdf.open(filepath)
    session_images_dir = os.path.join(IMAGES_DIR, session_id)
    os.makedirs(session_images_dir, exist_ok=True)
    num_pages = len(pdf_doc)
    doc_id = Path(filepath).stem

    # Extracting the original filename
    file_name = Path(filepath).name.split("_",1)[-1]  

    saved_visuals = []

    # Extracting images and rendering pages based on conditions

    for page_num in tqdm(range(num_pages), desc="Processing PDF images"):

        # extracting images from the page
        page = pdf_doc[page_num]
        image_list = page.get_images(full=True)
        valid_raster_found = False

        for img in image_list:
            xref = img[0]
            base_image = pdf_doc.extract_image(xref)
            image_bytes = base_image["image"]

            if base_image["width"] < 50 or base_image["height"] < 50:
                continue  # Skip images that are too small

            image_filename = f"p{page_num + 1}_image_xref{xref}.{base_image['ext']}"
            image_path = os.path.join(session_images_dir, image_filename)

            with open(image_path, "wb") as img_file:
                img_file.write(image_bytes)

            saved_visuals.append({
                "doc_id": doc_id,
                "path": image_path,
                "page": page_num + 1,
                "type": "image",
                "file_name": file_name
            })
            valid_raster_found = True

        # Check for vector drawings on the page

        drawings = page.get_drawings()

        significant_drawings = [
            d for d in drawings 
            if pymupdf.Rect(d["rect"]).width > 40 and pymupdf.Rect(d["rect"]).height > 40
        ]

        has_vector_chart = len(significant_drawings) >= 5 # It is not 100% accurate

        text_length = len(page.get_text().strip())

        if has_vector_chart or (not valid_raster_found and text_length < 200):
            pix = page.get_pixmap(dpi=150)
            page_render_filename = f"p{page_num + 1}_page_render.png"
            page_render_path = os.path.join(session_images_dir, page_render_filename)
            pix.save(page_render_path)
            saved_visuals.append({
                "doc_id": doc_id,
                "path": page_render_path,
                "page": page_num + 1,
                "type": "page_render",
                "file_name": file_name
            })

    return saved_visuals, num_pages


# Resizing and encoding the image to base64 for sending to Gemini Vision
def encode_and_resize_image(image_path: str, max_size: int = 1024) -> str:
    with Image.open(image_path) as img:

        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        
        img.thumbnail((max_size, max_size))
        
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85) 
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

def summarize_image_with_gemini(image_path: str) -> str:
    if not os.path.exists(image_path):
        return ""
    
    try:
        image_base64 = encode_and_resize_image(image_path)
        
        prompt = (
            "Opši detaljno ovu sliku ili grafikon za RAG pretraživački sistem. "
            "1. Ako je grafikon ili dijagram, navedi sve ose, jedinice mjere, trendove i tačne vrijednosti. "
            "2. Ako sadrži tekst ili tabelu, prepiši ga u potpunosti. "
            "3. Budi precizan i fokusiran na tehničke činjenice."
        )

        message = HumanMessage(
                    content=[
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                        }
                    ]
        )
        
        # Snding the image and prompt to Gemini Vision for summarization
        response = vision_llm.invoke([message])
        
        return response.content
    
    except Exception as e:
        print(f"Greška pri obradi slike {image_path}: {e}")
        return ""

def summarize_visuals(visuals: list, session_id: str) -> list:
    
    image_documents = []
    image_ids = []

    for visual in visuals:
        img_path = visual["path"]

        # Getting the textual summary from Gemini
        try:
            summary_text = summarize_image_with_gemini(img_path)
        except Exception as img_err:
            print(f"Upozorenje: Preskačem opis slike {img_path} zbog greške: {img_err}")
            continue
        
        if not summary_text:
            continue

        # Creating a relative URL
        relative_image_url = f"/{visual['path'].replace('\\', '/')}"
        
        image_doc = Document(
            page_content=f"[VIZUELNI SADRŽAJ]: {summary_text}",
            metadata={
                "session_id": session_id,
                "doc_id": visual["doc_id"],
                "page": visual["page"],
                "content_type": visual["type"],
                "image_url": relative_image_url,
                "file_name": visual["file_name"]
            }
        )
        image_documents.append(image_doc)

        image_id = Path(visual["path"]).stem
        image_ids.append(image_id)

        time.sleep(3)  # To avoid hitting API rate limits

    return image_documents, image_ids


def process_pdf(filepath: str, session_id: str) -> tuple:
    structured_text_documents, chunk_ids  = extract_structured_text_from_pdf(filepath, session_id)
    visuals, num_pages = extract_visuals_from_pdf(filepath, session_id)
    summarized_images_documents, image_ids = summarize_visuals(visuals, session_id)
    return structured_text_documents + summarized_images_documents, chunk_ids + image_ids, num_pages, len(summarized_images_documents)

def save_and_process_uploaded_pdf(file: UploadFile, session_id: str) -> dict:
    try:
        destination_path = save_pdf(file, session_id)
        all_documents, element_ids, total_pages, image_summaries_cnt = process_pdf(destination_path, session_id)

        vector_store.add_documents(documents=all_documents, ids=element_ids)
    except Exception as e:
        print(f"Greška pri obradi PDF fajla {file.filename}: {e}")
        return {
            "status": "error", 
            "message": str(e)
            }

    return {
        "status": "success",
        "session_id": session_id,
        "doc_id": Path(destination_path).stem,       
        "file_name": file.filename,       
        "total_pages": total_pages,           
        "total_chunks": len(all_documents),   
        "images_extracted": image_summaries_cnt 
    }

