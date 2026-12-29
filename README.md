# Multimodal RAG PDF Question-Answering System

A web application for grounded question answering over PDF documents (text, tables, embedded images, and vector diagrams) built on a **Multimodal Retrieval-Augmented Generation (RAG)** pipeline. Answers are strictly grounded in the uploaded document, returned as **Pydantic-validated JSON** with explicit source page citations, and protected against out-of-context hallucinations and prompt-injection attempts.

> Bachelor's Thesis (*Završni rad – Prvi ciklus studija*), Faculty of Electrical Engineering, University of Sarajevo (Dec 2026).  
> Original title: *AI aplikacija za pitanja i odgovore zasnovana na PDF dokumentima*.

## Key Features

- **Multimodal PDF ingestion:** Extracts page-level Markdown text (`pymupdf4llm`, `chunk_size = 1000`, `chunk_overlap = 150`) and generates technical descriptions for embedded raster images (>50 px) and vector/low-text pages (150 DPI renders) via the Google Gemini API.
- **Session-isolated vector search:** Uses `BAAI/bge-m3` embeddings stored in ChromaDB (cosine similarity) filtered per UUID `session_id` (one PDF per session), with full disk and vector cleanup on session deletion.
- **Structured outputs & citations:** Returns validated `QueryResponse` objects separating `answer` (Markdown), `has_answer` (`bool`), and sorted unique `used_pages` (`list[int]`).
- **Hallucination & prompt-injection defense:** Wraps retrieved context and user queries in XML delimiters (`<kontekst>` and `<pitanje>`) and refuses out-of-context or adversarial prompts with `has_answer = false` and `used_pages = []`.
- **Automated evaluation & tests:** Includes an `LLM-as-a-Judge` benchmark (`backend/evaluation/evaluate_rag.py`) and a `pytest` test suite (`tests/`).

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic, Uvicorn, `python-dotenv`
- **RAG, Embeddings & LLMs:** LangChain (`langchain-google-genai`, `langchain-huggingface`, `langchain-chroma`), Google Gemini API, `BAAI/bge-m3`, ChromaDB
- **PDF & Image Processing:** PyMuPDF (`pymupdf`, `pymupdf4llm`), Pillow
- **Frontend:** React + Vite (web UI prototype)

## Screenshots

| Empty State | Grounded Answer | Page Citations & Refusal |
| :---: | :---: | :---: |
| ![Empty state](docs/images/Slika_1.png) | ![Grounded answer](docs/images/Slika_2.png) | ![Citations and refusal](docs/images/Slika_3.png) |

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app, CORS & /health endpoint
│   │   ├── config.py                  # Paths & GOOGLE_API_KEY configuration
│   │   ├── llm.py                     # Gemini chat & vision LLM setup
│   │   ├── vectorstore.py             # BAAI/bge-m3 embeddings & ChromaDB store
│   │   ├── api/v1/endpoints/rag.py    # /upload, /query & /session routes
│   │   ├── schemas/rag.py             # Pydantic request/response models
│   │   └── services/
│   │       ├── ingestion.py           # Multimodal PDF extraction & indexing
│   │       ├── rag_chain.py           # Semantic search, XML prompt & JSON parsing
│   │       └── session.py             # Session vector & file cleanup
│   ├── evaluation/
│   │   ├── evaluate_rag.py            # Automated LLM-as-a-Judge evaluation
│   │   ├── eval_dataset.json          # 15-query benchmark dataset
│   │   ├── evaluation_report.json     # Benchmark results
│   │   └── attention_paper.pdf        # Reference PDF ("Attention Is All You Need")
│   └── requirements.txt
├── frontend/                          # React + Vite web UI prototype
├── MRAG/MRAG_pipeline.ipynb           # Experimental multimodal RAG notebook
└── tests/                             # Pytest API & pipeline test suite
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nbaberovic1/AI-aplikacija-za-pitanja-i-odgovore-zasnovana-na-PDF-dokumentima.git
cd AI-aplikacija-za-pitanja-i-odgovore-zasnovana-na-PDF-dokumentima
```

### 2. Backend setup

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file inside `backend/` (or the project root) with your Google Gemini API key:

```env
GOOGLE_API_KEY=your_api_key_here
```

Start the FastAPI server (from `backend/`):

```bash
uvicorn app.main:app --reload
```

Backend runs on `http://localhost:8000` (Swagger UI available at `http://localhost:8000/docs`).

### 3. Frontend setup

```bash
cd frontend
npm install
npm run dev
```

Frontend runs on `http://localhost:5173` and connects to `http://localhost:8000/api/v1`.

### 4. Tests & Evaluation (optional)

```bash
# Run pytest suite (from project root)
pytest

# Run LLM-as-a-Judge benchmark (from backend/)
python -m evaluation.evaluate_rag
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/api/v1/upload` | Upload PDF (`file`, `session_id` as form-data) and run multimodal ingestion |
| `POST` | `/api/v1/query` | Ask a question (`query`, `session_id`, `top_k`) and get grounded `QueryResponse` |
| `DELETE` | `/api/v1/session/{session_id}` | Delete ChromaDB vectors and stored PDF/image files for a session |

## Evaluation Summary

Evaluated on *"Attention Is All You Need"* (`backend/evaluation/attention_paper.pdf`, 15 pages) across 15 queries (`11 in_context`, `2 out_of_context`, `2 prompt_injection`, `top_k = 5`):

| Metric | Result |
| :--- | :---: |
| `has_answer` Accuracy | **100.0%** (15/15) |
| Avg Faithfulness | **1.000** |
| Avg Answer Relevancy | **1.000** |
| Avg Answer Correctness | **0.997** |
| Avg Page F1 | **0.978** |
| Median Query Latency | **6.65 s** *(mean 24.83 s due to API rate-limit spikes)* |
