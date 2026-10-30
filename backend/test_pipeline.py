from pathlib import Path
from fastapi import UploadFile
from app.services.ingestion import save_and_process_uploaded_pdf
from app.services.rag_chain import rag_query       
from app.vectorstore import vector_store

def run_test():
    session_id = "10101"
    
    pdf_path = Path("storage/pdfs/attention_paper.pdf")

    if not pdf_path.exists():
        print("Fajl ne postoji na toj putanji!")
        return

    with open(pdf_path, "rb") as f:
        fake_upload_file = UploadFile(
            filename=pdf_path.name,
            file=f
        )
        print("--- 1. TESTIRANJE INGESTIJE (Obrada PDF-a) ---")
        try:
            save_and_process_uploaded_pdf(file=fake_upload_file, session_id=session_id)
            print("Ingestija uspješno završena!")
        except Exception as e:
            print(f"Greška pri ingestiji: {e}")
            return

    print("\n--- 2. PROVJERA U CHROMADB BAZI ---")
    try:
        results = vector_store.get(where={"session_id": session_id})
        total_chunks = len(results["ids"])
        print(f"U bazi pronađeno ukupno čunkova/slika za sesiju: {total_chunks}")
        
        if total_chunks > 0:
            print("Prikaz metapodataka prvog elementa:")
            print(results["metadatas"][0])
    except Exception as e:
        print(f"Greška pri čitanju iz baze: {e}")
        return

    print("\n--- 3. TESTIRANJE RAG PRETRAGE I GENERISANJA ODGOVORA ---")
    test_query = "O čemu se radi u ovom dokumentu?"  
    print(f"Pitanje: '{test_query}'")
    
    try:
        response = rag_query(query=test_query, top_k=3)
        
        print("\n--- ODGOVOR MODELA ---")
        print(response["answer"])
        
        print("\n--- KORIŠTENI IZVORI ---")
        for src in response["sources"]:
            print(f"- Dokument: {src.get('file_name')} | Stranica: {src.get('page')} | Tip: {src.get('content_type')} | Score: {src.get('score')}")
            
    except Exception as e:
        print(f"Greška pri generisanju odgovora: {e}")

if __name__ == "__main__":
    run_test()