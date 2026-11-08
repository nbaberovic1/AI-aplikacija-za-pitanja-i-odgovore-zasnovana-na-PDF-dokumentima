from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.llm import chat_llm
from app.vectorstore import vector_store

output_parser = StrOutputParser()

prompt_template = PromptTemplate.from_template(
"""Ti si stručni AI asistent za analizu dokumenata.
Odgovori na korisničko pitanje ISKLJUČIVO na osnovu priloženog konteksta. 
Ako odgovor ne postoji u kontekstu, pošteno reci da nemaš dovoljno informacija u dokumentu.

Uputstvo za formatiranje:
- Koristi pregledan Markdown format (obavezno ostavi prazan red između naslova, pasusa i stavki u listi).
- Na samom kraju navedi izvore u formatu: [Izvor: Stranica X, ID: Y].

KONTEKST IZ DOKUMENTA:
{full_context}

KORISNIČKO PITANJE:
{query}

ODGOVOR:"""
)

# Creation of the RAG chain (Prompt -> Gemini -> String Parser)
rag_chain = prompt_template | chat_llm | output_parser


def rag_query(query: str, session_id:str, top_k: int = 3):

    results_with_scores = vector_store.similarity_search_with_score(
        query, 
        k=top_k,
        filter={"session_id": session_id}
    )
    
    context_blocks = []
    sources = []
    for doc, score in results_with_scores:
        doc_id = doc.metadata.get("doc_id", "unknown_id")
        page = doc.metadata.get("page", "N/A")
        file_name = doc.metadata.get("file_name", "unknown_file")
        content_type = doc.metadata.get("content_type", "unknown_type")
        context_blocks.append(
            f"--- IZVOR: [{file_name} | Stranica: {page} | Tip: {content_type}] ---\n"
            f"{doc.page_content}\n"
        )
        sources.append({
            "doc_id": doc_id, 
            "file_name": file_name,
            "page": page,
            "content_type": content_type,
            "score": round(float(score), 4)})

    full_context = "\n".join(context_blocks)

    # Calling the RAG chain to generate the answer based on the retrieved context
    answer_text = rag_chain.invoke({
        "full_context": full_context, 
        "query": query
    })

    return {
        "answer": answer_text,
        "sources": sources
    }