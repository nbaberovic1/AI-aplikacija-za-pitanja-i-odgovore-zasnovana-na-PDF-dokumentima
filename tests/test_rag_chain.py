from unittest.mock import patch
from langchain_core.documents import Document
from backend.app.services.rag_chain import rag_query, rag_chain

@patch("backend.app.services.rag_chain.rag_chain")
@patch("backend.app.services.rag_chain.vector_store")
def test_rag_query_success(mock_vector_store, mock_rag_chain):

    mock_doc_1 = Document(
        page_content="RAG spaja vektorsku pretragu i generativne modele.",
        metadata={
            "session_id": "12345",
            "doc_id": "12345_attention_paper",
            "page": 1,
            "content_type": "structured_text",
            "file_name": "attention_paper.pdf"
        }
    )
    mock_doc_2 = Document(
        page_content="Slike se obrađuju putem Vision LLM-a.",
        metadata={
            "session_id": "12345",
            "doc_id": "12345_attention_paper",
            "page": 3,
            "content_type": "structured_text",
            "file_name": "attention_paper.pdf"
        }
    )

    mock_vector_store.similarity_search_with_score.return_value = [
        (mock_doc_1, 0.123456),
        (mock_doc_2, 0.456789),
    ]

    mock_rag_chain.invoke.return_value = (
        "RAG koristi vektorsku pretragu. [Izvor: Stranica 1, ID: 12345_attention_paper]"
    )

    test_query = "Šta je RAG i kako radi?"
    test_top_k = 2

    result = rag_query(query=test_query, session_id="12345", top_k=test_top_k)

    assert result["answer"] == "RAG koristi vektorsku pretragu. [Izvor: Stranica 1, ID: 12345_attention_paper]"
    assert len(result["sources"]) == 2

    first_source = result["sources"][0]
    assert first_source["doc_id"] == "12345_attention_paper"
    assert first_source["file_name"] == "attention_paper.pdf"
    assert first_source["page"] == 1
    assert first_source["content_type"] == "structured_text"
    assert first_source["score"] == 0.1235  

    mock_vector_store.similarity_search_with_score.assert_called_once_with(
        test_query,
        k=test_top_k,
        filter={"session_id": "12345"}
    )

    mock_rag_chain.invoke.assert_called_once()
    invoked_payload = mock_rag_chain.invoke.call_args[0][0]
    
    assert invoked_payload["query"] == test_query
    assert "attention_paper.pdf" in invoked_payload["full_context"]
    assert "Slike se obrađuju putem Vision LLM-a" in invoked_payload["full_context"]

@patch("backend.app.services.rag_chain.rag_chain")
@patch("backend.app.services.rag_chain.vector_store")
def test_rag_query_empty_context(mock_vector_store, mock_rag_chain):

    mock_vector_store.similarity_search_with_score.return_value = []

    mock_rag_chain.invoke.return_value = (
            "Nažalost, nemam dovoljno informacija u dokumentu za odgovor na ovo pitanje."

        )

    test_query = "Kakvo je radno vrijeme studentske službe?"

    result = rag_query(query=test_query, session_id="12345", top_k=3)

    assert result["answer"] == "Nažalost, nemam dovoljno informacija u dokumentu za odgovor na ovo pitanje."
    assert result["sources"] == []  

    mock_rag_chain.invoke.assert_called_once()
    invoked_payload = mock_rag_chain.invoke.call_args[0][0]
    assert invoked_payload["query"] == test_query
    assert invoked_payload["full_context"] == ""