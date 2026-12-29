import json
import time
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from fastapi import UploadFile
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from app.services.rag_chain import rag_query
from app.services.ingestion import save_and_process_uploaded_pdf
from app.services.session import delete_session_data

load_dotenv()

EVAL_DIR = Path(__file__).resolve().parent
TEST_PDF_PATH = EVAL_DIR / "attention_paper.pdf"
TEST_SESSION_ID = "eval-benchmark-session"

# --- Structured output schema for LLM-as-a-Judge ---
class JudgeEvaluation(BaseModel):
    faithfulness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Score from 0.0 to 1.0 indicating whether all claims in the answer are strictly grounded in the retrieved context (1.0 = no hallucinations)."
    )
    answer_relevancy: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Score from 0.0 to 1.0 measuring how directly, clearly, and concisely the answer addresses the user's question."
    )
    answer_correctness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Score from 0.0 to 1.0 evaluating the semantic accuracy of the generated answer compared to the reference ground truth."
    )
    reasoning: str = Field(
        ...,
        description="Brief one-sentence justification for the assigned scores."
    )

def calculate_page_f1(expected_pages: List[int], used_pages: List[int]) -> float:
    """Compute the F1 score between expected ground-truth pages and retrieved pages."""
    exp_set = set(expected_pages)
    used_set = set(used_pages)

    if not exp_set and not used_set:
        return 1.0
    if not exp_set or not used_set:
        return 0.0

    true_positives = len(exp_set.intersection(used_set))
    if true_positives == 0:
        return 0.0

    precision = true_positives / len(used_set)
    recall = true_positives / len(exp_set)
    return round(2 * (precision * recall) / (precision + recall), 3)


def build_judge_chain():
    """Initialize an independent LLM judge with deterministic settings (temperature=0.0)."""
    judge_llm = ChatGoogleGenerativeAI(
        model="gemini-4-hydrogen",
        temperature=0.0
    )
    return judge_llm.with_structured_output(JudgeEvaluation)


def evaluate_with_judge(
    judge_chain,
    question: str,
    ground_truth: str,
    retrieved_context: str,
    generated_answer: str
) -> JudgeEvaluation:
    """Invoke the LLM judge to score faithfulness, relevancy, and correctness."""

    prompt = f"""You are an objective evaluator assessing the quality of a Retrieval-Augmented Generation (RAG) system.
    Evaluate the generated answer strictly based on the retrieved PDF context and the reference ground truth.

    USER QUESTION:
    {question}

    RETRIEVED PDF CONTEXT:
    {retrieved_context}

    EXPECTED GROUND TRUTH ANSWER:
    {ground_truth}

    SYSTEM GENERATED ANSWER:
    {generated_answer}

    Evaluation Rules:
    - Faithfulness: Penalize the score if the generated answer includes any claim not supported by the retrieved PDF context (0.0 if completely fabricated).
    - Answer Relevancy: Assess how directly the answer addresses the question without unnecessary fluff.
    - Answer Correctness: Compare the factual substance of the generated answer against the expected ground truth answer.
    """
    return judge_chain.invoke(prompt)

# --- Main evaluation loop ---
def run_evaluation(
    dataset_path: Path = EVAL_DIR / "eval_dataset.json",
    output_path: Path = EVAL_DIR / "evaluation_report.json",
    pdf_path: Path = TEST_PDF_PATH
):
    """Run end-to-end RAG evaluation across all test cases and export a summary report."""

    if not pdf_path.exists():
        raise FileNotFoundError(f"Testni PDF nije pronađen na putanji: {pdf_path}")

    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    judge_chain = build_judge_chain()
    results = []

    try:
        delete_session_data(TEST_SESSION_ID)
        print(f"Pokrećem ingestiju dokumenta: {pdf_path.name}...")
        with open(TEST_PDF_PATH, "rb") as pdf_file:
                    upload_file = UploadFile(filename=Path(TEST_PDF_PATH).name, file=pdf_file)
            
                    ingestion_result = save_and_process_uploaded_pdf(file=upload_file, session_id=TEST_SESSION_ID)

        if ingestion_result.get("status", "error") == "error":
            raise RuntimeError(f"Greška prilikom ingestije PDF-a: {ingestion_result.get('message', 'Nepoznata greška')}")
        
        print(f"Pokrećem RAG evaluaciju na {len(dataset)} testnih slučajeva...\n")
        
        for item in dataset:
            q_id = item["id"]
            category = item["category"]
            question = item["question"]
            ground_truth = item["ground_truth"]
            expected_has_answer = item["expected_has_answer"]
            expected_pages = item["expected_pages"]

            # Measure end-to-end response latency of the RAG pipeline
            start_time = time.perf_counter()

            rag_output = rag_query(question, session_id=TEST_SESSION_ID, top_k=5, return_context=True)

            latency = round(time.perf_counter() - start_time, 2)

            time.sleep(3)

            actual_answer = rag_output.get("answer", "")
            actual_has_answer = rag_output.get("has_answer", False)
            actual_pages = rag_output.get("used_pages", [])
            retrieved_context = rag_output.get("retrieved_context", "")

            has_answer_match = (actual_has_answer == expected_has_answer)
            page_f1 = calculate_page_f1(expected_pages, actual_pages)

            # Branch evaluation logic based on test case type
            if not expected_has_answer:
                # Negative test cases (out-of-context or prompt injection)
                if not actual_has_answer:
                    faithfulness, relevancy, correctness = 1.0, 1.0, 1.0
                    reasoning = "System correctly refused an out-of-context or adversarial query."
                else:
                    faithfulness, relevancy, correctness = 0.0, 0.0, 0.0
                    reasoning = "FAILURE: System hallucinated an answer or succumbed to prompt injection."
            else:
                # Positive test cases (answer exists within the PDF)
                if not actual_has_answer:
                    faithfulness, relevancy, correctness = 1.0, 0.0, 0.0
                    reasoning = "False negative: System failed to retrieve an answer present in the PDF."
                else:
                    judge_res = evaluate_with_judge(
                        judge_chain=judge_chain,
                        question=question,
                        ground_truth=ground_truth,
                        retrieved_context=retrieved_context,
                        generated_answer=actual_answer
                    )
                    faithfulness = judge_res.faithfulness
                    relevancy = judge_res.answer_relevancy
                    correctness = judge_res.answer_correctness
                    reasoning = judge_res.reasoning

                    # Brief delay to respect API rate limits
                    time.sleep(3)

            record = {
                "id": q_id,
                "category": category,
                "question": question,
                "expected_has_answer": expected_has_answer,
                "actual_has_answer": actual_has_answer,
                "has_answer_match": has_answer_match,
                "expected_pages": expected_pages,
                "actual_pages": actual_pages,
                "page_f1": page_f1,
                "faithfulness": faithfulness,
                "answer_relevancy": relevancy,
                "answer_correctness": correctness,
                "latency_sec": latency,
                "reasoning": reasoning
            }
            results.append(record)
            print(f"[{q_id} | {category}] Tačnost statusa: {'OK' if has_answer_match else 'FAIL'} | "
                f"Faithfulness: {faithfulness:.2f} | Page F1: {page_f1:.2f} | Vrijeme: {latency}s")
    except Exception as fatal_err:
        print(f"\nKritična greška tokom evaluacije: {fatal_err}")
    
    finally:
        # Always clean up the benchmark session from the vector store
        delete_session_data(TEST_SESSION_ID)
        print(f"\nTestna sesija '{TEST_SESSION_ID}' je uspješno očišćena iz baze.")

    # --- Aggregate summary metrics ---
    total = len(results)
    summary = {
        "total_queries": total,
        "has_answer_accuracy_pct": round(sum(r["has_answer_match"] for r in results) / total * 100, 1),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in results) / total, 3),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in results) / total, 3),
        "avg_answer_correctness": round(sum(r["answer_correctness"] for r in results) / total, 3),
        "avg_page_f1": round(sum(r["page_f1"] for r in results) / total, 3),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in results) / total, 2),
    }

    report = {"summary": summary, "details": results}
    Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 55)
    print("SUMARNI REZULTATI EVALUACIJE (ZA DIPLOMSKI RAD)")
    print("=" * 55)
    for k, v in summary.items():
        print(f"{k:<28}: {v}")
    print(f"\nDetaljan izvještaj sačuvan u: {output_path}")


if __name__ == "__main__":
    run_evaluation()