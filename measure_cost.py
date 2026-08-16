import os
import statistics
import time

from src.data_loader import DEFAULT_CSV, load_colleges
from src.retriever import Retriever
from src.prompts import SYSTEM_PROMPT, build_user_prompt
from src.llm_client import LLMClient

SAMPLE_QUESTIONS = [
    "I scored 78% and have a budget of ₹1.5 lakh/year — which engineering colleges can I consider?",
    "Which colleges offer an MBA, and what do they cost?",
    "List the government colleges that have hostel facilities.",
    "What's the average placement package at North Ridge Institute of Technology?",
    "Does Ganga Valley University offer a PhD in Physics?",
    "Which colleges offer scholarships for students from low-income families?",
    "Which college is best for me? I have ₹1 lakh per semester.",
    "What is the fee per semester at Doon Business School?",
    "Does Char Dham Pharmacy College offer an MBBS program?",
    "What is the annual fee at Rajasthan Institute of Technology?",
]

PRICE_INPUT_USD_PER_M = float(os.getenv("GROQ_INPUT_USD_PER_M", "0.59"))
PRICE_OUTPUT_USD_PER_M = float(os.getenv("GROQ_OUTPUT_USD_PER_M", "0.79"))


def main():
    colleges = load_colleges(DEFAULT_CSV)
    start = time.perf_counter()
    retriever = Retriever(colleges, model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    embedding_ms = (time.perf_counter() - start) * 1000
    client = LLMClient()

    in_tokens, out_tokens, latencies = [], [], []
    for q in SAMPLE_QUESTIONS:
        retrieved = retriever.search(q, top_k=8)
        prompt = build_user_prompt(q, retrieved, {}, [r.college.college_id for r in retrieved])
        result = client.complete(SYSTEM_PROMPT, prompt)
        in_tokens.append(result.input_tokens)
        out_tokens.append(result.output_tokens)
        latencies.append(result.latency_s)
        print(f"in={result.input_tokens:>4} out={result.output_tokens:>4} latency={result.latency_s:.2f}s | {q}")

    avg_in = statistics.mean(in_tokens)
    avg_out = statistics.mean(out_tokens)
    avg_latency = statistics.mean(latencies)
    cost_per_1000 = 1000 * (avg_in / 1_000_000 * PRICE_INPUT_USD_PER_M + avg_out / 1_000_000 * PRICE_OUTPUT_USD_PER_M)

    print("\nPart D measurements")
    print(f"Provider/model: Groq / {client.model}")
    print(f"Embedding index build: {embedding_ms:.1f} ms for {len(colleges)} records (one-time local cost)")
    print(f"Average input tokens/query: {avg_in:.0f}")
    print(f"Average output tokens/query: {avg_out:.0f}")
    print(f"Average end-to-end LLM latency/query: {avg_latency:.2f}s")
    print(f"Groq input price: ${PRICE_INPUT_USD_PER_M:.2f}/1M tokens")
    print(f"Groq output price: ${PRICE_OUTPUT_USD_PER_M:.2f}/1M tokens")
    print(f"Estimated LLM cost/1,000 queries: ${cost_per_1000:.4f}")
    print("\nThese numbers are measured from this run; rerun the script before submission if the model or prompt changes.")


if __name__ == "__main__":
    main()
