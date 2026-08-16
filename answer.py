import argparse
import json
import os
import re
import sys
from functools import lru_cache

from src.data_loader import DEFAULT_CSV, load_colleges
from src.retriever import Retriever, parse_query_filters, apply_structured_filters
from src.prompts import SYSTEM_PROMPT, build_user_prompt
from src.llm_client import LLMClient

TOP_K = 5
MIN_TOP_SCORE = 0.20


@lru_cache(maxsize=4)
def _load_pipeline(csv_path: str):
    colleges = load_colleges(csv_path)
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return colleges, Retriever(colleges, model_name=model_name)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    return json.loads(text)


def _validate_output(parsed: dict, valid_ids: set[str], retrieved_ids: set[str]) -> dict:
    answer = str(parsed.get("answer") or "").strip()
    answered = bool(parsed.get("answered", False))
    citations = [x for x in parsed.get("citations", []) if x in valid_ids]
    cited_in_text = set(re.findall(r"\[(C\d{3})\]", answer))
    citations = list(dict.fromkeys(citations + [x for x in cited_in_text if x in valid_ids]))

    if answered and not answer:
        answered = False
    if answered and cited_in_text and not cited_in_text.issubset(retrieved_ids):
        answered = False
        answer = ""
        citations = []
        reason = "The generated answer cited a record that was not in the retrieved evidence."
    elif answered and not citations:
        answered = False
        answer = ""
        reason = "The generated answer did not contain a valid source citation."
    else:
        reason = None if answered else parsed.get("reason_if_unanswered")

    return {
        "answer": answer,
        "citations": citations,
        "answered": answered,
        "reason_if_unanswered": reason,
    }


def answer_question(question: str, csv_path: str = DEFAULT_CSV, top_k: int = TOP_K, debug: bool = False) -> dict:
    colleges = load_colleges(csv_path)
    retriever = None
    filters = parse_query_filters(question)
    filtered = apply_structured_filters(colleges, filters)
    filtered_ids = {c.college_id for c in filtered}
    structured_keys = {"type", "hostel_available", "max_fee", "student_score", "course_terms", "degree_only"}
    has_structured_filters = bool(set(filters) & structured_keys)
    unstructured_markers = (
        "about", "scholarship", "why", "facilities", "transport", "shuttle",
        "campus", "library", "description", "information", "additional charges"
    )
    needs_semantic_retrieval = any(marker in question.lower() for marker in unstructured_markers)

    retrieved = None
    if has_structured_filters and filtered and not needs_semantic_retrieval:

        retrieved = [type("R", (), {"college": c, "score": 1.0})() for c in filtered[:top_k]]
    else:
        _, retriever = _load_pipeline(os.path.abspath(csv_path))
        retrieved = retriever.search(question, top_k=top_k)

    exact = [c for c in colleges if c.name.lower() in question.lower()]
    named_college_question = bool(
        re.search(
            r"\b(?:at|from|for|does|is)\s+[A-Za-z][A-Za-z&\- ]{2,}"
            r"(?:college|university|institute|school|polytechnic)\b",
            question,
            re.I,
        )
    )

    if named_college_question and not exact:
        return {
            "answer": "",
            "citations": [],
            "answered": False,
            "reason_if_unanswered": "The named institution is not present in the supplied college dataset.",
        }

    if exact:
        retrieved = [
            type("R", (), {"college": c, "score": 1.0})()
            for c in exact
        ]
    else:   
        if filters:
            candidates = [
                r for r in retrieved
                if r.college.college_id in filtered_ids
            ]

            if candidates:
                retrieved = candidates
            elif (
                filters.get("max_fee") is not None
                or filters.get("student_score") is not None
                or filters.get("type")
                or filters.get("hostel_available") is not None
                or filters.get("course_terms")
            ):
                return {
                    "answer": "I couldn't find a college in the dataset that satisfies all of those requirements.",
                    "citations": [],
                    "answered": False,
                    "reason_if_unanswered": "No matching college records were found in the supplied dataset.",
                }
    if debug:
        print("[retrieval]", file=sys.stderr)
        for rd in retrieved:
            print(f"  {rd.college.college_id} {rd.score:.3f} {rd.college.name}", file=sys.stderr)

    if not retrieved or retrieved[0].score < MIN_TOP_SCORE:
        return {
            "answer": "",
            "citations": [],
            "answered": False,
            "reason_if_unanswered": "The requested information is not covered by the supplied college dataset.",
        }

    client = LLMClient()
    prompt = build_user_prompt(question, retrieved, filters, sorted(filtered_ids))
    result = client.complete(SYSTEM_PROMPT, prompt)

    if debug:
        print(f"[llm] provider={result.provider} model={result.model} input={result.input_tokens} output={result.output_tokens} latency={result.latency_s:.2f}s", file=sys.stderr)

    try:
        parsed = _parse_json(result.text)
    except json.JSONDecodeError:
        return {"answer": "", "citations": [], "answered": False, "reason_if_unanswered": "The model returned invalid JSON."}

    return _validate_output(parsed, {c.college_id for c in colleges}, {r.college.college_id for r in retrieved})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    print(json.dumps(answer_question(args.question, args.csv, args.top_k, args.debug), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
