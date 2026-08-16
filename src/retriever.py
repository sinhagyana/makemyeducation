import re
from dataclasses import dataclass
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .data_loader import College


@dataclass
class RetrievedDoc:
    college: College
    score: float


class Retriever:
    def __init__(self, colleges: List[College], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.colleges = colleges
        self.model = SentenceTransformer(model_name)
        embeddings = self.model.encode(
            [c.document for c in colleges],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def _name_boost(self, query: str, college: College) -> float:
        q = query.lower()
        name = college.name.lower()
        if name in q:
            return 0.35
        parts = name.split()
        if len(parts) >= 2:
            distinctive = " ".join(parts[1:])
            if len(distinctive) >= 7 and distinctive in q:
                return 0.18
        return 0.0

    def search(self, query: str, top_k: int = 5) -> List[RetrievedDoc]:
        query_embedding = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).astype("float32")
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.colleges)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            college = self.colleges[int(idx)]
            results.append(RetrievedDoc(college, float(score) + self._name_boost(query, college)))
        results.sort(key=lambda x: x.score, reverse=True)
        return results

    def by_id(self, college_id: str) -> College:
        for college in self.colleges:
            if college.college_id == college_id:
                return college
        raise KeyError(college_id)


def parse_query_filters(question: str) -> dict:
    q = question.lower().replace(",", "")
    filters = {}

    if re.search(r"\bgovernment\b", q):
        filters["type"] = "Government"
    elif re.search(r"\bprivate\b", q):
        filters["type"] = "Private"
    elif re.search(r"\bdeemed\b", q):
        filters["type"] = "Deemed"

    if re.search(r"\bhostel\b", q) and re.search(r"\b(no|without|don't|do not)\b", q):
        filters["hostel_available"] = False
    elif re.search(r"\bhostel\b", q):
        filters["hostel_available"] = True

    budget_match = re.search(r"(?:under|below|less than|within|budget(?: of)?|up to)\s*(?:rs\.?|₹)?\s*([\d.]+)\s*(lakh|lakhs|l|k)?", q)
    if budget_match:
        value = float(budget_match.group(1))
        unit = budget_match.group(2) or ""
        if unit in {"lakh", "lakhs", "l"}:
            value *= 100000
        elif unit == "k":
            value *= 1000
        filters["max_fee"] = int(value)

    score_match = re.search(r"(?:scored|score|percentage|percent|marks?)\s*(?:of|is|=)?\s*(\d+(?:\.\d+)?)\s*%?", q)
    if score_match:
        filters["student_score"] = float(score_match.group(1))

    semester_budget = re.search(r"(?:₹|rs\.?|rupees)\s*([\d.]+)\s*(lakh|lakhs|l)?\s*/?\s*semester", q)
    if semester_budget:
        value = float(semester_budget.group(1)) * (100000 if semester_budget.group(2) else 1)
        filters["max_fee"] = int(value * 2)

    course_terms = [
        "b.tech", "btech", "engineering", "mba", "mbbs", "b.pharm", "bpharm", "b.com", "bca",
        "bba", "mca", "m.tech", "mtech", "law", "llb", "phd", "doctoral", "diploma", "architecture"
    ]
    found = [term for term in course_terms if term in q]
    if found:
        filters["course_terms"] = found

    if "degree" in q:
        filters["degree_only"] = True

    return filters


def apply_structured_filters(colleges: List[College], filters: dict) -> List[College]:
    result = list(colleges)
    if filters.get("type"):
        result = [c for c in result if c.type.lower() == filters["type"].lower()]
    if "hostel_available" in filters:
        result = [c for c in result if c.hostel_available == filters["hostel_available"]]
    if "max_fee" in filters:
        result = [c for c in result if c.annual_fees_inr <= filters["max_fee"]]
    if "student_score" in filters:
        result = [c for c in result if c.last_year_cutoff_pct <= filters["student_score"]]
    if filters.get("degree_only"):
        result = [c for c in result if c.offers_degree()]
    if filters.get("course_terms"):
        terms = filters["course_terms"]
        def matches(c: College) -> bool:
            text = " ".join(c.courses_offered).lower()
            return any(t in text or (t == "engineering" and ("b.tech" in text or "m.tech" in text)) for t in terms)
        result = [c for c in result if matches(c)]
    return result
