import csv
import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class College:
    college_id: str
    name: str
    city: str
    state: str
    type: str
    courses_offered: List[str]
    annual_fees_inr: int
    last_year_cutoff_pct: int
    total_seats: int
    hostel_available: bool
    naac_grade: str
    avg_placement_lpa: float
    established_year: int
    about: str
    document: str = field(default="", repr=False)

    def is_diploma_only(self) -> bool:
        return all("diploma" in c.lower() for c in self.courses_offered)

    def offers_degree(self) -> bool:
        return any("diploma" not in c.lower() for c in self.courses_offered)


def _to_bool(v: str) -> bool:
    return str(v).strip().lower() == "yes"


def _build_document(row: dict) -> str:
    """Render the structured columns as plain sentences and append `about`.
    This is what gets embedded / TF-IDF'd and what gets shown to the LLM."""
    courses = row["courses_offered"]
    placement = row["avg_placement_lpa"]
    placement_txt = (
        "not reported / not applicable (see notes for why)"
        if float(placement) == 0
        else f"Rs {placement} lakh per annum"
    )
    lines = [
        f"College ID: {row['college_id']}",
        f"Name: {row['name']}",
        f"Location: {row['city']}, {row['state']}",
        f"Type: {row['type']}",
        f"Courses offered: {courses}",
        f"Annual tuition fee: Rs {int(float(row['annual_fees_inr'])):,} per academic year "
        f"(this EXCLUDES hostel, mess, and any extra charges mentioned in the notes below)",
        f"Last year's admission cutoff: {int(float(row['last_year_cutoff_pct']))}% aggregate "
        f"(hard minimum a candidate needed to be eligible; not a percentile or rank)",
        f"Total seats: {int(float(row['total_seats']))}",
        f"Hostel available: {'Yes' if _to_bool(row['hostel_available']) else 'No'}",
        f"NAAC grade: {row['naac_grade']}",
        f"Average placement package: {placement_txt}",
        f"Established: {int(float(row['established_year']))}",
        f"Notes: {row['about']}",
    ]
    return "\n".join(lines)


def load_colleges(csv_path: str) -> List[College]:
    colleges = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc = _build_document(row)
            colleges.append(
                College(
                    college_id=row["college_id"].strip(),
                    name=row["name"].strip(),
                    city=row["city"].strip(),
                    state=row["state"].strip(),
                    type=row["type"].strip(),
                    courses_offered=[c.strip() for c in row["courses_offered"].split(";")],
                    annual_fees_inr=int(float(row["annual_fees_inr"])),
                    last_year_cutoff_pct=int(float(row["last_year_cutoff_pct"])),
                    total_seats=int(float(row["total_seats"])),
                    hostel_available=_to_bool(row["hostel_available"]),
                    naac_grade=row["naac_grade"].strip(),
                    avg_placement_lpa=float(row["avg_placement_lpa"]),
                    established_year=int(float(row["established_year"])),
                    about=row["about"].strip(),
                    document=doc,
                )
            )
    return colleges


DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "sample_colleges.csv")
