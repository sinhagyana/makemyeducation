import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from answer import answer_question  # noqa: E402


def check_case(case: dict, result: dict) -> list:
    """Returns a list of failure reasons; empty list means pass."""
    failures = []

    if "expected_answered" in case and result["answered"] != case["expected_answered"]:
        failures.append(f"expected answered={case['expected_answered']}, got {result['answered']}")

    citations = set(result.get("citations", []))

    for cid in case.get("citations_must_include", []):
        if cid not in citations:
            failures.append(f"missing expected citation {cid} (got {sorted(citations)})")

    for cid in case.get("citations_must_not_include", []):
        if cid in citations:
            failures.append(f"unexpected citation {cid} present (got {sorted(citations)})")

    answer_lower = (result.get("answer") or "").lower()

    must_any = case.get("must_contain_any")
    if must_any and not any(term.lower() in answer_lower for term in must_any):
        failures.append(f"answer did not contain any of {must_any}")

    for term in case.get("must_not_contain", []):
        if term.lower() in answer_lower:
            failures.append(f"answer contained forbidden term '{term}'")

    return failures


def main():
    eval_path = os.path.join(os.path.dirname(__file__), "eval_questions.json")
    with open(eval_path, encoding="utf-8") as f:
        cases = json.load(f)

    total = len(cases)
    passed = 0
    report_lines = []

    for case in cases:
        print(f"Running {case['id']}...", file=sys.stderr)
        result = answer_question(case["question"])
        failures = check_case(case, result)
        ok = len(failures) == 0
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        report_lines.append(f"[{status}] {case['id']}: {case['question']}")
        if not ok:
            for f_ in failures:
                report_lines.append(f"        - {f_}")
            report_lines.append(f"        got: {json.dumps(result, ensure_ascii=False)}")

    print("\n".join(report_lines))
    print(f"\n{passed}/{total} passed ({100 * passed / total:.0f}%)")


if __name__ == "__main__":
    main()
