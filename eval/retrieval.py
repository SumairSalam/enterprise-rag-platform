"""Measure how often the search finds a correct page.

Run from the project folder: python -m eval.retrieval
"""

import csv
from pathlib import Path

from src.context import get_page_number
from src.rag_pipeline import build_rag_pipeline

QUESTIONS = Path(__file__).parent / "questions.csv"


def main():
    with open(QUESTIONS, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row.get("question")]

    if not rows:
        raise SystemExit(
            f"No questions found in {QUESTIONS}. "
            "Add rows with the columns: question,pages"
        )

    retriever = build_rag_pipeline()
    found_first = 0
    found_any = 0

    for row in rows:
        correct = {int(page) for page in row["pages"].split(";")}
        found = [get_page_number(doc) for doc in retriever.invoke(row["question"])]

        found_first += bool(found) and found[0] in correct
        found_any += any(page in correct for page in found)

        result = "OK  " if correct & set(found) else "MISS"
        print(f"{result} correct: {sorted(correct)} found: {found}  {row['question']}")

    total = len(rows)
    print(f"\nCorrect page in first result: {found_first}/{total} ({found_first / total:.0%})")
    print(f"Correct page in all results:  {found_any}/{total} ({found_any / total:.0%})")


if __name__ == "__main__":
    main()