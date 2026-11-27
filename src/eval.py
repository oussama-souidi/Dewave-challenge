"""Evaluation on eval/questions.jsonl -> eval/results.md

    python src/eval.py          retrieval only (free, offline)
    python src/eval.py --llm    also makes the LLM call for every question and checks the answer

Retrieval metrics, over the top TOP_ARTICLES articles:
    recall@k = expected articles found in the top k / min(number expected, k)
    MRR      = 1 / rank of the first expected article
    No-match questions (nothing should be found) are counted separately: correct when the filters leave
    no article. Clarify questions have no expected articles and are only checked with --llm.
Every question runs with and without the structured filters, to show what the filters add.

LLM check (--llm): the answer type is the expected one (answer / clarify / no_match), the model referenced
no product that does not exist, and for "answer" questions at least one answered product holds an expected article.
"""
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from answer import generate_answer
from language import detect_text_language
from retrieval import EMBEDDING_MODEL, TOP_ARTICLES, embed_question, search

QUESTIONS_FILE = Path("eval/questions.jsonl")
RESULTS_FILE = Path("eval/results.md")


def retrieval_scores(top_article_numbers: list[str], expected: list[str] | None) -> tuple[float | None, float | None]:
    """(recall@k, MRR); None for clarify and no-match questions, where they do not apply."""
    if not expected:
        return None, None
    recall = len(set(expected) & set(top_article_numbers)) / min(len(expected), TOP_ARTICLES)
    reciprocal_rank = next((1 / rank for rank, number in enumerate(top_article_numbers, start=1) if number in expected), 0.0)
    return recall, reciprocal_rank


def llm_check(case: dict, search_result) -> tuple[bool, str]:
    try:
        answer = generate_answer(case["question"], search_result, detect_text_language(case["question"]))
    except Exception as error:  # one failed call (e.g. quota) must not abort the whole run
        return False, f"❌ error: {error}"
    answered_articles = {variant.article_no for item in answer.items for variant in item.product.variants}
    right_products = case["type"] != "answer" or bool(answered_articles & set(case["expected"]))
    passed = answer.kind == case["type"] and not answer.invalid_refs and right_products
    note = answer.kind + (f", invalid refs {answer.invalid_refs}" if answer.invalid_refs else "") + \
        ("" if right_products else ", wrong products")
    return passed, f"{'✅' if passed else '❌'} {note}"


def as_text(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def mean(values: list) -> float:
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    load_dotenv()
    check_llm = "--llm" in sys.argv
    cases = [json.loads(line) for line in QUESTIONS_FILE.open(encoding="utf-8")]
    embed_question("warm-up")  # load the model first, so the first row's latency is not model loading

    rows = []
    totals = {"recall": [], "mrr": [], "recall_vectors_only": [], "mrr_vectors_only": [],
              "no_match_correct": [], "llm_passed": []}
    for case in cases:
        started = time.perf_counter()
        with_filters = search(case["question"])
        milliseconds = (time.perf_counter() - started) * 1000
        vectors_only = search(case["question"], use_filters=False)

        recall, mrr = retrieval_scores([a["article_no"] for a, _ in with_filters.top_articles], case["expected"])
        recall_vectors_only, mrr_vectors_only = retrieval_scores(
            [a["article_no"] for a, _ in vectors_only.top_articles], case["expected"])
        for name, value in [("recall", recall), ("mrr", mrr), ("recall_vectors_only", recall_vectors_only),
                            ("mrr_vectors_only", mrr_vectors_only)]:
            totals[name].append(value)
        if case["expected"] == []:  # nothing should be found: the filters must leave no article
            totals["no_match_correct"].append(with_filters.candidate_count == 0)

        llm_note = ""
        if check_llm:
            passed, llm_note = llm_check(case, with_filters)
            totals["llm_passed"].append(passed)

        rows.append(f"| {case['question']} | `{json.dumps(with_filters.filters, ensure_ascii=False)}` | "
                    f"{with_filters.candidate_count} | {as_text(recall)} | {as_text(mrr)} | "
                    f"{as_text(recall_vectors_only)} | {as_text(mrr_vectors_only)} | {milliseconds:.0f} | {llm_note} |")

    summary = (f"**With filters:** recall@{TOP_ARTICLES} {mean(totals['recall']):.2f}, MRR {mean(totals['mrr']):.2f} · "
               f"**Vector search only:** recall@{TOP_ARTICLES} {mean(totals['recall_vectors_only']):.2f}, "
               f"MRR {mean(totals['mrr_vectors_only']):.2f} · "
               f"**No-match questions correct:** {sum(totals['no_match_correct'])}/{len(totals['no_match_correct'])}")
    if check_llm:
        summary += f" · **LLM answers correct:** {sum(totals['llm_passed'])}/{len(totals['llm_passed'])}"
    RESULTS_FILE.write_text(
        f"# Evaluation\n\n{len(cases)} questions, embedding model `{EMBEDDING_MODEL}`, k={TOP_ARTICLES}.\n\n"
        f"{summary}\n\n"
        "| Question | Filters extracted | Candidates | Recall@k | MRR | Recall@k (no filters) | MRR (no filters) | ms | LLM |\n"
        "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    print(summary)
    print(f"details: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
