"""One customer request end to end, with the latency of every stage logged.

    audio --speech.transcribe--> question --retrieval.search--> products --answer.generate_answer--> Answer

Interface:
    ask(question="...")              typed question
    ask(audio_path="question.wav")   voice question
The UI calls the two halves separately (transcribe_question, answer_question) so it can show the
transcript while the answer is still being written.

A question that was already answered with the same products is served from the request log
(request_log.py) instead of calling the LLM again: same quality, about a second faster, no tokens.

Command line: python src/pipeline.py "Which larch decking boards do you have?"
"""
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
from dotenv import load_dotenv

import speech
from answer import Answer, generate_answer, parse_answer, render_markdown
from language import detect_text_language
from project import TerraceSize, extract_terrace_size
from request_log import cache_key, cached_reply, log_request
from retrieval import SearchResult, search

load_dotenv()  # GEMINI_API_KEY, GEMINI_MODEL, WHISPER_MODEL from .env
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("pipeline")


@dataclass
class PipelineResult:
    question: str
    language: str
    search: SearchResult
    answer: Answer
    terrace: TerraceSize | None = None  # size of the customer's terrace, if the question gives one
    cache_hit: bool = False  # answer reused from the request log, no LLM call
    latency_ms: dict[str, int] = field(default_factory=dict)


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def transcribe_question(audio_path: str, spoken_language: str | None = None) -> tuple[str, str, int]:
    """Returns (transcript, language, milliseconds)."""
    started = time.perf_counter()
    transcript, language = speech.transcribe(audio_path, spoken_language)
    milliseconds = elapsed_ms(started)
    log.info("speech_to_text: %d ms", milliseconds)
    return transcript, language, milliseconds


def answer_question(question: str, language: str | None = None, latency_ms: dict | None = None) -> PipelineResult:
    """Search the catalogue, then make the one LLM call (or reuse an earlier identical answer).
    language=None: detect it from the text."""
    latency_ms = dict(latency_ms or {})
    language = language or detect_text_language(question)

    started = time.perf_counter()
    search_result = search(question)
    latency_ms["retrieval"] = elapsed_ms(started)
    log.info("retrieval: %d ms (%d candidates, filters %s)",
             latency_ms["retrieval"], search_result.candidate_count, search_result.filters)

    started = time.perf_counter()
    key = cache_key(question, language, search_result.products)
    earlier_reply = cached_reply(key)
    try:
        if earlier_reply is not None:
            answer = parse_answer(earlier_reply, search_result.products)  # validated again against today's products
            answer.model_reply = earlier_reply
        else:
            answer = generate_answer(question, search_result, language)
    except (RuntimeError, httpx.HTTPError, ValueError) as error:  # ValueError: empty or malformed model reply
        # The customer gets a friendly message (render_markdown); the cause goes to the log and developer details.
        log.error("llm failed: %s", error)
        answer = Answer(kind="error", intro=str(error))
    latency_ms["llm"] = elapsed_ms(started)
    log.info("llm: %d ms%s", latency_ms["llm"], " (cached answer)" if earlier_reply is not None else "")

    latency_ms["total"] = sum(milliseconds for stage, milliseconds in latency_ms.items() if stage != "total")
    result = PipelineResult(question, language, search_result, answer, terrace=extract_terrace_size(question),
                            cache_hit=earlier_reply is not None, latency_ms=latency_ms)
    log_request({
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": question,
        "language": language,
        "filters": search_result.filters,
        "candidates": search_result.candidate_count,
        "products": [product.variants[0].article_no for product in search_result.products],
        "answer_type": answer.kind,
        "cache_hit": result.cache_hit,
        "latency_ms": latency_ms,
        "tokens": answer.token_usage,
        "cache_key": key,
        "model_reply": answer.model_reply if answer.kind != "error" else None,
    })
    return result


def ask(question: str | None = None, audio_path: str | None = None, spoken_language: str | None = None) -> PipelineResult:
    """Typed or spoken question -> full result. spoken_language (e.g. "en") skips language auto-detection."""
    latency_ms, language = {}, None
    if audio_path:
        question, language, latency_ms["speech_to_text"] = transcribe_question(audio_path, spoken_language)
    if not question:
        raise ValueError("no question: record audio or type text")
    return answer_question(question, language, latency_ms)


if __name__ == "__main__":
    import sys
    result = ask(" ".join(sys.argv[1:]))
    print(f"[{result.answer.kind}{', cached' if result.cache_hit else ''}]\n"
          f"{render_markdown(result.answer, result.language, result.terrace)}\n\nlatency: {result.latency_ms}")
