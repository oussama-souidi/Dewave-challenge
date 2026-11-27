# Voice-to-RAG Commerce Assistant

A customer asks a question by voice or text. The assistant transcribes it, finds matching products from
woodpeckershop.ch (German data) and answers with **one** Gemini call: a short answer in the customer's language,
one line per product, and numbered sources linking to the shop's article pages.

```
INGESTION (once)   scrape.py ─> data/articles.jsonl ─> index.py ─> data/index.npz
PER REQUEST        audio ─> speech.py ─> filters.py ─> retrieval.py ─> answer.py (1 LLM call) ─> app.py
                   (pipeline.py runs these in order and logs the latency of each stage)
```

Beyond the brief:
- **Terrace planner:** "I'm building a 4 × 3 m terrace" gets, per board, the best length and how many boards to buy.
- **Complete your project:** the matching substructure and the shop's recommended accessories (spacers…).
- **Spoken answers:** the browser reads the answer aloud in the customer's language.
- **Request log and answer cache:** every request goes to `logs/requests.jsonl`; a repeated question is answered
  without a new LLM call (about 50 ms instead of 2–5 s).

Data: 129 articles from 2 categories, *Terrassendielen Holz* (87) and *Terrassen-Unterkonstruktionen* (42),
with stock for 4 branches. Design reasoning is in [DESIGN.md](DESIGN.md).

## Run with Docker (recommended)

```powershell
copy .env.example .env      # then put your GEMINI_API_KEY in .env (free: https://aistudio.google.com/apikey)
docker compose up --build
```

Open http://localhost:7860. The first start downloads the embedding and Whisper models (~0.7 GB) into
a Docker volume; later starts reuse them.

## Run locally (Python 3.11)

```powershell
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # add GEMINI_API_KEY
.venv\Scripts\python src/index.py
.venv\Scripts\python src/app.py
```

## Commands

All code is in `src/`. Run every command from the project root: the code reads `data/`, `samples/` and `eval/` from there.

| Command | What it does |
|---|---|
| `python src/scrape.py` | Rebuilds `data/articles.jsonl`. Uses the page cache in `cache/`, so a re-run makes no page requests. A fresh run makes ~152 requests at 1 req/s and checks robots.txt for each one. |
| `python src/index.py` | Embeds the articles into `data/index.npz`. |
| `python src/app.py` | Web UI on http://localhost:7860. |
| `python src/pipeline.py "your question"` | The same pipeline from the command line (typed question). |
| `python src/eval.py` | Retrieval evaluation, writes `eval/results.md`. Add `--llm` to also check the answers (12 Gemini calls). |
| `python -m pytest` | Unit tests: filter extraction (EN/DE/FR/IT and real transcripts), language detection, product grouping, validation and rendering of the model's answer. |

## Code

| File | Role | Interface |
|---|---|---|
| `src/scrape.py` | Polite scraper and parser | `python src/scrape.py` |
| `src/catalog.py` | Articles (one per length) and products (lengths grouped) | `load_articles()`, `group_into_products()` |
| `src/filters.py` | Structured filters from the question, in plain code | `extract_filters()`, `article_matches()` |
| `src/retrieval.py` | Filters first, then vector similarity; builds the index | `search()`, `build_index()` |
| `src/speech.py` | Local speech-to-text (faster-whisper) | `transcribe()` |
| `src/language.py`, `src/text.py` | Customer language; accent-free text matching | `detect_text_language()`, `normalize()` |
| `src/answer.py` | The one LLM call, validation of its JSON, the customer's message | `generate_answer()`, `render_markdown()` |
| `src/project.py` | Terrace size from the question, board plan (best length, number of boards) | `extract_terrace_size()`, `plan_boards()` |
| `src/request_log.py` | Every request to `logs/requests.jsonl`; reuses earlier answers | `cache_key()`, `cached_reply()`, `log_request()` |
| `src/pipeline.py` | Runs the stages in order, logs latency per stage | `ask()` |
| `src/app.py` | Gradio web UI | `python src/app.py` |
| `src/eval.py`, `eval/` | 12 test questions with expected article numbers, and results | `python src/eval.py [--llm]` |
| `tests/` | pytest unit tests | `python -m pytest` |
| `samples/` | 7 voice samples, including a no-match and an ambiguous request | |
| `data/articles.jsonl` | The collected dataset | |
