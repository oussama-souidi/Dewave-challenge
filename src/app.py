"""Web UI: conversation | voice question, side by side.

The question shows up in the chat at once and the answer follows. Voice questions show their transcript
before the answer is ready, and answers can be read aloud by the browser. The microphone is recorded by
the browser, so this also works in Docker. Each question is answered on its own (one LLM call, no chat
memory); the chat only shows the history.
"""
from pathlib import Path

import gradio as gr

import pipeline
from answer import render_markdown, spoken_text, texts_for
from pipeline import PipelineResult

# ---------------------------------------------------------------- look and feel (woodpeckershop.ch)
# Colours measured on woodpeckershop.ch. Its font, Gotham, is licensed; Open Sans is the shop's own fallback.
PETROL, TEAL, PAGE, MUTED, LINE = "#314e5a", "#648f92", "#f4f4f4", "#666666", "#e1e1e1"
THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Open Sans"), "Helvetica", "Arial", "sans-serif"],
    radius_size=gr.themes.sizes.radius_none,  # the shop uses square corners everywhere
).set(
    body_background_fill=PAGE,
    body_text_color="#000000",
    body_text_color_subdued=MUTED,
    block_background_fill="#ffffff",
    block_border_color=LINE,
    block_label_text_color=MUTED,
    block_title_text_color=PETROL,
    color_accent=TEAL,
    color_accent_soft="#e3ecec",
    button_primary_background_fill=PETROL,
    button_primary_background_fill_hover=TEAL,
    button_primary_text_color="#ffffff",
    button_primary_border_color=PETROL,
    input_border_color_focus=TEAL,
    link_text_color=PETROL,
    link_text_color_visited=PETROL,
    loader_color=TEAL,
)
CSS = f"""
/* Gradio 6 drops elem_classes on Columns, so panels are styled as children of the .panels row */
.panels {{ gap:20px; }}
.panels > .column {{ background:#fff; border:1px solid {LINE}; gap:12px !important; padding:0 14px 14px !important; }}
.panels > .column > .block:first-child {{ margin:0 -14px !important; width:auto !important; }}  /* full-bleed header */
.panel-head {{ background:#fafafa; border-bottom:1px solid {LINE}; padding:14px 18px; }}
.panel-head h3 {{ margin:0; font-size:1.05rem; font-weight:700; color:#000; }}
.panel-head p {{ margin:2px 0 0; color:{MUTED}; font-size:.9rem; }}
"""
# Fit the viewport on desktop: the page never scrolls, only the chat and the voice panel do.
# Gradio's wrappers (body > ... > main.contain > column) are already flex columns; make each fill its
# parent and let the panels row take what is left. Below 900px columns stack, so normal scrolling.
# Raw <style> in <head> because Gradio scopes `css` under `.contain`, which can't reach body/footer/wrappers.
FIT_VIEWPORT = """<style>
@media (min-width: 900px) {
  body { overflow: hidden; }
  .gradio-container footer { display: none !important; }
  .gradio-container .main { height: 100vh; padding: 12px 20px !important; box-sizing: border-box; }
  .main > .wrap, .main > .wrap > main.contain, main.contain > .column { flex: 1 1 auto !important; min-height: 0 !important; height: 100%; }
  .panels { flex: 1 1 0 !important; min-height: 0; flex-wrap: nowrap !important; }
  .panels > .column { min-height: 0; height: 100%; overflow: hidden; }
  .panels .chat-box, .panels > .column:last-child > .column {
    flex: 1 1 0 !important; min-height: 0 !important; height: auto !important; }
  .panels > .column:last-child > .column { overflow-y: auto; }
}
</style>"""
# The shop has no dark mode; pin light mode so the demo looks the same on any laptop.
FORCE_LIGHT_MODE = """() => { const url = new URL(location.href);
  if (url.searchParams.get('__theme') !== 'light') { url.searchParams.set('__theme', 'light'); location.replace(url.href); } }"""
# Read the answer aloud with the browser's own speech synthesis: no server, no cost, works in Docker.
SPEAK_ANSWER = """(text, language, enabled) => {
  window.speechSynthesis.cancel();
  if (!enabled || !text) return;
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = {en: 'en-GB', de: 'de-CH', fr: 'fr-CH', it: 'it-CH'}[language] || 'en-GB';
  const voice = window.speechSynthesis.getVoices().find(v => v.lang.startsWith(language));
  if (voice) utterance.voice = voice;
  window.speechSynthesis.speak(utterance);
}"""
STOP_SPEAKING = "() => { window.speechSynthesis.cancel(); }"

# ---------------------------------------------------------------- texts
EXAMPLE_QUESTIONS = [
    "I'm building a 4 x 3 m terrace. Which larch decking boards do you have?",
    "I need a thermo-ash board at least three metres long.",
    "Are any ipe boards on promotion?",
    "Which boards are in stock in Reiden?",
    "Habt ihr Terrassendielen aus Robinie?",
]
WELCOME = [{"role": "assistant", "content": "Hello! I can help you choose decking boards and substructures: wood "
            "types, sizes, promotions and stock in our branches. Tell me the size of your terrace and I'll work out "
            "how many boards you need. Type your question, or ask by voice on the right."}]
SEARCHING = "_Searching the catalogue…_"
LISTENING = "_Transcribing your question…_"
NOT_HEARD = {
    "en": "Sorry, I didn't catch that. Please try again.",
    "de": "Entschuldigung, das habe ich nicht verstanden. Bitte nochmals versuchen.",
    "fr": "Désolé, je n'ai pas compris. Veuillez réessayer.",
    "it": "Scusi, non ho capito. Riprovi per favore.",
}


def developer_details(result: PipelineResult) -> dict:
    """What an engineer wants to see in the demo: filters, scores, latency, tokens, cache."""
    return {
        "answer_type": result.answer.kind,
        "language": result.language,
        "filters": result.search.filters,
        "terrace": vars(result.terrace) if result.terrace else None,
        "candidates_after_filters": result.search.candidate_count,
        "cached_answer": result.cache_hit,
        "latency_ms": result.latency_ms,
        "tokens": result.answer.token_usage,
        "invalid_product_refs": result.answer.invalid_refs,
        "llm_error": result.answer.intro if result.answer.kind == "error" else None,
        "top_articles": [{"article_no": article["article_no"], "score": score, "name": article["name"]}
                         for article, score in result.search.top_articles],
    }


# ---------------------------------------------------------------- event handlers
# Each handler is a generator: every `yield` updates the screen, so the question appears immediately.
# A yield is a dict {component: new value}; components not in the dict stay as they are.
# (The components are created in the layout below; the handlers only run after that.)
def user_message(text: str) -> dict:
    return {"role": "user", "content": text}


def assistant_message(text: str) -> dict:
    return {"role": "assistant", "content": text}


def finished(history: list, result: PipelineResult) -> dict:
    reply = render_markdown(result.answer, result.language, result.terrace)
    return {chat: history + [assistant_message(reply)], details: developer_details(result),
            spoken_answer: spoken_text(result.answer, result.language), answer_language: result.language}


def failed(history: list, error: Exception) -> dict:
    """Unexpected error (bad audio file, stale index...): never leave the chat stuck on "Searching…"."""
    message = texts_for("en")["unavailable"]
    return {chat: history + [assistant_message(message)], details: {"error": f"{type(error).__name__}: {error}"},
            spoken_answer: message, answer_language: "en"}


def on_typed_question(question: str, history: list):
    question = (question or "").strip()
    if not question:
        yield {}
        return
    history = history + [user_message(question)]
    yield {chat: history + [assistant_message(SEARCHING)], question_box: "", spoken_answer: ""}
    try:
        yield finished(history, pipeline.answer_question(question))
    except Exception as error:
        yield failed(history, error)


def on_voice_question(audio_path: str | None, history: list):
    if not audio_path:
        raise gr.Error("Record or upload a question first.")
    yield {chat: history + [user_message("🎤 …"), assistant_message(LISTENING)], spoken_answer: ""}
    try:
        transcript, language, speech_ms = pipeline.transcribe_question(audio_path)  # language auto-detected
        if not transcript:  # silence: don't spend the LLM call on an empty question
            not_heard = NOT_HEARD.get(language, NOT_HEARD["en"])
            yield {chat: history + [user_message("🎤 …"), assistant_message(not_heard)], audio_input: None,
                   spoken_answer: not_heard, answer_language: language}
            return
        history = history + [user_message(f"🎤 {transcript}")]
        yield {chat: history + [assistant_message(SEARCHING)]}
        result = pipeline.answer_question(transcript, language, {"speech_to_text": speech_ms})
        yield finished(history, result) | {audio_input: None}
    except Exception as error:
        yield failed(history, error) | {audio_input: None}


# ---------------------------------------------------------------- layout
def panel_head(title: str, subtitle: str) -> gr.HTML:
    return gr.HTML(f'<div class="panel-head"><h3>{title}</h3><p>{subtitle}</p></div>')


with gr.Blocks(title="Woodpecker Voice Assistant", fill_width=True) as demo:
    with gr.Row(elem_classes="panels"):
        with gr.Column(scale=1):  # equal scales: each panel takes half the width
            panel_head("Conversation", "Answers use only our catalogue and link to the products.")
            chat = gr.Chatbot(WELCOME, show_label=False, height="100%", elem_classes="chat-box")
            question_box = gr.Textbox(placeholder="Ask about wood types, sizes, promotions, stock…",
                                      show_label=False, submit_btn=True)

        with gr.Column(scale=1):
            panel_head("Ask by voice", "Record or upload a question in any of our languages, then press the button.")
            with gr.Column():
                audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", show_label=False)
                read_aloud = gr.Checkbox(value=True, label="🔊 Read answers aloud")
                gr.Examples([[question] for question in EXAMPLE_QUESTIONS], [question_box],
                            label="Try asking (click, then press Enter)")
                with gr.Accordion("Developer details", open=False):
                    gr.Examples([[str(path)] for path in sorted(Path("samples").glob("*.wav"))], [audio_input],
                                label="Recorded voice samples")
                    details = gr.JSON(label="Filters, scores, latency per stage, tokens, cache")
            ask_by_voice = gr.Button("Ask by voice", variant="primary", size="lg")  # outside: pinned at the bottom
    # Not shown: what the browser reads aloud, and in which language
    spoken_answer = gr.Textbox(visible=False)
    answer_language = gr.Textbox(visible=False)

    outputs = [chat, details, question_box, audio_input, spoken_answer, answer_language]
    speak = dict(fn=None, inputs=[spoken_answer, answer_language, read_aloud], js=SPEAK_ANSWER)
    question_box.submit(None, js=STOP_SPEAKING)
    question_box.submit(on_typed_question, [question_box, chat], outputs).then(**speak)
    ask_by_voice.click(None, js=STOP_SPEAKING)
    ask_by_voice.click(on_voice_question, [audio_input, chat], outputs).then(**speak)
    read_aloud.change(None, js=STOP_SPEAKING)


if __name__ == "__main__":
    from retrieval import article_vectors, embedding_model
    from speech import whisper_model
    article_vectors(), embedding_model(), whisper_model()  # load models before the first (demo) question
    demo.launch(theme=THEME, css=CSS, js=FORCE_LIGHT_MODE, head=FIT_VIEWPORT)  # host/port: GRADIO_SERVER_NAME/_PORT
