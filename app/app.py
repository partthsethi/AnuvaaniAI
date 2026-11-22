"""Gradio demo app for English -> Haryanvi translation with a user feedback loop."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Optional, Tuple
import gradio as gr

# Ensure src is on sys.path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from hrmt.config import load_config
from hrmt.data.normalize import strip_zero_width
from hrmt.translate import HaryanviTranslator

# Globals
config = load_config()
FEEDBACK_FILE = ROOT_DIR / "data" / "feedback" / "corrections.jsonl"
FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)

# Lazy initialized translator
_translator: Optional[HaryanviTranslator] = None


def get_translator() -> HaryanviTranslator:
    """Retrieve or lazily initialize the translator."""
    global _translator
    if _translator is None:
        adapter_path = Path(config.training.output_dir) / "best_adapter"
        if not adapter_path.exists():
            adapter_path = Path(config.training.output_dir) / "smoke_run" / "best_adapter"
        _translator = HaryanviTranslator(
            model_name_or_path=config.model.name_or_path,
            adapter_path=str(adapter_path) if adapter_path.exists() else None,
            src_lang=config.model.src_lang,
            tgt_lang=config.model.tgt_lang,
        )
    return _translator


CONTROL_CHAR_REGEX = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def sanitize_text(text: str, max_chars: int = 500) -> str:
    """Clean and constrain input text."""
    if not text:
        return ""
    # Strip zero width
    text = strip_zero_width(text)
    # Remove control characters
    text = CONTROL_CHAR_REGEX.sub("", text)
    # Strip borders
    text = text.strip()
    # Truncate
    return text[:max_chars]


def translate_input(english_text: str, num_beams: int = 4) -> str:
    """Translate English input to Haryanvi."""
    cleaned = sanitize_text(english_text, max_chars=300)
    if not cleaned:
        return "Please enter an English sentence to translate."
    try:
        translator = get_translator()
        return translator.translate(cleaned, num_beams=int(num_beams))
    except Exception as e:
        return f"Error during translation: {str(e)}"


def submit_correction(
    english_source: str,
    model_output: str,
    user_correction: str,
) -> str:
    """Validate and record user correction to feedback file."""
    en_clean = sanitize_text(english_source, max_chars=300)
    model_clean = sanitize_text(model_output, max_chars=300)
    correction_clean = sanitize_text(user_correction, max_chars=300)

    if not en_clean:
        return "⚠️ Error: English source text is empty."
    if not correction_clean:
        return "⚠️ Error: Please provide a suggested correction in Haryanvi."

    # Validate that correction contains Devanagari script
    if not re.search(r"[\u0900-\u097F]", correction_clean):
        return "⚠️ Error: Suggested Haryanvi translation must be written in Devanagari script."

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "en": en_clean,
        "model_output": model_clean,
        "user_correction": correction_clean,
    }

    try:
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return "✅ Thank you! Your correction has been recorded for model improvement."
    except Exception as e:
        return f"⚠️ Failed to save correction: {str(e)}"


def build_app() -> gr.Blocks:
    """Construct Gradio UI."""
    with gr.Blocks(title="English to Haryanvi Neural MT") as demo:
        gr.Markdown(
            "# 🌾 English → Haryanvi Neural Machine Translation\n"
            "Translate colloquial English into Haryanvi written in Devanagari script, "
            "fine-tuned on NLLB-200 with LoRA."
        )

        with gr.Row():
            with gr.Column():
                input_text = gr.Textbox(
                    label="English Source Text",
                    placeholder="Enter English sentence (e.g., Where are you going?)",
                    lines=3,
                    max_lines=6,
                )
                beam_slider = gr.Slider(
                    label="Beam Search Width",
                    minimum=1,
                    maximum=8,
                    value=4,
                    step=1,
                )
                translate_btn = gr.Button("Translate to Haryanvi", variant="primary")

            with gr.Column():
                output_text = gr.Textbox(
                    label="Haryanvi Translation (Devanagari)",
                    placeholder="Translation will appear here...",
                    lines=3,
                    interactive=False,
                )

        translate_btn.click(
            fn=translate_input,
            inputs=[input_text, beam_slider],
            outputs=[output_text],
        )

        gr.Markdown("---")
        with gr.Accordion("💡 Suggest a Better Translation (Feedback Loop)", open=True):
            gr.Markdown(
                "Native speakers: If the model's translation sounds awkward or incorrect, "
                "please suggest the authentic Haryanvi phrasing below."
            )
            correction_input = gr.Textbox(
                label="Your Suggested Haryanvi Translation",
                placeholder="लिखो हरियाणवी में (जैसे: कड़े जा रह्या सै?)",
                lines=2,
            )
            submit_btn = gr.Button("Submit Correction", variant="secondary")
            feedback_status = gr.Markdown()

            submit_btn.click(
                fn=submit_correction,
                inputs=[input_text, output_text, correction_input],
                outputs=[feedback_status],
            )

        gr.Examples(
            examples=[
                ["Where are you going?", 4],
                ["What is your name?", 4],
                ["The weather is very good today.", 4],
                ["I will not go to work today.", 4],
                ["Come here quickly.", 4],
            ],
            inputs=[input_text, beam_slider],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
