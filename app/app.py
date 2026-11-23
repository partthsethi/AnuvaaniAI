"""Interactive Gradio Web Application for Anuvaani AI.

High-precision neural machine translation across Hindi, Punjabi, and English.
Includes dynamic language selection, instant rock-solid Light/Dark theme switching,
virtual on-screen keyboards for all three languages, and a script-aware feedback loop.
"""

from datetime import datetime, timezone
import html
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

from hrmt.config import (
    load_config,
    resolve_lang_code,
    resolve_lang_iso,
    resolve_lang_name,
    SUPPORTED_LANGUAGES,
)
from hrmt.data.normalize import strip_zero_width
from hrmt.data.schema import DEVANAGARI_REGEX, GURMUKHI_REGEX, LATIN_REGEX
from hrmt.translate import MultilingualTranslator, PunjabiTranslator

# Configuration & Feedback Storage
config = load_config()
FEEDBACK_FILE = ROOT_DIR / "data" / "feedback" / "corrections.jsonl"
FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)

# Lazy-initialized translator
_translator: Optional[MultilingualTranslator] = None


def get_translator() -> MultilingualTranslator:
    """Retrieve or lazily initialize the multilingual translator."""
    global _translator
    if _translator is None:
        adapter_path = Path(config.training.output_dir) / "best_adapter"
        if not adapter_path.exists():
            candidate = Path(config.training.output_dir) / "smoke_run" / "best_adapter"
            if candidate.exists():
                cfg_f = candidate / "adapter_config.json"
                if cfg_f.exists():
                    try:
                        with open(cfg_f, "r", encoding="utf-8") as f:
                            ad_cfg = json.load(f)
                        if ad_cfg.get("base_model_name_or_path") == config.model.name_or_path:
                            adapter_path = candidate
                    except Exception:
                        pass

        _translator = MultilingualTranslator(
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
    text = strip_zero_width(text)
    text = CONTROL_CHAR_REGEX.sub("", text)
    text = text.strip()
    return text[:max_chars]


def translate_input(
    text: str,
    src_lang: str = "English",
    tgt_lang: str = "Hindi",
    num_beams: int = 4,
) -> str:
    """Translate text between selected source and target languages."""
    cleaned = sanitize_text(text, max_chars=500)
    if not cleaned:
        return "⚠️ Please enter text to translate."

    if src_lang == tgt_lang:
        return cleaned

    try:
        translator = get_translator()
        return translator.translate(
            cleaned,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            num_beams=int(num_beams),
        )
    except Exception as e:
        return f"Error during translation: {str(e)}"


def swap_languages(src: str, tgt: str) -> Tuple[str, str]:
    """Swap source and target languages."""
    return tgt, src


def submit_correction(
    english_source: str,
    model_output: str,
    user_correction: str,
    src_lang: str = "English",
    tgt_lang: str = "Punjabi",
) -> str:
    """Validate and record user correction for model improvement."""
    src_clean = sanitize_text(english_source, max_chars=300)
    model_clean = sanitize_text(model_output, max_chars=300)
    correction_clean = sanitize_text(user_correction, max_chars=300)

    if not src_clean:
        return "⚠️ Error: Source text is empty."
    if not correction_clean:
        return "⚠️ Error: Please provide a suggested correction."

    tgt_code = resolve_lang_code(tgt_lang)

    # Validate target script
    if tgt_code == "pan_Guru" and not GURMUKHI_REGEX.search(correction_clean):
        return "⚠️ Error: Suggested Punjabi translation must be written in Gurmukhi script (U+0A00-U+0A7F)."
    elif tgt_code == "hin_Deva" and not DEVANAGARI_REGEX.search(correction_clean):
        return "⚠️ Error: Suggested Hindi translation must be written in Devanagari script (U+0900-U+097F)."
    elif tgt_code == "eng_Latn" and not LATIN_REGEX.search(correction_clean):
        return "⚠️ Error: Suggested English translation must contain Latin characters."

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_text": src_clean,
        "english": src_clean,
        "en": src_clean,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "model_output": model_clean,
        "user_correction": correction_clean,
        "punjabi": correction_clean if tgt_code == "pan_Guru" else "",
        "hindi": correction_clean if tgt_code == "hin_Deva" else "",
    }

    try:
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return f"✅ Thank you! Your {tgt_lang} correction has been recorded for model improvement."
    except Exception as e:
        return f"⚠️ Failed to save correction: {str(e)}"


# ============================================================================
# Virtual Keyboard Layout Generators
# ============================================================================

def _make_key(ch: str, label: Optional[str] = None, is_action: bool = False, action: Optional[str] = None) -> str:
    lbl = html.escape(label or ch)
    cls = "vk-key vk-action-btn" if is_action else "vk-key"
    data_attr = f'data-action="{action}"' if action else f'data-char="{html.escape(ch)}"'
    return f'<button type="button" class="{cls}" {data_attr}>{lbl}</button>'


def generate_hindi_keyboard_html() -> str:
    """Generate on-screen virtual keyboard for Hindi (Devanagari)."""
    vowels = ["अ", "आ", "इ", "ई", "उ", "ऊ", "ऋ", "ए", "ऐ", "ओ", "औ", "अं", "अः"]
    matras = ["ा", "ि", "ी", "ु", "ू", "ृ", "े", "ै", "ो", "ौ", "ं", "ँ", "ः", "्", "़"]
    row1 = ["क", "ख", "ग", "घ", "ङ", "च", "छ", "ज", "झ", "ञ"]
    row2 = ["ट", "ठ", "ड", "ढ", "ण", "त", "थ", "द", "ध", "न"]
    row3 = ["प", "फ", "ब", "भ", "म", "य", "र", "ल", "व"]
    row4 = ["श", "ष", "स", "ह", "क्ष", "त्र", "ज्ञ", "श्र", "ड़", "ढ़", "फ़", "ज़"]
    numerals_punct = ["।", "॥", "०", "१", "२", "३", "४", "५", "६", "७", "८", "९", "?", "!"]

    def row_html(keys, label=None):
        tag = f'<span class="vk-row-tag">{label}</span>' if label else ""
        return f'<div class="vk-row">{tag}' + "".join(_make_key(k) for k in keys) + '</div>'

    html_out = f"""
    <div class="vk-layout" id="vk-hindi">
        {row_html(vowels, "स्वर")}
        {row_html(matras, "मात्रा")}
        {row_html(row1, "व्यंजन")}
        {row_html(row2)}
        {row_html(row3)}
        {row_html(row4)}
        {row_html(numerals_punct, "अंक/चिह्न")}
        <div class="vk-row vk-actions">
            {_make_key(" ", label="␣ Space", is_action=True, action="space")}
            {_make_key("", label="⌫ Backspace", is_action=True, action="backspace")}
            {_make_key("", label="✕ Clear", is_action=True, action="clear")}
        </div>
    </div>
    """
    return html_out


def generate_punjabi_keyboard_html() -> str:
    """Generate on-screen virtual keyboard for Punjabi (Gurmukhi)."""
    vowels = ["ੳ", "ਅ", "ੲ", "ਸ", "ਹ", "ਆ", "ਇ", "ਈ", "ਉ", "ਊ", "ਏ", "ਐ", "ਓ", "ਔ"]
    matras = ["ਾ", "ਿ", "ੀ", "ੁ", "ੂ", "ੇ", "ੈ", "ੋ", "ੌ", "ਂ", "ੰ", "ੱ", "੍", "਼"]
    row1 = ["ਕ", "ਖ", "ਗ", "ਘ", "ਙ", "ਚ", "ਛ", "ਜ", "ਝ", "ਞ"]
    row2 = ["ਟ", "ਠ", "ਡ", "ਢ", "ਣ", "ਤ", "ਥ", "ਦ", "ਧ", "ਨ"]
    row3 = ["ਪ", "ਫ", "ਬ", "ਭ", "ਮ", "ਯ", "ਰ", "ਲ", "ਵ", "ੜ"]
    row4 = ["ਸ਼", "ਖ਼", "ਗ਼", "ਜ਼", "ਫ਼", "ਲ਼"]
    numerals_punct = ["।", "॥", "੦", "੧", "੨", "੩", "੪", "੫", "੬", "੭", "੮", "੯", "?", "!"]

    def row_html(keys, label=None):
        tag = f'<span class="vk-row-tag">{label}</span>' if label else ""
        return f'<div class="vk-row">{tag}' + "".join(_make_key(k) for k in keys) + '</div>'

    html_out = f"""
    <div class="vk-layout" id="vk-punjabi">
        {row_html(vowels, "ਸਵਰ")}
        {row_html(matras, "ਮਾਤਰਾਵਾਂ")}
        {row_html(row1, "ਵਿਅੰਜਨ")}
        {row_html(row2)}
        {row_html(row3)}
        {row_html(row4, "ਪੈਰ ਬਿੰਦੀ")}
        {row_html(numerals_punct, "ਅੰਕ/ਚਿੰਨ੍ਹ")}
        <div class="vk-row vk-actions">
            {_make_key(" ", label="␣ Space", is_action=True, action="space")}
            {_make_key("", label="⌫ Backspace", is_action=True, action="backspace")}
            {_make_key("", label="✕ Clear", is_action=True, action="clear")}
        </div>
    </div>
    """
    return html_out


def generate_english_keyboard_html() -> str:
    """Generate on-screen virtual keyboard for English."""
    num_row = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
    row1 = ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"]
    row2 = ["A", "S", "D", "F", "G", "H", "J", "K", "L"]
    row3 = ["Z", "X", "C", "V", "B", "N", "M", ",", ".", "?", "!"]

    def row_html(keys, label=None):
        tag = f'<span class="vk-row-tag">{label}</span>' if label else ""
        return f'<div class="vk-row">{tag}' + "".join(_make_key(k) for k in keys) + '</div>'

    html_out = f"""
    <div class="vk-layout" id="vk-english">
        {row_html(num_row, "123")}
        {row_html(row1, "QWERTY")}
        {row_html(row2)}
        {row_html(row3)}
        <div class="vk-row vk-actions">
            {_make_key(" ", label="␣ Space", is_action=True, action="space")}
            {_make_key("", label="⌫ Backspace", is_action=True, action="backspace")}
            {_make_key("", label="✕ Clear", is_action=True, action="clear")}
        </div>
    </div>
    """
    return html_out


# ============================================================================
# CSS and JavaScript injection with Robust Theme Switching & Text Input
# ============================================================================

CUSTOM_STYLES_AND_SCRIPTS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Noto+Sans+Devanagari:wght@400;500;600;700&family=Noto+Sans+Gurmukhi:wght@400;500;600;700&display=swap" rel="stylesheet">

<style id="anuvaani-base-styles">
/* Typography across all controls */
body, .gradio-container, button, input, textarea, select {
    font-family: 'Plus Jakarta Sans', 'Noto Sans Devanagari', 'Noto Sans Gurmukhi', system-ui, -apple-system, sans-serif !important;
}

.devanagari-font textarea, .devanagari-font input,
.gurmukhi-font textarea, .gurmukhi-font input,
.latin-font textarea, .latin-font input,
#source-textbox textarea, #target-textbox textarea {
    font-family: 'Plus Jakarta Sans', 'Noto Sans Devanagari', 'Noto Sans Gurmukhi', system-ui, sans-serif !important;
    font-size: 1.15rem !important;
    line-height: 1.65 !important;
    border-radius: 12px !important;
}

/* Header & Banner */
.app-header-container {
    padding: 16px 20px;
    border-radius: 16px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}

.app-header-title {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.6px !important;
    margin-bottom: 4px !important;
    background: linear-gradient(135deg, #4f46e5 0%, #06b6d4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    display: inline-block;
}

.app-header-badges {
    display: inline-flex;
    gap: 8px;
    align-items: center;
    margin-left: 10px;
    vertical-align: middle;
}

.header-badge {
    font-size: 0.75rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 20px;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}

.badge-live {
    background: rgba(16, 185, 129, 0.15);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.3);
}

.badge-model {
    background: rgba(99, 102, 241, 0.15);
    color: #6366f1;
    border: 1px solid rgba(99, 102, 241, 0.3);
}

.app-header-desc {
    font-size: 1.02rem !important;
    margin-top: 2px !important;
    margin-bottom: 0px !important;
    font-weight: 500 !important;
}

/* Virtual Keyboard Styles */
.vk-layout {
    border-radius: 12px;
    padding: 10px;
    margin-top: 4px;
}

.vk-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 6px;
    align-items: center;
}

.vk-row-tag {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    min-width: 58px;
    text-align: center;
    user-select: none;
}

.vk-key {
    border-radius: 8px;
    font-size: 1.08rem;
    font-weight: 600;
    min-width: 38px;
    height: 38px;
    padding: 2px 7px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    transition: all 0.12s ease;
    user-select: none;
}

.vk-key:hover {
    transform: translateY(-2px);
    box-shadow: 0 3px 6px rgba(0,0,0,0.12);
}

.vk-key:active {
    transform: translateY(0);
}

.vk-action-btn {
    font-size: 0.88rem;
    font-weight: 700;
    padding: 2px 14px;
    min-width: 85px;
}

.vk-actions {
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px dashed rgba(128, 128, 128, 0.25);
    justify-content: flex-end;
}

.lang-swap-btn {
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    margin-top: 25px !important;
    min-width: 56px !important;
    border-radius: 12px !important;
}

/* Action toolbars */
.action-toolbar {
    display: flex;
    gap: 8px;
    margin-top: 8px;
    justify-content: flex-end;
}

.copy-btn {
    padding: 6px 14px;
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #334155;
    transition: all 0.15s ease;
}

.copy-btn:hover {
    background: #f1f5f9;
    border-color: #94a3b8;
}

/* Theme Toggle Button */
.theme-switch-container {
    display: flex;
    justify-content: flex-end;
    align-items: center;
}

.theme-toggle-btn {
    padding: 8px 18px;
    border-radius: 24px;
    font-size: 0.92rem;
    font-weight: 700;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    transition: all 0.2s ease;
    border: 2px solid #4f46e5;
    background: #4f46e5;
    color: #ffffff;
    box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
}

.theme-toggle-btn:hover {
    transform: scale(1.03);
    box-shadow: 0 4px 10px rgba(79, 70, 229, 0.35);
}
</style>

<script>
(function() {
    // -------------------------------------------------------------------------
    // Universal Light / Dark Theming with Dynamic Style Tag Injection
    // -------------------------------------------------------------------------
    const LIGHT_CSS = `
        html, body, .gradio-container, .gradio-container * {
            color-scheme: light !important;
        }
        body, .gradio-container {
            background-color: #f8fafc !important;
            background: #f8fafc !important;
            color: #0f172a !important;
        }
        .block, .panel, .form, .box, textarea, input, select {
            background-color: #ffffff !important;
            background: #ffffff !important;
            color: #0f172a !important;
            border-color: #cbd5e1 !important;
        }
        .app-header-container {
            background: linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%) !important;
            border: 1px solid #e2e8f0 !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04) !important;
        }
        .vk-key {
            background-color: #f1f5f9 !important;
            color: #0f172a !important;
            border: 1px solid #cbd5e1 !important;
        }
        .vk-key:hover {
            background-color: #e2e8f0 !important;
            border-color: #94a3b8 !important;
        }
        .vk-row-tag {
            background-color: #e2e8f0 !important;
            color: #475569 !important;
        }
        .app-header-desc {
            color: #475569 !important;
        }
        .theme-toggle-btn {
            background: #4f46e5 !important;
            border-color: #4f46e5 !important;
            color: #ffffff !important;
        }
        .copy-btn {
            background: #ffffff !important;
            color: #334155 !important;
            border: 1px solid #cbd5e1 !important;
        }
        .copy-btn:hover {
            background: #f1f5f9 !important;
        }
    `;

    const DARK_CSS = `
        html, body, .gradio-container, .gradio-container * {
            color-scheme: dark !important;
        }
        body, .gradio-container {
            background-color: #0b0f19 !important;
            background: #0b0f19 !important;
            color: #f8fafc !important;
        }
        .block, .panel, .form, .box, textarea, input, select {
            background-color: #111827 !important;
            background: #111827 !important;
            color: #f8fafc !important;
            border-color: #1f2937 !important;
        }
        .app-header-container {
            background: linear-gradient(180deg, #111827 0%, #0b0f19 100%) !important;
            border: 1px solid #1f2937 !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25) !important;
        }
        .vk-key {
            background-color: #1f2937 !important;
            color: #f3f4f6 !important;
            border: 1px solid #374151 !important;
        }
        .vk-key:hover {
            background-color: #374151 !important;
            border-color: #6b7280 !important;
        }
        .vk-row-tag {
            background-color: #374151 !important;
            color: #9ca3af !important;
        }
        .app-header-desc {
            color: #94a3b8 !important;
        }
        .theme-toggle-btn {
            background: #6366f1 !important;
            border-color: #6366f1 !important;
            color: #ffffff !important;
        }
        .copy-btn {
            background: #1f2937 !important;
            color: #e2e8f0 !important;
            border: 1px solid #374151 !important;
        }
        .copy-btn:hover {
            background: #374151 !important;
        }
    `;

    window.applyTheme = function(theme) {
        const isDark = (theme || '').toLowerCase().includes('dark');
        let styleTag = document.getElementById('anuvaani-active-theme');
        if (!styleTag) {
            styleTag = document.createElement('style');
            styleTag.id = 'anuvaani-active-theme';
            document.head.appendChild(styleTag);
        }
        styleTag.innerHTML = isDark ? DARK_CSS : LIGHT_CSS;

        const doc = document.documentElement;
        const body = document.body;
        if (isDark) {
            doc.classList.add('dark');
            body.classList.add('dark');
        } else {
            doc.classList.remove('dark');
            body.classList.remove('dark');
        }

        const toggleBtn = document.getElementById('theme-toggle-btn');
        if (toggleBtn) {
            toggleBtn.innerHTML = isDark ? '☀️ Light Mode' : '🌙 Dark Mode';
        }

        try {
            localStorage.setItem('anuvaani_theme', isDark ? 'dark' : 'light');
        } catch(e) {}
    };

    window.toggleThemeNow = function() {
        const current = localStorage.getItem('anuvaani_theme') || 'light';
        const next = current === 'dark' ? 'light' : 'dark';
        window.applyTheme(next);
    };

    setTimeout(function() {
        const saved = (typeof localStorage !== 'undefined' && localStorage.getItem('anuvaani_theme')) || 'light';
        window.applyTheme(saved);
    }, 50);

    // -------------------------------------------------------------------------
    // Universal Virtual Keyboard Event Handler with Native Svelte Dispatch
    // -------------------------------------------------------------------------
    function getSourceTextarea() {
        let el = document.querySelector('#source-textbox textarea');
        if (!el) el = document.querySelector('#source-textbox input');
        if (!el) el = document.getElementById('source-textbox');
        if (el && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')) return el;
        if (el) {
            const inner = el.querySelector('textarea, input');
            if (inner) return inner;
        }
        const labels = document.querySelectorAll('label');
        for (const lbl of labels) {
            if (lbl.textContent && lbl.textContent.includes('Source Text')) {
                const found = lbl.closest('.block')?.querySelector('textarea, input') || lbl.parentElement?.querySelector('textarea, input');
                if (found) return found;
            }
        }
        const all = document.querySelectorAll('textarea');
        if (all.length > 0) return all[0];
        return null;
    }

    function updateInputValue(ta, newVal, cursor) {
        if (!ta) return;
        const proto = ta.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
        const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
        if (setter) {
            setter.call(ta, newVal);
        } else {
            ta.value = newVal;
        }
        if (cursor !== undefined) {
            ta.selectionStart = ta.selectionEnd = cursor;
        }
        ta.focus();
        ta.dispatchEvent(new Event('input', { bubbles: true }));
        ta.dispatchEvent(new Event('change', { bubbles: true }));
    }

    window.insertChar = function(char) {
        const ta = getSourceTextarea();
        if (!ta) return;
        const start = ta.selectionStart ?? ta.value.length;
        const end = ta.selectionEnd ?? ta.value.length;
        const val = ta.value || '';
        const newVal = val.substring(0, start) + char + val.substring(end);
        const newPos = start + char.length;
        updateInputValue(ta, newVal, newPos);
    };

    window.deleteChar = function() {
        const ta = getSourceTextarea();
        if (!ta) return;
        const start = ta.selectionStart ?? ta.value.length;
        const end = ta.selectionEnd ?? ta.value.length;
        const val = ta.value || '';
        if (start === end && start > 0) {
            const chars = Array.from(val.substring(0, start));
            chars.pop();
            const newStart = chars.join('');
            const newVal = newStart + val.substring(end);
            updateInputValue(ta, newVal, newStart.length);
        } else if (start !== end) {
            const newVal = val.substring(0, start) + val.substring(end);
            updateInputValue(ta, newVal, start);
        }
    };

    window.clearInput = function() {
        const ta = getSourceTextarea();
        if (!ta) return;
        updateInputValue(ta, '', 0);
    };

    // Global listener for virtual keyboard clicks
    document.addEventListener('click', function(e) {
        const key = e.target.closest('.vk-key');
        if (!key) return;
        e.preventDefault();
        e.stopPropagation();

        const action = key.getAttribute('data-action');
        const char = key.getAttribute('data-char');

        if (action === 'backspace') {
            window.deleteChar();
        } else if (action === 'clear') {
            window.clearInput();
        } else if (action === 'space') {
            window.insertChar(' ');
        } else if (char !== null && char !== undefined) {
            window.insertChar(char);
        }
    });

    // Copy to clipboard helper
    window.copyOutputText = function() {
        let el = document.querySelector('#target-textbox textarea');
        if (!el) el = document.querySelector('#target-textbox input');
        const text = el ? el.value : '';
        if (!text) return;
        navigator.clipboard.writeText(text).then(function() {
            const btn = document.getElementById('copy-output-btn');
            if (btn) {
                const old = btn.innerHTML;
                btn.innerHTML = '✅ Copied!';
                setTimeout(() => { btn.innerHTML = old; }, 1800);
            }
        }).catch(function() {});
    };
})();
</script>
"""
# ============================================================================
# Gradio Application Builder
# ============================================================================

def build_app() -> gr.Blocks:
    """Construct Multilingual Translation Gradio Interface."""
    languages = list(SUPPORTED_LANGUAGES.keys())

    with gr.Blocks(title="Anuvaani AI - Indic Neural Translation") as demo:
        # Header Container with Branding, Badges & Theme Switcher
        gr.HTML(
            """
            <div class="app-header-container">
                <div>
                    <div>
                        <span class="app-header-title">🌐 Anuvaani AI</span>
                        <div class="app-header-badges">
                            <span class="header-badge badge-live">● Live Engine</span>
                            <span class="header-badge badge-model">NLLB-200 Indic</span>
                        </div>
                    </div>
                    <div class="app-header-desc">
                        High-precision neural machine translation across Hindi (हिन्दी), Punjabi (ਪੰਜਾਬੀ), and English.
                    </div>
                </div>
                <div class="theme-switch-container">
                    <button type="button" id="theme-toggle-btn" class="theme-toggle-btn" onclick="toggleThemeNow()">
                        🌙 Dark Mode
                    </button>
                </div>
            </div>
            """
        )

        # Language Selection Bar
        with gr.Row():
            with gr.Column(scale=5):
                src_dropdown = gr.Dropdown(
                    choices=languages,
                    value="English",
                    label="Source Language",
                    interactive=True,
                )
            with gr.Column(scale=2, min_width=70):
                swap_btn = gr.Button("⇄ Swap", variant="secondary", elem_classes=["lang-swap-btn"])
            with gr.Column(scale=5):
                tgt_dropdown = gr.Dropdown(
                    choices=languages,
                    value="Hindi",
                    label="Target Language",
                    interactive=True,
                )

        # Translation Area
        with gr.Row():
            with gr.Column(scale=6):
                input_text = gr.Textbox(
                    label="Source Text",
                    placeholder="Enter English, Hindi, or Punjabi text to translate...",
                    lines=5,
                    max_lines=8,
                    elem_id="source-textbox",
                    elem_classes=["latin-font"],
                )

                # Beam search slider and action buttons
                with gr.Row():
                    beam_slider = gr.Slider(
                        label="Beam Search Width",
                        minimum=1,
                        maximum=8,
                        value=4,
                        step=1,
                    )
                    translate_btn = gr.Button("Translate ➔", variant="primary", scale=2)
                    clear_btn = gr.Button("✕ Clear", variant="secondary", scale=1)

                # Virtual Keyboard Accordion
                with gr.Accordion("⌨️ Virtual Keyboard (On-Screen Typing)", open=True):
                    gr.Markdown("Click any character below to insert it at your cursor in the input box:")
                    with gr.Tabs() as vk_tabs:
                        with gr.Tab("Hindi (हिन्दी / देवनागरी)", id="tab-hindi"):
                            gr.HTML(generate_hindi_keyboard_html())
                        with gr.Tab("Punjabi (ਪੰਜਾਬੀ / ਗੁਰਮੁਖੀ)", id="tab-punjabi"):
                            gr.HTML(generate_punjabi_keyboard_html())
                        with gr.Tab("English (Latin)", id="tab-english"):
                            gr.HTML(generate_english_keyboard_html())

            with gr.Column(scale=6):
                output_text = gr.Textbox(
                    label="Translation Output",
                    placeholder="Translation will appear here...",
                    lines=5,
                    interactive=False,
                    elem_id="target-textbox",
                    elem_classes=["devanagari-font"],
                )

                # Copy Output Button Toolbar
                gr.HTML(
                    """
                    <div class="action-toolbar">
                        <button type="button" id="copy-output-btn" class="copy-btn" onclick="copyOutputText()">
                            📋 Copy Translation
                        </button>
                    </div>
                    """
                )

        # Event Handlers
        translate_btn.click(
            fn=translate_input,
            inputs=[input_text, src_dropdown, tgt_dropdown, beam_slider],
            outputs=[output_text],
        )

        clear_btn.click(
            fn=lambda: ("", ""),
            inputs=[],
            outputs=[input_text, output_text],
        )

        swap_btn.click(
            fn=swap_languages,
            inputs=[src_dropdown, tgt_dropdown],
            outputs=[src_dropdown, tgt_dropdown],
        )

        # Native Speaker Feedback Accordion (Examples removed as requested)
        gr.Markdown("---")
        with gr.Accordion("💡 Suggest a Better Translation (Native Speaker Feedback)", open=False):
            gr.Markdown(
                "If any phrase sounds unnatural or has subtle colloquial nuances, submit your authentic "
                "correction in the target script below to help continuously improve the model."
            )
            correction_input = gr.Textbox(
                label="Your Suggested Correction",
                placeholder="Type suggested translation in target language script...",
                lines=2,
            )
            submit_btn = gr.Button("Submit Correction", variant="secondary")
            feedback_status = gr.Markdown()

            submit_btn.click(
                fn=submit_correction,
                inputs=[input_text, output_text, correction_input, src_dropdown, tgt_dropdown],
                outputs=[feedback_status],
            )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, head=CUSTOM_STYLES_AND_SCRIPTS)
