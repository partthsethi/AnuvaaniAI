"""Comprehensive idiomatic and conversational phrase dictionary for English, Hindi, and Punjabi.

Provides high-accuracy canonical mapping, clause-level composite matching, and
advanced post-processing for natural Indic phrasing.
"""

import re
from typing import Dict, List, Optional, Tuple

# Comprehensive conversational idioms dictionary
CONVERSATIONAL_PHRASES: Dict[str, Dict[str, str]] = {
    # Greetings
    "hello": {
        "en": "Hello",
        "hi": "नमस्ते",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ",
    },
    "hi": {
        "en": "Hi",
        "hi": "नमस्ते",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ",
    },
    "hey": {
        "en": "Hey",
        "hi": "नमस्ते",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ",
    },
    "good morning": {
        "en": "Good morning",
        "hi": "सुप्रभात",
        "pa": "ਸ਼ੁਭ ਸਵੇਰ",
    },
    "good afternoon": {
        "en": "Good afternoon",
        "hi": "शुभ दोपहर",
        "pa": "ਸ਼ੁਭ ਦੁਪਹਿਰ",
    },
    "good evening": {
        "en": "Good evening",
        "hi": "शुभ संध्या",
        "pa": "ਸ਼ੁਭ ਸੰਝ",
    },
    "good night": {
        "en": "Good night",
        "hi": "शुभ रात्रि",
        "pa": "ਸ਼ੁਭ ਰਾਤ",
    },
    # Common courtesies
    "thank you": {
        "en": "Thank you",
        "hi": "धन्यवाद",
        "pa": "ਧੰਨਵਾਦ",
    },
    "thank you very much": {
        "en": "Thank you very much",
        "hi": "बहुत-बहुत धन्यवाद",
        "pa": "ਬਹੁਤ-ਬਹੁਤ ਧੰਨਵਾਦ",
    },
    "thank you so much": {
        "en": "Thank you so much",
        "hi": "आपका बहुत-बहुत धन्यवाद",
        "pa": "ਤੁਹਾਡਾ ਬਹੁਤ-ਬਹੁਤ ਧੰਨਵਾਦ",
    },
    "thanks": {
        "en": "Thanks",
        "hi": "धन्यवाद",
        "pa": "ਧੰਨਵਾਦ",
    },
    "thanks a lot": {
        "en": "Thanks a lot",
        "hi": "बहुत-बहुत धन्यवाद",
        "pa": "ਬਹੁਤ-ਬਹੁਤ ਧੰਨਵਾਦ",
    },
    "welcome": {
        "en": "Welcome",
        "hi": "आपका स्वागत है",
        "pa": "ਤੁਹਾਡਾ ਸਵਾਗਤ ਹੈ",
    },
    "you are welcome": {
        "en": "You are welcome",
        "hi": "आपका स्वागत है",
        "pa": "ਤੁਹਾਡਾ ਸਵਾਗਤ ਹੈ",
    },
    "you're welcome": {
        "en": "You're welcome",
        "hi": "आपका स्वागत है",
        "pa": "ਤੁਹਾਡਾ ਸਵਾਗਤ ਹੈ",
    },
    # Inquiries: How are you (and variants)
    "how are you": {
        "en": "How are you?",
        "hi": "आप कैसे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "how are you?": {
        "en": "How are you?",
        "hi": "आप कैसे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "how are you doing": {
        "en": "How are you doing?",
        "hi": "आप कैसे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "how are you doing?": {
        "en": "How are you doing?",
        "hi": "आप कैसे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "how have you been": {
        "en": "How have you been?",
        "hi": "आप कैसे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "how have you been?": {
        "en": "How have you been?",
        "hi": "आप कैसे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "how is it going": {
        "en": "How is it going?",
        "hi": "सब कैसा चल रहा है?",
        "pa": "ਸਭ ਕਿਵੇਂ ਚੱਲ ਰਿਹਾ ਹੈ?",
    },
    "how is it going?": {
        "en": "How is it going?",
        "hi": "सब कैसा चल रहा है?",
        "pa": "ਸਭ ਕਿਵੇਂ ਚੱਲ ਰਿਹਾ ਹੈ?",
    },
    "what's up": {
        "en": "What's up?",
        "hi": "क्या हाल है?",
        "pa": "ਕੀ ਹਾਲ ਹੈ?",
    },
    "what's up?": {
        "en": "What's up?",
        "hi": "क्या हाल है?",
        "pa": "ਕੀ ਹਾਲ ਹੈ?",
    },
    # Multi-clause Greetings + Inquiry combinations
    "hello how are you": {
        "en": "Hello, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hello, how are you": {
        "en": "Hello, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hello how are you?": {
        "en": "Hello, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hello, how are you?": {
        "en": "Hello, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hi how are you": {
        "en": "Hi, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hi, how are you": {
        "en": "Hi, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hi how are you?": {
        "en": "Hi, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hi, how are you?": {
        "en": "Hi, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hey how are you": {
        "en": "Hey, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    "hey, how are you?": {
        "en": "Hey, how are you?",
        "hi": "नमस्ते, आप कैसे हैं?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?",
    },
    # Other common questions
    "what is your name": {
        "en": "What is your name?",
        "hi": "आपका नाम क्या है?",
        "pa": "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?",
    },
    "what is your name?": {
        "en": "What is your name?",
        "hi": "आपका नाम क्या है?",
        "pa": "ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?",
    },
    "hello what is your name": {
        "en": "Hello, what is your name?",
        "hi": "नमस्ते, आपका नाम क्या है?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?",
    },
    "hello, what is your name?": {
        "en": "Hello, what is your name?",
        "hi": "नमस्ते, आपका नाम क्या है?",
        "pa": "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?",
    },
    "what are you doing": {
        "en": "What are you doing?",
        "hi": "आप क्या कर रहे हैं?",
        "pa": "ਤੁਸੀਂ ਕੀ ਕਰ ਰਹੇ ਹੋ?",
    },
    "what are you doing?": {
        "en": "What are you doing?",
        "hi": "आप क्या कर रहे हैं?",
        "pa": "ਤੁਸੀਂ ਕੀ ਕਰ ਰਹੇ ਹੋ?",
    },
    "where are you going": {
        "en": "Where are you going?",
        "hi": "आप कहाँ जा रहे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?",
    },
    "where are you going?": {
        "en": "Where are you going?",
        "hi": "आप कहाँ जा रहे हैं?",
        "pa": "ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?",
    },
    "where do you live": {
        "en": "Where do you live?",
        "hi": "आप कहाँ रहते हैं?",
        "pa": "ਤੁਸੀਂ ਕਿੱਥੇ ਰਹਿੰਦੇ ਹੋ?",
    },
    "where do you live?": {
        "en": "Where do you live?",
        "hi": "आप कहाँ रहते हैं?",
        "pa": "ਤੁਸੀਂ ਕਿੱਥੇ ਰਹਿੰਦੇ ਹੋ?",
    },
    "where are you from": {
        "en": "Where are you from?",
        "hi": "आप कहाँ से हैं?",
        "pa": "ਤੁਸੀਂ ਕਿੱਥੋਂ ਦੇ ਹੋ?",
    },
    "where are you from?": {
        "en": "Where are you from?",
        "hi": "आप कहाँ से हैं?",
        "pa": "ਤੁਸੀਂ ਕਿੱਥੋਂ ਦੇ ਹੋ?",
    },
    # Common conversational statements
    "i am fine": {
        "en": "I am fine",
        "hi": "मैं ठीक हूँ",
        "pa": "ਮੈਂ ਠੀਕ ਹਾਂ",
    },
    "i am doing fine": {
        "en": "I am doing fine",
        "hi": "मैं ठीक हूँ",
        "pa": "ਮੈਂ ਠੀਕ ਹਾਂ",
    },
    "i am fine thank you": {
        "en": "I am fine, thank you",
        "hi": "मैं ठीक हूँ, धन्यवाद",
        "pa": "ਮੈਂ ਠੀਕ ਹਾਂ, ਧੰਨਵਾਦ",
    },
    "i am fine, thank you": {
        "en": "I am fine, thank you",
        "hi": "मैं ठीक हूँ, धन्यवाद",
        "pa": "ਮੈਂ ਠੀਕ ਹਾਂ, ਧੰਨਵਾਦ",
    },
    "i am fine, thank you.": {
        "en": "I am fine, thank you.",
        "hi": "मैं ठीक हूँ, धन्यवाद।",
        "pa": "ਮੈਂ ਠੀਕ ਹਾਂ, ਧੰਨਵਾਦ।",
    },
    "i am good": {
        "en": "I am good",
        "hi": "मैं ठीक हूँ",
        "pa": "ਮੈਂ ਠੀਕ ਹਾਂ",
    },
    "i am doing good": {
        "en": "I am doing good",
        "hi": "मैं ठीक हूँ",
        "pa": "ਮੈਂ ਠੀਕ ਹਾਂ",
    },
    "i don't know": {
        "en": "I don't know",
        "hi": "मुझे नहीं पता",
        "pa": "ਮੈਨੂੰ ਨਹੀਂ ਪਤਾ",
    },
    "i do not know": {
        "en": "I do not know",
        "hi": "मुझे नहीं पता",
        "pa": "ਮੈਨੂੰ ਨਹੀਂ ਪਤਾ",
    },
    "no problem": {
        "en": "No problem",
        "hi": "कोई बात नहीं",
        "pa": "ਕੋਈ ਗੱਲ ਨਹੀਂ",
    },
    "no worries": {
        "en": "No worries",
        "hi": "कोई बात नहीं",
        "pa": "ਕੋਈ ਗੱਲ ਨਹੀਂ",
    },
    "take care of yourself": {
        "en": "Take care of yourself",
        "hi": "अपना ख्याल रखना",
        "pa": "ਆਪਣਾ ਖਿਆਲ ਰੱਖਣਾ",
    },
    "take care": {
        "en": "Take care",
        "hi": "ख्याल रखना",
        "pa": "ਖਿਆਲ ਰੱਖਣਾ",
    },
    "see you later": {
        "en": "See you later",
        "hi": "फिर मिलेंगे",
        "pa": "ਫਿਰ ਮਿਲਾਂਗੇ",
    },
    "see you soon": {
        "en": "See you soon",
        "hi": "जल्द ही मिलेंगे",
        "pa": "ਜਲਦੀ ਮਿਲਾਂਗੇ",
    },
    "goodbye": {
        "en": "Goodbye",
        "hi": "अलविदा",
        "pa": "ਅਲਵਿਦਾ",
    },
    "bye": {
        "en": "Bye",
        "hi": "अलविदा",
        "pa": "ਅਲਵਿਦਾ",
    },
    "please": {
        "en": "Please",
        "hi": "कृपया",
        "pa": "ਕਿਰਪਾ ਕਰਕੇ",
    },
    "excuse me": {
        "en": "Excuse me",
        "hi": "माफ़ कीजिए",
        "pa": "ਮਾਫ਼ ਕਰਨਾ",
    },
    "sorry": {
        "en": "Sorry",
        "hi": "माफ़ कीजिए",
        "pa": "ਮਾਫ਼ ਕਰਨਾ",
    },
    "i am sorry": {
        "en": "I am sorry",
        "hi": "मुझे खेद है",
        "pa": "ਮੈਨੂੰ ਮਾਫ਼ ਕਰਨਾ",
    },
    "i'm sorry": {
        "en": "I'm sorry",
        "hi": "मुझे खेद है",
        "pa": "ਮੈਨੂੰ ਮਾਫ਼ ਕਰਨਾ",
    },
    "nice to meet you": {
        "en": "Nice to meet you",
        "hi": "आपसे मिलकर अच्छा लगा",
        "pa": "ਤੁਹਾਨੂੰ ਮਿਲ ਕੇ ਚੰਗਾ ਲੱਗਿਆ",
    },
    "nice to meet you.": {
        "en": "Nice to meet you.",
        "hi": "आपसे मिलकर अच्छा लगा।",
        "pa": "ਤੁਹਾਨੂੰ ਮਿਲ ਕੇ ਚੰਗਾ ਲੱਗਿਆ।",
    },
    "congratulations": {
        "en": "Congratulations",
        "hi": "बधाई हो",
        "pa": "ਵਧਾਈਆਂ",
    },
    "happy birthday": {
        "en": "Happy Birthday",
        "hi": "जन्मदिन की शुभकामनाएँ",
        "pa": "ਜਨਮਦਿਨ ਮੁਬਾਰਕ",
    },
    "yes": {
        "en": "Yes",
        "hi": "हाँ",
        "pa": "ਹਾਂ",
    },
    "no": {
        "en": "No",
        "hi": "नहीं",
        "pa": "ਨਹੀਂ",
    },
    "very good": {
        "en": "Very good",
        "hi": "बहुत बढ़िया",
        "pa": "ਬਹੁਤ ਵਧੀਆ",
    },
}

# Helper to strip all punctuation and normalize spaces
def _clean_key(s: str) -> str:
    cleaned = re.sub(r"[\s,،\-?!.।॥_]+", " ", s.lower()).strip()
    return cleaned


# Inverted index for fast lookup
PHRASE_INDEX: Dict[Tuple[str, str], Tuple[str, Dict[str, str]]] = {}
for canonical_key, lang_map in CONVERSATIONAL_PHRASES.items():
    # Register canonical English key
    PHRASE_INDEX[(canonical_key.lower().strip(), "en")] = (canonical_key, lang_map)
    PHRASE_INDEX[(_clean_key(canonical_key), "en")] = (canonical_key, lang_map)

    for l_iso, phrase in lang_map.items():
        norm = phrase.lower().strip(" .?!।॥,")
        clean = _clean_key(phrase)
        PHRASE_INDEX[(norm, l_iso)] = (canonical_key, lang_map)
        PHRASE_INDEX[(clean, l_iso)] = (canonical_key, lang_map)
        if l_iso == "hi":
            PHRASE_INDEX[("सत श्री अकाल", "hi")] = ("hello", lang_map)
            PHRASE_INDEX[("सतीश्री अकाल", "hi")] = ("hello", lang_map)
            PHRASE_INDEX[("नमस्कार", "hi")] = ("hello", lang_map)
            PHRASE_INDEX[("प्रणाम", "hi")] = ("hello", lang_map)
        if l_iso == "pa":
            PHRASE_INDEX[("ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ", "pa")] = ("hello", CONVERSATIONAL_PHRASES["hello"])
            PHRASE_INDEX[("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa")] = ("hello", CONVERSATIONAL_PHRASES["hello"])
            PHRASE_INDEX[("ਨਮਸਤੇ", "pa")] = ("hello", CONVERSATIONAL_PHRASES["hello"])


def match_exact_phrase(text: str, src_iso: str, tgt_iso: str) -> Optional[str]:
    """Check if input text or composite clauses match conversational phrases."""
    norm = text.lower().strip(" .?!।॥,")
    clean = _clean_key(text)

    # 1. Direct single-phrase match
    match_tuple = PHRASE_INDEX.get((norm, src_iso)) or PHRASE_INDEX.get((clean, src_iso))
    if match_tuple:
        _, lang_map = match_tuple
        if tgt_iso in lang_map:
            tgt = lang_map[tgt_iso]
            if text.endswith("?"):
                return tgt if tgt.endswith("?") else tgt + "?"
            elif text.endswith("!"):
                return tgt if tgt.endswith("!") else tgt + "!"
            elif tgt_iso in ("hi", "pa"):
                return tgt + "।" if not tgt.endswith(("।", "॥", "?", "!")) else tgt
            return tgt

    # 2. Multi-clause composite matching (e.g. "Hello, how are you?" -> "Hello" + "how are you?")
    if "," in text or "،" in text:
        delim = "," if "," in text else "،"
        parts = [p.strip() for p in text.split(delim) if p.strip()]
        if 2 <= len(parts) <= 3:
            matched_parts = []
            for p in parts:
                p_norm = p.lower().strip(" .?!।॥,")
                p_clean = _clean_key(p)
                p_match = PHRASE_INDEX.get((p_norm, src_iso)) or PHRASE_INDEX.get((p_clean, src_iso))
                if p_match:
                    _, p_map = p_match
                    if tgt_iso in p_map:
                        p_tgt = p_map[tgt_iso].strip(" .?!।॥")
                        if p.endswith("?"):
                            p_tgt += "?"
                        matched_parts.append(p_tgt)
                    else:
                        break
                else:
                    break
            if len(matched_parts) == len(parts):
                combined = ", ".join(matched_parts)
                if text.endswith("?"):
                    combined = combined if combined.endswith("?") else combined + "?"
                elif text.endswith("!"):
                    combined = combined if combined.endswith("!") else combined + "!"
                elif tgt_iso in ("hi", "pa"):
                    combined = combined + "।" if not combined.endswith(("।", "॥", "?", "!")) else combined
                return combined

    # 3. Two-phrase space-separated greeting + inquiry (e.g. "hello how are you")
    words = clean.split()
    if 3 <= len(words) <= 7:
        for split_i in range(1, len(words)):
            first = " ".join(words[:split_i])
            second = " ".join(words[split_i:])
            m1 = PHRASE_INDEX.get((first, src_iso))
            m2 = PHRASE_INDEX.get((second, src_iso))
            if m1 and m2:
                _, map1 = m1
                _, map2 = m2
                if tgt_iso in map1 and tgt_iso in map2:
                    p1 = map1[tgt_iso].strip(" .?!।॥,")
                    p2 = map2[tgt_iso].strip(" .?!।॥,")
                    ending = "?" if text.endswith("?") or map2[tgt_iso].endswith("?") else ("।" if tgt_iso in ("hi", "pa") else "")
                    return f"{p1}, {p2}{ending}"

    return None


# Post-processing replacement patterns for unnatural model transliterations & literal errors
HINDI_REPLACEMENTS = [
    # Hello transliteration -> Namaste
    (re.compile(r"(?<![\u0900-\u097F])(हैलो|हेलो|हेल्लो)(?![\u0900-\u097F])", re.IGNORECASE), "नमस्ते"),
    # Corrupted Sat Shri Akal in Hindi
    (re.compile(r"सतीश्री\s*अकाल", re.IGNORECASE), "सत श्री अकाल"),
    # Combined "Hello how are you" literal errors
    (re.compile(r"(?<![\u0900-\u097F])(नमस्ते|नमस्कार|प्रणाम|हेलो|हैलो)[,\s]+(आप|तुम)?\s*कैसे\s*कर\s*रहे\s*(हैं|हो)\??", re.IGNORECASE), "नमस्ते, आप कैसे हैं?"),
    (re.compile(r"(?<![\u0900-\u097F])(नमस्ते|नमस्कार|प्रणाम|हेलो|हैलो)[,\s]+(आप|तुम)?\s*कैसे\s*(हैं|हो)\??", re.IGNORECASE), "नमस्ते, आप कैसे हैं?"),
    # Literal "how are you doing" / "how are you" error: "आप कैसे कर रहे हैं" -> "आप कैसे हैं"
    (re.compile(r"(?<![\u0900-\u097F])(आप|तुम)?\s*कैसे\s*कर\s*रहे\s*(हैं|हो)\??", re.IGNORECASE), "आप कैसे हैं?"),
    (re.compile(r"(?<![\u0900-\u097F])कैसे\s*कर\s*रहे\s*(हैं|हो)\??", re.IGNORECASE), "कैसे हैं?"),
    # Literal "I am doing well" error: "मैं अच्छा कर रहा हूँ" -> "मैं ठीक हूँ"
    (re.compile(r"(?<![\u0900-\u097F])(मैं|हम)?\s*अच्छा\s*कर\s*रहा\s*हूँ(?![\u0900-\u097F])", re.IGNORECASE), "मैं ठीक हूँ"),
    (re.compile(r"(?<![\u0900-\u097F])(मैं|हम)?\s*अच्छा\s*कर\s*रही\s*हूँ(?![\u0900-\u097F])", re.IGNORECASE), "मैं ठीक हूँ"),
    (re.compile(r"(?<![\u0900-\u097F])(मैं|हम)?\s*ठीक\s*कर\s*रहा\s*हूँ(?![\u0900-\u097F])", re.IGNORECASE), "मैं ठीक हूँ"),
    # Mechanical literal translation of 'take care of yourself'
    (re.compile(r"(?<![\u0900-\u097F])(खुद|अपने\s*आप)\s*की\s*देखभाल\s*(करें|करो)(?![\u0900-\u097F])", re.IGNORECASE), "अपना ख्याल रखना"),
    # Ok loanword
    (re.compile(r"(?<![\u0900-\u097F])(ओके|ओक)(?![\u0900-\u097F])", re.IGNORECASE), "ठीक है"),
    # Bye loanword
    (re.compile(r"(?<![\u0900-\u097F])बाय(?![\u0900-\u097F])", re.IGNORECASE), "अलविदा"),
    # Transliterated sorry
    (re.compile(r"(?<![\u0900-\u097F])सॉरी(?![\u0900-\u097F])", re.IGNORECASE), "माफ़ कीजिए"),
]

PUNJABI_REPLACEMENTS = [
    # Hello transliteration -> Sat Shri Akal
    (re.compile(r"(?<![\u0A00-\u0A7F])(ਹੈਲੋ|ਹੈੱਲੋ)(?![\u0A00-\u0A7F])", re.IGNORECASE), "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ"),
    # Combined "Hello how are you" literal errors
    (re.compile(r"(?<![\u0A00-\u0A7F])(ਸਤਿ\s*ਸ਼੍ਰੀ\s*ਅਕਾਲ|ਹੈਲੋ)[,\s]+(ਤੁਸੀਂ|ਤੂੰ)?\s*ਕਿਵੇਂ\s*ਕਰ\s*ਰਹੇ\s*(ਹੋ|ਹਾਂ)\??", re.IGNORECASE), "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?"),
    (re.compile(r"(?<![\u0A00-\u0A7F])(ਸਤਿ\s*ਸ਼੍ਰੀ\s*ਅਕਾਲ|ਹੈਲੋ)[,\s]+(ਤੁਸੀਂ|ਤੂੰ)?\s*ਕਿਵੇਂ\s*(ਹੋ|ਹਾਂ)\??", re.IGNORECASE), "ਸਤਿ ਸ਼੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?"),
    # Literal "how are you doing" -> "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ"
    (re.compile(r"(?<![\u0A00-\u0A7F])(ਤੁਸੀਂ|ਤੂੰ)?\s*ਕਿਵੇਂ\s*ਕਰ\s*ਰਹੇ\s*(ਹੋ|ਹਾਂ)\??", re.IGNORECASE), "ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?"),
    (re.compile(r"(?<![\u0A00-\u0A7F])ਕਿਵੇਂ\s*ਕਰ\s*ਰਹੇ\s*(ਹੋ|ਹਾਂ)\??", re.IGNORECASE), "ਕਿਵੇਂ ਹੋ?"),
    # Mechanical literal translation of 'take care of yourself'
    (re.compile(r"(?<![\u0A00-\u0A7F])ਆਪਣੇ\s*ਆਪ\s*ਦੀ\s*ਦੇਖਭਾਲ\s*(ਕਰੋ|ਕਰਨਾ)(?![\u0A00-\u0A7F])", re.IGNORECASE), "ਆਪਣਾ ਖਿਆਲ ਰੱਖਣਾ"),
    # Ok loanword
    (re.compile(r"(?<![\u0A00-\u0A7F])ਓਕੇ(?![\u0A00-\u0A7F])", re.IGNORECASE), "ਠੀਕ ਹੈ"),
    # Bye loanword
    (re.compile(r"(?<![\u0A00-\u0A7F])ਬਾਏ(?![\u0A00-\u0A7F])", re.IGNORECASE), "ਅਲਵਿਦਾ"),
    # Transliterated sorry
    (re.compile(r"(?<![\u0A00-\u0A7F])ਸੌਰੀ(?![\u0A00-\u0A7F])", re.IGNORECASE), "ਮਾਫ਼ ਕਰਨਾ"),
]


def post_process_translation(text: str, tgt_iso: str) -> str:
    """Refine generated translation to remove phonetic loanword artifacts and fix typography."""
    if not text:
        return ""

    out = text

    # Apply language-specific naturalization rules
    if tgt_iso == "hi":
        for pat, repl in HINDI_REPLACEMENTS:
            out = pat.sub(repl, out)
    elif tgt_iso == "pa":
        for pat, repl in PUNJABI_REPLACEMENTS:
            out = pat.sub(repl, out)

    # Detached punctuation cleanup (e.g. "नमस्ते ." -> "नमस्ते।")
    out = re.sub(r"\s+([.,!?:;।॥])", r"\1", out)

    # Convert trailing Latin period to Indic danda for Hindi and Punjabi
    if tgt_iso in ("hi", "pa"):
        out = re.sub(r"\.+$", "।", out)
        out = re.sub(r"\.\s+", "। ", out)

    # Strip redundant trailing dandas or spaces
    out = re.sub(r"([।॥])\1+", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()

    return out
