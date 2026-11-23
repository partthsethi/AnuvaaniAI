"""Inference API and CLI for Multilingual Translation (English, Hindi, Punjabi)."""

import argparse
from pathlib import Path
import sys
from typing import List, Optional, Union

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrmt.config import (
    load_config,
    resolve_lang_code,
    resolve_lang_iso,
    resolve_lang_name,
    SUPPORTED_LANGUAGES,
)
from hrmt.data.normalize import normalize_text, strip_corrupted_characters, strip_zero_width
from hrmt.idioms import match_exact_phrase, post_process_translation
from hrmt.model import get_target_lang_id
from hrmt.utils import get_device, setup_logger

logger = setup_logger(__name__)


class MultilingualTranslator:
    """Production inference engine for multilingual translation between English, Hindi, and Punjabi."""

    def __init__(
        self,
        model_name_or_path: str = "facebook/nllb-200-distilled-600M",
        adapter_path: Optional[Union[str, Path]] = None,
        src_lang: str = "eng_Latn",
        tgt_lang: str = "pan_Guru",
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.default_src_lang = resolve_lang_code(src_lang)
        self.default_tgt_lang = resolve_lang_code(tgt_lang)
        self.src_lang = self.default_src_lang
        self.tgt_lang = self.default_tgt_lang
        self.device = torch.device(device) if device else get_device()
        self.adapter_path = adapter_path

        logger.info(
            "Initializing MultilingualTranslator on device: %s (default: %s -> %s)",
            self.device,
            self.src_lang,
            self.tgt_lang,
        )

        # 1. Load Tokenizer
        tokenizer_source = (
            adapter_path
            if (
                adapter_path
                and Path(adapter_path).exists()
                and (Path(adapter_path) / "tokenizer_config.json").exists()
            )
            else model_name_or_path
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            src_lang=self.src_lang,
            tgt_lang=self.tgt_lang,
        )

        # 2. Load Model (Base + LoRA or Standalone)
        self.has_adapter = False
        if adapter_path and Path(adapter_path).exists():
            adapter_p = Path(adapter_path)
            if (adapter_p / "adapter_config.json").exists():
                logger.info("Loading base '%s' + adapter '%s'", model_name_or_path, adapter_path)
                base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
                self.model = PeftModel.from_pretrained(base_model, str(adapter_p))
                self.has_adapter = True
            else:
                logger.info("Loading merged / standalone model from '%s'", adapter_path)
                self.model = AutoModelForSeq2SeqLM.from_pretrained(str(adapter_p))
        else:
            logger.info("Loading standalone base model from '%s'", model_name_or_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)

        self.model.to(self.device)
        self.model.eval()

        self.forced_bos_token_id = get_target_lang_id(self.tokenizer, self.tgt_lang)

    def translate(
        self,
        text: Union[str, List[str]],
        src_lang: Optional[str] = None,
        tgt_lang: Optional[str] = None,
        num_beams: int = 4,
        max_length: int = 128,
        batch_size: int = 16,
    ) -> Union[str, List[str]]:
        """Translate text or list of texts between supported languages.

        Args:
            text: A single string or list of strings.
            src_lang: Source language code or name (e.g. 'English', 'Hindi', 'hin_Deva').
            tgt_lang: Target language code or name (e.g. 'Punjabi', 'pa', 'pan_Guru').
            num_beams: Beam search size.
            max_length: Maximum target sequence length.
            batch_size: Batch size for multiple sentences.

        Returns:
            Translated string or list of strings.
        """
        cur_src = resolve_lang_code(src_lang) if src_lang else self.src_lang
        cur_tgt = resolve_lang_code(tgt_lang) if tgt_lang else self.tgt_lang
        src_iso = resolve_lang_iso(cur_src)
        tgt_iso = resolve_lang_iso(cur_tgt)

        is_single = isinstance(text, str)
        raw_inputs = [text] if is_single else text

        if not raw_inputs:
            return "" if is_single else []

        # Validate, sanitize and pre-normalize input
        cleaned_inputs: List[str] = []
        for t in raw_inputs:
            if not t or not str(t).strip():
                cleaned_inputs.append("")
                continue
            cleaned = str(t).strip()
            cleaned = strip_zero_width(cleaned)
            cleaned = strip_corrupted_characters(cleaned)
            if len(cleaned) > 1000:
                cleaned = cleaned[:1000]
            cleaned_inputs.append(normalize_text(cleaned, lang=src_iso))

        # If source and target are the same language, return cleaned inputs directly
        if cur_src == cur_tgt:
            return cleaned_inputs[0] if is_single else cleaned_inputs

        target_bos_id = get_target_lang_id(self.tokenizer, cur_tgt)
        self.tokenizer.src_lang = cur_src

        # Check if adapter matches current direction
        adapter_matches = self.has_adapter and (cur_src == self.default_src_lang and cur_tgt == self.default_tgt_lang)

        translations: List[str] = []

        for i in range(0, len(cleaned_inputs), batch_size):
            batch = cleaned_inputs[i : i + batch_size]
            non_empty_indices = [idx for idx, b in enumerate(batch) if b]
            non_empty_batch = [batch[idx] for idx in non_empty_indices]

            batch_results = ["" for _ in range(len(batch))]

            if non_empty_batch:
                encoded = self.tokenizer(
                    non_empty_batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                if hasattr(encoded, "to"):
                    encoded = encoded.to(self.device)
                elif isinstance(encoded, dict):
                    encoded = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in encoded.items()}

                with torch.no_grad():
                    if self.has_adapter and not adapter_matches and hasattr(self.model, "disable_adapter"):
                        with self.model.disable_adapter():
                            generated_tokens = self.model.generate(
                                **encoded,
                                forced_bos_token_id=target_bos_id,
                                num_beams=num_beams,
                                max_length=max_length,
                            )
                    else:
                        generated_tokens = self.model.generate(
                            **encoded,
                            forced_bos_token_id=target_bos_id,
                            num_beams=num_beams,
                            max_length=max_length,
                        )

                decoded = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
                for orig_idx, orig_text, d in zip(non_empty_indices, non_empty_batch, decoded):
                    # Check exact conversational phrase match
                    exact = match_exact_phrase(orig_text, src_iso, tgt_iso)
                    norm_d = normalize_text(d, lang=tgt_iso)
                    cleaned_out = post_process_translation(norm_d, tgt_iso=tgt_iso)

                    # If exact match exists for concise phrase, use exact for highest cultural accuracy
                    if exact:
                        cleaned_out = exact

                    batch_results[orig_idx] = cleaned_out

            translations.extend(batch_results)

        return translations[0] if is_single else translations

    def merge_and_save(self, output_dir: Union[str, Path]) -> None:
        """Merge LoRA weights into base model and save as standalone checkpoint."""
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        if isinstance(self.model, PeftModel):
            logger.info("Merging LoRA weights and saving to '%s'...", out_p)
            merged = self.model.merge_and_unload()
            merged.save_pretrained(out_p)
        else:
            logger.info("Model is already standalone. Saving to '%s'...", out_p)
            self.model.save_pretrained(out_p)

        self.tokenizer.save_pretrained(out_p)
        logger.info("Exported standalone model to: %s", out_p)


# Backward-compatible aliases for existing tests and scripts
PunjabiTranslator = MultilingualTranslator
HaryanviTranslator = MultilingualTranslator


def main():
    parser = argparse.ArgumentParser(description="Multilingual translation CLI (English, Hindi, Punjabi).")
    parser.add_argument("text", type=str, nargs="?", default=None, help="Text to translate")
    parser.add_argument("--batch", nargs="+", help="Batch of texts to translate")
    parser.add_argument("--src-lang", type=str, default="eng_Latn", help="Source language (e.g. English, Hindi, Punjabi, hin_Deva, eng_Latn)")
    parser.add_argument("--tgt-lang", type=str, default="pan_Guru", help="Target language (e.g. English, Hindi, Punjabi, pan_Guru, hin_Deva)")
    parser.add_argument("--adapter-path", type=str, default=None, help="Path to fine-tuned LoRA adapter")
    parser.add_argument("--num-beams", type=int, default=4, help="Beam search width")
    parser.add_argument("--merge-to", type=str, default=None, help="Merge adapter and save standalone model")

    args = parser.parse_args()
    config = load_config()

    adapter_path = args.adapter_path
    if adapter_path is None:
        candidate = Path(config.training.output_dir) / "best_adapter"
        if candidate.exists():
            adapter_path = str(candidate)

    translator = MultilingualTranslator(
        model_name_or_path=config.model.name_or_path,
        adapter_path=adapter_path,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
    )

    if args.merge_to:
        translator.merge_and_save(args.merge_to)
        print(f"Merged model saved to: {args.merge_to}")
        return

    src_name = resolve_lang_name(args.src_lang)
    tgt_name = resolve_lang_name(args.tgt_lang)

    if args.text:
        translation = translator.translate(
            args.text,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            num_beams=args.num_beams,
        )
        print(f"\n[{src_name}]: {args.text}")
        print(f"[{tgt_name}]: {translation}")
    elif args.batch:
        results = translator.translate(
            args.batch,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            num_beams=args.num_beams,
        )
        print(f"\nBatch Translations ({src_name} -> {tgt_name}):")
        for s, t in zip(args.batch, results):
            print(f"  [{src_name}]: {s}\n  [{tgt_name}]: {t}\n")
    else:
        sample = SUPPORTED_LANGUAGES.get(src_name, {}).get("sample", "Where are you going?")
        res = translator.translate(
            sample,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            num_beams=args.num_beams,
        )
        print(f"\nDefault sample translation ({src_name} -> {tgt_name}):\n[{src_name}]: {sample}\n[{tgt_name}]: {res}")


if __name__ == "__main__":
    main()
