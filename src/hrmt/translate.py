"""Inference API and CLI for English -> Punjabi translation."""

import argparse
from pathlib import Path
import sys
from typing import List, Optional, Union

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hrmt.config import load_config
from hrmt.data.normalize import normalize_text, strip_corrupted_characters, strip_zero_width
from hrmt.model import get_target_lang_id
from hrmt.utils import get_device, setup_logger

logger = setup_logger(__name__)


class PunjabiTranslator:
    """Production inference engine for English to Punjabi (Gurmukhi) translation."""

    def __init__(
        self,
        model_name_or_path: str = "facebook/nllb-200-distilled-600M",
        adapter_path: Optional[Union[str, Path]] = None,
        src_lang: str = "eng_Latn",
        tgt_lang: str = "pan_Guru",
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.device = torch.device(device) if device else get_device()

        logger.info("Initializing PunjabiTranslator on device: %s (tgt: %s)", self.device, self.tgt_lang)

        # 1. Load Tokenizer
        tokenizer_source = adapter_path if (adapter_path and Path(adapter_path).exists() and (Path(adapter_path) / "tokenizer_config.json").exists()) else model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            src_lang=self.src_lang,
            tgt_lang=self.tgt_lang,
        )

        # 2. Load Model (Base + LoRA or Standalone)
        if adapter_path and Path(adapter_path).exists():
            adapter_p = Path(adapter_path)
            if (adapter_p / "adapter_config.json").exists():
                logger.info("Loading base '%s' + adapter '%s'", model_name_or_path, adapter_path)
                base_model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
                self.model = PeftModel.from_pretrained(base_model, str(adapter_p))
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
        num_beams: int = 4,
        max_length: int = 128,
        batch_size: int = 16,
    ) -> Union[str, List[str]]:
        """Translate English text or list of texts to Punjabi (Gurmukhi script).

        Args:
            text: A single string or list of English strings.
            num_beams: Beam search size.
            max_length: Maximum target sequence length.
            batch_size: Batch size for multiple sentences.

        Returns:
            Translated Punjabi string or list of strings.
        """
        is_single = isinstance(text, str)
        raw_inputs = [text] if is_single else text

        if not raw_inputs:
            return "" if is_single else []

        # Validate, sanitize and pre-normalize input English
        cleaned_inputs: List[str] = []
        for t in raw_inputs:
            if not t or not str(t).strip():
                cleaned_inputs.append("")
                continue
            cleaned = str(t).strip()
            cleaned = strip_zero_width(cleaned)
            cleaned = strip_corrupted_characters(cleaned)
            # Bound excessive single-sentence input length
            if len(cleaned) > 1000:
                cleaned = cleaned[:1000]
            cleaned_inputs.append(normalize_text(cleaned, lang="en"))

        translations: List[str] = []
        self.tokenizer.src_lang = self.src_lang

        for i in range(0, len(cleaned_inputs), batch_size):
            batch = cleaned_inputs[i : i + batch_size]
            # Identify indices with empty inputs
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
                    generated_tokens = self.model.generate(
                        **encoded,
                        forced_bos_token_id=self.forced_bos_token_id,
                        num_beams=num_beams,
                        max_length=max_length,
                    )

                decoded = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
                for orig_idx, d in zip(non_empty_indices, decoded):
                    batch_results[orig_idx] = normalize_text(d, lang="pa")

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


# Backward-compatible alias for existing imports
HaryanviTranslator = PunjabiTranslator


def main():
    parser = argparse.ArgumentParser(description="Translate English text to Punjabi (Gurmukhi).")
    parser.add_argument("text", type=str, nargs="?", default=None, help="English text to translate")
    parser.add_argument("--batch", nargs="+", help="Batch of English texts to translate")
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

    translator = PunjabiTranslator(
        model_name_or_path=config.model.name_or_path,
        adapter_path=adapter_path,
        src_lang=config.model.src_lang,
        tgt_lang=config.model.tgt_lang,
    )

    if args.merge_to:
        translator.merge_and_save(args.merge_to)
        print(f"Merged model saved to: {args.merge_to}")
        return

    if args.text:
        translation = translator.translate(args.text, num_beams=args.num_beams)
        print("\nEnglish: ", args.text)
        print("Punjabi:", translation)
    elif args.batch:
        results = translator.translate(args.batch, num_beams=args.num_beams)
        print("\nBatch Translations:")
        for en, pa in zip(args.batch, results):
            print(f"  [EN]: {en}\n  [PA]: {pa}\n")
    else:
        # Default sample
        sample = "Where are you going?"
        res = translator.translate(sample, num_beams=args.num_beams)
        print(f"\nDefault sample translation:\n[EN]: {sample}\n[PA]: {res}")


if __name__ == "__main__":
    main()
