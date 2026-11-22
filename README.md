# English → Haryanvi Neural Machine Translation (HRMT)

A complete neural machine translation project for fine-tuning pretrained multilingual models (`facebook/nllb-200-distilled-600M`) to translate English into colloquial Haryanvi written in Devanagari script.

## Important Note on Placeholder Data
> **PLACEHOLDER – NOT FOR REAL TRAINING**
>
> The file `data/placeholder/placeholder_pairs_NOT_FOR_TRAINING.csv` contains only ~30 hand-written sentence pairs used strictly for smoke tests, pipeline verification, and unit tests. Real training data is integrated in Phase 7.

---

## Technical Stack & Decisions
- **Base Model**: `facebook/nllb-200-distilled-600M` (HuggingFace Transformers).
- **Language Tags**: Source tag `eng_Latn`, Target tag `hin_Deva` (reused for Haryanvi in Devanagari; fully configurable in `configs/default.yaml`).
- **Fine-Tuning Method**: LoRA via `peft` ($r=16, \alpha=32, \text{dropout}=0.05$, target modules: `q_proj, k_proj, v_proj, out_proj`). Full fine-tuning is an optional config flag.
- **Trainer**: `Seq2SeqTrainer` with `predict_with_generate=True`, utilizing `processing_class`.
- **Generation**: `forced_bos_token_id` set to target language tag ID.
- **Metrics**: chrF++ (`sacrebleu`, `word_order=2`) as primary metric, BLEU as secondary.
- **Baseline**: Untouched base model translating English→Hindi (`hin_Deva`).

---

## Project Structure
```
haryanvi-mt/
├── configs/
│   ├── default.yaml            # Central configuration for paths, model, LoRA, training, data
│   └── orthography_mapping.yaml # Spelling variants -> canonical mapping
├── data/
│   ├── placeholder/placeholder_pairs_NOT_FOR_TRAINING.csv  # ~30 pairs for testing pipeline
│   ├── raw/                    # (Drop real data here in Phase 7)
│   ├── processed/              # Train/val/test splits produced by pipeline
│   └── feedback/               # User corrections from demo app
├── src/hrmt/
│   ├── config.py               # Loads YAML config into typed dataclasses
│   ├── data/
│   │   ├── schema.py           # Data contract definition & validation
│   │   ├── normalize.py        # Text normalization & orthography unification
│   │   ├── build.py            # Raw -> cleaned -> deduplicated -> split
│   │   └── dataset.py          # HF Dataset & dynamic padding collator
│   ├── model.py                # Model loader, LoRA configuration, merge LoRA
│   ├── train.py                # Seq2Seq training entrypoint
│   ├── evaluate.py             # chrF++/BLEU evaluation, baseline comparison & reports
│   ├── translate.py            # Inference API & CLI
│   └── utils.py                # Seeding, device selection, logging
├── app/
│   └── app.py                  # Gradio demo app with correction feedback loop
├── notebooks/
│   └── colab_train.ipynb       # Colab notebook for T4 GPU execution
├── tests/                      # Pytest suite
├── scripts/                    # Thin CLI wrappers: build_data.py, train.py, evaluate.py
├── requirements.txt            # Pinned dependency versions
├── Makefile                    # make setup, make test, make train, make eval, make app
└── README.md
```

---

## Data Contract
All datasets (CSVs or JSONLs) conform to the following contract:
- `en` (str): English source sentence (non-empty).
- `hr` (str): Haryanvi target sentence in Devanagari script (non-empty, contains U+0900-U+097F).
- `source` (str, optional): Source origin (e.g. `placeholder_test`, `feedback`, `manual`).
- `verified` (bool, optional): Whether verified by a native speaker.

---

## Quickstart

### 1. Setup Environment
```bash
python -m venv .venv
# Activate on Windows:
.venv\Scripts\activate
# Activate on Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Tests
```bash
pytest tests/ -v
# or using Makefile:
make test
```
