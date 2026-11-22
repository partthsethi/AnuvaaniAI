# English → Haryanvi Neural Machine Translation (HRMT)

An end-to-end neural machine translation project for fine-tuning `facebook/nllb-200-distilled-600M` to translate English into colloquial Haryanvi (written in Devanagari script).

---

## Important Notice on Placeholder Data
> **`data/placeholder/placeholder_pairs_NOT_FOR_TRAINING.csv` is marked: PLACEHOLDER – NOT FOR REAL TRAINING**
>
> It contains ~30 hand-written sentence pairs used solely for testing the pipeline, unit tests, and smoke test training loops. Real training data is integrated in Phase 7.

---

## Technical Architecture & Design Decisions
- **Base Model**: `facebook/nllb-200-distilled-600M`
- **Language Tags**: Source tag `eng_Latn`, Target tag `hin_Deva` (Devanagari script tag reused and made fully configurable in `configs/default.yaml`).
- **Fine-Tuning Method**: LoRA via `peft` ($r=16, \alpha=32, \text{dropout}=0.05$, target modules: `q_proj, k_proj, v_proj, out_proj`). Full fine-tuning is an optional config flag (`full_finetune: false`).
- **Trainer**: HuggingFace `Seq2SeqTrainer` with `predict_with_generate=True`, `processing_class` support, and `forced_bos_token_id` configured via `generation_config`.
- **Metrics**: chrF++ (`sacrebleu`, `word_order=2`) as primary metric, BLEU as secondary.
- **Baseline**: Untouched base model translating English $\to$ Hindi (`hin_Deva`). The fine-tuned model must beat it on the Haryanvi test set.
- **Hardware**: Designed to run efficiently on a free Google Colab / Kaggle T4 GPU (16 GB) with fp16 acceleration, and fall back to CPU for smoke tests.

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
│   └── feedback/               # User corrections from demo app (corrections.jsonl)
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
├── scripts/                    # CLI wrappers
│   ├── build_data.py           # Pipeline runner
│   ├── train.py                # Model training CLI
│   ├── evaluate.py             # Evaluation & comparison CLI
│   └── feedback_to_dataset.py  # User feedback to data-contract converter
├── requirements.txt            # Pinned dependency versions
├── pyproject.toml              # Build metadata & pytest configuration
├── Makefile                    # make setup, make test, make train, make eval, make app
└── README.md
```

---

## Data Contract
Every dataset (CSV or JSONL) follows this contract (enforced in `src/hrmt/data/schema.py`):

| Column | Type | Description |
|---|---|---|
| `en` | `str` | English source sentence (non-empty string). |
| `hr` | `str` | Haryanvi target sentence in Devanagari script (must contain `U+0900`–`U+097F`). |
| `source` | `str` *(optional)* | Origin of the pair (e.g. `placeholder_test`, `feedback`, `manual`). |
| `verified` | `bool` *(optional)* | Whether verified by a native speaker (`true`/`false`). |

---

## Quickstart

### 1. Installation
```bash
# Clone the repository
git clone <repo-url>
cd Haryanaboyz

# Create and activate Python 3.10+ virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies and editable package
make setup
# or:
pip install -r requirements.txt
pip install -e .
```

### 2. Run Test Suite
```bash
make test
# or:
pytest tests/ -v
```

### 3. Build Dataset Splits
```bash
# Process placeholder data:
python scripts/build_data.py --use-placeholder
```
This runs Unicode NFC normalization, zero-width stripping, nukta unification, Devanagari punctuation canonicalization (`|` $\to$ `।`), deduplication, length ratio filtering, and outputs leakage-free splits into `data/processed/`.

### 4. Train Model
```bash
# Quick 20-step smoke test on CPU:
python scripts/train.py --smoke

# Full training (auto-detects CUDA / T4 GPU):
make train
# or:
python scripts/train.py
```

### 5. Evaluate Against Baseline
```bash
make eval
# or:
python scripts/evaluate.py
```

#### How to Read the Evaluation Outputs:
Evaluation outputs are saved to `runs/eval_results/`:
- **Summary Table**: Printed to console showing corpus chrF++ (`word_order=2`) and BLEU for the untouched base NLLB model vs the fine-tuned model and their delta score.
- **`comparison_results.csv`**: Sentence-by-sentence evaluation of the test set with columns `en`, `hr`, `baseline_output`, `finetuned_output`, `baseline_chrf`, `finetuned_chrf`, and `chrf_delta`.
- **`error_analysis.json`**: Automatic bucketing of the worst-performing outputs categorized by sentence length (< 5 words, 5-15 words, > 15 words), questions (`?`), numbers (digits), and untranslated Latin/English words.
- **`human_eval_sheet.csv`**: A randomized sample formatted for native speaker review with blank columns for `fluency_1_to_5`, `adequacy_1_to_5`, `sounds_haryanvi_y_n`, and `comments`.

### 6. Inference API & CLI
```bash
# Single sentence translation:
python src/hrmt/translate.py "Where are you going?"

# Batch translation:
python src/hrmt/translate.py --batch "Where are you going?" "What is your name?"

# Merge LoRA weights into base model for production deployment:
python src/hrmt/translate.py --merge-to models/haryanvi_nllb_merged
```

### 7. Interactive Demo App & Feedback Loop
Run the Gradio interactive demo:
```bash
make app
# or:
python app/app.py
```
- Includes English translation, beam search slider, and an interactive **"Suggest a Better Translation"** feedback section.
- Submitted corrections are validated (must contain Devanagari script, input lengths sanitized) and logged to `data/feedback/corrections.jsonl`.
- To convert collected feedback into training data:
  ```bash
  python scripts/feedback_to_dataset.py
  ```
  This creates `data/processed/feedback_pairs.csv` with `source=feedback` and `verified=false`, ready for native speaker review.

---

## Deploying to Hugging Face Spaces
To deploy the Gradio app to Hugging Face Spaces:
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space) selecting the **Gradio** SDK.
2. Select hardware: **CPU Basic** (free) or **T4 GPU** for faster generation.
3. Push the repository files to the Space. Set the Space entrypoint to `app/app.py` in `README.md` frontmatter:
   ```yaml
   ---
   title: English To Haryanvi MT
   emoji: 🌾
   colorFrom: yellow
   colorTo: green
   sdk: gradio
   app_file: app/app.py
   pinned: false
   ---
   ```
4. If using fine-tuned LoRA weights, either:
   - Export merged weights via `python src/hrmt/translate.py --merge-to models/haryanvi_nllb_merged` and push to the Space or Hugging Face Hub, OR
   - Upload the `best_adapter` folder and set `output_dir: runs/checkpoints` in `configs/default.yaml`.

---

## Google Colab / Kaggle Workflow
A ready-to-run Jupyter notebook is provided in [notebooks/colab_train.ipynb](file:///c:/Users/rohit/Haryanaboyz/notebooks/colab_train.ipynb):
1. Open the notebook in Google Colab.
2. Select a GPU runtime (`Runtime` $\to$ `Change runtime type` $\to$ `T4 GPU`).
3. Run the cells sequentially to mount Google Drive, install dependencies, run the data build pipeline, fine-tune the model, evaluate against the baseline, and export merged checkpoints.
