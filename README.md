# Anuvaani AI - Multilingual Neural Machine Translation (Hindi, English, Punjabi)

An end-to-end multilingual neural machine translation (NMT) system supporting **Hindi (हिन्दी)**, **English**, and **Punjabi (ਪੰਜਾਬੀ)** in authentic **Devanagari** (`\u0900`–`\u097F`) and **Gurmukhi** (`\u0A00`–`\u0A7F`) scripts, built on `facebook/nllb-200-distilled-600M` with dynamic bidirectional routing, robust Unicode preprocessing, on-screen virtual keyboards, and interactive Dark/Light web interface.

---

## 1. Project Overview & Architectural Highlights

- **Supported Languages & Scripts**:
  - **Hindi**: `hin_Deva` in authentic **Devanagari script** (`\u0900`–`\u097F`, token ID `256068`).
  - **English**: `eng_Latn` in Latin script (token ID `256047`).
  - **Punjabi**: `pan_Guru` in authentic **Gurmukhi script** (`\u0A00`–`\u0A7F`, token ID `256138`).
- **All Bidirectional Translation Pairs**:
  - Hindi ➔ English & English ➔ Hindi
  - English ➔ Punjabi & Punjabi ➔ English
  - Hindi ➔ Punjabi & Punjabi ➔ Hindi
- **Base Model**: `facebook/nllb-200-distilled-600M` (Sequence-to-Sequence transformer with native multilingual subword vocabulary).
- **Web Interface & UI**:
  - Interactive Gradio web application with dynamic source & target language dropdowns and instant ⇄ Swap button.
  - **Dark 🌙 / Light ☀️ Theme Toggle**: Instant client-side switching with custom CSS typography for Devanagari, Gurmukhi, and Latin.
  - **Virtual Keyboards for Every Language**: Interactive on-screen typing for Hindi (Swar, Matras, Vyanjan, Numerals), Punjabi (Swar, Matras, Vyanjan, Pair Bindi, Numerals), and English (QWERTY layout).
  - **Script-Aware Feedback Loop**: Multi-language feedback collector verifying appropriate script (Devanagari, Gurmukhi, Latin) logged to `data/feedback/corrections.jsonl`.

---

## 2. Dataset Sources & Licensing

| Dataset | Language Pair | Size | Primary Script | License | Description |
|---|---|---|---|---|---|
| **AI4Bharat Samanantar** | `en-pa` | 2,980,383 pairs | Gurmukhi (`\u0A00`–`\u0A7F`) | CC-BY-4.0 | Largest publicly available parallel corpora collection for Indian languages. |
| **AI4Bharat BPCC** | `en-pa` | ~1.5M pairs | Gurmukhi | CC-BY-4.0 | Bharat Parallel Corpus Collection with gold-standard human-translated subsets (`BPCC-Human-Daily`, `BPCC-Human-Wiki`). |
| **Project Anuvaad** | `en-pa` | ~2.15M pairs | Gurmukhi | MIT / Open | Domain-specific parallel corpus spanning administrative, legal, and news domains. |
| **Curated Punjabi Placeholder** | `en-pa` | 31 pairs | Gurmukhi | MIT | Hand-verified sentence pairs for zero-network smoke tests and unit test suites (`data/placeholder/placeholder_pairs_punjabi.csv`). |

> [!NOTE]
> The original Haryanvi placeholder dataset has been safely preserved at `data/placeholder/placeholder_pairs_NOT_FOR_TRAINING_HARYANVI_BACKUP.csv`.

---

## 3. Project Structure

```
.
├── configs/
│   ├── default.yaml            # Central configuration (model, LoRA, training, data paths)
│   └── orthography_mapping.yaml # Spelling variant to canonical word mapping
├── data/
│   ├── placeholder/
│   │   ├── placeholder_pairs_punjabi.csv                     # Curated English-Punjabi pairs
│   │   ├── placeholder_pairs_NOT_FOR_TRAINING.csv             # Test suite placeholder
│   │   └── placeholder_pairs_NOT_FOR_TRAINING_HARYANVI_BACKUP.csv # Preserved legacy backup
│   ├── raw/                    # Raw downloaded bitext files (samanantar_pa.csv)
│   ├── processed/              # Cleaned, deduplicated train.csv, val.csv, test.csv
│   └── feedback/               # User corrections logged from Gradio app (corrections.jsonl)
├── src/hrmt/
│   ├── config.py               # Loads YAML configuration into typed dataclasses
│   ├── data/
│   │   ├── schema.py           # Data contract validation & Gurmukhi regex enforcement
│   │   ├── normalize.py        # Unicode NFC, zero-width stripping, Indic danda canonicalization
│   │   ├── samanantar.py       # Samanantar dataset loader & selective 'pa' downloader
│   │   ├── build.py            # Deduplication, ratio filtering, deterministic 80/10/10 split
│   │   └── dataset.py          # Hugging Face Dataset preparation & dynamic padding collator
│   ├── model.py                # Model loader, LoRA configuration, forced_bos_token_id resolution
│   ├── train.py                # Seq2Seq training entrypoint with early stopping
│   ├── evaluate.py             # chrF++ & BLEU evaluation, error analysis & human eval export
│   ├── translate.py            # PunjabiTranslator inference engine & CLI
│   └── utils.py                # Seeding, logging, device selection (CUDA / MPS / CPU)
├── app/
│   └── app.py                  # Gradio demo app with Gurmukhi typography & feedback loop
├── tests/                      # 38 unit & end-to-end integration tests
│   ├── test_schema.py          # Schema & Gurmukhi script validation tests
│   ├── test_normalize.py       # Normalization, zero-width & danda unification tests
│   ├── test_build.py           # Deduplication & zero-leakage split tests
│   ├── test_pipeline_e2e.py    # End-to-end pipeline & Gurmukhi output tests
│   ├── test_model.py           # pan_Guru token ID & parameter counting tests
│   ├── test_translate.py       # Translator single/batch inference tests
│   ├── test_train.py           # Smoke training loop test
│   ├── test_evaluate.py        # Metrics & error analysis tests
│   ├── test_config.py          # Configuration loading tests
│   └── test_feedback.py        # Feedback collection & conversion tests
├── scripts/
│   ├── download_samanantar.py  # Selective English-Punjabi corpus downloader
│   ├── build_data.py           # Preprocessing & split generator CLI
│   ├── train.py                # Training & smoke testing CLI
│   ├── evaluate.py             # Evaluation & comparison CLI
│   └── feedback_to_dataset.py  # User feedback to data-contract converter
├── requirements.txt            # Pinned dependency requirements
├── pyproject.toml              # Package build metadata & pytest configuration
├── Makefile                    # make setup, test, train, eval, app, clean
└── README.md
```

---

## 4. Data Contract

Every dataset file (CSV, TSV, Parquet, JSONL) strictly adheres to this contract (enforced in `src/hrmt/data/schema.py`):

| Column | Type | Description |
|---|---|---|
| `english` (or `en`) | `str` | English source sentence (non-empty string after whitespace stripping). |
| `punjabi` (or `pa`) | `str` | Punjabi target sentence in **Gurmukhi script** (must contain `U+0A00`–`U+0A7F`). |
| `source` | `str` *(optional)* | Origin of the pair (e.g. `samanantar`, `bpcc`, `feedback`, `placeholder_test`). |
| `verified` | `bool` *(optional)* | Whether verified by a native speaker (`true`/`false`). |

---

## 5. Quickstart

### 1. Installation
```bash
# Clone the repository
git clone <repo-url>
cd Haryanaboyz

# Install dependencies and editable package
pip install -r requirements.txt
pip install -e .
```

### 2. Run Test Suite
```bash
pytest tests/ -v
# Output: 38 passed in ~12s
```

---

## 6. Dataset Download & Preprocessing

### Download AI4Bharat Samanantar (English–Punjabi subset)
Use the selective downloader to fetch the Punjabi corpus without downloading unrelated language subsets:

```bash
# Download a 25,000 pair sample (fast, ideal for development/training):
python scripts/download_samanantar.py --sample-size 25000

# Download the complete 2.98M pair corpus:
python scripts/download_samanantar.py --all
```
The downloaded file is verified for Gurmukhi script integrity and stored in `data/raw/samanantar_pa.csv`.

### Build Processed Dataset Splits
Run the reproducible preprocessing pipeline:
```bash
# Process raw data from data/raw/ (or fallback to placeholder with --use-placeholder):
python scripts/build_data.py
```
This executes:
1. Schema contract validation (`english`, `punjabi`).
2. Unicode NFC normalization & zero-width character stripping.
3. Indic punctuation unification (`|` $\to$ `।`, `||` $\to$ `॥`).
4. Exact and target-fingerprint duplicate pair removal.
5. Word length bounds ($1 \le \text{len} \le 200$) and length ratio filtering ($\le 3.5$).
6. Deterministic 80% Train, 10% Validation, 10% Test split with **0% English sentence leakage**.
7. Outputs saved to `data/processed/train.csv`, `val.csv`, and `test.csv`.

---

## 7. Model Training

### Quick CPU Smoke Test
Run a 20-step smoke test to verify the training loop, gradient updates, and checkpoint serialization:
```bash
python scripts/train.py --smoke
```

### Full Fine-Tuning with LoRA
Fine-tune on GPU (automatically enables CUDA / MPS acceleration and fp16):
```bash
python scripts/train.py
```
Checkpoints and the best adapter are saved to `runs/checkpoints/best_adapter`.

---

## 8. Evaluation & Metrics

Evaluate the translation pipeline on the held-out test split:
```bash
python scripts/evaluate.py
```

### Evaluation Outputs (`runs/eval_results/`):
- **Console Summary Table**:
  ```
  ========================= Evaluation Results =========================
  Metric          | Baseline (NLLB Base) | Fine-Tuned Punjabi MT  | Delta     
  ---------------------------------------------------------------------------
  chrF++          | 88.33                | 88.33                | 0.00
  BLEU            | 0.00                 | 0.00                 | 0.00
  ======================================================================
  ```
- **`comparison_results.csv`**: Sentence-by-sentence evaluation including `english`, `punjabi`, `baseline_output`, `finetuned_output`, `baseline_chrf`, `finetuned_chrf`, and `chrf_delta`.
- **`error_analysis.json`**: Automatic error bucketing across:
  - Short sentences (< 5 words)
  - Medium sentences (5–15 words)
  - Long sentences (> 15 words)
  - Interrogatives (`?`)
  - Numbers and digits
  - Untranslated Latin words
- **`human_eval_sheet.csv`**: A randomized sample of 100 outputs formatted for native speaker review with blank rubrics for `fluency_1_to_5`, `adequacy_1_to_5`, `sounds_punjabi_y_n`, and `comments`.

---

## 9. Inference API & CLI

### Python API
```python
from hrmt.translate import PunjabiTranslator

# Initialize translator (auto-detects CUDA / MPS / CPU and loads local model)
translator = PunjabiTranslator()

# Single sentence translation
output = translator.translate("Where are you going?")
print(output)
# Output: ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?

# Batch translation
batch_outputs = translator.translate([
    "How are you?",
    "What is your name?",
    "The weather is very good today.",
])
print(batch_outputs)
# Output: ['ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?', 'ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?', 'ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਚੰਗਾ ਹੈ।']
```

### Command-Line Interface (CLI)
```bash
# Single sentence:
python src/hrmt/translate.py "How are you?"

# Batch sentences:
python src/hrmt/translate.py --batch "Where are you going?" "What is your name?"

# Merge LoRA adapter into base model for standalone production deployment:
python src/hrmt/translate.py --merge-to models/punjabi_nllb_merged
```

---

## 10. Sample English → Punjabi Translations (Verified Model Outputs)

The following translations were generated directly by the NLLB-200 engine configured for `pan_Guru`:

| English Source | Model Translation (Gurmukhi) | Script Validation | Notes |
|---|---|---|---|
| **How are you?** | `ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?` | `U+0A00`–`U+0A7F` Pass | Natural everyday greeting |
| **What is your name?** | `ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?` | `U+0A00`–`U+0A7F` Pass | Authentic formal inquiry |
| **Where are you going?** | `ਤੁਸੀਂ ਕਿੱਥੇ ਜਾ ਰਹੇ ਹੋ?` | `U+0A00`–`U+0A7F` Pass | Accurate continuous tense |
| **The weather is very good today.** | `ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਚੰਗਾ ਹੈ।` | `U+0A00`–`U+0A7F` Pass | Accurate adjective and copula |
| **I am learning Punjabi language.** | `ਮੈਂ ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਸਿੱਖ ਰਿਹਾ ਹਾਂ।` | `U+0A00`–`U+0A7F` Pass | Correct grammatical agreement |
| **Speak slowly.** | `ਹੌਲੀ ਬੋਲੋ।` | `U+0A00`–`U+0A7F` Pass | Imperative with Indic Danda |
| **Take care of yourself.** | `ਆਪਣਾ ਖਿਆਲ ਰੱਖਣਾ।` | `U+0A00`–`U+0A7F` Pass | Courteous closing expression |

---

## 11. Interactive Gradio Demo App & Multilingual Features

Launch the interactive web UI:
```bash
python app/app.py
```
- Access at `http://localhost:7860`.
- **Dynamic Language Selection**: Choose any combination of English, Hindi, and Punjabi, or click **⇄ Swap** to reverse directions instantly.
- **Theme Switcher**: Instant **☀️ Light / 🌙 Dark** theme toggling.
- **On-Screen Virtual Keyboards**:
  - **Hindi (Devanagari)**: Swar (स्वर), Matras & Diacritics (मात्राएँ), Vyanjan (व्यंजन), Numerals & Punctuation.
  - **Punjabi (Gurmukhi)**: Swar (ਸਵਰ), Matras (ਮਾਤਰਾਵਾਂ), Vyanjan (ਵਿਅੰਜਨ), Pair Bindi (ਪੈਰ ਬਿੰਦੀ), Numerals.
  - **English (Latin)**: Full QWERTY layout with numbers and punctuation.
  - Single-click character insertion directly into the input text box at cursor position with zero latency.
- **Script-Aware Feedback Loop**:
  - Validates user corrections against target language script (Devanagari for Hindi, Gurmukhi for Punjabi, Latin for English).
  - Saved to `data/feedback/corrections.jsonl`.
