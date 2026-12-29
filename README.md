# Fine-Tuning FLAN-T5 for Conversational Text Summarization

End-to-end NLP workflow for fine-tuning [**`google/flan-t5-base`**](https://huggingface.co/google/flan-t5-base) in PyTorch on the [**SAMSum**](https://huggingface.co/datasets/samsum) messenger conversation dataset to generate concise, human-like chat summaries.

---

## Project Overview

- **Base Model:** [`google/flan-t5-base`](https://huggingface.co/google/flan-t5-base) (encoder-decoder Seq2Seq Transformer)
- **Dataset:** [`samsum`](https://huggingface.co/datasets/samsum/viewer/samsum/train?p=1) — **14,732** training dialogues and **819** test dialogues with ground-truth summaries
- **Training Pipeline:** Hugging Face `Seq2SeqTrainer` with `DataCollatorForSeq2Seq` (padding ignored in loss via `-100` and padded to multiples of 8 for GPU efficiency)
- **Evaluation Metric:** ROUGE (`rouge1`, `rouge2`, `rougeL`, `rougeLsum`) via Hugging Face `evaluate` + NLTK sentence tokenization

---

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── flan_t5_samsum_summarization.ipynb   # Full data preprocessing, training, ROUGE eval & inference
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> If pushing trained weights to Hugging Face Hub, ensure `git-lfs` is installed (`sudo apt-get install git-lfs`).

### 2. Run the Fine-Tuning Notebook

Open [`notebooks/flan_t5_samsum_summarization.ipynb`](notebooks/flan_t5_samsum_summarization.ipynb) in Jupyter or Google Colab. The notebook walks through:

1. **Dataset Loading & Exploration:** Loads `samsum` from Hugging Face Datasets and inspects sample dialogues and reference summaries.
2. **Sequence Length Analysis & Tokenization:** Computes optimal input/target token lengths and prefixes inputs with `"summarize: "` as required by T5 models.
3. **Model Training & ROUGE Evaluation:** Fine-tunes `google/flan-t5-base` with `Seq2SeqTrainer` and evaluates ROUGE scores on the test split.
4. **Model Saving & Inference:** Saves tokenizer/model artifacts, pushes to Hugging Face Hub, and runs dialogue summarization with `transformers.pipeline("summarization")`.

### 3. Quick Inference Example

```python
from transformers import pipeline

summarizer = pipeline("summarization", model="google/flan-t5-base")  # or your fine-tuned checkpoint

dialogue = """
Hannah: Hey, do you have Betty's number?
Amanda: Lemme check, I'll text it to you in a minute.
Hannah: Thanks!
"""

summary = summarizer(dialogue)
print(summary[0]["summary_text"])
```

---

## References

- **Model:** [`google/flan-t5-base`](https://huggingface.co/google/flan-t5-base)
- **Dataset:** [SAMSum Corpus on Hugging Face](https://huggingface.co/datasets/samsum/viewer/samsum/train?p=1)
