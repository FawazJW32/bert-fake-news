# Fake News Detection with BERT (Hugging Face)

**Goal:** Fine-tune **BERT (bert-base-uncased)** on a public fake-news dataset and serve an interactive classifier via **Streamlit**.

## Stack
- Hugging Face **Transformers** (tokenizer, model, Trainer)
- **Datasets** (LIAR dataset)
- **PyTorch** backend
- **evaluate** for accuracy/F1
- **Streamlit** for a minimal UI

## Dataset & Binary Mapping
We use **LIAR** (political claims, 6 labels). Map to binary:
- **FAKE (1):** `pants-fire`, `false`, `barely-true`
- **REAL (0):** `half-true`, `mostly-true`, `true`

## Project Structure
bert-fake-news/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ experiments/
│ └─ ablation_log.md
├─ models/
│ └─ (created after training)
├─ src/
│ └─ train_bert_fake_news.py
└─ app/
└─ app.py

bash
Copy code

## Quickstart

```bash
# 1) Create and activate a virtual env
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# (If torch fails on Windows CPU)
# pip install torch==2.3.1+cpu --index-url https://download.pytorch.org/whl/cpu

# 3) Train (saves to ./models/bert-fake-news-model)
python src/train_bert_fake_news.py

# 4) Run the demo
cd app
streamlit run app.py
Results (fill from your console)
Test accuracy: 0.XXX

Test weighted F1: 0.YYY

Ablations
Record small parameter changes in experiments/ablation_log.md (e.g., EPOCHS=3, MAX_LEN=128, LR=3e-5).

Next Steps
More epochs / early stopping

Text cleaning (lowercase, URLs, quotes)

Domain-specific datasets

Deploy to Hugging Face Spaces or Streamlit Community Cloud

yaml
Copy code

---

# ▶️ Run Steps (one-shot)

```bash
# from bert-fake-news/
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/train_bert_fake_news.py
cd app
streamlit run app.py
