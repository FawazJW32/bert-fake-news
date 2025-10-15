# ====================== IMPORTS ======================
import os  # filesystem ops (make dirs, join paths)
import numpy as np  # numeric ops (argmax)
from datasets import load_dataset, DatasetDict  # load public datasets, manage splits
from transformers import (  # Hugging Face training stack
    AutoTokenizer,                      # raw text -> token ids for BERT
    AutoModelForSequenceClassification, # BERT with classification head
    DataCollatorWithPadding,            # dynamic padding per batch
    TrainingArguments,                  # training hyperparams (older-safe subset)
    Trainer                             # high-level training loop
)
import evaluate  # accuracy / f1 metrics

# ====================== CONFIG =======================
MODEL_NAME = "bert-base-uncased"  # base pretrained model
MAX_LEN = 256                     # max tokens per example
BATCH = 16                        # per-device batch size
EPOCHS = 2                        # quick run; raise for better results
LR = 2e-5                         # learning rate for fine-tuning
SAVE_DIR = os.path.join("models", "bert-fake-news-model")  # where to save model

# ====================== LOAD DATASET ==================
# Use a **supported** dataset from the Hub (works today)
# https://huggingface.co/datasets/ErfanMoosaviMonazzah/fake-news-detection-dataset-English
ds = load_dataset("ErfanMoosaviMonazzah/fake-news-detection-dataset-English")  # returns DatasetDict

# ====================== HELPERS ======================
def first_present(keys, candidates):
    """Return first key from `candidates` that exists in `keys` (case-insensitive)."""
    lower = {k.lower(): k for k in keys}  # map lowercase -> original
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None  # none found

def build_text(example, text_cols):
    """Concatenate available text columns (e.g., title + content) into single 'text'."""
    parts = []  # holder for pieces
    for col in text_cols:
        v = example.get(col, "")  # get column value (may not exist)
        if isinstance(v, str) and v.strip():  # ensure a non-empty string
            parts.append(v.strip())  # keep trimmed text
    example["text"] = " | ".join(parts) if parts else ""  # join with separator
    return example  # return row

def normalize_label(example, label_col, label_names=None):
    """Map dataset label to binary: labels=1 (FAKE), labels=0 (REAL)."""
    raw = example[label_col]  # could be string or int
    # String labels path (e.g., "FAKE"/"REAL")
    if isinstance(raw, str):
        name = raw.strip().upper()  # normalize
        if name in {"FAKE", "FALSE", "HOAX"}:  # treat these as FAKE
            example["labels"] = 1
        elif name in {"REAL", "TRUE"}:  # treat these as REAL
            example["labels"] = 0
        else:
            # fallback: unknown strings -> heuristic: contains FAKE/FALSE => 1 else 0
            example["labels"] = 1 if ("FAKE" in name or "FALSE" in name) else 0
        return example
    # Integer labels path (ClassLabel or ints)
    if isinstance(raw, (int, np.integer)):
        if label_names and 0 <= raw < len(label_names):  # map id -> string name if provided
            name = label_names[raw].strip().upper()
            example["labels"] = 1 if name in {"FAKE", "FALSE"} else 0
        else:
            # no names: assume 1=FAKE, 0=REAL (nonzero -> FAKE)
            example["labels"] = 1 if int(raw) != 0 else 0
        return example
    # Unexpected type -> default REAL
    example["labels"] = 0
    return example

# ====================== DETECT COLUMNS ===============
some_split = "train" if "train" in ds else list(ds.keys())[0]  # choose a split to inspect
cols = ds[some_split].column_names  # list available columns

# candidate text columns commonly found in news datasets
text_candidates = ["text", "content", "article", "body", "title", "headline", "short_description", "desc"]
# keep those that actually exist (order preserved)
present_text_cols = [c for c in text_candidates if first_present(cols, [c])]
if not present_text_cols:
    # last resort: try to auto-detect any string column from first row
    sample = ds[some_split][0]
    present_text_cols = [k for k, v in sample.items() if isinstance(v, str)]
    if not present_text_cols:
        raise ValueError("No text-like columns found in dataset.")

# candidate label column names
label_candidates = ["label", "labels", "target", "class", "category", "y", "is_fake", "verdict"]
label_col = first_present(cols, label_candidates)  # pick the first that exists
if not label_col:
    raise ValueError("No label column found; checked: " + ", ".join(label_candidates))

# try to fetch ClassLabel names if they exist on this dataset
try:
    label_feature = ds[some_split].features[label_col]  # may be ClassLabel
    label_names_attr = getattr(label_feature, "names", None)  # list of class names or None
except Exception:
    label_names_attr = None  # safe fallback

# ====================== STANDARDIZE FIELDS ===========
# 1) build a single 'text' field across splits
ds = ds.map(lambda ex: build_text(ex, present_text_cols))
# 2) normalize labels -> binary {0,1} into 'labels'
ds = ds.map(lambda ex: normalize_label(ex, label_col=label_col, label_names=label_names_attr))
# 3) keep only fields required by Trainer
keep = ["text", "labels"]
ds = ds.remove_columns([c for c in ds[some_split].column_names if c not in keep])

# ====================== ENSURE SPLITS =================
# if validation/test missing, create them
if "validation" not in ds or "test" not in ds:
    if "train" in ds and "test" not in ds:
        split = ds["train"].train_test_split(test_size=0.2, seed=42)
        ds = DatasetDict({"train": split["train"], "validation": split["test"], "test": split["test"]})
    elif "train" in ds and "test" in ds and "validation" not in ds:
        split = ds["train"].train_test_split(test_size=0.1, seed=42)
        ds = DatasetDict({"train": split["train"], "validation": split["test"], "test": ds["test"]})
    else:
        only = list(ds.keys())[0]
        split = ds[only].train_test_split(test_size=0.2, seed=42)
        ds = DatasetDict({"train": split["train"], "validation": split["test"], "test": split["test"]})

# ====================== TOKENIZER =====================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)  # load tokenizer to match BERT

def tokenize_batch(batch):
    """Tokenize texts with truncation (padding done later by collator)."""
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)  # returns dict of tensors/ids

enc = ds.map(tokenize_batch, batched=True)  # tokenization over splits

# ====================== MODEL + COLLATOR ==============
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)  # BERT+head
collate = DataCollatorWithPadding(tokenizer=tokenizer)  # dynamic padding per batch

# ====================== METRICS =======================
metric_acc = evaluate.load("accuracy")  # accuracy metric
metric_f1  = evaluate.load("f1")        # f1 metric

def compute_metrics(eval_pred):
    """Compute accuracy + weighted F1 from logits, labels."""
    logits, labels = eval_pred  # unpack
    preds = np.argmax(logits, axis=-1)  # predicted class ids
    acc = metric_acc.compute(predictions=preds, references=labels)["accuracy"]  # accuracy value
    f1  = metric_f1.compute(predictions=preds, references=labels, average="weighted")["f1"]  # weighted F1
    return {"accuracy": acc, "f1": f1}  # dict for logging

# ====================== TRAINING ARGS (OLD-SAFE) ======
# NOTE: This block avoids newer kwargs your install doesn't support.
args = TrainingArguments(
    output_dir="bert-fake-news-out",     # logs/checkpoints here
    learning_rate=LR,                    # optimizer LR
    per_device_train_batch_size=BATCH,   # batch size (train)
    per_device_eval_batch_size=BATCH,    # batch size (eval)
    num_train_epochs=EPOCHS,             # how many epochs
    logging_steps=50,                    # log frequency
    report_to="none"                     # disable TB/W&B unless you enable
)  # no evaluation_strategy/save_strategy/etc. (compat with older versions)

# ====================== TRAINER =======================
trainer = Trainer(
    model=model,                         # model to train
    args=args,                           # training configuration above
    train_dataset=enc["train"],          # tokenized train split
    eval_dataset=enc["validation"],      # tokenized val split (used in manual eval below)
    tokenizer=tokenizer,                 # for saving and post-proc
    data_collator=collate,               # for dynamic padding
    compute_metrics=compute_metrics      # metrics function
)

# ====================== TRAIN =========================
trainer.train()  # run training loop (no auto-eval per epoch in old args)

# ====================== MANUAL EVAL ===================
val_metrics  = trainer.evaluate(enc["validation"])  # evaluate on validation split
print("✅ Validation metrics:", val_metrics)         # print val scores
test_metrics = trainer.evaluate(enc["test"])        # evaluate on test split
print("✅ Test metrics:", test_metrics)              # print test scores

# ====================== SAVE MODEL ====================
os.makedirs(SAVE_DIR, exist_ok=True)  # ensure save dir exists
trainer.save_model(SAVE_DIR)          # save model weights/config
tokenizer.save_pretrained(SAVE_DIR)   # save tokenizer files
print(f"🎉 Saved fine-tuned model to: {SAVE_DIR}")  # final friendly message
