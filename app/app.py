# ----------------------- IMPORTS -----------------------
import streamlit as st  # web UI
from transformers import AutoTokenizer, AutoModelForSequenceClassification  # load model/tokenizer
import torch  # tensors + softmax

# ----------------------- PAGE SETUP --------------------
st.set_page_config(page_title="Fake News Detector (BERT)")
st.title("📰 Fake News Detector (BERT + Hugging Face)")
st.caption("Paste a claim/headline; the model predicts FAKE vs REAL (binary).")

# ----------------------- MODEL LOAD -------------------
@st.cache_resource
def load_pipeline():
    model_dir = "../models/bert-fake-news-model"  # must exist after training
    tok = AutoTokenizer.from_pretrained(model_dir)  # load tokenizer
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)  # load model
    mdl.eval()  # inference mode
    return tok, mdl

tokenizer, model = load_pipeline()  # load once

id2label = {0: "REAL (trueish)", 1: "FAKE (falseish)"}  # must match training

# ----------------------- INPUTS ------------------------
text = st.text_area("Enter a claim or news headline:", height=140)  # user text
go = st.button("Classify")  # action button

# ----------------------- INFERENCE ---------------------
if go and text.strip():  # only if clicked and not empty
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)  # tokenize
    with torch.no_grad():  # no gradients for speed
        logits = model(**inputs).logits  # forward pass
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()  # probabilities
        pred_id = int(torch.argmax(logits, dim=-1))  # predicted class id
    st.subheader(f"Prediction: **{id2label[pred_id]}**")  # show label
    st.write(f"Confidence — Fake: `{probs[1]:.3f}` | Real: `{probs[0]:.3f}`")  # show probs
    tokens = tokenizer(text, truncation=True, max_length=256)["input_ids"]  # count tokens
    st.caption(f"Processed {len(tokens)} tokens (max 256).")  # info
