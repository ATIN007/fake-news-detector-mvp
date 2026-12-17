import re
import html
import joblib
import numpy as np
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Config from Phase 3 validation
DISTILBERT_DIR = "atin007/welfake-distilbert"
TEMPERATURE = 1.4192
UNCERTAIN_LOW = 0.35
UNCERTAIN_HIGH = 0.65
MIN_WORDS = 50

SOURCE_CUES = [
    r"^[A-Z\s,/.-]{2,40}\s*\(Reuters\)\s*[-–—]?\s*",
    r"\(Reuters\)",
    r"\s*[-–—]\s*The New York Times\b",
    r"\s*[-–—]\s*Breitbart\b",
    r"Featured image via[^\n.]*",
    r"Getty Images",
    r"\bRead more\b[:\s]*",
    r"\(From CNN\)",
    r"@\w+",
    r"^\d+\s+comments\s*",
]
CUE_REGEX = re.compile("|".join(SOURCE_CUES), flags=re.IGNORECASE)
URL_REGEX = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HTML_REGEX = re.compile(r"<[^>]+>")
WS_REGEX = re.compile(r"\s+")

def clean_text(s: str) -> str:
    s = html.unescape(str(s))
    s = URL_REGEX.sub(" ", s)
    s = HTML_REGEX.sub(" ", s)
    s = CUE_REGEX.sub(" ", s)
    return WS_REGEX.sub(" ", s).strip()

# Load models once at startup
vec = joblib.load("models/tfidf_vectorizer.joblib")
lr_clf = joblib.load("models/logreg_model.joblib")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
bert_model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR).to(device)
bert_model.eval()

def format_verdict(p_fake: float):
    p_real = 1.0 - p_fake
    if p_fake >= UNCERTAIN_HIGH:
        verdict = "Likely Fake"
        conf = p_fake
    elif p_fake <= UNCERTAIN_LOW:
        verdict = "Likely Real"
        conf = p_real
    else:
        verdict = "Uncertain"
        conf = max(p_fake, p_real)
    return verdict, f"{conf * 100:.1f}%", {"Likely Fake": round(p_fake, 4), "Likely Real": round(p_real, 4)}

def explain_lr(cleaned: str):
    X = vec.transform([cleaned.lower()])
    p_fake = float(lr_clf.predict_proba(X)[0, 0])
    # In binary LR with classes [0, 1], coef_[0] > 0 pushes toward class 1 (Real), < 0 pushes toward class 0 (Fake)
    coefs = lr_clf.coef_[0]
    vocab = vec.vocabulary_
    tokens = cleaned.split()
    highlights = []
    for tok in tokens:
        key = re.sub(r"[^a-z0-9]", "", tok.lower())
        label = None
        if key in vocab:
            idx = vocab[key]
            contrib = float(X[0, idx] * coefs[idx])
            if contrib <= -0.05:
                label = "Fake signal"
            elif contrib >= 0.05:
                label = "Real signal"
        highlights.append((tok + " ", label))
    return p_fake, highlights

def explain_distilbert(cleaned: str):
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=256).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Input x Gradient attribution (fast single pass on CPU)
    embeddings = bert_model.distilbert.embeddings.word_embeddings(input_ids)
    embeddings.retain_grad()
    outputs = bert_model(inputs_embeds=embeddings, attention_mask=attention_mask)
    logits = outputs.logits[0]
    probs = torch.softmax(logits / TEMPERATURE, dim=-1)
    p_fake = float(probs[0].item())

    # Backprop difference (logit_real - logit_fake) so positive = Real, negative = Fake
    bert_model.zero_grad()
    (logits[1] - logits[0]).backward()
    scores = (embeddings.grad * embeddings).sum(dim=-1)[0].detach().cpu().numpy()
    scores = scores / (np.max(np.abs(scores)) + 1e-8)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    highlights = []
    for tok, sc in zip(tokens, scores):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        display_tok = tok.replace("##", "") if tok.startswith("##") else " " + tok
        label = "Fake signal" if sc <= -0.25 else ("Real signal" if sc >= 0.25 else None)
        highlights.append((display_tok, label))
    return p_fake, highlights

def analyze(text: str, model_choice: str):
    if not text or len(text.split()) < MIN_WORDS:
        return (
            "Input too short",
            "N/A",
            {},
            [(f"Please paste a full news article (at least {MIN_WORDS} words). Headlines alone are out of distribution.", None)],
        )
    cleaned = clean_text(text)
    if model_choice == "DistilBERT (Main)":
        p_fake, highlights = explain_distilbert(cleaned)
    else:
        p_fake, highlights = explain_lr(cleaned)

    verdict, conf_str, prob_dict = format_verdict(p_fake)
    return verdict, conf_str, prob_dict, highlights

with gr.Blocks(title="AI-Based Fake News Detector") as demo:
    gr.Markdown(
        "# AI-Based Fake News Detector (ML Sprint 2026)\n"
        "> **Disclaimer:** This is a style-based estimate trained on historical news patterns, **not** a fact-checking tool. "
        "It cannot verify whether a claim is true or false."
    )
    with gr.Row():
        with gr.Column(scale=2):
            article_input = gr.Textbox(
                label="Paste Full News Article (Title + Body, min 50 words)",
                lines=10,
                placeholder="Paste the full news article text here...",
            )
            model_toggle = gr.Radio(
                choices=["DistilBERT (Main)", "TF-IDF + Logistic Regression (Baseline)"],
                value="DistilBERT (Main)",
                label="Select Model",
            )
            analyze_btn = gr.Button("Analyze Article", variant="primary")
        with gr.Column(scale=1):
            verdict_out = gr.Textbox(label="Verdict")
            conf_out = gr.Textbox(label="Calibrated Confidence")
            probs_out = gr.Label(label="Class Probabilities")

    highlights_out = gr.HighlightedText(
        label="Top Contributing Words (Red = pushes toward Fake, Green = pushes toward Real)",
        color_map={"Fake signal": "red", "Real signal": "green"},
    )

    analyze_btn.click(
        fn=analyze,
        inputs=[article_input, model_toggle],
        outputs=[verdict_out, conf_out, probs_out, highlights_out],
    )

if __name__ == "__main__":
    demo.launch(share=True)
