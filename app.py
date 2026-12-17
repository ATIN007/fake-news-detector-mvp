import os
import re
import html
import joblib
import requests
import numpy as np
import torch
import trafilatura
import gradio as gr
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForSequenceClassification

load_dotenv()
FACTCHECK_API_KEY = os.getenv("GOOGLE_FACTCHECK_API_KEY", "").strip()
FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

DISTILBERT_DIR = "models/distilbert_model"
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

vec = joblib.load("models/tfidf_vectorizer.joblib")
lr_clf = joblib.load("models/logreg_model.joblib")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
bert_model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR).to(device)
bert_model.eval()

def extract_search_query(raw_text: str) -> str:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    first_line = lines[0] if lines else raw_text
    first_sentence = re.split(r"[.!?]", first_line)[0].strip()
    words = first_sentence.split()
    return " ".join(words[:14])

def query_fact_checks(raw_text: str):
    if not FACTCHECK_API_KEY:
        return None, "API key not configured in .env"
    query = extract_search_query(raw_text)
    if len(query.split()) < 3:
        return [], None
    try:
        resp = requests.get(
            FACTCHECK_URL,
            params={"query": query, "languageCode": "en", "pageSize": 3, "key": FACTCHECK_API_KEY},
            timeout=5,
        )
        resp.raise_for_status()
        claims = resp.json().get("claims", [])
        results = []
        for c in claims[:3]:
            reviews = c.get("claimReview", [])
            if not reviews:
                continue
            rev = reviews[0]
            results.append({
                "claim": c.get("text", ""),
                "rating": rev.get("textualRating", "Reviewed"),
                "publisher": rev.get("publisher", {}).get("name", "Fact-Checker"),
                "url": rev.get("url", ""),
            })
        return results, None
    except Exception:
        return None, "Fact-check lookup unavailable right now."

def render_factcheck_html(results=None, status_msg: str = None) -> str:
    if results is None and not status_msg:
        return """
        <div style="
            background: rgba(255,255,255,0.02);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 16px;
            padding: 18px 24px;
            color: #71717a;
            font-size: 0.86rem;
            text-align: center;
        ">
            Related published fact-checks will appear here after analysis.
        </div>
        """

    if status_msg:
        body = f'<div style="color:#a1a1aa; font-size:0.88rem;">{html.escape(status_msg)}</div>'
    elif not results:
        body = '<div style="color:#a1a1aa; font-size:0.88rem;">No matching published fact-checks found for this headline.</div>'
    else:
        items = []
        for r in results:
            rating = html.escape(r["rating"])
            low = rating.lower()
            if any(k in low for k in ("false", "fake", "pants", "fabricated", "incorrect", "hoax")):
                badge_bg, badge_col = "rgba(244,63,94,0.16)", "#fda4af"
            elif any(k in low for k in ("true", "accurate", "correct")):
                badge_bg, badge_col = "rgba(16,185,129,0.16)", "#6ee7b7"
            else:
                badge_bg, badge_col = "rgba(245,158,11,0.16)", "#fcd34d"

            claim_txt = html.escape(r["claim"][:180] + ("..." if len(r["claim"]) > 180 else ""))
            pub = html.escape(r["publisher"])
            link = html.escape(r["url"])
            link_html = f'<a href="{link}" target="_blank" rel="noopener" style="color:#7dd3fc; text-decoration:none; font-size:0.8rem;">Read source &rarr;</a>' if link else ""

            items.append(f"""
            <div style="padding:12px 14px; border-radius:12px; background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.07); margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:6px;">
                    <span style="font-size:0.8rem; font-weight:600; color:#e4e4e7;">{pub}</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; padding:2px 8px; border-radius:6px; background:{badge_bg}; color:{badge_col};">{rating}</span>
                </div>
                <div style="font-size:0.86rem; color:#d4d4d8; line-height:1.5; margin-bottom:6px;">{claim_txt}</div>
                {link_html}
            </div>
            """)
        body = "".join(items)

    return f"""
    <div style="
        background: rgba(255,255,255,0.025);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 20px 24px;
    ">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.12em; color:#a1a1aa; margin-bottom:12px;">
            Published Fact-Checks (Google ClaimReview)
        </div>
        {body}
    </div>
    """

def render_word_count(text: str, custom_msg: str = None, custom_color: str = None) -> str:
    if custom_msg:
        color, status = custom_color or "#f59e0b", custom_msg
    else:
        words = len(text.split()) if text and text.strip() else 0
        if words == 0:
            color, status = "#71717a", f"0 / {MIN_WORDS} words"
        elif words < MIN_WORDS:
            color, status = "#f59e0b", f"{words} / {MIN_WORDS} words — need {MIN_WORDS - words} more"
        else:
            color, status = "#10b981", f"{words} words — ready to analyze"
    return f"""
    <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: {color}; text-align: right; padding: 2px 4px;">
        {status}
    </div>
    """

def fetch_article(url: str):
    url = (url or "").strip()
    if not url:
        return gr.update(), render_word_count("", "Paste an article URL first.", "#f59e0b")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return gr.update(), render_word_count("", "Could not fetch URL (blocked or unreachable).", "#f43f5e")
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        if not text:
            return gr.update(), render_word_count("", "No article text extracted (possible paywall).", "#f43f5e")
        meta = trafilatura.extract_metadata(downloaded)
        title = meta.title.strip() if meta and meta.title else ""
        full_text = f"{title}\n\n{text}".strip() if title and not text.startswith(title) else text.strip()
        return full_text, render_word_count(full_text)
    except Exception:
        return gr.update(), render_word_count("", "Failed to fetch URL. Paste article text directly.", "#f43f5e")

def render_verdict_panel(verdict: str, conf_str: str, subtitle: str, tone: str, p_fake=None) -> str:
    palette = {
        "fake": ("#f43f5e", "rgba(244, 63, 94, 0.10)", "#fda4af"),
        "real": ("#10b981", "rgba(16, 185, 129, 0.10)", "#6ee7b7"),
        "uncertain": ("#f59e0b", "rgba(245, 158, 11, 0.10)", "#fcd34d"),
        "neutral": ("rgba(255,255,255,0.10)", "rgba(255, 255, 255, 0.025)", "#a1a1aa"),
    }
    border, bg, accent = palette[tone]

    bars_html = ""
    if p_fake is not None:
        p_real = 1.0 - p_fake
        pf_pct = p_fake * 100
        pr_pct = p_real * 100
        bars_html = f"""
        <div style="margin-top: 22px; padding-top: 18px; border-top: 1px solid rgba(255,255,255,0.08);">
            <div style="margin-bottom: 14px;">
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:6px;">
                    <span style="color:#d4d4d8; font-weight:500;">Likely Real</span>
                    <span style="font-family:'JetBrains Mono',monospace; color:#6ee7b7;">{pr_pct:.1f}%</span>
                </div>
                <div style="height:7px; border-radius:99px; background:rgba(255,255,255,0.06); overflow:hidden;">
                    <div style="width:{pr_pct:.1f}%; height:100%; border-radius:99px; background:linear-gradient(90deg,#059669,#34d399); transition:width 0.4s ease;"></div>
                </div>
            </div>
            <div>
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:6px;">
                    <span style="color:#d4d4d8; font-weight:500;">Likely Fake</span>
                    <span style="font-family:'JetBrains Mono',monospace; color:#fda4af;">{pf_pct:.1f}%</span>
                </div>
                <div style="height:7px; border-radius:99px; background:rgba(255,255,255,0.06); overflow:hidden;">
                    <div style="width:{pf_pct:.1f}%; height:100%; border-radius:99px; background:linear-gradient(90deg,#e11d48,#fb7185); transition:width 0.4s ease;"></div>
                </div>
            </div>
        </div>
        """

    return f"""
    <div style="
        background: {bg};
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid {border};
        border-radius: 16px;
        padding: 24px;
        min-height: 240px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    ">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.12em; color:{accent};">
            Signal Assessment
        </div>
        <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:8px;">
            <span style="font-family:'Space Grotesk',sans-serif; font-size:1.85rem; font-weight:700; color:#fafafa; letter-spacing:-0.02em;">{verdict}</span>
            <span style="font-family:'JetBrains Mono',monospace; font-size:1.15rem; font-weight:600; color:{accent};">{conf_str}</span>
        </div>
        <div style="font-size:0.88rem; color:#a1a1aa; margin-top:6px; line-height:1.5;">{subtitle}</div>
        {bars_html}
    </div>
    """

def render_highlights_html(tokens_with_labels) -> str:
    if not tokens_with_labels:
        return """
        <div style="
            background: rgba(255,255,255,0.02);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 16px;
            padding: 20px 24px;
            color: #71717a;
            font-size: 0.88rem;
            text-align: center;
        ">
            Token-level attribution will appear here after analysis.
        </div>
        """

    spans = []
    for tok, label in tokens_with_labels:
        safe_tok = html.escape(tok)
        if label == "Fake signal":
            spans.append(
                f'<span title="Pushes toward Fake" style="background:rgba(244,63,94,0.18); color:#fecdd3; border-bottom:1.5px solid #f43f5e; border-radius:4px; padding:1px 3px; margin:0 1px;">{safe_tok}</span>'
            )
        elif label == "Real signal":
            spans.append(
                f'<span title="Pushes toward Real" style="background:rgba(16,185,129,0.16); color:#a7f3d0; border-bottom:1.5px solid #10b981; border-radius:4px; padding:1px 3px; margin:0 1px;">{safe_tok}</span>'
            )
        else:
            spans.append(f'<span style="color:#d4d4d8;">{safe_tok}</span>')

    return f"""
    <div style="
        background: rgba(255,255,255,0.025);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 20px 24px;
    ">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.12em; color:#a1a1aa;">
                Token Attribution
            </span>
            <div style="display:flex; gap:14px; font-size:0.75rem; color:#a1a1aa;">
                <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#10b981;margin-right:5px;"></span>Real signal</span>
                <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#f43f5e;margin-right:5px;"></span>Fake signal</span>
            </div>
        </div>
        <div style="font-size:0.94rem; line-height:1.85; max-height:240px; overflow-y:auto; padding-right:6px;">
            {"".join(spans)}
        </div>
    </div>
    """

def explain_lr(cleaned: str):
    X = vec.transform([cleaned.lower()])
    p_fake = float(lr_clf.predict_proba(X)[0, 0])
    coefs = lr_clf.coef_[0]
    vocab = vec.vocabulary_
    highlights = []
    for tok in cleaned.split():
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

    embeddings = bert_model.distilbert.embeddings.word_embeddings(input_ids)
    embeddings.retain_grad()
    outputs = bert_model(inputs_embeds=embeddings, attention_mask=attention_mask)
    logits = outputs.logits[0]
    probs = torch.softmax(logits / TEMPERATURE, dim=-1)
    p_fake = float(probs[0].item())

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
    words = len(text.split()) if text and text.strip() else 0
    if words < MIN_WORDS:
        panel = render_verdict_panel(
            "Too Short",
            f"{words}/{MIN_WORDS}w",
            f"Paste at least {MIN_WORDS} words for a reliable style analysis.",
            "neutral",
        )
        fc_results, fc_err = query_fact_checks(text or "")
        return panel, render_highlights_html([]), render_factcheck_html(fc_results, fc_err)

    cleaned = clean_text(text)
    if model_choice == "DistilBERT":
        p_fake, highlights = explain_distilbert(cleaned)
    else:
        p_fake, highlights = explain_lr(cleaned)

    if p_fake >= UNCERTAIN_HIGH:
        panel = render_verdict_panel("Likely Fake", f"{p_fake*100:.1f}%", "Language patterns align with fabricated or sensationalized articles.", "fake", p_fake)
    elif p_fake <= UNCERTAIN_LOW:
        panel = render_verdict_panel("Likely Real", f"{(1-p_fake)*100:.1f}%", "Language patterns align with standard journalistic reporting.", "real", p_fake)
    else:
        conf = max(p_fake, 1.0 - p_fake)
        panel = render_verdict_panel("Uncertain", f"{conf*100:.1f}%", "Confidence falls inside the [0.35, 0.65] abstention band.", "uncertain", p_fake)

    fc_results, fc_err = query_fact_checks(text)
    return panel, render_highlights_html(highlights), render_factcheck_html(fc_results, fc_err)

def clear_all():
    return (
        "",
        "",
        render_word_count(""),
        render_verdict_panel("Standby", "—", "Paste an article on the left and run analysis.", "neutral"),
        render_highlights_html([]),
        render_factcheck_html(),
    )

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap');

body, .gradio-container {
    background:
        radial-gradient(circle at 15% 10%, rgba(16, 185, 129, 0.08), transparent 38%),
        radial-gradient(circle at 85% 15%, rgba(56, 189, 248, 0.08), transparent 40%),
        #09090b !important;
    font-family: 'Inter', sans-serif !important;
    color: #f4f4f5 !important;
}
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 36px 24px 48px 24px !important;
}
footer { display: none !important; }

.glass-box textarea, .glass-url input {
    background: rgba(255, 255, 255, 0.03) !important;
    backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 14px !important;
    color: #f4f4f5 !important;
    font-size: 0.94rem !important;
    line-height: 1.6 !important;
    padding: 14px 16px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
.glass-box textarea:focus, .glass-url input:focus {
    border-color: rgba(56, 189, 248, 0.5) !important;
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.12) !important;
}
.glass-box, .glass-url, .glass-radio {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.glass-radio .wrap { gap: 8px !important; }
.glass-radio label {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 10px !important;
    padding: 8px 16px !important;
    color: #a1a1aa !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
.glass-radio label.selected {
    background: rgba(56, 189, 248, 0.14) !important;
    border-color: rgba(56, 189, 248, 0.55) !important;
    color: #f0f9ff !important;
}

#btn-analyze {
    background: linear-gradient(135deg, #0ea5e9, #10b981) !important;
    border: none !important;
    border-radius: 12px !important;
    color: #09090b !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.01em !important;
    padding: 12px 22px !important;
    transition: transform 0.15s ease, filter 0.2s ease !important;
}
#btn-analyze:hover {
    filter: brightness(1.1) !important;
    transform: translateY(-1px) !important;
}
#btn-clear, #btn-fetch {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 12px !important;
    color: #d4d4d8 !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    transition: background 0.2s ease, border-color 0.2s ease !important;
}
#btn-clear:hover, #btn-fetch:hover {
    background: rgba(255, 255, 255, 0.09) !important;
    border-color: rgba(255, 255, 255, 0.20) !important;
}
"""

with gr.Blocks(title="Veritas — Fake News Detector", css=CUSTOM_CSS) as demo:
    gr.HTML(
        """
        <div style="margin-bottom: 24px;">
            <h1 style="font-family:'Space Grotesk',sans-serif; font-size:2.35rem; font-weight:700; letter-spacing:-0.03em; margin:0; color:#fafafa;">
                Fake News Detector
            </h1>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=7):
            with gr.Row():
                url_input = gr.Textbox(
                    show_label=False,
                    lines=1,
                    placeholder="Paste article URL to fetch automatically (optional)...",
                    elem_classes=["glass-url"],
                    scale=5,
                )
                fetch_btn = gr.Button("Fetch", elem_id="btn-fetch", scale=1)

            article_input = gr.Textbox(
                show_label=False,
                lines=10,
                placeholder="Or paste a full news article (title + body, minimum 50 words)...",
                elem_classes=["glass-box"],
            )
            word_count_html = gr.HTML(value=render_word_count(""))
            with gr.Row():
                model_toggle = gr.Radio(
                    choices=["DistilBERT", "TF-IDF + LR"],
                    value="DistilBERT",
                    show_label=False,
                    elem_classes=["glass-radio"],
                    scale=3,
                )
                clear_btn = gr.Button("Clear", elem_id="btn-clear", scale=1)
                analyze_btn = gr.Button("Analyze", elem_id="btn-analyze", scale=2)

        with gr.Column(scale=5):
            verdict_out = gr.HTML(
                value=render_verdict_panel(
                    "Standby",
                    "—",
                    "Paste an article on the left and run analysis.",
                    "neutral",
                )
            )

    highlights_out = gr.HTML(value=render_highlights_html([]))
    factcheck_out = gr.HTML(value=render_factcheck_html())

    fetch_btn.click(fn=fetch_article, inputs=url_input, outputs=[article_input, word_count_html])
    url_input.submit(fn=fetch_article, inputs=url_input, outputs=[article_input, word_count_html])
    article_input.change(fn=render_word_count, inputs=article_input, outputs=word_count_html)
    analyze_btn.click(fn=analyze, inputs=[article_input, model_toggle], outputs=[verdict_out, highlights_out, factcheck_out])
    clear_btn.click(fn=clear_all, inputs=[], outputs=[url_input, article_input, word_count_html, verdict_out, highlights_out, factcheck_out])

if __name__ == "__main__":
    demo.launch(share=True)
