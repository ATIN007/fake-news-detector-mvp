import os
import re
import html
import socket
import ipaddress
from pathlib import Path
from urllib.parse import urljoin, urlparse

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

# Local-first model loading with Hugging Face Hub fallback for Spaces deployment
LOCAL_DISTILBERT_DIR = Path("models/distilbert_model")
DISTILBERT_SOURCE = (
    str(LOCAL_DISTILBERT_DIR)
    if LOCAL_DISTILBERT_DIR.exists()
    else os.getenv("VERITAS_MODEL_REPO", "models/distilbert_model")
)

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


# ---------------------------------------------------------------------------
# SSRF-Safe URL Fetching
# ---------------------------------------------------------------------------

ALLOWED_SCHEMES = {"http", "https"}
FETCH_TIMEOUT_SEC = 8
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_REDIRECTS = 5


def _is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise ValueError("Only http:// and https:// URLs are allowed.")
    if not parsed.hostname:
        raise ValueError("URL is missing a hostname.")
    host = parsed.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal")):
        raise ValueError("Local or internal URLs are blocked.")
    try:
        addr_info = socket.getaddrinfo(
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError("Could not resolve website hostname.") from exc
    if not addr_info:
        raise ValueError("Could not resolve website hostname.")
    for entry in addr_info:
        ip_clean = entry[4][0].split("%")[0]
        if not _is_public_ip(ip_clean):
            raise ValueError("Private or internal IP addresses are blocked.")
    return url


def fetch_html_safe(url: str) -> str:
    current_url = validate_public_url(url)
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; VeritasStyleAnalyzer/1.0)",
        "Accept": "text/html,application/xhtml+xml",
    }
    session = requests.Session()
    for _ in range(MAX_REDIRECTS + 1):
        resp = session.get(
            current_url,
            headers=headers,
            timeout=FETCH_TIMEOUT_SEC,
            allow_redirects=False,
            stream=True,
        )
        if resp.is_redirect or resp.status_code in {301, 302, 303, 307, 308}:
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise RuntimeError("Invalid redirect response.")
            current_url = validate_public_url(urljoin(current_url, location))
            continue
        if resp.status_code >= 400:
            code = resp.status_code
            resp.close()
            raise RuntimeError(f"Website returned HTTP {code} (paywalled or blocked).")

        chunks = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    raise RuntimeError("Page exceeds 2 MB safety limit.")
                chunks.append(chunk)
        finally:
            resp.close()
        return b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
    raise RuntimeError("Too many redirects.")


# ---------------------------------------------------------------------------
# Load Models
# ---------------------------------------------------------------------------

vec = joblib.load("models/tfidf_vectorizer.joblib")
lr_clf = joblib.load("models/logreg_model.joblib")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_SOURCE)
bert_model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_SOURCE).to(device)
bert_model.eval()


# ---------------------------------------------------------------------------
# Google Fact Check Tools API (ClaimReview)
# ---------------------------------------------------------------------------

def extract_search_query(raw_text: str) -> str:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    first_line = lines[0] if lines else raw_text
    first_sentence = re.split(r"[.!?]", first_line)[0].strip()
    words = first_sentence.split()
    return " ".join(words[:14])


def query_fact_checks(raw_text: str):
    query = extract_search_query(raw_text)
    if not FACTCHECK_API_KEY:
        return None, "API key not configured in environment.", query
    if len(query.split()) < 3:
        return [], None, query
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
        return results, None, query
    except Exception:
        return None, "Fact-check lookup unavailable right now.", query


# ---------------------------------------------------------------------------
# UI Renderers
# ---------------------------------------------------------------------------

def render_factcheck_html(results=None, status_msg: str = None, query: str = "") -> str:
    if results is None and not status_msg:
        return """
        <div style="
            background: rgba(255,255,255,0.02);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 16px;
            padding: 20px 22px;
            color: #71717a;
            font-size: 0.85rem;
            line-height: 1.5;
        ">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#71717a; margin-bottom:8px;">
                Published Fact-Checks
            </div>
            Related Google ClaimReview ratings will appear here after analysis.
        </div>
        """

    query_html = (
        f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.72rem; color:#71717a; margin-bottom:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" '
        f'title="{html.escape(query)}">Query: &ldquo;{html.escape(query)}&rdquo;</div>'
        if query
        else ""
    )

    if status_msg:
        body = f'<div style="color:#a1a1aa; font-size:0.86rem;">{html.escape(status_msg)}</div>'
    elif not results:
        body = (
            '<div style="color:#a1a1aa; font-size:0.86rem; line-height:1.55;">'
            "No matching published fact-checks found. Absence of a ClaimReview does not verify that the article is true."
            "</div>"
        )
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

            claim_txt = html.escape(r["claim"][:170] + ("..." if len(r["claim"]) > 170 else ""))
            pub = html.escape(r["publisher"])
            link = html.escape(r["url"])
            link_html = (
                f'<a href="{link}" target="_blank" rel="noopener" '
                f'style="color:#7dd3fc; text-decoration:none; font-size:0.78rem; font-weight:500;">Read source &rarr;</a>'
                if link
                else ""
            )

            items.append(f"""
            <div style="padding:12px 14px; border-radius:12px; background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.07); margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:6px;">
                    <span style="font-size:0.79rem; font-weight:600; color:#e4e4e7;">{pub}</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; padding:2px 8px; border-radius:6px; background:{badge_bg}; color:{badge_col};">{rating}</span>
                </div>
                <div style="font-size:0.84rem; color:#d4d4d8; line-height:1.5; margin-bottom:6px;">{claim_txt}</div>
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
        padding: 20px 22px;
    ">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#a1a1aa; margin-bottom:6px;">
            Published Fact-Checks (Google ClaimReview)
        </div>
        {query_html}
        {body}
    </div>
    """


def render_word_count(text: str, custom_msg: str = None, custom_color: str = None) -> str:
    if custom_msg:
        color, status = custom_color or "#f59e0b", custom_msg
    else:
        words = len(text.split()) if text and text.strip() else 0
        if words == 0:
            color, status = "#71717a", f"0 / {MIN_WORDS} words minimum"
        elif words < MIN_WORDS:
            color, status = "#f59e0b", f"{words} / {MIN_WORDS} words — need {MIN_WORDS - words} more"
        else:
            color, status = "#10b981", f"{words} words — ready to analyze"
    return f"""
    <div style="font-family:'JetBrains Mono',monospace; font-size:0.76rem; color:{color}; text-align:right; margin-top:-4px; padding:0 4px;">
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
        downloaded = fetch_html_safe(url)
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        if not text:
            return gr.update(), render_word_count("", "No article text extracted (possible paywall).", "#f43f5e")
        meta = trafilatura.extract_metadata(downloaded)
        title = meta.title.strip() if meta and meta.title else ""
        full_text = f"{title}\n\n{text}".strip() if title and not text.startswith(title) else text.strip()
        return full_text, render_word_count(full_text)
    except (ValueError, RuntimeError) as exc:
        return gr.update(), render_word_count("", str(exc), "#f43f5e")
    except Exception:
        return gr.update(), render_word_count("", "Failed to fetch URL. Paste article text directly.", "#f43f5e")


def render_verdict_panel(verdict: str, conf_str: str, subtitle: str, tone: str, p_fake=None) -> str:
    palette = {
        "fake": ("rgba(244, 63, 94, 0.45)", "rgba(244, 63, 94, 0.08)", "#fda4af"),
        "real": ("rgba(16, 185, 129, 0.45)", "rgba(16, 185, 129, 0.08)", "#6ee7b7"),
        "uncertain": ("rgba(245, 158, 11, 0.45)", "rgba(245, 158, 11, 0.08)", "#fcd34d"),
        "neutral": ("rgba(255, 255, 255, 0.09)", "rgba(255, 255, 255, 0.025)", "#a1a1aa"),
    }
    border, bg, accent = palette[tone]

    bars_html = ""
    if p_fake is not None:
        p_real = 1.0 - p_fake
        pf_pct = p_fake * 100
        pr_pct = p_real * 100
        bars_html = f"""
        <div style="margin-top:20px; padding-top:16px; border-top:1px solid rgba(255,255,255,0.08);">
            <div style="margin-bottom:14px;">
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:6px;">
                    <span style="color:#d4d4d8; font-weight:500;">Likely Real</span>
                    <span style="font-family:'JetBrains Mono',monospace; color:#6ee7b7;">{pr_pct:.1f}%</span>
                </div>
                <div style="height:6px; border-radius:99px; background:rgba(255,255,255,0.07); overflow:hidden;">
                    <div style="width:{pr_pct:.1f}%; height:100%; border-radius:99px; background:linear-gradient(90deg,#059669,#34d399); transition:width 0.35s ease;"></div>
                </div>
            </div>
            <div>
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:6px;">
                    <span style="color:#d4d4d8; font-weight:500;">Likely Fake</span>
                    <span style="font-family:'JetBrains Mono',monospace; color:#fda4af;">{pf_pct:.1f}%</span>
                </div>
                <div style="height:6px; border-radius:99px; background:rgba(255,255,255,0.07); overflow:hidden;">
                    <div style="width:{pf_pct:.1f}%; height:100%; border-radius:99px; background:linear-gradient(90deg,#e11d48,#fb7185); transition:width 0.35s ease;"></div>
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
        padding: 24px 24px 20px 24px;
        min-height: 220px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    ">
        <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:{accent};">
                Signal Assessment
            </div>
            <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:10px; gap:12px;">
                <span style="font-family:'Space Grotesk',sans-serif; font-size:1.9rem; font-weight:700; color:#fafafa; letter-spacing:-0.025em;">{verdict}</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:1.15rem; font-weight:600; color:{accent};">{conf_str}</span>
            </div>
            <div style="font-size:0.87rem; color:#a1a1aa; margin-top:6px; line-height:1.55;">{subtitle}</div>
            {bars_html}
        </div>
        <div style="font-size:0.74rem; color:#71717a; margin-top:16px; padding-top:10px; border-top:1px solid rgba(255,255,255,0.05);">
            Style signal, not a fact-check.
        </div>
    </div>
    """


def render_highlights_html(tokens_with_labels) -> str:
    if not tokens_with_labels:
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
            Token-level attribution will appear here after analysis.
        </div>
        """

    spans = []
    for tok, label in tokens_with_labels:
        safe_tok = html.escape(tok)
        if label == "Fake signal":
            spans.append(
                f'<span title="Pushes toward Fake" style="background:rgba(244,63,94,0.18); color:#fecdd3; border-bottom:1.5px dashed #f43f5e; border-radius:4px; padding:1px 3px; margin:0 1px;">{safe_tok}</span>'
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
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#a1a1aa;">
                Token Attribution
            </span>
            <div style="display:flex; gap:16px; font-size:0.75rem; color:#a1a1aa;">
                <span style="border-bottom:1.5px solid #10b981; padding-bottom:1px;">Real signal</span>
                <span style="border-bottom:1.5px dashed #f43f5e; padding-bottom:1px;">Fake signal</span>
            </div>
        </div>
        <div style="font-size:0.93rem; line-height:1.9; max-height:240px; overflow-y:auto; padding-right:6px;">
            {"".join(spans)}
        </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Inference & Explainability
# ---------------------------------------------------------------------------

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
        fc_results, fc_err, fc_query = query_fact_checks(text or "")
        return panel, render_highlights_html([]), render_factcheck_html(fc_results, fc_err, fc_query)

    cleaned = clean_text(text)
    if model_choice == "DistilBERT":
        p_fake, highlights = explain_distilbert(cleaned)
    else:
        p_fake, highlights = explain_lr(cleaned)

    if p_fake >= UNCERTAIN_HIGH:
        panel = render_verdict_panel(
            "Likely Fake",
            f"{p_fake*100:.1f}%",
            "Language patterns align with fabricated or sensationalized articles.",
            "fake",
            p_fake,
        )
    elif p_fake <= UNCERTAIN_LOW:
        panel = render_verdict_panel(
            "Likely Real",
            f"{(1-p_fake)*100:.1f}%",
            "Language patterns align with standard journalistic reporting.",
            "real",
            p_fake,
        )
    else:
        conf = max(p_fake, 1.0 - p_fake)
        panel = render_verdict_panel(
            "Uncertain",
            f"{conf*100:.1f}%",
            "Confidence falls inside the [0.35, 0.65] abstention band.",
            "uncertain",
            p_fake,
        )

    fc_results, fc_err, fc_query = query_fact_checks(text)
    return panel, render_highlights_html(highlights), render_factcheck_html(fc_results, fc_err, fc_query)


def clear_all():
    return (
        "",
        "",
        render_word_count(""),
        render_verdict_panel("Standby", "—", "Paste an article on the left and run analysis.", "neutral"),
        render_highlights_html([]),
        render_factcheck_html(),
    )


# ---------------------------------------------------------------------------
# Theme & Refined Obsidian CSS (Fixes Gradio grey boxes, clipping & stacking)
# ---------------------------------------------------------------------------

DARK_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.zinc,
    neutral_hue=gr.themes.colors.zinc,
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#09090b",
    body_background_fill_dark="#09090b",
    block_background_fill="transparent",
    block_background_fill_dark="transparent",
    block_border_width="0px",
    block_shadow="none",
    input_background_fill="#111114",
    input_background_fill_dark="#111114",
    input_border_color="rgba(255,255,255,0.09)",
    input_border_color_dark="rgba(255,255,255,0.09)",
    input_border_color_focus="rgba(255,255,255,0.28)",
    input_border_color_focus_dark="rgba(255,255,255,0.28)",
    body_text_color="#f4f4f5",
    body_text_color_dark="#f4f4f5",
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap');

:root, .dark {
    --background-fill-primary: #09090b !important;
    --background-fill-secondary: #111114 !important;
    --block-background-fill: transparent !important;
    --input-background-fill: #111114 !important;
    --border-color-primary: rgba(255, 255, 255, 0.09) !important;
}

body, .gradio-container {
    background:
        radial-gradient(circle at 12% 8%, rgba(16, 185, 129, 0.06), transparent 36%),
        radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.06), transparent 38%),
        #09090b !important;
    font-family: 'Inter', sans-serif !important;
    color: #f4f4f5 !important;
}
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 32px 24px 48px 24px !important;
}
footer { display: none !important; }

/* Remove Gradio's default grey block wrappers */
.glass-box, .glass-url, .glass-radio,
.glass-box > .wrap, .glass-url > .wrap, .glass-radio > .wrap,
.glass-box .form, .glass-url .form, .glass-radio .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* Single-line URL bar — fixes text clipping */
.glass-url textarea, .glass-url input {
    background: #111114 !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 12px !important;
    color: #f4f4f5 !important;
    font-size: 0.9rem !important;
    line-height: 1.4 !important;
    height: 44px !important;
    min-height: 44px !important;
    max-height: 44px !important;
    padding: 10px 14px !important;
    overflow: hidden !important;
    resize: none !important;
    box-shadow: none !important;
}

/* Main article textarea */
.glass-box textarea {
    background: #111114 !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 14px !important;
    color: #f4f4f5 !important;
    font-size: 0.94rem !important;
    line-height: 1.65 !important;
    padding: 16px !important;
    box-shadow: none !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
.glass-box textarea::placeholder, .glass-url textarea::placeholder, .glass-url input::placeholder {
    color: #71717a !important;
}
.glass-box textarea:focus, .glass-url textarea:focus, .glass-url input:focus {
    border-color: rgba(255, 255, 255, 0.28) !important;
    box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.06) !important;
    outline: none !important;
}

/* Sleek horizontal segmented toggle (hides orange radio dots) */
.glass-radio .wrap {
    display: inline-flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 4px !important;
    background: #111114 !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    width: fit-content !important;
}
.glass-radio input[type="radio"] {
    display: none !important;
}
.glass-radio label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    padding: 7px 14px !important;
    margin: 0 !important;
    color: #a1a1aa !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    cursor: pointer !important;
    transition: all 0.18s ease !important;
    box-shadow: none !important;
}
.glass-radio label:hover {
    color: #e4e4e7 !important;
}
.glass-radio label.selected {
    background: rgba(255, 255, 255, 0.10) !important;
    border-color: rgba(255, 255, 255, 0.14) !important;
    color: #fafafa !important;
}

/* Primary Analyze button — crisp high-contrast minimal aesthetic */
#btn-analyze {
    background: #f4f4f5 !important;
    border: 1px solid #f4f4f5 !important;
    border-radius: 12px !important;
    color: #09090b !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    height: 44px !important;
    min-height: 44px !important;
    padding: 0 22px !important;
    box-shadow: none !important;
    transition: background 0.15s ease, transform 0.15s ease !important;
}
#btn-analyze:hover {
    background: #ffffff !important;
    transform: translateY(-1px) !important;
}

/* Secondary Fetch & Clear buttons */
#btn-fetch, #btn-clear {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 12px !important;
    color: #d4d4d8 !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    height: 44px !important;
    min-height: 44px !important;
    box-shadow: none !important;
    transition: background 0.18s ease, border-color 0.18s ease !important;
}
#btn-fetch:hover, #btn-clear:hover {
    background: rgba(255, 255, 255, 0.09) !important;
    border-color: rgba(255, 255, 255, 0.22) !important;
    color: #fafafa !important;
}

.url-row, .action-row {
    align-items: center !important;
    gap: 10px !important;
}
"""

with gr.Blocks(title="Veritas — Fake News Style Analyzer", theme=DARK_THEME, css=CUSTOM_CSS) as demo:
    gr.HTML(
        """
        <div style="margin-bottom: 24px; padding-bottom: 18px; border-bottom: 1px solid rgba(255,255,255,0.07);">
            <h1 style="font-family:'Space Grotesk',sans-serif; font-size:2.15rem; font-weight:700; letter-spacing:-0.03em; margin:0; color:#fafafa;">
                Veritas
            </h1>
            <p style="font-size:0.9rem; color:#a1a1aa; margin:6px 0 0 0;">
                Calibrated news writing-style analyzer &amp; live fact-check lookup
            </p>
        </div>
        """
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=7):
            with gr.Row(elem_classes=["url-row"]):
                url_input = gr.Textbox(
                    show_label=False,
                    lines=1,
                    max_lines=1,
                    placeholder="Paste article URL to fetch automatically...",
                    elem_classes=["glass-url"],
                    scale=5,
                )
                fetch_btn = gr.Button("Fetch", elem_id="btn-fetch", scale=1, min_width=90)

            article_input = gr.Textbox(
                show_label=False,
                lines=11,
                placeholder="Or paste a full news article (title + body, minimum 50 words)...",
                elem_classes=["glass-box"],
            )
            word_count_html = gr.HTML(value=render_word_count(""))

            with gr.Row(elem_classes=["action-row"]):
                model_toggle = gr.Radio(
                    choices=["DistilBERT", "TF-IDF + LR"],
                    value="DistilBERT",
                    show_label=False,
                    elem_classes=["glass-radio"],
                    scale=3,
                )
                clear_btn = gr.Button("Clear", elem_id="btn-clear", scale=1, min_width=84)
                analyze_btn = gr.Button("Analyze", elem_id="btn-analyze", scale=2, min_width=130)

        with gr.Column(scale=5):
            verdict_out = gr.HTML(
                value=render_verdict_panel(
                    "Standby",
                    "—",
                    "Paste an article on the left and run analysis.",
                    "neutral",
                )
            )
            factcheck_out = gr.HTML(value=render_factcheck_html())

    highlights_out = gr.HTML(value=render_highlights_html([]))

    fetch_btn.click(fn=fetch_article, inputs=url_input, outputs=[article_input, word_count_html])
    url_input.submit(fn=fetch_article, inputs=url_input, outputs=[article_input, word_count_html])
    article_input.change(fn=render_word_count, inputs=article_input, outputs=word_count_html)
    analyze_btn.click(fn=analyze, inputs=[article_input, model_toggle], outputs=[verdict_out, highlights_out, factcheck_out])
    clear_btn.click(fn=clear_all, inputs=[], outputs=[url_input, article_input, word_count_html, verdict_out, highlights_out, factcheck_out])

if __name__ == "__main__":
    demo.launch()