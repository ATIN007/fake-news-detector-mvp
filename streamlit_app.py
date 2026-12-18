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
from trafilatura.settings import use_config

_TRAF_CONFIG = use_config()
_TRAF_CONFIG.set("DEFAULT", "EXTRACTION_TIMEOUT", "0")
import streamlit as st
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForSequenceClassification

load_dotenv()

st.set_page_config(
    page_title="Veritas — Fake News Style Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _clean_html(raw: str) -> str:
    """Strip leading indentation so Streamlit Markdown never renders HTML as a code block."""
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


FACTCHECK_API_KEY = get_secret("GOOGLE_FACTCHECK_API_KEY", "")
FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

LOCAL_DISTILBERT_DIR = Path("models/distilbert_model")
DISTILBERT_SOURCE = (
    str(LOCAL_DISTILBERT_DIR)
    if LOCAL_DISTILBERT_DIR.exists()
    else get_secret("VERITAS_MODEL_REPO", "atin007/veritas-distilbert")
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
    if any(ch.isspace() for ch in url) or len(url) > 2048:
        raise ValueError("That looks like article text, not a URL. Paste it in the article box below.")
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Please enter a valid web URL (e.g., https://example.com/article).") from exc

    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise ValueError("Only http:// and https:// URLs are allowed.")
    if not parsed.hostname or "." not in parsed.hostname:
        raise ValueError("Please enter a valid article URL.")
    host = parsed.hostname.lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal")):
        raise ValueError("Local or internal URLs are blocked.")
    try:
        addr_info = socket.getaddrinfo(
            host,
            port or (443 if parsed.scheme == "https" else 80),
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
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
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


def fetch_article_text(url: str):
    url = (url or "").strip()
    if not url:
        return None, "Paste an article URL first."
    if any(ch.isspace() for ch in url):
        return None, "That looks like article text, not a URL. Paste it in the article box below."
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    try:
        downloaded = fetch_html_safe(url)
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False, config=_TRAF_CONFIG)
        if not text:
            return None, "No article text extracted (possible paywall)."
        try:
            meta = trafilatura.extract_metadata(downloaded)
            title = meta.title.strip() if meta and meta.title else ""
        except Exception:
            title = ""
        full_text = f"{title}\n\n{text}".strip() if title and not text.startswith(title) else text.strip()
        return full_text, None
    except (ValueError, RuntimeError) as exc:
        return None, str(exc)
    except Exception:
        return None, "Failed to fetch URL. Paste article text directly."


# ---------------------------------------------------------------------------
# Cached Model Loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_lr_models():
    vec = joblib.load("models/tfidf_vectorizer.joblib")
    lr_clf = joblib.load("models/logreg_model.joblib")
    return vec, lr_clf


@st.cache_resource(show_spinner="Loading DistilBERT model...")
def load_distilbert():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_SOURCE)
    model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_SOURCE).to(device)
    model.eval()
    return tokenizer, model, device


# ---------------------------------------------------------------------------
# Fact Check API
# ---------------------------------------------------------------------------

def extract_search_query(raw_text: str) -> str:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    first_line = lines[0] if lines else raw_text
    first_sentence = re.split(r"[.!?]", first_line)[0].strip()
    return " ".join(first_sentence.split()[:14])


def query_fact_checks(raw_text: str):
    query = extract_search_query(raw_text)
    if not FACTCHECK_API_KEY:
        return None, "API key not configured in Streamlit Secrets.", query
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
# Explainability & Inference
# ---------------------------------------------------------------------------

def explain_lr(cleaned: str):
    vec, lr_clf = load_lr_models()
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
    tokenizer, bert_model, device = load_distilbert()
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


# ---------------------------------------------------------------------------
# HTML Card Renderers (Minified so Streamlit NEVER parses as code blocks)
# ---------------------------------------------------------------------------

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
        pf_pct, pr_pct = p_fake * 100, p_real * 100
        bars_html = _clean_html(f"""
        <div style="margin-top:20px; padding-top:16px; border-top:1px solid rgba(255,255,255,0.08);">
            <div style="margin-bottom:14px;">
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:6px;">
                    <span style="color:#d4d4d8; font-weight:500;">Likely Real</span>
                    <span style="font-family:'JetBrains Mono',monospace; color:#6ee7b7;">{pr_pct:.1f}%</span>
                </div>
                <div style="height:6px; border-radius:99px; background:rgba(255,255,255,0.07); overflow:hidden;">
                    <div style="width:{pr_pct:.1f}%; height:100%; border-radius:99px; background:linear-gradient(90deg,#059669,#34d399);"></div>
                </div>
            </div>
            <div>
                <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:6px;">
                    <span style="color:#d4d4d8; font-weight:500;">Likely Fake</span>
                    <span style="font-family:'JetBrains Mono',monospace; color:#fda4af;">{pf_pct:.1f}%</span>
                </div>
                <div style="height:6px; border-radius:99px; background:rgba(255,255,255,0.07); overflow:hidden;">
                    <div style="width:{pf_pct:.1f}%; height:100%; border-radius:99px; background:linear-gradient(90deg,#e11d48,#fb7185);"></div>
                </div>
            </div>
        </div>
        """)

    return _clean_html(f"""
    <div style="background:{bg}; border:1px solid {border}; border-radius:16px; padding:24px 24px 18px 24px; min-height:220px; display:flex; flex-direction:column; justify-content:space-between; margin-bottom:14px;">
        <div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:{accent};">
                Signal Assessment
            </div>
            <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:10px; gap:12px;">
                <span style="font-family:'Space Grotesk',sans-serif; font-size:1.9rem; font-weight:700; color:#fafafa; letter-spacing:-0.025em;">{html.escape(verdict)}</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:1.15rem; font-weight:600; color:{accent};">{html.escape(conf_str)}</span>
            </div>
            <div style="font-size:0.87rem; color:#a1a1aa; margin-top:6px; line-height:1.55;">{html.escape(subtitle)}</div>
            {bars_html}
        </div>
        <div style="font-size:0.74rem; color:#71717a; margin-top:16px; padding-top:10px; border-top:1px solid rgba(255,255,255,0.05);">
            Style signal, not a fact-check.
        </div>
    </div>
    """)


def render_factcheck_html(results=None, status_msg: str = None, query: str = "") -> str:
    if results is None and not status_msg:
        return _clean_html("""
        <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.07); border-radius:16px; padding:20px 22px; color:#71717a; font-size:0.85rem; line-height:1.5;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#71717a; margin-bottom:8px;">
                Published Fact-Checks
            </div>
            Related Google ClaimReview ratings will appear here after analysis.
        </div>
        """)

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
                f'<a href="{link}" target="_blank" rel="noopener" style="color:#7dd3fc; text-decoration:none; font-size:0.78rem; font-weight:500;">Read source &rarr;</a>'
                if link
                else ""
            )
            items.append(_clean_html(f"""
            <div style="padding:12px 14px; border-radius:12px; background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.07); margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:6px;">
                    <span style="font-size:0.79rem; font-weight:600; color:#e4e4e7;">{pub}</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; padding:2px 8px; border-radius:6px; background:{badge_bg}; color:{badge_col};">{rating}</span>
                </div>
                <div style="font-size:0.84rem; color:#d4d4d8; line-height:1.5; margin-bottom:6px;">{claim_txt}</div>
                {link_html}
            </div>
            """))
        body = "".join(items)

    return _clean_html(f"""
    <div style="background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:20px 22px;">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#a1a1aa; margin-bottom:6px;">
            Published Fact-Checks (Google ClaimReview)
        </div>
        {query_html}
        {body}
    </div>
    """)


def render_highlights_html(tokens_with_labels) -> str:
    if not tokens_with_labels:
        return _clean_html("""
        <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.07); border-radius:16px; padding:18px 24px; color:#71717a; font-size:0.86rem; text-align:center; margin-top:8px;">
            Token-level attribution will appear here after analysis.
        </div>
        """)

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

    return _clean_html(f"""
    <div style="background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:20px 24px; margin-top:8px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            <span style="font-family:'JetBrains Mono',monospace; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.12em; color:#a1a1aa;">
                Token Attribution
            </span>
            <div style="display:flex; gap:16px; font-size:0.75rem; color:#a1a1aa;">
                <span style="border-bottom:1.5px solid #10b981; padding-bottom:1px;">Real signal</span>
                <span style="border-bottom:1.5px dashed #f43f5e; padding-bottom:1px;">Fake signal</span>
            </div>
        </div>
        <div style="font-size:0.93rem; line-height:1.9; max-height:260px; overflow-y:auto; padding-right:6px;">
            {"".join(spans)}
        </div>
    </div>
    """)


# ---------------------------------------------------------------------------
# Obsidian Dark CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap');

    header[data-testid="stHeader"], footer, #MainMenu { display: none !important; }
    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(16, 185, 129, 0.06), transparent 36%),
            radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.06), transparent 38%),
            #09090b !important;
        font-family: 'Inter', sans-serif !important;
        color: #f4f4f5 !important;
    }
    .block-container {
        max-width: 1120px !important;
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
    }
    .stTextInput input, .stTextArea textarea {
        background-color: #111114 !important;
        color: #f4f4f5 !important;
        border: 1px solid rgba(255,255,255,0.10) !important;
        border-radius: 12px !important;
        font-size: 0.92rem !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: rgba(255,255,255,0.28) !important;
        box-shadow: 0 0 0 2px rgba(255,255,255,0.06) !important;
    }
    div[data-testid="stButton"] button {
        border-radius: 12px !important;
        height: 42px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease !important;
    }
    div[data-testid="stButton"] button[kind="primary"] {
        background-color: #f4f4f5 !important;
        color: #09090b !important;
        border: 1px solid #f4f4f5 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background-color: #ffffff !important;
    }
    div[data-testid="stButton"] button[kind="secondary"] {
        background-color: rgba(255,255,255,0.04) !important;
        color: #d4d4d8 !important;
        border: 1px solid rgba(255,255,255,0.10) !important;
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover {
        background-color: rgba(255,255,255,0.09) !important;
        border-color: rgba(255,255,255,0.22) !important;
        color: #fafafa !important;
    }
    div[role="radiogroup"] {
        gap: 12px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

if "article_text" not in st.session_state:
    st.session_state.article_text = ""
if "url_text" not in st.session_state:
    st.session_state.url_text = ""
if "fetch_err" not in st.session_state:
    st.session_state.fetch_err = ""
if "verdict_html" not in st.session_state:
    st.session_state.verdict_html = render_verdict_panel(
        "Standby", "—", "Paste an article on the left and run analysis.", "neutral"
    )
if "factcheck_html" not in st.session_state:
    st.session_state.factcheck_html = render_factcheck_html()
if "highlights_html" not in st.session_state:
    st.session_state.highlights_html = render_highlights_html([])


def clear_state():
    st.session_state.article_text = ""
    st.session_state.url_text = ""
    st.session_state.fetch_err = ""
    st.session_state.verdict_html = render_verdict_panel(
        "Standby", "—", "Paste an article on the left and run analysis.", "neutral"
    )
    st.session_state.factcheck_html = render_factcheck_html()
    st.session_state.highlights_html = render_highlights_html([])


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    _clean_html("""
    <div style="margin-bottom:24px; padding-bottom:16px; border-bottom:1px solid rgba(255,255,255,0.07);">
        <h1 style="font-family:'Space Grotesk',sans-serif; font-size:2.15rem; font-weight:700; letter-spacing:-0.03em; margin:0; color:#fafafa;">
            Veritas
        </h1>
        <p style="font-size:0.9rem; color:#a1a1aa; margin:6px 0 0 0;">
            Calibrated news writing-style analyzer &amp; live fact-check lookup
        </p>
    </div>
    """),
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Two-Column Layout
# ---------------------------------------------------------------------------

left_col, right_col = st.columns([7, 5], gap="large")

with left_col:
    u_col, f_col = st.columns([5, 1.3], gap="small")
    with u_col:
        url_val = st.text_input(
            "URL",
            key="url_text",
            label_visibility="collapsed",
            placeholder="Paste article URL to fetch automatically...",
        )
    with f_col:
        if st.button("Fetch", use_container_width=True, type="secondary"):
            fetched, err = fetch_article_text(url_val)
            if err:
                st.session_state.fetch_err = err
            else:
                st.session_state.fetch_err = ""
                st.session_state.article_text = fetched
                st.rerun()

    article_val = st.text_area(
        "Article",
        key="article_text",
        height=290,
        label_visibility="collapsed",
        placeholder="Or paste a full news article (title + body, minimum 50 words)...",
    )

    words = len(article_val.split()) if article_val and article_val.strip() else 0
    if st.session_state.fetch_err:
        wc_color, wc_msg = "#f43f5e", st.session_state.fetch_err
    elif words == 0:
        wc_color, wc_msg = "#71717a", f"0 / {MIN_WORDS} words minimum"
    elif words < MIN_WORDS:
        wc_color, wc_msg = "#f59e0b", f"{words} / {MIN_WORDS} words — need {MIN_WORDS - words} more"
    else:
        wc_color, wc_msg = "#10b981", f"{words} words — ready to analyze"

    st.markdown(
        f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.76rem; color:{wc_color}; text-align:right; margin:-8px 0 12px 0;">{html.escape(wc_msg)}</div>',
        unsafe_allow_html=True,
    )

    m_col, c_col, a_col = st.columns([3.2, 1.2, 1.8], gap="small")
    with m_col:
        model_choice = st.radio(
            "Model",
            options=["DistilBERT", "TF-IDF + LR"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with c_col:
        st.button("Clear", use_container_width=True, type="secondary", on_click=clear_state)
    with a_col:
        run_analyze = st.button("Analyze", use_container_width=True, type="primary")

    if run_analyze:
        st.session_state.fetch_err = ""
        text = article_val or ""
        w_cnt = len(text.split()) if text.strip() else 0
        if w_cnt < MIN_WORDS:
            st.session_state.verdict_html = render_verdict_panel(
                "Too Short",
                f"{w_cnt}/{MIN_WORDS}w",
                f"Paste at least {MIN_WORDS} words for a reliable style analysis.",
                "neutral",
            )
            st.session_state.highlights_html = render_highlights_html([])
            fc_res, fc_err, fc_q = query_fact_checks(text)
            st.session_state.factcheck_html = render_factcheck_html(fc_res, fc_err, fc_q)
        else:
            cleaned = clean_text(text)
            with st.spinner(f"Running {model_choice}..."):
                try:
                    if model_choice == "DistilBERT":
                        p_fake, highlights = explain_distilbert(cleaned)
                    else:
                        p_fake, highlights = explain_lr(cleaned)
                except Exception as exc:
                    st.error(f"Model error ({model_choice}): {exc}. Try switching to TF-IDF + LR.")
                    p_fake, highlights = None, []

            if p_fake is not None:
                if p_fake >= UNCERTAIN_HIGH:
                    st.session_state.verdict_html = render_verdict_panel(
                        "Likely Fake",
                        f"{p_fake*100:.1f}%",
                        "Language patterns align with fabricated or sensationalized articles.",
                        "fake",
                        p_fake,
                    )
                elif p_fake <= UNCERTAIN_LOW:
                    st.session_state.verdict_html = render_verdict_panel(
                        "Likely Real",
                        f"{(1-p_fake)*100:.1f}%",
                        "Language patterns align with standard journalistic reporting.",
                        "real",
                        p_fake,
                    )
                else:
                    conf = max(p_fake, 1.0 - p_fake)
                    st.session_state.verdict_html = render_verdict_panel(
                        "Uncertain",
                        f"{conf*100:.1f}%",
                        "Confidence falls inside the [0.35, 0.65] abstention band.",
                        "uncertain",
                        p_fake,
                    )
                st.session_state.highlights_html = render_highlights_html(highlights)
                fc_res, fc_err, fc_q = query_fact_checks(text)
                st.session_state.factcheck_html = render_factcheck_html(fc_res, fc_err, fc_q)

with right_col:
    st.markdown(st.session_state.verdict_html, unsafe_allow_html=True)
    st.markdown(st.session_state.factcheck_html, unsafe_allow_html=True)

st.markdown(st.session_state.highlights_html, unsafe_allow_html=True)