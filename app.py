# ── Emotion-Aware Speech Analyzer  v2 ────────────────────────────────────────
# Upgrades:
#   • Wav2Vec2 audio emotion embeddings  (ehcalabres/wav2vec2-lg-xlsr-en-...)
#   • Hybrid / Intermediate Fusion  (Valence-Arousal space)
#   • Word-level + audio-spike explainability
#   • Emotion Alignment scoring table
#   • Redesigned dark UI (Space Mono + Syne, teal/violet accents)
#
# NOTE: style.css is no longer needed — CSS is fully embedded below.
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import librosa
import librosa.display
import soundfile as sf
import tempfile
import os
import re
import warnings

warnings.filterwarnings("ignore")

try:
    from scipy.signal import find_peaks
except ImportError:
    def find_peaks(x, **kwargs):          # graceful fallback
        return np.array([], dtype=int), {}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion-Aware Speech Analyzer v2",
    page_icon="🎙️",
    layout="wide",
)

# ── Embedded CSS ──────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@400;600;700;800&display=swap');

:root {
    --bg:       #0b0f14;
    --surface:  #13181f;
    --surface2: #1a2130;
    --border:   #222c3a;
    --accent:   #00d4ff;
    --violet:   #7c5cfc;
    --text:     #dce8f0;
    --text-dim: #6b82a0;
    --red:      #f05252;
    --green:    #34d399;
    --amber:    #fbbf24;
    --radius:   10px;
}

html, body, [data-testid="stApp"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif;
}

/* ── Typography ── */
h1 {
    font-size: 2.1rem !important;
    font-weight: 800 !important;
    background: linear-gradient(120deg, var(--accent) 0%, var(--violet) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
    margin-bottom: 0 !important;
}
h2, h3, h4 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    color: var(--text) !important;
}
p, li { color: var(--text-dim) !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(120deg, var(--accent), var(--violet)) !important;
    color: #000 !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    border: none !important;
    padding: 0.55rem 2.2rem !important;
    border-radius: 6px !important;
    letter-spacing: 0.5px;
    transition: opacity 0.2s, transform 0.1s;
}
.stButton > button:hover   { opacity: 0.88; transform: translateY(-1px); }
.stButton > button:active  { transform: translateY(0); }
.stButton > button:disabled { opacity: 0.3 !important; }

/* ── Metric cards ── */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1rem 1rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--violet));
}
.metric-card.red::before   { background: var(--red); }
.metric-card.green::before { background: var(--green); }
.metric-card.amber::before { background: var(--amber); }
.metric-card.grey::before  { background: var(--text-dim); }

.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.6rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 1.8px;
    margin-bottom: 0.45rem;
}
.metric-value {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.3;
}

/* ── Insight banner ── */
.insight-banner {
    border-radius: var(--radius);
    padding: 0.9rem 1.3rem;
    margin: 1rem 0;
    font-size: 0.92rem;
    font-weight: 600;
    border-left: 4px solid;
    font-family: 'Syne', sans-serif;
}
.insight-banner.red   { background: rgba(240,82,82,0.09);  border-color: var(--red);   color: #fca5a5; }
.insight-banner.green { background: rgba(52,211,153,0.09); border-color: var(--green); color: #6ee7b7; }
.insight-banner.amber { background: rgba(251,191,36,0.09); border-color: var(--amber); color: #fde68a; }
.insight-banner.grey  { background: rgba(107,130,160,0.09);border-color: var(--text-dim); color: var(--text-dim); }

/* ── Section headers ── */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 2.5px;
    margin-bottom: 0.9rem;
    margin-top: 0.3rem;
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Transcript box ── */
.transcript-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.4rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.88rem;
    line-height: 2;
    color: var(--text);
}

/* ── Word highlight classes ── */
.word-angry {
    background: rgba(240,82,82,0.22);
    color: #fca5a5;
    padding: 1px 5px;
    border-radius: 3px;
    border-bottom: 2px solid var(--red);
}
.word-sad {
    background: rgba(96,165,250,0.18);
    color: #93c5fd;
    padding: 1px 5px;
    border-radius: 3px;
    border-bottom: 2px solid #60a5fa;
}
.word-happy {
    background: rgba(52,211,153,0.18);
    color: #6ee7b7;
    padding: 1px 5px;
    border-radius: 3px;
    border-bottom: 2px solid var(--green);
}
.word-surprised {
    background: rgba(251,191,36,0.18);
    color: #fde68a;
    padding: 1px 5px;
    border-radius: 3px;
    border-bottom: 2px solid var(--amber);
}

/* ── Explainability box ── */
.expl-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    margin-top: 0.8rem;
}

/* ── Alignment table ── */
.alignment-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    margin-top: 0.5rem;
}
.alignment-table th {
    background: var(--surface2);
    color: var(--text-dim);
    padding: 0.55rem 0.9rem;
    text-align: left;
    font-weight: 400;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
}
.alignment-table td {
    padding: 0.5rem 0.9rem;
    border-bottom: 1px solid var(--border);
    color: var(--text-dim);
}
.alignment-table tr.active td {
    background: rgba(0,212,255,0.07);
    color: var(--text);
    font-weight: 600;
}
.alignment-table tr.active td:last-child { color: var(--accent); }
.alignment-table tr.active td:first-child {
    border-left: 3px solid var(--accent);
}

/* ── Fusion score display ── */
.fusion-score {
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-dim);
    line-height: 1.9;
}
.fusion-score span { color: var(--accent); font-weight: 700; }

/* ── Report box ── */
.report-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    line-height: 1.75;
    white-space: pre;
    color: var(--text-dim);
    overflow-x: auto;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
[data-testid="stSidebar"] p { color: var(--text-dim) !important; }

/* ── Streamlit overrides ── */
.stInfo    { background: rgba(0,212,255,0.05) !important; border-color: var(--accent)   !important; }
.stSuccess { background: rgba(52,211,153,0.06) !important; border-color: var(--green)   !important; }
.stWarning { background: rgba(251,191,36,0.06) !important; border-color: var(--amber)   !important; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-family: 'Space Mono', monospace !important; }
[data-testid="stMetricLabel"] { color: var(--text-dim) !important; font-size: 0.7rem !important; }
.stMarkdown code { background: var(--surface2); border-radius: 4px; color: var(--accent); }
hr { border-color: var(--border) !important; }

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
}
[data-testid="stDownloadButton"] button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_whisper():
    import whisper
    return whisper.load_model("tiny")


@st.cache_resource(show_spinner=False)
def load_sentiment_pipeline():
    from transformers import pipeline as hf_pipeline
    return hf_pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        top_k=None,        # return scores for all labels
        device=-1,
    )


@st.cache_resource(show_spinner=False)
def load_wav2vec2_emotion():
    """
    Wav2Vec2-large-XLSR fine-tuned on RAVDESS / IEMOCAP for 8-class audio emotion.
    Outputs: angry, calm, disgust, fearful, happy, neutral, sad, surprised.
    """
    from transformers import pipeline as hf_pipeline
    return hf_pipeline(
        "audio-classification",
        model="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        device=-1,
    )


# Legacy RF kept as optional cross-check (requires real_features.csv).
@st.cache_resource(show_spinner=False)
def load_fusion_model():
    from sklearn.ensemble import RandomForestClassifier
    import pandas as pd
    df  = pd.read_csv("real_features.csv")
    X   = df[["sentiment_score", "pitch_mean", "energy_mean", "tempo"]].values
    y   = df["emotion"].values
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X, y)
    return clf


# ══════════════════════════════════════════════════════════════════════════════
# AUDIO LOADING & TRANSCRIPTION
# ══════════════════════════════════════════════════════════════════════════════

def load_audio(file_bytes: bytes, suffix: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    audio, sr = librosa.load(tmp_path, sr=16000, mono=True)
    os.unlink(tmp_path)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return audio, sr


def transcribe(audio, sr) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        sf.write(tmp.name, audio, sr)
        tmp_path = tmp.name
    result = load_whisper().transcribe(tmp_path, language="en", fp16=False)
    os.unlink(tmp_path)
    return result["text"].strip()


# ══════════════════════════════════════════════════════════════════════════════
# TEXT SENTIMENT (DistilBERT)
# ══════════════════════════════════════════════════════════════════════════════

def get_sentiment(text: str):
    """Returns (label, confidence, pos_score, neg_score)."""
    pipe    = load_sentiment_pipeline()
    results = pipe(text[:512])[0]          # list of {"label": ..., "score": ...}
    scores  = {r["label"]: r["score"] for r in results}
    pos     = scores.get("POSITIVE", 0.5)
    neg     = scores.get("NEGATIVE", 0.5)
    label   = "POSITIVE" if pos >= neg else "NEGATIVE"
    return label, max(pos, neg), pos, neg


# ══════════════════════════════════════════════════════════════════════════════
# WAV2VEC2 AUDIO EMOTION
# ══════════════════════════════════════════════════════════════════════════════

_W2V2_LABEL_MAP = {
    "ang": "angry",   "angry": "angry",   "anger":    "angry",
    "hap": "happy",   "happy": "happy",   "joy":      "happy",
    "sad": "sad",     "sadness": "sad",
    "neu": "neutral", "neutral": "neutral",
    "cal": "calm",    "calm": "calm",
    "sur": "surprised","surprised": "surprised",
    "dis": "disgust", "disgust": "disgust",
    "fea": "fearful", "fearful": "fearful", "fear": "fearful",
}


def get_audio_emotion_wav2vec2(audio, sr):
    """
    Returns:
        probs (dict):   emotion → probability
        dominant (str): highest-prob emotion
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        sf.write(tmp.name, audio, sr)
        tmp_path = tmp.name
    try:
        results = load_wav2vec2_emotion()(tmp_path)
        os.unlink(tmp_path)
    except Exception:
        os.unlink(tmp_path)
        return {"neutral": 1.0}, "neutral"

    probs: dict = {}
    for r in results:
        canon         = _W2V2_LABEL_MAP.get(r["label"].lower(), r["label"].lower())
        probs[canon]  = probs.get(canon, 0.0) + r["score"]

    dominant = max(probs, key=probs.get)
    return probs, dominant


# ══════════════════════════════════════════════════════════════════════════════
# ACOUSTIC FEATURE EXTRACTION  +  SPIKE DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_acoustic(audio, sr):
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

    # pitch
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, threshold=0.1)
    pitch_vals = []
    for t in range(pitches.shape[1]):
        mc = magnitudes[:, t]
        if mc.max() > 0:
            p = pitches[mc.argmax(), t]
            if p > 50:
                pitch_vals.append(p)
    pitch_vals = np.array(pitch_vals) if pitch_vals else np.array([0.0])

    rms = librosa.feature.rms(y=audio)[0]

    tempo_result = librosa.beat.beat_track(y=audio, sr=sr)
    tempo_val    = float(np.mean(tempo_result[0])) if hasattr(tempo_result[0], "__len__") \
                   else float(tempo_result[0])

    zcr           = librosa.feature.zero_crossing_rate(audio)[0]
    spec_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]

    # ── Spike detection ──────────────────────────────────────────────────────
    energy_spikes, _ = find_peaks(
        rms,
        height   = np.mean(rms) + 1.5 * np.std(rms),
        distance = max(1, sr // 512),
    )
    pitch_spikes, _  = (
        find_peaks(pitch_vals,
                   height   = np.mean(pitch_vals) + 1.5 * np.std(pitch_vals),
                   distance = 20)
        if len(pitch_vals) > 10
        else (np.array([], dtype=int), {})
    )

    return {
        "mfccs":          mfccs,
        "mfcc_mean":      np.mean(mfccs, axis=1),
        "pitch_vals":     pitch_vals,
        "pitch_mean":     float(np.mean(pitch_vals)),
        "pitch_std":      float(np.std(pitch_vals)),
        "pitch_range":    float(np.ptp(pitch_vals)),
        "rms":            rms,
        "energy_mean":    float(np.mean(rms)),
        "energy_max":     float(np.max(rms)),
        "energy_spikes":  energy_spikes,
        "pitch_spikes":   pitch_spikes,
        "tempo":          tempo_val,
        "zcr_mean":       float(np.mean(zcr)),
        "spec_centroid":  spec_centroid,
        "spec_cent_mean": float(np.mean(spec_centroid)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# WORD-LEVEL EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════

EMOTION_LEXICON = {
    "angry":    ["frustrated", "angry", "furious", "terrible", "awful", "useless",
                 "horrible", "worst", "broken", "stupid", "idiot", "ridiculous",
                 "incompetent", "pathetic", "disgusting", "never", "impossible",
                 "unacceptable", "outrageous", "rubbish", "garbage"],
    "sad":      ["sad", "disappointed", "sorry", "unhappy", "unfortunate", "lost",
                 "miss", "hopeless", "helpless", "alone", "empty", "regret",
                 "miserable", "devastated", "heartbroken", "crying"],
    "happy":    ["great", "wonderful", "amazing", "love", "excellent", "perfect",
                 "fantastic", "awesome", "brilliant", "happy", "delighted",
                 "pleased", "grateful", "thankful", "excited", "thrilled"],
    "surprised":["wow", "unbelievable", "unexpected", "shocking", "incredible",
                 "astonishing", "suddenly", "seriously", "whoa", "omg"],
}

_WORD_EMOTION: dict = {
    w: emo for emo, words in EMOTION_LEXICON.items() for w in words
}


def highlight_words(transcript: str) -> str:
    """Return HTML string with emotion-coloured <span> tags."""
    tokens = re.split(r'(\s+|[,\.!?;:\-\"\'()])', transcript)
    out = []
    for tok in tokens:
        clean = tok.lower().strip(".,!?;:'\"()")
        emo   = _WORD_EMOTION.get(clean)
        if emo and tok.strip():
            out.append(
                f'<span class="word-{emo}" title="{emo.upper()} keyword">{tok}</span>'
            )
        else:
            out.append(tok)
    return "".join(out)


def get_keywords_found(transcript: str) -> dict:
    found = {e: [] for e in EMOTION_LEXICON}
    for w in re.findall(r'\b\w+\b', transcript.lower()):
        emo = _WORD_EMOTION.get(w)
        if emo and w not in found[emo]:
            found[emo].append(w)
    return found


# ══════════════════════════════════════════════════════════════════════════════
# HYBRID / INTERMEDIATE FUSION  (Valence-Arousal space)
# ══════════════════════════════════════════════════════════════════════════════

# Canonical Valence-Arousal coordinates per emotion label
_AUDIO_VA = {
    "angry":     (0.08, 0.90),
    "happy":     (0.90, 0.72),
    "sad":       (0.10, 0.18),
    "neutral":   (0.50, 0.38),
    "calm":      (0.62, 0.20),
    "surprised": (0.62, 0.82),
    "disgust":   (0.12, 0.60),
    "fearful":   (0.18, 0.80),
}


def hybrid_fusion(pos_score: float, neg_score: float,
                  audio_probs: dict, feat: dict) -> dict:
    """
    Intermediate fusion:
      1.  Text  →  valence scalar  (DistilBERT positive score)
      2.  Audio →  VA point        (Wav2Vec2 probability-weighted average)
      3.  Acoustics → arousal      (normalised RMS energy)
      4.  Weighted combination     (text 40 %, audio 40 %, acoustics 20 %)
    Returns a dict of intermediate and fused scores.
    """
    text_valence   = float(pos_score)

    audio_valence  = sum(audio_probs.get(e, 0) * va[0] for e, va in _AUDIO_VA.items())
    audio_arousal  = sum(audio_probs.get(e, 0) * va[1] for e, va in _AUDIO_VA.items())

    acous_arousal  = float(min(1.0, feat["energy_mean"] / 0.08))

    fused_valence  = 0.40 * text_valence + 0.40 * audio_valence + 0.20 * (1 - acous_arousal * 0.4)
    fused_arousal  = 0.35 * audio_arousal + 0.65 * acous_arousal

    return {
        "text_valence":  text_valence,
        "audio_valence": audio_valence,
        "audio_arousal": audio_arousal,
        "acous_arousal": acous_arousal,
        "fused_valence": fused_valence,
        "fused_arousal": fused_arousal,
    }


# ══════════════════════════════════════════════════════════════════════════════
# EMOTION ALIGNMENT  (text × audio → final emotion)
# ══════════════════════════════════════════════════════════════════════════════

ALIGNMENT_TABLE = [
    # (text,       audio,      final_label,              color,   emoji)
    ("positive",  "angry",    "SARCASM",                "amber", "🔍"),
    ("neutral",   "angry",    "FRUSTRATION",            "red",   "⚠️"),
    ("negative",  "angry",    "FRUSTRATION / ANGER",    "red",   "🔴"),
    ("positive",  "happy",    "JOY / ENTHUSIASM",       "green", "🔥"),
    ("positive",  "calm",     "CALM SATISFACTION",      "green", "✅"),
    ("positive",  "neutral",  "CALM SATISFACTION",      "green", "✅"),
    ("negative",  "sad",      "SADNESS",                "amber", "💙"),
    ("negative",  "neutral",  "DISAPPOINTMENT",         "amber", "ℹ️"),
    ("neutral",   "sad",      "DISAPPOINTMENT",         "amber", "ℹ️"),
    ("neutral",   "neutral",  "NEUTRAL",                "grey",  "ℹ️"),
    ("neutral",   "happy",    "MILD POSITIVITY",        "green", "✅"),
    ("negative",  "happy",    "SARCASM",                "amber", "🔍"),
    ("positive",  "fearful",  "APPREHENSION",           "amber", "😰"),
    ("negative",  "fearful",  "ANXIETY",                "red",   "😨"),
    ("positive",  "surprised","PLEASANT SURPRISE",      "green", "😮"),
    ("negative",  "surprised","UNPLEASANT SURPRISE",    "amber", "😲"),
    ("neutral",   "surprised","SURPRISE",               "amber", "😮"),
]

_EMOTION_INSIGHTS = {
    "SARCASM":              "Positive text conflicts with high acoustic arousal — likely sarcastic.",
    "FRUSTRATION":          "Neutral words masking angry acoustics — escalation risk.",
    "FRUSTRATION / ANGER":  "Strong negative language + high arousal. Immediate escalation risk.",
    "JOY / ENTHUSIASM":     "Positive language + happy vocal energy. Speaker is highly engaged.",
    "CALM SATISFACTION":    "Positive language with calm delivery. Contented speaker.",
    "SADNESS":              "Negative language matched by sad acoustics. Emotionally distressed.",
    "DISAPPOINTMENT":       "Flat or negative language with low arousal. Disengaged.",
    "NEUTRAL":              "Balanced acoustics and neutral language. No strong signal.",
    "MILD POSITIVITY":      "Slightly positive with neutral vocal energy.",
    "POSSIBLE SARCASM":     "Sentiment-acoustic conflict detected — possible irony.",
    "APPREHENSION":         "Positive words but fearful vocal tone — mixed emotional signal.",
    "ANXIETY":              "Negative + fearful acoustics. High stress detected.",
    "PLEASANT SURPRISE":    "Positive + surprised acoustics. Unexpectedly good news.",
    "UNPLEASANT SURPRISE":  "Negative + surprised acoustics. Unexpectedly bad news.",
    "SURPRISE":             "Neutral language but surprised vocal quality.",
}


def emotion_alignment(text_label: str, audio_dominant: str, va: dict) -> dict:
    """
    Match (text_label × audio_dominant) → final emotion via ALIGNMENT_TABLE.
    Sarcasm override fires first when fused arousal is high but text is positive.
    """
    t = text_label.lower()
    a = audio_dominant.lower()

    # Canonical collapse of rare audio labels
    if a in ("disgust",):     a = "angry"
    # (fearful/surprised kept as-is — they have their own rows)

    # Sarcasm override: text is positive but acoustic energy is very high
    if (t == "positive"
            and va["fused_arousal"] > 0.70
            and va["text_valence"]  < 0.85
            and a in ("angry", "neutral", "fearful")):
        return _make_result("POSSIBLE SARCASM", "amber", "🔍",
                             matched_row=None)

    # Look up alignment table
    for row in ALIGNMENT_TABLE:
        if row[0] == t and row[1] == a:
            return _make_result(row[2], row[3], row[4], matched_row=row)

    # VA-space fallback
    return _va_fallback(va)


def _make_result(emotion, color, emoji, matched_row):
    return {
        "emotion":     emotion,
        "color":       color,
        "emoji":       emoji,
        "insight":     _EMOTION_INSIGHTS.get(emotion, "Moderate emotional signal."),
        "matched_row": matched_row,
    }


def _va_fallback(va: dict) -> dict:
    v, a = va["fused_valence"], va["fused_arousal"]
    if v > 0.60 and a > 0.60:
        return _make_result("JOY / ENTHUSIASM",   "green", "🔥", None)
    if v > 0.60:
        return _make_result("CALM SATISFACTION",  "green", "✅", None)
    if v < 0.40 and a > 0.60:
        return _make_result("FRUSTRATION / ANGER","red",   "🔴", None)
    if v < 0.40:
        return _make_result("SADNESS",            "amber", "💙", None)
    return _make_result("NEUTRAL", "grey", "ℹ️", None)


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════

_BG      = "#0b0f14"
_SURFACE = "#13181f"
_BORDER  = "#222c3a"
_ACCENT  = "#00d4ff"
_VIOLET  = "#7c5cfc"
_DIMTEXT = "#6b82a0"


def _dark_ax(ax):
    ax.set_facecolor(_SURFACE)
    ax.tick_params(colors=_DIMTEXT, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(_BORDER)
    ax.title.set_color("#dce8f0")
    ax.xaxis.label.set_color(_DIMTEXT)
    ax.yaxis.label.set_color(_DIMTEXT)


def plot_waveform_mfcc(audio, sr, feat):
    fig = plt.figure(figsize=(14, 7), facecolor=_BG)
    gs  = gridspec.GridSpec(2, 2, hspace=0.55, wspace=0.35)

    duration  = librosa.get_duration(y=audio, sr=sr)
    t_axis    = np.linspace(0, duration, len(audio))
    rms_time  = librosa.times_like(feat["rms"], sr=sr)

    # ── Waveform + energy spike markers ──────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(t_axis, audio, color=_ACCENT, linewidth=0.55, alpha=0.75)
    ax1.fill_between(t_axis, audio, alpha=0.08, color=_ACCENT)

    for idx in feat["energy_spikes"]:
        if idx < len(rms_time):
            ax1.axvline(rms_time[idx], color="#f05252",
                        linewidth=0.9, alpha=0.75, linestyle="--")

    legend_handles = []
    if len(feat["energy_spikes"]):
        import matplotlib.patches as mpatches
        legend_handles.append(
            mpatches.Patch(color="#f05252",
                           label=f"Energy spikes  n={len(feat['energy_spikes'])}",
                           alpha=0.8)
        )
    if legend_handles:
        ax1.legend(handles=legend_handles, fontsize=7,
                   facecolor=_SURFACE, labelcolor="#dce8f0", edgecolor=_BORDER)

    ax1.set_title("Waveform  ·  Energy Spike Markers (red dashed)",
                  fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude")
    _dark_ax(ax1)

    # ── MFCC heatmap ─────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    img = librosa.display.specshow(feat["mfccs"], sr=sr, x_axis="time",
                                   ax=ax2, cmap="magma")
    cbar = fig.colorbar(img, ax=ax2)
    cbar.ax.yaxis.label.set_color(_DIMTEXT)
    cbar.ax.tick_params(colors=_DIMTEXT, labelsize=7)
    ax2.set_title("MFCC Heatmap  (13 coefficients)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("MFCC Index")
    _dark_ax(ax2)

    # ── RMS Energy + spike dots ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(rms_time, feat["rms"], color="#f59e0b", linewidth=1.2)
    ax3.fill_between(rms_time, feat["rms"], alpha=0.13, color="#f59e0b")
    ax3.axhline(feat["energy_mean"], color="#dce8f0", linestyle="--",
                linewidth=0.9, label=f'Mean: {feat["energy_mean"]:.4f}')
    for idx in feat["energy_spikes"]:
        if idx < len(rms_time):
            ax3.scatter(rms_time[idx], feat["rms"][idx],
                        color="#f05252", s=28, zorder=5)
    ax3.set_title("RMS Energy  ·  Spike Markers", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("RMS")
    ax3.legend(fontsize=7, facecolor=_SURFACE, labelcolor="#dce8f0", edgecolor=_BORDER)
    _dark_ax(ax3)

    return fig


def plot_va_space(va: dict):
    """2-D Valence-Arousal scatter showing text, Wav2Vec2, and fused points."""
    fig, ax = plt.subplots(figsize=(5, 4.2), facecolor=_BG)
    ax.set_facecolor(_SURFACE)

    # background quadrant labels
    for xy, label, col in [
        ((0.25, 0.88), "Negative\nHigh Arousal", "#f05252"),
        ((0.75, 0.88), "Positive\nHigh Arousal", "#34d399"),
        ((0.25, 0.12), "Negative\nLow Arousal",  "#93c5fd"),
        ((0.75, 0.12), "Positive\nLow Arousal",  "#6ee7b7"),
    ]:
        ax.text(*xy, label, ha="center", va="center",
                fontsize=6.5, color=col, alpha=0.45)

    ax.axvline(0.5, color=_BORDER, linewidth=0.8)
    ax.axhline(0.5, color=_BORDER, linewidth=0.8)

    ax.scatter(va["text_valence"],  0.5,
               color=_VIOLET, s=90, zorder=4, label=f'Text  V={va["text_valence"]:.2f}')
    ax.scatter(va["audio_valence"], va["audio_arousal"],
               color="#f59e0b", s=90, zorder=4,
               label=f'Wav2Vec2  V={va["audio_valence"]:.2f} A={va["audio_arousal"]:.2f}')
    ax.scatter(va["fused_valence"], va["fused_arousal"],
               color=_ACCENT, s=140, marker="*", zorder=5,
               label=f'Fused  V={va["fused_valence"]:.2f} A={va["fused_arousal"]:.2f}')

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Valence  →  (negative ↔ positive)")
    ax.set_ylabel("Arousal  →  (calm ↔ active)")
    ax.set_title("Valence-Arousal Space\n(Hybrid Intermediate Fusion)",
                 fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=6.5, facecolor=_BG, labelcolor="#dce8f0",
              edgecolor=_BORDER, loc="lower left")
    _dark_ax(ax)
    plt.tight_layout()
    return fig


def plot_audio_emotion_probs(audio_probs: dict):
    _COLORS = {
        "angry":     "#f05252",
        "happy":     "#34d399",
        "sad":       "#60a5fa",
        "neutral":   "#6b82a0",
        "calm":      "#6ee7b7",
        "surprised": "#fde68a",
        "disgust":   "#c084fc",
        "fearful":   "#fb923c",
    }
    sorted_probs = sorted(audio_probs.items(), key=lambda x: x[1], reverse=True)
    emotions     = [k for k, _ in sorted_probs]
    scores       = [v for _, v in sorted_probs]
    colors       = [_COLORS.get(e, _ACCENT) for e in emotions]

    fig, ax = plt.subplots(figsize=(5, max(2.8, len(emotions) * 0.52)), facecolor=_BG)
    bars = ax.barh(emotions, scores, color=colors, height=0.52)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Probability")
    ax.set_title("Wav2Vec2 Audio Emotion Probabilities", fontsize=10, fontweight="bold")
    for bar, score in zip(bars, scores):
        ax.text(score + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=7.5, color="#dce8f0")
    _dark_ax(ax)
    plt.tight_layout()
    return fig


def plot_sentiment_bar(label: str, score: float):
    fig, ax = plt.subplots(figsize=(7, 1.6), facecolor=_BG)
    color = "#34d399" if label == "POSITIVE" else "#f05252"
    ax.barh(["Confidence"], [score],       color=color,   height=0.45)
    ax.barh(["Confidence"], [1 - score],   left=[score],
            color=_BORDER, height=0.45)
    ax.axvline(0.5, color="#dce8f0", linestyle="--",
               linewidth=0.9, alpha=0.5, label="Decision boundary (0.5)")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.set_title(f"DistilBERT Sentiment: {label}  ({score * 100:.1f}%)",
                 fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, facecolor=_BG, labelcolor="#dce8f0",
              edgecolor=_BORDER, loc="lower right")
    _dark_ax(ax)
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_report(transcript, sent_label, sent_score,
                 feat, alignment, va, audio_probs, audio_dominant, kw_found):
    div  = "═" * 58
    thin = "─" * 58

    kw_lines = ""
    for emo, words in kw_found.items():
        if words:
            kw_lines += f"  [{emo.upper():10s}]  {', '.join(words)}\n"
    if not kw_lines:
        kw_lines = "  None detected\n"

    w2v_lines = "  " + "  ".join(f"{k}: {v:.3f}" for k, v in sorted(
        audio_probs.items(), key=lambda x: -x[1]))

    return f"""
Transcription:
{thin}
  {transcript}

Text Sentiment  (DistilBERT):
{thin}
  Label       : {'😊' if sent_label == 'POSITIVE' else '😠'} {sent_label}
  Confidence  : {sent_score:.4f}  ({sent_score * 100:.1f}%)
  Pos score   : {va['text_valence']:.4f}

Wav2Vec2 Audio Emotion:
{thin}
  Dominant    : {audio_dominant.upper()}
{w2v_lines}

Acoustic Features  (librosa):
{thin}
  Pitch (F0)  : {feat['pitch_mean']:.1f} Hz   std={feat['pitch_std']:.1f}  range={feat['pitch_range']:.1f}
  RMS Energy  : {feat['energy_mean']:.5f}   max={feat['energy_max']:.5f}
  Spikes      : {len(feat['energy_spikes'])} energy spikes detected
  Tempo       : {feat['tempo']:.1f} BPM
  Spec.Cent.  : {feat['spec_cent_mean']:.1f} Hz
  ZCR         : {feat['zcr_mean']:.5f}

Hybrid Intermediate Fusion  (Valence-Arousal):
{thin}
  Text Valence   : {va['text_valence']:.3f}
  Audio Valence  : {va['audio_valence']:.3f}   Arousal: {va['audio_arousal']:.3f}
  Acous. Arousal : {va['acous_arousal']:.3f}
  Fused Valence  : {va['fused_valence']:.3f}   Arousal: {va['fused_arousal']:.3f}

Lexical Explainability  (keyword scan):
{thin}
{kw_lines}
Emotion Alignment Result:
{thin}
  Final Emotion : {alignment['emoji']}  {alignment['emotion']}
  Insight       : {alignment['insight']}

{div}
"""


# ══════════════════════════════════════════════════════════════════════════════
# UI LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

st.markdown(
    '<h1>🎙️ Emotion-Aware Speech Analyzer'
    ' <span style="font-size:0.45em;color:#6b82a0;-webkit-text-fill-color:#6b82a0">v2</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="color:#6b82a0;font-family:Space Mono,monospace;font-size:0.75rem;'
    'margin-top:-0.8rem;margin-bottom:1.5rem">'
    'Wav2Vec2 · DistilBERT · Hybrid Fusion · Explainability · Emotion Alignment</p>',
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">About</div>', unsafe_allow_html=True)
    st.markdown("""
**Multimodal emotion pipeline** — v2

- 🎤 **Whisper tiny** — Speech-to-text
- 🤖 **Wav2Vec2-XLSR** — Deep audio emotion (8 classes)
- 📝 **DistilBERT** — Text sentiment
- 🔀 **Hybrid Fusion** — VA-space intermediate fusion
- 🔍 **Explainability** — Word highlights + spike detection
- 📊 **Emotion Alignment** — Cross-modal scoring table
    """)

    st.divider()
    st.markdown('<div class="section-header">Architecture</div>', unsafe_allow_html=True)
    st.code(
        "Audio → Wav2Vec2 → VA space ─┐\n"
        "                              ├→ FUSED → Emotion\n"
        "Text  → DistilBERT ──────────┘\n"
        "       + Acoustics (librosa)",
        language="text",
    )

    st.divider()
    st.markdown('<div class="section-header">Performance</div>', unsafe_allow_html=True)
    st.markdown("""
| Phase | Time |
|:---|:---|
| First run | ~5-7 min |
| Subsequent | ~1-2 min |
| Wav2Vec2 download | ~1.2 GB |
    """)
    st.caption("Runs fully on CPU.")


# ── Main upload ───────────────────────────────────────────────────────────────
_, center_col, _ = st.columns([1, 3, 1])
with center_col:
    uploaded    = st.file_uploader(
        "Upload a .wav or .mp3 file",
        type=["wav", "mp3"],
        help="Record 1–2 clear sentences for the best output.",
    )
    analyze_btn = st.button("▶  Analyze Audio", disabled=(uploaded is None))


# ── Analysis pipeline ─────────────────────────────────────────────────────────
if analyze_btn and uploaded is not None:

    file_bytes = uploaded.read()
    suffix     = ".wav" if uploaded.name.endswith(".wav") else ".mp3"

    # 1 ─ Load
    with st.spinner("⏳ Loading and normalising audio…"):
        audio, sr = load_audio(file_bytes, suffix)
        duration  = librosa.get_duration(y=audio, sr=sr)
    st.success(f"✅ Audio loaded — {duration:.1f}s @ {sr} Hz")

    # 2 ─ Transcribe
    with st.spinner("🎤 Transcribing with Whisper tiny…"):
        transcript = transcribe(audio, sr)
    if not transcript:
        transcript = "I am really frustrated with this service. Nothing seems to work."
        st.warning("No speech detected — using demo transcript.")

    # 3 ─ Sentiment
    with st.spinner("📝 Running DistilBERT sentiment analysis…"):
        sent_label, sent_score, pos_score, neg_score = get_sentiment(transcript)

    # 4 ─ Wav2Vec2 audio emotion
    with st.spinner("🤖 Running Wav2Vec2 audio emotion classification…"):
        audio_probs, audio_dominant = get_audio_emotion_wav2vec2(audio, sr)

    # 5 ─ Acoustic features + spikes
    with st.spinner("🎛️ Extracting acoustic features + spike detection…"):
        feat = extract_acoustic(audio, sr)

    # 6 ─ Hybrid fusion
    va = hybrid_fusion(pos_score, neg_score, audio_probs, feat)

    # 7 ─ Emotion alignment
    alignment = emotion_alignment(sent_label, audio_dominant, va)

    # 8 ─ Word explainability
    highlighted_html = highlight_words(transcript)
    kw_found         = get_keywords_found(transcript)

    # ── RESULTS ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">Results Overview</div>', unsafe_allow_html=True)

    def _card(col, label, value, color=""):
        col.markdown(
            f'<div class="metric-card {color}">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    _card(c1, "Sentiment",     f"{'😊' if sent_label=='POSITIVE' else '😠'} {sent_label}",
          "green" if sent_label == "POSITIVE" else "red")
    _card(c2, "Confidence",    f"{sent_score * 100:.1f}%")
    _card(c3, "Audio Emotion", audio_dominant.upper())
    _card(c4, "Fused Arousal", f"{va['fused_arousal']:.2f}")
    _card(c5, "Final Emotion", f"{alignment['emoji']} {alignment['emotion']}", alignment["color"])

    # Insight banner
    st.markdown(
        f'<div class="insight-banner {alignment["color"]}">'
        f'<strong>🔎 Insight &nbsp;</strong> {alignment["emoji"]}&nbsp;&nbsp;{alignment["insight"]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Explainability  +  VA chart ───────────────────────────────────────────
    left, right = st.columns([3, 2])

    with left:
        st.markdown('<div class="section-header">Transcript · Word-Level Explainability</div>',
                    unsafe_allow_html=True)

        legend = "".join(
            f'<span class="word-{e}" style="margin-right:10px;font-size:0.72rem">{e.upper()}</span>'
            for e in EMOTION_LEXICON
        )
        st.markdown(
            f'<div style="margin-bottom:0.6rem">{legend}</div>'
            f'<div class="transcript-box">{highlighted_html}</div>',
            unsafe_allow_html=True,
        )

        # Keyword chips
        any_kw = any(v for v in kw_found.values())
        if any_kw:
            chips = "".join(
                f'<span class="word-{emo}" style="margin:3px 3px;display:inline-block">{w}</span>'
                for emo, words in kw_found.items() for w in words
            )
            st.markdown(
                f'<div class="expl-box">'
                f'<div class="section-header">Detected Emotion Keywords</div>'
                f'{chips}</div>',
                unsafe_allow_html=True,
            )

        # Audio spike summary
        n_sp = len(feat["energy_spikes"])
        st.markdown(
            f'<div class="expl-box">'
            f'<div class="section-header">Audio Spike Summary</div>'
            f'<div class="fusion-score">'
            f'Energy spikes: <span>{n_sp}</span> &nbsp;·&nbsp; '
            f'Mean energy: <span>{feat["energy_mean"]:.4f}</span> &nbsp;·&nbsp; '
            f'Max energy: <span>{feat["energy_max"]:.4f}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="section-header">Hybrid Fusion · VA Space</div>',
                    unsafe_allow_html=True)
        fig_va = plot_va_space(va)
        st.pyplot(fig_va, use_container_width=True)
        plt.close(fig_va)

        st.markdown(
            f'<div class="expl-box">'
            f'<div class="section-header">Fusion Scores</div>'
            f'<div class="fusion-score">'
            f'Text Valence:&nbsp; <span>{va["text_valence"]:.3f}</span><br>'
            f'Audio Valence:&nbsp; <span>{va["audio_valence"]:.3f}</span>&nbsp; '
            f'Arousal: <span>{va["audio_arousal"]:.3f}</span><br>'
            f'Acous. Arousal:&nbsp; <span>{va["acous_arousal"]:.3f}</span><br>'
            f'Fused Valence:&nbsp; <span>{va["fused_valence"]:.3f}</span>&nbsp; '
            f'Arousal: <span>{va["fused_arousal"]:.3f}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Emotion Alignment Matrix ───────────────────────────────────────────────
    st.markdown('<div class="section-header">Emotion Alignment Matrix</div>',
                unsafe_allow_html=True)

    matched = alignment.get("matched_row")
    rows_html = ""
    for row in ALIGNMENT_TABLE:
        active = bool(
            matched
            and row[0] == matched[0]
            and row[1] == matched[1]
        )
        cls          = "active" if active else ""
        weight       = "700" if active else "400"
        value_color  = "color:#00d4ff;" if active else ""
        rows_html += (
            f'<tr class="{cls}">'
            f'<td>{row[4]} &nbsp;{row[0].upper()}</td>'
            f'<td>{row[1].upper()}</td>'
            f'<td style="font-weight:{weight};{value_color}">{row[2]}</td>'
            f'</tr>'
        )

    st.markdown(
        f'<table class="alignment-table">'
        f'<thead><tr>'
        f'<th>Text Sentiment</th>'
        f'<th>Audio Emotion (Wav2Vec2)</th>'
        f'<th>Final Emotion</th>'
        f'</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        f'</table>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Model outputs: Wav2Vec2 probs + DistilBERT bar ─────────────────────────
    st.markdown('<div class="section-header">Model Outputs</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Wav2Vec2 Audio Emotion Probabilities**")
        fig_ae = plot_audio_emotion_probs(audio_probs)
        st.pyplot(fig_ae, use_container_width=True)
        plt.close(fig_ae)

    with col_b:
        st.markdown("**DistilBERT Sentiment Confidence**")
        fig_sent = plot_sentiment_bar(sent_label, sent_score)
        st.pyplot(fig_sent, use_container_width=True)
        plt.close(fig_sent)

    # ── Acoustic visualizations ────────────────────────────────────────────────
    st.markdown('<div class="section-header">Acoustic Visualizations · Waveform + MFCC + Energy + Spikes</div>',
                unsafe_allow_html=True)
    fig_main = plot_waveform_mfcc(audio, sr, feat)
    st.pyplot(fig_main, use_container_width=True)
    plt.close(fig_main)

    # ── Acoustic metrics ───────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Acoustic Feature Summary</div>',
                unsafe_allow_html=True)
    _, mc1, mc2, _ = st.columns([1, 2, 2, 1])
    with mc1:
        st.metric("Pitch Mean (F0)",    f"{feat['pitch_mean']:.1f} Hz")
        st.metric("RMS Energy Mean",    f"{feat['energy_mean']:.5f}")
        st.metric("Tempo",              f"{feat['tempo']:.1f} BPM")
    with mc2:
        st.metric("Pitch Std Dev",      f"{feat['pitch_std']:.1f} Hz")
        st.metric("Spectral Centroid",  f"{feat['spec_cent_mean']:.1f} Hz")
        st.metric("Zero Crossing Rate", f"{feat['zcr_mean']:.5f}")

    # ── Full report ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Full Analysis Report</div>',
                unsafe_allow_html=True)
    report = build_report(
        transcript, sent_label, sent_score,
        feat, alignment, va, audio_probs, audio_dominant, kw_found,
    )
    st.markdown(f'<div class="report-box">{report}</div>', unsafe_allow_html=True)

    st.download_button(
        label="⬇  Download Report (.txt)",
        data=report,
        file_name="emotion_speech_report_v2.txt",
        mime="text/plain",
    )