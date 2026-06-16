import re, string, io, warnings, math, html
import torch
import torch.nn.functional as F
from collections import Counter
import nltk, numpy as np, pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from PIL import Image
from matplotlib import pyplot as plt
from textblob import TextBlob
from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.corpus import stopwords
from nltk import ngrams as nltk_ngrams

STOPWORDS = set(stopwords.words("english"))

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_REPO  = "Dineth0627/daily-mirror-news-classifier_"
CLASS_NAMES = ["Business", "Opinion", "Political_gossip", "Sports", "World_news"]
COLOURS     = {"Business": "#4C72B0", "Opinion": "#DD8452", "Political_gossip": "#55A868",
               "Sports": "#C44E52", "World_news": "#8172B2"}
ICONS       = {"Business": "💼", "Opinion": "💬", "Political_gossip": "🏛️",
               "Sports": "🏅", "World_news": "🌍"}
CMAPS       = {"Business": "Blues", "Opinion": "Oranges", "Political_gossip": "Greens",
               "Sports": "Reds", "World_news": "Purples"}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Daily Mirror News Analyser", page_icon="📰",
                   layout="wide", initial_sidebar_state="collapsed")

# ── Dark theme CSS ────────────────────────────────────────────────────────────
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#0d1117}
[data-testid="stSidebar"]{background:#161b22;border-right:1px solid #30363d}
[data-testid="stHeader"]{background:transparent}
section.main>div{padding-top:1rem}
html,body,[class*="css"]{color:#c9d1d9}
.banner{background:linear-gradient(120deg,#0d1117 0%,#1a2744 50%,#162032 100%);
border:1px solid #30363d;border-radius:14px;padding:1.4rem 1.8rem;margin-bottom:1.2rem;
display:flex;align-items:center;gap:1rem}
.banner-icon{font-size:2.4rem;line-height:1}
.banner h1{color:#e6edf3;font-size:1.6rem;font-weight:700;margin:0}
.banner p{color:#8b949e;font-size:0.85rem;margin:0}
.panel{background:#161b22;border:1px solid #30363d;border-radius:12px;
padding:1.2rem 1.4rem;margin-bottom:0.8rem}
.panel-title{font-size:0.75rem;font-weight:600;color:#8b949e;text-transform:uppercase;
letter-spacing:0.07em;margin-bottom:0.7rem;padding-bottom:0.5rem;border-bottom:1px solid #21262d}
.stat-card{background:#161b22;border:1px solid #30363d;border-radius:10px;
padding:0.9rem 0.8rem;text-align:center}
.stat-val{font-size:1.6rem;font-weight:700;color:#58a6ff;line-height:1.1}
.stat-lbl{font-size:0.68rem;color:#8b949e;text-transform:uppercase;letter-spacing:0.05em;margin-top:0.2rem}
.badge{display:inline-flex;align-items:center;gap:0.4rem;padding:0.35rem 1rem;
border-radius:20px;font-size:0.9rem;font-weight:600;color:#fff;margin:0.3rem 0.3rem 0 0}
.answer-box{background:#1c2128;border:1.5px solid #d29922;border-radius:10px;
padding:1rem 1.3rem;font-size:1rem;font-weight:600;color:#e3b341;margin:0.5rem 0}
.ctx-box{background:#161b22;border:1px solid #30363d;border-radius:10px;
padding:1rem 1.3rem;font-size:0.9rem;line-height:1.8;color:#c9d1d9}
.kw-chip{display:inline-block;background:#21262d;border:1px solid #30363d;
border-radius:16px;padding:0.25rem 0.75rem;margin:0.2rem;font-size:0.82rem;color:#58a6ff}
[data-testid="metric-container"]{background:#1c2128;border:1px solid #30363d;border-radius:10px;padding:0.7rem 0.9rem !important}
[data-testid="metric-container"] label{color:#8b949e !important;font-size:0.73rem !important}
[data-testid="metric-container"] [data-testid="stMetricValue"]{color:#58a6ff !important}
.stButton>button[kind="primary"]{background:#1f6feb !important;border:none !important;color:white !important;border-radius:8px !important;font-weight:600 !important}
.stButton>button[kind="secondary"]{background:#21262d !important;border:1px solid #30363d !important;color:#c9d1d9 !important;border-radius:8px !important}
details{background:#161b22;border:1px solid #30363d !important;border-radius:10px}
.stTabs [data-baseweb="tab-list"]{gap:0.5rem}
.stTabs [data-baseweb="tab"]{background:#161b22;border:1px solid #30363d;border-radius:8px 8px 0 0;color:#8b949e;font-weight:600;padding:0.5rem 1rem}
.stTabs [aria-selected="true"]{background:#1c2128 !important;color:#58a6ff !important;border-bottom:2px solid #1f6feb !important}
</style>""", unsafe_allow_html=True)

# ── Cached models ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading classification model…")
def load_classifier():
    return pipeline("text-classification", model=MODEL_REPO, top_k=None, device=-1)

@st.cache_resource(show_spinner="Loading Q&A model…")
def load_qa():
    model_name = "deepset/roberta-base-squad2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model.eval()
    return {"tokenizer": tokenizer, "model": model}

def run_qa(qa_pipe, question, context):
    tokenizer = qa_pipe["tokenizer"]
    model = qa_pipe["model"]
    
    inputs = tokenizer(
        question, 
        context, 
        return_tensors="pt", 
        truncation="longest_first", 
        max_length=512, 
        return_offsets_mapping=True
    )
    
    with torch.no_grad():
        model_inputs = {k: v for k, v in inputs.items() if k != "offset_mapping"}
        outputs = model(**model_inputs)
        
    start_logits = outputs.start_logits[0]
    end_logits = outputs.end_logits[0]
    
    sequence_ids = inputs.sequence_ids(0)
    context_indices = [i for i, seq_id in enumerate(sequence_ids) if seq_id == 1]
    
    if not context_indices:
        return {"answer": "No answer found.", "score": 0.0, "start": 0, "end": 0}
        
    min_idx = context_indices[0]
    max_idx = context_indices[-1]
    
    best_score = -1e9
    best_start = min_idx
    best_end = min_idx
    
    k = min(20, start_logits.size(0))
    start_indices = torch.topk(start_logits, k=k).indices.tolist()
    end_indices = torch.topk(end_logits, k=k).indices.tolist()
    
    for s in start_indices:
        for e in end_indices:
            if s < min_idx or s > max_idx or e < min_idx or e > max_idx or e < s:
                continue
            score = start_logits[s].item() + end_logits[e].item()
            if score > best_score:
                best_score = score
                best_start = s
                best_end = e
                
    cls_score = start_logits[0].item() + end_logits[0].item()
    if cls_score > best_score:
        return {"answer": "I don't know.", "score": 0.0, "start": 0, "end": 0}
        
    answer_tokens = inputs.input_ids[0][best_start : best_end + 1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
    
    offsets = inputs["offset_mapping"][0]
    start_char = offsets[best_start][0].item()
    end_char = offsets[best_end][1].item()
    
    final_score = 1 / (1 + math.exp(-best_score / 10)) 
    
    return {
        "answer": answer,
        "score": final_score,
        "start": start_char,
        "end": end_char
    }

# ── Utilities ─────────────────────────────────────────────────────────────────
def preprocess(text):
    if not isinstance(text, str) or not text.strip(): return ""
    text = text.lower()
    text = re.sub(r"http\S+|www.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)

def scores_to_dict(raw):
    return {item["label"]: item["score"] for item in raw}

def classify_single(clf, text):
    clean = preprocess(text)
    inp = (clean if clean.strip() else text)[:512]
    raw = clf(inp)[0]
    scores = scores_to_dict(raw)
    top = max(scores, key=scores.get)
    return top, scores[top], scores

def get_sentiment(text):
    blob = TextBlob(text)
    p, s = blob.sentiment.polarity, blob.sentiment.subjectivity
    if p > 0.15:   return "Positive", "😊", "#22c55e", "#052e16", p, s
    elif p < -0.15: return "Negative", "😟", "#ef4444", "#2d0a0a", p, s
    else:           return "Neutral",  "😐", "#f59e0b", "#2d1f00", p, s

def make_wordcloud(text, cmap="Blues"):
    clean = preprocess(text) if text else ""
    if not clean.strip(): return None
    wc = WordCloud(width=900, height=400, background_color="#161b22",
                   colormap=cmap, max_words=70, collocations=False).generate(clean)
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor("#161b22"); ax.set_facecolor("#161b22")
    ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig); buf.seek(0)
    return Image.open(buf)

def get_top_ngrams(texts, n=2, top_k=10):
    all_grams = []
    for text in texts:
        clean = preprocess(text) if isinstance(text, str) else ""
        tokens = clean.split()
        if len(tokens) >= n:
            all_grams.extend(list(nltk_ngrams(tokens, n)))
    freq = Counter(all_grams)
    labels = [" ".join(g) for g, _ in freq.most_common(top_k)]
    values = [c for _, c in freq.most_common(top_k)]
    return labels, values

def extract_keywords_tfidf(texts, top_k=15):
    clean_texts = [preprocess(t) if isinstance(t, str) else "" for t in texts]
    clean_texts = [t if t.strip() else "empty" for t in clean_texts]
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words="english")
    matrix = tfidf.fit_transform(clean_texts)
    scores = matrix.sum(axis=0).A1
    feature_names = tfidf.get_feature_names_out()
    ranked = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]

def dark_plotly(fig, height=280):
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(tickfont=dict(color="#8b949e")),
        yaxis=dict(tickfont=dict(color="#8b949e"), showgrid=False),
    )
    return fig

# ── Banner ────────────────────────────────────────────────────────────────────
st.markdown("""<div class="banner">
    <div class="banner-icon">📰</div>
    <div>
        <h1>Daily Mirror News Analyser</h1>
        <p>Upload a CSV → classify articles → explore with EDA, sentiment, Q&A and keyword extraction</p>
    </div>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT: Left (upload + classify) | Right (analysis tabs)
# ══════════════════════════════════════════════════════════════════════════════
left_col, right_col = st.columns([2, 3], gap="large")

# ── LEFT COLUMN: Upload + Classify ─────────────────────────────────────────
with left_col:
    st.markdown('<div class="panel-title">📂 Upload CSV file</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload CSV", type=["csv"],
                                label_visibility="collapsed",
                                help="Must contain a 'content' column")
    st.caption("Expected format: CSV with a `content` column (matches `evaluation.csv`)")

    if uploaded:
        file_key = uploaded.name + str(uploaded.size)
        if st.session_state.get("raw_file_key") != file_key:
            df_raw = pd.read_csv(uploaded)
            st.session_state["df_raw"] = df_raw
            st.session_state["raw_file_key"] = file_key
            st.session_state.pop("df_out", None)
            st.session_state.pop("classified", None)
            st.session_state.pop("all_scores", None)
            st.session_state.pop("file_id", None)
        else:
            df_raw = st.session_state["df_raw"]

        if "content" not in df_raw.columns:
            with left_col:
                st.error("❌ File must contain a **content** column.")
            st.stop()

        with left_col:
            st.success(f"✅ **{len(df_raw)}** records loaded")

            # Classify button
            if st.button("🚀 Classify all records", type="primary", use_container_width=True):
                st.session_state["classified"] = True

# ── Run classification ────────────────────────────────────────────────
if st.session_state.get("classified"):
    # Only classify once — cache in session state
    if "df_out" not in st.session_state or st.session_state.get("file_id") != file_key:
        clf = load_classifier()
        with left_col:
            prog = st.progress(0, text="Starting…")
        preds, all_scores = [], []
        for i, row in df_raw.iterrows():
            top, sc, scores = classify_single(clf, str(row["content"]))
            preds.append(top)
            all_scores.append(scores)
            with left_col:
                prog.progress((i+1)/len(df_raw), text=f"Classifying {i+1}/{len(df_raw)}…")
        with left_col:
            prog.empty()

        df_out = df_raw.copy()
        df_out["class"] = preds
        df_out["confidence"] = [all_scores[i][preds[i]] for i in range(len(preds))]

        # Also compute sentiment for all records
        sentiments, polarities, subjectivities = [], [], []
        for _, row in df_out.iterrows():
            lbl, _, _, _, p, s = get_sentiment(str(row["content"]))
            sentiments.append(lbl); polarities.append(p); subjectivities.append(s)
        df_out["sentiment"]    = sentiments
        df_out["polarity"]     = polarities
        df_out["subjectivity"] = subjectivities

        st.session_state["df_out"]     = df_out
        st.session_state["all_scores"] = all_scores
        st.session_state["file_id"]    = file_key

    df_out     = st.session_state["df_out"]
    all_scores = st.session_state["all_scores"]

    # ── LEFT: Classification overview ─────────────────────────────────
    with left_col:
        st.markdown("---")

        # Stat cards
        cols = st.columns(3)
        dist = df_out["class"].value_counts()
        with cols[0]:
            st.markdown(f'<div class="stat-card"><div class="stat-val">{len(df_out)}</div><div class="stat-lbl">Total records</div></div>', unsafe_allow_html=True)
        with cols[1]:
            top_cls = dist.index[0]
            st.markdown(f'<div class="stat-card"><div class="stat-val">{dist.values[0]}</div><div class="stat-lbl">Most: {top_cls.replace("_", " ")}</div></div>', unsafe_allow_html=True)
        with cols[2]:
            avg_conf = df_out["confidence"].mean() * 100
            st.markdown(f'<div class="stat-card"><div class="stat-val">{avg_conf:.1f}%</div><div class="stat-lbl">Avg confidence</div></div>', unsafe_allow_html=True)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # Donut chart
        st.markdown('<div class="panel-title">Classification distribution</div>', unsafe_allow_html=True)
        pie_fig = go.Figure(go.Pie(
            labels=dist.index.str.replace("_", " "),
            values=dist.values,
            marker=dict(colors=[COLOURS.get(c, "#888") for c in dist.index],
                        line=dict(color="#0d1117", width=2)),
            textinfo="label+percent",
            textfont=dict(color="#e6edf3", size=11),
            hole=0.45,
        ))
        pie_fig.update_layout(height=280, margin=dict(l=10,r=10,t=10,b=10),
                              paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(pie_fig, use_container_width=True)

        # Class badges
        for cls in dist.index:
            cnt = dist[cls]
            st.markdown(
                f'<span class="badge" style="background:{COLOURS[cls]}">'
                f'{ICONS[cls]} {cls.replace("_", " ")} ({cnt})</span>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

        with st.expander("Preview classified data"):
            st.dataframe(df_out[["content", "class", "confidence"]].head(15),
                         use_container_width=True)

        # Download
        csv_bytes = df_out[["content", "class"]].to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download output.csv", data=csv_bytes,
                           file_name="output.csv", mime="text/csv",
                           type="primary", use_container_width=True)

    # ══════════════════════════════════════════════════════════════════
    #  RIGHT COLUMN: 4 analysis tabs
    # ══════════════════════════════════════════════════════════════════
    with right_col:
        tab_eda, tab_sent, tab_qa, tab_kw = st.tabs([
            "📊 EDA", "😊 Sentiment", "❓ Q&A", "🔑 Keywords & NER"
        ])

        # ── TAB 1: EDA ────────────────────────────────────────────────
        with tab_eda:
            st.markdown('<div class="panel-title">Exploratory Data Analysis</div>',
                        unsafe_allow_html=True)

            # Class bar chart
            e1, e2 = st.columns(2)
            with e1:
                bar_fig = go.Figure(go.Bar(
                    x=dist.index.str.replace("_", " "),
                    y=dist.values,
                    marker_color=[COLOURS.get(c, "#888") for c in dist.index],
                    marker_line_width=0,
                    text=dist.values, textposition="outside",
                    textfont=dict(color="#c9d1d9"),
                ))
                st.plotly_chart(dark_plotly(bar_fig, 260), use_container_width=True)

            with e2:
                # Word count distribution
                df_out["word_count"] = df_out["content"].str.split().str.len()
                box_fig = px.box(df_out, x="class", y="word_count",
                                 color="class",
                                 color_discrete_map=COLOURS)
                box_fig.update_layout(showlegend=False,
                                      xaxis_title=" ", yaxis_title="Word count")
                st.plotly_chart(dark_plotly(box_fig, 260), use_container_width=True)

            # Word cloud per class
            st.markdown('<div class="panel-title">Word cloud by class</div>',
                        unsafe_allow_html=True)
            wc_class = st.selectbox("Select class", CLASS_NAMES,
                                    label_visibility="collapsed")
            subset_text = " ".join(
                df_out[df_out["class"] == wc_class]["content"].dropna().tolist()
            )
            wc_img = make_wordcloud(subset_text, cmap=CMAPS.get(wc_class, "Blues"))
            if wc_img:
                st.image(wc_img, use_container_width=True)
            else:
                st.info("No records in this class.")

            # Top bigrams per class
            st.markdown('<div class="panel-title">Top bigrams per class</div>',
                        unsafe_allow_html=True)
            bg_cols = st.columns(min(len(dist), 3))
            for idx, cls in enumerate(dist.index[:3]):
                with bg_cols[idx]:
                    texts = df_out[df_out["class"]==cls]["content"].tolist()
                    lbls, vals = get_top_ngrams(texts, n=2, top_k=8)
                    if lbls:
                        bg_fig = go.Figure(go.Bar(
                            x=vals[::-1], y=lbls[::-1], orientation="h",
                            marker_color=COLOURS.get(cls, "#888"),
                            marker_line_width=0,
                        ))
                        bg_fig.update_layout(
                            title=dict(text=cls.replace("_", " "),
                                       font=dict(color=COLOURS.get(cls), size=12)),
                            xaxis=dict(showticklabels=False, showgrid=False),
                            yaxis=dict(tickfont=dict(color="#c9d1d9", size=10)),
                        )
                        st.plotly_chart(dark_plotly(bg_fig, 240), use_container_width=True)

            # Show remaining classes bigrams
            if len(dist) > 3:
                bg_cols2 = st.columns(min(len(dist)-3, 3))
                for idx, cls in enumerate(dist.index[3:]):
                    with bg_cols2[idx]:
                        texts = df_out[df_out["class"]==cls]["content"].tolist()
                        lbls, vals = get_top_ngrams(texts, n=2, top_k=8)
                        if lbls:
                            bg_fig = go.Figure(go.Bar(
                                x=vals[::-1], y=lbls[::-1], orientation="h",
                                marker_color=COLOURS.get(cls, "#888"),
                                marker_line_width=0,
                            ))
                            bg_fig.update_layout(
                                title=dict(text=cls.replace("_", " "),
                                           font=dict(color=COLOURS.get(cls), size=12)),
                                xaxis=dict(showticklabels=False, showgrid=False),
                                yaxis=dict(tickfont=dict(color="#c9d1d9", size=10)),
                            )
                            st.plotly_chart(dark_plotly(bg_fig, 240), use_container_width=True)

        # ── TAB 2: Sentiment ─────────────────────────────────────────
        with tab_sent:
            st.markdown('<div class="panel-title">Sentiment Analysis</div>',
                        unsafe_allow_html=True)

            pos = (df_out["sentiment"]=="Positive").sum()
            neg = (df_out["sentiment"]=="Negative").sum()
            neu = (df_out["sentiment"]=="Neutral").sum()
            avg_pol = df_out["polarity"].mean()

            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                st.markdown(f'<div class="stat-card"><div class="stat-val" style="color:#22c55e">{pos}</div><div class="stat-lbl">Positive</div></div>', unsafe_allow_html=True)
            with sc2:
                st.markdown(f'<div class="stat-card"><div class="stat-val" style="color:#f59e0b">{neu}</div><div class="stat-lbl">Neutral</div></div>', unsafe_allow_html=True)
            with sc3:
                st.markdown(f'<div class="stat-card"><div class="stat-val" style="color:#ef4444">{neg}</div><div class="stat-lbl">Negative</div></div>', unsafe_allow_html=True)
            with sc4:
                st.markdown(f'<div class="stat-card"><div class="stat-val">{avg_pol:+.3f}</div><div class="stat-lbl">Avg polarity</div></div>', unsafe_allow_html=True)

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

            s1, s2 = st.columns(2)

            with s1:
                # Sentiment donut
                s_pie = go.Figure(go.Pie(
                    labels=["Positive", "Neutral", "Negative"],
                    values=[pos, neu, neg],
                    marker=dict(colors=["#22c55e", "#f59e0b", "#ef4444"],
                                line=dict(color="#0d1117", width=2)),
                    textinfo="label+percent",
                    textfont=dict(color="#e6edf3"),
                    hole=0.45,
                ))
                s_pie.update_layout(height=260, margin=dict(l=10,r=10,t=10,b=10),
                                    paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
                st.plotly_chart(s_pie, use_container_width=True)

            with s2:
                # Polarity histogram
                hist_fig = go.Figure(go.Histogram(
                    x=df_out["polarity"].tolist(), nbinsx=30,
                    marker_color="#1f6feb", marker_line_width=0,
                ))
                hist_fig.update_layout(xaxis_title="Polarity", yaxis_title="Count")
                st.plotly_chart(dark_plotly(hist_fig, 260), use_container_width=True)

            # Polarity scatter across records
            st.markdown('<div class="panel-title">Polarity across all records</div>',
                        unsafe_allow_html=True)
            scatter_cols = ["#22c55e" if s=="Positive"
                            else "#ef4444" if s=="Negative"
                            else "#f59e0b" for s in df_out["sentiment"]]
            scatter_fig = go.Figure(go.Scatter(
                x=list(range(len(df_out))),
                y=df_out["polarity"].tolist(),
                mode="markers",
                marker=dict(color=scatter_cols, size=6, opacity=0.75),
                text=df_out["class"].str.replace("_", " ").tolist(),
                hovertemplate="Record %{x}<br>Polarity: %{y:.3f}<br>Class: %{text}<extra></extra>",
            ))
            scatter_fig.add_hline(y=0, line_dash="dot", line_color="#30363d")
            scatter_fig.update_layout(xaxis_title="Record index", yaxis_title="Polarity")
            st.plotly_chart(dark_plotly(scatter_fig, 260), use_container_width=True)

            # Sentiment by class grouped bar
            st.markdown('<div class="panel-title">Sentiment breakdown by news class</div>',
                        unsafe_allow_html=True)
            cross = df_out.groupby(["class", "sentiment"]).size().reset_index(name="count")
            grp_fig = px.bar(cross, x="class", y="count", color="sentiment",
                             color_discrete_map={"Positive": "#22c55e",
                                                  "Neutral": "#f59e0b",
                                                  "Negative": "#ef4444"},
                             barmode="group")
            grp_fig.update_layout(
                xaxis_title=" ", yaxis_title="Count",
                legend=dict(font=dict(color="#c9d1d9"), orientation="h",
                            yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            )
            st.plotly_chart(dark_plotly(grp_fig, 280), use_container_width=True)

            # Download
            sent_csv = df_out[["content", "class", "sentiment", "polarity", "subjectivity"]].to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download sentiment results",
                               data=sent_csv, file_name="sentiment_output.csv",
                               mime="text/csv", use_container_width=True)

        # ── TAB 3: Q&A ────────────────────────────────────────────────
        with tab_qa:
            st.markdown('<div class="panel-title">Question & Answer Pipeline</div>',
                        unsafe_allow_html=True)
            st.caption("Select an article from the classified dataset, then ask a question about it.")

            # Article selector
            row_idx = st.number_input(
                "Select article row number",
                min_value=0, max_value=len(df_out)-1, value=0, step=1,
                key="qa_row_select"
            )

            selected_article = str(df_out.iloc[int(row_idx)]["content"])
            selected_class   = str(df_out.iloc[int(row_idx)]["class"])

            # Show selected article (escape text to prevent HTML breakage)
            safe_article = html.escape(selected_article)
            st.markdown(
                f'<div style="background:#1c2128;border:1px solid #30363d;'
                f'border-radius:10px;padding:1rem 1.3rem;margin:0.5rem 0">'
                f'<span class="badge" style="background:{COLOURS.get(selected_class, "#888")};'
                f'font-size:0.78rem">{ICONS.get(selected_class, "")} '
                f'{html.escape(selected_class.replace("_", " "))}</span>'
                f'<div style="margin-top:0.5rem;color:#c9d1d9;font-size:0.9rem;line-height:1.6">'
                f'{safe_article}</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

            # ── FIX 2: Move Quick Questions ABOVE the Text Input ──
            st.markdown("#### 💡 Quick Questions")
            qq_cols = st.columns(3)
            quick_qs = [
                "Who is mentioned?",
                "What happened?",
                "When did this happen?",
                "Where did this take place?",
                "What is the main topic?",
                "What was the amount?",
            ]
            for i, q in enumerate(quick_qs):
                with qq_cols[i % 3]:
                    if st.button(q, key=f"qq_{i}", use_container_width=True):
                        st.session_state["qa_question_input"] = q
                        st.session_state["_qa_auto_run"] = True
                        st.rerun()

            # Question input (Now rendered AFTER the buttons modify the state)
            question = st.text_input("Ask a question about this article",
                                     placeholder="e.g. Who made the statement?",
                                     key="qa_question_input")

            run_qa_flag = st.session_state.pop("_qa_auto_run", False)
            if run_qa_flag:
                question = st.session_state.get("qa_question_input", question)

            if st.button("🔍 Get Answer", type="primary",
                         use_container_width=True, key="qa_submit"):
                run_qa_flag = True

            if run_qa_flag and question and question.strip():
                if len(selected_article.strip()) < 10:
                    st.warning("⚠️ Selected article is too short for Q&A.")
                else:
                    qa_pipe = load_qa()
                    with st.spinner("Extracting answer…"):
                        try:
                            # ── FIX 1: Use custom run_qa function instead of pipeline ──
                            result = run_qa(qa_pipe, question.strip(), selected_article)
                            answer = result["answer"]
                            conf   = result["score"]
                            start  = result["start"]
                            end    = result["end"]

                            st.markdown("---")

                            ac1, ac2 = st.columns([3, 1])
                            with ac1:
                                st.markdown(f'<div class="answer-box">💡 {answer}</div>',
                                            unsafe_allow_html=True)
                            with ac2:
                                st.metric("Confidence", f"{conf*100:.1f}%")

                            # Highlighted context (escape to prevent HTML breakage)
                            before  = html.escape(selected_article[:start])
                            matched = html.escape(selected_article[start:end])
                            after   = html.escape(selected_article[end:])
                            st.markdown(
                                f'<div class="ctx-box">{before}'
                                f'<mark style="background:#d29922;color:#0d1117;'
                                f'padding:2px 5px;border-radius:4px;font-weight:700">'
                                f'{matched}</mark>{after}</div>',
                                unsafe_allow_html=True,
                            )
                        except Exception as e:
                            st.error(f"Q&A error: {str(e)}")
            elif run_qa_flag:
                st.warning("⚠️ Please type or select a question.")

        # ── TAB 4: Keywords & NER ──────────────────────────────────────
        with tab_kw:
            st.markdown('<div class="panel-title">Keyword Extraction & Named Entity Recognition</div>',
                        unsafe_allow_html=True)

            # ── TF-IDF keywords per class ─────────────────────────────
            st.markdown("#### 🔑 Top TF-IDF keywords by class")

            kw_cols = st.columns(min(len(dist), 3))
            for idx, cls in enumerate(dist.index[:3]):
                with kw_cols[idx]:
                    texts = df_out[df_out["class"]==cls]["content"].tolist()
                    keywords = extract_keywords_tfidf(texts, top_k=12)
                    st.markdown(
                        f'<div style="font-weight:700;color:{COLOURS.get(cls, "#888")};'
                        f'margin-bottom:0.4rem">{ICONS.get(cls, "")} '
                        f'{cls.replace("_", " ")}</div>',
                        unsafe_allow_html=True,
                    )
                    chips = " ".join(
                        f'<span class="kw-chip">{kw} ({sc:.1f})</span>'
                        for kw, sc in keywords
                    )
                    st.markdown(chips, unsafe_allow_html=True)

            if len(dist) > 3:
                st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
                kw_cols2 = st.columns(min(len(dist)-3, 3))
                for idx, cls in enumerate(dist.index[3:]):
                    with kw_cols2[idx]:
                        texts = df_out[df_out["class"]==cls]["content"].tolist()
                        keywords = extract_keywords_tfidf(texts, top_k=12)
                        st.markdown(
                            f'<div style="font-weight:700;color:{COLOURS.get(cls, "#888")};'
                            f'margin-bottom:0.4rem">{ICONS.get(cls, "")} '
                            f'{cls.replace("_", " ")}</div>',
                            unsafe_allow_html=True,
                        )
                        chips = " ".join(
                            f'<span class="kw-chip">{kw} ({sc:.1f})</span>'
                            for kw, sc in keywords
                        )
                        st.markdown(chips, unsafe_allow_html=True)

            st.markdown("---")

            # ── NER on selected article ──────────────────────────────
            st.markdown("#### 🏷️ Named Entity Recognition")
            st.caption("Select an article to extract named entities using pattern matching")

            ner_row = st.number_input("Article row", min_value=0,
                                      max_value=len(df_out)-1, value=0,
                                      key="ner_row")
            ner_text = str(df_out.iloc[int(ner_row)]["content"])

            st.markdown(
                f'<div style="background:#1c2128;border:1px solid #30363d;'
                f'border-radius:8px;padding:0.8rem 1rem;font-size:0.88rem;'
                f'color:#c9d1d9;margin-bottom:0.8rem">{ner_text}</div>',
                unsafe_allow_html=True,
            )

            if st.button("🏷️ Extract Entities", type="primary",
                         use_container_width=True, key="ner_extract"):
                with st.spinner("Extracting entities…"):
                    # Rule-based NER for capitalized multi-word phrases
                    proper_nouns = re.findall(
                        r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', ner_text
                    )
                    # Single capitalised words (filter common sentence starters)
                    single_caps = re.findall(r'\b([A-Z][a-z]{2,})\b', ner_text)
                    common_starters = {"The", "This", "That", "These", "Those", "It", "He",
                                        "She", "They", "We", "In", "On", "At", "By", "For",
                                        "With", "From", "To", "And", "But", "Or", "If", "As",
                                        "So", "Yet", "Its", "Has", "Had", "Was", "Were", "Are",
                                        "Is", "An", "A", "Do", "Did", "Does", "May", "Can",
                                        "Will", "Would", "Should", "Could", "Shall", "Must",
                                        "However", "According", "Meanwhile", "Furthermore",
                                        "Moreover", "Also", "Several", "Some", "Many", "Most",
                                        "Each", "Every", "Other", "Another", "Both", "Such",
                                        "Under", "Over", "Between", "During", "After", "Before"}
                    single_caps = [w for w in single_caps if w not in common_starters]

                    # Percentages and monetary values
                    numbers = re.findall(
                        r'[\$€£]?\d+[,.]?\d*\s*(?:percent|%|million|billion|trillion|crore|lakhs?)?',
                        ner_text, re.IGNORECASE
                    )

                    # Dates
                    dates = re.findall(
                        r'\b(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?'
                        r'(?:January|February|March|April|May|June|July|August|'
                        r'September|October|November|December)\s+\d{4}|'
                        r'(?:January|February|March|April|May|June|July|August|'
                        r'September|October|November|December)\s+\d{1,2},?\s+\d{4}|'
                        r'\d{4})\b',
                        ner_text
                    )

                ent_types = [
                    ("🏢 Organizations / People", proper_nouns, "#58a6ff"),
                    ("👤 Proper Nouns", list(set(single_caps)), "#a5d6ff"),
                    ("💰 Numbers / Amounts", numbers, "#22c55e"),
                    ("📅 Dates", dates, "#f59e0b"),
                ]

                found_any = False
                for label, entities, color in ent_types:
                    if entities:
                        found_any = True
                        st.markdown(
                            f'<div style="font-weight:600;color:{color};'
                            f'margin:0.6rem 0 0.3rem 0">{label}</div>',
                            unsafe_allow_html=True,
                        )
                        chips = " ".join(
                            f'<span class="kw-chip" style="border-color:{color}">{e}</span>'
                            for e in dict.fromkeys(entities)  # deduplicate preserving order
                        )
                        st.markdown(chips, unsafe_allow_html=True)

                if not found_any:
                    st.info("No notable entities found in this article.")

            st.markdown("---")

            # ── Corpus stats ──────────────────────────────────────────
            st.markdown("#### 📏 Corpus statistics")
            total_words = df_out["content"].str.split().str.len().sum()
            avg_words   = df_out["content"].str.split().str.len().mean()
            total_chars = df_out["content"].str.len().sum()
            vocab       = set()
            for t in df_out["content"]:
                if isinstance(t, str):
                    vocab.update(preprocess(t).split())

            cs1, cs2, cs3, cs4 = st.columns(4)
            with cs1:
                st.metric("Total words", f"{total_words:,}")
            with cs2:
                st.metric("Avg words/article", f"{avg_words:.1f}")
            with cs3:
                st.metric("Vocabulary size", f"{len(vocab):,}")
            with cs4:
                st.metric("Total characters", f"{total_chars:,}")

else:
    # Not yet classified — show prompt
    with right_col:
        st.markdown("""<div class="panel" style="text-align:center;padding:3rem">
            <div style="font-size:3rem;margin-bottom:1rem">🚀</div>
            <div style="font-size:1.1rem;font-weight:600;color:#e6edf3;margin-bottom:0.5rem">
                Click "Classify all records" to begin</div>
            <div style="color:#8b949e;font-size:0.88rem">
                Once classified, four analysis tabs will appear here:<br>
                <strong>EDA</strong> · <strong>Sentiment</strong> · <strong>Q&A</strong> · <strong>Keywords & NER</strong>
            </div>
        </div>""", unsafe_allow_html=True)

# No file uploaded fallback
if not uploaded:
    with left_col:
        st.markdown("""<div class="panel" style="text-align:center;padding:2rem">
            <div style="font-size:2.5rem;margin-bottom:0.8rem">📂</div>
            <div style="color:#8b949e">Upload a CSV file to get started</div>
        </div>""", unsafe_allow_html=True)
    with right_col:
        st.markdown("""<div class="panel" style="padding:2rem">
            <div style="font-size:1.1rem;font-weight:600;color:#e6edf3;margin-bottom:1rem">
                How it works
            </div>
            <div style="color:#8b949e;line-height:2">
                <strong>1.</strong> Upload a CSV with a <code>content</code> column (e.g. evaluation.csv)<br>
                <strong>2.</strong> Click classify — DistilBERT predicts one of 5 news categories<br>
                <strong>3.</strong> Download <code>output.csv</code> from the left panel<br>
                <strong>4.</strong> Explore the right panel tabs:
            </div>
            <div style="margin-top:1rem;display:flex;gap:0.8rem;flex-wrap:wrap">
                <span class="badge" style="background:#21262d;border:1px solid #30363d;color:#58a6ff">📊 EDA</span>
                <span class="badge" style="background:#21262d;border:1px solid #30363d;color:#22c55e">😊 Sentiment</span>
                <span class="badge" style="background:#21262d;border:1px solid #30363d;color:#e3b341">❓ Q&A</span>
                <span class="badge" style="background:#21262d;border:1px solid #30363d;color:#a5d6ff">🔑 Keywords</span>
            </div>
        </div>""", unsafe_allow_html=True)

        # Model info panel
        st.markdown(f"""<div class="panel">
            <div class="panel-title">Models used</div>
            <div style="color:#c9d1d9;font-size:0.88rem;line-height:1.9">
                <strong>Classifier:</strong> <code>{MODEL_REPO}</code><br>
                Fine-tuned DistilBERT · 91.2% accuracy · 0.911 macro F1<br><br>
                <strong>Q&A:</strong> <code>deepset/roberta-base-squad2</code><br>
                Extractive question answering — no fine-tuning needed<br><br>
                <strong>Sentiment:</strong> TextBlob polarity + subjectivity<br>
                <strong>Keywords:</strong> TF-IDF + rule-based NER
            </div>
        </div>""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;color:#484f58;font-size:0.75rem;
margin-top:2rem;padding-top:0.8rem;border-top:1px solid #21262d">
    Daily Mirror News Analyser &nbsp;·&nbsp;
    DistilBERT &nbsp;·&nbsp; RoBERTa-SQuAD2 &nbsp;·&nbsp;
    TextBlob &nbsp;·&nbsp; TF-IDF &nbsp;·&nbsp; Hugging Face Spaces
</div>""", unsafe_allow_html=True)