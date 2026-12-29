"""Professional Aspect-Based Sentiment Analysis (ABSA) Web Application."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from absa_engine import (  # noqa: E402
    ASPECT_DESCRIPTIONS,
    ASPECT_TERMS,
    SENTIMENT_LABELS,
    ABSAEngine,
    compute_net_sentiment_score,
    highlight_review_html,
    load_training_data,
    read_uploaded_csv,
    suggest_review_column,
    summarize_overall_sentiment,
    validate_reviews,
)

# ---------------------------------------------------------------------------
# Page Configuration & Compatibility Helpers
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ABSA Studio | Aspect-Based Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
_STRETCH = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

SENTIMENT_COLORS: Dict[str, str] = {
    "Positive": "#10b981",
    "Neutral": "#f59e0b",
    "Negative": "#ef4444",
    "Mixed": "#6366f1",
}

ASPECT_ICONS: Dict[str, str] = {
    "battery": "🔋",
    "camera": "📷",
    "display": "🖥️",
    "price": "💰",
    "delivery": "🚚",
    "customer service": "🎧",
    "product quality": "🛠️",
    "performance": "⚡",
}

EXAMPLE_REVIEWS: List[tuple[str, str]] = [
    (
        "Mixed phone review",
        "The battery life is excellent and the display is beautiful, but the camera is poor.",
    ),
    (
        "Delivery vs support",
        "Delivery was very slow and the parcel arrived damaged, although customer service was helpful and polite.",
    ),
    (
        "Negation test",
        "The camera is not good at night, but there is no lag during gaming and the price is affordable.",
    ),
    (
        "Quality & price",
        "The price is expensive, yet the build quality feels sturdy and premium.",
    ),
]

# ---------------------------------------------------------------------------
# Custom Design System CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    /* Global canvas & typography */
    [data-testid="stAppViewContainer"] {
        background: #f4f6fb;
        color: #0f172a;
    }
    [data-testid="stHeader"] {
        background: rgba(244, 246, 251, 0.85);
        backdrop-filter: blur(8px);
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #0f172a 0%, #1e3a8a 52%, #4f46e5 100%);
        color: #ffffff;
        padding: 1.85rem 2.2rem;
        border-radius: 20px;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
        position: relative;
        overflow: hidden;
    }
    .hero-banner h1 {
        font-size: 2.05rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0.25rem 0 0.45rem 0;
        color: #ffffff;
    }
    .hero-banner p {
        font-size: 1.02rem;
        color: rgba(255, 255, 255, 0.88);
        margin: 0 0 0.9rem 0;
        max-width: 780px;
        line-height: 1.5;
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #bfdbfe;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    .hero-pill {
        font-size: 0.8rem;
        font-weight: 600;
        color: #f8fafc;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        padding: 1rem 1.15rem;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 800 !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.94rem !important;
        padding: 0.55rem 0.95rem !important;
    }

    /* Surface Cards */
    .surface-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
        color: #0f172a;
    }
    .surface-card h4 {
        margin: 0 0 0.45rem 0;
        color: #0f172a;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .surface-card p {
        margin: 0;
        color: #475569;
        font-size: 0.92rem;
        line-height: 1.5;
    }

    /* Inline Highlighted Review */
    .review-highlight-box {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #2563eb;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        font-size: 1.06rem;
        line-height: 1.95;
        color: #0f172a;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin: 0.5rem 0 1rem 0;
    }
    .absa-tag {
        display: inline-flex;
        align-items: center;
        gap: 0.28rem;
        padding: 0.1rem 0.48rem;
        border-radius: 7px;
        font-weight: 600;
        margin: 0 0.1rem;
        white-space: nowrap;
    }
    .absa-tag-positive {
        background: #d1fae5;
        color: #065f46;
        border: 1px solid #6ee7b7;
    }
    .absa-tag-neutral {
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #fcd34d;
    }
    .absa-tag-negative {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
    }
    .absa-tag-pill {
        font-size: 0.68rem;
        font-weight: 800;
        padding: 0.05rem 0.3rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.72);
    }

    /* Aspect Prediction Card */
    .aspect-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
        height: 100%;
    }
    .aspect-card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.55rem;
    }
    .aspect-title {
        font-weight: 700;
        font-size: 1rem;
        color: #0f172a;
    }
    .sent-badge {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        letter-spacing: 0.01em;
    }
    .sent-positive { background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; }
    .sent-neutral  { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .sent-negative { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .sent-mixed    { background: #e0e7ff; color: #3730a3; border: 1px solid #a5b4fc; }

    .prob-row {
        display: grid;
        grid-template-columns: 64px 1fr 44px;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.78rem;
        color: #475569;
        margin: 0.28rem 0;
    }
    .prob-track {
        background: #f1f5f9;
        border-radius: 999px;
        height: 8px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }
    .evidence-quote {
        margin-top: 0.6rem;
        padding: 0.48rem 0.7rem;
        background: #f8fafc;
        border-left: 3px solid #cbd5e1;
        border-radius: 6px;
        font-size: 0.84rem;
        color: #334155;
        font-style: italic;
    }
    .term-chip {
        display: inline-block;
        background: #eef2ff;
        color: #3730a3;
        border: 1px solid #c7d2fe;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        padding: 0.14rem 0.55rem;
        margin: 0.15rem 0.2rem 0.15rem 0;
    }

    /* Pipeline Step Card */
    .step-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.05rem;
        height: 100%;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .step-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background: #2563eb;
        color: #ffffff;
        font-weight: 800;
        font-size: 0.78rem;
        margin-bottom: 0.45rem;
    }
    .step-card h5 {
        margin: 0 0 0.3rem 0;
        font-size: 0.94rem;
        color: #0f172a;
        font-weight: 700;
    }
    .step-card p {
        margin: 0;
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.45;
    }

    /* Empty state */
    .empty-state {
        background: #ffffff;
        border: 2px dashed #cbd5e1;
        border-radius: 18px;
        padding: 2.5rem 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .empty-state h3 {
        color: #0f172a;
        margin: 0.5rem 0 0.4rem 0;
    }
    .empty-state p {
        color: #475569;
        max-width: 520px;
        margin: 0 auto;
    }

    /* Footer */
    .app-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
        text-align: center;
        font-size: 0.82rem;
        color: #64748b;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Model & Evaluation Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing ABSA NLP engine...")
def get_engine() -> ABSAEngine:
    training_path = ROOT / "data" / "training_data.csv"
    training = load_training_data(training_path)
    engine = ABSAEngine()
    engine.fit(training)
    return engine


@st.cache_data(show_spinner=False)
def get_evaluation_report(_engine: ABSAEngine, n_splits: int = 5):
    return _engine.evaluate(n_splits=n_splits)


@st.cache_data(show_spinner=False)
def get_sample_reviews_df() -> pd.DataFrame:
    sample_path = ROOT / "data" / "sample_reviews.csv"
    return pd.read_csv(sample_path, encoding="utf-8-sig")


def _sentiment_badge_html(sentiment: str) -> str:
    safe = html.escape(sentiment)
    cls = sentiment.lower() if sentiment.lower() in {"positive", "neutral", "negative", "mixed"} else "neutral"
    return f'<span class="sent-badge sent-{cls}">{safe}</span>'


def _apply_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", color="#0f172a", size=12),
        title_font=dict(size=15, color="#0f172a"),
        margin=dict(l=20, r=20, t=52, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5, title=None),
    )
    fig.update_xaxes(gridcolor="#eef2f7", zerolinecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#eef2f7", zerolinecolor="#cbd5e1")
    return fig


def _style_sentiment_dataframe(df: pd.DataFrame):
    def _color_cell(val: str) -> str:
        mapping = {
            "Positive": "background-color: #d1fae5; color: #065f46; font-weight: 700;",
            "Neutral": "background-color: #fef3c7; color: #92400e; font-weight: 700;",
            "Negative": "background-color: #fee2e2; color: #991b1b; font-weight: 700;",
        }
        return mapping.get(str(val), "")

    if "sentiment" in df.columns:
        return df.style.map(_color_cell, subset=["sentiment"])
    return df


def _load_and_analyze_sample(engine: ABSAEngine) -> None:
    sample_df = get_sample_reviews_df()
    clean = validate_reviews(sample_df, suggest_review_column(sample_df.columns))
    output, stats = engine.analyze_batch(clean["review"].tolist())
    st.session_state["analysis"] = output
    st.session_state["analysis_stats"] = stats
    st.session_state["analysis_source"] = "Sample Dataset (30 customer reviews)"
    st.session_state["skipped_reviews"] = []


def _clear_single_review() -> None:
    st.session_state["single_review_input"] = ""
    st.session_state.pop("single_review_run", None)


def _set_example_review(sample_text: str) -> None:
    st.session_state["single_review_input"] = sample_text
    st.session_state["single_review_run"] = True


def _clear_dashboard_data() -> None:
    for key in ("analysis", "analysis_stats", "analysis_source", "skipped_reviews"):
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Initialize Engine Safely
# ---------------------------------------------------------------------------
try:
    engine = get_engine()
    eval_report = get_evaluation_report(engine, n_splits=5)
except Exception as init_error:
    st.error(f"Failed to initialize the ABSA engine: {init_error}")
    st.info("Please verify that `data/training_data.csv` exists and contains `review`, `aspect`, and `sentiment` columns.")
    st.stop()


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero-banner">
    <span class="hero-eyebrow">NLP &amp; Machine Learning Platform</span>
    <h1>Aspect-Based Sentiment Analysis</h1>
    <p>
        Transform raw customer feedback into accurate, clause-level business intelligence.
        Detect product aspects, separate mixed opinions inside the same review, and inspect live confidence scores.
    </p>
    <div class="hero-pills">
        <span class="hero-pill">● Model Ready</span>
        <span class="hero-pill">8 Supported Aspects</span>
        <span class="hero-pill">{eval_report.n_samples} Training Examples</span>
        <span class="hero-pill">{eval_report.accuracy:.1f}% 5-Fold CV Accuracy</span>
        <span class="hero-pill">Clause-Level Negation-Aware</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    st.caption("Explainable ML: Clause Segmentation + TF-IDF (1–2 grams) + Balanced Logistic Regression")

    st.divider()
    st.markdown("**Model Snapshot**")
    sb1, sb2 = st.columns(2)
    sb1.metric("CV Accuracy", f"{eval_report.accuracy:.1f}%")
    sb2.metric("Macro F1", f"{eval_report.macro_f1:.1f}%")

    st.divider()
    st.markdown("**Supported Aspects**")
    for aspect in engine.aspects:
        icon = ASPECT_ICONS.get(aspect, "•")
        with st.expander(f"{icon} {aspect.title()}", expanded=False):
            st.caption(ASPECT_DESCRIPTIONS.get(aspect, ""))
            chips = " ".join(
                f'<span class="term-chip">{html.escape(t)}</span>'
                for t in ASPECT_TERMS[aspect][:10]
            )
            st.markdown(chips, unsafe_allow_html=True)

    st.divider()
    if "analysis" in st.session_state and not st.session_state["analysis"].empty:
        src = st.session_state.get("analysis_source", "Uploaded CSV")
        st.success(f"Active dataset:\n{src}")
        st.button("🗑️ Clear Dashboard Data", on_click=_clear_dashboard_data, **_STRETCH)
    else:
        st.button(
            "✨ Load Sample Demo Data",
            type="primary",
            on_click=_load_and_analyze_sample,
            args=(engine,),
            **_STRETCH,
        )

    st.info(
        "**Tip:** Mixed reviews work best when each aspect has its own opinion, e.g. "
        "_\"Battery is great, but camera is blurry.\"_",
    )


# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_single, tab_batch, tab_dashboard, tab_eval, tab_about = st.tabs(
    [
        "🔍 Single Review",
        "📂 Batch CSV Analysis",
        "📈 Insights Dashboard",
        "🧪 Model & Evaluation",
        "📘 About",
    ]
)


# ---------------------------------------------------------------------------
# TAB 1: SINGLE REVIEW ANALYZER
# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("Analyze a Single Customer Review")
    st.write("Pick a quick example below or type any product review to inspect clause-level aspect sentiment.")

    ex_cols = st.columns(len(EXAMPLE_REVIEWS))
    for col, (label, sample_text) in zip(ex_cols, EXAMPLE_REVIEWS):
        with col:
            st.button(
                f"Try: {label}",
                key=f"ex_{label}",
                on_click=_set_example_review,
                args=(sample_text,),
                **_STRETCH,
            )

    if "single_review_input" not in st.session_state:
        st.session_state["single_review_input"] = EXAMPLE_REVIEWS[0][1]

    typed_review = st.text_area(
        "Customer review text",
        key="single_review_input",
        placeholder="Example: Battery life is excellent and display is bright, but the camera is poor and delivery was late.",
        height=120,
    )

    btn_col1, btn_col2, _ = st.columns([1.4, 1.0, 4.6])
    analyze_clicked = btn_col1.button("🔍 Analyze Review", type="primary", **_STRETCH)
    btn_col2.button("🧹 Clear", on_click=_clear_single_review, **_STRETCH)

    should_analyze = analyze_clicked or st.session_state.get("single_review_run", False)
    if analyze_clicked:
        st.session_state["single_review_run"] = True

    if should_analyze:
        if not typed_review or not typed_review.strip():
            st.warning("Please enter a customer review before analyzing.")
        else:
            results = engine.analyze(typed_review)
            if not results:
                st.warning(
                    "No supported aspects were detected in this review. "
                    "Try mentioning: **battery, camera, display, price, delivery, customer service, product quality, or performance**."
                )
            else:
                overall = summarize_overall_sentiment(results)
                avg_conf = round(sum(r["confidence"] for r in results) / len(results), 1)
                pos_cnt = sum(1 for r in results if r["sentiment"] == "Positive")
                neg_cnt = sum(1 for r in results if r["sentiment"] == "Negative")

                st.markdown("#### Analysis Summary")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Overall Verdict", overall)
                m2.metric("Aspects Detected", len(results))
                m3.metric("Positive / Negative", f"{pos_cnt} / {neg_cnt}")
                m4.metric("Avg Confidence", f"{avg_conf:.1f}%")

                st.markdown("#### Highlighted Review")
                aspect_map = {r["aspect"]: r["sentiment"] for r in results}
                highlighted_html = highlight_review_html(typed_review, aspect_map)
                st.markdown(
                    f'<div class="review-highlight-box">{highlighted_html}</div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Legend:  🟢 **P** = Positive   ·   🟡 **N** = Neutral   ·   🔴 **N** = Negative "
                    "(hover over any highlighted phrase to view aspect name and sentiment)."
                )

                st.markdown("#### Aspect-by-Aspect Breakdown")
                grid_cols = st.columns(2)
                for idx, item in enumerate(results):
                    aspect_key = item["aspect"].lower()
                    icon = ASPECT_ICONS.get(aspect_key, "•")
                    badge = _sentiment_badge_html(item["sentiment"])
                    card_html = f"""
                    <div class="aspect-card">
                        <div class="aspect-card-header">
                            <span class="aspect-title">{icon} {html.escape(item['aspect'])}</span>
                            <span>{badge} &nbsp;<strong style="color:#0f172a;font-size:0.86rem;">{item['confidence']:.1f}%</strong></span>
                        </div>
                        <div style="font-size:0.78rem;color:#64748b;margin-bottom:0.45rem;">
                            Matched term(s): <strong style="color:#334155;">{html.escape(item['matched_terms'])}</strong>
                        </div>
                        <div class="prob-row">
                            <span>Positive</span>
                            <div class="prob-track"><div class="prob-fill" style="width:{item['positive_prob']}%;background:#10b981;"></div></div>
                            <span style="text-align:right;font-weight:600;">{item['positive_prob']:.1f}%</span>
                        </div>
                        <div class="prob-row">
                            <span>Neutral</span>
                            <div class="prob-track"><div class="prob-fill" style="width:{item['neutral_prob']}%;background:#f59e0b;"></div></div>
                            <span style="text-align:right;font-weight:600;">{item['neutral_prob']:.1f}%</span>
                        </div>
                        <div class="prob-row">
                            <span>Negative</span>
                            <div class="prob-track"><div class="prob-fill" style="width:{item['negative_prob']}%;background:#ef4444;"></div></div>
                            <span style="text-align:right;font-weight:600;">{item['negative_prob']:.1f}%</span>
                        </div>
                        <div class="evidence-quote">“{html.escape(item['evidence'])}”</div>
                    </div>
                    """
                    with grid_cols[idx % 2]:
                        st.markdown(card_html, unsafe_allow_html=True)

                # Compact probability chart
                chart_df = pd.DataFrame(results).melt(
                    id_vars=["aspect"],
                    value_vars=["positive_prob", "neutral_prob", "negative_prob"],
                    var_name="Sentiment",
                    value_name="Probability",
                )
                chart_df["Sentiment"] = chart_df["Sentiment"].map(
                    {
                        "positive_prob": "Positive",
                        "neutral_prob": "Neutral",
                        "negative_prob": "Negative",
                    }
                )
                fig_single = px.bar(
                    chart_df,
                    x="Probability",
                    y="aspect",
                    color="Sentiment",
                    orientation="h",
                    barmode="stack",
                    title="Sentiment Probability Distribution by Aspect (%)",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={"Sentiment": SENTIMENT_LABELS},
                    labels={"aspect": "", "Probability": "Probability (%)"},
                )
                fig_single.update_xaxes(range=[0, 100])
                st.plotly_chart(_apply_chart_theme(fig_single, height=max(260, 70 * len(results) + 120)), **_STRETCH)


# ---------------------------------------------------------------------------
# TAB 2: BATCH CSV ANALYSIS
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Batch Analyze Customer Review Datasets")
    st.write("Upload any CSV file containing customer reviews, or instantly load our 30-review sample dataset.")

    col_up, col_demo = st.columns([2.2, 1.0])

    with col_demo:
        st.markdown(
            """
            <div class="surface-card">
                <h4>🚀 Quick Demo Dataset</h4>
                <p>No CSV handy? Load <strong>30 realistic mixed-sentiment reviews</strong> covering all 8 aspects to test batch scoring and unlock the dashboard immediately.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Load & Analyze Sample Dataset", type="primary", on_click=_load_and_analyze_sample, args=(engine,), **_STRETCH):
            st.success("Loaded 30 sample reviews! Explore the results below or open the **Insights Dashboard** tab.")

        sample_csv_bytes = get_sample_reviews_df().to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Sample CSV",
            sample_csv_bytes,
            "sample_reviews.csv",
            "text/csv",
            **_STRETCH,
        )

    with col_up:
        uploaded = st.file_uploader(
            "Upload CSV dataset (UTF-8 / Excel CSV supported, max 25 MB)",
            type=["csv"],
            help="Your file can have any columns — you can select which column holds the review text.",
        )

        if uploaded is not None:
            try:
                raw_bytes = uploaded.getvalue()
                incoming = read_uploaded_csv(raw_bytes)
                suggested = suggest_review_column(incoming.columns)
                selected_col = st.selectbox(
                    "Select the column containing customer reviews:",
                    options=list(incoming.columns),
                    index=list(incoming.columns).index(suggested),
                )
                clean_df = validate_reviews(incoming, selected_col)
                dropped = len(incoming) - len(clean_df)

                v1, v2, v3 = st.columns(3)
                v1.metric("Total CSV Rows", len(incoming))
                v2.metric("Valid Reviews", len(clean_df))
                v3.metric("Dropped Empty Rows", dropped)

                with st.expander("Preview uploaded data (first 5 rows)", expanded=True):
                    st.dataframe(incoming.head(5), hide_index=True, **_STRETCH)

                if st.button("▶️ Analyze Uploaded Dataset", type="primary", **_STRETCH):
                    progress = st.progress(0.0, text="Starting batch analysis...")

                    def _update(frac: float):
                        progress.progress(min(max(frac, 0.0), 1.0), text=f"Analyzing reviews... {int(frac * 100)}%")

                    reviews_list = clean_df["review"].tolist()
                    output, stats = engine.analyze_batch(reviews_list, progress_callback=_update)
                    progress.empty()

                    detected_ids = set(output["review_id"].unique()) if not output.empty else set()
                    skipped = [
                        rev for i, rev in enumerate(reviews_list, start=1) if i not in detected_ids
                    ]

                    st.session_state["analysis"] = output
                    st.session_state["analysis_stats"] = stats
                    st.session_state["analysis_source"] = f"{uploaded.name} ({len(reviews_list)} reviews)"
                    st.session_state["skipped_reviews"] = skipped
                    if output.empty:
                        st.warning("No supported aspects were detected in any row of the uploaded CSV.")
                    else:
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not process this CSV file: {exc}")

    # Show current batch results (whether uploaded or sample)
    if "analysis" in st.session_state and not st.session_state["analysis"].empty:
        st.divider()
        batch_df: pd.DataFrame = st.session_state["analysis"]
        stats = st.session_state.get("analysis_stats", {})
        source_label = st.session_state.get("analysis_source", "Active Dataset")

        hdr_col, clr_col = st.columns([4.2, 1.1])
        hdr_col.markdown(f"#### Results Preview — {source_label}")
        clr_col.button("🗑️ Clear Results", key="clear_batch_results", on_click=_clear_dashboard_data, **_STRETCH)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Reviews Analyzed", stats.get("total_reviews", batch_df["review"].nunique()))
        s2.metric("Reviews With Aspects", stats.get("reviews_with_aspects", batch_df["review"].nunique()))
        s3.metric("Total Aspect Mentions", len(batch_df))
        s4.metric("Without Aspects", stats.get("reviews_without_aspects", 0))

        display_cols = ["review_id", "aspect", "sentiment", "confidence", "evidence", "review"]
        st.dataframe(
            _style_sentiment_dataframe(batch_df[display_cols]),
            hide_index=True,
            column_config={
                "review_id": st.column_config.NumberColumn("#", width="small"),
                "aspect": st.column_config.TextColumn("Aspect", width="medium"),
                "sentiment": st.column_config.TextColumn("Sentiment", width="small"),
                "confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                    width="small",
                ),
                "evidence": st.column_config.TextColumn("Clause Evidence", width="large"),
                "review": st.column_config.TextColumn("Full Review", width="large"),
            },
            **_STRETCH,
        )

        skipped_list = st.session_state.get("skipped_reviews", [])
        if skipped_list:
            with st.expander(f"ℹ️ View {len(skipped_list)} review(s) with no detected aspects"):
                st.dataframe(pd.DataFrame({"review": skipped_list}), hide_index=True, **_STRETCH)

        dl1, dl2, _ = st.columns([1.3, 1.3, 3.4])
        dl1.download_button(
            "⬇️ Download Results (CSV)",
            batch_df.to_csv(index=False).encode("utf-8"),
            "absa_analysis_results.csv",
            "text/csv",
            **_STRETCH,
        )
        json_payload = json.dumps(
            {
                "source": source_label,
                "stats": stats,
                "results": batch_df.to_dict(orient="records"),
            },
            indent=2,
        )
        dl2.download_button(
            "⬇️ Download Results (JSON)",
            json_payload.encode("utf-8"),
            "absa_analysis_results.json",
            "application/json",
            **_STRETCH,
        )


# ---------------------------------------------------------------------------
# TAB 3: INSIGHTS DASHBOARD
# ---------------------------------------------------------------------------
with tab_dashboard:
    st.subheader("Interactive Customer Insights Dashboard")

    if "analysis" not in st.session_state or st.session_state["analysis"].empty:
        st.markdown(
            """
            <div class="empty-state">
                <div style="font-size:2.6rem;">📊</div>
                <h3>No Dashboard Data Yet</h3>
                <p>
                    Analyze a CSV dataset in the <strong>Batch CSV Analysis</strong> tab — or click below
                    to load our realistic 30-review sample dataset and explore every chart instantly.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _, center_col, _ = st.columns([2, 1.5, 2])
        center_col.button(
            "✨ Load Sample Dataset & Explore",
            type="primary",
            on_click=_load_and_analyze_sample,
            args=(engine,),
            **_STRETCH,
        )
    else:
        full_df: pd.DataFrame = st.session_state["analysis"].copy()

        # Filter bar
        with st.container(border=True):
            st.markdown("**Filter Insights**")
            f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.1, 1.3])
            available_aspects = sorted(full_df["aspect"].unique().tolist())
            sel_aspects = f1.multiselect("Aspects", options=available_aspects, default=available_aspects)
            sel_sentiments = f2.multiselect("Sentiments", options=SENTIMENT_LABELS, default=SENTIMENT_LABELS)
            min_conf = f3.slider("Min Confidence (%)", min_value=0, max_value=95, value=0, step=5)
            search_query = f4.text_input("Search review text", placeholder="e.g. blurry, refund, fast...")

        df = full_df[
            full_df["aspect"].isin(sel_aspects)
            & full_df["sentiment"].isin(sel_sentiments)
            & (full_df["confidence"] >= min_conf)
        ].copy()
        if search_query.strip():
            q = search_query.strip().lower()
            df = df[
                df["review"].str.lower().str.contains(q, regex=False)
                | df["evidence"].str.lower().str.contains(q, regex=False)
            ]

        if df.empty:
            st.warning("No aspect mentions match the selected filters. Adjust or clear your filters above.")
        else:
            total_reviews = int(df["review_id"].nunique())
            total_mentions = len(df)
            pos_count = int((df["sentiment"] == "Positive").sum())
            neu_count = int((df["sentiment"] == "Neutral").sum())
            neg_count = int((df["sentiment"] == "Negative").sum())
            net_score = compute_net_sentiment_score(pos_count, neg_count, total_mentions)
            pos_pct = (pos_count / total_mentions) * 100.0
            avg_conf = float(df["confidence"].mean())

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Reviews Analyzed", total_reviews)
            k2.metric("Aspect Mentions", total_mentions)
            k3.metric("Net Sentiment Score", f"{net_score:+.1f}", help="(Positive − Negative) / Total × 100")
            k4.metric("Positive Share", f"{pos_pct:.1f}%", delta=f"{neg_count} negative", delta_color="off")
            k5.metric("Avg Confidence", f"{avg_conf:.1f}%")

            # Row 1 charts
            c_left, c_right = st.columns(2)
            with c_left:
                sent_counts = (
                    df["sentiment"]
                    .value_counts()
                    .reindex(SENTIMENT_LABELS, fill_value=0)
                    .rename_axis("Sentiment")
                    .reset_index(name="Count")
                )
                fig_pie = px.pie(
                    sent_counts,
                    names="Sentiment",
                    values="Count",
                    hole=0.56,
                    title="Overall Aspect Sentiment Distribution",
                    color="Sentiment",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={"Sentiment": SENTIMENT_LABELS},
                )
                fig_pie.update_traces(textposition="outside", textinfo="label+percent")
                fig_pie.add_annotation(
                    text=f"<b>{total_mentions}</b><br>mentions",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=15, color="#0f172a"),
                )
                st.plotly_chart(_apply_chart_theme(fig_pie, height=370), **_STRETCH)

            with c_right:
                asp_sent = df.groupby(["aspect", "sentiment"]).size().reset_index(name="Count")
                fig_bar = px.bar(
                    asp_sent,
                    x="aspect",
                    y="Count",
                    color="sentiment",
                    barmode="group",
                    title="Sentiment Mentions by Aspect",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={"sentiment": SENTIMENT_LABELS},
                    labels={"aspect": "", "Count": "Mentions", "sentiment": "Sentiment"},
                )
                fig_bar.update_xaxes(tickangle=-20)
                st.plotly_chart(_apply_chart_theme(fig_bar, height=370), **_STRETCH)

            # Build summary table first so Row 2 diverging chart can reuse it
            summary_rows = []
            for aspect_name, group in df.groupby("aspect"):
                n_m = len(group)
                n_pos = int((group["sentiment"] == "Positive").sum())
                n_neu = int((group["sentiment"] == "Neutral").sum())
                n_neg = int((group["sentiment"] == "Negative").sum())
                score = compute_net_sentiment_score(n_pos, n_neg, n_m)
                if score >= 25:
                    verdict = "Strong"
                elif score <= -25:
                    verdict = "Needs Focus"
                else:
                    verdict = "Balanced"
                summary_rows.append(
                    {
                        "Aspect": aspect_name,
                        "Mentions": n_m,
                        "Positive": n_pos,
                        "Neutral": n_neu,
                        "Negative": n_neg,
                        "Positive %": round((n_pos / n_m) * 100.0, 1),
                        "Negative %": round((n_neg / n_m) * 100.0, 1),
                        "Net Score": score,
                        "Avg Conf %": round(float(group["confidence"].mean()), 1),
                        "Verdict": verdict,
                    }
                )
            summary_df = pd.DataFrame(summary_rows).sort_values("Net Score", ascending=True)

            # Row 2 charts
            c_left2, c_right2 = st.columns(2)
            with c_left2:
                fig_net = px.bar(
                    summary_df,
                    x="Net Score",
                    y="Aspect",
                    orientation="h",
                    title="Net Sentiment Score by Aspect (−100 to +100)",
                    color="Net Score",
                    color_continuous_scale=["#ef4444", "#f59e0b", "#10b981"],
                    range_color=[-100, 100],
                    text="Net Score",
                )
                fig_net.update_traces(texttemplate="%{text:+.1f}", textposition="outside")
                fig_net.update_xaxes(range=[-125, 125], zeroline=True, zerolinewidth=2, zerolinecolor="#64748b")
                fig_net.update_layout(coloraxis_showscale=False)
                st.plotly_chart(_apply_chart_theme(fig_net, height=360), **_STRETCH)

            with c_right2:
                fig_hist = px.histogram(
                    df,
                    x="confidence",
                    color="sentiment",
                    nbins=15,
                    barmode="overlay",
                    opacity=0.72,
                    title="Prediction Confidence Distribution",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={"sentiment": SENTIMENT_LABELS},
                    labels={"confidence": "Confidence (%)", "count": "Mentions", "sentiment": "Sentiment"},
                )
                fig_hist.update_xaxes(range=[30, 102])
                st.plotly_chart(_apply_chart_theme(fig_hist, height=360), **_STRETCH)

            # Scorecard table
            st.markdown("#### Aspect Performance Scorecard")
            st.dataframe(
                summary_df.sort_values("Net Score", ascending=False),
                hide_index=True,
                column_config={
                    "Net Score": st.column_config.NumberColumn("Net Score", format="%+.1f"),
                    "Positive %": st.column_config.ProgressColumn("Positive %", format="%.1f%%", min_value=0, max_value=100),
                    "Negative %": st.column_config.ProgressColumn("Negative %", format="%.1f%%", min_value=0, max_value=100),
                    "Avg Conf %": st.column_config.NumberColumn("Avg Conf %", format="%.1f%%"),
                },
                **_STRETCH,
            )

            with st.expander(f"🔎 Explore Filtered Aspect Mentions ({len(df)} rows)", expanded=False):
                st.dataframe(
                    _style_sentiment_dataframe(
                        df[["review_id", "aspect", "sentiment", "confidence", "evidence", "review"]]
                    ),
                    hide_index=True,
                    **_STRETCH,
                )

            ex1, ex2, _ = st.columns([1.4, 1.4, 3.2])
            ex1.download_button(
                "⬇️ Download Filtered Data (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                "absa_filtered_dashboard.csv",
                "text/csv",
                **_STRETCH,
            )
            ex2.download_button(
                "⬇️ Download Aspect Scorecard (CSV)",
                summary_df.sort_values("Net Score", ascending=False).to_csv(index=False).encode("utf-8"),
                "absa_aspect_scorecard.csv",
                "text/csv",
                **_STRETCH,
            )


# ---------------------------------------------------------------------------
# TAB 4: MODEL & EVALUATION
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Model Performance & Explainability")
    st.caption(
        f"Live honest metrics calculated using **{eval_report.n_splits}-fold Stratified Cross-Validation** "
        f"on `data/training_data.csv` ({eval_report.n_samples} labelled examples)."
    )

    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("CV Accuracy", f"{eval_report.accuracy:.1f}%")
    e2.metric("Macro Precision", f"{eval_report.macro_precision:.1f}%")
    e3.metric("Macro Recall", f"{eval_report.macro_recall:.1f}%")
    e4.metric("Macro F1-Score", f"{eval_report.macro_f1:.1f}%")
    e5.metric("Training Rows", eval_report.n_samples)

    ev_left, ev_right = st.columns(2)
    with ev_left:
        cm_fig = px.imshow(
            eval_report.confusion,
            x=eval_report.labels,
            y=eval_report.labels,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion Matrix (5-Fold Out-of-Fold Predictions)",
            labels=dict(x="Predicted Sentiment", y="Actual Sentiment", color="Count"),
        )
        cm_fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(_apply_chart_theme(cm_fig, height=360), **_STRETCH)

    with ev_right:
        fold_df = pd.DataFrame(
            {
                "Fold": [f"Fold {i}" for i in range(1, len(eval_report.cv_scores) + 1)],
                "Accuracy (%)": eval_report.cv_scores,
            }
        )
        fold_fig = px.bar(
            fold_df,
            x="Fold",
            y="Accuracy (%)",
            text="Accuracy (%)",
            title="Accuracy Across Cross-Validation Folds",
            color_discrete_sequence=["#2563eb"],
        )
        fold_fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fold_fig.update_yaxes(range=[0, 108])
        st.plotly_chart(_apply_chart_theme(fold_fig, height=360), **_STRETCH)

    st.markdown("#### Per-Class Classification Report")
    st.dataframe(pd.DataFrame(eval_report.per_class), hide_index=True, **_STRETCH)

    st.markdown("#### Top Predictive Words & Phrases (Explainable AI)")
    st.write("Highest-weighted TF-IDF features learned by the Logistic Regression classifier for each sentiment class:")
    top_feats = engine.get_top_features(top_n=10)
    tf_cols = st.columns(3)
    for col, label in zip(tf_cols, SENTIMENT_LABELS):
        items = top_feats.get(label, [])
        feat_df = pd.DataFrame(items, columns=["Feature", "Weight"])
        fig_tf = px.bar(
            feat_df.iloc[::-1],
            x="Weight",
            y="Feature",
            orientation="h",
            title=f"Top {label} Indicators",
            color_discrete_sequence=[SENTIMENT_COLORS[label]],
        )
        fig_tf.update_layout(showlegend=False)
        with col:
            st.plotly_chart(_apply_chart_theme(fig_tf, height=340), **_STRETCH)

    st.markdown("#### Dataset Balance Check")
    db1, db2 = st.columns(2)
    with db1:
        cc_df = pd.DataFrame(
            [{"Sentiment": k, "Samples": v} for k, v in eval_report.class_counts.items()]
        )
        fig_cc = px.bar(
            cc_df,
            x="Sentiment",
            y="Samples",
            color="Sentiment",
            title="Samples per Sentiment Class",
            color_discrete_map=SENTIMENT_COLORS,
            category_orders={"Sentiment": SENTIMENT_LABELS},
        )
        st.plotly_chart(_apply_chart_theme(fig_cc, height=300), **_STRETCH)
    with db2:
        ac_df = pd.DataFrame(
            [{"Aspect": k.title(), "Samples": v} for k, v in eval_report.aspect_counts.items()]
        )
        fig_ac = px.bar(
            ac_df,
            x="Aspect",
            y="Samples",
            title="Samples per Aspect Category",
            color_discrete_sequence=["#4f46e5"],
        )
        fig_ac.update_xaxes(tickangle=-20)
        st.plotly_chart(_apply_chart_theme(fig_ac, height=300), **_STRETCH)

    st.info(
        "**Academic honesty note:** These metrics reflect cross-validation performance on the project's "
        "curated labelled training dataset. For production deployment, evaluate against a separate, "
        "unseen real-world human-annotated test set."
    )


# ---------------------------------------------------------------------------
# TAB 5: ABOUT PROJECT
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("About This Project")
    st.markdown(
        """
**Aspect-Based Sentiment Analysis (ABSA)** solves a core limitation of traditional sentiment analysis.
Instead of assigning one coarse label to an entire review, ABSA isolates opinions about individual
product or service features — for example recognizing that a customer **loves the battery**,
**likes the display**, and **dislikes the camera** all within the same sentence.
"""
    )

    st.markdown("#### How the Pipeline Works")
    steps = [
        ("1", "Text Cleaning", "Expands contractions (isn't → is not), strips URLs/noise, and preserves negation cues."),
        ("2", "Aspect Detection", "Longest-match regex scans 8 aspect categories and curated domain synonyms."),
        ("3", "Clause Splitting", "Separates contradictory clauses around punctuation, 'but', 'although', and dual-aspect 'and'."),
        ("4", "Negation Tagging", "Generates negation-aware tokens like neg_good and neg_lag for accurate polarity."),
        ("5", "ML Classification", "TF-IDF (1–2 grams) feeds a balanced Logistic Regression classifier per aspect clause."),
        ("6", "Visual Analytics", "Streamlit & Plotly deliver highlighted reviews, confidence bars, and interactive reports."),
    ]
    s_cols = st.columns(3)
    for idx, (num, title, desc) in enumerate(steps):
        with s_cols[idx % 3]:
            st.markdown(
                f"""
                <div class="step-card" style="margin-bottom:0.8rem;">
                    <div class="step-num">{num}</div>
                    <h5>{html.escape(title)}</h5>
                    <p>{html.escape(desc)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Technology Stack")
    st.markdown(
        " ".join(
            f'<span class="term-chip">{t}</span>'
            for t in [
                "Python 3.10+",
                "Streamlit",
                "Scikit-learn",
                "TF-IDF Vectorizer",
                "Logistic Regression",
                "Pandas",
                "NumPy",
                "Plotly",
                "Pytest",
            ]
        ),
        unsafe_allow_html=True,
    )

    st.markdown("#### CSV Upload Format")
    st.markdown("Upload any CSV containing a text column (auto-detected if named `review`, `feedback`, `comment`, `text`, etc.):")
    st.dataframe(
        pd.DataFrame(
            {
                "review": [
                    "Battery life is excellent, but the camera is poor.",
                    "Delivery was slow, yet customer support was helpful and polite.",
                    "Affordable price and smooth performance with zero lag.",
                ]
            }
        ),
        hide_index=True,
        **_STRETCH,
    )

    st.markdown("#### Scope & Limitations")
    st.markdown(
        """
- This system is an **explainable, lightweight NLP baseline** — no heavy GPU or external API keys required.
- Aspect detection relies on an editable keyword/phrase dictionary in `src/absa_engine.py`.
- Sarcasm, slang, spelling mistakes, and implicit opinions without explicit aspect words may still be missed.
- You can improve accuracy for your specific domain by appending real, manually labelled rows to `data/training_data.csv`.
"""
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="app-footer">
    <strong>ABSA Studio</strong> · Aspect-Based Sentiment Analysis Web Application ·
    Built with Python, Scikit-learn, Pandas, Plotly &amp; Streamlit
</div>
""",
    unsafe_allow_html=True,
)
