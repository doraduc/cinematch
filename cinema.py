import streamlit as st
from transformers import pipeline
import time

# ── Page config ────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — AI Movie Review Analyzer",
    page_icon="🎬",
    layout="centered"
)

# ── Load model (cached so it only loads once) ───────────────
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        max_length=512
    )

model = load_model()

# ── Header ─────────────────────────────────────────────────
st.title("🎬 CineMatch")
st.subheader("AI-powered movie review analyzer")
st.markdown("Paste any movie review and get an instant AI sentiment analysis.")
st.divider()

# ── Input ──────────────────────────────────────────────────
review = st.text_area(
    "Paste your movie review here:",
    height=180,
    placeholder="e.g. This film was absolutely incredible. "
                "The acting was superb and the story kept me "
                "engaged throughout..."
)

# ── Example reviews ────────────────────────────────────────
st.markdown("**Or try an example:**")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("😊 Positive"):
        review = ("This movie was an absolute masterpiece. "
                 "The storytelling was brilliant and every "
                 "performance was outstanding. Highly recommended!")
with col2:
    if st.button("😞 Negative"):
        review = ("Complete waste of time. The plot made no sense, "
                 "the acting was terrible and the ending was "
                 "deeply unsatisfying.")
with col3:
    if st.button("🤔 Ambiguous"):
        review = ("The ship sank dramatically and the main character "
                 "died in a tragic accident. Very intense scenes "
                 "throughout the entire film.")

# ── Analysis ───────────────────────────────────────────────
if st.button("🔍 Analyze Review", type="primary") and review:
    with st.spinner("Analyzing with AI..."):
        time.sleep(0.5)
        result = model(review)[0]

    label = result["label"]
    score = result["score"]
    is_positive = label == "POSITIVE"

    st.divider()
    st.subheader("Analysis Results")

    # Main verdict
    if is_positive:
        st.success(f"### 😊 POSITIVE REVIEW")
        verdict = "✅ Worth Watching"
        verdict_color = "green"
    else:
        st.error(f"### 😞 NEGATIVE REVIEW")
        verdict = "❌ Skip This One"
        verdict_color = "red"

    # Confidence meter
    st.markdown("**AI Confidence:**")
    st.progress(score)
    st.markdown(f"**{score:.1%}** confident in this prediction")

    # Ambiguity warning
    if score < 0.75:
        st.warning(
            "⚠️ **Ambiguous review detected!** "
            "This review may contain plot descriptions mixed "
            "with opinions, which can confuse AI models. "
            "Take this result with a grain of salt."
        )

    # Verdict
    st.markdown("---")
    st.markdown(f"### Final Verdict: **:{verdict_color}[{verdict}]**")

    # Word count info
    word_count = len(review.split())
    st.caption(f"Analyzed {word_count} words · "
               f"Model: DistilBERT · "
               f"Built by @doraduc")

elif st.button("🔍 Analyze Review", type="primary") and not review:
    st.warning("Please paste a review first!")

# ── Footer ─────────────────────────────────────────────────
st.divider()
st.markdown(
    "Built by **Shuxrat** · "
    "[GitHub](https://github.com/doraduc) · "
    "Powered by HuggingFace Transformers"
)
