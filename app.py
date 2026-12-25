# ============================================================
# YouTubePulse - Streamlit app (frozen ML system + language model backend)
# ============================================================
import logging
import os
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path

import google.generativeai as genai
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="YouTubePulse", page_icon="📊", layout="wide")

# ------------------------------------------------------------
# Constants copied from the training notebook (Steps 13, 15, 16)
# ------------------------------------------------------------
AGE_BINS = [0, 1, 2, 3, 7, 14, 30, 365, np.inf]
AGE_LABELS = ["<1", "1-2", "2-3", "3-7", "7-14", "14-30", "30-365", "365+"]
AGE_BAND_MAP = {"<1": "<1", "1-2": "1-2", "2-3": "2-3", "3-7": "3-7", "7-14": "7-14",
                "14-30": "14+", "30-365": "14+", "365+": "14+"}
CATEGORY_NAMES = {
    1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 15: "Pets & Animals",
    17: "Sports", 19: "Travel & Events", 20: "Gaming", 22: "People & Blogs",
    23: "Comedy", 24: "Entertainment", 25: "News & Politics", 26: "Howto & Style",
    27: "Education", 28: "Science & Technology", 29: "Nonprofits & Activism",
}

# Backend settings (not shown in the UI)
MODEL_PATH = "pulse_model.joblib"
LLM_MODEL = "gemini-3.8-flash"
LLM_TEMPERATURE = 0.4

# ------------------------------------------------------------
# Display helpers (affect on screen text only)
# ------------------------------------------------------------
def clean_text(value) -> str:
    """Remove hyphens and dashes between words, but KEEP hyphens between numbers like 18-34."""
    lines = []
    for line in str(value).split("\n"):
        stripped = line.strip()
        # Keep markdown table separators, which are never visible
        if "|" in stripped and re.fullmatch(r"[|:\-\s]+", stripped):
            lines.append(line)
            continue
        # Drop horizontal rules
        if re.fullmatch(r"[-–—]{3,}", stripped):
            lines.append("")
            continue
        line = re.sub(r"^(\s*)[-–—]\s+", r"\1* ", line)              # bullets
        # Do NOT convert number to number ranges. Keep 18-34, 5-7, 8-12 as is.
        line = re.sub(r"(?<!\w)[-−](?=\d)", "minus ", line)          # negatives
        line = re.sub(r"\s*[—–]\s*|\s+-\s+", ", ", line)             # punctuation dashes
        # Replace hyphens only when NOT between two digits (word compounds only)
        line = re.sub(r"(?<!\d)[-‐‑‒]|[-‐‑‒](?!\d)", " ", line)
        lines.append(line)
    return "\n".join(lines)

def clean_age_band(band: str) -> str:
    if band.startswith("<"):
        return f"Under {band[1:]}"
    if band.endswith("+"):
        return f"{band[:-1]} Plus"
    return clean_text(band)

def get_api_key() -> str:
    """Read the key from the environment or Streamlit secrets. Never displayed."""
    key = os.getenv("GEMINI_API_KEY", "")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return ""

# ------------------------------------------------------------
# Load the frozen system
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Loading prediction system...")
def load_system(path: str):
    return joblib.load(path)

def category_options(system) -> dict:
    """Categories the tree preprocessor actually saw during training."""
    enc = system["tree_prep"].named_transformers_["categorical"]
    cats = dict(zip(system["categorical"], enc.categories_))
    return cats

# ------------------------------------------------------------
# Feature engineering (mirrors engineer_features + compute_momentum_features)
# ------------------------------------------------------------
def build_features(inp: dict) -> pd.DataFrame:
    views, likes, comments = float(inp["views"]), float(inp["likes"]), float(inp["comments"])
    trending = pd.Timestamp(inp["trending_date"], tz="UTC")
    publish = pd.Timestamp(inp["publish_dt"]).tz_convert("UTC") if pd.Timestamp(inp["publish_dt"]).tzinfo \
        else pd.Timestamp(inp["publish_dt"], tz="UTC")

    age_days = max(((trending + pd.Timedelta(days=1)) - publish).total_seconds() / 86400, 0.0)
    age_band = str(pd.cut(pd.Series([age_days]), bins=AGE_BINS, labels=AGE_LABELS, right=False)
                   .astype(str).iloc[0])
    age_band = AGE_BAND_MAP[age_band]

    ratings_off, comments_off = bool(inp["ratings_disabled"]), bool(inp["comments_disabled"])
    has_prev = bool(inp["has_prev_day"])

    if has_prev:
        prev_log_growth = float(np.log1p(views) - np.log1p(float(inp["prev_views"])))
        log_prior_streak = float(np.log1p(int(inp["prior_streak"])))
    else:
        prev_log_growth, log_prior_streak = np.nan, 0.0

    row = {
        "log_age_days": np.log1p(age_days),
        "log_views": np.log1p(views),
        "log_likes": np.nan if ratings_off else np.log1p(likes),
        "log_comments": np.nan if comments_off else np.log1p(comments),
        "like_rate": np.nan if ratings_off else likes / views,
        "comment_rate": np.nan if comments_off else comments / views,
        "prev_log_growth": prev_log_growth,
        "log_prior_streak": log_prior_streak,
        "comments_disabled": int(comments_off),
        "ratings_disabled": int(ratings_off),
        "has_prev_day": int(has_prev),
        "region": inp["region"],
        "category_id": str(inp["category_id"]),
        "topic_name": inp["topic_name"],
        "age_band": age_band,
        "day_of_week": pd.Timestamp(inp["trending_date"]).day_name(),
    }
    return pd.DataFrame([row]), age_days, age_band

def predict(system, inp: dict) -> dict:
    X, age_days, age_band = build_features(inp)
    X = X[system["feature_columns"]]
    XT = system["tree_prep"].transform(X)

    is_momentum = int(X["has_prev_day"].iloc[0]) == 1
    if is_momentum:
        model, cols, thr = system["momentum_model"], system["momentum_columns"], system["thresholds"]["momentum model"]
        route = "Momentum model (video was on the chart yesterday)"
    else:
        model, cols, thr = system["snapshot_model"], system["snapshot_columns"], system["thresholds"]["snapshot model"]
        route = "Snapshot model (no previous day observation)"

    prob = float(model.predict_proba(XT[cols])[:, 1][0])
    return {
        "probability": prob,
        "threshold": float(thr),
        "high_growth": prob >= thr,
        "route": route,
        "is_momentum": is_momentum,
        "age_days": float(age_days),
        "age_band": age_band,
        "features": X.iloc[0].to_dict(),
    }

# ------------------------------------------------------------
# Language model backend
# ------------------------------------------------------------
class AssistantError(Exception):
    """Raised for any language model failure. Details go to the server log."""

def to_model_history(history: list) -> list:
    """Convert app chat history (user / assistant) to the API format (user / model)."""
    role_map = {"user": "user", "assistant": "model"}
    return [{"role": role_map[m["role"]], "parts": [m["content"]]} for m in history]

def call_model(system_prompt: str, contents: list, max_tokens: int = 2048) -> str:
    """Single call shape for brief (one user turn) and chat (full history)."""
    api_key = get_api_key()
    if not api_key:
        logging.error("GEMINI_API_KEY is not set in the environment or Streamlit secrets.")
        raise AssistantError("missing key")
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name=LLM_MODEL, system_instruction=system_prompt)
        resp = model.generate_content(
            contents,
            generation_config=genai.GenerationConfig(
                temperature=LLM_TEMPERATURE, max_output_tokens=max_tokens),
        )
        return resp.text  # raises if the response is blocked or empty
    except Exception as e:
        logging.exception("Language model request failed")
        raise AssistantError("request failed") from e

ANALYST_SYSTEM_PROMPT = """You are YouTubePulse, a YouTube content strategist.
You are given the output of a machine-learning system that predicts whether a video's NEXT-DAY
view growth will exceed the median growth of comparable videos (same region, category and age band).
Rules:
- This is a relative growth benchmark, NOT a prediction of virality or total views.
- Base every claim on the supplied evidence. If something is not in the evidence, say so.
- Do not invent statistics, competitors, trends or numbers.
- Be practical: concrete title angles, format ideas, posting and packaging advice.
- Mention uncertainty plainly, especially when the snapshot model (no previous-day data) was used,
  because it is much less reliable than the momentum model.
- Never name the AI provider or language model that powers you.
- Hyphens are allowed ONLY between numbers, like 18-34 or 5-7. Never use hyphens or dashes between words."""

def evidence_block(inp: dict, res: dict) -> str:
    f = res["features"]
    lines = [
        f"Region: {inp['region']}",
        f"Category: {CATEGORY_NAMES.get(int(inp['category_id']), inp['category_id'])} (id {inp['category_id']})",
        f"Topic cluster: {inp['topic_name']}",
        f"Video age at end of trending day: {res['age_days']:.2f} days (band {res['age_band']})",
        f"Views: {inp['views']:,} | Likes: {inp['likes']:,} | Comments: {inp['comments']:,}",
        f"Comments disabled: {inp['comments_disabled']} | Ratings disabled: {inp['ratings_disabled']}",
        f"Trending weekday: {f['day_of_week']}",
        f"Model route: {res['route']}",
        f"Predicted probability of above-benchmark next-day growth: {res['probability']:.1%}",
        f"Decision threshold for this route: {res['threshold']:.2f}",
        f"Model verdict: {'ABOVE benchmark (high growth)' if res['high_growth'] else 'NOT above benchmark'}",
    ]
    if res["is_momentum"]:
        lines.append(f"Previous-day log growth: {f['prev_log_growth']:.3f} | "
                     f"Consecutive prior days on chart: {int(inp['prior_streak'])}")
    if not np.isnan(f["like_rate"]):
        lines.append(f"Like rate: {f['like_rate']:.2%}")
    if not np.isnan(f["comment_rate"]):
        lines.append(f"Comment rate: {f['comment_rate']:.3%}")
    return "\n".join(lines)

# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
with st.sidebar:
    st.title("📊 YouTubePulse")
    st.subheader("How it works")
    st.markdown("1. Predict your video's growth\n"
                "2. Create a content brief\n"
                "3. Ask the analyst questions")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
st.title("📊 YouTubePulse")

if not Path(MODEL_PATH).exists():
    logging.error("Model file not found: %s", MODEL_PATH)
    st.error("The prediction system is unavailable. Please contact the administrator.")
    st.stop()

try:
    system = load_system(MODEL_PATH)
except Exception:
    logging.exception("Could not load the model")
    st.error("The prediction system could not be loaded. Please contact the administrator.")
    st.stop()

cats = category_options(system)

tab_predict, tab_brief, tab_chat = st.tabs(["Predict Growth", "Content AI Brief", "Ask Analyst"])

# ---------------- Tab 1 ----------------
with tab_predict:
    c1, c2, c3 = st.columns(3)
    with c1:
        region = st.selectbox("Region", list(cats["region"]), format_func=clean_text)
        cat_ids = list(cats["category_id"])
        category_id = st.selectbox("Category", cat_ids,
                                   format_func=lambda c: f"{c} · {CATEGORY_NAMES.get(int(c), 'Other')}")
        topic_name = st.selectbox("Topic Cluster", list(cats["topic_name"]), format_func=clean_text)
    with c2:
        views = st.number_input("Views (current snapshot)", min_value=1, value=250_000, step=1000)
        likes = st.number_input("Likes", min_value=0, value=12_000, step=100)
        comments = st.number_input("Comments", min_value=0, value=900, step=50)
        ratings_disabled = st.checkbox("Ratings (likes) disabled")
        comments_disabled = st.checkbox("Comments disabled")
    with c3:
        trending_date = st.date_input("Trending date", value=date.today())
        pub_date = st.date_input("Publish date (UTC)", value=date.today() - timedelta(days=1))
        pub_time = st.time_input("Publish time (UTC)", value=time(12, 0))
        has_prev_day = st.checkbox("Video was also on the chart yesterday")
        prev_views, prior_streak = 0, 0
        if has_prev_day:
            prev_views = st.number_input("Views yesterday", min_value=1, value=max(int(views * 0.8), 1), step=1000)
            prior_streak = st.number_input("Consecutive prior days on chart", min_value=1, value=1, step=1)

    if st.button("Predict Growth", type="primary"):
        inp = dict(region=region, category_id=category_id, topic_name=topic_name, views=int(views),
                   likes=int(likes), comments=int(comments), ratings_disabled=ratings_disabled,
                   comments_disabled=comments_disabled, trending_date=trending_date,
                   publish_dt=datetime.combine(pub_date, pub_time), has_prev_day=has_prev_day,
                   prev_views=int(prev_views), prior_streak=int(prior_streak))
        if likes > views or comments > views:
            st.warning("Likes or comments exceed views, so please check those numbers.")
        try:
            res = predict(system, inp)
            st.session_state.update(inp=inp, res=res, brief=None, chat=[])
        except Exception:
            logging.exception("Prediction failed")
            st.error("Prediction failed. Please check your inputs and try again.")

    if "res" in st.session_state:
        res, inp = st.session_state["res"], st.session_state["inp"]
        m1, m2, m3 = st.columns([1.5, 0.8, 0.8])
        m1.metric("Verdict", "Above Benchmark ✅" if res["high_growth"] else "Below Benchmark ❌")
        m2.metric("Probability", f"{res['probability']:.1%}")
        m3.metric("Decision Threshold", f"{res['threshold']:.2f}")
        st.progress(min(max(res["probability"], 0.0), 1.0))
        st.info(f"*Route:* {res['route']} · *Age:* {res['age_days']:.2f} days "
                f"(band: {clean_age_band(res['age_band'])})")
        if not res["is_momentum"]:
            st.warning("Snapshot route used. This model is much weaker (validation ROC AUC 0.767). "
                       "Add yesterday's views for a stronger prediction.")
        with st.expander("Features sent to the model"):
            shown = {k: clean_age_band(v) if k == "age_band" else clean_text(v)
                     for k, v in res["features"].items()}
            st.dataframe(pd.DataFrame([shown]).T.rename(columns={0: "value"}))
        st.caption("'High Growth' means Next Day log growth above the median of comparable videos "
                   "(same region, category and age band). It is not a virality forecast.")

# ---------------- Tab 2 ----------------
with tab_brief:
    if "res" not in st.session_state:
        st.info("Run a prediction in the Predict Growth tab first.")
    else:
        res, inp = st.session_state["res"], st.session_state["inp"]
        b1, b2 = st.columns(2)
        niche = b1.text_input("Your channel / niche", "General entertainment")
        goal = b1.selectbox("Goal", ["Grow subscribers", "Maximise views", "Build brand awareness", "Drive sales / leads"])
        audience = b2.text_input("Target audience", "18-34")
        fmt = b2.selectbox("Format", ["Short Form Under 60 Seconds", "Standard, 8-12 Minutes",
                                      "Long Form, 20 Plus Minutes", "Live Stream"])

        if st.button("Generate Content Brief", type="primary"):
            prompt = f"""Write an evidence-based YouTube content brief.

EVIDENCE FROM THE MODEL
{evidence_block(inp, res)}

CREATOR CONTEXT
Niche: {niche}
Goal: {goal}
Audience: {audience}
Format: {fmt}

Structure the brief with these headings:
1. Opportunity summary (what the evidence does and does not say)
2. Recommended angle
3. Three title options
4. Thumbnail and hook ideas
5. Outline (5-7 beats)
6. Posting and packaging advice
7. Risks and what to monitor"""
            try:
                with st.spinner("Preparing your brief..."):
                    answer = call_model(ANALYST_SYSTEM_PROMPT, [{"role": "user", "parts": [prompt]}])
                st.session_state["brief"] = clean_text(answer)
            except AssistantError:
                st.error("The brief could not be generated. Please try again shortly.")

        if st.session_state.get("brief"):
            st.markdown(st.session_state["brief"])
            st.download_button("Download Brief", st.session_state["brief"], "content_brief.md")

# ---------------- Tab 3 ----------------
with tab_chat:
    if "res" not in st.session_state:
        st.info("Run a prediction in the Predict Growth tab first.")
    else:
        res, inp = st.session_state["res"], st.session_state["inp"]
        # App history uses role "user" / "assistant"; it is converted to the API's
        # "user" / "model" roles only at call time by to_model_history().
        history = st.session_state.setdefault("chat", [])
        for m in history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        question = st.chat_input("Ask about this prediction, for example 'Why is the probability so low?'")
        if question:
            history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            system_text = ANALYST_SYSTEM_PROMPT + "\n\nEVIDENCE FOR THIS VIDEO\n" + evidence_block(inp, res)
            try:
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        answer = clean_text(call_model(system_text, to_model_history(history)))
                    st.markdown(answer)
                history.append({"role": "assistant", "content": answer})
            except AssistantError:
                history.pop()
                st.error("The analyst is unavailable right now. Please try again shortly.")