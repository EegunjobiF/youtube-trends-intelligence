# ============================================================
# YouTubePulse - Streamlit app (frozen ML system + Google Gemini)
# ============================================================
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Gemini
import google.generativeai as genai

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
DEFAULT_MODEL_PATH = "step17_frozen_system.joblib"

GEMINI_MODELS = [
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]

# ------------------------------------------------------------
# Load the frozen system
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Loading frozen model system...")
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
        route = "Snapshot model (no previous-day observation)"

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
# Google Gemini
# ------------------------------------------------------------
def get_gemini_model(api_key: str, model_name: str, temperature: float):
    if not api_key:
        raise ValueError("Gemini API key is missing. Add it in the sidebar or set GEMINI_API_KEY.")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        model_name=model_name,
        generation_config={"temperature": temperature, "max_output_tokens": 1200},
    )

def call_gemini(model, system_prompt: str, user_text: str) -> str:
    # Gemini takes system instruction in the prompt for this simple setup
    full_prompt = f"{system_prompt}\n\n---\n\n{user_text}"
    resp = model.generate_content(full_prompt)
    return resp.text

def call_gemini_chat(model, system_prompt: str, history: list) -> str:
    # Convert our history (user/assistant) to Gemini format (user/model)
    gemini_history = []
    for m in history[:-1]:
        role = "user" if m["role"] == "user" else "model"
        gemini_history.append({"role": role, "parts": [m["content"][0]["text"]]})

    chat = model.start_chat(history=gemini_history)
    # Prepend system prompt to the last user message
    last_q = history[-1]["content"][0]["text"]
    full_q = f"{system_prompt}\n\n---\n\nUser question: {last_q}"
    resp = chat.send_message(full_q)
    return resp.text

ANALYST_SYSTEM_PROMPT = """You are YouTubePulse, a YouTube content strategist.
You are given the output of a machine-learning system that predicts whether a video's NEXT-DAY
view growth will exceed the median growth of comparable videos (same region, category and age band).
Rules:
- This is a relative growth benchmark, NOT a prediction of virality or total views.
- Base every claim on the supplied evidence. If something is not in the evidence, say so.
- Do not invent statistics, competitors, trends or numbers.
- Be practical: concrete title angles, format ideas, posting and packaging advice.
- Mention uncertainty plainly, especially when the snapshot model (no previous-day data) was used,
  because it is much less reliable than the momentum model."""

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
st.sidebar.title("⚙️ Settings")
model_path = st.sidebar.text_input("Frozen model file", DEFAULT_MODEL_PATH)

st.sidebar.subheader("Google Gemini")
gemini_api_key = st.sidebar.text_input("Gemini API key", value=os.getenv("GEMINI_API_KEY", ""), type="password", help="Get one at https://aistudio.google.com/apikey")
gemini_model_name = st.sidebar.selectbox("Model", GEMINI_MODELS)
temperature = st.sidebar.slider("Creativity", 0.0, 1.0, 0.4, 0.05)
st.sidebar.caption("Get a free key at AI Studio. No AWS needed.")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
st.title("📊 YouTubePulse")
st.caption("Predict above-benchmark next-day growth, then turn the evidence into a content brief with Google Gemini.")

if not Path(model_path).exists():
    st.error(f"Model file not found: `{model_path}`. Copy `step17_frozen_system.joblib` next to this app "
             "or change the path in the sidebar.")
    st.stop()

try:
    system = load_system(model_path)
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

cats = category_options(system)
with st.sidebar.expander("Model info"):
    st.write(f"scikit-learn at training time: `{system['sklearn_version']}`")
    st.write("Thresholds:", system["thresholds"])
    st.caption("Validation ROC-AUC: momentum route 0.957, snapshot route 0.767, combined 0.933.")

tab_predict, tab_brief, tab_chat = st.tabs(["1 · Predict growth", "2 · Content brief (Gemini)", "3 · Ask the analyst (Gemini)"])

# ---------------- Tab 1 ----------------
with tab_predict:
    c1, c2, c3 = st.columns(3)
    with c1:
        region = st.selectbox("Region", list(cats["region"]))
        cat_ids = list(cats["category_id"])
        category_id = st.selectbox("Category", cat_ids,
                                   format_func=lambda c: f"{c} · {CATEGORY_NAMES.get(int(c), 'Other')}")
        topic_name = st.selectbox("Topic cluster", list(cats["topic_name"]))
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

    if st.button("Predict growth", type="primary"):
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
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    if "res" in st.session_state:
        res, inp = st.session_state["res"], st.session_state["inp"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Probability of above-benchmark growth", f"{res['probability']:.1%}")
        m2.metric("Decision threshold", f"{res['threshold']:.2f}")
        m3.metric("Verdict", "High growth ✅" if res["high_growth"] else "Not above benchmark ❌")
        st.progress(min(max(res["probability"], 0.0), 1.0))
        st.info(f"**Route:** {res['route']} · **Age:** {res['age_days']:.2f} days ({res['age_band']})")
        if not res["is_momentum"]:
            st.warning("Snapshot route used. This model is much weaker (validation ROC-AUC 0.767). "
                       "Add yesterday's views for a stronger prediction.")
        with st.expander("Features sent to the model"):
            st.dataframe(pd.DataFrame([res["features"]]).T.rename(columns={0: "value"}).astype(str))
        st.caption("'High growth' means next-day log growth above the median of comparable videos "
                   "(same region, category and age band). It is not a virality forecast.")

# ---------------- Tab 2 ----------------
with tab_brief:
    if "res" not in st.session_state:
        st.info("Run a prediction in tab 1 first.")
    else:
        res, inp = st.session_state["res"], st.session_state["inp"]
        b1, b2 = st.columns(2)
        niche = b1.text_input("Your channel / niche", "General entertainment")
        goal = b1.selectbox("Goal", ["Grow subscribers", "Maximise views", "Build brand awareness", "Drive sales / leads"])
        audience = b2.text_input("Target audience", "18-34, mobile-first")
        fmt = b2.selectbox("Format", ["Short-form (<60s)", "Standard (8-12 min)", "Long-form (20+ min)", "Live stream"])

        if st.button("Generate content brief", type="primary"):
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
                model = get_gemini_model(gemini_api_key, gemini_model_name, temperature)
                with st.spinner("Asking Gemini..."):
                    st.session_state["brief"] = call_gemini(model, ANALYST_SYSTEM_PROMPT, prompt)
            except Exception as e:
                st.error(f"Gemini error: {e}. Check your API key in the sidebar.")

        if st.session_state.get("brief"):
            st.markdown(st.session_state["brief"])
            st.download_button("Download brief (.md)", st.session_state["brief"], "content_brief.md")

# ---------------- Tab 3 ----------------
with tab_chat:
    if "res" not in st.session_state:
        st.info("Run a prediction in tab 1 first.")
    else:
        res, inp = st.session_state["res"], st.session_state["inp"]
        history = st.session_state.setdefault("chat", [])
        for m in history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"][0]["text"])

        question = st.chat_input("Ask about this prediction, e.g. 'Why is the probability so low?'")
        if question:
            history.append({"role": "user", "content": [{"text": question}]})
            with st.chat_message("user"):
                st.markdown(question)
            system_text = ANALYST_SYSTEM_PROMPT + "\n\nEVIDENCE FOR THIS VIDEO\n" + evidence_block(inp, res)
            try:
                model = get_gemini_model(gemini_api_key, gemini_model_name, temperature)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        answer = call_gemini_chat(model, system_text, history)
                    st.markdown(answer)
                history.append({"role": "assistant", "content": [{"text": answer}]})
            except Exception as e:
                history.pop()
                st.error(f"Gemini error: {e}. Check your API key in the sidebar.")