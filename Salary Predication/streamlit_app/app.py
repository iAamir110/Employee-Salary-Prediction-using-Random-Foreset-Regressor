import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import os

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Salary Predictor",
    page_icon="💼",
    layout="wide"
)

# ─── Load Model & Artifacts ────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE)
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")

@st.cache_resource
def load_artifacts():
    model       = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
    top_15_jobs  = joblib.load(os.path.join(MODEL_DIR, "top_15_jobs.pkl"))
    meta         = joblib.load(os.path.join(MODEL_DIR, "meta.pkl"))
    return model, feature_cols, top_15_jobs, meta

model, feature_cols, top_15_jobs, meta = load_artifacts()

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        background-color: #FF6B35;
        color: white;
        font-size: 18px;
        border-radius: 8px;
        padding: 10px 30px;
        border: none;
        width: 100%;
    }
    .stButton>button:hover { background-color: #e55a25; }
    .result-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 15px;
        padding: 30px;
        text-align: center;
        margin: 20px 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    }
    .result-box h1 { color: #FF6B35; font-size: 3rem; margin: 0; }
    .result-box p  { color: #aaa; font-size: 1rem; margin-top: 5px; }
    .insight-box {
        background: white;
        border-left: 5px solid #FF6B35;
        border-radius: 8px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 💼 Employee Salary Predictor")
st.markdown("*Predict employee salary using Machine Learning + AI Insights*")
st.divider()


   

# ─── Input Form ────────────────────────────────────────────────────────────────
st.markdown("## 👤 Enter Employee Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.slider("Age", min_value=18, max_value=70, value=30, step=1)
    gender = st.selectbox("Gender", meta['genders'])
    education = st.selectbox("Education Level",
                             ["High School", "Bachelor's", "Master's", "PhD"])

with col2:
    experience = st.slider("Years of Experience", 0, 40, 5)
    job_title = st.selectbox("Job Title", sorted(meta['job_titles']))
    senior = st.selectbox("Senior Position?", [0, 1],
                          format_func=lambda x: "Yes" if x == 1 else "No")

with col3:
    country = st.selectbox("Country", sorted(meta['countries']))
    race = st.selectbox("Race", sorted(meta['races']))

st.markdown("")

# ─── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Salary"):

    # Build input row
    jt = job_title if job_title in top_15_jobs else 'Others'
    input_data = {
        'Age': age,
        'Years of Experience': experience,
        'Senior': senior,
        f'Job Title_{jt}': 1,
        f'Education Level_{education}': 1,
        f'Gender_{gender}': 1,
        f'Race_{race}': 1,
        f'Country_{country}': 1,
    }

    row = pd.DataFrame([{col: 0 for col in feature_cols}])
    for k, v in input_data.items():
        if k in row.columns:
            row[k] = v

    predicted_salary = model.predict(row)[0]
    low = predicted_salary * 0.90
    high = predicted_salary * 1.10

    # ── Result display ──
    st.markdown(f"""
    <div class="result-box">
        <p>Predicted Annual Salary</p>
        <h1>${predicted_salary:,.0f}</h1>
        <p>Salary Range: ${low:,.0f} – ${high:,.0f}</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Quick metrics ──
    m1, m2, m3 = st.columns(3)
    m1.metric("Monthly", f"${predicted_salary/12:,.0f}")
    m2.metric("Weekly",  f"${predicted_salary/52:,.0f}")
    m3.metric("Daily",   f"${predicted_salary/260:,.0f}")

    # ── AI Insights via Claude API ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("##AI-Powered Career Insights")

    profile = (
        f"Age: {age}, Gender: {gender}, Education: {education}, "
        f"Job Title: {job_title}, Years of Experience: {experience}, "
        f"Country: {country}, Senior: {'Yes' if senior else 'No'}"
    )

    prompt = f"""You are a professional HR and career advisor. A user has the following profile:
{profile}

The ML model predicts their annual salary as ${predicted_salary:,.0f}.

Please provide CONCISE insights in exactly this JSON structure (no markdown, pure JSON):
{{
  "salary_range": "Expected salary range with reasoning in 1-2 sentences",
  "key_factors": ["factor 1", "factor 2", "factor 3"],
  "career_suggestions": ["suggestion 1", "suggestion 2", "suggestion 3"],
  "skill_recommendations": ["skill 1", "skill 2", "skill 3"],
  "summary": "One paragraph summary with career advice"
}}"""

    with st.spinner("Generating AI insights..."):
        try:
            response = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"Content-Type": "application/json"},
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 1000,
                    "messages": [{"role": "user", "content": prompt}]
                },
                timeout=30
            )
            data = response.json()
            text = data['content'][0]['text']

            import json as _json
            insights = _json.loads(text)

            st.markdown(f"""
            <div class="insight-box">
            <h4> Salary Range Analysis</h4>
            <p>{insights['salary_range']}</p>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Key Factors Affecting Your Salary**")
                for f in insights['key_factors']:
                    st.markdown(f"- {f}")
                st.markdown("**🛠️ Recommended Skills**")
                for s in insights['skill_recommendations']:
                    st.markdown(f"- {s}")
            with c2:
                st.markdown("**Career Improvement Suggestions**")
                for s in insights['career_suggestions']:
                    st.markdown(f"- {s}")

            st.markdown(f"""
            <div class="insight-box">
            <h4>Career Summary</h4>
            <p>{insights['summary']}</p>
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            # Fallback static insights
            st.info("AI Insights (offline mode):")
            st.markdown(f"""
**Salary Range:** Based on your profile, the expected range is ${low:,.0f} – ${high:,.0f}.

**Key Factors:**
- Years of experience ({experience} yrs) is the strongest driver
- Education level ({education}) significantly impacts compensation
- Job title and seniority determine base pay bands

**Career Suggestions:**
- Pursue a higher degree if currently at Bachelor's level
- Aim for senior/lead roles to unlock 30-50% salary bumps
- Relocate to higher-paying markets (USA/Canada/UK)

**Skill Recommendations:**
- Cloud certifications (AWS/Azure/GCP)
- Data Science and ML skills
- Leadership and project management
""")
