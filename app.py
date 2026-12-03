"""ADR Intelligence - Streamlit front end.

Research prototype that classifies reported FAERS adverse-drug-reaction
outcome labels. Not a clinical decision-support tool.
"""

import html
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from predict import predict_outcomes

logger = logging.getLogger(__name__)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ADR Intelligence",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# CONSTANTS
# =========================================================

# Chart colours (the page itself is styled in CSS below).
INK = "#14213D"
MUTED = "#44546A"
WHITE = "#FFFFFF"
GREEN = "#0E9F6E"
BLUE = "#5B7CFA"

OUTCOME_NAMES = {
    "outcome_death": "Death",
    "outcome_life_threatening": "Life-threatening",
    "outcome_hospitalization": "Hospitalization",
    "outcome_disability": "Disability",
    "outcome_congenital_anomaly": "Congenital anomaly",
    "outcome_required_intervention": "Required intervention",
    "outcome_other_serious": "Other serious outcome",
}

OUTCOME_ICONS = {
    "outcome_death": "🕊️",
    "outcome_life_threatening": "🚨",
    "outcome_hospitalization": "🏥",
    "outcome_disability": "♿",
    "outcome_congenital_anomaly": "🧬",
    "outcome_required_intervention": "🩺",
    "outcome_other_serious": "📋",
}

# Thresholds selected on validation data (score >= threshold -> label predicted).
OUTCOME_THRESHOLDS = {
    "outcome_death": 0.753744,
    "outcome_life_threatening": 0.788620,
    "outcome_hospitalization": 0.430233,
    "outcome_disability": 0.920693,
    "outcome_congenital_anomaly": 0.969331,
    "outcome_required_intervention": 0.872805,
    "outcome_other_serious": 0.213319,
}

SEX_OPTIONS = {"F": "Female", "M": "Male", "UNK": "Unknown"}

SCORE_COL = "Model Score (%)"
THRESHOLD_COL = "Threshold (%)"


# =========================================================
# STYLING
# =========================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #14213D;
    --muted: #44546A;
    --line: #DCE6F2;
    --teal: #0B7F72;
    --teal-dark: #09665C;
    --teal-soft: #DDF5F0;
    --indigo: #4338CA;
    --ok: #0B7A55;
    --ok-soft: #DDF7EA;
    --no: #34508A;
    --no-soft: #E6EDFB;
}

/* ---------- page ---------- */
.stApp {
    background:
        radial-gradient(circle at 6% 0%, #DDF2FF 0, transparent 36%),
        radial-gradient(circle at 96% 6%, #FFE4EE 0, transparent 32%),
        radial-gradient(circle at 50% 100%, #E2FAEF 0, transparent 40%),
        #F7FAFF;
    color: var(--ink);
}
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp li, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px; }
hr { border-color: var(--line); }

/* ---------- hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    border-radius: 28px;
    padding: 40px 44px;
    margin-bottom: 18px;
    background: linear-gradient(135deg, #FFFFFF 0%, #EAF6FF 48%, #F0EBFF 100%);
    border: 1px solid #D6E4F5;
    box-shadow: 0 16px 40px rgba(67, 56, 202, 0.10);
}
.hero-blob { position: absolute; border-radius: 50%; opacity: 0.6; }
.hero-blob.b1 { width: 230px; height: 230px; right: -50px; top: -80px; background: #BDEBDD; }
.hero-blob.b2 { width: 150px; height: 150px; right: 150px; bottom: -70px; background: #FFD6E1; }
.hero-blob.b3 { width: 90px; height: 90px; right: 330px; top: 22px; background: #FFE9A8; }
.hero-content { position: relative; z-index: 1; max-width: 780px; }
.hero-badge {
    display: inline-block;
    background: #FFFFFF;
    color: var(--teal-dark);
    border: 1px solid #BFE8E0;
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 14px;
}
.hero-title {
    font-size: 44px;
    line-height: 1.1;
    font-weight: 800;
    color: var(--ink);
    margin-bottom: 10px;
}
.hero-title span {
    background: linear-gradient(90deg, var(--teal), var(--indigo));
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle { color: var(--muted); font-size: 16px; line-height: 1.5; margin-bottom: 18px; }
.hero-tag {
    display: inline-block;
    background: #FFFFFF;
    color: var(--ink);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 6px 14px;
    margin: 0 8px 6px 0;
    font-size: 13px;
    font-weight: 600;
}

/* ---------- how-it-works steps ---------- */
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 0 0 6px; }
.step {
    display: flex;
    gap: 14px;
    align-items: flex-start;
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 16px 18px;
    box-shadow: 0 4px 14px rgba(20, 33, 61, 0.05);
}
.step-num {
    flex: none;
    width: 34px;
    height: 34px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    font-weight: 800;
    color: #FFFFFF;
    background: linear-gradient(135deg, var(--teal), var(--indigo));
}
.step b { display: block; color: var(--ink); font-size: 14px; margin-bottom: 2px; }
.step span { color: var(--muted); font-size: 13px; line-height: 1.4; }

/* ---------- section headings ---------- */
.section-head { display: flex; align-items: center; gap: 12px; margin: 30px 0 4px; }
.section-icon {
    width: 40px;
    height: 40px;
    border-radius: 13px;
    display: grid;
    place-items: center;
    font-size: 20px;
    background: var(--teal-soft);
    border: 1px solid #BFE8E0;
}
.section-title { font-size: 22px; font-weight: 800; color: var(--ink); }
.section-description { color: var(--muted); font-size: 14px; margin: 0 0 16px 52px; }

/* ---------- form ---------- */
div[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid var(--line);
    border-radius: 22px;
    padding: 18px;
    box-shadow: 0 10px 30px rgba(20, 33, 61, 0.06);
}
div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-left: 5px solid var(--teal);
    border-radius: 16px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(20, 33, 61, 0.03);
}
div[data-testid="stExpander"] details,
div[data-testid="stExpander"] summary {
    background: #FFFFFF !important;
    color: var(--ink) !important;
    font-weight: 700;
}
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary span,
div[data-testid="stExpander"] summary svg {
    color: var(--ink) !important;
    fill: var(--ink) !important;
}

/* labels and body text: explicit so dark mode cannot wash them out */
label, label p,
div[data-testid="stWidgetLabel"] p,
div[data-testid="stCheckbox"] p {
    color: var(--ink) !important;
    font-weight: 600;
}
.stMarkdown p, .stMarkdown li,
div[data-testid="stCaptionContainer"] { color: var(--muted) !important; }
.stMarkdown strong { color: var(--ink); }

/* inputs */
.stTextInput input, .stNumberInput input, .stTextArea textarea {
    background-color: #FFFFFF !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    border: 1px solid #C9D8EA !important;
    border-radius: 12px;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {
    color: #6B7C93 !important;
    -webkit-text-fill-color: #6B7C93 !important;
    opacity: 1;
}
.stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 3px rgba(11, 127, 114, 0.18) !important;
}
.stNumberInput button { background: #EEF3F9 !important; color: var(--ink) !important; }
.stNumberInput button svg { fill: var(--ink) !important; }
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: var(--ink) !important;
    border: 1px solid #C9D8EA !important;
    border-radius: 12px;
}
.stSelectbox div[data-baseweb="select"] span,
.stSelectbox div[data-baseweb="select"] svg { color: var(--ink) !important; fill: var(--ink) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li {
    background: #FFFFFF !important;
    color: var(--ink) !important;
}

/* ---------- buttons ---------- */
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(90deg, var(--teal), var(--indigo));
    color: #FFFFFF !important;
    border: none;
    border-radius: 999px;
    padding: 12px 28px;
    font-weight: 700;
    font-size: 16px;
    min-height: 50px;
    box-shadow: 0 8px 20px rgba(67, 56, 202, 0.22);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button p, .stFormSubmitButton > button p { color: #FFFFFF !important; }
.stButton > button:hover, .stFormSubmitButton > button:hover {
    color: #FFFFFF !important;
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(67, 56, 202, 0.30);
}
.stDownloadButton > button {
    background: #FFFFFF;
    color: var(--teal-dark) !important;
    border: 2px solid var(--teal);
    border-radius: 999px;
    padding: 10px 22px;
    font-weight: 700;
}
.stDownloadButton > button p { color: var(--teal-dark) !important; }
.stDownloadButton > button:hover { background: var(--teal-soft); border-color: var(--teal-dark); }

/* ---------- metrics ---------- */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 18px 20px;
    border: 1px solid var(--line);
    border-radius: 18px;
    box-shadow: 0 6px 18px rgba(20, 33, 61, 0.05);
}
div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 13px;
    font-weight: 600;
}
div[data-testid="stMetricValue"] { color: var(--ink) !important; font-weight: 800; }

/* ---------- chips ---------- */
.chips { margin: 14px 0 4px; }
.chip {
    display: inline-block;
    padding: 6px 14px;
    margin: 0 8px 8px 0;
    border-radius: 999px;
    background: var(--ok-soft);
    color: var(--ok);
    border: 1px solid #B5E8CE;
    font-weight: 700;
    font-size: 13px;
}
.chips-label { color: var(--ink); font-weight: 700; font-size: 14px; margin-right: 10px; }

/* ---------- outcome scorecards ---------- */
.cards {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
    gap: 16px;
    margin: 6px 0 8px;
}
.oc {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 18px 20px 16px;
    box-shadow: 0 6px 18px rgba(20, 33, 61, 0.05);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.oc:hover { transform: translateY(-3px); box-shadow: 0 12px 26px rgba(20, 33, 61, 0.09); }
.oc-yes { border-top: 5px solid #0E9F6E; background: linear-gradient(180deg, #F2FCF7 0%, #FFFFFF 55%); }
.oc-no { border-top: 5px solid #5B7CFA; background: linear-gradient(180deg, #F2F6FF 0%, #FFFFFF 55%); }
.oc-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.oc-icon { font-size: 26px; }
.oc-badge { font-size: 12px; font-weight: 700; padding: 4px 10px; border-radius: 999px; }
.oc-badge.yes { background: var(--ok-soft); color: var(--ok); }
.oc-badge.no { background: var(--no-soft); color: var(--no); }
.oc-name { color: var(--ink); font-weight: 700; font-size: 15px; margin-bottom: 2px; }
.oc-score { color: var(--ink); font-weight: 800; font-size: 34px; line-height: 1.15; margin-bottom: 10px; }
.oc-score small { font-size: 16px; color: var(--muted); font-weight: 700; margin-left: 2px; }
.meter { position: relative; height: 12px; border-radius: 999px; background: #E8EEF6; }
.meter-fill { height: 100%; border-radius: 999px; }
.oc-yes .meter-fill { background: linear-gradient(90deg, #5FD3A5, #0E9F6E); }
.oc-no .meter-fill { background: linear-gradient(90deg, #9DB4FF, #5B7CFA); }
.meter-tick {
    position: absolute;
    top: -5px;
    width: 3px;
    height: 22px;
    margin-left: -1px;
    border-radius: 2px;
    background: var(--ink);
}
.oc-foot { color: var(--muted); font-size: 12.5px; font-weight: 600; margin-top: 10px; }
.legend-note { color: var(--muted); font-size: 13px; margin: 4px 0 6px; }

/* ---------- misc panels ---------- */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
}
.info-panel {
    background: #FFFFFF;
    border: 1px solid #BFE8E0;
    border-left: 5px solid var(--teal);
    padding: 15px 18px;
    border-radius: 14px;
    color: var(--ink);
    font-size: 14px;
    line-height: 1.5;
    margin-top: 16px;
}
.disclaimer {
    background: #FFF6DD;
    border: 1px solid #F1D98E;
    border-left: 5px solid #E0A800;
    padding: 14px 18px;
    border-radius: 14px;
    color: #5E4200;
    font-size: 13.5px;
    line-height: 1.5;
    margin-top: 18px;
}
.app-footer {
    text-align: center;
    color: var(--muted);
    font-size: 12.5px;
    padding: 24px 0 8px;
    border-top: 1px solid var(--line);
    margin-top: 35px;
}

/* ---------- mobile ---------- */
@media (max-width: 768px) {
    .hero { padding: 26px 22px; }
    .hero-title { font-size: 32px; }
    .steps { grid-template-columns: 1fr; }
    .section-description { margin-left: 0; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
"""


def md_html(markup: str) -> None:
    """Render HTML with whitespace flattened so Markdown never treats it as code."""
    flat = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


def inject_css() -> None:
    flat = "\n".join(line.strip() for line in CSS.splitlines() if line.strip())
    st.markdown(f"<style>{flat}</style>", unsafe_allow_html=True)


def section(title: str, description: str = "", icon: str = "✨") -> None:
    md_html(
        f"""
        <div class="section-head">
            <div class="section-icon">{icon}</div>
            <div class="section-title">{html.escape(title)}</div>
        </div>
        """
    )
    if description:
        md_html(f'<div class="section-description">{html.escape(description)}</div>')


# =========================================================
# STATIC PAGE SECTIONS
# =========================================================

def render_header() -> None:
    md_html(
        """
        <div class="hero">
            <div class="hero-blob b1"></div>
            <div class="hero-blob b2"></div>
            <div class="hero-blob b3"></div>
            <div class="hero-content">
                <div class="hero-badge">💊 Research prototype</div>
                <div class="hero-title">ADR <span>Intelligence</span></div>
                <div class="hero-subtitle">
                    Machine Learning for Adverse Drug Reaction
                    Reported-Outcome Classification
                </div>
                <span class="hero-tag">🤖 AI-Powered Research Prototype</span>
                <span class="hero-tag">🏷️ Multi-Label Classification</span>
                <span class="hero-tag">🗂️ FAERS Reports</span>
            </div>
        </div>
        <div class="steps">
            <div class="step">
                <div class="step-num">1</div>
                <div><b>Describe the report</b>
                <span>Enter patient, drug, reaction and indication details.</span></div>
            </div>
            <div class="step">
                <div class="step-num">2</div>
                <div><b>Model scores 7 outcomes</b>
                <span>A multi-label model scores every reported outcome.</span></div>
            </div>
            <div class="step">
                <div class="step-num">3</div>
                <div><b>Thresholds set the labels</b>
                <span>Each outcome has its own cut-off for a predicted label.</span></div>
            </div>
        </div>
        <div class="info-panel">
            <b>About this platform</b><br>
            ADR Intelligence uses machine learning to classify reported
            adverse drug reaction outcome labels from structured patient,
            drug, reaction and indication information.
        </div>
        """
    )


def render_disclaimer() -> None:
    md_html(
        """
        <div class="disclaimer">
            <b>Research &amp; Medical Disclaimer</b><br>
            This application is an academic machine learning research
            prototype. It classifies reported FAERS outcome labels and does
            not diagnose medical conditions or estimate an individual's
            future medical risk. Model scores are not calibrated clinical
            probabilities. Do not use these results for diagnosis,
            treatment, or medical decisions.
        </div>
        """
    )


def render_footer() -> None:
    md_html(
        """
        <div class="app-footer">
            <b>ADR Intelligence</b><br>
            Academic Machine Learning Research Prototype<br>
            FAERS Spontaneous Reporting Data | Not for Clinical Decision-Making
        </div>
        """
    )


# =========================================================
# INPUT FORM
# =========================================================

def render_form() -> tuple[bool, dict]:
    """Draw the input form. Returns (submitted, raw field values)."""
    section(
        "Patient & Report Information",
        "Enter the available information to generate outcome classification.",
        "📝",
    )

    with st.form("adr_form"):
        with st.expander("👤 Patient Information", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                age_missing = st.checkbox("Age not reported")
                age = st.number_input(
                    "Age (years)",
                    min_value=0,
                    max_value=120,
                    value=61,
                    help="Ignored when 'Age not reported' is ticked.",
                )
            with col2:
                sex = st.selectbox(
                    "Sex",
                    list(SEX_OPTIONS),
                    format_func=SEX_OPTIONS.get,
                )
            with col3:
                country = st.text_input(
                    "Reporting country code",
                    value="US",
                    help="Two-letter country code, e.g. US, IN, GB.",
                )
            occupation = st.text_input("Reporter occupation code", value="HP")

        with st.expander("💊 Drug Information", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                drug_names = st.text_area(
                    "Drug names", placeholder="Example: PARACETAMOL"
                )
                active_ingredients = st.text_area(
                    "Active ingredients", placeholder="Example: PARACETAMOL"
                )
            with col2:
                drug_count = st.number_input("Total number of drugs", min_value=0, value=2)
                primary_suspect_count = st.number_input(
                    "Primary suspect drugs", min_value=0, value=1
                )
                secondary_suspect_count = st.number_input(
                    "Secondary suspect drugs", min_value=0, value=1
                )
                concomitant_count = st.number_input(
                    "Concomitant drugs", min_value=0, value=0
                )
                interacting_count = st.number_input(
                    "Interacting drugs", min_value=0, value=0
                )

        with st.expander("⚠️ Reaction Information", expanded=True):
            col1, col2 = st.columns([2, 1])
            with col1:
                reactions = st.text_area(
                    "Reported reaction descriptions", placeholder="Example: NAUSEA"
                )
            with col2:
                reaction_count = st.number_input(
                    "Number of reported reactions", min_value=0, value=1
                )

        with st.expander("🩺 Medical Indication Information"):
            col1, col2 = st.columns([2, 1])
            with col1:
                indications = st.text_area(
                    "Reported drug indications", placeholder="Example: PAIN"
                )
            with col2:
                indication_count = st.number_input(
                    "Number of reported indications", min_value=0, value=1
                )

        submitted = st.form_submit_button(
            "✨ Generate Outcome Classification", use_container_width=True
        )

    values = {
        "age": age,
        "age_missing": age_missing,
        "sex": sex,
        "country": country,
        "occupation": occupation,
        "drug_names": drug_names,
        "active_ingredients": active_ingredients,
        "drug_count": drug_count,
        "primary_suspect_count": primary_suspect_count,
        "secondary_suspect_count": secondary_suspect_count,
        "concomitant_count": concomitant_count,
        "interacting_count": interacting_count,
        "reactions": reactions,
        "reaction_count": reaction_count,
        "indications": indications,
        "indication_count": indication_count,
    }
    return submitted, values


def validate_inputs(v: dict) -> tuple[list[str], list[str]]:
    """Return (blocking errors, non-blocking warnings)."""
    errors, warnings = [], []

    if not v["drug_names"].strip():
        errors.append("Please enter at least one drug name.")
    if not v["reactions"].strip():
        errors.append("Please enter at least one reported reaction.")

    role_total = (
        v["primary_suspect_count"]
        + v["secondary_suspect_count"]
        + v["concomitant_count"]
        + v["interacting_count"]
    )
    if role_total > v["drug_count"]:
        warnings.append(
            f"Drug role counts add up to {role_total}, which is more than the "
            f"total number of drugs ({v['drug_count']}). Please check the counts."
        )
    if v["drug_names"].strip() and v["drug_count"] == 0:
        warnings.append("Drug names were entered but the total number of drugs is 0.")
    if v["reactions"].strip() and v["reaction_count"] == 0:
        warnings.append("Reactions were entered but the number of reactions is 0.")

    country = v["country"].strip()
    if country and not (len(country) == 2 and country.isalpha()):
        warnings.append(
            "Reporting country is usually a two-letter code (e.g. US). "
            "Other values may be treated as unseen by the model."
        )

    return errors, warnings


def build_patient_data(v: dict) -> dict:
    return {
        "age_years": float("nan") if v["age_missing"] else v["age"],
        "age_missing": int(v["age_missing"]),
        "drug_count": v["drug_count"],
        "primary_suspect_count": v["primary_suspect_count"],
        "secondary_suspect_count": v["secondary_suspect_count"],
        "concomitant_count": v["concomitant_count"],
        "interacting_count": v["interacting_count"],
        "reaction_count": v["reaction_count"],
        "indication_count": v["indication_count"],
        "sex": v["sex"],
        "occr_country": v["country"].strip().upper() or "Unknown",
        "occp_cod": v["occupation"].strip().upper() or "Unknown",
        "drug_names": v["drug_names"].strip(),
        "active_ingredients": v["active_ingredients"].strip(),
        "reactions": v["reactions"].strip(),
        "indications": v["indications"].strip(),
    }


# =========================================================
# RESULTS
# =========================================================

def format_results(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw model output into a display-ready, sorted table."""
    df = raw.copy()
    df["Outcome_Code"] = df["Outcome"]
    df["Outcome"] = df["Outcome_Code"].map(OUTCOME_NAMES).fillna(df["Outcome_Code"])
    df[SCORE_COL] = df["Probability"] * 100
    df[THRESHOLD_COL] = df["Outcome_Code"].map(OUTCOME_THRESHOLDS) * 100
    df["Score - Threshold (pp)"] = df[SCORE_COL] - df[THRESHOLD_COL]
    df["Classification"] = df["Predicted_Label"].map(
        {1: "Label predicted", 0: "Label not predicted"}
    )
    return df.sort_values(SCORE_COL, ascending=False).reset_index(drop=True)


def outcome_card(row: pd.Series) -> str:
    """HTML for one outcome scorecard (single line, no blank lines)."""
    predicted = int(row["Predicted_Label"]) == 1
    state = "yes" if predicted else "no"
    score = float(row[SCORE_COL])
    thr = row[THRESHOLD_COL]
    has_thr = pd.notna(thr)

    fill = max(1.0, min(score, 100.0))
    tick = (
        f'<div class="meter-tick" style="left:{min(max(float(thr), 0.0), 100.0):.2f}%"></div>'
        if has_thr
        else ""
    )
    thr_text = f"Threshold {float(thr):.2f}%" if has_thr else "Threshold not available"
    icon = OUTCOME_ICONS.get(row["Outcome_Code"], "🔹")
    badge = "✔ Label predicted" if predicted else "Not predicted"

    return (
        f'<div class="oc oc-{state}">'
        f'<div class="oc-top"><span class="oc-icon">{icon}</span>'
        f'<span class="oc-badge {state}">{badge}</span></div>'
        f'<div class="oc-name">{html.escape(str(row["Outcome"]))}</div>'
        f'<div class="oc-score">{score:.2f}<small>%</small></div>'
        f'<div class="meter"><div class="meter-fill" style="width:{fill:.2f}%"></div>{tick}</div>'
        f'<div class="oc-foot">{thr_text}</div>'
        f"</div>"
    )


def build_chart(df: pd.DataFrame):
    """Horizontal bar chart of scores with a marker for each threshold."""
    plot_df = df.iloc[::-1].reset_index(drop=True)  # highest score at the top
    y = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)

    colors = [GREEN if p == 1 else BLUE for p in plot_df["Predicted_Label"]]
    ax.barh(y, plot_df[SCORE_COL], color=colors, height=0.58)

    for yi, score, thr in zip(y, plot_df[SCORE_COL], plot_df[THRESHOLD_COL]):
        has_thr = pd.notna(thr)
        if has_thr:
            ax.plot([thr, thr], [yi - 0.38, yi + 0.38], color=INK, linewidth=2)
        ax.text(
            max(score, thr if has_thr else 0) + 1.5,
            yi,
            f"{score:.2f}%",
            va="center",
            fontsize=9,
            color=INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["Outcome"])
    ax.set_xlim(0, 112)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel("Model Score (%)", fontsize=11, color=MUTED, labelpad=12)
    ax.set_title(
        "Reported Outcome Label Scores",
        fontsize=15,
        fontweight="bold",
        color=INK,
        pad=18,
    )
    ax.tick_params(axis="both", labelsize=10, colors=INK)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.legend(
        handles=[
            Patch(color=GREEN, label="Label predicted"),
            Patch(color=BLUE, label="Label not predicted"),
            Line2D([0], [0], color=INK, linewidth=2, label="Outcome threshold"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    fig.tight_layout()
    return fig


def render_results(results: pd.DataFrame) -> None:
    predicted = results[results["Predicted_Label"] == 1]
    top = results.iloc[0]

    st.markdown("---")
    section(
        "Classification Overview",
        "Summary of the model output across seven reported outcome categories.",
        "🎯",
    )
    st.success("Classification completed successfully.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Labels Predicted", f"{len(predicted)} / {len(results)}")
    col2.metric("Highest-Scoring Outcome", top["Outcome"])
    col3.metric("Highest Model Score", f"{top[SCORE_COL]:.2f}%")

    if predicted.empty:
        st.info("No outcome label reached its classification threshold.")
    else:
        chips = "".join(
            f'<span class="chip">{html.escape(str(name))}</span>'
            for name in predicted["Outcome"]
        )
        md_html(
            f'<div class="chips"><span class="chips-label">Predicted labels:</span>{chips}</div>'
        )

    section(
        "Outcome Scorecards",
        "Each card shows the model score against that outcome's own threshold.",
        "🧩",
    )
    md_html(
        '<div class="legend-note">The dark tick on each meter marks the threshold. '
        "A label is predicted when the filled bar reaches it. "
        "Scores are not clinical risk estimates.</div>"
    )
    cards = "".join(outcome_card(row) for _, row in results.iterrows())
    md_html(f'<div class="cards">{cards}</div>')

    with st.expander("📊 View bar chart"):
        fig = build_chart(results)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    section("Detailed Classification Results", "", "📋")
    table = results[
        ["Outcome", SCORE_COL, THRESHOLD_COL, "Score - Threshold (pp)", "Classification"]
    ].round(2)
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download Classification Results",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="adr_classification_results.csv",
        mime="text/csv",
    )

    with st.expander("ℹ️ Understanding the Results"):
        st.markdown(
            """
            **1. Model Score**
            The score is the Logistic Regression model output for a reported
            FAERS outcome label.

            **2. Classification Threshold**
            Each outcome has its own threshold selected using validation data.

            **3. Predicted Label**
            A label is predicted when its model score is greater than or
            equal to its threshold.

            **4. Multiple Labels**
            This is a multi-label classification system, so several outcome
            labels can be predicted for the same report.

            **5. Not Predicted**
            A label not predicted does not establish that the corresponding
            outcome did not occur.
            """
        )

    render_disclaimer()


# =========================================================
# MAIN
# =========================================================

def main() -> None:
    inject_css()
    render_header()

    submitted, values = render_form()

    if submitted:
        errors, warnings = validate_inputs(values)

        for message in errors:
            st.error(message)
        for message in warnings:
            st.warning(message)

        if not errors:
            try:
                with st.spinner("Analyzing report and generating classifications..."):
                    raw = predict_outcomes(build_patient_data(values))
                # Stored so results survive reruns (e.g. clicking Download).
                st.session_state["results"] = format_results(raw)
            except Exception as exc:
                logger.exception("Prediction failed")
                st.session_state.pop("results", None)
                st.error("An error occurred while generating the classification.")
                with st.expander("Technical details"):
                    st.exception(exc)

    if "results" in st.session_state:
        render_results(st.session_state["results"])

    render_footer()


main()