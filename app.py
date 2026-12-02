
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from predict import predict_outcomes


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ADR Intelligence",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 2. OUTCOME NAMES AND THRESHOLDS
# =====================================================

outcome_names = {
    "outcome_death": "Death",
    "outcome_life_threatening": "Life-threatening",
    "outcome_hospitalization": "Hospitalization",
    "outcome_disability": "Disability",
    "outcome_congenital_anomaly": "Congenital anomaly",
    "outcome_required_intervention": "Required intervention",
    "outcome_other_serious": "Other serious outcome"
}

outcome_thresholds = {
    "outcome_death": 0.753744,
    "outcome_life_threatening": 0.788620,
    "outcome_hospitalization": 0.430233,
    "outcome_disability": 0.920693,
    "outcome_congenital_anomaly": 0.969331,
    "outcome_required_intervention": 0.872805,
    "outcome_other_serious": 0.213319
}


# =====================================================
# 3. CUSTOM UI
# =====================================================

st.markdown("""
<style>

.stApp {
    background: #0B1220;
    color: #F1F5F9;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -1px;
}

.subtitle {
    font-size: 16px;
    color: #94A3B8;
    margin-bottom: 25px;
}

.section-title {
    font-size: 24px;
    font-weight: 750;
    color: #F1F5F9;
    margin-top: 15px;
    margin-bottom: 20px;
}

.metric-card {
    background: linear-gradient(145deg, #1E293B, #172033);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 22px;
    min-height: 125px;
}

.metric-label {
    color: #A5B4C8;
    font-size: 14px;
    margin-bottom: 12px;
}

.metric-value {
    color: #F8FAFC;
    font-size: 31px;
    font-weight: 800;
}

.panel {
    background: #172235;
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 18px;
}

div[data-testid="stExpander"] {
    background: #172235;
    border: 1px solid #334155;
    border-radius: 12px;
    margin-bottom: 12px;
}

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #2563EB, #0EA5E9);
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #0284C7);
    color: white;
}

.footer {
    text-align: center;
    color: #8493A8;
    font-size: 13px;
    padding: 25px 0;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">💊 ADR Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Explainable Machine Learning for Adverse Drug Reaction '
    'Reported-Outcome Classification'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="panel">
    <b style="color:#60A5FA;">RESEARCH PROTOTYPE</b>
    <p style="color:#CBD5E1; margin-bottom:0;">
        This application classifies reported FAERS outcome labels.
        It is not a clinical diagnostic tool and does not estimate
        an individual's future medical risk.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()


# =====================================================
# 5. INPUT FORM
# =====================================================

st.markdown(
    '<div class="section-title">Patient and Report Information</div>',
    unsafe_allow_html=True
)

with st.form("adr_form"):

    with st.expander("👤 Patient Information", expanded=True):

        c1, c2, c3 = st.columns(3)

        with c1:
            age_missing = st.checkbox("Age not reported")

            age = st.number_input(
                "Age (years)",
                min_value=0,
                max_value=120,
                value=61,
                disabled=age_missing
            )

        with c2:
            sex = st.selectbox("Sex", ["F", "M", "UNK"])

        with c3:
            country = st.text_input(
                "Reporting country code",
                value="US"
            )

        occupation = st.text_input(
            "Reporter occupation code",
            value="HP"
        )

    with st.expander("💊 Drug Information", expanded=True):

        c1, c2 = st.columns(2)

        with c1:
            drug_names = st.text_area(
                "Drug names",
                placeholder="Example: PARACETAMOL"
            )

            active_ingredients = st.text_area(
                "Active ingredients",
                placeholder="Example: PARACETAMOL"
            )

            drug_count = st.number_input(
                "Total number of drugs",
                min_value=0,
                value=2
            )

        with c2:
            primary_suspect_count = st.number_input(
                "Primary suspect drugs",
                min_value=0,
                value=1
            )

            secondary_suspect_count = st.number_input(
                "Secondary suspect drugs",
                min_value=0,
                value=1
            )

            concomitant_count = st.number_input(
                "Concomitant drugs",
                min_value=0,
                value=0
            )

            interacting_count = st.number_input(
                "Interacting drugs",
                min_value=0,
                value=0
            )

    with st.expander("⚠️ Reaction Information", expanded=True):

        reactions = st.text_area(
            "Reported reaction descriptions",
            placeholder="Example: NAUSEA"
        )

        reaction_count = st.number_input(
            "Number of reported reactions",
            min_value=0,
            value=1
        )

    with st.expander("📋 Medical Indication Information"):

        indications = st.text_area(
            "Reported drug indications",
            placeholder="Example: PAIN"
        )

        indication_count = st.number_input(
            "Number of reported indications",
            min_value=0,
            value=1
        )

    submitted = st.form_submit_button(
        "✨ Generate Outcome Classification"
    )


# =====================================================
# 6. PREDICTION
# =====================================================

if submitted:

    if not drug_names.strip():
        st.error("Please enter at least one drug name.")

    elif not reactions.strip():
        st.error("Please enter the reported reaction description.")

    else:

        try:

            patient_data = {
                "age_years": float("nan") if age_missing else age,
                "age_missing": int(age_missing),
                "drug_count": drug_count,
                "primary_suspect_count": primary_suspect_count,
                "secondary_suspect_count": secondary_suspect_count,
                "concomitant_count": concomitant_count,
                "interacting_count": interacting_count,
                "reaction_count": reaction_count,
                "indication_count": indication_count,
                "sex": sex,
                "occr_country": country.strip().upper() or "Unknown",
                "occp_cod": occupation.strip().upper() or "Unknown",
                "drug_names": drug_names,
                "active_ingredients": active_ingredients,
                "reactions": reactions,
                "indications": indications
            }

            with st.spinner("Running classification model..."):
                results = predict_outcomes(patient_data)

            results = results.copy()

            # Preserve original outcome codes
            results["Outcome_Code"] = results["Outcome"]

            # Match outcome-specific thresholds
            results["Threshold (%)"] = (
                results["Outcome_Code"]
                .map(outcome_thresholds) * 100
            )

            if results["Threshold (%)"].isna().any():
                raise ValueError(
                    "A threshold is missing for one or more outcomes. "
                    "Check the outcome codes returned by predict.py."
                )

            # Display names
            results["Outcome"] = (
                results["Outcome_Code"]
                .map(outcome_names)
                .fillna(results["Outcome_Code"])
            )

            # Convert scores into percentages
            results["Probability (%)"] = (
                results["Probability"] * 100
            )

            # Classification labels
            results["Classification"] = (
                results["Predicted_Label"].map({
                    1: "Label predicted",
                    0: "Label not predicted"
                })
            )

            # Sort by model score
            results = results.sort_values(
                "Probability (%)",
                ascending=False
            ).reset_index(drop=True)

            predicted_count = int(
                results["Predicted_Label"].sum()
            )

            highest_score = results["Probability (%)"].max()

            st.success("Classification completed successfully!")

            st.divider()


            # =================================================
            # 7. CLASSIFICATION OVERVIEW
            # =================================================

            st.markdown(
                '<div class="section-title">Classification Overview</div>',
                unsafe_allow_html=True
            )

            m1, m2, m3 = st.columns(3)

            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Outcome labels predicted</div>
                    <div class="metric-value">{predicted_count} / 7</div>
                </div>
                """, unsafe_allow_html=True)

            with m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Highest model score</div>
                    <div class="metric-value">{highest_score:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with m3:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-label">Outcome categories</div>
                    <div class="metric-value">7</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)


            # =================================================
            # 8. OUTCOME SCORE CHART
            # =================================================

            st.markdown(
                '<div class="section-title">Outcome Score Visualization</div>',
                unsafe_allow_html=True
            )

            chart_results = results.sort_values(
                "Probability (%)",
                ascending=True
            )

            fig, ax = plt.subplots(figsize=(13, 6))

            fig.patch.set_facecolor("#172235")
            ax.set_facecolor("#172235")

            colors = [
                "#22C55E" if label == 1 else "#38BDF8"
                for label in chart_results["Predicted_Label"]
            ]

            bars = ax.barh(
                chart_results["Outcome"],
                chart_results["Probability (%)"],
                color=colors,
                height=0.58
            )

            for bar, value in zip(
                bars,
                chart_results["Probability (%)"]
            ):
                ax.text(
                    min(value + 1.2, 96),
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.2f}%",
                    va="center",
                    color="#F8FAFC",
                    fontsize=10,
                    fontweight="bold"
                )

            ax.set_xlim(0, 110)
            ax.set_xticks(np.arange(0, 101, 20))

            ax.set_xlabel(
                "Model score (%)",
                color="#CBD5E1",
                fontsize=11,
                labelpad=12
            )

            ax.tick_params(axis="x", colors="#CBD5E1")
            ax.tick_params(axis="y", colors="#F1F5F9", labelsize=11)

            ax.xaxis.grid(
                True,
                linestyle="--",
                alpha=0.18,
                color="#94A3B8"
            )

            ax.set_axisbelow(True)

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_title(
                "Reported Outcome Label Scores",
                color="#F8FAFC",
                fontsize=17,
                fontweight="bold",
                pad=20
            )

            plt.tight_layout()

            st.pyplot(fig, use_container_width=True)

            plt.close(fig)

            st.caption(
                "Green = label predicted | Blue = label not predicted. "
                "Bar length represents the model score, not a clinical risk estimate."
            )


            # =================================================
            # 9. DETAILED RESULTS TABLE
            # =================================================

            st.markdown(
                '<div class="section-title">Detailed Classification Results</div>',
                unsafe_allow_html=True
            )

            display_table = results[
                [
                    "Outcome",
                    "Probability (%)",
                    "Threshold (%)",
                    "Classification"
                ]
            ].copy()

            display_table["Probability (%)"] = (
                display_table["Probability (%)"].round(2)
            )

            display_table["Threshold (%)"] = (
                display_table["Threshold (%)"].round(2)
            )

            st.dataframe(
                display_table,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "A label is predicted when its model score is greater than "
                "or equal to its outcome-specific threshold."
            )


            # =================================================
            # 10. DOWNLOAD RESULTS
            # =================================================

            csv_data = display_table.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Results",
                data=csv_data,
                file_name="adr_classification_results.csv",
                mime="text/csv"
            )


            # =================================================
            # 11. UNDERSTANDING THE RESULTS
            # =================================================

            st.markdown(
                '<div class="section-title">Understanding the Results</div>',
                unsafe_allow_html=True
            )

            with st.container(border=True):

                st.markdown(
                    "**🔹 Model score:** Output score of the Logistic "
                    "Regression model for a reported FAERS outcome label."
                )

                st.markdown(
                    "**🔹 Classification threshold:** Outcome-specific "
                    "cutoff selected using validation data."
                )

                st.markdown(
                    "**🔹 Predicted label:** The model score meets or "
                    "exceeds its classification threshold."
                )

                st.markdown(
                    "**🔹 Multiple labels:** More than one outcome label "
                    "may be predicted for a report."
                )

                st.markdown(
                    "**🔹 Not predicted:** Does not establish that the "
                    "outcome did not occur."
                )

            st.warning(
                "These scores are not calibrated clinical risk estimates "
                "and must not be used for diagnosis or medical decisions."
            )


        except Exception as e:
            st.error(f"Prediction error: {e}")


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer">
    <b>ADR Intelligence</b><br>
    Academic Machine Learning Research Prototype<br>
    FAERS Spontaneous Reporting Data | Not for Clinical Decision-Making
</div>
""", unsafe_allow_html=True)
