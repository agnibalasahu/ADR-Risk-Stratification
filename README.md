# ADR Intelligence – Machine Learning for Adverse Drug Reaction Reported-Outcome Classification

**An explainable machine learning research prototype for classifying serious outcomes reported in adverse drug reaction (ADR) reports.**

## 1. Project Overview

ADR Intelligence is a machine learning-based application that analyses information from the FDA Adverse Event Reporting System (FAERS) and classifies serious outcomes recorded in adverse event reports.

The project applies natural language processing and supervised machine learning techniques to demographic, drug-related, and reaction-related information.

The application provides an interactive interface where users can enter report details and explore predicted outcome categories.

> **Important:** This project classifies outcomes reported in existing adverse event reports. It does not predict whether a patient will experience a future ADR, establish that a drug caused an event, or provide medical advice.

## 2. Objectives

- Analyse adverse event report information using machine learning.
- Perform multi-label classification of serious reported outcomes.
- Process structured and text-based report features.
- Explore model interpretability using explainable AI techniques.
- Develop an interactive application for demonstrating model predictions.

## 3. Dataset

The project uses quarterly FAERS-like datasets containing information from the following tables:

| Dataset table | Description |
|---|---|
| DEMO | Patient demographic and report information |
| DRUG | Drug-related information |
| REAC | Reported adverse reactions |
| OUTC | Reported patient outcomes |
| INDI | Drug indications |

The data is processed and combined using report identifiers. The latest available case version is retained for each case before model preparation.

Only reports with recorded outcome information are included in the final classification cohort.

**Dataset source:** [FDA Adverse Event Reporting System (FAERS)](https://www.fda.gov/drugs/questions-and-answers-fdas-adverse-event-reporting-system-faers)

## 4. Outcomes Classified

The model performs multi-label classification across seven serious outcome categories:

1. Death
2. Life-threatening
3. Hospitalization
4. Disability
5. Congenital anomaly
6. Required intervention
7. Other serious outcome

A single report may contain more than one outcome label.

## 5. Data Preprocessing and Feature Engineering

The preprocessing pipeline includes:

- Selecting the latest case version using CASEID.
- Combining demographic, drug, reaction, outcome, and indication information.
- Handling missing demographic information.
- Extracting numerical and categorical features.
- Applying one-hot encoding to categorical variables.
- Applying TF-IDF vectorization to text fields.
- Preparing a sparse feature matrix for model training.

### Feature categories

- **Numerical:** Age, drug counts, reaction counts, and indication counts.
- **Categorical:** Sex, country, and occupation-related information.
- **Textual:** Drug names, active ingredients, reactions, and indications.

## 6. Machine Learning Algorithms

Three supervised learning algorithms were explored during the research:

| Algorithm | Purpose |
|---|---|
| Logistic Regression | Classification using a linear decision boundary |
| Random Forest | Ensemble learning using multiple decision trees |
| XGBoost | Gradient boosting using sequential decision trees |

The final deployed multi-label classification pipeline uses **One-vs-Rest Logistic Regression**.

The initial experiments involving different algorithms did not use identical feature sets and evaluation setups. Therefore, their results should not be interpreted as a definitive, controlled comparison of model performance.

## 7. Multi-Label Classification

The final model uses the One-vs-Rest (OvR) strategy.

A separate binary classifier is trained for each outcome category. Each classifier estimates whether its corresponding outcome is present or absent.

This approach allows the system to identify multiple reported outcomes for a single adverse event report.

## 8. Explainable AI

The project explores model interpretability using **SHAP (SHapley Additive exPlanations)**.

SHAP helps examine how individual features contribute to model predictions and provides insight into the features influencing classification results.

These explanations describe model behaviour and should not be interpreted as proof of medical causation.

## 9. Model Evaluation

The final Logistic Regression pipeline was evaluated using precision, recall, and F1-score.

| Evaluation metric | Result |
|---|---:|
| Micro Precision | 69.99% |
| Micro Recall | 85.94% |
| Micro F1-score | 77.15% |
| Macro Precision | 56.67% |
| Macro Recall | 64.39% |
| Macro F1-score | 59.62% |
| Weighted F1-score | 77.52% |

**Note:** These are multi-label classification metrics, not clinical accuracy or a measure of an individual's future ADR risk. Performance varies across outcome categories, particularly for less frequent outcomes.

## 10. Application Features

- Interactive Streamlit interface.
- Report information input.
- Multi-label outcome classification.
- Prediction scores and outcome visualisations.
- Outcome summary and tabular results.
- CSV export functionality.

## 11. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- TF-IDF
- Streamlit
- Joblib

## 12. Project Structure

```text
ADR-Risk-Stratification/
│
├── app.py
├── predict.py
├── requirements.txt
│
├── outputs/
│   └── streamlit_model/
│       └── adr_model_package.joblib
│
└── README.md
```

## 13. Run Locally

### Step 1: Clone the repository

```bash
git clone https://github.com/agnibalasahu/ADR-Risk-Stratification.git
```

### Step 2: Open the project directory

```bash
cd ADR-Risk-Stratification
```

### Step 3: Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 14. Live Application

**Streamlit App:**  
https://adr-risk-stratification-wgrx6xf6vg2w244vvswz4s.streamlit.app/

**GitHub Repository:**  
https://github.com/agnibalasahu/ADR-Risk-Stratification

## 15. Limitations

- FAERS is a spontaneous reporting database and may contain missing information, reporting bias, and duplicate reports.
- A reported association does not establish that a drug caused an adverse event.
- The dataset does not provide a complete denominator of exposed patients.
- The model classifies recorded outcomes rather than predicting future ADR occurrence.
- Performance may be limited for rare outcome categories.
- Further validation and controlled model comparisons are required before drawing stronger conclusions.

## 16. Future Scope

- Explore longitudinal patient-level datasets for future ADR occurrence research.
- Develop a separate patient-level ADR prediction module if suitable data is available.
- Conduct controlled comparisons using identical features and evaluation splits.
- Investigate potential information leakage and improve model validation.
- Further improve explainability and model evaluation.

## 17. Disclaimer

ADR Intelligence is an academic research prototype developed for educational and research purposes.

It is not intended for clinical diagnosis, treatment decisions, emergency response, or direct patient care. Predictions should not replace professional medical judgement.

---

**Developed as an academic machine learning project.**
