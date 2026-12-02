
import joblib
import pandas as pd
from scipy.sparse import hstack, csr_matrix

MODEL_PATH = "outputs/streamlit_model/adr_model_package.joblib"

package = joblib.load(MODEL_PATH)

model = package["model"]
age_imputer = package["age_imputer"]
categorical_encoder = package["categorical_encoder"]
text_vectorizers = package["text_vectorizers"]
thresholds = package["thresholds"]

numerical_features = package["numerical_features"]
categorical_features = package["categorical_features"]
text_features = package["text_features"]
target_columns = package["target_columns"]


def predict_outcomes(patient_data):

    df = pd.DataFrame([patient_data])

    # Numerical preprocessing
    X_num = df[numerical_features].copy()
    X_num["age_years"] = age_imputer.transform(
        X_num[["age_years"]]
    ).ravel()

    X_num = csr_matrix(X_num.astype(float).values)

    # Categorical preprocessing
    X_cat = categorical_encoder.transform(
        df[categorical_features]
    )

    # Text preprocessing
    text_matrices = []

    for feature in text_features:
        text_values = df[feature].fillna("").astype(str)
        matrix = text_vectorizers[feature].transform(text_values)
        text_matrices.append(matrix)

    # Combine features in training order
    X_final = hstack(
        [X_num, X_cat] + text_matrices,
        format="csr"
    )

    # Predict probabilities
    probabilities = model.predict_proba(X_final)[0]

    # Apply optimized thresholds
    predictions = (probabilities >= thresholds).astype(int)

    results = pd.DataFrame({
        "Outcome": target_columns,
        "Probability": probabilities,
        "Predicted_Label": predictions
    })

    return results
