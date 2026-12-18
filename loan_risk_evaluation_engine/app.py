
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data_pipeline import load_dataset
from src.model import train_models, load_models
from src.finance import (
    calculate_emi,
    affordability,
    maximum_affordable_principal,
)
from src.agent import utility_agent
from src.database import initialize_db, save_evaluation, get_history
from src.ai_explainer import explain_result


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loan_data.csv"
HISTORICAL_DATA_PATH = BASE_DIR / "data" / "synthetic_historical_loan_dataset.csv"
MODEL_DIR = str(BASE_DIR / "models")

st.set_page_config(
    page_title="Loan Risk Evaluation Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main {background:#f6f8fc}
    .block-container {padding-top:1.6rem; padding-bottom:2rem}
    .hero {
        padding:1.35rem 1.6rem;
        border-radius:18px;
        background:linear-gradient(115deg,#102a43,#176b87);
        color:white;
    }
    .hero h1 {color:white;margin:0;font-size:2rem}
    .hero p {color:#e5f3f8;margin:.45rem 0 0}
    div[data-testid="stMetric"] {
        background:white;
        padding:14px;
        border-radius:12px;
        border:1px solid #e7edf4;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def get_data():
    return load_dataset(DATA_PATH)


@st.cache_data
def get_historical_data():
    if not HISTORICAL_DATA_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(HISTORICAL_DATA_PATH)


@st.cache_resource
def get_trained():
    dataset = get_data()
    saved_models = load_models(MODEL_DIR)

    if saved_models is None:
        return train_models(dataset, MODEL_DIR)

    # Calculate current dataset metrics while retaining
    # the saved models for applicant prediction.
    _, model_metrics = train_models(dataset, MODEL_DIR)

    saved_models = load_models(MODEL_DIR)

    if saved_models is None:
        return train_models(dataset, MODEL_DIR)

    return saved_models, model_metrics


# =========================================================
# DATABASE AND MODEL INITIALIZATION
# =========================================================

try:
    initialize_db()

    df = get_data()
    models, metrics = get_trained()

except Exception as exc:
    st.error(f"Project initialization failed: {exc}")
    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🏦 Loan Risk Engine")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Evaluate Applicant",
            "Model Performance",
            "Evaluation History",
            "About Project",
        ],
    )

    st.divider()

    st.caption("Local machine-learning decision-support prototype")

    if st.button("🔄 Retrain models", use_container_width=True):

        try:
            with st.spinner("Training models..."):
                st.cache_resource.clear()
                st.cache_data.clear()
                train_models(get_data(), MODEL_DIR)

            st.success("Models retrained successfully.")
            st.rerun()

        except Exception as exc:
            st.error(f"Model training failed: {exc}")


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <h1>Financial Loan Risk Evaluation Engine</h1>
        <p>Machine learning • Risk probability • EMI affordability • Utility-based recommendation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")


# =========================================================
# 1. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset records", f"{len(df):,}")

    c2.metric(
        "Naive Bayes accuracy",
        f"{metrics['Naive Bayes']['accuracy']:.1%}",
    )

    c3.metric(
        "Decision Tree accuracy",
        f"{metrics['Decision Tree']['accuracy']:.1%}",
    )

    c4.metric("Default rate", f"{df['default'].mean():.1%}")

    st.subheader("Project workflow")

    cols = st.columns(4)

    workflow = [
        ("1. Applicant input", "Financial profile and requested loan"),
        ("2. ML prediction", "Default probability from two classifiers"),
        ("3. Affordability", "EMI, DTI and maximum affordable amount"),
        ("4. Agent recommendation", "Approve, reject or manual review"),
    ]

    for col, (title, description) in zip(cols, workflow):
        with col:
            st.markdown(f"**{title}**")
            st.caption(description)

    left, right = st.columns(2)

    with left:

        st.subheader("Default distribution")

        counts = df["default"].map(
            {0: "No Default", 1: "Default"}
        ).value_counts()

        fig, ax = plt.subplots()

        ax.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90,
        )

        ax.axis("equal")
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    with right:

        st.subheader("Dataset preview")

        st.dataframe(
            df.head(8),
            use_container_width=True,
            hide_index=True,
        )

    st.info(
        "The included dataset is synthetic and intended for "
        "academic demonstration only."
    )


# =========================================================
# 2. EVALUATE APPLICANT PAGE
# =========================================================

elif page == "Evaluate Applicant":

    st.subheader("Applicant financial details")

    with st.form("applicant_form"):

        a, b, c = st.columns(3)

        with a:

            name = st.text_input("Applicant name (optional)")

            historical_id = st.text_input(
                "Historical sample applicant ID (e.g. SAMPLE-0001)"
            )

            income = st.number_input(
                "Monthly income (₹)",
                min_value=1000,
                max_value=10000000,
                value=50000,
                step=1000,
            )

            credit = st.slider("Credit score", 300, 900, 700)

        with b:

            repayment = st.selectbox(
                "Repayment history",
                ["Good", "Fair", "Poor"],
            )

            dti_pct = st.slider(
                "Existing debt-to-income ratio (%)",
                0,
                95,
                25,
            )

            employment = st.selectbox(
                "Employment",
                ["Salaried", "Self-Employed", "Business", "Unemployed"],
            )

        with c:

            amount = st.number_input(
                "Requested loan amount (₹)",
                min_value=1000,
                max_value=100000000,
                value=500000,
                step=10000,
            )

            rate = st.number_input(
                "Annual interest rate (%)",
                min_value=0.0,
                max_value=40.0,
                value=10.5,
                step=0.25,
            )

            months = st.selectbox(
                "Loan tenure (months)",
                [12, 24, 36, 48, 60, 72, 84, 120, 180, 240],
                index=4,
            )

        save_record = st.checkbox(
            "Save this evaluation to database after evaluation",
            value=True,
        )

        submitted = st.form_submit_button(
            "🔍 Evaluate loan application",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        # ---------------------------------------------
        # HISTORICAL DATASET LOOKUP
        # ---------------------------------------------

        history_df = get_historical_data()
        matched_history = pd.DataFrame()

        if historical_id.strip():

            if history_df.empty:

                st.warning(
                    "Historical dataset not found. Check the data folder."
                )

            elif "applicant_id" not in history_df.columns:

                st.warning(
                    "The historical dataset does not contain applicant_id."
                )

            else:

                matched_history = history_df[
                    history_df["applicant_id"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    == historical_id.strip().upper()
                ]

            st.markdown("### Historical sample record")

            if not matched_history.empty:

                st.dataframe(
                    matched_history,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    "This is a synthetic historical sample. "
                    "It does not change the machine-learning prediction."
                )

            elif not history_df.empty:

                st.info(
                    f"No historical record found for ID: {historical_id.strip()}"
                )

        # ---------------------------------------------
        # APPLICANT DATA
        # ---------------------------------------------

        applicant = pd.DataFrame(
            [
                {
                    "income": float(income),
                    "credit_score": int(credit),
                    "repayment_history": repayment,
                    "debt_to_income": dti_pct / 100,
                    "employment": employment,
                }
            ]
        )

        # ---------------------------------------------
        # MACHINE LEARNING PREDICTION
        # ---------------------------------------------

        try:

            nb = models["Naive Bayes"]
            dt = models["Decision Tree"]

            nb_prob = float(nb.predict_proba(applicant)[0][1])
            nb_pred = int(nb.predict(applicant)[0])

            dt_pred = int(dt.predict(applicant)[0])
            tree_score = float(dt.predict_proba(applicant)[0][1])

            probability = (nb_prob + tree_score) / 2

        except Exception as exc:

            st.error(f"Applicant prediction failed: {exc}")
            st.stop()

        # ---------------------------------------------
        # EMI AND AFFORDABILITY
        # ---------------------------------------------

        try:

            emi = calculate_emi(amount, rate, months)

            afford = affordability(
                income,
                dti_pct / 100,
                emi,
            )

            agent = utility_agent(
                probability,
                afford["affordable"],
                nb_pred,
                dt_pred,
            )

            max_amount = maximum_affordable_principal(
                income,
                dti_pct / 100,
                rate,
                months,
            )

        except Exception as exc:

            st.error(f"Financial calculation failed: {exc}")
            st.stop()

        # ---------------------------------------------
        # DISPLAY RESULTS
        # ---------------------------------------------

        st.divider()
        st.subheader("Evaluation results")

        r1, r2, r3, r4 = st.columns(4)

        r1.metric("Estimated default risk", f"{probability:.1%}")
        r2.metric("Monthly EMI", f"₹{emi:,.0f}")
        r3.metric("Total DTI after EMI", f"{afford['total_dti']:.1%}")
        r4.metric("Recommendation", agent["decision"])

        x, y = st.columns(2)

        with x:

            st.markdown("**Model predictions**")

            st.write(
                f"Naive Bayes: "
                f"{'Default risk' if nb_pred else 'No default predicted'}"
            )

            st.write(
                f"Decision Tree: "
                f"{'Default risk' if dt_pred else 'No default predicted'}"
            )

            st.progress(min(1.0, max(0.0, probability)))

            st.caption(
                "Combined risk indicator = average of the two "
                "model default probabilities."
            )

        with y:

            st.markdown("**Affordability check**")

            st.write(
                "Affordable"
                if afford["affordable"]
                else "Not affordable under the configured DTI rule"
            )

            st.write(
                f"Estimated maximum affordable principal: ₹{max_amount:,.0f}"
            )

        # ---------------------------------------------
        # UTILITY SCORES
        # ---------------------------------------------

        st.markdown("**Utility scores**")

        st.bar_chart(
            pd.Series(agent["scores"], name="Utility score")
        )

        if agent["decision"] == "Approve Loan":

            st.success("Utility agent recommendation: Approve Loan")

        elif agent["decision"] == "Reject Loan":

            st.error("Utility agent recommendation: Reject Loan")

        else:

            st.warning("Utility agent recommendation: Manual Review")

        # ---------------------------------------------
        # AI EXPLANATION
        # ---------------------------------------------

        result_payload = {
            "risk_probability": round(probability, 4),
            "naive_bayes": nb_pred,
            "decision_tree": dt_pred,
            "emi": round(emi, 2),
            "affordable": afford["affordable"],
            "utility_scores": agent["scores"],
            "recommendation": agent["decision"],
        }

        with st.expander("AI-generated explanation"):

            if st.button("Generate explanation"):

                try:
                    explanation = explain_result(result_payload)
                    st.write(explanation)

                except Exception as exc:
                    st.error(f"AI explanation failed: {exc}")

            st.caption(
                "AI explanation requires the API configuration "
                "used by your project."
            )

        # ---------------------------------------------
        # SAVE EVALUATION
        # ---------------------------------------------

        if save_record:

            try:

                record_id = save_evaluation(
                    {
                        "applicant_name": name.strip() or "Unknown",
                        "income": income,
                        "credit_score": credit,
                        "repayment_history": repayment,
                        "debt_to_income": dti_pct / 100,
                        "employment": employment,
                        "requested_amount": amount,
                        "interest_rate": rate,
                        "tenure_months": months,
                        "emi": emi,
                        "default_probability": probability,
                        "nb_prediction": nb_pred,
                        "tree_prediction": dt_pred,
                        "affordability_status": (
                            "Affordable"
                            if afford["affordable"]
                            else "Not affordable"
                        ),
                        "recommendation": agent["decision"],
                        "utility_scores": agent["scores"],
                    }
                )

                st.success(
                    f"Evaluation saved successfully. Record ID: {record_id}"
                )

            except Exception as exc:

                st.error(f"Could not save evaluation: {exc}")

        else:

            st.info("Evaluation was not saved because the checkbox was unchecked.")


# =========================================================
# 3. MODEL PERFORMANCE PAGE
# =========================================================

elif page == "Model Performance":

    st.subheader("Model evaluation")

    for model_name, result in metrics.items():

        st.markdown(f"### {model_name}")

        a, b, c, d = st.columns(4)

        a.metric("Accuracy", f"{result['accuracy']:.1%}")
        b.metric("Precision", f"{result['precision']:.1%}")
        c.metric("Recall", f"{result['recall']:.1%}")
        d.metric("F1-score", f"{result['f1']:.1%}")

        st.write("Confusion matrix")

        st.dataframe(
            pd.DataFrame(
                result["confusion_matrix"],
                index=["Actual no-default", "Actual default"],
                columns=["Predicted no-default", "Predicted default"],
            ),
            use_container_width=True,
        )

        with st.expander("Classification report"):
            st.code(result["report"])


# =========================================================
# 4. EVALUATION HISTORY PAGE
# =========================================================

elif page == "Evaluation History":

    st.subheader("Applicant Evaluation History")

    # SAVED DATABASE EVALUATIONS

    st.markdown("### Saved applicant evaluations")

    rows = get_history()

    if rows:

        saved_history = pd.DataFrame(
            [dict(row) for row in rows]
        )

        display_cols = [
            "id",
            "created_at",
            "applicant_name",
            "requested_amount",
            "emi",
            "default_probability",
            "affordability_status",
            "recommendation",
        ]

        available_cols = [
            column for column in display_cols
            if column in saved_history.columns
        ]

        st.dataframe(
            saved_history[available_cols],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download saved evaluations",
            saved_history.to_csv(index=False).encode("utf-8"),
            "saved_evaluations.csv",
            "text/csv",
        )

    else:

        st.info("No manually saved evaluations yet.")

    st.divider()

    # HISTORICAL SYNTHETIC DATASET

    st.markdown("### Historical sample applicant records")

    historical_df = get_historical_data()

    if not historical_df.empty:

        st.metric(
            "Historical sample records",
            len(historical_df),
        )

        search_id = st.text_input(
            "Search historical applicant ID",
            placeholder="Example: SAMPLE-0001",
            key="history_search_id",
        )

        if search_id.strip():

            filtered_df = historical_df[
                historical_df["applicant_id"]
                .astype(str)
                .str.strip()
                .str.upper()
                == search_id.strip().upper()
            ]

            if not filtered_df.empty:

                st.dataframe(
                    filtered_df,
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.warning("No matching historical applicant found.")

        else:

            st.dataframe(
                historical_df,
                use_container_width=True,
                hide_index=True,
            )

        st.download_button(
            "Download historical dataset",
            historical_df.to_csv(index=False).encode("utf-8"),
            "historical_applicant_records.csv",
            "text/csv",
        )

        st.caption(
            "Historical records are synthetic demonstration records. "
            "They are separate from saved applicant evaluations."
        )

    else:

        st.warning(
            "Historical dataset not found. Check "
            "data/synthetic_historical_loan_dataset.csv."
        )


# =========================================================
# 5. ABOUT PROJECT PAGE
# =========================================================

elif page == "About Project":

    st.subheader("Project architecture")

    st.markdown(
        """
        - **Frontend:** Streamlit interactive dashboard.
        - **Backend:** Python modules for preprocessing, prediction,
          EMI calculations and utility reasoning.
        - **Database:** SQLite stores applicant evaluation history.
        - **Machine learning:** Naive Bayes and Decision Tree classifiers.
        - **Feature preparation:** Data preprocessing and encoding.
        - **Reasoning:** Utility scores compare possible recommendations.
        - **Optional AI:** AI-generated explanations through the configured API.
        """
    )

    st.markdown(
        """
        **Important:** This is an academic demonstration prototype,
        not a production credit-scoring system. The synthetic dataset
        and illustrative rules must not be used for real lending decisions.
        """
    )

    st.markdown(
        "**Main dataset target:** default (0 = No Default, 1 = Default)."
    )

    st.markdown(
        "**Historical dataset:** The separate "
        "`synthetic_historical_loan_dataset.csv` contains fictional "
        "sample applicant records. Its historical labels are displayed "
        "separately and do not change the ML prediction."
    )
