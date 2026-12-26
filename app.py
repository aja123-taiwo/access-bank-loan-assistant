import os
import pandas as pd
import streamlit as st

from main import CaseManager
from data_prep import audit_and_clean_loans
from train_eval import train_and_evaluate
from doc_search import DualDocumentIndex
from agent_runner import run_agent_turn

MODEL_PATH = "access_bank_risk_classifier.pkl"
CSV_PATH = r"C:\Users\USER\Desktop\access_bank_loans.csv" 

st.set_page_config(page_title="Access Bank Loan Risk Agent", layout="wide")
st.title("Loan Risk Evaluation Agent (Steps 1–6)")

# Keep CaseManager alive across reruns
if "case_manager" not in st.session_state:
    st.session_state.case_manager = CaseManager()


@st.cache_resource
def load_doc_index() -> DualDocumentIndex:
    docs = [
        {
            "doc_id": "loans_schema",
            "chunk_id": "c1",
            "text": (
                "access_bank_loans.csv contains age, income, loan_amount, credit_score, "
                "employment_years, num_dependants, debt_ratio, default_amount, and high_risk. "
                "default_amount is excluded to prevent target leakage."
            ),
        },
        {
            "doc_id": "risk_policy",
            "chunk_id": "c2",
            "text": (
                "High debt_ratio and low credit_score increase credit risk. "
                "If required applicant fields are missing, the agent must stop and ask for them."
            ),
        },
    ]
    return DualDocumentIndex(docs)


@st.cache_data
def get_cleaned_audit():
    return audit_and_clean_loans(CSV_PATH)


# Ensure model exists on first run
if not os.path.exists(MODEL_PATH):
    with st.spinner("Training Logistic Regression & Random Forest models..."):
        st.session_state.metrics = train_and_evaluate(CSV_PATH, MODEL_PATH)

doc_index = load_doc_index()

tab1, tab2, tab3 = st.tabs([
    "1. Evaluate Applicant (Steps 1, 4, 5, 6)",
    "2. Data Quality & Cleanup (Step 2)",
    "3. Model Comparison & Errors (Step 3)",
])

# --- TAB 1: Agent & Prediction ---
with tab1:
    st.subheader("Applicant Input")
    col1, col2, col3 = st.columns(3)

    with col1:
        case_id = st.text_input("Case ID", value="CASE_001")
        age = st.number_input("Age", min_value=18, max_value=100, value=38)
        income = st.number_input("Monthly Income", min_value=0.0, value=1100000.0, step=50000.0)
    with col2:
        loan_amount = st.number_input("Loan Amount", min_value=0.0, value=2000000.0, step=100000.0)
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=760)
    with col3:
        employment_years = st.number_input("Employment Years", min_value=0, max_value=60, value=12)
        num_dependants = st.number_input("Number of Dependants", min_value=0, max_value=20, value=1)

    simulate_missing = st.checkbox("Simulate missing 'income' (test Step 6 missing-info handling)")
    question = st.text_input("Optional policy question (Step 5 search)", placeholder="e.g., What drives credit risk?")

    if st.button("Run Agent Evaluation", type="primary"):
        payload = {
            "age": int(age),
            "income": None if simulate_missing else float(income),
            "loan_amount": float(loan_amount),
            "credit_score": int(credit_score),
            "employment_years": int(employment_years),
            "num_dependants": int(num_dependants),
        }

        result = run_agent_turn(
            case_manager=st.session_state.case_manager,
            case_id=case_id,
            payload=payload,
            question=question.strip() or None,
            doc_index=doc_index,
        )

        st.divider()
        if result["status"] == "needs_info":
            st.warning(result["message"])
        else:
            pred = result["prediction"]
            is_high = pred["predicted_high_risk"] == 1
            prob = pred["risk_probability"]

            m1, m2 = st.columns(2)
            m1.metric("Prediction", "HIGH RISK (1)" if is_high else "LOW RISK (0)")
            m2.metric("Risk Probability", f"{prob * 100:.2f}%")
            st.progress(min(max(prob, 0.0), 1.0))

            if result["citations"]:
                st.markdown("*Retrieved Citations (Step 5):*")
                for c in result["citations"]:
                    st.info(f"[{c['doc_id']}:{c['chunk_id']}] (score {c['score']:.2f}): {c['text']}")
                st.write("Citation support checks:", result["citation_checks"])

        st.markdown("*Actual Tool Trace (Step 6):*")
        st.code(str(result["actual_tool_trace"]))

# --- TAB 2: Data Quality ---
with tab2:
    cleaned_df, audit = get_cleaned_audit()
    st.subheader("Data Audit Summary")
    st.json(audit)
    st.subheader("Cleaned Feature Sample")
    st.dataframe(cleaned_df.head(15), use_container_width=True)

# --- TAB 3: Model Evaluation ---
with tab3:
    if st.button("Re-train & Refresh Evaluation"):
        st.session_state.metrics = train_and_evaluate(CSV_PATH, MODEL_PATH)

    metrics = st.session_state.get("metrics")
    if metrics:
        c1, c2 = st.columns(2)
        c1.metric("Logistic Regression ROC-AUC", f"{metrics['lr_roc_auc']:.4f}")
        c2.metric("Logistic Regression PR-AUC", f"{metrics['lr_pr_auc']:.4f}")

        st.markdown("*Confusion Matrix (Logistic Regression):*")
        cm_df = pd.DataFrame(
            metrics["lr_confusion_matrix"],
            index=["Actual 0", "Actual 1"],
            columns=["Pred 0", "Pred 1"],
        )
        st.table(cm_df)

        st.markdown("*Classification Report (Logistic Regression):*")
        st.text(metrics["lr_report"])

        st.markdown("*False Negatives (Missed High-Risk Loans):*")
        st.dataframe(metrics["false_negatives"], use_container_width=True)

        st.markdown("*Top 5 False Positives:*")
        st.dataframe(metrics["false_positives_top5"], use_container_width=True)
    else:
        st.info("Click 'Re-train & Refresh Evaluation' to view metrics.")