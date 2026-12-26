import os
from main import CaseManager
from train_eval import train_and_evaluate
from doc_search import DualDocumentIndex
from agent_runner import run_agent_turn

MODEL_PATH = "access_bank_risk_classifier.pkl"


def build_doc_index() -> DualDocumentIndex:
    # Replace/add chunks from your second policy document when available
    docs = [
        {
            "doc_id": "loans_schema",
            "chunk_id": "c1",
            "text": (
                "access_bank_loans.csv contains age, income, loan_amount, "
                "credit_score, employment_years, num_dependants, debt_ratio, "
                "default_amount, and high_risk. default_amount is excluded to avoid leakage."
            ),
        },
        {
            "doc_id": "risk_policy_placeholder",
            "chunk_id": "c2",
            "text": (
                "High debt_ratio and low credit_score increase credit risk. "
                "Missing required applicant fields must stop classification."
            ),
        },
    ]
    return DualDocumentIndex(docs)


def prompt_optional_float(label: str):
    raw = input(f"{label} (press Enter to skip/leave missing): ").strip()
    return float(raw) if raw else None


def prompt_optional_int(label: str):
    raw = input(f"{label} (press Enter to skip/leave missing): ").strip()
    return int(raw) if raw else None


def main() -> None:
    if not os.path.exists(MODEL_PATH):
        print("Training model for the first time...")
        metrics = train_and_evaluate(model_path=MODEL_PATH)
        print(f"Saved {metrics['saved_model_path']} | LR ROC-AUC: {metrics['lr_roc_auc']:.4f}")

    cm = CaseManager()
    doc_index = build_doc_index()

    while True:
        print("\n=== Loan Risk Evaluation App ===")
        print("1. Evaluate a new applicant case")
        print("2. Re-train & show model evaluation")
        print("3. Exit")
        choice = input("Choose an option (1-3): ").strip()

        if choice == "1":
            case_id = input("Case ID (e.g., CASE_001): ").strip() or "CASE_001"
            payload = {
                "age": prompt_optional_int("Age"),
                "income": prompt_optional_float("Monthly Income"),
                "loan_amount": prompt_optional_float("Loan Amount"),
                "credit_score": prompt_optional_int("Credit Score (300-850)"),
                "employment_years": prompt_optional_int("Employment Years"),
                "num_dependants": prompt_optional_int("Number of Dependants"),
            }
            question = input("Optional policy question (or press Enter): ").strip() or None

            result = run_agent_turn(
                case_manager=cm,
                case_id=case_id,
                payload=payload,
                question=question,
                doc_index=doc_index,
            )

            print("\n--- Result ---")
            print(f"Status: {result['status']}")
            if result["status"] == "needs_info":
                print(result["message"])
            else:
                pred = result["prediction"]
                label = "HIGH RISK (1)" if pred["predicted_high_risk"] == 1 else "LOW RISK (0)"
                print(f"Prediction: {label} | Probability: {pred['risk_probability']}")
                if result["citations"]:
                    print("Citations:")
                    for c in result["citations"]:
                        print(f"  - [{c['doc_id']}:{c['chunk_id']}] (score {c['score']:.2f}): {c['text']}")
            print(f"Actual tool trace: {result['actual_tool_trace']}")

        elif choice == "2":
            metrics = train_and_evaluate(model_path=MODEL_PATH)
            print(f"\nLR ROC-AUC: {metrics['lr_roc_auc']:.4f} | PR-AUC: {metrics['lr_pr_auc']:.4f}")
            print("Confusion Matrix:", metrics["lr_confusion_matrix"])
            print(metrics["lr_report"])

        elif choice == "3":
            break
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()