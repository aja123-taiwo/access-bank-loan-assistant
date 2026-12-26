from main import CaseManager
from data_prep import feature_cols
from predict_tool import predict_loan_risk_tool
from doc_search import DualDocumentIndex, verify_citations_support


def run_agent_turn(
    case_manager: CaseManager,
    case_id: str,
    payload: dict,
    question: str | None = None,
    doc_index: DualDocumentIndex | None = None,
) -> dict:
    case = case_manager.cases.get(case_id) or case_manager.create_case(case_id, payload)
    case_manager.active_case_id = case_id
    case.applicant_data.update(payload)

    # 1. Check missing required features before calling classifier
    required_for_model = ["age", "income", "loan_amount", "credit_score", "employment_years", "num_dependants"]
    missing = [f for f in required_for_model if case.applicant_data.get(f) is None]
    case.missing_fields = missing

    if missing:
        return {
            "status": "needs_info",
            "missing_fields": missing,
            "message": f"Missing required fields: {', '.join(missing)}. Classifier was not invoked.",
            "actual_tool_trace": case.tool_trace,
        }

    # 2. Run classifier tool
    prediction = predict_loan_risk_tool(case, case.applicant_data)

    # 3. Run document search tool only if a policy/doc question is asked and index exists
    citations = []
    citation_checks = []
    if question and doc_index is not None:
        case.record_tool("search_documents")
        citations = doc_index.search(question, top_k=2)
        citation_checks = verify_citations_support([question], citations)
        case.citations = citations

    return {
        "status": "completed",
        "prediction": prediction,
        "feature_schema": feature_cols,
        "citations": citations,
        "citation_checks": citation_checks,
        "actual_tool_trace": case.tool_trace,
    }

if __name__ == "__main__":
    cm = CaseManager()
    sample_payload = {
        "age": 38,
        "income": 110000,
        "loan_amount": 200000,
        "credit_score": 760,
        "employment_years": 12,
        "num_dependants": 2,
    }
    response = run_agent_turn(
        case_manager=cm,
        case_id="CASE_001",
        payload=sample_payload,
        question="What are the main factors for this loan risk rating?",
        doc_index=None,
    )
    print(response)