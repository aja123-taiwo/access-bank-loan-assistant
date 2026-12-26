# Connect  Classifier to Agent & Verify Two Fiction Cases

import joblib
from main import CaseState, CaseManager
from data_prep import feature_cols, validate_fictional_input

def predict_loan_risk_tool(
    case: CaseState,
    payload: dict,
    model_path: str = "access_bank_risk_classifier.pkl"
) -> dict:
    case.record_tool("validate_fictional_input")
    features_df, warnings = validate_fictional_input(payload)
    case.validation_warnings.extend(warnings)
    
    case.record_tool("predict_loan_risk")
    model = joblib.load(model_path)
    pred_class = int(model.predict(features_df[feature_cols])[0])
    pred_prob = float(model.predict_proba(features_df[feature_cols])[0, 1])
    
    
    result = {
        "case_id": case.case_id,
        "predicted_high_risk": pred_class,
        "risk_probability": round(pred_prob, 4)
    } 
    case.prediction = result
    return result


if __name__ == "__main__":
    from main import CaseManager, CaseState
    
    cm = CaseManager()
    low_case = cm.create_case("FICTIONAL_LOW_RISK")
    print(predict_loan_risk_tool(low_case, {
        "age": 38, "income": 110000, "loan_amount": 200000, "credit_score": 760, "employment_years": 12, "num_dependants": 1, 
    }))
    
    high_case = cm.create_case("FICTIONAL_HIGH_RISK")
    print(predict_loan_risk_tool(high_case, {
        "age":26, "income": 120000, "loan_amount": 6500000, "credit_score": 340, "employment_years": 1, "num_dependants": 4,
    }))
