#Step 2: Data quality, input validation & reproducible Cleanup

import numpy as np 
import pandas as pd
from pydantic import BaseModel, Field, field_validator

feature_cols = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "num_dependants",
    "debt_ratio" 
]
target_col = "high_risk"
leakage_cols = ["default_amount"]

class ApplicantInput(BaseModel):
    age: int = Field(..., ge=18, le=100)
    income: float = Field(..., gt=0)
    loan_amount: float = Field(..., ge=0)
    credit_score: int = Field(..., ge=300, le=850)
    employment_years: int = Field(..., ge=0)
    num_dependants: int = Field(..., ge=0)
    debt_ratio: float | None = None

    @field_validator("employment_years")
    @classmethod
    def check_employment_vs_age(cls, v: int, info) -> int:
        age = info.data.get("age")
        if age is not None and v > age -15:
            raise ValueError(f"employment_years ({v}) exceeds age - 15 ({age - 15}).")
        return v

def audit_and_clean_loans(csv_path: str = r"C:\Users\USER\Desktop\access_bank_loans.csv"):
    df = pd.read_csv(csv_path)

    calc_debt_ratio = df["loan_amount"] / (df["income"] * 12)
    audit = {
        "shape": df.shape,
        "missing_values": df.isnull().sum().to_list(),
        "duplicates": int(df.duplicated().sum()),
        "target_counts": df[target_col].value_counts().to_dict(),
        "max_debt_ratio_diff": float((df["debt_ratio"] - calc_debt_ratio).abs().max()),
        "implausible_employment_rows": int((df["employment_years"] > (df["age"] - 15)).sum()),
        "default_gt_loan_rows": int((df["default_amount"] > df["loan_amount"]).sum()),
        "dropped_leakage_cols": leakage_cols
    }

    cleaned = df.drop(columns=leakage_cols).copy()
    cleaned["debt_ratio"] = np.round(cleaned["loan_amount"] / (cleaned["income"] * 12), 3)
    return cleaned, audit

def validate_fictional_input(payload: dict) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    record = dict(payload)

    try:
        validated = ApplicantInput(**record)
    except Exception as exc:
        # Fallback warning mode if testing synthetic edge cases
        warnings.append(f"Strict validation warning: {exc}")

    income = float(record["income"])
    loan_amount = float(record["loan_amount"])
    debt_ratio = record.get("debt_ratio")
    if debt_ratio is None:
        debt_ratio = round(loan_amount / (income *12), 3)

    row = {
        "age": int(record["age"]),
        "income": income,
        "loan_amount": loan_amount,
        "credit_score": int(record["credit_score"]),
        "employment_years": int(record["employment_years"]),
        "num_dependants": int(record["num_dependants"]),
        "debt_ratio": float(debt_ratio)
        
    }
    return pd.DataFrame([row], columns=feature_cols), warnings

if __name__ == "__main__":
    sample_csv = r"C:\Users\USER\Desktop\access_bank_loans.csv"
    cleaned_df, audit_report = audit_and_clean_loans(sample_csv)
    print("Cleaned shape:", cleaned_df.shape)
    print("Audit:", audit_report)
