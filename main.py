# Step 1: Terminal, Case Management, Integration & Dependencies

from dataclasses import dataclass, field
from typing import Any

requirements_txt = """pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0 
joblib>=1.3.0
pydantic>=2.0.0
"""

@dataclass
class CaseState:
    case_id: str
    applicant_data: dict[str, Any] = field(default_factory=dict)
    missing_fields: list[str] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)
    prediction: dict[str, Any] | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    tool_trace: list[str] = field(default_factory=list)

    def record_tool(self, tool_name: str) -> None:
        self.tool_trace.append(tool_name)

class CaseManager:
    def __init__(self) -> None:
        self.cases: dict[str, CaseState] = {}
        self.active_case_id: str | None = None
    
    def create_case(self, case_id: str, applicant_data: dict[str, Any] | None = None) -> CaseState:
        state = CaseState(case_id=case_id, applicant_data=applicant_data or {})
        self.cases[case_id] = state
        self.active_case_id = case_id
        return state

    def current_case(self) -> CaseState:
        if not self.active_case_id or self.active_case_id not in self.cases:
            raise RuntimeError("No active case. Create or select a case first.")
        return self.cases[self.active_case_id]
        

if __name__ == "__main__":
  # 1. Create an instance of CaseManager
  manager = CaseManager()

  # 2. Create a sample case
  case = manager.create_case(
      case_id="CASE-001",
      applicant_data={"name": "Sample Applicant", "income": 500000},
  )

  # 3. Record a sample tool call
  case.record_tool("predict_tool")

  # 4. Print the active case to verify output
  print("Active Case:", manager.current_case())
  print("Tools Used:", manager.current_case().tool_trace)    