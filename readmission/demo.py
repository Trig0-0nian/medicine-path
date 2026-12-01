"""Transparent, illustrative scoring for the fictional offline demo."""

from pathlib import Path

import pandas as pd


DEMO_PATH = Path(__file__).resolve().parents[1] / "data" / "demo_patients.csv"


def load_demo_patients(path: Path = DEMO_PATH) -> pd.DataFrame:
    """Load fictional cases and compute an explainable teaching score."""
    patients = pd.read_csv(path)
    required = {
        "case_id",
        "age_band",
        "prior_inpatient",
        "prior_emergency",
        "a1c_result",
        "insulin_change",
        "needs_transition_contact",
        "days_since_discharge",
    }
    missing = required.difference(patients.columns)
    if missing:
        raise ValueError(f"Demo fixture is missing columns: {', '.join(sorted(missing))}")

    patients["illustrative_score"] = patients.apply(_score_case, axis=1)
    patients["contributing_factors"] = patients.apply(_factors_for_case, axis=1)
    return patients.sort_values(
        ["illustrative_score", "case_id"], ascending=[False, True]
    ).reset_index(drop=True)


def _score_case(patient: pd.Series) -> float:
    score = 0.05
    score += min(int(patient["prior_inpatient"]), 3) * 0.10
    score += min(int(patient["prior_emergency"]), 3) * 0.06
    score += {"High": 0.12, "Unknown": 0.04}.get(patient["a1c_result"], 0.0)
    score += 0.05 if patient["insulin_change"] == "Up" else 0.0
    score += 0.12 if bool(patient["needs_transition_contact"]) else 0.0
    score += 0.04 if patient["age_band"] == "70+" else 0.0
    score += 0.05 if int(patient["days_since_discharge"]) <= 7 else 0.0
    return round(min(score, 0.95), 3)


def _factors_for_case(patient: pd.Series) -> str:
    factors = []
    if int(patient["prior_inpatient"]) > 0:
        factors.append(f'{int(patient["prior_inpatient"])} prior inpatient stay(s)')
    if int(patient["prior_emergency"]) > 0:
        factors.append(f'{int(patient["prior_emergency"])} prior ED visit(s)')
    if patient["a1c_result"] in {"High", "Unknown"}:
        factors.append(f'A1c status: {patient["a1c_result"]}')
    if patient["insulin_change"] == "Up":
        factors.append("insulin dose increased")
    if bool(patient["needs_transition_contact"]):
        factors.append("transition contact requested")
    if patient["age_band"] == "70+":
        factors.append("age band 70+")
    if int(patient["days_since_discharge"]) <= 7:
        factors.append("discharged within 7 days")
    return "; ".join(factors) if factors else "No elevated demo-rule inputs"


def prioritize(patients: pd.DataFrame, call_capacity: int) -> pd.DataFrame:
    """Mark the highest-ranked cases that fit today's call capacity."""
    if call_capacity < 0:
        raise ValueError("Call capacity must be zero or greater.")
    queue = patients.copy()
    queue["priority_rank"] = range(1, len(queue) + 1)
    queue["selected_for_call"] = queue["priority_rank"] <= call_capacity
    return queue
