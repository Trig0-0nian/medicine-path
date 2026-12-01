import numpy as np
import pandas as pd
import pytest

from readmission.demo import load_demo_patients, prioritize
from readmission.pipeline import (
    prepare_features,
    split_patient_groups,
    top_fraction_recall,
    evaluate,
)


def test_fixture_is_synthetic_and_scores_have_explanations():
    patients = load_demo_patients()

    assert len(patients) == 20
    assert patients["case_id"].str.startswith("DEMO-").all()
    assert patients["illustrative_score"].between(0.05, 0.95).all()
    assert patients["contributing_factors"].notna().all()
    assert patients.iloc[0]["illustrative_score"] >= patients.iloc[-1]["illustrative_score"]


def test_capacity_selects_exact_top_n_and_zero_selects_none():
    patients = load_demo_patients()

    queue = prioritize(patients, 4)
    assert int(queue["selected_for_call"].sum()) == 4
    assert queue.loc[queue["selected_for_call"], "priority_rank"].tolist() == [1, 2, 3, 4]
    assert not prioritize(patients, 0)["selected_for_call"].any()


def test_capacity_cannot_be_negative():
    with pytest.raises(ValueError, match="zero or greater"):
        prioritize(load_demo_patients(), -1)


def test_top_fraction_recall_uses_ceil_and_ranks_highest_first():
    result = top_fraction_recall(
        np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0]),
        np.array([0.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]),
    )

    assert result["n_prioritized"] == 2
    assert result["positive_cases_found"] == 1
    assert result["positive_cases_total"] == 3
    assert result["recall"] == pytest.approx(1 / 3)


def test_patient_groups_do_not_cross_the_split_and_identifiers_are_excluded():
    rows = []
    for patient_number in range(12):
        for encounter in range(2):
            rows.append(
                {
                    "patient_nbr": patient_number,
                    "encounter_id": patient_number * 10 + encounter,
                    "readmitted": "<30" if patient_number % 2 else "NO",
                    "number_inpatient": encounter,
                    "gender": "Female" if patient_number % 2 else "Male",
                }
            )
    features, labels, groups = prepare_features(pd.DataFrame(rows))
    train, test = split_patient_groups(features, labels, groups)

    assert "patient_nbr" not in features.columns
    assert "encounter_id" not in features.columns
    assert set(groups.iloc[train]).isdisjoint(set(groups.iloc[test]))


def test_evaluation_trains_model_and_reports_metrics_on_a_grouped_fixture():
    rows = []
    for patient_number in range(80):
        positive = patient_number % 2 == 1
        rows.append(
            {
                "patient_nbr": patient_number,
                "encounter_id": patient_number,
                "readmitted": "<30" if positive else "NO",
                "number_inpatient": int(positive),
                "number_emergency": patient_number % 3,
                "gender": "Female" if positive else "Male",
            }
        )

    results = evaluate(pd.DataFrame(rows))

    assert results["n_train_patients"] + results["n_test_patients"] == 80
    assert results["model"]["top_10_percent_recall"]["n_prioritized"] == 2
    assert 0 <= results["model"]["brier_score"] <= 1
    assert results["baseline"]["top_10_percent_recall"]["n_prioritized"] == 2
