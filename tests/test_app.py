from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_offline_queue_renders_and_respects_call_capacity():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert len(app.dataframe) == 1
    assert len(app.tabs) == 3
    assert [tab.label for tab in app.tabs] == [
        "Live Triage Queue Simulator",
        "UCI Cohort Evaluation & Baseline Benchmark",
        "Clinical Honesty, Failure Modes & Attribution",
    ]
    assert [metric.label for metric in app.metric[:4]] == [
        "Total queue",
        "Calls available",
        "Patients prioritized",
        "High-risk coverage",
    ]
    assert app.slider[0].label == "Available nurse / care-coordinator calls"
    assert app.slider[0].min == 0
    assert app.slider[0].max == 20
    app.multiselect[0].set_value(["18-29"]).run(timeout=30)
    assert app.metric[0].value == "2"

    app.slider[0].set_value(0).run(timeout=30)

    assert not app.exception
    assert app.metric[1].value == "0"
    assert app.metric[2].value == "0"
