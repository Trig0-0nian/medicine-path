"""Executive-facing interface for a research-only post-discharge queue prototype."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from readmission.demo import load_demo_patients, prioritize


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "results" / "evaluation.json"
AGE_BANDS = ["18-29", "30-49", "50-69", "70+"]
PRIORITY_TIERS = ["High", "Moderate", "Low"]
HIGH_PRIORITY_THRESHOLD = 0.65
MODERATE_PRIORITY_THRESHOLD = 0.40


def priority_tier(score: float) -> str:
    """Map fictional demo scores to labels for display only."""
    if score >= HIGH_PRIORITY_THRESHOLD:
        return "High"
    if score >= MODERATE_PRIORITY_THRESHOLD:
        return "Moderate"
    return "Low"


def load_evaluation(path: Path = RESULTS_PATH) -> tuple[dict | None, str | None]:
    """Read real-data metrics without substituting illustrative values."""
    try:
        with path.open(encoding="utf-8") as results_file:
            results = json.load(results_file)
    except FileNotFoundError:
        return None, f"Evaluation artifact not found at {path}."
    except (OSError, json.JSONDecodeError) as error:
        return None, f"Could not read the evaluation artifact: {error}"

    try:
        model = results["model"]
        baseline = results["baseline"]
        for result in (model, baseline):
            recall = result["top_10_percent_recall"]["recall"]
            if not isinstance(recall, (int, float)) or not 0 <= recall <= 1:
                raise ValueError("Top-decile recall must be a number from 0 to 1.")
        if not 0 <= model["brier_score"] <= 1:
            raise ValueError("Brier score must be a number from 0 to 1.")
        if not 0 <= model["roc_auc"] <= 1:
            raise ValueError("ROC AUC must be a number from 0 to 1.")
    except (KeyError, TypeError, ValueError) as error:
        return None, f"Evaluation artifact has an unexpected or invalid format: {error}"
    return results, None


def styled_queue(queue: pd.DataFrame):
    """Apply restrained status and priority colors to the case table."""
    display = queue[
        [
            "priority_rank",
            "case_id",
            "age_band",
            "days_since_discharge",
            "illustrative_score",
            "priority_tier",
            "capacity_status",
            "contributing_factors",
        ]
    ].rename(
        columns={
            "priority_rank": "Rank",
            "case_id": "Fictional case ID",
            "age_band": "Age band",
            "days_since_discharge": "Days since discharge",
            "illustrative_score": "Illustrative score",
            "priority_tier": "Priority tier",
            "capacity_status": "Capacity status",
            "contributing_factors": "Transparent rule drivers",
        }
    )
    return (
        display.style
        .format({"Illustrative score": "{:.2f}"})
        .map(
            lambda value: {
                "High": "background-color: #FEE4E2; color: #912018; font-weight: 700",
                "Moderate": "background-color: #FEF0C7; color: #854A0E; font-weight: 700",
                "Low": "background-color: #D1FADF; color: #05603A; font-weight: 700",
            }.get(value, ""),
            subset=["Priority tier"],
        )
        .map(
            lambda value: (
                "background-color: #D1FADF; color: #05603A; font-weight: 700"
                if value == "SELECTED"
                else "background-color: #F2F4F7; color: #475467"
            ),
            subset=["Capacity status"],
        )
        .hide(axis="index")
    )


st.set_page_config(
    page_title="Post-discharge follow-up prioritization",
    page_icon="＋",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
      :root { --ink: #172b4d; --muted: #52657a; --line: #dce5ed; --teal: #087e8b; }
      .stApp { background: #f6f9fc; color: var(--ink); }
      h1, h2, h3 { color: #16324f; letter-spacing: -0.02em; }
      [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid var(--line); border-radius: 12px;
        padding: 16px 18px; box-shadow: 0 2px 8px rgba(16, 42, 67, 0.045);
      }
      [data-testid="stMetricLabel"] {
        color: var(--muted); font-size: 0.82rem; line-height: 1.25;
      }
      [data-testid="stMetricLabel"] p {
        white-space: normal; overflow: visible; text-overflow: clip;
      }
      [data-testid="stMetricValue"] { color: #16324f; font-size: 1.7rem; }
      [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; }
      [data-testid="stTabs"] button[role="tab"] {
        color: #344054 !important; background: #ffffff !important;
        border: 1px solid #cbd5df !important; border-radius: 8px 8px 0 0;
        font-weight: 700;
      }
      [data-testid="stTabs"] button[role="tab"] * { color: inherit !important; }
      [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #075e67 !important; background: #e6f4f4 !important;
        border-color: #087e8b !important;
      }
      [data-testid="stTabs"] button[role="tab"][aria-selected="true"] * {
        color: inherit !important;
      }
      .scope-banner {
        background: #123b55; border-left: 6px solid #f2b84b; border-radius: 9px;
        color: #ffffff; padding: 15px 19px; margin: 0.5rem 0 1.3rem 0;
        font-size: 0.98rem; line-height: 1.5;
      }
      .scope-banner strong { color: #ffda8a; }
      .section-intro { color: var(--muted); margin-top: -0.35rem; }
      .insight-card {
        background: #ffffff; border: 1px solid var(--line); border-radius: 12px;
        padding: 19px 20px; min-height: 240px; box-shadow: 0 2px 8px rgba(16, 42, 67, 0.04);
      }
      .insight-card h3 { margin-top: 0; font-size: 1.08rem; }
      .insight-card p, .insight-card li { color: #43566b; line-height: 1.55; }
      .small-label {
        color: var(--teal); font-size: 0.76rem; font-weight: 750;
        letter-spacing: .08em; text-transform: uppercase;
      }
      section[data-testid="stSidebar"] { background: #edf3f8; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Post-discharge follow-up prioritization")
st.markdown(
    '<div class="scope-banner"><strong>RESEARCH &amp; NON-CLINICAL SCOPE</strong>'
    " &nbsp; The live queue uses synthetic, illustrative cases and hand-written "
    "demo rules. Historical readmission prediction does not establish that calls "
    "prevent readmissions. This prototype is not a clinical triage tool.</div>",
    unsafe_allow_html=True,
)

queue_tab, evaluation_tab, honesty_tab = st.tabs(
    [
        "Live Triage Queue Simulator",
        "UCI Cohort Evaluation & Baseline Benchmark",
        "Clinical Honesty, Failure Modes & Attribution",
    ]
)

patients = load_demo_patients()
patients["priority_tier"] = patients["illustrative_score"].map(priority_tier)
with st.sidebar:
    st.markdown('<div class="small-label">Simulation controls</div>', unsafe_allow_html=True)
    st.subheader("Daily follow-up capacity")
    capacity = st.slider(
        "Available nurse / care-coordinator calls",
        min_value=0,
        max_value=20,
        value=5,
        help="Selects up to this many cases from the full, fictional queue.",
    )
    selected_ages = st.multiselect("Age bands", AGE_BANDS, default=AGE_BANDS)
    min_risk = st.slider(
        "Minimum illustrative score",
        min_value=0.0,
        max_value=0.95,
        value=0.0,
        step=0.05,
        help="A display filter only; it does not change the underlying queue ranking.",
    )
    selected_tiers = st.multiselect("Priority tiers", PRIORITY_TIERS, default=PRIORITY_TIERS)
    st.caption(
        "Capacity selection is assigned before display filters. A filter may hide "
        "selected cases; it never reallocates calls."
    )

full_queue = prioritize(patients, capacity)
full_queue["capacity_status"] = full_queue["selected_for_call"].map(
    {True: "SELECTED", False: "DEFERRED"}
)
with queue_tab:
    st.markdown(
        '<p class="section-intro">A transparent capacity exercise: explore which '
        "fictional cases rise in a fixed queue and how available call slots affect "
        "selection.</p>",
        unsafe_allow_html=True,
    )
    visible_queue = full_queue[
        full_queue["age_band"].isin(selected_ages)
        & (full_queue["illustrative_score"] >= min_risk)
        & full_queue["priority_tier"].isin(selected_tiers)
    ].copy()
    visible_high_risk = visible_queue["priority_tier"].eq("High")
    high_risk_count = int(visible_high_risk.sum())
    prioritized_high_risk = int(
        (visible_high_risk & visible_queue["selected_for_call"]).sum()
    )
    high_risk_coverage = (
        f"{prioritized_high_risk / high_risk_count:.0%}" if high_risk_count else "N/A"
    )

    total_col, capacity_col, prioritized_col, coverage_col = st.columns(4)
    st.caption(
        "Queue counts and high-priority coverage reflect the current filters; "
        "call capacity and selection are assigned on the full queue."
    )
    total_col.metric("Total queue", len(visible_queue))
    capacity_col.metric("Calls available", capacity)
    prioritized_col.metric(
        "Patients prioritized", int(visible_queue["selected_for_call"].sum())
    )
    coverage_col.metric("High-risk coverage", high_risk_coverage)

    st.subheader("Prioritized fictional cases")
    st.caption(
        "High ≥ 0.65 · Moderate ≥ 0.40 · Low < 0.40. Tier cut points are "
        "display conventions for the demo—not validated clinical thresholds. "
        "Scores are hand-written teaching values, not model probabilities."
    )
    st.dataframe(
        styled_queue(visible_queue),
        hide_index=True,
        use_container_width=True,
        height=440,
    )

    st.subheader("Capacity cutoff across the full queue")
    chart_data = full_queue[["priority_rank", "illustrative_score", "capacity_status"]]
    score_bars = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("priority_rank:Q", title="Queue rank", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("illustrative_score:Q", title="Illustrative score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "capacity_status:N",
                title="Capacity",
                scale=alt.Scale(
                    domain=["SELECTED", "DEFERRED"], range=["#07827F", "#B8C6D1"]
                ),
            ),
            tooltip=[
                alt.Tooltip("priority_rank:Q", title="Queue rank"),
                alt.Tooltip("illustrative_score:Q", title="Illustrative score", format=".2f"),
                alt.Tooltip("capacity_status:N", title="Capacity status"),
            ],
        )
    )
    cutoff_rule = (
        alt.Chart(pd.DataFrame({"cutoff": [capacity + 0.5]}))
        .mark_rule(color="#A23B32", strokeDash=[6, 4], strokeWidth=2)
        .encode(x=alt.X("cutoff:Q"))
    )
    st.altair_chart(
        (score_bars + cutoff_rule).properties(height=250).interactive(),
        use_container_width=True,
    )
    st.caption(
        f"The dashed line marks the boundary after call slot {capacity}; "
        "teal bars are selected within capacity and gray bars are deferred. "
        "The chart always shows the full queue; table filters only change what is visible."
    )

    with st.expander("How the illustrative score is constructed"):
        st.write(
            "The hand-written score starts at 0.05 and adds fixed increments for "
            "prior inpatient stays, prior emergency visits, a high or unknown A1c "
            "flag, an insulin increase, a requested transition contact, age band "
            "70+, and discharge within the last 7 days. It is capped at 0.95 for "
            "display. This rule set is not trained, validated, calibrated, or "
            "appropriate for care decisions."
        )

with evaluation_tab:
    st.markdown(
        '<p class="section-intro">Retrospective prediction performance on a '
        "patient-grouped holdout from the UCI diabetes inpatient cohort.</p>",
        unsafe_allow_html=True,
    )
    evaluation, evaluation_error = load_evaluation()
    if evaluation_error:
        st.info(
            f"{evaluation_error} Run `python -m readmission.evaluate --download` "
            "to regenerate it. No substitute metrics are shown."
        )
    else:
        model = evaluation["model"]
        baseline = evaluation["baseline"]
        model_recall = model["top_10_percent_recall"]["recall"]
        baseline_recall = baseline["top_10_percent_recall"]["recall"]
        difference = model_recall - baseline_recall
        relative_lift = difference / baseline_recall if baseline_recall else None
        st.caption(
            f"{evaluation['dataset']} · {evaluation['n_rows']:,} encounters · "
            f"{evaluation['n_unique_patients']:,} unique patients · "
            f"patient-level holdout: {evaluation['n_test_rows']:,} encounters "
            f"({evaluation['n_test_patients']:,} patients) · seed {evaluation['seed']}"
        )
        recall_col, auc_col, brier_col = st.columns(3)
        recall_col.metric(
            "Top-decile recall",
            f"{model_recall:.4f}",
            delta=f"{difference:+.4f} vs. utilization baseline",
            help="Recall among the ceil(10% of held-out encounters) with highest score.",
        )
        auc_col.metric("Model ROC AUC", f"{model['roc_auc']:.4f}")
        brier_col.metric(
            "Model Brier score",
            f"{model['brier_score']:.4f}",
            help="Lower is better; this is a retrospective probability error metric.",
        )

        model_bar, baseline_bar = st.columns(2)
        recall_chart = pd.DataFrame(
            {
                "Ranking approach": ["Logistic regression", "Prior utilization"],
                "Top-decile recall": [model_recall, baseline_recall],
            }
        )
        recall_bar = (
            alt.Chart(recall_chart)
            .mark_bar(cornerRadiusEnd=5)
            .encode(
                x=alt.X("Top-decile recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Ranking approach:N", title=None, sort=None),
                color=alt.Color(
                    "Ranking approach:N",
                    legend=None,
                    scale=alt.Scale(
                        domain=["Logistic regression", "Prior utilization"],
                        range=["#087E8B", "#8B9BAA"],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("Ranking approach:N", title="Approach"),
                    alt.Tooltip("Top-decile recall:Q", format=".4f"),
                ],
            )
            .properties(height=120)
        )
        model_bar.subheader("Recall at fixed 10% capacity")
        model_bar.altair_chart(recall_bar, use_container_width=True)
        if relative_lift is not None:
            baseline_bar.subheader("Increment above baseline")
            baseline_bar.metric(
                "Absolute recall difference",
                f"{difference:+.4f}",
                delta=f"{relative_lift:+.1%} relative to baseline",
                help="Arithmetic comparison on this one retrospective holdout.",
            )
            baseline_bar.caption(
                f"At equal capacity, the model found "
                f"{model['top_10_percent_recall']['positive_cases_found']:,} of "
                f"{model['top_10_percent_recall']['positive_cases_total']:,} "
                f"positive encounters; the baseline found "
                f"{baseline['top_10_percent_recall']['positive_cases_found']:,}."
            )

        st.markdown(
            "**Operational interpretation:** on this historical holdout, ranking "
            "the top 10% by model score included more encounters later labeled "
            "`<30` than ranking by prior utilization alone. This is a retrospective "
            "ranking comparison—not the number of people whose readmission a call "
            "would prevent, a causal treatment effect, or a forecast for a current "
            "care team."
        )
        st.caption(
            f"Model: {model['configuration']}. Baseline: {baseline['score']}. "
            "The baseline is an uncalibrated ranking score; no baseline Brier "
            "score is available or implied."
        )

with honesty_tab:
    st.markdown(
        '<p class="section-intro">Use the prototype to discuss assumptions, '
        "failure modes, and evidence boundaries—not to direct patient care.</p>",
        unsafe_allow_html=True,
    )
    benefit_card, failure_card, attribution_card = st.columns(3)
    with benefit_card:
        st.markdown(
            """
            <div class="insight-card">
              <div class="small-label">People and workflow</div>
              <h3>Who may benefit—and who could be harmed</h3>
              <p>A queue may help a team reason explicitly about scarce follow-up
              capacity. No benefit to patients has been demonstrated.</p>
              <ul>
                <li>Younger or lower-utilization patients with acute clinical or
                social needs could be ranked too low.</li>
                <li>Missed or incomplete data can hide need; false positives can
                displace others or create unwanted contact.</li>
                <li>Staff may over-trust a score (automation bias) or mistake a
                queue rank for an individual care recommendation.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with failure_card:
        st.markdown(
            """
            <div class="insight-card">
              <div class="small-label">Evidence boundary</div>
              <h3>When results stop being useful</h3>
              <ul>
                <li>Source records cover US inpatient diabetes encounters from
                1999–2008; changed populations, coding, or care pathways can shift
                performance.</li>
                <li>Outpatient context and social determinants of health are
                absent; missingness and historical access patterns may encode
                inequity.</li>
                <li>Prediction is not causal evidence. These data do not show that
                contacting a person changes a readmission outcome.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with attribution_card:
        st.markdown(
            """
            <div class="insight-card">
              <div class="small-label">Provenance</div>
              <h3>Dataset and method attribution</h3>
              <p><strong>Dataset:</strong> Clore, J., Cios, K., DeShazo, J., &amp;
              Strack, B. (2014). <em>Diabetes 130-US Hospitals for Years
              1999–2008</em>. UCI Machine Learning Repository.
              DOI: <a href="https://doi.org/10.24432/C5230J">10.24432/C5230J</a>.
              CC BY 4.0.</p>
              <p><strong>Associated paper:</strong> Strack et al. (2014),
              <em>BioMed Research International</em>, Article 781670.
              DOI: <a href="https://doi.org/10.1155/2014/781670">10.1155/2014/781670</a>.</p>
              <p>Model, baseline, fixture, and demo rules are implemented in this
              repository. See README for the full methods and software notes.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "This prototype has no prospective evaluation, causal design, fairness "
        "analysis, workflow validation, or evidence of improved outcomes. Do not "
        "use it to prioritize real patients or allocate clinical resources."
    )
