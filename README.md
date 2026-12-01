# Post-discharge follow-up prioritization

**A research prototype for discussing constrained follow-up capacity—not a
clinical decision-support system.**

The project pairs an offline dashboard with a reproducible retrospective model
evaluation. The dashboard queue contains 20 fictional cases and a hand-written
teaching score. The evaluation uses the public UCI Diabetes 130-US Hospitals
dataset. These are deliberately separate: historical model metrics never drive
the fictional live queue.

> **Research & non-clinical scope:** This prototype is not for clinical use.
> Historical readmission prediction does not establish that calls prevent
> readmissions, and this work has not demonstrated patient benefit.

## Architecture

| Component | Purpose |
| --- | --- |
| `app.py` | Three-tab Streamlit dashboard: synthetic capacity simulator, saved UCI cohort benchmark, and harm/limitations/attribution. |
| `data/demo_patients.csv` | Twenty invented demo cases; no real patient records. |
| `readmission/demo.py` | Fixed, explainable illustrative score and capacity selection. |
| `readmission/pipeline.py` | Optional UCI download, feature prep, grouped split, model and baseline metrics. |
| `readmission/evaluate.py` | Reproducible command-line evaluation that writes `results/evaluation.json`. |
| `results/evaluation.json` | Actual metrics from the full UCI cohort and one fixed patient-grouped holdout. |
| `tests/` | Unit, end-to-end evaluation, and offline dashboard interaction tests. |

## Run the dashboard

Use Python 3.12. The dashboard works from the included synthetic fixture; it
does not download or require the UCI data.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In the **Live Triage Queue Simulator**, set capacity from 0 to 20 and optionally
filter the display by age band, minimum illustrative score, and demo priority
tier. Capacity selection is assigned against the complete queue before
filtering; filtering only hides rows and does not reallocate calls. The table
shows rank, fictional case ID, age band, days since discharge, score, priority
tier, selected/deferred status, and rule inputs. A chart marks the selection
boundary on the full queue.

The displayed score is a hand-written teaching rule, not a trained model,
readmission probability, calibrated risk estimate, or validated triage policy.
High (`>=0.65`), Moderate (`>=0.40`), and Low (`<0.40`) are presentation labels
only. “High-risk coverage” means the share of cases labelled High by this demo
rule that are selected within the currently visible filtered queue; it is not
clinical coverage or a patient outcome.

## Reproduce the UCI evaluation

Download and evaluate the public cohort:

```powershell
python -m readmission.evaluate --download
```

The dataset is downloaded only when requested, cached under `data/raw/`, and
excluded from version control. To evaluate a local `diabetic_data.csv` instead:

```powershell
python -m readmission.evaluate --data path\to\diabetic_data.csv --output results\evaluation.json
```

To run tests:

```powershell
python -m pytest -q
```

### Methods and reproducibility

- **Cohort / label:** UCI Diabetes 130-US Hospitals records from 1999–2008.
  Predict `readmitted == "<30"`; `>30` and `NO` are negative.
- **Split:** one deterministic 75/25 `GroupShuffleSplit`, `random_state=42`,
  grouped on `patient_nbr`, so encounters for one patient cannot leak across
  train and test. No hyperparameter search is performed.
- **Excluded fields:** `encounter_id`, `patient_nbr`, and `readmitted`.
- **Model:** unweighted L2 logistic regression (`C=1.0`, `max_iter=1000`,
  `solver="liblinear"`, `random_state=42`). Numeric features use median
  imputation and standard scaling. Categorical features use `"Unknown"`
  imputation and one-hot encoding with `min_frequency=25` and
  `handle_unknown="infrequent_if_exist"`. The scikit-learn pipeline fits
  preprocessing on training rows only.
- **Baseline:** fixed ranking score `number_inpatient + 0.5 *
  number_emergency + 0.1 * number_outpatient`; missing utilization values are
  treated as zero. It is a ranking score, not a probability estimator.
- **Top-decile recall:** rank held-out encounters by score, select the highest
  `ceil(0.10 * n_test)` rows, and divide positive rows selected by all positive
  rows in the test set. Stable sort order resolves score ties.
- **Calibration / discrimination:** model Brier score and ROC AUC are computed
  on the same held-out rows. The baseline has no Brier score because its score
  is not a probability.
- **Environment:** direct dependencies are pinned in `requirements.txt`;
  dataset download URL, seed, split fraction, model parameters, and metric
  definitions are in `readmission/pipeline.py` and recorded in the JSON output.
  Regenerate the artifact after changing the data, code, or environment.

### Recorded full-cohort result

The checked-in `results/evaluation.json` was generated using the command above
on all **101,766 encounters** and **71,518 unique patients**. Its test partition
contains 25,642 encounters from 17,880 patients, including 2,936 encounters
labelled `<30`.

| Metric on this holdout | Logistic regression | Prior-utilization baseline |
| --- | ---: | ---: |
| Recall among highest-scored 10% (2,565 encounters) | **0.2398** (704 / 2,936) | **0.2125** (624 / 2,936) |
| ROC AUC | **0.6616** | Not reported |
| Brier score | **0.0970** | Not applicable |

The model's top-decile recall is 0.0272 higher in absolute terms on this one
retrospective holdout. In plain terms, at the same queue capacity, more
encounters that were later labelled as readmitted within 30 days fell into the
model's selected group than the baseline's. This does **not** show that a call
would have prevented any of those readmissions, that the difference will
replicate, or that prioritizing by this score improves outcomes.

## Clinical honesty, limitations, and potential harms

**Who could benefit:** a care team could use an explicit queue and capacity
control to discuss trade-offs and assumptions. This prototype does not establish
that anyone benefits.

**Who could be harmed:** false negatives could leave someone who may need
time-sensitive help lower in the queue. Younger or lower-utilization people with
acute clinical needs, unstable housing, transport barriers, or other social
needs may be under-prioritized. False positives can displace other patients,
create staff burden, or lead to unwanted contact. Historical utilization,
demographic fields, data missingness, and access patterns can encode inequity.
Automation bias may cause staff to over-trust a score or defer to a ranking
instead of listening to a patient and applying clinical judgment.

**When results stop being useful:** the cohort is historical (1999–2008),
diabetes-specific, US inpatient data from 130 hospitals. Changed populations,
coding, treatment, discharge processes, or care access can cause distribution
shift. The source does not capture complete outpatient context or social
determinants of health. The evaluation is one grouped split, not external
validation, prospective testing, a fairness assessment, workflow validation, or
a causal study. Brier score summarizes probabilistic error on this historical
holdout; it does not demonstrate calibration in a new setting or clinical
utility.

No score or ranking in this repository should be used for care, staffing,
discharge, outreach, or resource allocation decisions.

## Dataset and software attribution

- **Dataset:** Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014).
  *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine
  Learning Repository. https://doi.org/10.24432/C5230J. Licensed under Creative
  Commons Attribution 4.0 International (CC BY 4.0); provide attribution when
  sharing or adapting the dataset.
- **Associated paper:** Strack, B., DeShazo, J., Gennings, C., Olmo, J.,
  Ventura, S., Cios, K., & Clore, J. (2014). “Impact of HbA1c Measurement on
  Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient
  Record.” *BioMed Research International*, 2014, Article 781670.
  https://doi.org/10.1155/2014/781670
- **Model and code:** no pretrained or externally sourced model is used. The
  model pipeline, utilization baseline, metrics, and demo scoring rule are
  implemented in this repository. Runtime dependencies are listed and pinned
  in `requirements.txt`; individual package licenses belong to their
  respective projects.
- **Fixture:** `data/demo_patients.csv` contains invented examples created for
  this project. It is not sampled from or derived from the UCI cohort.
