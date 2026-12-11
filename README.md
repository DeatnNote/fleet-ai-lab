# Commercial Fleet AI Lab — Breakdown Prediction on BigQuery + Vertex AI, with a Grounded GenAI Fleet Assistant

A fleet manager has a few hundred vans and pickups, a telematics feed full of fault codes, and a shop that can
inspect only a handful of vehicles a week. Which vehicles should go in this week, and why? This lab answers that
end to end:

- **BigQuery feature SQL.** Rolling fault-code counts, sensor readings against each vehicle's own baseline,
  service history and labels. Written once in BigQuery Standard SQL and run locally on DuckDB via `sqlglot`, so
  the same files run in both places.
- **XGBoost breakdown model.** It predicts which vehicles will break down on the road in the next two weeks. It
  is judged by the number that matters: **breakdowns prevented when the shop can only inspect so many vehicles
  a week.** It is compared with the rules a fleet team would actually use.
- **A grounded GenAI assistant** for "why is this vehicle flagged and what should we do?":
  - it retrieves service bulletins;
  - it writes the answer with Gemini on Vertex AI or Claude, using a JSON schema;
  - **a check rejects any answer that:**
    - quotes a number or fault code not in the data;
    - cites a bulletin that wasn't retrieved, or recommends a different action than that bulletin;
    - fails to take a vehicle off the road when a brake bulletin says so.
- **Vertex AI deployment:**
  - a KFP v2 pipeline: BigQuery → train → **evaluation gate** (must beat the warning-code rule) → register →
    deploy to an endpoint;
  - a model in the format of Vertex's prebuilt XGBoost container;
  - scripts to load BigQuery, check the endpoint, and tear everything down.
- **FastAPI service:** a weekly inspection list per fleet, plus an explanation endpoint for each vehicle.

> **Status: what ran where.**
> - **Ran here:** everything locally — simulation, the BigQuery SQL (on DuckDB), models, assistant (template
>   writer), API, 11 tests — and the Vertex pipeline compiled to `results/fleet_pipeline.yaml`.
> - **Not yet run:** **nothing has been run on Google Cloud, and Gemini and Claude have not been run on the
>   assistant.** The steps below do both; the README will then report what happened.

> **Simulated fleet, known truth.** 300 fleet customers, 5,145 vehicles, 104 weeks (2024-07 to 2026-06), 3,617
> roadside breakdowns. Every defect's hidden start, component and failure week is known, which makes "breakdowns
> prevented" countable. Vehicle models are generic ("Van-L", "Pickup-HD"); fault codes are standard SAE codes;
> the service bulletins are invented. Not Ford data.

## The simulation

**How a defect behaves:**
- **Five hidden components per vehicle:** charge-air (turbo), cooling, brakes, 12-volt battery, transmission.
  EV vans have no turbo or transmission.
- **A defect starts quietly** and breaks the vehicle down 1–6 weeks later.
- **70% of defects show warning signs:**
  - **sensors drift first:** coolant temperature creeps up and battery voltage sags against the vehicle's own
    baseline;
  - **codes come later:** the control module sets a fault code only once a threshold is crossed, late in the
    defect's life.
- **30% give no warning.**

**Noise and maintenance:**
- **Harmless codes:** about half of vehicles log EVAP leaks, fuel-cap codes and body-module messages.
- **Scheduled service** catches some defects, and overdue service makes brake, cooling and transmission
  defects more likely.

**Customers:** they cancel their telematics subscription more often after breakdowns and support tickets, and
after a 15% price increase on the basic plan. Their vehicles then stop reporting.

**Splits:** train on weeks 8–63, test on weeks 76–101 (108K vehicle-weeks, 930 breakdowns in the test period).

**Value per breakdown prevented:** $3,850 (tow $650, roadside repair premium $1,400, 4 days of downtime at
$450). Each inspection costs $120. All of these are placeholders.

## Results

### Which vehicles go to the shop

![capacity](results/capacity.png)

**Policy test:** each week, inspect the top *x*% of reporting vehicles. An inspection finds an active defect 90%
of the time and fixes it before the breakdown.

| Breakdowns prevented in 26 test weeks | 0.25% of fleet/week | **0.5%** | 1% | 2% |
|---|---|---|---|---|
| Most overdue service first | 1.0% | 1.2% | 2.4% | 5.1% |
| Most fault codes first | 7.3% | 14.7% | 27.0% | 45.9% |
| Warning codes first (dashboard rule) | 9.0% | 32.2% | 57.4% | 61.3% |
| **XGBoost risk model** | **26.5%** | **48.9%** | **61.6%** | **63.4%** |

- **Tight capacity is where the model earns its place.** Inspecting 0.5% of the fleet a week (544 inspections):
  - **XGBoost** prevented 455 of 930 breakdowns, worth $1.69M net of inspection costs;
  - **the dashboard rule** prevented 299 ($1.09M);
  - **most fault codes first** prevented 137.

  On three more simulated fleets the model prevented 52–56% vs. 35–40% for the dashboard rule.
- **Why it wins:** it sees sensor drift *before* any code is set, and it learns which codes are harmless. "Most
  fault codes first" wastes inspections on vehicles that log a fuel-cap code every week.
- **With ample capacity, a sensible rule gets close.** At 2% a week the model and the dashboard rule are 63% vs.
  61%. Both approach the ceiling, because 30% of defects give no warning at all.
- **Service intervals alone predict almost nothing** (AUC 0.51). Classification metrics overall: XGBoost AUC
  0.832 / average precision 0.545 vs. 0.806 / 0.234 for the dashboard rule (1.6% of vehicle-weeks are followed by
  a breakdown).

### The assistant: "why is this vehicle flagged, and what should we do?"

300 vehicles the model flagged in the test weeks (top 2%), 199 of which had a real defect:

| | Code lookup (most frequent code → bulletin) | **Assistant (template writer)** |
|---|---|---|
| Right action for the real defect | 84.4% | **97.5%** |
| Defects with no fault code yet (9 cases) | 0% | **100%** (sensor drift + component model) |
| Right bulletin in the top 3 retrieved | — | 99.0% |
| Brake defects taken off the road | — | 37 of 38 |
| Answers failing the grounding check | — | 0 of 300 |

- **What each answer contains:**
  - the risk score and percentile;
  - the top drivers, from XGBoost's per-feature contributions;
  - active codes with their meanings, and sensor readings against the vehicle's baseline;
  - the likely component, from a second XGBoost model;
  - one retrieved bulletin and its action.
- **The miss:** in one brake case the component model ranked another component first, so the answer did not say
  "remove from service". That is the case for keeping a person in the loop on brake-related flags.
- **Not yet measured:** the LLM writers (Gemini, Claude) go through the same check with one retry, then fall back
  to the template. Their results will be added after the GCP run.

### Subscription churn (honest negative result)

On 300 customers, XGBoost on breakdowns, downtime, tickets, usage and tenure scored AUC 0.62. Simply flagging
customers who got the price increase scored 0.67. With this few customers the model doesn't beat the simple
flag, so it isn't used. The useful finding is the business one: breakdowns and the price increase drive
cancellations, which is another reason to prevent breakdowns.

## Run it locally

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                   # 11 tests (~30 s)
python -m fleetai.study                     # results/results.json (~2 min, incl. 3 extra fleets)
python -m fleetai.report                    # results/capacity.png
uvicorn fleetai.service:app                 # http://localhost:8000/docs
#   GET /fleets/F0010/inspection-list?week=90
#   GET /vehicles/F0010-003/explain?week=90

# Claude as the assistant's writer, 60 flagged vehicles (a few cents on Haiku)
$env:ANTHROPIC_API_KEY = "sk-ant-..."       # in your shell only; never commit it
python -m fleetai.study --llm claude --n 60 # results/assistant_claude.json
```

## Run it on Google Cloud (BigQuery + Vertex AI + Gemini)

Use a personal project with the free trial. **Approximate cost** (check current pricing):
- **BigQuery** and the **pipeline run:** cents;
- **the endpoint:** an n1-standard-2 machine bills per hour while deployed, so delete it the same day with
  `gcp.teardown`;
- **Gemini Flash:** for 60 answers, cents.

```powershell
# 0. One-time setup (Google Cloud CLI installed)
gcloud auth login; gcloud auth application-default login
gcloud config set project YOUR_PROJECT
gcloud services enable aiplatform.googleapis.com bigquery.googleapis.com storage.googleapis.com
gcloud storage buckets create gs://YOUR_PROJECT-fleet-ai --location=us-central1
# the pipeline runs as the Compute Engine default service account: give it BigQuery access
$SA = "$(gcloud projects describe YOUR_PROJECT --format='value(projectNumber)')-compute@developer.gserviceaccount.com"
gcloud projects add-iam-policy-binding YOUR_PROJECT --member="serviceAccount:$SA" --role="roles/bigquery.user"
gcloud projects add-iam-policy-binding YOUR_PROJECT --member="serviceAccount:$SA" --role="roles/bigquery.dataViewer"

# 1. Load the fleet into BigQuery and build features with the same SQL files
python -m gcp.bigquery_load --project YOUR_PROJECT --dataset fleet_ai

# 2. Vertex AI Pipeline: train -> gate -> register -> deploy (about 15-25 minutes)
python -m gcp.pipeline --compile results/fleet_pipeline.yaml --run --project YOUR_PROJECT --region us-central1 --bucket gs://YOUR_PROJECT-fleet-ai

# 3. Check the endpoint (quality, latency, agreement with a local model trained the same way)
pip install xgboost==2.1.4                  # same version as the serving container
python -m gcp.train_vertex --local results/vertex_model
python -m gcp.predict_endpoint --project YOUR_PROJECT --region us-central1 --n 2000

# 4. Gemini on Vertex AI as the assistant's writer
$env:GOOGLE_CLOUD_PROJECT = "YOUR_PROJECT"; $env:GOOGLE_CLOUD_LOCATION = "us-central1"
python -m fleetai.study --llm gemini --n 60 # results/assistant_gemini.json

# 5. Tear down (the endpoint bills by the hour)
python -m gcp.teardown --project YOUR_PROJECT --region us-central1 --dataset fleet_ai
```

Send back `results/vertex_endpoint_check.json`, `results/assistant_gemini.json` (and `assistant_claude.json`)
plus a screenshot of the pipeline run, and the README will report them.

## Layout
```
sql/              BigQuery Standard SQL: vehicle-week and customer-month features and labels
fleetai/
  sim.py          customers, vehicles, weekly telematics, fault codes, defects, service, breakdowns, churn, bulletins
  warehouse.py    loads tables into DuckDB and runs the BigQuery SQL through sqlglot
  models.py       XGBoost models, rules, inspection-capacity simulation, per-feature contributions
  assistant.py    facts, retrieval, template / Gemini / Claude writers, the grounding check
  study.py, report.py, service.py
gcp/
  bigquery_load.py   load tables, build feature tables in BigQuery
  train_vertex.py    model.bst in the prebuilt XGBoost container's format (+ local parity check)
  pipeline.py        KFP v2 pipeline with an evaluation gate, compiled to results/fleet_pipeline.yaml
  predict_endpoint.py, teardown.py
tests/            11 tests: SQL runs, features look only backwards, labels, policy accounting, model > random,
                  assistant check (numbers, codes, actions, safety), LLM retry/fallback, Vertex model format,
                  pipeline compiles, API
```

## Limits
- **Simulated fleet.** Real telematics has more codes, gaps and dealer-repair records. The size of the gains is
  illustrative.
- **The inspection model is simplified.** An inspection finds an active defect 90% of the time, whatever the
  component.
- **Not yet run on Google Cloud.** The GCP code is compiled and its model format is tested, but BigQuery,
  Vertex AI and Gemini have not run here (see Status).
