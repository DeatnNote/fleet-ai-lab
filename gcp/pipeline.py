"""Vertex AI Pipeline (KFP v2): BigQuery features -> train -> evaluation gate -> register -> deploy.

  python -m gcp.pipeline --compile results/fleet_pipeline.yaml        # compile only (done in this repo)
  python -m gcp.pipeline --run --project P --region us-central1 --bucket gs://B   # submit to Vertex AI Pipelines

The gate blocks deployment unless the new model beats the warning-code rule on average precision on the
held-out weeks, so a bad retrain never reaches the endpoint.
"""

import argparse

from kfp import compiler, dsl
from kfp.dsl import Input, Metrics, Model, Output

IMAGE = "python:3.11"
PKGS = ["google-cloud-bigquery[pandas]>=3.20", "xgboost==2.1.4", "pandas>=2.1", "scikit-learn>=1.4", "db-dtypes"]


@dsl.component(base_image=IMAGE, packages_to_install=PKGS)
def train_and_evaluate(project: str, table: str, model: Output[Model], metrics: Output[Metrics]) -> float:
    import json
    import os

    import numpy as np
    import xgboost as xgb
    from google.cloud import bigquery
    from sklearn.metrics import average_precision_score

    df = bigquery.Client(project=project).query(f"SELECT * FROM `{table}`").to_dataframe()
    num = ["age_years", "odometer", "miles_per_week_4w", "idle_share_4w", "coolant_max_2w", "coolant_vs_baseline",
           "battery_min_2w", "battery_vs_baseline", "charge_air_codes_2w", "charge_air_codes_6w", "overheat_codes_2w",
           "thermostat_codes_6w", "brake_codes_2w", "brake_codes_6w", "voltage_codes_2w", "voltage_codes_6w",
           "transmission_codes_2w", "transmission_codes_6w", "benign_codes_6w", "all_codes_2w", "miles_since_service",
           "breakdowns_52w"]
    vocab = {"model": ["Van-L", "Van-M", "Pickup-HD", "Pickup-LD", "EV-Van"], "region": ["hot", "temperate", "cold"],
             "industry": ["delivery", "construction", "utilities", "municipal", "rental"]}

    def enc(d):
        cols = [d[num].astype(float).to_numpy()]
        for c, vs in vocab.items():
            cols.append(np.column_stack([(d[c].astype(str) == v).astype(float) for v in vs]))
        return np.column_stack(cols)
    tr, te = df[(df.week >= 8) & (df.week <= 63)], df[(df.week >= 76) & (df.week <= 101)]
    bst = xgb.train({"objective": "binary:logistic", "eta": 0.05, "max_depth": 5, "subsample": 0.8, "seed": 0,
                     "colsample_bytree": 0.8, "min_child_weight": 5, "tree_method": "hist"},
                    xgb.DMatrix(enc(tr), label=tr.breakdown_next_2w), num_boost_round=400)
    ap_model = float(average_precision_score(te.breakdown_next_2w, bst.predict(xgb.DMatrix(enc(te)))))
    rule = (te.charge_air_codes_2w + te.overheat_codes_2w + te.brake_codes_2w + te.voltage_codes_2w
            + te.transmission_codes_2w + 1e-6 * te.miles_since_service)
    ap_rule = float(average_precision_score(te.breakdown_next_2w, rule))
    metrics.log_metric("ap_model", ap_model)
    metrics.log_metric("ap_warning_code_rule", ap_rule)
    os.makedirs(model.path, exist_ok=True)
    bst.save_model(os.path.join(model.path, "model.bst"))
    model.metadata["framework"] = "xgboost"
    return ap_model - ap_rule


@dsl.component(base_image=IMAGE, packages_to_install=["google-cloud-aiplatform>=1.60"])
def register_and_deploy(project: str, region: str, model: Input[Model], serving_image: str, endpoint_name: str) -> str:
    from google.cloud import aiplatform
    aiplatform.init(project=project, location=region)
    m = aiplatform.Model.upload(display_name="fleet-breakdown-xgb", artifact_uri=model.uri,
                                serving_container_image_uri=serving_image)
    eps = aiplatform.Endpoint.list(filter=f'display_name="{endpoint_name}"')
    ep = eps[0] if eps else aiplatform.Endpoint.create(display_name=endpoint_name)
    m.deploy(endpoint=ep, machine_type="n1-standard-2", min_replica_count=1, max_replica_count=1,
             traffic_percentage=100)
    return ep.resource_name


@dsl.pipeline(name="fleet-breakdown-pipeline")
def pipeline(project: str, region: str = "us-central1", table: str = "",
             serving_image: str = "us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.2-1:latest",
             endpoint_name: str = "fleet-breakdown"):
    t = train_and_evaluate(project=project, table=table)
    with dsl.If(t.outputs["Output"] > 0.0, name="beats-warning-code-rule"):
        register_and_deploy(project=project, region=region, model=t.outputs["model"], serving_image=serving_image,
                            endpoint_name=endpoint_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--project")
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--bucket")
    ap.add_argument("--dataset", default="fleet_ai")
    a = ap.parse_args()
    path = a.compile or "fleet_pipeline.yaml"
    compiler.Compiler().compile(pipeline, path)
    print(f"compiled {path}")
    if a.run:
        from google.cloud import aiplatform
        aiplatform.init(project=a.project, location=a.region, staging_bucket=a.bucket)
        job = aiplatform.PipelineJob(display_name="fleet-breakdown", template_path=path, pipeline_root=f"{a.bucket}/pipeline",
                                     parameter_values={"project": a.project, "region": a.region,
                                                       "table": f"{a.project}.{a.dataset}.vehicle_week_training"})
        job.submit()
        print("submitted:", job.resource_name)


if __name__ == "__main__":
    main()
