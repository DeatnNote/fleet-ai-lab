"""Undeploy and delete the endpoint and models so nothing keeps billing.
  python -m gcp.teardown --project P --region us-central1 [--dataset fleet_ai]"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--dataset")
    a = ap.parse_args()
    from google.cloud import aiplatform
    aiplatform.init(project=a.project, location=a.region)
    for ep in aiplatform.Endpoint.list(filter='display_name="fleet-breakdown"'):
        ep.undeploy_all()
        ep.delete()
        print("deleted endpoint", ep.resource_name)
    for m in aiplatform.Model.list(filter='display_name="fleet-breakdown-xgb"'):
        m.delete()
        print("deleted model", m.resource_name)
    if a.dataset:
        from google.cloud import bigquery
        bigquery.Client(project=a.project).delete_dataset(f"{a.project}.{a.dataset}", delete_contents=True, not_found_ok=True)
        print("deleted dataset", a.dataset)


if __name__ == "__main__":
    main()
