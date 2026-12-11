"""Load the simulated fleet into BigQuery and build the feature and training tables with the same SQL files.

  python -m gcp.bigquery_load --project YOUR_PROJECT --dataset fleet_ai --location US

Costs: the tables are small (well under 1 GB); loads are free and the queries scan a few hundred MB.
"""
from __future__ import annotations

import argparse

from fleetai.sim import simulate
from fleetai.warehouse import TABLES, bigquery_sql


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--dataset", default="fleet_ai")
    ap.add_argument("--location", default="US")
    a = ap.parse_args()
    from google.cloud import bigquery
    bq = bigquery.Client(project=a.project)
    ds = f"{a.project}.{a.dataset}"
    bq.create_dataset(bigquery.Dataset(ds), exists_ok=True)
    f = simulate()
    for t in TABLES:
        job = bq.load_table_from_dataframe(getattr(f, t), f"{ds}.{t}",
                                           job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE"))
        job.result()
        print(f"loaded {t}: {bq.get_table(f'{ds}.{t}').num_rows:,} rows")
    for name in ("vehicle_week_features", "vehicle_week_labels", "customer_month_features", "customer_month_labels"):
        bq.query(f"CREATE OR REPLACE TABLE `{ds}.{name}` AS " + bigquery_sql(name, ds)).result()
        print(f"built {name}")
    bq.query(f"""CREATE OR REPLACE TABLE `{ds}.vehicle_week_training` AS
                 SELECT f.*, l.breakdown_next_2w FROM `{ds}.vehicle_week_features` f
                 JOIN `{ds}.vehicle_week_labels` l USING (vehicle_id, week)""").result()
    print("built vehicle_week_training")


if __name__ == "__main__":
    main()
