"""Train the breakdown model in the format Vertex AI's prebuilt XGBoost prediction container serves.

The prebuilt container loads `model.bst` from the model directory and takes instances as plain numeric lists, so
categories are one-hot encoded with a fixed vocabulary (saved next to the model) and the feature order is fixed.

  Locally:   python -m gcp.train_vertex --local results/vertex_model
  On Vertex: run as a custom training job; reads the feature table from BigQuery and writes to $AIP_MODEL_DIR.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

NUMERIC = ["age_years", "odometer", "miles_per_week_4w", "idle_share_4w", "coolant_max_2w", "coolant_vs_baseline",
           "battery_min_2w", "battery_vs_baseline", "charge_air_codes_2w", "charge_air_codes_6w", "overheat_codes_2w",
           "thermostat_codes_6w", "brake_codes_2w", "brake_codes_6w", "voltage_codes_2w", "voltage_codes_6w",
           "transmission_codes_2w", "transmission_codes_6w", "benign_codes_6w", "all_codes_2w", "miles_since_service",
           "breakdowns_52w"]
VOCAB = {"model": ["Van-L", "Van-M", "Pickup-HD", "Pickup-LD", "EV-Van"], "region": ["hot", "temperate", "cold"],
         "industry": ["delivery", "construction", "utilities", "municipal", "rental"]}


def feature_order() -> list:
    return NUMERIC + [f"{c}={v}" for c, vs in VOCAB.items() for v in vs]


def encode(df: pd.DataFrame) -> np.ndarray:
    cols = [df[NUMERIC].astype(float).to_numpy()]
    for c, vs in VOCAB.items():
        cols.append(np.column_stack([(df[c].astype(str) == v).astype(float) for v in vs]))
    return np.column_stack(cols)


def train(df: pd.DataFrame, out_dir: str, seed: int = 0) -> xgb.Booster:
    tr = df[(df.week >= 8) & (df.week <= 63)]
    d = xgb.DMatrix(encode(tr), label=tr.breakdown_next_2w.to_numpy(), feature_names=None)
    params = {"objective": "binary:logistic", "eta": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8,
              "min_child_weight": 5, "eval_metric": "aucpr", "seed": seed, "tree_method": "hist"}
    bst = xgb.train(params, d, num_boost_round=400)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bst.save_model(str(out / "model.bst"))
    (out / "feature_order.json").write_text(json.dumps(feature_order()))
    return bst


def predict_like_vertex(model_dir: str, instances: list) -> list:
    """What the prebuilt container does: load model.bst, score a list of numeric instances."""
    bst = xgb.Booster()
    bst.load_model(str(Path(model_dir) / "model.bst"))
    return bst.predict(xgb.DMatrix(np.asarray(instances, float))).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="write the model here and read features from the local simulation")
    ap.add_argument("--bq-table", help="project.dataset.vehicle_week_training (on Vertex)")
    a = ap.parse_args()
    if a.local:
        from fleetai.sim import simulate
        from fleetai.warehouse import connect, query
        con = connect(simulate())
        df = query(con, "vehicle_week_features").merge(query(con, "vehicle_week_labels"), on=["vehicle_id", "week"])
        out = a.local
    else:
        from google.cloud import bigquery
        df = bigquery.Client().query(f"SELECT * FROM `{a.bq_table}`").to_dataframe()
        out = os.environ["AIP_MODEL_DIR"]
    train(df, out)
    print(f"model written to {out}")


if __name__ == "__main__":
    main()
