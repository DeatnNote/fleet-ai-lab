"""Score held-out vehicle-weeks against the deployed Vertex AI endpoint: quality, agreement with the local
model, and latency.  python -m gcp.predict_endpoint --project P --region us-central1 --n 2000
(writes results/vertex_endpoint_check.json)"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--endpoint", default="fleet-breakdown")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--local-model", default="results/vertex_model")
    a = ap.parse_args()
    from google.cloud import aiplatform
    from sklearn.metrics import average_precision_score, roc_auc_score

    from fleetai.sim import simulate
    from fleetai.warehouse import connect, query
    from gcp.train_vertex import encode, predict_like_vertex
    aiplatform.init(project=a.project, location=a.region)
    ep = aiplatform.Endpoint.list(filter=f'display_name="{a.endpoint}"')[0]
    con = connect(simulate())
    df = query(con, "vehicle_week_features").merge(query(con, "vehicle_week_labels"), on=["vehicle_id", "week"])
    te = df[(df.week >= 76) & (df.week <= 101)]
    rows = te.sample(a.n, random_state=0)
    X = encode(rows).tolist()
    lat, preds = [], []
    for i in range(0, len(X), 100):
        t = time.time()
        preds += ep.predict(instances=X[i:i + 100]).predictions
        lat.append((time.time() - t) * 1000)
    preds = np.asarray(preds, float).ravel()
    y = rows.breakdown_next_2w.to_numpy()
    rep = {"instances": len(X), "positives": int(y.sum()), "endpoint_auc": float(roc_auc_score(y, preds)),
           "endpoint_ap": float(average_precision_score(y, preds)),
           "batch_of_100_latency_ms": {"p50": float(np.median(lat)), "max": float(np.max(lat))}}
    try:
        local = np.asarray(predict_like_vertex(a.local_model, X))
        rep["rank_correlation_with_local_model"] = float(np.corrcoef(np.argsort(np.argsort(preds)),
                                                                     np.argsort(np.argsort(local)))[0, 1])
    except Exception as e:
        rep["local_model"] = f"not compared ({type(e).__name__}); run python -m gcp.train_vertex --local {a.local_model}"
    print(json.dumps(rep, indent=2))
    open("results/vertex_endpoint_check.json", "w").write(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
