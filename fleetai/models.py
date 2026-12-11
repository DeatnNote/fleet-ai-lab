"""Breakdown prediction, which component, and subscription churn, with XGBoost; plus the policies they are
compared against and the weekly inspection-capacity simulation that turns scores into dollars."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from .sim import BREAKDOWN_DAYS, BREAKDOWN_PREMIUM, COMPONENTS, DOWNTIME_DAY, INSPECTION, TOW

CATS = ["model", "region", "industry"]
BREAKDOWN_FEATURES = [
    "age_years", "odometer", "miles_per_week_4w", "idle_share_4w", "coolant_max_2w", "coolant_vs_baseline",
    "battery_min_2w", "battery_vs_baseline", "charge_air_codes_2w", "charge_air_codes_6w", "overheat_codes_2w",
    "thermostat_codes_6w", "brake_codes_2w", "brake_codes_6w", "voltage_codes_2w", "voltage_codes_6w",
    "transmission_codes_2w", "transmission_codes_6w", "benign_codes_6w", "all_codes_2w", "miles_since_service",
    "breakdowns_52w"] + CATS
CHURN_FEATURES = ["fleet_size", "tenure_months", "price_increase", "vehicles_reporting", "breakdowns_per_vehicle_3m",
                  "downtime_days_per_vehicle_3m", "tickets_per_vehicle_3m", "miles_share_recent_half", "plan", "industry"]
SPLIT = {"train": (8, 63), "val": (64, 75), "test": (76, 101)}            # weeks (labels need t+2 <= 103)
SAVING = TOW + BREAKDOWN_PREMIUM + DOWNTIME_DAY * BREAKDOWN_DAYS


def frame(X: pd.DataFrame, features) -> pd.DataFrame:
    out = X[features].copy()
    for c in CATS + ["plan"]:
        if c in out:
            out[c] = out[c].astype("category")
    return out


def fit_xgb(X, y, features, objective="binary:logistic", num_class=None, seed=0):
    params = dict(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, enable_categorical=True, tree_method="hist", random_state=seed,
                  objective=objective, eval_metric="aucpr" if num_class is None else "mlogloss")
    if num_class:
        params["num_class"] = num_class
        m = xgb.XGBClassifier(**params)
    else:
        m = xgb.XGBClassifier(**params)
    return m.fit(frame(X, features), y)


def split(df: pd.DataFrame, name: str, col: str = "week") -> pd.DataFrame:
    lo, hi = SPLIT[name]
    return df[(df[col] >= lo) & (df[col] <= hi)]


def contributions(model, X: pd.DataFrame, features, top: int = 3) -> list:
    """Per-row top drivers (SHAP-style contributions from XGBoost) with the feature values behind them."""
    dm = xgb.DMatrix(frame(X, features), enable_categorical=True)
    c = model.get_booster().predict(dm, pred_contribs=True)[:, :-1]
    out = []
    for i in range(len(X)):
        idx = np.argsort(-c[i])[:top]
        out.append([{"feature": features[j], "value": (X.iloc[i][features[j]] if features[j] not in CATS else str(X.iloc[i][features[j]])),
                     "contribution": float(c[i, j])} for j in idx if c[i, j] > 0])
    return out


# ------------------------------------------------------------------ weekly inspection capacity simulation
def _found(vehicle_id: str, week: int, sensitivity: float = 0.9) -> bool:
    h = int(hashlib.md5(f"{vehicle_id}-{week}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < sensitivity


def inspection_policy(scores: pd.DataFrame, defects: pd.DataFrame, capacity: float = 0.01,
                      weeks=None, cooldown: int = 4) -> dict:
    """Each week, inspect the top `capacity` share of reporting vehicles by score. An inspection finds an active
    defect (onset <= week < failure) 90% of the time and fixes it before the breakdown. scores: vehicle_id, week, score."""
    bd = defects[defects.outcome == "breakdown"]
    weeks = sorted(scores.week.unique()) if weeks is None else weeks
    by_v = {v: g[["onset_week", "end_week", "component"]].to_numpy() for v, g in bd.groupby("vehicle_id")}
    last_insp, prevented, inspections = {}, set(), 0
    comps = []
    for w in weeks:
        s = scores[scores.week == w]
        k = max(1, int(round(capacity * len(s))))
        cand = s[~s.vehicle_id.map(lambda v: w - last_insp.get(v, -99) < cooldown)].nlargest(k, "score")
        for v in cand.vehicle_id:
            inspections += 1
            last_insp[v] = w
            for onset, end, comp in by_v.get(v, []):
                if onset <= w < end and (v, onset) not in prevented and _found(v, w):
                    prevented.add((v, onset))
                    comps.append(comp)
    total = int(((bd.end_week >= weeks[0] + 1) & (bd.end_week <= weeks[-1] + 2)).sum())
    return {"inspections": inspections, "breakdowns_prevented": len(prevented), "breakdowns_in_period": total,
            "prevented_share": len(prevented) / max(total, 1),
            "net_value": len(prevented) * SAVING - inspections * INSPECTION,
            "prevented_by_component": pd.Series(comps).value_counts().to_dict() if comps else {}}


def rule_scores(X: pd.DataFrame) -> dict:
    """What a fleet team would do without a model."""
    precursor = (X.charge_air_codes_2w + X.overheat_codes_2w + X.brake_codes_2w + X.voltage_codes_2w
                 + X.transmission_codes_2w)
    return {"overdue_service_first": X.miles_since_service.to_numpy(float),
            "most_fault_codes_first": X.all_codes_2w.to_numpy(float),
            "warning_codes_first (dashboard rule)": (precursor + 0.001 * X.miles_since_service / 1000).to_numpy(float)}


def classification_metrics(y, s) -> dict:
    return {"auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s)), "base_rate": float(np.mean(y))}
