"""Every number in the README.  python -m fleetai.study [--llm claude|gemini] [--n 60]  ->  results/*.json"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import assistant as A
from .models import (BREAKDOWN_FEATURES, CHURN_FEATURES, SAVING, classification_metrics, contributions, fit_xgb, frame,
                     inspection_policy, rule_scores, split)
from .sim import ACTION, CODES, COMPONENTS, simulate
from .warehouse import connect, query

OUT = Path("results")
CAPACITIES = (0.0025, 0.005, 0.01, 0.02)


def build(seed=7):
    f = simulate(seed)
    con = connect(f)
    X = query(con, "vehicle_week_features").merge(query(con, "vehicle_week_labels"), on=["vehicle_id", "week"])
    C = query(con, "customer_month_features").merge(query(con, "customer_month_labels"), on=["customer_id", "month"])
    return f, con, X, C


def component_labels(X: pd.DataFrame, breakdowns: pd.DataFrame) -> pd.Series:
    nxt = {}
    for r in breakdowns.itertuples():
        for d in (1, 2):
            nxt.setdefault((r.vehicle_id, r.week - d), r.component)
    return pd.Series([nxt.get((v, w)) for v, w in zip(X.vehicle_id, X.week)], index=X.index)


def breakdown_study(f, X) -> dict:
    tr, te = split(X, "train"), split(X, "test")
    m = fit_xgb(tr, tr.breakdown_next_2w, BREAKDOWN_FEATURES)
    p = m.predict_proba(frame(te, BREAKDOWN_FEATURES))[:, 1]
    R = {"rows": {"train": int(len(tr)), "test": int(len(te))}, "metrics": {"xgboost": classification_metrics(te.breakdown_next_2w, p)}}
    rules = rule_scores(te)
    for k, v in rules.items():
        R["metrics"][k] = classification_metrics(te.breakdown_next_2w, v)
    sc = te[["vehicle_id", "week"]].copy()
    R["policy"] = {}
    for cap in CAPACITIES:
        R["policy"][str(cap)] = {}
        for name, s in [("xgboost", p), *rules.items()]:
            sc["score"] = s
            R["policy"][str(cap)][name] = inspection_policy(sc, f.defects, capacity=cap)
    imp = m.get_booster().get_score(importance_type="total_gain")
    R["top_features"] = sorted(imp.items(), key=lambda kv: -kv[1])[:10]
    return R, m, p


def churn_study(C) -> dict:
    C = C.copy()
    tr, te = C[C.month <= 15], C[(C.month >= 17) & (C.month <= 22)]
    m = fit_xgb(tr, tr.churn_next_3m, CHURN_FEATURES)
    p = m.predict_proba(frame(te, CHURN_FEATURES))[:, 1]
    y = te.churn_next_3m.to_numpy()
    out = {"rows": {"train": int(len(tr)), "test": int(len(te))}, "base_rate": float(y.mean()),
           "xgboost": classification_metrics(y, p),
           "rule_breakdowns_per_vehicle": classification_metrics(y, te.breakdowns_per_vehicle_3m.to_numpy()),
           "rule_price_increase": classification_metrics(y, te.price_increase.to_numpy() + 1e-3 * te.tickets_per_vehicle_3m.to_numpy())}
    k = int(0.1 * len(te))
    for name, s in [("xgboost", p), ("rule_breakdowns_per_vehicle", te.breakdowns_per_vehicle_3m.to_numpy())]:
        top = np.argsort(-s)[:k]
        out[name]["churners_in_top_10pct"] = float(y[top].sum() / max(y.sum(), 1))
    imp = m.get_booster().get_score(importance_type="total_gain")
    out["top_features"] = sorted(imp.items(), key=lambda kv: -kv[1])[:6]
    return out


def assistant_cases(f, X, m, p, n: int = 300, seed: int = 0):
    """A sample of the vehicles the model would send to the shop at 2% weekly capacity in the test period."""
    te = split(X, "test").copy()
    te["score"] = p
    te["pct"] = te.groupby("week").score.rank(pct=True) * 100
    flagged = te[te.pct >= 98].sample(n, random_state=seed)
    # component model: trained on rows followed by a breakdown, label = component
    tr = split(X, "train").copy()
    tr["comp"] = component_labels(tr, f.breakdowns)
    pos = tr[tr.comp.notna()]
    cm = fit_xgb(pos, pos.comp.map({c: i for i, c in enumerate(COMPONENTS)}), BREAKDOWN_FEATURES,
                 objective="multi:softprob", num_class=len(COMPONENTS))
    comp_p = cm.predict_proba(frame(flagged, BREAKDOWN_FEATURES))
    drivers = contributions(m, flagged, BREAKDOWN_FEATURES)
    fa = f.faults
    defects = f.defects[f.defects.outcome == "breakdown"]
    cases = []
    for i, (_, r) in enumerate(flagged.iterrows()):
        recent = fa[(fa.vehicle_id == r.vehicle_id) & fa.week.between(r.week - 1, r.week)].groupby("code")["count"].sum().to_dict()
        facts = A.build_facts(r, r.score, r.pct, drivers[i], recent, dict(zip(COMPONENTS, comp_p[i])))
        d = defects[(defects.vehicle_id == r.vehicle_id) & (defects.onset_week <= r.week) & (defects.end_week > r.week)]
        truth = d.component.iloc[0] if len(d) else None
        cases.append({"facts": facts, "truth_component": truth})
    return cases


def code_lookup(facts, bulletins) -> dict:
    """Baseline: look up the most frequent active code in the bulletins (what a manual lookup would do)."""
    if not facts["active_codes"]:
        return {"action": "no_action_monitor"}
    code = max(facts["active_codes"], key=facts["active_codes"].get)
    b = next((x for x in bulletins if code in x["codes"] and facts["model"] in x["models"]), None)
    return {"action": b["action"] if b else "no_action_monitor"}


def assistant_study(f, cases, writer=None) -> dict:
    R = A.Retriever(f.bulletins)
    rows = []
    for c in cases:
        fx = c["facts"]
        ret = R.search(fx["model"], list(fx["active_codes"]), A.query_text(fx))
        truth = c["truth_component"]
        right_action = ACTION[truth] if truth else None
        a = A.answer(fx, ret, writer)
        lk = code_lookup(fx, f.bulletins)
        rows.append({"truth": truth, "retrieved_right": bool(truth) and any(x["component"] == truth for x in ret),
                     "action": a["action"], "action_right": a["action"] == right_action,
                     "lookup_right": lk["action"] == right_action, "writer": a["writer"],
                     "attempts": a.get("attempts"), "problems": a.get("problems", []),
                     "remove_from_service": a.get("remove_from_service"), "has_codes": bool(fx["active_codes"])})
    df = pd.DataFrame(rows)
    d = df[df.truth.notna()]
    out = {"cases": int(len(df)), "with_active_defect": int(len(d)),
           "retrieval_recall_at_3": float(d.retrieved_right.mean()),
           "action_accuracy": float(d.action_right.mean()), "code_lookup_action_accuracy": float(d.lookup_right.mean()),
           "action_accuracy_no_codes": float(d[~d.has_codes].action_right.mean()) if (~d.has_codes).any() else None,
           "lookup_accuracy_no_codes": float(d[~d.has_codes].lookup_right.mean()) if (~d.has_codes).any() else None,
           "defects_without_codes": int((~d.has_codes).sum()),
           "brake_cases": int((d.truth == "brakes").sum()),
           "brake_cases_removed_from_service": int(((d.truth == "brakes") & (df.loc[d.index, "remove_from_service"] == True)).sum()),
           "writers": df.writer.value_counts().to_dict(),
           "answers_failing_check": int((df.problems.str.len() > 0).sum())}
    if writer is not None:
        out["first_try"] = int((df.attempts == 1).sum())
        out["after_retry"] = int((df.attempts == 2).sum())
        out["usage"] = writer.usage
        out["sample_problems"] = [p for ps in df.problems for p in ps][:20]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["claude", "gemini"])
    ap.add_argument("--n", type=int, default=60, help="cases for the LLM run")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    f, con, X, C = build(7)
    R = {"data": {"customers": int(len(f.customers)), "vehicles": int(len(f.vehicles)), "vehicle_weeks": int(len(X)),
                  "fault_rows": int(len(f.faults)), "breakdowns": int(len(f.breakdowns)),
                  "defects": f.defects.outcome.value_counts().to_dict(), "defects_with_warning_signs": float(f.defects.warning_signs.mean()),
                  "customers_churned": int((f.customers.churn_week >= 0).sum()), "bulletins": len(f.bulletins),
                  "saving_per_prevented_breakdown": SAVING}}
    R["breakdown"], m, p = breakdown_study(f, X)
    R["churn"] = churn_study(C)
    cases = assistant_cases(f, X, m, p)
    if a.llm:
        w = A.ClaudeWriter() if a.llm == "claude" else A.GeminiWriter()
        res = {"writer": a.llm, "n": a.n, "result": assistant_study(f, cases[:a.n], w),
               "template_same_cases": assistant_study(f, cases[:a.n])}
        (OUT / f"assistant_{a.llm}.json").write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps(res, indent=2, default=str))
        return
    R["assistant_template"] = assistant_study(f, cases)
    rob = []
    for s in range(1, a.seeds + 1):
        fs, _, Xs, _ = build(100 + s)
        Rs, _, _ = breakdown_study(fs, Xs)
        rob.append({"seed": 100 + s, **{k: Rs["policy"]["0.005"][k]["prevented_share"] for k in Rs["policy"]["0.005"]},
                    "auc_xgboost": Rs["metrics"]["xgboost"]["auc"]})
    R["robustness_0.5pct"] = rob
    R["seconds"] = time.time() - t0
    (OUT / "results.json").write_text(json.dumps(R, indent=2, default=str))
    print(json.dumps({k: R[k] for k in ("data",)}, indent=1, default=str))
    print(json.dumps({c: {k: (v["breakdowns_prevented"], round(v["prevented_share"], 3)) for k, v in d.items()}
                      for c, d in R["breakdown"]["policy"].items()}, indent=1))
    print(json.dumps(R["churn"], indent=1, default=str)); print(json.dumps(R["assistant_template"], indent=1, default=str))
    print(rob)


if __name__ == "__main__":
    main()
