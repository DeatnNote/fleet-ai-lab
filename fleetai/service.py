"""FastAPI service.  uvicorn fleetai.service:app

  GET /fleets/{customer_id}/inspection-list?week=90&k=5   this week's highest-risk vehicles for a fleet
  GET /vehicles/{vehicle_id}/explain?week=90              risk, drivers, retrieved bulletins and a checked answer
"""
from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException

from . import assistant as A
from .models import BREAKDOWN_FEATURES, contributions, fit_xgb, frame, split
from .sim import COMPONENTS, simulate
from .study import component_labels
from .warehouse import connect, query


def load_state(seed: int = 7) -> dict:
    f = simulate(seed)
    con = connect(f)
    X = query(con, "vehicle_week_features").merge(query(con, "vehicle_week_labels"), on=["vehicle_id", "week"])
    tr = split(X, "train").copy()
    m = fit_xgb(tr, tr.breakdown_next_2w, BREAKDOWN_FEATURES)
    tr["comp"] = component_labels(tr, f.breakdowns)
    pos = tr[tr.comp.notna()]
    cm = fit_xgb(pos, pos.comp.map({c: i for i, c in enumerate(COMPONENTS)}), BREAKDOWN_FEATURES,
                 objective="multi:softprob", num_class=len(COMPONENTS))
    X["score"] = m.predict_proba(frame(X, BREAKDOWN_FEATURES))[:, 1]
    X["pct"] = X.groupby("week").score.rank(pct=True) * 100
    return {"fleet": f, "X": X, "model": m, "comp": cm, "retriever": A.Retriever(f.bulletins)}


def create_app(state: dict | None = None, writer=None) -> FastAPI:
    app = FastAPI(title="Commercial Fleet AI")
    S = state or {}

    @app.on_event("startup")
    def _start():
        if not S:
            S.update(load_state())

    @app.get("/fleets/{customer_id}/inspection-list")
    def inspection_list(customer_id: str, week: int, k: int = 5):
        X = S["X"]
        rows = X[(X.customer_id == customer_id) & (X.week == week)].nlargest(k, "score")
        if rows.empty:
            raise HTTPException(404, "no vehicles reporting for that fleet and week")
        return [{"vehicle_id": r.vehicle_id, "risk_next_2_weeks": round(float(r.score), 3),
                 "risk_percentile": round(float(r.pct), 1)} for r in rows.itertuples()]

    @app.get("/vehicles/{vehicle_id}/explain")
    def explain(vehicle_id: str, week: int):
        X, f = S["X"], S["fleet"]
        row = X[(X.vehicle_id == vehicle_id) & (X.week == week)]
        if row.empty:
            raise HTTPException(404, "vehicle not reporting that week")
        r = row.iloc[0]
        drivers = contributions(S["model"], row, BREAKDOWN_FEATURES)[0]
        fa = f.faults
        recent = fa[(fa.vehicle_id == vehicle_id) & fa.week.between(week - 1, week)].groupby("code")["count"].sum().to_dict()
        cp = S["comp"].predict_proba(frame(row, BREAKDOWN_FEATURES))[0]
        facts = A.build_facts(r, r.score, r.pct, drivers, recent, dict(zip(COMPONENTS, cp)))
        ret = S["retriever"].search(facts["model"], list(facts["active_codes"]), A.query_text(facts))
        return {"facts": facts, "bulletins": [b["id"] for b in ret], "answer": A.answer(facts, ret, writer)}

    return app


app = create_app()
