import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fleetai import assistant as A
from fleetai.models import BREAKDOWN_FEATURES, fit_xgb, frame, inspection_policy, split
from fleetai.sim import ACTION, COMPONENTS, simulate
from fleetai.warehouse import bigquery_sql, connect, query, to_duckdb


@pytest.fixture(scope="module")
def world():
    f = simulate(seed=11, n_customers=80)
    con = connect(f)
    X = query(con, "vehicle_week_features").merge(query(con, "vehicle_week_labels"), on=["vehicle_id", "week"])
    return f, con, X


def test_sql_is_bigquery_and_runs_locally(world):
    import sqlglot
    _, con, _ = world
    for name in ("vehicle_week_features", "vehicle_week_labels", "customer_month_features", "customer_month_labels"):
        sql = bigquery_sql(name, "proj.ds")
        assert "`proj.ds." in sql
        sqlglot.parse_one(sql, read="bigquery")                 # valid BigQuery syntax
        assert len(query(con, name)) > 0                        # and the transpiled DuckDB version runs


def test_features_only_look_backwards(world):
    f, con, X = world
    v = X.vehicle_id.iloc[0]
    one = X[X.vehicle_id == v].sort_values("week")
    fa = f.faults[f.faults.vehicle_id == v]
    for w in one.week.iloc[5:10]:
        codes = fa[fa.week.between(w - 1, w) & fa.code.isin(["P0299", "P0234"])]["count"].sum()
        assert one[one.week == w].charge_air_codes_2w.iloc[0] == codes


def test_labels_match_breakdowns(world):
    f, _, X = world
    b = f.breakdowns.iloc[0]
    row = X[(X.vehicle_id == b.vehicle_id) & (X.week == b.week - 1)]
    if len(row):
        assert row.breakdown_next_2w.iloc[0] == 1


def test_inspection_policy_counts_each_defect_once(world):
    f, _, X = world
    te = split(X, "test")[["vehicle_id", "week"]].copy()
    d = f.defects[f.defects.outcome == "breakdown"]
    # oracle: score = 1 if the vehicle has an active defect
    act = set()
    for r in d.itertuples():
        for w in range(r.onset_week, r.end_week):
            act.add((r.vehicle_id, w))
    te["score"] = [float((v, w) in act) for v, w in zip(te.vehicle_id, te.week)]
    o = inspection_policy(te, f.defects, capacity=0.05)
    te["score"] = np.random.default_rng(0).random(len(te))
    r = inspection_policy(te, f.defects, capacity=0.05)
    assert o["breakdowns_prevented"] > 3 * r["breakdowns_prevented"]
    assert o["breakdowns_prevented"] <= o["breakdowns_in_period"]


def test_model_beats_random(world):
    f, _, X = world
    tr, te = split(X, "train"), split(X, "test")
    m = fit_xgb(tr, tr.breakdown_next_2w, BREAKDOWN_FEATURES)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(te.breakdown_next_2w, m.predict_proba(frame(te, BREAKDOWN_FEATURES))[:, 1]) > 0.75


def _facts(codes, comp="brakes", model="Van-L"):
    row = {"vehicle_id": "F0001-001", "week": 90, "model": model, "age_years": 4, "odometer": 120000,
           "coolant_max_2w": 93.1, "coolant_vs_baseline": 0.4, "battery_min_2w": 12.3, "battery_vs_baseline": -0.05,
           "miles_since_service": 6000}
    probs = {c: (0.8 if c == comp else 0.05) for c in COMPONENTS}
    return A.build_facts(row, 0.62, 99.6, [{"feature": "brake_codes_2w", "value": 5.0}], codes, probs)


def test_template_answer_passes_check_and_brakes_come_off_the_road():
    f = simulate(seed=1, n_customers=5)
    R = A.Retriever(f.bulletins)
    fx = _facts({"C0040": 3, "C0265": 2})
    ret = R.search(fx["model"], list(fx["active_codes"]), A.query_text(fx))
    a = A.answer(fx, ret)
    assert a["action"] == ACTION["brakes"] and a["remove_from_service"] and a["problems"] == []


def test_check_rejects_invented_numbers_codes_and_wrong_actions():
    f = simulate(seed=1, n_customers=5)
    R = A.Retriever(f.bulletins)
    fx = _facts({"C0040": 3})
    ret = R.search(fx["model"], list(fx["active_codes"]), A.query_text(fx))
    good = A.template_answer(fx, ret)
    assert A.check_answer(good, fx, ret) == []
    assert any("number" in p for p in A.check_answer({**good, "summary": "Risk is 73% this week."}, fx, ret))
    assert any("code" in p for p in A.check_answer({**good, "evidence": ["P0301 misfire"]}, fx, ret))
    assert any("action" in p for p in A.check_answer({**good, "action": "no_action_monitor"}, fx, ret))
    assert any("safety" in p for p in A.check_answer({**good, "remove_from_service": False}, fx, ret))
    assert any("retrieved" in p for p in A.check_answer({**good, "bulletin_id": "FSB-999"}, fx, ret))


def test_llm_writers_retry_then_fall_back():
    f = simulate(seed=1, n_customers=5)
    R = A.Retriever(f.bulletins)
    fx = _facts({"C0040": 3})
    ret = R.search(fx["model"], list(fx["active_codes"]), A.query_text(fx))
    good = A.template_answer(fx, ret)
    bad = {**good, "remove_from_service": False}
    replies = [bad, good]

    class Msgs:
        def create(self, **kw):
            assert kw["tool_choice"]["name"] == "answer" and "ONLY" in kw["system"]
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=replies.pop(0))],
                                   usage=SimpleNamespace(input_tokens=1500, output_tokens=200))
    w = A.ClaudeWriter(client=SimpleNamespace(messages=Msgs()))
    out = A.answer(fx, ret, w)
    assert out["writer"] == "claude" and out["attempts"] == 2

    class Models:
        def generate_content(self, **kw):
            assert kw["config"]["response_schema"]["required"]
            return SimpleNamespace(text=json.dumps(bad), usage_metadata=None)
    g = A.GeminiWriter(client=SimpleNamespace(models=Models()))
    assert A.answer(fx, ret, g)["writer"] == "template_fallback"


def test_vertex_model_format_round_trips(tmp_path, world):
    from gcp.train_vertex import encode, feature_order, predict_like_vertex, train
    f, _, X = world
    bst = train(X, str(tmp_path))
    rows = split(X, "test").head(20)
    inst = encode(rows).tolist()
    import xgboost as xgb
    direct = bst.predict(xgb.DMatrix(np.asarray(inst)))
    assert np.allclose(predict_like_vertex(str(tmp_path), inst), direct)
    assert len(inst[0]) == len(feature_order())


def test_pipeline_compiles(tmp_path):
    from kfp import compiler
    from gcp.pipeline import pipeline
    p = tmp_path / "p.yaml"
    compiler.Compiler().compile(pipeline, str(p))
    assert "beats-warning-code-rule" in p.read_text()


def test_api():
    from fleetai.service import create_app, load_state
    st = load_state(seed=3)
    X = st["X"]
    r = X[X.week == 90].nlargest(1, "score").iloc[0]
    with TestClient(create_app(st)) as c:
        lst = c.get(f"/fleets/{r.customer_id}/inspection-list", params={"week": 90}).json()
        assert lst[0]["vehicle_id"] == r.vehicle_id
        e = c.get(f"/vehicles/{r.vehicle_id}/explain", params={"week": 90}).json()
        assert e["answer"]["problems"] == [] and e["answer"]["bulletin_id"] in e["bulletins"]
        assert c.get("/vehicles/NOPE/explain", params={"week": 90}).status_code == 404
