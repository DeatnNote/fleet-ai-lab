"""The fleet assistant: "why is this vehicle flagged, and what should we do?"

  facts      everything the answer may use: the model's risk score and its top drivers, active fault codes,
             sensor readings against the vehicle's own baseline, service history, the likely component
  retrieve   service bulletins ranked by fault-code overlap and text similarity, filtered to the vehicle's model
  write      a template, or an LLM (Gemini on Vertex AI, or Claude) with a JSON schema
  check      the answer is accepted only if: every number is in the facts, every fault code is active or in the
             chosen bulletin, the bulletin was retrieved, the action is that bulletin's action, and a
             safety-critical bulletin comes with "remove from service"
"""
from __future__ import annotations

import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .sim import CODES, COMPONENTS

ACTIONS = sorted({"inspect_charge_air_system", "cooling_system_pressure_test", "remove_from_service_brake_inspection",
                  "battery_and_charging_test", "transmission_fluid_and_solenoid_service", "no_action_monitor"})
CODE_TEXT = {"P0299": "turbo underboost", "P0234": "turbo overboost", "P0217": "engine over-temperature",
             "P0128": "coolant below thermostat temperature", "C0040": "wheel speed sensor circuit",
             "C0265": "ABS actuator relay circuit", "P0562": "system voltage low", "U0100": "lost communication with ECM",
             "P0730": "incorrect gear ratio", "P0868": "transmission fluid pressure low", "P0456": "EVAP small leak",
             "P0457": "EVAP leak (fuel cap)", "B1318": "battery voltage low (body module)"}
COMPONENT_NAME = {"charge_air": "charge-air (turbo) system", "cooling": "cooling system", "brakes": "brakes / ABS",
                  "battery_12v": "low-voltage battery and charging", "transmission": "transmission"}
CODE_COL = {"P0299": "charge_air", "P0234": "charge_air", "P0217": "overheat", "C0040": "brake", "C0265": "brake",
            "P0562": "voltage", "U0100": "voltage", "P0730": "transmission", "P0868": "transmission"}


class Retriever:
    def __init__(self, bulletins: list):
        self.b = bulletins
        docs = [f"{x['title']} {x['text']} {' '.join(x['codes'])} {x['component']}" for x in bulletins]
        self.vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9]+").fit(docs)
        self.M = self.vec.transform(docs)

    def search(self, model: str, codes: list, text: str, k: int = 3) -> list:
        q = self.vec.transform([f"{text} {' '.join(codes)}"])
        sim = (self.M @ q.T).toarray().ravel()
        overlap = np.array([len(set(codes) & set(x["codes"])) for x in self.b])
        fits = np.array([model in x["models"] for x in self.b])
        score = (sim + 0.5 * overlap) * fits - 10 * (~fits)
        return [self.b[i] for i in np.argsort(-score)[:k] if fits[i]]


def build_facts(row, score: float, pct: float, drivers: list, codes_recent: dict, comp_probs: dict) -> dict:
    """codes_recent: {code: count over the last 2 weeks}."""
    return {
        "vehicle_id": row["vehicle_id"], "week": int(row["week"]), "model": str(row["model"]),
        "age_years": int(row["age_years"]), "odometer": int(row["odometer"]),
        "risk_next_2_weeks": round(float(score), 3), "risk_percentile": round(float(pct), 1),
        "top_drivers": [{"feature": d["feature"], "value": (round(float(d["value"]), 2) if not isinstance(d["value"], str) else d["value"])}
                        for d in drivers],
        "active_codes": {c: int(n) for c, n in codes_recent.items() if n > 0},
        "code_meanings": {c: CODE_TEXT[c] for c, n in codes_recent.items() if n > 0},
        "coolant_max_c": round(float(row["coolant_max_2w"]), 1), "coolant_vs_baseline_c": round(float(row["coolant_vs_baseline"]), 1),
        "battery_min_v": round(float(row["battery_min_2w"]), 2), "battery_vs_baseline_v": round(float(row["battery_vs_baseline"]), 2),
        "miles_since_service": int(row["miles_since_service"]),
        "likely_component": {k: round(float(v), 2) for k, v in sorted(comp_probs.items(), key=lambda kv: -kv[1])[:2]},
    }


def query_text(f: dict) -> str:
    words = [f["model"]] + [CODE_TEXT[c] for c in f["active_codes"]] + [COMPONENT_NAME[c] for c in f["likely_component"]]
    if f["coolant_vs_baseline_c"] > 3:
        words.append("engine running hot coolant temperature above normal")
    if f["battery_vs_baseline_v"] < -0.2:
        words.append("low system voltage slow crank")
    return " ".join(w.replace("_", " ") for w in words)


def template_answer(f: dict, retrieved: list) -> dict:
    top = next(iter(f["likely_component"]))
    b = next((x for x in retrieved if x["component"] == top), retrieved[0])
    ev = [f"{c} ({CODE_TEXT[c]}) x{n} in 2 weeks" for c, n in f["active_codes"].items()]
    if f["coolant_vs_baseline_c"] > 3:
        ev.append(f"coolant max {f['coolant_max_c']} C, {f['coolant_vs_baseline_c']} C above its baseline")
    if f["battery_vs_baseline_v"] < -0.2:
        ev.append(f"battery min {f['battery_min_v']} V, {f['battery_vs_baseline_v']} V vs its baseline")
    return {"summary": f"{f['vehicle_id']} is in the top {100 - f['risk_percentile']:.1f}% of breakdown risk "
                       f"({f['risk_next_2_weeks']} in the next 2 weeks); likely {COMPONENT_NAME[top]}.",
            "evidence": ev or ["no active codes; risk from usage and service history"],
            "bulletin_id": b["id"], "action": b["action"], "remove_from_service": bool(b["safety_critical"])}


NUM = re.compile(r"(?<![A-Za-z0-9.])(\d[\d,]*\.?\d*)")
CODE = re.compile(r"\b([PCBU]\d{4})\b")


def check_answer(a: dict, f: dict, retrieved: list) -> list:
    problems = []
    ids = {x["id"]: x for x in retrieved}
    b = ids.get(a.get("bulletin_id"))
    if b is None:
        problems.append(f"bulletin {a.get('bulletin_id')} was not retrieved")
    else:
        if a.get("action") != b["action"]:
            problems.append(f"action {a.get('action')} is not the bulletin's action {b['action']}")
        if b["safety_critical"] and not a.get("remove_from_service"):
            problems.append("safety-critical bulletin without remove-from-service")
    text = " ".join([a.get("summary", "")] + list(a.get("evidence", [])))
    allowed_codes = set(f["active_codes"]) | (set(b["codes"]) if b else set())
    for c in CODE.findall(text):
        if c not in allowed_codes:
            problems.append(f"code {c} is neither active nor in the bulletin")
    nums = [float(f[k]) for k in ("age_years", "odometer", "risk_next_2_weeks", "risk_percentile", "coolant_max_c",
                                    "coolant_vs_baseline_c", "battery_min_v", "battery_vs_baseline_v", "miles_since_service")]
    nums += [float(v) for v in f["active_codes"].values()] + [2.0, 100 - f["risk_percentile"], 100 * f["risk_next_2_weeks"]]
    nums += [float(d["value"]) for d in f["top_drivers"] if not isinstance(d["value"], str)]
    nums += [100 * v for v in f["likely_component"].values()] + list(f["likely_component"].values())
    nums = [abs(n) for n in nums]
    for tok in NUM.findall(CODE.sub("", text.replace(f["vehicle_id"], ""))):
        x = float(tok.replace(",", ""))
        if not any(abs(x - n) <= max(0.051, 0.006 * abs(n)) for n in nums):
            problems.append(f"number not in facts: {tok}")
    return problems


SCHEMA = {"type": "object", "required": ["summary", "evidence", "bulletin_id", "action", "remove_from_service"],
          "properties": {"summary": {"type": "string"}, "evidence": {"type": "array", "items": {"type": "string"}},
                         "bulletin_id": {"type": "string"}, "action": {"type": "string", "enum": ACTIONS},
                         "remove_from_service": {"type": "boolean"}}}
SYSTEM = ("You help a fleet manager decide what to do about a vehicle flagged for breakdown risk. Use ONLY the facts "
          "and the retrieved service bulletins. Choose exactly one retrieved bulletin; the action must be that "
          "bulletin's action. If the bulletin is safety-critical, set remove_from_service true. Quote numbers and "
          "fault codes only as they appear in the facts; do not compute new numbers. If the codes are harmless "
          "(EVAP, fuel cap, body-module battery message) and there is no other evidence, say so.")


def _prompt(f, retrieved, feedback):
    msg = "Facts:\n" + json.dumps(f) + "\n\nRetrieved bulletins:\n" + json.dumps(retrieved)
    if feedback:
        msg += "\n\nYour previous answer was rejected:\n" + feedback
    return msg


class ClaudeWriter:
    name = "claude"

    def __init__(self, client=None, model="claude-haiku-4-5"):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client, self.model, self.usage = client, model, {"in": 0, "out": 0, "calls": 0}

    def __call__(self, f, retrieved, feedback=None) -> dict:
        r = self.client.messages.create(
            model=self.model, max_tokens=600, system=SYSTEM,
            tools=[{"name": "answer", "description": "Answer for the fleet manager", "input_schema": SCHEMA}],
            tool_choice={"type": "tool", "name": "answer"},
            messages=[{"role": "user", "content": _prompt(f, retrieved, feedback)}])
        u = getattr(r, "usage", None)
        self.usage["calls"] += 1
        self.usage["in"] += getattr(u, "input_tokens", 0)
        self.usage["out"] += getattr(u, "output_tokens", 0)
        return next(c for c in r.content if getattr(c, "type", "") == "tool_use").input


class GeminiWriter:
    """Gemini on Vertex AI (google-genai SDK). Needs GOOGLE_CLOUD_PROJECT and application-default credentials."""
    name = "gemini"

    def __init__(self, model=None, project=None, location=None, client=None):
        import os
        model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        location = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        if client is None:
            from google import genai
            client = genai.Client(vertexai=True, project=project, location=location)
        self.client, self.model, self.usage = client, model, {"in": 0, "out": 0, "calls": 0}

    def __call__(self, f, retrieved, feedback=None) -> dict:
        r = self.client.models.generate_content(
            model=self.model, contents=_prompt(f, retrieved, feedback),
            config={"system_instruction": SYSTEM, "response_mime_type": "application/json", "response_schema": SCHEMA,
                    "temperature": 0})
        m = getattr(r, "usage_metadata", None)
        self.usage["calls"] += 1
        self.usage["in"] += getattr(m, "prompt_token_count", 0) or 0
        self.usage["out"] += getattr(m, "candidates_token_count", 0) or 0
        return json.loads(r.text)


def answer(f, retrieved, writer=None) -> dict:
    """Writer answer with the check and one retry; falls back to the template."""
    if writer is None:
        a = template_answer(f, retrieved)
        return {**a, "writer": "template", "problems": check_answer(a, f, retrieved)}
    fb = None
    for attempt in (1, 2):
        try:
            a = writer(f, retrieved, fb)
        except Exception as e:                                   # provider error: count it, fall back
            a, probs = {}, [f"error: {type(e).__name__}"]
        else:
            probs = check_answer(a, f, retrieved)
        if not probs:
            return {**a, "writer": writer.name, "attempts": attempt, "problems": []}
        fb = "\n".join(probs)
    t = template_answer(f, retrieved)
    return {**t, "writer": "template_fallback", "rejected": a, "problems": probs}
