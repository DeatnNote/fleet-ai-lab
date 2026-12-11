"""A simulated commercial fleet with known truth: telematics, faults, breakdowns, service, subscriptions.

Fleet customers (delivery, construction, utilities, municipal, rental) run vans and pickups under a telematics
subscription. Every vehicle has five hidden components. A defect starts quietly, and for most defects the
vehicle emits warning signs for one to six weeks (specific fault codes, a drifting sensor) before it breaks down
on the road. Some defects give no warning. Scheduled maintenance catches some defects, and overdue maintenance
makes them more likely. Many vehicles also emit harmless fault codes every week.

Customers cancel their subscription more often after breakdowns, support tickets and a price increase. When a
customer cancels, their vehicles stop reporting.

Weekly telematics: miles, engine hours, idle hours, max coolant temperature, min battery voltage, fault-code
counts. Everything that is hidden (defects, onset, which component) is kept for scoring only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEKS = 104
START = pd.Timestamp("2024-07-01")                       # a Monday
MODELS = ["Van-L", "Van-M", "Pickup-HD", "Pickup-LD", "EV-Van"]
COMPONENTS = ["charge_air", "cooling", "brakes", "battery_12v", "transmission"]
# precursor fault codes per component (SAE generic codes); EV-Vans have no charge-air or transmission defects
PRECURSOR = {"charge_air": ["P0299", "P0234"], "cooling": ["P0217", "P0128"], "brakes": ["C0040", "C0265"],
             "battery_12v": ["P0562", "U0100"], "transmission": ["P0730", "P0868"]}
BENIGN = ["P0456", "P0457", "B1318", "P0128"]            # EVAP leaks, gas cap, door ajar battery msg; P0128 also benign
CODES = sorted({c for v in PRECURSOR.values() for c in v} | set(BENIGN))
ACTION = {"charge_air": "inspect_charge_air_system", "cooling": "cooling_system_pressure_test",
          "brakes": "remove_from_service_brake_inspection", "battery_12v": "battery_and_charging_test",
          "transmission": "transmission_fluid_and_solenoid_service"}
SAFETY_CRITICAL = {"brakes"}
TOW, BREAKDOWN_PREMIUM, DOWNTIME_DAY, BREAKDOWN_DAYS, INSPECTION = 650.0, 1_400.0, 450.0, 4, 120.0


@dataclass
class Fleet:
    customers: pd.DataFrame
    vehicles: pd.DataFrame
    weekly: pd.DataFrame          # vehicle-week telematics (only while the customer is subscribed)
    faults: pd.DataFrame          # vehicle-week-code counts (long)
    service: pd.DataFrame         # scheduled services and repairs
    breakdowns: pd.DataFrame      # roadside breakdowns (truth, also visible to the business)
    defects: pd.DataFrame         # hidden: every defect with onset, failure week, component, warning or not
    tickets: pd.DataFrame
    customer_months: pd.DataFrame  # subscription state by month (churn truth)
    bulletins: list


def week_start(w) -> pd.Timestamp:
    return START + pd.Timedelta(weeks=int(w))


def simulate(seed: int = 7, n_customers: int = 300) -> Fleet:
    rng = np.random.default_rng(seed)
    ind = rng.choice(["delivery", "construction", "utilities", "municipal", "rental"], n_customers,
                     p=[0.35, 0.2, 0.15, 0.15, 0.15])
    size = np.clip(rng.lognormal(2.7, 0.8, n_customers).astype(int), 3, 160)
    plan = rng.choice(["basic", "premium"], n_customers, p=[0.6, 0.4])
    customers = pd.DataFrame({"customer_id": [f"F{i:04d}" for i in range(n_customers)], "industry": ind,
                              "fleet_size": size, "plan": plan,
                              "fee_per_vehicle": np.where(plan == "basic", 35.0, 60.0),
                              "region": rng.choice(["hot", "temperate", "cold"], n_customers, p=[0.3, 0.45, 0.25]),
                              "tenure_months_at_start": rng.integers(1, 48, n_customers)})
    # vehicles
    rows = []
    mix = {"delivery": [0.35, 0.3, 0.05, 0.1, 0.2], "construction": [0.05, 0.1, 0.6, 0.25, 0.0],
           "utilities": [0.1, 0.2, 0.45, 0.25, 0.0], "municipal": [0.2, 0.25, 0.2, 0.25, 0.1],
           "rental": [0.3, 0.3, 0.1, 0.25, 0.05]}
    for c in customers.itertuples():
        m = rng.choice(MODELS, c.fleet_size, p=mix[c.industry])
        for k in range(c.fleet_size):
            rows.append({"vehicle_id": f"{c.customer_id}-{k:03d}", "customer_id": c.customer_id, "model": m[k],
                         "model_year": int(rng.integers(2017, 2025)), "region": c.region,
                         "miles_per_week": float(np.clip(rng.lognormal(np.log({"delivery": 700, "construction": 350,
                             "utilities": 400, "municipal": 300, "rental": 500}[c.industry]), 0.35), 50, 2500)),
                         "idle_share": float(np.clip(rng.beta(2, 5) + (0.15 if c.industry in ("utilities", "municipal") else 0), 0, 0.8)),
                         "maint_compliance": float(rng.beta(6, 2)),
                         "benign_chatter": float(rng.choice([0, 0, 0, 0.3, 1.5], p=[0.5, 0.2, 0.1, 0.12, 0.08]))})
    veh = pd.DataFrame(rows)
    n = len(veh)
    veh["odometer_start"] = ((2025 - veh.model_year) * veh.miles_per_week * 50 * rng.uniform(0.7, 1.2, n)).round()
    ev = (veh.model == "EV-Van").to_numpy()
    # component susceptibility
    base = {"charge_air": 0.0011, "cooling": 0.0009, "brakes": 0.0012, "battery_12v": 0.0011, "transmission": 0.0006}
    model_f = {"Pickup-HD": {"charge_air": 1.8, "transmission": 1.6, "brakes": 1.3},
               "Van-L": {"brakes": 1.4, "cooling": 1.2}, "EV-Van": {"battery_12v": 1.5, "brakes": 0.6}}

    # ---- customers' subscription state (monthly churn decided as we go)
    cust_idx = {c: i for i, c in enumerate(customers.customer_id)}
    vcust = veh.customer_id.map(cust_idx).to_numpy()
    active_c = np.ones(n_customers, bool)
    churn_week = np.full(n_customers, -1)
    price_up = (customers.plan == "basic").to_numpy()      # basic plan +15% from week 60
    bd_recent = np.zeros(n_customers)                       # breakdowns per vehicle, decayed
    tix_recent = np.zeros(n_customers)

    odo = veh.odometer_start.to_numpy().copy()
    since_service = rng.uniform(0, 9000, n)
    defect_on = np.zeros((n, 5), bool)
    onset = np.full((n, 5), -1)
    lead = np.zeros((n, 5), int)
    warns = np.zeros((n, 5), bool)
    D, W, F, S, B, T = [], [], [], [], [], []
    age = (2025 - veh.model_year.to_numpy()).astype(float)
    hot = (veh.region == "hot").to_numpy(); cold = (veh.region == "cold").to_numpy()
    mpw = veh.miles_per_week.to_numpy(); idle = veh.idle_share.to_numpy(); chat = veh.benign_chatter.to_numpy()
    comp = veh.maint_compliance.to_numpy()
    MF = np.array([[model_f.get(m, {}).get(c, 1.0) for c in COMPONENTS] for m in veh.model])
    for w in range(WEEKS):
        live = active_c[vcust]
        miles = np.where(live, mpw * rng.lognormal(0, 0.25, n), 0.0)
        odo += miles
        since_service += miles
        overdue = np.clip((since_service - 10_000) / 5_000, 0, 3)
        # new defects
        for j, c in enumerate(COMPONENTS):
            h = base[c] * (miles / 500) ** 0.7 * (1 + 0.08 * age)
            h = h * MF[:, j]
            if c in ("brakes", "cooling", "transmission"):
                h = h * (1 + 0.6 * overdue)
            if c == "cooling":
                h = h * np.where(hot, 1.6, 1.0) * (1 + idle)
            if c == "battery_12v":
                h = h * np.where(cold & (w % 52 >= 20) & (w % 52 <= 36), 2.5, 1.0)   # winter
            if c in ("charge_air", "transmission"):
                h = h * (~ev)
            new = live & ~defect_on[:, j] & (rng.random(n) < h)
            defect_on[new, j] = True
            onset[new, j] = w
            lead[new, j] = rng.integers(1, 7, new.sum())
            warns[new, j] = rng.random(new.sum()) < 0.7
        # scheduled maintenance: due roughly every 10K miles, done on time by compliant fleets
        due = live & (since_service > 10_000 * (1 + (1 - comp) * rng.uniform(0, 1, n)))
        for i in np.where(due)[0]:
            caught = []
            for j, c in enumerate(COMPONENTS):
                if defect_on[i, j] and c in ("brakes", "cooling", "transmission") and rng.random() < 0.6:
                    caught.append(c)
                    D.append({"vehicle_id": veh.vehicle_id[i], "component": c, "onset_week": int(onset[i, j]),
                              "end_week": w, "outcome": "caught_at_service", "warning_signs": bool(warns[i, j])})
                    defect_on[i, j] = False
            S.append({"vehicle_id": veh.vehicle_id[i], "week": w, "kind": "scheduled_service", "found": ",".join(caught),
                      "odometer": round(float(odo[i]))})
        since_service[due] = 0
        # telematics + fault codes
        cool = 92 + 3 * hot + rng.normal(0, 1.5, n)
        batt = 12.4 - 0.25 * cold * ((w % 52 >= 20) & (w % 52 <= 36)) + rng.normal(0, 0.08, n)
        prog = np.where(defect_on, (w - onset + 1) / np.maximum(lead, 1), 0.0)       # 0..1 toward failure
        # sensors drift from the start of a defect, before any code is set
        cool += (3 + 8 * prog[:, 1]) * (prog[:, 1] > 0) * warns[:, 1]
        batt -= (0.25 + 0.7 * prog[:, 3]) * (prog[:, 3] > 0) * warns[:, 3]
        live_idx = np.where(live)[0]
        W.append(pd.DataFrame({"vehicle_id": veh.vehicle_id.values[live_idx], "week": w, "miles": miles[live_idx].round(1),
                               "engine_hours": (miles[live_idx] / 28 / (1 - idle[live_idx])).round(1),
                               "idle_hours": (miles[live_idx] / 28 / (1 - idle[live_idx]) * idle[live_idx]).round(1),
                               "coolant_max_c": cool[live_idx].round(1), "battery_min_v": batt[live_idx].round(2),
                               "odometer": odo[live_idx].round()}))
        for j, c in enumerate(COMPONENTS):
            emit = live & defect_on[:, j] & warns[:, j]
            for code in PRECURSOR[c]:
                # control modules only set a code once a threshold is crossed: late in the defect's life
                late = np.clip((prog[:, j] - 0.45) / 0.55, 0, 1)
                k = rng.poisson(np.where(emit & (prog[:, j] > 0.45), 0.3 + 3.0 * late, 0.0))
                k = k + rng.poisson(np.where(live, 0.004, 0.0), n)                    # rare false precursor
                for i in np.where(k > 0)[0]:
                    F.append((veh.vehicle_id[i], w, code, int(k[i])))
        for code in BENIGN:
            k = rng.poisson(np.where(live, chat * 0.6 + 0.01, 0.0))
            for i in np.where(k > 0)[0]:
                F.append((veh.vehicle_id[i], w, code, int(k[i])))
        # breakdowns
        fail = defect_on & (w - onset >= lead)
        bd_c = np.zeros(n_customers)
        for i, j in zip(*np.where(fail & live[:, None])):
            c = COMPONENTS[j]
            B.append({"vehicle_id": veh.vehicle_id[i], "week": w, "component": c,
                      "cost": TOW + BREAKDOWN_PREMIUM + DOWNTIME_DAY * BREAKDOWN_DAYS, "downtime_days": BREAKDOWN_DAYS})
            D.append({"vehicle_id": veh.vehicle_id[i], "component": c, "onset_week": int(onset[i, j]), "end_week": w,
                      "outcome": "breakdown", "warning_signs": bool(warns[i, j])})
            S.append({"vehicle_id": veh.vehicle_id[i], "week": w, "kind": "breakdown_repair", "found": c,
                      "odometer": round(float(odo[i]))})
            defect_on[i, j] = False
            bd_c[vcust[i]] += 1
        defect_on &= live[:, None]
        # support tickets and churn (decided monthly, every 4 weeks)
        tix = rng.poisson(0.02 * size_arr(customers) + 0.8 * bd_c) * active_c
        for ci in np.where(tix > 0)[0]:
            T.append({"customer_id": customers.customer_id[ci], "week": w, "tickets": int(tix[ci])})
        bd_recent = 0.92 * bd_recent + bd_c / customers.fleet_size.to_numpy()
        tix_recent = 0.92 * tix_recent + tix
        if w % 4 == 3:
            tix_pv = tix_recent / customers.fleet_size.to_numpy()
            logit = (-5.6 + 5.0 * bd_recent + 1.5 * tix_pv + 1.2 * (price_up & (w >= 60))
                     - 0.02 * customers.tenure_months_at_start.to_numpy() + 0.4 * (customers.plan == "basic").to_numpy())
            go = active_c & (rng.random(n_customers) < 1 / (1 + np.exp(-logit)))
            churn_week[go] = w
            active_c &= ~go
    weekly = pd.concat(W, ignore_index=True)
    faults = pd.DataFrame(F, columns=["vehicle_id", "week", "code", "count"])
    cm = []
    for ci, c in enumerate(customers.customer_id):
        last = churn_week[ci] if churn_week[ci] >= 0 else WEEKS
        for mo in range(WEEKS // 4):
            if mo * 4 > last:
                break
            cm.append({"customer_id": c, "month": mo, "churned_this_month": int(churn_week[ci] >= 0 and mo == churn_week[ci] // 4),
                       "price_increase": int(price_up[ci] and mo * 4 >= 60)})
    customers["churn_week"] = churn_week
    return Fleet(customers, veh, weekly, faults, pd.DataFrame(S), pd.DataFrame(B), pd.DataFrame(D),
                 pd.DataFrame(T), pd.DataFrame(cm), bulletins())


def size_arr(customers):
    return customers.fleet_size.to_numpy()


def bulletins() -> list:
    """Service bulletins for the assistant to retrieve: one per (component, model family), plus distractors."""
    sym = {"charge_air": "loss of power under load, turbo underboost or overboost",
           "cooling": "engine running hot, coolant temperature above normal, possible coolant loss",
           "brakes": "ABS or wheel-speed sensor fault, brake warning light, pulling under braking",
           "battery_12v": "low system voltage, slow crank, intermittent loss of module communication",
           "transmission": "harsh or delayed shifts, shift solenoid or torque converter fault"}
    out = []
    k = 1
    for c in COMPONENTS:
        for fam, models in [("vans", ["Van-L", "Van-M", "EV-Van"]), ("pickups", ["Pickup-HD", "Pickup-LD"])]:
            if c in ("charge_air", "transmission") and fam == "vans":
                models = ["Van-L", "Van-M"]
            out.append({"id": f"FSB-{k:03d}", "title": f"{c.replace('_', ' ').title()} warning signs on {fam}",
                        "models": models, "codes": PRECURSOR[c], "component": c, "action": ACTION[c],
                        "safety_critical": c in SAFETY_CRITICAL,
                        "text": f"Symptoms: {sym[c]}. Codes {', '.join(PRECURSOR[c])}. Recommended: "
                                f"{ACTION[c].replace('_', ' ')}." + (" Safety-critical: remove the vehicle from service "
                                                                     "until inspected." if c in SAFETY_CRITICAL else "")})
            k += 1
    # distractors: benign codes, and a superseded bulletin
    out.append({"id": f"FSB-{k:03d}", "title": "EVAP small-leak and gas-cap codes", "models": MODELS,
                "codes": ["P0456", "P0457"], "component": "evap", "action": "no_action_monitor", "safety_critical": False,
                "text": "Symptoms: none drivability-related. Codes P0456, P0457 usually a loose fuel cap. Recommended: "
                        "no action, monitor; check cap at next service."})
    out.append({"id": f"FSB-{k + 1:03d}", "title": "Coolant temperature below threshold (thermostat)", "models": MODELS,
                "codes": ["P0128"], "component": "thermostat", "action": "no_action_monitor", "safety_critical": False,
                "text": "Symptoms: slow warm-up in cold weather. Code P0128 alone, with normal max coolant temperature, "
                        "is usually a thermostat opening early; no breakdown risk. Recommended: monitor."})
    out.append({"id": f"FSB-{k + 2:03d}", "title": "Body control message after door/battery service (B1318)",
                "models": MODELS, "codes": ["B1318"], "component": "body", "action": "no_action_monitor",
                "safety_critical": False, "text": "Code B1318 logged after battery disconnect; clears itself. Recommended: no action."})
    return out
