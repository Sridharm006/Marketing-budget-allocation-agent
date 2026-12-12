"""Arithmetic and constraint enforcement. The model never does money math."""
import math

from .policy import empty_policy


def num(v, default=None):
    return default if v in (None, "") else float(v)


def clean(v):
    """2-decimal numbers, integers without a trailing .0, None kept."""
    if v is None:
        return None
    v = round(float(v), 2)
    return int(v) if v == int(v) else v


def latest(rows):
    return rows[-1] if rows else None


def meets(rate_num, rate_den, operator, limit_pct):
    """Exact comparison on counts so a value on the boundary is judged correctly."""
    if rate_num is None or not rate_den:
        return None
    lhs, rhs = rate_num * 100.0, limit_pct * rate_den
    if abs(lhs - rhs) < 1e-9:
        return operator in ("<=", ">=")
    return lhs < rhs if operator.startswith("<") else lhs > rhs


def performance(bundle, policy):
    """One record per (ad, scope), pooling repeated deliveries."""
    req = bundle["request"]
    groups = {}
    for d in bundle["deliveries"]:
        groups.setdefault((d["ad_id"], d["scope_id"]), []).append(d)
    overrides = {(o["ad_id"], o["scope_id"]): o for o in policy["secondary_overrides"]}
    out = []
    for (ad, scope), ds in sorted(groups.items()):
        spend = sum(d["spend_usd"] for d in ds)
        counts, num_s, den_s, sources = [], [], [], []
        for d in ds:
            o = latest([r for r in d["outcomes"] if r["event"] == req["success_event"]])
            s = latest([r for r in d["secondary"] if r["metric"] == req["secondary_metric"]])
            sources.append(d["delivery_id"])
            counts.append(o["count"] if o else None)
            num_s.append(s["numerator"] if s else None)
            den_s.append(s["denominator"] if s else None)
            sources += [r["report_id"] for r in (o, s) if r]
        outcomes = None if None in counts else sum(counts)
        sec_n = None if None in num_s else sum(num_s)
        sec_d = None if None in den_s else sum(den_s)
        settles = [r["settles_on"] for d in ds for r in [latest([x for x in d["secondary"] if x["metric"] == req["secondary_metric"]])]
                   if r and r["settles_on"]]
        sec_status = "confirmed" if sec_n is not None and sec_d else ("pending" if settles else "unavailable")
        o = overrides.get((ad, scope))
        if o:
            sec_n, sec_d, sec_status = o["numerator"], o["denominator"], "confirmed"
        out.append({"ad_id": ad, "scope_id": scope, "spend": spend, "outcomes": outcomes,
                    "sec_num": sec_n, "sec_den": sec_d, "sec_status": sec_status,
                    "settles_on": max(settles) if settles else None,
                    "passes": meets(sec_n, sec_d, req["secondary_operator"], float(req["secondary_limit_pct"])),
                    "sources": sources})
    return out


def current_limits(bundle, policy):
    """Latest reported, already effective row per (scope, ad)."""
    as_of = bundle["request"]["as_of"]
    rows = {}
    for r in bundle["limits"]:
        if r["effective_on"] <= as_of and r["limit_id"] not in policy["ignored_limit_ids"]:
            key = (r["scope_id"], r["ad_id"])
            if key not in rows or (r["reported_on"], r["effective_on"]) >= (rows[key]["reported_on"], rows[key]["effective_on"]):
                rows[key] = r
    return rows


def value_per_outcome(bundle, policy, ad):
    req = bundle["request"]
    gross = next((v["usd"] for v in policy["value_per_outcome"] if v["ad_id"] == ad), num(req.get("outcome_value_usd")))
    if gross is None:
        return None
    return gross - num(req.get("incentive_cost_usd"), 0.0)


def primary_value(bundle, policy, p, spend=None, outcomes=None):
    objective = bundle["request"]["objective"]
    spend = p["spend"] if spend is None else spend
    outcomes = p["outcomes"] if outcomes is None else outcomes
    if outcomes is None:
        return None
    if objective == "cost_per_outcome":
        return spend / outcomes if outcomes else None
    if objective == "net_value":
        value = value_per_outcome(bundle, policy, p["ad_id"])
        return None if value is None else outcomes * value - spend
    return outcomes


def efficiency(bundle, policy, p):
    """Higher is better, per historical ad dollar."""
    if not p["outcomes"] or not p["spend"]:
        return None
    if bundle["request"]["objective"] == "net_value":
        value = primary_value(bundle, policy, p)
        return None if value is None or value <= 0 else value / p["spend"]
    return p["outcomes"] / p["spend"]


def candidates(bundle, policy):
    scopes = {s["scope_id"]: s for s in bundle["scopes"]}
    limits = current_limits(bundle, policy)
    excluded = {(e["ad_id"], e.get("scope_id")) for e in policy["excluded"]}
    out = []
    for p in performance(bundle, policy):
        s = scopes[p["scope_id"]]
        cap = s["max_spend_usd"] or 0.0
        limit = limits.get((p["scope_id"], p["ad_id"]))
        ad_cap = cap
        if limit:
            if limit["max_spend_usd"] is not None:
                ad_cap = min(ad_cap, limit["max_spend_usd"])
            if limit["remaining_capacity"] is not None and p["outcomes"]:
                ad_cap = min(ad_cap, math.floor(limit["remaining_capacity"] * p["spend"] / p["outcomes"] * 100) / 100)
            elif limit["remaining_capacity"] == 0:
                ad_cap = 0.0
        for o in policy["cap_overrides"]:
            if o["scope_id"] == p["scope_id"] and o.get("ad_id") in (None, p["ad_id"]):
                ad_cap = min(ad_cap, o["max_usd"])
        reason = None
        if not s["eligible"]:
            reason = "scope not eligible"
        elif (p["ad_id"], p["scope_id"]) in excluded or (p["ad_id"], None) in excluded:
            reason = "excluded by review of notes or creative"
        elif p["passes"] is not True:
            reason = "secondary limit failed" if p["passes"] is False else "secondary result " + p["sec_status"]
        elif efficiency(bundle, policy, p) is None:
            reason = "no usable primary value"
        elif policy["min_outcomes"] and p["outcomes"] < policy["min_outcomes"]:
            reason = "below minimum outcome count"
        elif ad_cap <= 0:
            reason = "no spend room"
        out.append(dict(p, scope_cap=cap, ad_cap=ad_cap, blocked=reason,
                        limit_id=limit["limit_id"] if limit else None,
                        block_price=limit["max_spend_usd"] if limit else None))
    return out


def allocate(bundle, policy):
    """Returns (allocations, projections). Greedy on efficiency under all caps."""
    budget = float(bundle["request"]["budget_usd"])
    if policy["hold_rollout"]:
        return [], {}
    cands = candidates(bundle, policy)
    if policy["block_booking"]:
        options = []
        for p in cands:
            price = p["block_price"]
            # The quote is indivisible: the whole price must fit the budget and every cap.
            if p["blocked"] not in (None,) or not price or price > budget or price > p["ad_cap"] + 1e-9:
                continue
            projected = math.floor(price / p["spend"] * p["outcomes"] + 1e-9)
            if bundle["request"]["objective"] == "net_value":
                score = projected * value_per_outcome(bundle, policy, p["ad_id"]) - price
                if score <= 0:
                    continue
            else:
                score = projected
            options.append((score, -price, p["ad_id"], p, projected, price))
        if not options:
            return [], {}
        score, _, _, p, projected, price = max(options, key=lambda t: t[:3])
        return [(p["ad_id"], p["scope_id"], price)], {(o[3]["ad_id"], o[3]["scope_id"]): (o[5], o[4]) for o in options}

    live = [p for p in cands if p["blocked"] is None]
    live.sort(key=lambda p: (-round(efficiency(bundle, policy, p), 9), -p["outcomes"], p["ad_id"], p["scope_id"]))
    left = budget
    scope_left = {p["scope_id"]: p["scope_cap"] for p in live}
    shared = [dict(c) for c in policy["shared_caps"]]
    out = []
    for p in live:
        groups = [c for c in shared if c.get("scope_id") in (None, p["scope_id"]) and p["ad_id"] in c["ad_ids"]]
        amount = min([left, scope_left[p["scope_id"]], p["ad_cap"]] + [c["max_usd"] for c in groups])
        amount = math.floor(amount * 100 + 1e-6) / 100
        if amount <= 0:
            continue
        out.append((p["ad_id"], p["scope_id"], amount))
        left -= amount
        scope_left[p["scope_id"]] -= amount
        for c in groups:
            c["max_usd"] -= amount
    return out, {}


def decision_metrics(bundle, policy, projections):
    req = bundle["request"]
    eligible = {s["scope_id"] for s in bundle["scopes"] if s["eligible"]}
    rows = []
    for p in performance(bundle, policy):
        if p["scope_id"] not in eligible:
            continue
        value = primary_value(bundle, policy, p)
        key = (p["ad_id"], p["scope_id"])
        rate = None if p["sec_num"] is None or not p["sec_den"] else p["sec_num"] * 100 / p["sec_den"]
        row = {"ad_variant_id": p["ad_id"], "scope": {"scope_id": p["scope_id"]},
               "spend_usd": clean(p["spend"]), "qualifying_outcomes": p["outcomes"],
               "primary": {"name": req["objective"], "value": clean(value),
                           "unit": "count" if req["objective"] == "max_confirmed_outcomes" else "USD",
                           "status": "confirmed" if value is not None else ("pending" if p["outcomes"] is None else "unavailable")},
               "secondary": {"name": req["secondary_metric"], "value": clean(rate), "unit": "percent",
                             "status": p["sec_status"], "operator": req["secondary_operator"],
                             "limit": clean(req["secondary_limit_pct"]), "meets_limit": p["passes"]}}
        if key in projections:
            price, count = projections[key]
            row["forecast"] = {"block_price_usd": clean(price), "projected_outcomes": count, "status": "projected"}
            if req["objective"] == "net_value":
                row["forecast"]["projected_net_value_usd"] = clean(count * value_per_outcome(bundle, policy, p["ad_id"]) - price)
        rows.append(row)
    return rows


def test_feasibility(test, budget, rolled_out):
    """Price and time a proposed A/B test from the terms the model extracted."""
    result = {}
    per_arm = test.get("per_arm_usd")
    if per_arm is not None:
        cost = per_arm * max(len(test.get("arms") or []), 2) + (test.get("fees_usd") or 0)
        available = budget - rolled_out
        result = {"estimated_cost_usd": clean(cost), "available_for_test_usd": clean(available),
                  "fits_budget": cost <= available + 1e-9}
    if test.get("result_deadline") and test.get("start_date"):
        from datetime import date, timedelta
        per_day = test.get("recipients_per_arm_per_day")
        needed = test.get("recipients_needed_per_arm")
        days = math.ceil(needed / per_day) if per_day and needed else (test.get("delivery_days") or 1)
        ready = date.fromisoformat(test["start_date"]) + timedelta(days=days + (test.get("review_days") or 0))
        result["fits_deadline"] = ready <= date.fromisoformat(test["result_deadline"])
        result["result_available_on"] = ready.isoformat()
    return result
