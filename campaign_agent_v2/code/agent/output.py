"""Turns a decision into one output.csv row. Citations and test arms are built from records."""
import csv
import json

from . import compute

COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def known_ids(bundle):
    ids = {bundle["request"]["case_id"], bundle["request"]["campaign_id"]}
    ids |= {s["scope_id"] for s in bundle["scopes"]} | {r["limit_id"] for r in bundle["limits"]}
    ids |= set(bundle["ads"]) | set(bundle["peer_ads"]) | {c["comparison_id"] for c in bundle["comparisons"]}
    for d in bundle["deliveries"] + bundle["referenced_deliveries"]:
        ids.add(d["delivery_id"])
        ids |= {r["report_id"] for r in d["outcomes"] + d["secondary"]} | {r["segment_report_id"] for r in d["segments"]}
    return ids


def evidence_refs(bundle, decision):
    req = bundle["request"]
    refs = {req["case_id"]: f"${compute.clean(req['budget_usd'])} budget, {req['objective']}, "
                            f"{req['secondary_metric']} {req['secondary_operator']} {compute.clean(req['secondary_limit_pct'])}%, cutoff {req['as_of']}"}
    eligible = {s["scope_id"] for s in bundle["scopes"] if s["eligible"]}
    for s in bundle["scopes"]:
        if s["eligible"]:
            refs[s["scope_id"]] = f"Eligible {s['region']} placement, cap ${compute.clean(s['max_spend_usd'])}"
    limits = compute.current_limits(bundle, decision["policy"])
    for (scope, ad), r in sorted(limits.items()):
        if scope in eligible:
            refs[r["limit_id"]] = f"{ad}: {r['reason'][:160]}"
    for d in bundle["deliveries"]:
        if d["scope_id"] not in eligible:
            continue
        o = compute.latest([r for r in d["outcomes"] if r["event"] == req["success_event"]])
        s = compute.latest([r for r in d["secondary"] if r["metric"] == req["secondary_metric"]])
        refs[d["delivery_id"]] = f"{d['ad_id']} in {d['scope_id']}, ${compute.clean(d['spend_usd'])} on {d['delivery_date']}"
        if o:
            refs[o["report_id"]] = f"{d['ad_id']}: {'pending' if o['count'] is None else o['count']} qualifying outcomes"
        if s:
            refs[s["report_id"]] = (f"{d['ad_id']}: pending" if s["numerator"] is None
                                    else f"{d['ad_id']}: {s['numerator']} of {s['denominator']}")
    valid = known_ids(bundle)
    for test in decision["completed_tests"]:
        if test.get("comparison_id") in valid:
            refs[test["comparison_id"]] = "Completed comparison used in the findings"
    for entry in decision["evidence"] + [{"source_id": c.get("source_id"), "detail": c.get("reference") or c.get("element")}
                                         for c in decision["creative"]]:
        if isinstance(entry, dict) and entry.get("source_id") in valid and entry.get("detail"):
            refs[entry["source_id"]] = str(entry["detail"])
    return [{"source_id": k, "detail": v} for k, v in refs.items()]


def comparisons(bundle, decision, rolled_out):
    out = []
    arms = {}
    for r in bundle["comparisons"]:
        arms.setdefault(r["comparison_id"], {}).setdefault(r["arm_id"], []).append(r["delivery_id"])
    for t in decision["completed_tests"]:
        cid = t.get("comparison_id")
        if cid in arms:
            out.append({"status": "analyzed", "comparison_id": cid, "arms": sorted(arms[cid]),
                        "varied": [str(x) for x in t.get("varied") or []],
                        "held_fixed": [str(x) for x in t.get("held_fixed") or []], "finding": str(t.get("finding") or "")})
    for t in decision["proposed_tests"]:
        row = {"status": "proposed", "comparison_id": None, "arms": [str(x) for x in t.get("arms") or []],
               "varied": [str(x) for x in t.get("varied") or []], "held_fixed": [str(x) for x in t.get("held_fixed") or []],
               "decision_rule": str(t.get("decision_rule") or "")}
        row.update(compute.test_feasibility(t, float(bundle["request"]["budget_usd"]), rolled_out))
        out.append(row)
    return out


def build_row(bundle, decision):
    req = bundle["request"]
    allocations = decision["allocations"]
    total = sum(a[2] for a in allocations)
    ads = set(bundle["ads"]) | set(bundle["peer_ads"])
    creative = [{k: c.get(k) for k in ("ad_variant_id", "element", "proposed_change", "reference", "reason", "source_id") if k in c}
                for c in decision["creative"] if isinstance(c, dict) and c.get("ad_variant_id") in ads | {None}]
    cells = {
        "allocations_json": [{"ad_variant_id": a, "scope": {"scope_id": s}, "allocation_usd": compute.clean(m)} for a, s, m in allocations],
        "decision_metrics_json": compute.decision_metrics(bundle, decision["policy"], decision["projections"]),
        "creative_recommendations_json": creative,
        "comparisons_json": comparisons(bundle, decision, total),
        "evidence_refs_json": evidence_refs(bundle, decision),
    }
    row = {k: json.dumps(v, separators=(",", ":"), ensure_ascii=False) for k, v in cells.items()}
    row.update(case_id=req["case_id"], unallocated_budget_usd=compute.clean(float(req["budget_usd"]) - total),
               rationale=" ".join(decision["rationale"].split()))
    return row


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
