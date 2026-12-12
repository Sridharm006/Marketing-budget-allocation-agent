"""The structured judgement the model contributes, validated before code uses it."""


def empty_policy():
    return {"excluded": [], "cap_overrides": [], "shared_caps": [], "ignored_limit_ids": [],
            "secondary_overrides": [], "value_per_outcome": [], "min_outcomes": None,
            "block_booking": False, "hold_rollout": False}


def validate_policy(raw, bundle):
    """Keep only entries that are well formed and refer to records in this case."""
    policy, problems = empty_policy(), []
    ads = set(bundle["ads"])
    scopes = {s["scope_id"] for s in bundle["scopes"]}
    limit_ids = {r["limit_id"] for r in bundle["limits"]}
    if not isinstance(raw, dict):
        return policy, ["policy is not an object"]

    def isnum(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0

    checks = {
        "excluded": lambda e: e.get("ad_id") in ads and e.get("scope_id") in scopes | {None},
        "cap_overrides": lambda e: e.get("scope_id") in scopes and e.get("ad_id") in ads | {None} and isnum(e.get("max_usd")),
        "shared_caps": lambda e: e.get("scope_id") in scopes | {None} and isinstance(e.get("ad_ids"), list) and isnum(e.get("max_usd")),
        "secondary_overrides": lambda e: e.get("ad_id") in ads and e.get("scope_id") in scopes and isnum(e.get("numerator")) and isnum(e.get("denominator")),
        "value_per_outcome": lambda e: e.get("ad_id") in ads and isnum(e.get("usd")),
    }
    for key, ok in checks.items():
        for entry in raw.get(key) or []:
            if isinstance(entry, dict) and ok(entry):
                policy[key].append(entry)
            else:
                problems.append(f"{key}: rejected {entry}")
    policy["ignored_limit_ids"] = [i for i in raw.get("ignored_limit_ids") or [] if i in limit_ids]
    if isinstance(raw.get("min_outcomes"), int):
        policy["min_outcomes"] = raw["min_outcomes"]
    policy["block_booking"] = raw.get("block_booking") is True
    policy["hold_rollout"] = raw.get("hold_rollout") is True
    return policy, problems
