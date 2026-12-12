"""Retrieval tools. Every query is cut off at the request's as_of date."""
import csv
import re
import sqlite3
import threading
from pathlib import Path

DATASET = Path(__file__).resolve().parents[2] / "dataset"


class Store:
    def __init__(self, root=DATASET):
        self.root = Path(root)
        self._local = threading.local()
        self.ads = {r["ad_id"]: r for r in self.query("ads", "select * from ads")}

    def query(self, db, sql, params=()):
        cons = self._local.__dict__.setdefault("cons", {})
        if db not in cons:
            path = (self.root / f"{db}.sqlite").resolve()
            cons[db] = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
            cons[db].row_factory = sqlite3.Row
        return [dict(r) for r in cons[db].execute(sql, params)]

    def requests(self, name="marketing_requests.csv"):
        with open(self.root / name, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def brief(self, campaign_id):
        for path in sorted((self.root / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            if f"`{campaign_id}`" in text:
                return text
        return ""

    def delivery(self, delivery_id, as_of):
        """One delivery with every report version visible at the cutoff."""
        rows = self.query("delivery_report", "select * from delivery_report where delivery_id=? and delivery_date<=?",
                          (delivery_id, as_of))
        if not rows:
            return None
        d = rows[0]
        for key, db, table, order in (
            ("outcomes", "outcome_reports", "outcome_reports", "event, reported_on, report_id"),
            ("secondary", "secondary_reports", "secondary_reports", "metric, reported_on, report_id"),
            ("segments", "video_segment_metrics", "video_segment_metrics", "segment_start_ms, reported_on"),
        ):
            d[key] = self.query(db, f"select * from {table} where delivery_id=? and reported_on<=? order by {order}",
                                (delivery_id, as_of))
        return d

    def case_bundle(self, request):
        as_of = request["as_of"]
        scopes = self.query("case_scopes", "select * from case_scopes where case_id=? order by scope_id",
                            (request["case_id"],))
        deliveries, limits = [], []
        for s in scopes:
            for row in self.query("delivery_report",
                                  "select delivery_id from delivery_report where scope_id=? and delivery_date<=? order by delivery_id",
                                  (s["scope_id"], as_of)):
                deliveries.append(self.delivery(row["delivery_id"], as_of))
            limits += self.query("ad_limits",
                                 "select * from ad_limits where scope_id=? and reported_on<=? order by scope_id, ad_id, reported_on, limit_id",
                                 (s["scope_id"], as_of))

        ids = [d["delivery_id"] for d in deliveries]
        comparisons = []
        if ids:
            marks = ",".join("?" * len(ids))
            found = self.query("ab_tests",
                               f"select distinct comparison_id from ab_tests where delivery_id in ({marks}) and reported_on<=?",
                               (*ids, as_of))
            for row in found:
                comparisons += self.query("ab_tests", "select * from ab_tests where comparison_id=? order by arm_id, delivery_id",
                                          (row["comparison_id"],))

        ads = {a: self.ads[a] for a in sorted({d["ad_id"] for d in deliveries}) if a in self.ads}
        peers = {k: v for k, v in self.ads.items()
                 if v["campaign_id"] == request["campaign_id"] and v["ad_source"] == "peer"}
        # Peer history is supplied only when the question points at it.
        referenced = []
        question = request["question"]
        wanted = set(re.findall(r"delivery_\d+", question))
        if any(v["brand"].lower() in question.lower() for v in peers.values()):
            for ad_id, v in peers.items():
                if v["brand"].lower() in question.lower():
                    wanted |= {r["delivery_id"] for r in self.query(
                        "delivery_report", "select delivery_id from delivery_report where ad_id=? and delivery_date<=?",
                        (ad_id, as_of))}
        for delivery_id in sorted(wanted - set(ids)):
            d = self.delivery(delivery_id, as_of)
            if d:
                d["scope"] = self.query("case_scopes", "select * from case_scopes where scope_id=?", (d["scope_id"],))
                referenced.append(d)
        return {"request": request, "brief": self.brief(request["campaign_id"]), "scopes": scopes,
                "deliveries": deliveries, "limits": limits, "comparisons": comparisons, "ads": ads,
                "peer_ads": peers, "referenced_deliveries": referenced}
